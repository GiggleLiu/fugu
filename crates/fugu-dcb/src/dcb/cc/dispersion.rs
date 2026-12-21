//! Casimir–Polder dispersion of two spherical CCSD ground states.

use std::fmt;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
#[cfg(not(target_arch = "wasm32"))]
use std::time::{Duration, Instant};

use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};

use super::{driver::closed_shell_reference, CcConfig, EeResponse};
use crate::dcb::dirac_fock::{validate_closed_core, DcbConfig};
use crate::numerics::{casimir_polder_integral, CASIMIR_POLDER_XI0_AU};
use crate::Method;

fn casimir_polder_grid(n: usize) -> (Vec<f64>, Vec<f64>) {
    crate::numerics::casimir_polder_grid(n, CASIMIR_POLDER_XI0_AU)
}

const MIB: u64 = 1024 * 1024;

/// Typed resource-limit or cancellation error, distinct from numerical non-convergence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResourceBudgetError {
    MemoryLimitExceeded {
        estimated_bytes: u64,
        limit_bytes: u64,
        limiting_dimension: &'static str,
        detail: String,
    },
    TimeBudgetExceeded {
        timeout_ms: u64,
        stage: &'static str,
    },
    Cancelled {
        stage: &'static str,
    },
}

impl fmt::Display for ResourceBudgetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MemoryLimitExceeded {
                estimated_bytes,
                limit_bytes,
                limiting_dimension,
                detail,
            } => {
                write!(
                    f,
                    "resource budget exceeded: workspace estimate {} MiB exceeds {} MiB budget (limiting dimension: {limiting_dimension}; {detail})",
                    estimated_bytes.div_ceil(MIB),
                    limit_bytes / MIB,
                )
            }
            Self::TimeBudgetExceeded { timeout_ms, stage } => {
                write!(f, "resource budget exceeded: time budget exceeded ({timeout_ms} ms) during {stage}")
            }
            Self::Cancelled { stage } => {
                write!(f, "resource budget exceeded: calculation cancelled during {stage}")
            }
        }
    }
}

impl std::error::Error for ResourceBudgetError {}

/// Checked preflight workspace estimate for closed-shell CCSD dispersion before allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CcWorkspaceEstimate {
    pub total_bytes: u64,
    pub radial_bytes: u64,
    pub factor_bytes: u64,
    pub response_bytes: u64,
    pub limiting_dimension: &'static str,
    pub grid_points: u64,
    pub channels: u64,
    pub occupied_orbitals: u64,
    pub retained_virtuals: u64,
}

/// Request resource limits applied across setup, basis construction, and response solves.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourceBudget {
    pub memory_limit_bytes: u64,
    pub wall_timeout_ms: Option<u64>,
}

impl Default for ResourceBudget {
    fn default() -> Self {
        Self { memory_limit_bytes: 512 * MIB, wall_timeout_ms: Some(300_000) }
    }
}

/// Cooperative cancellation handle checked across setup and long Krylov/frequency iterations.
#[derive(Debug, Clone, Default)]
pub struct CancelToken {
    cancelled: Arc<AtomicBool>,
}

impl CancelToken {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }
}

/// Structured timing and resource telemetry for bounded calculations.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ResourceUsageReport {
    pub setup_time_s: f64,
    pub solve_time_s: f64,
    pub wall_time_s: f64,
    pub cache_status: &'static str,
    pub estimated_workspace_bytes: u64,
    pub limiting_dimension: &'static str,
    pub peak_rss_bytes: Option<u64>,
    pub workers: usize,
    pub observables: usize,
}

/// Read the Linux process high-water RSS in bytes (`VmHWM`), or `None` on other platforms.
pub fn current_peak_rss_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let status = std::fs::read_to_string("/proc/self/status").ok()?;
        let peak = status.lines().find_map(|line| line.strip_prefix("VmHWM:"))?;
        peak.split_whitespace().next()?.parse::<u64>().ok()?.checked_mul(1024)
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Estimate radial-kernel and orbital-factor peak workspace bytes for `CoulombSpace::build`.
///
/// Accounts for retained Dirac-Fock radial data (`g_w`, `b_w`, positive-energy spinor tables, and
/// low-rank radial factors), retained `b_tensors` factor storage, and the peak temporary projection
/// workspace across the two sequential phases of `CoulombSpace::build_from_parts`:
/// 1. Pure-Coulomb construction: per-`kappa` `KapDensityGram` (`5 * channels * nq^2`), concurrent
///    multipole EVD (`g_raw`, `SelfAdjointEigen::U`, and eigenvector copy = `3 * channels * nq^2`
///    after dropping `s_r` and `sr_l` and symmetrizing in place), plus pair-block buffers (`r_blk`).
/// 2. Correlated static Breit projection (after `kap_grams` is dropped): concurrent streaming
///    pair-block buffers and in-place `basis_from_gram` EVD workspaces (`3 * rank^2` per multipole:
///    `gram`, `SelfAdjointEigen::U`, and eigenvector copy).
pub(super) fn estimate_radial_and_factor_bytes(
    breit: crate::dcb::breit::BreitMode,
    channels: u64,
    grid_points: u64,
    orbitals: u64,
) -> (u64, u64) {
    use crate::dcb::breit::BreitMode;
    let product = |dims: &[u64]| dims.iter().copied().fold(8u64, u64::saturating_mul);
    let breit_multipoles = channels.saturating_add(1);
    let max_per_kap = orbitals.div_ceil(channels.max(1));
    let (radial_kernels, factor_num, factor_den, breit_block_mult, breit_gram_mult) = match breit {
        // Retained DF `g_w` (channels) + spinor spectrum (~3*channels) + `l_factors` (channels).
        // With lazy bare `b_vv` packing, CC spaces only retain `b_tensors` (parity/triangle-filtered
        // pairs with compressed rank <= nq/2).
        BreitMode::None => (channels.saturating_mul(5), 2u64, 5u64, 0u64, 0u64),
        // GauntOnly: adds `l_factors` up to `k_max_int + 1` (`+2`), both parities in `b_tensors`,
        // streaming pair-block buffers (<= 3*nq), and `3 * (2*nq)^2 = 12*nq^2` EVD per multipole.
        BreitMode::GauntOnly => {
            (channels.saturating_mul(5).saturating_add(2), 4u64, 9u64, 3u64, 12u64)
        }
        // FullStaticBreit: adds `b_w` + retardation factors (`+2*channels + 1`), both parities +
        // retardation in `b_tensors`, streaming block buffers (<= 4*nq), and worst-case EVD
        // `3 * (2*nq + p)^2 + m^2 <= 27*nq^2` (`p + m <= nq`) per multipole.
        BreitMode::FullStaticBreit => {
            (channels.saturating_mul(7).saturating_add(3), 1u64, 2u64, 4u64, 27u64)
        }
    };
    let radial_bytes = product(&[radial_kernels, grid_points, grid_points]);
    let factor_storage_bytes = product(&[channels, orbitals, orbitals, grid_points])
        .saturating_mul(factor_num)
        / factor_den;
    // Phase 1 (pure-Coulomb): 5 `nq x nq` matrices per kappa in `KapDensityGram`, plus 3 `nq x nq`
    // (`g_raw` + `SelfAdjointEigen::U` + `eig_vecs` after dropping `s_r`/`sr_l`) and `r_blk` per k.
    let coulomb_block_bytes = product(&[channels, max_per_kap, max_per_kap, grid_points]);
    let coulomb_gram_bytes = product(&[channels, 8, grid_points, grid_points]);
    let coulomb_proj_bytes = coulomb_block_bytes.saturating_add(coulomb_gram_bytes);
    // Phase 2 (Breit, after `kap_grams` is dropped): streaming block and radial Gram EVD workspaces.
    let breit_block_bytes =
        product(&[breit_multipoles, breit_block_mult, max_per_kap, max_per_kap, grid_points]);
    let breit_gram_bytes = product(&[breit_multipoles, breit_gram_mult, grid_points, grid_points]);
    let breit_proj_bytes = breit_block_bytes.saturating_add(breit_gram_bytes);
    let factor_bytes =
        factor_storage_bytes.saturating_add(coulomb_proj_bytes.max(breit_proj_bytes));
    (radial_bytes, factor_bytes)
}

/// Estimate dominant workspace allocations for closed-shell CCSD imaginary-frequency dispersion
/// using checked/saturating arithmetic before any large allocation occurs.
pub fn estimate_cc_dispersion_workspace(cfg: &CcConfig) -> Result<CcWorkspaceEstimate> {
    let electrons = cfg.z.checked_sub(cfg.ion_charge).context("ion charge exceeds Z")?;
    ensure!(
        electrons > 0 && electrons.is_multiple_of(2),
        "CCSD dispersion requires a closed-shell reference"
    );
    ensure!(
        !cfg.include_cbs,
        "CBS partial-wave extrapolation is not supported for CCSD dispersion"
    );
    let occupied = validate_closed_core(cfg.z, cfg.ion_charge).map_err(anyhow::Error::msg)?;
    ensure!(
        cfg.l_max >= 1 && cfg.n_fno >= 1 && cfg.n_spans >= 4,
        "CCSD dispersion needs l-max >= 1, n-virt >= 1 and n-spans >= 4"
    );
    if let Some(a) = cfg.mass_number {
        ensure!(a >= cfg.z, "isotope mass number A={a} must be >= Z={}", cfg.z);
    }
    let occupied_l = occupied.iter().map(|o| o.1).max().unwrap_or(0);
    let l = cfg.l_max.max(occupied_l) as u64;
    let channels = l.saturating_mul(2).saturating_add(1);
    let order = DcbConfig::standard(cfg.z, cfg.mass_number, cfg.ion_charge).order_k as u64;
    let grid_points =
        (cfg.n_spans as u64).saturating_mul(order.max(l.saturating_add(3)).saturating_add(2));
    let occupied_orbitals = occupied.len() as u64;
    let retained = cfg.n_fno as u64;
    // cc_reference builds at least 24 virtuals per channel before FNO reduction.
    let orbitals = occupied_orbitals
        .saturating_add(channels.saturating_mul(retained.saturating_add(1).max(24)));
    let product = |dims: &[u64]| dims.iter().copied().fold(8u64, u64::saturating_mul);
    let (radial_bytes, factor_bytes) =
        estimate_radial_and_factor_bytes(cfg.breit, channels, grid_points, orbitals);
    let hole_ranks = 2 * occupied_l as u64 + 2;
    let pairs = |n: u64| n.saturating_mul(n.saturating_add(1)) / 2;
    let retained_virtuals = channels.saturating_mul(retained);
    let singles = occupied_orbitals.saturating_mul(retained_virtuals);
    let doubles = pairs(occupied_orbitals)
        .saturating_mul(pairs(retained_virtuals))
        .saturating_mul(hole_ranks)
        .saturating_mul(3);
    let node_total = (NODE_COUNTS[0] + NODE_COUNTS[1]) as u64;
    let response_bytes = product(&[singles.saturating_add(doubles), 2 * node_total + 256]);
    let total_bytes = radial_bytes.saturating_add(factor_bytes).saturating_add(response_bytes);
    let limiting_dimension = if response_bytes >= factor_bytes && response_bytes >= radial_bytes {
        "response_2p2h_amplitudes"
    } else if factor_bytes >= radial_bytes {
        "orbital_coulomb_factors"
    } else {
        "radial_bspline_grid"
    };
    Ok(CcWorkspaceEstimate {
        total_bytes,
        radial_bytes,
        factor_bytes,
        response_bytes,
        limiting_dimension,
        grid_points,
        channels,
        occupied_orbitals,
        retained_virtuals,
    })
}

pub(super) fn enforce_workspace_budget(
    est: CcWorkspaceEstimate,
    budget: ResourceBudget,
) -> Result<CcWorkspaceEstimate> {
    if est.total_bytes > budget.memory_limit_bytes {
        return Err(ResourceBudgetError::MemoryLimitExceeded {
            estimated_bytes: est.total_bytes,
            limit_bytes: budget.memory_limit_bytes,
            limiting_dimension: est.limiting_dimension,
            detail: format!(
                "{} grid points, {} channels, {} occupied orbitals, {} retained virtuals; reduce l_max, n_fno or n_spans",
                est.grid_points, est.channels, est.occupied_orbitals, est.retained_virtuals
            ),
        }
        .into());
    }
    Ok(est)
}

/// Check a workspace estimate against `budget`, returning a typed [`ResourceBudgetError`] if exceeded.
pub fn check_cc_dispersion_budget(
    cfg: &CcConfig,
    budget: ResourceBudget,
) -> Result<CcWorkspaceEstimate> {
    enforce_workspace_budget(estimate_cc_dispersion_workspace(cfg)?, budget)
}

/// Coarse and nominal Casimir–Polder node counts. The rational map makes the
/// integrand smooth: on an Sr-like three-oscillator model 16 nodes are already
/// accurate to 1e-9 and 24 to 1e-13, so their difference serves as a quadrature
/// sensitivity check only.
const NODE_COUNTS: [usize; 2] = [16, 24];

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct CcGroundPolarizabilities {
    pub ground_alpha0_eom_au: f64,
    pub ground_alpha0_ccsd_au: f64,
}

impl CcGroundPolarizabilities {
    pub(super) fn from_response(response: &EeResponse<'_>) -> Result<Self> {
        let alpha = response.polarizabilities()?;
        Ok(Self { ground_alpha0_eom_au: alpha.eom, ground_alpha0_ccsd_au: alpha.ccsd })
    }
}

/// Stationary CCSD α(iξ) on one Casimir–Polder quadrature grid.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CcImagPolCurve {
    pub xi_nodes: Vec<f64>,
    pub weights_jac: Vec<f64>,
    pub alpha_imag_au: Vec<f64>,
}

/// The static response and the curves at coarse and nominal resolution.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CcImagPolCurves {
    pub ground: CcGroundPolarizabilities,
    pub quadratures: [CcImagPolCurve; 2],
}

// Attach field provenance when reporting a calculation, keeping the cached curves compact.
fn report_ground<S: serde::Serializer>(
    value: &CcGroundPolarizabilities,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    #[derive(Serialize)]
    struct Report {
        #[serde(flatten)]
        values: CcGroundPolarizabilities,
        field_methods: std::collections::BTreeMap<&'static str, [Method; 1]>,
    }
    Report {
        values: *value,
        field_methods: [
            ("ground_alpha0_eom_au", [Method::EeEomCcsd]),
            ("ground_alpha0_ccsd_au", [Method::CcsdResponse]),
        ]
        .into(),
    }
    .serialize(serializer)
}

/// CCSD ground-state dispersion in E_h a₀⁶.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct CcDispersion {
    #[serde(serialize_with = "report_ground")]
    pub atom1: CcGroundPolarizabilities,
    #[serde(serialize_with = "report_ground")]
    pub atom2: CcGroundPolarizabilities,
    pub c6_au: f64,
    pub n_quad: usize,
    pub n_quad_coarse: usize,
    pub c6_coarse_au: f64,
    /// Quadrature sensitivity only: absolute difference between the nominal and coarse quadratures.
    pub quadrature_spread_au: f64,
}

// JSON conversion can move a node by a few ulps. Check the stored grid
// before restoring the exact one for comparisons with fresh calculations.
#[cfg(not(target_arch = "wasm32"))]
fn decode_cache(bytes: &[u8]) -> Option<CcImagPolCurves> {
    let mut curves: CcImagPolCurves = serde_json::from_slice(bytes).ok()?;
    let matches = |a: &[f64], b: &[f64]| {
        a.len() == b.len()
            && a.iter().zip(b).all(|(x, y)| (x - y).abs() <= 8. * f64::EPSILON * y.abs())
    };
    for (curve, n) in curves.quadratures.iter_mut().zip(NODE_COUNTS) {
        let (nodes, weights) = casimir_polder_grid(n);
        if !matches(&curve.xi_nodes, &nodes) || !matches(&curve.weights_jac, &weights) {
            return None;
        }
        curve.xi_nodes = nodes;
        curve.weights_jac = weights;
    }
    cc_dispersion_from_curves(&curves, &curves).ok()?;
    Some(curves)
}

/// Compute and optionally cache the imaginary-frequency curves of a closed-shell CC reference
/// while enforcing a checked workspace budget, wall-clock timeout, and cooperative cancellation.
///
/// Separate setup and solve timings, cold/warm cache status, peak RSS, worker count, and
/// observable count are returned in [`ResourceUsageReport`]. On budget failure or cancellation,
/// no partial cache record is written.
pub fn compute_cc_imag_curves_bounded(
    cfg: &CcConfig,
    cache_dir: Option<&Path>,
    budget: ResourceBudget,
    cancel: Option<&CancelToken>,
) -> Result<(CcImagPolCurves, ResourceUsageReport)> {
    #[cfg(not(target_arch = "wasm32"))]
    let t0 = Instant::now();
    let est = check_cc_dispersion_budget(cfg, budget)?;
    let observables = NODE_COUNTS[0] + NODE_COUNTS[1] + 2; // coarse + nominal + static EOM/CCSD
    #[cfg(not(target_arch = "wasm32"))]
    let workers = rayon::current_num_threads();
    #[cfg(target_arch = "wasm32")]
    let workers = 1usize;

    let check_budget = |stage: &'static str| -> Result<()> {
        if cancel.is_some_and(CancelToken::is_cancelled) {
            return Err(ResourceBudgetError::Cancelled { stage }.into());
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(ms) = budget.wall_timeout_ms {
            if t0.elapsed() > Duration::from_millis(ms) {
                return Err(
                    ResourceBudgetError::TimeBudgetExceeded { timeout_ms: ms, stage }.into()
                );
            }
        }
        Ok(())
    };
    check_budget("preflight")?;

    #[cfg(not(target_arch = "wasm32"))]
    let cache_path = if let Some(dir) = cache_dir {
        let prefix = format!("cc_imag_pol_v4_z{}", cfg.z);
        let recoil_mass_amu = (cfg.recoil != crate::dcb::sms::RecoilMode::None)
            .then(|| crate::dcb::dirac_fock::resolved_nuclear_mass_amu(cfg.z, cfg.mass_number));
        let path = crate::disk_cache::json_cache_path(
            dir,
            &prefix,
            &(env!("CARGO_PKG_VERSION"), cfg, recoil_mass_amu, NODE_COUNTS),
        )?;
        if let Ok(bytes) = std::fs::read(&path) {
            if let Some(curves) = decode_cache(&bytes) {
                let wall_time_s = t0.elapsed().as_secs_f64();
                return Ok((
                    curves,
                    ResourceUsageReport {
                        setup_time_s: 0.0,
                        solve_time_s: 0.0,
                        wall_time_s,
                        cache_status: "warm",
                        estimated_workspace_bytes: est.total_bytes,
                        limiting_dimension: est.limiting_dimension,
                        peak_rss_bytes: current_peak_rss_bytes(),
                        workers,
                        observables,
                    },
                ));
            }
        }
        Some((dir, path))
    } else {
        None
    };

    #[cfg(not(target_arch = "wasm32"))]
    let t_setup = Instant::now();
    check_budget("setup")?;
    let (cs, cc) = closed_shell_reference(cfg)?;
    check_budget("setup")?;
    let response = EeResponse::new(&cs, &cc)?.reuse_curvature_interaction();
    #[cfg(not(target_arch = "wasm32"))]
    let setup_time_s = t_setup.elapsed().as_secs_f64();
    #[cfg(target_arch = "wasm32")]
    let setup_time_s = 0.0;

    #[cfg(not(target_arch = "wasm32"))]
    let t_solve = Instant::now();
    check_budget("static_response")?;
    let ground = CcGroundPolarizabilities::from_response(&response)?;
    let [coarse, nominal] = NODE_COUNTS.map(casimir_polder_grid);
    let frequencies = [coarse.0.as_slice(), nominal.0.as_slice()].concat();
    let mut alpha = response
        .imaginary_sweep_checked(&frequencies, &|| check_budget("imaginary_sweep"))?
        .into_iter()
        .map(|a| a.ccsd);
    let mut curve = |(xi_nodes, weights_jac): (Vec<f64>, Vec<f64>)| CcImagPolCurve {
        alpha_imag_au: alpha.by_ref().take(xi_nodes.len()).collect(),
        xi_nodes,
        weights_jac,
    };
    let curves = CcImagPolCurves { ground, quadratures: [curve(coarse), curve(nominal)] };
    cc_dispersion_from_curves(&curves, &curves)?;
    check_budget("postflight")?;
    #[cfg(not(target_arch = "wasm32"))]
    let solve_time_s = t_solve.elapsed().as_secs_f64();
    #[cfg(target_arch = "wasm32")]
    let solve_time_s = 0.0;

    #[cfg(target_arch = "wasm32")]
    let (final_curves, cache_status) = {
        let _ = cache_dir;
        (curves, "disabled")
    };
    #[cfg(not(target_arch = "wasm32"))]
    let (final_curves, cache_status) = if let Some((dir, path)) = cache_path {
        let mut stored = curves;
        if let Ok(bytes) = serde_json::to_vec(&stored) {
            if let Some(cached) = decode_cache(&bytes) {
                let _ = crate::disk_cache::write_atomic(&path, dir, &bytes);
                stored = cached;
            }
        }
        (stored, "cold")
    } else {
        (curves, "disabled")
    };
    #[cfg(not(target_arch = "wasm32"))]
    let wall_time_s = t0.elapsed().as_secs_f64();
    #[cfg(target_arch = "wasm32")]
    let wall_time_s = 0.0;

    Ok((
        final_curves,
        ResourceUsageReport {
            setup_time_s,
            solve_time_s,
            wall_time_s,
            cache_status,
            estimated_workspace_bytes: est.total_bytes,
            limiting_dimension: est.limiting_dimension,
            peak_rss_bytes: current_peak_rss_bytes(),
            workers,
            observables,
        },
    ))
}

/// Experimental stationary CCSD response on two imaginary-frequency grids.
/// Choose the active space explicitly. The quadrature spread measures
/// integration sensitivity only. Large spaces may exceed available memory
/// or time. No heavy-atom precision guarantee is implied.
/// Compute and optionally cache the imaginary-frequency curves of a closed-shell CC reference.
pub fn compute_cc_imag_curves(cfg: &CcConfig, cache_dir: Option<&Path>) -> Result<CcImagPolCurves> {
    let solve = || {
        // Time complete stages including the shared solve for both grids. Cached curves skip the solve.
        #[cfg(any(test, feature = "benchmark-timing"))]
        let mut start = std::env::var_os("FUGU_EE_TIMING").map(|_| std::time::Instant::now());
        #[cfg(any(test, feature = "benchmark-timing"))]
        let mut mark = |stage: &str| {
            if let Some(clock) = &mut start {
                eprintln!("C6 Z={} {stage} {:.6}s", cfg.z, clock.elapsed().as_secs_f64());
                *clock = std::time::Instant::now();
            }
        };
        #[cfg(not(any(test, feature = "benchmark-timing")))]
        let mark = |_: &str| {};
        let (cs, cc) = closed_shell_reference(cfg)?;
        mark("reference");
        let response = EeResponse::new(&cs, &cc)?.reuse_curvature_interaction();
        mark("response setup");
        let ground = CcGroundPolarizabilities::from_response(&response)?;
        mark("static response");
        let [coarse, nominal] = NODE_COUNTS.map(casimir_polder_grid);
        let frequencies = [coarse.0.as_slice(), nominal.0.as_slice()].concat();
        let mut alpha = response.imaginary_sweep(&frequencies)?.into_iter().map(|a| a.ccsd);
        mark("shared frequency sweep");
        let mut curve = |(xi_nodes, weights_jac): (Vec<f64>, Vec<f64>)| CcImagPolCurve {
            alpha_imag_au: alpha.by_ref().take(xi_nodes.len()).collect(),
            xi_nodes,
            weights_jac,
        };
        let curves = CcImagPolCurves { ground, quadratures: [curve(coarse), curve(nominal)] };
        cc_dispersion_from_curves(&curves, &curves)?;
        Ok(curves)
    };

    #[cfg(target_arch = "wasm32")]
    {
        let _ = cache_dir;
        solve()
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let Some(dir) = cache_dir else { return solve() };
        let prefix = format!("cc_imag_pol_v4_z{}", cfg.z);
        let recoil_mass_amu = (cfg.recoil != crate::dcb::sms::RecoilMode::None)
            .then(|| crate::dcb::dirac_fock::resolved_nuclear_mass_amu(cfg.z, cfg.mass_number));
        let path = crate::disk_cache::json_cache_path(
            dir,
            &prefix,
            &(env!("CARGO_PKG_VERSION"), cfg, recoil_mass_amu, NODE_COUNTS),
        )?;
        if let Ok(bytes) = std::fs::read(&path) {
            if let Some(curves) = decode_cache(&bytes) {
                return Ok(curves);
            }
        }
        let curves = solve()?;
        if let Ok(bytes) = serde_json::to_vec(&curves) {
            if let Some(cached) = decode_cache(&bytes) {
                let _ = crate::disk_cache::write_atomic(&path, dir, &bytes);
                return Ok(cached);
            }
        }
        Ok(curves)
    }
}

/// Integrate the stationary CCSD responses on matched imaginary-frequency grids.
pub fn cc_dispersion_from_curves(a: &CcImagPolCurves, b: &CcImagPolCurves) -> Result<CcDispersion> {
    let positive = |x: &f64| x.is_finite() && *x > 0.;
    for atom in [a, b] {
        ensure!(
            positive(&atom.ground.ground_alpha0_eom_au)
                && positive(&atom.ground.ground_alpha0_ccsd_au),
            "expected positive finite static ground polarizabilities"
        );
    }
    let mut c6 = [0.0; 2];
    for ((out, a), b) in c6.iter_mut().zip(&a.quadratures).zip(&b.quadratures) {
        ensure!(
            !a.xi_nodes.is_empty()
                && a.xi_nodes == b.xi_nodes
                && a.weights_jac == b.weights_jac
                && a.weights_jac.len() == a.xi_nodes.len()
                && a.alpha_imag_au.len() == a.xi_nodes.len()
                && b.alpha_imag_au.len() == b.xi_nodes.len(),
            "CCSD dispersion requires non-empty matching quadrature grids and complete curves"
        );
        ensure!(
            a.xi_nodes.iter().all(|x| x.is_finite() && *x >= 0.)
                && a.weights_jac.iter().all(positive)
                && a.alpha_imag_au.iter().all(positive)
                && b.alpha_imag_au.iter().all(positive),
            "CCSD dispersion requires finite nonnegative frequencies, positive finite weights and polarizabilities"
        );
        let value = casimir_polder_integral(&a.weights_jac, &a.alpha_imag_au, &b.alpha_imag_au);
        ensure!(positive(&value), "expected a positive finite CCSD dispersion integral");
        *out = value;
    }
    let [coarse, nominal] = c6;
    let spread = (nominal - coarse).abs();
    ensure!(spread.is_finite(), "CCSD dispersion quadrature spread is non-finite");
    Ok(CcDispersion {
        atom1: a.ground,
        atom2: b.ground,
        c6_au: nominal,
        n_quad: a.quadratures[1].xi_nodes.len(),
        n_quad_coarse: a.quadratures[0].xi_nodes.len(),
        c6_coarse_au: coarse,
        quadrature_spread_au: spread,
    })
}

#[cfg(test)]
#[path = "../../unit_tests/dcb/cc/dispersion.rs"]
mod tests;
