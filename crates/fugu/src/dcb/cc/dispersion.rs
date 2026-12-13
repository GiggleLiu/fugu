//! Casimir–Polder dispersion of two spherical CCSD ground states.

use std::path::Path;

use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};

use super::{driver::closed_shell_reference, CcConfig, EeResponse};
use crate::dcb::sigma_inf::{casimir_polder_grid, casimir_polder_integral};
use crate::Method;

impl CcConfig {
    /// Basis preset for ground-state dispersion.
    pub fn for_ground_dispersion(z: u32, mass_number: Option<u32>, ion_charge: u32) -> Self {
        Self { z, mass_number, ion_charge, l_max: 4, n_fno: 12, ..Self::default() }
    }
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
        let inputs = serde_json::to_vec(&(env!("CARGO_PKG_VERSION"), cfg, NODE_COUNTS))?;
        let hash = crate::disk_cache::fnv1a(&inputs);
        let path = dir.join(format!("cc_imag_pol_v2_z{}_{hash:016x}.json", cfg.z));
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
