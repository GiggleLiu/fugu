//! Self-consistent four-component Dirac-Coulomb-Breit-QED solver (`V^N`, `V^{N-1}`, or `V^{N-2}`)
//! on the Shabaev DKB B-spline radial basis.

use std::collections::BTreeMap;

use crate::par::*;
use colmat::{Col, Mat, Scale};

use crate::angular::c_rel_exchange;
use crate::constants::{core_config_for_z_net, C_AU};
use crate::dcb::breit::{build_closed_shell_breit_exchange_fast, sms_nuclear_mass_me, BreitMode};
use crate::dcb::bspline::{
    kappa_from_lj, l_bar_from_kappa, BSplineGrid, BreitRetardationKernel, DiracSpinor,
    DkbChannelBasis, ExchangeWorkspace, SemiSepKernel,
};
use crate::dcb::nucleus::NuclearModel;
use crate::dcb::qed::{QedConfig, QedPotentialsOnGrid};
use crate::dcb::sms::{build_closed_shell_recoil_exchange, build_nms_channel_matrix, RecoilMode};
use crate::linalg::{matmul, matmul_tr_a, matmul_tr_b};

/// Configuration for the four-component Dirac-Coulomb-Breit-QED cavity solver.
#[derive(Debug, Clone)]
pub struct DcbConfig {
    /// Nuclear charge `Z`.
    pub z: u32,
    /// Asymptotic net core charge. Use zero for a neutral closed-shell reference,
    /// one for an alkali core, or two for a divalent atom’s doubly charged core.
    pub z_net: u32,
    /// Spherical nuclear charge model (two-parameter Fermi or point).
    pub nuclear: NuclearModel,
    /// Isotope mass in atomic mass units, including the electrons of the neutral atom.
    pub nuclear_mass_amu: f64,
    /// One- and two-body finite-nuclear-mass recoil.
    pub recoil_mode: RecoilMode,
    /// Include recoil in the relaxed core and frozen-core spectrum.
    pub recoil_in_scf: bool,
    /// Cavity radius `R` in Bohr radii (typically `45..60 a0`).
    pub r_max: f64,
    /// Number of sinh knot spans `M` (typically `44..60`).
    pub n_spans: usize,
    /// B-spline order `k` (`k >= l_max + 3`; default `8` for `l <= 5`, `9` for `l <= 6`).
    pub order_k: usize,
    /// Gauss-Legendre nodes per knot span (`>= order_k + 2`).
    pub n_gauss: usize,
    /// Maximum orbital angular momentum `l_max` to build complete DKB spectra for.
    pub l_max: usize,
    /// Static Breit interaction level (`None`, `GauntOnly`, `FullStaticBreit`).
    pub breit_mode: BreitMode,
    /// If `true`, iterate Breit self-consistently in core SCF (relaxed DFB);
    /// if `false`, keep Coulomb DF core and evaluate Breit perturbatively or in valence only.
    pub breit_in_scf: bool,
    /// Flambaum-Ginges / Ginges-Berengut QED radiative potential switches.
    pub qed: QedConfig,
    /// If `true`, include QED radiative potential inside core SCF (core relaxation);
    /// if `false`, evaluate QED on frozen DF orbitals.
    pub qed_in_scf: bool,
}

/// Resolve the neutral atomic mass in `u` from `atoms/nuclear.json` when available, else `A`.
pub(crate) fn resolved_nuclear_mass_amu(z: u32, mass_number_a: Option<u32>) -> f64 {
    let a = mass_number_a.unwrap_or_else(|| crate::dcb::nucleus::default_mass_number(z));
    crate::nuclear_data::NuclearData::get(z, a).map_or(a as f64, |r| r.mass_u.value)
}

impl DcbConfig {
    pub const COMMAND_L_MAX: usize = 4;
    pub const COMMAND_N_SPANS: usize = 32;
    pub const COMMAND_R_MAX: f64 = 45.0;
    pub const COMMAND_N_VIRT: usize = 20;
    pub const COMMAND_CORE_MIN_HA: f64 = -50.0;

    /// The radial basis used by the standard `dcb` command.
    pub fn set_command_basis(&mut self, r_max: f64, n_spans: usize, l_max: usize) {
        self.r_max = r_max;
        self.n_spans = n_spans;
        self.l_max = l_max;
        self.order_k = (l_max + 3).max(7);
        self.n_gauss = self.order_k + 2;
    }

    /// Standard production Tier-1 configuration (`Fermi nucleus + full static Breit + FG2005 QED`,
    /// fully relaxed in core SCF) for atomic number `z`, isotope `mass_number_a`, and net charge `z_net`.
    pub fn standard(z: u32, mass_number_a: Option<u32>, z_net: u32) -> Self {
        let nuclear = NuclearModel::standard_fermi(z, mass_number_a);
        let nuclear_mass_amu = resolved_nuclear_mass_amu(z, mass_number_a);
        Self {
            z,
            z_net,
            nuclear,
            nuclear_mass_amu,
            recoil_mode: RecoilMode::None,
            recoil_in_scf: false,
            r_max: 50.0,
            n_spans: 48,
            order_k: 8,
            n_gauss: 10,
            l_max: 5,
            breit_mode: BreitMode::FullStaticBreit,
            breit_in_scf: true,
            qed: QedConfig::default(),
            qed_in_scf: true,
        }
    }

    pub(crate) fn correlated_recoil(&self) -> (RecoilMode, f64) {
        if self.recoil_in_scf && self.recoil_mode != RecoilMode::None {
            assert!(
                self.nuclear_mass_amu.is_finite() && self.nuclear_mass_amu > 0.0,
                "recoil_mode {:?} requires finite positive nuclear_mass_amu, got {}",
                self.recoil_mode,
                self.nuclear_mass_amu
            );
            (self.recoil_mode, sms_nuclear_mass_me(self.nuclear_mass_amu, self.z))
        } else {
            (RecoilMode::None, 0.0)
        }
    }

    /// Pure Dirac-Coulomb configuration (Fermi nucleus, zero Breit, zero QED) for clean ablations.
    pub fn coulomb_only(z: u32, mass_number_a: Option<u32>, z_net: u32) -> Self {
        let mut cfg = Self::standard(z, mass_number_a, z_net);
        cfg.breit_mode = BreitMode::None;
        cfg.breit_in_scf = false;
        cfg.qed = QedConfig::none();
        cfg.qed_in_scf = false;
        cfg
    }
}

/// Complete converged four-component DKB Dirac-Fock atom (`V^{N-z_net}` core + complete
/// positive-energy no-pair electron spectrum in every channel `(kappa)` for `l <= l_max`).
#[derive(Debug, Clone)]
pub struct DiracFockAtom {
    pub cfg: DcbConfig,
    pub grid: BSplineGrid,
    /// Nuclear electrostatic potential `V_N(r)` on quadrature nodes.
    pub v_nuc: Vec<f64>,
    /// Converged direct Hartree potential `V_dir(r)` of the closed core.
    pub v_dir: Vec<f64>,
    /// Precomputed QED radiative potentials on `grid`.
    pub qed_grid: QedPotentialsOnGrid,
    /// Converged occupied closed-shell core spinors.
    pub core_orbitals: Vec<DiracSpinor>,
    /// DKB radial basis per Dirac `kappa`.
    pub bases: BTreeMap<i32, DkbChannelBasis>,
    /// Converged channel Fock matrices `F_kappa` in DKB basis per `kappa`.
    pub fock_mats: BTreeMap<i32, Mat<f64>>,
    /// Complete positive-energy electron spectrum (`E > -c^2`) per `kappa`
    /// (first `n_core(kappa)` entries are the occupied core orbitals, followed by virtual/valence states).
    pub spectrum: BTreeMap<i32, Vec<DiracSpinor>>,
    /// Precomputed exact weighted Coulomb kernels `G_w[k]` (`n_quad x n_quad`) for `k = 0..=k_max`.
    pub g_w: Vec<Mat<f64>>,
    /// Precomputed exact weighted Breit retardation kernels `B_w[k]` (populated when Breit enabled).
    pub b_w: Vec<Mat<f64>>,
    /// Precomputed `O(N_q)` semi-separable Coulomb kernels for fast banded exchange assembly.
    coul_ss: Vec<SemiSepKernel>,
    /// Precomputed `O(N_q)` semi-separable Breit retardation kernels (when Breit enabled).
    breit_ss: Vec<BreitRetardationKernel>,
    /// Number of occupied core shells in each `kappa` channel.
    pub n_core_by_kappa: BTreeMap<i32, usize>,
    /// Whether the closed-shell core SCF converged within tolerance.
    pub scf_converged: bool,
    /// Number of SCF iterations performed (`0` for bare-nucleus `n_core == 0`).
    pub scf_iterations: usize,
    /// Final relative direct-potential residual `max_q |V_dir_new - V_dir| / (1 + |V_dir_new|)`.
    pub scf_final_dv: f64,
}

/// Valid closed-shell core electron counts supported by the frozen-core `V^{N-z_net}` DCB solver.
pub const VALID_CLOSED_CORE_ELECTRONS: &[u32] = &[0, 2, 10, 18, 28, 36, 46, 54, 68, 78, 86];

/// Allowed configurations for a neutral `V^N` reference.
const VALID_NEUTRAL_ELECTRONS: &[u32] =
    &[2, 4, 10, 12, 18, 20, 28, 30, 36, 38, 46, 48, 54, 56, 68, 70, 78, 80, 86, 88];

/// Validate that `(z, z_net)` defines a closed-shell reference (`n_core = z - z_net`) and return
/// its occupied Dirac subshells `(n, l, j, kappa)`.
pub fn validate_closed_core(z: u32, z_net: u32) -> Result<Vec<(usize, usize, f64, i32)>, String> {
    if z == 0 {
        return Err("nuclear charge Z must be >= 1".to_string());
    }
    if z < z_net {
        return Err(format!(
            "nuclear charge Z={z} is smaller than Z_net={z_net} (ion_charge={})",
            i64::from(z_net) - 1
        ));
    }
    let n_core = z - z_net;
    if z_net == 0 && !VALID_NEUTRAL_ELECTRONS.contains(&n_core) {
        return Err(format!(
            "Z={z} is not a supported neutral closed-shell reference (supported counts: {VALID_NEUTRAL_ELECTRONS:?})"
        ));
    }
    if z_net != 0 && !VALID_CLOSED_CORE_ELECTRONS.contains(&n_core) {
        let mut msg = format!(
            "Z={z} with Z_net={z_net} (ion_charge={}) leaves {n_core} core electrons, which is not a supported closed-shell core (supported core electron counts: {VALID_CLOSED_CORE_ELECTRONS:?})",
            i64::from(z_net) - 1
        );
        if n_core > 0 && VALID_CLOSED_CORE_ELECTRONS.contains(&(n_core - 1)) {
            msg.push_str(&format!(
                "; try --ion-charge {} for a closed {}-electron core",
                z_net,
                n_core - 1
            ));
        }
        return Err(msg);
    }
    let subshells = closed_core_subshells(z, z_net);
    let cap: u32 = subshells.iter().map(|&(_, _, j, _)| (2.0 * j + 1.0).round() as u32).sum();
    if cap != n_core {
        return Err(format!(
            "internal core-shell count mismatch for Z={z}, Z_net={z_net}: expected {n_core} core electrons, built {cap}"
        ));
    }
    Ok(subshells)
}

/// Enumerate all occupied closed-shell Dirac subshells `(n, l, j, kappa)` for `(z, z_net)`.
pub fn closed_core_subshells(z: u32, z_net: u32) -> Vec<(usize, usize, f64, i32)> {
    let mut out = Vec::new();
    for (n, l) in core_config_for_z_net(z, z_net) {
        if l == 0 {
            out.push((n, 0, 0.5, -1));
        } else {
            out.push((n, l, l as f64 - 0.5, l as i32));
            out.push((n, l, l as f64 + 0.5, -((l + 1) as i32)));
        }
    }
    out
}

/// Enumerate all Dirac `kappa` values for `0 <= l <= l_max`.
pub fn all_kappas_up_to_l(l_max: usize) -> Vec<i32> {
    let mut kappas = Vec::with_capacity(2 * l_max + 1);
    kappas.push(-1);
    for l in 1..=l_max {
        kappas.push(l as i32);
        kappas.push(-((l + 1) as i32));
    }
    kappas
}

/// Assemble the exact four-component Coulomb Fock exchange matrix `K_ex` in the DKB basis
/// of channel `basis` using exact `O(N_q)` semi-separable Coulomb operators (`coul_ss`)
/// over compact B-spline span support (`span_active_cols`).
pub fn build_coulomb_exchange_4c_fast(
    grid: &BSplineGrid,
    basis: &DkbChannelBasis,
    core_orbitals: &[DiracSpinor],
    coul_ss: &[SemiSepKernel],
) -> Mat<f64> {
    let n = basis.n_dim;
    if core_orbitals.is_empty() {
        return Mat::<f64>::zeros(n, n);
    }
    let ng = grid.n_gauss;
    let act_cols = &basis.span_active_cols;
    let mut out_rm = vec![0.0_f64; n * n];
    let mut work = ExchangeWorkspace::new(n, act_cols, &mut out_rm);
    let mut r_blocks: Vec<_> = act_cols.iter().map(|a| vec![0.0; a.len() * ng]).collect();

    for orb in core_orbitals {
        let lc = orb.l;
        let jc = orb.j;
        let k_lo = basis.l.abs_diff(lc);
        let k_hi = (basis.l + lc).min(coul_ss.len() - 1);

        for (e, act) in act_cols.iter().enumerate() {
            let base = e * ng;
            let blk = &mut r_blocks[e];
            for (loc, &col) in act.iter().enumerate() {
                let pc = &basis.p_col[col][base..base + ng];
                let qc = &basis.q_col[col][base..base + ng];
                let off = loc * ng;
                for q in 0..ng {
                    let iq = base + q;
                    blk[off + q] = pc[q] * orb.p[iq] + qc[q] * orb.q[iq];
                }
            }
        }

        let mut k = k_lo;
        while k <= k_hi {
            let ck = c_rel_exchange(basis.l, basis.j, lc, jc, k);
            if ck > 1.0e-15 {
                coul_ss[k].add(&mut work, &r_blocks, &r_blocks, -ck);
            }
            k += 2;
        }
    }
    Mat::from_fn(n, n, |i, j| out_rm[i * n + j])
}

/// Assemble the exact four-component Coulomb Fock exchange matrix `K_ex` in the DKB basis
/// of channel `basis` using precomputed weighted Coulomb kernels `g_w[k]` via GEMM:
/// `(K_ex)_{i j} = -sum_{c, k} c_ex(kappa_v, kappa_c, k) * (R_c^T G_w[k] R_c)_{i j}`.
pub fn build_coulomb_exchange_4c_kernels(
    basis: &DkbChannelBasis,
    core_orbitals: &[DiracSpinor],
    g_w: &[Mat<f64>],
) -> Mat<f64> {
    let n = basis.n_dim;
    let mut k_mat = Mat::<f64>::zeros(n, n);
    if core_orbitals.is_empty() {
        return k_mat;
    }
    let nq = basis.p_col[0].len();

    for orb in core_orbitals {
        let lc = orb.l;
        let jc = orb.j;
        let k_lo = basis.l.abs_diff(lc);
        let k_hi = (basis.l + lc).min(g_w.len() - 1);

        let mut r_mat = Mat::<f64>::zeros(nq, n);
        for col in 0..n {
            let pc = &basis.p_col[col];
            let qc = &basis.q_col[col];
            for iq in 0..nq {
                r_mat[(iq, col)] = pc[iq] * orb.p[iq] + qc[iq] * orb.q[iq];
            }
        }

        let mut k = k_lo;
        while k <= k_hi {
            let ck = c_rel_exchange(basis.l, basis.j, lc, jc, k);
            if ck > 1.0e-15 {
                let phi = crate::linalg::matmul(&g_w[k], &r_mat);
                crate::linalg::matmul_tr_a_add(&mut k_mat, -ck, &r_mat, &phi);
            }
            k += 2;
        }
    }
    k_mat
}

/// Recoil is defined on the no-pair space. The quadratic kinetic term would
/// lift sufficiently high-momentum negative-energy states into the electron
/// spectrum if added to the full Dirac matrix before projecting.
fn add_no_pair_recoil(basis: &DkbChannelBasis, fock: &mut Mat<f64>, recoil: &Mat<f64>) {
    let (energies, coeffs) = basis.solve_eigen(fock);
    let first = energies.partition_point(|&energy| energy <= -C_AU * C_AU);
    let electron = coeffs.submatrix(0, first, coeffs.nrows(), coeffs.ncols() - first).to_owned();
    let electronic_recoil = matmul_tr_a(&electron, &matmul(recoil, &electron));
    let dual = matmul(&basis.overlap, &electron);
    *fock += matmul_tr_b(&matmul(&dual, &electronic_recoil), &dual);
}

impl DiracFockAtom {
    /// Solve the self-consistent four-component frozen-core Dirac-Coulomb-Breit-QED equations
    /// and construct complete positive-energy no-pair spectra for all `l <= cfg.l_max`.
    pub fn solve(cfg: DcbConfig) -> Self {
        let first_knot = (0.3 * cfg.nuclear.radius_scale_bohr()).clamp(1.0e-6, 1.0e-3);
        let grid =
            BSplineGrid::new_sinh(cfg.r_max, cfg.n_spans, cfg.order_k, cfg.n_gauss, first_knot);
        Self::solve_on_grid(cfg, grid)
    }

    /// Solve on a caller-supplied `BSplineGrid` (useful for grid-convergence studies).
    pub fn solve_on_grid(cfg: DcbConfig, grid: BSplineGrid) -> Self {
        Self::solve_on_grid_with_sms(cfg, grid, 0.0)
    }

    /// Signed finite-field coupling for the mass-polarization derivative.
    /// Include exchange in both the relaxed core and final valence operator.
    #[doc(hidden)]
    pub fn solve_on_grid_with_sms(cfg: DcbConfig, grid: BSplineGrid, lambda: f64) -> Self {
        Self::solve_on_grid_inner(cfg, grid, lambda, None)
    }

    /// Signed finite-field coupling `lambda = 1 / M_nuc_me` for full nuclear recoil (`NMS + SMS`)
    /// under `mode` (supports negative `lambda` for central finite-field mass-shift derivatives).
    #[doc(hidden)]
    pub fn solve_on_grid_with_recoil(
        cfg: DcbConfig,
        grid: BSplineGrid,
        mode: RecoilMode,
        lambda: f64,
    ) -> Self {
        Self::solve_on_grid_inner(cfg, grid, 0.0, Some((mode, lambda)))
    }

    fn solve_on_grid_inner(
        cfg: DcbConfig,
        grid: BSplineGrid,
        lambda: f64,
        signed_recoil: Option<(RecoilMode, f64)>,
    ) -> Self {
        assert!(
            !(cfg.recoil_in_scf && cfg.recoil_mode != RecoilMode::None && lambda != 0.0),
            "cannot combine recoil_in_scf with explicit finite-field SMS lambda"
        );
        assert!(
            !(cfg.recoil_in_scf
                && cfg.recoil_mode != RecoilMode::None
                && signed_recoil.is_some_and(|(m, l)| m != RecoilMode::None && l != 0.0)),
            "cannot combine recoil_in_scf with explicit finite-field signed recoil"
        );
        let (recoil_mode, recoil_lambda) = match signed_recoil {
            Some((mode, lam)) => (mode, lam),
            None => {
                let (m, mass) = cfg.correlated_recoil();
                let lam = if m == RecoilMode::None || mass <= 0.0 { 0.0 } else { 1.0 / mass };
                (m, lam)
            }
        };
        let subshells = validate_closed_core(cfg.z, cfg.z_net)
            .unwrap_or_else(|e| panic!("invalid DiracFockAtom configuration: {e}"));
        let v_nuc = cfg.nuclear.potential_on_grid(cfg.z, &grid.r);
        let qed_grid = QedPotentialsOnGrid::build(cfg.z, cfg.nuclear, cfg.qed, &grid);

        let max_core_l = subshells.iter().map(|&(_, l, _, _)| l).max().unwrap_or(0);
        let l_max_eff = cfg.l_max.max(max_core_l);
        let all_kappas = all_kappas_up_to_l(l_max_eff);

        // Precompute exact weighted Coulomb kernels G_w[k], Breit retardation B_w[k],
        // and O(N_q) semi-separable operators in parallel.
        let k_max_coul = 2 * l_max_eff;
        let k_max_breit = (l_max_eff + 1) + (max_core_l + 1);
        let k_max_g = k_max_coul.max(k_max_breit);
        let g_w: Vec<Mat<f64>> =
            (0..=k_max_g).into_par_iter().map(|k| grid.weighted_coulomb_kernel(k)).collect();
        let b_w: Vec<Mat<f64>> = if cfg.breit_mode == BreitMode::FullStaticBreit {
            (0..=k_max_breit)
                .into_par_iter()
                .map(|k| grid.weighted_breit_retardation_kernel(k))
                .collect()
        } else {
            Vec::new()
        };
        let coul_ss: Vec<SemiSepKernel> =
            (0..=k_max_g).into_par_iter().map(|k| SemiSepKernel::coulomb(&grid, k)).collect();
        let breit_ss: Vec<BreitRetardationKernel> = if cfg.breit_mode == BreitMode::FullStaticBreit
        {
            (0..=k_max_breit)
                .into_par_iter()
                .map(|k| BreitRetardationKernel::new(&grid, k))
                .collect()
        } else {
            Vec::new()
        };

        // Build all DKB channel bases in parallel
        let bases_vec: Vec<(i32, DkbChannelBasis)> =
            all_kappas.par_iter().map(|&kap| (kap, DkbChannelBasis::build(&grid, kap))).collect();
        let bases: BTreeMap<i32, DkbChannelBasis> = bases_vec.into_iter().collect();

        // Precompute static per-channel one-body matrices: H_free + V_nuc (+ V_QED if qed_in_scf)
        let h1_by_kap: BTreeMap<i32, Mat<f64>> = all_kappas
            .par_iter()
            .map(|&kap| {
                let bas = &bases[&kap];
                let mut h1 = &bas.h_free + bas.build_local_potential(&grid, &v_nuc);
                if cfg.qed_in_scf && cfg.qed.any_enabled() {
                    h1 += qed_grid.build_channel_matrix(&grid, bas);
                }
                (kap, h1)
            })
            .collect();

        let nms_by_kap: BTreeMap<i32, Mat<f64>> =
            if recoil_mode == RecoilMode::None || recoil_lambda == 0.0 {
                BTreeMap::new()
            } else {
                all_kappas
                    .par_iter()
                    .map(|&kap| {
                        let nms = super::sms::build_nms_channel_matrix_with_lambda(
                            &grid,
                            &bases[&kap],
                            cfg.z,
                            recoil_lambda,
                            recoil_mode,
                        );
                        (kap, nms)
                    })
                    .collect()
            };
        let add_recoil = |kap: i32, core: &[DiracSpinor], fock: &mut Mat<f64>| {
            if let Some(nms) = nms_by_kap.get(&kap) {
                let basis = &bases[&kap];
                let recoil = nms
                    + super::sms::build_closed_shell_recoil_exchange_with_lambda(
                        &grid,
                        basis,
                        core,
                        cfg.z,
                        recoil_lambda,
                        recoil_mode,
                    );
                add_no_pair_recoil(basis, fock, &recoil);
            }
        };

        // Group occupied core shells by kappa
        let mut core_by_kap: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
        for &(nc, _, _, kap) in &subshells {
            core_by_kap.entry(kap).or_default().push(nc);
        }
        for v in core_by_kap.values_mut() {
            v.sort_unstable();
        }
        let mut n_core_by_kappa: BTreeMap<i32, usize> = BTreeMap::new();
        for &kap in &all_kappas {
            n_core_by_kappa.insert(kap, core_by_kap.get(&kap).map_or(0, Vec::len));
        }

        let nq = grid.n_quad();
        let n_core_e = cfg.z.saturating_sub(cfg.z_net) as f64;

        // Smooth Thomas-Fermi screened initial guess for V_dir(r)
        let mut v_dir: Vec<f64> = if n_core_e > 0.0 {
            let eta_tf = 1.15 * n_core_e.powf(1.0 / 3.0);
            grid.r.iter().map(|&r| (n_core_e / r) * (1.0 - (-eta_tf * r).exp())).collect()
        } else {
            vec![0.0; nq]
        };

        let mut core_orbitals: Vec<DiracSpinor> = Vec::new();
        let core_kappas: Vec<i32> = core_by_kap.keys().copied().collect();
        let mut scf_converged = core_kappas.is_empty();
        let mut scf_iterations = 0usize;
        let mut scf_final_dv = 0.0_f64;

        if !core_kappas.is_empty() {
            // Exact Two-Stage Fock-Matrix Pulay DIIS (Pulay 1980) for the fixed-point map
            // `H -> core(H) -> T(H) = H_1 + V_dir[core(H)] + K_coul[core(H)] + K_breit[core(H)]`:
            //   Stage 1: converge Coulomb (+ QED) core (`< 1e-6`) with zero Breit GEMMs (~8-12 iters).
            //   Stage 2 (if `breit_in_scf`): activate full self-consistent Breit exchange and
            //            converge the coupled DFB core to `< 1e-10` in ~3-5 iterations.
            let need_breit = cfg.breit_in_scf && cfg.breit_mode != BreitMode::None;
            let mut breit_active = false;
            let mut breit_iters = 0usize;
            let max_iters = 100usize;
            let diis_max = 6usize;
            let mut h_prev: Vec<Mat<f64>> = Vec::new();
            let mut diis_h: Vec<Vec<Mat<f64>>> = Vec::with_capacity(diis_max);
            let mut diis_r: Vec<Vec<Mat<f64>>> = Vec::with_capacity(diis_max);

            for iter in 0..max_iters {
                scf_iterations = iter + 1;
                if breit_active {
                    breit_iters += 1;
                }

                // Assemble `T(H_{k-1})` for every occupied core channel in parallel
                let h_raw: Vec<Mat<f64>> = core_kappas
                    .par_iter()
                    .map(|&kap| {
                        let bas = &bases[&kap];
                        let mut h = &h1_by_kap[&kap] + bas.build_local_potential(&grid, &v_dir);
                        if !core_orbitals.is_empty() {
                            h += build_coulomb_exchange_4c_fast(
                                &grid,
                                bas,
                                &core_orbitals,
                                &coul_ss,
                            );
                            if lambda != 0.0 {
                                h += super::sms::build_closed_shell_sms_exchange(
                                    &grid,
                                    bas,
                                    &core_orbitals,
                                    lambda,
                                );
                            }
                            if breit_active {
                                h += build_closed_shell_breit_exchange_fast(
                                    &grid,
                                    bas,
                                    &core_orbitals,
                                    &coul_ss,
                                    &breit_ss,
                                    cfg.breit_mode,
                                );
                            }
                        }
                        add_recoil(kap, &core_orbitals, &mut h);
                        h
                    })
                    .collect();

                // Choose next Fock matrices `h_next` to diagonalize via Fock-matrix Pulay DIIS
                let h_next: Vec<Mat<f64>> = if h_prev.is_empty() {
                    // First iteration (Thomas-Fermi initial guess) or first step of Stage 2 Breit
                    h_raw.clone()
                } else {
                    let r_curr: Vec<Mat<f64>> =
                        h_raw.iter().zip(&h_prev).map(|(hn, hp)| hn - hp).collect();
                    if diis_h.len() >= diis_max {
                        diis_h.remove(0);
                        diis_r.remove(0);
                    }
                    diis_h.push(h_raw.clone());
                    diis_r.push(r_curr);

                    let m = diis_h.len();
                    let mut extrapolated: Option<Vec<Mat<f64>>> = None;
                    if m >= 2 {
                        let mut b_mat = Mat::<f64>::zeros(m + 1, m + 1);
                        let mut rhs = Col::<f64>::zeros(m + 1);
                        for i in 0..m {
                            for j in i..m {
                                let mut dot = 0.0;
                                for (ri_mat, rj_mat) in diis_r[i].iter().zip(&diis_r[j]) {
                                    for col in 0..ri_mat.ncols() {
                                        for (&a, &b) in
                                            crate::linalg::mat_col_as_slice(ri_mat, col).iter().zip(
                                                crate::linalg::mat_col_as_slice(rj_mat, col).iter(),
                                            )
                                        {
                                            dot += a * b;
                                        }
                                    }
                                }
                                b_mat[(i, j)] = dot;
                                b_mat[(j, i)] = dot;
                            }
                            b_mat[(i, m)] = -1.0;
                            b_mat[(m, i)] = -1.0;
                        }
                        rhs[m] = -1.0;
                        if let Some(sol) = crate::linalg::lu_solve_vec(&b_mat, &rhs) {
                            let max_c = crate::linalg::col_as_slice(&sol)[..m]
                                .iter()
                                .copied()
                                .map(f64::abs)
                                .fold(0.0_f64, f64::max);
                            if max_c.is_finite() && max_c < 25.0 {
                                let mut out: Vec<Mat<f64>> = core_kappas
                                    .iter()
                                    .enumerate()
                                    .map(|(c, _)| {
                                        let ncols = h_raw[c].ncols();
                                        let mut acc = Mat::<f64>::zeros(h_raw[c].nrows(), ncols);
                                        for i in 0..m {
                                            let ci = sol[i];
                                            for col in 0..ncols {
                                                let src = crate::linalg::mat_col_as_slice(
                                                    &diis_h[i][c],
                                                    col,
                                                );
                                                let dst = crate::linalg::mat_col_as_slice_mut(
                                                    &mut acc, col,
                                                );
                                                for (d, &s) in dst.iter_mut().zip(src.iter()) {
                                                    *d += ci * s;
                                                }
                                            }
                                        }
                                        acc
                                    })
                                    .collect();
                                // Symmetrize floating-point rounding
                                for mat in &mut out {
                                    *mat = crate::linalg::symmetrize(mat);
                                }
                                extrapolated = Some(out);
                            }
                        }
                    }
                    extrapolated.unwrap_or_else(|| {
                        // Safe 50/50 damped fallback on warmup step (`m == 1`) or singular B
                        h_raw
                            .iter()
                            .zip(&h_prev)
                            .map(|(hn, hp)| Scale(0.5) * hp + Scale(0.5) * hn)
                            .collect()
                    })
                };

                // Diagonalize `h_next` across all core channels in parallel
                let solved: Vec<(i32, Vec<DiracSpinor>)> = core_kappas
                    .par_iter()
                    .enumerate()
                    .map(|(c, &kap)| {
                        let bas = &bases[&kap];
                        let (evals, evecs) = bas.solve_eigen(&h_next[c]);
                        let elec = bas.extract_electron_spectrum(&evals, &evecs);
                        let n_occ = core_by_kap[&kap].len();
                        (kap, elec.into_iter().take(n_occ).collect())
                    })
                    .collect();

                let mut next_core = Vec::with_capacity(subshells.len());
                let mut rho = vec![0.0; nq];
                let mut max_de = 0.0_f64;
                for (_, orbs) in solved {
                    for orb in orbs {
                        let occ = 2.0 * orb.j + 1.0;
                        for (iq, slot) in rho.iter_mut().enumerate() {
                            *slot += occ * (orb.p[iq] * orb.p[iq] + orb.q[iq] * orb.q[iq]);
                        }
                        if let Some(prev) =
                            core_orbitals.iter().find(|o| o.n == orb.n && o.kappa == orb.kappa)
                        {
                            let rel_de = (orb.energy_au - prev.energy_au).abs()
                                / (1.0 + orb.energy_au.abs());
                            max_de = max_de.max(rel_de);
                        } else {
                            max_de = 1.0;
                        }
                        next_core.push(orb);
                    }
                }

                let v_dir_new = grid.coulomb_potential_l(0, &rho);
                let mut max_dv = 0.0_f64;
                for iq in 0..nq {
                    let rel_diff = (v_dir_new[iq] - v_dir[iq]).abs() / (1.0 + v_dir_new[iq].abs());
                    max_dv = max_dv.max(rel_diff);
                }
                scf_final_dv = max_dv;
                v_dir = v_dir_new;
                core_orbitals = next_core;
                h_prev = h_next;

                // Activate Stage 2 Breit once Coulomb core is well-converged (`< 1e-6`)
                if need_breit && !breit_active && iter >= 3 && max_dv < 1.0e-6 && max_de < 1.0e-6 {
                    breit_active = true;
                    h_prev.clear();
                    diis_h.clear();
                    diis_r.clear();
                    continue;
                }

                let breit_ready = !need_breit || (breit_active && breit_iters >= 2);
                if iter >= 3 && breit_ready && max_dv < 1.0e-10 && max_de < 1.0e-10 {
                    scf_converged = true;
                    break;
                }
            }
        }

        // Final frozen-core diagonalization across all channels `kappa` (`l <= l_max_eff`)
        let final_channels: Vec<(i32, Mat<f64>, Vec<DiracSpinor>)> = all_kappas
            .par_iter()
            .map(|&kap| {
                let bas = &bases[&kap];
                let mut h = &h1_by_kap[&kap] + bas.build_local_potential(&grid, &v_dir);
                if !core_orbitals.is_empty() {
                    h += build_coulomb_exchange_4c_fast(&grid, bas, &core_orbitals, &coul_ss);
                    if lambda != 0.0 {
                        h += super::sms::build_closed_shell_sms_exchange(
                            &grid,
                            bas,
                            &core_orbitals,
                            lambda,
                        );
                    }
                    if cfg.breit_in_scf && cfg.breit_mode != BreitMode::None {
                        h += build_closed_shell_breit_exchange_fast(
                            &grid,
                            bas,
                            &core_orbitals,
                            &coul_ss,
                            &breit_ss,
                            cfg.breit_mode,
                        );
                    }
                }
                add_recoil(kap, &core_orbitals, &mut h);
                let (evals, evecs) = bas.solve_eigen(&h);
                let elec = bas.extract_electron_spectrum(&evals, &evecs);
                (kap, h, elec)
            })
            .collect();

        let mut fock_mats = BTreeMap::new();
        let mut spectrum = BTreeMap::new();
        for (kap, h, elec) in final_channels {
            fock_mats.insert(kap, h);
            spectrum.insert(kap, elec);
        }

        Self {
            cfg,
            grid,
            v_nuc,
            v_dir,
            qed_grid,
            core_orbitals,
            bases,
            fock_mats,
            spectrum,
            g_w,
            b_w,
            coul_ss,
            breit_ss,
            n_core_by_kappa,
            scf_converged,
            scf_iterations,
            scf_final_dv,
        }
    }

    /// Build the unconstrained relativistic Dirac-Bloch Fock matrix `H_Bloch = H_0 + L_D(0) + V_HF + V_Breit + V_QED`
    /// on `[0, r_0 = self.grid.r_max]` for channel `kappa`, returning `(basis_bloch, h_bloch, u_r0)`
    /// where `u_r0[col] = P_col(r_0)`.
    ///
    /// Solving `(H_Bloch - E S) x = u_r0` directly yields the exact relativistic R-matrix
    /// `R_rel(E) = P(r_0) / (2 c Q(r_0)) = 0.5 * u_r0^T x` at arbitrary energy `E` (including
    /// directly at threshold `E -> 0`) with zero Buttle correction and zero wall squeezing.
    pub fn build_bloch_fock_channel(&self, kappa: i32) -> (DkbChannelBasis, Mat<f64>, Vec<f64>) {
        let (bas, u_r0) = DkbChannelBasis::build_bloch(&self.grid, kappa);
        let mut h = &bas.h_free
            + bas.build_local_potential(&self.grid, &self.v_nuc)
            + bas.build_local_potential(&self.grid, &self.v_dir);
        h += self.qed_grid.build_channel_matrix(&self.grid, &bas);
        if !self.core_orbitals.is_empty() {
            h += build_coulomb_exchange_4c_fast(
                &self.grid,
                &bas,
                &self.core_orbitals,
                &self.coul_ss,
            );
            if self.cfg.breit_in_scf && self.cfg.breit_mode != BreitMode::None {
                h += build_closed_shell_breit_exchange_fast(
                    &self.grid,
                    &bas,
                    &self.core_orbitals,
                    &self.coul_ss,
                    &self.breit_ss,
                    self.cfg.breit_mode,
                );
            }
        }
        let (mode, mass) = self.correlated_recoil();
        if mode != RecoilMode::None {
            let mut recoil = build_nms_channel_matrix(&self.grid, &bas, self.cfg.z, mass, mode);
            recoil += build_closed_shell_recoil_exchange(
                &self.grid,
                &bas,
                &self.core_orbitals,
                self.cfg.z,
                mass,
                mode,
            );
            add_no_pair_recoil(&bas, &mut h, &recoil);
        }
        let h_sym = crate::linalg::symmetrize(&h);
        (bas, h_sym, u_r0)
    }

    /// Return a clone of `self` whose channel bases, Fock matrices, and positive-energy electron
    /// spectra use the unconstrained symmetric relativistic Dirac-Bloch basis on
    /// `[0, r_0 = self.grid.r_max]`, together with each channel's boundary amplitude vector
    /// `u_r0[col] = P_col(r_0)`.
    ///
    /// Core orbitals (which vanish at `r_0` to `< 1e-7`) remain unchanged, while every virtual
    /// orbital in `spectrum` becomes an exact positive-energy eigenstate of `H_Bloch`, allowing
    /// `SigmaInfEngine` to evaluate `<phi_i^{Bloch} | Sigma^(inf)(E) | phi_j^{Bloch}>` directly.
    pub fn to_bloch_basis(&self) -> (Self, BTreeMap<i32, Vec<f64>>) {
        type BlochChannelEntry = (i32, DkbChannelBasis, Mat<f64>, Vec<DiracSpinor>, Vec<f64>);
        let kappas: Vec<i32> = self.bases.keys().copied().collect();
        let built: Vec<BlochChannelEntry> = kappas
            .par_iter()
            .map(|&kap| {
                let (bas, h, u_r0) = self.build_bloch_fock_channel(kap);
                let (evals, evecs) = bas.solve_eigen(&h);
                let elec = bas.extract_electron_spectrum(&evals, &evecs);
                (kap, bas, h, elec, u_r0)
            })
            .collect();

        let mut out = self.clone();
        out.bases.clear();
        out.fock_mats.clear();
        out.spectrum.clear();
        let mut u_map = BTreeMap::new();
        for (kap, bas, h, elec, u_r0) in built {
            out.bases.insert(kap, bas);
            out.fock_mats.insert(kap, h);
            out.spectrum.insert(kap, elec);
            u_map.insert(kap, u_r0);
        }
        (out, u_map)
    }

    /// Look up a specific bound or virtual electron spinor `(n, l, j)`.
    pub fn orbital(&self, n: usize, l: usize, j: f64) -> Option<&DiracSpinor> {
        let kap = kappa_from_lj(l, j);
        self.spectrum.get(&kap)?.iter().find(|o| o.n == n)
    }

    /// Return the lowest valence orbital `(n_val, l, j)` above the frozen core in channel `(l, j)`.
    pub fn lowest_valence(&self, l: usize, j: f64) -> Option<&DiracSpinor> {
        let kap = kappa_from_lj(l, j);
        let n_core = *self.n_core_by_kappa.get(&kap)?;
        self.spectrum.get(&kap)?.get(n_core)
    }

    /// First-order (frozen-orbital) static Breit shift `<v | F_B | v>` in Hartrees for `v`.
    pub fn frozen_breit_shift_au(&self, v: &DiracSpinor, mode: BreitMode) -> f64 {
        let bas = &self.bases[&v.kappa];
        let max_l = self
            .core_orbitals
            .iter()
            .map(|o| o.l.max(l_bar_from_kappa(o.kappa)))
            .max()
            .unwrap_or(0)
            + bas.l.max(l_bar_from_kappa(bas.kappa));
        let breit_local: Vec<BreitRetardationKernel>;
        let breit_ref: &[BreitRetardationKernel] =
            if mode == BreitMode::FullStaticBreit && self.breit_ss.len() > max_l {
                &self.breit_ss
            } else if mode == BreitMode::FullStaticBreit {
                breit_local = (0..=max_l)
                    .into_par_iter()
                    .map(|l| BreitRetardationKernel::new(&self.grid, l))
                    .collect();
                &breit_local
            } else {
                &[]
            };
        let coul_local: Vec<SemiSepKernel>;
        let coul_ref: &[SemiSepKernel] = if self.coul_ss.len() > max_l {
            &self.coul_ss
        } else {
            coul_local = (0..=max_l)
                .into_par_iter()
                .map(|l| SemiSepKernel::coulomb(&self.grid, l))
                .collect();
            &coul_local
        };
        let fb = build_closed_shell_breit_exchange_fast(
            &self.grid,
            bas,
            &self.core_orbitals,
            coul_ref,
            breit_ref,
            mode,
        );
        let c = crate::linalg::col_from_slice(&v.coeffs);
        crate::linalg::dot(c.as_ref(), crate::linalg::matvec(&fb, &c).as_ref())
    }

    /// First-order (frozen-orbital) QED shift `<v | V_QED | v>` in Hartrees for `v`
    /// under any `QedConfig`.
    pub fn frozen_qed_shift_au(&self, v: &DiracSpinor, qed_cfg: QedConfig) -> f64 {
        let bas = &self.bases[&v.kappa];
        let qg = QedPotentialsOnGrid::build(self.cfg.z, self.cfg.nuclear, qed_cfg, &self.grid);
        let hq = qg.build_channel_matrix(&self.grid, bas);
        let c = crate::linalg::col_from_slice(&v.coeffs);
        crate::linalg::dot(c.as_ref(), crate::linalg::matvec(&hq, &c).as_ref())
    }

    /// Exact four-component length-form radial dipole integral:
    /// `R_E1(a, b) = int_0^R r (P_a(r) P_b(r) + Q_a(r) Q_b(r)) dr`.
    pub fn radial_dipole_4c(&self, a: &DiracSpinor, b: &DiracSpinor) -> f64 {
        let nq = self.grid.n_quad();
        let mut acc = 0.0;
        for iq in 0..nq {
            acc += self.grid.w[iq] * self.grid.r[iq] * (a.p[iq] * b.p[iq] + a.q[iq] * b.q[iq]);
        }
        acc
    }

    /// Exact four-component reduced electric-dipole matrix element `<a || r C^(1) || b>` (`e a0`).
    pub fn reduced_e1_df(&self, a: &DiracSpinor, b: &DiracSpinor) -> f64 {
        let c1 = crate::angular::ck_j(a.l, a.j, b.l, b.j, 1);
        if c1.abs() < 1.0e-15 {
            return 0.0;
        }
        c1 * self.radial_dipole_4c(a, b)
    }

    /// Signed spectral factors of half the weighted static Breit retardation kernel.
    ///
    /// Uses `L^2(dr)` scale-invariant congruence scaling `d_i = sqrt(w_i) * r_i` so `K = D S D`
    /// preserves Gauss-Legendre element weights while keeping `S_ii ~ (w_i / r_i) B_k(1) = O(h)`
    /// across the full logarithmic radial grid (instead of spanning `r^3 ~ 10^20`).
    pub fn breit_retardation_low_rank_factors(
        &self,
        k_max: usize,
        rank_tol: f64,
    ) -> Vec<(Mat<f64>, Mat<f64>)> {
        let nq = self.grid.n_quad();
        let scale: Vec<f64> = (0..nq).map(|i| self.grid.w[i].sqrt() * self.grid.r[i]).collect();
        (0..=k_max)
            .into_par_iter()
            .map(|k| {
                let mut scaled = if let Some(kernel) = self.b_w.get(k) {
                    Mat::from_fn(nq, nq, |i, j| kernel[(i, j)] / (scale[i] * scale[j]))
                } else {
                    let kernel = self.grid.weighted_breit_retardation_kernel(k);
                    Mat::from_fn(nq, nq, |i, j| kernel[(i, j)] / (scale[i] * scale[j]))
                };
                crate::linalg::symmetrize_in_place(&mut scaled);
                let (eig, vecs) = crate::linalg::symmetric_eigen_presym(&scaled);
                drop(scaled);
                let cutoff = eig.iter().map(|x| x.abs()).fold(0.0_f64, f64::max) * rank_tol;
                let factors = |sign: f64| {
                    let kept: Vec<_> =
                        eig.iter().enumerate().filter(|&(_, &x)| sign * x > cutoff).collect();
                    Mat::from_fn(nq, kept.len(), |row, col| {
                        let (i, &x) = kept[col];
                        scale[row] * vecs[(row, i)] * (0.5 * x.abs()).sqrt()
                    })
                };
                (factors(1.0), factors(-1.0))
            })
            .collect()
    }

    /// Two-body recoil mode and nuclear mass consistent with the self-consistent reference.
    pub fn correlated_recoil(&self) -> (RecoilMode, f64) {
        self.cfg.correlated_recoil()
    }

    /// Two-body Breit mode consistent with the self-consistent reference.
    pub fn correlated_breit_mode(&self) -> BreitMode {
        if self.cfg.breit_in_scf {
            self.cfg.breit_mode
        } else {
            BreitMode::None
        }
    }

    /// Low-rank symmetric eigendecomposition factors `L_k` (`nq x r_k`) of the weighted Coulomb
    /// kernels `G_w[k] = L_k L_k^T` for `k = 0..=k_max`, retaining modes above `lam_max * rank_tol`.
    ///
    /// Uses `L^2(dr)` quadrature congruence scaling `d_i = sqrt(w_i)` so `S_ij = sqrt(w_i w_j) r_<^k / r_>^{k+1}`
    /// preserves Gauss-Legendre element weights with uniform `O(w_i / r_i)` scale across nuclear and
    /// asymptotic radii.
    pub(crate) fn coulomb_low_rank_factors(&self, k_max: usize, rank_tol: f64) -> Vec<Mat<f64>> {
        let nq = self.grid.n_quad();
        let scale: Vec<f64> = (0..nq).map(|i| self.grid.w[i].sqrt()).collect();
        (0..=k_max)
            .into_par_iter()
            .map(|k| {
                let mut scaled = if let Some(gk) = self.g_w.get(k) {
                    Mat::from_fn(nq, nq, |i, j| gk[(i, j)] / (scale[i] * scale[j]))
                } else {
                    let gk = self.grid.weighted_coulomb_kernel(k);
                    Mat::from_fn(nq, nq, |i, j| gk[(i, j)] / (scale[i] * scale[j]))
                };
                crate::linalg::symmetrize_in_place(&mut scaled);
                let (eig_vals, eig_vecs) = crate::linalg::symmetric_eigen_presym(&scaled);
                drop(scaled);
                let lam_max = eig_vals.iter().copied().fold(0.0_f64, f64::max);
                let cut = lam_max * rank_tol;
                let mut kept: Vec<(f64, usize)> = eig_vals
                    .iter()
                    .enumerate()
                    .filter(|(_, &lam)| lam > cut)
                    .map(|(i, &lam)| (lam, i))
                    .collect();
                kept.sort_by(|a, b| b.0.total_cmp(&a.0));
                let mut l_mat = Mat::<f64>::zeros(nq, kept.len());
                for (col, &(lam, ev_idx)) in kept.iter().enumerate() {
                    let s = lam.sqrt();
                    let src = crate::linalg::mat_col_as_slice(&eig_vecs, ev_idx);
                    let dst = crate::linalg::mat_col_as_slice_mut(&mut l_mat, col);
                    for ((d, &v), &sc) in dst.iter_mut().zip(src.iter()).zip(scale.iter()) {
                        *d = sc * s * v;
                    }
                }
                l_mat
            })
            .collect()
    }
}

#[cfg(test)]
#[path = "../unit_tests/dcb/dirac_fock.rs"]
mod tests;
