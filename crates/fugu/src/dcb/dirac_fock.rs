//! Self-consistent four-component Dirac-Coulomb-Breit-QED solver (`V^N`, `V^{N-1}`, or `V^{N-2}`)
//! on the Shabaev DKB B-spline radial basis.

use std::collections::BTreeMap;

use crate::par::*;
use colmat::{Col, Mat, Scale};

use crate::angular::c_rel_exchange;
use crate::constants::core_config_for_z_net;
use crate::dcb::breit::{build_closed_shell_breit_exchange_fast, BreitMode};
use crate::dcb::bspline::{
    kappa_from_lj, l_bar_from_kappa, BSplineGrid, BreitRetardationKernel, DiracSpinor,
    DkbChannelBasis, SemiSepKernel,
};
use crate::dcb::nucleus::NuclearModel;
use crate::dcb::qed::{QedConfig, QedPotentialsOnGrid};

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
        Self {
            z,
            z_net,
            nuclear,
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
    let n_spans = grid.n_spans;
    let act_cols = &basis.span_active_cols;
    let mut out_rm = vec![0.0_f64; n * n];

    for orb in core_orbitals {
        let lc = orb.l;
        let jc = orb.j;
        let k_lo = basis.l.abs_diff(lc);
        let k_hi = (basis.l + lc).min(coul_ss.len() - 1);

        let mut r_blocks: Vec<Vec<f64>> = Vec::with_capacity(n_spans);
        for (e, act) in act_cols.iter().enumerate() {
            let base = e * ng;
            let mut blk = vec![0.0; act.len() * ng];
            for (loc, &col) in act.iter().enumerate() {
                let pc = &basis.p_col[col][base..base + ng];
                let qc = &basis.q_col[col][base..base + ng];
                let off = loc * ng;
                for q in 0..ng {
                    let iq = base + q;
                    blk[off + q] = pc[q] * orb.p[iq] + qc[q] * orb.q[iq];
                }
            }
            r_blocks.push(blk);
        }

        let mut k = k_lo;
        while k <= k_hi {
            let ck = c_rel_exchange(basis.l, basis.j, lc, jc, k);
            if ck > 1.0e-15 {
                coul_ss[k].contract_blocks_add(n, act_cols, &r_blocks, &r_blocks, -ck, &mut out_rm);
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constants::HA_TO_CM;
    use crate::dcb::qed::QedModel;

    #[test]
    fn lithium_df_and_breit_fine_structure_match_published_sign_and_magnitude() {
        // Johnson et al. (2008) Table I: Li signed DF (2s, 2p1/2, 2p3/2) = (-43087.3, -28232.9, -28232.3) cm^-1
        // First-order Breit B^(1) = (+1.16, +0.61, +0.31) cm^-1 => FS shift = -0.30 cm^-1
        // Pernpointner & Schwerdtfeger Table 3: DF FS = +0.56 cm^-1, Breit FS shift = -0.32 cm^-1
        let mut cfg = DcbConfig::coulomb_only(3, Some(7), 1);
        cfg.l_max = 1;
        cfg.n_spans = 40;
        cfg.r_max = 45.0;
        let df = DiracFockAtom::solve(cfg.clone());

        let s2 = df.lowest_valence(0, 0.5).unwrap();
        let p1 = df.lowest_valence(1, 0.5).unwrap();
        let p3 = df.lowest_valence(1, 1.5).unwrap();

        let e2s = s2.energy_au * HA_TO_CM;
        let e2p1 = p1.energy_au * HA_TO_CM;
        let e2p3 = p3.energy_au * HA_TO_CM;
        let fs_df = e2p3 - e2p1;

        assert!((e2s - (-43087.3)).abs() < 1.5, "Li 2s DF = {e2s:.2} cm^-1 (ref -43087.3)");
        assert!((e2p1 - (-28232.9)).abs() < 1.5, "Li 2p1/2 DF = {e2p1:.2} cm^-1 (ref -28232.9)");
        assert!((e2p3 - (-28232.3)).abs() < 1.5, "Li 2p3/2 DF = {e2p3:.2} cm^-1 (ref -28232.3)");
        assert!((fs_df - 0.56).abs() < 0.04, "Li 2p DF FS = {fs_df:.4} cm^-1 (ref +0.56)");

        // First-order Breit shifts B^(1)
        let b2s = df.frozen_breit_shift_au(s2, BreitMode::FullStaticBreit) * HA_TO_CM;
        let b2p1 = df.frozen_breit_shift_au(p1, BreitMode::FullStaticBreit) * HA_TO_CM;
        let b2p3 = df.frozen_breit_shift_au(p3, BreitMode::FullStaticBreit) * HA_TO_CM;
        let dfs_b1 = b2p3 - b2p1;

        assert!((b2s - 1.16).abs() < 0.08, "Li 2s B^(1) = {b2s:+.3} cm^-1 (ref +1.16)");
        assert!((b2p1 - 0.61).abs() < 0.06, "Li 2p1/2 B^(1) = {b2p1:+.3} cm^-1 (ref +0.61)");
        assert!((b2p3 - 0.31).abs() < 0.06, "Li 2p3/2 B^(1) = {b2p3:+.3} cm^-1 (ref +0.31)");
        assert!(
            dfs_b1 < -0.25 && dfs_b1 > -0.36,
            "Li 2p Breit FS shift = {dfs_b1:+.4} cm^-1 (ref -0.30 to -0.32)"
        );

        // Relaxed self-consistent DFB check
        let mut cfg_b = cfg;
        cfg_b.breit_mode = BreitMode::FullStaticBreit;
        cfg_b.breit_in_scf = true;
        let dfb = DiracFockAtom::solve(cfg_b);
        let fs_dfb = (dfb.lowest_valence(1, 1.5).unwrap().energy_au
            - dfb.lowest_valence(1, 0.5).unwrap().energy_au)
            * HA_TO_CM;
        let dfs_relaxed = fs_dfb - fs_df;
        assert!(
            (dfs_relaxed - (-0.32)).abs() < 0.04,
            "Li 2p relaxed Breit FS shift = {dfs_relaxed:+.4} cm^-1 (ref -0.32)"
        );
    }

    #[test]
    fn rb_cs_fr_df_breit_and_qed_frozen_and_relaxed_match_primary_tables() {
        // Ginges & Berengut (2015/2016) Tables IV & VI:
        // Signed Coulomb DF (Ha): Rb 5s = -0.139291, Cs 6s = -0.127368, Fr 7s = -0.131076
        // Uehling (frozen / relaxed):
        //   Rb 5s: -4.648e-6 / -5.114e-6
        //   Cs 6s: -1.054e-5 / -1.160e-5
        //   Fr 7s: -4.997e-5 / -5.540e-5
        // SE (frozen / relaxed):
        //   Rb 5s: +4.836e-5 / +5.136e-5
        //   Cs 6s: +8.128e-5 / +8.431e-5
        //   Fr 7s: +2.201e-4 / +2.166e-4
        // Pernpointner & Schwerdtfeger Table 3 DF/Breit FS (cm^-1):
        //   Rb: 182.68 / -2.67, Cs: 403.08 / -4.57
        // ampsci Table 6 Cs relaxed DF Breit removal shifts (cm^-1): (-3.2, -7.5, -2.9)
        // Safronova Fr DF (-28767, -18855, -17655) and B^(1) = (+67, +30, +19) cm^-1
        let cases = [
            (37u32, 87u32, -0.139291, -4.648e-6, -5.114e-6, 4.836e-5, 5.136e-5),
            (55u32, 133u32, -0.127368, -1.054e-5, -1.160e-5, 8.128e-5, 8.431e-5),
            (87u32, 223u32, -0.131076, -4.997e-5, -5.540e-5, 2.201e-4, 2.166e-4),
        ];

        for (z, a_num, ref_df, ref_u_fr, ref_u_rel, ref_se_fr, ref_se_rel) in cases {
            let mut cfg = DcbConfig::coulomb_only(z, Some(a_num), 1);
            cfg.l_max = 2;
            cfg.n_spans = 46;
            cfg.r_max = 50.0;
            let df = DiracFockAtom::solve(cfg.clone());
            let vs = df.lowest_valence(0, 0.5).unwrap();
            let e_df = vs.energy_au;
            assert!(
                (e_df - ref_df).abs() < 3.0e-5,
                "Z={z} Coulomb DF s-energy = {e_df:.6} (ref {ref_df:.6})"
            );

            // Frozen Uehling & SE
            let u_fr = df.frozen_qed_shift_au(vs, QedConfig::uehling_only(true));
            let se_fr = df.frozen_qed_shift_au(
                vs,
                QedConfig::self_energy_only(QedModel::GingesBerengut2016, true),
            );
            assert!(
                (u_fr - ref_u_fr).abs() / ref_u_fr.abs() < 0.03,
                "Z={z} Uehling frozen = {u_fr:.4e} (ref {ref_u_fr:.4e})"
            );
            assert!(
                (se_fr - ref_se_fr).abs() / ref_se_fr.abs() < 0.04,
                "Z={z} SE frozen = {se_fr:.4e} (ref {ref_se_fr:.4e})"
            );

            // Relaxed Uehling & SE (in core SCF)
            let mut cfg_u = cfg.clone();
            cfg_u.qed = QedConfig::uehling_only(true);
            cfg_u.qed_in_scf = true;
            let df_u = DiracFockAtom::solve(cfg_u);
            let u_rel = df_u.lowest_valence(0, 0.5).unwrap().energy_au - e_df;
            assert!(
                (u_rel - ref_u_rel).abs() / ref_u_rel.abs() < 0.03,
                "Z={z} Uehling relaxed = {u_rel:.4e} (ref {ref_u_rel:.4e})"
            );

            let mut cfg_se = cfg.clone();
            cfg_se.qed = QedConfig::self_energy_only(QedModel::GingesBerengut2016, true);
            cfg_se.qed_in_scf = true;
            let df_se = DiracFockAtom::solve(cfg_se);
            let se_rel = df_se.lowest_valence(0, 0.5).unwrap().energy_au - e_df;
            assert!(
                (se_rel - ref_se_rel).abs() / ref_se_rel.abs() < 0.05,
                "Z={z} SE relaxed = {se_rel:.4e} (ref {ref_se_rel:.4e})"
            );

            // Cs relaxed Breit check & Fr B^(1) check
            if z == 55 {
                let mut cfg_b = cfg.clone();
                cfg_b.breit_mode = BreitMode::FullStaticBreit;
                cfg_b.breit_in_scf = true;
                let dfb = DiracFockAtom::solve(cfg_b);
                // Removal energy shift delta I = -(E_DFB - E_DF)
                let di_s = -(dfb.lowest_valence(0, 0.5).unwrap().energy_au - e_df) * HA_TO_CM;
                let di_p1 = -(dfb.lowest_valence(1, 0.5).unwrap().energy_au
                    - df.lowest_valence(1, 0.5).unwrap().energy_au)
                    * HA_TO_CM;
                let di_p3 = -(dfb.lowest_valence(1, 1.5).unwrap().energy_au
                    - df.lowest_valence(1, 1.5).unwrap().energy_au)
                    * HA_TO_CM;
                assert!(
                    (di_s - (-3.2)).abs() < 0.6,
                    "Cs 6s relaxed Breit dI = {di_s:+.2} cm^-1 (ampsci: -3.2)"
                );
                assert!(
                    (di_p1 - (-7.5)).abs() < 0.6,
                    "Cs 6p1/2 relaxed Breit dI = {di_p1:+.2} cm^-1 (ampsci: -7.5)"
                );
                assert!(
                    (di_p3 - (-2.9)).abs() < 0.6,
                    "Cs 6p3/2 relaxed Breit dI = {di_p3:+.2} cm^-1 (ampsci: -2.9)"
                );
            }
            if z == 87 {
                let p1 = df.lowest_valence(1, 0.5).unwrap();
                let p3 = df.lowest_valence(1, 1.5).unwrap();
                let b1_s = df.frozen_breit_shift_au(vs, BreitMode::FullStaticBreit) * HA_TO_CM;
                let b1_p1 = df.frozen_breit_shift_au(p1, BreitMode::FullStaticBreit) * HA_TO_CM;
                let b1_p3 = df.frozen_breit_shift_au(p3, BreitMode::FullStaticBreit) * HA_TO_CM;
                assert!((b1_s - 67.0).abs() < 5.0, "Fr 7s B^(1) = {b1_s:+.2} cm^-1 (ref +67)");
                assert!((b1_p1 - 30.0).abs() < 4.0, "Fr 7p1/2 B^(1) = {b1_p1:+.2} cm^-1 (ref +30)");
                assert!((b1_p3 - 19.0).abs() < 4.0, "Fr 7p3/2 B^(1) = {b1_p3:+.2} cm^-1 (ref +19)");
            }
        }
    }

    #[test]
    fn neutral_helium_closed_shell_reference() {
        assert_eq!(validate_closed_core(2, 0).unwrap(), [(1, 0, 0.5, -1)]);
        assert!(validate_closed_core(3, 0).is_err());
    }

    #[test]
    fn closed_neutral_subshells_and_ionic_contract() {
        for (z, ns, occupied) in [
            (4, 2, None),
            (12, 3, None),
            (20, 4, None),
            (30, 4, Some((3, 2))),
            (38, 5, None),
            (48, 5, Some((4, 2))),
            (56, 6, None),
            (70, 6, Some((4, 3))),
            (80, 6, Some((5, 2))),
            (88, 7, None),
        ] {
            let shells = validate_closed_core(z, 0).unwrap();
            let electrons: u32 = shells.iter().map(|&(_, _, _, k)| 2 * k.unsigned_abs()).sum();
            assert_eq!(electrons, z);
            assert!(shells.contains(&(ns, 0, 0.5, -1)), "missing {ns}s at Z={z}");
            if let Some((n, l)) = occupied {
                assert_eq!(shells.iter().filter(|s| (s.0, s.1) == (n, l)).count(), 2);
            }
            assert!(validate_closed_core(z + 1, 1).is_err(), "ionic count {z}");
        }
        for z in [2, 10, 18, 28, 36, 46, 54, 68, 78, 86] {
            assert!(validate_closed_core(z, 0).is_ok(), "Z={z}");
        }
        assert!(validate_closed_core(0, 0).is_err());
        assert!(validate_closed_core(11, 0).is_err());
        assert!(validate_closed_core(12, 1).is_err());
        assert!(validate_closed_core(12, 2).is_ok());
    }

    #[test]
    fn closed_core_68_yb2_plus_validation() {
        let shells =
            validate_closed_core(70, 2).expect("Yb2+ 68-electron [Xe]4f14 core must be valid");
        let n_elec: usize =
            shells.iter().map(|&(_, _, j, _)| (2.0 * j + 1.0).round() as usize).sum();
        assert_eq!(n_elec, 68, "Yb2+ core electron count must be 68");
        assert!(shells.iter().any(|&(n, l, _, kap)| n == 4 && l == 3 && kap == 3));
        assert!(shells.iter().any(|&(n, l, _, kap)| n == 4 && l == 3 && kap == -4));
        assert!(validate_closed_core(70, 1).is_err(), "69-electron open core must be rejected");
    }

    #[test]
    fn semi_separable_coulomb_and_breit_match_dense_kernels_to_1e_12() {
        use crate::dcb::breit::build_closed_shell_breit_exchange_kernels;

        let mut cfg = DcbConfig::standard(11, Some(23), 1);
        cfg.l_max = 2;
        cfg.n_spans = 24;
        cfg.order_k = 8;
        cfg.n_gauss = 9;
        cfg.r_max = 30.0;
        let df = DiracFockAtom::solve(cfg);

        for &kap in &[-1, 1, -2, 2] {
            let bas = &df.bases[&kap];
            let k_fast =
                build_coulomb_exchange_4c_fast(&df.grid, bas, &df.core_orbitals, &df.coul_ss);
            let k_dense = build_coulomb_exchange_4c_kernels(bas, &df.core_orbitals, &df.g_w);
            let diff_c = (&k_fast - &k_dense).norm_max();
            let scale_c = k_dense.norm_max().max(1.0);
            assert!(
                diff_c / scale_c < 1.0e-12,
                "Coulomb exchange fast vs dense mismatch for kap={kap}: diff={diff_c:.3e}, rel={:.3e}",
                diff_c / scale_c
            );

            let b_fast = build_closed_shell_breit_exchange_fast(
                &df.grid,
                bas,
                &df.core_orbitals,
                &df.coul_ss,
                &df.breit_ss,
                BreitMode::FullStaticBreit,
            );
            let b_dense = build_closed_shell_breit_exchange_kernels(
                bas,
                &df.core_orbitals,
                &df.g_w,
                &df.b_w,
                BreitMode::FullStaticBreit,
            );
            let diff_b = (&b_fast - &b_dense).norm_max();
            let scale_b = b_dense.norm_max().max(1.0);
            assert!(
                diff_b / scale_b < 1.0e-12,
                "Breit exchange fast vs dense mismatch for kap={kap}: diff={diff_b:.3e}, rel={:.3e}",
                diff_b / scale_b
            );
        }
    }
}
