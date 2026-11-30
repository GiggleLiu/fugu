//! Self-consistent four-component frozen-core Dirac-Coulomb-Breit-QED solver (`V^{N-1}` / `V^{N-2}`)
//! on the Shabaev DKB B-spline radial basis.

use std::collections::BTreeMap;

use nalgebra::DMatrix;
use rayon::prelude::*;

use crate::angular::c_rel_exchange;
use crate::constants::core_config_for_z_net;
use crate::dcb::breit::{build_closed_shell_breit_exchange_kernels, BreitMode};
use crate::dcb::bspline::{
    kappa_from_lj, l_bar_from_kappa, BSplineGrid, DiracSpinor, DkbChannelBasis,
};
use crate::dcb::nucleus::NuclearModel;
use crate::dcb::qed::{QedConfig, QedPotentialsOnGrid};

/// Configuration for the four-component Dirac-Coulomb-Breit-QED cavity solver.
#[derive(Debug, Clone)]
pub struct DcbConfig {
    /// Nuclear charge `Z`.
    pub z: u32,
    /// Asymptotic net core charge `z_net` (`1` for neutral alkalis, `2` for singly charged ions
    /// or `V^{N-2}` divalent cores).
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
    pub fock_mats: BTreeMap<i32, DMatrix<f64>>,
    /// Complete positive-energy electron spectrum (`E > -c^2`) per `kappa`
    /// (first `n_core(kappa)` entries are the occupied core orbitals, followed by virtual/valence states).
    pub spectrum: BTreeMap<i32, Vec<DiracSpinor>>,
    /// Precomputed exact weighted Coulomb kernels `G_w[k]` (`n_quad x n_quad`) for `k = 0..=k_max`.
    pub g_w: Vec<DMatrix<f64>>,
    /// Precomputed exact weighted Breit retardation kernels `B_w[k]` (populated when Breit enabled).
    pub b_w: Vec<DMatrix<f64>>,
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
pub const VALID_CLOSED_CORE_ELECTRONS: &[u32] = &[0, 2, 10, 18, 28, 36, 46, 54, 78, 86];

/// Validate that `(z, z_net)` defines a closed-shell ionic core (`n_core = z - z_net`) and return
/// its occupied Dirac subshells `(n, l, j, kappa)`.
pub fn validate_closed_core(z: u32, z_net: u32) -> Result<Vec<(usize, usize, f64, i32)>, String> {
    if z == 0 {
        return Err("nuclear charge Z must be >= 1".to_string());
    }
    if z_net == 0 {
        return Err("net asymptotic charge Z_net must be >= 1".to_string());
    }
    if z < z_net {
        return Err(format!(
            "nuclear charge Z={z} is smaller than Z_net={z_net} (ion_charge={})",
            z_net - 1
        ));
    }
    let n_core = z - z_net;
    if !VALID_CLOSED_CORE_ELECTRONS.contains(&n_core) {
        let mut msg = format!(
            "Z={z} with Z_net={z_net} (ion_charge={}) leaves {n_core} core electrons, which is not a supported closed-shell core (supported core electron counts: {VALID_CLOSED_CORE_ELECTRONS:?})",
            z_net - 1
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
/// of channel `basis` using precomputed weighted Coulomb kernels `g_w[k]` via GEMM:
/// `(K_ex)_{i j} = -sum_{c, k} c_ex(kappa_v, kappa_c, k) * (R_c^T G_w[k] R_c)_{i j}`.
pub fn build_coulomb_exchange_4c_kernels(
    basis: &DkbChannelBasis,
    core_orbitals: &[DiracSpinor],
    g_w: &[DMatrix<f64>],
) -> DMatrix<f64> {
    let n = basis.n_dim;
    let mut k_mat = DMatrix::<f64>::zeros(n, n);
    if core_orbitals.is_empty() {
        return k_mat;
    }
    let nq = basis.p_col[0].len();

    for orb in core_orbitals {
        let lc = orb.l;
        let jc = orb.j;
        let k_lo = basis.l.abs_diff(lc);
        let k_hi = (basis.l + lc).min(g_w.len() - 1);

        let mut r_mat = DMatrix::<f64>::zeros(nq, n);
        for col in 0..n {
            let pc = &basis.p_col[col];
            let qc = &basis.q_col[col];
            for iq in 0..nq {
                r_mat[(iq, col)] = pc[iq] * orb.p[iq] + qc[iq] * orb.q[iq];
            }
        }
        let r_t = r_mat.transpose();

        let mut k = k_lo;
        while k <= k_hi {
            let ck = c_rel_exchange(basis.l, basis.j, lc, jc, k);
            if ck > 1.0e-15 {
                let phi = &g_w[k] * &r_mat;
                k_mat += (&r_t * phi) * (-ck);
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

        // Precompute exact weighted Coulomb kernels G_w[k] (and Breit retardation B_w[k]) in parallel
        let k_max_coul = 2 * l_max_eff;
        let k_max_breit = (l_max_eff + 1) + (max_core_l + 1);
        let k_max_g = k_max_coul.max(k_max_breit);
        let g_w: Vec<DMatrix<f64>> =
            (0..=k_max_g).into_par_iter().map(|k| grid.weighted_coulomb_kernel(k)).collect();
        let b_w: Vec<DMatrix<f64>> = if cfg.breit_mode == BreitMode::FullStaticBreit {
            (0..=k_max_breit)
                .into_par_iter()
                .map(|k| grid.weighted_breit_retardation_kernel(k))
                .collect()
        } else {
            Vec::new()
        };

        // Build all DKB channel bases in parallel
        let bases_vec: Vec<(i32, DkbChannelBasis)> =
            all_kappas.par_iter().map(|&kap| (kap, DkbChannelBasis::build(&grid, kap))).collect();
        let bases: BTreeMap<i32, DkbChannelBasis> = bases_vec.into_iter().collect();

        // Precompute static per-channel one-body matrices: H_free + V_nuc (+ V_QED if qed_in_scf)
        let h1_by_kap: BTreeMap<i32, DMatrix<f64>> = all_kappas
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
            // Stage 1: converge Coulomb (plus QED if enabled) core SCF tightly;
            // Stage 2: if breit_in_scf, add exact Breit exchange and iterate to full convergence.
            let max_iters = 120usize;
            let mix = 0.50_f64;

            for iter in 0..max_iters {
                scf_iterations = iter + 1;
                let use_breit_now = cfg.breit_in_scf
                    && cfg.breit_mode != BreitMode::None
                    && !core_orbitals.is_empty()
                    && iter >= 4;

                let solved: Vec<(i32, Vec<DiracSpinor>)> = core_kappas
                    .par_iter()
                    .map(|&kap| {
                        let bas = &bases[&kap];
                        let mut h = &h1_by_kap[&kap] + bas.build_local_potential(&grid, &v_dir);
                        if !core_orbitals.is_empty() {
                            h += build_coulomb_exchange_4c_kernels(bas, &core_orbitals, &g_w);
                            if use_breit_now {
                                h += build_closed_shell_breit_exchange_kernels(
                                    bas,
                                    &core_orbitals,
                                    &g_w,
                                    &b_w,
                                    cfg.breit_mode,
                                );
                            }
                        }
                        let (evals, evecs) = bas.solve_eigen(&h);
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
                    v_dir[iq] = (1.0 - mix) * v_dir[iq] + mix * v_dir_new[iq];
                }
                scf_final_dv = max_dv;
                core_orbitals = next_core;

                let breit_ready =
                    !cfg.breit_in_scf || cfg.breit_mode == BreitMode::None || iter >= 8;
                if iter >= 6 && breit_ready && max_dv < 1.0e-10 && max_de < 1.0e-10 {
                    scf_converged = true;
                    break;
                }
            }
        }

        // Final frozen-core diagonalization across all channels `kappa` (`l <= l_max_eff`)
        let final_channels: Vec<(i32, DMatrix<f64>, Vec<DiracSpinor>)> = all_kappas
            .par_iter()
            .map(|&kap| {
                let bas = &bases[&kap];
                let mut h = &h1_by_kap[&kap] + bas.build_local_potential(&grid, &v_dir);
                if !core_orbitals.is_empty() {
                    h += build_coulomb_exchange_4c_kernels(bas, &core_orbitals, &g_w);
                    if cfg.breit_in_scf && cfg.breit_mode != BreitMode::None {
                        h += build_closed_shell_breit_exchange_kernels(
                            bas,
                            &core_orbitals,
                            &g_w,
                            &b_w,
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
            n_core_by_kappa,
            scf_converged,
            scf_iterations,
            scf_final_dv,
        }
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
        let b_w_local: Vec<DMatrix<f64>>;
        let b_w_ref: &[DMatrix<f64>] =
            if mode == BreitMode::FullStaticBreit && self.b_w.len() > max_l {
                &self.b_w
            } else if mode == BreitMode::FullStaticBreit {
                b_w_local = (0..=max_l)
                    .into_par_iter()
                    .map(|l| self.grid.weighted_breit_retardation_kernel(l))
                    .collect();
                &b_w_local
            } else {
                &[]
            };
        let fb = build_closed_shell_breit_exchange_kernels(
            bas,
            &self.core_orbitals,
            &self.g_w,
            b_w_ref,
            mode,
        );
        let c = nalgebra::DVector::from_column_slice(&v.coeffs);
        c.dot(&(&fb * &c))
    }

    /// First-order (frozen-orbital) QED shift `<v | V_QED | v>` in Hartrees for `v`
    /// under any `QedConfig`.
    pub fn frozen_qed_shift_au(&self, v: &DiracSpinor, qed_cfg: QedConfig) -> f64 {
        let bas = &self.bases[&v.kappa];
        let qg = QedPotentialsOnGrid::build(self.cfg.z, self.cfg.nuclear, qed_cfg, &self.grid);
        let hq = qg.build_channel_matrix(&self.grid, bas);
        let c = nalgebra::DVector::from_column_slice(&v.coeffs);
        c.dot(&(&hq * &c))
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

    /// Exact four-component Coulomb radial Slater integral `R^k(a b; c d)`:
    /// `int dr dr' (P_a P_c + Q_a Q_c)(r) A_k(r, r') (P_b P_d + Q_b Q_d)(r')`.
    pub fn slater_rk_4c(
        &self,
        k: usize,
        a: &DiracSpinor,
        b: &DiracSpinor,
        c: &DiracSpinor,
        d: &DiracSpinor,
    ) -> f64 {
        let nq = self.grid.n_quad();
        let rho_bd: Vec<f64> = (0..nq).map(|i| b.p[i] * d.p[i] + b.q[i] * d.q[i]).collect();
        let phi = self.grid.coulomb_potential_l(k, &rho_bd);
        let mut acc = 0.0;
        for (iq, &phi_q) in phi.iter().enumerate() {
            acc += self.grid.w[iq] * (a.p[iq] * c.p[iq] + a.q[iq] * c.q[iq]) * phi_q;
        }
        acc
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
}
