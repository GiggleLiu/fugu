//! Tier-1 monovalent focal `CBS-EA-CCSD(T)` + 4c TDHF-RPA observables, Casimir-Polder `C_6`,
//! nuclear-radius sensitivity, and convergence ladders.

use super::*;

/// Configuration for the pure ab initio 4-component focal nonlinear `CBS-EA-CCSD(T)` +
/// all-order Brueckner + full-core 4c TDHF-RPA monovalent solver (`run_tier1_monovalent_ccsdpt`).
#[derive(Debug, Clone)]
pub struct Tier1CcsdptConfig {
    /// Maximum orbital angular momentum in the nonlinear `EA-CCSD(T)` outer-core space (default `4`).
    pub l_cc: usize,
    /// Number of virtual orbitals per `kappa` channel in the `EA-CCSD(T)` space (default `18`).
    pub n_virt_cc: usize,
    /// Number of valence-adjacent outer core subshells correlated in `EA-CCSD(T)` (default `5`).
    pub max_outer_shells: usize,
    /// Maximum virtual orbitals per `kappa` in the full-core `Sigma^(inf)` CBS-tail space (default `30`).
    pub n_virt_full: usize,
    /// Imaginary-frequency Gauss-Legendre nodes for `Sigma^(inf)` (default `14`).
    pub n_omega: usize,
    /// Optional deep-core energy floor for the full-core `Sigma^(inf)` CBS tail (default `Some(-80.0)`).
    pub core_min_full_au: Option<f64>,
    /// Maximum core/valence `EA-CCSD` iterations (default `24`).
    pub max_cc_iters: usize,
    /// Convergence tolerance for core/valence `EA-CCSD` residuals (default `1e-5`).
    pub cc_tol: f64,
    /// Use semi-canonical MP2 Frozen Natural Orbitals (FNO) per `kappa` for the `EA-CCSD(T)`
    /// correlation space (built directly from the full `Sigma^(inf)` orbital space).
    pub use_fno: bool,
}

impl Default for Tier1CcsdptConfig {
    fn default() -> Self {
        Self {
            l_cc: 4,
            n_virt_cc: 18,
            max_outer_shells: 5,
            n_virt_full: 30,
            n_omega: 14,
            core_min_full_au: Some(-80.0),
            max_cc_iters: 24,
            cc_tol: 1.0e-5,
            use_fno: false,
        }
    }
}

/// Matched-grid 1-sigma nuclear rms charge-radius energy sensitivity from IAEA AM2013
/// (`default_r_rms_unc_fm`), evaluated by centered finite difference at `r_rms +- sigma_r`.
#[derive(Debug, Clone, Serialize)]
pub struct NuclearRadiusSensitivity {
    pub r_rms_fm: f64,
    pub r_rms_unc_fm: f64,
    /// Signed shift in `I(ns1/2)` (`cm^-1`) for `+1 sigma` increase in `r_rms` (negative for `s` states).
    pub di_s_cm: f64,
    /// Signed shift in `FS(np3/2 - np1/2)` (`cm^-1`) for `+1 sigma` increase in `r_rms`.
    pub dfs_p_cm: f64,
    /// Magnitude `|di_s_cm|` (`cm^-1`) for uncertainty propagation.
    pub sigma_i_s_cm: f64,
    /// Magnitude `|dfs_p_cm|` (`cm^-1`) for uncertainty propagation.
    pub sigma_fs_p_cm: f64,
}

/// Compute matched-grid centered-difference nuclear charge-radius energy sensitivity for the lowest
/// valence `ns1/2` ionization energy and `np` fine structure, using `default_r_rms_unc_fm`.
///
/// Returns `None` for point-nucleus calculations or isotopes absent from the AM2013 uncertainty table.
pub fn compute_nuclear_radius_sensitivity(
    df: &DiracFockAtom,
    mass_number_a: Option<u32>,
) -> Option<NuclearRadiusSensitivity> {
    let r_rms_fm = match df.cfg.nuclear {
        NuclearModel::Point => return None,
        NuclearModel::Fermi { r_rms_fm, .. } => r_rms_fm,
    };
    let r_unc = default_r_rms_unc_fm(df.cfg.z, mass_number_a)?;
    if !(r_unc > 0.0 && r_rms_fm > r_unc) {
        return None;
    }
    let a_fm = DEFAULT_FERMI_SKIN_FM / (4.0 * 3.0_f64.ln());
    let eval = |r_fm: f64| -> Option<(f64, f64)> {
        let mut cfg = df.cfg.clone();
        cfg.nuclear = NuclearModel::fermi_with_diffuseness(df.cfg.z, r_fm, a_fm);
        let atom = DiracFockAtom::solve_on_grid(cfg, df.grid.clone());
        if !atom.scf_converged {
            return None;
        }
        let es = atom.lowest_valence(0, 0.5)?.energy_au;
        let ep1 = atom.lowest_valence(1, 0.5)?.energy_au;
        let ep3 = atom.lowest_valence(1, 1.5)?.energy_au;
        Some((-es * HA_TO_CM, (ep3 - ep1) * HA_TO_CM))
    };
    let (i_p, fs_p) = eval(r_rms_fm + r_unc)?;
    let (i_m, fs_m) = eval(r_rms_fm - r_unc)?;
    let di_s_cm = 0.5 * (i_p - i_m);
    let dfs_p_cm = 0.5 * (fs_p - fs_m);
    if !(di_s_cm.is_finite() && dfs_p_cm.is_finite()) {
        return None;
    }
    Some(NuclearRadiusSensitivity {
        r_rms_fm,
        r_rms_unc_fm: r_unc,
        di_s_cm,
        dfs_p_cm,
        sigma_i_s_cm: di_s_cm.abs(),
        sigma_fs_p_cm: dfs_p_cm.abs(),
    })
}

/// Decomposition of a principal reduced electric-dipole amplitude under pure ab initio
/// `CBS-EA-CCSD(T)` all-order Brueckner + full-core 4c TDHF-RPA.
#[derive(Debug, Clone, Serialize)]
pub struct CcsdptDipoleBreakdown {
    /// Bare 4-component Dirac-Fock reduced E1 matrix element `<w || D || v>_DF` (`e a0`).
    pub z_df: f64,
    /// 4-component TDHF-RPA reduced E1 matrix element on bare DF orbitals (`e a0`).
    pub z_rpa_df: f64,
    /// Bare reduced E1 matrix element on pure ab initio `CBS-EA-CCSD(T)` Brueckner orbitals (`e a0`).
    pub z_bo_bare: f64,
    /// Final pure ab initio 4c TDHF-RPA amplitude on `CBS-EA-CCSD(T)` Brueckner orbitals (`e a0`).
    pub d_ccsdpt_au: f64,
}

/// Complete pure ab initio Tier-1 monovalent summary with focal nonlinear `CBS-EA-CCSD(T)`
/// energies, all-order Brueckner + full-core 4c TDHF-RPA principal dipoles `D1, D2`, and
/// static scalar ground polarizability `alpha_0` (zero empirical inputs).
#[derive(Debug, Clone, Serialize)]
pub struct Tier1CcsdptSummary {
    pub z: u32,
    pub z_net: u32,
    /// Lowest `ns1/2` focal `CBS-EA-CCSD(T)` energy breakdown (`Ha`).
    pub s_state: CbsSdptState,
    /// Lowest `np1/2` focal `CBS-EA-CCSD(T)` energy breakdown (`Ha`).
    pub p1_state: CbsSdptState,
    /// Lowest `np3/2` focal `CBS-EA-CCSD(T)` energy breakdown (`Ha`).
    pub p3_state: CbsSdptState,
    /// Pure ab initio dimensionless Brueckner scaling factors `lambda_BO` matching `Sigma^(inf)`
    /// to focal `CBS-EA-CCSD(T)` for `(ns1/2, np1/2, np3/2)`.
    pub lambda_bo_s: f64,
    pub lambda_bo_p1: f64,
    pub lambda_bo_p3: f64,
    /// Principal `D1` (`ns1/2 -> np1/2`) reduced E1 dipole breakdown (`e a0`).
    pub d1: CcsdptDipoleBreakdown,
    /// Principal `D2` (`ns1/2 -> np3/2`) reduced E1 dipole breakdown (`e a0`).
    pub d2: CcsdptDipoleBreakdown,
    /// Static 4c RPA core polarizability (`a0^3`).
    pub alpha_core_au: f64,
    /// Static 4c Pauli-blocking counterterm `Delta alpha_vc` (`a0^3`).
    pub delta_alpha_vc_au: f64,
    /// Remaining high-`n` / continuum `np` tail in 4c DF+RPA (`a0^3`).
    pub alpha_tail_au: f64,
    /// Total ab initio static ground polarizability `alpha_0` (`a0^3`).
    pub alpha0_ccsdpt_au: f64,
    /// Closed-core `CCSD` iterations and final residual.
    pub core_cc_iterations: usize,
    pub core_cc_residual: f64,
    /// Stage convergence flags (`SCF`, static `4c RPA`, and overall `ccsd_converged`).
    pub scf_converged: bool,
    pub rpa_converged: bool,
    /// True iff `SCF`, static `RPA`, closed-core `CCSD`, and all three valence `EA-CCSD` solves converged with finite residuals.
    pub ccsd_converged: bool,
}

/// Dynamic imaginary-frequency electric-dipole polarizability curve `alpha_1(i * xi)` and
/// homonuclear ground-state van der Waals coefficient `C6(A, A)` (`E_h a0^6`) evaluated on the
/// pure ab initio four-component `DCB + QED + CBS-EA-CCSD(T)` + warm-started 4c TDHF-RPA engine.
#[derive(Debug, Clone, Serialize)]
pub struct DcbImagPolCurve {
    pub z: u32,
    pub z_net: u32,
    /// Number of Gauss-Legendre imaginary-frequency quadrature nodes.
    pub n_quad: usize,
    /// Rational frequency-mapping scale `xi0` (`Ha`) in `xi(t) = xi0 * (1 + t) / (1 - t)`.
    pub xi0_au: f64,
    /// Imaginary-frequency quadrature nodes `xi_k` (`Ha`).
    pub xi_nodes: Vec<f64>,
    /// Quadrature weights including the rational Jacobian `w_k * dxi/dt` (`Ha`).
    pub weights_jac: Vec<f64>,
    /// Total scalar dynamic polarizability `alpha(i * xi_k)` (`a0^3`).
    pub alpha_imag_au: Vec<f64>,
    /// Closed-core 4c TDHF-RPA dynamic polarizability `alpha_core(i * xi_k)` (`a0^3`).
    pub alpha_core_imag_au: Vec<f64>,
    /// Static `xi = 0` scalar ground polarizability (`a0^3`), matching `alpha0_ccsdpt_au`.
    pub alpha0_au: f64,
    /// Homonuclear Casimir-Polder dispersion coefficient `C6(A, A) = (3/pi) int alpha^2 dxi` (`E_h a0^6`).
    pub c6_homo_au: f64,
    /// True if every imaginary-frequency 4c TDHF-RPA node converged.
    pub all_rpa_converged: bool,
}

/// Number of Casimir–Polder quadrature nodes used by the four-component driver.
pub const DCB_CASIMIR_POLDER_NODES: usize = 48;
use crate::numerics::CASIMIR_POLDER_XI0_AU;

/// Map Gauss–Legendre nodes to ξ = ξ₀(1+t)/(1−t) and include dξ/dt in the weights.
fn casimir_polder_grid(n: usize) -> (Vec<f64>, Vec<f64>) {
    crate::numerics::casimir_polder_grid(n, CASIMIR_POLDER_XI0_AU)
}

pub(crate) use crate::numerics::casimir_polder_integral;

/// Evaluate homonuclear or heteronuclear ground-state van der Waals `C6(A, B)` (`E_h a0^6`)
/// from two matched four-component imaginary-frequency polarizability curves via Casimir-Polder
/// quadrature `C6(A, B) = (3 / pi) * sum_k w_k * J_k * alpha_A(i xi_k) * alpha_B(i xi_k)`.
pub fn c6_from_imag_curves_au(a: &DcbImagPolCurve, b: &DcbImagPolCurve) -> f64 {
    assert_eq!(
        a.n_quad, b.n_quad,
        "c6_from_imag_curves_au requires matched quadrature node counts ({} vs {})",
        a.n_quad, b.n_quad
    );
    assert!(
        (a.xi0_au - b.xi0_au).abs() < 1.0e-12,
        "c6_from_imag_curves_au requires matched xi0 scales ({} vs {})",
        a.xi0_au,
        b.xi0_au
    );
    casimir_polder_integral(&a.weights_jac, &a.alpha_imag_au, &b.alpha_imag_au)
}

/// Run the complete pure ab initio 4c focal nonlinear `CBS-EA-CCSD(T)` + all-order Brueckner +
/// full-core 4c TDHF-RPA monovalent calculation (`ns, np1/2, np3/2` energies, `D1, D2`, `alpha_0`).
pub fn run_tier1_monovalent_ccsdpt(
    df: &DiracFockAtom,
    cfg: &Tier1CcsdptConfig,
) -> Tier1CcsdptSummary {
    let rpa0 = Rpa4cSolution::solve(df, 1, 0.0);
    run_tier1_monovalent_ccsdpt_with_rpa(df, &rpa0, cfg)
}

/// Fallible version of [`run_tier1_monovalent_ccsdpt`] that returns `Err` whenever Dirac-Fock SCF,
/// static 4c TDHF-RPA, closed-core CCSD, any valence `EA-CCSD` state, or Brueckner matching fails
/// to converge or produces a non-finite residual/observable.
pub fn try_run_tier1_monovalent_ccsdpt(
    df: &DiracFockAtom,
    cfg: &Tier1CcsdptConfig,
) -> Result<Tier1CcsdptSummary> {
    let rpa0 = Rpa4cSolution::solve(df, 1, 0.0);
    try_run_tier1_monovalent_ccsdpt_with_rpa(df, &rpa0, cfg)
}

struct CcsdptBruecknerBundle {
    summary: Tier1CcsdptSummary,
    br_s: DiracSpinor,
    br_p1_spec: Vec<DiracSpinor>,
    br_p3_spec: Vec<DiracSpinor>,
}

/// Same as [`run_tier1_monovalent_ccsdpt`], reusing a precomputed static dipole `Rpa4cSolution` (`L = 1, omega = 0`).
pub fn run_tier1_monovalent_ccsdpt_with_rpa(
    df: &DiracFockAtom,
    rpa0: &Rpa4cSolution,
    cfg: &Tier1CcsdptConfig,
) -> Tier1CcsdptSummary {
    run_tier1_monovalent_ccsdpt_internal(df, rpa0, cfg, false)
        .expect("run_tier1_monovalent_ccsdpt_with_rpa failed on missing valence orbitals")
        .summary
}

/// Fallible version of [`run_tier1_monovalent_ccsdpt_with_rpa`] returning `Err` on any SCF, RPA,
/// core CCSD, valence `EA-CCSD`, or Brueckner convergence failure.
pub fn try_run_tier1_monovalent_ccsdpt_with_rpa(
    df: &DiracFockAtom,
    rpa0: &Rpa4cSolution,
    cfg: &Tier1CcsdptConfig,
) -> Result<Tier1CcsdptSummary> {
    Ok(run_tier1_monovalent_ccsdpt_internal(df, rpa0, cfg, true)?.summary)
}

fn run_tier1_monovalent_ccsdpt_internal(
    df: &DiracFockAtom,
    rpa0: &Rpa4cSolution,
    cfg: &Tier1CcsdptConfig,
    strict_convergence: bool,
) -> Result<CcsdptBruecknerBundle> {
    if rpa0.rank_l != 1 || rpa0.omega_au.abs() >= 1.0e-12 {
        bail!(
            "run_tier1_monovalent_ccsdpt_with_rpa requires static L=1 omega=0 RPA (got L={}, omega={})",
            rpa0.rank_l,
            rpa0.omega_au
        );
    }
    if strict_convergence && !df.scf_converged {
        bail!("4c Dirac-Fock SCF failed to converge (Z={}, iters={})", df.cfg.z, df.scf_iterations);
    }
    if strict_convergence && !rpa0.converged {
        bail!(
            "4c static dipole TDHF-RPA failed to converge (Z={}, iters={})",
            df.cfg.z,
            rpa0.iterations
        );
    }

    let vs_df = df
        .lowest_valence(0, 0.5)
        .ok_or_else(|| anyhow::anyhow!("missing valence s1/2 orbital (Z={})", df.cfg.z))?;
    let vp1_df = df
        .lowest_valence(1, 0.5)
        .ok_or_else(|| anyhow::anyhow!("missing valence p1/2 orbital (Z={})", df.cfg.z))?;
    let vp3_df = df
        .lowest_valence(1, 1.5)
        .ok_or_else(|| anyhow::anyhow!("missing valence p3/2 orbital (Z={})", df.cfg.z))?;

    let bare_state = |sp: &DiracSpinor| CbsSdptState {
        n: sp.n,
        kappa: sp.kappa,
        l: sp.l,
        j: sp.j,
        e_dhf_au: sp.energy_au,
        de_sd_au: 0.0,
        de_pt_au: 0.0,
        de_b33_au: 0.0,
        de_t4_proj_au: 0.0,
        de_t4_var_au: 0.0,
        de_t_blk_au: 0.0,
        de_cbs_tail_au: 0.0,
        e_final_au: sp.energy_au,
        iterations: 0,
        final_residual: 0.0,
        converged: true,
    };

    let (
        s_state,
        p1_state,
        p3_state,
        br_s,
        br_p1_spec,
        br_p3_spec,
        lam_s,
        lam_p1,
        lam_p3,
        core_cc_iterations,
        core_cc_residual,
        ccsd_converged,
    ) = if df.core_orbitals.is_empty() {
        let p1_all = df.spectrum.get(&1).cloned().unwrap_or_default();
        let p3_all = df.spectrum.get(&-2).cloned().unwrap_or_default();
        (
            bare_state(vs_df),
            bare_state(vp1_df),
            bare_state(vp3_df),
            vs_df.clone(),
            p1_all,
            p3_all,
            1.0,
            1.0,
            1.0,
            0usize,
            0.0_f64,
            df.scf_converged && rpa0.converged,
        )
    } else {
        let l_full = df.cfg.l_max;
        let scfg_full = SigmaInfConfig {
            l_max: l_full,
            n_virt_per_kappa: cfg.n_virt_full.min(df.grid.n_spans * 2),
            n_omega: cfg.n_omega,
            core_min_energy_au: cfg.core_min_full_au,
            kernel_rank_tol: 1.0e-10,
            n_brueckner_orbs: 16,
            extrapolate_l_max: false,
            ..SigmaInfConfig::default()
        };
        let eng_full = SigmaInfEngine::build(df, scfg_full);
        let target_states = [(-1, 0), (1, 0), (-2, 0)];
        let fno_cfg = if cfg.use_fno {
            let core_cut = outer_core_energy_cutoff(df, cfg.max_outer_shells);
            Some(crate::dcb::fno::FnoConfig::for_valence_states(
                &target_states,
                cfg.l_cc.min(l_full),
                cfg.n_virt_cc,
                core_cut,
            ))
        } else {
            None
        };
        let (core_iters, core_res, core_conv, mut cbs_map) =
            super::cbs::solve_cbs_ccsdpt_states_detailed(
                df,
                &eng_full,
                &target_states,
                cfg.l_cc.min(l_full),
                cfg.n_virt_cc,
                cfg.max_outer_shells,
                cfg.max_cc_iters,
                cfg.cc_tol,
                true,
                fno_cfg.as_ref(),
            )?;
        let s_st = cbs_map
            .remove(&(-1, 0))
            .ok_or_else(|| anyhow::anyhow!("missing CBS-CCSD(T) s1/2 state"))?;
        let p1_st = cbs_map
            .remove(&(1, 0))
            .ok_or_else(|| anyhow::anyhow!("missing CBS-CCSD(T) p1/2 state"))?;
        let p3_st = cbs_map
            .remove(&(-2, 0))
            .ok_or_else(|| anyhow::anyhow!("missing CBS-CCSD(T) p3/2 state"))?;

        if strict_convergence {
            if !core_conv {
                bail!(
                    "closed-core CCSD failed to converge (Z={}, iters={}/{}, residual={:.3e}, tol={:.1e})",
                    df.cfg.z,
                    core_iters,
                    cfg.max_cc_iters,
                    core_res,
                    cfg.cc_tol
                );
            }
            for (lbl, st) in [("s1/2", &s_st), ("p1/2", &p1_st), ("p3/2", &p3_st)] {
                if !st.converged {
                    bail!(
                        "valence EA-CCSD failed to converge for {lbl} (Z={}, iters={}/{}, residual={:.3e}, tol={:.1e})",
                        df.cfg.z,
                        st.iterations,
                        cfg.max_cc_iters,
                        st.final_residual,
                        cfg.cc_tol
                    );
                }
            }
        }

        let (br_s, lam_s) = eng_full
            .solve_brueckner_state_to_target(df, -1, 0, s_st.e_final_au)
            .ok_or_else(|| anyhow::anyhow!("failed to solve Brueckner s1/2 state"))?;
        let (br_p1_spec, lam_p1) = eng_full
            .solve_brueckner_spectrum_to_target(df, 1, 0, p1_st.e_final_au)
            .ok_or_else(|| anyhow::anyhow!("failed to solve Brueckner p1/2 spectrum"))?;
        let (br_p3_spec, lam_p3) = eng_full
            .solve_brueckner_spectrum_to_target(df, -2, 0, p3_st.e_final_au)
            .ok_or_else(|| anyhow::anyhow!("failed to solve Brueckner p3/2 spectrum"))?;
        let conv = df.scf_converged
            && rpa0.converged
            && core_conv
            && s_st.converged
            && p1_st.converged
            && p3_st.converged;
        (
            s_st, p1_st, p3_st, br_s, br_p1_spec, br_p3_spec, lam_s, lam_p1, lam_p3, core_iters,
            core_res, conv,
        )
    };

    let br_p1 = &br_p1_spec[0];
    let br_p3 = &br_p3_spec[0];

    let d1 = CcsdptDipoleBreakdown {
        z_df: df.reduced_e1_df(vp1_df, vs_df),
        z_rpa_df: rpa0.reduced_matrix_element(df, vp1_df, vs_df),
        z_bo_bare: df.reduced_e1_df(br_p1, &br_s),
        d_ccsdpt_au: rpa0.reduced_matrix_element(df, br_p1, &br_s),
    };
    let d2 = CcsdptDipoleBreakdown {
        z_df: df.reduced_e1_df(vp3_df, vs_df),
        z_rpa_df: rpa0.reduced_matrix_element(df, vp3_df, vs_df),
        z_bo_bare: df.reduced_e1_df(br_p3, &br_s),
        d_ccsdpt_au: rpa0.reduced_matrix_element(df, br_p3, &br_s),
    };

    let pref = 1.0 / 3.0;
    let alpha_main = pref * d1.d_ccsdpt_au * d1.d_ccsdpt_au
        / (p1_state.e_final_au - s_state.e_final_au)
        + pref * d2.d_ccsdpt_au * d2.d_ccsdpt_au / (p3_state.e_final_au - s_state.e_final_au);

    let main_p_n = [(1, vp1_df.n), (-2, vp3_df.n)];
    let mut alpha_tail_au = 0.0;
    for &(kap, jp) in &[(1i32, 0.5f64), (-2i32, 1.5f64)] {
        let (eff_p, eff_q) = rpa0.apply_to_spinor(df, 1, jp, vs_df);
        let n_occ = *df.n_core_by_kappa.get(&kap).unwrap_or(&0);
        if let Some(spec) = df.spectrum.get(&kap) {
            for m in spec.iter().skip(n_occ) {
                if main_p_n.contains(&(kap, m.n)) {
                    continue;
                }
                let de = m.energy_au - vs_df.energy_au;
                if de <= 1.0e-8 {
                    continue;
                }
                let mut d_rpa = 0.0;
                for iq in 0..df.grid.n_quad() {
                    d_rpa += df.grid.w[iq] * (m.p[iq] * eff_p[iq] + m.q[iq] * eff_q[iq]);
                }
                alpha_tail_au += pref * df.reduced_e1_df(m, vs_df) * d_rpa / de;
            }
        }
    }
    let delta_alpha_vc_au = rpa0.delta_alpha_vc_au(df, vs_df);
    let alpha0_ccsdpt_au = alpha_main + alpha_tail_au + rpa0.alpha_core_au + delta_alpha_vc_au;

    let summary = Tier1CcsdptSummary {
        z: df.cfg.z,
        z_net: df.cfg.z_net,
        s_state,
        p1_state,
        p3_state,
        lambda_bo_s: lam_s,
        lambda_bo_p1: lam_p1,
        lambda_bo_p3: lam_p3,
        d1,
        d2,
        alpha_core_au: rpa0.alpha_core_au,
        delta_alpha_vc_au,
        alpha_tail_au,
        alpha0_ccsdpt_au,
        core_cc_iterations,
        core_cc_residual,
        scf_converged: df.scf_converged,
        rpa_converged: rpa0.converged,
        ccsd_converged,
    };
    if strict_convergence
        && !(summary.alpha0_ccsdpt_au.is_finite()
            && summary.d1.d_ccsdpt_au.is_finite()
            && summary.d2.d_ccsdpt_au.is_finite())
    {
        bail!("non-finite observable produced by 4c CBS-EA-CCSD(T) solver (Z={})", df.cfg.z);
    }
    Ok(CcsdptBruecknerBundle { summary, br_s, br_p1_spec, br_p3_spec })
}

/// Run pure ab initio 4c `DCB + QED + CBS-EA-CCSD(T)` + warm-started 4c imaginary-frequency
/// TDHF-RPA to compute both [`Tier1CcsdptSummary`] and the full dynamic polarizability curve
/// `alpha(i * xi)` plus homonuclear ground-state dispersion coefficient `C6(A, A)` (`E_h a0^6`).
///
/// Uses `n_quad` Gauss-Legendre nodes (`48` recommended; clamped to `>= 16`) on the standard
/// rational mapping `xi(t) = xi0 * (1 + t) / (1 - t)` with `xi0 = 0.25 Ha`.
/// Both principal transitions and excited/continuum `p` tail transitions are evaluated in the
/// correlated orthonormal Brueckner basis (`br_s`, `{br_p[0..n_b]} U {df_virt[n_b..]}`) using
/// Dalgarno-interchange double-dressed dynamic 4c RPA matrix elements `|<n || d_RPA(i*xi) || br_s>|^2`,
/// paired with the matching double-dressed valence-core Pauli-blocking counterterm.
pub fn compute_dcb_ccsdpt_imag_pol_and_c6(
    df: &DiracFockAtom,
    cfg: &Tier1CcsdptConfig,
    n_quad: usize,
) -> (Tier1CcsdptSummary, DcbImagPolCurve) {
    let n_quad = n_quad.max(16);
    let xi0_au = CASIMIR_POLDER_XI0_AU;
    let ws = Rpa4cWorkspace::new(df, 1);
    let rpa0 = ws.solve_imag(0.0, None);
    let CcsdptBruecknerBundle { summary, br_s, br_p1_spec, br_p3_spec } =
        run_tier1_monovalent_ccsdpt_internal(df, &rpa0, cfg, false)
            .expect("compute_dcb_ccsdpt_imag_pol_and_c6 failed on missing valence orbitals");

    let nq = df.grid.n_quad();
    let pref = 1.0 / 3.0;
    let e_s = summary.s_state.e_final_au;

    // Complete orthonormal p1/2 and p3/2 spectra:
    //   br_p_spec[0]        = principal CBS-EA-CCSD(T) Brueckner state (p1/2 or p3/2)
    //   br_p_spec[1..n_b]   = excited/continuum Brueckner p states
    //   df.spectrum[n_occ+n_b..] = orthogonal high-energy DF continuum states
    // Core p orbitals are strictly orthogonal to br_s (which lives in the virtual span).
    let channel_specs: [(i32, f64, &[DiracSpinor]); 2] =
        [(1, 0.5, &br_p1_spec), (-2, 1.5, &br_p3_spec)];
    let mut val_p_states: [Vec<(&DiracSpinor, f64)>; 2] = [Vec::new(), Vec::new()];
    let mut core_p_states: [Vec<(&DiracSpinor, f64)>; 2] = [Vec::new(), Vec::new()];

    for (slot, &(kap, _jp, br_spec)) in channel_specs.iter().enumerate() {
        for m in br_spec {
            let de = m.energy_au - e_s;
            if de > 1.0e-8 {
                val_p_states[slot].push((m, de));
            }
        }
        let n_occ = *df.n_core_by_kappa.get(&kap).unwrap_or(&0);
        let n_b = br_spec.len();
        if let Some(spec) = df.spectrum.get(&kap) {
            for m in spec.iter().skip(n_occ + n_b) {
                let de = m.energy_au - e_s;
                if de > 1.0e-8 {
                    val_p_states[slot].push((m, de));
                }
            }
        }
        for oc in df.core_orbitals.iter().filter(|c| c.kappa == kap) {
            let de = e_s - oc.energy_au;
            if de.abs() > 1.0e-8 {
                core_p_states[slot].push((oc, de));
            }
        }
    }

    let (xi_nodes, weights_jac) = casimir_polder_grid(n_quad);
    let mut alpha_imag_au = Vec::with_capacity(n_quad);
    let mut alpha_core_imag_au = Vec::with_capacity(n_quad);
    let mut all_rpa_converged = rpa0.converged;

    let dot_spinor = |v: &DiracSpinor, eff_p: &[f64], eff_q: &[f64]| -> f64 {
        let mut s = 0.0;
        for iq in 0..nq {
            s += df.grid.w[iq] * (v.p[iq] * eff_p[iq] + v.q[iq] * eff_q[iq]);
        }
        s
    };

    // Evaluate static and imaginary-frequency polarizability on the exact same double-dressed
    // orthonormal Brueckner basis with full-exchange 4c TDHF-RPA (`d_eff(+i*xi) = d_+ + i*d_-`),
    // so `alpha0_au == lim_{xi->0} alpha(i*xi)` continuously:
    //   Re[ (d_+ + i d_-)^2 / (de - i*xi) ] = [ de (d_+^2 - d_-^2) - 2 xi d_+ d_- ] / (de^2 + xi^2)
    // For Pauli-blocked core states (`e_c < e_s`, `de = e_s - e_c > 0`), `Delta_{cs} = -de`, so:
    //   Re[ (d_+ + i d_-)^2 / (-de - i*xi) ] = -[ de (d_+^2 - d_-^2) + 2 xi d_+ d_- ] / (de^2 + xi^2)
    let eval_alpha_at_rpa = |rpa: &Rpa4cSolution, xi: f64| -> f64 {
        let xi2 = xi * xi;
        let mut alpha_val = 0.0;
        let mut delta_vc = 0.0;
        for (slot, &(_kap, jp, _)) in channel_specs.iter().enumerate() {
            let ((ep, eq), (op, oq)) = rpa.apply_to_spinor_even_odd(df, 1, jp, &br_s);
            for &(m, de) in &val_p_states[slot] {
                let d_plus = dot_spinor(m, &ep, &eq);
                let d_odd = dot_spinor(m, &op, &oq);
                alpha_val += pref
                    * (de * (d_plus * d_plus - d_odd * d_odd) - 2.0 * xi * d_plus * d_odd)
                    / (de * de + xi2);
            }
            for &(oc, de) in &core_p_states[slot] {
                let d_plus = dot_spinor(oc, &ep, &eq);
                let d_odd = dot_spinor(oc, &op, &oq);
                delta_vc -= pref
                    * (de * (d_plus * d_plus - d_odd * d_odd) + 2.0 * xi * d_plus * d_odd)
                    / (de * de + xi2);
            }
        }
        alpha_val + rpa.alpha_core_au + delta_vc
    };
    let alpha0_curve = eval_alpha_at_rpa(&rpa0, 0.0);
    let mut warm: Option<Rpa4cSolution> = Some(rpa0);

    for &xi in &xi_nodes {
        let rpa_xi = ws.solve_imag(xi, warm.as_ref());
        all_rpa_converged &= rpa_xi.converged;
        let alpha_tot = eval_alpha_at_rpa(&rpa_xi, xi);

        alpha_imag_au.push(alpha_tot);
        alpha_core_imag_au.push(rpa_xi.alpha_core_au);
        warm = Some(rpa_xi);
    }

    let c6_homo_au = casimir_polder_integral(&weights_jac, &alpha_imag_au, &alpha_imag_au);

    let curve = DcbImagPolCurve {
        z: df.cfg.z,
        z_net: df.cfg.z_net,
        n_quad,
        xi0_au,
        xi_nodes,
        weights_jac,
        alpha_imag_au,
        alpha_core_imag_au,
        alpha0_au: alpha0_curve,
        c6_homo_au,
        all_rpa_converged,
    };
    (summary, curve)
}

/// Assemble the SPD polarization matrix `M_k(i*Omega) = (1/(2k+1)) sum_{a, m} [2*Delta / (Delta^2 + Omega^2)] b_{am} b_{am}^T`.
pub(super) fn build_polarization_matrix_imag(
    rk: usize,
    inv_2kp1: f64,
    k: usize,
    omega: f64,
    hole_channels: &[HoleDressedChannel],
    cs: &CoulombSpace,
) -> Mat<f64> {
    let mut m_mat = Mat::<f64>::zeros(rk, rk);
    if rk == 0 {
        return m_mat;
    }
    let om2 = omega * omega;
    for hc in hole_channels {
        let ea = cs.orbs[hc.core_idx].energy_au;
        let b_list = &hc.b_dressed[k];
        for (im, b_opt) in b_list.iter().enumerate() {
            let Some(b) = b_opt else { continue };
            let delta = hc.energies[im] - ea;
            if delta <= 1.0e-12 {
                continue;
            }
            let w = inv_2kp1 * (2.0 * delta) / (delta * delta + om2);
            for i in 0..rk {
                let wi = w * b[i];
                for j in i..rk {
                    m_mat[(i, j)] += wi * b[j];
                }
            }
        }
    }
    for i in 0..rk {
        for j in 0..i {
            m_mat[(i, j)] = m_mat[(j, i)];
        }
    }
    m_mat
}

/// Assemble real-frequency polarization matrix `M_k(omega_real) = (1/(2k+1)) sum_{a, m} [2*Delta / (Delta^2 - omega^2)] b_{am} b_{am}^T`
/// for Cauchy Q-III pole crossing (`|omega_real| < min core gap`).
pub(super) fn build_polarization_matrix_real(
    rk: usize,
    inv_2kp1: f64,
    k: usize,
    omega_real: f64,
    hole_channels: &[HoleDressedChannel],
    cs: &CoulombSpace,
) -> Mat<f64> {
    let mut m_mat = Mat::<f64>::zeros(rk, rk);
    if rk == 0 {
        return m_mat;
    }
    let om2 = omega_real * omega_real;
    for hc in hole_channels {
        let ea = cs.orbs[hc.core_idx].energy_au;
        let b_list = &hc.b_dressed[k];
        for (im, b_opt) in b_list.iter().enumerate() {
            let Some(b) = b_opt else { continue };
            let delta = hc.energies[im] - ea;
            let denom = delta * delta - om2;
            if denom.abs() < 1.0e-10 {
                continue;
            }
            let w = inv_2kp1 * (2.0 * delta) / denom;
            for i in 0..rk {
                let wi = w * b[i];
                for j in i..rk {
                    m_mat[(i, j)] += wi * b[j];
                }
            }
        }
    }
    for i in 0..rk {
        for j in 0..i {
            m_mat[(i, j)] = m_mat[(j, i)];
        }
    }
    m_mat
}

/// Compute `W = M (I + M)^{-1} = I - (I + M)^{-1}` stably via Cholesky (with symmetric-eigen fallback).
pub(super) fn screen_response_matrix(m_mat: &Mat<f64>) -> Mat<f64> {
    let n = m_mat.nrows();
    let mut ipm = m_mat.clone();
    for i in 0..n {
        ipm[(i, i)] += 1.0;
    }
    if let Some(l_mat) = crate::linalg::cholesky_lower(&ipm) {
        let eye = Mat::<f64>::identity(n, n);
        if let Some(l_inv) = crate::linalg::solve_lower_triangular_mat(&l_mat, &eye) {
            let inv = crate::linalg::matmul_tr_a(&l_inv, &l_inv);
            let mut w = -inv;
            for i in 0..n {
                w[(i, i)] += 1.0;
            }
            return crate::linalg::symmetrize(&w);
        }
    }
    // Symmetric eigen fallback for rare near-indefinite real-frequency poles
    let (eig_vals, eig_vecs) = crate::linalg::symmetric_eigen(m_mat);
    let mut w = Mat::<f64>::zeros(n, n);
    for col in 0..n {
        let lam = eig_vals[col];
        let denom = 1.0 + lam;
        let f = if denom.abs() > 1.0e-12 { lam / denom } else { 0.0 };
        for i in 0..n {
            let fi = f * eig_vecs[(i, col)];
            for j in 0..n {
                w[(i, j)] += fi * eig_vecs[(j, col)];
            }
        }
    }
    crate::linalg::symmetrize(&w)
}

/// One step `(l_cc, n_virt_cc, r_max_bohr)` on a 4c DCB numerical convergence ladder (Phase 6.1).
#[derive(Debug, Clone, Serialize)]
pub struct ConvergenceLadderStep {
    pub l_cc: usize,
    pub n_virt_cc: usize,
    pub r_max_bohr: f64,
    pub i_s_cm: f64,
    pub d1_au: f64,
    pub d2_au: f64,
    pub alpha0_au: f64,
    pub converged: bool,
}

/// Multi-step numerical convergence ladder for a four-component DCB+QED+CBS-EA-CCSD(T) solve.
///
/// Spreads report basis/truncation sensitivity ONLY (`uncertainty_kind =
/// "numerical_truncation_sensitivity"`) and carry `ModelDiscrepancyUnquantified` so missing
/// physics (such as omitted full iterative triples or QED self-energy higher orders) is never
/// conflated with numerical discretization spread.
#[derive(Debug, Clone, Serialize)]
pub struct DcbConvergenceLadder {
    pub z: u32,
    pub z_net: u32,
    pub uncertainty_kind: String,
    pub model_discrepancy_status: crate::provenance::ModelDiscrepancyStatus,
    pub steps: Vec<ConvergenceLadderStep>,
    pub i_s_spread_cm: f64,
    pub i_s_last_step_cm: f64,
    pub d1_spread_au: f64,
    pub d2_spread_au: f64,
    pub alpha0_spread_au: f64,
    pub nuclear_radius_sensitivity: Option<NuclearRadiusSensitivity>,
}

/// Default three-step `(l_cc, n_virt_cc, r_max_bohr)` ladder for fast numerical sensitivity checks.
pub fn default_dcb_ladder_steps() -> Vec<(usize, usize, f64)> {
    vec![(3, 14, 40.0), (4, 18, 45.0), (5, 22, 50.0)]
}

/// Evaluate a 4c DCB numerical convergence ladder over successive `(l_cc, n_virt_cc, r_max_bohr)`
/// configurations in one call, explicitly labeling the spread as numerical/truncation sensitivity.
pub fn compute_dcb_convergence_ladder(
    z: u32,
    mass_number_a: Option<u32>,
    z_net: u32,
    ladder_steps: &[(usize, usize, f64)],
) -> Result<DcbConvergenceLadder> {
    anyhow::ensure!(
        ladder_steps.len() >= 2,
        "convergence ladder requires at least 2 (l_cc, n_virt_cc, r_max) steps"
    );
    let mut steps = Vec::with_capacity(ladder_steps.len());
    let mut last_df: Option<DiracFockAtom> = None;

    for &(l_cc, n_virt_cc, r_max) in ladder_steps {
        let mut dcb_cfg = crate::dcb::dirac_fock::DcbConfig::standard(z, mass_number_a, z_net);
        dcb_cfg.r_max = r_max;
        dcb_cfg.n_spans = if r_max <= 42.0 {
            30
        } else if r_max <= 47.0 {
            34
        } else {
            38
        };
        dcb_cfg.order_k = 8;
        dcb_cfg.n_gauss = 9;
        dcb_cfg.l_max = l_cc + 1;
        let df = DiracFockAtom::solve(dcb_cfg);
        let ccsd_cfg = Tier1CcsdptConfig { l_cc, n_virt_cc, ..Tier1CcsdptConfig::default() };
        let sum = try_run_tier1_monovalent_ccsdpt(&df, &ccsd_cfg)?;
        steps.push(ConvergenceLadderStep {
            l_cc,
            n_virt_cc,
            r_max_bohr: r_max,
            i_s_cm: -sum.s_state.e_final_au * HA_TO_CM,
            d1_au: sum.d1.d_ccsdpt_au.abs(),
            d2_au: sum.d2.d_ccsdpt_au.abs(),
            alpha0_au: sum.alpha0_ccsdpt_au,
            converged: sum.scf_converged && sum.rpa_converged && sum.ccsd_converged,
        });
        last_df = Some(df);
    }

    let spread = |vals: &[f64]| -> f64 {
        let lo = vals.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        (hi - lo).max(0.0)
    };
    let is_vals: Vec<f64> = steps.iter().map(|s| s.i_s_cm).collect();
    let d1_vals: Vec<f64> = steps.iter().map(|s| s.d1_au).collect();
    let d2_vals: Vec<f64> = steps.iter().map(|s| s.d2_au).collect();
    let a0_vals: Vec<f64> = steps.iter().map(|s| s.alpha0_au).collect();
    let n = steps.len();
    let i_s_last_step_cm = (steps[n - 1].i_s_cm - steps[n - 2].i_s_cm).abs();
    let nuc = last_df.as_ref().and_then(|df| compute_nuclear_radius_sensitivity(df, mass_number_a));

    Ok(DcbConvergenceLadder {
        z,
        z_net,
        uncertainty_kind: "numerical_truncation_sensitivity".to_string(),
        model_discrepancy_status:
            crate::provenance::ModelDiscrepancyStatus::ModelDiscrepancyUnquantified,
        steps,
        i_s_spread_cm: spread(&is_vals),
        i_s_last_step_cm,
        d1_spread_au: spread(&d1_vals),
        d2_spread_au: spread(&d2_vals),
        alpha0_spread_au: spread(&a0_vals),
        nuclear_radius_sensitivity: nuc,
    })
}
