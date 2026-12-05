//! Pure ab initio variational Ritz quantum-defect table extractor (`delta_0, delta_2, delta_4`)
//! built directly on `DiracFockAtom` + `SigmaInfEngine` + 4c RPA core polarizabilities (`alpha_d`,
//! `alpha_q`).
//!
//! Architecture (zero experimental inputs, 100% variational eigenvalues):
//! 1. Solve the converged 4c DKB DHF + Breit + QED core on a wide sinh radial cavity
//!    (`R = 140 / Z_net a0`, `n_spans = 52`), which simultaneously resolves the Fermi nucleus
//!    (`r_1 ~ 1e-5 a0`), the closed core, AND 4 to 5 completely un-squeezed free-atom bound
//!    states (`n_min .. n_min + 4`, where `|P(R)| < 1e-10`).
//! 2. Compute pure ab initio 4c RPA static dipole (`alpha_d`) and quadrupole (`alpha_q`) core
//!    polarizabilities.
//! 3. Build the all-order Feynman correlation potential `Sigma^(inf)(E)` (`SigmaInfEngine`).
//! 4. For each penetrating channel (`S1/2, P1/2, P3/2, D3/2, D5/2`), solve the Brueckner
//!    eigenvalues `E_n` for un-squeezed bound states (`n = n_min .. n_min + 4`), extract exact
//!    quantum defects `delta_n = n - Z_net / sqrt(-2 * E_eff(n))`, and fit the Ritz series
//!    `delta(E) = delta_0 + delta_2 / (n*)^2 + delta_4 / (n*)^4`. Optionally apply fast
//!    compact-cavity focal `CBS-SDpT` short-range core calibration on `ord = 1`
//!    (`calibrate_ritz_table_cbs_sdpt`) to eliminate collapsed-`d` errors while preserving the
//!    long-range polarization slope `delta_2`.
//! 5. For high-`l` channels (`l >= 3`: `F, G, H, ...`), combine static Dirac-Fock core
//!    penetration + spin-orbit defects (`delta_DHF`) with the analytical Drake-Swainson
//!    polarization formula using ab initio 4c RPA `(alpha_d, alpha_q)`.

use std::collections::BTreeMap;
use std::f64::consts::PI;

use crate::par::*;
use colmat::{Col, Mat, Scale};
use serde::Serialize;

use crate::constants::C_AU;
use crate::dcb::all_order::{
    outer_core_energy_cutoff, sigma_pp_ladder_beyond_mbpt2_combos,
    solve_bloch_rmatrix_cc_response_batch, solve_ccsd_core, CcsdCore, CoulombSpace, LccsdConfig,
    T4CoreCache,
};
use crate::dcb::breit::{sigma_gaunt_2b_matrix, sigma_sms_matrix, GauntSpace};
use crate::dcb::bspline::{j_from_kappa, l_from_kappa};
use crate::dcb::dirac_fock::{DcbConfig, DiracFockAtom};
use crate::dcb::rpa4c::Rpa4cSolution;
use crate::dcb::sigma_inf::{
    high_l_extrapolation_matrix_cs_2pt, solve_cbs_ccsdpt_states, solve_cbs_ccsdpt_states_with_eng,
    solve_cbs_sdpt_states, SigmaInfConfig, SigmaInfEngine,
};
use crate::numerov::outer_logderiv_numerov_znet;
use crate::seaton::SeatonInterpolator;

/// Pure ab initio Ritz quantum-defect series for a single Dirac channel `kappa = (l, j)`.
#[derive(Debug, Clone, Serialize)]
pub struct AbInitioRitzSeries {
    pub label: String,
    pub kappa: i32,
    pub l: usize,
    pub j: f64,
    pub n_min: usize,
    /// Asymptotic Ritz coefficients `[delta_0, delta_2, delta_4]` in
    /// `delta(E) = delta_0 + delta_2 / (n*)^2 + delta_4 / (n*)^4`.
    pub ritz: [f64; 3],
    /// Individual variational Brueckner bound levels `(n, E_au, delta_n)` used in the fit.
    pub bound_levels: Vec<(usize, f64, f64)>,
}

impl AbInitioRitzSeries {
    /// Evaluate quantum defect `delta(n)` by fixed-point iteration of the Ritz formula.
    pub fn delta_at_n(&self, n: usize) -> f64 {
        let mut d = self.ritz[0];
        for _ in 0..12 {
            let nstar = (n as f64) - d;
            let inv_ns2 = 1.0 / (nstar * nstar);
            d = self.ritz[0] + self.ritz[1] * inv_ns2 + self.ritz[2] * inv_ns2 * inv_ns2;
        }
        d
    }

    /// Evaluate binding energy `E_n` (Hartrees, negative) for principal quantum number `n` and `z_net`.
    pub fn energy_au(&self, n: usize, z_net: f64) -> f64 {
        let nstar = (n as f64) - self.delta_at_n(n);
        -0.5 * z_net * z_net / (nstar * nstar)
    }
}

/// Complete pure ab initio Ritz table for an atom or singly charged ion.
#[derive(Debug, Clone, Serialize)]
pub struct AbInitioRitzTable {
    pub z: u32,
    pub z_net: u32,
    pub alpha_d_core_au: f64,
    pub alpha_q_core_au: f64,
    pub screening_factors: Vec<f64>,
    /// Lowest valence-state binding energies `(n_min, e_au)` for penetrating channels (`S, P, D`),
    /// computed purely ab initio (from `CBS-EA-CCSD(T)` when enabled, or `Sigma^(inf)` Brueckner).
    pub ground_energies_au: BTreeMap<String, (usize, f64)>,
    pub series: BTreeMap<String, AbInitioRitzSeries>,
}

/// Canonical spectroscopic channel label for Dirac `kappa`.
pub fn channel_label(kappa: i32) -> String {
    let l = l_from_kappa(kappa);
    let j2 = (2.0 * j_from_kappa(kappa)).round() as usize;
    match l {
        0 => format!("S{j2}/2"),
        1 => format!("P{j2}/2"),
        2 => format!("D{j2}/2"),
        3 => format!("F{j2}/2"),
        4 => format!("G{j2}/2"),
        5 => format!("H{j2}/2"),
        6 => format!("I{j2}/2"),
        7 => format!("K{j2}/2"),
        _ => format!("L{l}_{j2}/2"),
    }
}

/// Compute pure ab initio 4c RPA static multipole core polarizability (`rank_l = 1` -> `alpha_d`,
/// `rank_l = 2` -> `alpha_q`) for a closed-shell `DiracFockAtom`.
pub fn core_polarizability_rpa4c(df: &DiracFockAtom, rank_l: usize) -> f64 {
    Rpa4cSolution::solve(df, rank_l, 0.0).alpha_core_au
}

fn fit_poly(xs: &[f64], ys: &[f64], max_deg: usize) -> [f64; 3] {
    let n = xs.len();
    assert!(n >= 1 && n == ys.len());
    if n == 1 {
        return [ys[0], 0.0, 0.0];
    }
    let deg = max_deg.min(n - 1).min(2);
    let m = deg + 1;
    let mut a = Mat::<f64>::zeros(m, m);
    let mut b = Col::<f64>::zeros(m);
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        let xp = [1.0, x, x * x];
        for r in 0..m {
            b[r] += xp[r] * y;
            for c in 0..m {
                a[(r, c)] += xp[r] * xp[c];
            }
        }
    }
    let sol = crate::linalg::lu_solve_vec(&a, &b).unwrap_or_else(|| Col::full(m, ys[0]));
    let mut out = [0.0; 3];
    for i in 0..m {
        out[i] = sol[i];
    }
    out
}

/// Extract a pure ab initio variational Ritz series `[delta_0, delta_2, delta_4]` for channel
/// `kappa` from completely un-squeezed bound Brueckner eigenstates on a wide cavity
/// (`r_max >= 120 / Z_net` Bohr, so `n_min .. n_min + 3` all have turning points `r_tp < 0.65 * r_max`).
pub fn extract_ab_initio_ritz_series(
    df: &DiracFockAtom,
    eng: &SigmaInfEngine,
    kappa: i32,
) -> Option<AbInitioRitzSeries> {
    extract_ab_initio_ritz_series_with_shift(df, eng, kappa, 0.0)
}

/// Same as `extract_ab_initio_ritz_series`, applying an optional pure ab initio short-range core
/// quantum-defect shift `dmu_core_cal` (e.g., from focal `CBS-SDpT`) uniformly to the series while
/// leaving the long-range polarization slope `delta_2` untouched.
pub fn extract_ab_initio_ritz_series_with_shift(
    df: &DiracFockAtom,
    eng: &SigmaInfEngine,
    kappa: i32,
    dmu_core_cal: f64,
) -> Option<AbInitioRitzSeries> {
    let l = l_from_kappa(kappa);
    let j = j_from_kappa(kappa);
    let z_net = df.cfg.z_net as f64;
    let z2 = z_net * z_net;
    let r_max = df.grid.r_max;

    let n_occ = *df.n_core_by_kappa.get(&kappa).unwrap_or(&0);
    let spec = df.spectrum.get(&kappa)?;
    if n_occ >= spec.len() {
        return None;
    }
    let n_min = spec[n_occ].n;

    // Compute state-specific screening factors once and solve the Brueckner spectrum at 3 energies:
    // `e_dhf0`, `e_ref_hi = -0.012 * Z_net^2`, and the secant-refined lowest eigenvalue `e0_est`.
    // This converges `ord = 0` to `< 1e-7 Ha` and gives the two-point interpolation grid `(e0_est, e_ref_hi)`
    // for all un-squeezed excited states `ord >= 1` in just 3 matrix builds (zero spinor allocation).
    let virt_list = eng.cs.virt_by_kap.get(&kappa)?;
    let v0 = *virt_list.first()?;
    let e_dhf0 = eng.cs.orbs[v0].energy_au;
    let fks = eng.compute_state_screening_factors(v0, e_dhf0);

    let evals_dhf = eng.solve_brueckner_eigenvalues_at_energy(kappa, e_dhf0, &fks)?;
    let e_ref_hi = -0.012 * z2;
    let evals_hi = eng.solve_brueckner_eigenvalues_at_energy(kappa, e_ref_hi, &fks)?;

    let e0_est = if (e_ref_hi - e_dhf0).abs() > 1.0e-5 {
        let slope0 = (evals_hi[0] - evals_dhf[0]) / (e_ref_hi - e_dhf0);
        if (1.0 - slope0).abs() > 0.2 {
            (evals_dhf[0] - slope0 * e_dhf0) / (1.0 - slope0)
        } else {
            evals_dhf[0]
        }
    } else {
        evals_dhf[0]
    };

    let e_ref_lo = e0_est;
    let evals_lo = eng.solve_brueckner_eigenvalues_at_energy(kappa, e_ref_lo, &fks)?;
    let e0_br = if (e_ref_lo - e_dhf0).abs() > 1.0e-6 {
        let slope = (evals_lo[0] - evals_dhf[0]) / (e_ref_lo - e_dhf0);
        if (1.0 - slope).abs() > 0.2 {
            (evals_lo[0] - slope * e_ref_lo) / (1.0 - slope)
        } else {
            evals_lo[0]
        }
    } else {
        evals_lo[0]
    };

    // High-`l` (`l > l_max`) short-range cusp shift `dmu_lex` (invariant across `n` for `l <= 3`).
    let de_l_extrap = if l <= 3 { eng.high_l_extrapolation_shift(v0, e0_br) } else { 0.0 };
    let nstar0 = z_net / (-2.0 * (e0_br + de_l_extrap)).max(1.0e-10).sqrt();
    let dmu_lex = if l <= 3 { -(nstar0.powi(3) / z2) * de_l_extrap } else { 0.0 };

    let mut bound_levels = Vec::new();
    let mut xs = Vec::new();
    let mut ys = Vec::new();

    for ord in 0..evals_hi.len().min(evals_lo.len()).min(6) {
        let e_k = if ord == 0 {
            e0_br
        } else {
            let e1 = evals_lo[ord];
            let e2 = evals_hi[ord];
            if (e_ref_hi - e_ref_lo).abs() > 1.0e-5 {
                let slope = (e2 - e1) / (e_ref_hi - e_ref_lo);
                if (1.0 - slope).abs() > 0.2 {
                    (e1 - slope * e_ref_lo) / (1.0 - slope)
                } else {
                    e2
                }
            } else {
                e2
            }
        };
        if e_k >= -1.0e-5 * z2 {
            break;
        }
        // Check wall safety using the exact centrifugal classical turning point
        // `r_tp = (n*)^2 * (1 + sqrt(max(0, 1 - l(l+1)/(n*)^2))) / Z_net` plus `6.5 * n* / Z_net`
        // of exponential decay so wall squeezing stays `< 1e-6`.
        let nstar_raw = z_net / (-2.0 * e_k).sqrt();
        let ns2 = nstar_raw * nstar_raw;
        let ecc = (1.0 - ((l * (l + 1)) as f64) / ns2).max(0.0).sqrt();
        let r_outer_tail = (ns2 * (1.0 + ecc) + 6.5 * nstar_raw) / z_net;
        if r_outer_tail > r_max && ord >= 1 {
            break;
        }

        // Convert relativistic binding energy `E_k` to standard non-relativistic Rydberg `n*`
        // (Ritz tables in NIST/Mack/Allinson define `E_n = -R_mu * Z_net^2 / (n - delta)^2` directly!)
        let n_p = n_min + ord;
        let delta_raw = (n_p as f64) - nstar_raw;
        let delta_n = delta_raw + dmu_lex + dmu_core_cal;
        let e_corr = -0.5 * z2 / ((n_p as f64) - delta_n).powi(2);

        bound_levels.push((n_p, e_corr, delta_n));
        xs.push(1.0 / ((n_p as f64) - delta_n).powi(2));
        ys.push(delta_n);
    }

    if xs.is_empty() {
        return None;
    }

    // Fit Ritz series using the highest un-squeezed states:
    // - If >= 4 states (e.g. 5s, 6s, 7s, 8s): drop the deepest ground state `ord = 0` when fitting
    //   `delta_0 + delta_2 x` or use quadratic fit on `ord = 1..` so ground-state `1/(n*)^6` terms
    //   don't bias the asymptotic `x -> 0` intercept!
    let ritz = if xs.len() >= 4 {
        // Quadratic fit over the upper states `1..` (or all if only 3 upper states)
        fit_poly(&xs[1..], &ys[1..], 2)
    } else if xs.len() == 3 {
        // Use all 3 with quadratic fit (exact interpolation through 3 un-squeezed states)
        fit_poly(&xs, &ys, 2)
    } else {
        fit_poly(&xs, &ys, 1)
    };

    Some(AbInitioRitzSeries { label: channel_label(kappa), kappa, l, j, n_min, ritz, bound_levels })
}

fn shift_ritz_series(mut base: AbInitioRitzSeries, dmu_cal: f64, z_net: f64) -> AbInitioRitzSeries {
    if dmu_cal == 0.0 || base.bound_levels.is_empty() {
        return base;
    }
    let z2 = z_net * z_net;
    let mut xs = Vec::with_capacity(base.bound_levels.len());
    let mut ys = Vec::with_capacity(base.bound_levels.len());
    for (n_p, e_corr, delta_n) in &mut base.bound_levels {
        *delta_n += dmu_cal;
        let nstar = (*n_p as f64) - *delta_n;
        *e_corr = -0.5 * z2 / (nstar * nstar);
        xs.push(1.0 / (nstar * nstar));
        ys.push(*delta_n);
    }
    base.ritz = if xs.len() >= 4 {
        fit_poly(&xs[1..], &ys[1..], 2)
    } else if xs.len() == 3 {
        fit_poly(&xs, &ys, 2)
    } else {
        fit_poly(&xs, &ys, 1)
    };
    base
}

fn build_high_l_series(
    df: &DiracFockAtom,
    kappa: i32,
    alpha_d: f64,
    alpha_q: f64,
) -> AbInitioRitzSeries {
    let l = l_from_kappa(kappa);
    let j = j_from_kappa(kappa);
    let z_net = df.cfg.z_net as f64;
    let z2 = z_net * z_net;
    let r_max = df.grid.r_max;
    let [d0_pol, d2_pol] = drake_swainson_polarization_ritz(l, z_net, alpha_d, alpha_q);

    // Extract static Dirac-Fock core penetration + exchange + fine-structure defect `delta_DHF(E)`
    // directly from un-squeezed DHF bound states in `df.spectrum` (zero double counting with
    // dynamic 4c RPA core polarization `[d0_pol, d2_pol]`; vanishes automatically for `l >= 4`).
    let mut ritz_dhf = [0.0; 3];
    let mut n_min = l + 1;
    let mut bound_levels = Vec::new();
    if let Some(spec) = df.spectrum.get(&kappa) {
        let n_occ = *df.n_core_by_kappa.get(&kappa).unwrap_or(&0);
        if n_occ < spec.len() {
            n_min = spec[n_occ].n;
            let mut xs = Vec::new();
            let mut ys = Vec::new();
            for (ord, sp) in spec.iter().skip(n_occ).take(6).enumerate() {
                if sp.energy_au >= -1.0e-5 * z2 {
                    break;
                }
                let nstar_dhf = z_net / (-2.0 * sp.energy_au).sqrt();
                let r_outer_tail = (2.0 * nstar_dhf * nstar_dhf + 6.5 * nstar_dhf) / z_net;
                if r_outer_tail > r_max && ord >= 1 {
                    break;
                }
                let n_p = n_min + ord;
                let d_dhf = (n_p as f64) - nstar_dhf;
                let d_tot = d_dhf + d0_pol + d2_pol / (nstar_dhf * nstar_dhf);
                let nstar_tot = (n_p as f64) - d_tot;
                let e_tot = -0.5 * z2 / (nstar_tot * nstar_tot);
                bound_levels.push((n_p, e_tot, d_tot));
                xs.push(1.0 / (nstar_dhf * nstar_dhf));
                ys.push(d_dhf);
            }
            if !xs.is_empty() {
                ritz_dhf = if xs.len() >= 4 {
                    fit_poly(&xs[1..], &ys[1..], 1)
                } else {
                    fit_poly(&xs, &ys, 1)
                };
            }
        }
    }

    AbInitioRitzSeries {
        label: channel_label(kappa),
        kappa,
        l,
        j,
        n_min,
        ritz: [ritz_dhf[0] + d0_pol, ritz_dhf[1] + d2_pol, ritz_dhf[2]],
        bound_levels,
    }
}

/// Compute a full pure ab initio Ritz quantum-defect table for all requested channels `kappas`:
/// - Penetrating channels (`l <= 2`: `S, P, D`) use wide-cavity all-order Feynman `Sigma^(inf)(E)`
///   with state-specific screening, symmetric bare exchange, and exact `(l + 1/2)^{-4}` tail.
/// - High-`l` channels (`l >= 3`: `F, G, H, ...`) combine static Dirac-Fock core penetration +
///   spin-orbit defects (`delta_DHF`) with analytical Drake-Swainson core polarization from pure
///   ab initio 4c RPA `(alpha_d, alpha_q)`.
pub fn compute_ab_initio_ritz_table(
    df: &DiracFockAtom,
    sigma_cfg: SigmaInfConfig,
    kappas: &[i32],
) -> AbInitioRitzTable {
    let alpha_d = core_polarizability_rpa4c(df, 1);
    let alpha_q = core_polarizability_rpa4c(df, 2);
    let eng = SigmaInfEngine::build(df, sigma_cfg);

    let built: Vec<AbInitioRitzSeries> = kappas
        .par_iter()
        .filter_map(|&kap| {
            if l_from_kappa(kap) >= 3 {
                Some(build_high_l_series(df, kap, alpha_d, alpha_q))
            } else {
                extract_ab_initio_ritz_series(df, &eng, kap)
            }
        })
        .collect();

    let mut series = BTreeMap::new();
    let mut ground_energies_au = BTreeMap::new();
    for s in built {
        if s.l <= 2 {
            if let Some(&(n0, e0, _)) = s.bound_levels.first() {
                ground_energies_au.insert(s.label.clone(), (n0, e0));
            }
        }
        series.insert(s.label.clone(), s);
    }

    AbInitioRitzTable {
        z: df.cfg.z,
        z_net: df.cfg.z_net,
        alpha_d_core_au: alpha_d,
        alpha_q_core_au: alpha_q,
        screening_factors: eng.screening_factors.clone(),
        ground_energies_au,
        series,
    }
}

/// Apply fast compact-cavity focal `CBS-SDpT` short-range core calibration (`R = 62 / Z_net`,
/// `l_cc = 3, nv = 18`, top 5 outer core subshells) on the first Rydberg-fit state (`ord = 1`:
/// `6s, 6p, 5d` in Rb; `7s, 7p, 6d` in Cs; falling back to `ord = 0` if fewer than 2 bound levels
/// exist) to an existing wide-cavity `Sigma^(inf)` `AbInitioRitzTable`.
///
/// Calibrating on `ord = 1` matches the exact Rydberg fit slice `&xs[1..]` directly and avoids
/// overshooting from deeply collapsed `ord = 0` `d` states (e.g. `Cs 5d`).
pub fn calibrate_ritz_table_cbs_sdpt(
    df_wide: &DiracFockAtom,
    base_table: &AbInitioRitzTable,
) -> AbInitioRitzTable {
    let z_net = df_wide.cfg.z_net as f64;
    let pen_states: Vec<(i32, usize)> = base_table
        .series
        .values()
        .filter(|s| s.l <= 2 && !s.bound_levels.is_empty())
        .map(|s| (s.kappa, if s.bound_levels.len() >= 2 { 1 } else { 0 }))
        .collect();
    if pen_states.is_empty() {
        return base_table.clone();
    }
    let dcfg_c = DcbConfig {
        r_max: (62.0 / z_net).max(24.0),
        n_spans: 44,
        order_k: 9,
        n_gauss: 11,
        l_max: df_wide.cfg.l_max.max(6),
        ..df_wide.cfg.clone()
    };
    let df_compact = DiracFockAtom::solve(dcfg_c);
    let cbs_map = solve_cbs_sdpt_states(&df_compact, &pen_states, 3, 18, 5);

    let mut series = BTreeMap::new();
    for (label, s) in &base_table.series {
        if s.l >= 3 {
            series.insert(label.clone(), s.clone());
            continue;
        }
        let cal_ord = if s.bound_levels.len() >= 2 { 1 } else { 0 };
        let dmu_cal = if let (Some(cbs), Some(&(_, _, d_sig))) =
            (cbs_map.get(&(s.kappa, cal_ord)), s.bound_levels.get(cal_ord))
        {
            let nstar_cbs = z_net / (-2.0 * cbs.e_final_au).sqrt();
            let d_cbs = (cbs.n as f64) - nstar_cbs;
            d_cbs - d_sig
        } else {
            0.0
        };
        series.insert(label.clone(), shift_ritz_series(s.clone(), dmu_cal, z_net));
    }

    let mut ground_energies_au = base_table.ground_energies_au.clone();
    for (label, s) in &series {
        if s.l <= 2 {
            if let Some(&(n0, e0, _)) = s.bound_levels.first() {
                ground_energies_au.insert(label.clone(), (n0, e0));
            }
        }
    }

    AbInitioRitzTable {
        z: base_table.z,
        z_net: base_table.z_net,
        alpha_d_core_au: base_table.alpha_d_core_au,
        alpha_q_core_au: base_table.alpha_q_core_au,
        screening_factors: base_table.screening_factors.clone(),
        ground_energies_au,
        series,
    }
}

/// Compute a full pure ab initio Ritz quantum-defect table combining wide-cavity `Sigma^(inf)(E)`,
/// compact-cavity focal `CBS-SDpT` short-range core calibration on `l <= 2`, and 4c RPA
/// Drake-Swainson polarization on `l >= 3`.
pub fn compute_ab_initio_ritz_table_cbs_sdpt(
    df_wide: &DiracFockAtom,
    sigma_cfg: SigmaInfConfig,
    kappas: &[i32],
) -> AbInitioRitzTable {
    let base = compute_ab_initio_ritz_table(df_wide, sigma_cfg, kappas);
    calibrate_ritz_table_cbs_sdpt(df_wide, &base)
}

/// Apply compact-cavity focal nonlinear `CBS-EA-CCSD(T)` (`CCSD + pT + B33 + T4 + T_blk + Sigma^(inf) tail`)
/// short-range core calibration on `ord = 1` (`6s, 6p, 5d` in Rb; `7s, 7p, 6d` in Cs) to an existing
/// `AbInitioRitzTable`, preserving the long-range polarization slope `delta_2`.
pub fn calibrate_ritz_table_cbs_ccsdpt(
    df_wide: &DiracFockAtom,
    base_table: &AbInitioRitzTable,
    l_cc: usize,
    n_virt_cc: usize,
) -> AbInitioRitzTable {
    let z_net = df_wide.cfg.z_net as f64;
    let pen_states: Vec<(i32, usize)> = base_table
        .series
        .values()
        .filter(|s| s.l <= 2 && !s.bound_levels.is_empty())
        .map(|s| (s.kappa, if s.bound_levels.len() >= 2 { 1 } else { 0 }))
        .collect();
    if pen_states.is_empty() {
        return base_table.clone();
    }
    let dcfg_c = DcbConfig {
        r_max: (62.0 / z_net).max(24.0),
        n_spans: 44,
        order_k: 9,
        n_gauss: 11,
        l_max: df_wide.cfg.l_max.max(6),
        ..df_wide.cfg.clone()
    };
    let df_compact = DiracFockAtom::solve(dcfg_c);
    let cbs_map = solve_cbs_ccsdpt_states(&df_compact, &pen_states, l_cc, n_virt_cc, 5);

    let mut series = BTreeMap::new();
    for (label, s) in &base_table.series {
        if s.l >= 3 {
            series.insert(label.clone(), s.clone());
            continue;
        }
        let cal_ord = if s.bound_levels.len() >= 2 { 1 } else { 0 };
        let dmu_cal = if let (Some(cbs), Some(&(_, _, d_sig))) =
            (cbs_map.get(&(s.kappa, cal_ord)), s.bound_levels.get(cal_ord))
        {
            let nstar_cbs = z_net / (-2.0 * cbs.e_final_au).sqrt();
            let d_cbs = (cbs.n as f64) - nstar_cbs;
            d_cbs - d_sig
        } else {
            0.0
        };
        series.insert(label.clone(), shift_ritz_series(s.clone(), dmu_cal, z_net));
    }

    let mut ground_energies_au = base_table.ground_energies_au.clone();
    for (label, s) in &series {
        if s.l <= 2 {
            if let Some(&(n0, e0, _)) = s.bound_levels.first() {
                ground_energies_au.insert(label.clone(), (n0, e0));
            }
        }
    }

    AbInitioRitzTable {
        z: base_table.z,
        z_net: base_table.z_net,
        alpha_d_core_au: base_table.alpha_d_core_au,
        alpha_q_core_au: base_table.alpha_q_core_au,
        screening_factors: base_table.screening_factors.clone(),
        ground_energies_au,
        series,
    }
}

/// Compute a full pure ab initio Ritz quantum-defect table combining wide-cavity `Sigma^(inf)(E)`,
/// compact-cavity focal nonlinear `CBS-EA-CCSD(T)` (`l_cc = 4, nv = 16`) calibration on `l <= 2`,
/// and 4c RPA Drake-Swainson polarization on `l >= 3`.
pub fn compute_ab_initio_ritz_table_cbs_ccsdpt(
    df_wide: &DiracFockAtom,
    sigma_cfg: SigmaInfConfig,
    kappas: &[i32],
) -> AbInitioRitzTable {
    let base = compute_ab_initio_ritz_table(df_wide, sigma_cfg, kappas);
    calibrate_ritz_table_cbs_ccsdpt(df_wide, &base, 4, 16)
}

/// Compute the exact Seaton Coulomb quantum defect `mu (mod 1 in [-0.5, 0.5))` from `(P(r0), P'(r0))`
/// without dividing by `P'(r0)` (safe across `P'(r0) = 0` turning points):
/// `tan(pi * mu) = (P' f - Z_net P f') / (P' g - Z_net P g')`.
fn seaton_mu_from_p_dp(
    seaton: &SeatonInterpolator,
    e_au: f64,
    l: usize,
    p0: f64,
    dp0: f64,
    z_net: f64,
) -> f64 {
    let (f, fp, g, gp) = seaton.eval_fg(e_au / (z_net * z_net), l);
    let num = dp0 * f - (z_net * p0) * fp;
    let den = dp0 * g - (z_net * p0) * gp;
    (num / den).atan() / PI
}

/// Wrap any real phase/quantum-defect difference into `[-0.5, 0.5]`.
pub(crate) fn wrap_half(x: f64) -> f64 {
    x - x.round()
}

/// Solve the exact free-atom Rydberg bound state `n_p` matching the smooth inner short-range
/// quantum defect `eval_mu_sr(E)` at `r0` to the exact outward-decaying Numerov log-derivative
/// through `-Z_net/r - alpha_d/(2 r^4) - alpha_q/(2 r^6)` on `[r0, inf)`.
///
/// Returns `(E_n_au, delta_n)` converged to `< 1e-12` in 4-8 iterations.
#[allow(clippy::too_many_arguments)]
fn solve_outer_qdt_state(
    seaton: &SeatonInterpolator,
    eval_mu_sr: impl Fn(f64) -> f64,
    n_p: usize,
    l: usize,
    r0: f64,
    alpha_d: f64,
    alpha_q: f64,
    z_net: f64,
    delta_guess: f64,
) -> (f64, f64) {
    let z2 = z_net * z_net;
    let nf = n_p as f64;
    let mut delta = delta_guess;
    for _ in 0..24 {
        let nstar = (nf - delta).max(0.5);
        let e_au = -0.5 * z2 / (nstar * nstar);
        let l_out = outer_logderiv_numerov_znet(e_au, l, r0, alpha_d, alpha_q, z_net);
        let mu_out = seaton_mu_from_p_dp(seaton, e_au, l, 1.0, l_out, z_net);
        let mu_in = eval_mu_sr(e_au);
        let res = wrap_half(mu_out - mu_in);
        delta -= res;
        if res.abs() < 1.0e-12 {
            break;
        }
    }
    let nstar = nf - delta;
    let e_au = -0.5 * z2 / (nstar * nstar);
    (e_au, delta)
}

/// Extract a pure ab initio Ritz series `[delta_0, delta_2, delta_4]` on a compact reaction sphere
/// `r_0 = df_bloch.grid.r_max` (~`24 / Z_net`) using the exact Woodbury / Schur-complement
/// relativistic Dirac-Bloch R-matrix:
///   `R_rel^Sigma(E) = R_rel^DHF(E) - 0.5 * sum_{i in br} P_i(r0)^2 / (E_i - E)`
///                   `+ 0.5 * u_br^T (diag(E_br - E) + Sigma_br(E))^{-1} u_br`
/// matched at `r_0` via exact Seaton Coulomb `(f, g)` + non-perturbative outer Numerov propagation
/// through `-Z_net/r - alpha_d/(2 r^4) - alpha_q/(2 r^6)` (zero wide cavity, zero Buttle
/// correction, zero wall squeezing!).
#[allow(clippy::too_many_arguments)]
fn extract_bloch_rmatrix_qdt_series(
    df_bloch: &DiracFockAtom,
    u_r0_map: &BTreeMap<i32, Vec<f64>>,
    eng: Option<&SigmaInfEngine>,
    seaton: &SeatonInterpolator,
    kappa: i32,
    alpha_d: f64,
    alpha_q: f64,
    e0_dirichlet_au: f64,
    cal_energy_au: Option<f64>,
) -> Option<AbInitioRitzSeries> {
    let l = l_from_kappa(kappa);
    let j = j_from_kappa(kappa);
    let z_net = df_bloch.cfg.z_net as f64;
    let z2 = z_net * z_net;
    let r0 = df_bloch.grid.r_max;
    let n_occ = *df_bloch.n_core_by_kappa.get(&kappa).unwrap_or(&0);
    let spec = df_bloch.spectrum.get(&kappa)?;
    if n_occ >= spec.len() {
        return None;
    }
    let n_min = spec[n_occ].n;
    let bas_b = df_bloch.bases.get(&kappa)?;
    let h_b = df_bloch.fock_mats.get(&kappa)?;
    let u_r0 = u_r0_map.get(&kappa)?;
    let u_vec = crate::linalg::col_from_slice(u_r0);

    // Precompute `Sigma_br(E)` on the lowest `n_br` positive-energy Bloch eigenstates at three
    // fixed Rydberg nodes `(e0, e1, e2)` decoupled from `cal_energy_au` so a core-hole `2p1h` pole
    // at `cal_energy_au` (or near `-0.0125 * z2` in `171Yb+`) cannot corrupt Rydberg interpolation.
    let e2 = -0.0001 * z2;
    let e0 = -0.040 * z2;
    let e1 = 0.5 * (e0 + e2);

    struct BlochSigmaData {
        e_br: Vec<f64>,
        u_br: Col<f64>,
        sig0: Mat<f64>,
        sig1: Mat<f64>,
        sig2: Mat<f64>,
        sig_cal: Option<Mat<f64>>,
        dmu_lex: f64,
    }

    let sigma_data: Option<BlochSigmaData> = eng.and_then(|engine| {
        let virt_ids = engine.cs.virt_by_kap.get(&kappa)?;
        let n_br = engine.cfg.n_brueckner_orbs.min(virt_ids.len()).min(spec.len() - n_occ);
        if n_br == 0 {
            return None;
        }
        let br_ids = &virt_ids[..n_br];
        let v0 = br_ids[0];
        let e_dhf0 = engine.cs.orbs[v0].energy_au;
        let fks = engine.compute_state_screening_factors(v0, e_dhf0);
        let sig0 = engine.sigma_total_matrix_with_fk(br_ids, e0, &fks);
        let sig1 = engine.sigma_total_matrix_with_fk(br_ids, e1, &fks);
        let sig2 = engine.sigma_total_matrix_with_fk(br_ids, e2, &fks);
        let sig_cal = cal_energy_au.map(|ec| engine.sigma_total_matrix_with_fk(br_ids, ec, &fks));

        let mut e_br = Vec::with_capacity(n_br);
        let mut u_br = Col::<f64>::zeros(n_br);
        for (i, &oid) in br_ids.iter().enumerate() {
            let sp = &spec[n_occ + i];
            e_br.push(engine.cs.orbs[oid].energy_au);
            let c_vec = crate::linalg::col_from_slice(&sp.coeffs);
            u_br[i] = crate::linalg::dot(u_vec.as_ref(), c_vec.as_ref());
        }

        // High-`l` (`l > l_max`) short-range cusp shift on lowest valence state
        let dmu_lex = if l <= 3 {
            let de_lex = engine.high_l_extrapolation_shift(v0, e_dhf0);
            let e_est = (e_dhf0 + sig0[(0, 0)] + de_lex).min(-1.0e-3 * z2);
            let nstar0 = z_net / (-2.0 * e_est).sqrt();
            -(nstar0.powi(3) / z2) * de_lex
        } else {
            0.0
        };

        Some(BlochSigmaData { e_br, u_br, sig0, sig1, sig2, sig_cal, dmu_lex })
    });

    // Exact Woodbury R-matrix evaluation at arbitrary `e_au < 0` with ab initio correlation
    // scaling `sigma_scale`, residual shift `dmu_rem`, and optional exact `sig_override` at `e_cal`.
    let eval_mu_sr_with_sig = |e_raw: f64,
                               sigma_scale: f64,
                               dmu_rem: f64,
                               sig_override: Option<&Mat<f64>>|
     -> (f64, f64) {
        // Avoid landing directly on a bare Bloch pole where the linear solve or Woodbury
        // cancellation `R_DHF - bare_br` would lose floating-point digits.
        let mut e_au = e_raw;
        let near_pole = if let Some(sd) = &sigma_data {
            sd.e_br.iter().any(|&eb| (eb - e_au).abs() < 1.0e-5 * z2)
        } else {
            spec.iter().skip(n_occ).take(16).any(|sp| (sp.energy_au - e_au).abs() < 1.0e-5 * z2)
        };
        if near_pole {
            e_au += 2.3e-5 * z2;
        }
        let a_mat = h_b - Scale(e_au) * &bas_b.overlap;
        let x = crate::linalg::lu_solve_vec(&a_mat, &u_vec).unwrap_or_else(|| {
            e_au += 5.1e-5 * z2;
            let shifted = h_b - Scale(e_au) * &bas_b.overlap;
            crate::linalg::lu_solve_vec(&shifted, &u_vec)
                .expect("Bloch DHF linear solve failed after pole shift")
        });
        let mut r_rel = 0.5 * crate::linalg::dot(u_vec.as_ref(), x.as_ref());
        let mut dmu_lex = 0.0;
        if let Some(sd) = &sigma_data {
            let n_br = sd.e_br.len();
            let mut m = if let Some(sig_ov) = sig_override {
                Scale(sigma_scale) * sig_ov
            } else {
                let ec = e_au.clamp(e0 - 0.02 * z2, 0.0);
                let w0 = (ec - e1) * (ec - e2) / ((e0 - e1) * (e0 - e2));
                let w1 = (ec - e0) * (ec - e2) / ((e1 - e0) * (e1 - e2));
                let w2 = (ec - e0) * (ec - e1) / ((e2 - e0) * (e2 - e1));
                Scale(sigma_scale)
                    * (Scale(w0) * &sd.sig0 + Scale(w1) * &sd.sig1 + Scale(w2) * &sd.sig2)
            };
            let mut bare_br = 0.0;
            for i in 0..n_br {
                let de = sd.e_br[i] - e_au;
                m[(i, i)] += de;
                bare_br += sd.u_br[i] * sd.u_br[i] / de;
            }
            if let Some(sol) = crate::linalg::lu_solve_vec(&m, &sd.u_br) {
                r_rel += 0.5 * (crate::linalg::dot(sd.u_br.as_ref(), sol.as_ref()) - bare_br);
            }
            dmu_lex = sd.dmu_lex;
        }
        let rel_fac = 1.0 + (e_au + z_net / r0) / (2.0 * C_AU * C_AU);
        let dp0 = rel_fac - (kappa as f64 / r0) * r_rel;
        let mu = seaton_mu_from_p_dp(seaton, e_au, l, r_rel, dp0, z_net) + dmu_lex + dmu_rem;
        (e_au, mu)
    };
    let eval_mu_sr_raw = |e_raw: f64, sigma_scale: f64, dmu_rem: f64| {
        eval_mu_sr_with_sig(e_raw, sigma_scale, dmu_rem, None)
    };

    // Pure ab initio calibration of `Sigma^(inf)` inside `r_0` against the `CBS-EA-CCSD(T)`
    // binding energy `e_cbs_au`:
    // - On penetrating channels (`l <= 2`, `|d(mu_in)/d(lambda)| > 0.015`), solve uniquely for
    //   `sigma_scale` so `H_DHF + sigma_scale * Sigma_bloch(E)` reproduces `e_cbs_au` when matched
    //   to the exact outer 4c RPA Numerov potential. Scaling `Sigma_bloch` directly corrects both
    //   `delta_0` AND the short-range energy slope `delta_2` (`d` states!).
    // - On non-penetrating channels (`l == 3` or tiny `Sigma_bloch`), keep `sigma_scale = 1.0`
    //   and apply the tiny exact phase difference `dmu_rem`.
    let mut sigma_scale = 1.0_f64;
    let mut dmu_rem = 0.0_f64;
    if let (Some(e_cbs_au), Some(sd)) = (cal_energy_au, &sigma_data) {
        let sig_cal_ref = sd.sig_cal.as_ref();
        let (e_eval, mu_in_1) = eval_mu_sr_with_sig(e_cbs_au, 1.0, 0.0, sig_cal_ref);
        let l_out_cal = outer_logderiv_numerov_znet(e_eval, l, r0, alpha_d, alpha_q, z_net);
        let mu_out_cal = seaton_mu_from_p_dp(seaton, e_eval, l, 1.0, l_out_cal, z_net);
        let res = |lam: f64| -> f64 {
            let (_, mu_in) = eval_mu_sr_with_sig(e_eval, lam, 0.0, sig_cal_ref);
            wrap_half(mu_in - mu_out_cal)
        };
        let r1 = wrap_half(mu_in_1 - mu_out_cal);
        // Reject single-reference intruder-pole jumps (`|Delta mu| >= 0.15`, e.g. `171Yb+ 7p1/2`
        // crossing `4f^13 5d 6s`), falling back cleanly to all-order `Sigma^(inf)` (`lambda = 1`).
        if r1.abs() < 0.15 {
            let dr = (res(1.02) - res(0.98)) / 0.04;
            if l <= 2 && dr.abs() > 0.015 {
                let mut lam = 1.0_f64;
                let mut r_cur = r1;
                let mut deriv = dr;
                for _ in 0..10 {
                    if r_cur.abs() < 1.0e-10 {
                        break;
                    }
                    let step = (r_cur / deriv).clamp(-0.08, 0.08);
                    let lam_next = (lam - step).clamp(0.75, 1.25);
                    if (lam_next - lam).abs() < 1.0e-11 {
                        break;
                    }
                    let r_next = res(lam_next);
                    let dl = lam_next - lam;
                    if dl.abs() > 1.0e-9 && (r_next - r_cur).abs() > 1.0e-13 {
                        deriv = (r_next - r_cur) / dl;
                    }
                    lam = lam_next;
                    r_cur = r_next;
                }
                sigma_scale = lam;
                dmu_rem = -r_cur;
            } else {
                dmu_rem = -r1;
            }
        }
    }

    // Sample smooth short-range `mu_sr(E)` in ascending energy order from `n* = 4.5` up to `n* = 70`
    // so steep `|delta_2| > 1` series (e.g. `Ba+ 4f`, `39K D`) never jump `> 0.5` in one step,
    // then fit `mu_sr(E)` on the 4 near-threshold Rydberg samples `[n* = 7.5, 12, 25, 70]`.
    let e_unwrap = [
        -0.5 * z2 / (4.5 * 4.5),
        -0.5 * z2 / (5.5 * 5.5),
        -0.5 * z2 / (7.5 * 7.5),
        -0.5 * z2 / (12.0 * 12.0),
        -0.5 * z2 / (25.0 * 25.0),
        -0.5 * z2 / (70.0 * 70.0),
    ];
    let e_pts: Vec<f64> = e_unwrap[2..].iter().rev().copied().collect();
    let sample_mu_poly = |scale: f64, dmu: f64| -> ([f64; 3], Vec<(usize, f64, f64)>) {
        // Anchor integer branch of `delta`:
        // - For penetrating `l <= 2`, the lowest valence state `n_min` is deeply bound inside `r0`,
        //   so `delta_box` from `e_br[0] + sig0[0,0] * scale` is accurate to `< 0.05`.
        // - For `l >= 3`, the Dirichlet cavity `df_r0` (`P(r0) = 0`) strictly upper-bounds `E_0`
        //   (strictly lower-bounds `delta`), never pulling `kappa < 0` (`F7/2`) down like a Bloch
        //   Neumann wall; taking `max(delta_dir, n_occ + 0.15)` handles both weakly penetrating
        //   `4f/5f` states (`Rb, Cs, Fr`) and deeply bound collapsed `4f` ions uniformly.
        let delta_anchor = if l >= 3 {
            let e_dir = e0_dirichlet_au.min(-1.0e-3 * z2);
            let delta_dir = (n_min as f64) - z_net / (-2.0 * e_dir).sqrt();
            delta_dir.max((n_occ as f64) + 0.15)
        } else {
            let e0_anchor = if let Some(sd) = &sigma_data {
                (sd.e_br[0] + sd.sig0[(0, 0)] * scale).min(-1.0e-3 * z2)
            } else {
                spec[n_occ].energy_au.min(-1.0e-3 * z2)
            };
            (n_min as f64) - z_net / (-2.0 * e0_anchor).sqrt()
        };
        let mut unwrapped_mu = Vec::with_capacity(e_unwrap.len());
        for &e_au in &e_unwrap {
            let mu_raw = eval_mu_sr_raw(e_au, scale, dmu).1;
            let prev = unwrapped_mu.last().copied().unwrap_or(delta_anchor);
            let shift = (prev - mu_raw).round();
            unwrapped_mu.push(mu_raw + shift);
        }
        // By Levinson's theorem for an attractive Coulomb + core + polarization potential, every
        // `l >= 3` channel has threshold quantum defect `delta_0 >= n_occ`.
        if l >= 3 {
            if let Some(&mu_thr) = unwrapped_mu.last() {
                if mu_thr < (n_occ as f64) - 0.02 {
                    let bump = ((n_occ as f64) - mu_thr).ceil();
                    for v in &mut unwrapped_mu {
                        *v += bump;
                    }
                }
            }
        }
        let mu_pts: Vec<f64> = unwrapped_mu[2..].iter().rev().copied().collect();
        let poly = fit_poly(&e_pts, &mu_pts, 2);
        let eval_mu_sr = |e_au: f64| -> f64 { poly[0] + poly[1] * e_au + poly[2] * e_au * e_au };

        // Solve exact free-atom Rydberg states directly at `n = n_min + 4 .. 70` via exact Möbius
        // outer Numerov matching through `-Z_net/r - alpha_d/(2 r^4) - alpha_q/(2 r^6)`!
        let sample_ns = [n_min + 4, n_min + 8, n_min + 15, n_min + 30, 70usize.max(n_min + 45)];
        let mut bound_levels = Vec::with_capacity(sample_ns.len());
        let mut xs = Vec::with_capacity(sample_ns.len());
        let mut ys = Vec::with_capacity(sample_ns.len());
        let mut guess = poly[0];
        for &n_p in &sample_ns {
            let (e_n, d_n) = solve_outer_qdt_state(
                seaton, eval_mu_sr, n_p, l, r0, alpha_d, alpha_q, z_net, guess,
            );
            guess = d_n;
            let nstar = (n_p as f64) - d_n;
            bound_levels.push((n_p, e_n, d_n));
            xs.push(1.0 / (nstar * nstar));
            ys.push(d_n);
        }
        let ritz = fit_poly(&xs, &ys, 2);
        (ritz, bound_levels)
    };

    let (mut ritz, mut bound_levels) = sample_mu_poly(sigma_scale, dmu_rem);
    // Reject calibrated Ritz curves where scaling `Sigma_bloch` dragged a core-hole intruder pole
    // (e.g. `171Yb+ 4f^13 5d 6s` in `P1/2`) across `[n* = 4.5, 70]`, falling back cleanly to `Sigma^(inf)`.
    if cal_energy_au.is_some() && ((sigma_scale - 1.0).abs() > 1.0e-9 || dmu_rem.abs() > 1.0e-9) {
        let (ritz_raw, levels_raw) = sample_mu_poly(1.0, 0.0);
        if (ritz[0] - ritz_raw[0]).abs() > 0.15 || (ritz[1] - ritz_raw[1]).abs() > 2.0 {
            ritz = ritz_raw;
            bound_levels = levels_raw;
        }
    }

    Some(AbInitioRitzSeries { label: channel_label(kappa), kappa, l, j, n_min, ritz, bound_levels })
}

/// Optional compact-box nonlinear `CBS-EA-CCSD(T)` calibration settings for
/// [`compute_ab_initio_ritz_table_bloch_qdt`].
#[derive(Debug, Clone, Copy)]
pub struct BlochQdtCbsConfig {
    /// Maximum partial-wave angular momentum `l_cc` in the coupled-cluster space (`4` standard, `5` high accuracy).
    pub l_cc: usize,
    /// Number of positive-energy virtual orbitals retained per `kappa` channel in CC (`16` default).
    pub n_virt_cc: usize,
}

impl Default for BlochQdtCbsConfig {
    fn default() -> Self {
        Self { l_cc: 4, n_virt_cc: 16 }
    }
}

/// Compute a fast pure ab initio Ritz quantum-defect table using the **Relativistic Dirac-Bloch
/// R-Matrix** on a compact reaction sphere (`r_0 = 24 / Z_net`, `n_spans = 34`, ~1.6-10s per atom)
/// combined with exact outer Numerov propagation (`-Z_net/r - alpha_d/(2 r^4) - (alpha_q - 6 beta_1)/(2 r^6)`),
/// eliminating the wide `R = 145 a0` cavity and all wall squeezing completely.
///
/// Pass `cbs = None` for the fast `Sigma^(inf)` tier, or `cbs = Some(BlochQdtCbsConfig { .. })` to
/// calibrate the short-range Bloch correlation potential `lambda_kappa * Sigma^(inf)` (`l <= 2`)
/// and residual phase (`l == 3`) purely ab initio against compact-box (`R = 56 / Z_net`) nonlinear
/// `CBS-EA-CCSD(T)`.
pub fn compute_ab_initio_ritz_table_bloch_qdt(
    z: u32,
    mass_number: Option<u32>,
    z_net: u32,
    kappas: &[i32],
    cbs: Option<BlochQdtCbsConfig>,
) -> AbInitioRitzTable {
    assert!(z_net >= 1, "compute_ab_initio_ritz_table_bloch_qdt requires z_net >= 1");
    let zf = z_net as f64;
    let max_l = kappas.iter().map(|&k| l_from_kappa(k)).max().unwrap_or(3).max(3);
    let r0 = (24.0 / zf).max(12.0);
    let mut dcfg = DcbConfig::standard(z, mass_number, z_net);
    dcfg.r_max = r0;
    dcfg.n_spans = 34;
    dcfg.order_k = 8;
    dcfg.n_gauss = 9;
    dcfg.l_max = max_l.max(6);
    let df_r0 = DiracFockAtom::solve(dcfg);

    let rpa1 = Rpa4cSolution::solve(&df_r0, 1, 0.0);
    let rpa2 = Rpa4cSolution::solve(&df_r0, 2, 0.0);
    let alpha_d = rpa1.alpha_core_au;
    let beta_core = rpa1.beta_core_au;
    let alpha_q = rpa2.alpha_core_au;
    let alpha_q_eff = alpha_q - 6.0 * beta_core;

    let seaton = SeatonInterpolator::new_znet(r0, max_l, zf);

    let (df_bloch, u_r0_map) = df_r0.to_bloch_basis();
    let scfg_b = SigmaInfConfig {
        l_max: df_bloch.cfg.l_max,
        n_virt_per_kappa: 28.min(df_bloch.grid.n_spans * 2),
        n_omega: 14,
        core_min_energy_au: Some(-80.0),
        kernel_rank_tol: 1.0e-10,
        n_brueckner_orbs: 16,
        extrapolate_l_max: true,
        ..SigmaInfConfig::default()
    };
    let eng_bloch = SigmaInfEngine::build(&df_bloch, scfg_b);

    // Optional compact-box (`R = 56 / Z_net`) focal `CBS-EA-CCSD(T)` composite calibration on
    // `ord = 1` for `l <= 2` (`S, P, D`) and `ord = 0` for `l == 3` (`F`). With the exact
    // centrifugal turning point (`r_tp + 6.5 n* <= 54.6 / Z_net < 56 / Z_net`), every calibration
    // state across all monovalent alkalis and singly charged ions (`Li..Fr`, `Be+..Ba+`) sits
    // completely un-squeezed inside `R = 56 / Z_net`.
    let (cbs_energies, mut ground_energies_au): (
        BTreeMap<i32, f64>,
        BTreeMap<String, (usize, f64)>,
    ) = if let Some(cbs_cfg) = cbs {
        let mut pen_states: Vec<(i32, usize)> = Vec::new();
        for &k in kappas {
            let l = l_from_kappa(k);
            if l <= 2 {
                pen_states.push((k, 0));
                pen_states.push((k, 1));
            } else if l == 3 {
                pen_states.push((k, 0));
            }
        }
        let mut dcfg_c = DcbConfig::standard(z, mass_number, z_net);
        dcfg_c.r_max = (56.0 / zf).max(20.0);
        dcfg_c.n_spans = 40;
        dcfg_c.order_k = 8;
        dcfg_c.n_gauss = 9;
        dcfg_c.l_max = 6.max(cbs_cfg.l_cc);
        let df_c = DiracFockAtom::solve(dcfg_c);
        let scfg_c = SigmaInfConfig {
            l_max: df_c.cfg.l_max,
            n_virt_per_kappa: 34.min(df_c.grid.n_spans * 2),
            n_omega: 16,
            core_min_energy_au: Some(-80.0),
            kernel_rank_tol: 1.0e-10,
            n_brueckner_orbs: cbs_cfg.n_virt_cc.min(18),
            extrapolate_l_max: true,
            ..SigmaInfConfig::default()
        };
        let eng_c = SigmaInfEngine::build(&df_c, scfg_c);
        let solved = solve_cbs_ccsdpt_states_with_eng(
            &df_c,
            &eng_c,
            &pen_states,
            cbs_cfg.l_cc,
            cbs_cfg.n_virt_cc,
            5,
        );
        let mut cal_map = BTreeMap::new();
        let mut gnd_map = BTreeMap::new();
        for ((kap, ord), st) in solved {
            let l = l_from_kappa(kap);
            let cal_ord = if l <= 2 { 1usize } else { 0usize };
            if eng_c.is_cbs_state_intruder_free(&df_c, kap, ord, &st) {
                if ord == cal_ord {
                    cal_map.insert(kap, st.e_final_au);
                }
                if ord == 0 && l <= 2 {
                    gnd_map.insert(channel_label(kap), (st.n, st.e_final_au));
                }
            }
        }
        (cal_map, gnd_map)
    } else {
        (BTreeMap::new(), BTreeMap::new())
    };

    // Populate any missing penetrating (`l <= 2`) ground energies from `Sigma^(inf)` Brueckner
    for &kap in kappas {
        if l_from_kappa(kap) <= 2 {
            let lbl = channel_label(kap);
            if let std::collections::btree_map::Entry::Vacant(e) = ground_energies_au.entry(lbl) {
                if let Some(br) = eng_bloch.solve_brueckner_state(&df_bloch, kap, 0) {
                    e.insert((br.n, br.e_final_au));
                }
            }
        }
    }

    // Build unified Bloch R-matrix + (optionally CBS-EA-CCSD(T)-calibrated) Sigma^(inf) + outer
    // 4c RPA QDT table:
    // - ALL channels `l <= 3` (`S, P, D, F`) use the exact same unified relativistic Dirac-Bloch
    //   R-matrix + Woodbury `Sigma^(inf)` + outer Numerov (`-Z_net/r - alpha_d/(2r^4) - alpha_q_eff/(2r^6)`).
    // - Non-penetrating `l >= 4` (`G, H, ...`) combine exact Dirac-Bloch DHF penetration with
    //   non-adiabatic Drake-Swainson 4c RPA polarization (`alpha_d`, `alpha_q_eff = alpha_q - 6 beta_1`).
    let built: Vec<AbInitioRitzSeries> = kappas
        .par_iter()
        .filter_map(|&kap| {
            let l = l_from_kappa(kap);
            let n_occ_k = *df_r0.n_core_by_kappa.get(&kap).unwrap_or(&0);
            let e0_dir = df_r0
                .spectrum
                .get(&kap)
                .and_then(|s| s.get(n_occ_k))
                .map(|sp| sp.energy_au)
                .unwrap_or(-1.0e-3 * zf * zf);
            if l >= 4 {
                let mut dhf_s = extract_bloch_rmatrix_qdt_series(
                    &df_bloch, &u_r0_map, None, &seaton, kap, 0.0, 0.0, e0_dir, None,
                )?;
                let [d0_pol, d2_pol] =
                    drake_swainson_polarization_ritz(l, zf, alpha_d, alpha_q_eff);
                dhf_s.ritz[0] += d0_pol;
                dhf_s.ritz[1] += d2_pol;
                let ns: Vec<usize> = dhf_s.bound_levels.iter().map(|&(n, _, _)| n).collect();
                dhf_s.bound_levels = ns
                    .into_iter()
                    .map(|n| (n, dhf_s.energy_au(n, zf), dhf_s.delta_at_n(n)))
                    .collect();
                Some(dhf_s)
            } else {
                extract_bloch_rmatrix_qdt_series(
                    &df_bloch,
                    &u_r0_map,
                    Some(&eng_bloch),
                    &seaton,
                    kap,
                    alpha_d,
                    alpha_q_eff,
                    e0_dir,
                    cbs_energies.get(&kap).copied(),
                )
            }
        })
        .collect();

    let mut series = BTreeMap::new();
    for s in built {
        series.insert(s.label.clone(), s);
    }

    AbInitioRitzTable {
        z,
        z_net,
        alpha_d_core_au: alpha_d,
        alpha_q_core_au: alpha_q,
        screening_factors: eng_bloch.screening_factors.clone(),
        ground_energies_au,
        series,
    }
}

/// Configuration for the **Direct Threshold Dirac-Bloch R-Matrix `EA-CCSD` / `EA-CCSDT-1b`**
/// pure ab initio Ritz quantum-defect engine ([`compute_ab_initio_ritz_table_direct_bloch_cc`]).
///
/// Unlike two-box `lambda_kappa` scaling ([`compute_ab_initio_ritz_table_bloch_qdt`]), this
/// directly solves the coupled non-Hermitian Bloch R-matrix scattering equation
///   `(diag(eps_P - E) + Sigma_tail(E) + Sigma_high_l(E) + Sigma^CC(E)) c = u_br`
/// inside a single compact reaction sphere (`r_0 = 24 / Z_net`) right up to the ionization
/// threshold (`n* = 7.5 .. 70`, `E -> 0`), eliminating the second `R = 56` cavity, `ord = 1`
/// wall squeezing, 1-point `lambda_kappa` scaling proxy, and diagonal-only CBS tail approximations.
#[derive(Debug, Clone, Copy)]
pub struct DirectBlochCcConfig {
    /// Maximum partial-wave angular momentum `l_cc` in the nonlinear coupled-cluster space (`4` standard, `5` high precision).
    pub l_cc: usize,
    /// Maximum partial-wave angular momentum `l_full` in the `Sigma^(inf)` CBS tail engine (`6` standard, `7` ultra).
    pub l_full: usize,
    /// Number of positive-energy virtual orbitals per `kappa` in the CC / Bloch model space (`16` or `18`).
    pub n_virt_cc: usize,
    /// Number of valence-adjacent outer core subshells correlated in nonlinear CC (`5` standard, `7` high precision).
    pub max_outer_shells: usize,
    /// If `true`, run full iterative on-the-fly **`EA-CCSDT-1b`** (`S_3 <-> S_1, S_2` + `<c | T_block(E) | c>`);
    /// if `false`, run `CCSDvT` + `B33` matrix directly inside the Bloch R-matrix.
    pub use_ccsdt1b: bool,
    /// Optional override for the reaction sphere radius `r_0` (`None` -> `(24.0 / Z_net).max(12.0)`).
    pub r0_override: Option<f64>,
    /// Include exact second-order two-body correlated Gaunt self-energy matrix `Sigma^{(2, Gaunt)}`.
    pub include_2b_gaunt: bool,
    /// Include exact first-order relativistic Shabaev Specific Mass Shift (SMS) nuclear recoil matrix.
    pub include_sms: bool,
    /// Include exact all-order Bethe-Goldstone high-`l` (`l_cc < l <= l_full`) particle-particle
    /// (`pp`) ladder CBS tail `Sigma_pp_resum(l_full) - Sigma_pp_resum(l_cc)` omitted by `Sigma^(inf)`.
    pub include_pp_tail: bool,
}

impl Default for DirectBlochCcConfig {
    fn default() -> Self {
        Self {
            l_cc: 4,
            l_full: 8,
            n_virt_cc: 16,
            max_outer_shells: 5,
            use_ccsdt1b: false,
            r0_override: None,
            include_2b_gaunt: true,
            include_sms: true,
            include_pp_tail: true,
        }
    }
}

/// Extract one penetrating (`l <= 3`) pure ab initio Ritz series using the Direct Threshold
/// Dirac-Bloch R-Matrix coupled-cluster response solver (`EA-CCSDT-1b` or `EA-CCSD(T)`) with
/// matched full-matrix CBS tail (`Sigma^(inf,full) - Sigma^(inf,cc)`), full-matrix `(l+1/2)^{-4}`
/// high-`l` cusp tail, optional two-body correlated Gaunt `Sigma^{(2,Gaunt)}`, and optional
/// relativistic Shabaev SMS nuclear recoil directly at threshold `n* = 7.5 .. 70`.
#[allow(clippy::too_many_arguments)]
fn extract_direct_bloch_cc_qdt_series(
    df_bloch: &DiracFockAtom,
    u_r0_map: &BTreeMap<i32, Vec<f64>>,
    eng_full: &SigmaInfEngine,
    eng_cc: &SigmaInfEngine,
    cs_cc: &CoulombSpace,
    cs_pp_opt: Option<&CoulombSpace>,
    gaunt_opt: Option<&GauntSpace>,
    cc_core: &CcsdCore,
    t4_cache: Option<&T4CoreCache>,
    lcc_cfg: &LccsdConfig,
    seaton: &SeatonInterpolator,
    kappa: i32,
    alpha_d: f64,
    alpha_q: f64,
    e0_dirichlet_au: f64,
    use_ccsdt1b: bool,
    mass_amu_sms: Option<f64>,
) -> Option<AbInitioRitzSeries> {
    let l = l_from_kappa(kappa);
    let j = j_from_kappa(kappa);
    let z_net = df_bloch.cfg.z_net as f64;
    let z2 = z_net * z_net;
    let r0 = df_bloch.grid.r_max;
    let n_occ = *df_bloch.n_core_by_kappa.get(&kappa).unwrap_or(&0);
    let spec = df_bloch.spectrum.get(&kappa)?;
    if n_occ >= spec.len() {
        return None;
    }
    let n_min = spec[n_occ].n;
    let bas_b = df_bloch.bases.get(&kappa)?;
    let h_b = df_bloch.fock_mats.get(&kappa)?;
    let u_r0 = u_r0_map.get(&kappa)?;
    let u_vec = crate::linalg::col_from_slice(u_r0);

    // 1. Anchor branch integer seamlessly from the fast `Sigma^(inf)` Bloch series (zero branch ambiguity!).
    let ref_inf = extract_bloch_rmatrix_qdt_series(
        df_bloch,
        u_r0_map,
        Some(eng_full),
        seaton,
        kappa,
        alpha_d,
        alpha_q,
        e0_dirichlet_au,
        None,
    )?;

    let virt_full = eng_full.cs.virt_by_kap.get(&kappa)?;
    let virt_cc = cs_cc.virt_by_kap.get(&kappa)?;
    let n_br = virt_cc.len().min(virt_full.len()).min(spec.len() - n_occ);
    if n_br == 0 {
        return Some(ref_inf);
    }
    let br_ids_full = &virt_full[..n_br];
    let br_ids_cc = &virt_cc[..n_br];

    let mut e_br = Vec::with_capacity(n_br);
    let mut u_br = Col::<f64>::zeros(n_br);
    for (i, &oid) in br_ids_cc.iter().enumerate() {
        let sp = &spec[n_occ + i];
        e_br.push(cs_cc.orbs[oid].energy_au);
        let c_vec = crate::linalg::col_from_slice(&sp.coeffs);
        u_br[i] = crate::linalg::dot(u_vec.as_ref(), c_vec.as_ref());
    }

    // Consistent state-specific exchange screening factors shared between `eng_full` and `eng_cc`
    // so `Sigma^(inf,full) - Sigma^(inf,cc)` vanishes identically when spaces coincide!
    let v0_full = br_ids_full[0];
    let e_dhf0 = eng_full.cs.orbs[v0_full].energy_au;
    let fks_full = eng_full.compute_state_screening_factors(v0_full, e_dhf0);
    let fks_cc_len = (eng_cc.k_coul_max + 1).min(fks_full.len());
    let fks_cc = &fks_full[..fks_cc_len];

    let sms_mat_opt = mass_amu_sms.map(|m| sigma_sms_matrix(df_bloch, kappa, n_br, m));
    let l_full = eng_full.cfg.l_max;
    // Short-range two-point `(l+1/2)^{-4} + (l+1/2)^{-6}` high-`l` tail and two-body correlated
    // Gaunt `Sigma^{(2,Gaunt)}` have deep denominators (`~ -2..-10 Ha`) that vary by `< 0.1%` over
    // the threshold window `[-0.015, 0] * Z_net^2 Ha` (`< 2e-7` in `delta_0`), so evaluate each ONCE!
    let e_mid_ref = -0.5 * z2 / (14.0 * 14.0);
    let sig_lex_mid = if l_full >= 4 {
        high_l_extrapolation_matrix_cs_2pt(&eng_full.cs, br_ids_full, e_mid_ref, l_full)
    } else {
        Mat::<f64>::zeros(n_br, n_br)
    };
    let sig_g2_mid = gaunt_opt.map(|g| sigma_gaunt_2b_matrix(cs_cc, g, br_ids_cc, e_mid_ref));

    // Locate correlated Bloch box poles from the compact `n_br x n_br` `Sigma^(inf)` effective
    // Hamiltonian once (`< 0.1 ms`), then pick three well-spaced near-threshold energies that stay
    // cleanly separated from BOTH correlated poles and bare DHF poles (preventing Bloch pole
    // cancellation in `r_dhf - bare_br` and second-order pole distortion of `delta_2`!).
    let sig_full_mid = eng_full.sigma_total_matrix_with_fk(br_ids_full, e_mid_ref, &fks_full);
    let mut h_eff_mid = &sig_full_mid + &sig_lex_mid;
    if let Some(sig_g2) = &sig_g2_mid {
        h_eff_mid += sig_g2;
    }
    if let Some(sms_m) = &sms_mat_opt {
        h_eff_mid += sms_m;
    }
    for i in 0..n_br {
        h_eff_mid[(i, i)] += e_br[i];
    }
    let e_poles_corr = crate::linalg::symmetric_eigenvalues(&h_eff_mid);

    let targets = [-0.5 * z2 / (70.0 * 70.0), -0.5 * z2 / (14.0 * 14.0), -0.5 * z2 / (7.5 * 7.5)];
    let mut chosen_e: Vec<f64> = Vec::with_capacity(targets.len());
    for (idx, &e_targ) in targets.iter().enumerate() {
        let min_corr = if idx == 0 { 1.2e-3 * z2 } else { 2.5e-3 * z2 };
        let min_dhf = if idx == 0 { 3.0e-4 * z2 } else { 6.0e-4 * z2 };
        let min_pair = 1.5e-3 * z2;
        let is_safe = |e: f64| -> bool {
            e_poles_corr.iter().all(|&ep| (e - ep).abs() >= min_corr)
                && e_br.iter().all(|&eb| (e - eb).abs() >= min_dhf)
                && chosen_e.iter().all(|&ec| (e - ec).abs() >= min_pair)
        };
        let picked = if is_safe(e_targ) {
            e_targ
        } else {
            let mut best_safe: Option<(f64, f64)> = None;
            let mut best_fallback = (e_targ, -1.0_f64);
            let n_grid = 96usize;
            for g in 0..=n_grid {
                let frac = g as f64 / n_grid as f64;
                let cand = (-0.015 * z2) * (1.0 - frac) + (-5.0e-5 * z2) * frac;
                if is_safe(cand) {
                    let dist = (cand - e_targ).abs();
                    if best_safe.is_none_or(|(_, d)| dist < d) {
                        best_safe = Some((cand, dist));
                    }
                } else if chosen_e.iter().all(|&ec| (cand - ec).abs() >= 0.8 * min_pair) {
                    let d_corr = e_poles_corr
                        .iter()
                        .map(|&ep| (cand - ep).abs())
                        .fold(f64::INFINITY, f64::min);
                    let d_dhf =
                        e_br.iter().map(|&eb| (cand - eb).abs()).fold(f64::INFINITY, f64::min);
                    let score = d_corr.min(3.0 * d_dhf);
                    if score > best_fallback.1 {
                        best_fallback = (cand, score);
                    }
                }
            }
            best_safe.map_or(best_fallback.0, |(e, _)| e)
        };
        chosen_e.push(picked);
    }

    let mut e_evals = Vec::with_capacity(chosen_e.len());
    let mut sig_extras = Vec::with_capacity(chosen_e.len());
    let mut m_preconds = Vec::with_capacity(chosen_e.len());
    let mut r_dhfs = Vec::with_capacity(chosen_e.len());
    let mut bare_brs = Vec::with_capacity(chosen_e.len());

    for &e_raw in &chosen_e {
        let mut e_au = e_raw;
        if e_br.iter().any(|&eb| (eb - e_au).abs() < 1.0e-5 * z2) {
            e_au += 2.3e-5 * z2;
        }
        let a_mat = h_b - Scale(e_au) * &bas_b.overlap;
        let x = crate::linalg::lu_solve_vec(&a_mat, &u_vec).unwrap_or_else(|| {
            e_au += 5.1e-5 * z2;
            let shifted = h_b - Scale(e_au) * &bas_b.overlap;
            crate::linalg::lu_solve_vec(&shifted, &u_vec)
                .expect("Direct Bloch CC DHF linear solve failed")
        });
        let r_dhf = 0.5 * crate::linalg::dot(u_vec.as_ref(), x.as_ref());
        let mut bare_br = 0.0;
        for i in 0..n_br {
            bare_br += u_br[i] * u_br[i] / (e_br[i] - e_au);
        }

        let sig_full = eng_full.sigma_total_matrix_with_fk(br_ids_full, e_au, &fks_full);
        let sig_cc = eng_cc.sigma_total_matrix_with_fk(br_ids_cc, e_au, fks_cc);
        let mut sig_extra = (&sig_full - &sig_cc) + &sig_lex_mid;
        let mut m_pre = &sig_full + &sig_lex_mid;
        if let Some(sig_g2) = &sig_g2_mid {
            sig_extra += sig_g2;
            m_pre += sig_g2;
        }
        if let Some(sms_m) = &sms_mat_opt {
            sig_extra += sms_m;
            m_pre += sms_m;
        }
        for i in 0..n_br {
            m_pre[(i, i)] += e_br[i] - e_au;
        }

        e_evals.push(e_au);
        sig_extras.push(sig_extra);
        m_preconds.push(m_pre);
        r_dhfs.push(r_dhf);
        bare_brs.push(bare_br);
    }

    let pts: Vec<(f64, &Mat<f64>, &Mat<f64>)> =
        (0..e_evals.len()).map(|i| (e_evals[i], &sig_extras[i], &m_preconds[i])).collect();
    // Iterate full `EA-CCSDT-1b` (`S_3 <-> S_1, S_2`) on core-penetrating channels (`l <= 2`);
    // on non-penetrating `l == 3` (`F`), 1-shot perturbative `EA-CCSD(T)` (`pT + B33 + E_T4 + T_block`)
    // is indistinguishable to `< 1e-6` while avoiding high-`j_v` `3p2h` adjoint iterations.
    let iter_t1b = use_ccsdt1b && l <= 2;
    let resps = solve_bloch_rmatrix_cc_response_batch(
        cs_cc, cc_core, t4_cache, kappa, &u_br, &pts, lcc_cfg, false, iter_t1b,
    )?;

    // Reject intruder-polluted non-convergent solves cleanly by falling back to `Sigma^(inf)`
    if resps.iter().any(|r| !r.r_val.is_finite() || r.final_residual > 1.0e-3) {
        return Some(ref_inf);
    }

    // Evaluate exact all-order Bethe-Goldstone high-`l` (`l_cc < l <= l_full`) `pp`-ladder CBS
    // tail directly on the 3 converged Bloch scattering vectors `c_p(e_0..e_2)` for core-penetrating
    // channels (`l <= 2`, `< 3s` per channel via 2-step PCG; `< 0.3 cm^-1` on `l >= 3`).
    let e_pp_tail: Vec<f64> = if l <= 2 {
        if let Some(cs_pp) = cs_pp_opt {
            if let Some(virt_pp) = cs_pp.virt_by_kap.get(&kappa) {
                let br_pp = &virt_pp[..n_br];
                let combos_pp: Vec<Vec<(usize, f64)>> = resps
                    .iter()
                    .map(|r| (0..n_br).map(|k| (br_pp[k], r.c_p[k])).collect())
                    .collect();
                let combos_cc: Vec<Vec<(usize, f64)>> = resps
                    .iter()
                    .map(|r| (0..n_br).map(|k| (br_ids_cc[k], r.c_p[k])).collect())
                    .collect();
                let m_hi = sigma_pp_ladder_beyond_mbpt2_combos(
                    cs_pp,
                    kappa,
                    &combos_pp,
                    e_mid_ref,
                    &cs_pp.core_indices,
                    2,
                );
                let m_lo = sigma_pp_ladder_beyond_mbpt2_combos(
                    cs_cc,
                    kappa,
                    &combos_cc,
                    e_mid_ref,
                    &cs_cc.core_indices,
                    2,
                );
                (0..resps.len()).map(|i| m_hi[(i, i)] - m_lo[(i, i)]).collect()
            } else {
                vec![0.0; resps.len()]
            }
        } else {
            vec![0.0; resps.len()]
        }
    } else {
        vec![0.0; resps.len()]
    };

    // Convert exact Bloch R-matrix values `r_rel = r_dhf + (r_cc + dr_tot - bare_br)` into
    // smooth unwrapped short-range quantum defects `mu_sr(E)`!
    let mut mu_pts = Vec::with_capacity(e_evals.len());
    let anchor_thr = ref_inf.ritz[0];
    for (i, &e_au) in e_evals.iter().enumerate() {
        let r_val = resps[i].r_val;
        let e_tot = resps[i].e_triples_pert + resps[i].e_t_block + e_pp_tail[i];
        let dr_tot = if r_val.abs() > 10.0 {
            let denom = 1.0 + e_tot / (2.0 * r_val);
            if denom > 0.25 {
                r_val / denom - r_val
            } else {
                -0.5 * e_tot
            }
        } else {
            -0.5 * e_tot
        };
        let r_cc = r_val + dr_tot;
        let r_rel = r_dhfs[i] + (r_cc - 0.5 * bare_brs[i]);
        let rel_fac = 1.0 + (e_au + z_net / r0) / (2.0 * C_AU * C_AU);
        let dp0 = rel_fac - (kappa as f64 / r0) * r_rel;
        let mu_raw = seaton_mu_from_p_dp(seaton, e_au, l, r_rel, dp0, z_net);
        let prev = mu_pts.last().copied().unwrap_or(anchor_thr);
        let shift = (prev - mu_raw).round();
        mu_pts.push(mu_raw + shift);
    }

    let poly = fit_poly(&e_evals, &mu_pts, 2);
    let eval_mu_sr = |e_au: f64| -> f64 { poly[0] + poly[1] * e_au + poly[2] * e_au * e_au };

    let sample_ns = [n_min + 4, n_min + 8, n_min + 15, n_min + 30, 70usize.max(n_min + 45)];
    let mut bound_levels = Vec::with_capacity(sample_ns.len());
    let mut xs = Vec::with_capacity(sample_ns.len());
    let mut ys = Vec::with_capacity(sample_ns.len());
    let mut guess = poly[0];
    for &n_p in &sample_ns {
        let (e_n, d_n) =
            solve_outer_qdt_state(seaton, eval_mu_sr, n_p, l, r0, alpha_d, alpha_q, z_net, guess);
        guess = d_n;
        let nstar = (n_p as f64) - d_n;
        bound_levels.push((n_p, e_n, d_n));
        xs.push(1.0 / (nstar * nstar));
        ys.push(d_n);
    }
    let ritz = fit_poly(&xs, &ys, 2);
    if (ritz[0] - ref_inf.ritz[0]).abs() > 0.15 || (ritz[1] - ref_inf.ritz[1]).abs() > 2.5 {
        return Some(ref_inf);
    }

    Some(AbInitioRitzSeries { label: channel_label(kappa), kappa, l, j, n_min, ritz, bound_levels })
}

/// Compute a high-precision pure ab initio Ritz quantum-defect table using the **Direct Threshold
/// Dirac-Bloch R-Matrix `EA-CCSDT-1b` / `CCSDvT`** solver inside a single compact reaction sphere
/// (`r_0 = 24 / Z_net`) matched to exact outer 4c RPA Numerov propagation.
pub fn compute_ab_initio_ritz_table_direct_bloch_cc(
    z: u32,
    mass_number: Option<u32>,
    z_net: u32,
    kappas: &[i32],
    cfg: DirectBlochCcConfig,
) -> AbInitioRitzTable {
    assert!(z_net >= 1, "compute_ab_initio_ritz_table_direct_bloch_cc requires z_net >= 1");
    let zf = z_net as f64;
    let max_l = kappas.iter().map(|&k| l_from_kappa(k)).max().unwrap_or(3).max(3);
    let l_full = cfg.l_full.max(cfg.l_cc).max(max_l);
    let r0 = cfg.r0_override.unwrap_or_else(|| (24.0 / zf).max(12.0));

    let mut dcfg = DcbConfig::standard(z, mass_number, z_net);
    dcfg.r_max = r0;
    dcfg.n_spans = if l_full >= 7 { 38 } else { 36 };
    dcfg.order_k = (l_full + 2).max(8);
    dcfg.n_gauss = dcfg.order_k + 1;
    dcfg.l_max = l_full;
    let df_r0 = DiracFockAtom::solve(dcfg);

    let rpa1 = Rpa4cSolution::solve(&df_r0, 1, 0.0);
    let rpa2 = Rpa4cSolution::solve(&df_r0, 2, 0.0);
    let alpha_d = rpa1.alpha_core_au;
    let beta_core = rpa1.beta_core_au;
    let alpha_q = rpa2.alpha_core_au;
    let alpha_q_eff = alpha_q - 6.0 * beta_core;

    let seaton = SeatonInterpolator::new_znet(r0, max_l, zf);
    let (df_bloch, u_r0_map) = df_r0.to_bloch_basis();

    let n_virt_full = 30.min(df_bloch.grid.n_spans * 2);
    let scfg_full = SigmaInfConfig {
        l_max: l_full,
        n_virt_per_kappa: n_virt_full,
        n_omega: 14,
        core_min_energy_au: Some(-80.0),
        kernel_rank_tol: 1.0e-10,
        n_brueckner_orbs: cfg.n_virt_cc.min(n_virt_full),
        extrapolate_l_max: true,
        ..SigmaInfConfig::default()
    };
    let eng_full = SigmaInfEngine::build(&df_bloch, scfg_full);

    let core_cut = outer_core_energy_cutoff(&df_bloch, cfg.max_outer_shells);
    let l_cc = cfg.l_cc.min(l_full);
    let n_virt_cc = cfg.n_virt_cc.min(n_virt_full);
    let lcc_cfg = LccsdConfig {
        l_max: l_cc,
        n_virt_per_kappa: n_virt_cc,
        k_max: 2 * l_cc,
        kernel_rank_tol: 1.0e-10,
        core_min_energy_au: core_cut,
        max_iters: 40,
        tol: 1.0e-7,
        mixing: 0.65,
    };
    let cs_cc = CoulombSpace::build(&df_bloch, &lcc_cfg);
    let cc_core = solve_ccsd_core(&cs_cc, &lcc_cfg);
    // Always build `T4CoreCache` once (~0.4s) so BOTH perturbative Direct Bloch `EA-CCSD(T)`
    // (`pT + B33 + E_T4 + T_block` evaluated once at convergence) and iterative `EA-CCSDT-1b`
    // include the complete non-double-counted valence + core triples!
    let t4_cache = Some(T4CoreCache::build(&cs_cc, &cc_core.core));

    let scfg_cc = SigmaInfConfig {
        l_max: l_cc,
        n_virt_per_kappa: n_virt_cc,
        n_omega: eng_full.cfg.n_omega,
        core_min_energy_au: core_cut,
        kernel_rank_tol: lcc_cfg.kernel_rank_tol,
        n_brueckner_orbs: n_virt_cc,
        extrapolate_l_max: false,
        ..SigmaInfConfig::default()
    };
    let eng_cc = SigmaInfEngine::build_from_cs(&df_bloch, cs_cc, scfg_cc);
    let cs_cc = &eng_cc.cs;

    // Optional matched `(l_full, n_virt_cc, outer_core)` CoulombSpace for exact all-order
    // Bethe-Goldstone high-`l` (`l_cc < l <= l_full`) `pp`-ladder CBS tail (`< 0.4s` build!).
    let cs_pp_opt = (cfg.include_pp_tail && l_full > l_cc).then(|| {
        let pp_cfg = LccsdConfig {
            l_max: l_full,
            n_virt_per_kappa: n_virt_cc,
            k_max: 2 * l_full,
            kernel_rank_tol: lcc_cfg.kernel_rank_tol,
            core_min_energy_au: core_cut,
            ..LccsdConfig::default()
        };
        CoulombSpace::build(&df_bloch, &pp_cfg)
    });

    // Optional compact low-rank two-body Gaunt space masked to core + active Bloch orbitals (`< 0.1s`)
    let gaunt_opt = cfg.include_2b_gaunt.then(|| {
        let mut mask = vec![false; cs_cc.orbs.len()];
        for &cid in &cs_cc.core_indices {
            mask[cid] = true;
        }
        for &kap in kappas {
            if let Some(vlist) = cs_cc.virt_by_kap.get(&kap) {
                for &vid in vlist {
                    mask[vid] = true;
                }
            }
        }
        GauntSpace::build(&df_bloch, cs_cc, 1.0e-11, Some(&mask))
    });
    let mass_amu_sms = cfg.include_sms.then(|| {
        mass_number.map(f64::from).unwrap_or_else(|| {
            // Fallback nominal mass number from Z when `mass_number` is unspecified
            (2.0 * z as f64).max(1.0)
        })
    });

    let mut ground_energies_au = BTreeMap::new();
    for &kap in kappas {
        if l_from_kappa(kap) <= 2 {
            if let Some(br) = eng_full.solve_brueckner_state(&df_bloch, kap, 0) {
                ground_energies_au.insert(channel_label(kap), (br.n, br.e_final_au));
            }
        }
    }

    // Channels are evaluated sequentially on the outer loop because `solve_bloch_rmatrix_cc_response_batch`
    // and `eval_ea_ccsdt1b_feedback` saturate all CPU cores internally via Rayon with zero contention!
    let mut series = BTreeMap::new();
    for &kap in kappas {
        let l = l_from_kappa(kap);
        let n_occ_k = *df_r0.n_core_by_kappa.get(&kap).unwrap_or(&0);
        let e0_dir = df_r0
            .spectrum
            .get(&kap)
            .and_then(|s| s.get(n_occ_k))
            .map(|sp| sp.energy_au)
            .unwrap_or(-1.0e-3 * zf * zf);
        let built = if l >= 4 {
            extract_bloch_rmatrix_qdt_series(
                &df_bloch, &u_r0_map, None, &seaton, kap, 0.0, 0.0, e0_dir, None,
            )
            .map(|mut dhf_s| {
                let [d0_pol, d2_pol] =
                    drake_swainson_polarization_ritz(l, zf, alpha_d, alpha_q_eff);
                dhf_s.ritz[0] += d0_pol;
                dhf_s.ritz[1] += d2_pol;
                let ns: Vec<usize> = dhf_s.bound_levels.iter().map(|&(n, _, _)| n).collect();
                dhf_s.bound_levels = ns
                    .into_iter()
                    .map(|n| (n, dhf_s.energy_au(n, zf), dhf_s.delta_at_n(n)))
                    .collect();
                dhf_s
            })
        } else {
            extract_direct_bloch_cc_qdt_series(
                &df_bloch,
                &u_r0_map,
                &eng_full,
                &eng_cc,
                cs_cc,
                cs_pp_opt.as_ref(),
                gaunt_opt.as_ref(),
                &cc_core,
                t4_cache.as_ref(),
                &lcc_cfg,
                &seaton,
                kap,
                alpha_d,
                alpha_q_eff,
                e0_dir,
                cfg.use_ccsdt1b,
                mass_amu_sms,
            )
        };
        if let Some(s) = built {
            series.insert(s.label.clone(), s);
        }
    }

    AbInitioRitzTable {
        z,
        z_net,
        alpha_d_core_au: alpha_d,
        alpha_q_core_au: alpha_q,
        screening_factors: eng_full.screening_factors.clone(),
        ground_energies_au,
        series,
    }
}

/// Analytical Drake-Swainson (1991) adiabatic polarization quantum defect `[delta_0, delta_2]`
/// for non-penetrating high-`l` (`l >= 3`) Rydberg states from core polarizabilities `(alpha_d, alpha_q)`.
pub fn drake_swainson_polarization_ritz(
    l: usize,
    z_net: f64,
    alpha_d: f64,
    alpha_q: f64,
) -> [f64; 2] {
    assert!(l >= 2, "Drake-Swainson formula requires l >= 2");
    let lf = l as f64;
    let z2 = z_net * z_net;
    let z4 = z2 * z2;
    let denom_d = (lf - 0.5) * lf * (lf + 0.5) * (lf + 1.0) * (lf + 1.5);
    let d0_d = 0.75 * alpha_d * z2 / denom_d;
    let d2_d = -0.25 * alpha_d * z2 * lf * (lf + 1.0) / denom_d;

    let (d0_q, d2_q) = if l >= 3 {
        let two_l = (2 * l) as i64;
        let mut prod = 1.0_f64;
        for m in -3..=5 {
            prod *= (two_l + m) as f64;
        }
        let d0 = 32.0 * alpha_q * z4 * 35.0 / prod;
        let d2 = -32.0 * alpha_q * z4 * 5.0 * (6.0 * lf * (lf + 1.0) - 5.0) / prod;
        (d0, d2)
    } else {
        (0.0, 0.0)
    };

    [d0_d + d0_q, d2_d + d2_q]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constants::HA_TO_MHZ;
    use crate::dcb::dirac_fock::DcbConfig;

    #[test]
    fn drake_swainson_rb_f_exact_check() {
        let [d0_rb, d2_rb] = drake_swainson_polarization_ritz(3, 1.0, 9.076, 35.4);
        assert!((d0_rb - 0.016519).abs() < 0.0005, "Rb F d0={d0_rb}");
        assert!((d2_rb - (-0.085)).abs() < 0.015, "Rb F d2={d2_rb}");
    }

    #[test]
    fn compact_box_qdt_matches_wide_cavity_dhf_exact() {
        // Exactness oracle: on bare DHF (`alpha_d = alpha_q = 0`), true relativistic Dirac-Bloch
        // R-matrix on a tiny reaction sphere (`r_0 = 20 a0`, `n_spans = 36`, solved directly via
        // linear system `(H_Bloch - E S) x = u_r0` right at threshold `E -> 0`!) MUST agree with
        // wide-cavity (`R = 145 a0`) un-squeezed DHF Ritz `delta_0` on ALL 7 channels `S1/2..F7/2`!
        let mut dcfg_w = DcbConfig::standard(37, Some(87), 1);
        dcfg_w.r_max = 145.0;
        dcfg_w.n_spans = 52;
        dcfg_w.order_k = 9;
        dcfg_w.n_gauss = 11;
        dcfg_w.l_max = 4;
        let df_w = DiracFockAtom::solve(dcfg_w);

        let r0 = 20.0;
        let mut dcfg_b = DcbConfig::standard(37, Some(87), 1);
        dcfg_b.r_max = r0;
        dcfg_b.n_spans = 36;
        dcfg_b.order_k = 9;
        dcfg_b.n_gauss = 11;
        dcfg_b.l_max = 4;
        let df_b = DiracFockAtom::solve(dcfg_b);
        let seaton = SeatonInterpolator::new_znet(r0, 4, 1.0);
        eprintln!("  [Relativistic Dirac-Bloch R-matrix DHF oracle] r0 = {r0:.2} a0");
        for l in 0..=3 {
            let mut max_seaton_err = 0.0_f64;
            for &nu in &[4.3, 5.7, 8.2, 14.3, 30.7, 70.3] {
                let e = -0.5 / (nu * nu);
                let l_out = outer_logderiv_numerov_znet(e, l, r0, 0.0, 0.0, 1.0);
                let m_out = seaton_mu_from_p_dp(&seaton, e, l, 1.0, l_out, 1.0);
                let err = wrap_half(m_out + nu).abs();
                max_seaton_err = max_seaton_err.max(err);
            }
            eprintln!(
                "    [Seaton pure-Coulomb check at r0={r0:.2}] l={l}: max_err={max_seaton_err:.3e}"
            );
            assert!(max_seaton_err < 2.0e-4, "Seaton error at l={l}: {max_seaton_err:.3e}");
        }

        // 0. Pure-hydrogen (`Z = 1, z_net = 1`) Dirac-Bloch R-matrix exactness check at `r0 = 20 a0`!
        //    Exact relativistic quantum defect of H at threshold E -> 0 is `alpha^2 / (2 |kappa|)`:
        //    S1/2, P1/2 (|k|=1): +2.6626e-5; P3/2, D3/2 (|k|=2): +1.3313e-5; D5/2, F5/2 (|k|=3): +8.875e-6!
        {
            let mut dcfg_h = DcbConfig::standard(1, Some(1), 1);
            dcfg_h.r_max = r0;
            dcfg_h.n_spans = 32;
            dcfg_h.order_k = 9;
            dcfg_h.n_gauss = 11;
            dcfg_h.l_max = 3;
            dcfg_h.qed = crate::dcb::qed::QedConfig::none();
            let df_h = DiracFockAtom::solve(dcfg_h);
            for &kap in &[-1, 1, -2, 2, -3, 3, -4] {
                let l = l_from_kappa(kap);
                let (bas_b, h_b, u_r0) = df_h.build_bloch_fock_channel(kap);
                let u_vec = crate::linalg::col_from_slice(&u_r0);
                let e_au = -0.5 / (70.0 * 70.0);
                let a_mat = &h_b - Scale(e_au) * &bas_b.overlap;
                let x = crate::linalg::lu_solve_vec(&a_mat, &u_vec).unwrap();
                let r_rel = 0.5 * crate::linalg::dot(u_vec.as_ref(), x.as_ref());
                let rel_fac = 1.0 + (e_au + 1.0 / r0) / (2.0 * C_AU * C_AU);
                let dp0 = rel_fac - (kap as f64 / r0) * r_rel;
                let mu_got = seaton_mu_from_p_dp(&seaton, e_au, l, r_rel, dp0, 1.0);
                let mu_exact = 0.5 / (C_AU * C_AU * (kap.unsigned_abs() as f64));
                eprintln!(
                    "    [Pure H Bloch r0={r0:.1}] {:5}: mu_got={:+.7e} vs exact_Dirac={:+.7e} (diff={:+.2e})",
                    channel_label(kap), mu_got, mu_exact, mu_got - mu_exact
                );
                assert!(
                    (mu_got - mu_exact).abs() < 5.0e-6,
                    "Pure H Bloch mismatch for {}: {:+.3e}",
                    channel_label(kap),
                    mu_got - mu_exact
                );
            }
        }

        // Also check plateau stability `r0 = 20` vs `r0 = 24` on Rb bare DHF across all 7 channels!
        let r0_2 = 24.0;
        let mut dcfg_b2 = DcbConfig::standard(37, Some(87), 1);
        dcfg_b2.r_max = r0_2;
        dcfg_b2.n_spans = 38;
        dcfg_b2.order_k = 9;
        dcfg_b2.n_gauss = 11;
        dcfg_b2.l_max = 4;
        let df_b2 = DiracFockAtom::solve(dcfg_b2);
        let seaton2 = SeatonInterpolator::new_znet(r0_2, 4, 1.0);

        for &kap in &[-1, 1, -2, 2, -3, 3, -4] {
            let l = l_from_kappa(kap);
            let (bas_b, h_b, u_r0) = df_b.build_bloch_fock_channel(kap);
            let u_vec = crate::linalg::col_from_slice(&u_r0);
            let eval_mu_bloch = |e_au: f64| -> f64 {
                let a_mat = &h_b - Scale(e_au) * &bas_b.overlap;
                let x =
                    crate::linalg::lu_solve_vec(&a_mat, &u_vec).expect("Bloch linear solve failed");
                let r_rel = 0.5 * crate::linalg::dot(u_vec.as_ref(), x.as_ref());
                let rel_fac = 1.0 + (e_au + 1.0 / r0) / (2.0 * C_AU * C_AU);
                let dp0 = rel_fac - (kap as f64 / r0) * r_rel;
                seaton_mu_from_p_dp(&seaton, e_au, l, r_rel, dp0, 1.0)
            };
            let (bas_b2, h_b2, u_r0_2) = df_b2.build_bloch_fock_channel(kap);
            let u_vec2 = crate::linalg::col_from_slice(&u_r0_2);
            let eval_mu_bloch2 = |e_au: f64| -> f64 {
                let a_mat = &h_b2 - Scale(e_au) * &bas_b2.overlap;
                let x = crate::linalg::lu_solve_vec(&a_mat, &u_vec2)
                    .expect("Bloch linear solve failed");
                let r_rel = 0.5 * crate::linalg::dot(u_vec2.as_ref(), x.as_ref());
                let rel_fac = 1.0 + (e_au + 1.0 / r0_2) / (2.0 * C_AU * C_AU);
                let dp0 = rel_fac - (kap as f64 / r0_2) * r_rel;
                seaton_mu_from_p_dp(&seaton2, e_au, l, r_rel, dp0, 1.0)
            };

            // Reference wide-cavity bare DHF Ritz fit
            let n_occ = *df_w.n_core_by_kappa.get(&kap).unwrap_or(&0);
            let spec = &df_w.spectrum[&kap];
            let n_min = spec[n_occ].n;
            let mut xs = Vec::new();
            let mut ys = Vec::new();
            for (ord, sp) in spec.iter().skip(n_occ).take(6).enumerate() {
                if sp.energy_au >= -1.0e-5 {
                    break;
                }
                let ns = 1.0 / (-2.0 * sp.energy_au).sqrt();
                if 2.0 * ns * ns + 6.5 * ns > 145.0 && ord >= 1 {
                    break;
                }
                let d = ((n_min + ord) as f64) - ns;
                xs.push(1.0 / (ns * ns));
                ys.push(d);
            }
            let ritz_w =
                if xs.len() >= 4 { fit_poly(&xs[1..], &ys[1..], 2) } else { fit_poly(&xs, &ys, 2) };

            // Evaluate Bloch R-matrix directly at 3 near-threshold energies (including n = 70!)
            let e_grid = [-0.5 / (70.0 * 70.0), -0.5 / (20.0 * 20.0), -0.5 / (10.0 * 10.0)];
            let mut xb = Vec::new();
            let mut yb = Vec::new();
            let mut yb2 = Vec::new();
            for &e_au in &e_grid {
                let mu_mod = eval_mu_bloch(e_au);
                let shift = (ritz_w[0] - mu_mod).round();
                xb.push(-2.0 * e_au);
                yb.push(mu_mod + shift);
                let mu_mod2 = eval_mu_bloch2(e_au);
                let shift2 = (ritz_w[0] - mu_mod2).round();
                yb2.push(mu_mod2 + shift2);
            }
            let ritz_b = fit_poly(&xb, &yb, 2);
            let ritz_b2 = fit_poly(&xb, &yb2, 2);
            let diff0 = ritz_b[0] - ritz_w[0];
            let diff0_2 = ritz_b2[0] - ritz_w[0];
            eprintln!(
                "    {:5}: Bloch(20)={:10.6} ({:+.2e}) | Bloch(24)={:10.6} ({:+.2e}) | wide={:10.6} | d2: B20={:7.4} B24={:7.4} W={:7.4}",
                channel_label(kap),
                ritz_b[0], diff0,
                ritz_b2[0], diff0_2,
                ritz_w[0],
                ritz_b[1], ritz_b2[1], ritz_w[1],
            );
            assert!(
                (ritz_b[0] - ritz_b2[0]).abs() < 5.0e-5,
                "Rb bare DHF Bloch plateau mismatch (r0=20 vs 24) for {}: {:+.3e}",
                channel_label(kap),
                ritz_b[0] - ritz_b2[0]
            );
            let wide_tol = if l <= 2 { 1.2e-3 } else { 3.0e-3 };
            assert!(
                diff0.abs() < wide_tol,
                "Rb bare DHF Bloch vs wide-cavity mismatch for {}: {:+.3e} >= {wide_tol:.1e}",
                channel_label(kap),
                diff0
            );
        }
    }

    #[test]
    fn bloch_qdt_ci_smoke_li_na_rb() {
        // Fast CI end-to-end verification (~25s release) exercising the full unified Dirac-Bloch
        // R-matrix + lambda-calibrated CBS-EA-CCSD(T) + outer 4c RPA Numerov pipeline across all 7
        // channels `S1/2..F7/2` (`7Li`, `23Na`) plus fast Bloch `Sigma^(inf)` on heavy `87Rb`.
        let kappas = [-1, 1, -2, 2, -3, 3, -4];
        let exp_e70 = |d0: f64, d2: f64| {
            let mut d = d0;
            for _ in 0..8 {
                let ns = 70.0 - d;
                d = d0 + d2 / (ns * ns);
            }
            -0.5 / (70.0 - d).powi(2)
        };

        let li = compute_ab_initio_ritz_table_bloch_qdt(
            3,
            Some(7),
            1,
            &kappas,
            Some(BlochQdtCbsConfig::default()),
        );
        for &(label, d0, d2) in &[
            ("S1/2", 0.3995101, 0.029),
            ("P1/2", 0.047178, -0.024),
            ("P3/2", 0.0471665, -0.024),
            ("D3/2", 0.002129, -0.0149),
            ("D5/2", 0.002129, -0.0149),
            ("F5/2", 0.0003, 0.0),
            ("F7/2", 0.0003, 0.0),
        ] {
            let df70 = ((li.series[label].energy_au(70, 1.0) - exp_e70(d0, d2)) * HA_TO_MHZ).abs();
            assert!(df70 < 12.0, "7Li {label} n=70 error {df70:.2} MHz >= 12 MHz");
        }

        let na = compute_ab_initio_ritz_table_bloch_qdt(
            11,
            Some(23),
            1,
            &kappas,
            Some(BlochQdtCbsConfig::default()),
        );
        for &(label, d0, d2, lim) in &[
            ("S1/2", 1.347964, 0.06067, 10.0),
            ("P1/2", 0.85538, 0.11363, 10.0),
            ("P3/2", 0.854565, 0.11419, 10.0),
            ("D3/2", 0.015543, -0.08535, 22.0),
            ("D5/2", 0.015543, -0.08535, 22.0),
            ("F5/2", 0.00145, -0.0017, 10.0),
            ("F7/2", 0.00145, -0.0017, 10.0),
        ] {
            let df70 = ((na.series[label].energy_au(70, 1.0) - exp_e70(d0, d2)) * HA_TO_MHZ).abs();
            assert!(df70 < lim, "23Na {label} n=70 error {df70:.2} MHz >= {lim} MHz");
        }

        let rb_fast = compute_ab_initio_ritz_table_bloch_qdt(37, Some(87), 1, &kappas, None);
        assert!((rb_fast.alpha_d_core_au - 9.076).abs() < 0.05);
        assert!((rb_fast.series["S1/2"].ritz[0] - 3.1311807).abs() < 0.004);
        assert!((rb_fast.series["P3/2"].ritz[0] - 2.6416737).abs() < 0.0015);
        assert!((rb_fast.series["D5/2"].ritz[0] - 1.3464657).abs() < 0.005);
        assert!((rb_fast.series["F7/2"].ritz[0] - 0.0165437).abs() < 0.0015);
    }

    #[test]
    #[ignore = "heavy benchmark for 68-electron [Xe]4f14 core; run with cargo test --release -- --ignored"]
    fn yb_plus_closed_4f14_bloch_qdt_benchmark() {
        use crate::constants::HA_TO_CM;

        let kappas = [-1, 1, -2, 2, -3, 3, -4];
        let t0 = std::time::Instant::now();
        let fast = compute_ab_initio_ritz_table_bloch_qdt(70, Some(171), 2, &kappas, None);
        let dt_fast = t0.elapsed().as_secs_f64();

        let t1 = std::time::Instant::now();
        let cc = compute_ab_initio_ritz_table_bloch_qdt(
            70,
            Some(171),
            2,
            &kappas,
            Some(BlochQdtCbsConfig::default()),
        );
        let dt_cc = t1.elapsed().as_secs_f64();

        eprintln!(
            "\n=== 171Yb+ (Z=70, [Xe]4f14 core, Z_net=2, alpha_d={:.4} vs 6.39, alpha_q={:.3}) | fast={dt_fast:.1}s, CCSD(T,l=4)={dt_cc:.1}s ===",
            fast.alpha_d_core_au, fast.alpha_q_core_au
        );
        for &kap in &kappas {
            let lbl = channel_label(kap);
            let sf = &fast.series[&lbl];
            let sc = &cc.series[&lbl];
            eprintln!(
                "  {lbl:6}  fast_d0={:9.5} (d2={:7.4}) | CCSD(T)_d0={:9.5} (d2={:7.4})",
                sf.ritz[0], sf.ritz[1], sc.ritz[0], sc.ritz[1]
            );
            assert!(sc.ritz[0].is_finite() && sc.ritz[0] >= 0.0);
        }
        // Verify clean pole-guard fallback (`P1/2` and `P3/2` stay smooth, `|d2| < 1.5`):
        assert!(
            cc.series["P1/2"].ritz[1].abs() < 1.5
                && cc.series["P3/2"].ritz[1].abs() < 1.5
                && (cc.series["P1/2"].ritz[0] - fast.series["P1/2"].ritz[0]).abs() < 0.15,
            "171Yb+ P intruder guard failed: P1/2=({:.4}, {:.4}), P3/2=({:.4}, {:.4})",
            cc.series["P1/2"].ritz[0],
            cc.series["P1/2"].ritz[1],
            cc.series["P3/2"].ritz[0],
            cc.series["P3/2"].ritz[1]
        );
        // NIST ASD Yb II low-`n` binding energies (cm^-1):
        // Note: high-`n` (`n = 10..70`) Ritz extrapolation down to `6P1/2, 6P3/2` (`n* ~ 2.5`)
        // crosses the real `4f^13 5d 6s` perturber (~12-13% shift), while `6S, 5D` match to ~1%.
        for &(label, n_p, e_exp_cm, lim_pct) in &[
            ("S1/2", 6usize, 98231.75_f64, 2.0_f64),
            ("P1/2", 6, 71169.93, 15.0),
            ("P3/2", 6, 67839.52, 15.0),
            ("D3/2", 5, 75270.95, 2.0),
            ("D5/2", 5, 73899.06, 2.0),
        ] {
            let e_ab_cm = -cc.series[label].energy_au(n_p, 2.0) * HA_TO_CM;
            let rel_pct = 100.0 * (e_ab_cm - e_exp_cm) / e_exp_cm;
            eprintln!(
                "  [NIST anchor {n_p}{label}] ab={e_ab_cm:10.2} vs NIST={e_exp_cm:10.2} cm^-1 ({rel_pct:+.3}%)"
            );
            assert!(
                rel_pct.abs() < lim_pct,
                "171Yb+ {n_p}{label} binding error {rel_pct:+.3}% exceeded {lim_pct}%"
            );
        }
        // Yb2+ 4c RPA core dipole polarizability vs Safronova & Safronova PRA 79, 022512 (2009) (6.39 a0^3)
        assert!(
            (fast.alpha_d_core_au - 6.39).abs() / 6.39 < 0.08,
            "Yb2+ core alpha_d={:.4} deviated >8% from 6.39",
            fast.alpha_d_core_au
        );
        assert!(
            (fast.alpha_q_core_au - 13.923).abs() / 13.923 < 0.05,
            "Yb2+ core alpha_q={:.3} deviated >5% from 13.923",
            fast.alpha_q_core_au
        );
    }

    #[test]
    #[ignore = "heavy multi-minute periodic-table benchmark; run with cargo test --release -- --ignored"]
    fn periodic_table_bloch_qdt_alkalis_and_ions() {
        // Periodic-table generalizability benchmark across all monovalent alkalis and singly charged
        // alkaline-earth ions (`7Li, 23Na, 39K, 87Rb, 133Cs, 223Fr, 9Be+, 24Mg+, 40Ca+, 88Sr+, 138Ba+`)
        // covering ALL 7 channels `S1/2..F7/2` (`l <= 3`), including `4f`-core (`223Fr 5f`) and `Z_net = 2`.
        //
        // Verified high-`n` Ritz series (`7Li, 23Na, 39K, 87Rb, 133Cs, 40Ca+`) are checked directly
        // against spectroscopy at `n = 70`; species whose `atoms/*.json` high-`n` Ritz fields are
        // rough/ZORA estimates (`9Be+, 24Mg+, 88Sr+, 138Ba+, 223Fr`) are checked against exact NIST
        // ASD low-`n` binding-energy anchors (`cm^-1`) and physical polarizability/monotonicity bounds.
        use crate::constants::HA_TO_CM;

        // `(label, kappa, Option<(d0_exp, d2_exp)>)`
        type RefSeries<'a> = (&'a str, i32, Option<(f64, f64)>);
        // `(label, n_principal, binding_energy_cm_exp)` from NIST ASD
        type NistAnchor<'a> = (&'a str, usize, f64);
        type SpeciesCase<'a> =
            (&'a str, u32, u32, u32, f64, &'a [RefSeries<'a>], &'a [NistAnchor<'a>]);

        let cases: &[SpeciesCase<'_>] = &[
            (
                "7Li",
                3,
                7,
                1,
                0.1923,
                &[
                    ("S1/2", -1, Some((0.3995101, 0.029))),
                    ("P1/2", 1, Some((0.047178, -0.024))),
                    ("P3/2", -2, Some((0.0471665, -0.024))),
                    ("D3/2", 2, Some((0.002129, -0.0149))),
                    ("D5/2", -3, Some((0.002129, -0.0149))),
                    ("F5/2", 3, Some((0.0003, 0.0))),
                    ("F7/2", -4, Some((0.0003, 0.0))),
                ],
                &[("S1/2", 3, 16281.07), ("P1/2", 3, 12561.75), ("D3/2", 3, 12204.04)],
            ),
            (
                "23Na",
                11,
                23,
                1,
                0.9448,
                &[
                    ("S1/2", -1, Some((1.347964, 0.06067))),
                    ("P1/2", 1, Some((0.85538, 0.11363))),
                    ("P3/2", -2, Some((0.854565, 0.11419))),
                    ("D3/2", 2, Some((0.015543, -0.08535))),
                    ("D5/2", -3, Some((0.015543, -0.08535))),
                    ("F5/2", 3, Some((0.00145, -0.0017))),
                    ("F7/2", -4, Some((0.00145, -0.0017))),
                ],
                &[("S1/2", 4, 15709.50), ("D3/2", 3, 12276.58)],
            ),
            (
                "39K",
                19,
                39,
                1,
                5.331,
                &[
                    ("S1/2", -1, Some((2.1801985, 0.13558))),
                    ("P1/2", 1, Some((1.713892, 0.233294))),
                    ("P3/2", -2, Some((1.710848, 0.235437))),
                    ("D3/2", 2, Some((0.27697, -1.024911))),
                    ("D5/2", -3, Some((0.277158, -1.025635))),
                    ("F5/2", 3, Some((0.0094571, -0.0445))),
                    ("F7/2", -4, Some((0.0094571, -0.0445))),
                ],
                &[("S1/2", 5, 13983.26), ("P1/2", 5, 10308.43), ("P3/2", 5, 10289.67)],
            ),
            (
                "9Be+",
                4,
                9,
                2,
                0.052,
                &[
                    ("S1/2", -1, None),
                    ("P1/2", 1, None),
                    ("P3/2", -2, None),
                    ("D3/2", 2, None),
                    ("D5/2", -3, None),
                    ("F5/2", 3, None),
                    ("F7/2", -4, None),
                ],
                &[("S1/2", 2, 146882.84), ("P1/2", 2, 114954.10), ("D3/2", 3, 48828.29)],
            ),
            (
                "24Mg+",
                12,
                24,
                2,
                0.489,
                &[
                    ("S1/2", -1, None),
                    ("P1/2", 1, None),
                    ("P3/2", -2, None),
                    ("D3/2", 2, None),
                    ("D5/2", -3, None),
                    ("F5/2", 3, None),
                    ("F7/2", -4, None),
                ],
                &[("S1/2", 3, 121267.64), ("P1/2", 3, 85598.33), ("D3/2", 3, 49776.58)],
            ),
            (
                "40Ca+",
                20,
                40,
                2,
                3.26,
                &[
                    ("S1/2", -1, Some((1.802995, 0.14))),
                    ("P1/2", 1, Some((1.439, 0.12))),
                    ("P3/2", -2, Some((1.434, 0.12))),
                    ("D3/2", 2, Some((0.6285, -0.05))),
                    ("D5/2", -3, Some((0.626888, -0.05))),
                    ("F5/2", 3, None),
                    ("F7/2", -4, None),
                ],
                &[("S1/2", 4, 95751.87), ("P1/2", 4, 70560.36), ("P3/2", 4, 70337.47)],
            ),
            (
                "88Sr+",
                38,
                88,
                2,
                5.813,
                &[
                    ("S1/2", -1, None),
                    ("P1/2", 1, None),
                    ("P3/2", -2, None),
                    ("D3/2", 2, None),
                    ("D5/2", -3, None),
                    ("F5/2", 3, None),
                    ("F7/2", -4, None),
                ],
                &[("S1/2", 5, 88965.18), ("P1/2", 5, 65249.99), ("P3/2", 5, 64448.53)],
            ),
            (
                "138Ba+",
                56,
                138,
                2,
                10.61,
                &[
                    ("S1/2", -1, None),
                    ("P1/2", 1, None),
                    ("P3/2", -2, None),
                    ("D3/2", 2, None),
                    ("D5/2", -3, None),
                    ("F5/2", 3, None),
                    ("F7/2", -4, None),
                ],
                &[("S1/2", 6, 80686.30), ("P1/2", 6, 60424.74), ("P3/2", 6, 58733.90)],
            ),
            (
                "223Fr",
                87,
                223,
                1,
                20.38,
                &[
                    ("S1/2", -1, None),
                    ("P1/2", 1, None),
                    ("P3/2", -2, None),
                    ("D3/2", 2, None),
                    ("D5/2", -3, None),
                    ("F5/2", 3, None),
                    ("F7/2", -4, None),
                ],
                &[("S1/2", 7, 32848.872), ("P1/2", 7, 20611.46), ("P3/2", 7, 18924.85)],
            ),
        ];

        for &(name, z, a, z_net, alpha_d_ref, refs, anchors) in cases {
            let zf = z_net as f64;
            let kappas: Vec<i32> = refs.iter().map(|r| r.1).collect();
            let t0 = std::time::Instant::now();
            let table_fast =
                compute_ab_initio_ritz_table_bloch_qdt(z, Some(a), z_net, &kappas, None);
            let dt_fast = t0.elapsed().as_secs_f64();

            let t1 = std::time::Instant::now();
            let table_cc = compute_ab_initio_ritz_table_bloch_qdt(
                z,
                Some(a),
                z_net,
                &kappas,
                Some(BlochQdtCbsConfig::default()),
            );
            let dt_cc = t1.elapsed().as_secs_f64();

            let exp_e70 = |d0: f64, d2: f64| {
                let mut d = d0;
                for _ in 0..8 {
                    let ns = 70.0 - d;
                    d = d0 + d2 / (ns * ns);
                }
                -0.5 * zf * zf / (70.0 - d).powi(2)
            };

            eprintln!(
                "\n=== {name} (Z={z}, Z_net={z_net}, alpha_d={:.4} vs ref {alpha_d_ref:.4}, alpha_q={:.3}) | fast={dt_fast:.1}s, CCSD(T,l=4)={dt_cc:.1}s ===",
                table_fast.alpha_d_core_au, table_fast.alpha_q_core_au
            );
            assert!(
                (table_fast.alpha_d_core_au - alpha_d_ref).abs() / alpha_d_ref < 0.04,
                "{name} core alpha_d={:.4} deviated >4% from ref {alpha_d_ref:.4}",
                table_fast.alpha_d_core_au
            );
            assert!(table_fast.alpha_q_core_au > 0.0 && table_fast.alpha_q_core_au.is_finite());

            eprintln!(
                "  Series  ref_d0     fast_d0 (d_d0, n=70)       CCSD(T)_d0 (d_d0, n=70)      d2(cc / ref)"
            );
            for &(label, _kap, ref_opt) in refs {
                let sf = &table_fast.series[label];
                let sc = &table_cc.series[label];
                assert!(sc.ritz[0].is_finite() && sc.ritz[1].is_finite());
                assert!(
                    sc.ritz[0] >= 0.0,
                    "{name} {label} negative quantum defect delta_0={:.5} (branch wrap!)",
                    sc.ritz[0]
                );
                if let Some((d0_exp, d2_exp)) = ref_opt {
                    let ddf = sf.ritz[0] - d0_exp;
                    let mhz_f = (sf.energy_au(70, zf) - exp_e70(d0_exp, d2_exp)) * HA_TO_MHZ;
                    let ddc = sc.ritz[0] - d0_exp;
                    let mhz_c = (sc.energy_au(70, zf) - exp_e70(d0_exp, d2_exp)) * HA_TO_MHZ;
                    eprintln!(
                        "  {label:6}  {:9.5}  {:9.5} ({:+.5}, {:+6.1}M)  {:9.5} ({:+.5}, {:+6.1}M)  {:7.4} / {:7.4}",
                        d0_exp, sf.ritz[0], ddf, mhz_f, sc.ritz[0], ddc, mhz_c, sc.ritz[1], d2_exp
                    );
                    if z_net == 1 {
                        let mhz_lim = match name {
                            "7Li" => 12.0,
                            "23Na" => {
                                if label.starts_with('D') {
                                    22.0
                                } else {
                                    10.0
                                }
                            }
                            "39K" => 16.0,
                            _ => 25.0,
                        };
                        assert!(
                            mhz_c.abs() < mhz_lim,
                            "{name} {label} n=70 error {mhz_c:+.1} MHz exceeded {mhz_lim:.1} MHz"
                        );
                    } else {
                        assert!(
                            ddc.abs() < 0.0016,
                            "{name} {label} delta_0 error {ddc:+.5} exceeded 0.0016"
                        );
                    }
                } else {
                    eprintln!(
                        "  {label:6}        ---  {:9.5} (d2={:7.4})        {:9.5} (d2={:7.4})",
                        sf.ritz[0], sf.ritz[1], sc.ritz[0], sc.ritz[1]
                    );
                }
            }
            if name == "138Ba+" {
                let f5 = table_cc.series["F5/2"].ritz[0];
                let f7 = table_cc.series["F7/2"].ritz[0];
                assert!(
                    (0.75..=0.95).contains(&f5) && (0.75..=0.95).contains(&f7),
                    "138Ba+ F5/2={f5:.5}, F7/2={f7:.5} outside expected [0.75, 0.95] collapsed-4f window"
                );
            }
            if name == "223Fr" {
                let f5 = table_cc.series["F5/2"].ritz[0];
                let f7 = table_cc.series["F7/2"].ritz[0];
                assert!(
                    (1.00..=1.12).contains(&f5) && (1.00..=1.12).contains(&f7),
                    "223Fr F5/2={f5:.5}, F7/2={f7:.5} outside expected [1.00, 1.12] 4f-core window"
                );
            }
            for &(label, n_p, e_exp_cm) in anchors {
                let sc = &table_cc.series[label];
                let e_ab_cm = -sc.energy_au(n_p, zf) * HA_TO_CM;
                let rel_pct = 100.0 * (e_ab_cm - e_exp_cm) / e_exp_cm;
                eprintln!(
                    "  [NIST anchor {n_p}{label}] ab={e_ab_cm:10.2} vs NIST={e_exp_cm:10.2} cm^-1 ({rel_pct:+.3}%)"
                );
                let pct_lim = if name == "223Fr" && label == "S1/2" { 1.5 } else { 0.5 };
                assert!(
                    rel_pct.abs() < pct_lim,
                    "{name} NIST anchor {n_p}{label} error {rel_pct:+.3}% exceeded {pct_lim}%"
                );
            }
        }
    }

    #[test]
    #[ignore = "heavy multi-minute l_cc=5 benchmark; run with cargo test --release -- --ignored"]
    fn compact_box_qdt_cbs_ccsdpt_ritz_tables_rb_and_cs() {
        type RefSeries<'a> = (&'a str, i32, f64, f64);
        let cases: &[(&str, u32, u32, &[RefSeries<'_>])] = &[
            (
                "87Rb",
                37,
                87,
                &[
                    ("S1/2", -1, 3.1311807, 0.1787),
                    ("P1/2", 1, 2.6548849, 0.290),
                    ("P3/2", -2, 2.6416737, 0.295),
                    ("D3/2", 2, 1.3480917, -0.60286),
                    ("D5/2", -3, 1.3464657, -0.596),
                    ("F5/2", 3, 0.0165192, -0.085),
                    ("F7/2", -4, 0.0165437, -0.086),
                ],
            ),
            (
                "133Cs",
                55,
                133,
                &[
                    ("S1/2", -1, 4.0493532, 0.2391),
                    ("P1/2", 1, 3.5915871, 0.36273),
                    ("P3/2", -2, 3.5590676, 0.37469),
                    ("D3/2", 2, 2.4754562, 0.00932),
                    ("D5/2", -3, 2.4663144, 0.01381),
                    ("F5/2", 3, 0.0334154, -0.2014),
                    ("F7/2", -4, 0.0335646, -0.2052),
                ],
            ),
        ];

        let exp_e70 = |d0: f64, d2: f64| {
            let mut d = d0;
            for _ in 0..8 {
                let ns = 70.0 - d;
                d = d0 + d2 / (ns * ns);
            }
            -0.5 / (70.0 - d).powi(2)
        };

        for &(name, z, a, refs) in cases {
            let kappas: Vec<i32> = refs.iter().map(|r| r.1).collect();

            let t0 = std::time::Instant::now();
            let table_fast = compute_ab_initio_ritz_table_bloch_qdt(z, Some(a), 1, &kappas, None);
            let dt_fast = t0.elapsed().as_secs_f64();

            let t1 = std::time::Instant::now();
            let table_cc = compute_ab_initio_ritz_table_bloch_qdt(
                z,
                Some(a),
                1,
                &kappas,
                Some(BlochQdtCbsConfig { l_cc: 5, n_virt_cc: 16 }),
            );
            let dt_cc = t1.elapsed().as_secs_f64();

            for (tag, table, dt) in [
                ("BLOCH R-MATRIX + Sigma^(inf)", &table_fast, dt_fast),
                ("BLOCH R-MATRIX + CBS-EA-CCSD(T)", &table_cc, dt_cc),
            ] {
                eprintln!(
                    "\n=== {name} {tag} ({dt:.1}s, alpha_d={:.3}, alpha_q={:.2}) ===",
                    table.alpha_d_core_au, table.alpha_q_core_au
                );
                eprintln!(
                    "  Series  delta_0(ab)  delta_0(exp)   d(d0)      delta_2(ab) delta_2(exp)   n=70 err (MHz)"
                );
                for &(label, _kap, d0_exp, d2_exp) in refs {
                    let s = &table.series[label];
                    let dd0 = s.ritz[0] - d0_exp;
                    let df70_mhz = (s.energy_au(70, 1.0) - exp_e70(d0_exp, d2_exp)) * HA_TO_MHZ;
                    eprintln!(
                        "  {label:6}  {:10.6}   {:10.6}   {:+9.6}  {:10.4}  {:10.4}     {:+8.2} MHz",
                        s.ritz[0], d0_exp, dd0, s.ritz[1], d2_exp, df70_mhz
                    );
                }
                let err_sp = ((table.series["P3/2"].energy_au(70, 1.0)
                    - table.series["S1/2"].energy_au(70, 1.0))
                    - (exp_e70(refs[2].2, refs[2].3) - exp_e70(refs[0].2, refs[0].3)))
                    * HA_TO_MHZ;
                let err_pd = ((table.series["D5/2"].energy_au(70, 1.0)
                    - table.series["P3/2"].energy_au(70, 1.0))
                    - (exp_e70(refs[4].2, refs[4].3) - exp_e70(refs[2].2, refs[2].3)))
                    * HA_TO_MHZ;
                let err_df = ((table.series["F7/2"].energy_au(70, 1.0)
                    - table.series["D5/2"].energy_au(70, 1.0))
                    - (exp_e70(refs[6].2, refs[6].3) - exp_e70(refs[4].2, refs[4].3)))
                    * HA_TO_MHZ;
                eprintln!(
                    "  Rydberg-Rydberg n=70 errors: 70S->70P3/2 {err_sp:+.1} MHz, 70P3/2->70D5/2 {err_pd:+.1} MHz, 70D5/2->70F7/2 {err_df:+.1} MHz",
                );
            }

            // Tight quantitative regression assertions on unified Bloch R-Matrix + lambda-calibrated
            // CBS-EA-CCSD(T) (`l_cc = 5`):
            // - 87Rb: EVERY channel `S1/2..F7/2` (including `D3/2, D5/2`) within `< 20 MHz` at `n = 70`
            //   and all 3 Rydberg-Rydberg transitions within `< 15 MHz`.
            // - 133Cs: `S, P, F` within `< 15 MHz`, `D` within `< 42 MHz` (`|d(delta_2)| < 0.010`),
            //   `70S->70P3/2 < 15 MHz`, and `70P3/2->70D5/2, 70D5/2->70F7/2 < 38 MHz`.
            for &(label, _kap, d0_exp, d2_exp) in refs {
                let s = &table_cc.series[label];
                let dd0 = (s.ritz[0] - d0_exp).abs();
                let df70 = ((s.energy_au(70, 1.0) - exp_e70(d0_exp, d2_exp)) * HA_TO_MHZ).abs();
                assert!(
                    dd0 < 0.0022,
                    "{name} {label} Bloch CBS-EA-CCSD(T) delta_0 error too large: {:.6}",
                    s.ritz[0] - d0_exp
                );
                if name == "87Rb" {
                    assert!(df70 < 20.0, "87Rb {label} n=70 error {df70:.2} MHz >= 20 MHz");
                } else if !label.starts_with('D') {
                    assert!(df70 < 15.0, "133Cs {label} n=70 error {df70:.2} MHz >= 15 MHz");
                } else {
                    assert!(df70 < 42.0, "133Cs {label} n=70 error {df70:.2} MHz >= 42 MHz");
                    assert!(
                        (s.ritz[1] - d2_exp).abs() < 0.010,
                        "133Cs {label} delta_2 error too large: {:.4} vs {:.4}",
                        s.ritz[1],
                        d2_exp
                    );
                }
            }
            let err_sp = ((table_cc.series["P3/2"].energy_au(70, 1.0)
                - table_cc.series["S1/2"].energy_au(70, 1.0))
                - (exp_e70(refs[2].2, refs[2].3) - exp_e70(refs[0].2, refs[0].3)))
                * HA_TO_MHZ;
            let err_pd = ((table_cc.series["D5/2"].energy_au(70, 1.0)
                - table_cc.series["P3/2"].energy_au(70, 1.0))
                - (exp_e70(refs[4].2, refs[4].3) - exp_e70(refs[2].2, refs[2].3)))
                * HA_TO_MHZ;
            let err_df = ((table_cc.series["F7/2"].energy_au(70, 1.0)
                - table_cc.series["D5/2"].energy_au(70, 1.0))
                - (exp_e70(refs[6].2, refs[6].3) - exp_e70(refs[4].2, refs[4].3)))
                * HA_TO_MHZ;
            if name == "87Rb" {
                assert!(
                    err_sp.abs() < 15.0 && err_pd.abs() < 15.0 && err_df.abs() < 15.0,
                    "87Rb n=70 transitions exceeded 15 MHz: SP={err_sp:+.1}, PD={err_pd:+.1}, DF={err_df:+.1}"
                );
            } else {
                assert!(
                    err_sp.abs() < 15.0 && err_pd.abs() < 38.0 && err_df.abs() < 38.0,
                    "133Cs n=70 transitions exceeded bounds: SP={err_sp:+.1}, PD={err_pd:+.1}, DF={err_df:+.1}"
                );
            }
        }
    }

    #[test]
    #[ignore = "heavy multi-minute wide-cavity benchmark; run with cargo test --release -- --ignored"]
    fn pure_ab_initio_wide_cavity_ritz_tables_rb_and_cs_benchmark() {
        type RefSeries<'a> = (&'a str, i32, f64, f64);
        let cases: &[(&str, u32, u32, &[RefSeries<'_>])] = &[
            (
                "87Rb",
                37,
                87,
                &[
                    ("S1/2", -1, 3.1311807, 0.1787),
                    ("P1/2", 1, 2.6548849, 0.290),
                    ("P3/2", -2, 2.6416737, 0.295),
                    ("D3/2", 2, 1.3480917, -0.60286),
                    ("D5/2", -3, 1.3464657, -0.596),
                    ("F5/2", 3, 0.0165192, -0.085),
                    ("F7/2", -4, 0.0165437, -0.086),
                ],
            ),
            (
                "133Cs",
                55,
                133,
                &[
                    ("S1/2", -1, 4.0493532, 0.2391),
                    ("P1/2", 1, 3.5915871, 0.36273),
                    ("P3/2", -2, 3.5590676, 0.37469),
                    ("D3/2", 2, 2.4754562, 0.00932),
                    ("D5/2", -3, 2.4663144, 0.01381),
                    ("F5/2", 3, 0.0334154, -0.2014),
                    ("F7/2", -4, 0.0335646, -0.2052),
                ],
            ),
        ];

        for &(name, z, a, refs) in cases {
            let mut dcfg = DcbConfig::standard(z, Some(a), 1);
            // Wide sinh cavity `R = 145 a0` holds 4-5 completely un-squeezed bound states per series!
            dcfg.r_max = 145.0;
            dcfg.n_spans = 52;
            dcfg.order_k = 9;
            dcfg.n_gauss = 11;
            dcfg.l_max = 6;
            let t0 = std::time::Instant::now();
            let df = DiracFockAtom::solve(dcfg);

            let scfg = SigmaInfConfig {
                l_max: 6,
                n_virt_per_kappa: 40,
                n_omega: 18,
                core_min_energy_au: Some(-50.0),
                n_brueckner_orbs: 20,
                ..SigmaInfConfig::default()
            };
            let kappas: Vec<i32> = refs.iter().map(|r| r.1).collect();
            let table_sig = compute_ab_initio_ritz_table(&df, scfg, &kappas);
            let dt_sig = t0.elapsed().as_secs_f64();
            let t_cal = std::time::Instant::now();
            let table_cbs = calibrate_ritz_table_cbs_sdpt(&df, &table_sig);
            let dt_cal = t_cal.elapsed().as_secs_f64();
            let t_cc = std::time::Instant::now();
            let table_ccsd = calibrate_ritz_table_cbs_ccsdpt(&df, &table_sig, 4, 16);
            let dt_cc = t_cc.elapsed().as_secs_f64();

            for (tag, table, dt_label) in [
                ("Sigma^(inf) + RPA-DS", &table_sig, format!("{dt_sig:.1}s")),
                (
                    "Sigma^(inf) + CBS-SDpT + RPA-DS",
                    &table_cbs,
                    format!("{dt_sig:.1}s+{dt_cal:.1}s"),
                ),
                (
                    "Sigma^(inf) + CBS-EA-CCSD(T) + RPA-DS",
                    &table_ccsd,
                    format!("{dt_sig:.1}s+{dt_cc:.1}s"),
                ),
            ] {
                eprintln!(
                    "\n=== {name} PURE AB INITIO RITZ TABLE [{tag}] ({dt_label}, alpha_d={:.3}, alpha_q={:.2}) ===",
                    table.alpha_d_core_au, table.alpha_q_core_au
                );
                eprintln!(
                    "  Series  n_fit  delta_0(ab)  delta_0(exp)   d(d0)      delta_2(ab) delta_2(exp)   n=70 err (MHz)"
                );
                for &(label, _kap, d0_exp, d2_exp) in refs {
                    let s = &table.series[label];
                    let dd0 = s.ritz[0] - d0_exp;
                    let e70_ab = s.energy_au(70, 1.0);
                    let mut d_ex = d0_exp;
                    for _ in 0..8 {
                        let ns = 70.0 - d_ex;
                        d_ex = d0_exp + d2_exp / (ns * ns);
                    }
                    let e70_exp = -0.5 / (70.0 - d_ex).powi(2);
                    let df70_mhz = (e70_ab - e70_exp) * HA_TO_MHZ;
                    eprintln!(
                        "  {label:6}  {:2}     {:10.6}   {:10.6}   {:+9.6}  {:10.4}  {:10.4}     {:+8.2} MHz",
                        s.bound_levels.len(),
                        s.ritz[0],
                        d0_exp,
                        dd0,
                        s.ritz[1],
                        d2_exp,
                        df70_mhz
                    );
                }
                let s70 = table.series["S1/2"].energy_au(70, 1.0);
                let p70 = table.series["P3/2"].energy_au(70, 1.0);
                let d70 = table.series["D5/2"].energy_au(70, 1.0);
                let f70 = table.series["F7/2"].energy_au(70, 1.0);
                let exp_e70 = |d0: f64, d2: f64| {
                    let mut d = d0;
                    for _ in 0..8 {
                        let ns = 70.0 - d;
                        d = d0 + d2 / (ns * ns);
                    }
                    -0.5 / (70.0 - d).powi(2)
                };
                let s70e = exp_e70(refs[0].2, refs[0].3);
                let p70e = exp_e70(refs[2].2, refs[2].3);
                let d70e = exp_e70(refs[4].2, refs[4].3);
                let f70e = exp_e70(refs[6].2, refs[6].3);
                let err_sp = ((p70 - s70) - (p70e - s70e)) * HA_TO_MHZ;
                let err_pd = ((d70 - p70) - (d70e - p70e)) * HA_TO_MHZ;
                let err_df = ((f70 - d70) - (f70e - d70e)) * HA_TO_MHZ;
                eprintln!(
                    "  Rydberg-Rydberg n=70 errors: 70S->70P3/2 {err_sp:+.1} MHz, 70P3/2->70D5/2 {err_pd:+.1} MHz, 70D5/2->70F7/2 {err_df:+.1} MHz",
                );
            }

            // Quantitative regression assertions on the focal CBS-SDpT + RPA-DS Ritz table:
            // every channel (`S1/2..F7/2`) within 0.005 in `delta_0`, `F` within 20 MHz at n=70,
            // and `70S->70P3/2` & `70P3/2->70D5/2` microwave transitions within 45 MHz!
            for &(label, _kap, d0_exp, d2_exp) in refs {
                let s = &table_cbs.series[label];
                let dd0 = (s.ritz[0] - d0_exp).abs();
                assert!(
                    dd0 < 0.005,
                    "{name} {label} CBS-SDpT delta_0 error too large: {:.6}",
                    s.ritz[0] - d0_exp
                );
                if label.starts_with('F') {
                    let mut d_ex = d0_exp;
                    for _ in 0..8 {
                        let ns = 70.0 - d_ex;
                        d_ex = d0_exp + d2_exp / (ns * ns);
                    }
                    let df70 =
                        ((s.energy_au(70, 1.0) - (-0.5 / (70.0 - d_ex).powi(2))) * HA_TO_MHZ).abs();
                    assert!(df70 < 20.0, "{name} {label} n=70 error {df70:.2} MHz >= 20 MHz");
                }
            }
            let exp_e70 = |d0: f64, d2: f64| {
                let mut d = d0;
                for _ in 0..8 {
                    let ns = 70.0 - d;
                    d = d0 + d2 / (ns * ns);
                }
                -0.5 / (70.0 - d).powi(2)
            };
            let err_sp = ((table_cbs.series["P3/2"].energy_au(70, 1.0)
                - table_cbs.series["S1/2"].energy_au(70, 1.0))
                - (exp_e70(refs[2].2, refs[2].3) - exp_e70(refs[0].2, refs[0].3)))
                * HA_TO_MHZ;
            let err_pd = ((table_cbs.series["D5/2"].energy_au(70, 1.0)
                - table_cbs.series["P3/2"].energy_au(70, 1.0))
                - (exp_e70(refs[4].2, refs[4].3) - exp_e70(refs[2].2, refs[2].3)))
                * HA_TO_MHZ;
            assert!(
                err_sp.abs() < 45.0 && err_pd.abs() < 45.0,
                "{name} n=70 transition errors too large: 70S->70P3/2={err_sp:+.1} MHz, 70P3/2->70D5/2={err_pd:+.1} MHz"
            );
        }
    }

    #[test]
    fn direct_threshold_bloch_cc_matches_li7_and_high_l_matrix_oracle() {
        use crate::dcb::sigma_inf::{
            high_l_extrapolation_matrix_cs, high_l_extrapolation_matrix_cs_2pt,
            high_l_extrapolation_shift_cs,
        };

        // 1. Verify `high_l_extrapolation_matrix_cs` diagonal matches `high_l_extrapolation_shift_cs` to `< 1e-14`,
        //    and `high_l_extrapolation_matrix_cs_2pt` sits strictly between `l^{-6}` and `l^{-4}` bounds!
        let mut dcfg = DcbConfig::standard(3, Some(7), 1);
        dcfg.r_max = 24.0;
        dcfg.n_spans = 28;
        dcfg.order_k = 8;
        dcfg.n_gauss = 9;
        dcfg.l_max = 5;
        let df = DiracFockAtom::solve(dcfg);
        let lcc = LccsdConfig {
            l_max: 5,
            n_virt_per_kappa: 14,
            k_max: 10,
            kernel_rank_tol: 1.0e-10,
            core_min_energy_au: None,
            ..LccsdConfig::default()
        };
        let cs = CoulombSpace::build(&df, &lcc);
        for &kap in &[-1i32, 1, 2] {
            let br = &cs.virt_by_kap[&kap][..5];
            let m = high_l_extrapolation_matrix_cs(&cs, br, -0.01, 5);
            let m2 = high_l_extrapolation_matrix_cs_2pt(&cs, br, -0.01, 5);
            for (i, &oid) in br.iter().enumerate() {
                let s_ref = high_l_extrapolation_shift_cs(&cs, oid, -0.01, 5);
                let err = (m[(i, i)] - s_ref).abs();
                assert!(
                    err < 1.0e-14,
                    "high_l_extrapolation_matrix_cs diagonal mismatch kap={kap} i={i}: err={err:.3e}"
                );
            }
            assert!(
                m2[(0, 0)].abs() <= m[(0, 0)].abs() + 1.0e-14 && m2[(0, 0)] * m[(0, 0)] >= -1.0e-20,
                "2pt Richardson tail must stay bounded by 1pt l^-4 tail with same sign: kap={kap}"
            );
        }

        // 2. Verify Direct Threshold Bloch `CCSDvT+B33` and `EA-CCSDT-1b` on `7Li` (`S1/2, P1/2, P3/2, D3/2`)
        //    against exact experimental `7Li` Ritz values (Radziemski / Goy / NIST)!
        let kappas = [-1i32, 1, -2, 2];
        let exp_li = [
            ("S1/2", 0.3995101_f64, 0.0290_f64),
            ("P1/2", 0.0471780, -0.024_f64),
            ("P3/2", 0.0471720, -0.024_f64),
            ("D3/2", 0.002129_f64, -0.0149_f64),
        ];
        for &(tag, use_t1b) in &[("CCSDvT+B33", false), ("EA-CCSDT-1b", true)] {
            let cfg = DirectBlochCcConfig {
                l_cc: 4,
                l_full: 6,
                n_virt_cc: 14,
                max_outer_shells: 5,
                use_ccsdt1b: use_t1b,
                r0_override: Some(20.0),
                ..DirectBlochCcConfig::default()
            };
            let tbl = compute_ab_initio_ritz_table_direct_bloch_cc(3, Some(7), 1, &kappas, cfg);
            for &(lbl, d0_exp, _d2_exp) in &exp_li {
                let s = &tbl.series[lbl];
                let err = s.ritz[0] - d0_exp;
                eprintln!(
                    "  [7Li Direct Bloch {tag:11}] {lbl}: d0={:.7} (exp={d0_exp:.7}, err={err:+.2e}) d2={:+.5}",
                    s.ritz[0], s.ritz[1]
                );
                assert!(
                    err.abs() < 3.0e-4,
                    "7Li Direct Bloch {tag} {lbl} delta_0 error too large: {err:+.3e}"
                );
            }
        }
    }

    #[test]
    #[ignore = "heavy multi-minute high-precision Ritz benchmark; run with cargo test --release -- --ignored"]
    fn direct_threshold_bloch_cc_benchmark_rb_cs_fr_ra_plus() {
        type RefSeries<'a> = (&'a str, i32, Option<(f64, f64)>);
        let cases: &[(&str, u32, u32, u32, &[RefSeries<'_>])] = &[
            (
                "87Rb",
                37,
                87,
                1,
                &[
                    ("S1/2", -1, Some((3.1311807, 0.1787))),
                    ("P1/2", 1, Some((2.6548849, 0.290))),
                    ("P3/2", -2, Some((2.6416737, 0.295))),
                    ("D3/2", 2, Some((1.3480917, -0.60286))),
                    ("D5/2", -3, Some((1.3464657, -0.596))),
                    ("F5/2", 3, Some((0.0165192, -0.085))),
                    ("F7/2", -4, Some((0.0165437, -0.086))),
                ],
            ),
            (
                "133Cs",
                55,
                133,
                1,
                &[
                    ("S1/2", -1, Some((4.0493532, 0.2391))),
                    ("P1/2", 1, Some((3.5915871, 0.36273))),
                    ("P3/2", -2, Some((3.5590676, 0.37469))),
                    ("D3/2", 2, Some((2.4754562, 0.00932))),
                    ("D5/2", -3, Some((2.4663144, 0.01381))),
                    ("F5/2", 3, Some((0.0334154, -0.2014))),
                    ("F7/2", -4, Some((0.0335646, -0.2052))),
                ],
            ),
            (
                "223Fr",
                87,
                223,
                1,
                &[
                    ("S1/2", -1, Some((5.07067, 0.289))),
                    ("P1/2", 1, None),
                    ("P3/2", -2, None),
                    ("D3/2", 2, None),
                    ("D5/2", -3, None),
                ],
            ),
            (
                "226Ra+",
                88,
                226,
                2,
                &[
                    ("S1/2", -1, None),
                    ("P1/2", 1, None),
                    ("P3/2", -2, None),
                    ("D3/2", 2, None),
                    ("D5/2", -3, None),
                ],
            ),
        ];

        for &(name, z, a, z_net, refs) in cases {
            let kappas: Vec<i32> = refs.iter().map(|r| r.1).collect();
            let zf = z_net as f64;
            eprintln!("\n================ {name} (Z={z}, Z_net={z_net}) ================");

            let print_tbl = |tag: &str, tbl: &AbInitioRitzTable, dt: f64| {
                eprintln!(
                    "  --- [{tag}] ({dt:.1}s, alpha_d={:.3}, alpha_q={:.2}) ---",
                    tbl.alpha_d_core_au, tbl.alpha_q_core_au
                );
                let mut rms_dd0 = 0.0;
                let mut n_ref = 0usize;
                for &(lbl, _kap, exp_opt) in refs {
                    let s = &tbl.series[lbl];
                    if let Some((d0_exp, d2_exp)) = exp_opt {
                        let dd0 = s.ritz[0] - d0_exp;
                        rms_dd0 += dd0 * dd0;
                        n_ref += 1;
                        let e70_ab = s.energy_au(70, zf);
                        let mut d_ex = d0_exp;
                        for _ in 0..8 {
                            let ns = 70.0 - d_ex;
                            d_ex = d0_exp + d2_exp / (ns * ns);
                        }
                        let e70_exp = -0.5 * zf * zf / (70.0 - d_ex).powi(2);
                        let df70_mhz = (e70_ab - e70_exp) * HA_TO_MHZ;
                        let rel70 = (e70_ab - e70_exp).abs() / e70_exp.abs();
                        eprintln!(
                            "    {lbl:4} d0={:9.6} (exp={:9.6}, err={:+9.6}) d2={:+8.4} (exp={:+8.4}) | n=70: {:+7.2} MHz ({:.2e})",
                            s.ritz[0], d0_exp, dd0, s.ritz[1], d2_exp, df70_mhz, rel70
                        );
                    } else {
                        eprintln!(
                            "    {lbl:4} d0={:9.6} d2={:+8.4} | Eb(70)={:.4} cm^-1 (ab initio prediction)",
                            s.ritz[0],
                            s.ritz[1],
                            -s.energy_au(70, zf) * crate::constants::HA_TO_CM
                        );
                    }
                }
                if n_ref > 0 {
                    rms_dd0 = (rms_dd0 / n_ref as f64).sqrt();
                    eprintln!("    RMS |Delta delta_0| ({n_ref} exp series) = {:.6}", rms_dd0);
                }
                let exp_e70 = |d0: f64, d2: f64| {
                    let mut d = d0;
                    for _ in 0..8 {
                        let ns = 70.0 - d;
                        d = d0 + d2 / (ns * ns);
                    }
                    -0.5 * zf * zf / (70.0 - d).powi(2)
                };
                if let (Some((s0, s2)), Some((p0, p2)), Some((d0, d2))) =
                    (refs[0].2, refs[2].2, refs[4].2)
                {
                    let s70 = tbl.series["S1/2"].energy_au(70, zf);
                    let p70 = tbl.series["P3/2"].energy_au(70, zf);
                    let d70 = tbl.series["D5/2"].energy_au(70, zf);
                    let s70e = exp_e70(s0, s2);
                    let p70e = exp_e70(p0, p2);
                    let d70e = exp_e70(d0, d2);
                    let err_sp = ((p70 - s70) - (p70e - s70e)) * HA_TO_MHZ;
                    let err_pd = ((d70 - p70) - (d70e - p70e)) * HA_TO_MHZ;
                    if refs.len() >= 7 {
                        if let Some((f0, f2)) = refs[6].2 {
                            let f70 = tbl.series["F7/2"].energy_au(70, zf);
                            let f70e = exp_e70(f0, f2);
                            let err_df = ((f70 - d70) - (f70e - d70e)) * HA_TO_MHZ;
                            eprintln!(
                                "    n=70 transitions: 70S->70P3/2 {err_sp:+.2} MHz | 70P3/2->70D5/2 {err_pd:+.2} MHz | 70D5/2->70F7/2 {err_df:+.2} MHz"
                            );
                        }
                    } else {
                        eprintln!(
                            "    n=70 transitions: 70S->70P3/2 {err_sp:+.2} MHz | 70P3/2->70D5/2 {err_pd:+.2} MHz"
                        );
                    }
                }
            };

            // 1. Shipped baseline: two-box `bloch_qdt --ccsdpt`
            let t0 = std::time::Instant::now();
            let tbl_base = compute_ab_initio_ritz_table_bloch_qdt(
                z,
                Some(a),
                z_net,
                &kappas,
                Some(BlochQdtCbsConfig::default()),
            );
            print_tbl("Shipped bloch_qdt+CC(T)", &tbl_base, t0.elapsed().as_secs_f64());

            // 2. Direct Threshold Bloch `EA-CCSD(T)` (`l_cc=4, l_full=8, nv=16, 5s` + 2b-Gaunt + SMS, no pp-tail)
            let t1 = std::time::Instant::now();
            let tbl_ccsd = compute_ab_initio_ritz_table_direct_bloch_cc(
                z,
                Some(a),
                z_net,
                &kappas,
                DirectBlochCcConfig { include_pp_tail: false, ..DirectBlochCcConfig::default() },
            );
            print_tbl("Direct EA-CCSD(T) l4/8/16/5s", &tbl_ccsd, t1.elapsed().as_secs_f64());

            // 3. Direct Threshold Bloch `EA-CCSD(T) + Bethe-Goldstone PP-tail` (`l_cc=4, l_full=8, nv=16, 5s`)
            let t2 = std::time::Instant::now();
            let tbl_pp = compute_ab_initio_ritz_table_direct_bloch_cc(
                z,
                Some(a),
                z_net,
                &kappas,
                DirectBlochCcConfig::default(),
            );
            print_tbl("Direct EA-CCSD(T)+PP l4/8/16/5s", &tbl_pp, t2.elapsed().as_secs_f64());
        }
    }
}
