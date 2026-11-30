//! Live gap-closure audit generating `paper/data/gap_audit.json`:
//! 1. Pure ab initio (lambda_l = 1) vs calibrated Sigma_1+RPA + delta_alpha_vc Pauli blocking
//!    across 8 one-valence atoms/ions (Li, Na, K, Rb, Cs, Fr, Ca+, Sr+) and key E1/E2 lines.
//! 2. Fresh unseen heavy divalent optical clocks (64Zn, 114Cd, 200Hg, 226Ra) at gamma_0 = 1 vs 0.5.
//! 3. Finite nuclear size (2-parameter Fermi vs point nucleus) on a nuclear-resolving FE-DVR grid
//!    for 87Rb, 133Cs, and 223Fr, plus point vs Fermi spectral convergence p = 3..10 on 87Rb 1s.
//! 4. Direct BBR bound-free photoionization (Gamma_PI) at 300 K across 87Rb and 133Cs nS states
//!    benchmarked against Beterov et al. 2009 Eq. (27) and Branden et al. 2010 measurements.
//! 5. Verified p = 3..10 stiff FE-DVR TRK & gauge sweep via `checked_symmetric_eigen`.

use std::fs;
use std::path::Path;

use anyhow::Result;
use nalgebra::{DMatrix, DVector};
use serde::Serialize;

use fugu::atoms::load_atom;
use fugu::ci_rpa::solve_divalent_ci_rpa_ablation;
use fugu::constants::{core_config_for_z_net, A0_M, C_AU, HA_TO_CM};
use fugu::core_df::{build_fock_exchange, solve_frozen_core_rel_hf_znet, CoreOrbital};
use fugu::fedvr::FeDvr;
use fugu::fields::compute_lifetime;
use fugu::AlkaliAtom;

/// 2-parameter Fermi nuclear potential `V_N(r)` in atomic units (Hartrees) for nuclear charge `z`,
/// RMS charge radius `r_rms_fm` (fm), and 90-10% skin thickness `t_fm` (fm).
/// Returns `(v_nuc_on_nodes, v_nuc_at_origin, c_fermi_fm)`.
fn build_fermi_nuclear_potential(
    z: u32,
    r_rms_fm: f64,
    t_fm: f64,
    r_au: &[f64],
) -> (Vec<f64>, f64, f64) {
    let fm_to_au = 1.0e-15 / A0_M;
    let a = t_fm / (4.0 * 3.0_f64.ln());

    // Composite Simpson integration on [lo, hi] in fm for Fermi moments
    let simpson = |lo: f64, hi: f64, n_even: usize, f: &dyn Fn(f64) -> f64| -> f64 {
        if hi <= lo {
            return 0.0;
        }
        let h = (hi - lo) / (n_even as f64);
        let mut s = f(lo) + f(hi);
        for i in 1..n_even {
            let x = lo + h * (i as f64);
            s += if i % 2 == 1 { 4.0 } else { 2.0 } * f(x);
        }
        s * h / 3.0
    };

    let fermi = |x: f64, c: f64| -> f64 {
        let arg = (x - c) / a;
        if arg > 60.0 {
            0.0
        } else if arg < -60.0 {
            1.0
        } else {
            1.0 / (1.0 + arg.exp())
        }
    };

    let r_cut = 40.0_f64.max(r_rms_fm * 6.0);
    let moment =
        |c: f64, pow: i32| -> f64 { simpson(0.0, r_cut, 800, &|x| x.powi(pow) * fermi(x, c)) };

    // Solve <r^2> = M4(c)/M2(c) = r_rms^2 by bisection
    let target = r_rms_fm * r_rms_fm;
    let mut lo = 0.5_f64;
    let mut hi = 12.0_f64;
    for _ in 0..64 {
        let mid = 0.5 * (lo + hi);
        let rms2 = moment(mid, 4) / moment(mid, 2);
        if rms2 < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let c_fm = 0.5 * (lo + hi);
    let norm = moment(c_fm, 2);
    let m1_tot = moment(c_fm, 1);
    let zf = z as f64;
    let v0_au = -(zf / fm_to_au) * (m1_tot / norm);

    let v_nodes: Vec<f64> = r_au
        .iter()
        .map(|&ra| {
            let x = ra / fm_to_au;
            if x >= r_cut {
                -zf / ra
            } else {
                let n_in = ((x / r_cut * 400.0).ceil() as usize * 2).max(40);
                let n_out = (((r_cut - x) / r_cut * 400.0).ceil() as usize * 2).max(40);
                let i_in = simpson(0.0, x, n_in, &|s| s * s * fermi(s, c_fm));
                let i_out = simpson(x, r_cut, n_out, &|s| s * fermi(s, c_fm));
                -(zf / fm_to_au) / norm * (i_in / x + i_out)
            }
        })
        .collect();

    (v_nodes, v0_au, c_fm)
}

/// Self-consistent frozen-core ZORA-DF with arbitrary nuclear potential `v_nuc(r)` and optional
/// finite-nucleus origin boundary term `v0_au` (at `r = 0`, where `(d/dr + kappa/r) u -> (1+kappa) u'(0)`).
fn solve_zora_df_with_potential(
    z: u32,
    grid: &FeDvr,
    g_k: &[DMatrix<f64>],
    v_nuc: &[f64],
    v0_origin: Option<f64>,
) -> (Vec<f64>, Vec<CoreOrbital>, f64, f64, f64) {
    let n = grid.n();
    let zf = z as f64;
    let n_core = (z - 1) as f64;
    let alpha_scr = 1.15 * n_core.cbrt().max(1.0);
    let mut v_dir: Vec<f64> =
        grid.r.iter().map(|&r| n_core * (1.0 - (-alpha_scr * r).exp()) / r).collect();

    let mut subshells = Vec::new();
    for (nc, lc) in core_config_for_z_net(z, 1) {
        if lc == 0 {
            subshells.push((nc, 0, 0.5, -1));
        } else {
            subshells.push((nc, lc, lc as f64 - 0.5, lc as i32));
            subshells.push((nc, lc, lc as f64 + 0.5, -((lc + 1) as i32)));
        }
    }
    let mut groups: std::collections::BTreeMap<(usize, i32), Vec<(usize, f64)>> =
        std::collections::BTreeMap::new();
    for &(nc, lc, jc, kap) in &subshells {
        groups.entry((lc, kap)).or_default().push((nc, jc));
    }
    for v in groups.values_mut() {
        v.sort_by_key(|&(nc, _)| nc);
    }

    let build_zora_with_origin = |kap: i32, m_r: &[f64], v_loc0: Option<f64>| -> DMatrix<f64> {
        if let Some(v0) = v_loc0 {
            let m0 = 1.0 / (1.0 - v0 / (2.0 * C_AU * C_AU));
            grid.build_zora_t_with_origin(kap, m_r, m0)
        } else {
            grid.build_zora_t(kap, m_r)
        }
    };

    let mut orbitals: Vec<CoreOrbital> = Vec::new();
    let mix = 0.45;
    for iter in 0..80 {
        let v_loc: Vec<f64> = (0..n).map(|i| v_nuc[i] + v_dir[i]).collect();
        let m_r = FeDvr::zora_mass_factor(&v_loc);
        let v_loc0 = v0_origin.map(|v0| v0 + v_dir[0]);
        let mut next_orbs = Vec::with_capacity(subshells.len());
        let mut rho = DVector::<f64>::zeros(n);

        for (&(lc, kap), list) in &groups {
            let jc = list[0].1;
            let mut h = build_zora_with_origin(kap, &m_r, v_loc0);
            for i in 0..n {
                h[(i, i)] += v_loc[i];
            }
            if !orbitals.is_empty() {
                h += build_fock_exchange(lc, jc, &orbitals, g_k);
            }
            let (evals, evecs) = FeDvr::checked_symmetric_eigen(&h);
            for (idx_shell, &(nc, jv)) in list.iter().enumerate() {
                let e_val = evals[idx_shell];
                let mut psi: Vec<f64> = evecs.column(idx_shell).iter().copied().collect();
                if let Some(&s) = psi.iter().find(|&&v| v.abs() > 1.0e-4) {
                    if s < 0.0 {
                        for v in &mut psi {
                            *v = -*v;
                        }
                    }
                }
                let occ = 2.0 * jv + 1.0;
                for i in 0..n {
                    rho[i] += occ * psi[i] * psi[i];
                }
                next_orbs.push(CoreOrbital {
                    n: nc,
                    l: lc,
                    j: jv,
                    kappa: kap,
                    energy_au: e_val,
                    psi,
                });
            }
        }
        let v_dir_new = &g_k[0] * &rho;
        let mut max_diff = 0.0f64;
        for i in 0..n {
            max_diff = max_diff.max((v_dir_new[i] - v_dir[i]).abs());
            v_dir[i] = (1.0 - mix) * v_dir[i] + mix * v_dir_new[i];
        }
        orbitals = next_orbs;
        if iter >= 5 && max_diff < 1.0e-10 {
            break;
        }
    }

    // Extract lowest valence ns, np1/2, np3/2 DF energies
    let v_loc: Vec<f64> = (0..n).map(|i| v_nuc[i] + v_dir[i]).collect();
    let m_r = FeDvr::zora_mass_factor(&v_loc);
    let v_loc0 = v0_origin.map(|v0| v0 + v_dir[0]);
    let val_energy = |l: usize, j: f64, kap: i32| -> f64 {
        let mut h = build_zora_with_origin(kap, &m_r, v_loc0);
        for i in 0..n {
            h[(i, i)] += v_loc[i];
        }
        h += build_fock_exchange(l, j, &orbitals, g_k);
        let (evals, _) = FeDvr::checked_symmetric_eigen(&h);
        let n_occ = orbitals.iter().filter(|o| o.l == l && o.kappa == kap).count();
        evals[n_occ]
    };
    let e_ns = val_energy(0, 0.5, -1);
    let e_np1 = val_energy(1, 0.5, 1);
    let e_np3 = val_energy(1, 1.5, -2);
    let _ = zf;
    (v_dir, orbitals, e_ns, e_np1, e_np3)
}

fn main() -> Result<()> {
    let out_dir = Path::new("paper/data");

    // =========================================================================
    // 1. Gap 1 + Gap 3b: Unscaled (lambda_l = 1) vs Calibrated Sigma_1+RPA + delta_alpha_vc
    // =========================================================================
    println!("=== [1] Unscaled (lambda_l=1) vs Calibrated Sigma_1+RPA + delta_alpha_vc ===");
    #[derive(Serialize)]
    struct UnscaledPolRow {
        species: String,
        z: u32,
        ref_val: f64,
        ref_unc: f64,
        ref_kind: String,
        alpha0_unscaled_rpa: f64,
        err_unscaled_pct: f64,
        alpha0_cal_rpa: f64,
        err_cal_pct: f64,
        delta_alpha_vc_bare: f64,
        delta_alpha_vc_rpa: f64,
        alpha0_cal_plus_vc: f64,
        err_cal_plus_vc_pct: f64,
    }
    let pol_specs: [(&str, f64, f64, &str); 8] = [
        ("7Li", 164.2, 1.1, "expt"),
        ("23Na", 162.7, 0.8, "expt"),
        ("39K", 290.0, 0.5, "expt"),
        ("87Rb", 320.1, 0.6, "expt"),
        ("133Cs", 401.2, 0.7, "expt"),
        ("223Fr", 317.8, 2.4, "theory"),
        ("40Ca+", 76.1, 0.5, "theory"),
        ("88Sr+", 91.3, 0.9, "theory"),
    ];
    let mut pol_rows = Vec::new();
    for (sp, rval, runc, rkind) in pol_specs {
        let a_unsc = AlkaliAtom::new_unscaled(load_atom(sp)?)?;
        let a_cal = AlkaliAtom::new(load_atom(sp)?)?;
        let (au, _) = a_unsc.ground_dynamic_pol_au(0.0, 0.0);
        let (ac, _) = a_cal.ground_dynamic_pol_au(0.0, 0.0);
        let (dvc_b, dvc_r) = a_cal.delta_alpha_vc_au(0.0);
        let ac_vc = ac + dvc_r;
        let eu = 100.0 * (au - rval) / rval;
        let ec = 100.0 * (ac - rval) / rval;
        let ec_vc = 100.0 * (ac_vc - rval) / rval;
        println!(
            "  {sp:6}: unscaled={au:7.2} ({eu:+6.2}%) | cal={ac:7.2} ({ec:+5.2}%) | dVc(bare={dvc_b:+.3}, rpa={dvc_r:+.3}) -> {ac_vc:7.2} ({ec_vc:+5.2}%) [ref {rval}]"
        );
        pol_rows.push(UnscaledPolRow {
            species: sp.to_string(),
            z: a_cal.data.atomic_number(),
            ref_val: rval,
            ref_unc: runc,
            ref_kind: rkind.to_string(),
            alpha0_unscaled_rpa: au,
            err_unscaled_pct: eu,
            alpha0_cal_rpa: ac,
            err_cal_pct: ec,
            delta_alpha_vc_bare: dvc_b,
            delta_alpha_vc_rpa: dvc_r,
            alpha0_cal_plus_vc: ac_vc,
            err_cal_plus_vc_pct: ec_vc,
        });
    }

    #[derive(Serialize)]
    struct UnscaledTransRow {
        label: String,
        kind: String,
        ref_val: f64,
        val_unscaled: f64,
        err_unscaled_pct: f64,
        val_cal: f64,
        err_cal_pct: f64,
    }
    let rb_u = AlkaliAtom::new_unscaled(load_atom("87Rb")?)?;
    let rb_c = AlkaliAtom::new(load_atom("87Rb")?)?;
    let cs_u = AlkaliAtom::new_unscaled(load_atom("133Cs")?)?;
    let cs_c = AlkaliAtom::new(load_atom("133Cs")?)?;
    let fr_u = AlkaliAtom::new_unscaled(load_atom("223Fr")?)?;
    let fr_c = AlkaliAtom::new(load_atom("223Fr")?)?;
    let trans_specs: Vec<(&str, &str, f64, f64, f64)> = vec![
        (
            "87Rb 5S-5P3/2",
            "E1",
            5.978,
            rb_u.reduced_e1(5, 0, 0.5, 5, 1, 1.5).abs(),
            rb_c.reduced_e1(5, 0, 0.5, 5, 1, 1.5).abs(),
        ),
        (
            "133Cs 6S-6P3/2",
            "E1",
            6.335,
            cs_u.reduced_e1(6, 0, 0.5, 6, 1, 1.5).abs(),
            cs_c.reduced_e1(6, 0, 0.5, 6, 1, 1.5).abs(),
        ),
        (
            "223Fr 7S-7P3/2",
            "E1",
            5.898,
            fr_u.reduced_e1(7, 0, 0.5, 7, 1, 1.5).abs(),
            fr_c.reduced_e1(7, 0, 0.5, 7, 1, 1.5).abs(),
        ),
        (
            "87Rb 5S-6P3/2 (Cooper)",
            "E1",
            0.5230,
            rb_u.reduced_e1(5, 0, 0.5, 6, 1, 1.5).abs(),
            rb_c.reduced_e1(5, 0, 0.5, 6, 1, 1.5).abs(),
        ),
        (
            "133Cs 6S-7P3/2 (Cooper)",
            "E1",
            0.5742,
            cs_u.reduced_e1(6, 0, 0.5, 7, 1, 1.5).abs(),
            cs_c.reduced_e1(6, 0, 0.5, 7, 1, 1.5).abs(),
        ),
        (
            "87Rb 5S-4D5/2 (E2)",
            "E2",
            40.37,
            rb_u.reduced_e2(5, 0, 0.5, 4, 2, 2.5).abs(),
            rb_c.reduced_e2(5, 0, 0.5, 4, 2, 2.5).abs(),
        ),
    ];
    let mut trans_rows = Vec::new();
    for (lbl, kind, rval, vu, vc) in trans_specs {
        let eu = 100.0 * (vu - rval) / rval;
        let ec = 100.0 * (vc - rval) / rval;
        println!(
            "  {lbl:24}: unscaled={vu:7.4} ({eu:+6.2}%) | cal={vc:7.4} ({ec:+5.2}%) [ref {rval}]"
        );
        trans_rows.push(UnscaledTransRow {
            label: lbl.to_string(),
            kind: kind.to_string(),
            ref_val: rval,
            val_unscaled: vu,
            err_unscaled_pct: eu,
            val_cal: vc,
            err_cal_pct: ec,
        });
    }

    // =========================================================================
    // 2. Gap 2: Fresh unseen heavy divalent clocks (64Zn, 114Cd, 200Hg, 226Ra)
    // =========================================================================
    println!("\n=== [2] Fresh Unseen Heavy Divalent Clocks (Zn, Cd, Hg, Ra) ===");
    #[derive(Serialize)]
    struct UnseenDivalentRow {
        species: String,
        z: u32,
        ref_alpha0: f64,
        ref_alpha0_cite: String,
        ref_magic_nm: Option<f64>,
        ref_magic_cite: Option<String>,
        bare_ci_alpha0: f64,
        g1_alpha0: f64,
        g05_alpha0: f64,
        g05_alpha0_3p0: Option<f64>,
        g05_delta_alpha: Option<f64>,
        g1_magic_nm: Option<f64>,
        g05_magic_nm: Option<f64>,
        g1_clock_window_nm: Option<f64>,
        g05_clock_window_nm: Option<f64>,
        g05_e_3p0_cm: Option<f64>,
        g05_e_1p1_cm: f64,
        gamma_lf: f64,
    }
    // Helper: find crossing in explicit physical wavelength window [lam_lo, lam_hi] (nm)
    let find_crossing_in_window =
        |res: &fugu::ci_rpa::CiRpaResult, lam_lo: f64, lam_hi: f64| -> Option<f64> {
            let steps = 400;
            let mut prev_l = lam_lo;
            let mut prev_d = res.dynamic_pol_au(true, lam_lo) - res.dynamic_pol_au(false, lam_lo);
            for s in 1..=steps {
                let l = lam_lo + (lam_hi - lam_lo) * (s as f64) / (steps as f64);
                let a1 = res.dynamic_pol_au(false, l);
                let a3 = res.dynamic_pol_au(true, l);
                let d = a3 - a1;
                if prev_d.is_finite()
                    && d.is_finite()
                    && prev_d * d <= 0.0
                    && (prev_d - d).abs() < 500.0
                    && a1 > 5.0
                    && a3 > 5.0
                {
                    // Bisect
                    let mut a = prev_l;
                    let mut b = l;
                    let mut fa = prev_d;
                    for _ in 0..40 {
                        let m = 0.5 * (a + b);
                        let fm = res.dynamic_pol_au(true, m) - res.dynamic_pol_au(false, m);
                        if fa * fm <= 0.0 {
                            b = m;
                        } else {
                            a = m;
                            fa = fm;
                        }
                    }
                    return Some(0.5 * (a + b));
                }
                prev_l = l;
                prev_d = d;
            }
            None
        };

    type HeavyDivalentSpec<'a> =
        (&'a str, u32, f64, &'a str, Option<f64>, Option<&'a str>, Option<(f64, f64)>);
    let unseen_specs: [HeavyDivalentSpec<'_>; 4] = [
        ("64Zn", 30, 38.67, "Mitroy 2010 / Schwerdtfeger 2018", None, None, Some((380.0, 460.0))),
        (
            "114Cd",
            48,
            46.0,
            "Yamaguchi 2019 / Schwerdtfeger 2018",
            Some(419.88),
            Some("Yamaguchi 2019"),
            Some((390.0, 460.0)),
        ),
        (
            "200Hg",
            80,
            33.91,
            "Hachisu 2008 / Schwerdtfeger 2018",
            Some(362.57),
            Some("Yamanaka 2015"),
            Some((330.0, 410.0)),
        ),
        ("226Ra", 88, 246.0, "Dzuba 2006 / Schwerdtfeger 2018", None, None, Some((600.0, 1000.0))),
    ];
    let mut unseen_rows = Vec::new();
    for (sp, z, r_a0, r_a0_cite, r_m, r_m_cite, win) in unseen_specs {
        let bare = solve_divalent_ci_rpa_ablation(z as f64, false, None, 1.0, false);
        let g1 = solve_divalent_ci_rpa_ablation(z as f64, true, None, 1.0, true);
        let g05 = solve_divalent_ci_rpa_ablation(z as f64, true, None, 0.5, true);
        let w_g1 = win.and_then(|(lo, hi)| find_crossing_in_window(&g1, lo, hi));
        let w_g05 = win.and_then(|(lo, hi)| find_crossing_in_window(&g05, lo, hi));
        let d_alpha = g05.alpha0_3p0_au.map(|a3| a3 - g05.alpha0_1s0_au);
        println!(
            "  {sp:6} (Z={z:2}, gamma_lf={:.3}): alpha0 bare={:.2} ({:+.1}%) g1={:.2} ({:+.1}%) g05={:.2} ({:+.1}%) [ref {:.2}] | magic g1={:?} (win={:?}) g05={:?} (win={:?}) [ref {:?}] | dA={:?}",
            g05.gamma_lf,
            bare.alpha0_1s0_au, 100.0*(bare.alpha0_1s0_au - r_a0)/r_a0,
            g1.alpha0_1s0_au, 100.0*(g1.alpha0_1s0_au - r_a0)/r_a0,
            g05.alpha0_1s0_au, 100.0*(g05.alpha0_1s0_au - r_a0)/r_a0,
            r_a0,
            g1.magic_wavelength_zero_shot_nm, w_g1,
            g05.magic_wavelength_zero_shot_nm, w_g05,
            r_m, d_alpha
        );
        unseen_rows.push(UnseenDivalentRow {
            species: sp.to_string(),
            z,
            ref_alpha0: r_a0,
            ref_alpha0_cite: r_a0_cite.to_string(),
            ref_magic_nm: r_m,
            ref_magic_cite: r_m_cite.map(|s| s.to_string()),
            bare_ci_alpha0: bare.alpha0_1s0_au,
            g1_alpha0: g1.alpha0_1s0_au,
            g05_alpha0: g05.alpha0_1s0_au,
            g05_alpha0_3p0: g05.alpha0_3p0_au,
            g05_delta_alpha: d_alpha,
            g1_magic_nm: g1.magic_wavelength_zero_shot_nm,
            g05_magic_nm: g05.magic_wavelength_zero_shot_nm,
            g1_clock_window_nm: w_g1,
            g05_clock_window_nm: w_g05,
            g05_e_3p0_cm: g05.e_3p0_cm,
            g05_e_1p1_cm: g05.e_1p1_cm,
            gamma_lf: g05.gamma_lf,
        });
    }

    // =========================================================================
    // 3. Gap 3a: Finite nuclear size (2-parameter Fermi vs point nucleus)
    // =========================================================================
    println!("\n=== [3] Finite Nuclear Size (Fermi vs Point Nucleus, Nuclear-Resolving Grid) ===");
    #[derive(Serialize)]
    struct FiniteNucRow {
        species: String,
        z: u32,
        r_rms_fm: f64,
        c_fermi_fm: f64,
        d_e1s_ha: f64,
        d_e1s_rel_pct: f64,
        d_ens_cm: f64,
        d_enp1_cm: f64,
        d_enp3_cm: f64,
        d_d1_cm: f64,
        d_fs_cm: f64,
    }
    // Build a nuclear-resolving grid: prepend 12 geometric elements from 5e-6 a0 (~0.26 fm) to 0.00565 a0
    let base_edges = FeDvr::graded_edges(55.0, 12, 10, 0.003, 6.0, 1.35);
    let mut nuc_edges = vec![0.0];
    let r_nuc_start = 5.0e-6_f64; // 0.26 fm
    let r_join = base_edges[1];
    let n_sub = 12usize;
    for k in 0..n_sub {
        nuc_edges.push(r_nuc_start * (r_join / r_nuc_start).powf((k as f64) / (n_sub as f64)));
    }
    nuc_edges.extend_from_slice(&base_edges[1..]);
    let nuc_grid = FeDvr::new(nuc_edges.clone(), 7, true);
    let nuc_gk = nuc_grid.build_poisson_kernels(4);

    // Angeli & Marinova (2013) ADNDT 99, 69 RMS charge radii (fm)
    let fns_specs: [(&str, u32, f64); 3] =
        [("87Rb", 37, 4.1989), ("133Cs", 55, 4.8041), ("223Fr", 87, 5.5915)];
    let mut fns_rows = Vec::new();
    for (sp, z, r_rms) in fns_specs {
        let v_pt: Vec<f64> = nuc_grid.r.iter().map(|&r| -(z as f64) / r).collect();
        let (v_fm, v0_fm, c_fm) = build_fermi_nuclear_potential(z, r_rms, 2.3, &nuc_grid.r);
        let (_, orbs_pt, ens_pt, ep1_pt, ep3_pt) =
            solve_zora_df_with_potential(z, &nuc_grid, &nuc_gk, &v_pt, None);
        let (_, orbs_fm, ens_fm, ep1_fm, ep3_fm) =
            solve_zora_df_with_potential(z, &nuc_grid, &nuc_gk, &v_fm, Some(v0_fm));
        let e1s_pt = orbs_pt.iter().find(|o| o.n == 1 && o.l == 0).unwrap().energy_au;
        let e1s_fm = orbs_fm.iter().find(|o| o.n == 1 && o.l == 0).unwrap().energy_au;
        let de1s = e1s_fm - e1s_pt;
        let de_ns = (ens_fm - ens_pt) * HA_TO_CM;
        let de_p1 = (ep1_fm - ep1_pt) * HA_TO_CM;
        let de_p3 = (ep3_fm - ep3_pt) * HA_TO_CM;
        let d_d1 = de_p1 - de_ns;
        let d_fs = de_p3 - de_p1;
        println!(
            "  {sp:6} (Z={z:2}, rms={r_rms:.4} fm, c={c_fm:.3} fm): dE_1s={de1s:+.5} Ha ({:+.4}%) | dE_ns={de_ns:+.4} cm^-1 | dE_np1={de_p1:+.5} | dE_np3={de_p3:+.5} | dD1={d_d1:+.4} | dFS={d_fs:+.5}",
            100.0 * de1s / e1s_pt.abs()
        );
        fns_rows.push(FiniteNucRow {
            species: sp.to_string(),
            z,
            r_rms_fm: r_rms,
            c_fermi_fm: c_fm,
            d_e1s_ha: de1s,
            d_e1s_rel_pct: 100.0 * de1s / e1s_pt.abs(),
            d_ens_cm: de_ns,
            d_enp1_cm: de_p1,
            d_enp3_cm: de_p3,
            d_d1_cm: d_d1,
            d_fs_cm: d_fs,
        });
    }

    // Spectral convergence test on 87Rb 1s: Point nucleus (r^gamma cusp -> algebraic) vs Fermi nucleus (smooth -> exponential!)
    #[derive(Serialize)]
    struct FermiConvRow {
        order_p: usize,
        point_e1s_rel_err: f64,
        fermi_e1s_rel_err: f64,
    }
    let g_ref = FeDvr::new(nuc_edges.clone(), 10, true);
    let gk_ref = g_ref.build_poisson_kernels(4);
    let v_pt_ref: Vec<f64> = g_ref.r.iter().map(|&r| -37.0 / r).collect();
    let (v_fm_ref, v0_fm_ref, _) = build_fermi_nuclear_potential(37, 4.1989, 2.3, &g_ref.r);
    let (_, o_pt_ref, _, _, _) = solve_zora_df_with_potential(37, &g_ref, &gk_ref, &v_pt_ref, None);
    let (_, o_fm_ref, _, _, _) =
        solve_zora_df_with_potential(37, &g_ref, &gk_ref, &v_fm_ref, Some(v0_fm_ref));
    let e1s_pt_ref = o_pt_ref.iter().find(|o| o.n == 1 && o.l == 0).unwrap().energy_au;
    let e1s_fm_ref = o_fm_ref.iter().find(|o| o.n == 1 && o.l == 0).unwrap().energy_au;
    let mut fconv_rows = Vec::new();
    println!("  87Rb 1s convergence on nuclear-resolving grid (point vs Fermi, ref p=10):");
    for p in 3usize..=8 {
        let g = FeDvr::new(nuc_edges.clone(), p, true);
        let gk = g.build_poisson_kernels(4);
        let vp: Vec<f64> = g.r.iter().map(|&r| -37.0 / r).collect();
        let (vf, v0f, _) = build_fermi_nuclear_potential(37, 4.1989, 2.3, &g.r);
        let (_, op, _, _, _) = solve_zora_df_with_potential(37, &g, &gk, &vp, None);
        let (_, of, _, _, _) = solve_zora_df_with_potential(37, &g, &gk, &vf, Some(v0f));
        let ep = op.iter().find(|o| o.n == 1 && o.l == 0).unwrap().energy_au;
        let ef = of.iter().find(|o| o.n == 1 && o.l == 0).unwrap().energy_au;
        let err_p = (ep - e1s_pt_ref).abs() / e1s_pt_ref.abs();
        let err_f = (ef - e1s_fm_ref).abs() / e1s_fm_ref.abs();
        println!("    p={p}: point err={err_p:.2e} | fermi err={err_f:.2e}");
        fconv_rows.push(FermiConvRow {
            order_p: p,
            point_e1s_rel_err: err_p,
            fermi_e1s_rel_err: err_f,
        });
    }

    // =========================================================================
    // 4. Gap 4: Direct BBR bound-free photoionization (Gamma_PI) at 300 K
    // =========================================================================
    println!("\n=== [4] Direct BBR Bound-Free Photoionization (300 K) ===");
    #[derive(Serialize)]
    struct BbrPiRow {
        species: String,
        n: usize,
        nu: f64,
        rate_rad_s_inv: f64,
        rate_bbr_bb_s_inv: f64,
        rate_bbr_pi_s_inv: f64,
        beterov_eq27_s_inv: f64,
        tau_bb_us: f64,
        tau_with_pi_us: f64,
        pi_shift_pct: f64,
        branden_expt_us: Option<f64>,
        branden_unc_us: Option<f64>,
    }
    let branden_map: std::collections::BTreeMap<usize, (f64, f64)> = [
        (30, (18.9, 0.8)),
        (35, (24.4, 1.0)),
        (40, (34.2, 0.9)),
        (42, (40.9, 1.2)),
        (43, (40.1, 1.6)),
        (45, (50.8, 2.4)),
    ]
    .into_iter()
    .collect();

    let mut pi_rows = Vec::new();
    for (sp, atom, ns_list, d_s, d_p) in [
        ("87Rb", &rb_c, vec![20usize, 30, 35, 40, 42, 43, 45, 50, 60, 70, 80], 3.13118, 2.65488),
        ("133Cs", &cs_c, vec![20usize, 30, 40, 50, 60, 70, 80], 4.04935, 3.59159),
    ] {
        for n in ns_list {
            let lt = compute_lifetime(atom, n, 0, 0.5, 300.0);
            let nu = atom.level(n, 0, 0.5).nu;
            // Beterov et al. NJP 11, 013052 (2009) Eq. (27) analytical estimate for nS at T = 300 K
            let delta_plus = std::f64::consts::PI * (d_s - d_p);
            let t_k = 300.0;
            let bet27 = (11500.0 * t_k / nu.powf(7.0 / 3.0))
                * (delta_plus + std::f64::consts::FRAC_PI_6).cos().powi(2)
                * (-(1.0 - (-157890.0 / (t_k * nu * nu)).exp()).ln());
            let shift_pct = 100.0 * (lt.tau_total_with_pi_us - lt.tau_total_us) / lt.tau_total_us;
            let expt = if sp == "87Rb" { branden_map.get(&n).copied() } else { None };
            println!(
                "  {sp:5} {n:2}S (nu={nu:5.2}): rad={:7.1} bb={:7.1} PI={:6.1} (Bet27={:6.1}) s^-1 | tau_bb={:6.2} -> tau_pi={:6.2} us ({shift_pct:+.2}%) | expt={expt:?}",
                lt.rate_radiative_s_inv, lt.rate_bbr_s_inv, lt.rate_bbr_pi_s_inv, bet27,
                lt.tau_total_us, lt.tau_total_with_pi_us
            );
            pi_rows.push(BbrPiRow {
                species: sp.to_string(),
                n,
                nu,
                rate_rad_s_inv: lt.rate_radiative_s_inv,
                rate_bbr_bb_s_inv: lt.rate_bbr_s_inv,
                rate_bbr_pi_s_inv: lt.rate_bbr_pi_s_inv,
                beterov_eq27_s_inv: bet27,
                tau_bb_us: lt.tau_total_us,
                tau_with_pi_us: lt.tau_total_with_pi_us,
                pi_shift_pct: shift_pct,
                branden_expt_us: expt.map(|x| x.0),
                branden_unc_us: expt.map(|x| x.1),
            });
        }
    }

    // =========================================================================
    // 5. Gap 6: Verified p = 3..10 stiff FE-DVR TRK & gauge sweep
    // =========================================================================
    println!("\n=== [5] Verified p = 3..10 Stiff FE-DVR TRK & Gauge Sweep ===");
    #[derive(Serialize)]
    struct TrkRow {
        order_p: usize,
        n_nodes: usize,
        rb_df_gauge_err: f64,
        rb_df_trk_err: f64,
    }
    let mut trk_rows = Vec::new();
    for p in 3usize..=10 {
        let g = FeDvr::new(base_edges.clone(), p, true);
        let gk = g.build_poisson_kernels(4);
        let (vd, orbs) = solve_frozen_core_rel_hf_znet(37, 1, &g, &gk);
        let ng = g.n();
        let v_loc: Vec<f64> = g.r.iter().enumerate().map(|(i, &r)| -37.0 / r + vd[i]).collect();
        let m_r = FeDvr::zora_mass_factor(&v_loc);
        let mut h_s = g.build_zora_t(-1, &m_r);
        let mut h_p = g.build_zora_t(-2, &m_r);
        for i in 0..ng {
            h_s[(i, i)] += v_loc[i];
            h_p[(i, i)] += v_loc[i];
        }
        h_s += build_fock_exchange(0, 0.5, &orbs, &gk);
        h_p += build_fock_exchange(1, 1.5, &orbs, &gk);
        let (g_err, t_err) = g.check_commutator_gauge(&h_s, &h_p);
        println!("  p={p:2} (N={ng:3}): gauge={g_err:.2e}  TRK={t_err:.2e}");
        trk_rows.push(TrkRow {
            order_p: p,
            n_nodes: ng,
            rb_df_gauge_err: g_err,
            rb_df_trk_err: t_err,
        });
    }

    #[derive(Serialize)]
    struct GapAuditBundle {
        unscaled_vs_cal_pol: Vec<UnscaledPolRow>,
        unscaled_vs_cal_trans: Vec<UnscaledTransRow>,
        unseen_heavy_divalent: Vec<UnseenDivalentRow>,
        finite_nuclear_size: Vec<FiniteNucRow>,
        fermi_vs_point_conv: Vec<FermiConvRow>,
        bbr_photoionization: Vec<BbrPiRow>,
        verified_trk_sweep: Vec<TrkRow>,
    }

    let bundle = GapAuditBundle {
        unscaled_vs_cal_pol: pol_rows,
        unscaled_vs_cal_trans: trans_rows,
        unseen_heavy_divalent: unseen_rows,
        finite_nuclear_size: fns_rows,
        fermi_vs_point_conv: fconv_rows,
        bbr_photoionization: pi_rows,
        verified_trk_sweep: trk_rows,
    };
    fs::write(out_dir.join("gap_audit.json"), serde_json::to_string_pretty(&bundle)?)?;
    println!("\nWrote paper/data/gap_audit.json");
    Ok(())
}
