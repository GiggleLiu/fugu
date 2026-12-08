//! Live open-core comparisons on the same grid as `dcb_clock_open_core`'s catalog benchmark.

use super::*;
use crate::dcb::{dirac_fock::DcbConfig, sigma_inf::SigmaInfConfig};

#[test]
fn cbs_ip_clock_requires_the_requested_shell_in_the_sigma_space() {
    let mut dcfg = DcbConfig::coulomb_only(12, Some(24), 2);
    dcfg.n_spans = 12;
    dcfg.order_k = 5;
    dcfg.n_gauss = 6;
    dcfg.l_max = 1;
    let df = DiracFockAtom::solve(dcfg);
    let eng = SigmaInfEngine::build(
        &df,
        SigmaInfConfig { l_max: 1, n_virt_per_kappa: 3, ..SigmaInfConfig::default() },
    );
    let cfg = DivalentClock4cConfig {
        ci_cfg: DivalentCiConfig { l_ci: 1, n_orb_per_kappa: 2, ..DivalentCiConfig::default() },
        open_core_shells: vec![(2, 1), (4, 3)],
        use_ip_ccsd_core_holes: true,
        ..DivalentClock4cConfig::default()
    };
    let error = try_solve_divalent_clock_4c(&df, &eng, &cfg).unwrap_err();
    assert!(error.contains("n=4 l=3"), "{error}");
}

#[test]
fn cbs_ip_clock_uses_the_available_virtual_space() {
    let mut grid = DcbConfig::coulomb_only(12, Some(24), 2);
    grid.n_spans = 20;
    grid.order_k = 6;
    grid.n_gauss = 7;
    grid.l_max = 1;
    let df = DiracFockAtom::solve(grid);
    let eng = SigmaInfEngine::build(
        &df,
        SigmaInfConfig {
            l_max: 1,
            n_virt_per_kappa: 4,
            n_omega: 6,
            n_brueckner_orbs: 4,
            ..SigmaInfConfig::default()
        },
    );
    let mut cfg = DivalentClock4cConfig {
        ci_cfg: DivalentCiConfig { l_ci: 1, n_orb_per_kappa: 3, ..DivalentCiConfig::default() },
        open_core_shells: vec![(2, 1)],
        compute_magic: false,
        ..DivalentClock4cConfig::default()
    };
    let baseline = try_solve_divalent_clock_4c(&df, &eng, &cfg).unwrap();
    cfg.use_ip_ccsd_core_holes = true;
    let ip = try_solve_divalent_clock_4c(&df, &eng, &cfg).unwrap();
    assert!(ip.n_csf_3p1h_1o > 0 && ip.n_csf_4p1h_1e > 0);
    assert!(ip.e_1p1_cm.is_finite() && ip.alpha0_3p0_au.is_finite());
    assert!((ip.e_1p1_cm - baseline.e_1p1_cm).abs() > 1e-6);
    assert!((ip.alpha0_3p0_au - baseline.alpha0_3p0_au).abs() > 1e-8);
}

fn catalog_atom(z: u32, a: u32) -> (DiracFockAtom, SigmaInfEngine) {
    let mut dcfg = DcbConfig::standard(z, Some(a), 2);
    dcfg.r_max = 26.0;
    dcfg.n_spans = 36;
    dcfg.order_k = 8;
    dcfg.n_gauss = 9;
    dcfg.l_max = 6;
    let df = DiracFockAtom::solve(dcfg);
    let eng = SigmaInfEngine::build(
        &df,
        SigmaInfConfig {
            l_max: 6,
            n_virt_per_kappa: 30,
            n_omega: 14,
            core_min_energy_au: Some(-80.0),
            kernel_rank_tol: 1.0e-10,
            n_brueckner_orbs: 16,
            extrapolate_l_max: true,
            ..SigmaInfConfig::default()
        },
    );
    (df, eng)
}

fn compare_clock(z: u32, a: u32, shell: (usize, usize), ip: bool) {
    let (df, eng) = catalog_atom(z, a);
    let mut cfg = DivalentClock4cConfig {
        open_core_shells: vec![shell],
        use_ip_ccsd_core_holes: ip,
        ..DivalentClock4cConfig::default()
    };
    if ip {
        eprintln!("IP space Z={z} {:?}", CbsIpHoleConfig::default());
    }
    let ip_holes = clock_ip_core_holes(&df, &eng, &cfg).unwrap();
    if let Some(states) = &ip_holes {
        for (&c, h) in states {
            let o = &eng.cs.orbs[c];
            eprintln!("HOLE Z={z} n={} kappa={} df={:.10} full_sigma={:.10} small_sigma={:.10} omega_ip={:.10} cbs_ip={:.10} cc_residual={:.3e} ip_residual={:.3e}",
                o.n, o.kappa, h.e_df_au, h.e_sigma_full_au, h.e_sigma_ip_au,
                h.omega_ip_au, h.e_hole_cbs_au, h.cc_residual, h.ip_residual_au);
        }
    }
    let ci = DivalentCiSpace::build(&df, &eng, None, cfg.ci_cfg.clone());
    let ws =
        OpenCoreWorkspace::build(&df, &eng, &ci, &cfg.open_core_shells, ip_holes.as_ref()).unwrap();
    for correlated in [false, true] {
        cfg.correlate_open_core_spectator = correlated;
        let r = solve_clock_with_workspace(&df, &eng, &cfg, &ci, Some(&ws));
        assert!(r.n_csf_3p1h_1o > 0 && r.n_csf_4p1h_1e > 0);
        eprintln!("CLOCK ip={ip} correlated={correlated} {}", serde_json::to_string(&r).unwrap());
    }
    if z == 70 {
        yb_budget(&eng, &ci, &ws, ip);
    }
}

#[test]
#[ignore = "full catalog-grid paired comparison"]
fn yb174_spectator_clock_and_budget() {
    compare_clock(70, 174, (4, 3), false);
}

#[test]
#[ignore = "full catalog-grid paired comparison"]
fn cd114_spectator_clock() {
    compare_clock(48, 114, (4, 2), false);
}

#[test]
#[ignore = "full catalog-grid paired comparison"]
fn hg200_spectator_clock() {
    compare_clock(80, 200, (5, 2), false);
}

#[test]
#[ignore = "full catalog-grid CBS-IP-CCSD clock and Yb II excitation energies"]
fn yb174_ip_clock() {
    compare_clock(70, 174, (4, 3), true);
}

#[test]
#[ignore = "full catalog-grid CBS-IP-CCSD clock"]
fn cd114_ip_clock() {
    compare_clock(48, 114, (4, 2), true);
}

#[test]
#[ignore = "full catalog-grid CBS-IP-CCSD clock"]
fn hg200_ip_clock() {
    compare_clock(80, 200, (5, 2), true);
}

fn yb_budget(eng: &SigmaInfEngine, ci: &DivalentCiSpace, ws: &OpenCoreWorkspace, ip: bool) {
    let s0 = ci.solve_sector(0, 0);
    let s = ci.target_orbital(-1).unwrap().id;
    let pair_ss = 2.0 * ci.orbs[s].energy_au + ci.v_anti_j(s, s, s, s, 0);
    let e0 = s0.energies_au[0];
    let spectators = open_core_spectator_ids(ci, &s0, true);
    for &v in &spectators {
        let rank = s0.csfs.binary_search(&(v, v)).unwrap();
        let o = &ci.orbs[v];
        eprintln!("PAIR n={} kappa={} Cvv={:.9}", o.n, o.kappa, s0.eigvecs[(rank, 0)]);
    }
    eprintln!(
        "GROUND e_s={:.10} v_ss={:.10} pair_ss={pair_ss:.10} e0={e0:.10} correction_cm={:.6}",
        ci.orbs[s].energy_au,
        ci.v_anti_j(s, s, s, s, 0),
        (e0 - pair_ss) * HA_TO_CM
    );
    // A missing core electron removes its interaction with each retained valence electron.
    // In the v²-only space the one-body hole potential is diagonal in v.
    for &c in &ws.open_core_cs_ids {
        let hole = -ws.core_hole_energies[&c];
        let mf = ws.ocf.v_pair_mean_field_core(eng, ci, s, c, c);
        let proxy = hole + pair_ss - ci.orbs[s].energy_au;
        let energy_corr_proxy = hole + e0 - ci.orbs[s].energy_au;
        let matrix = Mat::from_fn(spectators.len(), spectators.len(), |i, k| {
            let (v, w) = (spectators[i], spectators[k]);
            let pair = ci.v_anti_j(v, v, w, w, 0);
            if i == k {
                pair + 2.0 * ci.orbs[v].energy_au - ws.ocf.v_pair_mean_field_core(eng, ci, v, c, c)
            } else {
                pair
            }
        });
        let (eig, _) = crate::linalg::symmetric_eigen(&matrix);
        let frozen_cm = (proxy - mf) * HA_TO_CM;
        let paired_cm = (eig[0] + hole - ci.orbs[s].energy_au) * HA_TO_CM;
        // NIST ASD, Yb II 4f^13 6s^2 (2F°), relative to the 4f^14 6s ground state.
        let reference_cm = match eng.cs.orbs[c].kappa {
            -4 => 21_418.75,
            3 => 31_568.08,
            kappa => panic!("unexpected 4f hole kappa {kappa}"),
        };
        eprintln!("ION ip={ip} j={:.1} eps_df={:.10} eps_hole={:.10} mf_ss={mf:.10} no_mf_ss_cm={:.6} no_mf_e0_cm={:.6} with_mf_ss_cm={frozen_cm:.6} with_mf_pair_ci_cm={paired_cm:.6} reference_cm={reference_cm:.2} err_ss_cm={:.6} err_pair_ci_cm={:.6}",
            eng.cs.orbs[c].j, eng.cs.orbs[c].energy_au, -hole, proxy * HA_TO_CM, energy_corr_proxy * HA_TO_CM,
            frozen_cm - reference_cm, paired_cm - reference_cm);
    }
    if ip {
        return;
    }

    let p = ci.target_orbital(-3).unwrap().id; // NIST 5d5/2
    let c = *ws.open_core_cs_ids.iter().find(|&&c| eng.cs.orbs[c].kappa == -4).unwrap();
    let c_loc = ws.ocf.core_loc_by_cs[&c];
    let jp = ci.orbs[p].j;
    let jc = eng.cs.orbs[c].j;
    let x1 =
        OpenCoreCoulombFactors::dot_opt(ws.ocf.b_vc(1, p, c_loc), ws.ocf.b_vc(1, p, c_loc)) / 3.0;
    let mut ph = x1;
    eprintln!("PH G1={x1:.10} cm={:.6}", x1 * HA_TO_CM);
    for k in (0..=2 * ci.orbs[p].l).step_by(2) {
        let fk = -phase_f(k as f64 + jp + jc + 1.0)
            * wigner6j(jp, jc, 1.0, jc, jp, k as f64)
            * OpenCoreCoulombFactors::dot_opt(ws.ocf.b_vv(k, p, p), ws.ocf.b_cc(k, c_loc, c_loc));
        ph += fk;
        eprintln!("PH F{k}={fk:.10} cm={:.6}", fk * HA_TO_CM);
    }
    assert!((ph - ws.ocf.v_ph_j(eng, ci, p, c, p, c, 1)).abs() < 1.0e-12);
    let mf_p = ws.ocf.v_pair_mean_field_val(ci, s, p, p);
    let mf_c = ws.ocf.v_pair_mean_field_core(eng, ci, s, c, c);
    let diag = pair_ss - e0 + ci.orbs[p].energy_au - ws.core_hole_energies[&c] + ph + mf_p - mf_c;
    eprintln!("NEUTRAL e_d={:.10} ph={ph:.10} mf_p={mf_p:.10} mf_c={mf_c:.10} diagonal_ha={diag:.10} diagonal_cm={:.6}",ci.orbs[p].energy_au,diag*HA_TO_CM);

    for correlated in [false, true] {
        let ids = open_core_spectator_ids(ci, &s0, correlated);
        let (two, three, mut a, b) = assemble_sector_1o_open_core_ab(eng, ci, ws, &ids, Some(e0));
        for i in 0..a.nrows() {
            a[(i, i)] -= e0;
        }
        let start = two.len();
        let idx = three
            .iter()
            .position(|q| q.p_ci_idx == p && q.core_cs_idx == c && q.spec_pair_orb_id == s)
            .unwrap()
            + start;
        assert!((a[(idx, idx)] - diag).abs() < 1e-12);
        // Keep the measured particle/hole channel fixed and vary only the J=0 pair.
        let channel: Vec<_> = three
            .iter()
            .enumerate()
            .filter(|(_, q)| q.p_ci_idx == p && q.core_cs_idx == c)
            .map(|(i, _)| start + i)
            .collect();
        let projected =
            Mat::from_fn(channel.len(), channel.len(), |i, j| a[(channel[i], channel[j])]);
        let (energies, _) = crate::linalg::symmetric_eigen(&projected);
        eprintln!(
            "CHANNEL correlated={correlated} pairs={} eigen_cm={:.6} relaxation_cm={:.6}",
            channel.len(),
            energies[0] * HA_TO_CM,
            (energies[0] - diag) * HA_TO_CM
        );
        let sol = solve_mr_rpa_system(&a, &b);
        let weight = |i: usize, k: usize| sol.x_plus_y[(i, k)] * sol.x_minus_y[(i, k)];
        let root = (0..sol.omega_au.len())
            .find(|&k| {
                sol.omega_au[k] > 0.01
                    && (start..a.nrows()).map(|i| weight(i, k)).sum::<f64>() > 0.40
            })
            .unwrap();
        let target_root = (0..sol.omega_au.len())
            .max_by(|&i, &j| weight(idx, i).total_cmp(&weight(idx, j)))
            .unwrap();
        eprintln!("TRACK correlated={correlated} target_root_cm={:.6} target_weight={:.8} selected_weight={:.8}",
            sol.omega_au[target_root]*HA_TO_CM, weight(idx,target_root), weight(idx,root));
        let mut order: Vec<_> = (0..three.len()).collect();
        order.sort_by(|&i, &j| weight(start + j, root).total_cmp(&weight(start + i, root)));
        for &i in order.iter().take(4) {
            let q = three[i];
            let particle = &ci.orbs[q.p_ci_idx];
            let v = &ci.orbs[q.spec_pair_orb_id];
            eprintln!("ROOT correlated={correlated} hole_j={} p_n={} p_kappa={} v_n={} v_kappa={} weight={:.8}",q.core_j,particle.n,particle.kappa,v.n,v.kappa,weight(start+i,root));
        }
        // With U=X+Y, V=X-Y and UᵀV=1, omega = [Uᵀ(A+B)U + Vᵀ(A-B)V]/2.
        let mut a_pp = 0.0;
        let mut a_pq = 0.0;
        let mut a_q_diag = 0.0;
        let mut a_q_same = 0.0;
        let mut a_q_hop = 0.0;
        let mut b_all = 0.0;
        for j in 0..a.nrows() {
            for i in 0..=j {
                let u = sol.x_plus_y[(i, root)] * sol.x_plus_y[(j, root)];
                let v = sol.x_minus_y[(i, root)] * sol.x_minus_y[(j, root)];
                let factor = if i == j { 0.5 } else { 1.0 };
                let term = factor * (u + v) * a[(i, j)];
                b_all += factor * (u - v) * b[(i, j)];
                if j < start {
                    a_pp += term;
                } else if i < start {
                    a_pq += term;
                } else if i == j {
                    a_q_diag += term;
                } else if three[i - start].spec_pair_orb_id == three[j - start].spec_pair_orb_id {
                    a_q_same += term;
                } else {
                    a_q_hop += term;
                }
            }
        }
        let omega = sol.omega_au[root];
        let y_norm2 = (0..a.nrows())
            .map(|i| 0.25 * (sol.x_plus_y[(i, root)] - sol.x_minus_y[(i, root)]).powi(2))
            .sum::<f64>();
        let sum = a_pp + a_pq + a_q_diag + a_q_same + a_q_hop + b_all;
        assert!((sum - omega).abs() < 1.0e-9);
        eprintln!("BUDGET correlated={correlated} root_cm={:.6} pp={:.6} pq={:.6} q_diag={:.6} q_same={:.6} q_changed={:.6} backward={:.6} total={:.6} q_weight={:.8} y_norm2={y_norm2:.8}",
            omega*HA_TO_CM,a_pp*HA_TO_CM,a_pq*HA_TO_CM,a_q_diag*HA_TO_CM,a_q_same*HA_TO_CM,a_q_hop*HA_TO_CM,
            b_all*HA_TO_CM,sum*HA_TO_CM,(start..a.nrows()).map(|i| weight(i,root)).sum::<f64>());
    }
}
