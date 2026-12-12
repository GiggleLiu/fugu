use super::*;
use crate::dcb::dirac_fock::DcbConfig;

/// Exact literal Goldstone MBPT(2) direct + exchange oracle using `CoulombSpace::x_k`/`x_tilde_k`.
fn goldstone_mbpt2_oracle(cs: &CoulombSpace, v_idx: usize, energy_au: f64) -> (f64, f64) {
    let ov = &cs.orbs[v_idx];
    let inv_2jv1 = 1.0 / (2.0 * ov.j + 1.0);
    let k_max = (2 * cs.orbs.iter().map(|o| o.l).max().unwrap_or(0)).min(cs.k_max);

    let mut dir = 0.0;
    let mut tot = 0.0;

    // 2p1h
    for &a in &cs.core_indices {
        let ea = cs.orbs[a].energy_au;
        for &m in &cs.virt_indices {
            let em = cs.orbs[m].energy_au;
            for &n in &cs.virt_indices {
                let en = cs.orbs[n].energy_au;
                let denom = energy_au + ea - em - en;
                for k in 0..=k_max {
                    let xk = cs.x_k(k, v_idx, a, n, m);
                    if xk == 0.0 {
                        continue;
                    }
                    let xt = cs.x_tilde_k(k, v_idx, a, n, m);
                    let fac = inv_2jv1 / (((2 * k + 1) as f64) * denom);
                    dir += fac * xk * xk;
                    tot += fac * xk * xt;
                }
            }
        }
    }
    // 2h1p
    for &a in &cs.core_indices {
        let ea = cs.orbs[a].energy_au;
        for &b in &cs.core_indices {
            let eb = cs.orbs[b].energy_au;
            for &m in &cs.virt_indices {
                let em = cs.orbs[m].energy_au;
                let denom = energy_au + em - ea - eb;
                for k in 0..=k_max {
                    let xk = cs.x_k(k, v_idx, m, b, a);
                    if xk == 0.0 {
                        continue;
                    }
                    let xt = cs.x_tilde_k(k, v_idx, m, b, a);
                    let fac = inv_2jv1 / (((2 * k + 1) as f64) * denom);
                    dir += fac * xk * xk;
                    tot += fac * xk * xt;
                }
            }
        }
    }
    (dir, tot - dir)
}

#[test]
fn test_feynman_bare_sigma2_matches_goldstone_oracle_below_and_at_threshold() {
    // Test on Li (Z=3, 1s^2 core) both at E = eps_2s AND at threshold E = 0.0 (crossing 2s, 3s, 2p poles!)
    let mut dcfg = DcbConfig::coulomb_only(3, Some(7), 1);
    dcfg.r_max = 35.0;
    dcfg.n_spans = 24;
    dcfg.order_k = 7;
    dcfg.n_gauss = 9;
    dcfg.l_max = 3;
    let df = DiracFockAtom::solve(dcfg);

    let scfg = SigmaInfConfig {
        l_max: 3,
        n_virt_per_kappa: 14,
        n_omega: 24,
        omega_scale: 1.2,
        include_screening: false,
        include_hole_particle: false,
        include_exchange_screening: false,
        extrapolate_l_max: false,
        ..SigmaInfConfig::default()
    };
    let eng = SigmaInfEngine::build(&df, scfg);
    let v2s = eng.cs.lowest_valence_idx(-1).unwrap();
    let e2s = eng.cs.orbs[v2s].energy_au;

    for &e_test in &[e2s, -0.05, 0.0] {
        let (g_dir, g_ex) = goldstone_mbpt2_oracle(&eng.cs, v2s, e_test);
        let f_dir = eng.sigma_direct_matrix(&[v2s], e_test, false, None)[(0, 0)];
        let f_ex = eng.sigma_exchange_matrix(&[v2s], e_test, false, false, None)[(0, 0)];
        assert!(
            (f_dir - g_dir).abs() < 1.0e-8,
            "E={e_test}: direct mismatch feynman={f_dir:.12} goldstone={g_dir:.12} diff={:.3e}",
            (f_dir - g_dir).abs()
        );
        assert!(
            (f_ex - g_ex).abs() < 1.0e-11,
            "E={e_test}: exchange mismatch feynman={f_ex:.12} goldstone={g_ex:.12} diff={:.3e}",
            (f_ex - g_ex).abs()
        );
    }
}
