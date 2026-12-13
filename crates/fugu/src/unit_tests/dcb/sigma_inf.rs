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

/// Separate exact Goldstone MBPT(2) into `(dir_2p1h, ex_2p1h, dir_2h1p, ex_2h1p)` for any orbital.
fn goldstone_mbpt2_split(cs: &CoulombSpace, v_idx: usize, energy_au: f64) -> (f64, f64, f64, f64) {
    let ov = &cs.orbs[v_idx];
    let inv_2jv1 = 1.0 / (2.0 * ov.j + 1.0);
    let k_max = (2 * cs.orbs.iter().map(|o| o.l).max().unwrap_or(0)).min(cs.k_max);

    let (mut d_2p1h, mut t_2p1h) = (0.0, 0.0);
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
                    d_2p1h += fac * xk * xk;
                    t_2p1h += fac * xk * xt;
                }
            }
        }
    }

    let (mut d_2h1p, mut t_2h1p) = (0.0, 0.0);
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
                    d_2h1p += fac * xk * xk;
                    t_2h1p += fac * xk * xt;
                }
            }
        }
    }
    (d_2p1h, t_2p1h - d_2p1h, d_2h1p, t_2h1p - d_2h1p)
}

#[test]
fn test_hole_projection_matches_dense_contour() {
    let nodes = [0.07, 0.5, 2.];
    let weights = [0.12, 0.28, 1.2];
    let b = [0.7, -0.4, 0.3];
    let matrix = |x: f64, screened: bool| {
        Mat::from_fn(3, 3, |i, j| {
            let a = (1 + i + j) as f64;
            a / (a * a + x * x + if screened { 0.8 } else { 0. })
        })
    };
    for screen in [true, false] {
        let samples: Vec<_> = std::iter::once(0.)
            .chain(nodes)
            .map(|x| {
                let m = matrix(x, false);
                let w = screen.then(|| matrix(x, true));
                hole_projection(&b, &m, w.as_ref())
            })
            .collect();
        for occupied in [true, false] {
            for de in [-0.4, -1e-16, 0., 1e-16, 0.7] {
                let projected = hole_integral(&samples, de, occupied, &nodes, &weights);
                for (index, screened) in [screen, false].into_iter().enumerate() {
                    let m0 = matrix(0., screened);
                    let sign = if de > 0. || (de == 0. && occupied) { 0.5 } else { -0.5 };
                    let mut kernel = Mat::from_fn(3, 3, |i, j| sign * m0[(i, j)]);
                    if de.abs() > 1e-15 {
                        for (x, w) in nodes.into_iter().zip(weights) {
                            let m = matrix(x, screened);
                            for i in 0..3 {
                                for j in 0..3 {
                                    kernel[(i, j)] +=
                                        w * de / (de * de + x * x) * (m[(i, j)] - m0[(i, j)]);
                                }
                            }
                        }
                    }
                    let mut exact = 0.;
                    for i in 0..3 {
                        for j in 0..3 {
                            exact += b[i] * kernel[(i, j)] * b[j];
                        }
                    }
                    assert!((projected[index] - exact).abs() < 1e-14);
                }
            }
        }
    }
}

#[test]
fn test_hole_root_checks_the_returned_energy() {
    let sigma = |e: f64| 0.15 - 0.06 * (e + 1.0);
    let mut trials = Vec::new();
    let root = hole_root(-1.0, |e| {
        trials.push(e);
        sigma(e)
    })
    .unwrap();
    assert_eq!(trials.last(), Some(&root));
    assert!(trials.len() <= 3);
    assert!((-1.0 + sigma(root) - root).abs() < 1e-12);
    assert_eq!(hole_root(-2.0, |_| 0.0).unwrap(), -2.0);
}

#[test]
fn test_hole_root_rejects_nonphysical_and_unresolved_trials() {
    assert!(hole_root(-1.0, |_| f64::NAN).is_err());
    assert!(hole_root(-1.0, |_| 3.0).is_err());
    let mut calls = 0;
    let error = hole_root(-1.0, |e| {
        calls += 1;
        1.0 + e - 0.1
    })
    .unwrap_err();
    assert!(error.contains("residual"));
    assert!(calls <= 8);
}

#[test]
fn test_core_hole_bare_sigma2_matches_goldstone_oracle_and_separates_relaxation_from_correlation() {
    // Closed-shell Ne (1s^2 2s^2 2p^6): tests non-s spin-orbit core holes (2p1/2, 2p3/2)
    // including real-axis Cauchy pole crossing (2p3/2 lies above 2p1/2).
    let mut dcfg = DcbConfig::coulomb_only(10, Some(20), 0);
    dcfg.r_max = 16.0;
    dcfg.n_spans = 18;
    dcfg.order_k = 7;
    dcfg.n_gauss = 9;
    dcfg.l_max = 2;
    let df = DiracFockAtom::solve(dcfg);
    assert!(df.scf_converged);

    let scfg_bare = SigmaInfConfig {
        l_max: 2,
        n_virt_per_kappa: 8,
        n_omega: 24,
        omega_scale: 1.2,
        include_screening: false,
        include_hole_particle: false,
        include_exchange_screening: false,
        extrapolate_l_max: false,
        ..SigmaInfConfig::default()
    };
    let eng_bare = SigmaInfEngine::build(&df, scfg_bare.clone());
    let p_holes: Vec<usize> = eng_bare
        .cs
        .core_indices
        .iter()
        .copied()
        .filter(|&id| eng_bare.cs.orbs[id].n == 2 && eng_bare.cs.orbs[id].l == 1)
        .collect();
    assert_eq!(p_holes.len(), 2);

    let bare_roots = eng_bare.try_solve_core_hole_energies(&p_holes).unwrap();
    let scfg_scr =
        SigmaInfConfig { include_screening: true, include_exchange_screening: true, ..scfg_bare };
    let eng_scr = SigmaInfEngine::build(&df, scfg_scr);
    let scr_roots = eng_scr.try_solve_core_hole_energies(&p_holes).unwrap();

    // Exact IP-EOM-CCSD in the exact same finite CoulombSpace
    let cc_cfg = LccsdConfig {
        l_max: 2,
        n_virt_per_kappa: 8,
        k_max: 4,
        max_iters: 60,
        tol: 1e-10,
        ..Default::default()
    };
    let cc = solve_ccsd_core(&eng_bare.cs, &cc_cfg);
    assert!(cc.is_converged());

    for &cid in &p_holes {
        let o = &eng_bare.cs.orbs[cid];
        let e_df = o.energy_au;
        let e_bare = bare_roots[&cid];
        let e_scr = scr_roots[&cid];
        let (d_2p1h, x_2p1h, d_2h1p, x_2h1p) = goldstone_mbpt2_split(&eng_bare.cs, cid, e_bare);
        let oracle_e = e_df + d_2p1h + x_2p1h + d_2h1p + x_2h1p;
        assert!(
            (e_bare - oracle_e).abs() < 1e-6,
            "Ne 2p(j={}): bare root {e_bare:.10} != Goldstone oracle {oracle_e:.10} (diff {:.3e})",
            o.j,
            (e_bare - oracle_e).abs()
        );
        // Sign checks: 2h1p relaxation raises e_hole (lowers IP); 2p1h correlation lowers e_hole (raises IP).
        assert!(d_2h1p + x_2h1p > 0.0, "2h1p relaxation must be positive");
        assert!(d_2p1h + x_2p1h < 0.0, "2p1h correlation must be negative");
        let ip = crate::dcb::ip_ccsd::solve_ip_eom_ccsd(&eng_bare.cs, &cc, cid).unwrap();
        eprintln!(
            "Ne 2p(j={}): DF={:.6} bare_MBPT2={:.6} (2h1p={:+.6} [d={:+.6} x={:+.6}], 2p1h={:+.6} [d={:+.6} x={:+.6}]) scr_GW={:.6} IP-CCSD={:.6}",
            o.j,
            -e_df,
            -e_bare,
            d_2h1p + x_2h1p,
            d_2h1p,
            x_2h1p,
            d_2p1h + x_2p1h,
            d_2p1h,
            x_2p1h,
            -e_scr,
            ip.omega_au,
        );
    }
}

#[test]
#[ignore]
fn diag_yb_4f_core_hole_ionization_and_relaxation_breakdown() {
    // Compare Yb2+ 4f7/2 & 4f5/2 ionization vs relaxation at compact (l=4, v=12) and larger (l=6, v=24) bases.
    for (label, l_max, n_virt, n_spans) in
        [("l4v12", 4usize, 12usize, 32usize), ("l6v24", 6, 24, 32)]
    {
        let mut dcfg = DcbConfig::standard(70, Some(174), 2);
        dcfg.r_max = 30.0;
        dcfg.n_spans = n_spans;
        dcfg.l_max = l_max;
        let df = DiracFockAtom::solve(dcfg);
        assert!(df.scf_converged);

        let scfg_scr = SigmaInfConfig {
            l_max,
            n_virt_per_kappa: n_virt,
            n_brueckner_orbs: 8,
            n_omega: 16,
            include_screening: true,
            include_exchange_screening: true,
            extrapolate_l_max: true,
            ..SigmaInfConfig::default()
        };
        let eng_scr = SigmaInfEngine::build(&df, scfg_scr.clone());
        let f_holes: Vec<usize> = eng_scr
            .cs
            .core_indices
            .iter()
            .copied()
            .filter(|&id| eng_scr.cs.orbs[id].n == 4 && eng_scr.cs.orbs[id].l == 3)
            .collect();
        let scr_roots = eng_scr.try_solve_core_hole_energies(&f_holes).unwrap();

        let scfg_bare = SigmaInfConfig {
            include_screening: false,
            include_exchange_screening: false,
            include_hole_particle: false,
            ..scfg_scr
        };
        let eng_bare = SigmaInfEngine::build(&df, scfg_bare);
        let bare_roots = eng_bare.try_solve_core_hole_energies(&f_holes).unwrap();

        for &cid in &f_holes {
            let o = &eng_scr.cs.orbs[cid];
            let e_df = o.energy_au;
            let e_scr = scr_roots[&cid];
            let e_bare = bare_roots[&cid];
            let de_l_extrap = eng_scr.high_l_extrapolation_shift(cid, e_scr);
            let (d_2p1h, x_2p1h, d_2h1p, x_2h1p) = goldstone_mbpt2_split(&eng_bare.cs, cid, e_bare);
            eprintln!(
                "Yb2+ [{label}] 4f(j={}): DF={:.6} Ha ({:.4} eV) | bare_MBPT2={:.6} Ha ({:.4} eV) [2h1p={:+.6} (d={:+.6}, x={:+.6}) | 2p1h={:+.6} (d={:+.6}, x={:+.6})] | scr_GW={:.6} Ha ({:.4} eV) | high_l_extrap={:+.6} Ha | f_k={:?}",
                o.j,
                -e_df,
                -e_df * 27.211386245988,
                -e_bare,
                -e_bare * 27.211386245988,
                d_2h1p + x_2h1p,
                d_2h1p,
                x_2h1p,
                d_2p1h + x_2p1h,
                d_2p1h,
                x_2p1h,
                -e_scr,
                -e_scr * 27.211386245988,
                de_l_extrap,
                &eng_scr.screening_factors[..=4.min(eng_scr.k_coul_max)],
            );
        }
    }
}
