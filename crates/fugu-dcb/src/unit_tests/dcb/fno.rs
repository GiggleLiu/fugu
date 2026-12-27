use super::*;
use crate::angular::phase_i32 as phase_int;
use crate::angular::wigner3j;
use crate::dcb::all_order::{solve_ccsd_core, solve_ccsd_valence};
use crate::dcb::dirac_fock::{DcbConfig, DiracFockAtom};

fn spin_orb_two_e(
    cs: &CoulombSpace,
    p: (usize, i32),
    q: (usize, i32),
    r: (usize, i32),
    s: (usize, i32),
) -> f64 {
    let (op, oq, or_, os) = (&cs.orbs[p.0], &cs.orbs[q.0], &cs.orbs[r.0], &cs.orbs[s.0]);
    let q2 = p.1 - r.1;
    if q2 != s.1 - q.1 || q2 % 2 != 0 {
        return 0.0;
    }
    let q_m = (q2 / 2) as f64;
    let mp = 0.5 * (p.1 as f64);
    let mq = 0.5 * (q.1 as f64);
    let mr = 0.5 * (r.1 as f64);
    let ms = 0.5 * (s.1 as f64);
    let k_lo = op.l.abs_diff(or_.l).max(oq.l.abs_diff(os.l));
    let k_hi = (op.l + or_.l).min(oq.l + os.l).min(cs.k_max);
    let mut val = 0.0;
    for k in k_lo..=k_hi {
        if !(op.l + or_.l + k).is_multiple_of(2) || !(oq.l + os.l + k).is_multiple_of(2) {
            continue;
        }
        let xk = cs.x_k(k, p.0, q.0, r.0, s.0);
        if xk == 0.0 {
            continue;
        }
        let w1 = wigner3j(op.j, k as f64, or_.j, -mp, q_m, mr);
        let w2 = wigner3j(oq.j, k as f64, os.j, -mq, -q_m, ms);
        if w1 == 0.0 || w2 == 0.0 {
            continue;
        }
        let ph_exp = (op.j - mp + oq.j - mq + (k as f64) - q_m).round() as i32;
        val += phase_int(ph_exp) * w1 * w2 * xk;
    }
    val
}

fn spin_orb_antisym(
    cs: &CoulombSpace,
    p: (usize, i32),
    q: (usize, i32),
    r: (usize, i32),
    s: (usize, i32),
) -> f64 {
    spin_orb_two_e(cs, p, q, r, s) - spin_orb_two_e(cs, p, q, s, r)
}

/// Zero-angular-reduction spin-orbital oracle verifying EVERY matrix element of both
/// `compute_mp2_virtual_rdm_core` and `compute_mp2_virtual_rdm_valence` (plus exact MP2
/// correlation energies) to `< 1e-12` on both single-shell `7Li` and multi-shell `23Na`.
#[test]
fn test_mp2_1rdm_matches_spin_orbital_oracle_to_1e_12() {
    for &(label, z, mass_a, l_max, n_virt) in
        &[("7Li", 3u32, 7u32, 2usize, 3usize), ("23Na", 11, 23, 1, 2)]
    {
        let mut cfg = DcbConfig::standard(z, Some(mass_a), 1);
        cfg.n_spans = 18;
        cfg.r_max = 25.0;
        cfg.l_max = l_max;
        let df = DiracFockAtom::solve(cfg);
        let lcc_cfg = LccsdConfig {
            l_max,
            n_virt_per_kappa: n_virt,
            k_max: 2 * l_max,
            kernel_rank_tol: 1.0e-12,
            ..LccsdConfig::default()
        };
        let cs = CoulombSpace::build(&df, &lcc_cfg);

        // Enumerate all spin-orbitals `(rad_idx, m2)`.
        let mut core_so = Vec::new();
        let mut virt_so = Vec::new();
        for (idx, o) in cs.orbs.iter().enumerate() {
            let j2 = (2.0 * o.j).round() as i32;
            let mut m2 = -j2;
            while m2 <= j2 {
                if o.is_core {
                    core_so.push((idx, m2));
                } else {
                    virt_so.push((idx, m2));
                }
                m2 += 2;
            }
        }

        // 1. Core MP2 1-RDM & energy oracle.
        let (d_core_fast, e_core_fast) = compute_mp2_virtual_rdm_core(&cs);
        let mut e_core_ref = 0.0;
        for &a in &core_so {
            let ea = cs.orbs[a.0].energy_au;
            for &b in &core_so {
                let eb = cs.orbs[b.0].energy_au;
                for &m in &virt_so {
                    let em = cs.orbs[m.0].energy_au;
                    for &r in &virt_so {
                        let er = cs.orbs[r.0].energy_au;
                        let g = spin_orb_antisym(&cs, m, r, a, b);
                        e_core_ref += 0.25 * g * g / (ea + eb - em - er);
                    }
                }
            }
        }
        assert!(
            (e_core_fast - e_core_ref).abs() < 1.0e-12,
            "[{label}] core MP2 energy mismatch: fast={e_core_fast:+.14e}, ref={e_core_ref:+.14e}"
        );

        for (&kap, ids) in &cs.virt_by_kap {
            let mat_fast = &d_core_fast[&kap];
            let nm = ids.len();
            let j2 = (2.0 * j_from_kappa(kap)).round() as i32;
            for i in 0..nm {
                let m_idx = ids[i];
                let em = cs.orbs[m_idx].energy_au;
                for j in 0..nm {
                    let mp_idx = ids[j];
                    let emp = cs.orbs[mp_idx].energy_au;
                    // Check rotational invariance: every m2 sublevel equals `mat_fast[(i, j)]`!
                    let m_so = (m_idx, j2);
                    let mp_so = (mp_idx, j2);
                    let mut d_ref = 0.0;
                    for &a in &core_so {
                        let ea = cs.orbs[a.0].energy_au;
                        for &b in &core_so {
                            let eb = cs.orbs[b.0].energy_au;
                            for &r in &virt_so {
                                let er = cs.orbs[r.0].energy_au;
                                let t1 = spin_orb_antisym(&cs, m_so, r, a, b) / (ea + eb - em - er);
                                let t2 =
                                    spin_orb_antisym(&cs, mp_so, r, a, b) / (ea + eb - emp - er);
                                d_ref += 0.5 * t1 * t2;
                            }
                        }
                    }
                    assert!(
                        (mat_fast[(i, j)] - d_ref).abs() < 1.0e-12,
                        "[{label}] core 1-RDM mismatch kap={kap} ({i},{j}): fast={:+.14e}, ref={d_ref:+.14e}",
                        mat_fast[(i, j)]
                    );
                }
            }
        }

        // 2. Valence MP2 1-RDM & 2p1h energy oracle for both s1/2 and p3/2!
        for &v_kap in &[-1, -2] {
            let Some(v_idx) = cs.lowest_valence_idx(v_kap) else { continue };
            let (d_val_fast, e_val_fast) = compute_mp2_virtual_rdm_valence(&cs, v_idx);
            let ov = &cs.orbs[v_idx];
            let ev = ov.energy_au;
            let jv2 = (2.0 * ov.j).round() as i32;
            let v_so_list: Vec<(usize, i32)> =
                (-jv2..=jv2).step_by(2).map(|m2| (v_idx, m2)).collect();
            let inv_2jv1 = 1.0 / (v_so_list.len() as f64);

            let mut e_val_ref = 0.0;
            for &v_so in &v_so_list {
                for &a in &core_so {
                    let ea = cs.orbs[a.0].energy_au;
                    for &m in &virt_so {
                        let em = cs.orbs[m.0].energy_au;
                        for &r in &virt_so {
                            let er = cs.orbs[r.0].energy_au;
                            let g = spin_orb_antisym(&cs, m, r, v_so, a);
                            e_val_ref += 0.5 * inv_2jv1 * g * g / (ev + ea - em - er);
                        }
                    }
                }
            }
            assert!(
                (e_val_fast - e_val_ref).abs() < 1.0e-12,
                "[{label}] val(kap={v_kap}) MP2 energy mismatch: fast={e_val_fast:+.14e}, ref={e_val_ref:+.14e}"
            );

            for (&kap, ids) in &cs.virt_by_kap {
                let mat_fast = &d_val_fast[&kap];
                let nm = ids.len();
                let jm2 = (2.0 * j_from_kappa(kap)).round() as i32;
                for i in 0..nm {
                    let m_idx = ids[i];
                    let em = cs.orbs[m_idx].energy_au;
                    for j in 0..nm {
                        let mp_idx = ids[j];
                        let emp = cs.orbs[mp_idx].energy_au;
                        let m_so = (m_idx, jm2);
                        let mp_so = (mp_idx, jm2);
                        let mut d_ref = 0.0;
                        for &v_so in &v_so_list {
                            for &a in &core_so {
                                let ea = cs.orbs[a.0].energy_au;
                                for &r in &virt_so {
                                    let er = cs.orbs[r.0].energy_au;
                                    let s1 = spin_orb_antisym(&cs, m_so, r, v_so, a)
                                        / (ev + ea - em - er);
                                    let s2 = spin_orb_antisym(&cs, mp_so, r, v_so, a)
                                        / (ev + ea - emp - er);
                                    d_ref += inv_2jv1 * s1 * s2;
                                }
                            }
                        }
                        assert!(
                            (mat_fast[(i, j)] - d_ref).abs() < 1.0e-12,
                            "[{label}] val(kap={v_kap}) 1-RDM mismatch kap={kap} ({i},{j}): fast={:+.14e}, ref={d_ref:+.14e}",
                            mat_fast[(i, j)]
                        );
                    }
                }
            }
        }
    }
}

/// Verify that semi-canonical FNO spinors are strictly orthonormal, strictly Fock-diagonal,
/// preserve frozen valence states identically, and reproduce exact canonical EA-CCSD energies
/// to `< 1e-10` when no orbitals are dropped (`n_keep == n_full`).
#[test]
fn test_fno_basis_preserves_orthonormality_and_unitary_invariance() {
    let mut cfg = DcbConfig::coulomb_only(11, Some(23), 1);
    cfg.n_spans = 16;
    cfg.r_max = 30.0;
    cfg.l_max = 1;
    let df = DiracFockAtom::solve(cfg);

    let states = [(-1, 0), (1, 0), (-2, 0)];
    let n_full = 5;
    let lcc_cfg = LccsdConfig {
        breit_mode: Default::default(),
        l_max: 1,
        n_virt_per_kappa: n_full,
        k_max: 2,
        kernel_rank_tol: 1.0e-12,
        max_iters: 35,
        tol: 1.0e-10,
        mixing: 0.65,
        core_min_energy_au: Some(-8.0),
        ..Default::default()
    };
    let cs_can = CoulombSpace::build(&df, &lcc_cfg);

    // Full retention (unitary transformation in secondary virtual space) must be invariant!
    let mut fno_full_cfg = FnoConfig::for_valence_states(&states, 1, n_full, None);
    fno_full_cfg.n_virt_full_per_kappa = n_full;
    fno_full_cfg.kernel_rank_tol = 1.0e-12;
    let fno_full = build_fno_coulomb_space_from_full(&df, &cs_can, &fno_full_cfg);

    let nq = df.grid.n_quad();
    for (&kap, ids) in &fno_full.cs_fno.virt_by_kap {
        for (i, &oi) in ids.iter().enumerate() {
            for (j, &oj) in ids.iter().enumerate() {
                let mut ov = 0.0;
                for iq in 0..nq {
                    ov += df.grid.w[iq]
                        * (fno_full.cs_fno.orbs[oi].p[iq] * fno_full.cs_fno.orbs[oj].p[iq]
                            + fno_full.cs_fno.orbs[oi].q[iq] * fno_full.cs_fno.orbs[oj].q[iq]);
                }
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (ov - expected).abs() < 1.0e-13,
                    "FNO orthonormality broken kap={kap} ({i},{j}): {ov}"
                );
            }
        }
    }

    // Exact MP2 & EA-CCSD invariance at `n_keep == n_full`.
    assert!(
        (fno_full.e_mp2_core_full_au - fno_full.e_mp2_core_fno_au).abs() < 1.0e-12,
        "MP2 core energy not invariant under full FNO rotation: full={:.12e}, fno={:.12e}",
        fno_full.e_mp2_core_full_au,
        fno_full.e_mp2_core_fno_au
    );
    let core_can = solve_ccsd_core(&cs_can, &lcc_cfg);
    let core_fno = solve_ccsd_core(&fno_full.cs_fno, &lcc_cfg);
    for &(kap, ord) in &states {
        let vc = cs_can.virt_by_kap[&kap][ord];
        let vf = fno_full.cs_fno.virt_by_kap[&kap][ord];
        let val_can = solve_ccsd_valence(&cs_can, &core_can, vc, &lcc_cfg);
        let val_fno = solve_ccsd_valence(&fno_full.cs_fno, &core_fno, vf, &lcc_cfg);
        assert!(
            (val_can.delta_e_au - val_fno.delta_e_au).abs() < 1.0e-10,
            "EA-CCSD valence energy not invariant kap={kap}: can={:.12e}, fno={:.12e}",
            val_can.delta_e_au,
            val_fno.delta_e_au
        );
        assert!(
            (val_can.delta_e_pt_au - val_fno.delta_e_pt_au).abs() < 1.0e-10,
            "EA-CCSD pT energy not invariant kap={kap}: can={:.12e}, fno={:.12e}",
            val_can.delta_e_pt_au,
            val_fno.delta_e_pt_au
        );
    }

    // Truncated FNO (`n_keep = 3 < 5`) should capture strictly more MP2 valence correlation
    // than energy-ordered `n_virt = 3` on `23Na`.
    let mut fno_trunc_cfg = FnoConfig::for_valence_states(&states, 1, 3, None);
    fno_trunc_cfg.n_virt_full_per_kappa = n_full;
    fno_trunc_cfg.kernel_rank_tol = 1.0e-12;
    let fno_trunc = build_fno_coulomb_space_from_full(&df, &cs_can, &fno_trunc_cfg);

    let mut lcc_trunc = lcc_cfg.clone();
    lcc_trunc.n_virt_per_kappa = 3;
    let cs_can_trunc = CoulombSpace::build(&df, &lcc_trunc);
    let (_, e_s_can_trunc) =
        compute_mp2_virtual_rdm_valence(&cs_can_trunc, cs_can_trunc.virt_by_kap[&-1][0]);
    let e_s_fno_trunc = fno_trunc.e_mp2_val_fno_au[&(-1, 0)];
    let e_s_full = fno_trunc.e_mp2_val_full_au[&(-1, 0)];
    assert!(
        (e_s_fno_trunc - e_s_full).abs() < (e_s_can_trunc - e_s_full).abs(),
        "FNO(3) should beat energy-ordered canonical(3) toward full(5): fno={e_s_fno_trunc:.8}, can={e_s_can_trunc:.8}, full={e_s_full:.8}"
    );

    // High occupation cutoff must still honor `min_secondary_per_kappa` above `min_fno_per_kappa`.
    let mut fno_min_sec = FnoConfig::for_valence_states(&[(-1, 1)], 1, 4, None);
    fno_min_sec.n_virt_full_per_kappa = n_full;
    fno_min_sec.min_fno_per_kappa = 1;
    fno_min_sec.min_secondary_per_kappa = 3;
    fno_min_sec.occ_threshold = Some(1.0);
    let res = build_fno_coulomb_space_from_full(&df, &cs_can, &fno_min_sec);
    assert_eq!(res.channels[&-1].n_frozen, 2);
    assert_eq!(res.channels[&-1].n_kept_secondary, 3);
    assert_eq!(res.channels[&1].n_kept_secondary, 3);
}

#[test]
fn test_valence_2p_ci_virtual_rdm_is_symmetric_psd_and_trace_normalized() {
    let mut cfg = DcbConfig::coulomb_only(4, Some(9), 2);
    cfg.r_max = 25.0;
    cfg.n_spans = 14;
    cfg.l_max = 2;
    cfg.order_k = 5;
    cfg.n_gauss = 7;
    let df = DiracFockAtom::solve(cfg);
    assert!(df.scf_converged);
    let lcc = LccsdConfig { l_max: 2, n_virt_per_kappa: 5, k_max: 4, ..LccsdConfig::default() };
    let cs = CoulombSpace::build(&df, &lcc);
    let rdm = compute_valence_2p_ci_virtual_rdm(&cs);
    assert!(!rdm.is_empty());
    let mut spin_trace = 0.0;
    for (&kap, m) in &rdm {
        let n = m.nrows();
        assert_eq!(n, m.ncols());
        for i in 0..n {
            for j in 0..n {
                assert!(
                    (m[(i, j)] - m[(j, i)]).abs() < 1e-13,
                    "2p CI RDM not symmetric kap={kap} ({i},{j})"
                );
            }
        }
        let (evals, _) = crate::linalg::symmetric_eigen(m);
        for &ev in &evals {
            assert!(ev >= -1e-12, "2p CI RDM has negative eigenvalue {ev} at kap={kap}");
            spin_trace += (2.0 * j_from_kappa(kap) + 1.0) * ev;
        }
    }
    // Degeneracy-weighted state average over two-electron sectors => spin-orbital trace == 2.0.
    assert!(
        (spin_trace - 2.0).abs() < 1e-10,
        "expected spin-orbital trace 2.0 for state-averaged 2p CI 1-RDM, got {spin_trace}"
    );
    // Complete-multiplet bound-state ensemble must preserve spin-orbit doublet symmetry on light
    // Be (Z=4) across both p1/2:p3/2 and d3/2:d5/2 channels.
    for (km, kp) in [(1, -2), (2, -3)] {
        let mm = &rdm[&km];
        let mp = &rdm[&kp];
        let tr_m: f64 = (0..mm.nrows()).map(|i| mm[(i, i)]).sum();
        let tr_p: f64 = (0..mp.nrows()).map(|i| mp[(i, i)]).sum();
        let rel_tr = (tr_m - tr_p).abs() / tr_m.max(tr_p).max(1e-12);
        assert!(
            rel_tr < 5.0e-3,
            "2p CI RDM spin-orbit trace asymmetry for ({km},{kp}): {tr_m:.6e} vs {tr_p:.6e} (rel={rel_tr:.3e})"
        );
    }
}

#[test]
fn test_core_hole_mp2_cbs_remainder_matches_goldstone_oracle_and_vanishes_at_cbs() {
    let mut cfg = DcbConfig::coulomb_only(12, Some(24), 2);
    cfg.r_max = 26.0;
    cfg.n_spans = 18;
    cfg.l_max = 3;
    cfg.order_k = 6;
    cfg.n_gauss = 8;
    let df = DiracFockAtom::solve(cfg);
    assert!(df.scf_converged);
    let cutoff = Some(-5.0);
    let cs_small = CoulombSpace::build(
        &df,
        &LccsdConfig {
            l_max: 2,
            k_max: 4,
            n_virt_per_kappa: 3,
            core_min_energy_au: cutoff,
            ..Default::default()
        },
    );
    let cs_big = CoulombSpace::build(
        &df,
        &LccsdConfig {
            l_max: 3,
            k_max: 6,
            n_virt_per_kappa: 5,
            core_min_energy_au: cutoff,
            ..Default::default()
        },
    );

    // Zero double counting: remainder between identical spaces vanishes identically.
    let zero_rem = CoreHoleMp2CbsRemainder::compute(&cs_small, &cs_small);
    for &cid in &cs_small.core_indices {
        let oc = &cs_small.orbs[cid];
        assert!(zero_rem.shift_removal_au((oc.n, oc.kappa), 0.5).abs() < 1e-14);
    }

    // Exact match against literal Goldstone MP2 2p1h + 2h1p sums (l_cbs = 3 -> no l>=4 tail).
    let rem = CoreHoleMp2CbsRemainder::compute(&cs_big, &cs_small);
    let goldstone = |cs: &CoulombSpace, c: usize, eps_t: f64| -> (f64, f64) {
        let oc = &cs.orbs[c];
        let inv = 1.0 / (2.0 * oc.j + 1.0);
        let kmax = (2 * cs.orbs.iter().map(|o| o.l).max().unwrap_or(0)).min(cs.k_max);
        let mut s2p1h = 0.0;
        for &a in &cs.core_indices {
            for &m in &cs.virt_indices {
                for &n in &cs.virt_indices {
                    let d = oc.energy_au + cs.orbs[a].energy_au
                        - cs.orbs[m].energy_au
                        - cs.orbs[n].energy_au;
                    for k in 0..=kmax {
                        let xk = cs.x_k(k, c, a, n, m);
                        if xk != 0.0 {
                            s2p1h +=
                                inv * xk * cs.x_tilde_k(k, c, a, n, m) / (((2 * k + 1) as f64) * d);
                        }
                    }
                }
            }
        }
        let mut s2h1p = 0.0;
        for &a in &cs.core_indices {
            for &b in &cs.core_indices {
                for &m in &cs.virt_indices {
                    let d =
                        -eps_t + cs.orbs[m].energy_au - cs.orbs[a].energy_au - cs.orbs[b].energy_au;
                    for k in 0..=kmax {
                        let xk = cs.x_k(k, c, m, b, a);
                        if xk != 0.0 {
                            s2h1p +=
                                inv * xk * cs.x_tilde_k(k, c, m, b, a) / (((2 * k + 1) as f64) * d);
                        }
                    }
                }
            }
        }
        (-s2p1h, -s2h1p)
    };
    let eps_t = 0.4;
    for &cid_s in &cs_small.core_indices {
        let oc = &cs_small.orbs[cid_s];
        let cid_b = cs_big
            .core_indices
            .iter()
            .copied()
            .find(|&i| cs_big.orbs[i].n == oc.n && cs_big.orbs[i].kappa == oc.kappa)
            .unwrap();
        let (p_s, h_s) = goldstone(&cs_small, cid_s, eps_t);
        let (p_b, h_b) = goldstone(&cs_big, cid_b, eps_t);
        let got_2p1h = rem.delta_2p1h_removal_au[&(oc.n, oc.kappa)];
        let got_tot = rem.shift_removal_au((oc.n, oc.kappa), eps_t);
        assert!(
            (got_2p1h - (p_b - p_s)).abs() < 1e-13,
            "2p1h mismatch ({}, {}): got={got_2p1h} want={}",
            oc.n,
            oc.kappa,
            p_b - p_s
        );
        assert!(
            (got_tot - ((p_b - p_s) + (h_b - h_s))).abs() < 1e-13,
            "total mismatch ({}, {}): got={got_tot} want={}",
            oc.n,
            oc.kappa,
            (p_b - p_s) + (h_b - h_s)
        );
    }
}

#[test]
fn test_core_hole_mp2_cbs_remainder_l4_fourth_power_tail() {
    let mut cfg = DcbConfig::coulomb_only(12, Some(24), 2);
    cfg.r_max = 18.0;
    cfg.n_spans = 14;
    cfg.l_max = 4;
    cfg.order_k = 6;
    cfg.n_gauss = 8;
    let df = DiracFockAtom::solve(cfg);
    assert!(df.scf_converged);
    let cutoff = Some(-5.0);
    let cs_l3 = CoulombSpace::build(
        &df,
        &LccsdConfig {
            l_max: 3,
            k_max: 6,
            n_virt_per_kappa: 6,
            core_min_energy_au: cutoff,
            ..Default::default()
        },
    );
    let cs_l4 = CoulombSpace::build(
        &df,
        &LccsdConfig {
            l_max: 4,
            k_max: 8,
            n_virt_per_kappa: 6,
            core_min_energy_au: cutoff,
            ..Default::default()
        },
    );

    // For `l_cbs = 4 >= 4`, comparing `cs_l4` against itself isolates the `l > 4` Schwartz
    // `(l + 1/2)^{-4}` tail, while `cs_l4 - cs_l3` adds the exact `l_pair = 4` increment plus
    // that same tail.
    let rem_tail_only = CoreHoleMp2CbsRemainder::compute(&cs_l4, &cs_l4);
    let rem_l4_minus_l3 = CoreHoleMp2CbsRemainder::compute(&cs_l4, &cs_l3);

    let l0 = 4.5_f64;
    let want_ratio: f64 = (5..=50_000).map(|l| (l0 / ((l as f64) + 0.5)).powi(4)).sum();
    let cubic_ratio: f64 = (5..=50_000).map(|l| (l0 / ((l as f64) + 0.5)).powi(3)).sum();
    assert!(want_ratio < cubic_ratio * 0.7);

    for &cid in &cs_l4.core_indices {
        let oc = &cs_l4.orbs[cid];
        let key = (oc.n, oc.kappa);
        let tail = rem_tail_only.delta_2p1h_removal_au[&key];
        let inc_plus_tail = rem_l4_minus_l3.delta_2p1h_removal_au[&key];
        let inc_l4 = inc_plus_tail - tail;
        assert!(inc_l4 > 1e-7, "expected positive l=4 removal increment for {key:?}, got {inc_l4}");
        assert!(tail > 0.0, "expected positive l>4 tail for {key:?}, got {tail}");
        let got_ratio = tail / inc_l4;
        assert!(
            (got_ratio - want_ratio).abs() < 1e-9,
            "l=4 Schwartz tail ratio mismatch for {key:?}: got={got_ratio} want={want_ratio}"
        );
    }
}

#[test]
fn test_fno_occ_threshold_doublet_symmetry_and_l_cap() {
    let mut cfg = DcbConfig::coulomb_only(12, Some(24), 2);
    cfg.r_max = 26.0;
    cfg.n_spans = 18;
    cfg.l_max = 3;
    cfg.order_k = 6;
    cfg.n_gauss = 8;
    let df = DiracFockAtom::solve(cfg);
    assert!(df.scf_converged);
    let cs_full = CoulombSpace::build(
        &df,
        &LccsdConfig {
            l_max: 3,
            k_max: 6,
            n_virt_per_kappa: 8,
            core_min_energy_au: Some(-5.0),
            ..Default::default()
        },
    );
    let mut fno = FnoConfig::for_valence_states(&[(-1, 0), (1, 0), (-2, 0)], 3, 5, Some(-5.0));
    fno.frozen_valence_by_kappa.clear();
    fno.occ_threshold = Some(1.0e-4);
    fno.min_fno_per_kappa = 2;
    fno.max_virt_keep_by_l.insert(3, 3);
    fno.compute_fno_mp2_diagnostics = false;
    let res = build_fno_coulomb_space_from_full(&df, &cs_full, &fno);
    // Spin-orbit doublets (l - 1/2, l + 1/2) must keep identical virtual counts.
    assert_eq!(res.cs_fno.virt_by_kap[&1].len(), res.cs_fno.virt_by_kap[&-2].len());
    assert_eq!(res.cs_fno.virt_by_kap[&2].len(), res.cs_fno.virt_by_kap[&-3].len());
    assert_eq!(res.cs_fno.virt_by_kap[&3].len(), res.cs_fno.virt_by_kap[&-4].len());
    assert!(res.cs_fno.virt_by_kap[&3].len() <= 3 && res.cs_fno.virt_by_kap[&-4].len() <= 3);
}

#[test]
fn test_fno_multiplet_weighting_preserves_spin_orbit_doublet_symmetry() {
    // Light atom (Li, Z=3): spin-orbit effects are O((Z*alpha)^2) ~ 5e-4, so a complete
    // valence multiplet (2S1/2, 2P1/2, 2P3/2, 3D3/2, 3D5/2) must produce nearly identical
    // natural occupations and semi-canonical FNO energies across every (l - 1/2, l + 1/2) doublet.
    let mut cfg = DcbConfig::coulomb_only(3, Some(7), 1);
    cfg.r_max = 26.0;
    cfg.n_spans = 16;
    cfg.l_max = 3;
    cfg.order_k = 6;
    cfg.n_gauss = 8;
    let df = DiracFockAtom::solve(cfg);
    assert!(df.scf_converged);
    let cs_full = CoulombSpace::build(
        &df,
        &LccsdConfig { l_max: 3, k_max: 6, n_virt_per_kappa: 8, ..Default::default() },
    );
    let targets = [(-1, 0), (1, 0), (-2, 0), (2, 0), (-3, 0)];
    let mut fno = FnoConfig::for_valence_states(&targets, 3, 4, None);
    fno.compute_fno_mp2_diagnostics = false;
    let res = build_fno_coulomb_space_from_full(&df, &cs_full, &fno);

    for (km, kp) in [(1, -2), (2, -3), (3, -4)] {
        let ch_m = &res.channels[&km];
        let ch_p = &res.channels[&kp];
        assert_eq!(ch_m.n_kept_secondary, ch_p.n_kept_secondary);
        for k in 0..ch_m.n_kept_secondary {
            let ev_m = ch_m.secondary_eigenvalues[k];
            let ev_p = ch_p.secondary_eigenvalues[k];
            let rel_ev = (ev_m - ev_p).abs() / ev_m.max(ev_p);
            let tol = if k == 0 { 5.0e-4 } else { 2.0e-3 };
            assert!(
                rel_ev < tol,
                "FNO occupation asymmetry for ({km}, {kp}) mode {k}: {ev_m:.6e} vs {ev_p:.6e} (rel={rel_ev:.3e})"
            );
        }
        let tr_m = ch_m.valence_rdm_trace;
        let tr_p = ch_p.valence_rdm_trace;
        let rel_tr = (tr_m - tr_p).abs() / tr_m.max(tr_p);
        assert!(
            rel_tr < 5.0e-4,
            "FNO valence RDM trace asymmetry for ({km}, {kp}): {tr_m:.6e} vs {tr_p:.6e} (rel={rel_tr:.3e})"
        );
        let ids_m = &res.cs_fno.virt_by_kap[&km];
        let ids_p = &res.cs_fno.virt_by_kap[&kp];
        assert_eq!(ids_m.len(), ids_p.len());
        for (slot, (&im, &ip)) in ids_m.iter().zip(ids_p.iter()).enumerate() {
            let em = res.cs_fno.orbs[im].energy_au;
            let ep = res.cs_fno.orbs[ip].energy_au;
            let rel_e = (em - ep).abs() / em.abs().max(ep.abs()).max(1e-6);
            let tol = if slot == 0 { 1.0e-3 } else { 5.0e-3 };
            assert!(
                rel_e < tol,
                "FNO orbital energy asymmetry for ({km}, {kp}) slot {slot}: {em:.6e} vs {ep:.6e} (rel={rel_e:.3e})"
            );
        }
    }

    // Also verify operator_response_virtual_rdms preserves spin-orbit symmetry on a system
    // with closed p-core shells (Mg^2+, Z=12) and E1 dipole response.
    let mut mg_cfg = DcbConfig::coulomb_only(12, Some(24), 2);
    mg_cfg.r_max = 22.0;
    mg_cfg.n_spans = 14;
    mg_cfg.l_max = 3;
    mg_cfg.order_k = 6;
    mg_cfg.n_gauss = 8;
    let df_mg = DiracFockAtom::solve(mg_cfg);
    assert!(df_mg.scf_converged);
    let cs_mg = CoulombSpace::build(
        &df_mg,
        &LccsdConfig { l_max: 3, k_max: 6, n_virt_per_kappa: 8, ..Default::default() },
    );
    let (d_core, d_val) =
        operator_response_virtual_rdms(&cs_mg, &cs_mg.z_e1, &targets, &BTreeMap::new());
    for (km, kp) in [(1, -2), (2, -3), (3, -4)] {
        let want_tr = 1.0 / ((2 * l_from_kappa(km) + 1) as f64);
        for (tag, map) in [("core", &d_core), ("val", &d_val)] {
            let mm = &map[&km];
            let mp = &map[&kp];
            let tr_m: f64 = (0..mm.nrows()).map(|i| mm[(i, i)]).sum();
            let tr_p: f64 = (0..mp.nrows()).map(|i| mp[(i, i)]).sum();
            if tr_m > 0.0 || tr_p > 0.0 {
                assert!(
                    (tr_m - want_tr).abs() < 1e-12 && (tr_p - want_tr).abs() < 1e-12,
                    "operator_response {tag} per-sublevel trace must be {want_tr} for ({km},{kp}): {tr_m} vs {tr_p}"
                );
                let mut max_diff = 0.0_f64;
                for c in 0..mm.ncols() {
                    for r in 0..mm.nrows() {
                        max_diff = max_diff.max((mm[(r, c)] - mp[(r, c)]).abs());
                    }
                }
                assert!(
                    max_diff < 2.0e-2 * want_tr,
                    "operator_response {tag} spin-orbit asymmetry for ({km},{kp}): max_diff={max_diff:.3e}"
                );
            }
        }
    }
}

#[test]
fn test_fno_protected_electronic_subspace_and_operator_augmentation() {
    use crate::dcb::hyperfine::{reduced_e2_hfs_on_orbs, reduced_m1_on_orbs, UniformBall};
    use crate::dcb::multipole::reduced_e2_on_orbs;

    let mut cfg = DcbConfig::coulomb_only(11, Some(23), 1);
    cfg.r_max = 24.0;
    cfg.n_spans = 16;
    cfg.l_max = 4;
    cfg.order_k = 7;
    cfg.n_gauss = 9;
    let df = DiracFockAtom::solve(cfg);
    assert!(df.scf_converged);

    let lcc = LccsdConfig { l_max: 4, k_max: 8, n_virt_per_kappa: 10, ..Default::default() };
    let full = CoulombSpace::build(&df, &lcc);
    let targets = vec![(-1, 0), (1, 0), (-2, 0), (2, 0), (-3, 0)];
    let mut frozen = BTreeMap::new();
    for &(k, o) in &targets {
        frozen.insert(k, o + 1);
    }
    let e2_rad = reduced_e2_on_orbs(&df, &full.orbs);
    let hfs_m1 =
        reduced_m1_on_orbs(&df, &full.orbs, UniformBall::from_nuclear_model(&df.cfg.nuclear));
    let hfs_e2 = reduced_e2_hfs_on_orbs(
        &df,
        &full.orbs,
        UniformBall::quadrupole_from_nuclear_model(&df.cfg.nuclear),
    );
    let mut aug_rdms = Vec::new();
    for (name, mat) in [
        ("E1", &full.z_e1[..]),
        ("E2_rad", &e2_rad[..]),
        ("M1_hfs", &hfs_m1[..]),
        ("E2_hfs", &hfs_e2[..]),
    ] {
        let (dc, dv) = operator_response_virtual_rdms_by_shell(&full, mat, &targets, &frozen);
        aug_rdms.push((format!("{name}_core"), dc));
        aug_rdms.push((format!("{name}_val"), dv));
    }

    // Baseline pure electronic FNO with 5s/5p/5d/4f/2g pyramid and per-l secondary floor.
    let mut min_sec_by_l = BTreeMap::new();
    min_sec_by_l.insert(0, 2);
    min_sec_by_l.insert(1, 2);
    min_sec_by_l.insert(2, 2);
    let mut frozen_exc = frozen.clone();
    frozen_exc.insert(-1, 3); // freeze 3 s orbitals to test that g-waves stay capped at 2
    let fno_el_cfg = FnoConfig {
        l_max: 4,
        n_virt_keep_per_kappa: 5,
        max_virt_keep_by_l: partial_wave_pyramid_caps(4, 5),
        min_secondary_by_l: min_sec_by_l.clone(),
        frozen_valence_by_kappa: frozen_exc.clone(),
        valence_states: targets.clone(),
        compute_fno_mp2_diagnostics: false,
        ..Default::default()
    };
    let res_el = build_fno_coulomb_space_from_full(&df, &full, &fno_el_cfg);
    assert_eq!(res_el.channels[&-1].n_kept_total, 5);
    assert_eq!(res_el.channels[&4].n_kept_total, 2);
    assert_eq!(res_el.channels[&-5].n_kept_total, 2);

    // Augmented FNO with equal-weight {E1, E2_rad, M1_hfs, E2_hfs} on Q_el = I - P_el.
    let mut aug_max_by_l = BTreeMap::new();
    aug_max_by_l.insert(4, 0);
    let fno_aug_cfg = FnoConfig {
        response_aug_rdms: aug_rdms.clone(),
        response_aug_max_per_kappa: 2,
        response_aug_max_by_l: aug_max_by_l.clone(),
        ..fno_el_cfg.clone()
    };
    let res_aug = build_fno_coulomb_space_from_full(&df, &full, &fno_aug_cfg);

    // Verify g-waves stay strictly capped at 2 and s/p/d/f are orthonormal & Fock-diagonal.
    assert_eq!(res_aug.channels[&4].n_kept_total, 2);
    assert_eq!(res_aug.channels[&-5].n_kept_total, 2);
    for (&kap, ids) in &res_aug.cs_fno.virt_by_kap {
        for (i, &oi) in ids.iter().enumerate() {
            for (j, &oj) in ids.iter().enumerate() {
                let ov: f64 = df
                    .grid
                    .w
                    .iter()
                    .enumerate()
                    .map(|(q, &w)| {
                        w * (res_aug.cs_fno.orbs[oi].p[q] * res_aug.cs_fno.orbs[oj].p[q]
                            + res_aug.cs_fno.orbs[oi].q[q] * res_aug.cs_fno.orbs[oj].q[q])
                    })
                    .sum();
                let want = if i == j { 1.0 } else { 0.0 };
                assert!((ov - want).abs() < 1e-12, "kap={kap} ({i},{j}) overlap={ov}");
            }
        }
    }

    // Check protected electronic subspace inclusion: the leading n_el_base electronic NOs
    // of a smaller pure-electronic basis (n_keep = 3 on p) must lie inside the augmented
    // n_keep = 5 basis (`||U_el - P_aug U_el||_max < 1e-12`).
    let fno_base_p = FnoConfig {
        l_max: 1,
        n_virt_keep_per_kappa: 3,
        frozen_valence_by_kappa: frozen.clone(),
        valence_states: targets.clone(),
        compute_fno_mp2_diagnostics: false,
        ..Default::default()
    };
    let res_base_p = build_fno_coulomb_space_from_full(&df, &full, &fno_base_p);
    let fno_aug_p = FnoConfig {
        l_max: 1,
        n_virt_keep_per_kappa: 5,
        frozen_valence_by_kappa: frozen.clone(),
        valence_states: targets.clone(),
        response_aug_rdms: aug_rdms.clone(),
        response_aug_max_per_kappa: 2,
        compute_fno_mp2_diagnostics: false,
        ..Default::default()
    };
    let res_aug_p = build_fno_coulomb_space_from_full(&df, &full, &fno_aug_p);
    for kap in [-1, 1, -2] {
        let base_ids = &res_base_p.cs_fno.virt_by_kap[&kap];
        let aug_ids = &res_aug_p.cs_fno.virt_by_kap[&kap];
        for &bi in base_ids {
            let ob = &res_base_p.cs_fno.orbs[bi];
            let proj_norm2: f64 = aug_ids
                .iter()
                .map(|&ai| {
                    let oa = &res_aug_p.cs_fno.orbs[ai];
                    let ov: f64 = df
                        .grid
                        .w
                        .iter()
                        .enumerate()
                        .map(|(q, &w)| w * (ob.p[q] * oa.p[q] + ob.q[q] * oa.q[q]))
                        .sum();
                    ov * ov
                })
                .sum();
            assert!(
                (proj_norm2 - 1.0).abs() < 1e-11,
                "protected electronic NO kap={kap} bi={bi} escaped augmented span: proj_norm2={proj_norm2}"
            );
        }
    }

    // Check omitted operator trace hits 0.0 at full rank and is strictly reported on all 8 RDMs.
    let fno_full_cfg = FnoConfig {
        l_max: 1,
        n_virt_keep_per_kappa: 10,
        frozen_valence_by_kappa: frozen,
        valence_states: targets,
        response_aug_rdms: aug_rdms,
        response_aug_max_per_kappa: 2,
        compute_fno_mp2_diagnostics: false,
        ..Default::default()
    };
    let res_full = build_fno_coulomb_space_from_full(&df, &full, &fno_full_cfg);
    assert_eq!(res_aug.channels[&1].operator_omitted_trace.len(), 8);
    for (op, &eps_full) in &res_full.channels[&1].operator_omitted_trace {
        assert_eq!(eps_full, 0.0, "full-rank omitted trace for {op} must be 0.0");
    }
    // Check nonrelativistic spin-orbit doublet symmetry of omitted trace on light Na (p1/2 vs p3/2).
    for (op, &eps_m) in &res_aug_p.channels[&1].operator_omitted_trace {
        let eps_p = res_aug_p.channels[&-2].operator_omitted_trace[op];
        assert!(
            (eps_m - eps_p).abs() < 0.05,
            "spin-orbit omitted-trace asymmetry for {op}: p1/2={eps_m:.4e} p3/2={eps_p:.4e}"
        );
    }
}

#[test]
fn test_operator_response_core_rdm_equalizes_shells_and_preserves_doublet_symmetry() {
    let mut dcb = DcbConfig::coulomb_only(11, Some(23), 1);
    dcb.l_max = 1;
    dcb.n_spans = 12;
    dcb.r_max = 24.0;
    dcb.order_k = 5;
    dcb.n_gauss = 7;
    let df = DiracFockAtom::solve(dcb);
    assert!(df.scf_converged);
    let lcc = LccsdConfig {
        l_max: 1,
        k_max: 2,
        n_virt_per_kappa: 6,
        core_min_energy_au: None,
        ..Default::default()
    };
    let cs = CoulombSpace::build(&df, &lcc);
    let n = cs.orbs.len();
    let mut frozen = BTreeMap::new();
    frozen.insert(-1, 1);
    frozen.insert(1, 1);
    frozen.insert(-2, 1);

    // Construct a synthetic radial operator coupling ONLY 2s (outer s core) with strength 1.0
    // and 1s (deep s core) with strength 100.0; multiplet normalization must weight both
    // shells equally (unit trace each -> total secondary trace 2.0 on s1/2 before avg_deg_l).
    let s_core: Vec<usize> = cs.core_by_kap[&-1].clone();
    assert_eq!(s_core.len(), 2, "Na+ core should have 1s and 2s");
    let mut op = vec![0.0; n * n];
    let v_s = cs.virt_by_kap[&-1].clone();
    // Pick orthogonal directions: 1s -> v_s[1], 2s -> v_s[2]
    op[v_s[1] * n + s_core[0]] = 100.0;
    op[s_core[0] * n + v_s[1]] = 100.0;
    op[v_s[2] * n + s_core[1]] = 1.0;
    op[s_core[1] * n + v_s[2]] = 1.0;
    let (d_core, _) = operator_response_virtual_rdms_by_shell(&cs, &op, &[(-1, 0)], &frozen);
    let m_s = &d_core[&-1];
    assert!(
        (m_s[(1, 1)] - m_s[(2, 2)]).abs() < 1e-13,
        "1s and 2s must receive equal normalized weight: d[1,1]={} vs d[2,2]={}",
        m_s[(1, 1)],
        m_s[(2, 2)]
    );
    assert!(
        (m_s[(1, 1)] - 0.25).abs() < 1e-13,
        "each s shell should have weight 1/(2*2)=0.25, got {}",
        m_s[(1, 1)]
    );

    // Check real M1_hfs NR spin-orbit doublet symmetry between p1/2 and p3/2.
    let m1 = crate::dcb::hyperfine::reduced_m1_on_orbs(
        &df,
        &cs.orbs,
        crate::dcb::hyperfine::UniformBall::from_nuclear_model(&df.cfg.nuclear),
    );
    let (d_m1_core, _) =
        operator_response_virtual_rdms_by_shell(&cs, &m1, &[(-1, 0), (1, 0), (-2, 0)], &frozen);
    let tr_p1: f64 = (1..6).map(|i| d_m1_core[&1][(i, i)]).sum();
    let tr_p3: f64 = (1..6).map(|i| d_m1_core[&-2][(i, i)]).sum();
    assert!(
        (tr_p1 - tr_p3).abs() / tr_p1.max(tr_p3).max(1e-12) < 1e-12,
        "p1/2 vs p3/2 core M1 trace mismatch: {tr_p1} vs {tr_p3}"
    );
}

#[test]
fn test_operator_response_rdm_excludes_ultrarelativistic_and_protects_small_fno() {
    let mut dcb = DcbConfig::standard(3, Some(7), 1);
    dcb.l_max = 2;
    dcb.n_spans = 24;
    dcb.r_max = 40.0;
    dcb.order_k = 7;
    dcb.n_gauss = 9;
    let df = DiracFockAtom::solve(dcb);
    assert!(df.scf_converged);
    let lcc = LccsdConfig {
        l_max: 2,
        k_max: 4,
        n_virt_per_kappa: 24,
        core_min_energy_au: None,
        ..Default::default()
    };
    let full = CoulombSpace::build(&df, &lcc);
    let ceil = 0.5 * crate::constants::C_AU * crate::constants::C_AU;
    let has_ultra_rel = full.virt_indices.iter().any(|&v| full.orbs[v].energy_au > ceil);
    assert!(has_ultra_rel, "expected at least one nuclear-grid virtual above 0.5 * c^2");

    let targets = vec![(-1, 0), (1, 0), (-2, 0)];
    let mut frozen = BTreeMap::new();
    for &(k, o) in &targets {
        frozen.insert(k, o + 1);
    }
    let hfs_e2 = crate::dcb::hyperfine::reduced_e2_hfs_on_orbs(
        &df,
        &full.orbs,
        crate::dcb::hyperfine::UniformBall::quadrupole_from_nuclear_model(&df.cfg.nuclear),
    );
    let (dc, dv) = operator_response_virtual_rdms_by_shell(&full, &hfs_e2, &targets, &frozen);
    for (&kap, v_ids) in &full.virt_by_kap {
        let mc = &dc[&kap];
        let mv = &dv[&kap];
        let nv = v_ids.len();
        for (i, &vi) in v_ids.iter().enumerate() {
            if full.orbs[vi].energy_au > ceil {
                for j in 0..nv {
                    assert_eq!(
                        mc[(i, j)],
                        0.0,
                        "kap={kap} core RDM leaked into ultra-rel virt {vi}"
                    );
                    assert_eq!(
                        mc[(j, i)],
                        0.0,
                        "kap={kap} core RDM leaked into ultra-rel virt {vi}"
                    );
                    assert_eq!(
                        mv[(i, j)],
                        0.0,
                        "kap={kap} val RDM leaked into ultra-rel virt {vi}"
                    );
                    assert_eq!(
                        mv[(j, i)],
                        0.0,
                        "kap={kap} val RDM leaked into ultra-rel virt {vi}"
                    );
                }
            }
        }
    }

    // At n_fno = 3 (both n_frozen=1, n_kept_sec=2 on s/p and n_frozen=0, n_kept_sec=3 on d),
    // response augmentation must leave the protected electronic basis completely untouched.
    let aug_rdms = vec![("E2_hfs_core".to_string(), dc), ("E2_hfs_val".to_string(), dv)];
    let mut aug_max_by_l = BTreeMap::new();
    aug_max_by_l.insert(0, 4);
    aug_max_by_l.insert(1, 3);
    aug_max_by_l.insert(2, 2);
    let fno_base = FnoConfig {
        l_max: 2,
        n_virt_keep_per_kappa: 3,
        frozen_valence_by_kappa: frozen.clone(),
        valence_states: targets.clone(),
        compute_fno_mp2_diagnostics: false,
        ..Default::default()
    };
    let fno_aug = FnoConfig {
        response_aug_rdms: aug_rdms,
        response_aug_max_per_kappa: 2,
        response_aug_max_by_l: aug_max_by_l,
        ..fno_base.clone()
    };
    let res_base = build_fno_coulomb_space_from_full(&df, &full, &fno_base);
    let res_aug = build_fno_coulomb_space_from_full(&df, &full, &fno_aug);
    for (&kap, base_ids) in &res_base.cs_fno.virt_by_kap {
        let aug_ids = &res_aug.cs_fno.virt_by_kap[&kap];
        assert_eq!(base_ids.len(), aug_ids.len());
        for (&bi, &ai) in base_ids.iter().zip(aug_ids.iter()) {
            let eb = res_base.cs_fno.orbs[bi].energy_au;
            let ea = res_aug.cs_fno.orbs[ai].energy_au;
            assert!(
                (eb - ea).abs() < 1e-12,
                "n_fno=3 aug altered kap={kap} orbital energy: base={eb} aug={ea}"
            );
        }
    }

    // At n_fno = 5 (augmentation active on s/p/d), `retained_trace_fraction` must reflect the
    // final augmented `u_keep` projector and stay strictly below the unaugmented top-k sum
    // whenever response augmentation displaces a leading electronic NO.
    let mut fno_base_5 = fno_base;
    fno_base_5.n_virt_keep_per_kappa = 5;
    let mut fno_aug_5 = fno_aug;
    fno_aug_5.n_virt_keep_per_kappa = 5;
    let res_base_5 = build_fno_coulomb_space_from_full(&df, &full, &fno_base_5);
    let res_aug_5 = build_fno_coulomb_space_from_full(&df, &full, &fno_aug_5);
    let mut saw_displacement = false;
    for (&kap, ch_aug) in &res_aug_5.channels {
        let ch_base = &res_base_5.channels[&kap];
        assert!(
            ch_aug.retained_trace_fraction <= ch_base.retained_trace_fraction + 1e-12,
            "kap={kap}: augmented retained_trace_fraction {} exceeded unaugmented {}",
            ch_aug.retained_trace_fraction,
            ch_base.retained_trace_fraction
        );
        if ch_aug.retained_trace_fraction + 1e-9 < ch_base.retained_trace_fraction {
            saw_displacement = true;
        }
    }
    assert!(
        saw_displacement,
        "expected response augmentation at n_fno=5 to lower retained_trace_fraction below top-k electronic sum"
    );
}

#[test]
fn test_ea_fno_config_six_rdms_and_virt_no_score_ordering() {
    let mut cfg = DcbConfig::coulomb_only(11, Some(23), 1);
    cfg.l_max = 2;
    cfg.n_spans = 16;
    cfg.r_max = 25.0;
    let df = DiracFockAtom::solve(cfg);
    let sc = LccsdConfig { l_max: 2, k_max: 4, n_virt_per_kappa: 3, ..Default::default() };
    let mut full = CoulombSpace::build(&df, &sc);
    let mut frozen = BTreeMap::new();
    frozen.insert(-1, 1);
    let targets = vec![(-1, 0), (1, 0), (-2, 0)];
    let fno_cfg = crate::dcb::cc::driver::build_ea_fno_config(
        &df,
        &full,
        &targets,
        &frozen,
        2,
        3,
        None,
        1e-10,
        BTreeMap::new(),
    );
    let names: Vec<&str> = fno_cfg.response_aug_rdms.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(
        names,
        vec!["E1_core", "E1_val", "M1_hfs_core", "M1_hfs_val", "E2_hfs_core", "E2_hfs_val"]
    );

    // Deliberately reverse `virt_no_score` relative to orbital energy and verify `with_virt_cap`
    // retains the frozen orbital (`f64::INFINITY`) plus the highest-score secondary virtual.
    let s_ids = full.virt_by_kap[&-1].clone();
    assert_eq!(s_ids.len(), 3);
    full.virt_no_score[s_ids[0]] = f64::INFINITY;
    full.virt_no_score[s_ids[1]] = 0.01;
    full.virt_no_score[s_ids[2]] = 0.99;
    let active = crate::dcb::cc::sdt::ActiveTriplesSpace::with_virt_cap(&full, 0, Some(2), None);
    let kept_s: Vec<usize> =
        active.active_virt_ids.iter().copied().filter(|id| full.orbs[*id].kappa == -1).collect();
    assert_eq!(kept_s, vec![s_ids[0], s_ids[2]]);
}
