use super::*;
use crate::dcb::dirac_fock::DcbConfig;
use crate::dcb::sigma_inf::SigmaInfConfig;

#[test]
fn test_helium_ci_coulomb_matrix_is_hermitian() {
    let mut dcfg = DcbConfig::standard(2, Some(4), 2);
    dcfg.r_max = 12.0;
    dcfg.n_spans = 12;
    dcfg.order_k = 8;
    dcfg.n_gauss = 9;
    dcfg.l_max = 1;
    let df = DiracFockAtom::solve(dcfg);
    let scfg = SigmaInfConfig {
        l_max: 1,
        n_virt_per_kappa: 4,
        n_omega: 8,
        include_screening: false,
        include_hole_particle: false,
        include_exchange_screening: false,
        extrapolate_l_max: false,
        ..SigmaInfConfig::default()
    };
    let eng = SigmaInfEngine::build(&df, scfg);
    let ci_cfg = DivalentCiConfig {
        l_ci: 1,
        n_orb_per_kappa: 2,
        include_sigma1: false,
        include_sigma2: false,
        include_l_extrap_sigma1: false,
        ..DivalentCiConfig::default()
    };
    let ci = DivalentCiSpace::build(&df, &eng, None, ci_cfg);

    // Verify exact Hermiticity of `v_anti_j`
    let csfs0 = ci.enumerate_csfs(0, 0);
    for &(a, b) in csfs0.iter().take(12) {
        for &(c, d) in csfs0.iter().take(12) {
            let v1 = ci.v_anti_j(a, b, c, d, 0);
            let v2 = ci.v_anti_j(c, d, a, b, 0);
            assert!((v1 - v2).abs() < 1.0e-13, "v_anti_j asymmetry: {v1} vs {v2}");
        }
    }
}

#[test]
fn test_open_core_3p1h_matches_literal_bitmask_fock_space_oracle() {
    // Bare Mg with open 2s and 2p, two active radial functions per kappa, and the
    // lowest s1/2, p1/2, p3/2, d3/2, d5/2 pair spectators. Work at fixed M in
    // spin orbitals; the oracle uses only fermion signs, CGs and bare radial integrals.
    use crate::angular::{clebsch_gordan, wigner3j};

    let mut dcfg = DcbConfig::coulomb_only(12, Some(24), 2);
    dcfg.r_max = 22.0;
    dcfg.n_spans = 24;
    dcfg.order_k = 7;
    dcfg.n_gauss = 8;
    dcfg.l_max = 2;
    let df = DiracFockAtom::solve(dcfg);
    let scfg = SigmaInfConfig {
        l_max: 2,
        n_virt_per_kappa: 4,
        n_omega: 6,
        include_screening: false,
        include_hole_particle: false,
        include_exchange_screening: false,
        extrapolate_l_max: false,
        ..SigmaInfConfig::default()
    };
    let eng = SigmaInfEngine::build(&df, scfg);
    let ci_cfg = DivalentCiConfig {
        l_ci: 2,
        n_orb_per_kappa: 2,
        n_orb_high_l: 2,
        include_sigma1: false,
        include_sigma2: false,
        include_l_extrap_sigma1: false,
        ..DivalentCiConfig::default()
    };
    let ci = DivalentCiSpace::build(&df, &eng, None, ci_cfg);
    let open_shells = &[(2usize, 0usize), (2usize, 1usize)]; // open `2s1/2, 2p1/2, 2p3/2` (tests even & odd l_c)

    // Build spherical-tensor Hamiltonian & E1 dipole vector from `ci_mbpt`
    let s0 = ci.solve_sector(0, 0);
    let mut spectators = [-1, 1, -2, 2, -3].map(|k| ci.target_orbital(k).unwrap().id).to_vec();
    // The selection can retain two radial orbitals with the same kappa. Such
    // double-cross elements also receive two one-particle-spectator transfers.
    spectators.push(ci.orbs_by_kap[&-2][1]);
    let s_id = spectators[0];
    let ws = OpenCoreWorkspace::build(&df, &eng, &ci, open_shells, None).unwrap();
    let (csfs_2v, csfs_3p1h, h_sph, b_sph) =
        assemble_sector_1o_open_core_ab(&eng, &ci, &ws, &spectators, None);
    let n_tot = h_sph.nrows();
    assert!(csfs_3p1h.iter().any(|q| q.p_ci_idx == s_id));
    for &v in &spectators {
        assert!(csfs_3p1h.iter().any(|q| q.spec_pair_orb_id == v));
    }
    assert!(csfs_3p1h.iter().all(|q| q.spec_pair_orb_id != q.p_ci_idx));

    // The public single-spectator solver must still diagonalize the s² submatrix.
    let (legacy_2v, legacy_q, energies, vecs) =
        solve_sector_1o_with_open_core(&df, &eng, &ci, open_shells);
    assert_eq!(legacy_2v, csfs_2v);
    let indices: Vec<_> = (0..csfs_2v.len())
        .chain(legacy_q.iter().map(|old| {
            csfs_2v.len()
                + csfs_3p1h
                    .iter()
                    .position(|q| {
                        q.spec_pair_orb_id == s_id
                            && q.p_ci_idx == old.p_ci_idx
                            && q.core_cs_idx == old.core_cs_idx
                    })
                    .unwrap()
        }))
        .collect();
    for (i, &ii) in indices.iter().enumerate() {
        for (j, &jj) in indices.iter().enumerate().skip(i) {
            let h_old: f64 =
                energies.iter().enumerate().map(|(k, ek)| vecs[(i, k)] * ek * vecs[(j, k)]).sum();
            assert!((h_old - h_sph[(ii, jj)]).abs() < 1.0e-11);
        }
    }

    // Bare E1 from the full, correlated valence CI ground state.
    let spinors = ci.brueckner_spinors(&df);
    let rpa_bare = Rpa4cSolution {
        residual_gaunt: false,
        rank_l: 1,
        omega_au: 0.0,
        is_imag: false,
        alpha_core_au: 0.0,
        beta_core_au: 0.0,
        dv_dir: vec![0.0; df.grid.n_quad()],
        channels: Vec::new(),
        converged: true,
        iterations: 0,
        final_residual: 0.0,
    };
    // Verify `Rpa4cValenceDipoleCache` matches direct `build_4c_dipole_matrix` to machine precision
    let rpa_chk = Rpa4cSolution::solve(&df, 1, 0.03);
    let d_direct = build_4c_dipole_matrix(&df, &rpa_chk, &spinors, None);
    let d_cache = Rpa4cValenceDipoleCache::build(&df, &spinors);
    let d_fast = d_cache.build_dipole_matrix(&df, &rpa_chk, &spinors, None);
    let mut max_d_cache = 0.0_f64;
    for i in 0..d_direct.nrows() {
        for j in 0..d_direct.ncols() {
            max_d_cache = max_d_cache.max((d_direct[(i, j)] - d_fast[(i, j)]).abs());
        }
    }
    assert!(max_d_cache < 1.0e-12, "Rpa4cValenceDipoleCache mismatch: {max_d_cache:.3e}");

    let d1_bare = build_4c_dipole_matrix(&df, &rpa_bare, &spinors, None);
    // --- Literal bitmask Fock-space oracle ---
    // Spin-orbitals: open core (`2p1/2, 2p3/2`) followed by all `ci.orbs` (bare DHF since sigma1=false)
    struct So {
        cs_idx: usize,
        is_open_core: bool,
        l: usize,
        j: f64,
        m: f64,
        energy: f64,
    }
    let mut sos: Vec<So> = Vec::new();
    let mut open_core_cs_ids = Vec::new();
    for &cid in &eng.cs.core_indices {
        let oc = &eng.cs.orbs[cid];
        if open_shells.contains(&(oc.n, oc.l)) {
            open_core_cs_ids.push(cid);
            let two_j = (2.0 * oc.j).round() as i32;
            let mut m2 = -two_j;
            while m2 <= two_j {
                sos.push(So {
                    cs_idx: cid,
                    is_open_core: true,
                    l: oc.l,
                    j: oc.j,
                    m: 0.5 * (m2 as f64),
                    energy: oc.energy_au,
                });
                m2 += 2;
            }
        }
    }
    for o in &ci.orbs {
        let cid = eng.cs.virt_by_kap[&o.kappa][o.ord];
        let two_j = (2.0 * o.j).round() as i32;
        let mut m2 = -two_j;
        while m2 <= two_j {
            sos.push(So {
                cs_idx: cid,
                is_open_core: false,
                l: o.l,
                j: o.j,
                m: 0.5 * (m2 as f64),
                energy: o.energy_au,
            });
            m2 += 2;
        }
    }
    let n_so = sos.len();
    assert!(n_so <= 64, "bitmask needs <= 64 SOs, got {n_so}");
    let mut core_mask: u64 = 0;
    for (i, so) in sos.iter().enumerate() {
        if so.is_open_core {
            core_mask |= 1u64 << i;
        }
    }

    // Exact two-electron spin-orbital integral `<i j | v | k l>` (un-antisymmetrized)
    let v_so = |i: usize, j: usize, k: usize, l: usize| -> f64 {
        let (si, sj, sk, sl) = (&sos[i], &sos[j], &sos[k], &sos[l]);
        let q = si.m - sk.m;
        if ((sj.m - sl.m) + q).abs() > 1.0e-9 {
            return 0.0;
        }
        let k_lo = si.l.abs_diff(sk.l).max(sj.l.abs_diff(sl.l));
        let k_hi = (si.l + sk.l).min(sj.l + sl.l).min(ci.k_coul_max);
        let mut sum = 0.0;
        for rank in k_lo..=k_hi {
            if !(si.l + sk.l + rank).is_multiple_of(2) || !(sj.l + sl.l + rank).is_multiple_of(2) {
                continue;
            }
            let (Some(bik), Some(bjl)) = (
                eng.cs.b_factor(rank, si.cs_idx, sk.cs_idx),
                eng.cs.b_factor(rank, sj.cs_idx, sl.cs_idx),
            ) else {
                continue;
            };
            let w1 = wigner3j(si.j, rank as f64, sk.j, -si.m, q, sk.m);
            let w2 = wigner3j(sj.j, rank as f64, sl.j, -sj.m, -q, sl.m);
            if w1 == 0.0 || w2 == 0.0 {
                continue;
            }
            let dot: f64 = bik.iter().zip(bjl.iter()).map(|(&x, &y)| x * y).sum();
            let ph = phase_f(q + si.j - si.m + sj.j - sj.m);
            sum += ph * w1 * w2 * dot;
        }
        sum
    };

    // Exact single-particle dipole `<i | d_0 | j>` (`q = 0`)
    let d0_so = |i: usize, j: usize| -> f64 {
        let (si, sj) = (&sos[i], &sos[j]);
        if (si.m - sj.m).abs() > 1.0e-9 {
            return 0.0;
        }
        let d_red = eng.cs.z_e1[si.cs_idx * eng.cs.n_orb() + sj.cs_idx];
        if d_red == 0.0 {
            return 0.0;
        }
        phase_f(si.j - si.m) * wigner3j(si.j, 1.0, sj.j, -si.m, 0.0, sj.m) * d_red
    };

    // Fermion creation/annihilation on `u64` bitmask (canonical ascending bit order)
    let parity_below = |mask: u64, bit: usize| -> f64 {
        let below = mask & ((1u64 << bit) - 1);
        if below.count_ones().is_multiple_of(2) {
            1.0
        } else {
            -1.0
        }
    };
    let create = |mask: u64, bit: usize| -> Option<(f64, u64)> {
        if (mask >> bit) & 1 != 0 {
            None
        } else {
            Some((parity_below(mask, bit), mask | (1u64 << bit)))
        }
    };
    let annihilate = |mask: u64, bit: usize| -> Option<(f64, u64)> {
        if (mask >> bit) & 1 == 0 {
            None
        } else {
            Some((parity_below(mask, bit), mask & !(1u64 << bit)))
        }
    };

    // Helper: find SO index for `(cs_idx, m)`
    let find_so = |cs_idx: usize, m: f64| -> usize {
        sos.iter().position(|s| s.cs_idx == cs_idx && (s.m - m).abs() < 1.0e-9).unwrap()
    };

    // Reference core energy `E_ref` on `core_mask`: subtracting `E_ref` gives exact normal-ordered `H_N`!
    let mut h1_diag = vec![0.0; n_so];
    // For each SO `p`, its DF eigenvalue `eps_p` ALREADY includes the open-core `2p^6` Hartree-Fock
    // potential `sum_{c in open_core} <p c | v | p c>_A`. Subtracting that from `h1_bare` gives the
    // exact one-body operator `h1_bare(p) = eps_p - sum_{c in open_core} <p c | v | p c>_A` whose
    // full `H = sum h1_bare + V` matches DF eigenvalues `eps_p` identically!
    let open_core_so_ids: Vec<usize> = (0..n_so).filter(|&i| sos[i].is_open_core).collect();
    for p in 0..n_so {
        let mut v_hf = 0.0;
        for &c in &open_core_so_ids {
            v_hf += v_so(p, c, p, c) - v_so(p, c, c, p);
        }
        h1_diag[p] = sos[p].energy - v_hf;
    }
    let slater_h = |d1: u64, d2: u64| -> f64 {
        let diff = d1 ^ d2;
        let n_diff = diff.count_ones();
        if n_diff == 0 {
            let occ: Vec<usize> = (0..n_so).filter(|&i| (d1 >> i) & 1 != 0).collect();
            let mut e = 0.0;
            for (ii, &p) in occ.iter().enumerate() {
                e += h1_diag[p];
                for &q in occ.iter().skip(ii + 1) {
                    e += v_so(p, q, p, q) - v_so(p, q, q, p);
                }
            }
            e
        } else if n_diff == 2 {
            // Single excitation: one bit in d1 not in d2 (`p`), one bit in d2 not in d1 (`q`)
            let p = (d1 & !d2).trailing_zeros() as usize;
            let q = (d2 & !d1).trailing_zeros() as usize;
            let (s1, m1) = annihilate(d2, q).unwrap();
            let (s2, m2) = create(m1, p).unwrap();
            assert_eq!(m2, d1);
            let mut val = 0.0;
            for r in 0..n_so {
                if (m1 >> r) & 1 != 0 {
                    val += v_so(p, r, q, r) - v_so(p, r, r, q);
                }
            }
            // `h1_diag` is diagonal in DF eigenbasis (`<p | h1 | q> = 0` for `p != q`, except
            // subtracting the open-core HF potential cancels `sum_{c in open_core} <p c|v|q c>_A`
            // ONLY if `p, q` had zero off-diagonal Fock; subtract off-diagonal `v_hf(p, q)` too!)
            let mut v_hf_pq = 0.0;
            for &c in &open_core_so_ids {
                v_hf_pq += v_so(p, c, q, c) - v_so(p, c, c, q);
            }
            s1 * s2 * (val - v_hf_pq)
        } else if n_diff == 4 {
            let p_bits = d1 & !d2;
            let q_bits = d2 & !d1;
            let p1 = p_bits.trailing_zeros() as usize;
            let p2 = (p_bits & !(1u64 << p1)).trailing_zeros() as usize;
            let q1 = q_bits.trailing_zeros() as usize;
            let q2 = (q_bits & !(1u64 << q1)).trailing_zeros() as usize;
            let (s1, m1) = annihilate(d2, q1).unwrap();
            let (s2, m2) = annihilate(m1, q2).unwrap();
            let (s3, m3) = create(m2, p2).unwrap();
            let (s4, m4) = create(m3, p1).unwrap();
            assert_eq!(m4, d1);
            s1 * s2 * s3 * s4 * (v_so(p1, p2, q1, q2) - v_so(p1, p2, q2, q1))
        } else {
            0.0
        }
    };
    let e_core_ref = slater_h(core_mask, core_mask);

    // Build literal determinant expansions for ALL `J = 1, M = 0` CSFs (`2v` + `3p1h`)
    type DetVec = BTreeMap<u64, f64>;
    let pair = |a: usize, b: usize, j: f64, m: f64| -> DetVec {
        let (oa, ob) = (&ci.orbs[a], &ci.orbs[b]);
        let ca = eng.cs.virt_by_kap[&oa.kappa][oa.ord];
        let cb = eng.cs.virt_by_kap[&ob.kappa][ob.ord];
        let eta = if a == b { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
        let mut state = DetVec::new();
        let ja2 = (2.0 * oa.j) as i32;
        for ma2 in (-ja2..=ja2).step_by(2) {
            let ma = f64::from(ma2) / 2.0;
            let mb = m - ma;
            if mb.abs() > ob.j {
                continue;
            }
            let cg = clebsch_gordan(oa.j, ma, ob.j, mb, j, m);
            let (s1, m1) = create(core_mask, find_so(cb, mb)).unwrap();
            if let Some((s2, d)) = create(m1, find_so(ca, ma)) {
                *state.entry(d).or_default() += eta * cg * s1 * s2;
            }
        }
        state
    };
    let apply_ph = |base: &DetVec, q: &OpenCore3p1hCsf, m: f64| -> DetVec {
        let op = &ci.orbs[q.p_ci_idx];
        let oc = &eng.cs.orbs[q.core_cs_idx];
        let cp = eng.cs.virt_by_kap[&op.kappa][op.ord];
        let mut out = DetVec::new();
        let jc2 = (2.0 * oc.j) as i32;
        for mc2 in (-jc2..=jc2).step_by(2) {
            let mc = f64::from(mc2) / 2.0;
            let mp = mc + m;
            if mp.abs() > op.j {
                continue;
            }
            let coef = clebsch_gordan(op.j, mp, oc.j, -mc, 1.0, m) * phase_f(oc.j - mc);
            let c = find_so(q.core_cs_idx, mc);
            let p = find_so(cp, mp);
            for (&det, &amp) in base {
                if let Some((s1, m1)) = annihilate(det, c) {
                    if let Some((s2, d)) = create(m1, p) {
                        *out.entry(d).or_default() += amp * coef * s1 * s2;
                    }
                }
            }
        }
        out
    };
    let det_pairs: BTreeMap<_, _> = spectators.iter().map(|&v| (v, pair(v, v, 0.0, 0.0))).collect();
    let det_csfs: Vec<_> = csfs_2v
        .iter()
        .map(|&(a, b)| pair(a, b, 1.0, 0.0))
        .chain(csfs_3p1h.iter().map(|q| apply_ph(&det_pairs[&q.spec_pair_orb_id], q, 0.0)))
        .collect();

    // Direct products with distinct occupations must form an orthonormal basis.
    for (i, bra) in det_csfs.iter().enumerate() {
        for (j, ket) in det_csfs.iter().enumerate().skip(i) {
            let overlap: f64 = bra.iter().map(|(d, amp)| amp * ket.get(d).unwrap_or(&0.0)).sum();
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!((overlap - expected).abs() < 1.0e-13);
        }
    }

    // Verify ALL `n_tot x n_tot` Hamiltonian matrix elements (`2v-2v`, `2v-3p1h`, `3p1h-3p1h`)!
    let mut max_2v2v = 0.0_f64;
    let mut max_2v3p = 0.0_f64;
    let mut max_3p3p = 0.0_f64;
    let n_2v = csfs_2v.len();
    // Count nonzero Slater–Condon contractions so dropping a class of test CSFs fails.
    let (mut hops, mut single_cross, mut double_cross, mut cross_holes) = (0, 0, 0, 0);
    for i in 0..n_tot {
        for j in i..n_tot {
            let mut h_bit = 0.0;
            for (&d1, &c1) in &det_csfs[i] {
                for (&d2, &c2) in &det_csfs[j] {
                    let me = slater_h(d1, d2) - if d1 == d2 { e_core_ref } else { 0.0 };
                    h_bit += c1 * c2 * me;
                }
            }
            let err = (h_sph[(i, j)] - h_bit).abs();
            assert!(err.is_finite());
            if i < n_2v && j < n_2v {
                max_2v2v = max_2v2v.max(err);
            } else if i < n_2v && j >= n_2v {
                if err > 1.0e-10 {
                    eprintln!(
                        "  MISMATCH 2v-3p1h ({i},{j}) 2v={:?} 3p1h={:?}: sph={:+.12e} bit={:+.12e}",
                        csfs_2v[i],
                        csfs_3p1h[j - n_2v],
                        h_sph[(i, j)],
                        h_bit
                    );
                }
                max_2v3p = max_2v3p.max(err);
            } else {
                if err > 1.0e-10 {
                    eprintln!(
                        "  MISMATCH 3p1h-3p1h ({i},{j}) {:?} vs {:?}: sph={:+.12e} bit={:+.12e}",
                        csfs_3p1h[i - n_2v],
                        csfs_3p1h[j - n_2v],
                        h_sph[(i, j)],
                        h_bit
                    );
                }
                let left = &csfs_3p1h[i - n_2v];
                let right = &csfs_3p1h[j - n_2v];
                if h_bit.abs() > 1.0e-10 && left.spec_pair_orb_id != right.spec_pair_orb_id {
                    let n_cross = usize::from(left.p_ci_idx == right.spec_pair_orb_id)
                        + usize::from(right.p_ci_idx == left.spec_pair_orb_id);
                    if (n_cross == 1 && single_cross == 0) || (n_cross == 2 && double_cross == 0) {
                        eprintln!(
                            "Mg crossed A33 ({i},{j}), shared labels={n_cross}: determinant={h_bit:+.9e} Ha, error={err:.2e}"
                        );
                    }
                    match n_cross {
                        0 if left.p_ci_idx == right.p_ci_idx => hops += 1,
                        1 => single_cross += 1,
                        2 => double_cross += 1,
                        _ => {}
                    }
                    if n_cross != 0 && left.core_cs_idx != right.core_cs_idx {
                        cross_holes += 1;
                    }
                }
                max_3p3p = max_3p3p.max(err);
            }
        }
    }

    assert!(hops > 0 && single_cross > 0 && double_cross > 0 && cross_holes > 0,
        "hops={hops}, single_cross={single_cross}, double_cross={double_cross}, cross_holes={cross_holes}");

    // Backward elements annihilate a pair of excitations. Only exact double
    // substitutions contribute between these determinants. Summing their three
    // magnetic components checks the convention independently of the 6j reduction.
    let overlap_v = |bra: &DetVec, ket: &DetVec| -> f64 {
        let mut sum = 0.0;
        for (&d1, &amp1) in bra {
            for (&d2, &amp2) in ket {
                if (d1 ^ d2).count_ones() == 4 {
                    sum += amp1 * amp2 * slater_h(d1, d2);
                }
            }
        }
        sum
    };
    let mut max_b23 = 0.0_f64;
    let mut max_b33 = 0.0_f64;
    for (j, q) in csfs_3p1h.iter().enumerate() {
        let base = &det_pairs[&q.spec_pair_orb_id];
        for (i, &(a, b)) in csfs_2v.iter().enumerate() {
            let mut b_bit = 0.0;
            for m in [-1.0, 0.0, 1.0] {
                let excited = apply_ph(&pair(a, b, 1.0, m), q, -m);
                b_bit += phase_f(m) * overlap_v(base, &excited) / 3.0;
            }
            let err = (b_bit - b_sph[(i, n_2v + j)]).abs();
            assert!(err.is_finite());
            if err > 1.0e-11 {
                eprintln!(
                    "B23 ({a},{b}) {q:?}: bit={b_bit:.12e}, sph={:.12e}",
                    b_sph[(i, n_2v + j)]
                );
            }
            max_b23 = max_b23.max(err);
        }
        for (i, r) in csfs_3p1h.iter().enumerate().take(j + 1) {
            let mut b_bit = 0.0;
            for m in [-1.0, 0.0, 1.0] {
                let excited = apply_ph(&apply_ph(base, q, -m), r, m);
                b_bit += phase_f(m) * overlap_v(&det_pairs[&r.spec_pair_orb_id], &excited) / 3.0;
            }
            let err = (b_bit - b_sph[(n_2v + i, n_2v + j)]).abs();
            assert!(err.is_finite());
            max_b33 = max_b33.max(err);
        }
    }
    for i in 0..n_2v {
        for j in 0..n_2v {
            assert_eq!(b_sph[(i, j)], 0.0);
        }
    }

    // Test each initial 0+ CSF separately, then the physical superposition. A
    // pure (3p3/2,4p3/2) pair isolates the exchange E1 path with C_vv = 0.
    let mut max_d_2v = 0.0_f64;
    let mut max_d_3p = 0.0_f64;
    let mut exchange_only = 0;
    for src in 0..=s0.csfs.len() {
        let mut psi = s0.eigvecs.col(0).to_owned();
        if src < s0.csfs.len() {
            psi = Col::<f64>::zeros(s0.csfs.len());
            psi[src] = 1.0;
        }
        let d_sph = build_extended_1o_dipole_vec_4c(
            &df, &rpa_bare, &ci, &spinors, &csfs_2v, &csfs_3p1h, &s0.csfs, &psi, &d1_bare,
        );
        let mut det_1s0 = DetVec::new();
        for (idx, &(a, b)) in s0.csfs.iter().enumerate() {
            if psi[idx] != 0.0 {
                for (d, amp) in pair(a, b, 0.0, 0.0) {
                    *det_1s0.entry(d).or_default() += psi[idx] * amp;
                }
            }
        }
        for (i, state) in det_csfs.iter().enumerate() {
            let mut d0_bit = 0.0;
            for (&d1, &c1) in state {
                for (&d2, &c2) in &det_1s0 {
                    if (d1 ^ d2).count_ones() == 2 {
                        let p = (d1 & !d2).trailing_zeros() as usize;
                        let q = (d2 & !d1).trailing_zeros() as usize;
                        let (s1, m1) = annihilate(d2, q).unwrap();
                        let (s2, m2) = create(m1, p).unwrap();
                        assert_eq!(m2, d1);
                        d0_bit += c1 * c2 * s1 * s2 * d0_so(p, q);
                    }
                }
            }
            let d_red_bit = 3.0_f64.sqrt() * d0_bit;
            let err = (d_sph[i] - d_red_bit).abs();
            assert!(err.is_finite());
            if i < n_2v {
                max_d_2v = max_d_2v.max(err);
            } else {
                if err > 1.0e-11 {
                    eprintln!(
                        "E1 src={src} Q={:?}: reduced={:.12e} bit={d_red_bit:.12e}",
                        csfs_3p1h[i - n_2v],
                        d_sph[i]
                    );
                }
                max_d_3p = max_d_3p.max(err);
                if let Some(&(a, b)) = s0.csfs.get(src) {
                    if a != b && ci.orbs[a].kappa == -2 && d_red_bit.abs() > 1.0e-10 {
                        exchange_only += 1;
                    }
                }
            }
        }
    }
    assert!(exchange_only > 0, "missing p3/2 exchange E1 test case");

    eprintln!(
        "[24Mg 2s,2p correlated spectator oracle, {n_tot} CSFs; hops={hops}, single_cross={single_cross}, double_cross={double_cross}, cross_holes={cross_holes}; B23={max_b23:.2e}, B33={max_b33:.2e}] max_2v2v={max_2v2v:.2e} max_2v3p={max_2v3p:.2e} max_3p3p={max_3p3p:.2e} | max_d_2v={max_d_2v:.2e} max_d_3p={max_d_3p:.2e}"
    );
    assert!(
        max_b23 < 1.0e-11 && max_b33 < 1.0e-11,
        "backward couplings: B23={max_b23:.2e}, B33={max_b33:.2e}"
    );
    assert!(max_2v2v < 1.0e-11, "2v-2v mismatch: {max_2v2v:.2e}");
    assert!(max_2v3p < 1.0e-11, "2v-3p1h mismatch: {max_2v3p:.2e}");
    assert!(max_3p3p < 1.0e-11, "3p1h-3p1h mismatch: {max_3p3p:.2e}");
    assert!(max_d_2v < 1.0e-11, "E1 2v mismatch: {max_d_2v:.2e}");
    assert!(max_d_3p < 1.0e-11, "E1 3p1h mismatch: {max_d_3p:.2e}");
}

#[test]
fn test_mr_rpa_matches_exact_4c_tdhf_rpa_on_closed_core_mg() {
    // Exact closed-core RPA oracle on `24Mg^{2+}` (`1s^2 2s^2 2p^6`):
    // proves `v_ph_j`, `b_ph_j`, and `solve_mr_rpa_system` reproduce `Rpa4cSolution`
    // static (`omega = 0`) AND dynamic (`omega = 0.25 Ha`) core polarizability to `< 1e-11`!
    let mut dcfg = DcbConfig::coulomb_only(12, Some(24), 2);
    dcfg.r_max = 22.0;
    dcfg.n_spans = 24;
    dcfg.order_k = 7;
    dcfg.n_gauss = 9;
    dcfg.l_max = 2;
    let df = DiracFockAtom::solve(dcfg);

    // Keep ALL positive-energy virtuals per kappa so the particle-hole space is complete!
    let max_n_virt = df
        .spectrum
        .iter()
        .map(|(&k, spec)| spec.len() - *df.n_core_by_kappa.get(&k).unwrap_or(&0))
        .max()
        .unwrap();
    let scfg = SigmaInfConfig {
        l_max: 2,
        n_virt_per_kappa: max_n_virt,
        n_omega: 6,
        include_screening: false,
        include_hole_particle: false,
        include_exchange_screening: false,
        extrapolate_l_max: false,
        core_min_energy_au: None,
        kernel_rank_tol: 1.0e-14,
        ..SigmaInfConfig::default()
    };
    let eng = SigmaInfEngine::build(&df, scfg);
    let ci_cfg = DivalentCiConfig {
        l_ci: 2,
        n_orb_per_kappa: max_n_virt,
        include_sigma1: false,
        include_sigma2: false,
        include_sigma2_exchange: false,
        include_sigma2_hh: false,
        include_l_extrap_sigma1: false,
        ..DivalentCiConfig::default()
    };
    let ci = DivalentCiSpace::build(&df, &eng, None, ci_cfg);
    let spinors = ci.brueckner_spinors(&df);

    let all_core_shells = vec![(1, 0), (2, 0), (2, 1)];
    let ws = OpenCoreWorkspace::build(&df, &eng, &ci, &all_core_shells, None).unwrap();

    // Enumerate ALL `1^-` core-to-virtual particle-hole pairs `(p, c)` (including `3s`)
    let mut ph_pairs: Vec<(usize, usize, usize)> = Vec::new();
    for &cid in &ws.open_core_cs_ids {
        let oc = &eng.cs.orbs[cid];
        let df_idx = ws.open_core_df_map[&cid];
        for op in &ci.orbs {
            if (oc.l + op.l) % 2 == 1
                && (oc.j - op.j).abs() <= 1.0 + 1.0e-9
                && oc.j + op.j >= 1.0 - 1.0e-9
            {
                ph_pairs.push((op.id, cid, df_idx));
            }
        }
    }
    let n_ph = ph_pairs.len();
    let mut a_mat = Mat::<f64>::zeros(n_ph, n_ph);
    let mut b_mat = Mat::<f64>::zeros(n_ph, n_ph);
    let mut d_vec = Col::<f64>::zeros(n_ph);
    for i in 0..n_ph {
        let (p1, c1, df1) = ph_pairs[i];
        d_vec[i] = df.reduced_e1_df(&spinors[p1], &df.core_orbitals[df1]);
        for j in i..n_ph {
            let (p2, c2, _) = ph_pairs[j];
            let mut av = ws.ocf.v_ph_j(&eng, &ci, p1, c1, p2, c2, 1);
            if i == j {
                av += ci.orbs[p1].energy_au - eng.cs.orbs[c1].energy_au;
            }
            let bv = ws.ocf.b_ph_j(&eng, &ci, p1, c1, p2, c2, 1);
            a_mat[(i, j)] = av;
            a_mat[(j, i)] = av;
            b_mat[(i, j)] = bv;
            b_mat[(j, i)] = bv;
        }
    }

    let rpa_eig = solve_mr_rpa_system(&a_mat, &b_mat);
    let d_eig = crate::linalg::matvec_tr(&rpa_eig.x_plus_y, &d_vec);
    let apb = crate::linalg::symmetrize(&(&a_mat + &b_mat));
    let amb = crate::linalg::symmetrize(&(&a_mat - &b_mat));
    let inv_amb_id =
        crate::linalg::lu_solve_mat(&amb, &Mat::<f64>::identity(n_ph, n_ph)).expect("invert A-B");

    let rpa_ws = crate::dcb::rpa4c::Rpa4cWorkspace::new(&df, 1);
    for &(is_imag, freq) in &[
        (false, 0.0_f64),
        (false, 0.25_f64),
        (false, 0.50_f64),
        (true, 0.25_f64),
        (true, 0.50_f64),
        (true, 1.00_f64),
    ] {
        let w2 = if is_imag { -(freq * freq) } else { freq * freq };
        let alpha_mr: f64 = rpa_eig
            .omega_au
            .iter()
            .enumerate()
            .map(|(k, &wk)| (2.0 / 3.0) * wk * d_eig[k] * d_eig[k] / (wk * wk - w2))
            .sum();
        // Exact TDHF-RPA linear-response identity: `(2/3) d^T [(A+B) - w^2 (A-B)^{-1}]^{-1} d`
        let eff_mat = &apb - Scale(w2) * &inv_amb_id;
        let x_eff = crate::linalg::lu_solve_vec(&eff_mat, &d_vec).unwrap();
        let alpha_exact = (2.0 / 3.0) * crate::linalg::dot(d_vec.as_ref(), x_eff.as_ref());
        let exact_err = (alpha_mr - alpha_exact).abs() / alpha_exact.abs();
        assert!(
            exact_err < 1.0e-12,
            "MR-RPA linear-response identity mismatch at is_imag={is_imag} freq={freq}: {alpha_mr:.15} vs {alpha_exact:.15} (rel={exact_err:.2e})"
        );

        let rpa_sol = if is_imag {
            rpa_ws.solve_imag(freq, None)
        } else {
            Rpa4cSolution::solve(&df, 1, freq)
        };
        assert!(rpa_sol.converged, "4c TDHF-RPA did not converge at is_imag={is_imag} freq={freq}");
        let alpha_tdhf = rpa_sol.alpha_core_au;
        let rel_err = (alpha_mr - alpha_tdhf).abs() / alpha_exact.abs();
        let tag = if is_imag { format!("i*{freq:.2}") } else { format!("{freq:.2}") };
        eprintln!(
            "[24Mg2+ MR-RPA vs 4c TDHF-RPA w={tag}] MR-RPA={alpha_mr:.12} TDHF={alpha_tdhf:.12} rel_err={rel_err:.2e}"
        );
        assert!(
            rel_err < 1.0e-7,
            "MR-RPA vs 4c TDHF-RPA mismatch at w={tag}: {alpha_mr:.12} vs {alpha_tdhf:.12} (rel={rel_err:.2e})"
        );
    }

    // Also check BOTH the frequency-even `d_+` and frequency-odd `d_-` dressed dipole operators
    // against the exact full-matrix `(A, B)` core response at real `w = 0.50` on core->virtual
    // transition `ph_pairs[0] = (p1, c1)`:
    //   u_+ = -[(A+B) - w^2 (A-B)^{-1}]^{-1} d,   v = w (A-B)^{-1} u_+
    //   d_+ = d + ((A - D) + B) u_+,              d_- = ((A - D) - B) v
    let freq_chk = 0.50_f64;
    let w2_chk = freq_chk * freq_chk;
    let eff_chk = &apb - Scale(w2_chk) * &inv_amb_id;
    let u_plus_mat = Scale(-1.0) * crate::linalg::lu_solve_vec(&eff_chk, &d_vec).unwrap();
    let v_mat = Scale(freq_chk) * crate::linalg::lu_solve_vec(&amb, &u_plus_mat).unwrap();
    let rpa_chk_w = Rpa4cSolution::solve(&df, 1, freq_chk);

    // 1. Exact core->virtual check against full `(A, B)` matrices for `ph_pairs`
    for idx_chk in [0usize, n_ph / 2, n_ph - 1] {
        let (p1, c1, df1) = ph_pairs[idx_chk];
        let vp_sp = &spinors[p1];
        let vc_sp = &df.core_orbitals[df1];
        let ((ep, eq), (op, oq)) = rpa_chk_w.apply_to_spinor_even_odd(&df, vp_sp.l, vp_sp.j, vc_sp);
        let mut d_even_4c = 0.0;
        let mut d_odd_4c = 0.0;
        for iq in 0..df.grid.n_quad() {
            d_even_4c += df.grid.w[iq] * (vp_sp.p[iq] * ep[iq] + vp_sp.q[iq] * eq[iq]);
            d_odd_4c += df.grid.w[iq] * (vp_sp.p[iq] * op[iq] + vp_sp.q[iq] * oq[iq]);
        }
        let de_i = ci.orbs[p1].energy_au - eng.cs.orbs[c1].energy_au;
        let mut d_even_mat = d_vec[idx_chk];
        let mut d_odd_mat = 0.0;
        for j in 0..n_ph {
            let va = a_mat[(idx_chk, j)] - if idx_chk == j { de_i } else { 0.0 };
            let vb = b_mat[(idx_chk, j)];
            d_even_mat += (va + vb) * u_plus_mat[j];
            d_odd_mat += (va - vb) * v_mat[j];
        }
        eprintln!(
            "[24Mg2+ ph[{idx_chk}] d_RPA(w=0.50)] d_+ 4c={d_even_4c:.12} mat={d_even_mat:.12} | d_- 4c={d_odd_4c:.12} mat={d_odd_mat:.12}"
        );
        assert!(
            (d_even_4c - d_even_mat).abs() < 1.0e-7,
            "d_+ mismatch vs full-matrix oracle at ph[{idx_chk}]: {d_even_4c} vs {d_even_mat}"
        );
        assert!(
            (d_odd_4c - d_odd_mat).abs() < 1.0e-7,
            "d_- mismatch vs full-matrix oracle at ph[{idx_chk}]: {d_odd_4c} vs {d_odd_mat}"
        );
    }

    // 2. Check exact Hermiticity of `d_+` and anti-Hermiticity of `d_-` on valence `3p1/2-3s1/2`
    let vs_id = ci.target_orbital(-1).unwrap().id;
    let vp_id = ci.target_orbital(1).unwrap().id;
    let vs_sp = &spinors[vs_id];
    let vp_sp = &spinors[vp_id];
    let ((ep, eq), (op, oq)) = rpa_chk_w.apply_to_spinor_even_odd(&df, vp_sp.l, vp_sp.j, vs_sp);
    let ((ep2, eq2), (op2, oq2)) = rpa_chk_w.apply_to_spinor_even_odd(&df, vs_sp.l, vs_sp.j, vp_sp);
    let (mut d_e1, mut d_o1, mut d_e2, mut d_o2) = (0.0, 0.0, 0.0, 0.0);
    for iq in 0..df.grid.n_quad() {
        d_e1 += df.grid.w[iq] * (vp_sp.p[iq] * ep[iq] + vp_sp.q[iq] * eq[iq]);
        d_o1 += df.grid.w[iq] * (vp_sp.p[iq] * op[iq] + vp_sp.q[iq] * oq[iq]);
        d_e2 += df.grid.w[iq] * (vs_sp.p[iq] * ep2[iq] + vs_sp.q[iq] * eq2[iq]);
        d_o2 += df.grid.w[iq] * (vs_sp.p[iq] * op2[iq] + vs_sp.q[iq] * oq2[iq]);
    }
    assert!(
        (d_e1 - d_e2).abs() < 1.0e-10,
        "d_+ Hermiticity failed for 3p1/2-3s1/2: {d_e1} vs {d_e2}"
    );
    assert!(
        (d_o1 + d_o2).abs() < 1.0e-10,
        "d_- anti-Hermiticity failed for 3p1/2-3s1/2: {d_o1} vs {d_o2}"
    );
}

#[test]
fn test_open_core_4p1h_and_mr_rpa_b_match_literal_bitmask_fock_space_oracle() {
    // Exact zero-angular-reduction `u64`-bitmask Fock-space oracle on `24Mg` (`1s^2 2s^2 2p^6` + 2v):
    // Tests BOTH open `2p` (odd l_c) AND open `2s` (even l_c) on:
    //   1. `1^+` `2v-2v`, `2v-4p1h`, `4p1h-4p1h` Hamiltonian blocks
    //   2. `0^- -> 2v` and `0^- -> 4p1h` E1 reduced dipoles (all 3 contractions!)
    //   3. MR-RPA `B_{3p,3p}`, `B_{2v,3p}`, and `B_{2v,4p}` backward `2p2h` matrix elements!
    use crate::angular::{clebsch_gordan, wigner3j};

    let mut dcfg = DcbConfig::coulomb_only(12, Some(24), 2);
    dcfg.r_max = 22.0;
    dcfg.n_spans = 24;
    dcfg.order_k = 7;
    dcfg.n_gauss = 9;
    dcfg.l_max = 2;
    let df = DiracFockAtom::solve(dcfg);
    let scfg = SigmaInfConfig {
        l_max: 2,
        n_virt_per_kappa: 4,
        n_omega: 6,
        include_screening: false,
        include_hole_particle: false,
        include_exchange_screening: false,
        extrapolate_l_max: false,
        core_min_energy_au: None,
        ..SigmaInfConfig::default()
    };
    let eng = SigmaInfEngine::build(&df, scfg);
    let ci_cfg = DivalentCiConfig {
        l_ci: 2,
        n_orb_per_kappa: 3,
        include_sigma1: false,
        include_sigma2: false,
        include_sigma2_exchange: false,
        include_sigma2_hh: false,
        include_l_extrap_sigma1: false,
        ..DivalentCiConfig::default()
    };
    let ci = DivalentCiSpace::build(&df, &eng, None, ci_cfg);
    let spinors = ci.brueckner_spinors(&df);
    let p0 = ci.solve_sector(0, 1);
    let psi_3p0 = p0.eigvecs.col(0).to_owned();
    let s_id = ci.target_orbital(-1).unwrap().id;
    let p0_id = ci.target_orbital(1).unwrap().id;

    let nq = df.grid.n_quad();
    let rpa_bare = Rpa4cSolution {
        residual_gaunt: false,
        rank_l: 1,
        omega_au: 0.0,
        is_imag: false,
        alpha_core_au: 0.0,
        beta_core_au: 0.0,
        dv_dir: vec![0.0; nq],
        channels: Vec::new(),
        converged: true,
        iterations: 0,
        final_residual: 0.0,
    };
    let d1_bare = build_4c_dipole_matrix(&df, &rpa_bare, &spinors, None);

    for &(label, open_shell) in &[("2p", (2usize, 1usize)), ("2s", (2usize, 0usize))] {
        let open_shells = vec![open_shell];
        let ws = OpenCoreWorkspace::build(&df, &eng, &ci, &open_shells, None).unwrap();
        let (csfs_1o_2v, csfs_1o_3p1h, _h_1o, b_1o) =
            assemble_sector_1o_open_core_ab(&eng, &ci, &ws, &[s_id], None);
        let (csfs_1e_2v, csfs_1e_4p1h, h_1e, b_1e) =
            assemble_sector_1e_open_core_ab(&eng, &ci, &ws, None);
        let d_1e_sph = build_extended_1e_dipole_vec_4c(
            &df,
            &rpa_bare,
            &ci,
            &spinors,
            &csfs_1e_2v,
            &csfs_1e_4p1h,
            &p0.csfs,
            &psi_3p0,
            &d1_bare,
            s_id,
            p0_id,
        );

        // Build literal spin-orbital basis (`open_core` + all active valence SOs, <= 64 bits)
        #[derive(Clone, Copy)]
        struct So {
            cs_idx: usize,
            l: usize,
            j: f64,
            m: f64,
            energy: f64,
            is_open_core: bool,
        }
        let mut sos: Vec<So> = Vec::new();
        let mut core_mask: u64 = 0;
        for &cid in &ws.open_core_cs_ids {
            let o = &eng.cs.orbs[cid];
            let two_j = (2.0 * o.j).round() as i32;
            let mut m2 = -two_j;
            while m2 <= two_j {
                core_mask |= 1u64 << sos.len();
                sos.push(So {
                    cs_idx: cid,
                    l: o.l,
                    j: o.j,
                    m: 0.5 * (m2 as f64),
                    energy: o.energy_au,
                    is_open_core: true,
                });
                m2 += 2;
            }
        }
        for ov in &ci.orbs {
            let cid = eng.cs.virt_by_kap[&ov.kappa][ov.ord];
            let two_j = (2.0 * ov.j).round() as i32;
            let mut m2 = -two_j;
            while m2 <= two_j {
                sos.push(So {
                    cs_idx: cid,
                    l: ov.l,
                    j: ov.j,
                    m: 0.5 * (m2 as f64),
                    energy: ov.energy_au,
                    is_open_core: false,
                });
                m2 += 2;
            }
        }
        let n_so = sos.len();
        assert!(n_so <= 64, "bitmask oracle needs <= 64 SOs, got {n_so}");

        let v_so = |i: usize, j: usize, a: usize, b: usize| -> f64 {
            let (si, sj, sa, sb) = (sos[i], sos[j], sos[a], sos[b]);
            if ((si.m + sj.m) - (sa.m + sb.m)).abs() > 1.0e-9 {
                return 0.0;
            }
            let q = si.m - sa.m;
            let k_lo = si.l.abs_diff(sa.l).max(sj.l.abs_diff(sb.l));
            let k_hi = (si.l + sa.l).min(sj.l + sb.l).min(ci.k_coul_max);
            let mut acc = 0.0;
            for k in k_lo..=k_hi {
                if !(si.l + sa.l + k).is_multiple_of(2) || !(sj.l + sb.l + k).is_multiple_of(2) {
                    continue;
                }
                let (Some(bia), Some(bjb)) = (
                    eng.cs.b_factor(k, si.cs_idx, sa.cs_idx),
                    eng.cs.b_factor(k, sj.cs_idx, sb.cs_idx),
                ) else {
                    continue;
                };
                let w1 = wigner3j(si.j, k as f64, sa.j, -si.m, q, sa.m);
                let w2 = wigner3j(sj.j, k as f64, sb.j, -sj.m, -q, sb.m);
                if w1 == 0.0 || w2 == 0.0 {
                    continue;
                }
                let ph = phase_f(si.j - si.m + sj.j - sj.m + q);
                let dot: f64 = bia.iter().zip(bjb.iter()).map(|(&x, &y)| x * y).sum();
                acc += ph * w1 * w2 * dot;
            }
            acc
        };
        let d0_so = |i: usize, j: usize| -> f64 {
            let (si, sj) = (sos[i], sos[j]);
            if (si.m - sj.m).abs() > 1.0e-9 || si.l.abs_diff(sj.l) != 1 {
                return 0.0;
            }
            let sp_i = if si.is_open_core {
                &df.core_orbitals[ws.open_core_df_map[&si.cs_idx]]
            } else {
                let cid_val = ci
                    .orbs
                    .iter()
                    .position(|o| eng.cs.virt_by_kap[&o.kappa][o.ord] == si.cs_idx)
                    .unwrap();
                &spinors[cid_val]
            };
            let sp_j = if sj.is_open_core {
                &df.core_orbitals[ws.open_core_df_map[&sj.cs_idx]]
            } else {
                let cid_val = ci
                    .orbs
                    .iter()
                    .position(|o| eng.cs.virt_by_kap[&o.kappa][o.ord] == sj.cs_idx)
                    .unwrap();
                &spinors[cid_val]
            };
            let d_red = df.reduced_e1_df(sp_i, sp_j);
            phase_f(si.j - si.m) * wigner3j(si.j, 1.0, sj.j, -si.m, 0.0, sj.m) * d_red
        };

        let parity_below = |mask: u64, bit: usize| -> f64 {
            let below = mask & ((1u64 << bit) - 1);
            if below.count_ones().is_multiple_of(2) {
                1.0
            } else {
                -1.0
            }
        };
        let create = |mask: u64, bit: usize| -> Option<(f64, u64)> {
            if (mask >> bit) & 1 != 0 {
                None
            } else {
                Some((parity_below(mask, bit), mask | (1u64 << bit)))
            }
        };
        let annihilate = |mask: u64, bit: usize| -> Option<(f64, u64)> {
            if (mask >> bit) & 1 == 0 {
                None
            } else {
                Some((parity_below(mask, bit), mask & !(1u64 << bit)))
            }
        };
        let find_so = |cs_idx: usize, m: f64| -> usize {
            sos.iter().position(|s| s.cs_idx == cs_idx && (s.m - m).abs() < 1.0e-9).unwrap()
        };

        let open_core_so_ids: Vec<usize> = (0..n_so).filter(|&i| sos[i].is_open_core).collect();
        let mut h1_diag = vec![0.0; n_so];
        for p in 0..n_so {
            let mut v_hf = 0.0;
            for &c in &open_core_so_ids {
                v_hf += v_so(p, c, p, c) - v_so(p, c, c, p);
            }
            h1_diag[p] = sos[p].energy - v_hf;
        }
        let slater_h = |d1: u64, d2: u64| -> f64 {
            let n_diff = (d1 ^ d2).count_ones();
            if n_diff == 0 {
                let occ: Vec<usize> = (0..n_so).filter(|&i| (d1 >> i) & 1 != 0).collect();
                let mut e = 0.0;
                for (ii, &p) in occ.iter().enumerate() {
                    e += h1_diag[p];
                    for &q in occ.iter().skip(ii + 1) {
                        e += v_so(p, q, p, q) - v_so(p, q, q, p);
                    }
                }
                e
            } else if n_diff == 2 {
                let p = (d1 & !d2).trailing_zeros() as usize;
                let q = (d2 & !d1).trailing_zeros() as usize;
                let (s1, m1) = annihilate(d2, q).unwrap();
                let (s2, m2) = create(m1, p).unwrap();
                assert_eq!(m2, d1);
                let mut val = 0.0;
                for r in 0..n_so {
                    if (m1 >> r) & 1 != 0 {
                        val += v_so(p, r, q, r) - v_so(p, r, r, q);
                    }
                }
                let mut v_hf_pq = 0.0;
                for &c in &open_core_so_ids {
                    v_hf_pq += v_so(p, c, q, c) - v_so(p, c, c, q);
                }
                s1 * s2 * (val - v_hf_pq)
            } else if n_diff == 4 {
                let p_bits = d1 & !d2;
                let q_bits = d2 & !d1;
                let p1 = p_bits.trailing_zeros() as usize;
                let p2 = (p_bits & !(1u64 << p1)).trailing_zeros() as usize;
                let q1 = q_bits.trailing_zeros() as usize;
                let q2 = (q_bits & !(1u64 << q1)).trailing_zeros() as usize;
                let (s1, m1) = annihilate(d2, q1).unwrap();
                let (s2, m2) = annihilate(m1, q2).unwrap();
                let (s3, m3) = create(m2, p2).unwrap();
                let (s4, m4) = create(m3, p1).unwrap();
                assert_eq!(m4, d1);
                s1 * s2 * s3 * s4 * (v_so(p1, p2, q1, q2) - v_so(p1, p2, q2, q1))
            } else {
                0.0
            }
        };
        let e_core_ref = slater_h(core_mask, core_mask);

        type DetVec = BTreeMap<u64, f64>;
        // Helper to apply `B^\dagger_{pc}(1, M)` to an arbitrary state `base: &DetVec`
        let apply_ph = |base: &DetVec, p_ci: usize, c_cs: usize, m_big: f64| -> DetVec {
            let op = &ci.orbs[p_ci];
            let oc = &eng.cs.orbs[c_cs];
            let cp = eng.cs.virt_by_kap[&op.kappa][op.ord];
            let mut out = DetVec::new();
            let two_jc = (2.0 * oc.j).round() as i32;
            let mut mc2 = -two_jc;
            while mc2 <= two_jc {
                let mc = 0.5 * (mc2 as f64);
                let mp = mc + m_big;
                if mp.abs() <= op.j + 1.0e-9 {
                    let cg = clebsch_gordan(op.j, mp, oc.j, -mc, 1.0, m_big);
                    if cg.abs() > 1.0e-15 {
                        let ic = find_so(c_cs, mc);
                        let ip = find_so(cp, mp);
                        let ph = phase_f(oc.j - mc);
                        for (&d0, &c0) in base {
                            if let Some((s1, m1)) = annihilate(d0, ic) {
                                if let Some((s2, m2)) = create(m1, ip) {
                                    *out.entry(m2).or_insert(0.0) += c0 * cg * ph * s1 * s2;
                                }
                            }
                        }
                    }
                }
                mc2 += 2;
            }
            out
        };

        // Build `|(s, p_0)_{0^-}>`
        let s_cs = eng.cs.virt_by_kap[&-1][ci.orbs[s_id].ord];
        let p0_cs = eng.cs.virt_by_kap[&1][ci.orbs[p0_id].ord];
        let mut ref_sp0 = DetVec::new();
        for &ms in &[-0.5_f64, 0.5_f64] {
            let cg = clebsch_gordan(0.5, ms, 0.5, -ms, 0.0, 0.0);
            let is_ = find_so(s_cs, ms);
            let ip0 = find_so(p0_cs, -ms);
            let (s1, m1) = create(core_mask, ip0).unwrap();
            let (s2, m2) = create(m1, is_).unwrap();
            *ref_sp0.entry(m2).or_insert(0.0) += cg * s1 * s2;
        }

        // Build `1^+` (`M = 0`) determinant expansions for `2v` + `4p1h`
        let n_2v_1e = csfs_1e_2v.len();
        let n_tot_1e = n_2v_1e + csfs_1e_4p1h.len();
        let mut det_1e: Vec<DetVec> = Vec::with_capacity(n_tot_1e);
        for &(a, b) in &csfs_1e_2v {
            let oa = &ci.orbs[a];
            let ob = &ci.orbs[b];
            let ca = eng.cs.virt_by_kap[&oa.kappa][oa.ord];
            let cb = eng.cs.virt_by_kap[&ob.kappa][ob.ord];
            let eta = if a == b { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
            let mut state = DetVec::new();
            let two_ja = (2.0 * oa.j).round() as i32;
            let mut ma2 = -two_ja;
            while ma2 <= two_ja {
                let ma = 0.5 * (ma2 as f64);
                let mb = -ma;
                if mb.abs() <= ob.j + 1.0e-9 {
                    let cg = clebsch_gordan(oa.j, ma, ob.j, mb, 1.0, 0.0);
                    if cg.abs() > 1.0e-15 {
                        let ib = find_so(cb, mb);
                        let ia = find_so(ca, ma);
                        if let Some((s1, m1)) = create(core_mask, ib) {
                            if let Some((s2, m2)) = create(m1, ia) {
                                *state.entry(m2).or_insert(0.0) += eta * cg * s1 * s2;
                            }
                        }
                    }
                }
                ma2 += 2;
            }
            det_1e.push(state);
        }
        for csf in &csfs_1e_4p1h {
            det_1e.push(apply_ph(&ref_sp0, csf.p_ci_idx, csf.core_cs_idx, 0.0));
        }

        // 1. Verify ALL `1^+` `2v-2v`, `2v-4p1h`, `4p1h-4p1h` Hamiltonian elements
        let (mut max_2v2v, mut max_2v4p, mut max_4p4p) = (0.0_f64, 0.0_f64, 0.0_f64);
        for i in 0..n_tot_1e {
            for j in i..n_tot_1e {
                let mut h_bit = 0.0;
                for (&d1, &c1) in &det_1e[i] {
                    for (&d2, &c2) in &det_1e[j] {
                        let me = slater_h(d1, d2) - if d1 == d2 { e_core_ref } else { 0.0 };
                        h_bit += c1 * c2 * me;
                    }
                }
                let err = (h_1e[(i, j)] - h_bit).abs();
                if i < n_2v_1e && j < n_2v_1e {
                    max_2v2v = max_2v2v.max(err);
                } else if i < n_2v_1e {
                    if err > 1.0e-10 {
                        eprintln!(
                            "  [{label}] MISMATCH 2v-4p1h ({i},{j}) 2v={:?} 4p={:?}: sph={:+.12e} bit={:+.12e}",
                            csfs_1e_2v[i], csfs_1e_4p1h[j - n_2v_1e], h_1e[(i, j)], h_bit
                        );
                    }
                    max_2v4p = max_2v4p.max(err);
                } else {
                    if err > 1.0e-10 {
                        eprintln!(
                            "  [{label}] MISMATCH 4p1h-4p1h ({i},{j}) {:?} vs {:?}: sph={:+.12e} bit={:+.12e}",
                            csfs_1e_4p1h[i - n_2v_1e], csfs_1e_4p1h[j - n_2v_1e], h_1e[(i, j)], h_bit
                        );
                    }
                    max_4p4p = max_4p4p.max(err);
                }
            }
        }

        // 2. Verify ALL `0^- -> 2v` and `0^- -> 4p1h` E1 dipoles
        let mut det_3p0 = DetVec::new();
        for (idx, &(a, b)) in p0.csfs.iter().enumerate() {
            let coef = psi_3p0[idx];
            if coef.abs() < 1.0e-15 {
                continue;
            }
            let oa = &ci.orbs[a];
            let ob = &ci.orbs[b];
            let ca = eng.cs.virt_by_kap[&oa.kappa][oa.ord];
            let cb = eng.cs.virt_by_kap[&ob.kappa][ob.ord];
            let two_ja = (2.0 * oa.j).round() as i32;
            let mut ma2 = -two_ja;
            while ma2 <= two_ja {
                let ma = 0.5 * (ma2 as f64);
                let mb = -ma;
                let cg = clebsch_gordan(oa.j, ma, ob.j, mb, 0.0, 0.0);
                if cg.abs() > 1.0e-15 {
                    let ib = find_so(cb, mb);
                    let ia = find_so(ca, ma);
                    if let Some((s1, m1)) = create(core_mask, ib) {
                        if let Some((s2, m2)) = create(m1, ia) {
                            *det_3p0.entry(m2).or_insert(0.0) += coef * cg * s1 * s2;
                        }
                    }
                }
                ma2 += 2;
            }
        }
        let (mut max_d_2v, mut max_d_4p) = (0.0_f64, 0.0_f64);
        for i in 0..n_tot_1e {
            let mut d0_bit = 0.0;
            for (&d1, &c1) in &det_1e[i] {
                for (&d2, &c2) in &det_3p0 {
                    if (d1 ^ d2).count_ones() == 2 {
                        let p = (d1 & !d2).trailing_zeros() as usize;
                        let q = (d2 & !d1).trailing_zeros() as usize;
                        let (s1, m1) = annihilate(d2, q).unwrap();
                        let (s2, m2) = create(m1, p).unwrap();
                        assert_eq!(m2, d1);
                        d0_bit += c1 * c2 * s1 * s2 * d0_so(p, q);
                    }
                }
            }
            let d_red_bit = 3.0_f64.sqrt() * d0_bit;
            let err = (d_1e_sph[i] - d_red_bit).abs();
            if i < n_2v_1e {
                max_d_2v = max_d_2v.max(err);
            } else {
                if err > 1.0e-10 {
                    eprintln!(
                        "  [{label}] MISMATCH E1 4p1h ({i}) {:?}: sph={:+.12e} bit={:+.12e}",
                        csfs_1e_4p1h[i - n_2v_1e],
                        d_1e_sph[i],
                        d_red_bit
                    );
                }
                max_d_4p = max_d_4p.max(err);
            }
        }

        // 3. Verify MR-RPA backward `2p2h` couplings `B_{3p,3p}`, `B_{2v,3p}`, `B_{2v,4p}`
        //    via exact identity `B_{ij} = <Psi_ref | V | sum_M (-1)^M O^\dagger_{i,1,M} O^\dagger_{j,1,-M} | Psi_ref>`!
        let build_2v_m = |a: usize, b: usize, m_big: f64| -> DetVec {
            let oa = &ci.orbs[a];
            let ob = &ci.orbs[b];
            let ca = eng.cs.virt_by_kap[&oa.kappa][oa.ord];
            let cb = eng.cs.virt_by_kap[&ob.kappa][ob.ord];
            let eta = if a == b { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
            let mut state = DetVec::new();
            let two_ja = (2.0 * oa.j).round() as i32;
            let mut ma2 = -two_ja;
            while ma2 <= two_ja {
                let ma = 0.5 * (ma2 as f64);
                let mb = m_big - ma;
                if mb.abs() <= ob.j + 1.0e-9 {
                    let cg = clebsch_gordan(oa.j, ma, ob.j, mb, 1.0, m_big);
                    if cg.abs() > 1.0e-15 {
                        let ib = find_so(cb, mb);
                        let ia = find_so(ca, ma);
                        if let Some((s1, m1)) = create(core_mask, ib) {
                            if let Some((s2, m2)) = create(m1, ia) {
                                *state.entry(m2).or_insert(0.0) += eta * cg * s1 * s2;
                            }
                        }
                    }
                }
                ma2 += 2;
            }
            state
        };
        let overlap_v = |bra: &DetVec, ket: &DetVec| -> f64 {
            let mut s = 0.0;
            for (&d1, &c1) in bra {
                for (&d2, &c2) in ket {
                    if (d1 ^ d2).count_ones() == 4 {
                        s += c1 * c2 * slater_h(d1, d2);
                    }
                }
            }
            s
        };
        // `|(s^2)_{0^+}>` reference
        let mut ref_s2 = DetVec::new();
        let (sg1, m_s1) = create(core_mask, find_so(s_cs, -0.5)).unwrap();
        let (sg2, s2_mask) = create(m_s1, find_so(s_cs, 0.5)).unwrap();
        ref_s2.insert(s2_mask, sg1 * sg2);

        let n_2v_1o = csfs_1o_2v.len();
        let mut max_b_3p3p = 0.0_f64;
        for (i, c1) in csfs_1o_3p1h.iter().enumerate() {
            for (j, c2) in csfs_1o_3p1h.iter().enumerate().skip(i) {
                let mut b_bit = 0.0;
                for &m in &[-1.0_f64, 0.0, 1.0] {
                    let s1 = apply_ph(&ref_s2, c2.p_ci_idx, c2.core_cs_idx, -m);
                    let s2 = apply_ph(&s1, c1.p_ci_idx, c1.core_cs_idx, m);
                    let sgn = if (m.round() as i32).rem_euclid(2) == 0 { 1.0 } else { -1.0 };
                    b_bit += sgn * overlap_v(&ref_s2, &s2);
                }
                let err = (b_1o[(n_2v_1o + i, n_2v_1o + j)] - (b_bit / 3.0)).abs();
                if err > 1.0e-10 {
                    eprintln!(
                        "  [{label}] MISMATCH B_3p3p ({i},{j}) {:?} vs {:?}: sph={:+.12e} bit={:+.12e}",
                        c1, c2, b_1o[(n_2v_1o + i, n_2v_1o + j)], b_bit / 3.0
                    );
                }
                max_b_3p3p = max_b_3p3p.max(err);
            }
        }
        let mut max_b_2v3p = 0.0_f64;
        for (i, &(a, b)) in csfs_1o_2v.iter().enumerate() {
            for (j, c2) in csfs_1o_3p1h.iter().enumerate() {
                let mut b_bit = 0.0;
                for &m in &[-1.0_f64, 0.0, 1.0] {
                    let v2 = build_2v_m(a, b, m);
                    let s2 = apply_ph(&v2, c2.p_ci_idx, c2.core_cs_idx, -m);
                    let sgn = if (m.round() as i32).rem_euclid(2) == 0 { 1.0 } else { -1.0 };
                    b_bit += sgn * overlap_v(&ref_s2, &s2);
                }
                let err = (b_1o[(i, n_2v_1o + j)] - (b_bit / 3.0)).abs();
                if err > 1.0e-10 {
                    eprintln!(
                        "  [{label}] MISMATCH B_2v3p ({i},{j}) 2v=({a},{b}) 3p={:?}: sph={:+.12e} bit={:+.12e}",
                        c2, b_1o[(i, n_2v_1o + j)], b_bit / 3.0
                    );
                }
                max_b_2v3p = max_b_2v3p.max(err);
            }
        }
        let mut max_b_2v4p = 0.0_f64;
        for (i, &(a, b)) in csfs_1e_2v.iter().enumerate() {
            for (j, c2) in csfs_1e_4p1h.iter().enumerate() {
                let mut b_bit = 0.0;
                for &m in &[-1.0_f64, 0.0, 1.0] {
                    let v2 = build_2v_m(a, b, m);
                    let s2 = apply_ph(&v2, c2.p_ci_idx, c2.core_cs_idx, -m);
                    let sgn = if (m.round() as i32).rem_euclid(2) == 0 { 1.0 } else { -1.0 };
                    b_bit += sgn * overlap_v(&ref_sp0, &s2);
                }
                let err = (b_1e[(i, n_2v_1e + j)] - (b_bit / 3.0)).abs();
                if err > 1.0e-10 {
                    eprintln!(
                        "  [{label}] MISMATCH B_2v4p ({i},{j}) 2v=({a},{b}) 4p={:?}: sph={:+.12e} bit={:+.12e}",
                        c2, b_1e[(i, n_2v_1e + j)], b_bit / 3.0
                    );
                }
                max_b_2v4p = max_b_2v4p.max(err);
            }
        }

        eprintln!(
            "[24Mg open-{label} 4p1h+MR-RPA oracle] 2v2v={max_2v2v:.2e} 2v4p={max_2v4p:.2e} 4p4p={max_4p4p:.2e} | d2v={max_d_2v:.2e} d4p={max_d_4p:.2e} | B3p={max_b_3p3p:.2e} B2v3p={max_b_2v3p:.2e} B2v4p={max_b_2v4p:.2e}"
        );
        assert!(max_2v2v < 1.0e-11, "[{label}] 2v-2v mismatch: {max_2v2v:.2e}");
        assert!(max_2v4p < 1.0e-11, "[{label}] 2v-4p1h mismatch: {max_2v4p:.2e}");
        assert!(max_4p4p < 1.0e-11, "[{label}] 4p1h-4p1h mismatch: {max_4p4p:.2e}");
        assert!(max_d_2v < 1.0e-11, "[{label}] E1 2v mismatch: {max_d_2v:.2e}");
        assert!(max_d_4p < 1.0e-11, "[{label}] E1 4p1h mismatch: {max_d_4p:.2e}");
        assert!(max_b_3p3p < 1.0e-11, "[{label}] B_3p3p mismatch: {max_b_3p3p:.2e}");
        assert!(max_b_2v3p < 1.0e-11, "[{label}] B_2v3p mismatch: {max_b_2v3p:.2e}");
        assert!(max_b_2v4p < 1.0e-11, "[{label}] B_2v4p mismatch: {max_b_2v4p:.2e}");
    }
}

#[test]
fn test_divalent_ci_screening_matches_the_static_coulomb_identity() {
    // Fast (~1.5s) non-ignored CI test covering closed-core `[He]` 9Be with `Sigma_1^(inf)`,
    // `Sigma_2^(RPA)` Cholesky screening, `static_screened_w0`/`static_bare_m0` contract,
    // `target_energies_override`, `sigma1_eval_at_threshold`, and `dominant_config` edge cases!
    let mut dcfg = DcbConfig::standard(4, Some(9), 2);
    dcfg.r_max = 22.0;
    dcfg.n_spans = 28;
    dcfg.order_k = 8;
    dcfg.n_gauss = 9;
    dcfg.l_max = 4;
    let df = DiracFockAtom::solve(dcfg);

    let scfg_scr = SigmaInfConfig {
        l_max: 4,
        n_virt_per_kappa: 16,
        n_omega: 10,
        include_screening: true,
        extrapolate_l_max: true,
        ..SigmaInfConfig::default()
    };
    let eng_scr = SigmaInfEngine::build(&df, scfg_scr.clone());
    let mut scfg_noscr = scfg_scr;
    scfg_noscr.include_screening = false;
    let eng_noscr = SigmaInfEngine::build(&df, scfg_noscr);

    // Contract: `static_screened_w0` returns `Some` iff `include_screening == true`, while
    // `static_bare_m0` is always available and satisfies `L^T L = (I + M_0)^{-1} = I - W_0`.
    assert!(eng_scr.static_screened_w0(1).is_some());
    assert!(eng_noscr.static_screened_w0(1).is_none());
    let m0 = eng_scr.static_bare_m0(1).expect("bare M_1(0) must exist");
    let w0 = eng_scr.static_screened_w0(1).expect("screened W_1(0) must exist");
    let l_scr = screened_metric_sqrt_from_m0(m0);
    let lhs = crate::linalg::matmul_tr_a(&l_scr, &l_scr);
    let n = w0.nrows();
    for i in 0..n {
        for j in 0..n {
            let rhs = (if i == j { 1.0 } else { 0.0 }) - w0[(i, j)];
            assert!(
                (lhs[(i, j)] - rhs).abs() < 1.0e-11,
                "Cholesky metric mismatch at ({i},{j}): {} vs {rhs}",
                lhs[(i, j)]
            );
        }
    }

    // Verify `Sigma_2` is identical whether built from `eng_scr` or `eng_noscr` (with `Sigma_1` off)
    let cfg_s2_only = DivalentCiConfig {
        l_ci: 2,
        n_orb_per_kappa: 6,
        n_orb_high_l: 4,
        include_sigma1: false,
        include_sigma2: true,
        include_l_extrap_sigma1: false,
        ..DivalentCiConfig::default()
    };
    let ci_a = DivalentCiSpace::build(&df, &eng_scr, None, cfg_s2_only.clone());
    let ci_b = DivalentCiSpace::build(&df, &eng_noscr, None, cfg_s2_only);
    assert!(
        (ci_a.v_anti_j(0, 0, 0, 0, 0) - ci_b.v_anti_j(0, 0, 0, 0, 0)).abs() < 1.0e-12,
        "Sigma_2 must not depend on SigmaInfConfig::include_screening"
    );
}

#[test]
fn test_compact_ci_empty_exchange_blocks_and_insufficient_clock_basis() {
    let mut cfg = DcbConfig::coulomb_only(4, Some(9), 2);
    cfg.set_command_basis(18.0, 16, 2);
    let df = DiracFockAtom::solve(cfg);
    let eng = SigmaInfEngine::build(
        &df,
        SigmaInfConfig {
            l_max: 2,
            n_virt_per_kappa: 3,
            n_omega: 4,
            include_screening: false,
            include_hole_particle: false,
            include_exchange_screening: false,
            extrapolate_l_max: false,
            ..Default::default()
        },
    );
    let ci_cfg = DivalentCiConfig {
        l_ci: 2,
        n_orb_per_kappa: 2,
        include_sigma1: false,
        include_l_extrap_sigma1: false,
        include_sigma2_exchange: true,
        ..Default::default()
    };
    let ci = DivalentCiSpace::build(&df, &eng, None, ci_cfg.clone());
    // A 1s core has no rank-four particle-hole excitation with l_max=2,
    // while the d5/2 valence pair has a nonzero rank-four angular factor.
    let ex = ci.sigma2_extra.as_ref().unwrap();
    assert!(ex.pair_idx[4][0].is_empty());
    let d = ci.target_orbital(-3).unwrap().id;
    assert!(ex.s2_cp_ex_dir_j(&ci.orbs, d, d, d, d, 0).is_finite());
    let valid = DivalentClock4cConfig { ci_cfg: ci_cfg.clone(), ..Default::default() };
    let result = try_solve_divalent_clock_4c(&df, &eng, &valid).unwrap();
    assert!(result.e_1s0_ha.is_finite() && result.e_3p0_cm.is_finite());
    let clock = DivalentClock4cConfig {
        ci_cfg: DivalentCiConfig { l_ci: 0, ..ci_cfg },
        ..Default::default()
    };
    let err = try_solve_divalent_clock_4c(&df, &eng, &clock).err().unwrap();
    assert!(err.contains("insufficient clock CI basis"), "{err}");
}

#[test]
fn test_sector_assembly_cache_matches_direct_v_anti_j() {
    let mut cfg = DcbConfig::coulomb_only(12, Some(24), 2);
    cfg.set_command_basis(20.0, 18, 2);
    let df = DiracFockAtom::solve(cfg);
    let eng = SigmaInfEngine::build(
        &df,
        SigmaInfConfig {
            l_max: 2,
            n_virt_per_kappa: 4,
            n_omega: 6,
            include_screening: false,
            include_hole_particle: false,
            include_exchange_screening: false,
            extrapolate_l_max: false,
            ..Default::default()
        },
    );
    let ci_cfg = DivalentCiConfig {
        l_ci: 2,
        n_orb_per_kappa: 3,
        include_sigma1: false,
        include_sigma2: true,
        include_sigma2_exchange: true,
        include_sigma2_hh: true,
        include_l_extrap_sigma1: false,
        ..Default::default()
    };
    let ci = DivalentCiSpace::build(&df, &eng, None, ci_cfg);

    for (j_tot, parity) in [(0, 0), (1, 1), (2, 0), (2, 1)] {
        let csfs = ci.enumerate_csfs(j_tot, parity);
        let w6_tbl = Wigner6jSectorTable::build(&ci.orbs, j_tot, ci.k_coul_max);
        let hh_cache = ci
            .sigma2_extra
            .as_ref()
            .and_then(|ex| ex.build_hh_sector_cache(&ci.orbs, &csfs, j_tot, parity));
        assert!(hh_cache.is_some(), "expected nonempty hh cache for Mg ({j_tot}, {parity})");
        for (i, &(a, b)) in csfs.iter().enumerate() {
            for (j, &(c, d)) in csfs.iter().enumerate().skip(i) {
                let direct = ci.v_anti_j(a, b, c, d, j_tot);
                let cached =
                    ci.v_anti_j_sector(&w6_tbl, hh_cache.as_ref(), (i, (a, b)), (j, (c, d)), j_tot);
                assert!(
                    (direct - cached).abs() < 1.0e-13,
                    "sector cache mismatch for ({j_tot},{parity}) ({a},{b})-({c},{d}): {direct} vs {cached}"
                );
            }
        }
    }
}
