//! Exact bitmask Slater-determinant oracle tests for `DEA-EOM-CCSD` (`2p + 3p1h`) Hamiltonian
//! and reduced one-body tensor operators (`E1`, `M1`, `E2`) on `Be^{2+}` (`1s^2` core -> 4-electron
//! neutral `Be` states).

use super::*;
use crate::dcb::cc::dea::{DeaHamiltonian, DeaTransitionDensity, DressedDeaOperator};
use crate::dcb::hyperfine::{
    reduced_e2_hfs_matrix, reduced_m1_matrix, reduced_m1_on_orbs, UniformBall,
};
use crate::dcb::multipole::{
    reduced_e2_matrix, reduced_magnetic_dipole_matrix, reduced_magnetic_dipole_on_orbs,
};
use crate::dcb::slater_oracle::act;

fn dea_fixture(
    z: u32,
    mass: u32,
    l_max: usize,
    n_virt_per_kappa: usize,
    core_min_energy_au: Option<f64>,
) -> (DiracFockAtom, CoulombSpace, CcsdCore) {
    let mut radial = DcbConfig::coulomb_only(z, Some(mass), 2);
    radial.n_spans = 18;
    radial.r_max = 26.0;
    radial.l_max = l_max;
    let df = DiracFockAtom::solve(radial);
    assert!(df.scf_converged);
    let cfg = LccsdConfig {
        breit_mode: Default::default(),
        l_max,
        n_virt_per_kappa,
        k_max: 2 * l_max,
        kernel_rank_tol: 1e-13,
        max_iters: 160,
        tol: 5e-15,
        mixing: 0.55,
        core_min_energy_au,
        ..Default::default()
    };
    let cs = CoulombSpace::build(&df, &cfg);
    let cc = solve_ccsd_core(&cs, &cfg);
    assert!(cc.core.final_residual <= cfg.tol);
    (df, cs, cc)
}

/// Build the orthonormal coupling matrix `U[det_row, dea_col]` expanding every `2p` and `3p1h`
/// basis state of `sec` at projection `M = m2 / 2` in sorted `(N_core + 2)`-electron determinants.
fn dea_columns_at(o: &Oracle, dets: &[u32], sec: &DeaHamiltonian<'_>, m2: i32) -> Mat<f64> {
    let np = sec.pairs.len();
    let mut u = Mat::zeros(dets.len(), sec.dimension());
    let jf = sec.j_tot as f64;
    let m_tot = 0.5 * f64::from(m2);
    let half = |x: i32| 0.5 * f64::from(x);

    // 1. `2p` columns `|(a b)_J M>`
    for (col, p) in sec.pairs.iter().enumerate() {
        for (idx, &a) in o.virtuals.iter().enumerate() {
            let pa = o.orbitals[a];
            if pa.radial != p.a {
                continue;
            }
            for &b in &o.virtuals[idx + 1..] {
                let pb = o.orbitals[b];
                if pb.radial != p.b || pa.m2 + pb.m2 != m2 {
                    continue;
                }
                let (det, sgn) = act(o.reference, [(b, true), (a, true)]).unwrap();
                let norm = if p.a == p.b { std::f64::consts::SQRT_2 } else { 1.0 };
                let cg = clebsch_gordan(pa.j, half(pa.m2), pb.j, half(pb.m2), jf, m_tot);
                if cg != 0.0 {
                    u[(dets.binary_search(&det).unwrap(), col)] += norm * sgn * cg;
                }
            }
        }
    }

    // 2. `3p1h` columns `|T(J_p) \otimes \tilde{i}; J M>` using `T.peel` resolution `|T> = (1/3) sum w |peel>`
    for (k, dt) in sec.triples.iter().enumerate() {
        let t = &sec.triples_basis[dt.triple];
        let jp = half(t.j2);
        for &hi in &o.core {
            let oh = o.orbitals[hi];
            if oh.radial != dt.i {
                continue;
            }
            let mi = half(oh.m2);
            let hole_phase = (-1.0_f64).powi((oh.j - mi).round() as i32);
            let mp2 = m2 + oh.m2;
            if mp2.abs() > t.j2 {
                continue;
            }
            let outer_cg = clebsch_gordan(jp, half(mp2), oh.j, -mi, jf, m_tot);
            if outer_cg == 0.0 {
                continue;
            }
            for peel in &t.peel {
                let j_pq = peel.j as f64;
                let pair_scale =
                    if peel.p == peel.q { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
                for &sp in &o.virtuals {
                    let op = o.orbitals[sp];
                    if op.radial != peel.p {
                        continue;
                    }
                    for &sq in &o.virtuals {
                        if sq == sp {
                            continue;
                        }
                        let oq = o.orbitals[sq];
                        if oq.radial != peel.q {
                            continue;
                        }
                        let mr2 = mp2 - op.m2 - oq.m2;
                        let Some(sr) = o.virtuals.iter().copied().find(|&s| {
                            let oo = o.orbitals[s];
                            oo.radial == peel.spectator && oo.m2 == mr2
                        }) else {
                            continue;
                        };
                        if sr == sp || sr == sq {
                            continue;
                        }
                        let or_so = o.orbitals[sr];
                        let cg1 = clebsch_gordan(
                            op.j,
                            half(op.m2),
                            oq.j,
                            half(oq.m2),
                            j_pq,
                            half(op.m2 + oq.m2),
                        );
                        let cg2 = clebsch_gordan(
                            j_pq,
                            half(op.m2 + oq.m2),
                            or_so.j,
                            half(mr2),
                            jp,
                            half(mp2),
                        );
                        if cg1 == 0.0 || cg2 == 0.0 {
                            continue;
                        }
                        let (det, sgn) =
                            act(o.reference, [(hi, false), (sr, true), (sq, true), (sp, true)])
                                .unwrap();
                        let w = (peel.weight / 3.0)
                            * pair_scale
                            * hole_phase
                            * outer_cg
                            * cg1
                            * cg2
                            * sgn;
                        u[(dets.binary_search(&det).unwrap(), np + k)] += w;
                    }
                }
            }
        }
    }

    let metric = matmul_tr_a(&u, &u);
    let err = (&metric - Mat::<f64>::identity(metric.nrows(), metric.ncols())).norm_max();
    close(err, 0.0, 1e-12, "orthonormal DEA coupling");
    u
}

fn verify_dea_oracle(df: &DiracFockAtom, cs: &CoulombSpace, cc: &CcsdCore) {
    let o = Oracle::new(cs, cc);
    let n_elec = o.reference.count_ones() + 2;

    // Build exact determinant projections for M = 0 (even & odd) and M = 1 (even & odd)
    // with at most 1 hole (`2p + 3p1h`).
    let dets_e0 = electron_determinants(cs, &o, n_elec, 0, Some(0), 1);
    let dets_o0 = electron_determinants(cs, &o, n_elec, 0, Some(1), 1);
    let dets_e1 = electron_determinants(cs, &o, n_elec, 2, Some(0), 1);
    let dets_o1 = electron_determinants(cs, &o, n_elec, 2, Some(1), 1);
    let pe0 = Projection::from_determinants(&o, dets_e0);
    let po0 = Projection::from_determinants(&o, dets_o0);
    let pe1 = Projection::from_determinants(&o, dets_e1);
    let po1 = Projection::from_determinants(&o, dets_o1);

    let s0e = DeaHamiltonian::new(cs, cc, 0, 0).unwrap();
    let s1e = s0e.with_symmetry(1, 0).unwrap();
    let s2e = s0e.with_symmetry(2, 0).unwrap();
    let s0o = s0e.with_symmetry(0, 1).unwrap();
    let s1o = s0e.with_symmetry(1, 1).unwrap();
    let s2o = s0e.with_symmetry(2, 1).unwrap();

    // 1. Check EVERY entry of `DeaHamiltonian::apply` and `apply_transpose` against exact
    //    `e^{-T} (H - E_core) e^T` in determinant space across all 6 sectors!
    let e_ref = cc.e_corr_core_au;
    let mut dense_oracle_0e: Option<Mat<f64>> = None;
    let mut dense_oracle_1o: Option<Mat<f64>> = None;
    for (name, sec, proj, m2) in [
        ("J=0 even", &s0e, &pe0, 0),
        ("J=1 even M=1", &s1e, &pe1, 2),
        ("J=2 even M=0", &s2e, &pe0, 0),
        ("J=0 odd", &s0o, &po0, 0),
        ("J=1 odd M=0", &s1o, &po0, 0),
        ("J=2 odd M=0", &s2o, &po0, 0),
    ] {
        let u = dea_columns_at(&o, &proj.dets, sec, m2);
        let mut h_oracle = matmul_tr_a(&u, &matmul(&proj.h, &u));
        let dim = sec.dimension();
        assert!(dim > 0, "{name} should be nonempty");
        for i in 0..dim {
            h_oracle[(i, i)] -= e_ref;
        }
        let mut h_dea = Mat::zeros(dim, dim);
        let mut ht_dea = Mat::zeros(dim, dim);
        for c in 0..dim {
            let mut e_vec = vec![0.0; dim];
            e_vec[c] = 1.0;
            let col = sec.apply(&e_vec);
            let col_t = sec.apply_transpose(&e_vec);
            for r in 0..dim {
                h_dea[(r, c)] = col[r];
                ht_dea[(r, c)] = col_t[r];
            }
        }
        let np = sec.pairs.len();
        let mut blk = [[0.0_f64; 2]; 2];
        let mut worst = (0.0_f64, 0usize, 0usize, 0.0_f64, 0.0_f64);
        let mut max_err = 0.0_f64;
        let mut max_tr_err = 0.0_f64;
        for r in 0..dim {
            for c in 0..dim {
                let target = h_oracle[(r, c)];
                let d = (h_dea[(r, c)] - target).abs();
                let br = usize::from(r >= np);
                let bc = usize::from(c >= np);
                blk[br][bc] = blk[br][bc].max(d);
                if d > worst.0 {
                    worst = (d, r, c, h_dea[(r, c)], target);
                }
                max_err = max_err.max(d);
                max_tr_err = max_tr_err.max((ht_dea[(r, c)] - h_dea[(c, r)]).abs());
            }
        }
        eprintln!(
            "DEA Hbar {name} (np={np}, nt={}): 2p-2p={:.3e} 2p-3p1h={:.3e} 3p1h-2p={:.3e} 3p1h-3p1h={:.3e} tr={:.3e} worst=({},{}) dea={:.12e} oracle={:.12e}",
            sec.triples.len(),
            blk[0][0],
            blk[0][1],
            blk[1][0],
            blk[1][1],
            max_tr_err,
            worst.1,
            worst.2,
            worst.3,
            worst.4,
        );
        let max_diag_err = (0..sec.dimension())
            .map(|k| (sec.diagonal[k] - h_oracle[(k, k)]).abs())
            .fold(0.0_f64, f64::max);
        close(max_err, 0.0, 1e-11, &format!("DEA Hbar {name}"));
        close(max_tr_err, 0.0, 1e-12, &format!("DEA Hbar transpose {name}"));
        close(max_diag_err, 0.0, 1e-11, &format!("DEA Hbar exact diagonal {name}"));
        if name == "J=0 even" {
            dense_oracle_0e = Some(h_oracle);
        } else if name == "J=1 odd M=0" {
            dense_oracle_1o = Some(h_oracle);
        }
    }

    // 2. Check `DeaTransitionDensity` + `DressedDeaOperator` for E1 (`rank=1, odd`),
    //    M1 (`rank=1, even`), E2 (`rank=2, even`), HFS-M1, and HFS-E2 against exact
    //    `e^{-T} O^(K)_0 e^T` in determinant space across all 2p/3p1h blocks!
    let e1_op = dipole(cs, &o);
    let m1_red = reduced_magnetic_dipole_matrix(df, cs);
    let e2_red = reduced_e2_matrix(df, cs);
    let hfs_m1_red = reduced_m1_matrix(df, cs, UniformBall::from_nuclear_model(&df.cfg.nuclear));
    let hfs_e2_red =
        reduced_e2_hfs_matrix(df, cs, UniformBall::quadrupole_from_nuclear_model(&df.cfg.nuclear));
    let m1_op = rank_tensor(cs, &o, 1, &m1_red);
    let e2_op = rank_tensor(cs, &o, 2, &e2_red);
    let hfs_m1_op = rank_tensor(cs, &o, 1, &hfs_m1_red);
    let hfs_e2_op = rank_tensor(cs, &o, 2, &hfs_e2_red);

    let op_e1 = DressedDeaOperator::for_sector(&s0e, 1, 1, &cs.z_e1).unwrap();
    let op_m1 = DressedDeaOperator::for_sector(&s0e, 1, 0, &m1_red).unwrap();
    let op_e2 = DressedDeaOperator::for_sector(&s0e, 2, 0, &e2_red).unwrap();
    let op_hfs_m1 = DressedDeaOperator::for_sector(&s0e, 1, 0, &hfs_m1_red).unwrap();
    let op_hfs_e2 = DressedDeaOperator::for_sector(&s0e, 2, 0, &hfs_e2_red).unwrap();

    let check_tensor = |label: &str,
                        bra: &DeaHamiltonian<'_>,
                        ket: &DeaHamiltonian<'_>,
                        rank: usize,
                        dressed: &DressedDeaOperator,
                        op_terms: &[(Term, f64)],
                        p_bra: &Projection,
                        p_ket: &Projection,
                        m2: i32|
     -> Mat<f64> {
        let u_b = dea_columns_at(&o, &p_bra.dets, bra, m2);
        let u_k = dea_columns_at(&o, &p_ket.dets, ket, m2);
        let d_det = p_bra.dbar(op_terms, p_ket);
        let d_oracle = matmul_tr_a(&u_b, &matmul(&d_det, &u_k));

        let m = 0.5 * f64::from(m2);
        let jb = bra.j_tot as f64;
        let jk = ket.j_tot as f64;
        let we =
            (-1.0_f64).powi((jb - m).round() as i32) * wigner3j(jb, rank as f64, jk, -m, 0.0, m);
        assert!(we.abs() > 1e-6, "choose M with nonzero 3j for {label}");

        let (nr, nc) = (bra.dimension(), ket.dimension());
        let (nbp, nkp) = (bra.pairs.len(), ket.pairs.len());
        let mut blk = [[0.0_f64; 2]; 2];
        let mut worst = (0.0_f64, 0usize, 0usize, 0.0_f64, 0.0_f64);
        let mut max_err = 0.0_f64;
        let mut e_r = vec![0.0; nr];
        let mut e_c = vec![0.0; nc];
        let mut red_oracle = Mat::zeros(nr, nc);
        for c in 0..nc {
            e_c[c] = 1.0;
            for r in 0..nr {
                e_r[r] = 1.0;
                let got = DeaTransitionDensity::from_vectors(bra, ket, rank, &e_r, &e_c)
                    .unwrap()
                    .expect(dressed)
                    .unwrap();
                e_r[r] = 0.0;
                red_oracle[(r, c)] = d_oracle[(r, c)] / we;
                let d = (we * got - d_oracle[(r, c)]).abs();
                let br = usize::from(r >= nbp);
                let bc = usize::from(c >= nkp);
                blk[br][bc] = blk[br][bc].max(d);
                if d > worst.0 {
                    worst = (d, r, c, we * got, d_oracle[(r, c)]);
                }
                max_err = max_err.max(d);
            }
            e_c[c] = 0.0;
        }
        eprintln!(
            "DEA TDM {label}: 2p-2p={:.3e} 2p-3p1h={:.3e} 3p1h-2p={:.3e} 3p1h-3p1h={:.3e} worst=({},{}) dea={:.12e} oracle={:.12e}",
            blk[0][0], blk[0][1], blk[1][0], blk[1][1], worst.1, worst.2, worst.3, worst.4,
        );
        close(max_err, 0.0, 1e-11, &format!("DEA TDM {label}"));
        red_oracle
    };

    let o_e1_01 = check_tensor("E1 0e<-1o", &s0e, &s1o, 1, &op_e1, &e1_op, &pe0, &po0, 0);
    let o_e1_10 = check_tensor("E1 1o<-0e", &s1o, &s0e, 1, &op_e1, &e1_op, &po0, &pe0, 0);
    let o_e1_12 = check_tensor("E1 1o<-2e", &s1o, &s2e, 1, &op_e1, &e1_op, &po0, &pe0, 0);
    let o_e1_21 = check_tensor("E1 2e<-1o", &s2e, &s1o, 1, &op_e1, &e1_op, &pe0, &po0, 0);
    let o_m1_11 = check_tensor("M1 1o<-1o M=1", &s1o, &s1o, 1, &op_m1, &m1_op, &po1, &po1, 2);
    let o_m1_12 = check_tensor("M1 1o<-2o M=1", &s1o, &s2o, 1, &op_m1, &m1_op, &po1, &po1, 2);
    let o_e2_02 = check_tensor("E2 0e<-2e", &s0e, &s2e, 2, &op_e2, &e2_op, &pe0, &pe0, 0);
    let o_e2_20 = check_tensor("E2 2e<-0e", &s2e, &s0e, 2, &op_e2, &e2_op, &pe0, &pe0, 0);
    let o_hm1_11 =
        check_tensor("HFS-M1 1o<-1o M=1", &s1o, &s1o, 1, &op_hfs_m1, &hfs_m1_op, &po1, &po1, 2);
    let o_hm1_22 =
        check_tensor("HFS-M1 2o<-2o M=1", &s2o, &s2o, 1, &op_hfs_m1, &hfs_m1_op, &po1, &po1, 2);
    let o_he2_11 =
        check_tensor("HFS-E2 1o<-1o M=1", &s1o, &s1o, 2, &op_hfs_e2, &hfs_e2_op, &po1, &po1, 2);
    let o_he2_22 =
        check_tensor("HFS-E2 2o<-2o M=1", &s2o, &s2o, 2, &op_hfs_e2, &hfs_e2_op, &po1, &po1, 2);

    // 3. Check biorthogonal Davidson eigensolver on `s0e` and `s1o` matches dense diagonalization!
    let lowest_dense_eigs = |mat: &Mat<f64>, count: usize| -> Vec<f64> {
        let eig = mat.as_ref().eigen(colmat::Par::Seq).unwrap();
        let mut vals: Vec<f64> = (0..mat.nrows())
            .filter_map(|k| {
                let s = eig.S()[k];
                (s.im.abs() < 1e-9 && s.re.is_finite()).then_some(s.re)
            })
            .collect();
        vals.sort_by(f64::total_cmp);
        assert!(vals.len() >= count, "fewer than {count} real eigenvalues in dense oracle");
        vals.truncate(count);
        vals
    };
    let r0 = s0e.solve(1, 1e-12).unwrap();
    let r1 = s1o.solve(2, 1e-12).unwrap();
    let e0_dense = lowest_dense_eigs(dense_oracle_0e.as_ref().unwrap(), 1);
    let e1_dense = lowest_dense_eigs(dense_oracle_1o.as_ref().unwrap(), 2);
    close(r0[0].energy, e0_dense[0], 1e-10, "DEA Davidson J=0 even #0 vs dense oracle");
    for (k, (&e_ref_k, root)) in e1_dense.iter().zip(&r1).enumerate() {
        close(root.energy, e_ref_k, 1e-10, &format!("DEA Davidson J=1 odd #{k} vs dense oracle"));
        let hr = s1o.apply(&root.right);
        let htl = s1o.apply_transpose(&root.left);
        let r_res = hr
            .iter()
            .zip(&root.right)
            .map(|(a, b)| (a - root.energy * b).abs())
            .fold(0.0_f64, f64::max);
        let l_res = htl
            .iter()
            .zip(&root.left)
            .map(|(a, b)| (a - root.energy * b).abs())
            .fold(0.0_f64, f64::max);
        close(r_res, 0.0, 1e-10, &format!("DEA Davidson J=1 odd #{k} right residual"));
        close(l_res, 0.0, 1e-10, &format!("DEA Davidson J=1 odd #{k} left residual"));
    }
    assert!((solver::dot(&r0[0].left, &r0[0].right) - 1.0).abs() < 1e-12);
    assert!((solver::dot(&r1[0].left, &r1[0].right) - 1.0).abs() < 1e-12);
    assert!((solver::dot(&r1[0].left, &r1[1].right)).abs() < 1e-12);

    // 4. Reject mismatched rank/parity/sector pairings on `DeaTransitionDensity` without panicking,
    //    and verify solved eigenstate contractions numerically against the independent determinant
    //    oracle matrices `L_bra^T M_oracle R_ket` across E1, M1, E2, HFS-M1, and HFS-E2.
    let r2 = s2o.solve(1, 1e-12).unwrap();
    let r2e = s2e.solve(1, 1e-12).unwrap();
    let rho_m1_12 = DeaTransitionDensity::between(&s1o, &s2o, 1, &r1[0], &r2[0]).unwrap();
    let rank_err = rho_m1_12.expect(&op_e2).unwrap_err();
    assert!(rank_err.to_string().contains("rank"), "{rank_err}");
    let parity_err = rho_m1_12.expect(&op_e1).unwrap_err();
    assert!(parity_err.to_string().contains("parity"), "{parity_err}");
    let sector_err = DeaTransitionDensity::between(&s1o, &s2o, 1, &r2[0], &r1[0])
        .err()
        .expect("expected sector mismatch error");
    assert!(sector_err.to_string().contains("mismatch"), "{sector_err}");

    let check_tdm = |label: &str,
                     bra: &DeaHamiltonian<'_>,
                     ket: &DeaHamiltonian<'_>,
                     rank: usize,
                     dressed: &DressedDeaOperator,
                     oracle: &Mat<f64>,
                     b_root: &crate::dcb::cc::dea::DeaRoot,
                     k_root: &crate::dcb::cc::dea::DeaRoot| {
        let mut want = 0.0;
        for (r, &bl) in b_root.left.iter().enumerate() {
            for (c, &kr) in k_root.right.iter().enumerate() {
                want += bl * oracle[(r, c)] * kr;
            }
        }
        let got = DeaTransitionDensity::between(bra, ket, rank, b_root, k_root)
            .unwrap()
            .expect(dressed)
            .unwrap();
        assert!(got.is_finite(), "nonfinite DeaTransitionDensity {label}: {got}");
        close(got, want, 1e-11, &format!("DeaTransitionDensity {label} vs determinant oracle"));
    };
    check_tdm("E1 0e<-1o", &s0e, &s1o, 1, &op_e1, &o_e1_01, &r0[0], &r1[1]);
    check_tdm("E1 1o<-0e", &s1o, &s0e, 1, &op_e1, &o_e1_10, &r1[1], &r0[0]);
    check_tdm("E1 1o<-2e", &s1o, &s2e, 1, &op_e1, &o_e1_12, &r1[0], &r2e[0]);
    check_tdm("E1 2e<-1o", &s2e, &s1o, 1, &op_e1, &o_e1_21, &r2e[0], &r1[0]);
    check_tdm("M1 1o<-1o", &s1o, &s1o, 1, &op_m1, &o_m1_11, &r1[0], &r1[0]);
    check_tdm("M1 1o<-2o", &s1o, &s2o, 1, &op_m1, &o_m1_12, &r1[0], &r2[0]);
    check_tdm("E2 0e<-2e", &s0e, &s2e, 2, &op_e2, &o_e2_02, &r0[0], &r2e[0]);
    check_tdm("E2 2e<-0e", &s2e, &s0e, 2, &op_e2, &o_e2_20, &r2e[0], &r0[0]);
    check_tdm("HFS-M1 1o<-1o", &s1o, &s1o, 1, &op_hfs_m1, &o_hm1_11, &r1[0], &r1[0]);
    check_tdm("HFS-E2 1o<-1o", &s1o, &s1o, 2, &op_hfs_e2, &o_he2_11, &r1[0], &r1[0]);
    check_tdm("HFS-M1 2o<-2o", &s2o, &s2o, 1, &op_hfs_m1, &o_hm1_22, &r2[0], &r2[0]);
    check_tdm("HFS-E2 2o<-2o", &s2o, &s2o, 2, &op_hfs_e2, &o_he2_22, &r2[0], &r2[0]);
}

#[test]
fn test_dea_hamiltonian_and_tensors_match_exact_slater_oracle_on_be() {
    // Be^{2+} (`1s^2`) + 2 valence electrons -> neutral 4-electron Be with `l_max = 1, n_virt = 2`.
    let (df, cs, cc) = dea_fixture(4, 9, 1, 2, None);
    verify_dea_oracle(&df, &cs, &cc);
}

#[test]
fn test_dea_hamiltonian_and_tensors_match_exact_slater_oracle_on_mg_multi_shell_core() {
    // Mg^{2+} (`1s^2 2s^2 2p^6` full core: 4 radial core shells across s1/2, p1/2, p3/2)
    // + 2 valence electrons (`3s, 3p1/2, 3p3/2`) -> tests off-diagonal F_oo, multi-hole
    // `3-body` T_2(pq, i m) with i != m and j_i != j_m, and multi-hole tensor blocks!
    let (df, cs, cc) = dea_fixture(12, 24, 1, 1, None);
    assert_eq!(cs.core_indices.len(), 4);
    verify_dea_oracle(&df, &cs, &cc);
}

#[test]
fn test_dea_4p2h_hole_response_matches_ward_identity_and_finite_field_parent_oracle() {
    // Use Be^{2+} (1s^2) + 2 valence electrons (l_max=1, n_virt=2) and Mg^{2+} (2s^2 2p^6 active,
    // n_virt=1) so the explicit parent-space `(2p + 3p1h) + (3p x 2h1p)` matrix can be formed
    // densely and perturbed by finite magnetic field `+-lambda` to verify exact Hellmann-Feynman
    // consistency of the folded `4p2h` hole response.
    use crate::dcb::cc::tensor::{lift, phase, triangle};
    use crate::dcb::ip_ccsd::IpHoleSelfEnergy;
    use std::collections::BTreeMap;
    use std::sync::Arc;

    let (df, cs, cc) = dea_fixture(4, 9, 1, 2, None);
    let mut ip_map = BTreeMap::new();
    for (&kap, ids) in &cs.core_by_kap {
        ip_map.insert(kap, IpHoleSelfEnergy::build(&cs, &cc, ids[0]).unwrap());
    }
    let ip_tables = Arc::new(ip_map);

    let mut s0e = DeaHamiltonian::new(&cs, &cc, 0, 0).unwrap();
    let mut s1o = s0e.with_symmetry(1, 1).unwrap();
    let e_ion = s0e.first_ionization_threshold().unwrap();
    s0e.set_ip_hole_self_energy(ip_tables.clone(), None, e_ion).unwrap();
    s1o.set_ip_hole_self_energy(ip_tables.clone(), None, e_ion).unwrap();

    // 1. Exact rotational Ward identity: for `O = J` (`<p||J||q> = delta_{pq} sqrt(j(j+1)(2j+1))`),
    //    every J > 0 eigenstate must satisfy `<||J||> / sqrt(J(J+1)(2J+1)) == 1.0` to `< 1e-12`,
    //    and mismatched operators built without hole response must be rejected loudly.
    let n_orb = cs.orbs.len();
    let mut j_red = vec![0.0; n_orb * n_orb];
    for (p, orb) in cs.orbs.iter().enumerate() {
        j_red[p * n_orb + p] = (orb.j * (orb.j + 1.0) * (2.0 * orb.j + 1.0)).sqrt();
    }
    let op_j_bare = DressedDeaOperator::for_sector(&s1o, 1, 0, &j_red).unwrap();
    let op_j =
        DressedDeaOperator::for_sector_with_hole_response(&s1o, 1, 0, &j_red, &ip_tables, None)
            .unwrap();
    let r1_init = s1o.solve(2, 1e-12).unwrap();
    let rho_chk = DeaTransitionDensity::between(&s1o, &s1o, 1, &r1_init[0], &r1_init[0]).unwrap();
    assert!(
        rho_chk.expect(&op_j_bare).is_err(),
        "DEA(4p2h) density must reject operator built without hole response"
    );
    let j1_norm = (1.0_f64 * 2.0 * 3.0).sqrt();
    for (idx, root) in r1_init.iter().enumerate() {
        let val = DeaTransitionDensity::between(&s1o, &s1o, 1, root, root)
            .unwrap()
            .expect(&op_j)
            .unwrap();
        close(val / j1_norm, 1.0, 1e-12, &format!("DEA(4p2h) Ward identity O=J root #{idx}"));
    }

    // 2. Production self-consistent Löwdin / explicit parent-space `(2p + 3p1h) + (3p x 2h1p)`
    //    Hellmann-Feynman oracle on `s1o` roots #0 and #1 (`E_0 != E_1`) for M1 (`g_J`) and HFS-M1!
    //    Uses the exact production `solve_roots_consistent` path so each root satisfies
    //    `H_eff(omega = E_a) |R_a> = E_a |R_a>` and matches the energy-independent parent `H_parent`.
    let r1_right = s1o.solve_right(2, 1e-8).unwrap();
    let sc_roots = s1o.solve_roots_consistent(&[0, 1], &r1_right, 1e-13).unwrap();
    let root_sc = &sc_roots[0];
    let root_sc1 = &sc_roots[1];
    assert!(
        (root_sc1.energy - root_sc.energy).abs() > 1e-3,
        "expected distinct bound roots for off-diagonal two-energy oracle"
    );

    // Build explicit `H_parent = [[H_PP, H_PQ], [H_QP, H_QQ]]` in `P + Q` where `Q` is the direct
    // sum over `(triple_id, kap)` of `IpMatrix(kap)` shifted by `E_3p(triple_id)`.
    let s1o_bare = DeaHamiltonian::new(&cs, &cc, 1, 1).unwrap();
    let n_p = s1o_bare.dimension();
    let mut h_pp = Mat::zeros(n_p, n_p);
    for c in 0..n_p {
        let mut e = vec![0.0; n_p];
        e[c] = 1.0;
        let col = s1o_bare.apply(&e);
        for r in 0..n_p {
            h_pp[(r, c)] = col[r];
        }
    }

    let ip_mats: BTreeMap<i32, crate::dcb::ip_ccsd::IpMatrix> = cs
        .core_by_kap
        .iter()
        .map(|(&kap, ids)| (kap, crate::dcb::ip_ccsd::IpMatrix::build(&cs, &cc, ids[0]).unwrap()))
        .collect();

    // Enumerate all `(triple_id, kap)` blocks present in `s1o.triples`.
    type QBlockEntry = (usize, i32, usize, Vec<(usize, usize)>);
    let mut q_blocks: Vec<QBlockEntry> = Vec::new();
    let mut by_tk: BTreeMap<(usize, i32), Vec<(usize, usize)>> = BTreeMap::new();
    for (idx, dt) in s1o.triples.iter().enumerate() {
        let kap = cs.orbs[dt.i].kappa;
        let local_h = ip_mats[&kap].singles.iter().position(|&id| id == dt.i).unwrap();
        by_tk.entry((dt.triple, kap)).or_default().push((idx, local_h));
    }
    let mut q_off = 0usize;
    for ((triple_id, kap), hole_list) in by_tk {
        let n2 = ip_mats[&kap].pairs.len();
        if n2 > 0 {
            q_blocks.push((triple_id, kap, q_off, hole_list));
            q_off += n2;
        }
    }
    let n_q = q_off;
    let n_tot = n_p + n_q;
    let np2 = s1o.pairs.len();
    let mut h_parent = Mat::zeros(n_tot, n_tot);
    for c in 0..n_p {
        for r in 0..n_p {
            h_parent[(r, c)] = h_pp[(r, c)];
        }
    }
    for &(triple_id, kap, off, ref hole_list) in &q_blocks {
        let m_ip = &ip_mats[&kap];
        let n1 = m_ip.singles.len();
        let n2 = m_ip.pairs.len();
        let sh = s1o.triples_basis[triple_id].shells;
        let e_3p = cs.orbs[sh[0]].energy_au + cs.orbs[sh[1]].energy_au + cs.orbs[sh[2]].energy_au;
        for &(t_idx, h_loc) in hole_list {
            for k2 in 0..n2 {
                h_parent[(np2 + t_idx, n_p + off + k2)] = m_ip.h[(h_loc, n1 + k2)];
                h_parent[(n_p + off + k2, np2 + t_idx)] = m_ip.h[(n1 + k2, h_loc)];
            }
        }
        for (p_idx, q_idx, val) in crate::dcb::cc::dea::hole_coupling::h2p_q_block_entries(
            &s1o.hbar,
            1,
            &s1o.pairs,
            &s1o.triples_basis[triple_id],
            kap,
            &m_ip.pairs,
        ) {
            h_parent[(p_idx, n_p + off + q_idx)] += val;
        }
        for c2 in 0..n2 {
            for r2 in 0..n2 {
                h_parent[(n_p + off + r2, n_p + off + c2)] =
                    m_ip.h[(n1 + r2, n1 + c2)] + if r2 == c2 { e_3p } else { 0.0 };
            }
        }
    }

    // Verify `H_parent` reproduces BOTH `root_sc.energy` and `root_sc1.energy` identically and
    // extract their exact left/right biorthogonal eigenpairs!
    let eig_r = h_parent.as_ref().eigen(Par::Seq).unwrap();
    let eig_l = h_parent.transpose().to_owned().as_ref().eigen(Par::Seq).unwrap();
    let mut real_r: Vec<(f64, usize)> = (0..n_tot)
        .filter_map(|i| {
            let v = eig_r.S()[i];
            (v.im.abs() < 1e-9 && v.re.is_finite()).then_some((v.re, i))
        })
        .collect();
    real_r.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut real_l: Vec<(f64, usize)> = (0..n_tot)
        .filter_map(|i| {
            let v = eig_l.S()[i];
            (v.im.abs() < 1e-9 && v.re.is_finite()).then_some((v.re, i))
        })
        .collect();
    real_l.sort_by(|a, b| a.0.total_cmp(&b.0));
    close(real_r[0].0, root_sc.energy, 1e-11, "explicit parent P+Q root #0 vs folded DEA(4p2h)");
    close(real_r[1].0, root_sc1.energy, 1e-11, "explicit parent P+Q root #1 vs folded DEA(4p2h)");
    let r_parent: Vec<f64> = (0..n_tot).map(|r| eig_r.U()[(r, real_r[0].1)].re).collect();
    let l_parent: Vec<f64> = (0..n_tot).map(|r| eig_l.U()[(r, real_l[0].1)].re).collect();
    let r_parent1: Vec<f64> = (0..n_tot).map(|r| eig_r.U()[(r, real_r[1].1)].re).collect();
    let l_parent1: Vec<f64> = (0..n_tot).map(|r| eig_l.U()[(r, real_l[1].1)].re).collect();
    let parent_norm: f64 = l_parent.iter().zip(&r_parent).map(|(a, b)| a * b).sum();
    let parent_p_norm: f64 = l_parent[..n_p].iter().zip(&r_parent[..n_p]).map(|(a, b)| a * b).sum();
    let parent_norm1: f64 = l_parent1.iter().zip(&r_parent1).map(|(a, b)| a * b).sum();
    let parent_p_norm1: f64 =
        l_parent1[..n_p].iter().zip(&r_parent1[..n_p]).map(|(a, b)| a * b).sum();
    let folded_norm = s1o.folded_norm_sq(root_sc).unwrap();
    let folded_norm1 = s1o.folded_norm_sq(root_sc1).unwrap();
    close(
        parent_norm / parent_p_norm,
        folded_norm,
        1e-12,
        "explicit parent P+Q norm ratio vs folded_norm_sq root #0",
    );
    close(
        parent_norm1 / parent_p_norm1,
        folded_norm1,
        1e-12,
        "explicit parent P+Q norm ratio vs folded_norm_sq root #1",
    );

    // Prepare a deliberately clamped hole self-energy whose ceiling `clamp_eps` sits strictly
    // between the two largest distinct triple evaluation points `root_sc.energy - E_3p(T)`, so
    // the dominant low-energy 3p triples are strictly clamped while higher triples stay unclamped.
    let mut distinct_eps: Vec<f64> = q_blocks
        .iter()
        .map(|&(tid, _, _, _)| {
            let sh = s1o.triples_basis[tid].shells;
            root_sc.energy
                - (cs.orbs[sh[0]].energy_au + cs.orbs[sh[1]].energy_au + cs.orbs[sh[2]].energy_au)
        })
        .collect();
    distinct_eps.sort_by(f64::total_cmp);
    distinct_eps.dedup_by(|a, b| (*a - *b).abs() < 0.05);
    assert!(
        distinct_eps.len() >= 2,
        "need >= 2 well-separated triple energy groups to test partial clamping"
    );
    // Clamp all dominant low-energy valence triples while leaving the highest-energy group unclamped.
    let clamp_eps = 0.5 * (distinct_eps[0] + distinct_eps[1]);
    let mut ip_clamp_map = BTreeMap::new();
    for (&kap, ids) in &cs.core_by_kap {
        let mut tbl = IpHoleSelfEnergy::build(&cs, &cc, ids[0]).unwrap();
        tbl.eps_max = tbl.eps_max.min(clamp_eps);
        ip_clamp_map.insert(kap, tbl);
    }
    let ip_clamped = Arc::new(ip_clamp_map);
    let mut s1o_clamp = s0e.with_symmetry(1, 1).unwrap();
    s1o_clamp.set_ip_hole_self_energy(ip_clamped.clone(), None, e_ion).unwrap();
    let r_clamp_right = s1o_clamp.solve_right(1, 1e-8).unwrap();
    let sc_clamp = s1o_clamp.solve_roots_consistent(&[0], &r_clamp_right, 1e-13).unwrap();
    let root_clamp = &sc_clamp[0];
    let n_clamped_triples = q_blocks
        .iter()
        .filter(|&&(tid, _, _, _)| {
            let sh = s1o.triples_basis[tid].shells;
            let e_3p =
                cs.orbs[sh[0]].energy_au + cs.orbs[sh[1]].energy_au + cs.orbs[sh[2]].energy_au;
            root_clamp.energy - e_3p > clamp_eps + 1e-3
        })
        .count();
    let n_unclamped_triples = q_blocks
        .iter()
        .filter(|&&(tid, _, _, _)| {
            let sh = s1o.triples_basis[tid].shells;
            let e_3p =
                cs.orbs[sh[0]].energy_au + cs.orbs[sh[1]].energy_au + cs.orbs[sh[2]].energy_au;
            root_clamp.energy - e_3p < clamp_eps - 1e-3
        })
        .count();
    assert!(
        n_clamped_triples > 0 && n_unclamped_triples > 0,
        "expected both clamped ({n_clamped_triples}) and unclamped ({n_unclamped_triples}) triples"
    );
    // Verify `folded_norm_sq` zeros out the clamped triples (`-d Sigma / d omega == 0`) rather
    // than consuming `W(eps_max, eps_max)` as an energy derivative.
    let clamped_norm = s1o_clamp.folded_norm_sq(root_clamp).unwrap();
    let mut naive_clamped_norm = 1.0_f64;
    let l3_c = &root_clamp.left[np2..];
    let r3_c = &root_clamp.right[np2..];
    for &(tid, kap, _, ref hole_list) in &q_blocks {
        let sh = s1o.triples_basis[tid].shells;
        let e_3p = cs.orbs[sh[0]].energy_au + cs.orbs[sh[1]].energy_au + cs.orbs[sh[2]].energy_au;
        let eps_c = (root_clamp.energy - e_3p).min(clamp_eps);
        let tbl = &ip_clamped[&kap];
        let (_, dsig) = tbl.eval_sigma_and_overlap_diag(eps_c).unwrap();
        let nh = tbl.singles.len();
        for &(ia, ha) in hole_list {
            for &(ib, hb) in hole_list {
                naive_clamped_norm += l3_c[ia] * dsig[ha * nh + hb] * r3_c[ib];
            }
        }
        let (_, dr_c) = tbl.eval_right_resolvent(eps_c).unwrap();
        for (p_idx, q_idx, val) in crate::dcb::cc::dea::hole_coupling::h2p_q_block_entries(
            &s1o_clamp.hbar,
            1,
            &s1o_clamp.pairs,
            &s1o_clamp.triples_basis[tid],
            kap,
            &tbl.pairs,
        ) {
            let lv = root_clamp.left[p_idx];
            if lv != 0.0 {
                for &(ib, hb) in hole_list {
                    naive_clamped_norm += lv * val * dr_c[(q_idx, hb)] * r3_c[ib];
                }
            }
        }
    }
    assert!(
        clamped_norm < naive_clamped_norm - 1e-8,
        "clamped folded_norm_sq ({clamped_norm:.12e}) must exclude clamped W(eps_max, eps_max) ({naive_clamped_norm:.12e})"
    );
    // Exact rotational Ward identity (`O = J`) must still hold to machine precision under partial
    // clamping because both `-d Sigma / d omega` and `O_QQ` freeze consistently on clamped triples.
    let op_j_clamp = DressedDeaOperator::for_sector_with_hole_response(
        &s1o_clamp,
        1,
        0,
        &j_red,
        &ip_clamped,
        None,
    )
    .unwrap();
    let got_j_clamp =
        DeaTransitionDensity::between(&s1o_clamp, &s1o_clamp, 1, root_clamp, root_clamp)
            .unwrap()
            .expect(&op_j_clamp)
            .unwrap();
    close(
        got_j_clamp / j1_norm,
        1.0,
        1e-12,
        "partially clamped DEA(4p2h) rotational Ward identity O=J",
    );

    // Build explicit `O_parent` for M1 (`g_J`) and HFS-M1 and verify BOTH exact parent expectation
    // (`< 1e-12`) AND Richardson-extrapolated finite-field Hellmann-Feynman derivative (`< 1e-10`)!
    let m1_red = reduced_magnetic_dipole_matrix(&df, &cs);
    let hfs_m1_red = reduced_m1_matrix(&df, &cs, UniformBall::from_nuclear_model(&df.cfg.nuclear));
    let jb = 1.0_f64;
    let jk = 1.0_f64;
    let rank_f = 1.0_f64;
    for (op_name, red) in [("M1", &m1_red), ("HFS-M1", &hfs_m1_red)] {
        let op_dea =
            DressedDeaOperator::for_sector_with_hole_response(&s1o, 1, 0, red, &ip_tables, None)
                .unwrap();
        let got_folded = DeaTransitionDensity::between(&s1o, &s1o, 1, root_sc, root_sc)
            .unwrap()
            .expect(&op_dea)
            .unwrap();

        let mut o_parent = Mat::zeros(n_tot, n_tot);
        // P-P block
        let op_pp = DressedDeaOperator::for_sector(&s1o_bare, 1, 0, red).unwrap();
        let mut e_r = vec![0.0; n_p];
        let mut e_c = vec![0.0; n_p];
        for c in 0..n_p {
            e_c[c] = 1.0;
            for r in 0..n_p {
                e_r[r] = 1.0;
                o_parent[(r, c)] =
                    DeaTransitionDensity::from_vectors(&s1o_bare, &s1o_bare, 1, &e_r, &e_c)
                        .unwrap()
                        .expect(&op_pp)
                        .unwrap();
                e_r[r] = 0.0;
            }
            e_c[c] = 0.0;
        }
        // P-Q, Q-P, and Q-Q (2h1p active, same triple_id) via `IpTensor`
        for &(tid_b, kap_b, off_b, ref h_b) in &q_blocks {
            let mb = &ip_mats[&kap_b];
            let nb1 = mb.singles.len();
            let nb2 = mb.pairs.len();
            let jo = crate::dcb::bspline::j_from_kappa(kap_b);
            let jp = 0.5 * f64::from(s1o.triples_basis[tid_b].j2);
            for &(tid_k, kap_k, off_k, ref h_k) in &q_blocks {
                if tid_b != tid_k {
                    continue;
                }
                let mk = &ip_mats[&kap_k];
                let nk1 = mk.singles.len();
                let nk2 = mk.pairs.len();
                let ji = crate::dcb::bspline::j_from_kappa(kap_k);
                if !triangle(jo, ji, rank_f) {
                    continue;
                }
                let swaps = phase(jp + jo - jb + jp + ji - jk);
                let hole_lift = swaps * lift(jo, ji, jp, jb, jk, rank_f);
                if hole_lift == 0.0 {
                    continue;
                }
                let ip_op = crate::dcb::ip_ccsd::operator::IpTensor::new(
                    &cs,
                    &cc,
                    kap_b,
                    &mb.singles,
                    &mb.pairs,
                    kap_k,
                    &mk.singles,
                    &mk.pairs,
                    1,
                    op_dea.z_ref(),
                    op_dea.drive_ref(),
                )
                .to_dense();
                for &(t_idx, h_loc) in h_b {
                    for k2 in 0..nk2 {
                        o_parent[(np2 + t_idx, n_p + off_k + k2)] +=
                            hole_lift * ip_op[(h_loc, nk1 + k2)];
                    }
                }
                for &(t_idx, h_loc) in h_k {
                    for r2 in 0..nb2 {
                        o_parent[(n_p + off_b + r2, np2 + t_idx)] +=
                            hole_lift * ip_op[(nb1 + r2, h_loc)];
                    }
                }
                for c2 in 0..nk2 {
                    for r2 in 0..nb2 {
                        o_parent[(n_p + off_b + r2, n_p + off_k + c2)] +=
                            hole_lift * ip_op[(nb1 + r2, nk1 + c2)];
                    }
                }
            }
        }
        // Q-Q (3p active, spectator 2h1p identical -> same kap, delta_{r2, c2})
        let z_mat = op_dea.z_ref();
        for &(tid_b, kap_b, off_b, _) in &q_blocks {
            let tb = &s1o.triples_basis[tid_b];
            let po = 0.5 * f64::from(tb.j2);
            let jh = crate::dcb::bspline::j_from_kappa(kap_b);
            let n2 = ip_mats[&kap_b].pairs.len();
            for &(tid_k, kap_k, off_k, _) in &q_blocks {
                if kap_b != kap_k {
                    continue;
                }
                let tk = &s1o.triples_basis[tid_k];
                let pi = 0.5 * f64::from(tk.j2);
                let mut val_3p = 0.0_f64;
                for pb in &tb.peel {
                    let jo = cs.orbs[pb.spectator].j;
                    for pk in &tk.peel {
                        if (pb.p, pb.q, pb.j) != (pk.p, pk.q, pk.j) {
                            continue;
                        }
                        let ji = cs.orbs[pk.spectator].j;
                        if !triangle(jo, ji, rank_f) {
                            continue;
                        }
                        let jpq = pb.j as f64;
                        let swaps = phase(jpq + jo - po + jpq + ji - pi);
                        let fac = swaps
                            * lift(jo, ji, jpq, po, pi, rank_f)
                            * lift(po, pi, jh, jb, jk, rank_f);
                        val_3p += pb.weight * pk.weight * fac * z_mat[(pb.spectator, pk.spectator)];
                    }
                }
                if val_3p != 0.0 {
                    for k2 in 0..n2 {
                        o_parent[(n_p + off_b + k2, n_p + off_k + k2)] += val_3p;
                    }
                }
            }
        }

        // Exact parent-space biorthogonal expectation `<L_parent | O_parent | R_parent> / <L|R>`!
        let mut o_r = vec![0.0; n_tot];
        for c in 0..n_tot {
            let rv = r_parent[c];
            if rv != 0.0 {
                for r in 0..n_tot {
                    o_r[r] += o_parent[(r, c)] * rv;
                }
            }
        }
        let exact_parent: f64 =
            l_parent.iter().zip(&o_r).map(|(a, b)| a * b).sum::<f64>() / parent_norm;

        // Richardson-extrapolated finite-field Hellmann-Feynman derivative (cancels O(lam^2))!
        let eval_lowest = |s: f64| -> f64 {
            let h_pert = Mat::from_fn(n_tot, n_tot, |r, c| h_parent[(r, c)] + s * o_parent[(r, c)]);
            let eig = h_pert.as_ref().eigen(Par::Seq).unwrap();
            (0..n_tot)
                .filter_map(|i| {
                    let v = eig.S()[i];
                    (v.im.abs() < 1e-9 && v.re.is_finite()).then_some(v.re)
                })
                .fold(f64::INFINITY, f64::min)
        };
        let lam_c = 2e-5_f64;
        let lam_f = 1e-5_f64;
        let d_c = (eval_lowest(lam_c) - eval_lowest(-lam_c)) / (2.0 * lam_c);
        let d_f = (eval_lowest(lam_f) - eval_lowest(-lam_f)) / (2.0 * lam_f);
        let ff_deriv = (4.0 * d_f - d_c) / 3.0;
        let bare_only = DeaTransitionDensity::between(&s1o_bare, &s1o_bare, 1, root_sc, root_sc)
            .unwrap()
            .expect(&op_pp)
            .unwrap();
        eprintln!(
            "DEA(4p2h) {op_name}: folded={got_folded:.15e} parent={exact_parent:.15e} ff={ff_deriv:.15e} bare={bare_only:.15e} err_parent={:.3e} err_ff={:.3e} resp_shift={:.3e}",
            (got_folded - exact_parent).abs(),
            (got_folded - ff_deriv).abs(),
            (got_folded - bare_only).abs()
        );
        close(
            got_folded,
            exact_parent,
            1e-12,
            &format!("DEA(4p2h) {op_name} vs explicit parent P+Q"),
        );
        close(
            got_folded,
            ff_deriv,
            1e-9,
            &format!("DEA(4p2h) {op_name} vs finite-field parent oracle"),
        );

        // Off-diagonal two-energy transition `<L_0(E_0) || O || R_1(E_1)>` vs explicit parent P+Q:
        let got_01 = DeaTransitionDensity::between(&s1o, &s1o, 1, root_sc, root_sc1)
            .unwrap()
            .expect(&op_dea)
            .unwrap();
        let got_10 = DeaTransitionDensity::between(&s1o, &s1o, 1, root_sc1, root_sc)
            .unwrap()
            .expect(&op_dea)
            .unwrap();
        let folded_off = (got_01.abs() * got_10.abs()).sqrt();
        let mut o_r1 = vec![0.0_f64; n_tot];
        for c in 0..n_tot {
            let rv = r_parent1[c];
            if rv != 0.0 {
                for r in 0..n_tot {
                    o_r1[r] += o_parent[(r, c)] * rv;
                }
            }
        }
        let parent_01: f64 = l_parent.iter().zip(&o_r1).map(|(a, b)| a * b).sum();
        let parent_10: f64 = l_parent1.iter().zip(&o_r).map(|(a, b)| a * b).sum();
        let exact_off = ((parent_01 * parent_10).abs() / (parent_norm * parent_norm1).abs()).sqrt();
        eprintln!(
            "DEA(4p2h) {op_name} off-diag (E0!=E1): folded={folded_off:.15e} parent={exact_off:.15e} err={:.3e}",
            (folded_off - exact_off).abs()
        );
        close(
            folded_off,
            exact_off,
            1e-12,
            &format!("DEA(4p2h) {op_name} off-diagonal E0!=E1 vs explicit parent P+Q"),
        );

        // Exact clamped finite-field Hellmann-Feynman oracle: solve the clamped effective
        // Hamiltonian `H_eff_clamped(omega; s) = H_PP(s) + H_PQ(s) M_Q(omega; s)^{-1} H_QP(s)`
        // self-consistently at `s = 0, +-1e-5, +-2e-5` and verify `<L||O||R>_clamped == dE/ds`!
        let op_clamp = DressedDeaOperator::for_sector_with_hole_response(
            &s1o_clamp,
            1,
            0,
            red,
            &ip_clamped,
            None,
        )
        .unwrap();
        let got_clamp =
            DeaTransitionDensity::between(&s1o_clamp, &s1o_clamp, 1, root_clamp, root_clamp)
                .unwrap()
                .expect(&op_clamp)
                .unwrap();
        let eval_lowest_clamped = |s: f64| -> f64 {
            let h_pp_s = Mat::from_fn(n_p, n_p, |r, c| h_parent[(r, c)] + s * o_parent[(r, c)]);
            let h_pq_s =
                Mat::from_fn(n_p, n_q, |r, c| h_parent[(r, n_p + c)] + s * o_parent[(r, n_p + c)]);
            let h_qp_s =
                Mat::from_fn(n_q, n_p, |r, c| h_parent[(n_p + r, c)] + s * o_parent[(n_p + r, c)]);
            let mut omega = root_clamp.energy;
            for _ in 0..24 {
                let mut q_unclamped = vec![false; n_q];
                for &(tid, kap, off, _) in &q_blocks {
                    let n2 = ip_mats[&kap].pairs.len();
                    let sh = s1o.triples_basis[tid].shells;
                    let e_3p = cs.orbs[sh[0]].energy_au
                        + cs.orbs[sh[1]].energy_au
                        + cs.orbs[sh[2]].energy_au;
                    if omega - e_3p <= clamp_eps {
                        for k2 in 0..n2 {
                            q_unclamped[off + k2] = true;
                        }
                    }
                }
                let mut m_q = Mat::from_fn(n_q, n_q, |r, c| {
                    if q_unclamped[r] && q_unclamped[c] {
                        -s * o_parent[(n_p + r, n_p + c)]
                    } else {
                        0.0
                    }
                });
                for &(tid, kap, off, _) in &q_blocks {
                    let m_ip = &ip_mats[&kap];
                    let n1 = m_ip.singles.len();
                    let n2 = m_ip.pairs.len();
                    let sh = s1o.triples_basis[tid].shells;
                    let e_3p = cs.orbs[sh[0]].energy_au
                        + cs.orbs[sh[1]].energy_au
                        + cs.orbs[sh[2]].energy_au;
                    let eps_c = (omega - e_3p).min(clamp_eps);
                    for c2 in 0..n2 {
                        for r2 in 0..n2 {
                            m_q[(off + r2, off + c2)] +=
                                (if r2 == c2 { eps_c } else { 0.0 }) - m_ip.h[(n1 + r2, n1 + c2)];
                        }
                    }
                }
                let x = crate::linalg::LuFactor::new(&m_q).solve_mat(&h_qp_s).unwrap();
                let delta = crate::linalg::matmul(&h_pq_s, &x);
                let h_eff = Mat::from_fn(n_p, n_p, |r, c| h_pp_s[(r, c)] + delta[(r, c)]);
                let eig = h_eff.as_ref().eigen(Par::Seq).unwrap();
                let e_new = (0..n_p)
                    .filter_map(|i| {
                        let v = eig.S()[i];
                        (v.im.abs() < 1e-9 && v.re.is_finite()).then_some(v.re)
                    })
                    .fold(f64::INFINITY, f64::min);
                let diff = (e_new - omega).abs();
                omega = e_new;
                if diff < 1e-14 {
                    break;
                }
            }
            omega
        };
        close(
            eval_lowest_clamped(0.0),
            root_clamp.energy,
            1e-12,
            &format!("clamped H_eff(s=0) vs root_clamp.energy ({op_name})"),
        );
        let lam_scale = (1.0 / got_clamp.abs()).clamp(1.0, 10.0);
        let lam_cc = lam_c * lam_scale;
        let lam_fc = lam_f * lam_scale;
        let dc_clamp =
            (eval_lowest_clamped(lam_cc) - eval_lowest_clamped(-lam_cc)) / (2.0 * lam_cc);
        let df_clamp =
            (eval_lowest_clamped(lam_fc) - eval_lowest_clamped(-lam_fc)) / (2.0 * lam_fc);
        let ff_clamp = (4.0 * df_clamp - dc_clamp) / 3.0;
        let wrong_clamp = got_clamp * clamped_norm / naive_clamped_norm;
        let rel_err_ff = ((got_clamp - ff_clamp) / ff_clamp).abs();
        let rel_err_naive = ((wrong_clamp - ff_clamp) / ff_clamp).abs();
        eprintln!(
            "DEA(4p2h) clamped {op_name}: got={got_clamp:.15e} ff={ff_clamp:.15e} wrong_naive={wrong_clamp:.15e} rel_err_ff={rel_err_ff:.3e} rel_err_naive={rel_err_naive:.3e}"
        );
        assert!(
            rel_err_naive > 1e-8,
            "clamped {op_name} test must distinguish zeroed vs naive norm (rel_err_naive={rel_err_naive:.3e})"
        );
        assert!(
            rel_err_ff < 1e-9,
            "clamped DEA(4p2h) {op_name} vs finite-field clamped H_eff: rel_err={rel_err_ff:.3e}"
        );
        close(
            got_clamp,
            ff_clamp,
            1e-9,
            &format!("clamped DEA(4p2h) {op_name} vs finite-field clamped H_eff"),
        );
    }

    // 3. Also verify exact Ward identity (`O = J`), production root-consistent `solve_roots_consistent`,
    //    mismatched-root validation errors, and multi-shell `(s1/2, p1/2, p3/2)` folded hole response
    //    on Mg (2s, 2p1/2, 2p3/2 active core) with nonzero off-diagonal `kap_b != kap_k`!
    let (df_mg, cs_mg, cc_mg) = dea_fixture(12, 24, 1, 1, Some(-5.0));
    let mut ip_mg = BTreeMap::new();
    for (&kap, ids) in &cs_mg.core_by_kap {
        ip_mg.insert(kap, IpHoleSelfEnergy::build(&cs_mg, &cc_mg, ids[0]).unwrap());
    }
    let ip_mg = Arc::new(ip_mg);
    let mut mg0 = DeaHamiltonian::new(&cs_mg, &cc_mg, 0, 0).unwrap();
    let mut mg1 = mg0.with_symmetry(1, 1).unwrap();
    let e_ion_mg = mg0.first_ionization_threshold().unwrap();
    let mg_ctx = Arc::new(crate::dcb::cc::dea::DeaHoleContext::new(ip_mg.clone(), None));
    mg0.set_hole_context(mg_ctx.clone(), e_ion_mg).unwrap();
    mg1.set_hole_context(mg_ctx, e_ion_mg).unwrap();
    let n_mg = cs_mg.orbs.len();
    let mut j_mg = vec![0.0; n_mg * n_mg];
    for (p, orb) in cs_mg.orbs.iter().enumerate() {
        j_mg[p * n_mg + p] = (orb.j * (orb.j + 1.0) * (2.0 * orb.j + 1.0)).sqrt();
    }
    let op_j_mg =
        DressedDeaOperator::for_sector_with_hole_response(&mg1, 1, 0, &j_mg, &ip_mg, None).unwrap();
    let mg0_right = mg0.solve_right(1, 1e-8).unwrap();
    let mg1_right = mg1.solve_right(2, 1e-8).unwrap();
    // Passing a root from another symmetry sector or CCSD reference must return Err, never panic.
    assert!(
        mg1.solve_right_with_horizon(1, 1e-8, None, &mg0_right).is_err(),
        "solve_right_with_horizon must reject roots from another symmetry sector"
    );
    assert!(
        mg1.solve_left_from_right(mg0_right.clone(), 1e-8).is_err(),
        "solve_left_from_right must reject roots from another symmetry sector"
    );
    assert!(
        mg1.solve_right_with_horizon(1, 1e-8, None, &r1_right[..1]).is_err(),
        "solve_right_with_horizon must reject roots from another CCSD reference"
    );
    assert!(
        mg1.solve_left_from_right(r1_right[..1].to_vec(), 1e-8).is_err(),
        "solve_left_from_right must reject roots from another CCSD reference"
    );
    // Passing an excited root alone as warm_guesses for `nroots = 1` must still return root #0.
    let from_excited = mg1.solve_right_with_horizon(1, 1e-8, None, &mg1_right[1..2]).unwrap();
    close(
        from_excited[0].energy,
        mg1_right[0].energy,
        1e-7,
        "solve_right_with_horizon(1) seeded with excited root must still find ground root #0",
    );

    let r0_mg = mg0.solve_roots_consistent(&[0], &mg0_right, 1e-12).unwrap();
    let mg_roots = mg1.solve_roots_consistent(&[0, 1], &mg1_right, 1e-12).unwrap();
    for (idx, root) in mg_roots.iter().enumerate() {
        let val = DeaTransitionDensity::between(&mg1, &mg1, 1, root, root)
            .unwrap()
            .expect(&op_j_mg)
            .unwrap();
        let norm_sq = mg1.folded_norm_sq(root).unwrap();
        assert!(norm_sq > 1.0 + 1e-7, "expected nontrivial Mg 4p2h norm, got {norm_sq}");
        close(
            val / j1_norm,
            1.0,
            1e-12,
            &format!("Mg multi-shell DEA(4p2h) Ward identity root #{idx}"),
        );
    }
    // Verify Mg E1 transition with folded 4p2h response is finite and differs measurably from bare.
    let op_e1_mg =
        DressedDeaOperator::for_sector_with_hole_response(&mg0, 1, 1, &cs_mg.z_e1, &ip_mg, None)
            .unwrap();

    // Verify `release_action_plans()` preserves `folded_norm_sq` and exact Ward/E1 contraction!
    let pre_norm0 = mg1.folded_norm_sq(&mg_roots[0]).unwrap();
    let pre_norm1 = mg1.folded_norm_sq(&mg_roots[1]).unwrap();
    mg0.release_action_plans();
    mg1.release_action_plans();
    assert_eq!(
        mg1.folded_norm_sq(&mg_roots[0]).unwrap().to_bits(),
        pre_norm0.to_bits(),
        "folded_norm_sq must be preserved bit-for-bit after release_action_plans root #0"
    );
    assert_eq!(
        mg1.folded_norm_sq(&mg_roots[1]).unwrap().to_bits(),
        pre_norm1.to_bits(),
        "folded_norm_sq must be preserved bit-for-bit after release_action_plans root #1"
    );
    let post_ward1 = DeaTransitionDensity::between(&mg1, &mg1, 1, &mg_roots[1], &mg_roots[1])
        .unwrap()
        .expect(&op_j_mg)
        .unwrap();
    close(
        post_ward1 / j1_norm,
        1.0,
        1e-12,
        "Mg DEA(4p2h) Ward identity after release_action_plans",
    );

    let e1_ab = DeaTransitionDensity::between(&mg0, &mg1, 1, &r0_mg[0], &mg_roots[1])
        .unwrap()
        .expect(&op_e1_mg)
        .unwrap();
    let e1_ba = DeaTransitionDensity::between(&mg1, &mg0, 1, &mg_roots[1], &r0_mg[0])
        .unwrap()
        .expect(&op_e1_mg)
        .unwrap();
    let _ = df_mg;
    assert!(e1_ab.is_finite() && e1_ba.is_finite() && e1_ab.abs() > 0.1 && e1_ba.abs() > 0.1);
}

#[test]
fn test_dea_warm_start_bounded_to_davidson_workspace() {
    let (_df, cs, cc) = dea_fixture(4, 9, 1, 3, None);
    let sec = DeaHamiltonian::new(&cs, &cc, 1, 1).unwrap();
    let dim = sec.dimension();
    assert!(dim > 55, "expected Be (1, 1) DEA dimension > 55, got {dim}");
    let ref_root = sec.solve_right(1, 1e-8).unwrap();
    // Construct 55 linearly independent warm guesses (> Davidson's 48-vector workspace for 1 root)
    // supported only on high-lying basis states; solver must not panic and must still find root #0.
    let oversized_warm: Vec<crate::dcb::cc::dea::DeaRightRoot> = (0..55)
        .map(|k| {
            let mut v = vec![0.0; dim];
            v[dim - 1 - k] = 1.0;
            let mut root = ref_root[0].clone();
            root.energy = 10.0 + k as f64;
            root.right = v;
            root
        })
        .collect();
    let got = sec.solve_right_with_horizon(1, 1e-8, None, &oversized_warm).unwrap();
    close(
        got[0].energy,
        ref_root[0].energy,
        1e-7,
        "solve_right_with_horizon(1) with 55 > 48 warm guesses must stay bounded and find root #0",
    );
    // Invalid horizon cutoffs or non-finite/non-positive guard tolerances must be rejected.
    assert!(sec.solve_right_with_horizon(1, 1e-8, Some((-100.0, f64::INFINITY)), &[]).is_err());
    assert!(sec.solve_right_with_horizon(1, 1e-8, Some((-100.0, 0.0)), &[]).is_err());
    assert!(sec.solve_right_with_horizon(1, 1e-8, Some((f64::NAN, 1e-4)), &[]).is_err());

    // Biorthogonal transition strength must enforce (-1)^{J_a - J_b} ab * ba >= 0 rather than
    // silently taking sqrt(|ab * ba|) on negative line strengths.
    use crate::dcb::cc::dea::biorthogonal_reduced_magnitude;
    close(biorthogonal_reduced_magnitude(1, 1, 2.0, 2.0).unwrap(), 2.0, 1e-14, "J=1->1 same sign");
    close(
        biorthogonal_reduced_magnitude(0, 1, 2.0, -2.0).unwrap(),
        2.0,
        1e-14,
        "J=0->1 opposite sign",
    );
    close(
        biorthogonal_reduced_magnitude(1, 1, 1e-12, -1e-12).unwrap(),
        0.0,
        1e-14,
        "roundoff-level negative strength clamps to zero",
    );
    assert!(biorthogonal_reduced_magnitude(1, 1, 0.5, -0.5).is_err());
    assert!(biorthogonal_reduced_magnitude(0, 1, 0.5, 0.5).is_err());
}

#[test]
fn test_dea_4p2h_cbs_remainder_matches_ward_and_finite_field_oracle() {
    use crate::dcb::cc::tensor::{lift, phase, triangle};
    use crate::dcb::fno::CoreHoleMp2CbsRemainder;
    use crate::dcb::ip_ccsd::{IpHoleSelfEnergy, IpMatrix};
    use colmat::Par;
    use std::collections::BTreeMap;
    use std::sync::Arc;

    // Compact Mg^{2+} (`2s, 2p1/2, 2p3/2` active core): small FNO (`l=1, nv=1`) vs larger CBS
    // (`l=2, nv=2`) gives a strictly nonzero `CoreHoleMp2CbsRemainder` across three distinct core
    // shells whose M1 and HFS-M1 moments differ dramatically from intermediate `2h1p` states.
    let mut radial = DcbConfig::coulomb_only(12, Some(24), 2);
    radial.n_spans = 14;
    radial.r_max = 20.0;
    radial.l_max = 2;
    let df = DiracFockAtom::solve(radial);
    assert!(df.scf_converged);
    let cutoff = Some(-5.0);
    let cfg_small = LccsdConfig {
        breit_mode: Default::default(),
        l_max: 1,
        n_virt_per_kappa: 1,
        k_max: 2,
        kernel_rank_tol: 1e-13,
        max_iters: 160,
        tol: 5e-15,
        mixing: 0.55,
        core_min_energy_au: cutoff,
        ..Default::default()
    };
    let cfg_big = LccsdConfig {
        breit_mode: Default::default(),
        l_max: 2,
        n_virt_per_kappa: 2,
        k_max: 4,
        kernel_rank_tol: 1e-13,
        max_iters: 160,
        tol: 5e-15,
        mixing: 0.55,
        core_min_energy_au: cutoff,
        ..Default::default()
    };
    let cs = CoulombSpace::build(&df, &cfg_small);
    let cs_big = CoulombSpace::build(&df, &cfg_big);
    let cc = solve_ccsd_core(&cs, &cfg_small);
    assert!(cc.core.final_residual <= cfg_small.tol);

    let rem = Arc::new(CoreHoleMp2CbsRemainder::compute(&cs_big, &cs));
    assert!(
        rem.cbs_2h1p.channels.values().any(|ch| ch.v_proj.is_some()),
        "expected at least one CBS bare MP2 channel to exercise certified Möbius-Lanczos compression"
    );
    let zero_rem = Arc::new(CoreHoleMp2CbsRemainder::compute(&cs, &cs));

    let mut ip_map = BTreeMap::new();
    let mut ip_mats = BTreeMap::new();
    for (&kap, ids) in &cs.core_by_kap {
        ip_map.insert(kap, IpHoleSelfEnergy::build(&cs, &cc, ids[0]).unwrap());
        ip_mats.insert(kap, IpMatrix::build(&cs, &cc, ids[0]).unwrap());
    }
    let ip_tables = Arc::new(ip_map);

    let mut s0 = DeaHamiltonian::new(&cs, &cc, 0, 0).unwrap();
    let mut s1 = s0.with_symmetry(1, 1).unwrap();
    let e_ion = s0.first_ionization_threshold().unwrap();
    let ctx =
        Arc::new(crate::dcb::cc::dea::DeaHoleContext::new(ip_tables.clone(), Some(rem.clone())));
    s0.set_hole_context(ctx.clone(), e_ion).unwrap();
    s1.set_hole_context(ctx, e_ion).unwrap();

    let r0_right = s0.solve_right(1, 1e-8).unwrap();
    let r1_right = s1.solve_right(1, 1e-8).unwrap();
    let root0 = &s0.solve_roots_consistent(&[0], &r0_right, 1e-13).unwrap()[0];
    let root1 = &s1.solve_roots_consistent(&[0], &r1_right, 1e-13).unwrap()[0];

    // Also solve the same sector with zero remainder (`cs` vs `cs`) to confirm exact vanishing.
    let mut s1_zero = DeaHamiltonian::new(&cs, &cc, 1, 1).unwrap();
    let mut s1_none = DeaHamiltonian::new(&cs, &cc, 1, 1).unwrap();
    s1_zero.set_ip_hole_self_energy(ip_tables.clone(), Some(zero_rem.clone()), e_ion).unwrap();
    s1_none.set_ip_hole_self_energy(ip_tables.clone(), None, e_ion).unwrap();
    let root1_zero = &s1_zero
        .solve_roots_consistent(&[0], &s1_zero.solve_right(1, 1e-8).unwrap(), 1e-13)
        .unwrap()[0];
    let root1_none = &s1_none
        .solve_roots_consistent(&[0], &s1_none.solve_right(1, 1e-8).unwrap(), 1e-13)
        .unwrap()[0];
    close(root1_zero.energy, root1_none.energy, 1e-14, "CBS-minus-FNO vanishes identically at CBS");
    assert!(
        (root1.energy - root1_none.energy).abs() > 1e-7,
        "expected nontrivial CBS energy shift, got {}",
        (root1.energy - root1_none.energy).abs()
    );

    // 1. Exact rotational Ward identity `O = J` with nonzero `CoreHoleMp2CbsRemainder`.
    let build_j = |orbs: &[crate::dcb::all_order::ActiveOrb]| -> Vec<f64> {
        let n = orbs.len();
        let mut j = vec![0.0; n * n];
        for (p, orb) in orbs.iter().enumerate() {
            j[p * n + p] = (orb.j * (orb.j + 1.0) * (2.0 * orb.j + 1.0)).sqrt();
        }
        j
    };
    let j_fno = build_j(&cs.orbs);
    let j_cbs = build_j(&rem.cbs_2h1p.orbs);
    let op_j = DressedDeaOperator::for_sector_with_hole_response(
        &s1,
        1,
        0,
        &j_fno,
        &ip_tables,
        Some((rem.as_ref(), &j_cbs)),
    )
    .unwrap();
    let j1_norm = (1.0_f64 * 2.0 * 3.0).sqrt();
    let ward =
        DeaTransitionDensity::between(&s1, &s1, 1, root1, root1).unwrap().expect(&op_j).unwrap();
    close(ward / j1_norm, 1.0, 1e-12, "DEA(4p2h)+CBS rotational Ward identity O=J");

    // 2. Exact finite-field Hellmann-Feynman oracle with nonzero `CoreHoleMp2CbsRemainder` for
    //    BOTH M1 (`g_J`) and HFS-M1, explicitly proving superiority over naive `cbs_overlap * o11`.
    let s1_bare = DeaHamiltonian::new(&cs, &cc, 1, 1).unwrap();
    let n_p = s1_bare.dimension();
    let np2 = s1_bare.pairs.len();
    let mut h_pp = Mat::zeros(n_p, n_p);
    for c in 0..n_p {
        let mut e = vec![0.0; n_p];
        e[c] = 1.0;
        let col = s1_bare.apply(&e);
        for r in 0..n_p {
            h_pp[(r, c)] = col[r];
        }
    }
    // Group `3p1h` rows by `(triple_id, kap)` matching `DeaHamiltonian`'s hole self-energy blocks.
    let mut by_tk: BTreeMap<(usize, i32), Vec<(usize, usize)>> = BTreeMap::new();
    for (idx, dt) in s1.triples.iter().enumerate() {
        let kap = cs.orbs[dt.i].kappa;
        let h_loc = ip_mats[&kap].singles.iter().position(|&c| c == dt.i).unwrap();
        by_tk.entry((dt.triple, kap)).or_default().push((idx, h_loc));
    }
    // Build `H_PP + Delta_2p1h` (energy-independent) and assemble explicit CCSD, CBS, and FNO
    // `Q`-space blocks for each `(triple_id, kap)`.
    let mut h_pp_with_2p1h = h_pp.clone();
    for (&(_, kap), h_list) in &by_tk {
        for &(t_idx, h_loc) in h_list {
            let cid = ip_mats[&kap].singles[h_loc];
            let oc = &cs.orbs[cid];
            h_pp_with_2p1h[(np2 + t_idx, np2 + t_idx)] +=
                rem.delta_2p1h_removal_au.get(&(oc.n, oc.kappa)).copied().unwrap_or(0.0);
        }
    }

    let m1_fno = reduced_magnetic_dipole_matrix(&df, &cs);
    let m1_cbs = reduced_magnetic_dipole_on_orbs(&df, &rem.cbs_2h1p.orbs);
    let nuc = UniformBall::from_nuclear_model(&df.cfg.nuclear);
    let hfs_fno = reduced_m1_matrix(&df, &cs, nuc);
    let hfs_cbs = reduced_m1_on_orbs(&df, &rem.cbs_2h1p.orbs, nuc);

    let jb = 1.0_f64;
    let jk = 1.0_f64;
    let rank_f = 1.0_f64;
    let to_mat = |flat: &[f64], n: usize| Mat::from_fn(n, n, |r, c| flat[r * n + c]);

    for (op_name, o_fno, o_cbs) in [("M1", &m1_fno, &m1_cbs), ("HFS-M1", &hfs_fno, &hfs_cbs)] {
        let op_dea = DressedDeaOperator::for_sector_with_hole_response(
            &s1,
            1,
            0,
            o_fno,
            &ip_tables,
            Some((rem.as_ref(), o_cbs)),
        )
        .unwrap();
        let got_folded = DeaTransitionDensity::between(&s1, &s1, 1, root1, root1)
            .unwrap()
            .expect(&op_dea)
            .unwrap();

        // Confirm zero-remainder (`cs` vs `cs`) matches `None` to machine precision.
        let op_zero = DressedDeaOperator::for_sector_with_hole_response(
            &s1_zero,
            1,
            0,
            o_fno,
            &ip_tables,
            Some((zero_rem.as_ref(), o_fno)),
        )
        .unwrap();
        let op_none = DressedDeaOperator::for_sector_with_hole_response(
            &s1_none, 1, 0, o_fno, &ip_tables, None,
        )
        .unwrap();
        let val_zero = DeaTransitionDensity::between(&s1_zero, &s1_zero, 1, root1_zero, root1_zero)
            .unwrap()
            .expect(&op_zero)
            .unwrap();
        let val_none = DeaTransitionDensity::between(&s1_none, &s1_none, 1, root1_none, root1_none)
            .unwrap()
            .expect(&op_none)
            .unwrap();
        close(val_zero, val_none, 1e-13, &format!("CBS-minus-FNO {op_name} vanishes at CBS"));

        // Compute naive `cbs_overlap * o11` value on the same CBS root to confirm this test
        // strongly discriminates exact `2h1p` intermediate response from diagonal hole scaling.
        let op_no_cbs_resp =
            DressedDeaOperator::for_sector_with_hole_response(&s1, 1, 0, o_fno, &ip_tables, None)
                .unwrap();
        let without_cbs_resp = DeaTransitionDensity::between(&s1, &s1, 1, root1, root1)
            .unwrap()
            .expect(&op_no_cbs_resp)
            .unwrap();
        let norm_sq = s1.folded_norm_sq(root1).unwrap();
        let mut naive_cbs_hole = 0.0_f64;
        for (&(tid, kap), h_list) in &by_tk {
            let sh = s1.triples_basis[tid].shells;
            let e_3p =
                cs.orbs[sh[0]].energy_au + cs.orbs[sh[1]].energy_au + cs.orbs[sh[2]].energy_au;
            let eps_t = root1.energy - e_3p;
            let jo = crate::dcb::bspline::j_from_kappa(kap);
            let jp = 0.5 * f64::from(s1.triples_basis[tid].j2);
            let hole_lift = phase(jp + jo - jb + jp + jo - jk) * lift(jo, jo, jp, jb, jk, rank_f);
            let (_, dsc) = rem.cbs_2h1p.eval_sigma_and_overlap_2h1p(kap, eps_t);
            let (_, dsf) = rem.fno_2h1p.eval_sigma_and_overlap_2h1p(kap, eps_t);
            let nh = ip_mats[&kap].singles.len();
            for &(t_idx, h_loc) in h_list {
                let cid = ip_mats[&kap].singles[h_loc];
                let o11 = -phase(rank_f) * op_dea.z_ref()[(cid, cid)];
                naive_cbs_hole += root1.left[np2 + t_idx]
                    * root1.right[np2 + t_idx]
                    * hole_lift
                    * (dsc[h_loc * nh + h_loc] - dsf[h_loc * nh + h_loc])
                    * o11;
            }
        }
        let naive_approx = without_cbs_resp + naive_cbs_hole / norm_sq;

        // Build `O_PP` and explicit perturbed Schur complements for `H_eff(omega; s)`:
        //   H_eff(omega; s) = H_PP(s) + Delta_2p1h
        //                     + Schur_CCSD(omega; s)
        //                     + Schur_CBS(omega; s) - Schur_FNO(omega; s).
        let op_pp = DressedDeaOperator::for_sector(&s1_bare, 1, 0, o_fno).unwrap();
        let mut o_pp = Mat::zeros(n_p, n_p);
        let mut e_r = vec![0.0; n_p];
        let mut e_c = vec![0.0; n_p];
        for c in 0..n_p {
            e_c[c] = 1.0;
            for r in 0..n_p {
                e_r[r] = 1.0;
                o_pp[(r, c)] =
                    DeaTransitionDensity::from_vectors(&s1_bare, &s1_bare, 1, &e_r, &e_c)
                        .unwrap()
                        .expect(&op_pp)
                        .unwrap();
                e_r[r] = 0.0;
            }
            e_c[c] = 0.0;
        }
        let m_cbs = to_mat(o_cbs, rem.cbs_2h1p.orbs.len());
        let m_fno = to_mat(o_fno, rem.fno_2h1p.orbs.len());

        struct QSpaceMats {
            h_pq: Mat<f64>,
            h_qp: Mat<f64>,
            h_qq: Mat<f64>,
            o_pq: Mat<f64>,
            o_qp: Mat<f64>,
            o_qq: Mat<f64>,
        }

        // Helper building explicit `(h_pq, h_qp, h_qq, o_pq, o_qp, o_qq)` for one `Q` space
        // (CCSD, bare CBS, or bare FNO).
        let build_q_space = |kind: usize| -> QSpaceMats {
            let mut q_meta = Vec::new();
            let mut n_q = 0usize;
            for &(tid, kap) in by_tk.keys() {
                let n2 = match kind {
                    0 => ip_mats[&kap].pairs.len(),
                    1 => rem.cbs_2h1p.channels[&kap].pairs.len(),
                    _ => rem.fno_2h1p.channels[&kap].pairs.len(),
                };
                let sh = s1.triples_basis[tid].shells;
                let e_3p =
                    cs.orbs[sh[0]].energy_au + cs.orbs[sh[1]].energy_au + cs.orbs[sh[2]].energy_au;
                q_meta.push((tid, kap, n_q, n2, e_3p));
                n_q += n2;
            }
            let mut h_pq = Mat::zeros(n_p, n_q);
            let mut h_qp = Mat::zeros(n_q, n_p);
            let mut h_qq = Mat::zeros(n_q, n_q);
            let mut o_pq = Mat::zeros(n_p, n_q);
            let mut o_qp = Mat::zeros(n_q, n_p);
            let mut o_qq = Mat::zeros(n_q, n_q);
            for &(tid, kap, off, n2, e_3p) in &q_meta {
                let h_list = &by_tk[&(tid, kap)];
                match kind {
                    0 => {
                        let m = &ip_mats[&kap];
                        let n1 = m.singles.len();
                        for &(t_idx, h_loc) in h_list {
                            for k2 in 0..n2 {
                                h_pq[(np2 + t_idx, off + k2)] = m.h[(h_loc, n1 + k2)];
                                h_qp[(off + k2, np2 + t_idx)] = m.h[(n1 + k2, h_loc)];
                            }
                        }
                        for (p_idx, q_idx, val) in
                            crate::dcb::cc::dea::hole_coupling::h2p_q_block_entries(
                                &s1.hbar,
                                1,
                                &s1.pairs,
                                &s1.triples_basis[tid],
                                kap,
                                &m.pairs,
                            )
                        {
                            h_pq[(p_idx, off + q_idx)] += val;
                        }
                        for c2 in 0..n2 {
                            for r2 in 0..n2 {
                                h_qq[(off + r2, off + c2)] =
                                    m.h[(n1 + r2, n1 + c2)] + if r2 == c2 { e_3p } else { 0.0 };
                            }
                        }
                    }
                    _ => {
                        let sp = if kind == 1 { &rem.cbs_2h1p } else { &rem.fno_2h1p };
                        let ch = &sp.channels[&kap];
                        for &(t_idx, h_loc) in h_list {
                            for k2 in 0..n2 {
                                h_pq[(np2 + t_idx, off + k2)] = ch.v_pq[(h_loc, k2)];
                                h_qp[(off + k2, np2 + t_idx)] = ch.v_pq[(h_loc, k2)];
                            }
                        }
                        for k2 in 0..n2 {
                            h_qq[(off + k2, off + k2)] = ch.e_q[k2] + e_3p;
                        }
                    }
                }
            }
            // Active `2h1p` hole operator blocks (same `triple_id`).
            for &(tid_b, kap_b, off_b, nb2, _) in &q_meta {
                let jo = crate::dcb::bspline::j_from_kappa(kap_b);
                let jp = 0.5 * f64::from(s1.triples_basis[tid_b].j2);
                let h_b = &by_tk[&(tid_b, kap_b)];
                for &(tid_k, kap_k, off_k, nk2, _) in &q_meta {
                    if tid_b != tid_k {
                        continue;
                    }
                    let ji = crate::dcb::bspline::j_from_kappa(kap_k);
                    if !triangle(jo, ji, rank_f) {
                        continue;
                    }
                    let hole_lift =
                        phase(jp + jo - jb + jp + ji - jk) * lift(jo, ji, jp, jb, jk, rank_f);
                    if hole_lift == 0.0 {
                        continue;
                    }
                    let (nb1, nk1, ip_op) = match kind {
                        0 => {
                            let mb = &ip_mats[&kap_b];
                            let mk = &ip_mats[&kap_k];
                            let t = crate::dcb::ip_ccsd::operator::IpTensor::new(
                                &cs,
                                &cc,
                                kap_b,
                                &mb.singles,
                                &mb.pairs,
                                kap_k,
                                &mk.singles,
                                &mk.pairs,
                                1,
                                op_dea.z_ref(),
                                op_dea.drive_ref(),
                            )
                            .to_dense();
                            (mb.singles.len(), mk.singles.len(), t)
                        }
                        _ => {
                            let (sp, omat) = if kind == 1 {
                                (&rem.cbs_2h1p, &m_cbs)
                            } else {
                                (&rem.fno_2h1p, &m_fno)
                            };
                            let nb1 = sp.channels[&kap_b].singles.len();
                            let nk1 = sp.channels[&kap_k].singles.len();
                            let t = crate::dcb::ip_ccsd::operator::IpTensor::bare(
                                sp, kap_b, kap_k, 1, omat,
                            )
                            .to_dense();
                            (nb1, nk1, t)
                        }
                    };
                    let h_k = &by_tk[&(tid_k, kap_k)];
                    for &(t_idx, h_loc) in h_b {
                        for k2 in 0..nk2 {
                            o_pq[(np2 + t_idx, off_k + k2)] += hole_lift * ip_op[(h_loc, nk1 + k2)];
                        }
                    }
                    for &(t_idx, h_loc) in h_k {
                        for r2 in 0..nb2 {
                            o_qp[(off_b + r2, np2 + t_idx)] += hole_lift * ip_op[(nb1 + r2, h_loc)];
                        }
                    }
                    for c2 in 0..nk2 {
                        for r2 in 0..nb2 {
                            o_qq[(off_b + r2, off_k + c2)] +=
                                hole_lift * ip_op[(nb1 + r2, nk1 + c2)];
                        }
                    }
                }
            }
            // Active `3p` spectator-`2h1p` blocks (`kap_b == kap_k`, `delta_{r2, c2}`).
            let z_mat = op_dea.z_ref();
            for &(tid_b, kap_b, off_b, n2, _) in &q_meta {
                let tb = &s1.triples_basis[tid_b];
                let po = 0.5 * f64::from(tb.j2);
                let jh = crate::dcb::bspline::j_from_kappa(kap_b);
                for &(tid_k, kap_k, off_k, _, _) in &q_meta {
                    if kap_b != kap_k {
                        continue;
                    }
                    let tk = &s1.triples_basis[tid_k];
                    let pi = 0.5 * f64::from(tk.j2);
                    let outer_lift = lift(po, pi, jh, jb, jk, rank_f);
                    if outer_lift == 0.0 {
                        continue;
                    }
                    let mut v3 = 0.0;
                    for pb in &tb.peel {
                        let jo = cs.orbs[pb.spectator].j;
                        for pk in &tk.peel {
                            if pb.p != pk.p || pb.q != pk.q || pb.j != pk.j {
                                continue;
                            }
                            let ji = cs.orbs[pk.spectator].j;
                            let jpq = pb.j as f64;
                            let sw = phase(jpq + jo - po + jpq + ji - pi);
                            let l3 = sw * lift(jo, ji, jpq, po, pi, rank_f);
                            v3 += pb.weight
                                * pk.weight
                                * outer_lift
                                * l3
                                * z_mat[(pb.spectator, pk.spectator)];
                        }
                    }
                    if v3 != 0.0 {
                        for k2 in 0..n2 {
                            o_qq[(off_b + k2, off_k + k2)] += v3;
                        }
                    }
                }
            }
            QSpaceMats { h_pq, h_qp, h_qq, o_pq, o_qp, o_qq }
        };

        let q_ccsd = build_q_space(0);
        let q_cbs = build_q_space(1);
        let q_fno = build_q_space(2);

        let eval_lowest_cbs = |s: f64| -> f64 {
            let h_pp_s = Mat::from_fn(n_p, n_p, |r, c| h_pp_with_2p1h[(r, c)] + s * o_pp[(r, c)]);
            let schur = |q: &QSpaceMats, omega: f64| -> Mat<f64> {
                let QSpaceMats { h_pq, h_qp, h_qq, o_pq, o_qp, o_qq } = q;
                let n_q = h_qq.nrows();
                let hpq_s = Mat::from_fn(n_p, n_q, |r, c| h_pq[(r, c)] + s * o_pq[(r, c)]);
                let hqp_s = Mat::from_fn(n_q, n_p, |r, c| h_qp[(r, c)] + s * o_qp[(r, c)]);
                let m_q = Mat::from_fn(n_q, n_q, |r, c| {
                    (if r == c { omega } else { 0.0 }) - h_qq[(r, c)] - s * o_qq[(r, c)]
                });
                let x = crate::linalg::LuFactor::new(&m_q).solve_mat(&hqp_s).unwrap();
                crate::linalg::matmul(&hpq_s, &x)
            };
            let mut omega = root1.energy;
            for _ in 0..24 {
                let d_cc = schur(&q_ccsd, omega);
                let d_cbs = schur(&q_cbs, omega);
                let d_fno = schur(&q_fno, omega);
                let h_eff = Mat::from_fn(n_p, n_p, |r, c| {
                    h_pp_s[(r, c)] + d_cc[(r, c)] + d_cbs[(r, c)] - d_fno[(r, c)]
                });
                let eig = h_eff.as_ref().eigen(Par::Seq).unwrap();
                let e_new = (0..n_p)
                    .filter_map(|i| {
                        let v = eig.S()[i];
                        (v.im.abs() < 1e-9 && v.re.is_finite()).then_some(v.re)
                    })
                    .fold(f64::INFINITY, f64::min);
                let diff = (e_new - omega).abs();
                omega = e_new;
                if diff < 1e-14 {
                    break;
                }
            }
            omega
        };
        close(eval_lowest_cbs(0.0), root1.energy, 1e-12, &format!("CBS H_eff(s=0) ({op_name})"));
        let scale = (1.0 / got_folded.abs()).clamp(1.0, 10.0);
        let lc = 2e-5 * scale;
        let lf = 1e-5 * scale;
        let dc = (eval_lowest_cbs(lc) - eval_lowest_cbs(-lc)) / (2.0 * lc);
        let df_d = (eval_lowest_cbs(lf) - eval_lowest_cbs(-lf)) / (2.0 * lf);
        let ff = (4.0 * df_d - dc) / 3.0;
        let rel_err = ((got_folded - ff) / ff).abs();
        let rel_naive = ((naive_approx - ff) / ff).abs();
        eprintln!(
            "DEA(4p2h)+CBS {op_name}: got={got_folded:.15e} ff={ff:.15e} naive={naive_approx:.15e} rel_err={rel_err:.3e} rel_naive={rel_naive:.3e}"
        );
        assert!(
            rel_err < 1e-9,
            "DEA(4p2h)+CBS {op_name} must match finite-field derivative to 1e-9, got {rel_err:.3e}"
        );
        assert!(
            rel_naive > 1e-9 && rel_naive > 50.0 * rel_err,
            "DEA(4p2h)+CBS {op_name} test must distinguish exact intermediate 2h1p response from diagonal hole scaling (rel_naive={rel_naive:.3e}, rel_err={rel_err:.3e})"
        );
    }

    // 3. Odd-parity `E1` transition `(0, 0) <-> (1, 1)` with nonzero `CoreHoleMp2CbsRemainder`:
    //    verify nonzero CBS-minus-FNO response and exact agreement between fast `contract_hole_rho`
    //    and entry-by-entry `eval_delta` at `delta_omega = E_0 - E_1 != 0`.
    let op_e1_cbs = DressedDeaOperator::for_sector_with_hole_response(
        &s0,
        1,
        1,
        &cs.z_e1,
        &ip_tables,
        Some((rem.as_ref(), &rem.cbs_2h1p.z_e1)),
    )
    .unwrap();
    let op_e1_none =
        DressedDeaOperator::for_sector_with_hole_response(&s0, 1, 1, &cs.z_e1, &ip_tables, None)
            .unwrap();
    let e1_with = DeaTransitionDensity::between(&s0, &s1, 1, root0, root1)
        .unwrap()
        .expect(&op_e1_cbs)
        .unwrap();
    let e1_without = DeaTransitionDensity::between(&s0, &s1, 1, root0, root1)
        .unwrap()
        .expect(&op_e1_none)
        .unwrap();
    eprintln!(
        "DEA(4p2h)+CBS E1: with={e1_with:.12e} without={e1_without:.12e} diff={:.3e}",
        (e1_with - e1_without).abs()
    );
    assert!(
        (e1_with - e1_without).abs() > 1e-11,
        "expected measurable odd-parity E1 CBS-minus-FNO hole response on 3_1S0->3_3P1: with={e1_with} without={e1_without}"
    );

    let ip_e1 = crate::dcb::ip_ccsd::DressedIpOperator::build(
        &cs,
        &cc,
        &ip_tables,
        Some((rem.as_ref(), &rem.cbs_2h1p.z_e1)),
        1,
        1,
        &cs.z_e1,
        op_e1_cbs.z_ref(),
        op_e1_cbs.drive_ref(),
    )
    .unwrap();
    let delta_omega = root0.energy - root1.energy;
    let mut hole_rho = BTreeMap::new();
    let mut direct_sum = 0.0_f64;
    for &(kb, kk) in &[(-1, 1), (-1, -2), (1, -1), (-2, -1)] {
        let mut bucket = std::collections::HashMap::new();
        for &(eps_k, w) in &[(-0.35_f64, 0.7_f64), (-0.15_f64, -0.4_f64)] {
            bucket.insert(eps_k.to_bits(), crate::dcb::ip_ccsd::operator::HoleRhoBlock::Scalar(w));
            let d = ip_e1.eval_delta(kb, kk, 1, 1, eps_k + delta_omega, eps_k).unwrap();
            direct_sum += w * d[(0, 0)];
        }
        hole_rho.insert((kb, kk), bucket);
    }
    let fast_sum = ip_e1.contract_hole_rho(&hole_rho, delta_omega).unwrap();
    close(
        fast_sum,
        direct_sum,
        1e-13,
        "CBS-augmented E1 contract_hole_rho vs entry-by-entry eval_delta",
    );
}

#[test]
fn test_beryllium_breit_and_recoil_double_attachment_matches_determinants() {
    use crate::dcb::breit::BreitMode;
    use crate::dcb::slater_oracle::{breit_core, breit_fixture};
    let (df, cs, cfg) = breit_fixture(
        4,
        9,
        2,
        1,
        2,
        BreitMode::FullStaticBreit,
        crate::dcb::RecoilMode::RelativisticShabaev,
    );
    let cc = breit_core(&cs, &cfg);
    let o = Oracle::with_breit(&df, &cs, &cc);
    let dets = electron_determinants(&cs, &o, 4, 0, Some(1), 1);
    let p = Projection::from_determinants(&o, dets);
    let base = DeaHamiltonian::new(&cs, &cc, 0, 1).unwrap();
    let mut errors = [0.0_f64; 3];
    for j in 0..=2 {
        let sec = base.with_symmetry(j, 1).unwrap();
        let u = dea_columns_at(&o, &p.dets, &sec, 0);
        let mut h = matmul_tr_a(&u, &matmul(&p.h, &u));
        for i in 0..h.nrows() {
            h[(i, i)] -= cc.e_corr_core_au;
        }
        for i in 0..h.nrows() {
            let mut unit = vec![0.0; h.nrows()];
            unit[i] = 1.0;
            for (r, x) in sec.apply(&unit).into_iter().enumerate() {
                errors[0] = errors[0].max((x - h[(r, i)]).abs());
            }
            for (r, x) in sec.apply_transpose(&unit).into_iter().enumerate() {
                errors[1] = errors[1].max((x - h[(i, r)]).abs());
            }
        }
        // Pick the lowest attachment pole in the literal determinant projection.
        let eig = h.eigen(Par::Seq).unwrap();
        let want = (0..h.nrows())
            .map(|i| eig.S()[i])
            .filter(|e| e.im.abs() < 1e-12)
            .map(|e| e.re)
            .min_by(f64::total_cmp)
            .unwrap();
        let got = sec.solve_right(1, 2e-13).unwrap()[0].energy;
        errors[2] = errors[2].max((got - want).abs());
    }
    for error in errors {
        close(error, 0.0, 1e-13, "Be full-Breit and recoil DEA");
    }
    eprintln!(
        "Be full-Breit DEA: forward {:.3e}, transpose {:.3e}, root {:.3e} Ha",
        errors[0], errors[1], errors[2]
    );
}

#[test]
fn test_beryllium_recoil_double_attachment_matches_fci() {
    use crate::dcb::breit::BreitMode;
    use crate::dcb::slater_oracle::{breit_core, breit_fixture};
    let (mut df, _, cfg) = breit_fixture(
        4,
        9,
        2,
        1,
        1,
        BreitMode::FullStaticBreit,
        crate::dcb::RecoilMode::RelativisticShabaev,
    );
    // The only 4p2h determinant fills the s1/2 and p1/2 doublets and has even parity.
    df.spectrum.remove(&-2);
    let cs = CoulombSpace::build(&df, &cfg);
    let cc = breit_core(&cs, &cfg);
    let o = Oracle::with_breit(&df, &cs, &cc);
    let dets = electron_determinants(&cs, &o, 4, 0, Some(1), 2);
    let (fci, _) = symmetric_eigen(&normal_hamiltonian(&cs, &o, &dets));
    let mut energies = Vec::new();
    for j in 0..=1 {
        let sector = DeaHamiltonian::new(&cs, &cc, j, 1).unwrap();
        energies.extend(
            sector.solve_right(sector.dimension(), 1e-14).unwrap().iter().map(|r| r.energy),
        );
    }
    energies.sort_by(f64::total_cmp);
    assert_eq!(energies.len(), fci.len());
    let error = energies
        .iter()
        .zip(fci)
        .fold(0.0_f64, |err, (ccsd, exact)| err.max((ccsd - (exact - cc.e_corr_core_au)).abs()));
    eprintln!("Be recoil odd DEA vs FCI max error {error:.3e} Ha");
    assert!(error < 1e-13);
}

#[test]
fn test_dea_batch_action_and_max_j_pruning_match_single_vector() {
    use crate::dcb::cc::dea::DeaHoleContext;
    use crate::dcb::ip_ccsd::IpHoleSelfEnergy;
    use std::collections::BTreeMap;
    use std::sync::Arc;

    let (_df, cs, cc) = dea_fixture(4, 9, 1, 3, None);
    let sec_full = DeaHamiltonian::new(&cs, &cc, 1, 1).unwrap();
    let mut sec_pruned = DeaHamiltonian::new_for_max_j(&cs, &cc, 1, 1, 1).unwrap();
    let dim = sec_full.dimension();
    assert_eq!(sec_pruned.dimension(), dim);
    assert!(dim >= 5, "expected Be (1, 1) DEA dimension >= 5, got {dim}");

    let make_probes = |n_vecs: usize| -> Vec<Vec<f64>> {
        (0..n_vecs)
            .map(|k| {
                let mut v: Vec<f64> = (0..dim)
                    .map(|i| (((i + 1) * (k + 3)) as f64 * 0.37 + (k as f64) * 1.13).sin())
                    .collect();
                let nrm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
                v.iter_mut().for_each(|x| *x /= nrm);
                v
            })
            .collect()
    };
    let probes = make_probes(5);
    let max_diff = |a: &[f64], b: &[f64]| -> f64 {
        a.iter().zip(b).fold(0.0_f64, |acc, (x, y)| acc.max((x - y).abs()))
    };

    // Pruned `max_j = 1` sector must match unpruned `DeaHamiltonian::new` on action and root.
    let single_fwd: Vec<Vec<f64>> = probes.iter().map(|v| sec_full.apply(v)).collect();
    let single_trn: Vec<Vec<f64>> = probes.iter().map(|v| sec_full.apply_transpose(v)).collect();
    for (k, v) in probes.iter().enumerate() {
        assert!(
            max_diff(&sec_pruned.apply(v), &single_fwd[k]) < 1e-13,
            "new_for_max_j forward mismatch on probe {k}"
        );
        assert!(
            max_diff(&sec_pruned.apply_transpose(v), &single_trn[k]) < 1e-13,
            "new_for_max_j transpose mismatch on probe {k}"
        );
    }
    let e_full = sec_full.solve_right(1, 1e-12).unwrap()[0].energy;
    let e_pruned = sec_pruned.solve_right(1, 1e-12).unwrap()[0].energy;
    close(e_full, e_pruned, 1e-13, "new_for_max_j lowest eigenvalue");

    // Batch sizes 1, 2, 4, 5 (spanning MAX_BATCH = 4) must match single-vector action,
    // both without and with attached `DeaHoleContext`.
    for batch_len in [1usize, 2, 4, 5] {
        let refs: Vec<&[f64]> = probes[..batch_len].iter().map(Vec::as_slice).collect();
        let b_fwd = sec_full.apply_batch(&refs);
        let b_trn = sec_full.apply_transpose_batch(&refs);
        assert_eq!(b_fwd.len(), batch_len);
        assert_eq!(b_trn.len(), batch_len);
        for k in 0..batch_len {
            assert!(
                max_diff(&b_fwd[k], &single_fwd[k]) < 1e-13,
                "base apply_batch(k={batch_len}) mismatch at {k}"
            );
            assert!(
                max_diff(&b_trn[k], &single_trn[k]) < 1e-13,
                "base apply_transpose_batch(k={batch_len}) mismatch at {k}"
            );
        }
    }

    let mut ip_map = BTreeMap::new();
    for (&kap, ids) in &cs.core_by_kap {
        ip_map.insert(kap, IpHoleSelfEnergy::build(&cs, &cc, ids[0]).unwrap());
    }
    let ctx = Arc::new(DeaHoleContext::new(Arc::new(ip_map), None));
    sec_pruned.set_hole_context(ctx, -0.7).unwrap();
    let h_fwd: Vec<Vec<f64>> = probes.iter().map(|v| sec_pruned.apply(v)).collect();
    let h_trn: Vec<Vec<f64>> = probes.iter().map(|v| sec_pruned.apply_transpose(v)).collect();
    for batch_len in [1usize, 2, 4, 5] {
        let refs: Vec<&[f64]> = probes[..batch_len].iter().map(Vec::as_slice).collect();
        let b_fwd = sec_pruned.apply_batch(&refs);
        let b_trn = sec_pruned.apply_transpose_batch(&refs);
        for k in 0..batch_len {
            assert!(
                max_diff(&b_fwd[k], &h_fwd[k]) < 1e-13,
                "hole-SE apply_batch(k={batch_len}) mismatch at {k}"
            );
            assert!(
                max_diff(&b_trn[k], &h_trn[k]) < 1e-13,
                "hole-SE apply_transpose_batch(k={batch_len}) mismatch at {k}"
            );
        }
    }
}

#[test]
fn test_dea_consistent_multi_root_persistent_davidson_matches_fresh_solve() {
    use crate::dcb::cc::dea::DeaHoleContext;
    use crate::dcb::ip_ccsd::IpHoleSelfEnergy;
    use std::collections::BTreeMap;
    use std::sync::Arc;

    let (_df, cs, cc) = dea_fixture(4, 9, 1, 3, None);
    let mut ip_map = BTreeMap::new();
    for (&kap, ids) in &cs.core_by_kap {
        ip_map.insert(kap, IpHoleSelfEnergy::build(&cs, &cc, ids[0]).unwrap());
    }
    let ctx = Arc::new(DeaHoleContext::new(Arc::new(ip_map), None));

    let mut sec = DeaHamiltonian::new(&cs, &cc, 1, 1).unwrap();
    sec.set_hole_context(ctx.clone(), -0.7).unwrap();
    let initial_right = sec.solve_right_with_horizon(2, 1e-4, None, &[]).unwrap();
    let roots = sec.solve_roots_consistent(&[0, 1], &initial_right, 1e-9).unwrap();
    assert_eq!(roots.len(), 2);

    let vec_norm = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
    let mut fresh = DeaHamiltonian::new(&cs, &cc, 1, 1).unwrap();
    fresh.set_hole_context(ctx, -0.7).unwrap();
    for (idx, root) in roots.iter().enumerate() {
        let w = root.hole_omega().expect("consistent root must record hole_omega");
        assert!(
            (w - root.energy).abs() <= 1e-8 * (1.0 + root.energy.abs()),
            "root #{idx} hole_omega={w} != energy={}",
            root.energy
        );
        let lr: f64 = root.left.iter().zip(&root.right).map(|(a, b)| a * b).sum();
        close(lr, 1.0, 1e-10, &format!("root #{idx} biorthogonal L^T R"));

        fresh.set_hole_energy(w).unwrap();
        let hr = fresh.apply(&root.right);
        let ht_l = fresh.apply_transpose(&root.left);
        let r_res = hr
            .iter()
            .zip(&root.right)
            .map(|(a, b)| (a - root.energy * b).powi(2))
            .sum::<f64>()
            .sqrt();
        let l_res = ht_l
            .iter()
            .zip(&root.left)
            .map(|(a, b)| (a - root.energy * b).powi(2))
            .sum::<f64>()
            .sqrt()
            / vec_norm(&root.left);
        assert!(r_res < 1e-8, "root #{idx} right residual {r_res:e}");
        assert!(l_res < 1e-8, "root #{idx} left residual {l_res:e}");

        let ref_roots = fresh.solve_right(idx + 1, 1e-9).unwrap();
        close(
            root.energy,
            ref_roots[idx].energy,
            1e-8,
            &format!("root #{idx} consistent energy vs fresh H(w) solve"),
        );
    }
}

#[test]
fn test_dea_transition_between_differently_pruned_sectors_matches_unpruned() {
    use crate::dcb::cc::dea::{biorthogonal_reduced_magnitude, DeaHoleContext};
    use crate::dcb::ip_ccsd::IpHoleSelfEnergy;
    use std::collections::BTreeMap;
    use std::sync::Arc;

    let (_df, cs, cc) = dea_fixture(4, 9, 1, 3, None);
    let mut s0_p = DeaHamiltonian::new_for_max_j(&cs, &cc, 0, 0, 0).unwrap();
    let mut s1_p = s0_p.with_symmetry(1, 1).unwrap();
    let mut s0_u = DeaHamiltonian::new(&cs, &cc, 0, 0).unwrap();
    let mut s1_u = s0_u.with_symmetry(1, 1).unwrap();
    assert!(
        s0_p.triples_basis.len() < s1_p.triples_basis.len(),
        "expected rebuilt triples_basis beyond max_j=0 ({} vs {})",
        s0_p.triples_basis.len(),
        s1_p.triples_basis.len()
    );

    // Without folded hole self-energy.
    let op_bare_p = DressedDeaOperator::for_sector(&s0_p, 1, 1, &cs.z_e1).unwrap();
    let op_bare_u = DressedDeaOperator::for_sector(&s0_u, 1, 1, &cs.z_e1).unwrap();
    let r0_p = s0_p.solve(1, 1e-12).unwrap();
    let r1_p = s1_p.solve(1, 1e-12).unwrap();
    let r0_u = s0_u.solve(1, 1e-12).unwrap();
    let r1_u = s1_u.solve(1, 1e-12).unwrap();
    let ab_p = DeaTransitionDensity::between(&s0_p, &s1_p, 1, &r0_p[0], &r1_p[0])
        .unwrap()
        .expect(&op_bare_p)
        .unwrap();
    let ba_p = DeaTransitionDensity::between(&s1_p, &s0_p, 1, &r1_p[0], &r0_p[0])
        .unwrap()
        .expect(&op_bare_p)
        .unwrap();
    let ab_u = DeaTransitionDensity::between(&s0_u, &s1_u, 1, &r0_u[0], &r1_u[0])
        .unwrap()
        .expect(&op_bare_u)
        .unwrap();
    let ba_u = DeaTransitionDensity::between(&s1_u, &s0_u, 1, &r1_u[0], &r0_u[0])
        .unwrap()
        .expect(&op_bare_u)
        .unwrap();
    close(ab_p.abs(), ab_u.abs(), 1e-12, "bare pruned |<0||D||1>|");
    close(ba_p.abs(), ba_u.abs(), 1e-12, "bare pruned |<1||D||0>|");
    close(
        biorthogonal_reduced_magnitude(0, 1, ab_p, ba_p).unwrap(),
        biorthogonal_reduced_magnitude(0, 1, ab_u, ba_u).unwrap(),
        1e-12,
        "bare pruned biorthogonal E1 magnitude",
    );

    // With folded IP-CCSD 4p2h hole self-energy.
    let mut ip_map = BTreeMap::new();
    for (&kap, ids) in &cs.core_by_kap {
        ip_map.insert(kap, IpHoleSelfEnergy::build(&cs, &cc, ids[0]).unwrap());
    }
    let ip_tables = Arc::new(ip_map);
    let ctx = Arc::new(DeaHoleContext::new(ip_tables.clone(), None));
    let op_h_p =
        DressedDeaOperator::for_sector_with_hole_response(&s0_p, 1, 1, &cs.z_e1, &ip_tables, None)
            .unwrap();
    let op_h_u =
        DressedDeaOperator::for_sector_with_hole_response(&s0_u, 1, 1, &cs.z_e1, &ip_tables, None)
            .unwrap();
    s0_p.set_hole_context(ctx.clone(), -0.9).unwrap();
    s1_p.set_hole_context(ctx.clone(), -0.7).unwrap();
    s0_u.set_hole_context(ctx.clone(), -0.9).unwrap();
    s1_u.set_hole_context(ctx, -0.7).unwrap();
    let r0_hp = s0_p.solve(1, 1e-12).unwrap();
    let r1_hp = s1_p.solve(1, 1e-12).unwrap();
    let r0_hu = s0_u.solve(1, 1e-12).unwrap();
    let r1_hu = s1_u.solve(1, 1e-12).unwrap();
    let ab_hp = DeaTransitionDensity::between(&s0_p, &s1_p, 1, &r0_hp[0], &r1_hp[0])
        .unwrap()
        .expect(&op_h_p)
        .unwrap();
    let ba_hp = DeaTransitionDensity::between(&s1_p, &s0_p, 1, &r1_hp[0], &r0_hp[0])
        .unwrap()
        .expect(&op_h_p)
        .unwrap();
    let ab_hu = DeaTransitionDensity::between(&s0_u, &s1_u, 1, &r0_hu[0], &r1_hu[0])
        .unwrap()
        .expect(&op_h_u)
        .unwrap();
    let ba_hu = DeaTransitionDensity::between(&s1_u, &s0_u, 1, &r1_hu[0], &r0_hu[0])
        .unwrap()
        .expect(&op_h_u)
        .unwrap();
    close(ab_hp.abs(), ab_hu.abs(), 1e-12, "hole-SE pruned |<0||D||1>|");
    close(ba_hp.abs(), ba_hu.abs(), 1e-12, "hole-SE pruned |<1||D||0>|");
    close(
        biorthogonal_reduced_magnitude(0, 1, ab_hp, ba_hp).unwrap(),
        biorthogonal_reduced_magnitude(0, 1, ab_hu, ba_hu).unwrap(),
        1e-12,
        "hole-SE pruned biorthogonal E1 magnitude",
    );
}

#[test]
fn test_dea_operator_apply_and_transpose_match_expect() {
    use crate::dcb::cc::dea::DeaHoleContext;
    use crate::dcb::ip_ccsd::IpHoleSelfEnergy;
    use std::collections::BTreeMap;
    use std::sync::Arc;

    // Include `core_min_energy_au = None` on Be (1s^2) and Mg (Ne core -> 1s, 2s, 2p, nh=2 in kap=-1)
    // plus Some(-5.0) on Mg to exercise scalar, dense, and multi-shell nh>1 HoleRhoBlock paths
    // across wb == wk and wb != wk!
    for (z, mass, l_max, nv, core_min) in
        [(4u32, 9u32, 1usize, 1usize, None), (12, 24, 1, 1, Some(-5.0)), (12, 24, 1, 1, None)]
    {
        let (df, cs, cc) = dea_fixture(z, mass, l_max, nv, core_min);
        let mut s0 = DeaHamiltonian::new(&cs, &cc, 0, 0).unwrap();
        let mut s1 = s0.with_symmetry(1, 1).unwrap();
        let mut s2 = s0.with_symmetry(2, 0).unwrap();
        let m1 = reduced_m1_matrix(&df, &cs, UniformBall::from_nuclear_model(&df.cfg.nuclear));
        let e2 = reduced_e2_matrix(&df, &cs);

        // Deterministic non-sparse test vectors so all 5 blocks are exercised.
        let mk_vec = |dim: usize, seed: f64| -> Vec<f64> {
            (0..dim).map(|i| ((i as f64 + 1.0) * seed).sin() * 0.1).collect()
        };

        // 1. Without hole context (E1, M1, E2)
        for (bra, ket, rank, par, mat, label) in [
            (&s1, &s0, 1usize, 1u8, cs.z_e1.as_slice(), "E1 1o<-0e"),
            (&s0, &s1, 1, 1, cs.z_e1.as_slice(), "E1 0e<-1o"),
            (&s2, &s1, 1, 1, cs.z_e1.as_slice(), "E1 2e<-1o"),
            (&s2, &s2, 1, 0, m1.as_slice(), "M1 2e<-2e"),
            (&s2, &s0, 2, 0, e2.as_slice(), "E2 2e<-0e"),
        ] {
            let op = DressedDeaOperator::for_sector(bra, rank, par, mat).unwrap();
            let lb = mk_vec(bra.dimension(), 0.73 + rank as f64);
            let rk = mk_vec(ket.dimension(), 1.19 + par as f64);
            let expected = DeaTransitionDensity::from_vectors(bra, ket, rank, &lb, &rk)
                .unwrap()
                .expect(&op)
                .unwrap();
            let y_b = op.apply(bra, ket, None, None, &rk).unwrap();
            let y_k = op.apply_transpose(bra, ket, None, None, &lb).unwrap();
            let got_f = inner(&lb, &y_b);
            let got_t = inner(&y_k, &rk);
            close(got_f, expected, 1e-13, &format!("Z={z} bare {label} apply"));
            close(got_t, expected, 1e-13, &format!("Z={z} bare {label} apply_transpose"));
        }

        // 2. With folded 4p2h hole context, both wb == wk and wb != wk!
        let mut ip_map = BTreeMap::new();
        for (&kap, ids) in &cs.core_by_kap {
            ip_map.insert(kap, IpHoleSelfEnergy::build(&cs, &cc, ids[0]).unwrap());
        }
        let ip_tables = Arc::new(ip_map);
        let ctx = Arc::new(DeaHoleContext::new(ip_tables.clone(), None));
        s0.set_hole_context(ctx.clone(), -0.85).unwrap();
        s1.set_hole_context(ctx.clone(), -0.85).unwrap();
        s2.set_hole_context(ctx.clone(), -0.75).unwrap();
        for (wb, wk) in [(-0.85, -0.85), (-0.85, -0.62)] {
            for (bra, ket, rank, par, mat, label) in [
                (&s1, &s0, 1usize, 1u8, cs.z_e1.as_slice(), "E1 1o<-0e"),
                (&s2, &s1, 1, 1, cs.z_e1.as_slice(), "E1 2e<-1o"),
                (&s2, &s2, 1, 0, m1.as_slice(), "M1 2e<-2e"),
                (&s2, &s0, 2, 0, e2.as_slice(), "E2 2e<-0e"),
            ] {
                let mut bra_w = bra.with_symmetry(bra.j_tot, bra.parity).unwrap();
                let mut ket_w = ket.with_symmetry(ket.j_tot, ket.parity).unwrap();
                bra_w.set_hole_context(ctx.clone(), wb).unwrap();
                ket_w.set_hole_context(ctx.clone(), wk).unwrap();
                let op = DressedDeaOperator::for_sector_with_hole_response(
                    &bra_w, rank, par, mat, &ip_tables, None,
                )
                .unwrap();
                let lb = mk_vec(bra_w.dimension(), 0.57 + rank as f64);
                let rk = mk_vec(ket_w.dimension(), 1.41 + par as f64);
                let expected = DeaTransitionDensity::from_vectors(&bra_w, &ket_w, rank, &lb, &rk)
                    .unwrap()
                    .expect(&op)
                    .unwrap();
                let y_b = op.apply(&bra_w, &ket_w, Some(wb), Some(wk), &rk).unwrap();
                let y_k = op.apply_transpose(&bra_w, &ket_w, Some(wb), Some(wk), &lb).unwrap();
                let got_f = inner(&lb, &y_b);
                let got_t = inner(&y_k, &rk);
                close(got_f, expected, 1e-13, &format!("Z={z} wb={wb} wk={wk} {label} apply"));
                close(got_t, expected, 1e-13, &format!("Z={z} wb={wb} wk={wk} {label} apply_t"));
                // Also verify pure `lb3 == 0, lb2 != 0` in `folded_norm_sq` matches `-d/dω <lb|H(ω)|rk>`.
                if bra_w.j_tot == ket_w.j_tot
                    && bra_w.parity == ket_w.parity
                    && (wb - wk).abs() < 1e-12
                    && label == "M1 2e<-2e"
                {
                    let mut lb2_only = vec![0.0; bra_w.dimension()];
                    lb2_only[..bra_w.pairs.len()].copy_from_slice(&lb[..bra_w.pairs.len()]);
                    let mut rk3_only = vec![0.0; ket_w.dimension()];
                    rk3_only[ket_w.pairs.len()..].copy_from_slice(&rk[ket_w.pairs.len()..]);
                    let fake_root = crate::dcb::cc::dea::DeaRoot::for_test(
                        (bra_w.j_tot, bra_w.parity),
                        bra_w.hbar.key,
                        wb,
                        lb2_only.clone(),
                        rk3_only.clone(),
                        Some(wb),
                    );
                    let nsq_got = bra_w.folded_norm_sq(&fake_root).unwrap();
                    let dw = 1e-5;
                    let mut h_p = bra_w.with_symmetry(bra_w.j_tot, bra_w.parity).unwrap();
                    let mut h_m = bra_w.with_symmetry(bra_w.j_tot, bra_w.parity).unwrap();
                    h_p.set_hole_context(ctx.clone(), wb + dw).unwrap();
                    h_m.set_hole_context(ctx.clone(), wb - dw).unwrap();
                    let e_p = inner(&lb2_only, &h_p.apply(&rk3_only));
                    let e_m = inner(&lb2_only, &h_m.apply(&rk3_only));
                    let nsq_fd = 1.0 - (e_p - e_m) / (2.0 * dw);
                    close(
                        nsq_got,
                        nsq_fd,
                        1e-8,
                        &format!("Z={z} core_min={core_min:?} lb2-only folded_norm_sq vs FD"),
                    );
                }
            }
        }
    }
}

#[test]
fn test_dea_electric_matches_dense_sos_and_finite_field() {
    use crate::dcb::cc::dea::DeaElectric;

    let (_, cs, cc) = dea_fixture(4, 9, 1, 1, None);
    let s0 = DeaHamiltonian::new(&cs, &cc, 0, 0).unwrap();
    let s1o = s0.with_symmetry(1, 1).unwrap();
    let s2o = s0.with_symmetry(2, 1).unwrap();
    let s1e = s0.with_symmetry(1, 0).unwrap();
    let s2e = s0.with_symmetry(2, 0).unwrap();
    let s3e = s0.with_symmetry(3, 0).unwrap();
    let op_e1 = DressedDeaOperator::for_sector(&s0, 1, 1, &cs.z_e1).unwrap();

    // Helper: build full dense matrix of a DEA sector.
    let dense_h = |sec: &DeaHamiltonian<'_>| -> Mat<f64> {
        let n = sec.dimension();
        let mut h = Mat::zeros(n, n);
        let mut e = vec![0.0; n];
        for j in 0..n {
            e[j] = 1.0;
            let col = sec.apply(&e);
            e[j] = 0.0;
            for i in 0..n {
                h[(i, j)] = col[i];
            }
        }
        h
    };
    let dense_op = |bra: &DeaHamiltonian<'_>, ket: &DeaHamiltonian<'_>| -> Mat<f64> {
        let (nb, nk) = (bra.dimension(), ket.dimension());
        let mut m = Mat::zeros(nb, nk);
        let mut e = vec![0.0; nk];
        for j in 0..nk {
            e[j] = 1.0;
            let col = op_e1.apply(bra, ket, None, None, &e).unwrap();
            e[j] = 0.0;
            for i in 0..nb {
                m[(i, j)] = col[i];
            }
        }
        m
    };

    // 1. `1S0` (`J=0, even`) dense SOS + finite-field E-field check.
    let r0 = s0.solve(1, 1e-13).unwrap();
    let mut elec0 = DeaElectric::new(&s0, &r0[0], &op_e1).unwrap();
    let h1o = dense_h(&s1o);
    let d10 = dense_op(&s1o, &s0);
    let d01 = dense_op(&s0, &s1o);
    let rhs1 = mul_vec(&d10, &r0[0].right);
    let lhs1 = mul_vec(&d01.transpose().to_owned(), &r0[0].left);
    for omega in [0.0, 0.05] {
        let got = elec0.polarizability_with_tol(&s0, omega, 1e-12).unwrap();
        let mut sos_term = 0.0;
        for &sgn in &[1.0_f64, -1.0] {
            let mut a = h1o.clone();
            for i in 0..a.nrows() {
                a[(i, i)] -= r0[0].energy + sgn * omega;
            }
            let rhs_col = colmat::Col::from_fn(rhs1.len(), |i| -rhs1[i]);
            let x_col = crate::linalg::LuFactor::new(&a).solve_vec(&rhs_col).unwrap();
            let x: Vec<f64> = (0..x_col.nrows()).map(|i| x_col[i]).collect();
            sos_term += -inner(&lhs1, &x);
        }
        let want_a0 = -sos_term / 3.0;
        close(got.alpha0, want_a0, 1e-11, &format!("1S0 alpha0 omega={omega}"));
        close(got.alpha2, 0.0, 1e-15, "1S0 alpha2");
    }

    // Bitmask fixed-T finite-field E-field check for `1S0` static polarizability:
    // H(eps) = [H_0e, -eps * d01 / sqrt(3); -eps * d10 / sqrt(3), H_1o]
    let (n0, n1) = (s0.dimension(), s1o.dimension());
    let h0e = dense_h(&s0);
    let eval_ff = |eps: f64| -> f64 {
        let mut h = Mat::zeros(n0 + n1, n0 + n1);
        for i in 0..n0 {
            for j in 0..n0 {
                h[(i, j)] = h0e[(i, j)];
            }
        }
        for i in 0..n1 {
            for j in 0..n1 {
                h[(n0 + i, n0 + j)] = h1o[(i, j)];
            }
        }
        let scale = eps / 3.0_f64.sqrt();
        for i in 0..n0 {
            for j in 0..n1 {
                h[(i, n0 + j)] = scale * d01[(i, j)];
            }
        }
        for i in 0..n1 {
            for j in 0..n0 {
                h[(n0 + i, j)] = -scale * d10[(i, j)];
            }
        }
        // Inverse iteration around `r0[0].energy` to get shifted ground eigenvalue.
        let mut v = vec![0.0; n0 + n1];
        v[..n0].copy_from_slice(&r0[0].right);
        let mut e = r0[0].energy;
        for _ in 0..25 {
            let mut a = h.clone();
            for i in 0..n0 + n1 {
                a[(i, i)] -= e + 1e-9;
            }
            let vc = colmat::Col::from_fn(n0 + n1, |i| v[i]);
            let nc = crate::linalg::LuFactor::new(&a).solve_vec(&vc).unwrap();
            let nv: Vec<f64> = (0..n0 + n1).map(|i| nc[i]).collect();
            let nm = inner(&nv, &nv).sqrt();
            v = nv.iter().map(|x| x / nm).collect();
            let e_new = inner(&v, &mul_vec(&h, &v));
            if (e_new - e).abs() < 1e-15 {
                e = e_new;
                break;
            }
            e = e_new;
        }
        e
    };
    let eps = 2e-4;
    let e_0 = eval_ff(0.0);
    let e_p = eval_ff(eps);
    let e_m = eval_ff(-eps);
    let alpha0_ff = -(e_p + e_m - 2.0 * e_0) / (eps * eps);
    let got0 = elec0.polarizability_with_tol(&s0, 0.0, 1e-12).unwrap().alpha0;
    assert!(
        ((got0 - alpha0_ff) / alpha0_ff).abs() < 1e-6,
        "1S0 static FF mismatch: got={got0} ff={alpha0_ff}"
    );

    // 2. `3P2` (`J=2, odd`) dense SOS verifying BOTH `alpha0` and `alpha2` (static & dynamic).
    let r2 = s2o.solve(1, 1e-13).unwrap();
    let mut elec2 = DeaElectric::new(&s2o, &r2[0], &op_e1).unwrap();
    let int_secs = [(&s1e, 1usize), (&s2e, 2), (&s3e, 3)];
    let j2 = 2.0_f64;
    let pre = (40.0 * j2 * (2.0 * j2 - 1.0)
        / (3.0 * (j2 + 1.0) * (2.0 * j2 + 1.0) * (2.0 * j2 + 3.0)))
        .sqrt();
    for omega in [0.0, 0.04] {
        let got = elec2.polarizability_with_tol(&s2o, omega, 1e-12).unwrap();
        let (mut w_a0, mut w_a2) = (0.0, 0.0);
        for &(sec, j_int) in &int_secs {
            let h = dense_h(sec);
            let d_up = dense_op(sec, &s2o);
            let d_dn = dense_op(&s2o, sec);
            let rhs = mul_vec(&d_up, &r2[0].right);
            let lhs = mul_vec(&d_dn.transpose().to_owned(), &r2[0].left);
            let mut t = 0.0;
            for &sgn in &[1.0_f64, -1.0] {
                let mut a = h.clone();
                for i in 0..a.nrows() {
                    a[(i, i)] -= r2[0].energy + sgn * omega;
                }
                let rc = colmat::Col::from_fn(rhs.len(), |i| -rhs[i]);
                let xc = crate::linalg::LuFactor::new(&a).solve_vec(&rc).unwrap();
                let x: Vec<f64> = (0..xc.nrows()).map(|i| xc[i]).collect();
                t += -inner(&lhs, &x);
            }
            let sgn_j = if 2usize.abs_diff(j_int) % 2 == 0 { 1.0 } else { -1.0 };
            w_a0 += (sgn_j / (3.0 * (2.0 * j2 + 1.0))) * t;
            w_a2 += 0.5 * pre * crate::angular::wigner6j(1.0, 1.0, 2.0, j2, j2, j_int as f64) * t;
        }
        close(got.alpha0, w_a0, 1e-11, &format!("3P2 alpha0 omega={omega}"));
        close(got.alpha2, w_a2, 1e-11, &format!("3P2 alpha2 omega={omega}"));
    }
}

#[test]
fn test_dea_electric_folded_pole_residue_matches_transition_density() {
    use crate::dcb::cc::dea::{DeaElectric, DeaHoleContext};
    use crate::dcb::ip_ccsd::IpHoleSelfEnergy;
    use std::collections::BTreeMap;
    use std::sync::Arc;

    let (_, cs, cc) = dea_fixture(4, 9, 1, 1, None);
    let mut ip_map = BTreeMap::new();
    for (&kap, ids) in &cs.core_by_kap {
        ip_map.insert(kap, IpHoleSelfEnergy::build(&cs, &cc, ids[0]).unwrap());
    }
    let ip_tables = Arc::new(ip_map);
    let ctx = Arc::new(DeaHoleContext::new(ip_tables.clone(), None));
    let mut s0 = DeaHamiltonian::new(&cs, &cc, 0, 0).unwrap();
    let mut s1o = s0.with_symmetry(1, 1).unwrap();
    let thresh = s0.first_ionization_threshold().unwrap();
    s0.set_hole_context(ctx.clone(), thresh).unwrap();
    s1o.set_hole_context(ctx, thresh).unwrap();
    let op_e1 =
        DressedDeaOperator::for_sector_with_hole_response(&s0, 1, 1, &cs.z_e1, &ip_tables, None)
            .unwrap();
    let r0_init = s0.solve_right(1, 1e-10).unwrap();
    let r0 = s0.solve_roots_consistent(&[0], &r0_init, 1e-11).unwrap();
    let r1_init = s1o.solve_right(2, 1e-10).unwrap();
    let r1 = s1o.solve_roots_consistent(&[0, 1], &r1_init, 1e-11).unwrap();
    let n0 = s0.folded_norm_sq(&r0[0]).unwrap();
    let n1 = s1o.folded_norm_sq(&r1[1]).unwrap();
    let ab = DeaTransitionDensity::between_with_norms(&s0, &s1o, 1, &r0[0], &r1[1], n0, n1)
        .unwrap()
        .expect(&op_e1)
        .unwrap();
    let ba = DeaTransitionDensity::between_with_norms(&s1o, &s0, 1, &r1[1], &r0[0], n1, n0)
        .unwrap()
        .expect(&op_e1)
        .unwrap();
    let want_res = ab * ba;
    let omega_pole = r1[1].energy - r0[0].energy;
    let mut elec0 = DeaElectric::new(&s0, &r0[0], &op_e1).unwrap();
    let delta = 1e-5;
    let t_plus = elec0.resolvent_term(&s0, 0, omega_pole - delta, 1.0, 1e-12).unwrap();
    let t_minus = elec0.resolvent_term(&s0, 0, omega_pole + delta, 1.0, 1e-12).unwrap();
    let got_res = 0.5 * (delta * t_plus - delta * t_minus);
    let rel_err = (got_res - want_res).abs() / want_res.abs();
    eprintln!(
        "folded pole residue (1P1): got={got_res:+.10e} want={want_res:+.10e} rel_err={rel_err:.2e}"
    );
    assert!(rel_err < 1e-8, "folded pole residue mismatch: got={got_res} want={want_res}");
}

#[test]
fn test_dea_h2p_q_matches_bitmask_determinant_oracle() {
    use crate::dcb::cc::dea::hole_coupling::h2p_q_block_entries;
    use crate::dcb::cc::tensor::triangle;
    use crate::dcb::ip_ccsd::{IpHoleSelfEnergy, IpMatrix};
    use std::collections::BTreeMap;

    // Test both Be^{2+} (1s^2 core: i == j, K = 0) and Mg^{2+} (2s^2 2p^6 active: i != j,
    // K = 0,1,2,3, j_x = 1/2, 3/2).
    for (label, z, mass, l_max, n_virt, core_min) in
        [("Be", 4u32, 9u32, 1usize, 2usize, None), ("Mg", 12, 24, 1, 1, Some(-5.0))]
    {
        let (_, cs, cc) = dea_fixture(z, mass, l_max, n_virt, core_min);
        let o = Oracle::new(&cs, &cc);
        let n_elec = o.reference.count_ones() + 2;
        let half = |x: i32| 0.5 * f64::from(x);

        let ip_mats: BTreeMap<i32, IpMatrix> = cs
            .core_by_kap
            .iter()
            .map(|(&kap, ids)| (kap, IpMatrix::build(&cs, &cc, ids[0]).unwrap()))
            .collect();
        let ip_tables: BTreeMap<i32, IpHoleSelfEnergy> = cs
            .core_by_kap
            .iter()
            .map(|(&kap, ids)| (kap, IpHoleSelfEnergy::build(&cs, &cc, ids[0]).unwrap()))
            .collect();

        // Build exact (N_core + 2)-electron Slater-determinant matrix `U_2p` and `U_Q` at `M = 0`.
        for (j_tot, parity) in [(0usize, 0u8), (1, 1), (2, 0)] {
            let dets = electron_determinants(&cs, &o, n_elec, 0, Some(parity), 2);
            let proj = Projection::from_determinants(&o, dets);
            let sec = DeaHamiltonian::new(&cs, &cc, j_tot, parity).unwrap();
            let jf = j_tot as f64;
            let np = sec.pairs.len();

            // Build `U_2p[det, p_idx]`
            let mut u_2p = Mat::<f64>::zeros(proj.dets.len(), np);
            for (col, p) in sec.pairs.iter().enumerate() {
                for (idx, &a) in o.virtuals.iter().enumerate() {
                    let pa = o.orbitals[a];
                    if pa.radial != p.a {
                        continue;
                    }
                    for &b in &o.virtuals[idx + 1..] {
                        let pb = o.orbitals[b];
                        if pb.radial != p.b || pa.m2 + pb.m2 != 0 {
                            continue;
                        }
                        let (det, sgn) = act(o.reference, [(b, true), (a, true)]).unwrap();
                        let norm = if p.a == p.b { std::f64::consts::SQRT_2 } else { 1.0 };
                        let cg = clebsch_gordan(pa.j, half(pa.m2), pb.j, half(pb.m2), jf, 0.0);
                        if cg != 0.0 {
                            u_2p[(proj.dets.binary_search(&det).unwrap(), col)] += norm * sgn * cg;
                        }
                    }
                }
            }

            let mut max_err = 0.0_f64;
            let mut n_checked = 0usize;
            let mut max_mag = 0.0_f64;
            for (t_idx, t) in sec.triples_basis.iter().enumerate() {
                let t_par =
                    (cs.orbs[t.shells[0]].l + cs.orbs[t.shells[1]].l + cs.orbs[t.shells[2]].l) % 2;
                let jp = half(t.j2);
                for (&kap_x, tbl) in &ip_tables {
                    let m_ip = &ip_mats[&kap_x];
                    let x_orb = m_ip.singles[0];
                    let ox = &cs.orbs[x_orb];
                    if (t_par + ox.l) % 2 != parity as usize || !triangle(jp, ox.j, jf) {
                        continue;
                    }
                    let n2 = tbl.pairs.len();
                    if n2 == 0 {
                        continue;
                    }
                    let mut u_q = Mat::<f64>::zeros(proj.dets.len(), n2);
                    for (q_idx, q) in tbl.pairs.iter().enumerate() {
                        let kf = q.pair as f64;
                        // Expand `|T(J_p) \otimes |q_IP(κ_x)>; J M=0>` directly in determinants.
                        for &si in &o.core {
                            let oi = o.orbitals[si];
                            if oi.radial != q.i {
                                continue;
                            }
                            for &sj in &o.core {
                                if sj == si {
                                    continue;
                                }
                                let oj = o.orbitals[sj];
                                if oj.radial != q.j {
                                    continue;
                                }
                                if q.i == q.j && si > sj {
                                    continue;
                                }
                                let mk2 = oi.m2 + oj.m2;
                                if mk2.abs() > 2 * (q.pair as i32) {
                                    continue;
                                }
                                let cg_ij = clebsch_gordan(
                                    oi.j,
                                    half(oi.m2),
                                    oj.j,
                                    half(oj.m2),
                                    kf,
                                    half(mk2),
                                );
                                if cg_ij == 0.0 {
                                    continue;
                                }
                                for &ss in &o.virtuals {
                                    let os = o.orbitals[ss];
                                    if os.radial != q.p {
                                        continue;
                                    }
                                    let mx2 = mk2 - os.m2;
                                    if mx2.abs() > (2.0 * ox.j).round() as i32 {
                                        continue;
                                    }
                                    let mp2 = mx2;
                                    if mp2.abs() > t.j2 {
                                        continue;
                                    }
                                    let hole_phase =
                                        (-1.0_f64).powi((ox.j - half(mx2)).round() as i32);
                                    let cg_sx = clebsch_gordan(
                                        os.j,
                                        half(os.m2),
                                        ox.j,
                                        half(mx2),
                                        kf,
                                        half(mk2),
                                    );
                                    let cg_outer =
                                        clebsch_gordan(jp, half(mp2), ox.j, -half(mx2), jf, 0.0);
                                    if cg_sx == 0.0 || cg_outer == 0.0 {
                                        continue;
                                    }
                                    let ip_w = hole_phase * cg_outer * (cg_ij * cg_sx / q.norm);
                                    for peel in &t.peel {
                                        let j_pq = peel.j as f64;
                                        let pair_scale = if peel.p == peel.q {
                                            std::f64::consts::FRAC_1_SQRT_2
                                        } else {
                                            1.0
                                        };
                                        for &sp in &o.virtuals {
                                            if sp == ss {
                                                continue;
                                            }
                                            let op = o.orbitals[sp];
                                            if op.radial != peel.p {
                                                continue;
                                            }
                                            for &sq in &o.virtuals {
                                                if sq == sp || sq == ss {
                                                    continue;
                                                }
                                                let oq = o.orbitals[sq];
                                                if oq.radial != peel.q {
                                                    continue;
                                                }
                                                let mr2 = mp2 - op.m2 - oq.m2;
                                                let Some(sr) =
                                                    o.virtuals.iter().copied().find(|&u| {
                                                        let oo = o.orbitals[u];
                                                        oo.radial == peel.spectator && oo.m2 == mr2
                                                    })
                                                else {
                                                    continue;
                                                };
                                                if sr == sp || sr == sq || sr == ss {
                                                    continue;
                                                }
                                                let or_so = o.orbitals[sr];
                                                let cg1 = clebsch_gordan(
                                                    op.j,
                                                    half(op.m2),
                                                    oq.j,
                                                    half(oq.m2),
                                                    j_pq,
                                                    half(op.m2 + oq.m2),
                                                );
                                                let cg2 = clebsch_gordan(
                                                    j_pq,
                                                    half(op.m2 + oq.m2),
                                                    or_so.j,
                                                    half(mr2),
                                                    jp,
                                                    half(mp2),
                                                );
                                                if cg1 == 0.0 || cg2 == 0.0 {
                                                    continue;
                                                }
                                                let (det, sgn) = act(
                                                    o.reference,
                                                    [
                                                        (si, false),
                                                        (sj, false),
                                                        (ss, true),
                                                        (sr, true),
                                                        (sq, true),
                                                        (sp, true),
                                                    ],
                                                )
                                                .unwrap();
                                                let w = (peel.weight / 3.0)
                                                    * pair_scale
                                                    * ip_w
                                                    * cg1
                                                    * cg2
                                                    * sgn;
                                                u_q[(
                                                    proj.dets.binary_search(&det).unwrap(),
                                                    q_idx,
                                                )] += w;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    let h_oracle = matmul_tr_a(&u_2p, &matmul(&proj.h, &u_q));
                    let mut h_prod = Mat::<f64>::zeros(np, n2);
                    for (p_idx, q_idx, val) in
                        h2p_q_block_entries(&sec.hbar, j_tot, &sec.pairs, t, kap_x, &tbl.pairs)
                    {
                        h_prod[(p_idx, q_idx)] += val;
                    }
                    for c in 0..n2 {
                        for r in 0..np {
                            let exact = h_oracle[(r, c)];
                            let got = h_prod[(r, c)];
                            max_mag = max_mag.max(exact.abs());
                            let err = (got - exact).abs();
                            if err > 1e-12 {
                                let t_s = t.shells;
                                let q_s = &tbl.pairs[c];
                                let p_s = sec.pairs[r];
                                eprintln!(
                                    "MISMATCH {label} J={j_tot} pi={parity} t={t_idx}(s={t_s:?},j2={}) kap={kap_x} p={r}({},{}) q={c}(i={},j={},s={},K={}): got={got:+.12e} exact={exact:+.12e} ratio={:.6}",
                                    t.j2,
                                    p_s.a,
                                    p_s.b,
                                    q_s.i,
                                    q_s.j,
                                    q_s.p,
                                    q_s.pair,
                                    if got.abs() > 1e-14 { exact / got } else { 0.0 }
                                );
                            }
                            max_err = max_err.max(err);
                            n_checked += 1;
                        }
                    }
                }
            }
            eprintln!(
                "H_{{2p,Q}} oracle {label} J={j_tot} pi={parity}: checked={n_checked} max_mag={max_mag:.6e} max_err={max_err:.3e}"
            );
            assert!(max_mag > 1e-3, "expected nonzero H_{{2p,Q}} coupling on {label}");
            assert!(max_err < 1e-12, "H_{{2p,Q}} oracle mismatch on {label}: {max_err:.3e}");
        }
    }
}

#[test]
fn test_dea_2p_4p2h_arnoldi_matches_direct_on_mg() {
    use crate::dcb::cc::dea::DeaHoleContext;
    use crate::dcb::ip_ccsd::{IpHoleSelfEnergy, IpMatrix};
    use std::collections::BTreeMap;
    use std::sync::Arc;

    // Mg^{2+} (`1s^2 2s^2 2p^6` active) with `l_max=1, n_virt=2`: force Block-Arnoldi
    // (`v_basis = Some(V_m)`) via `from_arnoldi_for_test` so we compare Arnoldi vs exact
    // full-space `Direct` for eigenvalues, `folded_norm_sq`, Ward `O = J`, and M1/E1 transitions
    // in under 2 s.
    let (df, cs, cc) = dea_fixture(12, 24, 1, 2, None);
    let mut ip_arn = BTreeMap::new();
    let mut ip_dir = BTreeMap::new();
    let mut saw_arnoldi = false;
    for (&kap, ids) in &cs.core_by_kap {
        let tbl_a = IpHoleSelfEnergy::from_arnoldi_for_test(&cs, &cc, ids[0]).unwrap();
        let is_arn = matches!(tbl_a.spectral_basis(), Some((_, Some(_))));
        eprintln!(
            "Mg Arnoldi check: kap={kap} n1={} n2={} spectral={:?} is_arn={is_arn}",
            tbl_a.singles.len(),
            tbl_a.pairs.len(),
            tbl_a.spectral_basis().map(|(m, v)| (m, v.is_some()))
        );
        if is_arn {
            saw_arnoldi = true;
        }
        let m = IpMatrix::build(&cs, &cc, ids[0]).unwrap();
        let n1 = m.singles.len();
        let n2 = m.pairs.len();
        let tbl_d = IpHoleSelfEnergy::from_direct(
            m.singles.clone(),
            m.pairs.clone(),
            tbl_a.eps_max,
            m.h.submatrix(0, n1, n1, n2).to_owned(),
            m.h.submatrix(n1, 0, n2, n1).to_owned(),
            m.h.submatrix(n1, n1, n2, n2).to_owned(),
        );
        ip_arn.insert(kap, tbl_a);
        ip_dir.insert(kap, tbl_d);
    }
    assert!(saw_arnoldi, "expected Block-Arnoldi channel on Mg l_max=1, n_virt=2");
    let ip_arn = Arc::new(ip_arn);
    let ip_dir = Arc::new(ip_dir);
    let ctx_arn = Arc::new(DeaHoleContext::new(ip_arn.clone(), None));
    let ctx_dir = Arc::new(DeaHoleContext::new(ip_dir.clone(), None));

    let mut s0_a = DeaHamiltonian::new(&cs, &cc, 0, 0).unwrap();
    let mut s1_a = s0_a.with_symmetry(1, 1).unwrap();
    let mut s0_d = DeaHamiltonian::new(&cs, &cc, 0, 0).unwrap();
    let mut s1_d = s0_d.with_symmetry(1, 1).unwrap();
    let thresh = s0_a.first_ionization_threshold().unwrap();
    s0_a.set_hole_context(ctx_arn.clone(), thresh).unwrap();
    s1_a.set_hole_context(ctx_arn, thresh).unwrap();
    s0_d.set_hole_context(ctx_dir.clone(), thresh).unwrap();
    s1_d.set_hole_context(ctx_dir, thresh).unwrap();

    let r0_a =
        s0_a.solve_roots_consistent(&[0], &s0_a.solve_right(1, 1e-7).unwrap(), 1e-11).unwrap();
    let r1_a =
        s1_a.solve_roots_consistent(&[0], &s1_a.solve_right(1, 1e-7).unwrap(), 1e-11).unwrap();
    let r0_d =
        s0_d.solve_roots_consistent(&[0], &s0_d.solve_right(1, 1e-7).unwrap(), 1e-11).unwrap();
    let r1_d =
        s1_d.solve_roots_consistent(&[0], &s1_d.solve_right(1, 1e-7).unwrap(), 1e-11).unwrap();

    let n0_a = s0_a.folded_norm_sq(&r0_a[0]).unwrap();
    let n1_a = s1_a.folded_norm_sq(&r1_a[0]).unwrap();
    let n0_d = s0_d.folded_norm_sq(&r0_d[0]).unwrap();
    let n1_d = s1_d.folded_norm_sq(&r1_d[0]).unwrap();
    eprintln!(
        "Mg Arnoldi vs Direct: dE0={:.3e} dE1={:.3e} dN0={:.3e} dN1={:.3e}",
        (r0_a[0].energy - r0_d[0].energy).abs(),
        (r1_a[0].energy - r1_d[0].energy).abs(),
        (n0_a - n0_d).abs(),
        (n1_a - n1_d).abs(),
    );
    close(r0_a[0].energy, r0_d[0].energy, 1e-10, "Mg 1S0 Arnoldi vs Direct energy");
    close(r1_a[0].energy, r1_d[0].energy, 1e-10, "Mg 3P1 Arnoldi vs Direct energy");
    close(n0_a, n0_d, 1e-10, "Mg 1S0 Arnoldi vs Direct folded_norm_sq");
    close(n1_a, n1_d, 1e-10, "Mg 3P1 Arnoldi vs Direct folded_norm_sq");

    let n = cs.orbs.len();
    let mut j_red = vec![0.0; n * n];
    for (p, orb) in cs.orbs.iter().enumerate() {
        j_red[p * n + p] = (orb.j * (orb.j + 1.0) * (2.0 * orb.j + 1.0)).sqrt();
    }
    let m1_red = reduced_magnetic_dipole_matrix(&df, &cs);
    let j1_norm = (1.0_f64 * 2.0 * 3.0).sqrt();

    let op_j_a =
        DressedDeaOperator::for_sector_with_hole_response(&s1_a, 1, 0, &j_red, &ip_arn, None)
            .unwrap();
    let op_j_d =
        DressedDeaOperator::for_sector_with_hole_response(&s1_d, 1, 0, &j_red, &ip_dir, None)
            .unwrap();
    let w_a = DeaTransitionDensity::between(&s1_a, &s1_a, 1, &r1_a[0], &r1_a[0])
        .unwrap()
        .expect(&op_j_a)
        .unwrap();
    let w_d = DeaTransitionDensity::between(&s1_d, &s1_d, 1, &r1_d[0], &r1_d[0])
        .unwrap()
        .expect(&op_j_d)
        .unwrap();
    close(w_a / j1_norm, 1.0, 1e-12, "Mg Arnoldi Ward O=J");
    close(w_d / j1_norm, 1.0, 1e-12, "Mg Direct Ward O=J");

    let op_m1_a =
        DressedDeaOperator::for_sector_with_hole_response(&s1_a, 1, 0, &m1_red, &ip_arn, None)
            .unwrap();
    let op_m1_d =
        DressedDeaOperator::for_sector_with_hole_response(&s1_d, 1, 0, &m1_red, &ip_dir, None)
            .unwrap();
    let m1_a = DeaTransitionDensity::between(&s1_a, &s1_a, 1, &r1_a[0], &r1_a[0])
        .unwrap()
        .expect(&op_m1_a)
        .unwrap();
    let m1_d = DeaTransitionDensity::between(&s1_d, &s1_d, 1, &r1_d[0], &r1_d[0])
        .unwrap()
        .expect(&op_m1_d)
        .unwrap();

    let op_e1_a =
        DressedDeaOperator::for_sector_with_hole_response(&s0_a, 1, 1, &cs.z_e1, &ip_arn, None)
            .unwrap();
    let op_e1_d =
        DressedDeaOperator::for_sector_with_hole_response(&s0_d, 1, 1, &cs.z_e1, &ip_dir, None)
            .unwrap();
    let e1_a = DeaTransitionDensity::between(&s0_a, &s1_a, 1, &r0_a[0], &r1_a[0])
        .unwrap()
        .expect(&op_e1_a)
        .unwrap();
    let e1_d = DeaTransitionDensity::between(&s0_d, &s1_d, 1, &r0_d[0], &r1_d[0])
        .unwrap()
        .expect(&op_e1_d)
        .unwrap();

    // Also verify `Direct` `apply` and `apply_transpose` match `expect` to 1e-12.
    let y_fwd = op_e1_d
        .apply(&s0_d, &s1_d, r0_d[0].hole_omega(), r1_d[0].hole_omega(), &r1_d[0].right)
        .unwrap();
    let y_trn = op_e1_d
        .apply_transpose(&s0_d, &s1_d, r0_d[0].hole_omega(), r1_d[0].hole_omega(), &r0_d[0].left)
        .unwrap();
    let norm_fac = (n0_d * n1_d).sqrt();
    close(inner(&r0_d[0].left, &y_fwd) / norm_fac, e1_d, 1e-12, "Mg Direct E1 apply vs expect");
    close(inner(&y_trn, &r1_d[0].right) / norm_fac, e1_d, 1e-12, "Mg Direct E1 apply_t vs expect");

    let rel_m1 = (m1_a - m1_d).abs() / m1_d.abs().max(1e-12);
    let rel_e1 = (e1_a.abs() - e1_d.abs()).abs() / e1_d.abs().max(1e-12);
    eprintln!(
        "Mg Arnoldi vs Direct: M1 arn={m1_a:.12e} dir={m1_d:.12e} rel={rel_m1:.3e} | E1 arn={e1_a:.12e} dir={e1_d:.12e} rel={rel_e1:.3e}"
    );
    assert!(rel_m1 < 1e-3, "Arnoldi vs Direct M1 rel diff {rel_m1:.3e}");
    assert!(rel_e1 < 1e-3, "Arnoldi vs Direct E1 rel diff {rel_e1:.3e}");
}

#[test]
fn test_dea_ip_triples_preserves_ward_identity_and_pole_residue_on_mg() {
    use crate::dcb::cc::dea::{DeaElectric, DeaHoleContext};
    use crate::dcb::ip_ccsd::IpHoleSelfEnergy;
    use std::collections::BTreeMap;
    use std::sync::Arc;

    let mut radial = DcbConfig::coulomb_only(12, Some(24), 2);
    radial.n_spans = 18;
    radial.r_max = 12.0;
    radial.l_max = 1;
    let df = DiracFockAtom::solve(radial);
    assert!(df.scf_converged);
    let cfg = LccsdConfig {
        breit_mode: Default::default(),
        l_max: 1,
        n_virt_per_kappa: 2,
        k_max: 2,
        kernel_rank_tol: 1e-13,
        max_iters: 160,
        tol: 5e-15,
        mixing: 0.55,
        core_min_energy_au: Some(-5.0),
        ..Default::default()
    };
    let cs = CoulombSpace::build(&df, &cfg);
    let cc = solve_ccsd_core(&cs, &cfg);
    assert!(cc.is_converged());
    let mut ip_plain = BTreeMap::new();
    for (&kap, ids) in &cs.core_by_kap {
        ip_plain.insert(kap, IpHoleSelfEnergy::build(&cs, &cc, ids[0]).unwrap());
    }
    let ip_plain = Arc::new(ip_plain);
    let ip_t = Arc::new(IpHoleSelfEnergy::build_all_with_triples(&cs, &cc).unwrap());
    assert!(
        ip_t.values().any(|t| t.has_triples()),
        "expected IP-EOM-CCSD(T)(a)* triples active on Mg 2s^2 2p^6"
    );

    let mut s0_p = DeaHamiltonian::new(&cs, &cc, 0, 0).unwrap();
    let mut s1_p = s0_p.with_symmetry(1, 1).unwrap();
    let thresh = s0_p.first_ionization_threshold().unwrap();
    let ctx_p = Arc::new(DeaHoleContext::new(ip_plain.clone(), None));
    s0_p.set_hole_context(ctx_p.clone(), thresh).unwrap();
    s1_p.set_hole_context(ctx_p, thresh).unwrap();
    let r0_p =
        s0_p.solve_roots_consistent(&[0], &s0_p.solve_right(1, 1e-10).unwrap(), 1e-11).unwrap();
    let r1_p =
        s1_p.solve_roots_consistent(&[0, 1], &s1_p.solve_right(2, 1e-10).unwrap(), 1e-11).unwrap();

    let mut s0_t = DeaHamiltonian::new(&cs, &cc, 0, 0).unwrap();
    let mut s1_t = s0_t.with_symmetry(1, 1).unwrap();
    let ctx_t = Arc::new(DeaHoleContext::with_triples_ref_omega(ip_t.clone(), None, thresh));
    s0_t.set_hole_context(ctx_t.clone(), thresh).unwrap();
    s1_t.set_hole_context(ctx_t, thresh).unwrap();
    let r0_t =
        s0_t.solve_roots_consistent(&[0], &s0_t.solve_right(1, 1e-10).unwrap(), 1e-11).unwrap();
    let r1_t =
        s1_t.solve_roots_consistent(&[0, 1], &s1_t.solve_right(2, 1e-10).unwrap(), 1e-11).unwrap();

    let core_shift = ip_t
        .values()
        .filter_map(|t| t.eval_static_triples_shift(thresh))
        .map(|m| m.norm_max())
        .fold(0.0_f64, f64::max);
    let de0 = (r0_t[0].energy - r0_p[0].energy).abs();
    let de1 = (r1_t[0].energy - r1_p[0].energy).abs();
    eprintln!(
        "Mg DEA IP(T)(a)* shifts: core_max={core_shift:.3e} Ha |dE(1S0)|={de0:.3e} Ha |dE(3P1)|={de1:.3e} Ha"
    );
    assert!(core_shift > 1e-4, "expected measurable IP(T)(a)* core shift on Mg: {core_shift:.3e}");
    assert!(de0 > 1e-8 && de1 > 1e-8, "expected measurable IP(T)(a)* shifts on Mg");

    let n = cs.orbs.len();
    let mut j_red = vec![0.0; n * n];
    for (p, orb) in cs.orbs.iter().enumerate() {
        j_red[p * n + p] = (orb.j * (orb.j + 1.0) * (2.0 * orb.j + 1.0)).sqrt();
    }
    let op_j = DressedDeaOperator::for_sector_with_hole_response(&s1_t, 1, 0, &j_red, &ip_t, None)
        .unwrap();
    let got_j = DeaTransitionDensity::between(&s1_t, &s1_t, 1, &r1_t[0], &r1_t[0])
        .unwrap()
        .expect(&op_j)
        .unwrap();
    close(got_j / 6.0_f64.sqrt(), 1.0, 1e-12, "Mg IP(T)(a)* Ward O=J");

    let op_e1 =
        DressedDeaOperator::for_sector_with_hole_response(&s0_t, 1, 1, &cs.z_e1, &ip_t, None)
            .unwrap();
    let n0 = s0_t.folded_norm_sq(&r0_t[0]).unwrap();
    let n1 = s1_t.folded_norm_sq(&r1_t[1]).unwrap();
    let ab = DeaTransitionDensity::between_with_norms(&s0_t, &s1_t, 1, &r0_t[0], &r1_t[1], n0, n1)
        .unwrap()
        .expect(&op_e1)
        .unwrap();
    let ba = DeaTransitionDensity::between_with_norms(&s1_t, &s0_t, 1, &r1_t[1], &r0_t[0], n1, n0)
        .unwrap()
        .expect(&op_e1)
        .unwrap();
    let want_res = ab * ba;
    let omega_pole = r1_t[1].energy - r0_t[0].energy;
    let mut elec0 = DeaElectric::new(&s0_t, &r0_t[0], &op_e1).unwrap();
    let delta = 1e-5;
    let t_plus = elec0.resolvent_term(&s0_t, 0, omega_pole - delta, 1.0, 1e-12).unwrap();
    let t_minus = elec0.resolvent_term(&s0_t, 0, omega_pole + delta, 1.0, 1e-12).unwrap();
    let got_res = 0.5 * (delta * t_plus - delta * t_minus);
    let rel_err = (got_res - want_res).abs() / want_res.abs();
    eprintln!(
        "Mg IP(T)(a)* pole residue (1P1): got={got_res:+.10e} want={want_res:+.10e} rel_err={rel_err:.2e}"
    );
    assert!(rel_err < 1e-8, "Mg IP(T)(a)* pole residue mismatch: {rel_err:.3e}");
}

#[test]
fn test_dea_mixed_arnoldi_and_direct_ip_channels_match_direct() {
    use crate::dcb::cc::dea::{BraFoldedCache, DeaHoleContext};
    use crate::dcb::ip_ccsd::{IpHoleSelfEnergy, IpMatrix};
    use std::collections::BTreeMap;
    use std::sync::Arc;

    // Mg^{2+} (2s^2 2p^6 active) with l_max=1, nv=2 gives n2 > 64 on kap=-2 (so Arnoldi compresses
    // m < n2) while we force Direct on kap=-1 and kap=1 to exercise mixed (Spectral, Direct) and
    // (Direct, Spectral) paths with and without BraFoldedCache.
    let (_df, cs, cc) = dea_fixture(12, 24, 1, 2, Some(-5.0));
    let mut ip_mixed = BTreeMap::new();
    let mut ip_direct = BTreeMap::new();
    let mut arnoldi_kap = None;
    for (&kap, ids) in &cs.core_by_kap {
        let m_ip = IpMatrix::build(&cs, &cc, ids[0]).unwrap();
        let n1 = m_ip.singles.len();
        let n2 = m_ip.pairs.len();
        let b = m_ip.h.submatrix(0, n1, n1, n2).to_owned();
        let c = m_ip.h.submatrix(n1, 0, n2, n1).to_owned();
        let d = m_ip.h.submatrix(n1, n1, n2, n2).to_owned();
        let max_1h = (0..n1).map(|i| m_ip.h[(i, i)]).fold(f64::NEG_INFINITY, f64::max);
        let dir = IpHoleSelfEnergy::from_direct(
            m_ip.singles.clone(),
            m_ip.pairs.clone(),
            max_1h.min(2.0),
            b.clone(),
            c.clone(),
            d.clone(),
        );
        if kap == -2 && n2 > 0 {
            let mut arn = IpHoleSelfEnergy::from_arnoldi_for_test(&cs, &cc, ids[0]).unwrap();
            arn.eps_max = dir.eps_max;
            if let Some((m, _)) = arn.spectral_basis() {
                assert!(m > 0 && m <= n2, "expected valid Arnoldi basis 0 < {m} <= {n2}");
                arnoldi_kap = Some(kap);
            }
            ip_mixed.insert(kap, arn);
        } else {
            ip_mixed.insert(
                kap,
                IpHoleSelfEnergy::from_direct(
                    m_ip.singles.clone(),
                    m_ip.pairs.clone(),
                    dir.eps_max,
                    b,
                    c,
                    d,
                ),
            );
        }
        ip_direct.insert(kap, dir);
    }
    assert!(arnoldi_kap.is_some(), "fixture must produce at least one Spectral/Arnoldi channel");
    let ip_m = Arc::new(ip_mixed);
    let ip_d = Arc::new(ip_direct);
    let ctx_m = Arc::new(DeaHoleContext::new(ip_m.clone(), None));
    let ctx_d = Arc::new(DeaHoleContext::new(ip_d.clone(), None));

    let mut s0_m = DeaHamiltonian::new(&cs, &cc, 0, 0).unwrap();
    let mut s1_m = s0_m.with_symmetry(1, 1).unwrap();
    let mut s0_d = DeaHamiltonian::new(&cs, &cc, 0, 0).unwrap();
    let mut s1_d = s0_d.with_symmetry(1, 1).unwrap();
    s0_m.set_hole_context(ctx_m.clone(), -0.8).unwrap();
    s1_m.set_hole_context(ctx_m, -0.6).unwrap();
    s0_d.set_hole_context(ctx_d.clone(), -0.8).unwrap();
    s1_d.set_hole_context(ctx_d, -0.6).unwrap();

    let op_m =
        DressedDeaOperator::for_sector_with_hole_response(&s0_m, 1, 1, &cs.z_e1, &ip_m, None)
            .unwrap();
    let op_d =
        DressedDeaOperator::for_sector_with_hole_response(&s0_d, 1, 1, &cs.z_e1, &ip_d, None)
            .unwrap();

    let mk_vec = |dim: usize, seed: f64| -> Vec<f64> {
        (0..dim).map(|i| ((i as f64 + 1.0) * seed).sin() * 0.1).collect()
    };
    let l0 = mk_vec(s0_m.dimension(), 0.71);
    let r0 = mk_vec(s0_m.dimension(), 1.13);
    let l1 = mk_vec(s1_m.dimension(), 0.59);
    let r1 = mk_vec(s1_m.dimension(), 1.37);
    let root0 = crate::dcb::cc::dea::DeaRoot::for_test(
        (0, 0),
        s0_m.hbar.key,
        -0.8,
        l0.clone(),
        r0.clone(),
        Some(-0.8),
    );
    let root1 = crate::dcb::cc::dea::DeaRoot::for_test(
        (1, 1),
        s1_m.hbar.key,
        -0.6,
        l1.clone(),
        r1.clone(),
        Some(-0.6),
    );
    let bc0 = BraFoldedCache::build_for_root(&s0_m, &root0).unwrap();
    let bc1 = BraFoldedCache::build_for_root(&s1_m, &root1).unwrap();

    for (lbl, bra_m, ket_m, bra_d, ket_d, br, kr, bc, lb, rk, wb, wk) in [
        ("0e<-1o", &s0_m, &s1_m, &s0_d, &s1_d, &root0, &root1, bc0.as_ref(), &l0, &r1, -0.8, -0.6),
        ("1o<-0e", &s1_m, &s0_m, &s1_d, &s0_d, &root1, &root0, bc1.as_ref(), &l1, &r0, -0.6, -0.8),
    ] {
        let exp_nocache =
            DeaTransitionDensity::between_with_norms(bra_m, ket_m, 1, br, kr, 1.0, 1.0)
                .unwrap()
                .expect(&op_m)
                .unwrap();
        let exp_cache =
            DeaTransitionDensity::between_with_bra_cache(bra_m, ket_m, 1, br, kr, 1.0, 1.0, bc)
                .unwrap()
                .expect(&op_m)
                .unwrap();
        let y_fwd = op_m.apply(bra_m, ket_m, Some(wb), Some(wk), rk).unwrap();
        let y_tr = op_m.apply_transpose(bra_m, ket_m, Some(wb), Some(wk), lb).unwrap();
        let y_tr_c =
            op_m.apply_transpose_with_bra_cache(bra_m, ket_m, Some(wb), Some(wk), lb, bc).unwrap();
        let val_fwd = inner(lb, &y_fwd);
        let val_tr = inner(&y_tr, rk);
        let val_tr_c = inner(&y_tr_c, rk);
        let want_d = DeaTransitionDensity::from_vectors(bra_d, ket_d, 1, lb, rk)
            .unwrap()
            .expect(&op_d)
            .unwrap();
        close(exp_cache, exp_nocache, 1e-11, &format!("mixed {lbl} cache vs nocache"));
        close(val_fwd, exp_nocache, 1e-11, &format!("mixed {lbl} apply vs expect"));
        close(val_tr, exp_nocache, 1e-11, &format!("mixed {lbl} apply_t vs expect"));
        close(val_tr_c, exp_nocache, 1e-11, &format!("mixed {lbl} apply_t_cache vs expect"));
        close(exp_nocache, want_d, 1e-8, &format!("mixed {lbl} vs all-Direct"));
    }
}

#[test]
fn test_dea_core_field_relaxation_matches_finite_field_and_commutator_oracle_on_be() {
    use crate::dcb::cc::dea::{DeaCoreFieldWorkspace, DeaHamiltonian, DressedDeaOperator};
    use crate::linalg::LuFactor;

    let mut radial = DcbConfig::coulomb_only(4, Some(9), 2);
    radial.n_spans = 12;
    radial.r_max = 22.0;
    radial.l_max = 1;
    let df = DiracFockAtom::solve(radial);
    assert!(df.scf_converged);
    let cfg = LccsdConfig {
        breit_mode: Default::default(),
        l_max: 1,
        n_virt_per_kappa: 2,
        k_max: 2,
        kernel_rank_tol: 1e-13,
        max_iters: 160,
        tol: 5e-15,
        mixing: 0.55,
        ..Default::default()
    };
    let cs = CoulombSpace::build(&df, &cfg);
    let cc = solve_ccsd_core(&cs, &cfg);
    assert!(cc.core.final_residual <= cfg.tol);

    let o = Oracle::new(&cs, &cc);
    let n_core = o.reference.count_ones();
    let n_elec = n_core + 2;

    // Build closed-shell M = 0 core space (even + odd) and excitation strings T = T1 + T2.
    let mut core_dets = determinants(&cs, &o, 0, 0, u32::MAX);
    core_dets.extend(determinants(&cs, &o, 0, 1, u32::MAX));
    core_dets.sort_unstable();
    let core_ref = core_dets.binary_search(&o.reference).unwrap();

    struct ExcStr {
        term: Term,
        phase: f64,
        row: usize,
    }
    let mut strings: Vec<ExcStr> = Vec::new();
    for (row, &det) in core_dets.iter().enumerate() {
        let holes: Vec<_> = o.core.iter().copied().filter(|p| det & (1 << p) == 0).collect();
        let parts: Vec<_> = o.virtuals.iter().copied().filter(|p| det & (1 << p) != 0).collect();
        let term = match (holes.as_slice(), parts.as_slice()) {
            ([i], [a]) => Term::One(*a, *i),
            ([i, j], [a, b]) => Term::Two(*a, *b, *i, *j),
            _ => continue,
        };
        let (tgt, ph) = term.apply(o.reference).unwrap();
        assert_eq!(tgt, det);
        strings.push(ExcStr { term, phase: ph, row });
    }
    let build_links = |dets: &[u32]| -> Vec<Vec<(usize, usize, f64)>> {
        strings
            .iter()
            .map(|s| {
                dets.iter()
                    .enumerate()
                    .filter_map(|(j, &ket)| {
                        let (bra, sgn) = s.term.apply(ket)?;
                        let i = dets.binary_search(&bra).ok()?;
                        Some((i, j, s.phase * sgn))
                    })
                    .collect()
            })
            .collect()
    };
    let core_links = build_links(&core_dets);
    let h_core = normal_hamiltonian(&cs, &o, &core_dets);
    let exp_t =
        |links: &[Vec<(usize, usize, f64)>], t: &[f64], sign: f64, vec: &[f64]| -> Vec<f64> {
            let mut tot = vec.to_vec();
            let mut term = vec.to_vec();
            for k in 1..=(n_core as usize) {
                let mut nxt = vec![0.0; vec.len()];
                let mut any = false;
                for (lks, &amp) in links.iter().zip(t) {
                    if amp == 0.0 {
                        continue;
                    }
                    let c = sign * amp / (k as f64);
                    for &(i, j, s) in lks {
                        let v = term[j];
                        if v != 0.0 {
                            nxt[i] += c * s * v;
                            any = true;
                        }
                    }
                }
                if !any {
                    break;
                }
                for (dst, &src) in tot.iter_mut().zip(&nxt) {
                    *dst += src;
                }
                term = nxt;
            }
            tot
        };

    let mut ref_ket = vec![0.0; core_dets.len()];
    ref_ket[core_ref] = 1.0;
    let core_jacobian = |t: &[f64]| -> Mat<f64> {
        let h0 =
            exp_t(&core_links, t, -1.0, &mul_vec(&h_core, &exp_t(&core_links, t, 1.0, &ref_ket)));
        let nt = strings.len();
        let mut jac = Mat::zeros(nt, nt);
        for (col, op) in strings.iter().enumerate() {
            let mut ket = vec![0.0; core_dets.len()];
            ket[op.row] = 1.0;
            let mut act =
                exp_t(&core_links, t, -1.0, &mul_vec(&h_core, &exp_t(&core_links, t, 1.0, &ket)));
            for &(i, k, s) in &core_links[col] {
                act[i] -= s * h0[k];
            }
            for (r, bra_op) in strings.iter().enumerate() {
                jac[(r, col)] = act[bra_op.row];
            }
        }
        jac
    };
    let solve_core_ccsd =
        |o_mat: Option<&Mat<f64>>, lam: f64, init: &[f64], lu: &LuFactor| -> (Vec<f64>, f64) {
            let mut t = init.to_vec();
            for _ in 0..80 {
                let psi = exp_t(&core_links, &t, 1.0, &ref_ket);
                let mut hpsi = mul_vec(&h_core, &psi);
                if let Some(om) = o_mat {
                    if lam != 0.0 {
                        let opsi = mul_vec(om, &psi);
                        for (h, d) in hpsi.iter_mut().zip(opsi) {
                            *h += lam * d;
                        }
                    }
                }
                let bar = exp_t(&core_links, &t, -1.0, &hpsi);
                let res = Col::from_fn(strings.len(), |i| bar[strings[i].row]);
                let max_r = (0..strings.len()).map(|i| res[i].abs()).fold(0.0_f64, f64::max);
                if max_r < 1e-15 {
                    return (t, bar[core_ref]);
                }
                let step = lu.solve_vec(&res).unwrap();
                for i in 0..t.len() {
                    t[i] -= step[i];
                }
            }
            panic!("determinant CCSD failed to converge at lambda={lam:e}");
        };
    let t_zero_init = vec![0.0; strings.len()];
    let lu0 = LuFactor::new(&core_jacobian(&t_zero_init));
    let (t0, e0) = solve_core_ccsd(None, 0.0, &t_zero_init, &lu0);
    close(e0, cc.e_corr_core_au, 1e-12, "determinant CCSD ground correlation energy");
    let jac0 = core_jacobian(&t0);
    let lu_jac0 = LuFactor::new(&jac0);

    // Solve spherical DEA sectors `0e` and `1o`.
    let s0e = DeaHamiltonian::new(&cs, &cc, 0, 0).unwrap();
    let s1o = s0e.with_symmetry(1, 1).unwrap();
    let r0 = s0e.solve(1, 1e-13).unwrap();
    let r1 = s1o.solve(2, 1e-13).unwrap();

    // 1. Exact finite-field `H + lambda * O` check on `1o` (`M = 1`) for HFS-M1 (`K=1`) and HFS-E2 (`K=2`)!
    //    - On `r1[1]` (`2s2p ^1P_1`, isolated from neighboring M=1 states by ~0.08 Ha): check full
    //      eigenvalue finite difference `dE/dlambda`.
    //    - On `r1[0]` (`2s2p ^3P_1`, huge 1s spin-contact core polarization, split from `^3P_2` by
    //      only ~1e-5 Ha): check exact finite-field Hellmann-Feynman `<L_0 | dHbar/dlambda | R_0>`.
    let dea_o1_all = electron_determinants(&cs, &o, n_elec, 2, Some(1), u32::MAX);
    let dea_o1_p: Vec<usize> = dea_o1_all
        .iter()
        .enumerate()
        .filter_map(|(i, &d)| ((o.reference & !d).count_ones() <= 1).then_some(i))
        .collect();
    let dea_o1_p_dets: Vec<u32> = dea_o1_p.iter().map(|&i| dea_o1_all[i]).collect();
    let dea_o1_links = build_links(&dea_o1_all);
    let h_dea_o1 = normal_hamiltonian(&cs, &o, &dea_o1_all);
    let u1o = dea_columns_at(&o, &dea_o1_p_dets, &s1o, 2);
    let r_det0 = mul_vec(&u1o, &r1[0].right);
    let l_det0 = mul_vec(&u1o, &r1[0].left);
    let r_det1 = mul_vec(&u1o, &r1[1].right);
    let l_det1 = mul_vec(&u1o, &r1[1].left);

    let dea_hbar_p_at = |o_core: &Mat<f64>, o_dea: &Mat<f64>, lam: f64| -> Mat<f64> {
        let (t_lam, e_lam) = solve_core_ccsd(Some(o_core), lam, &t0, &lu_jac0);
        let np = dea_o1_p.len();
        let mut hbar_p = Mat::zeros(np, np);
        for (c, &gc) in dea_o1_p.iter().enumerate() {
            let mut e_vec = vec![0.0; dea_o1_all.len()];
            e_vec[gc] = 1.0;
            let psi = exp_t(&dea_o1_links, &t_lam, 1.0, &e_vec);
            let mut hpsi = mul_vec(&h_dea_o1, &psi);
            if lam != 0.0 {
                let opsi = mul_vec(o_dea, &psi);
                for (h, d) in hpsi.iter_mut().zip(opsi) {
                    *h += lam * d;
                }
            }
            let bar = exp_t(&dea_o1_links, &t_lam, -1.0, &hpsi);
            for (r, &gr) in dea_o1_p.iter().enumerate() {
                hbar_p[(r, c)] = bar[gr] - if r == c { e_lam } else { 0.0 };
            }
        }
        hbar_p
    };
    let track_isolated_eig = |hbar_p: &Mat<f64>, e_ref: f64, l0: &[f64], r0: &[f64]| -> f64 {
        let np = hbar_p.nrows();
        let mut r_vec = r0.to_vec();
        let mut omega = e_ref;
        let shift = e_ref - 1e-6;
        let mut shifted = hbar_p.clone();
        for i in 0..np {
            shifted[(i, i)] -= shift;
        }
        let lu = LuFactor::new(&shifted);
        for _ in 0..20 {
            let rhs = Col::from_fn(np, |i| r_vec[i]);
            let nxt = lu.solve_vec(&rhs).unwrap();
            let nrm: f64 = (0..np).map(|i| nxt[i] * nxt[i]).sum::<f64>().sqrt();
            for i in 0..np {
                r_vec[i] = nxt[i] / nrm;
            }
            let hr = mul_vec(hbar_p, &r_vec);
            let next_w = inner(l0, &hr) / inner(l0, &r_vec);
            if (next_w - omega).abs() < 1e-15 {
                omega = next_w;
                break;
            }
            omega = next_w;
        }
        omega
    };

    let hfs_m1_red = reduced_m1_matrix(&df, &cs, UniformBall::from_nuclear_model(&df.cfg.nuclear));
    let hfs_e2_red = reduced_e2_hfs_matrix(
        &df,
        &cs,
        UniformBall::quadrupole_from_nuclear_model(&df.cfg.nuclear),
    );
    let m1_red = reduced_magnetic_dipole_matrix(&df, &cs);

    let mut ws10 = DeaCoreFieldWorkspace::new(&s1o, 1, 0, 1e-13).unwrap();
    let mut ws20 = DeaCoreFieldWorkspace::new(&s1o, 2, 0, 1e-13).unwrap();

    for (label, rank, red, ws, min_shift) in [
        ("HFS-M1", 1usize, &hfs_m1_red, &mut ws10, 1e-6_f64),
        ("HFS-E2", 2usize, &hfs_e2_red, &mut ws20, 1e-9_f64),
    ] {
        let op_terms = rank_tensor(&cs, &o, rank, red);
        let o_core = bare_matrix(&core_dets, &core_dets, &op_terms, 0.0);
        let o_dea = bare_matrix(&dea_o1_all, &dea_o1_all, &op_terms, 0.0);
        let op_scale = red.iter().map(|v| v.abs()).fold(0.0_f64, f64::max).max(1.0);
        let h = 1e-5 / op_scale;
        let hp_p1 = dea_hbar_p_at(&o_core, &o_dea, h);
        let hp_m1 = dea_hbar_p_at(&o_core, &o_dea, -h);
        let hp_p2 = dea_hbar_p_at(&o_core, &o_dea, 2.0 * h);
        let hp_m2 = dea_hbar_p_at(&o_core, &o_dea, -2.0 * h);

        // (a) Isolated `r1[1]` (`2s2p ^1P_1`): exact eigenvalue derivative `dE/dlambda`!
        let d1_e = (track_isolated_eig(&hp_p1, r1[1].energy, &l_det1, &r_det1)
            - track_isolated_eig(&hp_m1, r1[1].energy, &l_det1, &r_det1))
            / (2.0 * h);
        let d2_e = (track_isolated_eig(&hp_p2, r1[1].energy, &l_det1, &r_det1)
            - track_isolated_eig(&hp_m2, r1[1].energy, &l_det1, &r_det1))
            / (4.0 * h);
        let fd_eig1 = (4.0 * d1_e - d2_e) / 3.0;

        // (b) `r1[0]` (`2s2p ^3P_1`): exact finite-field Hellmann-Feynman `<L_0 | dHbar/dlambda | R_0>`!
        let exp_h = |mat: &Mat<f64>| inner(&l_det0, &mul_vec(mat, &r_det0));
        let d1_h = (exp_h(&hp_p1) - exp_h(&hp_m1)) / (2.0 * h);
        let d2_h = (exp_h(&hp_p2) - exp_h(&hp_m2)) / (4.0 * h);
        let fd_hf0 = (4.0 * d1_h - d2_h) / 3.0;

        let dressed = DressedDeaOperator::for_sector(&s1o, rank, 0, red).unwrap();
        let resp = ws.solve_static(red).unwrap();
        let we = wigner3j(1.0, rank as f64, 1.0, -1.0, 0.0, 1.0);

        let (fixed0, relaxed0) =
            resp.evaluate_between(&s1o, &s1o, &dressed, &r1[0], &r1[0]).unwrap();
        let (fixed1, relaxed1) =
            resp.evaluate_between(&s1o, &s1o, &dressed, &r1[1], &r1[1]).unwrap();
        let shift0 = we * (relaxed0 - fixed0);
        let shift1 = we * (relaxed1 - fixed1);
        assert!(
            shift0.abs().max(shift1.abs()) > min_shift,
            "{label}: expected nonzero core-field polarization shift, got ({shift0:.3e}, {shift1:.3e})"
        );
        close(
            we * relaxed0,
            fd_hf0,
            1e-7 * op_scale.max(1.0),
            &format!("DEA finite-field Hellmann-Feynman {label} (3P1)"),
        );
        close(
            we * relaxed1,
            fd_eig1,
            1e-7 * op_scale.max(1.0),
            &format!("DEA finite-field eigenvalue dE/dlambda {label} (1P1)"),
        );
    }

    // 2. Verify frequency-shifted odd-parity `E1` (`rank = 1, odd`, `0e <- 1o` and `1o <- 0e`)
    //    matches exact determinant `<L_bra | [Hbar, X(omega)] - omega X(omega) | R_ket> / we`!
    let dea_m0_all = electron_determinants(&cs, &o, n_elec, 0, None, u32::MAX);
    let dea_m0_links = build_links(&dea_m0_all);
    let h_dea_m0 = normal_hamiltonian(&cs, &o, &dea_m0_all);
    let mut hbar_m0 = Mat::zeros(dea_m0_all.len(), dea_m0_all.len());
    for c in 0..dea_m0_all.len() {
        let mut e_vec = vec![0.0; dea_m0_all.len()];
        e_vec[c] = 1.0;
        let bar = exp_t(
            &dea_m0_links,
            &t0,
            -1.0,
            &mul_vec(&h_dea_m0, &exp_t(&dea_m0_links, &t0, 1.0, &e_vec)),
        );
        for r in 0..dea_m0_all.len() {
            hbar_m0[(r, c)] = bar[r] - if r == c { e0 } else { 0.0 };
        }
    }
    let e1_terms = dipole(&cs, &o);
    let o_e1_core = bare_matrix(&core_dets, &core_dets, &e1_terms, 0.0);
    let obar_e1_ref = exp_t(
        &core_links,
        &t0,
        -1.0,
        &mul_vec(&o_e1_core, &exp_t(&core_links, &t0, 1.0, &ref_ket)),
    );
    let u0e_m0 = dea_columns_at(&o, &dea_m0_all, &s0e, 0);
    let u1o_m0 = dea_columns_at(&o, &dea_m0_all, &s1o, 0);
    let mut ws11 = DeaCoreFieldWorkspace::new(&s0e, 1, 1, 1e-13).unwrap();
    let e1_drive = ws11.core_drive(&cs.z_e1).unwrap();
    for (label, bra, ket, b_root, k_root, ub, uk) in [
        ("E1 0e<-1o", &s0e, &s1o, &r0[0], &r1[1], &u0e_m0, &u1o_m0),
        ("E1 1o<-0e", &s1o, &s0e, &r1[1], &r0[0], &u1o_m0, &u0e_m0),
    ] {
        let omega = b_root.energy - k_root.energy;
        let mut jac_w = jac0.clone();
        for i in 0..strings.len() {
            jac_w[(i, i)] -= omega;
        }
        let rhs_w = Col::from_fn(strings.len(), |i| -obar_e1_ref[strings[i].row]);
        let x_w = lu_solve_vec(&jac_w, &rhs_w).unwrap();
        let l_f = mul_vec(ub, &b_root.left);
        let r_f = mul_vec(uk, &k_root.right);
        let apply_x = |vec: &[f64]| -> Vec<f64> {
            let mut out = vec![0.0; vec.len()];
            for (lks, &xv) in dea_m0_links.iter().zip(x_w.iter()) {
                if xv == 0.0 {
                    continue;
                }
                for &(i, j, s) in lks {
                    out[i] += xv * s * vec[j];
                }
            }
            out
        };
        let xr = apply_x(&r_f);
        let hr = mul_vec(&hbar_m0, &r_f);
        let x_hr = apply_x(&hr);
        let h_xr = mul_vec(&hbar_m0, &xr);
        let comm: f64 = (0..l_f.len()).map(|i| l_f[i] * (h_xr[i] - x_hr[i] - omega * xr[i])).sum();
        let jb = bra.j_tot as f64;
        let jk = ket.j_tot as f64;
        let we = (-1.0_f64).powi(bra.j_tot as i32) * wigner3j(jb, 1.0, jk, 0.0, 0.0, 0.0);
        let want = comm / we;
        let resp = ws11.solve_shifted_from_drive(&e1_drive, omega).unwrap();
        let got = resp.relaxation_between(bra, ket, b_root, k_root).unwrap();
        close(got, want, 1e-11, &format!("DEA on-shell {label} core-field relaxation"));
    }

    // 3. Verify `relaxed_moments_batch_with_tol` matches `evaluate_between` before & after `release_action_plans`.
    let (m1_batch, e2_batch) = s1o
        .relaxed_moments_batch_with_tol(
            &[(&s1o, &r1[0])],
            &[&m1_red, &hfs_m1_red],
            &[&hfs_e2_red],
            1e-13,
        )
        .unwrap();
    let op_m1 = s1o.dress_operator(1, 0, &m1_red).unwrap();
    let (_, want_m1) = ws10
        .solve_static(&m1_red)
        .unwrap()
        .evaluate_between(&s1o, &s1o, &op_m1, &r1[0], &r1[0])
        .unwrap();
    close(m1_batch[0][0], want_m1, 1e-12, "DEA batch relaxed M1 vs workspace");
    let mut s1o_slim = s0e.with_symmetry(1, 1).unwrap();
    s1o_slim.release_action_plans();
    let (m1_slim, e2_slim) = s1o_slim
        .relaxed_moments_batch_with_tol(
            &[(&s1o_slim, &r1[0])],
            &[&m1_red, &hfs_m1_red],
            &[&hfs_e2_red],
            1e-13,
        )
        .unwrap();
    close(m1_slim[0][0], m1_batch[0][0], 1e-13, "DEA batch M1 after release_action_plans");
    close(m1_slim[1][0], m1_batch[1][0], 1e-13, "DEA batch HFS-M1 after release_action_plans");
    close(e2_slim[0][0], e2_batch[0][0], 1e-13, "DEA batch HFS-E2 after release_action_plans");

    // 4. Reject off-shell shifts and mismatched tensor ranks cleanly.
    let resp_m1_static = ws10.solve_static(&m1_red).unwrap();
    let resp_e2_static = ws20.solve_static(&hfs_e2_red).unwrap();
    let op_e2 = s1o.dress_operator(2, 0, &hfs_e2_red).unwrap();
    let resp_e1_offshell = ws11.solve_shifted_from_drive(&e1_drive, 0.0).unwrap();
    assert!(
        resp_e1_offshell.relaxation_between(&s0e, &s1o, &r0[0], &r1[1]).is_err(),
        "off-shell E1 shift=0 must be rejected when E_bra != E_ket"
    );
    assert!(
        resp_e2_static.evaluate_between(&s1o, &s1o, &op_m1, &r1[0], &r1[0]).is_err(),
        "rank-1 operator paired with rank-2 response must be rejected"
    );
    assert!(
        s1o.evaluate_relaxed_root_moments(&r1[0], &[], &[(&op_m1, &resp_e2_static)], &[]).is_err(),
        "rank-2 response inside rank1_relaxed slot must be rejected"
    );
    assert!(
        s1o.evaluate_relaxed_root_moments(&r1[0], &[], &[], &[(&op_e2, &resp_m1_static)]).is_err(),
        "rank-1 response inside rank2_relaxed slot must be rejected"
    );
}

#[test]
fn test_dea_4p2h_core_field_relaxation_helpers_and_ward_identity_on_be() {
    use crate::dcb::cc::dea::{DeaCoreFieldWorkspace, DeaHamiltonian};

    let mut radial = DcbConfig::coulomb_only(4, Some(9), 2);
    radial.n_spans = 12;
    radial.r_max = 22.0;
    radial.l_max = 1;
    let df = DiracFockAtom::solve(radial);
    assert!(df.scf_converged);
    let cfg = LccsdConfig {
        breit_mode: Default::default(),
        l_max: 1,
        n_virt_per_kappa: 2,
        k_max: 2,
        kernel_rank_tol: 1e-13,
        max_iters: 160,
        tol: 5e-15,
        mixing: 0.55,
        ..Default::default()
    };
    let cs = CoulombSpace::build(&df, &cfg);
    let cc = solve_ccsd_core(&cs, &cfg);
    assert!(cc.core.final_residual <= cfg.tol);

    let mut s0e = DeaHamiltonian::new(&cs, &cc, 0, 0).unwrap();
    let e_ion = s0e.first_ionization_threshold().unwrap();
    s0e.enable_ip_hole_self_energy(e_ion).unwrap();
    let mut s1o = s0e.with_symmetry(1, 1).unwrap();
    s1o.attach_ip_hole_self_energy_from(&s0e, e_ion).unwrap();
    let r1_right = s1o.solve_right(2, 1e-8).unwrap();
    let sc_roots = s1o.solve_roots_consistent(&[0, 1], &r1_right, 1e-12).unwrap();

    // Exact rotational Ward identity: for O = J, fixed/sqrt(6) == 1 and core relaxation == 0.
    let n_orb = cs.orbs.len();
    let mut j_red = vec![0.0; n_orb * n_orb];
    for (p, orb) in cs.orbs.iter().enumerate() {
        j_red[p * n_orb + p] = (orb.j * (orb.j + 1.0) * (2.0 * orb.j + 1.0)).sqrt();
    }
    let op_j = s1o.dress_operator(1, 0, &j_red).unwrap();
    let mut ws10 = DeaCoreFieldWorkspace::new(&s1o, 1, 0, 1e-13).unwrap();
    let resp_j = ws10.solve_static(&j_red).unwrap();
    let (j_fixed, j_relaxed) =
        resp_j.evaluate_between(&s1o, &s1o, &op_j, &sc_roots[0], &sc_roots[0]).unwrap();
    let j1_norm = 6.0_f64.sqrt();
    close(j_fixed / j1_norm, 1.0, 1e-12, "DEA(4p2h) Ward identity O=J fixed");
    close(j_relaxed - j_fixed, 0.0, 1e-12, "DEA(4p2h) Ward identity O=J core relaxation");

    // Verify `relaxed_moments_batch_with_tol` works before and after `release_action_plans()`.
    let m1_red = reduced_magnetic_dipole_matrix(&df, &cs);
    let hfs_m1_red = reduced_m1_matrix(&df, &cs, UniformBall::from_nuclear_model(&df.cfg.nuclear));
    let hfs_e2_red = reduced_e2_hfs_matrix(
        &df,
        &cs,
        UniformBall::quadrupole_from_nuclear_model(&df.cfg.nuclear),
    );
    let (m1_before, e2_before) = s1o
        .relaxed_moments_batch_with_tol(
            &[(&s1o, &sc_roots[0]), (&s1o, &sc_roots[1])],
            &[&m1_red, &hfs_m1_red],
            &[&hfs_e2_red],
            1e-12,
        )
        .unwrap();
    s1o.release_action_plans();
    let (m1_after, e2_after) = s1o
        .relaxed_moments_batch_with_tol(
            &[(&s1o, &sc_roots[0]), (&s1o, &sc_roots[1])],
            &[&m1_red, &hfs_m1_red],
            &[&hfs_e2_red],
            1e-12,
        )
        .unwrap();
    for si in 0..2 {
        close(m1_after[0][si], m1_before[0][si], 1e-13, "DEA(4p2h) M1 after release_action_plans");
        close(
            m1_after[1][si],
            m1_before[1][si],
            1e-13,
            "DEA(4p2h) HFS-M1 after release_action_plans",
        );
        close(
            e2_after[0][si],
            e2_before[0][si],
            1e-13,
            "DEA(4p2h) HFS-E2 after release_action_plans",
        );
    }
    let op_hfs_m1 = s1o.dress_operator(1, 0, &hfs_m1_red).unwrap();
    let (hfs_m1_fixed, hfs_m1_rel) = ws10
        .solve_static(&hfs_m1_red)
        .unwrap()
        .evaluate_between(&s1o, &s1o, &op_hfs_m1, &sc_roots[0], &sc_roots[0])
        .unwrap();
    close(m1_after[1][0], hfs_m1_rel, 1e-12, "DEA(4p2h) batch HFS-M1 vs workspace");
    assert!(
        (hfs_m1_rel - hfs_m1_fixed).abs() > 1e-6,
        "expected nonzero DEA(4p2h) HFS-M1 core-field polarization shift"
    );

    // Mismatched IP hole self-energy contexts (pure IP-CCSD vs IP-CCSD+triples) must be rejected.
    let mut s1o_ccsd = DeaHamiltonian::new(&cs, &cc, 1, 1).unwrap();
    s1o_ccsd.enable_ip_ccsd_hole_self_energy(e_ion).unwrap();
    let op_hfs_ccsd = s1o_ccsd.dress_operator(1, 0, &hfs_m1_red).unwrap();
    assert!(
        resp_j.evaluate_between(&s1o, &s1o, &op_hfs_ccsd, &sc_roots[0], &sc_roots[0]).is_err(),
        "DEA(4p2h) must reject operator dressed with incompatible IP hole tables"
    );
    assert!(
        s1o.relaxed_moments_batch_with_tol(
            &[(&s1o, &sc_roots[0]), (&s1o_ccsd, &sc_roots[0])],
            &[&hfs_m1_red],
            &[],
            1e-12,
        )
        .is_err(),
        "DEA(4p2h) batch must reject sectors with incompatible IP hole self-energy contexts"
    );
}
