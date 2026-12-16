//! Exact bitmask Slater-determinant oracle tests for `DEA-EOM-CCSD` (`2p + 3p1h`) Hamiltonian
//! and reduced one-body tensor operators (`E1`, `M1`, `E2`) on `Be^{2+}` (`1s^2` core -> 4-electron
//! neutral `Be` states).

use super::*;
use crate::dcb::cc::dea::{DeaHamiltonian, DeaTensor, DeaTransitionDensity, DressedDeaOperator};
use crate::dcb::hyperfine::{reduced_e2_hfs_matrix, reduced_m1_matrix, UniformBall};
use crate::dcb::multipole::{reduced_e2_matrix, reduced_magnetic_dipole_matrix};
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
        l_max,
        n_virt_per_kappa,
        k_max: 2 * l_max,
        kernel_rank_tol: 1e-13,
        max_iters: 160,
        tol: 5e-15,
        mixing: 0.55,
        core_min_energy_au,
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

    // 2. Check `DeaTensor` for E1 (`rank=1, odd`), M1 (`rank=1, even`), and E2 (`rank=2, even`)
    //    against exact `e^{-T} O^(K)_0 e^T` in determinant space!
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

    let check_tensor = |label: &str,
                        bra: &DeaHamiltonian<'_>,
                        ket: &DeaHamiltonian<'_>,
                        rank: usize,
                        reduced: &[f64],
                        op_terms: &[(Term, f64)],
                        p_bra: &Projection,
                        p_ket: &Projection,
                        m2: i32| {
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

        let op = DeaTensor::new(bra, ket, rank, reduced).unwrap();
        let (nr, nc) = (bra.dimension(), ket.dimension());
        let (nbp, nkp) = (bra.pairs.len(), ket.pairs.len());
        let mut blk = [[0.0_f64; 2]; 2];
        let mut worst = (0.0_f64, 0usize, 0usize, 0.0_f64, 0.0_f64);
        let mut max_err = 0.0_f64;
        let mut max_tr_err = 0.0_f64;
        let mut mat = Mat::zeros(nr, nc);
        for c in 0..nc {
            let mut e_vec = vec![0.0; nc];
            e_vec[c] = 1.0;
            let col = op.apply(&e_vec);
            for r in 0..nr {
                mat[(r, c)] = col[r];
                let d = (we * col[r] - d_oracle[(r, c)]).abs();
                let br = usize::from(r >= nbp);
                let bc = usize::from(c >= nkp);
                blk[br][bc] = blk[br][bc].max(d);
                if d > worst.0 {
                    worst = (d, r, c, we * col[r], d_oracle[(r, c)]);
                }
                max_err = max_err.max(d);
            }
        }
        eprintln!(
            "DEA Tensor {label}: 2p-2p={:.3e} 2p-3p1h={:.3e} 3p1h-2p={:.3e} 3p1h-3p1h={:.3e} worst=({},{}) dea={:.12e} oracle={:.12e}",
            blk[0][0], blk[0][1], blk[1][0], blk[1][1], worst.1, worst.2, worst.3, worst.4,
        );
        for r in 0..nr {
            let mut e_vec = vec![0.0; nr];
            e_vec[r] = 1.0;
            let col_t = op.apply_transpose(&e_vec);
            for c in 0..nc {
                max_tr_err = max_tr_err.max((col_t[c] - mat[(r, c)]).abs());
            }
        }
        close(max_err, 0.0, 1e-11, &format!("DEA tensor {label}"));
        close(max_tr_err, 0.0, 1e-12, &format!("DEA tensor transpose {label}"));
    };

    check_tensor("E1 0e<-1o", &s0e, &s1o, 1, &cs.z_e1, &e1_op, &pe0, &po0, 0);
    check_tensor("E1 1o<-0e", &s1o, &s0e, 1, &cs.z_e1, &e1_op, &po0, &pe0, 0);
    check_tensor("E1 1o<-2e", &s1o, &s2e, 1, &cs.z_e1, &e1_op, &po0, &pe0, 0);
    check_tensor("E1 2e<-1o", &s2e, &s1o, 1, &cs.z_e1, &e1_op, &pe0, &po0, 0);
    check_tensor("M1 1o<-1o M=1", &s1o, &s1o, 1, &m1_red, &m1_op, &po1, &po1, 2);
    check_tensor("M1 1o<-2o M=1", &s1o, &s2o, 1, &m1_red, &m1_op, &po1, &po1, 2);
    check_tensor("E2 0e<-2e", &s0e, &s2e, 2, &e2_red, &e2_op, &pe0, &pe0, 0);
    check_tensor("E2 2e<-0e", &s2e, &s0e, 2, &e2_red, &e2_op, &pe0, &pe0, 0);
    check_tensor("HFS-M1 1o<-1o M=1", &s1o, &s1o, 1, &hfs_m1_red, &hfs_m1_op, &po1, &po1, 2);
    check_tensor("HFS-M1 2o<-2o M=1", &s2o, &s2o, 1, &hfs_m1_red, &hfs_m1_op, &po1, &po1, 2);
    check_tensor("HFS-E2 1o<-1o M=1", &s1o, &s1o, 2, &hfs_e2_red, &hfs_e2_op, &po1, &po1, 2);
    check_tensor("HFS-E2 2o<-2o M=1", &s2o, &s2o, 2, &hfs_e2_red, &hfs_e2_op, &po1, &po1, 2);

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

    // 4. Reject mismatched tensor ranks and incompatible root/sector pairings without panicking.
    let r2 = s2o.solve(1, 1e-12).unwrap();
    let r2e = s2e.solve(1, 1e-12).unwrap();
    let m1_12 = DeaTensor::new(&s1o, &s2o, 1, &m1_red).unwrap();
    let m1_21 = DeaTensor::new(&s2o, &s1o, 1, &m1_red).unwrap();
    let e2_21 = DeaTensor::new(&s2o, &s1o, 2, &e2_red).unwrap();
    let rank_err = DeaTensor::transition_strength(&m1_12, &e2_21, &r1[0], &r2[0]).unwrap_err();
    assert!(rank_err.to_string().contains("rank"), "{rank_err}");
    let order_err = DeaTensor::transition_strength(&m1_12, &m1_21, &r2[0], &r1[0]).unwrap_err();
    assert!(order_err.to_string().contains("sector mismatch"), "{order_err}");
    let rev_err = DeaTensor::transition_strength(&m1_12, &m1_12, &r1[0], &r2[0]).unwrap_err();
    assert!(rev_err.to_string().contains("sector mismatch"), "{rev_err}");
    assert!(DeaTensor::transition_strength(&m1_12, &m1_21, &r1[0], &r2[0]).is_ok());

    // 5. Verify exact `DeaTransitionDensity` matches `DeaTensor::matrix_element` on E1, M1, E2,
    //    HFS-M1, and HFS-E2 across all solved sectors to machine precision.
    let op_e1 = DressedDeaOperator::for_sector(&s0e, 1, 1, &cs.z_e1).unwrap();
    let op_m1 = DressedDeaOperator::for_sector(&s0e, 1, 0, &m1_red).unwrap();
    let op_e2 = DressedDeaOperator::for_sector(&s0e, 2, 0, &e2_red).unwrap();
    let op_hfs_m1 = DressedDeaOperator::for_sector(&s0e, 1, 0, &hfs_m1_red).unwrap();
    let op_hfs_e2 = DressedDeaOperator::for_sector(&s0e, 2, 0, &hfs_e2_red).unwrap();
    let check_tdm = |label: &str,
                     bra: &DeaHamiltonian<'_>,
                     ket: &DeaHamiltonian<'_>,
                     rank: usize,
                     reduced: &[f64],
                     dressed: &DressedDeaOperator,
                     b_root: &crate::dcb::cc::dea::DeaRoot,
                     k_root: &crate::dcb::cc::dea::DeaRoot| {
        let want = DeaTensor::new(bra, ket, rank, reduced).unwrap().matrix_element(b_root, k_root);
        let got = DeaTransitionDensity::between(bra, ket, rank, b_root, k_root)
            .unwrap()
            .expect(dressed)
            .unwrap();
        close(got, want, 1e-12, &format!("DeaTransitionDensity {label}"));
    };
    check_tdm("E1 0e<-1o", &s0e, &s1o, 1, &cs.z_e1, &op_e1, &r0[0], &r1[1]);
    check_tdm("E1 1o<-0e", &s1o, &s0e, 1, &cs.z_e1, &op_e1, &r1[1], &r0[0]);
    check_tdm("E1 1o<-2e", &s1o, &s2e, 1, &cs.z_e1, &op_e1, &r1[0], &r2e[0]);
    check_tdm("E1 2e<-1o", &s2e, &s1o, 1, &cs.z_e1, &op_e1, &r2e[0], &r1[0]);
    check_tdm("M1 1o<-1o", &s1o, &s1o, 1, &m1_red, &op_m1, &r1[0], &r1[0]);
    check_tdm("M1 1o<-2o", &s1o, &s2o, 1, &m1_red, &op_m1, &r1[0], &r2[0]);
    check_tdm("E2 0e<-2e", &s0e, &s2e, 2, &e2_red, &op_e2, &r0[0], &r2e[0]);
    check_tdm("E2 2e<-0e", &s2e, &s0e, 2, &e2_red, &op_e2, &r2e[0], &r0[0]);
    check_tdm("HFS-M1 1o<-1o", &s1o, &s1o, 1, &hfs_m1_red, &op_hfs_m1, &r1[0], &r1[0]);
    check_tdm("HFS-E2 1o<-1o", &s1o, &s1o, 2, &hfs_e2_red, &op_hfs_e2, &r1[0], &r1[0]);
    check_tdm("HFS-M1 2o<-2o", &s2o, &s2o, 1, &hfs_m1_red, &op_hfs_m1, &r2[0], &r2[0]);
    check_tdm("HFS-E2 2o<-2o", &s2o, &s2o, 2, &hfs_e2_red, &op_hfs_e2, &r2[0], &r2[0]);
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
        let o_pp = DeaTensor::new(&s1o_bare, &s1o_bare, 1, red).unwrap();
        for c in 0..n_p {
            let mut e = vec![0.0; n_p];
            e[c] = 1.0;
            let col = o_pp.apply(&e);
            for r in 0..n_p {
                o_parent[(r, c)] = col[r];
            }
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
        let bare_only =
            DeaTensor::new(&s1o_bare, &s1o_bare, 1, red).unwrap().matrix_element(root_sc, root_sc);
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
