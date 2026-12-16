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
