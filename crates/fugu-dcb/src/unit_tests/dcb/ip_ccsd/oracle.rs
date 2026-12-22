//! Independent determinant projection of exp(-T) H_N exp(T) in the N-1 sector.
//! All operator strings below act on electron occupations, including those in the core.

use super::*;
use crate::angular::{clebsch_gordan, wigner3j};
use crate::dcb::all_order::{solve_ccsd_core, CcsdCore, CoulombSpace, LccsdConfig};
use crate::dcb::cc::dea::{DeaHamiltonian, DressedDeaOperator};
use crate::dcb::dirac_fock::{DcbConfig, DiracFockAtom};
use crate::dcb::hyperfine::{reduced_e2_hfs_matrix, reduced_m1_matrix, UniformBall};
use crate::dcb::multipole::{reduced_e2_matrix, reduced_magnetic_dipole_matrix};
use crate::dcb::slater_oracle::{act, apply, dot, exponential, Oracle, State, Term};
use colmat::{Mat, Par};

impl Oracle {
    fn projected(&self, basis: &[u32], e_corr: f64) -> Mat<f64> {
        let rows: Vec<_> = basis.iter().map(|&det| self.dressed_bra(det)).collect();
        let cols: Vec<_> = basis.iter().map(|&det| self.dressed_ket(det)).collect();
        Mat::from_fn(basis.len(), basis.len(), |i, j| {
            dot(&rows[i], &cols[j]) - if i == j { e_corr } else { 0.0 }
        })
    }

    fn basis(&self, cs: &CoulombSpace, m2: i32, parity: usize) -> Vec<u32> {
        let mut basis = Vec::new();
        let l = |p: usize| cs.orbs[self.orbitals[p].radial].l;
        for (pos, &i) in self.core.iter().enumerate() {
            if -self.orbitals[i].m2 == m2 && l(i) % 2 == parity {
                basis.push(self.reference ^ (1 << i));
            }
            for &j in &self.core[pos + 1..] {
                for &a in &self.virtuals {
                    if self.orbitals[a].m2 - self.orbitals[i].m2 - self.orbitals[j].m2 == m2
                        && (l(i) + l(j) + l(a)) % 2 == parity
                    {
                        basis.push(self.reference ^ (1 << i) ^ (1 << j) ^ (1 << a));
                    }
                }
            }
        }
        basis
    }
}

fn determinant_vector(
    oracle: &Oracle,
    basis: &[u32],
    coefficients: &[super::SpinAmplitude],
) -> Vec<f64> {
    let mut vector = vec![0.0; basis.len()];
    for &(i, mi, pair, x) in coefficients {
        let i = oracle.spin(i, mi);
        let (det, sign) = match pair {
            None => act(oracle.reference, [(i, false)]),
            Some((j, mj, a, ma)) => {
                let j = oracle.spin(j, mj);
                let a = oracle.spin(a, ma);
                assert!(i < j);
                act(oracle.reference, [(i, false), (j, false), (a, true)])
            }
        }
        .unwrap();
        let row = basis.iter().position(|&d| d == det).expect("wrong M, parity or excitation rank");
        vector[row] += x * sign;
    }
    vector
}

fn check_sector(cs: &CoulombSpace, cc: &CcsdCore, oracle: &Oracle, c: usize, e_corr: f64) {
    let tol = if cs.recoil_mode() == crate::dcb::RecoilMode::None { 1e-11 } else { 1e-13 };
    let j2 = (cs.orbs[c].j * 2.0).round() as i32;
    let parity = cs.orbs[c].l % 2;
    let basis = oracle.basis(cs, j2, parity);
    let h = oracle.projected(&basis, e_corr);
    let coupled = super::IpMatrix::build(cs, cc, c).unwrap();
    let n = coupled.h.nrows();
    // Every multiplet with J' >= M contributes one determinant combination at M.
    let multiplicity = basis.len() - oracle.basis(cs, j2 + 2, parity).len();
    assert_eq!(n, multiplicity, "incomplete J/parity block for kappa={}", cs.orbs[c].kappa);
    let mut angular = Mat::zeros(basis.len(), n);
    for col in 0..n {
        let mut unit = vec![0.0; n];
        unit[col] = 1.0;
        let expanded = determinant_vector(oracle, &basis, &coupled.spin_amplitudes(&unit));
        for (row, value) in expanded.into_iter().enumerate() {
            angular[(row, col)] = value;
        }
    }
    // Test every coupled matrix column against every determinant bra, including components
    // outside the fixed-J subspace. These columns exercise 2h1p-to-2h1p mixing independently
    // of the amplitudes populated by the target root.
    let mut max_action_err = 0.0_f64;
    for col in 0..n {
        for row in 0..basis.len() {
            let exact: f64 = (0..basis.len()).map(|k| h[(row, k)] * angular[(k, col)]).sum();
            let production: f64 = (0..n).map(|k| angular[(row, k)] * coupled.h[(k, col)]).sum();
            max_action_err = max_action_err.max((exact - production).abs());
            assert!((exact - production).abs() < tol,
                "kappa={} column {col} determinant {:#x}: oracle {exact:.15e}, production {production:.15e}",
                cs.orbs[c].kappa, basis[row]);
        }
        for other in 0..=col {
            let overlap: f64 =
                (0..basis.len()).map(|k| angular[(k, col)] * angular[(k, other)]).sum();
            let delta = if col == other { 1.0 } else { 0.0 };
            assert!(
                (overlap - delta).abs() < 1e-12,
                "coupled basis overlap [{col}, {other}] = {overlap}"
            );
        }
    }

    let solved = solve_ip_eom_ccsd(cs, cc, c).unwrap();
    let vector = determinant_vector(oracle, &basis, &solved.spin_amplitudes);
    let hole = oracle.spin(c, -(cs.orbs[c].j * 2.0).round() as i32);
    let (target_det, target_sign) = act(oracle.reference, [(hole, false)]).unwrap();
    let target = basis.iter().position(|&d| d == target_det).unwrap();
    assert!((vector[target] - target_sign).abs() < 1e-12, "intermediate normalization");
    let mut max_residual = 0.0_f64;
    for row in 0..basis.len() {
        let action: f64 = (0..basis.len()).map(|k| h[(row, k)] * vector[k]).sum();
        let residual = action - solved.omega_au * vector[row];
        max_residual = max_residual.max(residual.abs());
        assert!(
            residual.abs() < 1e-11,
            "kappa={} determinant {:#x}: residual {residual:.4e}",
            cs.orbs[c].kappa,
            basis[row]
        );
    }

    // Select the independent right eigenvector with the largest normalized target-hole weight.
    let eig = h.eigen(Par::Seq).unwrap();
    let weights: Vec<_> = (0..basis.len())
        .map(|k| {
            let norm: f64 = (0..basis.len()).map(|row| eig.U()[(row, k)].norm_sqr()).sum();
            eig.U()[(target, k)].norm_sqr() / norm
        })
        .collect();
    let root = (0..basis.len()).max_by(|&i, &j| weights[i].total_cmp(&weights[j])).unwrap();
    let omega = eig.S()[root];
    let energy_err = (omega.re - solved.omega_au).abs();
    eprintln!(
        "IP oracle n={} kappa={} dimension={} determinants={} target_weight={:.9} omega={:.15} Ha, max_action_err={max_action_err:.3e} max_residual={max_residual:.3e} energy_err={energy_err:.3e} Ha",
        cs.orbs[c].n, cs.orbs[c].kappa, n, basis.len(), weights[root], omega.re,
    );
    assert!(omega.im.abs() < 1e-12 && weights[root] > 0.5);
    assert!(
        energy_err < tol,
        "kappa={} oracle {:.15e} production {:.15e}",
        cs.orbs[c].kappa,
        omega.re,
        solved.omega_au
    );

    // Also verify `IpHoleSelfEnergy` matches the direct exact resolvent
    // `H_{1h,2h1p} (eps I - H_{2h1p,2h1p})^{-1} H_{2h1p,1h}` across energies below `eps_max`.
    let sig_tbl = super::IpHoleSelfEnergy::build(cs, cc, c).unwrap();
    let n1 = coupled.singles.len();
    let n2 = n - n1;
    if n2 > 0 {
        let b = coupled.h.submatrix(0, n1, n1, n2).to_owned();
        let c_mat = coupled.h.submatrix(n1, 0, n2, n1).to_owned();
        let d = coupled.h.submatrix(n1, n1, n2, n2).to_owned();
        for &offset in &[0.05, 0.35, 1.5, 8.0] {
            let eps = sig_tbl.eps_max - offset;
            let got = sig_tbl.eval(eps).unwrap();
            let shifted = colmat::Mat::from_fn(n2, n2, |r, col| {
                if r == col {
                    eps - d[(r, col)]
                } else {
                    -d[(r, col)]
                }
            });
            let x = crate::linalg::LuFactor::new(&shifted).solve_mat(&c_mat).unwrap();
            let want = crate::linalg::matmul(&b, &x);
            let mut max_sig_err = 0.0_f64;
            for col in 0..n1 {
                for row in 0..n1 {
                    max_sig_err = max_sig_err.max((got[(row, col)] - want[(row, col)]).abs());
                }
            }
            assert!(
                max_sig_err < 1e-12,
                "IpHoleSelfEnergy resolvent error {max_sig_err:.3e} at eps={eps:.4} (kappa={})",
                cs.orbs[c].kappa
            );
        }
        // Also verify the adaptive two-sided Block-Arnoldi projection and direct fallback share the
        // exact same backend-independent `eps_max` and agree across `eps <= eps_max` and `> eps_max`.
        let max_1h_diag = (0..n1).map(|i| coupled.h[(i, i)]).fold(f64::NEG_INFINITY, f64::max);
        let common_eps_max = super::ip_resolvent_eps_max(max_1h_diag, &d).unwrap();
        let (arn_eps_max, _v_mat, spec) =
            super::build_arnoldi_self_energy(&b, &c_mat, &d, common_eps_max)
                .expect("Block-Arnoldi self-energy failed to converge");
        assert_eq!(
            arn_eps_max.to_bits(),
            sig_tbl.eps_max.to_bits(),
            "Arnoldi eps_max {arn_eps_max} must match exact backend-independent {}",
            sig_tbl.eps_max
        );
        let direct_tbl = super::IpHoleSelfEnergy {
            singles: coupled.singles.clone(),
            pairs: coupled.pairs.clone(),
            eps_max: common_eps_max,
            kernel: super::IpHoleKernel::Direct {
                b: std::sync::Arc::new(b.clone()),
                c_mat: std::sync::Arc::new(c_mat.clone()),
                d: std::sync::Arc::new(d.clone()),
            },
            sigma_static: None,
            triples_3h2p: None,
        };
        for &offset in &[-0.25, 0.0, 0.05, 0.35, 1.5, 8.0] {
            let eps = common_eps_max - offset;
            let (s_spec, w_spec) = sig_tbl.eval_sigma_and_overlap_diag(eps).unwrap();
            let (s_dir, w_dir) = direct_tbl.eval_sigma_and_overlap_diag(eps).unwrap();
            let max_sd_err = s_spec
                .iter()
                .zip(&s_dir)
                .chain(w_spec.iter().zip(&w_dir))
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_sd_err < 1e-11,
                "Direct vs Spectral eval_sigma_and_overlap_diag mismatch {max_sd_err:.3e} at eps={eps:.4} (eps_max={common_eps_max:.4})"
            );
        }
        for &offset in &[0.05, 0.35, 1.5, 8.0] {
            let eps = arn_eps_max.min(sig_tbl.eps_max) - offset;
            let got = super::spectral_ip_self_energy(n1, &spec.poles, &spec.residues, eps);
            let want = super::direct_ip_self_energy(&b, &c_mat, &d, eps).unwrap();
            let got_w = super::spectral_ip_overlap(n1, &spec.poles, &spec.residues, eps, eps - 0.4);
            let want_w = super::direct_ip_overlap(&b, &c_mat, &d, eps, eps - 0.4).unwrap();
            let mut max_err = 0.0_f64;
            let mut max_w_err = 0.0_f64;
            for col in 0..n1 {
                for row in 0..n1 {
                    max_err = max_err.max((got[(row, col)] - want[(row, col)]).abs());
                    max_w_err = max_w_err.max((got_w[(row, col)] - want_w[(row, col)]).abs());
                }
            }
            assert!(
                max_err < 1e-11 && max_w_err < 1e-11,
                "Block-Arnoldi self-energy/overlap error ({max_err:.3e}, {max_w_err:.3e}) at eps={eps:.4} (kappa={})",
                cs.orbs[c].kappa
            );
        }
        // Verify direct fallback propagates singular resolvent failures instead of returning zero.
        let singular = super::IpHoleSelfEnergy {
            singles: vec![c],
            pairs: Vec::new(),
            eps_max: 0.0,
            kernel: super::IpHoleKernel::Direct {
                b: std::sync::Arc::new(colmat::Mat::from_fn(1, 1, |_, _| 1.0)),
                c_mat: std::sync::Arc::new(colmat::Mat::from_fn(1, 1, |_, _| 1.0)),
                d: std::sync::Arc::new(colmat::Mat::from_fn(1, 1, |_, _| -1.0)),
            },
            sigma_static: None,
            triples_3h2p: None,
        };
        assert!(
            singular.eval(-1.0).is_err(),
            "singular direct IP resolvent must return Err rather than zero"
        );
    }
}

/// Expand every coupled `1h + 2h1p` basis state of `IpMatrix` at general projection `M = m2 / 2`
/// into `N-1`-electron determinants (exact time-reversed hole convention `(-1)^{J-M} a_{-M}|0>`).
fn ip_columns_at(
    cs: &CoulombSpace,
    oracle: &Oracle,
    basis: &[u32],
    coupled: &super::IpMatrix,
    m2: i32,
) -> Mat<f64> {
    let j_tot = cs.orbs[coupled.singles[0]].j;
    let j2_tot = (2.0 * j_tot).round() as i32;
    let mx = -m2;
    let m_phase = if ((j2_tot - m2) / 2) & 1 == 0 { 1.0 } else { -1.0 };
    let n1 = coupled.singles.len();
    let mut u = Mat::zeros(basis.len(), n1 + coupled.pairs.len());
    for (col, &i) in coupled.singles.iter().enumerate() {
        let spin_i = oracle.spin(i, mx);
        let (det, sgn) = act(oracle.reference, [(spin_i, false)]).unwrap();
        let row = basis.iter().position(|&d| d == det).unwrap();
        u[(row, col)] = m_phase * sgn;
    }
    for (col_p, &s) in coupled.pairs.iter().enumerate() {
        let (i, j, p) = (s.i, s.j, s.p);
        let ji = cs.orbs[i].j;
        let jj = cs.orbs[j].j;
        let jp = cs.orbs[p].j;
        let jf = s.pair as f64;
        let j2i = (2.0 * ji).round() as i32;
        let j2j = (2.0 * jj).round() as i32;
        let j2p = (2.0 * jp).round() as i32;
        for mi in (-j2i..=j2i).step_by(2) {
            for mj in (-j2j..=j2j).step_by(2) {
                if i == j && mi >= mj {
                    continue;
                }
                let mp = mi + mj - mx;
                if mp.abs() > j2p {
                    continue;
                }
                let m = 0.5 * f64::from(mi + mj);
                let w = m_phase / s.norm
                    * clebsch_gordan(ji, 0.5 * f64::from(mi), jj, 0.5 * f64::from(mj), jf, m)
                    * clebsch_gordan(jp, 0.5 * f64::from(mp), j_tot, 0.5 * f64::from(mx), jf, m);
                if w == 0.0 {
                    continue;
                }
                let si = oracle.spin(i, mi);
                let sj = oracle.spin(j, mj);
                let sp = oracle.spin(p, mp);
                let (det, sgn) =
                    act(oracle.reference, [(si, false), (sj, false), (sp, true)]).unwrap();
                let row = basis.iter().position(|&d| d == det).unwrap();
                u[(row, n1 + col_p)] += w * sgn;
            }
        }
    }
    u
}

fn ip_dbar(oracle: &Oracle, bra: &[u32], ket: &[u32], terms: &[(Term, f64)]) -> Mat<f64> {
    let transposed: Vec<_> = terms
        .iter()
        .map(|&(term, v)| {
            let adj = match term {
                Term::One(p, q) => Term::One(q, p),
                Term::Two(p, q, r, s) => Term::Two(r, s, p, q),
            };
            (adj, v)
        })
        .collect();
    let kets: Vec<State> = ket.iter().map(|&d| oracle.dressed_ket(d)).collect();
    let d_bras: Vec<State> = bra
        .iter()
        .map(|&d| {
            let b =
                exponential(&oracle.minus_adjoint, &State::from([(d, 1.0)]), oracle.reference, 2);
            apply(&transposed, &b)
        })
        .collect();
    Mat::from_fn(bra.len(), ket.len(), |r, c| dot(&d_bras[r], &kets[c]))
}

fn rank_tensor_terms(
    cs: &CoulombSpace,
    o: &Oracle,
    rank: usize,
    reduced: &[f64],
) -> Vec<(Term, f64)> {
    let mut terms = Vec::new();
    for (p, a) in o.orbitals.iter().enumerate() {
        let m = 0.5 * f64::from(a.m2);
        let sign = (-1.0_f64).powi((a.j - m).round() as i32);
        for (q, b) in o.orbitals.iter().enumerate().filter(|(_, b)| b.m2 == a.m2) {
            let d = sign
                * wigner3j(a.j, rank as f64, b.j, -m, 0.0, m)
                * reduced[a.radial * cs.orbs.len() + b.radial];
            if d != 0.0 {
                terms.push((Term::One(p, q), d));
            }
        }
    }
    terms
}

fn check_ip_operators(
    df: &DiracFockAtom,
    cs: &CoulombSpace,
    cc: &CcsdCore,
    oracle: &Oracle,
    targets: &[(usize, i32)],
) {
    let s0 = DeaHamiltonian::new(cs, cc, 0, 0).unwrap();
    let m1_red = reduced_magnetic_dipole_matrix(df, cs);
    let e2_red = reduced_e2_matrix(df, cs);
    let hfs_m1_red = reduced_m1_matrix(df, cs, UniformBall::from_nuclear_model(&df.cfg.nuclear));
    let hfs_e2_red =
        reduced_e2_hfs_matrix(df, cs, UniformBall::quadrupole_from_nuclear_model(&df.cfg.nuclear));

    let channels: Vec<(i32, super::IpMatrix)> = targets
        .iter()
        .map(|&(n, kap)| {
            let c = *cs
                .core_indices
                .iter()
                .find(|&&i| cs.orbs[i].n == n && cs.orbs[i].kappa == kap)
                .unwrap();
            (kap, super::IpMatrix::build(cs, cc, c).unwrap())
        })
        .collect();

    for (label, rank, parity, red) in [
        ("E1", 1usize, 1u8, cs.z_e1.as_slice()),
        ("M1", 1usize, 0u8, m1_red.as_slice()),
        ("E2", 2usize, 0u8, e2_red.as_slice()),
        ("HFS-M1", 1usize, 0u8, hfs_m1_red.as_slice()),
        ("HFS-E2", 2usize, 0u8, hfs_e2_red.as_slice()),
    ] {
        let dressed = DressedDeaOperator::for_sector(&s0, rank, parity, red).unwrap();
        let terms = rank_tensor_terms(cs, oracle, rank, red);
        for (kap_b, mb) in &channels {
            let jb = crate::dcb::bspline::j_from_kappa(*kap_b);
            let lb = crate::dcb::bspline::l_from_kappa(*kap_b);
            for (kap_k, mk) in &channels {
                let jk = crate::dcb::bspline::j_from_kappa(*kap_k);
                let lk = crate::dcb::bspline::l_from_kappa(*kap_k);
                if (lb + lk) % 2 != usize::from(parity)
                    || (jb - jk).abs() > rank as f64
                    || rank as f64 > jb + jk
                {
                    continue;
                }
                // Choose M = 1/2 (or 3/2 if 3j(jb, rank, jk; -1/2, 0, 1/2) == 0).
                let j2_min = (2.0 * jb.min(jk)).round() as i32;
                let Some((m2, we)) = (1..=j2_min).step_by(2).find_map(|m2| {
                    let m = 0.5 * f64::from(m2);
                    let w = (-1.0_f64).powi((jb - m).round() as i32)
                        * wigner3j(jb, rank as f64, jk, -m, 0.0, m);
                    (w.abs() > 1e-6).then_some((m2, w))
                }) else {
                    continue;
                };
                let basis_b = oracle.basis(cs, m2, lb % 2);
                let basis_k = oracle.basis(cs, m2, lk % 2);
                let u_b = ip_columns_at(cs, oracle, &basis_b, mb, m2);
                let u_k = ip_columns_at(cs, oracle, &basis_k, mk, m2);
                let d_det = ip_dbar(oracle, &basis_b, &basis_k, &terms);
                let d_oracle =
                    crate::linalg::matmul_tr_a(&u_b, &crate::linalg::matmul(&d_det, &u_k));
                let ip_op = super::operator::IpTensor::new(
                    cs,
                    cc,
                    *kap_b,
                    &mb.singles,
                    &mb.pairs,
                    *kap_k,
                    &mk.singles,
                    &mk.pairs,
                    rank,
                    dressed.z_ref(),
                    dressed.drive_ref(),
                );
                let got = ip_op.to_dense();
                let mut blk_err = [[0.0_f64; 2]; 2];
                let (nb1, nk1) = (mb.singles.len(), mk.singles.len());
                for c in 0..got.ncols() {
                    for r in 0..got.nrows() {
                        let err = (we * got[(r, c)] - d_oracle[(r, c)]).abs();
                        blk_err[usize::from(r >= nb1)][usize::from(c >= nk1)] =
                            blk_err[usize::from(r >= nb1)][usize::from(c >= nk1)].max(err);
                    }
                }
                eprintln!(
                    "IP Op {label} ({kap_b}<-{kap_k}) blocks: 1h-1h={:.3e} 1h-2h1p={:.3e} 2h1p-1h={:.3e} 2h1p-2h1p={:.3e}",
                    blk_err[0][0], blk_err[0][1], blk_err[1][0], blk_err[1][1]
                );
                assert!(
                    blk_err.iter().flatten().all(|&e| e < 1e-11),
                    "IP Op {label} ({kap_b}<-{kap_k}) mismatch: {blk_err:?}"
                );
            }
        }

        // Verify mixed Arnoldi-compressed Spectral + Direct channels stay nonsingular and exact
        // even at `eps = 0.0` (where projecting `D = V H V^T` into the full space creates an
        // `n2 - m` nullspace).
        if label == "E1" {
            if let (Some((_, m_s)), Some((_, m_p))) =
                (channels.iter().find(|(k, _)| *k == -1), channels.iter().find(|(k, _)| *k == 1))
            {
                let to_direct = |m: &super::IpMatrix| -> super::IpHoleSelfEnergy {
                    let n1 = m.singles.len();
                    let n2 = m.h.nrows() - n1;
                    let b = m.h.submatrix(0, n1, n1, n2).to_owned();
                    let c_mat = m.h.submatrix(n1, 0, n2, n1).to_owned();
                    let d = m.h.submatrix(n1, n1, n2, n2).to_owned();
                    let max_1h = (0..n1).map(|i| m.h[(i, i)]).fold(f64::NEG_INFINITY, f64::max);
                    super::IpHoleSelfEnergy {
                        singles: m.singles.clone(),
                        pairs: m.pairs.clone(),
                        eps_max: super::ip_resolvent_eps_max(max_1h, &d).unwrap(),
                        kernel: super::IpHoleKernel::Direct {
                            b: std::sync::Arc::new(b),
                            c_mat: std::sync::Arc::new(c_mat),
                            d: std::sync::Arc::new(d),
                        },
                        sigma_static: None,
                        triples_3h2p: None,
                    }
                };
                let n1_s = m_s.singles.len();
                let n2_s = m_s.h.nrows() - n1_s;
                let b_s = m_s.h.submatrix(0, n1_s, n1_s, n2_s).to_owned();
                let c_s = m_s.h.submatrix(n1_s, 0, n2_s, n1_s).to_owned();
                let d_s = m_s.h.submatrix(n1_s, n1_s, n2_s, n2_s).to_owned();
                let max_1h_s = (0..n1_s).map(|i| m_s.h[(i, i)]).fold(f64::NEG_INFINITY, f64::max);
                let eps_max_common_s = super::ip_resolvent_eps_max(max_1h_s, &d_s).unwrap();
                let (eps_max_s, v_mat, spec) =
                    super::build_arnoldi_self_energy(&b_s, &c_s, &d_s, eps_max_common_s).unwrap();
                let arnoldi_s = super::IpHoleSelfEnergy {
                    singles: m_s.singles.clone(),
                    pairs: m_s.pairs.clone(),
                    eps_max: eps_max_s,
                    kernel: super::IpHoleKernel::Spectral {
                        poles: spec.poles,
                        residues: spec.residues,
                        b_tilde: spec.b_tilde,
                        c_tilde: spec.c_tilde,
                        v_basis: Some(v_mat.clone()),
                        u_mat: spec.u_mat,
                        u_inv: spec.u_inv,
                    },
                    sigma_static: None,
                    triples_3h2p: None,
                };
                // Also construct a strictly compressed `m < n2_s` Krylov subspace so `V H_m V^T`
                // would have a nontrivial `n2_s - m` nullspace (singular at `eps = 0.0`), and
                // verify `DirectIpSide::Spectral` evaluates it nonsingularly and exactly at `eps = 0`.
                let m_sub = (n2_s - 3).max(1);
                let v_sub = v_mat.submatrix(0, 0, n2_s, m_sub).to_owned();
                let v_sub_t = v_sub.transpose().to_owned();
                let b_sub = crate::linalg::matmul(&b_s, &v_sub);
                let c_sub = crate::linalg::matmul(&v_sub_t, &c_s);
                let h_sub = crate::linalg::matmul(&v_sub_t, &crate::linalg::matmul(&d_s, &v_sub));
                let spec_sub = super::build_spectral_kernel(&b_sub, &c_sub, &h_sub, -0.5).unwrap();
                let compressed_s = super::IpHoleSelfEnergy {
                    singles: m_s.singles.clone(),
                    pairs: m_s.pairs.clone(),
                    eps_max: eps_max_s.min(spec_sub.min_pole - 0.25),
                    kernel: super::IpHoleKernel::Spectral {
                        poles: spec_sub.poles,
                        residues: spec_sub.residues,
                        b_tilde: spec_sub.b_tilde,
                        c_tilde: spec_sub.c_tilde,
                        v_basis: Some(v_sub.clone()),
                        u_mat: spec_sub.u_mat,
                        u_inv: spec_sub.u_inv,
                    },
                    sigma_static: None,
                    triples_3h2p: None,
                };
                let mixed_tbl =
                    std::collections::BTreeMap::from([(-1, arnoldi_s), (1, to_direct(m_p))]);
                let exact_tbl =
                    std::collections::BTreeMap::from([(-1, to_direct(m_s)), (1, to_direct(m_p))]);
                let sub_tbl =
                    std::collections::BTreeMap::from([(-1, compressed_s), (1, to_direct(m_p))]);
                let mixed_op = super::operator::DressedIpOperator::build(
                    cs,
                    cc,
                    &mixed_tbl,
                    None,
                    rank,
                    parity,
                    &cs.z_e1,
                    dressed.z_ref(),
                    dressed.drive_ref(),
                )
                .unwrap();
                let exact_op = super::operator::DressedIpOperator::build(
                    cs,
                    cc,
                    &exact_tbl,
                    None,
                    rank,
                    parity,
                    &cs.z_e1,
                    dressed.z_ref(),
                    dressed.drive_ref(),
                )
                .unwrap();
                let exact_op2 = super::operator::DressedIpOperator::build(
                    cs,
                    cc,
                    &exact_tbl,
                    None,
                    rank,
                    parity,
                    &cs.z_e1,
                    dressed.z_ref(),
                    dressed.drive_ref(),
                )
                .unwrap();
                // Direct fallback matrices must be shared via Arc across all bra/ket blocks and
                // multiple dressed operators rather than cloned per channel pair.
                if let super::IpHoleKernel::Direct { d, .. } = &exact_tbl[&-1].kernel {
                    assert!(
                        std::sync::Arc::strong_count(d) >= 5,
                        "expected shared Arc<Mat> across two DressedIpOperators, strong_count={}",
                        std::sync::Arc::strong_count(d)
                    );
                } else {
                    panic!("expected Direct kernel in exact_tbl");
                }
                drop(exact_op2);
                let sub_op = super::operator::DressedIpOperator::build(
                    cs,
                    cc,
                    &sub_tbl,
                    None,
                    rank,
                    parity,
                    &cs.z_e1,
                    dressed.z_ref(),
                    dressed.drive_ref(),
                )
                .unwrap();
                for (kb, kk, nb1, nk1) in
                    [(-1, 1, n1_s, m_p.singles.len()), (1, -1, m_p.singles.len(), n1_s)]
                {
                    let got = mixed_op.eval_delta(kb, kk, nb1, nk1, 0.0, 0.0).unwrap();
                    let want = exact_op.eval_delta(kb, kk, nb1, nk1, 0.0, 0.0).unwrap();
                    for c in 0..nk1 {
                        for r in 0..nb1 {
                            let err = (got[(r, c)] - want[(r, c)]).abs();
                            assert!(
                                err < 1e-11,
                                "mixed Arnoldi/Direct IP op ({kb}<-{kk}) at eps=0 err={err:.3e}"
                            );
                        }
                    }
                    let got_sub = sub_op.eval_delta(kb, kk, nb1, nk1, 0.0, 0.0).unwrap();
                    let (mb_ref, mk_ref) = if kb == -1 { (m_s, m_p) } else { (m_p, m_s) };
                    let ten = super::operator::IpTensor::new(
                        cs,
                        cc,
                        kb,
                        &mb_ref.singles,
                        &mb_ref.pairs,
                        kk,
                        &mk_ref.singles,
                        &mk_ref.pairs,
                        rank,
                        dressed.z_ref(),
                        dressed.drive_ref(),
                    );
                    let n1_p = m_p.singles.len();
                    let n2_p = m_p.h.nrows() - n1_p;
                    let b_p = m_p.h.submatrix(0, n1_p, n1_p, n2_p).to_owned();
                    let c_p = m_p.h.submatrix(n1_p, 0, n2_p, n1_p).to_owned();
                    let d_p = m_p.h.submatrix(n1_p, n1_p, n2_p, n2_p).to_owned();
                    let l_ref = if kb == -1 {
                        crate::linalg::matmul(
                            &super::direct_ip_resolvent_left(&b_sub, &h_sub, 0.0).unwrap(),
                            &v_sub_t,
                        )
                    } else {
                        super::direct_ip_resolvent_left(&b_p, &d_p, 0.0).unwrap()
                    };
                    let r_ref = if kk == -1 {
                        crate::linalg::matmul(
                            &v_sub,
                            &super::direct_ip_resolvent_right(&c_sub, &h_sub, 0.0).unwrap(),
                        )
                    } else {
                        super::direct_ip_resolvent_right(&c_p, &d_p, 0.0).unwrap()
                    };
                    let want_sub = crate::linalg::matmul(&ten.one_pair, &r_ref)
                        + crate::linalg::matmul(&l_ref, &ten.pair_one)
                        + crate::linalg::matmul(&l_ref, &ten.apply_pair_pair_mat(&r_ref));
                    for c in 0..nk1 {
                        for r in 0..nb1 {
                            let err = (got_sub[(r, c)] - want_sub[(r, c)]).abs();
                            assert!(
                                err < 1e-12,
                                "strictly compressed m<n2 mixed IP op ({kb}<-{kk}) at eps=0 err={err:.3e}"
                            );
                        }
                    }
                }
            }
        }
    }
}

fn check_atom(z: u32, mass: u32, charge: u32, virtual_shells: usize, targets: &[(usize, i32)]) {
    let mut cfg = DcbConfig::coulomb_only(z, Some(mass), charge);
    cfg.l_max = 1;
    cfg.n_spans = 20;
    cfg.r_max = 30.0;
    let df = DiracFockAtom::solve(cfg);
    assert!(df.scf_converged);
    let cfg = LccsdConfig {
        breit_mode: Default::default(),
        l_max: 1,
        n_virt_per_kappa: virtual_shells,
        k_max: 2,
        kernel_rank_tol: 1e-13,
        max_iters: 120,
        tol: 1e-13,
        mixing: 0.55,
        core_min_energy_au: None,
        ..Default::default()
    };
    let cs = CoulombSpace::build(&df, &cfg);
    let cc = solve_ccsd_core(&cs, &cfg);
    assert!(cc.core.final_residual <= cfg.tol, "core residual {}", cc.core.final_residual);
    let oracle = Oracle::new(&cs, &cc);
    assert_eq!(oracle.core.len() as u32, z - charge);
    let e_corr = dot(&oracle.dressed_bra(oracle.reference), &oracle.dressed_ket(oracle.reference));
    assert!(
        (e_corr - cc.e_corr_core_au).abs() < 1e-11,
        "core correlation energy oracle {e_corr:.15e}, CCSD {:.15e}",
        cc.e_corr_core_au
    );
    for &(n, kappa) in targets {
        let c = *cs
            .core_indices
            .iter()
            .find(|&&i| cs.orbs[i].n == n && cs.orbs[i].kappa == kappa)
            .unwrap();
        check_sector(&cs, &cc, &oracle, c, e_corr);
    }
    check_ip_operators(&df, &cs, &cc, &oracle, targets);
}

#[test]
fn test_helium_4_ip_matrix_and_root_match_n_minus_one_determinants() {
    check_atom(2, 4, 0, 2, &[(1, -1)]);
}

#[test]
fn test_sodium_ion_2s_and_both_2p_ip_matrices_and_roots_match_n_minus_one_determinants() {
    check_atom(11, 23, 1, 1, &[(2, -1), (2, 1), (2, -2)]);
}

#[test]
fn test_ip_resolvent_eps_max_certifies_hidden_low_pole_above_256() {
    // 300x300 matrix (`> 256` branch) whose diagonals are >= 2.0 everywhere, with a disconnected
    // 2x2 block `[[2, 1], [1, 2]]` (lowest pole = 1.0) buried at the very end. Certified Cholesky
    // bisection must still bound `eps_max <= 1.0 - 0.25 = 0.75` and never treat the diagonal
    // minimum (2.0) or an uncertified seed as safe.
    let n = 300usize;
    let mut d = Mat::from_fn(n, n, |r, c| if r == c { 10.0 } else { 0.0 });
    d[(298, 298)] = 2.0;
    d[(299, 299)] = 2.0;
    d[(298, 299)] = 1.0;
    d[(299, 298)] = 1.0;
    let eps_max = super::ip_resolvent_eps_max(5.0, &d).unwrap();
    assert!(
        (0.74..=0.75 + 1e-12).contains(&eps_max),
        "expected certified eps_max near 0.75 for hidden pole at 1.0, got {eps_max:.8}"
    );
}

#[test]
fn test_bare_mp2_op_block_chunked_and_direct_fallback_match_projected() {
    // Verify that chunked projection (`col_chunk = 3`, exercising multiple column batches and
    // zero `nk2 x nk2` identity allocation) and matrix-free `BareMp2OpBlock::Direct` agree to
    // machine precision across all four `(v_proj_b, v_proj_k)` compressed/uncompressed pairings.
    let mut cfg = DcbConfig::coulomb_only(12, Some(24), 2);
    cfg.n_spans = 16;
    cfg.l_max = 1;
    let df = DiracFockAtom::solve(cfg);
    assert!(df.scf_converged);
    let cs = CoulombSpace::build(
        &df,
        &LccsdConfig {
            l_max: 1,
            k_max: 2,
            n_virt_per_kappa: 2,
            core_min_energy_au: Some(-6.0),
            ..Default::default()
        },
    );
    let space = super::BareMp2IpSpace::build(&cs);
    let n = space.orbs.len();
    let e1_mat = Mat::from_fn(n, n, |r, c| space.z_e1[r * n + c]);
    let ch_s_raw = &space.channels[&-1];
    let ch_p_raw = &space.channels[&1];
    assert!(!ch_s_raw.pairs.is_empty() && !ch_p_raw.pairs.is_empty());

    // Build synthetic orthonormal basis projections (`v_proj = Some`) AND uncompressed
    // (`v_proj = None`) channels sharing the exact same `pairs`, `poles`, `b_tilde` when
    // uncompressed, or a small orthogonal subset when compressed.
    let make_compressed =
        |ch: &super::BareMp2IpChannel, k_keep: usize| -> super::BareMp2IpChannel {
            let n2 = ch.pairs.len();
            let m = k_keep.min(n2);
            assert!(m >= 2);
            // Simple Householder-like orthonormal columns spanning the first `m` basis directions
            // with nontrivial mixing.
            let mut q = Mat::zeros(n2, m);
            for c in 0..m {
                q[(c, c)] = 1.0;
            }
            // Apply a 2x2 Givens rotation on rows (0, 1) so v_proj is non-diagonal.
            let (co, si) = (0.6_f64, 0.8_f64);
            for c in 0..m {
                let a = q[(0, c)];
                let b = q[(1, c)];
                q[(0, c)] = co * a - si * b;
                q[(1, c)] = si * a + co * b;
            }
            let b_tilde = crate::linalg::matmul(&ch.v_pq, &q);
            let poles: Vec<f64> = (0..m).map(|k| 1.5 + 0.37 * (k as f64)).collect();
            super::BareMp2IpChannel {
                singles: ch.singles.clone(),
                pairs: ch.pairs.clone(),
                e_q: ch.e_q.clone(),
                v_pq: ch.v_pq.clone(),
                poles,
                b_tilde,
                v_proj: Some(q),
            }
        };
    let make_uncompressed = |ch: &super::BareMp2IpChannel| -> super::BareMp2IpChannel {
        let n2 = ch.pairs.len();
        let poles: Vec<f64> = (0..n2).map(|k| 2.0 + 0.13 * (k as f64)).collect();
        super::BareMp2IpChannel {
            singles: ch.singles.clone(),
            pairs: ch.pairs.clone(),
            e_q: ch.e_q.clone(),
            v_pq: ch.v_pq.clone(),
            poles,
            b_tilde: ch.v_pq.clone(),
            v_proj: None,
        }
    };

    let bra_cases = [make_compressed(ch_s_raw, 5), make_uncompressed(ch_s_raw)];
    let ket_cases = [make_compressed(ch_p_raw, 7), make_uncompressed(ch_p_raw)];

    let n1_b = ch_s_raw.singles.len();
    let n1_k = ch_p_raw.singles.len();
    let rho_mat = Mat::from_fn(n1_b, n1_k, |r, c| 0.7 - 0.19 * (r as f64) + 0.31 * (c as f64));
    let rho_blk = super::operator::HoleRhoBlock::Dense(rho_mat);
    // Mix unclamped (`<= eps_max`) and clamped (`> eps_max`) evaluation energies.
    let eps_list = [-1.25_f64, -0.40_f64, 0.25_f64, 1.35_f64];
    let entries: Vec<(u64, &super::operator::HoleRhoBlock)> =
        eps_list.iter().map(|&e| (e.to_bits(), &rho_blk)).collect();

    for (bi, ch_b) in bra_cases.iter().enumerate() {
        for (ki, ch_k) in ket_cases.iter().enumerate() {
            let t1 = super::operator::IpTensor::bare(&space, -1, 1, 1, &e1_mat);
            let t2 = super::operator::IpTensor::bare(&space, -1, 1, 1, &e1_mat);
            let t3 = super::operator::IpTensor::bare(&space, -1, 1, 1, &e1_mat);
            let proj_full = super::operator::BareMp2OpBlock::build_with_limits(
                t1,
                ch_b,
                ch_k,
                0.5,
                0.5,
                -1.0,
                usize::MAX,
                usize::MAX,
                1024,
            );
            let proj_chunked = super::operator::BareMp2OpBlock::build_with_limits(
                t2,
                ch_b,
                ch_k,
                0.5,
                0.5,
                -1.0,
                usize::MAX,
                usize::MAX,
                3,
            );
            // Zero cap forces `BareMp2OpBlock::Direct` matrix-free fallback.
            let direct = super::operator::BareMp2OpBlock::build_with_limits(
                t3, ch_b, ch_k, 0.5, 0.5, -1.0, 0, 0, 3,
            );
            assert!(matches!(proj_full, super::operator::BareMp2OpBlock::Projected { .. }));
            assert!(matches!(proj_chunked, super::operator::BareMp2OpBlock::Projected { .. }));
            assert!(matches!(direct, super::operator::BareMp2OpBlock::Direct { .. }));

            for &(eb, ek) in &[(-0.8, -0.8), (-0.8, -0.55), (0.9, -0.5), (0.9, 1.1)] {
                let d_ref = proj_full.eval_delta(n1_b, n1_k, eb, ek);
                let d_chk = proj_chunked.eval_delta(n1_b, n1_k, eb, ek);
                let d_dir = direct.eval_delta(n1_b, n1_k, eb, ek);
                for c in 0..n1_k {
                    for r in 0..n1_b {
                        assert!(
                            (d_ref[(r, c)] - d_chk[(r, c)]).abs() < 1e-13,
                            "case ({bi},{ki}) chunked eval_delta mismatch at ({eb},{ek})"
                        );
                        assert!(
                            (d_ref[(r, c)] - d_dir[(r, c)]).abs() < 1e-13,
                            "case ({bi},{ki}) direct eval_delta mismatch at ({eb},{ek})"
                        );
                    }
                }
            }

            for &delta_omega in &[0.0_f64, 0.17_f64] {
                let c_ref = proj_full.contract_rho(&entries, n1_b, n1_k, delta_omega).unwrap();
                let c_chk = proj_chunked.contract_rho(&entries, n1_b, n1_k, delta_omega).unwrap();
                let c_dir = direct.contract_rho(&entries, n1_b, n1_k, delta_omega).unwrap();
                assert!(
                    (c_ref - c_chk).abs() < 1e-13 * (1.0 + c_ref.abs()),
                    "case ({bi},{ki}) dw={delta_omega} chunked contract_rho mismatch: {c_ref} vs {c_chk}"
                );
                assert!(
                    (c_ref - c_dir).abs() < 1e-13 * (1.0 + c_ref.abs()),
                    "case ({bi},{ki}) dw={delta_omega} direct contract_rho mismatch: {c_ref} vs {c_dir}"
                );
            }
        }
    }
}

#[test]
fn test_beryllium_breit_and_recoil_ionization_matches_determinants() {
    use crate::dcb::breit::BreitMode;
    use crate::dcb::slater_oracle::{breit_core, breit_fixture};
    let (df, cs, cfg) = breit_fixture(
        4,
        9,
        4,
        1,
        2,
        BreitMode::FullStaticBreit,
        crate::dcb::RecoilMode::RelativisticShabaev,
    );
    let cc = breit_core(&cs, &cfg);
    let o = Oracle::with_breit(&df, &cs, &cc);
    for &c in &cs.core_indices {
        check_sector(&cs, &cc, &o, c, cc.e_corr_core_au);
    }
}

#[test]
fn test_beryllium_recoil_ionization_matches_fci() {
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
    let c = cs.core_indices[0];
    // Ionizing the two-electron parent leaves one electron. The 1h and 2h1p IP
    // determinants span all remaining one-electron states in this symmetry.
    let basis = o.basis(&cs, 1, 0);
    let bare = Mat::from_fn(basis.len(), basis.len(), |i, j| {
        let constant = if i == j { o.constant } else { 0.0 };
        constant
            + o.hn
                .iter()
                .filter_map(|&(op, coefficient)| {
                    op.apply(basis[j])
                        .filter(|&(det, _)| det == basis[i])
                        .map(|(_, sign)| sign * coefficient)
                })
                .sum::<f64>()
    });
    let fci = crate::linalg::symmetric_eigenvalues(&bare);
    let solved = solve_ip_eom_ccsd(&cs, &cc, c).unwrap();
    let error = (solved.omega_au - (fci[0] - cc.e_corr_core_au)).abs();
    eprintln!("Be ion recoil IP vs FCI {error:.3e} Ha");
    assert!(error < 1e-13);
}

#[test]
fn test_ip_eom_ccsd_triples_and_ta_match_bitmask_determinant_oracle() {
    use crate::dcb::cc::triples::ip_spherical::{
        eval_ip_triples_star_mat, solve_ip_core_triples, IpTriples3h2pTable, IpTriplesVertices,
    };

    for (label, z, mass, charge) in [("Ne", 10u32, 20u32, 0u32), ("Mg2+", 12, 24, 2)] {
        let mut dcb_cfg = DcbConfig::coulomb_only(z, Some(mass), charge);
        dcb_cfg.l_max = 1;
        dcb_cfg.n_spans = 18;
        dcb_cfg.r_max = 6.0;
        let df = DiracFockAtom::solve(dcb_cfg);
        assert!(df.scf_converged);
        let cfg = LccsdConfig {
            l_max: 1,
            n_virt_per_kappa: 1,
            k_max: 2,
            kernel_rank_tol: 1e-13,
            max_iters: 120,
            tol: 1e-13,
            mixing: 0.55,
            core_min_energy_au: Some(-5.0),
            ..Default::default()
        };
        let cs = CoulombSpace::build(&df, &cfg);
        let cc = solve_ccsd_core(&cs, &cfg);
        assert!(cc.is_converged(), "{label} CCSD residual {}", cc.core.final_residual);
        let oracle = Oracle::new(&cs, &cc);
        assert!(oracle.orbitals.len() <= u32::BITS as usize);
        let e_corr =
            dot(&oracle.dressed_bra(oracle.reference), &oracle.dressed_ket(oracle.reference));

        // 1. Solve core triples relaxation + IP Routing 1 and dress CCSD core.
        let ct = solve_ip_core_triples(&cs, &cc)
            .unwrap()
            .expect("Ne/Mg2+ with 2s^2 2p^6 active has 8 core spin-orbitals >= 3");
        let cc_ta = cc.with_triples_dressing(&cs, &ct.scalar_basis, &ct.dt);
        let verts = IpTriplesVertices::new(&cs, &cc);

        // Build exact determinant T_3^(2) from `[H_N, T_2] |0> / (e_i+e_j+e_k-e_p-e_q-e_r)`.
        let t2_only: Vec<(Term, f64)> =
            oracle.cluster.iter().copied().filter(|(op, _)| matches!(op, Term::Two(..))).collect();
        let ref_state = State::from([(oracle.reference, 1.0)]);
        let hn_t2 = apply(&oracle.hn, &apply(&t2_only, &ref_state));
        let t2_hn = apply(&t2_only, &apply(&oracle.hn, &ref_state));
        let eps_so = |s: usize| cs.orbs[oracle.orbitals[s].radial].energy_au;
        let mut t3_list: Vec<([usize; 3], [usize; 3], f64)> = Vec::new();
        for (a_p, &a) in oracle.virtuals.iter().enumerate() {
            for (b_p, &b) in oracle.virtuals.iter().enumerate().skip(a_p + 1) {
                for &c_v in &oracle.virtuals[b_p + 1..] {
                    let e_p = eps_so(a) + eps_so(b) + eps_so(c_v);
                    for (i_p, &i) in oracle.core.iter().enumerate() {
                        for (j_p, &j) in oracle.core.iter().enumerate().skip(i_p + 1) {
                            for &k in &oracle.core[j_p + 1..] {
                                let e_h = eps_so(i) + eps_so(j) + eps_so(k);
                                if let Some((det, sgn)) = act(
                                    oracle.reference,
                                    [
                                        (k, false),
                                        (j, false),
                                        (i, false),
                                        (c_v, true),
                                        (b, true),
                                        (a, true),
                                    ],
                                ) {
                                    let num = sgn
                                        * (hn_t2.get(&det).copied().unwrap_or(0.0)
                                            - t2_hn.get(&det).copied().unwrap_or(0.0));
                                    if num.abs() > 1e-16 {
                                        t3_list.push(([a, b, c_v], [i, j, k], num / (e_h - e_p)));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(!t3_list.is_empty(), "{label}: expected nonzero T_3^(2) amplitudes");
        let apply_t3 = |st: &State| -> State {
            let mut out = State::new();
            for (&mask, &amp) in st {
                for &([a, b, c_v], [i, j, k], val) in &t3_list {
                    if let Some((d, sgn)) = act(
                        mask,
                        [(k, false), (j, false), (i, false), (c_v, true), (b, true), (a, true)],
                    ) {
                        *out.entry(d).or_default() += amp * val * sgn;
                    }
                }
            }
            out
        };

        // 2. Linearized CCSD(T)(a) check on `2s1/2, 2p1/2, 2p3/2`!
        let make_scaled_cc = |lam: f64| -> CcsdCore {
            let dt_s: Vec<f64> = ct.dt.iter().map(|&x| lam * x).collect();
            cc.with_triples_dressing(&cs, &ct.scalar_basis, &dt_s)
        };
        let lam_c = 2e-3_f64;
        let lam_f = 1e-3_f64;
        let cc_pc = make_scaled_cc(lam_c);
        let cc_mc = make_scaled_cc(-lam_c);
        let cc_pf = make_scaled_cc(lam_f);
        let cc_mf = make_scaled_cc(-lam_f);
        let o_pc = Oracle::new(&cs, &cc_pc);
        let o_mc = Oracle::new(&cs, &cc_mc);
        let o_pf = Oracle::new(&cs, &cc_pf);
        let o_mf = Oracle::new(&cs, &cc_mf);

        let richardson = |pc: &Mat<f64>, mc: &Mat<f64>, pf: &Mat<f64>, mf: &Mat<f64>| -> Mat<f64> {
            Mat::from_fn(pc.nrows(), pc.ncols(), |r, c| {
                let dc = (pc[(r, c)] - mc[(r, c)]) / (2.0 * lam_c);
                let df = (pf[(r, c)] - mf[(r, c)]) / (2.0 * lam_f);
                (4.0 * df - dc) / 3.0
            })
        };

        for &(n_tgt, kap) in &[(2usize, -1i32), (2, 1), (2, -2)] {
            let c_orb = *cs
                .core_indices
                .iter()
                .find(|&&i| cs.orbs[i].n == n_tgt && cs.orbs[i].kappa == kap)
                .unwrap();
            let j2 = (2.0 * cs.orbs[c_orb].j).round() as i32;
            let parity = cs.orbs[c_orb].l % 2;
            let basis_sd = oracle.basis(&cs, j2, parity);
            let coupled = super::IpMatrix::build(&cs, &cc, c_orb).unwrap();
            let n1 = coupled.singles.len();
            let n2 = coupled.pairs.len();
            let dim = n1 + n2;
            let u_sd = ip_columns_at(&cs, &oracle, &basis_sd, &coupled, j2);

            // (a) Linearized CCSD(T)(a) + Routing 1 vs exact determinant `dH/dlam + [H_N, T_3^(2)]`.
            let m_pc = super::IpMatrix::build(&cs, &cc_pc, c_orb).unwrap().h;
            let m_mc = super::IpMatrix::build(&cs, &cc_mc, c_orb).unwrap().h;
            let m_pf = super::IpMatrix::build(&cs, &cc_pf, c_orb).unwrap().h;
            let m_mf = super::IpMatrix::build(&cs, &cc_mf, c_orb).unwrap().h;
            let mut d_prod = richardson(&m_pc, &m_mc, &m_pf, &m_mf);
            ct.add_ip_direct_r1(&coupled.singles, &coupled.pairs, &mut d_prod);

            let proj_det = |oo: &Oracle| -> Mat<f64> {
                let ec = dot(&oo.dressed_bra(oo.reference), &oo.dressed_ket(oo.reference));
                let mat = oo.projected(&basis_sd, ec);
                crate::linalg::matmul_tr_a(&u_sd, &crate::linalg::matmul(&mat, &u_sd))
            };
            let d_det_t =
                richardson(&proj_det(&o_pc), &proj_det(&o_mc), &proj_det(&o_pf), &proj_det(&o_mf));
            // Compute `<SD | [H_N, T_3^(2)] | SD>` directly in determinants.
            let mut comm_det = Mat::<f64>::zeros(basis_sd.len(), basis_sd.len());
            for (col, &d_ket) in basis_sd.iter().enumerate() {
                let kst = State::from([(d_ket, 1.0)]);
                let h_t3 = apply(&oracle.hn, &apply_t3(&kst));
                let t3_h = apply_t3(&apply(&oracle.hn, &kst));
                for (row, &d_bra) in basis_sd.iter().enumerate() {
                    comm_det[(row, col)] = h_t3.get(&d_bra).copied().unwrap_or(0.0)
                        - t3_h.get(&d_bra).copied().unwrap_or(0.0);
                }
            }
            let comm_j =
                crate::linalg::matmul_tr_a(&u_sd, &crate::linalg::matmul(&comm_det, &u_sd));
            let max_comm_j = (0..dim)
                .flat_map(|r| (0..dim).map(move |c| (r, c)))
                .map(|(r, c)| comm_j[(r, c)].abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_comm_j > 1e-6,
                "{label} ({n_tgt}, kap={kap}) comm_j too small ({max_comm_j:.3e})"
            );
            let mut ta_blk_err = [[0.0_f64; 2]; 2];
            for c in 0..dim {
                for r in 0..dim {
                    let want = d_det_t[(r, c)] + comm_j[(r, c)];
                    let got = d_prod[(r, c)];
                    let err = (got - want).abs();
                    ta_blk_err[usize::from(r >= n1)][usize::from(c >= n1)] =
                        ta_blk_err[usize::from(r >= n1)][usize::from(c >= n1)].max(err);
                }
            }
            eprintln!(
                "{label} ({n_tgt}, kap={kap}) CCSD(T)(a) linearized err: 1h-1h={:.3e} 1h-2h1p={:.3e} 2h1p-1h={:.3e} 2h1p-2h1p={:.3e} (max_comm={max_comm_j:.3e})",
                ta_blk_err[0][0], ta_blk_err[0][1], ta_blk_err[1][0], ta_blk_err[1][1]
            );
            assert!(
                ta_blk_err.iter().flatten().all(|&e| e < 1e-11),
                "{label} ({n_tgt}, kap={kap}) CCSD(T)(a) linearized mismatch: {ta_blk_err:?}"
            );

            // (b) Exact `3h2p` determinant basis & `eval_ip_triples_star_mat` oracle.
            let mut basis_3h2p: Vec<u32> = Vec::new();
            let l_rad = |p: usize| cs.orbs[oracle.orbitals[p].radial].l;
            for (p_i, &i) in oracle.core.iter().enumerate() {
                for (p_j, &j) in oracle.core.iter().enumerate().skip(p_i + 1) {
                    for &k in &oracle.core[p_j + 1..] {
                        for (p_a, &a) in oracle.virtuals.iter().enumerate() {
                            for &b in &oracle.virtuals[p_a + 1..] {
                                let m2 = oracle.orbitals[a].m2 + oracle.orbitals[b].m2
                                    - oracle.orbitals[i].m2
                                    - oracle.orbitals[j].m2
                                    - oracle.orbitals[k].m2;
                                let par =
                                    (l_rad(i) + l_rad(j) + l_rad(k) + l_rad(a) + l_rad(b)) % 2;
                                if m2 == j2 && par == parity {
                                    basis_3h2p.push(
                                        oracle.reference
                                            ^ (1 << i)
                                            ^ (1 << j)
                                            ^ (1 << k)
                                            ^ (1 << a)
                                            ^ (1 << b),
                                    );
                                }
                            }
                        }
                    }
                }
            }
            let d3_diag: Vec<f64> = basis_3h2p
                .iter()
                .map(|&det| {
                    let removed = oracle.reference & !det;
                    let added = det & !oracle.reference;
                    let mut e = 0.0;
                    for p in 0..oracle.orbitals.len() {
                        if (added >> p) & 1 == 1 {
                            e += eps_so(p);
                        }
                        if (removed >> p) & 1 == 1 {
                            e -= eps_so(p);
                        }
                    }
                    e
                })
                .collect();
            let sd_bras: Vec<State> = basis_sd
                .iter()
                .map(|&d| {
                    let b = exponential(
                        &oracle.minus_adjoint,
                        &State::from([(d, 1.0)]),
                        oracle.reference,
                        3,
                    );
                    let mut hb = apply(&oracle.hn, &b);
                    for (&dd, &vv) in &b {
                        *hb.entry(dd).or_default() += (oracle.constant - e_corr) * vv;
                    }
                    hb
                })
                .collect();
            let t3_kets: Vec<State> = basis_3h2p
                .iter()
                .map(|&d| {
                    exponential(&oracle.cluster, &State::from([(d, 1.0)]), oracle.reference, 5)
                })
                .collect();
            let t3_bras: Vec<State> = basis_3h2p
                .iter()
                .map(|&d| {
                    let b = exponential(
                        &oracle.minus_adjoint,
                        &State::from([(d, 1.0)]),
                        oracle.reference,
                        3,
                    );
                    let mut hb = apply(&oracle.hn, &b);
                    for (&dd, &vv) in &b {
                        *hb.entry(dd).or_default() += (oracle.constant - e_corr) * vv;
                    }
                    hb
                })
                .collect();
            let sd_kets: Vec<State> = basis_sd
                .iter()
                .map(|&d| {
                    exponential(&oracle.cluster, &State::from([(d, 1.0)]), oracle.reference, 5)
                })
                .collect();
            let h_sd3 = Mat::from_fn(basis_sd.len(), basis_3h2p.len(), |r, c| {
                dot(&sd_bras[r], &t3_kets[c])
            });
            let h_3sd = Mat::from_fn(basis_3h2p.len(), basis_sd.len(), |r, c| {
                dot(&t3_bras[r], &sd_kets[c])
            });
            let h_j3 = crate::linalg::matmul_tr_a(&u_sd, &h_sd3);
            let h_3j = crate::linalg::matmul(&h_3sd, &u_sd);

            // Check both off-shell (full `n1 x n1` `L(eps) H_{SD,3} (eps - D_3)^{-1} H_{3,SD} R(eps)`)
            // and Chebyshev-Lobatto table accuracy!
            let tbl = super::IpHoleSelfEnergy::build(&cs, &cc, c_orb).unwrap();
            let t3_tbl = IpTriples3h2pTable::build(&verts, kap, &tbl).unwrap();
            for &offset in &[0.5_f64, 3.0_f64] {
                let eps = tbl.eps_max - offset;
                let (r_2h1p, _) = tbl.eval_right_resolvent(eps).unwrap();
                let l_2h1p = tbl.eval_left_b_resolvent(eps).unwrap();
                let mut l_vecs = Vec::with_capacity(n1);
                let mut r_vecs = Vec::with_capacity(n1);
                for a in 0..n1 {
                    let mut lv = vec![0.0; dim];
                    lv[a] = 1.0;
                    for c in 0..n2 {
                        lv[n1 + c] = l_2h1p[(a, c)];
                    }
                    l_vecs.push(lv);
                    let mut rv = vec![0.0; dim];
                    rv[a] = 1.0;
                    for r in 0..n2 {
                        rv[n1 + r] = r_2h1p[(r, a)];
                    }
                    r_vecs.push(rv);
                }
                let l_refs: Vec<&[f64]> = l_vecs.iter().map(Vec::as_slice).collect();
                let r_refs: Vec<&[f64]> = r_vecs.iter().map(Vec::as_slice).collect();
                let got = eval_ip_triples_star_mat(
                    &verts,
                    kap,
                    &tbl.singles,
                    &tbl.pairs,
                    &l_refs,
                    &r_refs,
                    eps,
                )
                .unwrap();
                let mut want = Mat::<f64>::zeros(n1, n1);
                for a in 0..n1 {
                    for b in 0..n1 {
                        let mut acc = 0.0;
                        for (mu, &d3) in d3_diag.iter().enumerate() {
                            let l_mu: f64 = (0..dim).map(|r| l_vecs[a][r] * h_j3[(r, mu)]).sum();
                            let r_mu: f64 = (0..dim).map(|r| h_3j[(mu, r)] * r_vecs[b][r]).sum();
                            acc += l_mu * r_mu / (eps - d3);
                        }
                        want[(a, b)] = acc;
                    }
                }
                let max_err = (0..n1)
                    .flat_map(|a| (0..n1).map(move |b| (a, b)))
                    .map(|(a, b)| (got[(a, b)] - want[(a, b)]).abs())
                    .fold(0.0_f64, f64::max);
                let max_mag = (0..n1)
                    .flat_map(|a| (0..n1).map(move |b| (a, b)))
                    .map(|(a, b)| want[(a, b)].abs())
                    .fold(0.0_f64, f64::max);
                eprintln!(
                    "{label} ({n_tgt}, kap={kap}) 3h2p off-shell eps={eps:.3}: max_mag={max_mag:.6e} max_err={max_err:.3e}"
                );
                assert!(max_mag > 1e-6, "expected nonzero 3h2p shift on {label} kap={kap}");
                assert!(
                    max_err < 1e-12,
                    "{label} ({n_tgt}, kap={kap}) 3h2p off-shell mismatch: {max_err:.3e}"
                );
            }
            let m_ta_prod =
                super::IpMatrix::build_with_triples_r1(&cs, &cc_ta, c_orb, Some(&ct)).unwrap();
            let o_ta = Oracle::new(&cs, &cc_ta);
            let ec_ta = dot(&o_ta.dressed_bra(o_ta.reference), &o_ta.dressed_ket(o_ta.reference));
            let mut h_ta_det = crate::linalg::matmul_tr_a(
                &u_sd,
                &crate::linalg::matmul(&o_ta.projected(&basis_sd, ec_ta), &u_sd),
            );
            for c in 0..dim {
                for r in 0..dim {
                    h_ta_det[(r, c)] += comm_j[(r, c)];
                }
            }
            let mut max_ta_err = 0.0_f64;
            let mut ta_worst = (0usize, 0usize);
            for c in 0..dim {
                for r in 0..dim {
                    let e = (m_ta_prod.h[(r, c)] - h_ta_det[(r, c)]).abs();
                    if e > max_ta_err {
                        max_ta_err = e;
                        ta_worst = (r, c);
                    }
                }
            }
            // Finite-`dt` consistency check: differs from determinant `H(T+dt) + [H_N, T_3^(2)]`
            // by `O(dt^2)` in `2h1p <- 1h` from the linearized `f_vo` / `y1_core` cancellation
            // (exact first-order equality is asserted above to `< 1e-11`).
            eprintln!(
                "{label} ({n_tgt}, kap={kap}) IpMatrix(T+dt)+R1 vs det (finite-dt O(dt^2)): max_err={max_ta_err:.3e} at {ta_worst:?} (n1={n1})"
            );
            assert!(
                max_ta_err < 1e-6,
                "{label} ({n_tgt}, kap={kap}) IpMatrix(T+dt)+R1 vs det mismatch: {max_ta_err:.3e}"
            );

            // Check on-shell IP root `L^T H_{SD,3} (E - D_3)^{-1} H_{3,SD} R` as well.
            let eig_r = coupled.h.as_ref().eigen(colmat::Par::Seq).unwrap();
            let s_r = eig_r.S();
            let u_r = eig_r.U();
            let root_idx = (0..dim)
                .filter(|&k| s_r.column_vector()[k].im.abs() < 1e-9)
                .max_by(|&a, &b| {
                    let wa = (0..n1).map(|r| u_r[(r, a)].re.powi(2)).sum::<f64>();
                    let wb = (0..n1).map(|r| u_r[(r, b)].re.powi(2)).sum::<f64>();
                    wa.partial_cmp(&wb).unwrap()
                })
                .unwrap();
            let e_root = s_r.column_vector()[root_idx].re;
            let r_root: Vec<f64> = (0..dim).map(|r| u_r[(r, root_idx)].re).collect();
            let eig_l = coupled.h.transpose().to_owned().as_ref().eigen(colmat::Par::Seq).unwrap();
            let s_l = eig_l.S();
            let u_l = eig_l.U();
            let l_idx = (0..dim)
                .filter(|&k| s_l.column_vector()[k].im.abs() < 1e-9)
                .min_by(|&a, &b| {
                    (s_l.column_vector()[a].re - e_root)
                        .abs()
                        .partial_cmp(&(s_l.column_vector()[b].re - e_root).abs())
                        .unwrap()
                })
                .unwrap();
            assert!((s_l.column_vector()[l_idx].re - e_root).abs() < 1e-9);
            let l_root: Vec<f64> = (0..dim).map(|r| u_l[(r, l_idx)].re).collect();
            let lr_norm: f64 = l_root.iter().zip(&r_root).map(|(a, b)| a * b).sum();
            let l_root_n: Vec<f64> = l_root.iter().map(|v| v / lr_norm).collect();
            let got_on = eval_ip_triples_star_mat(
                &verts,
                kap,
                &coupled.singles,
                &coupled.pairs,
                &[l_root_n.as_slice()],
                &[r_root.as_slice()],
                e_root,
            )
            .unwrap()[(0, 0)];
            let mut want_on = 0.0;
            for (mu, &d3) in d3_diag.iter().enumerate() {
                let l_mu: f64 = (0..dim).map(|r| l_root_n[r] * h_j3[(r, mu)]).sum();
                let r_mu: f64 = (0..dim).map(|r| h_3j[(mu, r)] * r_root[r]).sum();
                want_on += l_mu * r_mu / (e_root - d3);
            }
            let err_on = (got_on - want_on).abs();
            eprintln!(
                "{label} ({n_tgt}, kap={kap}) 3h2p on-shell E={e_root:.6}: got={got_on:.8e} want={want_on:.8e} err={err_on:.3e}"
            );
            assert!(
                err_on < 1e-12,
                "{label} ({n_tgt}, kap={kap}) 3h2p on-shell mismatch: {err_on:.3e}"
            );

            for &offset in &[0.0_f64, 0.25, 1.0, 5.0, 25.0] {
                let eps = tbl.eps_max - offset;
                let (r_2h1p, _) = tbl.eval_right_resolvent(eps).unwrap();
                let l_2h1p = tbl.eval_left_b_resolvent(eps).unwrap();
                let mut l_vecs = Vec::with_capacity(n1);
                let mut r_vecs = Vec::with_capacity(n1);
                for a in 0..n1 {
                    let mut lv = vec![0.0; dim];
                    lv[a] = 1.0;
                    for c in 0..n2 {
                        lv[n1 + c] = l_2h1p[(a, c)];
                    }
                    l_vecs.push(lv);
                    let mut rv = vec![0.0; dim];
                    rv[a] = 1.0;
                    for r in 0..n2 {
                        rv[n1 + r] = r_2h1p[(r, a)];
                    }
                    r_vecs.push(rv);
                }
                let l_refs: Vec<&[f64]> = l_vecs.iter().map(Vec::as_slice).collect();
                let r_refs: Vec<&[f64]> = r_vecs.iter().map(Vec::as_slice).collect();
                let exact = eval_ip_triples_star_mat(
                    &verts,
                    kap,
                    &tbl.singles,
                    &tbl.pairs,
                    &l_refs,
                    &r_refs,
                    eps,
                )
                .unwrap();
                let interp = t3_tbl.eval(eps);
                let err = (0..n1)
                    .flat_map(|a| (0..n1).map(move |b| (a, b)))
                    .map(|(a, b)| (interp[(a, b)] - exact[(a, b)]).abs())
                    .fold(0.0_f64, f64::max);
                assert!(
                    err < 1e-8,
                    "{label} ({n_tgt}, kap={kap}) Chebyshev table err={err:.3e} at eps={eps:.3}"
                );
            }
        }
        let _ = cc_ta;
    }
}

#[test]
fn test_empty_arnoldi_is_zero_and_single_virtual_subshell_3h2p_matches_determinants() {
    use crate::dcb::cc::triples::ip_spherical::{eval_ip_triples_star_mat, IpTriplesVertices};

    // 1. Vanishing (B, C) coupling on n2 > 64 must yield IpHoleKernel::Zero (no div-by-zero).
    let n1 = 1usize;
    let n2 = 70usize;
    let mut h_zero = Mat::zeros(n1 + n2, n1 + n2);
    h_zero[(0, 0)] = -1.0;
    for i in 0..n2 {
        h_zero[(n1 + i, n1 + i)] = 2.0 + 0.05 * i as f64;
    }
    let m_zero = super::IpMatrix {
        singles: vec![0],
        pairs: (0..n2).map(|k| super::PairState { i: 0, j: 0, p: k, pair: 0, norm: 1.0 }).collect(),
        reference: 0,
        j2: vec![1],
        h: h_zero,
    };
    let tbl_zero = super::IpHoleSelfEnergy::from_matrix(m_zero).unwrap();
    assert!(tbl_zero.is_zero(), "zero (B, C) coupling must produce is_zero() == true");
    assert!(tbl_zero.spectral_basis().is_none());
    assert!(tbl_zero.spectral_poles_and_c_tilde().is_none());

    // 2. Single virtual subshell (nv == 1, equivalent (3s, 3s)_{J=0} virtual pair) must match
    //    the exact bitmask determinant 3h2p Schur complement to < 1e-12 and be nonzero.
    let mut dcb_cfg = DcbConfig::coulomb_only(12, Some(24), 2);
    dcb_cfg.l_max = 0;
    dcb_cfg.n_spans = 16;
    dcb_cfg.r_max = 6.0;
    let df = DiracFockAtom::solve(dcb_cfg);
    assert!(df.scf_converged);
    let cfg = LccsdConfig {
        l_max: 0,
        n_virt_per_kappa: 1,
        k_max: 2,
        kernel_rank_tol: 1e-13,
        max_iters: 120,
        tol: 1e-13,
        mixing: 0.55,
        core_min_energy_au: Some(-5.0),
        ..Default::default()
    };
    let cs = CoulombSpace::build(&df, &cfg);
    assert_eq!(cs.virt_indices.len(), 1, "expected exactly 1 virtual radial subshell");
    let cc = solve_ccsd_core(&cs, &cfg);
    assert!(cc.is_converged());
    let oracle = Oracle::new(&cs, &cc);
    let e_corr = dot(&oracle.dressed_bra(oracle.reference), &oracle.dressed_ket(oracle.reference));
    let verts = IpTriplesVertices::new(&cs, &cc);

    let c_orb = cs.core_by_kap[&-1][0];
    let kap = -1;
    let j2 = 1i32;
    let parity = 0usize;
    let tbl = super::IpHoleSelfEnergy::build(&cs, &cc, c_orb).unwrap();
    let m_ip = super::IpMatrix::build(&cs, &cc, c_orb).unwrap();
    let (n1_s, n2_s) = (tbl.singles.len(), tbl.pairs.len());
    let dim = n1_s + n2_s;
    let basis_sd = oracle.basis(&cs, j2, parity);
    let u_sd = ip_columns_at(&cs, &oracle, &basis_sd, &m_ip, j2);
    let eps_so = |p: usize| cs.orbs[oracle.orbitals[p].radial].energy_au;
    let l_rad = |p: usize| cs.orbs[oracle.orbitals[p].radial].l;
    let mut basis_3h2p: Vec<u32> = Vec::new();
    for (p_i, &i) in oracle.core.iter().enumerate() {
        for (p_j, &j) in oracle.core.iter().enumerate().skip(p_i + 1) {
            for &k in &oracle.core[p_j + 1..] {
                for (p_a, &a) in oracle.virtuals.iter().enumerate() {
                    for &b in &oracle.virtuals[p_a + 1..] {
                        let m2 = oracle.orbitals[a].m2 + oracle.orbitals[b].m2
                            - oracle.orbitals[i].m2
                            - oracle.orbitals[j].m2
                            - oracle.orbitals[k].m2;
                        let par = (l_rad(i) + l_rad(j) + l_rad(k) + l_rad(a) + l_rad(b)) % 2;
                        if m2 == j2 && par == parity {
                            basis_3h2p.push(
                                oracle.reference
                                    ^ (1 << i)
                                    ^ (1 << j)
                                    ^ (1 << k)
                                    ^ (1 << a)
                                    ^ (1 << b),
                            );
                        }
                    }
                }
            }
        }
    }
    assert!(!basis_3h2p.is_empty(), "expected nonzero 3h2p determinant space for nv=1");
    let d3_diag: Vec<f64> = basis_3h2p
        .iter()
        .map(|&det| {
            let removed = oracle.reference & !det;
            let added = det & !oracle.reference;
            let mut e = 0.0;
            for p in 0..oracle.orbitals.len() {
                if (added >> p) & 1 == 1 {
                    e += eps_so(p);
                }
                if (removed >> p) & 1 == 1 {
                    e -= eps_so(p);
                }
            }
            e
        })
        .collect();
    let sd_bras: Vec<State> = basis_sd
        .iter()
        .map(|&d| {
            let b =
                exponential(&oracle.minus_adjoint, &State::from([(d, 1.0)]), oracle.reference, 3);
            let mut hb = apply(&oracle.hn, &b);
            for (&dd, &vv) in &b {
                *hb.entry(dd).or_default() += (oracle.constant - e_corr) * vv;
            }
            hb
        })
        .collect();
    let t3_kets: Vec<State> = basis_3h2p
        .iter()
        .map(|&d| exponential(&oracle.cluster, &State::from([(d, 1.0)]), oracle.reference, 5))
        .collect();
    let t3_bras: Vec<State> = basis_3h2p
        .iter()
        .map(|&d| {
            let b =
                exponential(&oracle.minus_adjoint, &State::from([(d, 1.0)]), oracle.reference, 3);
            let mut hb = apply(&oracle.hn, &b);
            for (&dd, &vv) in &b {
                *hb.entry(dd).or_default() += (oracle.constant - e_corr) * vv;
            }
            hb
        })
        .collect();
    let sd_kets: Vec<State> = basis_sd
        .iter()
        .map(|&d| exponential(&oracle.cluster, &State::from([(d, 1.0)]), oracle.reference, 5))
        .collect();
    let n3 = basis_3h2p.len();
    let mut h_sd_3_det = Mat::<f64>::zeros(basis_sd.len(), n3);
    let mut h_3_sd_det = Mat::<f64>::zeros(n3, basis_sd.len());
    for (c, ket) in t3_kets.iter().enumerate() {
        for (r, bra) in sd_bras.iter().enumerate() {
            h_sd_3_det[(r, c)] = dot(bra, ket);
        }
    }
    for (r, bra) in t3_bras.iter().enumerate() {
        for (c, ket) in sd_kets.iter().enumerate() {
            h_3_sd_det[(r, c)] = dot(bra, ket);
        }
    }
    let h_j3 = crate::linalg::matmul_tr_a(&u_sd, &h_sd_3_det);
    let h_3j = crate::linalg::matmul(&h_3_sd_det, &u_sd);
    let eps = tbl.eps_max - 1.0;
    let (r_2h1p, _) = tbl.eval_right_resolvent(eps).unwrap();
    let l_2h1p = tbl.eval_left_b_resolvent(eps).unwrap();
    let mut l_vecs = Vec::with_capacity(n1_s);
    let mut r_vecs = Vec::with_capacity(n1_s);
    for a in 0..n1_s {
        let mut lv = vec![0.0; dim];
        lv[a] = 1.0;
        for c in 0..n2_s {
            lv[n1_s + c] = l_2h1p[(a, c)];
        }
        l_vecs.push(lv);
        let mut rv = vec![0.0; dim];
        rv[a] = 1.0;
        for r in 0..n2_s {
            rv[n1_s + r] = r_2h1p[(r, a)];
        }
        r_vecs.push(rv);
    }
    let l_refs: Vec<&[f64]> = l_vecs.iter().map(Vec::as_slice).collect();
    let r_refs: Vec<&[f64]> = r_vecs.iter().map(Vec::as_slice).collect();
    let got =
        eval_ip_triples_star_mat(&verts, kap, &tbl.singles, &tbl.pairs, &l_refs, &r_refs, eps)
            .unwrap();
    let mut max_mag = 0.0_f64;
    let mut max_err = 0.0_f64;
    for a in 0..n1_s {
        for b in 0..n1_s {
            let mut want = 0.0_f64;
            for (mu, &d3) in d3_diag.iter().enumerate() {
                let l_mu: f64 = (0..dim).map(|r| l_vecs[a][r] * h_j3[(r, mu)]).sum();
                let r_mu: f64 = (0..dim).map(|r| h_3j[(mu, r)] * r_vecs[b][r]).sum();
                want += l_mu * r_mu / (eps - d3);
            }
            max_mag = max_mag.max(want.abs());
            max_err = max_err.max((got[(a, b)] - want).abs());
        }
    }
    assert!(max_mag > 1e-6, "expected nonzero single-virtual-subshell 3h2p shift, got {max_mag:e}");
    assert!(max_err < 1e-12, "single-virtual-subshell 3h2p mismatch: {max_err:.3e}");
}
