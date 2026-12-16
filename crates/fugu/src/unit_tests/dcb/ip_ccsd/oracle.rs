//! Independent determinant projection of exp(-T) H_N exp(T) in the N-1 sector.
//! All operator strings below act on electron occupations, including those in the core.

use super::*;
use crate::dcb::all_order::{solve_ccsd_core, CcsdCore, CoulombSpace, LccsdConfig};
use crate::dcb::dirac_fock::{DcbConfig, DiracFockAtom};
use crate::dcb::slater_oracle::{act, dot, Oracle};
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
            assert!((exact - production).abs() < 1e-11,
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
        energy_err < 1e-11,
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
        // Also verify the adaptive Block-Arnoldi projection path directly against exact LU.
        let max_1h_diag = (0..n1).map(|i| coupled.h[(i, i)]).fold(f64::NEG_INFINITY, f64::max);
        let (arn_eps_max, poles, residues) =
            super::build_arnoldi_self_energy(&b, &c_mat, &d, max_1h_diag)
                .expect("Block-Arnoldi self-energy failed to converge");
        assert!(
            (arn_eps_max - sig_tbl.eps_max).abs() < 1e-4,
            "Arnoldi eps_max {arn_eps_max} vs exact {}",
            sig_tbl.eps_max
        );
        for &offset in &[0.05, 0.35, 1.5, 8.0] {
            let eps = arn_eps_max.min(sig_tbl.eps_max) - offset;
            let got = super::spectral_ip_self_energy(n1, &poles, &residues, eps);
            let want = super::direct_ip_self_energy(&b, &c_mat, &d, eps).unwrap();
            let mut max_err = 0.0_f64;
            for col in 0..n1 {
                for row in 0..n1 {
                    max_err = max_err.max((got[(row, col)] - want[(row, col)]).abs());
                }
            }
            assert!(
                max_err < 1e-11,
                "Block-Arnoldi self-energy error {max_err:.3e} at eps={eps:.4} (kappa={})",
                cs.orbs[c].kappa
            );
        }
        // Verify direct fallback propagates singular resolvent failures instead of returning zero.
        let singular = super::IpHoleSelfEnergy {
            singles: vec![c],
            eps_max: 0.0,
            kernel: super::IpHoleKernel::Direct {
                b: colmat::Mat::from_fn(1, 1, |_, _| 1.0),
                c_mat: colmat::Mat::from_fn(1, 1, |_, _| 1.0),
                d: colmat::Mat::from_fn(1, 1, |_, _| -1.0),
            },
        };
        assert!(
            singular.eval(-1.0).is_err(),
            "singular direct IP resolvent must return Err rather than zero"
        );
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
        l_max: 1,
        n_virt_per_kappa: virtual_shells,
        k_max: 2,
        kernel_rank_tol: 1e-13,
        max_iters: 120,
        tol: 1e-13,
        mixing: 0.55,
        core_min_energy_au: None,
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
}

#[test]
fn test_helium_4_ip_matrix_and_root_match_n_minus_one_determinants() {
    check_atom(2, 4, 0, 2, &[(1, -1)]);
}

#[test]
fn test_sodium_ion_2s_and_both_2p_ip_matrices_and_roots_match_n_minus_one_determinants() {
    check_atom(11, 23, 1, 1, &[(2, -1), (2, 1), (2, -2)]);
}
