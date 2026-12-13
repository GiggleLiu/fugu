use std::collections::BTreeMap;

use colmat::Mat;

use super::*;
use crate::angular::{angular_ck_me, ck_j, wigner6j};
use crate::dcb::all_order::{CoulombSpace, LccsdConfig};
use crate::dcb::bspline::{j_from_kappa, l_from_kappa};
use crate::dcb::dirac_fock::{DcbConfig, DiracFockAtom};
use crate::dcb::sms::{NonrelSmsOperator, TwoElectronSmsCi};

/// Independent brute-force determinant enumerator over all `2^n_orb` bitmasks.
fn brute_force_determinants(orbitals: &[ActiveSpinOrbital], sector: ActiveSector) -> Vec<u64> {
    assert!(orbitals.len() <= 20, "brute-force oracle is for tiny test spaces");
    let total_masks = 1u64 << orbitals.len();
    let mut out = Vec::new();
    for mask in 0..total_masks {
        if mask.count_ones() as usize != sector.n_electrons {
            continue;
        }
        let mut m2_sum = 0i32;
        let mut parity = Parity::Even;
        for (p, orb) in orbitals.iter().enumerate() {
            if (mask & (1u64 << p)) != 0 {
                m2_sum += orb.m2;
                parity = parity.combine(orb.parity());
            }
        }
        if m2_sum == sector.m2_total && parity == sector.parity {
            out.push(mask);
        }
    }
    out
}

/// Apply a literal chain of fermion creation (`true`) / annihilation (`false`) operators
/// right-to-left (element 0 acts first on `mask`).
fn apply_fermion_chain(mut mask: u64, ops: &[(usize, bool)]) -> Option<(u64, f64)> {
    let mut parity = 0u32;
    for &(orb, create) in ops {
        let bit = 1u64 << orb;
        if ((mask & bit) != 0) == create {
            return None;
        }
        parity ^= (mask & (bit - 1)).count_ones();
        mask ^= bit;
    }
    let sign = if parity.is_multiple_of(2) { 1.0 } else { -1.0 };
    Some((mask, sign))
}

/// Independent literal second-quantized Hamiltonian oracle:
/// `H = E_0 + sum_{p,q} h_{pq} a_p^\dagger a_q + (1/4) sum_{p,q,r,s} g_{pqrs} a_p^\dagger a_q^\dagger a_s a_r`.
fn oracle_hamiltonian_matrix(determinants: &[u64], integrals: &ActiveIntegrals) -> Mat<f64> {
    let dim = determinants.len();
    let n_orb = integrals.n_orbitals();
    let index_of: BTreeMap<u64, usize> =
        determinants.iter().enumerate().map(|(i, &mask)| (mask, i)).collect();
    let mut h = Mat::<f64>::zeros(dim, dim);

    for (col, &ket) in determinants.iter().enumerate() {
        h[(col, col)] += integrals.core_energy_au();

        for p in 0..n_orb {
            for q in 0..n_orb {
                let hpq = integrals.h(p, q);
                if hpq == 0.0 {
                    continue;
                }
                if let Some((bra, sign)) = apply_fermion_chain(ket, &[(q, false), (p, true)]) {
                    if let Some(&row) = index_of.get(&bra) {
                        h[(row, col)] += sign * hpq;
                    }
                }
            }
        }

        for p in 0..n_orb {
            for q in 0..n_orb {
                for r in 0..n_orb {
                    for s in 0..n_orb {
                        let gpqrs = integrals.g(p, q, r, s);
                        if gpqrs == 0.0 {
                            continue;
                        }
                        let ops = [(r, false), (s, false), (q, true), (p, true)];
                        if let Some((bra, sign)) = apply_fermion_chain(ket, &ops) {
                            if let Some(&row) = index_of.get(&bra) {
                                h[(row, col)] += 0.25 * sign * gpqrs;
                            }
                        }
                    }
                }
            }
        }
    }

    h
}

fn frobenius_norm(a: &Mat<f64>) -> f64 {
    crate::linalg::frobenius_dot(a, a).sqrt()
}

fn max_abs_diff(a: &Mat<f64>, b: &Mat<f64>) -> f64 {
    assert_eq!((a.nrows(), a.ncols()), (b.nrows(), b.ncols()));
    let mut max_err = 0.0_f64;
    for col in 0..a.ncols() {
        for row in 0..a.nrows() {
            max_err = max_err.max((a[(row, col)] - b[(row, col)]).abs());
        }
    }
    max_err
}

fn max_hermiticity_error(a: &Mat<f64>) -> f64 {
    assert_eq!(a.nrows(), a.ncols());
    let mut max_err = 0.0_f64;
    for col in 0..a.ncols() {
        for row in col + 1..a.nrows() {
            max_err = max_err.max((a[(row, col)] - a[(col, row)]).abs());
        }
    }
    max_err
}

fn assert_spectra_and_projectors_match(
    evals_a: &[f64],
    vecs_a: &Mat<f64>,
    evals_b: &[f64],
    vecs_b: &Mat<f64>,
    eig_tol: f64,
    proj_tol: f64,
) {
    assert_eq!(evals_a.len(), evals_b.len());
    let dim = evals_a.len();
    for k in 0..dim {
        let diff = (evals_a[k] - evals_b[k]).abs();
        assert!(
            diff <= eig_tol,
            "eigenvalue {k} mismatch: {:.15e} vs {:.15e} (diff={diff:.3e} > tol={eig_tol:.3e})",
            evals_a[k],
            evals_b[k]
        );
    }

    let cluster_gap = (100.0 * eig_tol).max(1.0e-8);
    let mut start = 0usize;
    while start < dim {
        let mut end = start + 1;
        while end < dim && (evals_a[end] - evals_a[end - 1]).abs() <= cluster_gap {
            end += 1;
        }
        let sub_a = Mat::from_fn(dim, end - start, |r, c| vecs_a[(r, start + c)]);
        let sub_b = Mat::from_fn(dim, end - start, |r, c| vecs_b[(r, start + c)]);
        let proj_a = crate::linalg::matmul_tr_b(&sub_a, &sub_a);
        let proj_b = crate::linalg::matmul_tr_b(&sub_b, &sub_b);
        let err = max_abs_diff(&proj_a, &proj_b);
        assert!(
            err <= proj_tol,
            "subspace projector mismatch on roots {start}..{end}: {err:.3e} > {proj_tol:.3e}"
        );
        start = end;
    }
}

/// Deterministic smooth non-symmetric direct integral `v_dir(p, q, r, s)` satisfying
/// Hermiticity `v_dir(p, q, r, s) = v_dir(r, s, p, q)` and particle exchange
/// `v_dir(p, q, r, s) = v_dir(q, p, s, r)` so direct and exchange terms are distinct.
fn synthetic_v_dir(p: usize, q: usize, r: usize, s: usize) -> f64 {
    let f = |a: usize, b: usize| -> f64 {
        let lo = a.min(b) as f64;
        let hi = a.max(b) as f64;
        (0.73 * lo + 1.19 * hi + 0.31).sin() + 0.3 / (1.0 + hi - lo)
    };
    let h = |a: usize, b: usize| -> f64 {
        let lo = a.min(b) as f64;
        let hi = a.max(b) as f64;
        (0.41 * lo + 0.89 * hi + 0.57).cos() / (1.0 + 0.2 * (lo + hi))
    };
    0.45 * f(p, r) * f(q, s) + 0.25 * h(p, r) * h(q, s)
}

fn synthetic_general_integrals(n_orb: usize, core_energy_au: f64) -> ActiveIntegrals {
    let h_fn = |p: usize, q: usize| -> f64 {
        if p == q {
            -1.4 + 0.23 * (p as f64) + 0.05 * ((p as f64) * 0.9).cos()
        } else {
            let a = p.min(q) as f64;
            let b = p.max(q) as f64;
            0.12 * (0.7 * a + 1.3 * b + 0.4).sin() / (1.0 + b - a)
        }
    };
    let g_fn = |p, q, r, s| synthetic_v_dir(p, q, r, s) - synthetic_v_dir(p, q, s, r);
    ActiveIntegrals::from_closures(core_energy_au, n_orb, h_fn, g_fn, DEFAULT_INTEGRAL_TOL)
        .expect("synthetic integrals must satisfy Hermiticity and antisymmetry")
}

#[test]
fn test_active_ci_rejects_invalid_orbitals_and_sectors() {
    let valid_s = expand_subshells(&[(0, -1)]).unwrap();
    let sec_1e = ActiveSector { n_electrons: 1, m2_total: 1, parity: Parity::Even };

    // Invalid orbital lists and subshell expansions.
    assert!(ActiveSpace::enumerate(Vec::new(), sec_1e, 16).is_err());
    assert!(expand_subshells(&[]).is_err());
    assert!(expand_subshells(&[(0, 0)]).is_err());
    assert!(expand_subshells(&[(0, -1), (0, -1)]).is_err());
    assert!(expand_subshells(&[(0, -(MAX_ABS_KAPPA as i32 + 1))]).is_err());

    let bad_kappa_zero = vec![ActiveSpinOrbital { radial_id: 0, kappa: 0, m2: 1 }];
    assert!(ActiveSpace::enumerate(bad_kappa_zero, sec_1e, 16).is_err());

    let bad_even_m2 = vec![ActiveSpinOrbital { radial_id: 0, kappa: -1, m2: 0 }];
    assert!(ActiveSpace::enumerate(bad_even_m2, sec_1e, 16).is_err());

    let bad_large_m2 = vec![ActiveSpinOrbital { radial_id: 0, kappa: -1, m2: 3 }];
    assert!(ActiveSpace::enumerate(bad_large_m2, sec_1e, 16).is_err());

    let duplicate_orbs = vec![valid_s[0], valid_s[0]];
    assert!(ActiveSpace::enumerate(duplicate_orbs, sec_1e, 16).is_err());

    let too_many_orbs: Vec<ActiveSpinOrbital> = (0..=MAX_ACTIVE_ORBITALS)
        .map(|r| ActiveSpinOrbital { radial_id: r, kappa: -1, m2: 1 })
        .collect();
    assert!(ActiveSpace::enumerate(too_many_orbs, sec_1e, 16).is_err());

    // Invalid sectors.
    let zero_elec = ActiveSector { n_electrons: 0, m2_total: 0, parity: Parity::Even };
    assert!(ActiveSpace::enumerate(valid_s.clone(), zero_elec, 16).is_err());

    let too_many_elec = ActiveSector { n_electrons: 3, m2_total: 1, parity: Parity::Even };
    assert!(ActiveSpace::enumerate(valid_s.clone(), too_many_elec, 16).is_err());

    let wrong_m2_parity = ActiveSector { n_electrons: 2, m2_total: 1, parity: Parity::Even };
    assert!(ActiveSpace::enumerate(valid_s.clone(), wrong_m2_parity, 16).is_err());

    let wrong_3e_m2_parity = ActiveSector { n_electrons: 3, m2_total: 0, parity: Parity::Even };
    let six_orbs = expand_subshells(&[(0, -1), (1, -1), (2, 1)]).unwrap();
    assert!(ActiveSpace::enumerate(six_orbs, wrong_3e_m2_parity, 16).is_err());

    // Reachable parity of m2, but zero determinants in this active space.
    let unreachable_m2 = ActiveSector { n_electrons: 2, m2_total: 2, parity: Parity::Even };
    assert!(ActiveSpace::enumerate(valid_s.clone(), unreachable_m2, 16).is_err());
    let unreachable_par = ActiveSector { n_electrons: 2, m2_total: 0, parity: Parity::Odd };
    assert!(ActiveSpace::enumerate(valid_s.clone(), unreachable_par, 16).is_err());

    // Invalid max_determinants bounds.
    assert!(ActiveSpace::enumerate(valid_s.clone(), sec_1e, 0).is_err());
    assert!(ActiveSpace::enumerate(valid_s, sec_1e, HARD_MAX_DETERMINANTS + 1).is_err());

    // Incomplete subshell must be rejected by `j_squared_matrix`.
    let incomplete = vec![ActiveSpinOrbital { radial_id: 0, kappa: -1, m2: 1 }];
    let space = ActiveSpace::enumerate(incomplete, sec_1e, 16).unwrap();
    assert!(space.j_squared_matrix().is_err());
}

#[test]
fn test_active_ci_restricts_size_before_combinatorial_allocation() {
    // 20 complete s1/2 subshells = 40 spin-orbitals; C(40, 20) ~ 1.38e11 and the
    // (N=20, 2M=0, Even) sector has C(20, 10)^2 = 34,134,779,536 determinants.
    // DP counting must reject before any combinatorial allocation.
    let subshells: Vec<(usize, i32)> = (0..20).map(|r| (r, -1)).collect();
    let orbitals = expand_subshells(&subshells).unwrap();
    assert_eq!(orbitals.len(), 40);
    let huge_sector = ActiveSector { n_electrons: 20, m2_total: 0, parity: Parity::Even };
    let count = ActiveSpace::count_determinants(&orbitals, huge_sector).unwrap();
    assert!(count > HARD_MAX_DETERMINANTS);
    assert!(ActiveSpace::enumerate(orbitals, huge_sector, 64).is_err());

    // Exact boundary check: succeeds at `exact` and rejects at `exact - 1`.
    let small_orbs = expand_subshells(&[(0, -1), (1, -1), (2, 1), (3, -2)]).unwrap();
    let sec = ActiveSector { n_electrons: 3, m2_total: 1, parity: Parity::Even };
    let exact = ActiveSpace::count_determinants(&small_orbs, sec).unwrap();
    assert!(exact > 2);
    assert!(ActiveSpace::enumerate(small_orbs.clone(), sec, exact - 1).is_err());
    let space = ActiveSpace::enumerate(small_orbs, sec, exact).unwrap();
    assert_eq!(space.dim(), exact);
}

#[test]
fn test_active_ci_rejects_invalid_integrals_and_vectors() {
    let n = 4usize;
    let base = synthetic_general_integrals(n, -1.0);
    let mut h_raw = Vec::with_capacity(n * n);
    for p in 0..n {
        for q in 0..n {
            h_raw.push(base.h(p, q));
        }
    }
    let mut g_raw = Vec::with_capacity(n * n * n * n);
    for p in 0..n {
        for q in 0..n {
            for r in 0..n {
                for s in 0..n {
                    g_raw.push(base.g(p, q, r, s));
                }
            }
        }
    }
    let idx4 = |p, q, r, s| ((p * n + q) * n + r) * n + s;

    let expect_err = |core, h, g, tol| {
        assert!(ActiveIntegrals::from_raw(core, n, h, g, tol).is_err());
    };

    // Invalid dimensions, scalar bounds, and non-finite entries.
    let tol = DEFAULT_INTEGRAL_TOL;
    assert!(ActiveIntegrals::from_raw(0.0, 0, Vec::new(), Vec::new(), tol).is_err());
    let oversized_int = ActiveIntegrals::from_closures(
        0.0,
        MAX_DENSE_INTEGRAL_ORBITALS + 1,
        |_, _| 0.0,
        |_, _, _, _| 0.0,
        DEFAULT_INTEGRAL_TOL,
    );
    assert!(oversized_int.is_err());
    expect_err(f64::NAN, h_raw.clone(), g_raw.clone(), DEFAULT_INTEGRAL_TOL);
    expect_err(0.0, h_raw.clone(), g_raw.clone(), -1.0e-12);
    expect_err(0.0, vec![0.0; n], g_raw.clone(), DEFAULT_INTEGRAL_TOL);
    expect_err(0.0, h_raw.clone(), vec![0.0; n * n], DEFAULT_INTEGRAL_TOL);

    let mut bad_h_nan = h_raw.clone();
    bad_h_nan[0] = f64::INFINITY;
    expect_err(0.0, bad_h_nan, g_raw.clone(), DEFAULT_INTEGRAL_TOL);

    let mut bad_h_asym = h_raw.clone();
    bad_h_asym[1] += 1.0e-3;
    expect_err(0.0, bad_h_asym, g_raw.clone(), DEFAULT_INTEGRAL_TOL);

    let mut bad_g_diag = g_raw.clone();
    bad_g_diag[idx4(0, 0, 1, 2)] = 1.0e-3;
    expect_err(0.0, h_raw.clone(), bad_g_diag, DEFAULT_INTEGRAL_TOL);

    let mut bad_g_bra = g_raw.clone();
    bad_g_bra[idx4(0, 1, 2, 3)] += 1.0e-3;
    expect_err(0.0, h_raw.clone(), bad_g_bra, DEFAULT_INTEGRAL_TOL);

    let mut bad_g_ket = g_raw.clone();
    bad_g_ket[idx4(0, 1, 3, 2)] += 1.0e-3;
    expect_err(0.0, h_raw.clone(), bad_g_ket, DEFAULT_INTEGRAL_TOL);

    let mut bad_g_herm = g_raw.clone();
    bad_g_herm[idx4(0, 1, 2, 3)] += 1.0e-3;
    bad_g_herm[idx4(1, 0, 2, 3)] -= 1.0e-3;
    bad_g_herm[idx4(0, 1, 3, 2)] -= 1.0e-3;
    bad_g_herm[idx4(1, 0, 3, 2)] += 1.0e-3;
    expect_err(0.0, h_raw, bad_g_herm, DEFAULT_INTEGRAL_TOL);

    // Mismatched orbital count and invalid vectors in `apply`.
    let two_orbs = expand_subshells(&[(0, -1)]).unwrap();
    let sec = ActiveSector { n_electrons: 1, m2_total: 1, parity: Parity::Even };
    let space_2 = ActiveSpace::enumerate(two_orbs, sec, 16).unwrap();
    assert!(ActiveCiHamiltonian::new(space_2, base.clone()).is_err());

    let four_orbs = expand_subshells(&[(0, -1), (1, -1)]).unwrap();
    let space_4 = ActiveSpace::enumerate(four_orbs, sec, 16).unwrap();
    let ham = ActiveCiHamiltonian::new(space_4, base).unwrap();
    assert!(ham.apply(&[1.0]).is_err());
    assert!(ham.apply(&[1.0, f64::NAN]).is_err());
}

#[test]
fn test_active_ci_three_electron_matches_literal_fermion_oracle_and_permutations() {
    // 10 spin-orbitals from complete relativistic subshells: 1s1/2, 2s1/2, 2p1/2, 2p3/2.
    let orbitals = expand_subshells(&[(0, -1), (1, -1), (2, 1), (3, -2)]).unwrap();
    assert_eq!(orbitals.len(), 10);
    let sector = ActiveSector { n_electrons: 3, m2_total: 1, parity: Parity::Even };
    let space = ActiveSpace::enumerate(orbitals.clone(), sector, 64).unwrap();

    // Determinant enumeration must match independent brute-force bitmask scan exactly.
    let expected_dets = brute_force_determinants(&orbitals, sector);
    assert_eq!(space.determinants(), expected_dets.as_slice());

    // Confirm singles, doubles, and forbidden triples all occur in this 3-electron sector.
    let mut n_singles = 0usize;
    let mut n_doubles = 0usize;
    let mut n_triples = 0usize;
    for (i, &di) in space.determinants().iter().enumerate() {
        for &dj in &space.determinants()[i + 1..] {
            match (di ^ dj).count_ones() {
                2 => n_singles += 1,
                4 => n_doubles += 1,
                6 => n_triples += 1,
                other => panic!("unexpected Hamming distance {other}"),
            }
        }
    }
    assert!(n_singles > 0 && n_doubles > 0 && n_triples > 0);

    let integrals = synthetic_general_integrals(orbitals.len(), -12.345);
    let ham = ActiveCiHamiltonian::new(space.clone(), integrals.clone()).unwrap();
    let h_prod = ham.assemble_hamiltonian();
    let h_oracle = oracle_hamiltonian_matrix(space.determinants(), &integrals);

    let dim = ham.dim();
    let h_norm = frobenius_norm(&h_oracle);
    let mat_tol = 64.0 * f64::EPSILON * (dim as f64) * (1.0 + h_norm);

    // Every single matrix element (diagonal, single, double, and forbidden triple zeros) must match.
    for col in 0..dim {
        let mut unit = vec![0.0_f64; dim];
        unit[col] = 1.0;
        let col_vec = ham.apply(&unit).unwrap();
        for row in 0..dim {
            let err_mat = (h_prod[(row, col)] - h_oracle[(row, col)]).abs();
            let err_apply = (col_vec[row] - h_oracle[(row, col)]).abs();
            assert!(
                err_mat <= mat_tol && err_apply <= mat_tol,
                "matrix mismatch at ({row}, {col}): prod={:.15e}, apply={:.15e}, oracle={:.15e}",
                h_prod[(row, col)],
                col_vec[row],
                h_oracle[(row, col)]
            );
            if (space.determinants()[row] ^ space.determinants()[col]).count_ones() > 4 {
                assert_eq!(h_prod[(row, col)], 0.0, "triple excitation must vanish identically");
                assert_eq!(h_oracle[(row, col)], 0.0);
            }
        }
    }

    // Direct action on a dense vector must match matrix-vector product with the oracle.
    let probe: Vec<f64> = (0..dim).map(|k| ((k as f64 + 1.0) * 0.43).sin()).collect();
    let y_direct = ham.apply(&probe).unwrap();
    let y_oracle = crate::linalg::matvec(&h_oracle, &crate::linalg::col_from_slice(&probe));
    for i in 0..dim {
        let diff = (y_direct[i] - y_oracle[i]).abs();
        assert!(diff <= mat_tol, "apply mismatch at entry {i}: {diff:.3e} > {mat_tol:.3e}");
    }

    // Hermiticity and full spectrum + subspace projector comparison.
    let herm_err = max_hermiticity_error(&h_prod);
    assert!(herm_err <= mat_tol, "Hermiticity error {herm_err:.3e} > {mat_tol:.3e}");

    let spec_prod = ham.diagonalize();
    let (evals_oracle, vecs_oracle) = crate::linalg::symmetric_eigen(&h_oracle);
    let partial = ham.lowest_roots(3, 1e-10).unwrap();
    for (i, energy) in partial.energies_au.iter().enumerate() {
        assert!((energy - evals_oracle[i]).abs() < 1e-10);
    }
    let eig_tol = 128.0 * f64::EPSILON * (dim as f64) * (1.0 + h_norm);
    assert_spectra_and_projectors_match(
        &spec_prod.energies_au,
        &spec_prod.eigvecs,
        &evals_oracle,
        &vecs_oracle,
        eig_tol,
        1.0e-10,
    );

    // Permute orbital ordering and verify both fermion sign changes (against permuted oracle)
    // and exact spectral invariance.
    let perm = [7usize, 2, 9, 0, 5, 3, 8, 1, 6, 4];
    let perm_orbs: Vec<ActiveSpinOrbital> = perm.iter().map(|&idx| orbitals[idx]).collect();
    let perm_integrals = ActiveIntegrals::from_closures(
        integrals.core_energy_au(),
        perm_orbs.len(),
        |a, b| integrals.h(perm[a], perm[b]),
        |a, b, c, d| integrals.g(perm[a], perm[b], perm[c], perm[d]),
        DEFAULT_INTEGRAL_TOL,
    )
    .unwrap();
    let p_space = ActiveSpace::enumerate(perm_orbs, sector, 64).unwrap();
    assert_eq!(p_space.dim(), dim);
    let perm_ham = ActiveCiHamiltonian::new(p_space.clone(), perm_integrals.clone()).unwrap();
    let h_perm = perm_ham.assemble_hamiltonian();
    let h_perm_oracle = oracle_hamiltonian_matrix(p_space.determinants(), &perm_integrals);
    assert!(max_abs_diff(&h_perm, &h_perm_oracle) <= mat_tol);
    assert!(max_hermiticity_error(&h_perm) <= mat_tol);

    let spec_perm = perm_ham.diagonalize();
    for k in 0..dim {
        let diff = (spec_perm.energies_au[k] - spec_prod.energies_au[k]).abs();
        assert!(
            diff <= eig_tol,
            "orbital permutation shifted eigenvalue {k} by {diff:.3e} > {eig_tol:.3e}"
        );
    }
}

#[test]
fn test_active_ci_recovers_one_particle_and_noninteracting_limits() {
    let orbitals = expand_subshells(&[(0, -1), (1, -1), (2, 1), (3, -2)]).unwrap();
    let core_e = -7.25;

    // 1. N = 1 with non-diagonal h and large nonzero two-body integrals g:
    //    two-body operator must annihilate all 1-electron states identically.
    let sec_1e = ActiveSector { n_electrons: 1, m2_total: 1, parity: Parity::Even };
    let space_1e = ActiveSpace::enumerate(orbitals.clone(), sec_1e, 16).unwrap();
    let integrals = synthetic_general_integrals(orbitals.len(), core_e);
    let ham_1e = ActiveCiHamiltonian::new(space_1e.clone(), integrals.clone()).unwrap();
    let h_1e = ham_1e.assemble_hamiltonian();

    let active_idx: Vec<usize> =
        space_1e.determinants().iter().map(|&m| m.trailing_zeros() as usize).collect();
    let mut expected_1e = Mat::<f64>::zeros(active_idx.len(), active_idx.len());
    for (i, &p) in active_idx.iter().enumerate() {
        for (j, &q) in active_idx.iter().enumerate() {
            expected_1e[(i, j)] = integrals.h(p, q) + if i == j { core_e } else { 0.0 };
        }
    }
    assert!(max_abs_diff(&h_1e, &expected_1e) < 1.0e-14);
    let spec_1e = ham_1e.diagonalize();
    let (ref_evals_1e, ref_vecs_1e) = crate::linalg::symmetric_eigen(&expected_1e);
    assert_spectra_and_projectors_match(
        &spec_1e.energies_au,
        &spec_1e.eigvecs,
        &ref_evals_1e,
        &ref_vecs_1e,
        1.0e-13,
        1.0e-12,
    );

    // 2. N = 3 non-interacting diagonal limit (g = 0, diagonal h).
    let diag_e: Vec<f64> = (0..orbitals.len()).map(|p| -2.1 + 0.19 * (p as f64)).collect();
    let diag_integrals = ActiveIntegrals::from_closures(
        core_e,
        orbitals.len(),
        |p, q| if p == q { diag_e[p] } else { 0.0 },
        |_, _, _, _| 0.0,
        DEFAULT_INTEGRAL_TOL,
    )
    .unwrap();
    let sec_3e = ActiveSector { n_electrons: 3, m2_total: 1, parity: Parity::Odd };
    let space_3e = ActiveSpace::enumerate(orbitals.clone(), sec_3e, 64).unwrap();
    let ham_3e = ActiveCiHamiltonian::new(space_3e.clone(), diag_integrals).unwrap();
    let h_3e = ham_3e.assemble_hamiltonian();

    let mut expected_sums = Vec::with_capacity(space_3e.dim());
    for (i, &mask) in space_3e.determinants().iter().enumerate() {
        let mut sum = core_e;
        for (p, &ep) in diag_e.iter().enumerate() {
            if (mask & (1u64 << p)) != 0 {
                sum += ep;
            }
        }
        expected_sums.push(sum);
        for j in 0..space_3e.dim() {
            let expected = if i == j { sum } else { 0.0 };
            assert!((h_3e[(i, j)] - expected).abs() < 1.0e-14);
        }
    }
    expected_sums.sort_by(f64::total_cmp);
    let spec_3e = ham_3e.diagonalize();
    for (got, want) in spec_3e.energies_au.iter().zip(expected_sums.iter()) {
        assert!((got - want).abs() < 1.0e-13);
    }

    // 3. Closed active space (N = n_orb): single determinant with exact Hartree-Fock energy.
    let closed_orbs = expand_subshells(&[(0, -1), (1, 1)]).unwrap();
    let closed_int = synthetic_general_integrals(closed_orbs.len(), core_e);
    let sec_closed = ActiveSector { n_electrons: 4, m2_total: 0, parity: Parity::Even };
    let space_closed = ActiveSpace::enumerate(closed_orbs, sec_closed, 4).unwrap();
    assert_eq!(space_closed.dim(), 1);
    let ham_closed = ActiveCiHamiltonian::new(space_closed, closed_int.clone()).unwrap();
    let mut hf_energy = core_e;
    for p in 0..4 {
        hf_energy += closed_int.h(p, p);
        for q in p + 1..4 {
            hf_energy += closed_int.g(p, q, p, q);
        }
    }
    let spec_closed = ham_closed.diagonalize();
    assert!((spec_closed.energies_au[0] - hf_energy).abs() < 1.0e-13);
}

#[test]
fn test_active_ci_spherical_two_and_three_electron_multiplets_and_j2() {
    // Complete relativistic subshells: 1s1/2, 2s1/2, 2p1/2, 2p3/2 (10 spin-orbitals).
    let subshells = [(0usize, -1i32), (1, -1), (2, 1), (3, -2)];
    let subshell_energies = [-1.85_f64, -0.58, -0.94, -0.83];
    let orbitals = expand_subshells(&subshells).unwrap();
    let k_max = 2usize;

    // Positive-definite symmetric radial Slater multipole integrals R^k(a, c; b, d).
    let radial_factor = |k: usize, m: usize, a: usize, c: usize| -> f64 {
        let x = a.min(c) as f64;
        let y = a.max(c) as f64;
        let scale = 0.55 / ((k + 1) as f64 * (m + 1) as f64);
        scale * (0.45 * x + 0.85 * y + 0.3 * (k as f64) + 0.7 * (m as f64) + 0.2).cos()
    };
    let radial_rk = |k: usize, a: usize, c: usize, b: usize, d: usize| -> f64 {
        (0..3).map(|m| radial_factor(k, m, a, c) * radial_factor(k, m, b, d)).sum()
    };

    // Uncoupled relativistic spin-orbital integrals from exact spherical-tensor expansion.
    let v_dir_uncoupled = |p: usize, q: usize, r: usize, s: usize| -> f64 {
        let op = orbitals[p];
        let oq = orbitals[q];
        let or = orbitals[r];
        let os = orbitals[s];
        if op.m2 + oq.m2 != or.m2 + os.m2 {
            return 0.0;
        }
        let mu = (oq.m2 - os.m2) / 2;
        let phase = if mu.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
        let mp = 0.5 * (op.m2 as f64);
        let mq = 0.5 * (oq.m2 as f64);
        let mr = 0.5 * (or.m2 as f64);
        let ms = 0.5 * (os.m2 as f64);
        let mut sum = 0.0;
        for k in mu.unsigned_abs() as usize..=k_max {
            let c1 = angular_ck_me(op.l(), op.j(), mp, or.l(), or.j(), mr, k, -mu);
            if c1 == 0.0 {
                continue;
            }
            let c2 = angular_ck_me(oq.l(), oq.j(), mq, os.l(), os.j(), ms, k, mu);
            if c2 == 0.0 {
                continue;
            }
            let rk = radial_rk(k, op.radial_id, or.radial_id, oq.radial_id, os.radial_id);
            sum += phase * c1 * c2 * rk;
        }
        sum
    };

    let core_e = -4.5;
    let integrals = ActiveIntegrals::from_closures(
        core_e,
        orbitals.len(),
        |p, q| if p == q { subshell_energies[orbitals[p].radial_id] } else { 0.0 },
        |p, q, r, s| v_dir_uncoupled(p, q, r, s) - v_dir_uncoupled(p, q, s, r),
        DEFAULT_INTEGRAL_TOL,
    )
    .unwrap();

    // Part A: Independent jj-coupled bare 2-electron CI spectrum via Wigner 6j.
    let phase_f = |x: f64| if (x.round() as i32).rem_euclid(2) == 0 { 1.0 } else { -1.0 };
    let v_dir_j = |a: usize, b: usize, c: usize, d: usize, j_tot: usize| -> f64 {
        let la = l_from_kappa(subshells[a].1);
        let ja = j_from_kappa(subshells[a].1);
        let lb = l_from_kappa(subshells[b].1);
        let jb = j_from_kappa(subshells[b].1);
        let lc = l_from_kappa(subshells[c].1);
        let jc = j_from_kappa(subshells[c].1);
        let ld = l_from_kappa(subshells[d].1);
        let jd = j_from_kappa(subshells[d].1);
        let jf = j_tot as f64;
        let ph = phase_f(jb + jc + jf);
        let mut sum = 0.0;
        for k in 0..=k_max {
            let ca = ck_j(la, ja, lc, jc, k);
            let cb = ck_j(lb, jb, ld, jd, k);
            if ca == 0.0 || cb == 0.0 {
                continue;
            }
            let w6 = wigner6j(ja, jb, jf, jd, jc, k as f64);
            if w6 != 0.0 {
                sum += w6 * ca * cb * radial_rk(k, a, c, b, d);
            }
        }
        ph * sum
    };
    let v_anti_j = |a: usize, b: usize, c: usize, d: usize, j_tot: usize| -> f64 {
        let norm_ab = if a == b { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
        let norm_cd = if c == d { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
        let jc = j_from_kappa(subshells[c].1);
        let jd = j_from_kappa(subshells[d].1);
        let ex_sign = -phase_f(jc + jd - (j_tot as f64));
        norm_ab * norm_cd * (v_dir_j(a, b, c, d, j_tot) + ex_sign * v_dir_j(a, b, d, c, j_tot))
    };

    let solve_2e_jj = |j_tot: usize, target_par: Parity| -> Vec<f64> {
        let jf = j_tot as f64;
        let mut csfs = Vec::new();
        for a in 0..subshells.len() {
            let la = l_from_kappa(subshells[a].1);
            let ja = j_from_kappa(subshells[a].1);
            for b in a..subshells.len() {
                let lb = l_from_kappa(subshells[b].1);
                let jb = j_from_kappa(subshells[b].1);
                if Parity::from_l(la + lb) != target_par {
                    continue;
                }
                if jf < (ja - jb).abs() - 1.0e-9 || jf > ja + jb + 1.0e-9 {
                    continue;
                }
                if a == b && !j_tot.is_multiple_of(2) {
                    continue;
                }
                csfs.push((a, b));
            }
        }
        let n = csfs.len();
        let mut h = Mat::<f64>::zeros(n, n);
        for (i, &(a, b)) in csfs.iter().enumerate() {
            let diag = core_e + subshell_energies[a] + subshell_energies[b];
            h[(i, i)] = diag + v_anti_j(a, b, a, b, j_tot);
            for (j, &(c, d)) in csfs.iter().enumerate().skip(i + 1) {
                let v = v_anti_j(a, b, c, d, j_tot);
                h[(i, j)] = v;
                h[(j, i)] = v;
            }
        }
        crate::linalg::symmetric_eigenvalues(&h)
    };

    let mut jj_evals_by_j = Vec::new();
    for j_tot in 0..=2 {
        jj_evals_by_j.push(solve_2e_jj(j_tot, Parity::Even));
    }
    for &m2_tot in &[-4i32, -2, 0, 2, 4] {
        let min_j = (m2_tot.unsigned_abs() / 2) as usize;
        let mut expected: Vec<f64> =
            (min_j..=2).flat_map(|j| jj_evals_by_j[j].iter().copied()).collect();
        expected.sort_by(f64::total_cmp);

        let sec = ActiveSector { n_electrons: 2, m2_total: m2_tot, parity: Parity::Even };
        let space = ActiveSpace::enumerate(orbitals.clone(), sec, 64).unwrap();
        let ham = ActiveCiHamiltonian::new(space, integrals.clone()).unwrap();
        let spec = ham.diagonalize();
        assert_eq!(spec.energies_au.len(), expected.len());
        for (got, want) in spec.energies_au.iter().zip(expected.iter()) {
            assert!(
                (got - want).abs() < 1.0e-12,
                "2e Even M2={m2_tot} mismatch: active_ci={got:.15e} vs jj_ci={want:.15e}"
            );
        }
    }

    // Part B: 3-electron Even parity multiplet degeneracy across M2 = +/-1, +/-3
    // and exact J^2 commutation, residual, and variance checks.
    let solve_3e = |m2_tot: i32| {
        let sec = ActiveSector { n_electrons: 3, m2_total: m2_tot, parity: Parity::Even };
        let space = ActiveSpace::enumerate(orbitals.clone(), sec, 128).unwrap();
        let ham = ActiveCiHamiltonian::new(space.clone(), integrals.clone()).unwrap();
        let spec = ham.diagonalize();
        (space, ham, spec)
    };
    let (space_p1, ham_p1, spec_p1) = solve_3e(1);
    let (_, _, spec_m1) = solve_3e(-1);
    let (_, _, spec_p3) = solve_3e(3);
    let (_, _, spec_m3) = solve_3e(-3);

    // Time-reversal / rotational degeneracy: M = +1/2 vs -1/2 and M = +3/2 vs -3/2.
    assert_eq!(spec_p1.energies_au.len(), spec_m1.energies_au.len());
    for (ep, em) in spec_p1.energies_au.iter().zip(spec_m1.energies_au.iter()) {
        assert!((ep - em).abs() < 1.0e-12, "M=+1/2 vs -1/2 split: {ep} vs {em}");
    }
    assert_eq!(spec_p3.energies_au.len(), spec_m3.energies_au.len());
    for (ep, em) in spec_p3.energies_au.iter().zip(spec_m3.energies_au.iter()) {
        assert!((ep - em).abs() < 1.0e-12, "M=+3/2 vs -3/2 split: {ep} vs {em}");
    }
    // Every M = +3/2 level (J >= 3/2) must also appear in M = +1/2 with identical energy.
    for &e3 in &spec_p3.energies_au {
        let min_gap =
            spec_p1.energies_au.iter().map(|&e1| (e1 - e3).abs()).fold(f64::INFINITY, f64::min);
        assert!(min_gap < 1.0e-12, "M=+3/2 level {e3:.12} missing from M=+1/2 (gap={min_gap:.3e})");
    }

    // J^2 Hermiticity, [H, J^2] = 0, and eigenstate residual + variance checks.
    let h_mat = ham_p1.assemble_hamiltonian();
    let j2_mat = space_p1.j_squared_matrix().unwrap();
    assert!(max_hermiticity_error(&j2_mat) < 1.0e-13);
    let hj2 = crate::linalg::matmul(&h_mat, &j2_mat);
    let j2h = crate::linalg::matmul(&j2_mat, &h_mat);
    let comm_err = max_abs_diff(&hj2, &j2h);
    assert!(
        comm_err < 1.0e-11 * (1.0 + frobenius_norm(&h_mat)),
        "[H, J^2] commutator error {comm_err:.3e}"
    );

    // Diagonalize J^2 within each degenerate energy cluster and check residual & variance.
    let evals = &spec_p1.energies_au;
    let dim = evals.len();
    let mut start = 0usize;
    while start < dim {
        let mut end = start + 1;
        while end < dim && (evals[end] - evals[end - 1]).abs() < 1.0e-9 {
            end += 1;
        }
        let sub = Mat::from_fn(dim, end - start, |r, c| spec_p1.eigvecs[(r, start + c)]);
        let j2_sub = crate::linalg::matmul_tr_a(&sub, &crate::linalg::matmul(&j2_mat, &sub));
        let (_, rot) = crate::linalg::symmetric_eigen(&j2_sub);
        let basis = crate::linalg::matmul(&sub, &rot);
        for k in 0..basis.ncols() {
            let psi = basis.col(k).to_owned();
            let j2_psi = crate::linalg::matvec(&j2_mat, &psi);
            let exp_j2 = crate::linalg::dot(psi.as_ref(), j2_psi.as_ref());
            let exp_j2_sq = crate::linalg::dot(j2_psi.as_ref(), j2_psi.as_ref());
            let variance = (exp_j2_sq - exp_j2 * exp_j2).max(0.0);

            // Solve J(J + 1) = exp_j2 for odd doubled integer 2*J.
            let j_est = 0.5 * ((1.0 + 4.0 * exp_j2.max(0.0)).sqrt() - 1.0);
            let j2_int = ((2.0 * j_est - 1.0) * 0.5).round() as i32 * 2 + 1;
            let j_exact = 0.5 * (j2_int as f64);
            let j2_exact = j_exact * (j_exact + 1.0);

            let mut res_sq = 0.0;
            for r in 0..dim {
                let d = j2_psi[r] - j2_exact * psi[r];
                res_sq += d * d;
            }
            let residual = res_sq.sqrt();
            assert!(
                residual < 1.0e-11 && variance < 1.0e-11,
                "J^2 check failed on root {}: <J^2>={exp_j2:.12} (expected {j2_exact:.12}), residual={residual:.3e}, variance={variance:.3e}",
                start + k
            );
        }
        start = end;
    }
}

#[test]
fn test_active_ci_coulomb_space_rejects_nonempty_core_and_invalid_sizes() {
    // Non-empty frozen core (Li: Z=3, 1s^2 core) must be rejected to prevent double counting.
    let mut cfg_core = DcbConfig::coulomb_only(3, Some(7), 1);
    cfg_core.r_max = 18.0;
    cfg_core.n_spans = 16;
    cfg_core.order_k = 7;
    cfg_core.n_gauss = 9;
    cfg_core.l_max = 1;
    let df_core = DiracFockAtom::solve(cfg_core);
    assert!(df_core.scf_converged);
    assert!(!df_core.core_orbitals.is_empty());

    let lcc_core = LccsdConfig {
        l_max: 1,
        n_virt_per_kappa: 2,
        k_max: 2,
        kernel_rank_tol: 1.0e-13,
        ..LccsdConfig::default()
    };
    let cs_core = CoulombSpace::build(&df_core, &lcc_core);
    assert!(!cs_core.core_indices.is_empty());
    assert!(expand_coulomb_space_orbitals(&cs_core).is_err());
    assert!(ActiveIntegrals::from_coulomb_space(&cs_core).is_err());

    // Bare-nucleus space: empty orbital list and oversized dense integral space (> 32 spin-orbs).
    let mut cfg_bare = DcbConfig::coulomb_only(2, Some(4), 2);
    cfg_bare.r_max = 10.0;
    cfg_bare.n_spans = 16;
    cfg_bare.order_k = 7;
    cfg_bare.n_gauss = 9;
    cfg_bare.l_max = 1;
    let df_bare = DiracFockAtom::solve(cfg_bare);
    assert!(df_bare.scf_converged);
    assert!(df_bare.core_orbitals.is_empty());

    let lcc_empty = LccsdConfig {
        l_max: 1,
        n_virt_per_kappa: 0,
        k_max: 2,
        kernel_rank_tol: 1.0e-13,
        ..LccsdConfig::default()
    };
    let cs_empty = CoulombSpace::build(&df_bare, &lcc_empty);
    assert!(cs_empty.orbs.is_empty());
    assert!(expand_coulomb_space_orbitals(&cs_empty).is_err());
    assert!(ActiveIntegrals::from_coulomb_space(&cs_empty).is_err());

    let lcc_large = LccsdConfig {
        l_max: 1,
        n_virt_per_kappa: 5,
        k_max: 2,
        kernel_rank_tol: 1.0e-13,
        ..LccsdConfig::default()
    };
    let cs_large = CoulombSpace::build(&df_bare, &lcc_large);
    assert_eq!(expand_coulomb_space_orbitals(&cs_large).unwrap().len(), 40);
    assert!(ActiveIntegrals::from_coulomb_space(&cs_large).is_err());
}

#[test]
fn test_active_ci_coulomb_space_recovers_bare_two_electron_ci_and_symmetries() {
    // Bare-nucleus He (Z=2, zero core electrons) with 2 radial orbitals per kappa (l <= 1):
    // 6 radial orbitals -> 16 relativistic spin-orbitals (s1/2, p1/2, p3/2).
    let mut cfg = DcbConfig::coulomb_only(2, Some(4), 2);
    cfg.r_max = 10.0;
    cfg.n_spans = 18;
    cfg.order_k = 7;
    cfg.n_gauss = 9;
    cfg.l_max = 1;
    let df = DiracFockAtom::solve(cfg);
    assert!(df.scf_converged);
    assert!(df.core_orbitals.is_empty());

    let lcc = LccsdConfig {
        l_max: 1,
        n_virt_per_kappa: 2,
        k_max: 2,
        kernel_rank_tol: 1.0e-13,
        ..LccsdConfig::default()
    };
    let cs = CoulombSpace::build(&df, &lcc);
    assert!(cs.core_indices.is_empty());
    assert_eq!(cs.n_orb(), 6);

    let (orbitals, integrals) = ActiveIntegrals::from_coulomb_space(&cs).unwrap();
    assert_eq!(orbitals.len(), 16);
    assert_eq!(integrals.n_orbitals(), 16);
    assert_eq!(integrals.core_energy_au(), 0.0);

    // Verify canonical cs.orbs ordering with complete magnetic substates (-2j..=+2j).
    let mut cursor = 0usize;
    for (radial_id, orb) in cs.orbs.iter().enumerate() {
        let j2 = 2 * (orb.kappa.unsigned_abs() as i32) - 1;
        let mut m2 = -j2;
        while m2 <= j2 {
            assert_eq!(orbitals[cursor], ActiveSpinOrbital { radial_id, kappa: orb.kappa, m2 });
            assert_eq!(integrals.h(cursor, cursor), orb.energy_au);
            cursor += 1;
            m2 += 2;
        }
    }
    assert_eq!(cursor, orbitals.len());

    // Reference bare two-electron jj-coupled CI on identical orbitals at zero SMS coupling.
    let sms_zero = NonrelSmsOperator::from_coulomb_space(&df, &cs, 0.0).unwrap();
    let ci_jj = TwoElectronSmsCi::new(&cs, sms_zero);
    let (_, evals_j0_even, _) = ci_jj.solve_sector(0, 0, 0.0);

    // 1. Fixed-M (2M=0, Even) active CI must recover the J=0 even ground root and full spectrum.
    let sec_m0_even = ActiveSector { n_electrons: 2, m2_total: 0, parity: Parity::Even };
    let space_m0_even = ActiveSpace::enumerate(orbitals.clone(), sec_m0_even, 128).unwrap();
    let ham_m0_even = ActiveCiHamiltonian::new(space_m0_even.clone(), integrals.clone()).unwrap();
    let spec_m0_even = ham_m0_even.diagonalize();
    assert!(
        (spec_m0_even.energies_au[0] - evals_j0_even[0]).abs() < 1.0e-11,
        "He J=0+ ground root mismatch: active_ci={:.15e} vs TwoElectronSmsCi={:.15e}",
        spec_m0_even.energies_au[0],
        evals_j0_even[0]
    );

    // Two independent angular reductions must agree for both signs of
    // the recoil perturbation, including the matrix-free low-root path.
    for lambda in [-1e-3, 1e-3] {
        let (_, perturbed) =
            ActiveIntegrals::from_coulomb_space_with_sms(&cs, &df, lambda).unwrap();
        let h = ActiveCiHamiltonian::new(space_m0_even.clone(), perturbed).unwrap();
        let root = h.lowest_roots(1, 1e-11).unwrap().energies_au[0];
        let reference = ci_jj.solve_sector(0, 0, lambda).1[0];
        assert!((reference - evals_j0_even[0]).abs() > 1e-9);
        assert!((root - reference).abs() < 1e-11, "{root} vs {reference}");
    }
    assert!(ActiveIntegrals::from_coulomb_space_with_sms(&cs, &df, f64::NAN).is_err());
    let mut wrong = df.clone();
    wrong.spectrum.get_mut(&-1).unwrap()[0].p[0] += 1.;
    assert!(ActiveIntegrals::from_coulomb_space_with_sms(&cs, &wrong, 1e-3).is_err());

    // Verify [H, J^2] = 0 and pure J = 0 (<J^2> = 0) on the ground state.
    let h_m0 = ham_m0_even.assemble_hamiltonian();
    let j2_m0 = space_m0_even.j_squared_matrix().unwrap();
    let comm_m0 =
        max_abs_diff(&crate::linalg::matmul(&h_m0, &j2_m0), &crate::linalg::matmul(&j2_m0, &h_m0));
    assert!(comm_m0 < 1.0e-11 * (1.0 + frobenius_norm(&h_m0)));
    let psi0 = spec_m0_even.eigvecs.col(0).to_owned();
    let j2_psi0 = crate::linalg::matvec(&j2_m0, &psi0);
    let exp_j2_0 = crate::linalg::dot(psi0.as_ref(), j2_psi0.as_ref());
    assert!(exp_j2_0.abs() < 1.0e-11, "ground root should have J=0, got <J^2>={exp_j2_0:.3e}");

    // Full multi-J spectrum recovery for M=0 Even (J=0..=3), M=+/-1 Even (J=1..=3),
    // and M=0 Odd (J=0..=2).
    let jj_even_by_j: Vec<Vec<f64>> = (0..=3).map(|j| ci_jj.solve_sector(j, 0, 0.0).1).collect();
    let mut expected_m0_even: Vec<f64> =
        jj_even_by_j.iter().flat_map(|v| v.iter().copied()).collect();
    expected_m0_even.sort_by(f64::total_cmp);
    assert_eq!(spec_m0_even.energies_au.len(), expected_m0_even.len());
    for (got, want) in spec_m0_even.energies_au.iter().zip(expected_m0_even.iter()) {
        assert!(
            (got - want).abs() < 1.0e-11,
            "2e M=0 Even mismatch: active_ci={got:.15e} vs TwoElectronSmsCi={want:.15e}"
        );
    }

    let mut expected_m1_even: Vec<f64> =
        jj_even_by_j[1..].iter().flat_map(|v| v.iter().copied()).collect();
    expected_m1_even.sort_by(f64::total_cmp);
    for &m2_tot in &[-2i32, 2] {
        let sec = ActiveSector { n_electrons: 2, m2_total: m2_tot, parity: Parity::Even };
        let space = ActiveSpace::enumerate(orbitals.clone(), sec, 128).unwrap();
        let ham = ActiveCiHamiltonian::new(space, integrals.clone()).unwrap();
        let spec = ham.diagonalize();
        assert_eq!(spec.energies_au.len(), expected_m1_even.len());
        for (got, want) in spec.energies_au.iter().zip(expected_m1_even.iter()) {
            assert!(
                (got - want).abs() < 1.0e-11,
                "2e 2M={m2_tot} Even mismatch: active_ci={got:.15e} vs TwoElectronSmsCi={want:.15e}"
            );
        }
    }

    let mut expected_m0_odd: Vec<f64> =
        (0..=2).flat_map(|j| ci_jj.solve_sector(j, 1, 0.0).1).collect();
    expected_m0_odd.sort_by(f64::total_cmp);
    let sec_m0_odd = ActiveSector { n_electrons: 2, m2_total: 0, parity: Parity::Odd };
    let space_m0_odd = ActiveSpace::enumerate(orbitals.clone(), sec_m0_odd, 128).unwrap();
    let ham_m0_odd = ActiveCiHamiltonian::new(space_m0_odd, integrals.clone()).unwrap();
    let spec_m0_odd = ham_m0_odd.diagonalize();
    assert_eq!(spec_m0_odd.energies_au.len(), expected_m0_odd.len());
    for (got, want) in spec_m0_odd.energies_au.iter().zip(expected_m0_odd.iter()) {
        assert!(
            (got - want).abs() < 1.0e-11,
            "2e M=0 Odd mismatch: active_ci={got:.15e} vs TwoElectronSmsCi={want:.15e}"
        );
    }

    // 2. Independent N=1 check: recovers exact bare-nucleus Dirac orbital energies.
    let sec_1e = ActiveSector { n_electrons: 1, m2_total: 1, parity: Parity::Even };
    let space_1e = ActiveSpace::enumerate(orbitals.clone(), sec_1e, 32).unwrap();
    let ham_1e = ActiveCiHamiltonian::new(space_1e, integrals.clone()).unwrap();
    let spec_1e = ham_1e.diagonalize();
    let mut expected_1e: Vec<f64> =
        cs.orbs.iter().filter(|o| o.kappa == -1).map(|o| o.energy_au).collect();
    expected_1e.sort_by(f64::total_cmp);
    assert_eq!(spec_1e.energies_au.len(), expected_1e.len());
    for (got, want) in spec_1e.energies_au.iter().zip(expected_1e.iter()) {
        assert!((got - want).abs() < 1.0e-13);
    }

    // 3. Independent N=3 check on the same real relativistic Coulomb integrals:
    //    M = +1/2 vs -1/2 degeneracy, M = +3/2 inclusion, and [H, J^2] = 0.
    let solve_3e = |m2_tot: i32| {
        let sec = ActiveSector { n_electrons: 3, m2_total: m2_tot, parity: Parity::Even };
        let space = ActiveSpace::enumerate(orbitals.clone(), sec, 128).unwrap();
        let ham = ActiveCiHamiltonian::new(space.clone(), integrals.clone()).unwrap();
        let spec = ham.diagonalize();
        (space, ham, spec)
    };
    let (space_3e_p1, ham_3e_p1, spec_3e_p1) = solve_3e(1);
    let (_, _, spec_3e_m1) = solve_3e(-1);
    let (_, _, spec_3e_p3) = solve_3e(3);
    assert_eq!(spec_3e_p1.energies_au.len(), spec_3e_m1.energies_au.len());
    for (ep, em) in spec_3e_p1.energies_au.iter().zip(spec_3e_m1.energies_au.iter()) {
        assert!((ep - em).abs() < 1.0e-12, "3e M=+1/2 vs -1/2 split: {ep} vs {em}");
    }
    for &e3 in &spec_3e_p3.energies_au {
        let min_gap =
            spec_3e_p1.energies_au.iter().map(|&e1| (e1 - e3).abs()).fold(f64::INFINITY, f64::min);
        assert!(min_gap < 1.0e-12, "3e M=+3/2 level {e3:.12} missing from M=+1/2");
    }
    let h_3e = ham_3e_p1.assemble_hamiltonian();
    let j2_3e = space_3e_p1.j_squared_matrix().unwrap();
    let comm_3e =
        max_abs_diff(&crate::linalg::matmul(&h_3e, &j2_3e), &crate::linalg::matmul(&j2_3e, &h_3e));
    assert!(comm_3e < 1.0e-11 * (1.0 + frobenius_norm(&h_3e)));
}

#[test]
fn test_active_ci_frozen_occupied_projection_rejects_invalid_indices() {
    let integrals = synthetic_general_integrals(4, -1.25);

    // Out-of-bounds frozen indices.
    assert!(integrals.project_frozen_occupied(&[4]).is_err());
    assert!(integrals.project_frozen_occupied(&[0, 9]).is_err());

    // Duplicate frozen indices.
    assert!(integrals.project_frozen_occupied(&[1, 1]).is_err());
    assert!(integrals.project_frozen_occupied(&[0, 2, 0]).is_err());

    // Freezing every spin-orbital leaves an empty active space.
    assert!(integrals.project_frozen_occupied(&[0, 1, 2, 3]).is_err());
    assert!(integrals.project_frozen_occupied(&[3, 1, 0, 2]).is_err());

    let single_orb = synthetic_general_integrals(1, 0.0);
    assert!(single_orb.project_frozen_occupied(&[0]).is_err());

    // Orbital-basis projection rejects mismatched orbital slice length.
    let proj = integrals.project_frozen_occupied(&[1]).unwrap();
    let too_few = expand_subshells(&[(0, -1)]).unwrap();
    assert!(proj.project_orbitals(&too_few).is_err());
}

#[test]
fn test_active_ci_frozen_occupied_projection_empty_is_identity() {
    let orbitals = expand_subshells(&[(0, -1), (1, -1), (2, 1)]).unwrap();
    let n = orbitals.len();
    let integrals = synthetic_general_integrals(n, -5.5);

    let proj = integrals.project_frozen_occupied(&[]).unwrap();
    let expected_active: Vec<usize> = (0..n).collect();
    assert_eq!(proj.active_indices, expected_active);
    assert!(proj.frozen_indices.is_empty());
    assert_eq!(proj.integrals.n_orbitals(), n);
    assert_eq!(proj.integrals.core_energy_au(), integrals.core_energy_au());
    assert_eq!(proj.project_orbitals(&orbitals).unwrap(), orbitals);

    for p in 0..n {
        for q in 0..n {
            assert_eq!(proj.integrals.h(p, q), integrals.h(p, q));
            for r in 0..n {
                for s in 0..n {
                    assert_eq!(proj.integrals.g(p, q, r, s), integrals.g(p, q, r, s));
                }
            }
        }
    }

    let sec = ActiveSector { n_electrons: 2, m2_total: 0, parity: Parity::Even };
    let space = ActiveSpace::enumerate(orbitals, sec, 64).unwrap();
    let h_orig = ActiveCiHamiltonian::new(space.clone(), integrals).unwrap().assemble_hamiltonian();
    let h_proj = ActiveCiHamiltonian::new(space, proj.integrals).unwrap().assemble_hamiltonian();
    assert_eq!(max_abs_diff(&h_orig, &h_proj), 0.0);
}

#[test]
fn test_active_ci_frozen_occupied_projection_matches_occupied_subblock_with_interleaved_phases() {
    let orbitals = expand_subshells(&[(0, -1), (1, -1), (2, 1), (3, -2)]).unwrap();
    assert_eq!(orbitals.len(), 10);
    let integrals = synthetic_general_integrals(orbitals.len(), -3.75);

    // Unsorted, interleaved frozen spin-orbitals: 1 (1s1/2, m2=+1, Even) and 5 (2p1/2, m2=+1, Odd).
    let proj = integrals.project_frozen_occupied(&[5, 1]).unwrap();
    assert_eq!(proj.frozen_indices, vec![1, 5]);
    assert_eq!(proj.active_indices, vec![0, 2, 3, 4, 6, 7, 8, 9]);
    assert_eq!(proj.integrals.n_orbitals(), 8);

    let active_orbitals = proj.project_orbitals(&orbitals).unwrap();
    assert_eq!(active_orbitals.len(), 8);
    for (i, &orig_idx) in proj.active_indices.iter().enumerate() {
        assert_eq!(active_orbitals[i], orbitals[orig_idx]);
    }

    // Active sector: N=3, 2M=-1, Even. Frozen {1, 5} contributes N=2, 2M=+2, Odd.
    // Combined full-space sector: N=5, 2M=+1, Odd.
    let active_sec = ActiveSector { n_electrons: 3, m2_total: -1, parity: Parity::Even };
    let full_sec = ActiveSector { n_electrons: 5, m2_total: 1, parity: Parity::Odd };
    let proj_space = ActiveSpace::enumerate(active_orbitals, active_sec, 64).unwrap();
    let full_space = ActiveSpace::enumerate(orbitals, full_sec, 256).unwrap();

    let proj_ham = ActiveCiHamiltonian::new(proj_space.clone(), proj.integrals.clone()).unwrap();
    let full_ham = ActiveCiHamiltonian::new(full_space.clone(), integrals.clone()).unwrap();
    let h_proj = proj_ham.assemble_hamiltonian();
    let h_full = full_ham.assemble_hamiltonian();

    let mut frozen_mask = 0u64;
    for &c in &proj.frozen_indices {
        frozen_mask |= 1u64 << c;
    }
    let n_full_with_frozen =
        full_space.determinants().iter().filter(|&&d| (d & frozen_mask) == frozen_mask).count();
    let dim = proj_space.dim();
    assert!(dim >= 4);
    assert_eq!(n_full_with_frozen, dim);

    // Map each projected determinant to its canonical full-space determinant and exact phase
    // sigma_I = (-1)^{#{(c, a) in F x A_I : c > a}}.
    let mut full_rows = Vec::with_capacity(dim);
    let mut signs = Vec::with_capacity(dim);
    for &det_act in proj_space.determinants() {
        let mut det_full = frozen_mask;
        let mut inversions = 0usize;
        for (i, &orig_idx) in proj.active_indices.iter().enumerate() {
            if (det_act & (1u64 << i)) != 0 {
                det_full |= 1u64 << orig_idx;
                inversions += proj.frozen_indices.iter().filter(|&&c| c > orig_idx).count();
            }
        }
        let sign = if inversions.is_multiple_of(2) { 1.0 } else { -1.0 };
        let full_idx = full_space
            .determinant_index(det_full)
            .expect("lifted projected determinant must appear in full-space sector");
        full_rows.push(full_idx);
        signs.push(sign);
    }
    assert!(signs.contains(&1.0) && signs.contains(&-1.0));

    let h_sub = Mat::from_fn(dim, dim, |r, c| h_full[(full_rows[r], full_rows[c])]);
    let h_norm = frobenius_norm(&h_sub);
    let mat_tol = 64.0 * f64::EPSILON * (dim as f64) * (1.0 + h_norm);

    let mut saw_sign_flip = false;
    for col in 0..dim {
        for row in 0..dim {
            let expected = signs[row] * signs[col] * h_sub[(row, col)];
            let err = (h_proj[(row, col)] - expected).abs();
            assert!(
                err <= mat_tol,
                "projected subblock mismatch at ({row}, {col}): got={:.15e}, want={expected:.15e}",
                h_proj[(row, col)]
            );
            if row != col && signs[row] * signs[col] < 0.0 && expected.abs() > 1.0e-8 {
                saw_sign_flip = true;
            }
        }
    }
    assert!(
        saw_sign_flip,
        "interleaved frozen indices must exercise nonzero sign-flipped off-diagonal couplings"
    );
    assert!(max_hermiticity_error(&h_proj) <= mat_tol);

    // Full spectrum and sign-transformed subspace projectors must match exactly.
    let spec_proj = proj_ham.diagonalize();
    let (evals_sub, vecs_sub) = crate::linalg::symmetric_eigen(&h_sub);
    let vecs_sub_signed = Mat::from_fn(dim, dim, |r, c| signs[r] * vecs_sub[(r, c)]);
    let eig_tol = 128.0 * f64::EPSILON * (dim as f64) * (1.0 + h_norm);
    assert_spectra_and_projectors_match(
        &spec_proj.energies_au,
        &spec_proj.eigvecs,
        &evals_sub,
        &vecs_sub_signed,
        eig_tol,
        1.0e-10,
    );

    // Sequential projection (freeze 1, then freeze remapped orbital 5 -> 4) matches one-shot.
    let proj_step1 = integrals.project_frozen_occupied(&[1]).unwrap();
    let idx_5_in_step1 = proj_step1.active_indices.iter().position(|&o| o == 5).unwrap();
    assert_eq!(idx_5_in_step1, 4);
    let proj_step2 = proj_step1.integrals.project_frozen_occupied(&[idx_5_in_step1]).unwrap();
    let core_diff = (proj_step2.integrals.core_energy_au() - proj.integrals.core_energy_au()).abs();
    assert!(core_diff < 1.0e-13);
    for p in 0..8 {
        for q in 0..8 {
            assert!((proj_step2.integrals.h(p, q) - proj.integrals.h(p, q)).abs() < 1e-13);
            for r in 0..8 {
                for s in 0..8 {
                    assert_eq!(proj_step2.integrals.g(p, q, r, s), proj.integrals.g(p, q, r, s));
                }
            }
        }
    }
}

#[test]
fn test_active_ci_frozen_occupied_projection_bare_coulomb_space_and_j2() {
    let mut cfg = DcbConfig::coulomb_only(2, Some(4), 2);
    cfg.r_max = 10.0;
    cfg.n_spans = 16;
    cfg.order_k = 7;
    cfg.n_gauss = 9;
    cfg.l_max = 1;
    let df = DiracFockAtom::solve(cfg);
    assert!(df.scf_converged);
    assert!(df.core_orbitals.is_empty());

    let lcc = LccsdConfig {
        l_max: 1,
        n_virt_per_kappa: 2,
        k_max: 2,
        kernel_rank_tol: 1.0e-13,
        ..LccsdConfig::default()
    };
    let cs = CoulombSpace::build(&df, &lcc);
    let (orbitals, integrals) = ActiveIntegrals::from_coulomb_space(&cs).unwrap();

    // Freeze the lowest complete s1/2 subshell (2 spin-orbitals) from raw bare Coulomb integrals.
    let s1_radial = cs.orbs.iter().find(|o| o.kappa == -1).unwrap().idx;
    let frozen_1s: Vec<usize> = orbitals
        .iter()
        .enumerate()
        .filter(|(_, o)| o.radial_id == s1_radial)
        .map(|(idx, _)| idx)
        .collect();
    assert_eq!(frozen_1s.len(), 2);

    let proj = integrals.project_frozen_occupied(&frozen_1s).unwrap();
    let active_orbitals = proj.project_orbitals(&orbitals).unwrap();
    assert_eq!(active_orbitals.len(), orbitals.len() - 2);

    // Contracted one-body diagonal differs from raw bare orbital energy by sum_{c in F} g(p,c,p,c).
    let orig_0 = proj.active_indices[0];
    let core_shift_0: f64 = frozen_1s.iter().map(|&c| integrals.g(orig_0, c, orig_0, c)).sum();
    assert!(core_shift_0.abs() > 1.0e-3);
    assert!((proj.integrals.h(0, 0) - (integrals.h(orig_0, orig_0) + core_shift_0)).abs() < 1e-13);

    // 1-electron active space must match the 3-electron full-space subblock with 1s^2 occupied.
    let sec_1e = ActiveSector { n_electrons: 1, m2_total: 1, parity: Parity::Even };
    let sec_3e = ActiveSector { n_electrons: 3, m2_total: 1, parity: Parity::Even };
    let space_1e = ActiveSpace::enumerate(active_orbitals.clone(), sec_1e, 32).unwrap();
    let space_3e = ActiveSpace::enumerate(orbitals, sec_3e, 128).unwrap();
    let h_1e = ActiveCiHamiltonian::new(space_1e.clone(), proj.integrals.clone())
        .unwrap()
        .assemble_hamiltonian();
    let h_3e =
        ActiveCiHamiltonian::new(space_3e.clone(), integrals).unwrap().assemble_hamiltonian();

    let frozen_mask = (1u64 << frozen_1s[0]) | (1u64 << frozen_1s[1]);
    let dim = space_1e.dim();
    for (col, &det_act) in space_1e.determinants().iter().enumerate() {
        let a_idx = det_act.trailing_zeros() as usize;
        let orig_a = proj.active_indices[a_idx];
        let full_col = space_3e.determinant_index(frozen_mask | (1u64 << orig_a)).unwrap();
        let sign_col = if frozen_1s.iter().filter(|&&c| c > orig_a).count().is_multiple_of(2) {
            1.0
        } else {
            -1.0
        };
        for (row, &det_act_r) in space_1e.determinants().iter().enumerate() {
            let b_idx = det_act_r.trailing_zeros() as usize;
            let orig_b = proj.active_indices[b_idx];
            let full_row = space_3e.determinant_index(frozen_mask | (1u64 << orig_b)).unwrap();
            let sign_row = if frozen_1s.iter().filter(|&&c| c > orig_b).count().is_multiple_of(2) {
                1.0
            } else {
                -1.0
            };
            let want = sign_row * sign_col * h_3e[(full_row, full_col)];
            assert!((h_1e[(row, col)] - want).abs() < 1.0e-12);
        }
    }
    assert!(dim >= 1);

    // Freezing a closed subshell preserves rotational invariance: [H_proj, J^2] = 0 for 2e active.
    let sec_2e = ActiveSector { n_electrons: 2, m2_total: 0, parity: Parity::Even };
    let space_2e = ActiveSpace::enumerate(active_orbitals, sec_2e, 128).unwrap();
    let h_2e =
        ActiveCiHamiltonian::new(space_2e.clone(), proj.integrals).unwrap().assemble_hamiltonian();
    let j2_2e = space_2e.j_squared_matrix().unwrap();
    let comm =
        max_abs_diff(&crate::linalg::matmul(&h_2e, &j2_2e), &crate::linalg::matmul(&j2_2e, &h_2e));
    assert!(comm < 1.0e-11 * (1.0 + frobenius_norm(&h_2e)));
}

#[test]
fn test_active_ci_low_roots_find_disconnected_degenerate_block() {
    // The first five determinants are exact eigenstates at zero. The two
    // identical 2x2 blocks have larger diagonals but lower eigenvalues.
    let orbitals: Vec<_> =
        (0..9).map(|radial_id| ActiveSpinOrbital { radial_id, kappa: -1, m2: 1 }).collect();
    let sector = ActiveSector { n_electrons: 1, m2_total: 1, parity: Parity::Even };
    let space = ActiveSpace::enumerate(orbitals, sector, 16).unwrap();
    let integrals = ActiveIntegrals::from_closures(
        0.,
        9,
        |i, j| match (i, j) {
            (5, 6) | (6, 5) | (7, 8) | (8, 7) => 3.,
            _ if i == j && i >= 5 => 1.,
            _ => 0.,
        },
        |_, _, _, _| 0.,
        DEFAULT_INTEGRAL_TOL,
    )
    .unwrap();
    let ham = ActiveCiHamiltonian::new(space, integrals).unwrap();
    assert!(ham.lowest_roots(0, 1e-10).is_err());
    assert!(ham.lowest_roots(10, 1e-10).is_err());
    assert!(ham.lowest_roots(1, f64::NAN).is_err());
    let result = ham.lowest_roots(2, 1e-11).unwrap();
    assert_eq!(result.energies_au.len(), 2);
    let v = result.eigvecs;
    for i in 0..2 {
        assert!((result.energies_au[i] + 2.).abs() < 1e-11);
        let x: Vec<_> = (0..ham.dim()).map(|k| v[(k, i)]).collect();
        let y = ham.apply(&x).unwrap();
        assert!(x.iter().zip(y).all(|(a, b)| (b + 2. * a).abs() < 1e-11));
        for j in 0..2 {
            let dot: f64 = (0..ham.dim()).map(|k| v[(k, i)] * v[(k, j)]).sum();
            assert!((dot - f64::from(i == j)).abs() < 1e-11);
        }
    }
}

#[test]
fn test_active_ci_low_roots_match_dense_beyond_subspace_limit() {
    let orbitals =
        expand_subshells(&[(0, -1), (1, -1), (2, -1), (3, -1), (4, -1), (5, -1)]).unwrap();
    let sector = ActiveSector { n_electrons: 3, m2_total: 1, parity: Parity::Even };
    let space = ActiveSpace::enumerate(orbitals, sector, 100).unwrap();
    let ham = ActiveCiHamiltonian::new(space, synthetic_general_integrals(12, -4.)).unwrap();
    assert_eq!(ham.dim(), 90);
    let dense = ham.diagonalize();
    let roots = ham.lowest_roots(3, 1e-10).unwrap();
    for j in 0..3 {
        let v: Vec<_> = (0..ham.dim()).map(|i| roots.eigvecs[(i, j)]).collect();
        let e = roots.energies_au[j];
        assert!((e - dense.energies_au[j]).abs() < 1e-10);
        let r2: f64 = ham.apply(&v).unwrap().iter().zip(&v).map(|(y, x)| (y - e * x).powi(2)).sum();
        assert!(r2.sqrt() < 1e-10);
    }
}
