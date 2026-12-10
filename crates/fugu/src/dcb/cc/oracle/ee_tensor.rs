//! Longitudinal components of the exact determinant similarity transform.

use std::collections::BTreeMap;

use super::{
    angular_matrix_at, atom_space, close, determinants, inner, mul_vec, rank_tensor, wigner3j,
    CcsdCore, CoulombSpace, EeResponse, EeSector, Mat, Oracle, Projection, Term,
};
use crate::dcb::all_order::solve_ccsd_core;
use crate::dcb::cc::{EeRoot, EeTensor};
use crate::dcb::multipole::{lande_g, reduced_e2_matrix, reduced_magnetic_dipole_matrix};
use crate::linalg::{matmul, matmul_tr_a};

type Symmetry = (usize, u8);
type Case = (Symmetry, Symmetry, i32);

const E1_CASES: &[Case] =
    &[((1, 1), (0, 0), 0), ((0, 1), (1, 0), 0), ((1, 1), (2, 0), 0), ((1, 1), (1, 0), 2)];
const M1_CASES: &[Case] =
    &[((1, 1), (1, 1), 2), ((2, 1), (1, 1), 0), ((2, 1), (1, 1), 2), ((2, 0), (2, 0), 2)];
const E2_CASES: &[Case] = &[
    ((2, 0), (0, 0), 0),
    ((1, 1), (1, 1), 0),
    ((1, 1), (1, 1), 2),
    ((2, 1), (1, 1), 2),
    ((2, 1), (2, 1), 0),
];

fn we((jf, _): Symmetry, (ji, _): Symmetry, rank: usize, m2: i32) -> f64 {
    let m = 0.5 * f64::from(m2);
    let sign = if (jf as i32 - m2 / 2) % 2 == 0 { 1.0 } else { -1.0 };
    sign * wigner3j(jf as f64, rank as f64, ji as f64, -m, 0.0, m)
}

struct Checks<'a> {
    oracle: Oracle,
    cs: &'a CoulombSpace,
    sectors: BTreeMap<Symmetry, EeSector<'a>>,
    projections: BTreeMap<(i32, u8), Projection>,
}

impl<'a> Checks<'a> {
    fn new(cs: &'a CoulombSpace, cc: &'a CcsdCore) -> Self {
        let oracle = Oracle::new(cs, cc);
        let ground = EeSector::new(cs, cc, 0, 0).unwrap();
        let mut sectors: BTreeMap<_, _> = [(0, 1), (1, 0), (1, 1), (2, 0), (2, 1)]
            .into_iter()
            .map(|(j, parity)| ((j, parity), ground.with_symmetry(j, parity).unwrap()))
            .collect();
        sectors.insert((0, 0), ground);
        let projections = [(0, 0), (0, 1), (2, 0), (2, 1)]
            .into_iter()
            .map(|(m2, parity)| {
                let dets = determinants(cs, &oracle, m2, parity, 2);
                ((m2, parity), Projection::from_determinants(&oracle, dets))
            })
            .collect();
        Self { oracle, cs, sectors, projections }
    }

    fn matrix(&self, (f, i, m2): Case, rank: usize, terms: &[(Term, f64)]) -> Mat<f64> {
        let (bra, ket) = (&self.projections[&(m2, f.1)], &self.projections[&(m2, i.1)]);
        let (uf, ui) = (
            angular_matrix_at(&self.oracle, &self.sectors[&f], &bra.dets, m2),
            angular_matrix_at(&self.oracle, &self.sectors[&i], &ket.dets, m2),
        );
        let factor = we(f, i, rank, m2);
        assert!(factor.abs() > 1e-2, "vanishing Wigner–Eckart factor for {f:?} <- {i:?}");
        let projected = matmul_tr_a(&uf, &matmul(&bra.dbar(terms, ket), &ui));
        Mat::from_fn(projected.nrows(), projected.ncols(), |row, col| {
            projected[(row, col)] / factor
        })
    }

    fn check_blocks(&self, label: &str, rank: usize, reduced: &[f64], cases: &[Case]) {
        let terms = rank_tensor(self.cs, &self.oracle, rank, reduced);
        let mut max = [[0.0_f64; 4]; 2];
        for &(f, i, m2) in cases {
            let directions = if f == i { &[(f, i)][..] } else { &[(f, i), (i, f)][..] };
            for &(f, i) in directions {
                let (bra, ket) = (&self.sectors[&f], &self.sectors[&i]);
                let tensor = EeTensor::new(bra, ket, rank, reduced).unwrap();
                let exact = self.matrix((f, i, m2), rank, &terms);
                let ns_bra = bra.inner.basis.singles.len();
                let ns_ket = ket.inner.basis.singles.len();
                let block = |row, col| usize::from(row >= ns_bra) * 2 + usize::from(col >= ns_ket);
                let mut errors = [[0.0_f64; 4]; 2];
                let mut col = vec![0.0; ket.dimension()];
                for k in 0..col.len() {
                    col[k] = 1.0;
                    let image = tensor.apply(&col);
                    assert_eq!(image.len(), bra.dimension());
                    for (row, x) in image.into_iter().enumerate() {
                        let b = block(row, k);
                        let error = (x - exact[(row, k)]).abs();
                        assert!(error.is_finite());
                        errors[0][b] = errors[0][b].max(error);
                    }
                    col[k] = 0.0;
                }
                let mut row = vec![0.0; bra.dimension()];
                for k in 0..row.len() {
                    row[k] = 1.0;
                    let image = tensor.apply_transpose(&row);
                    assert_eq!(image.len(), ket.dimension());
                    for (col, x) in image.into_iter().enumerate() {
                        let b = block(k, col);
                        let error = (x - exact[(k, col)]).abs();
                        assert!(error.is_finite());
                        errors[1][b] = errors[1][b].max(error);
                    }
                    row[k] = 0.0;
                }
                for (action, (errors, max)) in errors.iter().zip(&mut max).enumerate() {
                    for (block, (&err, running)) in errors.iter().zip(max).enumerate() {
                        close(
                            err,
                            0.0,
                            1e-13,
                            &format!(
                                "{label} {f:?} <- {i:?}, 2M={m2}, action={action}, block={block}"
                            ),
                        );
                        *running = running.max(err);
                    }
                }
            }
        }
        let format = |errors: [f64; 4]| errors.map(|error| format!("{error:.3e}")).join(", ");
        eprintln!(
            "{label} max [SS, SD, DS, DD]: apply [{}]; transpose [{}]",
            format(max[0]),
            format(max[1])
        );
    }

    fn check_e1_roots(&self, cc: &CcsdCore, p: &EeRoot) {
        let (f, i) = ((1, 1), (0, 0));
        let (ps, ss) = (&self.sectors[&f], &self.sectors[&i]);
        let s = &ss.solve(1, 1e-13).unwrap()[0];
        let (odd, even) = (&self.projections[&(0, 1)], &self.projections[&(0, 0)]);
        let even_left = even.ground_left(self.oracle.reference, cc.e_corr_core_au);
        let (up, us) = (
            angular_matrix_at(&self.oracle, ps, &odd.dets, 0),
            angular_matrix_at(&self.oracle, ss, &even.dets, 0),
        );
        let terms = rank_tensor(self.cs, &self.oracle, 1, &self.cs.z_e1);
        let (p_left, p_right) = (mul_vec(&up, &p.left), mul_vec(&up, &p.right));
        let (s_left, mut s_right) = (mul_vec(&us, &s.left), mul_vec(&us, &s.right));
        let reference = even.dets.binary_search(&self.oracle.reference).unwrap();
        let r0 = -inner(&even_left, &s_right);
        s_right[reference] = r0;
        let forward = EeTensor::new(ps, ss, 1, &self.cs.z_e1).unwrap();
        let reverse = EeTensor::new(ss, ps, 1, &self.cs.z_e1).unwrap();
        let of = odd.dbar(&terms, even);
        let oi = even.dbar(&terms, odd);
        let expected_f = inner(&p_left, &mul_vec(&of, &s_right)) / we(f, i, 1, 0);
        let expected_i = inner(&s_left, &mul_vec(&oi, &p_right)) / we(i, f, 1, 0);
        let actual_f = forward.matrix_element(p, s).unwrap();
        let actual_i = reverse.matrix_element(s, p).unwrap();
        let ref_delta: f64 =
            (0..p_left.len()).map(|row| p_left[row] * of[(row, reference)] * r0).sum();
        assert!(ref_delta.abs() > 1e-8, "unresolved scalar-state reference projection");
        close(actual_f, expected_f, 1e-13, "2¹S₀ -> 1¹P₁");
        close(actual_i, expected_i, 1e-13, "1¹P₁ -> 2¹S₀");
        let strength = EeTensor::transition_strength(&forward, &reverse, p, s).unwrap();
        close(strength, (expected_f * expected_i).abs().sqrt(), 1e-13, "E1 strength");
        assert!(actual_f * actual_i < 0.0);
        eprintln!(
            "2¹S₀ ↔ 1¹P₁ E1 ({actual_f:.10e}, {actual_i:.10e}), r0={r0:.6e}, residuals ({:.3e}, {:.3e})",
            (actual_f - expected_f).abs(),
            (actual_i - expected_i).abs()
        );
    }

    fn check_ground_e2(&self, cc: &CcsdCore, reduced: &[f64]) {
        let (f, i) = ((2, 0), (0, 0));
        let sector = &self.sectors[&f];
        let response = EeResponse::for_operator(sector, reduced).unwrap();
        let roots = sector.solve(6.min(sector.dimension()), 1e-13).unwrap();
        let root = roots
            .iter()
            .max_by(|a, b| {
                response.transition(a).unwrap().total_cmp(&response.transition(b).unwrap())
            })
            .unwrap();
        let even = &self.projections[&(0, 0)];
        let ground_left = even.ground_left(self.oracle.reference, cc.e_corr_core_au);
        let u = angular_matrix_at(&self.oracle, sector, &even.dets, 0);
        let terms = rank_tensor(self.cs, &self.oracle, 2, reduced);
        let full = even.dbar(&terms, even);
        let (left, right) = (mul_vec(&u, &root.left), mul_vec(&u, &root.right));
        let reference = even.dets.binary_search(&self.oracle.reference).unwrap();
        let up: f64 = left.iter().enumerate().map(|(row, l)| l * full[(row, reference)]).sum();
        let down = inner(&ground_left, &mul_vec(&full, &right));
        let (expected_down, expected_up) = (down / we(i, f, 2, 0), up / we(f, i, 2, 0));
        let (actual_down, actual_up) = response.reduced_transition_vertices(root).unwrap();
        close(actual_down, expected_down, 1e-13, "1¹D₂ -> 1¹S₀ E2");
        close(actual_up, expected_up, 1e-13, "1¹S₀ -> 1¹D₂ E2");
        close(
            response.transition(root).unwrap(),
            (expected_down * expected_up).abs().sqrt(),
            1e-13,
            "E2 strength",
        );
        eprintln!(
            "1¹S₀ ↔ 1¹D₂ E2 ({actual_up:.10e}, {actual_down:.10e}), residuals ({:.3e}, {:.3e})",
            (actual_up - expected_up).abs(),
            (actual_down - expected_down).abs()
        );

        // Also verify rank-2 scalar-ket reference projection (2¹S₀ ↔ 1¹D₂).
        let ss = &self.sectors[&i];
        let s = &ss.solve(1, 1e-13).unwrap()[0];
        let us = angular_matrix_at(&self.oracle, ss, &even.dets, 0);
        let (s_left, mut s_right) = (mul_vec(&us, &s.left), mul_vec(&us, &s.right));
        let r0 = -inner(&ground_left, &s_right);
        s_right[reference] = r0;
        let forward = EeTensor::new(sector, ss, 2, reduced).unwrap();
        let reverse = EeTensor::new(ss, sector, 2, reduced).unwrap();
        let expected_f = inner(&left, &mul_vec(&full, &s_right)) / we(f, i, 2, 0);
        let expected_i = inner(&s_left, &mul_vec(&full, &right)) / we(i, f, 2, 0);
        let actual_f = forward.matrix_element(root, s).unwrap();
        let actual_i = reverse.matrix_element(s, root).unwrap();
        close(actual_f, expected_f, 1e-13, "2¹S₀ -> 1¹D₂ E2");
        close(actual_i, expected_i, 1e-13, "1¹D₂ -> 2¹S₀ E2");
        close(
            EeTensor::transition_strength(&forward, &reverse, root, s).unwrap(),
            (expected_f * expected_i).abs().sqrt(),
            1e-13,
            "excited E2 strength",
        );
    }

    fn check_g(&self, reduced: &[f64], p: &[EeRoot]) -> [f64; 3] {
        let p1 = &self.sectors[&(1, 1)];
        let p2 = &self.sectors[&(2, 1)];
        let tensor1 = EeTensor::new(p1, p1, 1, reduced).unwrap();
        let tensor2 = EeTensor::new(p2, p2, 1, reduced).unwrap();
        let p2 = &p2.solve(1, 1e-13).unwrap()[0];
        let g = [
            lande_g(1.0, tensor1.diagonal_moment(&p[0]).unwrap()),
            lande_g(1.0, tensor1.diagonal_moment(&p[1]).unwrap()),
            lande_g(2.0, tensor2.diagonal_moment(p2).unwrap()),
        ];
        // The leading relativistic correction in these light atoms is O((Z alpha)^2).
        for (actual, expected) in g.into_iter().zip([1.5, 1.0, 1.5]) {
            close(actual, expected, 5e-3, "relativistic Landé factor");
        }
        let mut scaled = p[0].clone();
        scaled.state.right.iter_mut().for_each(|r| *r *= -2.0);
        scaled.left.iter_mut().for_each(|l| *l *= -0.5);
        close(
            tensor1.diagonal_moment(&scaled).unwrap(),
            tensor1.diagonal_moment(&p[0]).unwrap(),
            1e-13,
            "moment under biorthogonal rescaling",
        );
        assert!(tensor1.diagonal_moment(p2).is_err());
        g
    }

    fn check_input_validation(&self, m1: &[f64], e2: &[f64]) {
        let s = &self.sectors[&(0, 0)];
        let p = &self.sectors[&(1, 1)];
        let e1 = &self.cs.z_e1;
        assert!(EeTensor::new(p, s, 0, e1).is_err());
        assert!(EeTensor::new(p, s, 1, &e1[1..]).is_err());
        let mut nonfinite = e1.clone();
        nonfinite[0] = f64::NAN;
        assert!(EeTensor::new(p, s, 1, &nonfinite).is_err());
        assert!(EeTensor::new(p, p, 1, e1).is_err());
        // Rank-2 even matrix has Δj = 2 entries invalid for rank 1.
        assert!(EeTensor::new(p, p, 1, e2).is_err());

        let zero = EeTensor::new(s, s, 1, m1).unwrap();
        let input = vec![1.0; s.dimension()];
        assert_eq!(zero.apply(&input), vec![0.0; s.dimension()]);
        assert_eq!(zero.apply_transpose(&input), vec![0.0; s.dimension()]);
    }
}

fn check_atom(z: u32, mass: u32, l_max: usize) {
    // Use a compact cavity so diffuse pseudostate quadrupoles do not
    // magnify floating-point recoupling error at the absolute tolerance.
    let (df, cs, cfg) = atom_space(z, mass, l_max, false, 9.0);
    let cc = solve_ccsd_core(&cs, &cfg);
    assert!(cc.core.final_residual <= cfg.tol, "Z={z}: residual {}", cc.core.final_residual);
    let checks = Checks::new(&cs, &cc);
    let m1 = reduced_magnetic_dipole_matrix(&df, &cs);
    let e2 = reduced_e2_matrix(&df, &cs);
    eprintln!("Z={z} rank-K EE determinant oracle");
    checks.check_blocks("E1", 1, &cs.z_e1, E1_CASES);
    checks.check_blocks("M1", 1, &m1, M1_CASES);
    checks.check_blocks("E2", 2, &e2, E2_CASES);
    let p = checks.sectors[&(1, 1)].solve(2, 1e-13).unwrap();
    let g = checks.check_g(&m1, &p);
    eprintln!("Z={z} g_J(³P₁, ¹P₁, ³P₂) = {g:.9?}");
    if l_max == 2 {
        checks.check_input_validation(&m1, &e2);
        checks.check_e1_roots(&cc, &p[1]);
        checks.check_ground_e2(&cc, &e2);

        // An unequal radial scaling of bra and ket entries catches implicit
        // assumptions of Hermiticity in a generic reduced one-body operator.
        let n = cs.orbs.len();
        let unsymmetric: Vec<_> = e2
            .iter()
            .enumerate()
            .map(|(pq, v)| v * (pq / n + 1) as f64 / (pq % n + n) as f64)
            .collect();
        checks.check_blocks("nonsymmetric rank 2", 2, &unsymmetric, &[E2_CASES[3]]);
    }
}

#[test]
fn be_ee_rank_k_blocks_signed_vertices_and_moments_match_determinants() {
    check_atom(4, 9, 2);
}

#[test]
fn mg_ee_rank_k_blocks_and_moments_match_determinants_with_two_core_shells() {
    check_atom(12, 24, 1);
}
