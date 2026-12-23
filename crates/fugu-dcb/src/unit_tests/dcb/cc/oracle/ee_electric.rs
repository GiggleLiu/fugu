//! Exact determinant resolvent and finite-field checks for neutral EE response.

use super::*;
use crate::dcb::all_order::{solve_ccsd_core, CoulombSpace};
use crate::dcb::cc::EeElectric;
use crate::linalg::{matmul, matmul_tr_a, nonsymmetric_eigenvalues_re, symmetric_eigen, LuFactor};
use std::collections::BTreeSet;
use std::ops::RangeInclusive;

fn projection(cs: &CoulombSpace, o: &Oracle, dets: Vec<u32>) -> Projection {
    let (kets, bras) = Projection::dressed(o, &dets);
    let expanded: Vec<_> = kets
        .iter()
        .flat_map(|ket| ket.keys().copied())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let right = Mat::from_fn(expanded.len(), kets.len(), |i, j| {
        kets[j].get(&expanded[i]).copied().unwrap_or(0.0)
    });
    let left =
        Mat::from_fn(dets.len(), bras.len(), |i, j| bras[j].get(&dets[i]).copied().unwrap_or(0.0));
    // Assemble the normal-ordered matrix from occupation changes before
    // applying e^T and e^-T, to preserve the small excitation gaps.
    let normal = normal_hamiltonian_between(cs, o, &expanded, &dets);
    let h = matmul_tr_a(&left, &matmul_tr_a(&normal, &right));
    Projection { dets, h, kets, bras }
}

struct DeterminantResponse {
    h: Mat<f64>,
    into: Mat<f64>,
    out: Mat<f64>,
}

impl DeterminantResponse {
    fn new(initial: &Projection, intermediate: &Projection, cs: &CoulombSpace, o: &Oracle) -> Self {
        let d = dipole(cs, o);
        Self {
            h: intermediate.h.clone(),
            into: intermediate.dbar(&d, initial),
            out: initial.dbar(&d, intermediate),
        }
    }

    fn alpha(&self, energy: f64, omega: f64, left: &[f64], right: &[f64]) -> f64 {
        let rhs = mul_vec(&self.into, right);
        [energy + omega, energy - omega]
            .into_iter()
            .map(|shift| {
                let mut a = self.h.clone();
                for i in 0..a.nrows() {
                    a[(i, i)] -= shift;
                }
                let x = LuFactor::new(&a).solve_vec(&Col::from_fn(rhs.len(), |i| rhs[i])).unwrap();
                inner(left, &mul_vec(&self.out, x.try_as_col_major().unwrap().as_slice()))
            })
            .sum()
    }
}

const LEVELS: &[(usize, u8, usize, &str)] =
    &[(0, 1, 0, "³P₀"), (1, 1, 0, "³P₁"), (1, 1, 1, "¹P₁"), (2, 1, 0, "³P₂"), (0, 0, 0, "2¹S₀")];

fn check_resolvent(z: u32, mass: u32, projections: RangeInclusive<usize>) {
    let (_, cs, cfg) = atom_space(z, mass, 2, false, 9.0);
    let cc = solve_ccsd_core(&cs, &cfg);
    assert!(cc.is_converged());
    let o = Oracle::new(&cs, &cc);
    let frames: Vec<_> = projections
        .map(|m| {
            let [even, odd] =
                [0, 1].map(|p| projection(&cs, &o, determinants(&cs, &o, 2 * m as i32, p, 2)));
            let responses = [
                DeterminantResponse::new(&even, &odd, &cs, &o),
                DeterminantResponse::new(&odd, &even, &cs, &o),
            ];
            (m, [even, odd], responses)
        })
        .collect();
    let ground = EeResponse::new(&cs, &cc).unwrap();
    let (eg, ground_projection) = if let Some((0, [even, _], [response, _])) = frames.first() {
        let reference = even.dets.binary_search(&o.reference).unwrap();
        let eg = even.h[(reference, reference)];
        let left = even.ground_left(o.reference, eg);
        let mut right = vec![0.0; even.dets.len()];
        right[reference] = 1.0;
        let mut max_error: f64 = 0.0;
        for w in [0.0, 0.027] {
            let expected = response.alpha(eg, w, &left, &right);
            let actual = ground.dynamic_polarizabilities(w).unwrap().eom;
            close(actual, expected, 1e-12, "ground EOM polarizability");
            max_error = max_error.max((actual - expected).abs());
        }
        eprintln!("Z={z} determinant LU ground max |Δα| = {max_error:.3e}");
        (eg, Some((reference, left)))
    } else {
        // The M>0 checks only need the ground diagonal, not the full M=0 block.
        (projection(&cs, &o, vec![o.reference]).h[(0, 0)], None)
    };

    let mut max_excited: f64 = 0.0;
    for &(j, parity, index, name) in LEVELS.iter().filter(|level| level.0 >= frames[0].0) {
        let sector = ground.dipole_sector().with_symmetry(j, parity).unwrap();
        let roots = sector.solve(index + 1, 1e-13).unwrap();
        let root = &roots[index];
        let electric = EeElectric::new(&sector, root).unwrap();
        if (j, parity) == (1, 1) && ground_projection.is_some() {
            assert!(electric.polarizability(root.omega).is_err());
        }
        for (m, projections, responses) in frames.iter().take_while(|(m, _, _)| *m <= j) {
            let i = usize::from(parity);
            let initial = &projections[i];
            // Convert only the external eigenvectors to electron strings.
            // The intermediate inverse has no angular decomposition.
            let u = angular_matrix_at(&o, &sector, &initial.dets, 2 * *m as i32);
            let left = mul_vec(&u, &root.left);
            let mut right = mul_vec(&u, &root.right);
            if (j, parity) == (0, 0) {
                let (reference, ground_left) = ground_projection.as_ref().unwrap();
                right[*reference] = -inner(ground_left, &right);
            }
            for w in [0.0, 0.027] {
                let expected = responses[i].alpha(eg + root.omega, w, &left, &right);
                let actual = electric.substate_polarizability(w, *m as i32).unwrap();
                close(actual, expected, 1e-12, &format!("Z={z} {name} M={m} ω={w}"));
                max_excited = max_excited.max((actual - expected).abs());
            }
        }
    }
    eprintln!("Z={z} determinant LU excited max |Δα| = {max_excited:.3e}");
}

#[test]
fn test_be_full_determinant_resolvents() {
    check_resolvent(4, 9, 0..=2);
}

#[test]
fn test_mg_full_determinant_resolvents_m0() {
    check_resolvent(12, 24, 0..=0);
}

#[test]
fn test_mg_full_determinant_resolvents_m1_m2() {
    check_resolvent(12, 24, 1..=2);
}

// Finite-field FCI eigenvalue in the fixed-M determinant space. Diagonalize the
// zero-field odd block, then eliminate the complement of the target eigenvector
// from H−FD at finite F. This computes E(F)−E(0) without subtracting two energies.
fn finite_field(
    even: &Mat<f64>,
    odd_energies: &[f64],
    d: &Mat<f64>,
    root: usize,
    field: f64,
) -> f64 {
    let n = even.nrows();
    let others: Vec<_> = (0..odd_energies.len()).filter(|&i| i != root).collect();
    let size = n + others.len();
    let energy = odd_energies[root];
    let mut q = Mat::from_fn(size, size, |i, j| match (i < n, j < n) {
        (true, true) => even[(i, j)] - if i == j { energy } else { 0.0 },
        (true, false) => -field * d[(i, others[j - n])],
        (false, true) => -field * d[(j, others[i - n])],
        (false, false) if i == j => odd_energies[others[i - n]] - energy,
        _ => 0.0,
    });
    let v = Col::from_fn(size, |i| if i < n { -field * d[(i, root)] } else { 0.0 });
    let mut delta = 0.0;
    for _ in 0..16 {
        let x = LuFactor::new(&q).solve_vec(&v).unwrap();
        let next = -v.iter().zip(x.iter()).map(|(a, b)| a * b).sum::<f64>();
        if (next - delta).abs() <= 4.0 * f64::EPSILON * next.abs() {
            return next;
        }
        for i in 0..size {
            q[(i, i)] += delta - next;
        }
        delta = next;
    }
    panic!("FCI eigenvalue shift failed to converge at F={field:e}");
}

#[test]
fn test_helium_excited_fci_finite_field() {
    let (_, cs, cfg) = atom_space(2, 4, 2, true, 12.0);
    let cc = solve_ccsd_core(&cs, &cfg);
    assert!(cc.is_converged());
    let o = Oracle::new(&cs, &cc);
    assert_eq!(o.reference.count_ones(), 2);
    let d = dipole(&cs, &o);
    let seed = EeSector::new(&cs, &cc, 1, 1).unwrap();
    let fci: Vec<_> = (0..=1)
        .map(|m| {
            let even = determinants(&cs, &o, 2 * m, 0, 2);
            let odd = determinants(&cs, &o, 2 * m, 1, 2);
            let h_even = normal_hamiltonian(&cs, &o, &even);
            let h_odd = normal_hamiltonian(&cs, &o, &odd);
            // Resolve the nearly degenerate fine-structure eigenvectors using
            // the commuting operator J₋J₊ before turning on the field.
            let up: Vec<_> = o
                .orbitals
                .iter()
                .enumerate()
                .filter_map(|(p, from)| {
                    let q = o
                        .orbitals
                        .iter()
                        .position(|to| to.radial == from.radial && to.m2 == from.m2 + 2)?;
                    let m = 0.5 * f64::from(from.m2);
                    Some((Term::One(q, p), ((from.j - m) * (from.j + m + 1.0)).sqrt()))
                })
                .collect();
            let raised = determinants(&cs, &o, 2 * (m + 1), 1, 2);
            let ladder = bare_matrix(&raised, &odd, &up, 0.0);
            let j_squared = matmul_tr_a(&ladder, &ladder);
            let (angular, v) = symmetric_eigen(&j_squared);
            let mut energies = Vec::with_capacity(odd.len());
            let mut u = Mat::zeros(odd.len(), odd.len());
            while energies.len() < odd.len() {
                let first = energies.len();
                let count =
                    angular[first..].partition_point(|j| j.round() == angular[first].round());
                let basis = Mat::from_fn(odd.len(), count, |i, j| v[(i, first + j)]);
                let (e, vectors) = symmetric_eigen(&matmul_tr_a(&basis, &matmul(&h_odd, &basis)));
                let projected = matmul(&basis, &vectors);
                for j in 0..count {
                    for i in 0..odd.len() {
                        u[(i, first + j)] = projected[(i, j)];
                    }
                }
                energies.extend(e);
            }
            let d = matmul(&bare_matrix(&even, &odd, &d, 0.0), &u);
            (h_even, energies, d)
        })
        .collect();
    let mut max_error: f64 = 0.0;
    for &(j, parity, index, name) in &LEVELS[..3] {
        let sector = seed.with_symmetry(j, parity).unwrap();
        let roots = sector.solve(index + 1, 1e-14).unwrap();
        let root = &roots[index];
        let electric = EeElectric::new(&sector, root).unwrap();
        for (m, (even, energies, d)) in fci.iter().enumerate().take(j + 1) {
            let target = cc.e_corr_core_au + root.omega;
            let (idx, energy) = energies
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| (*a - target).abs().total_cmp(&(*b - target).abs()))
                .unwrap();
            close(*energy, target, 1e-12, "zero-field FCI energy");
            let derivative = |step: f64| {
                let weights = [8.0 / 5.0, -1.0 / 5.0, 8.0 / 315.0, -1.0 / 560.0];
                -2.0 * weights
                    .iter()
                    .enumerate()
                    .map(|(k, w)| w * finite_field(even, energies, d, idx, (k + 1) as f64 * step))
                    .sum::<f64>()
                    / step.powi(2)
            };
            let expected = derivative(3e-9);
            let tol = 1e-12 * expected.abs().max(1.0);
            close(expected, derivative(2e-9), tol, "FCI step-size convergence");
            let actual = electric.substate_polarizability(0.0, m as i32).unwrap();
            close(actual, expected, tol, &format!("He {name} M={m} FCI finite field"));
            max_error = max_error.max((actual - expected).abs());
        }
    }
    eprintln!("He excited FCI finite-field max |Δα| = {max_error:.3e}");
}

#[test]
fn test_be_clock_magic_wavelength() {
    let (_, cs, cfg) = atom_space(4, 9, 2, false, 9.0);
    let cc = solve_ccsd_core(&cs, &cfg);
    let ground = EeResponse::new(&cs, &cc).unwrap();
    let clock = ground.dipole_sector().with_symmetry(0, 1).unwrap();
    let root = &clock.solve(1, 1e-13).unwrap()[0];
    let electric = EeElectric::new(&clock, root).unwrap();
    let o = Oracle::new(&cs, &cc);
    // Split the search at every M=0 determinant pole of either state.
    let mut poles = vec![0.0];
    for parity in [0, 1] {
        let other = Projection::new(&cs, &o, 1 - parity);
        let initial = cc.e_corr_core_au + if parity == 0 { 0.0 } else { root.omega };
        poles
            .extend(nonsymmetric_eigenvalues_re(&other.h).into_iter().map(|e| (e - initial).abs()));
    }
    poles.sort_by(f64::total_cmp);
    let gap = |w| {
        electric.polarizability(w).unwrap().scalar - ground.dynamic_polarizabilities(w).unwrap().eom
    };
    let (lo, hi) = poles
        .windows(2)
        .find_map(|p| {
            let margin = 0.05 * (p[1] - p[0]);
            let (lo, hi) = (p[0] + margin, p[1] - margin);
            (hi - lo > 1e-5 && gap(lo).signum() != gap(hi).signum()).then_some((lo, hi))
        })
        .expect("Be clock response crossing");
    let result = electric.magic_wavelength(&ground, lo, hi, 5e-10).unwrap();
    assert!(lo < result.omega && result.omega < hi);
    close(
        gap(result.omega),
        0.0,
        1e-11 * result.alpha_au.abs().max(1.0),
        "Be clock magic wavelength",
    );
    eprintln!(
        "Be clock magic λ={:.9} nm, |Δα|={:.3e}",
        result.wavelength_nm,
        result.alpha_residual_au.abs()
    );
}
