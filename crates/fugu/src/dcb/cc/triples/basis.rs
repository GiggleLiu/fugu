//! Antisymmetric three-fermion states and their pair-first parentage coefficients.
//! Each parent is a normalized pair coupled to one creation operator. The
//! complete set of such parents resolves three times the identity on a triple.

use super::super::tensor::{hat, pair_norm, phase};
use crate::angular::wigner6j;
use crate::dcb::all_order::CoulombSpace;
use std::collections::HashMap;

#[derive(Clone, Copy, Debug)]
pub(in crate::dcb::cc) struct Peel {
    pub p: usize,
    pub q: usize,
    pub spectator: usize,
    /// Angular momentum of the normalized (p,q) pair.
    pub j: usize,
    /// Overlap of the pair-first product with the normalized triple.
    pub weight: f64,
}

#[derive(Clone, Debug)]
pub(in crate::dcb::cc) struct Triple {
    pub shells: [usize; 3],
    pub j2: i32,
    pub peel: Vec<Peel>,
    pub(super) multiplicity: usize,
}

/// Exchange the spectator a with the pair (b,c) in the Racah transform
/// ((a b)x c) -> ((b c)y a). The cyclic orbital permutation has even parity.
fn cyclic(a: f64, b: f64, c: f64, x: f64, y: f64, total: f64) -> f64 {
    phase(2. * a + b + c + y) * hat(x) * hat(y) * wigner6j(a, b, x, c, total, y)
}

fn pair_ranks(a: i32, b: i32, c: i32, total: i32) -> impl Iterator<Item = usize> {
    let lo = (a - b).abs().max((total - c).abs()) / 2;
    let hi = (a + b).min(total + c) / 2;
    (lo..=hi).map(|j| j as usize)
}

fn parents(shells: [usize; 3], j2: [i32; 3], total: i32) -> Vec<Peel> {
    let mut out = Vec::new();
    for (r, p, q) in [(0, 1, 2), (1, 0, 2), (2, 0, 1)] {
        if r > 0 && shells[r - 1] == shells[r] {
            continue;
        }
        for j in pair_ranks(j2[p], j2[q], j2[r], total) {
            if shells[p] != shells[q] || j.is_multiple_of(2) {
                out.push(Peel { p: shells[p], q: shells[q], spectator: shells[r], j, weight: 0. });
            }
        }
    }
    out
}

/// Overlap of a parent with a candidate state ((a b)x c). Each matching
/// spectator contributes one contraction. Summing them enforces Pauli exchange
/// even when all three fermions occupy the same radial shell.
fn parent_overlap(shells: [usize; 3], js: [f64; 3], x: usize, total: f64, out: &Peel) -> f64 {
    let [a, b, c] = js;
    let r = out.spectator;
    let mut sum = f64::from(r == shells[2] && x == out.j);
    let (x, y) = (x as f64, out.j as f64);
    if r == shells[0] {
        sum += cyclic(a, b, c, x, y, total);
    }
    if r == shells[1] {
        sum -= phase(a + b - x) * cyclic(b, a, c, x, y, total);
    }
    sum * pair_norm(shells[0], shells[1]) / pair_norm(out.p, out.q)
}

pub(super) fn shell_triples(shells: [usize; 3], j2: [i32; 3]) -> Vec<Triple> {
    let [a, b, c] = j2;
    let js = j2.map(|v| f64::from(v) * 0.5);
    let mut states = Vec::new();
    for total in (1..=a + b + c).step_by(2) {
        let channels = parents(shells, j2, total);
        let seed_ranks: Vec<_> = pair_ranks(a, b, c, total)
            .filter(|j| shells[0] != shells[1] || j.is_multiple_of(2))
            .collect();
        let candidates: Vec<Vec<f64>> = seed_ranks
            .iter()
            .map(|&x| {
                channels
                    .iter()
                    .map(|p| parent_overlap(shells, js, x, f64::from(total) * 0.5, p))
                    .collect()
            })
            .collect();
        let basis = if shells[1] != shells[2] {
            candidates
        } else {
            let rank = if shells[0] == shells[2] {
                // Every parent has the same spectator. The trace of its Gram
                // matrix is three times the dimension of this multiplet.
                (candidates.iter().enumerate().map(|(i, v)| v[i]).sum::<f64>() / 3.).round()
                    as usize
            } else {
                // The coupled (b,b) pair and the distinct a spectator provide
                // an orthonormal count of this multiplet's rank.
                pair_ranks(b, c, a, total).filter(|j| j.is_multiple_of(2)).count()
            };
            orthonormalize(candidates, rank, 3.)
        };
        for (multiplicity, weights) in basis.into_iter().enumerate() {
            let peel = channels
                .iter()
                .zip(weights)
                .filter(|(_, w)| *w != 0.)
                .map(|(p, weight)| Peel { weight, ..*p })
                .collect();
            states.push(Triple { shells, j2: total, peel, multiplicity });
        }
    }
    states
}

// Pivoted Gram-Schmidt in the parentage metric I = sum |p><p|/n. Selecting
// the largest remaining norm avoids dividing by a Pauli-null candidate.
pub(super) fn orthonormalize(mut candidates: Vec<Vec<f64>>, rank: usize, n: f64) -> Vec<Vec<f64>> {
    let norm2 = |v: &[f64]| v.iter().map(|c| c * c).sum::<f64>() / n;
    let mut basis = Vec::with_capacity(rank);
    for _ in 0..rank {
        let (pivot, norm) = candidates
            .iter()
            .enumerate()
            .map(|(i, v)| (i, norm2(v)))
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .expect("nonempty parent span");
        let mut q = candidates.swap_remove(pivot);
        for v in &mut q {
            *v /= norm.sqrt();
        }
        for v in &mut candidates {
            let overlap = q.iter().zip(v.iter()).map(|(a, b)| a * b).sum::<f64>() / n;
            for (w, &u) in v.iter_mut().zip(&q) {
                *w -= overlap * u;
            }
        }
        basis.push(q);
    }
    basis
}

/// Enumerate each radial occupation and each independent total-J multiplet.
/// All radial occupations with the same angular momenta and coincidence
/// pattern share a single calculation of their parentage coefficients.
pub(in crate::dcb::cc) fn triples(cs: &CoulombSpace, indices: &[usize]) -> Vec<Triple> {
    let mut indices = indices.to_vec();
    indices.sort_unstable();
    let mut cached = HashMap::new();
    let mut states = Vec::new();
    for (i, &a) in indices.iter().enumerate() {
        for (j, &b) in indices.iter().enumerate().skip(i) {
            for &c in &indices[j..] {
                let shells = [a, b, c];
                let j2 = shells.map(|s| (2. * cs.orbs[s].j).round() as i32);
                let pattern =
                    [0, usize::from(a != b), if b == c { usize::from(a != b) } else { 2 }];
                let template =
                    cached.entry((j2, pattern)).or_insert_with(|| shell_triples(pattern, j2));
                for t in template.iter() {
                    let peel = t
                        .peel
                        .iter()
                        .map(|p| Peel {
                            p: shells[p.p],
                            q: shells[p.q],
                            spectator: shells[p.spectator],
                            ..*p
                        })
                        .collect();
                    states.push(Triple { shells, j2: t.j2, peel, multiplicity: t.multiplicity });
                }
            }
        }
    }
    states
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::angular::clebsch_gordan;
    use std::collections::BTreeMap;

    type Determinants = BTreeMap<[(usize, i32); 3], f64>;

    // Expand a pair-first product at M = J and sort its creation operators.
    fn determinant_parent(j2: &[i32; 3], parent: &Peel, total: i32) -> Determinants {
        let mut out = Determinants::new();
        let [p, q, r] = [parent.p, parent.q, parent.spectator];
        let [a, b, c] = [j2[p], j2[q], j2[r]];
        let half = |x: i32| f64::from(x) / 2.;
        let j = parent.j as f64;
        for m in (-a..=a).step_by(2) {
            for n in (-b..=b).step_by(2) {
                let s = total - m - n;
                if s.abs() > c {
                    continue;
                }
                let mut labels = [(p, m), (q, n), (r, s)];
                let sign = if (i32::from(labels[0] > labels[1])
                    + i32::from(labels[0] > labels[2])
                    + i32::from(labels[1] > labels[2]))
                    % 2
                    == 0
                {
                    1.
                } else {
                    -1.
                };
                labels.sort_unstable();
                if labels[0] == labels[1] || labels[1] == labels[2] {
                    continue;
                }
                let pair = clebsch_gordan(half(a), half(m), half(b), half(n), j, half(m + n));
                let triple =
                    clebsch_gordan(j, half(m + n), half(c), half(s), half(total), half(total));
                *out.entry(labels).or_default() +=
                    sign * pair * triple / (1. + f64::from(p == q)).sqrt();
            }
        }
        out
    }

    fn dot(a: &Determinants, b: &Determinants) -> f64 {
        a.iter().map(|(k, v)| v * b.get(k).unwrap_or(&0.)).sum()
    }

    #[test]
    fn highly_degenerate_shell_has_the_correct_pauli_rank() {
        let states = shell_triples([0; 3], [33; 3]);
        assert_eq!(states.iter().map(|t| t.j2 + 1).sum::<i32>(), 34 * 33 * 32 / 6);
    }

    #[test]
    fn radial_triple_parentage_reconstructs_orthonormal_determinants() {
        // (9/2)^3 includes two independent J = 9/2 states.
        for (shells, j2, dimension) in [
            ([0, 1, 2], [1, 3, 5], 48),
            ([0, 0, 2], [3, 3, 5], 36),
            ([0, 1, 1], [1, 3, 3], 12),
            ([0, 0, 0], [3; 3], 4),
            ([0, 0, 0], [9; 3], 120),
            ([0, 0, 0], [1; 3], 0),
        ] {
            let states = shell_triples(shells, j2);
            assert_eq!(states.iter().map(|s| s.j2 + 1).sum::<i32>(), dimension);
            let mut expanded = Vec::new();
            for state in states {
                let mut w = Determinants::new();
                for term in &state.peel {
                    for (det, coefficient) in determinant_parent(&j2, term, state.j2) {
                        *w.entry(det).or_default() += term.weight * coefficient / 3.;
                    }
                }
                assert!((dot(&w, &w) - 1.).abs() < 2e-12);
                for (j, v) in &expanded {
                    if *j == state.j2 {
                        assert!(dot(&w, v).abs() < 2e-12);
                    }
                }
                for term in &state.peel {
                    let parent = determinant_parent(&j2, term, state.j2);
                    assert!((dot(&w, &parent) - term.weight).abs() < 2e-12);
                }
                expanded.push((state.j2, w));
            }
        }
    }
}
