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
            let triple = clebsch_gordan(j, half(m + n), half(c), half(s), half(total), half(total));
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
fn test_highly_degenerate_shell_has_the_correct_pauli_rank() {
    let states = shell_triples([0; 3], [33; 3], i32::MAX);
    assert_eq!(states.iter().map(|t| t.j2 + 1).sum::<i32>(), 34 * 33 * 32 / 6);
}

#[test]
fn test_radial_triple_parentage_reconstructs_orthonormal_determinants() {
    // (9/2)^3 includes two independent J = 9/2 states.
    for (shells, j2, dimension) in [
        ([0, 1, 2], [1, 3, 5], 48),
        ([0, 0, 2], [3, 3, 5], 36),
        ([0, 1, 1], [1, 3, 3], 12),
        ([0, 0, 0], [3; 3], 4),
        ([0, 0, 0], [9; 3], 120),
        ([0, 0, 0], [1; 3], 0),
    ] {
        let states = shell_triples(shells, j2, i32::MAX);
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
