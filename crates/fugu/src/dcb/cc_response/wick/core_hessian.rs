//! Closed-shell projection of [[Hbar,X],Y]. Both pure excitation directions
//! must contract, and the final operator has no annihilation lines.

use super::super::Configuration;
use super::{sign, Kernel, Word};
use std::collections::{HashMap, HashSet};

/// Removing a specified nonempty subset of lines from a pure excitation gives
/// a signed remainder. Index these remainders once for each field direction.
struct Direction {
    ids: HashMap<Word, usize>,
    pieces: Vec<[Vec<(Word, f64)>; 2]>,
}

impl Direction {
    fn new(axes: &[Configuration], values: &[f64]) -> Self {
        let mut ids = HashMap::new();
        let mut pieces = Vec::<[Vec<(Word, f64)>; 2]>::new();
        for (axis, &t) in axes.iter().zip(values) {
            if t == 0.0 {
                continue;
            }
            let word = axis.word;
            let full = (1u8 << word.n) - 1;
            let rank = usize::from(word.n / 2 - 1);
            for mask in 1..=full {
                // One original line is needed for the other commutator.
                if mask.count_ones() > 3 {
                    continue;
                }
                let selected = word.without(full ^ mask);
                let remainder = word.without(mask);
                let mut swaps = 0;
                for i in 0..word.n {
                    if mask >> i & 1 != 0 {
                        swaps += ((!mask) & ((1 << i) - 1)).count_ones() as usize;
                    }
                }
                let id = *ids.entry(selected).or_insert_with(|| {
                    pieces.push(Default::default());
                    pieces.len() - 1
                });
                pieces[id][rank].push((remainder, t * axis.phase * sign(swaps)));
            }
        }
        Self { ids, pieces }
    }
}

/// Coefficient of the ascending word in the exterior product left⋅right.
#[inline]
fn wedge(left: Word, right: Word) -> Option<(Word, f64)> {
    let (a, b) = (left.ids(), right.ids());
    let (mut i, mut j, mut swaps) = (0, 0, 0);
    let mut product = Word::default();
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => {
                product.push(a[i]);
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                product.push(b[j]);
                j += 1;
                swaps += a.len() - i;
            }
            std::cmp::Ordering::Equal => return None,
        }
    }
    for &p in &a[i..] {
        product.push(p);
    }
    for &p in &b[j..] {
        product.push(p);
    }
    Some((product, sign(swaps)))
}

struct Split {
    x: usize,
    y: usize,
    shortest_y: u8,
    factor: f64,
}

fn partitions(a: Word, x: &Direction, y: &Direction, identical: bool) -> Vec<Split> {
    let full = (1u8 << a.n) - 1;
    (1..full)
        .filter_map(|mask| {
            let complement = full ^ mask;
            // Interchanging the two even directions leaves this connected
            // projection unchanged. Count each complementary pair once when X=Y.
            if identical && (mask.count_ones(), mask) < (complement.count_ones(), complement) {
                return None;
            }
            let ix = *x.ids.get(&a.without(complement))?;
            let iy = *y.ids.get(&a.without(mask))?;
            // Each surviving Ay line crossing an already removed Ax line
            // passes through a remainder of opposite fermionic parity.
            let swaps = (0..a.n)
                .filter(|&i| mask >> i & 1 == 0)
                .map(|i| (mask & ((1 << i) - 1)).count_ones() as usize)
                .sum();
            Some(Split {
                x: ix,
                y: iy,
                shortest_y: y.pieces[iy].iter().find_map(|p| p.first()).unwrap().0.n,
                factor: sign(swaps) * if identical { 2.0 } else { 1.0 },
            })
        })
        .collect()
}

/// For each Hbar monomial C†A, split A into two nonempty parts Ax and Ay.
/// X consumes Ax; uncontracted lines of Ay pass through the even excitation X.
/// Y must consume all of Ay because the final ket is the closed-shell vacuum.
pub(in super::super) fn core_hessian(
    h: &Kernel,
    core: &[Configuration],
    x: &[f64],
    y: &[f64],
    lambda: &[f64],
) -> f64 {
    let axes = &core[1..];
    assert_eq!(axes.len(), x.len());
    assert_eq!(axes.len(), y.len());
    assert_eq!(axes.len(), lambda.len());
    let dx = Direction::new(axes, x);
    let other = (x != y).then(|| Direction::new(axes, y));
    let dy = other.as_ref().unwrap_or(&dx);

    let mut weights = HashMap::from([(Word::default(), 1.0)]);
    for (a, &l) in axes.iter().zip(lambda) {
        if l != 0.0 {
            weights.insert(a.word, a.phase * l);
        }
    }
    let allowed: HashSet<_> = weights.keys().flat_map(|w| w.subsets()).collect();
    // Collect the first intermediate by its surviving annihilator Ay. This
    // sums equivalent Wick paths before applying Y. Expanding pairs of amplitudes
    // directly would repeat the final contraction for every such path.
    let mut first: Vec<HashMap<Word, f64>> = (0..dy.pieces.len()).map(|_| HashMap::new()).collect();
    let mut splits = HashMap::<Word, Vec<Split>>::new();
    h.for_each(|k, v| {
        if k.a.n < 2 || k.c.n > k.a.n || v == 0.0 || !allowed.contains(&k.c) {
            return;
        }
        for part in
            splits.entry(k.a).or_insert_with(|| partitions(k.a, &dx, dy, other.is_none())).iter()
        {
            let factor = v * part.factor;
            for pieces in &dx.pieces[part.x] {
                let Some((first_rest, _)) = pieces.first() else { continue };
                if k.c.n + first_rest.n + part.shortest_y > 4 {
                    continue;
                }
                for &(rest, t) in pieces {
                    if let Some((c, phase)) = wedge(k.c, rest) {
                        if allowed.contains(&c) {
                            *first[part.y].entry(c).or_default() += factor * t * phase;
                        }
                    }
                }
            }
        }
    });
    let mut energy = 0.;
    for (row, pieces) in first.iter().zip(&dy.pieces) {
        for (&c, &amplitude) in row {
            for group in pieces {
                for &(rest, t) in group {
                    if c.n + rest.n > 4 {
                        continue;
                    }
                    if let Some((bra, phase)) = wedge(c, rest) {
                        if let Some(weight) = weights.get(&bra) {
                            energy += weight * phase * t * amplitude;
                        }
                    }
                }
            }
        }
    }
    energy
}

#[cfg(test)]
mod tests {
    use super::super::super::{AxialSpace, Derivatives};
    use super::*;
    use crate::dcb::all_order::{
        outer_core_energy_cutoff, solve_ccsd_core, CoulombSpace, LccsdConfig,
    };
    use crate::dcb::dirac_fock::{DcbConfig, DiracFockAtom};
    use std::time::Instant;

    #[test]
    fn ionic_hessian_matches_unrestricted_wick_commutators_for_distinct_directions() {
        let mut dc = DcbConfig::coulomb_only(11, Some(23), 1);
        dc.l_max = 1;
        dc.r_max = 30.;
        dc.n_spans = 20;
        let df = DiracFockAtom::solve(dc);
        let cfg = LccsdConfig {
            l_max: 1,
            n_virt_per_kappa: 2,
            k_max: 2,
            core_min_energy_au: outer_core_energy_cutoff(&df, 1),
            tol: 1e-13,
            ..Default::default()
        };
        let cs = CoulombSpace::build(&df, &cfg);
        let cc = solve_ccsd_core(&cs, &cfg);
        let ax = AxialSpace::new(&cs, &cc).unwrap();
        let n = ax.n_core_amplitudes();
        let x: Vec<_> = (0..n).map(|i| 0.01 * (1.731 * i as f64).sin()).collect();
        let y: Vec<_> = (0..n).map(|i| 0.02 * (0.473 * i as f64).cos()).collect();
        let lambda: Vec<_> = (0..n).map(|i| 0.07 * (0.827 * i as f64).cos()).collect();
        for (a, b) in [(&x, &y), (&y, &x), (&x, &x)] {
            let start = Instant::now();
            // Construct the full generic nested commutator and read its reference column.
            let generic = ax.ddh(a, b).core;
            let expected = generic[(0, 0)]
                + lambda.iter().enumerate().map(|(i, l)| l * generic[(i + 1, 0)]).sum::<f64>();
            let dense_time = start.elapsed();
            let nspin = ax.orbitals().len();
            let start = Instant::now();
            let dx = ax.basis.direction(nspin, a);
            let dy = ax.basis.direction(nspin, b);
            let first = super::super::commutator(&ax.hbar, &dx);
            let original = ax.basis.derivative_expectations(&first, &dy, &lambda, None).0;
            let generic_time = start.elapsed();
            let start = Instant::now();
            let response = core_hessian(&ax.hbar, &ax.basis.core, a, b, &lambda);
            let focused_time = start.elapsed();
            eprintln!("Na ionic Hessian n={n}: full nested {dense_time:?}, original contracted {generic_time:?}, core-only {focused_time:?}, |difference|={:.3e}",(response-expected).abs());
            assert!(expected.abs() > 1e-7);
            assert!((response - expected).abs() < 1e-11 && (response - original).abs() < 1e-11);
        }
    }
}
