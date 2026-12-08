//! The quadruple term of the static CCSD curvature, <Lambda₂ ∧ g | X₂ ∧ X₂>.

pub(super) mod triples;
use std::collections::BTreeMap;

use super::action::SpinIntegrals;
use super::basis::{Excitation, SpinBasis};
use crate::dcb::all_order::CoulombSpace;
use crate::linalg::{matmul_tr_a, matmul_tr_b};
use colmat::Mat;

#[derive(Clone, Copy)]
struct Entry {
    h: [usize; 2],
    p: [usize; 2],
    x: f64,
    l: f64,
    g: f64,
}
type Symmetry = (i32, usize);

fn pair(i: usize, j: usize) -> usize {
    j * (j - 1) / 2 + i
}
// A group with two like slots stores an unordered pair; a group with one
// slot takes either member with the sign needed to restore canonical order.
fn split([i, j]: [usize; 2], k: usize) -> ([(usize, usize, f64); 2], usize) {
    let empty = (0, 0, 0.0);
    match k {
        0 => ([(0, pair(i, j), 1.0), empty], 1),
        1 => ([(i, j, 1.0), (j, i, -1.0)], 2),
        2 => ([(pair(i, j), 0, 1.0), empty], 1),
        _ => unreachable!(),
    }
}
fn labels(spins: &[Symmetry], slots: usize) -> Vec<Symmetry> {
    match slots {
        0 => vec![(0, 0)],
        1 => spins.to_vec(),
        2 => (0..spins.len())
            .flat_map(|j| (0..j).map(move |i| (spins[i].0 + spins[j].0, spins[i].1 ^ spins[j].1)))
            .collect(),
        _ => unreachable!(),
    }
}
struct Layout {
    indices: Vec<(Symmetry, usize)>,
    sizes: BTreeMap<i32, [usize; 2]>,
    np: usize,
}
impl Layout {
    fn new(holes: &[Symmetry], particles: &[Symmetry], nh: usize, np: usize) -> Self {
        let h = labels(holes, nh);
        let p = labels(particles, np);
        let mut sizes = BTreeMap::<i32, [usize; 2]>::new();
        let mut indices = Vec::with_capacity(h.len() * p.len());
        for &(mh, ph) in &h {
            for &(mp, pp) in &p {
                let label = (mh - mp, ph ^ pp);
                let n = &mut sizes.entry(label.0).or_default()[label.1];
                indices.push((label, *n));
                *n += 1;
            }
        }
        Self { indices, sizes, np: p.len() }
    }
    fn at(&self, h: usize, p: usize) -> (Symmetry, usize) {
        self.indices[h * self.np + p]
    }
}

struct Block {
    x: Mat<f64>,
    l: Mat<f64>,
    g: Mat<f64>,
}

fn matrix_dot(a: &Mat<f64>, b: &Mat<f64>) -> f64 {
    (0..a.ncols())
        .map(|j| {
            crate::linalg::mat_col_as_slice(a, j)
                .iter()
                .zip(crate::linalg::mat_col_as_slice(b, j))
                .map(|(x, y)| x * y)
                .sum::<f64>()
        })
        .sum()
}

fn contraction(
    occ: &[Symmetry],
    vir: &[Symmetry],
    entries: &[Entry],
    nh: usize,
    np: usize,
    parity: usize,
) -> f64 {
    let row = Layout::new(occ, vir, nh, np);
    let col = Layout::new(occ, vir, 2 - nh, 2 - np);
    let mut blocks = BTreeMap::new();
    for (&m, nr) in &row.sizes {
        let Some(nc) = col.sizes.get(&(-m)) else {
            continue;
        };
        let panels: [Block; 2] = std::array::from_fn(|p| Block {
            x: Mat::zeros(nr[p], nc[p ^ parity]),
            l: Mat::zeros(nr[p], nc[p]),
            g: Mat::zeros(nr[p], nc[p]),
        });
        blocks.insert(m, panels);
    }
    for e in entries {
        let (hs, hcount) = split(e.h, nh);
        let (ps, pcount) = split(e.p, np);
        for &(hi, hj, sh) in &hs[..hcount] {
            for &(pi, pj, sp) in &ps[..pcount] {
                let ((m, p), i) = row.at(hi, pi);
                let ((_, q), j) = col.at(hj, pj);
                let b = &mut blocks.get_mut(&m).unwrap()[p];
                if p ^ q == parity {
                    b.x[(i, j)] = sh * sp * e.x;
                }
                if p == q {
                    b.l[(i, j)] = sh * sp * e.l;
                    b.g[(i, j)] = sh * sp * e.g;
                }
            }
        }
    }
    let mut term = 0.0;
    for b in blocks.values() {
        for p in 0..2 {
            let (a, b) = (&b[p], &b[p ^ parity]);
            if a.x.nrows() == 0 || a.x.ncols() == 0 || b.x.nrows() == 0 || b.x.ncols() == 0 {
                continue;
            }
            // Contract the longer pair of matrix indices first. Both temporaries
            // then occupy at most O(o²v²) entries, even for v much larger than o.
            if a.x.nrows() * b.x.nrows() <= a.x.ncols() * b.x.ncols() {
                term += matrix_dot(&matmul_tr_b(&a.x, &b.g), &matmul_tr_b(&a.l, &b.x));
            } else {
                term += matrix_dot(&matmul_tr_a(&a.l, &a.x), &matmul_tr_a(&b.x, &b.g));
            }
        }
    }
    term
}

// Split the first X₂'s indices between Lambda and g, taking h holes and p particles
// into Lambda. Then the four tensors have matrix indices X[I,J] X[L,K] Lambda[I,K]
// g[L,J]. Sorting the two exterior products contributes (-1)^(h+p). Exchanging
// the two X tensors pairs (h,p) with (2-h,2-p), leaving five distinct contractions.
fn factored(occ: &[Symmetry], vir: &[Symmetry], entries: &[Entry], parity: usize) -> f64 {
    let disconnected = 2.0
        * entries.iter().map(|e| e.x * e.l).sum::<f64>()
        * entries.iter().map(|e| e.x * e.g).sum::<f64>();
    disconnected
        + [(1, 0, -2.0), (0, 1, -2.0), (2, 0, 2.0), (1, 1, 1.0)]
            .into_iter()
            .map(|(h, p, w)| w * contraction(occ, vir, entries, h, p, parity))
            .sum::<f64>()
}

// X₂ is odd under parity. Λ₂ and g are even. All three conserve M, so
// odd entries can be scattered directly and only even pairs need g evaluation.
fn dipole_entries(
    occ: &[Symmetry],
    vir: &[Symmetry],
    x2: &[(Excitation, f64)],
    lambda2: &[(Excitation, f64)],
    integral: impl Fn(usize, usize, usize, usize) -> f64,
) -> Vec<Entry> {
    let mut particles = BTreeMap::<Symmetry, Vec<[usize; 2]>>::new();
    for (b, &(mb, pb)) in vir.iter().enumerate() {
        for (a, &(ma, pa)) in vir[..b].iter().enumerate() {
            particles.entry((ma + mb, pa ^ pb)).or_default().push([a, b]);
        }
    }
    let even_slots =
        labels(occ, 2).iter().map(|key| particles.get(key).map_or(0, Vec::len)).sum::<usize>();
    let mut entries = Vec::with_capacity(x2.len() + even_slots);
    for &(ex, x) in x2 {
        if let Excitation::Double { i, j, a, b } = ex {
            if x != 0.0 {
                entries.push(Entry { h: [i, j], p: [a, b], x, l: 0.0, g: 0.0 });
            }
        }
    }
    let pairs = |n: usize| n * (n - 1) / 2;
    let mut lambda_by_hole = vec![Vec::new(); pairs(occ.len())];
    for &(ex, l) in lambda2 {
        if let Excitation::Double { i, j, a, b } = ex {
            lambda_by_hole[pair(i, j)].push((pair(a, b), l));
        }
    }
    // Reuse a single particle-pair row for Λ. The canonical (j,i,b,a)
    // traversal fixes the output order independently of Λ's input order.
    let mut lambda = vec![0.0; pairs(vir.len())];
    for (j, &(mj, pj)) in occ.iter().enumerate() {
        for (i, &(mi, pi)) in occ[..j].iter().enumerate() {
            let Some(allowed) = particles.get(&(mi + mj, pi ^ pj)) else {
                continue;
            };
            let row = &lambda_by_hole[pair(i, j)];
            for &(slot, l) in row {
                lambda[slot] = l;
            }
            for &[a, b] in allowed {
                let g = integral(i, j, a, b);
                let l = lambda[pair(a, b)];
                if l != 0.0 || g != 0.0 {
                    entries.push(Entry { h: [i, j], p: [a, b], x: 0.0, l, g });
                }
            }
            for &(slot, _) in row {
                lambda[slot] = 0.0;
            }
        }
    }
    entries
}

pub(super) fn quadruples(
    cs: &CoulombSpace,
    spin: &SpinBasis,
    x2: &[(Excitation, f64)],
    lambda2: &[(Excitation, f64)],
    g: &SpinIntegrals<'_>,
) -> f64 {
    let no = spin.occ.len();
    if no.min(spin.vir.len()) < 4 {
        return 0.0;
    }
    let labels = |s: &super::basis::SpinOrb| (s.m2, cs.orbs[s.orb].l % 2);
    let occ = spin.occ.iter().map(labels).collect::<Vec<_>>();
    let vir = spin.vir.iter().map(labels).collect::<Vec<_>>();
    let entries =
        dipole_entries(&occ, &vir, x2, lambda2, |i, j, a, b| g.dressed(i, j, no + a, no + b));
    factored(&occ, &vir, &entries, 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Build the exterior products directly as four-hole and four-particle bitmasks.
    // Coincident slots vanish by the Pauli principle. The remaining sign sorts both lists.
    fn literal(entries: &[Entry]) -> f64 {
        let mut projected = BTreeMap::<(u32, u32), [f64; 2]>::new();
        let inversions = |left: u32, right: u32| -> u32 {
            (0..32)
                .filter(|&k| (left >> k) & 1 != 0)
                .map(|k| (right & ((1u32 << k) - 1)).count_ones())
                .sum()
        };
        for a in entries {
            for b in entries {
                let mask = |p: [usize; 2]| (1u32 << p[0]) | (1u32 << p[1]);
                let (h, k, p, q) = (mask(a.h), mask(b.h), mask(a.p), mask(b.p));
                if h & k != 0 || p & q != 0 {
                    continue;
                }
                let sign = if (inversions(h, k) + inversions(p, q)).is_multiple_of(2) {
                    1.0
                } else {
                    -1.0
                };
                let accum = projected.entry((h | k, p | q)).or_default();
                accum[0] += sign * a.x * b.x;
                accum[1] += sign * a.l * b.g;
            }
        }
        projected.values().map(|v| v[0] * v[1]).sum()
    }

    #[test]
    fn factored_quadruples_match_four_hole_four_particle_exterior_products() {
        let holes = [(-1, 0), (1, 0), (-1, 1), (1, 1), (-1, 0)];
        let particles = [(-1, 1), (1, 1), (-1, 0), (1, 0), (-1, 1), (1, 0)];
        for parity in [0, 1] {
            let mut entries = Vec::new();
            for i in 0..holes.len() {
                for j in i + 1..holes.len() {
                    for a in 0..particles.len() {
                        for b in a + 1..particles.len() {
                            if holes[i].0 + holes[j].0 != particles[a].0 + particles[b].0 {
                                continue;
                            }
                            let odd = holes[i].1 ^ holes[j].1 ^ particles[a].1 ^ particles[b].1;
                            let k = (i + 5 * j + 11 * a + 13 * b) as f64;
                            entries.push(Entry {
                                h: [i, j],
                                p: [a, b],
                                x: if odd == parity { (1.3 * k).cos() } else { 0.0 },
                                l: if odd == 0 { (2.1 * k).sin() } else { 0.0 },
                                g: if odd == 0 { (0.8 * k).sin() } else { 0.0 },
                            });
                        }
                    }
                }
            }
            let exact = literal(&entries);
            if parity == 1 {
                let mut x = Vec::new();
                let mut l = Vec::new();
                let mut even = BTreeMap::new();
                for e in &entries {
                    let ([i, j], [a, b]) = (e.h, e.p);
                    let op = Excitation::Double { i, j, a, b };
                    if e.x != 0.0 {
                        x.push((op, e.x));
                    }
                    if e.l != 0.0 {
                        l.push((op, e.l));
                    }
                    if holes[i].1 ^ holes[j].1 == particles[a].1 ^ particles[b].1 {
                        even.insert((i, j, a, b), e.g);
                    }
                }
                l.reverse();
                entries =
                    dipole_entries(&holes, &particles, &x, &l, |i, j, a, b| even[&(i, j, a, b)]);
            }
            assert!(exact.abs() > 1e-4);
            let value = factored(&holes, &particles, &entries, parity);
            assert!(
                (value - exact).abs() < 1e-11,
                "parity={parity}: trace {value}, exterior product {exact}"
            );
        }
    }
}
