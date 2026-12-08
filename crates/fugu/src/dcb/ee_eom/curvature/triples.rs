//! Particle and hole substitutions between <Lambda2| and X1 X2|0>. Contracting
//! the two-index X1 first removes the seventh free orbital sum of a direct
//! triple-determinant loop.

use super::super::action::SpinIntegrals;
use super::super::basis::{Excitation, SpinBasis};
use crate::dcb::all_order::CoulombSpace;
use std::collections::HashMap;

#[derive(Clone, Copy)]
struct Element([usize; 4], f64);

fn vectors(items: &[(Excitation, f64)], swap: bool) -> Vec<Element> {
    let mut entries = Vec::new();
    for &(ex, v) in items {
        match ex {
            Excitation::Single { i, a } => {
                let (i, a) = if swap { (a, i) } else { (i, a) };
                entries.push(Element([i, a, 0, 0], v));
            }
            Excitation::Double { i, j, a, b } => {
                let ([i, j], [a, b]) = if swap { ([a, b], [i, j]) } else { ([i, j], [a, b]) };
                for (k, l, sh) in [(i, j, 1.0), (j, i, -1.0)] {
                    entries.push(Element([k, l, a, b], sh * v));
                    entries.push(Element([k, l, b, a], -sh * v));
                }
            }
        }
    }
    entries
}

// Contract X_{ijk}^{abc} g_{id,ab} Lambda_{jk}^{dc} / 4 with
// X_{ijk}^{abc}=A(ijk) A(abc) X_i^a X_{jk}^{bc}. The pair jk in Lambda and
// pair ab in g are antisymmetric. This leaves four inequivalent assignments
// of the single's hole and particle slots, with multiplicities 1,2,2,4.
fn substituted(
    singles: &[Element],
    doubles: &[Element],
    lambda: &[Element],
    holes: &[(i32, usize)],
    particles: &[(i32, usize)],
    integral: impl Fn(usize, usize, usize, usize) -> f64,
) -> f64 {
    let (nh, np) = (holes.len(), particles.len());
    let mut x = vec![0.0; nh * np];
    let mut x_by_a = vec![Vec::new(); np];
    for &Element([i, a, _, _], w) in singles {
        x[i * np + a] = w;
        x_by_a[a].push((i, w));
    }
    let mut t_by_ab = HashMap::<(usize, usize), Vec<(usize, usize, f64)>>::new();
    let mut t_by_ikc = HashMap::<(usize, usize, usize), Vec<(usize, f64)>>::new();
    for &Element([i, k, b, c], t) in doubles {
        t_by_ab.entry((b, c)).or_default().push((i, k, t));
        t_by_ikc.entry((i, k, c)).or_default().push((b, t));
    }
    // P2[b,d] = sum_jkc X[jk,bc] Lambda[jk,dc].
    // P3[k,d] = sum_jc X[j,c] Lambda[jk,dc].
    let mut p2 = vec![0.0; np * np];
    let mut p3 = vec![0.0; nh * np];
    let mut lambda_by_d = vec![Vec::new(); np];
    for &Element([j, k, d, c], l) in lambda {
        lambda_by_d[d].push((j, k, c, l));
        p3[k * np + d] += x[j * np + c] * l;
        if let Some(entries) = t_by_ikc.get(&(j, k, c)) {
            for &(b, t) in entries {
                p2[b * np + d] += t * l;
            }
        }
    }
    let mut pairs = HashMap::<(i32, usize), Vec<(usize, usize)>>::new();
    for (a, &(ma, pa)) in particles.iter().enumerate() {
        for (b, &(mb, pb)) in particles.iter().enumerate().skip(a + 1) {
            pairs.entry((ma + mb, pa ^ pb)).or_default().push((a, b));
        }
    }
    let mut p1 = vec![0.0; nh * nh];
    let mut p4 = vec![0.0; nh * np];
    let mut total = 0.0;
    for (i, &(mi, pi)) in holes.iter().enumerate() {
        for (d, &(md, pd)) in particles.iter().enumerate() {
            let Some(candidates) = pairs.get(&(mi + md, pi ^ pd)) else {
                continue;
            };
            // At fixed (i,d), P1[j,k] = sum_c X[i,c] Lambda[jk,dc],
            // P4[j,b] = sum_kc X[ik,bc] Lambda[jk,dc]. Reuse both arrays.
            p1.fill(0.0);
            p4.fill(0.0);
            for &(j, k, c, l) in &lambda_by_d[d] {
                p1[j * nh + k] += x[i * np + c] * l;
                if let Some(entries) = t_by_ikc.get(&(i, k, c)) {
                    for &(b, t) in entries {
                        p4[j * np + b] += t * l;
                    }
                }
            }
            for &(a, b) in candidates {
                let g = integral(i, d, a, b);
                if g == 0.0 {
                    continue;
                }
                for (a, b, sgn) in [(a, b, 1.0), (b, a, -1.0)] {
                    let mut term = 2.0 * x[i * np + a] * p2[b * np + d];
                    if let Some(entries) = t_by_ab.get(&(a, b)) {
                        for &(j, k, t) in entries {
                            term += t * p1[j * nh + k];
                            if j == i {
                                term -= 2.0 * t * p3[k * np + d];
                            }
                        }
                    }
                    for &(j, w) in &x_by_a[a] {
                        term -= 4.0 * w * p4[j * np + b];
                    }
                    total += sgn * g * term;
                }
            }
        }
    }
    0.25 * total
}

// <y1 ∧ y2 | x1 ∧ x2>. Choosing the hole and particle slots of x1
// from x_{ijk}^{abc} leaves the four overlap patterns below.
fn singles_doubles_overlap(
    x: &[Element],
    t: &[Element],
    y: &[Element],
    u: &[Element],
    nh: usize,
    np: usize,
) -> f64 {
    let mut x1 = vec![0.0; nh * np];
    let mut y1 = vec![0.0; nh * np];
    let mut ph = vec![0.0; np * np];
    let mut pp = vec![0.0; nh * nh];
    for &Element([j, b, _, _], v) in x {
        x1[j * np + b] = v;
    }
    let mut xy = 0.0;
    for &Element([i, a, _, _], v) in y {
        y1[i * np + a] = v;
        xy += x1[i * np + a] * v;
        for b in 0..np {
            ph[b * np + a] += x1[i * np + b] * v;
        }
        for j in 0..nh {
            pp[i * nh + j] += x1[j * np + a] * v;
        }
    }
    let mut t_by_jkc = HashMap::<(usize, usize, usize), Vec<(usize, f64)>>::new();
    let mut t_by_kbc = HashMap::<(usize, usize, usize), Vec<(usize, f64)>>::new();
    let mut yt = vec![0.0; nh * np];
    for &Element([j, k, b, c], v) in t {
        t_by_jkc.entry((j, k, c)).or_default().push((b, v));
        t_by_kbc.entry((k, b, c)).or_default().push((j, v));
        yt[k * np + c] += y1[j * np + b] * v;
    }
    let mut sum = 0.0;
    for &Element([j, k, b, c], v) in u {
        let mut term = 4.0 * x1[j * np + b] * yt[k * np + c];
        if let Some(ts) = t_by_jkc.get(&(j, k, c)) {
            for &(a, t) in ts {
                term -= 2.0 * ph[b * np + a] * t;
                if a == b {
                    term += xy * t;
                }
            }
        }
        if let Some(ts) = t_by_kbc.get(&(k, b, c)) {
            for &(i, t) in ts {
                term -= 2.0 * pp[i * nh + j] * t;
            }
        }
        sum += v * term;
    }
    0.25 * sum
}

/// Contribution of Fov with Lambda₂ and g_ijab with Lambda₁ to
/// <Lambda|Hbar (2 X₁ X₂)|0>.
pub(in crate::dcb::ee_eom) fn removals(
    fov: &colmat::Mat<f64>,
    singles: &[(Excitation, f64)],
    doubles: &[(Excitation, f64)],
    lambda1: &[(Excitation, f64)],
    lambda2: &[(Excitation, f64)],
    ints: &SpinIntegrals<'_>,
) -> f64 {
    let (no, nv) = (fov.nrows(), fov.ncols());
    if no.min(nv) < 3 {
        return 0.0;
    }
    let mut f = Vec::new();
    let mut g = Vec::new();
    for i in 0..no {
        for a in 0..nv {
            if fov[(i, a)] != 0.0 {
                f.push(Element([i, a, 0, 0], fov[(i, a)]));
            }
            for j in i + 1..no {
                for b in a + 1..nv {
                    let v = ints.dressed(i, j, no + a, no + b);
                    if v != 0.0 {
                        g.push((Excitation::Double { i, j, a, b }, v));
                    }
                }
            }
        }
    }
    let x = vectors(singles, false);
    let t = vectors(doubles, false);
    2.0 * (singles_doubles_overlap(&x, &t, &f, &vectors(lambda2, false), no, nv)
        + singles_doubles_overlap(&x, &t, &vectors(lambda1, false), &vectors(&g, false), no, nv))
}

/// The complete Lambda₂ contraction with PP and HH substitutions on 2 X₁ X₂.
/// Single line removal (Fov) and two-line removal (g with Lambda₁) are separate.
pub(in crate::dcb::ee_eom) fn substitutions(
    cs: &CoulombSpace,
    spin: &SpinBasis,
    singles: &[(Excitation, f64)],
    doubles: &[(Excitation, f64)],
    lambda2: &[(Excitation, f64)],
    ints: &SpinIntegrals<'_>,
) -> f64 {
    let (no, nv) = (spin.occ.len(), spin.vir.len());
    if no.min(nv) < 3 {
        return 0.0;
    }
    let label = |s: &super::super::basis::SpinOrb| (s.m2, cs.orbs[s.orb].l % 2);
    let occ = spin.occ.iter().map(label).collect::<Vec<_>>();
    let vir = spin.vir.iter().map(label).collect::<Vec<_>>();
    let mut total = 0.0;
    for swapped in [false, true] {
        let (holes, particles) = if swapped { (&vir, &occ) } else { (&occ, &vir) };
        total += substituted(
            &vectors(singles, swapped),
            &vectors(doubles, swapped),
            &vectors(lambda2, swapped),
            holes,
            particles,
            |i, d, a, b| {
                if swapped {
                    -ints.dressed(a, b, no + i, d)
                } else {
                    ints.dressed(i, no + d, no + a, no + b)
                }
            },
        );
    }
    2.0 * total
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn particle_and_hole_substitutions_match_antisymmetrized_triplets() {
        let (nh, np) = (4, 5);
        let mut s = Vec::new();
        let mut t = Vec::new();
        let mut l = Vec::new();

        let x = |i: usize, a: usize| ((i * 17 + a * 3 + 1) as f64).cos();
        let pair = |x: usize, y: usize| {
            (
                x.max(y) * (x.max(y) - 1) / 2 + x.min(y),
                if x < y {
                    1.0
                } else if x == y {
                    0.0
                } else {
                    -1.0
                },
            )
        };
        let dbl = |i: usize, j: usize, a: usize, b: usize, p: f64| {
            if i == j || a == b {
                return 0.0;
            }
            let (h, sh) = pair(i, j);
            let (v, sv) = pair(a, b);
            sh * sv * ((2 * h + 13 * v + 1) as f64 * p).sin()
        };
        let v = |i: usize, d: usize, a: usize, b: usize| {
            if a == b {
                return 0.0;
            }
            let (k, z) = pair(a, b);
            z * ((3 * i + 7 * d + 17 * k + 1) as f64).cos()
        };
        for i in 0..nh {
            for a in 0..np {
                s.push(Element([i, a, 0, 0], x(i, a)));
                for j in 0..nh {
                    for b in 0..np {
                        t.push(Element([i, j, a, b], dbl(i, j, a, b, 0.7)));
                        l.push(Element([i, j, a, b], dbl(i, j, a, b, 1.3)));
                    }
                }
            }
        }
        let mut exact = 0.0;
        let mut removal = 0.0;
        for i in 0..nh {
            for j in 0..nh {
                for k in 0..nh {
                    let h = [i, j, k];
                    for a in 0..np {
                        for b in 0..np {
                            for c in 0..np {
                                let p = [a, b, c];
                                let mut triple = 0.0;
                                // Cyclic permutations have positive sign. Both exterior products
                                // vanish automatically for repeated holes or particles.
                                for u in 0..3 {
                                    for w in 0..3 {
                                        triple += x(h[u], p[w])
                                            * dbl(
                                                h[(u + 1) % 3],
                                                h[(u + 2) % 3],
                                                p[(w + 1) % 3],
                                                p[(w + 2) % 3],
                                                0.7,
                                            );
                                    }
                                }
                                removal += 0.25 * triple * x(i, a) * dbl(j, k, b, c, 1.3);
                                for d in 0..np {
                                    exact += 0.25 * triple * v(i, d, a, b) * dbl(j, k, d, c, 1.3);
                                }
                            }
                        }
                    }
                }
            }
        }
        let factor = singles_doubles_overlap(&s, &t, &s, &l, nh, np);
        assert!((factor - removal).abs() < 1e-11, "literal {removal:.12e}, removals {factor:.12e}");
        assert!(exact.abs() > 1e-3);
        let result = substituted(&s, &t, &l, &vec![(0, 0); nh], &vec![(0, 0); np], v);
        assert!((result - exact).abs() < 1e-11, "literal {exact:.12e}, contractions {result:.12e}");
    }
}
