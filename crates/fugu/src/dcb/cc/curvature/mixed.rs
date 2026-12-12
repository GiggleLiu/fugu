//! Insert a singlet identity on the internal orbital joining Λ₂ and g.
//! The odd single with this identity has four legs. Across each of the
//! four exchange cuts the network is a trace of four radial panels.
use super::panels::*;
use super::{hat, sign_twice, Racah, Sector};
use crate::dcb::cc::tensor::pair_norm;
use crate::linalg::{frobenius_dot, matmul_tr_a, matmul_tr_b};
use colmat::Mat;
use std::sync::OnceLock;

struct Interaction {
    rows: Axes,
    cols: Axes,
    panels: Panels,
}

/// The mixed interaction panels depend on the reference and the active
/// radial axes. Reuse their recoupling across a frequency sweep.
#[derive(Default)]
pub(in crate::dcb::cc) struct InteractionCache([OnceLock<Interaction>; 8]);

struct Cut<'a, 'cs> {
    even: &'a Sector<'cs>,
    odd: &'a Sector<'cs>,
    lambda: &'a [f64],
    x: &'a [f64],
    y: &'a [f64],
    angular: Angular<'a>,
    swapped: bool,
    // Does the respective real leg of the single end on Λ?
    sp: usize,
    sh: usize,
}

fn whole(i: usize, j: usize, rank: i32) -> Pair {
    Pair { ids: [i, j], rank }
}

impl Cut<'_, '_> {
    fn spaces(&self) -> (&[usize], &[usize]) {
        let cs = self.even.space();
        if self.swapped {
            (&cs.core_indices, &cs.virt_indices)
        } else {
            (&cs.virt_indices, &cs.core_indices)
        }
    }

    // Project (single ⊗ singlet_d) onto the W,T axes. Keeping d on both
    // sides enforces the identity exactly, including equivalent orbitals.
    fn singles(&self, r: &mut Racah, w: &mut Axes, t: &mut Axes) -> Panels {
        let j = self.angular.j;
        let mut entries = Vec::new();
        for (n, s) in self.odd.basis.singles.iter().enumerate() {
            let (p, h) = if self.swapped { (s.i, s.a) } else { (s.a, s.i) };
            let v = [self.x[n], self.y[n]];
            if v == [0., 0.] {
                continue;
            }
            let source = if self.swapped { sign_twice(j[p] + j[h] - 2) } else { 1. };
            for &d in self.spaces().0 {
                for jp in ((j[p] - j[d]).abs()..=j[p] + j[d]).step_by(2) {
                    let (pl, pr, ps) = if self.sp == 1 {
                        (Pair::VAC, whole(d, p, jp), sign_twice(j[p] + j[d] - jp))
                    } else {
                        (Pair::single(p, j[p]), Pair::single(d, j[d]), 1.)
                    };
                    let low = (j[h] - j[d]).abs().max((jp - 2).abs());
                    let high = (j[h] + j[d]).min(jp + 2);
                    for jh in (low..=high).step_by(2) {
                        let (hl, hr, hs) = if self.sh == 0 {
                            (whole(h, d, jh), Pair::VAC, 1.)
                        } else {
                            (
                                Pair::single(d, j[d]),
                                Pair::single(h, j[h]),
                                sign_twice(j[h] + j[d] - jh),
                            )
                        };
                        let id = source
                            * ps
                            * hs
                            * hat(j[d])
                            * hat(2)
                            * hat(jp)
                            * hat(jh)
                            * r.nine([j[p], j[h], 2, j[d], j[d], 0, jp, jh, 2]);
                        if id == 0. {
                            continue;
                        }
                        let c = Coupling { p: (pl, pr), h: (hl, hr), jp, jh, k: 2 };
                        c.for_each(|left, a, right, b| {
                            let factor = id * c.factor(a, b, r);
                            if factor == 0. {
                                return;
                            }
                            let u = self.angular.block(left, a);
                            let vblock = self.angular.block(right, b);
                            entries.push(Scatter {
                                blocks: (u, vblock),
                                row: index(w, u, left),
                                col: index(t, vblock, right),
                                values: v.map(|x| x * factor),
                            });
                        });
                    }
                }
            }
        }
        assemble(entries, w, t)
    }

    fn doubles(&self, r: &mut Racah, u: &mut Axes, v: &mut Axes, singles: &Panels) -> Panels {
        let j = self.angular.j;
        let mut entries = Vec::new();
        for (m, d) in self.odd.basis.doubles.iter().enumerate() {
            let n = self.odd.basis.singles.len() + m;
            let values = [self.x[n], self.y[n]];
            if values == [0., 0.] {
                continue;
            }
            let (p, q, jp, h, k, jh) = if self.swapped {
                (d.i, d.j, d.jh, d.a, d.b, d.jp)
            } else {
                (d.a, d.b, d.jp, d.i, d.j, d.jh)
            };
            let phase = if self.swapped { sign_twice(2 * (jp + jh) as i32 - 2) } else { 1. };
            let holes = split(j, h, k, jh, 2 - self.sh);
            for (pl, pr, ps) in split(j, p, q, jp, 1 - self.sp) {
                for &(hl, hr, hs) in &holes {
                    let c = Coupling {
                        p: (pl, pr),
                        h: (hl, hr),
                        jp: 2 * jp as i32,
                        jh: 2 * jh as i32,
                        k: 2,
                    };
                    c.for_each(|left, a, right, b| {
                        let ab = self.angular.block(left, a);
                        let bb = self.angular.block(right, b);
                        if !singles.contains_key(&(bb, ab)) {
                            return;
                        }
                        let f = phase * ps * hs * c.factor(a, b, r);
                        if f != 0. {
                            entries.push(Scatter {
                                blocks: (ab, bb),
                                row: index(u, ab, left),
                                col: index(v, bb, right),
                                values: values.map(|x| x * f),
                            });
                        }
                    });
                }
            }
        }
        assemble(entries, u, v)
    }

    fn scalar_entry(
        &self,
        c: Coupling,
        value: f64,
        axes: (&Axes, &Axes),
        entries: &mut Vec<Scatter>,
        r: &mut Racah,
    ) {
        c.for_each(|left, a, right, b| {
            let key = self.angular.block(left, a);
            if key != self.angular.block(right, b) {
                return;
            }
            let (Some(&row), Some(&col)) = (
                axes.0.get(&key).and_then(|m| m.get(&left)),
                axes.1.get(&key).and_then(|m| m.get(&right)),
            ) else {
                return;
            };
            let f = value * c.factor(a, b, r);
            if f != 0. {
                entries.push(Scatter { blocks: (key, key), row, col, values: [f, 0.] });
            }
        });
    }

    fn lambda(&self, r: &mut Racah, u: &Axes, t: &Axes) -> Panels {
        let j = self.angular.j;
        let mut entries = Vec::new();
        for (b, &amp) in
            self.even.basis.doubles.iter().zip(&self.lambda[self.even.basis.singles.len()..])
        {
            if amp == 0. {
                continue;
            }
            let (p, q, h, k) =
                if self.swapped { (b.i, b.j, b.a, b.b) } else { (b.a, b.b, b.i, b.j) };
            let rank = 2 * b.jp as i32;
            let holes = split(j, h, k, b.jh, 2 - self.sh);
            for (n, (d, c)) in [(p, q), (q, p)].into_iter().enumerate() {
                if n == 1 && d == c {
                    continue;
                }
                let ex = sign_twice(j[d] + j[c] - rank);
                let norm = if n == 0 { 1. / pair_norm(d, c) } else { -ex };
                let (pl, pr, ps) = if self.sp == 1 {
                    (Pair::VAC, whole(d, c, rank), 1.)
                } else {
                    (Pair::single(c, j[c]), Pair::single(d, j[d]), ex)
                };
                for &(hl, hr, hs) in &holes {
                    self.scalar_entry(
                        Coupling { p: (pl, pr), h: (hl, hr), jp: rank, jh: rank, k: 0 },
                        amp * norm * ps * hs,
                        (u, t),
                        &mut entries,
                        r,
                    );
                }
            }
        }
        assemble(entries, u, t)
    }

    fn interaction(&self, r: &mut Racah, w: &Axes, v: &Axes) -> Panels {
        let j = self.angular.j;
        let par = self.angular.parity;
        let (particles, holes) = self.spaces();
        let mut entries = Vec::new();
        for (ai, &a) in particles.iter().enumerate() {
            for &b in &particles[ai..] {
                for &i in holes {
                    for &d in particles {
                        if par[a] ^ par[b] ^ par[i] ^ par[d] != 0 {
                            continue;
                        }
                        let lo = (j[a] - j[b]).abs().max((j[i] - j[d]).abs());
                        let hi = (j[a] + j[b]).min(j[i] + j[d]);
                        for rank in (lo..=hi).step_by(2) {
                            if a == b && rank % 4 != 0 {
                                continue;
                            }
                            let k = (rank / 2) as usize;
                            let g = if self.swapped {
                                self.even.hbar.mixed.g_hh_vo(k, a, b, i, d)
                            } else {
                                self.even.hbar.mixed.g_ov_vv(k, i, d, a, b)
                            };
                            if g == 0. {
                                continue;
                            }
                            let (hl, hr, hs) = if self.sh == 0 {
                                (whole(i, d, rank), Pair::VAC, 1.)
                            } else {
                                (
                                    Pair::single(d, j[d]),
                                    Pair::single(i, j[i]),
                                    sign_twice(j[d] + j[i] - rank),
                                )
                            };
                            for (pl, pr, ps) in split(j, a, b, k, 1 - self.sp) {
                                self.scalar_entry(
                                    Coupling { p: (pl, pr), h: (hl, hr), jp: rank, jh: rank, k: 0 },
                                    hat(rank) * g * ps * hs,
                                    (w, v),
                                    &mut entries,
                                    r,
                                );
                            }
                        }
                    }
                }
            }
        }
        assemble(entries, w, v)
    }

    fn run(&self, r: &mut Racah, cache: Option<&OnceLock<Interaction>>) -> f64 {
        let [mut u, mut v, mut w, mut t] = std::array::from_fn(|_| Axes::new());
        let s = self.singles(r, &mut w, &mut t);
        if s.is_empty() {
            return 0.;
        }
        let d = self.doubles(r, &mut u, &mut v, &s);
        let l = self.lambda(r, &u, &t);
        let cached = cache.map(|cache| {
            cache.get_or_init(|| Interaction {
                rows: w.clone(),
                cols: v.clone(),
                panels: self.interaction(r, &w, &v),
            })
        });
        let owned;
        let g = if let Some(entry) = cached.filter(|entry| entry.rows == w && entry.cols == v) {
            &entry.panels
        } else {
            owned = self.interaction(r, &w, &v);
            &owned
        };
        let mut total = 0.;
        for (&(a, b), d) in &d {
            let (Some(s), Some(l), Some(g)) = (s.get(&(b, a)), l.get(&(a, a)), g.get(&(b, b)))
            else {
                continue;
            };
            let trace = |d: &Mat<f64>, s: &Mat<f64>| {
                if d.nrows() * s.nrows() <= d.ncols() * s.ncols() {
                    frobenius_dot(&matmul_tr_b(d, &g[0]), &matmul_tr_b(&l[0], s))
                } else {
                    frobenius_dot(&matmul_tr_a(&l[0], d), &matmul_tr_a(s, &g[0]))
                }
            };
            let angular = sign_twice(a.0 - b.0) / (hat(a.0) * hat(b.0));
            total += angular * (trace(&d[0], &s[1]) + trace(&d[1], &s[0]));
        }
        if (1 - self.sp + self.sh) % 2 == 1 {
            -total
        } else {
            total
        }
    }
}

pub(super) fn evaluate(
    even: &Sector<'_>,
    odd: &Sector<'_>,
    lambda: &[f64],
    x: &[f64],
    y: &[f64],
    r: &mut Racah,
    cache: Option<&InteractionCache>,
) -> f64 {
    let orbs = &even.space().orbs;
    let j = orbs.iter().map(|o| (2. * o.j) as i32).collect::<Vec<_>>();
    let parity = orbs.iter().map(|o| (o.l % 2) as u8).collect::<Vec<_>>();
    let mut sum = 0.;
    for swapped in [false, true] {
        for sp in 0..=1 {
            for sh in 0..=1 {
                sum += Cut {
                    even,
                    odd,
                    lambda,
                    x,
                    y,
                    angular: Angular { j: &j, parity: &parity },
                    swapped,
                    sp,
                    sh,
                }
                .run(r, cache.map(|cache| &cache.0[usize::from(swapped) * 4 + sp * 2 + sh]));
            }
        }
    }
    sum
}
