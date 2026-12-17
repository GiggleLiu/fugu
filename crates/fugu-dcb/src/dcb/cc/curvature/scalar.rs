//! The scalar vertices in the triples contraction. Write A,B for the lines
//! from the odd double into the even double and single, and C,D for the
//! corresponding lines from the odd single. The four tensors then have
//! indices X[A,B], Y[C,D], L[A,C], F[B,D].

use super::panels::{
    assemble, index, split, trace, Angular, Axes, Coupling, Pair, Scatter, Source,
};
use super::{hat, Racah, Sector};

struct Inputs<'a, 's> {
    even: &'a Sector<'s>,
    odd: &'a Sector<'s>,
    lambda: &'a [f64],
    angular: Angular<'a>,
}

impl Inputs<'_, '_> {
    fn contraction(&self, p: usize, h: usize, r: &mut Racah, batch: &mut super::Batch<'_>) {
        let j = self.angular.j;
        let mut e_axis = Axes::new(); // B and C have the same kinds of lines.
        let mut d_axis = Axes::new();
        let mut singles = Vec::new();
        for (sector, k) in [(self.even, 0), (self.odd, 2)] {
            for (n, s) in sector.basis.singles.iter().enumerate() {
                let values = if k == 0 {
                    [self.lambda[n], hat(j[s.i]) * sector.hbar.f(s.i, s.a)]
                } else {
                    [0., 0.]
                };
                if k == 0 && values == [0., 0.] {
                    continue;
                }
                let legs = |id, take| {
                    let one = Pair::single(id, j[id]);
                    if take == 1 {
                        (one, Pair::VAC)
                    } else {
                        (Pair::VAC, one)
                    }
                };
                let c = Coupling { p: legs(s.a, p), h: legs(s.i, h), jp: j[s.a], jh: j[s.i], k };
                c.for_each(|left, a, right, b| {
                    let weight = c.factor(a, b, r);
                    if weight != 0. {
                        let l = self.angular.block(left, a);
                        let d = self.angular.block(right, b);
                        singles.push(Scatter {
                            blocks: (l, d),
                            row: index(&mut e_axis, l, left),
                            col: index(&mut d_axis, d, right),
                            values: if k == 0 {
                                Source::Fixed(values.map(|v| weight * v))
                            } else {
                                Source::Response(n, weight)
                            },
                        });
                    }
                });
            }
        }
        let singles = assemble(singles, &e_axis, &d_axis);
        let mut a_axis = Axes::new();
        let mut doubles = Vec::new();
        for (sector, k) in [(self.even, 0), (self.odd, 2)] {
            let offset = sector.basis.singles.len();
            for (m, d) in sector.basis.doubles.iter().enumerate() {
                let n = offset + m;
                let jp = 2 * d.jp as i32;
                let jh = 2 * d.jh as i32;
                let values = if k == 0 {
                    [self.lambda[n], hat(jp) * sector.hbar.ladders.oovv(d.jp, d.i, d.j, d.a, d.b)]
                } else {
                    [0., 0.]
                };
                if k == 0 && values == [0., 0.] {
                    continue;
                }
                let particles = split(j, d.a, d.b, d.jp, 2 - p);
                let holes = split(j, d.i, d.j, d.jh, 2 - h);
                for &(pl, pr, wp) in &particles {
                    for &(hl, hr, wh) in &holes {
                        let c = Coupling { p: (pl, pr), h: (hl, hr), jp, jh, k };
                        c.for_each(|left, a, right, b| {
                            let u = self.angular.block(left, a);
                            let v = self.angular.block(right, b);
                            // Both scalar tensors require equality of their two block keys.
                            if !e_axis.contains_key(&u)
                                || (k == 2 && !singles.response.contains_key(&(u, v)))
                            {
                                return;
                            }
                            let Some(col) = e_axis.get(&v).and_then(|axis| axis.get(&right)) else {
                                return;
                            };
                            let weight = wp * wh * c.factor(a, b, r);
                            if weight != 0. {
                                doubles.push(Scatter {
                                    blocks: (u, v),
                                    row: index(&mut a_axis, u, left),
                                    col: *col,
                                    values: if k == 0 {
                                        Source::Fixed(values.map(|v| weight * v))
                                    } else {
                                        Source::Response(n, weight)
                                    },
                                });
                            }
                        });
                    }
                }
            }
        }
        let doubles = assemble(doubles, &a_axis, &e_axis);
        let sign = if (p + h).is_multiple_of(2) { 1. } else { -1. };
        for (&(a, b), x) in &doubles.response {
            if a.1 == b.1 {
                continue;
            }
            let (Some(l), Some(y), Some(f)) = (
                doubles.fixed.get(&(a, a)),
                singles.response.get(&(a, b)),
                singles.fixed.get(&(b, b)),
            ) else {
                continue;
            };
            // The two scalar CGs reverse A and B in the second rank-one
            // tensor. Its q=0 reversal phase leaves -1/(hat(a) hat(b)).
            let angular = -1. / (hat(a.0) * hat(b.0));
            let [i, j] = batch.product.right();
            batch.add(|input| {
                let x = x.fill(input);
                let y = y.fill(input);
                let value = trace(&x[0], &y[i], &l[0], &f[1])
                    + trace(&x[1], &y[j], &l[0], &f[1])
                    + trace(&x[0], &y[i], &l[1], &f[0])
                    + trace(&x[1], &y[j], &l[1], &f[0]);
                sign * angular * value
            });
        }
    }
}

pub(super) fn evaluate(
    even: &Sector<'_>,
    odd: &Sector<'_>,
    lambda: &[f64],
    batch: &mut super::Batch<'_>,
    r: &mut Racah,
) {
    let orbs = &even.space().orbs;
    let j: Vec<_> = orbs.iter().map(|o| (2. * o.j) as i32).collect();
    let parity: Vec<_> = orbs.iter().map(|o| (o.l % 2) as u8).collect();
    let inputs = Inputs { even, odd, lambda, angular: Angular { j: &j, parity: &parity } };
    // p,h count the particle and hole lines from the odd double to the even
    // single. At (0,0) the even and odd singles overlap directly and vanish.
    for (p, h) in [(1, 1), (1, 0), (0, 1)] {
        inputs.contraction(p, h, r, batch);
    }
}
