//! Factor ⟨Λ₂ ∧ g | X₂ ∧ Y₂⟩ by grouping the lines that run from each
//! response tensor into Λ₂. Four connected exchange patterns survive parity.

use super::panels::*;
use super::{hat, sign_twice, Batch, Racah, Sector};

pub(super) fn evaluate(
    even: &Sector<'_>,
    odd: &Sector<'_>,
    lambda: &[f64],
    batch: &mut Batch<'_>,
    r: &mut Racah,
) {
    let cs = even.space();
    let j = cs.orbs.iter().map(|o| (2. * o.j) as i32).collect::<Vec<_>>();
    let parity = cs.orbs.iter().map(|o| (o.l % 2) as u8).collect::<Vec<_>>();
    let angular = Angular { j: &j, parity: &parity };
    for (h, p, w) in [(1, 0, -2.0), (0, 1, -2.0), (2, 0, 2.0), (1, 1, 1.0)] {
        let mut rows = Axes::new();
        let mut cols = Axes::new();
        let mut entries = Vec::new();
        for (sector, k) in [(even, 0), (odd, 2)] {
            let offset = sector.basis.singles.len();
            for (m, d) in sector.basis.doubles.iter().enumerate() {
                let n = offset + m;
                let jp = 2 * d.jp as i32;
                let jh = 2 * d.jh as i32;
                let fixed = if k == 0 {
                    let g = hat(jp) * even.hbar.ladders.oovv(d.jp, d.i, d.j, d.a, d.b);
                    if g == 0. && lambda[n] == 0. {
                        continue;
                    }
                    Some([lambda[n], g])
                } else {
                    None
                };
                let holes = split(&j, d.i, d.j, d.jh, h);
                for (pl, pr, sp) in split(&j, d.a, d.b, d.jp, p) {
                    for &(hl, hr, sh) in &holes {
                        let c = Coupling { p: (pl, pr), h: (hl, hr), jp, jh, k };
                        c.for_each(|left, a, right, b| {
                            let factor = sp * sh * c.factor(a, b, r);
                            if factor == 0. {
                                return;
                            }
                            let u = angular.block(left, a);
                            let v = angular.block(right, b);
                            entries.push(Scatter {
                                blocks: (u, v),
                                row: index(&mut rows, u, left),
                                col: index(&mut cols, v, right),
                                values: match fixed {
                                    Some(vals) => Source::Fixed(vals.map(|f| factor * f)),
                                    None => Source::Response(n, factor),
                                },
                            });
                        });
                    }
                }
            }
        }
        let panels = assemble(entries, &rows, &cols);
        for (&(a, b), x) in &panels.response {
            let (Some(y), Some(l), Some(g)) = (
                panels.response.get(&(b, a)),
                panels.fixed.get(&(a, a)),
                panels.fixed.get(&(b, b)),
            ) else {
                continue;
            };
            // Orthogonality of the rank-one tensors leaves a scalar angular
            // trace including time reversal on the two scalar panels.
            let weight = 0.5 * w * sign_twice(a.0 - b.0) / (hat(a.0) * hat(b.0));
            let [i, j] = batch.product.right();
            batch.add(|input| {
                let x = x.fill(input);
                let y = y.fill(input);
                weight
                    * (exchange_trace(&x[0], &y[i], &l[0], &g[1])
                        + exchange_trace(&x[1], &y[j], &l[0], &g[1]))
            });
        }
    }
}
