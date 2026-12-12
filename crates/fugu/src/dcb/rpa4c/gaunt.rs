//! Radial action of the Gaunt part of the linearized Fock operator.
//! Each current has a PQ and a QP component. The spatial multipole L of
//! the radial Green function can differ from the recoupled tensor rank k.
use super::*;
use crate::dcb::breit::{gaunt_reduced_spinor_ang, spinor_phase_sl};
use crate::dcb::bspline::{j_from_kappa, BSplineGrid};

type Radial<'a> = (&'a [f64], &'a [f64]);

#[derive(Clone, Copy)]
enum Ordering {
    ExchangeX,
    ExchangeY,
    DirectOdd,
}

struct Term {
    order: Ordering,
    spatial: usize,
    left: [f64; 2],
    right: [f64; 2],
}

pub(super) struct Coupling {
    terms: Vec<Term>,
    static_x: Option<RadialSpinorVec>,
}

fn phase(n: i32) -> f64 {
    if n % 2 == 0 {
        1.0
    } else {
        -1.0
    }
}

fn current(a: i32, c: i32, l: usize, k: usize) -> [f64; 2] {
    let ph = spinor_phase_sl(a) * spinor_phase_sl(c);
    [ph * gaunt_reduced_spinor_ang(a, -c, l, k), -ph * gaunt_reduced_spinor_ang(-a, c, l, k)]
}

impl Coupling {
    /// External particle/hole (i,a), source particle/hole (u,b).
    pub(super) fn new(rank: usize, i: i32, a: i32, u: i32, b: i32) -> Self {
        let [ji, ja, ju, jb] = [i, a, u, b].map(j_from_kappa);
        let mut terms = Vec::new();
        for order in [Ordering::ExchangeX, Ordering::ExchangeY, Ordering::DirectOdd] {
            let (c, d, e) = match order {
                Ordering::ExchangeX => (u, b, a),
                Ordering::ExchangeY => (b, u, a),
                Ordering::DirectOdd => (a, u, b),
            };
            let kmax = (ji + j_from_kappa(c)).min(j_from_kappa(d) + j_from_kappa(e)) as usize;
            for k in 0..=kmax {
                let rec = match order {
                    Ordering::ExchangeX => {
                        -phase((ju + jb) as i32 + (k + rank) as i32)
                            * wigner6j(ji, rank as f64, ja, jb, k as f64, ju)
                    }
                    Ordering::ExchangeY => {
                        -phase((k + rank + 1) as i32)
                            * wigner6j(ji, rank as f64, ja, ju, k as f64, jb)
                    }
                    // A time-even electric perturbation induces no static current.
                    // Forward and backward direct currents subtract in the odd block.
                    Ordering::DirectOdd if k == rank => -2.0 / (2 * k + 1) as f64,
                    Ordering::DirectOdd => continue,
                };
                if rec.abs() < 1e-15 {
                    continue;
                }
                for l in k.saturating_sub(1)..=k + 1 {
                    let mut left = current(i, c, l, k);
                    let right = current(d, e, l, k);
                    let sign = if l == k { -1.0 } else { 1.0 };
                    for x in &mut left {
                        *x *= rec * sign;
                    }
                    if left.iter().any(|x| x.abs() > 1e-15) && right.iter().any(|x| x.abs() > 1e-15)
                    {
                        terms.push(Term { order, spatial: l, left, right });
                    }
                }
            }
        }
        Self { terms, static_x: None }
    }

    /// Collapse all X terms into two local radial potentials once per workspace.
    pub(super) fn cache_exchange_x(
        mut self,
        grid: &BSplineGrid,
        a: &DiracSpinor,
        b: &DiracSpinor,
    ) -> Self {
        let n = grid.n_quad();
        let mut x = (vec![0.0; n], vec![0.0; n]);
        self.terms.retain(|t| {
            if !matches!(t.order, Ordering::ExchangeX) {
                return true;
            }
            let f: Vec<_> = (0..n)
                .map(|i| t.right[0] * b.p[i] * a.q[i] + t.right[1] * b.q[i] * a.p[i])
                .collect();
            for (i, y) in grid.coulomb_potential_l(t.spatial, &f).into_iter().enumerate() {
                x.0[i] += t.left[0] * y;
                x.1[i] += t.left[1] * y;
            }
            false
        });
        self.static_x = Some(x);
        self
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn add(
        &self,
        grid: &BSplineGrid,
        a: Radial,
        b: Radial,
        u: Radial,
        odd: bool,
        scale: f64,
        p: &mut [f64],
        q: &mut [f64],
    ) {
        if let Some((xp, xq)) = &self.static_x {
            for i in 0..p.len() {
                p[i] += scale * xp[i] * u.1[i];
                q[i] += scale * xq[i] * u.0[i];
            }
        }
        for t in &self.terms {
            let (outer, bra, ket, s) = match t.order {
                Ordering::ExchangeX => (u, b, a, scale),
                Ordering::ExchangeY => (b, u, a, if odd { -scale } else { scale }),
                Ordering::DirectOdd if odd => (a, u, b, scale),
                Ordering::DirectOdd => continue,
            };
            let f: Vec<_> = (0..p.len())
                .map(|n| t.right[0] * bra.0[n] * ket.1[n] + t.right[1] * bra.1[n] * ket.0[n])
                .collect();
            let pot = grid.coulomb_potential_l(t.spatial, &f);
            for (n, y) in pot.into_iter().enumerate() {
                p[n] += s * t.left[0] * outer.1[n] * y;
                q[n] += s * t.left[1] * outer.0[n] * y;
            }
        }
    }
}

#[cfg(test)]
#[path = "../../unit_tests/dcb/rpa4c/gaunt.rs"]
mod tests;
