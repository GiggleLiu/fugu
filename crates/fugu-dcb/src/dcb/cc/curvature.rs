//! Scalar contraction ⟨Λ|(H̄−E) X²|0⟩ outside the SD space.
//! The two X tensors couple to total rank zero. Antisymmetrization exchanges
//! radial slots on each side. A 9j recouples the exchanged angular momenta
//! before contraction with Λ and the one- or two-electron Hamiltonian.

use super::sector_2p2h::Sector;
mod mixed;
pub(super) use mixed::InteractionCache;
mod panels;
mod quadruples;
#[cfg(test)]
#[path = "../../unit_tests/dcb/cc/curvature/reference.rs"]
mod reference;
mod scalar;
#[cfg(test)]
use super::tensor::{pair_norm, phase};
use anyhow::Result;
use std::collections::HashMap;

fn hat(j2: i32) -> f64 {
    (j2 as f64 + 1.0).sqrt()
}

fn sign_twice(exponent: i32) -> f64 {
    debug_assert_eq!(exponent % 2, 0);
    if (exponent / 2) & 1 == 0 {
        1.0
    } else {
        -1.0
    }
}

#[derive(Default)]
struct Racah {
    nine: HashMap<[i32; 9], f64>,
    #[cfg(test)]
    six: HashMap<[i32; 6], f64>,
}
impl Racah {
    fn nine(&mut self, args: [i32; 9]) -> f64 {
        *self.nine.entry(args).or_insert_with(|| {
            let [a, b, c, d, e, f, g, h, i] = args.map(|v| 0.5 * f64::from(v));
            crate::angular::wigner9j(a, b, c, d, e, f, g, h, i)
        })
    }

    #[cfg(test)]
    fn six(&mut self, args: [i32; 6]) -> f64 {
        *self.six.entry(args).or_insert_with(|| {
            let [a, b, c, d, e, f] = args.map(|v| 0.5 * f64::from(v));
            crate::angular::wigner6j(a, b, c, d, e, f)
        })
    }

    // ((P1 H1)k (P2 H2)k)0 -> ((P1 P2)S (H1 H2)S)0.
    // Both field directions have q=0, giving <1 0 1 0|0 0> = -1/sqrt(3).
    #[cfg(test)]
    fn product(&mut self, pp: [i32; 2], hh: [i32; 2], k: i32, s: i32) -> f64 {
        let component = if k == 0 { 1.0 } else { -1.0 / hat(2) };
        component
            * hat(k).powi(2)
            * hat(s).powi(2)
            * self.nine([pp[0], hh[0], k, pp[1], hh[1], k, s, s, 0])
    }

    /// Recouple ((a b)P c)S to ((a' b')Q c')S for a permutation of the
    /// three radial orbitals. The spectator c' is placed first in the
    /// original pair before the Racah transformation.
    #[cfg(test)]
    fn overlap(&mut self, js: [i32; 3], p: i32, q: i32, s: i32, perm: [usize; 3]) -> f64 {
        let [a, b, c] = perm;
        if c == 2 {
            if p != q {
                return 0.0;
            }
            return if a == 0 { 1.0 } else { sign_twice(js[a] + js[b] - q) };
        }
        let u = 1 - c;
        let mut w = sign_twice(js[c] + js[u] + js[2] + s) * sign_twice(js[c] + q - s);
        if c == 1 {
            w *= sign_twice(js[0] + js[1] - p);
        }
        if a == 2 {
            w *= sign_twice(js[u] + js[2] - q);
        }
        w * hat(p) * hat(q) * self.six([js[c], js[u], p, js[2], s, q])
    }
}

/// The two odd panels can carry either a bilinear response C(x,y),
/// or the real and imaginary parts for C(x,x) + C(y,y).
#[derive(Clone, Copy)]
pub(super) enum Product {
    Cross,
    SumOfSquares,
}

impl Product {
    fn right(self) -> [usize; 2] {
        match self {
            Self::Cross => [1, 0],
            Self::SumOfSquares => [0, 1],
        }
    }
}

pub(super) fn correction(
    even: &Sector<'_>,
    odd: &Sector<'_>,
    lambda: &[f64],
    x: &[f64],
    y: &[f64],
) -> Result<f64> {
    correction_with_cache(even, odd, lambda, [x, y], Product::Cross, None)
}

pub(super) fn correction_with_cache(
    even: &Sector<'_>,
    odd: &Sector<'_>,
    lambda: &[f64],
    [x, y]: [&[f64]; 2],
    product: Product,
    cache: Option<&InteractionCache>,
) -> Result<f64> {
    Ok(corrections(even, odd, lambda, &[[x, y]], product, cache)[0])
}

/// Process one angular cut at a time. All frequencies reuse its recoupling
/// and fixed panels, then the cut can be released before building the next.
struct Batch<'a> {
    inputs: &'a [[&'a [f64]; 2]],
    product: Product,
    sums: Vec<f64>,
}

impl Batch<'_> {
    fn add(&mut self, term: impl Fn([&[f64]; 2]) -> f64 + Sync) {
        // The bilinear kernel sums both orders, B(x,y) + B(y,x).
        // Each diagonal product contributes two identical orders.
        let scale = match self.product {
            Product::Cross => 1.0,
            Product::SumOfSquares => 2.0,
        };
        #[cfg(not(target_arch = "wasm32"))]
        use rayon::prelude::*;
        #[cfg(not(target_arch = "wasm32"))]
        if self.inputs.len() > 1 {
            self.sums.par_iter_mut().zip(self.inputs).for_each(|(sum, &x)| *sum += scale * term(x));
            return;
        }
        for (sum, &x) in self.sums.iter_mut().zip(self.inputs) {
            *sum += scale * term(x);
        }
    }
}

pub(in crate::dcb::cc) fn doubles_quadruples(
    even: &Sector<'_>,
    odd: &Sector<'_>,
    lambda: &[f64],
    x: &[f64],
    y: &[f64],
) -> f64 {
    let cs = even.space();
    let capacity =
        |ids: &[usize]| ids.iter().map(|&i| (2.0 * cs.orbs[i].j + 1.0) as usize).sum::<usize>();
    if capacity(&cs.core_indices).min(capacity(&cs.virt_indices)) < 4 {
        return 0.0;
    }
    let mut batch = Batch { inputs: &[[x, y]], product: Product::Cross, sums: vec![0.0] };
    let mut racah = Racah::default();
    quadruples::evaluate(even, odd, lambda, &mut batch, &mut racah);
    batch.sums[0]
}

pub(super) fn corrections(
    even: &Sector<'_>,
    odd: &Sector<'_>,
    lambda: &[f64],
    inputs: &[[&[f64]; 2]],
    product: Product,
    cache: Option<&InteractionCache>,
) -> Vec<f64> {
    let mut batch = Batch { inputs, product, sums: vec![0.0; inputs.len()] };
    let cs = even.space();
    let capacity =
        |ids: &[usize]| ids.iter().map(|&i| (2.0 * cs.orbs[i].j + 1.0) as usize).sum::<usize>();
    let maxrank = capacity(&cs.core_indices).min(capacity(&cs.virt_indices));
    if maxrank < 3 {
        return batch.sums;
    }
    let mut racah = Racah::default();
    scalar::evaluate(even, odd, lambda, &mut batch, &mut racah);
    mixed::evaluate(even, odd, lambda, &mut batch, &mut racah, cache);
    #[cfg(test)]
    if odd.basis.doubles.len() < 100 {
        let norm = |v: &[f64]| v.iter().map(|a| a * a).sum::<f64>().sqrt();
        let lam_n = norm(lambda);
        for (&[x, y], &total) in inputs.iter().zip(&batch.sums) {
            let (direct, xy_scale) = match product {
                Product::Cross => (reference::triples(even, odd, lambda, x, y), norm(x) * norm(y)),
                Product::SumOfSquares => (
                    reference::triples(even, odd, lambda, x, x)
                        + reference::triples(even, odd, lambda, y, y),
                    norm(x).powi(2) + norm(y).powi(2),
                ),
            };
            let scale = 1.0 + lam_n * xy_scale;
            assert!(
                (total - direct).abs() < 1e-14 * scale,
                "factorized triples {total:e}, direct {direct:e}, scale {scale:e}, rel {:.3e}",
                (total - direct).abs() / scale
            );
        }
    }
    if maxrank >= 4 {
        quadruples::evaluate(even, odd, lambda, &mut batch, &mut racah);
    }
    batch.sums
}
