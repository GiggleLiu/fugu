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

pub(super) fn correction(
    even: &Sector<'_>,
    odd: &Sector<'_>,
    lambda: &[f64],
    x: &[f64],
    y: &[f64],
) -> Result<f64> {
    correction_with_cache(even, odd, lambda, x, y, None)
}

pub(super) fn correction_with_cache(
    even: &Sector<'_>,
    odd: &Sector<'_>,
    lambda: &[f64],
    x: &[f64],
    y: &[f64],
    cache: Option<&InteractionCache>,
) -> Result<f64> {
    let cs = even.space();
    let capacity =
        |ids: &[usize]| ids.iter().map(|&i| (2.0 * cs.orbs[i].j + 1.0) as usize).sum::<usize>();
    let maxrank = capacity(&cs.core_indices).min(capacity(&cs.virt_indices));
    if maxrank < 3 {
        return Ok(0.0);
    }
    let mut racah = Racah::default();
    let mut total = scalar::evaluate(even, odd, lambda, x, y, &mut racah)
        + mixed::evaluate(even, odd, lambda, x, y, &mut racah, cache);
    #[cfg(test)]
    if odd.basis.doubles.len() < 100 {
        let direct = reference::triples(even, odd, lambda, x, y);
        assert!((total - direct).abs() < 1e-13, "factorized triples {total:e}, direct {direct:e}");
    }
    if maxrank >= 4 {
        total += quadruples::evaluate(even, odd, lambda, x, y, &mut racah);
    }
    Ok(total)
}
