//! Closed-core one-electron density in the active radial basis.

use super::coupling::Channel;
use super::radial::{core_from_radial, scalar_core_labels};
use super::SphericalLambda;
use crate::dcb::all_order::{CcsdCore, CoulombSpace};
use crate::linalg::matmul;
use colmat::Mat;
use std::collections::BTreeMap;

#[derive(Clone, Copy)]
struct PairLeg {
    orbital: usize,
    t: f64,
    l: f64,
}

// Remove one orbital from a normalized fermion pair. Equal-shell pairs
// supply sqrt(2), distinct-shell pairs admit both exchange-related orders.
fn pair_legs(
    cs: &CoulombSpace,
    a: usize,
    b: usize,
    rank: usize,
) -> impl Iterator<Item = (usize, usize, f64)> {
    let exponent = (cs.orbs[a].j + cs.orbs[b].j - rank as f64).round() as i32;
    let swap = if exponent & 1 == 0 { -1.0 } else { 1.0 };
    let first = if a == b { std::f64::consts::SQRT_2 } else { 1.0 };
    [(a, b, first), (b, a, swap)].into_iter().take(if a == b { 1 } else { 2 })
}

/// Per-m gamma[p,q] = <a†_p a_q> in the scalar J=0 core. Both vectors use
/// normalized scalar CSFs. Their doubles contract at each common pair rank.
pub(super) fn scalar_density(
    cs: &CoulombSpace,
    labels: &[Channel],
    right: &[f64],
    left: &[f64],
) -> Mat<f64> {
    assert_eq!(labels.len(), right.len());
    assert_eq!(labels.len(), left.len());
    let n = cs.orbs.len();
    let mut gamma = Mat::<f64>::zeros(n, n);
    let mut t1_transposed = Mat::<f64>::zeros(n, n);
    let d = |id: usize| 2.0 * cs.orbs[id].j + 1.0;
    for &i in &cs.core_indices {
        gamma[(i, i)] = 1.0;
    }

    // First evaluate <(1+Λ) exp(-T2) O exp(T2)>.  Its particle-hole
    // block is exactly Λ1. The opposite block contracts Λ1 with T2.
    for ((&label, &t), &l) in labels.iter().zip(right).zip(left) {
        if let Channel::Single { i, a } = label {
            gamma[(a, i)] = l / d(i).sqrt();
            t1_transposed[(i, a)] = t / d(i).sqrt();
        }
    }
    let mut holes = BTreeMap::<_, Vec<PairLeg>>::new();
    let mut particles = BTreeMap::<_, Vec<PairLeg>>::new();
    for ((&label, &t), &l) in labels.iter().zip(right).zip(left) {
        let Channel::Double { i, j, a, b, particle_rank: k, .. } = label else { continue };
        for (p, spectator, s) in pair_legs(cs, i, j, k) {
            let key = (a, b, spectator, k, cs.orbs[p].kappa);
            holes.entry(key).or_default().push(PairLeg { orbital: p, t: s * t, l: s * l });
            for (r, other, u) in pair_legs(cs, a, b, k) {
                if cs.orbs[p].kappa == cs.orbs[r].kappa
                    && cs.orbs[spectator].kappa == cs.orbs[other].kappa
                {
                    let lambda = gamma[(other, spectator)];
                    gamma[(p, r)] += lambda * t * s * u * ((2 * k + 1) as f64).sqrt() / d(p);
                }
            }
        }
        for (p, spectator, s) in pair_legs(cs, a, b, k) {
            let key = (i, j, spectator, k, cs.orbs[p].kappa);
            particles.entry(key).or_default().push(PairLeg { orbital: p, t: s * t, l: s * l });
        }
    }

    // The two equal-rank Clebsch-Gordan sums give (2K+1)/(2j_p+1).
    // Pair normalization absorbs 2K+1, leaving the per-m division here.
    for group in holes.values() {
        for x in group {
            for y in group {
                gamma[(x.orbital, y.orbital)] -= x.t * y.l / d(x.orbital);
            }
        }
    }
    for group in particles.values() {
        for x in group {
            for y in group {
                gamma[(x.orbital, y.orbital)] += x.l * y.t / d(x.orbital);
            }
        }
    }

    // exp(-T1) O exp(T1) = (1-t1) O (1+t1). Transpose the two factors
    // to act on gamma instead, since the expectation sums O[p,q] gamma[p,q].
    let mut minus = Mat::<f64>::identity(n, n);
    let mut plus = Mat::<f64>::identity(n, n);
    for &i in &cs.core_indices {
        for &a in &cs.virt_indices {
            minus[(i, a)] = -t1_transposed[(i, a)];
            plus[(i, a)] = t1_transposed[(i, a)];
        }
    }
    matmul(&matmul(&minus, &gamma), &plus)
}

impl SphericalLambda {
    /// Scalar active-core CCSD density. Entry (p,q) equals
    /// <a†_pm a_qm> for each shared magnetic projection m and equal κ;
    /// the trace weighted by 2j+1 counts the active electrons.
    pub fn radial_density(&self, cs: &CoulombSpace, cc: &CcsdCore) -> Result<Mat<f64>, String> {
        if self.reference_key != cc.hbar.reference_key || self.reference_key != cs.reference_key() {
            return Err("Lambda and core density require the same coupled-cluster reference".into());
        }
        let (nc, nv) = (cs.core_indices.len(), cs.virt_indices.len());
        let t2 = &cc.core.t2;
        if !cc.is_converged()
            || cc.core.t1.len() != nc * nv
            || (t2.k_max, t2.n_h1, t2.n_h2, t2.n_v) != (cs.k_max, nc, nc, nv)
            || t2.data.len() != (cs.k_max + 1) * nc * nc * nv * nv
        {
            return Err("density requires converged core amplitudes in the supplied space".into());
        }
        let scalar = scalar_core_labels(cs);
        if scalar.len() != self.coupled.len() {
            return Err("Lambda and core density sector dimensions differ".into());
        }
        let t = core_from_radial(cs, &scalar, &cc.core.t1, &cc.core.t2);
        Ok(scalar_density(cs, &scalar, &t, &self.coupled))
    }
}
