//! Noniterative triples energy increments for a neutral EE state. Both
//! projections use the CCSD similarity-transformed Hamiltonian with the
//! supplied root in its native singles/doubles space.

use super::basis::SpinOrb;
use super::{EeRoot, EeSector};
use anyhow::{ensure, Result};
use std::collections::BTreeMap;

mod commutator;
mod exterior;
mod integrals;
mod moments;
mod residual;

use commutator::Feedback;
use moments::Moments;

/// Energies in hartree. The two terms are the triples resolvent contribution
/// and the change of the projected SD block induced by the perturbative T3.
#[derive(Clone, Copy, Debug, Default)]
pub struct EeTriples {
    pub delta_star: f64,
    pub delta_t3: f64,
    pub n_excited_triples: usize,
    pub n_ground_triples: usize,
}

#[cfg_attr(not(test), allow(dead_code))]
#[derive(Debug)]
pub(super) struct TripleMoment {
    pub holes: [usize; 3],
    pub particles: [usize; 3],
    pub d3: f64,
    pub left: f64,
    pub right: f64,
    pub t3: f64,
    pub feedback: f64,
}

#[derive(Clone, Copy)]
struct Triple {
    ids: [usize; 3],
    m: i32,
    parity: u8,
    energy: f64,
}

fn combinations(sector: &EeSector<'_>, spin: &[SpinOrb]) -> Vec<Triple> {
    let mut out = Vec::new();
    for (i, si) in spin.iter().enumerate() {
        for (j, sj) in spin.iter().enumerate().skip(i + 1) {
            for (k, sk) in spin.iter().enumerate().skip(j + 1) {
                let [a, b, c] = [si, sj, sk].map(|s| &sector.cs.orbs[s.orb]);
                out.push(Triple {
                    ids: [i, j, k],
                    m: si.m2 + sj.m2 + sk.m2,
                    parity: ((a.l + b.l + c.l) % 2) as u8,
                    energy: a.energy_au + b.energy_au + c.energy_au,
                });
            }
        }
    }
    out
}

impl EeSector<'_> {
    /// Project the exact SD-to-triples and triples-to-SD blocks of Hbar onto
    /// the biorthogonal root. The star denominator is omega minus the
    /// semicanonical triple gap D3. The direct correction is
    /// L [Hbar,T3] R with T3 = -(V T2)_connected / D3. The right state here
    /// is the supplied SD vector, including for even scalar excitations.
    pub fn triples(&self, root: &EeRoot) -> Result<EeTriples> {
        Ok(self.compute_triples(root, false)?.0)
    }

    #[cfg(test)]
    pub(super) fn triples_with_diagnostics(
        &self,
        root: &EeRoot,
    ) -> Result<(EeTriples, Vec<TripleMoment>)> {
        self.compute_triples(root, true)
    }

    fn compute_triples(
        &self,
        root: &EeRoot,
        diagnostics: bool,
    ) -> Result<(EeTriples, Vec<TripleMoment>)> {
        ensure!(
            root.sector == self.symmetry && root.basis_key == self.key,
            "root belongs to another EE sector"
        );
        ensure!(
            root.right.len() == self.dimension()
                && root.left.len() == self.dimension()
                && root.omega.is_finite()
                && root.right.iter().chain(&root.left).all(|v| v.is_finite()),
            "invalid EE root"
        );
        let overlap = super::solver::dot(&root.left, &root.right);
        ensure!(
            (overlap - 1.).abs() < 1e-8,
            "triples require a biorthonormal EE root (overlap {overlap:e})"
        );
        let spin = &self.basis.spin;
        if spin.occ.len() < 3 || spin.vir.len() < 3 {
            return Ok((EeTriples::default(), Vec::new()));
        }
        let n = spin.occ.len() + spin.vir.len();
        let holes = combinations(self, &spin.occ);
        let mut particles = BTreeMap::<_, Vec<_>>::new();
        for p in combinations(self, &spin.vir) {
            particles.entry((p.m, p.parity)).or_default().push(p);
        }
        let r = self.basis.expand(&root.right);
        let l = self.basis.expand(&root.left);
        let moments = Moments::new(self, &r, &l);
        let feedback = Feedback::new(self, &r, &l);
        let root_parity = self.symmetry.1;
        let one = |h: &Triple| -> Result<(EeTriples, Vec<TripleMoment>)> {
            let mut total = EeTriples::default();
            let mut records = Vec::new();
            for parity in 0..=root_parity {
                let ground = parity == 0;
                let excited = parity == root_parity;
                let Some(list) = particles.get(&(h.m, h.parity ^ parity)) else {
                    continue;
                };
                for p in list {
                    let [a, b, c] = p.ids;
                    let [i, j, k] = h.ids;
                    let gap = p.energy - h.energy;
                    let ids = [a, b, c, n - 1 - k, n - 1 - j, n - 1 - i];
                    let [source, right, left] = moments.project(ids, ground, excited);
                    let (mut t3, mut coefficient) = (0., 0.);
                    if ground {
                        ensure!(
                            gap.is_finite() && gap != 0.,
                            "singular ground triples denominator for {:?} -> {:?}",
                            h.ids,
                            p.ids
                        );
                        t3 = -source / gap;
                        coefficient = feedback.coefficient(h.ids, p.ids);
                        total.delta_t3 += t3 * coefficient;
                        total.n_ground_triples += 1;
                    }
                    if excited {
                        let denominator = root.omega - gap;
                        ensure!(
                            denominator.is_finite() && denominator != 0.,
                            "singular EE triples denominator for {:?} -> {:?}",
                            h.ids,
                            p.ids
                        );
                        total.delta_star += left * right / denominator;
                        total.n_excited_triples += 1;
                    }
                    if diagnostics {
                        records.push(TripleMoment {
                            holes: h.ids,
                            particles: p.ids,
                            d3: gap,
                            left,
                            right,
                            t3,
                            feedback: coefficient,
                        });
                    }
                }
            }
            Ok((total, records))
        };
        #[cfg(not(target_arch = "wasm32"))]
        let parts: Result<Vec<_>> = if holes.len() >= 8 && rayon::current_num_threads() > 1 {
            use crate::par::*;
            holes.par_iter().map(one).collect()
        } else {
            holes.iter().map(one).collect()
        };
        #[cfg(target_arch = "wasm32")]
        let parts: Result<Vec<_>> = holes.iter().map(one).collect();
        let mut total = EeTriples::default();
        let mut records = Vec::new();
        for (part, rows) in parts? {
            total.delta_star += part.delta_star;
            total.delta_t3 += part.delta_t3;
            total.n_excited_triples += part.n_excited_triples;
            total.n_ground_triples += part.n_ground_triples;
            records.extend(rows);
        }
        ensure!(
            total.delta_star.is_finite() && total.delta_t3.is_finite(),
            "nonfinite EE triples correction"
        );
        Ok((total, records))
    }
}
