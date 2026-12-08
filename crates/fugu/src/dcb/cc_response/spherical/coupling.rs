//! Normalized CSFs at M = 0 (core) and M = 1/2 (attachment), expanded in
//! canonical electron determinants. Pair ranks are integer angular momenta.

use std::collections::{BTreeMap, HashMap};

use crate::angular::clebsch_gordan;
use crate::dcb::all_order::{ActiveOrb, CoulombSpace};
use crate::dcb::bspline::l_from_kappa;
use crate::dcb::cc_response::{ordered, sign, Basis, Configuration, Spins};

/// All orbital labels index `CoulombSpace::orbs`. The ordering of the core
/// variants and their fields gives the column order used by `EeSector`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Channel {
    Single { i: usize, a: usize },
    Double { i: usize, j: usize, hole_rank: usize, a: usize, b: usize, particle_rank: usize },
    Attachment { a: usize },
    PairHole { i: usize, a: usize, b: usize, particle_rank: usize },
}

impl Channel {
    pub(super) fn orbital_gap(self, orbs: &[ActiveOrb]) -> f64 {
        let e = |p: usize| orbs[p].energy_au;
        match self {
            Self::Single { i, a } => e(a) - e(i),
            Self::Double { i, j, a, b, .. } => (e(a) + e(b)) - (e(i) + e(j)),
            Self::Attachment { a } => e(a),
            Self::PairHole { i, a, b, .. } => e(a) + e(b) - e(i),
        }
    }
}

pub(super) struct Coupling {
    pub(super) two_j: i32,
    pub(super) parity: i32,
    pub(super) labels: Vec<Channel>,
    pub(super) columns: Vec<Vec<(usize, f64)>>,
    pub(super) diagonal: Vec<f64>,
}

#[derive(Clone, Copy)]
struct Substate {
    radial: usize,
    j2: i32,
    m2: i32,
}

impl Substate {
    fn hole_phase(self) -> f64 {
        sign(((self.j2 - self.m2) / 2) as usize)
    }

    fn pair_ranks(self, other: Self) -> impl Iterator<Item = usize> {
        let lowest = ((self.j2 - other.j2).abs().max((self.m2 + other.m2).abs()) / 2) as usize;
        let highest = ((self.j2 + other.j2) / 2) as usize;
        (lowest..=highest).filter(move |k| self.radial != other.radial || k.is_multiple_of(2))
    }
}

#[derive(Default)]
struct AngularWeights(HashMap<[i32; 5], f64>);

impl AngularWeights {
    /// All five angular arguments use doubled units. The output projection
    /// is fixed by the sum of the two input projections.
    fn cg(&mut self, j1: i32, m1: i32, j2: i32, m2: i32, total: i32) -> f64 {
        if total < (j1 - j2).abs() || total > j1 + j2 || (m1 + m2).abs() > total {
            return 0.0;
        }
        *self.0.entry([j1, m1, j2, m2, total]).or_insert_with(|| {
            let half = |x: i32| f64::from(x) * 0.5;
            clebsch_gordan(half(j1), half(m1), half(j2), half(m2), half(total), half(m1 + m2))
        })
    }

    fn pair(&mut self, a: Substate, b: Substate, k: usize) -> f64 {
        // Each axial determinant occurs once, with ordered spin indices a < b.
        // For equal radial shells the exchanged CG term doubles the amplitude
        // and the normalized pair-creation operator contributes 1/sqrt(2).
        let norm = if a.radial == b.radial { std::f64::consts::SQRT_2 } else { 1.0 };
        norm * self.cg(a.j2, a.m2, b.j2, b.m2, 2 * k as i32)
    }
}

impl Coupling {
    pub(super) fn core(
        cs: &CoulombSpace,
        spins: &Spins,
        basis: &Basis,
        rank: usize,
        parity: i32,
    ) -> Self {
        assert!((0..=1).contains(&parity), "core parity is 0 (even) or 1 (odd)");
        Self::build(&cs.orbs, spins, &basis.core[1..], 2 * rank as i32, parity as usize)
    }

    pub(super) fn ea(cs: &CoulombSpace, spins: &Spins, basis: &Basis, kappa: i32) -> Self {
        assert_ne!(kappa, 0, "Dirac kappa must be nonzero");
        Self::build(&cs.orbs, spins, &basis.ea, 2 * kappa.abs() - 1, l_from_kappa(kappa) % 2)
    }

    fn build(
        orbs: &[ActiveOrb],
        spins: &Spins,
        rows: &[Configuration],
        total_j2: i32,
        parity: usize,
    ) -> Self {
        let states: Vec<_> = spins
            .ids
            .iter()
            .map(|&(radial, m2)| Substate { radial, m2, j2: (2.0 * orbs[radial].j).round() as i32 })
            .collect();
        let mut angular = AngularWeights::default();
        let mut channels = BTreeMap::<Channel, Vec<(usize, f64)>>::new();
        for (row, config) in rows.iter().enumerate() {
            let ids = config.word.ids();
            let s = |id: u16| states[usize::from(id)];
            if ids.iter().map(|&id| orbs[s(id).radial].l).sum::<usize>() % 2 != parity {
                continue;
            }
            let mut add = |channel, value| {
                if value != 0.0 {
                    channels.entry(channel).or_default().push((row, config.phase * value));
                }
            };
            // ordered() converts each electron excitation string to the sorted
            // quasiparticle word. config.phase converts that word to the axial
            // basis' canonical electron determinant.
            let order = |ops: &[(u16, bool)]| ordered(ops, &spins.occupied).1;
            match *ids {
                [a] => {
                    if s(a).j2 == total_j2 {
                        add(Channel::Attachment { a: s(a).radial }, order(&[(a, true)]));
                    }
                }
                [i, a] => {
                    let phase = order(&[(a, true), (i, false)]);
                    let (a, i) = (s(a), s(i));
                    let w = i.hole_phase() * angular.cg(a.j2, a.m2, i.j2, -i.m2, total_j2);
                    add(Channel::Single { i: i.radial, a: a.radial }, phase * w);
                }
                [i, a, b] => {
                    let phase = order(&[(a, true), (b, true), (i, false)]);
                    let (a, b, i) = (s(a), s(b), s(i));
                    for particle_rank in a.pair_ranks(b) {
                        let w = angular.cg(
                            2 * particle_rank as i32,
                            a.m2 + b.m2,
                            i.j2,
                            -i.m2,
                            total_j2,
                        );
                        if w != 0.0 {
                            let pair = angular.pair(a, b, particle_rank);
                            let channel = Channel::PairHole {
                                i: i.radial,
                                a: a.radial,
                                b: b.radial,
                                particle_rank,
                            };
                            add(channel, phase * pair * i.hole_phase() * w);
                        }
                    }
                }
                [i, j, a, b] => {
                    let phase = order(&[(a, true), (b, true), (j, false), (i, false)]);
                    let (a, b, i, j) = (s(a), s(b), s(i), s(j));
                    let m2 = i.m2 + j.m2;
                    for hole_rank in i.pair_ranks(j) {
                        let hole = angular.pair(i, j, hole_rank);
                        let time_reverse = sign((hole_rank as i32 - m2 / 2) as usize);
                        for particle_rank in a.pair_ranks(b) {
                            let w = angular.cg(
                                2 * particle_rank as i32,
                                m2,
                                2 * hole_rank as i32,
                                -m2,
                                total_j2,
                            );
                            if w != 0.0 {
                                let particle = angular.pair(a, b, particle_rank);
                                let channel = Channel::Double {
                                    i: i.radial,
                                    j: j.radial,
                                    hole_rank,
                                    a: a.radial,
                                    b: b.radial,
                                    particle_rank,
                                };
                                add(channel, phase * particle * hole * time_reverse * w);
                            }
                        }
                    }
                }
                _ => unreachable!("excitation rank outside core SD or EA 1p + 2p1h"),
            }
        }
        let (labels, columns): (Vec<_>, Vec<_>) = channels.into_iter().unzip();
        let diagonal = labels.iter().map(|channel| channel.orbital_gap(orbs)).collect();
        Self { two_j: total_j2, parity: parity as i32, labels, columns, diagonal }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dcb::bspline::j_from_kappa;
    use crate::dcb::slater_oracle::{apply, dot, State, Term};

    #[test]
    fn all_rank_and_parity_sectors_resolve_the_fixed_m_determinants() {
        // Two closed shells and three virtual shells include equivalent and
        // inequivalent pairs on both sides of a double substitution.
        let orbs: Vec<_> = [-1, -2, -1, -2, 1]
            .into_iter()
            .enumerate()
            .map(|(idx, kappa)| ActiveOrb {
                idx,
                kappa,
                is_core: idx < 2,
                l: l_from_kappa(kappa),
                j: j_from_kappa(kappa),
                n: idx + 1,
                energy_au: idx as f64,
                p: Vec::new(),
                q: Vec::new(),
            })
            .collect();
        let ids: Vec<_> = orbs
            .iter()
            .flat_map(|o| {
                let j2 = (2.0 * o.j) as i32;
                (-j2..=j2).step_by(2).map(move |m2| (o.idx, m2))
            })
            .collect();
        let spins = Spins {
            occupied: ids.iter().map(|&(i, _)| orbs[i].is_core).collect(),
            ids,
            radial_position: Vec::new(),
            k_max: 0,
            angular: Vec::new(),
        };
        let basis = Basis::new(&spins);
        let reference = spins
            .occupied
            .iter()
            .enumerate()
            .fold(0u32, |bits, (i, &v)| bits | (u32::from(v) << i));
        let mut raising = Vec::new();
        let mut lowering = Vec::new();
        for (p, &(orb, m2)) in spins.ids.iter().enumerate() {
            let (j, m) = (orbs[orb].j, 0.5 * f64::from(m2));
            if m < j {
                let value = ((j - m) * (j + m + 1.0)).sqrt();
                raising.push((Term::One(p + 1, p), value));
                lowering.push((Term::One(p, p + 1), value));
            }
        }
        for (m2, rows) in [(0, &basis.core[1..]), (1, basis.ea.as_slice())] {
            let masks: Vec<_> = rows
                .iter()
                .map(|config| {
                    config.word.ids().iter().fold(reference, |bits, &id| bits ^ (1u32 << id))
                })
                .collect();
            let mut columns = Vec::<State>::new();
            for j2 in (m2..=10).step_by(2) {
                for parity in 0..2 {
                    let sector = Coupling::build(&orbs, &spins, rows, j2, parity);
                    for column in sector.columns {
                        let v: State = column.iter().map(|&(row, w)| (masks[row], w)).collect();
                        let j = f64::from(j2) * 0.5;
                        let m = f64::from(m2) * 0.5;
                        let eigenvalue = j * (j + 1.0) - m * (m + 1.0);
                        let mut residual = apply(&lowering, &apply(&raising, &v));
                        for (&mask, &w) in &v {
                            *residual.entry(mask).or_default() -= eigenvalue * w;
                        }
                        assert!(residual.values().all(|w| w.abs() < 2e-12), "J² at J={j}");
                        assert!((dot(&v, &v) - 1.0).abs() < 2e-13);
                        assert!(columns.iter().all(|u| dot(&v, u).abs() < 2e-13));
                        columns.push(v);
                    }
                }
            }
            assert_eq!(columns.len(), masks.len());
        }
    }
}
