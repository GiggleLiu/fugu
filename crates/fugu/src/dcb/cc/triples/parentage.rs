//! Lazy coefficients of fractional parentage for one side of an excitation.
//! A link is the overlap of a normalized n-fermion state with a normalized
//! (n-1)-fermion parent coupled to a creation operator on its right.

use super::super::tensor::{hat, phase};
use super::basis::{orthonormalize, shell_triples, Triple};
use crate::angular::wigner6j;
use crate::dcb::all_order::CoulombSpace;
use std::collections::{BTreeMap, HashMap};

#[derive(Clone, Copy)]
struct Channel {
    parent: usize,
    orb: usize,
}

#[derive(Clone, Copy)]
struct Link {
    parent: usize,
    orb: usize,
    weight: f64,
}

struct State {
    shells: Vec<usize>,
    j2: i32,
    parents: Vec<Link>,
}

pub(super) struct Side {
    angular: Vec<i32>,
    states: Vec<State>,
    blocks: HashMap<Vec<usize>, Vec<usize>>,
    additions: HashMap<(usize, usize), Vec<(usize, f64)>>,
    rotations: HashMap<[i32; 6], f64>,
}

impl Side {
    pub(super) fn new(cs: &CoulombSpace) -> Self {
        Self::from_angular(cs.orbs.iter().map(|o| (2. * o.j).round() as i32).collect())
    }

    fn from_angular(angular: Vec<i32>) -> Self {
        Self {
            angular,
            states: vec![State { shells: Vec::new(), j2: 0, parents: Vec::new() }],
            blocks: [(Vec::new(), vec![0])].into_iter().collect(),
            additions: HashMap::new(),
            rotations: HashMap::new(),
        }
    }

    pub(super) fn j(&self, id: usize) -> i32 {
        self.states[id].j2
    }
    pub(super) fn shells(&self, id: usize) -> &[usize] {
        &self.states[id].shells
    }

    pub(super) fn add(&mut self, parent: usize, orb: usize) -> Vec<(usize, f64)> {
        if let Some(children) = self.additions.get(&(parent, orb)) {
            return children.clone();
        }
        let mut shells = self.shells(parent).to_vec();
        shells.insert(shells.partition_point(|&s| s < orb), orb);
        self.ensure(&shells);
        self.additions.entry((parent, orb)).or_default().clone()
    }

    pub(super) fn remove(&self, child: usize, orb: usize) -> Vec<(usize, f64)> {
        self.states[child]
            .parents
            .iter()
            .filter(|p| p.orb == orb)
            .map(|p| (p.parent, p.weight))
            .collect()
    }

    pub(super) fn triple_id(&mut self, t: &Triple) -> usize {
        self.ensure(&t.shells);
        self.blocks[&t.shells[..]]
            .iter()
            .copied()
            .filter(|&s| self.j(s) == t.j2)
            .nth(t.multiplicity)
            .expect("triple belongs to the canonical parentage basis")
    }

    fn register(&mut self, shells: &[usize], j2: i32, parents: Vec<Link>) {
        let id = self.states.len();
        for p in &parents {
            self.additions.entry((p.parent, p.orb)).or_default().push((id, p.weight));
        }
        self.states.push(State { shells: shells.to_vec(), j2, parents });
        self.blocks.get_mut(shells).unwrap().push(id);
    }

    fn ensure(&mut self, shells: &[usize]) {
        if self.blocks.contains_key(shells) {
            return;
        }
        // Children with an overfilled subshell vanish by Pauli exclusion.
        self.blocks.insert(shells.to_vec(), Vec::new());
        if shells.chunk_by(|a, b| a == b).any(|s| s.len() > (self.angular[s[0]] + 1) as usize) {
            return;
        }
        for i in 0..shells.len() {
            if i > 0 && shells[i] == shells[i - 1] {
                continue;
            }
            let mut parent = shells.to_vec();
            parent.remove(i);
            self.ensure(&parent);
        }
        match *shells {
            [a] => {
                self.register(shells, self.angular[a], vec![Link { parent: 0, orb: a, weight: 1. }])
            }
            [a, b] => self.pair(a, b),
            [a, b, c] => self.three([a, b, c]),
            _ => self.many(shells),
        }
    }

    fn pair(&mut self, a: usize, b: usize) {
        let sa = self.blocks[&[a][..]][0];
        let sb = self.blocks[&[b][..]][0];
        let (ja, jb) = (self.angular[a], self.angular[b]);
        for k in ((ja - jb).abs()..=ja + jb).step_by(2) {
            let parents = if a == b {
                if k % 4 != 0 {
                    continue;
                }
                vec![Link { parent: sa, orb: b, weight: std::f64::consts::SQRT_2 }]
            } else {
                vec![
                    Link { parent: sa, orb: b, weight: 1. },
                    Link { parent: sb, orb: a, weight: -phase(0.5 * f64::from(ja + jb - k)) },
                ]
            };
            self.register(&[a, b], k, parents);
        }
    }

    fn three(&mut self, shells: [usize; 3]) {
        let angular = shells.map(|s| self.angular[s]);
        for state in shell_triples(shells, angular) {
            let parents = state
                .peel
                .iter()
                .map(|p| {
                    let parent = self.blocks[&[p.p, p.q][..]]
                        .iter()
                        .copied()
                        .find(|&s| self.j(s) == 2 * p.j as i32)
                        .unwrap();
                    Link { parent, orb: p.spectator, weight: p.weight }
                })
                .collect();
            self.register(&shells, state.j2, parents);
        }
    }

    /// Overlap <[(A) a]J|[(B) b]J>. Anticommuting the last two creation
    /// operators gives the direct delta minus one exchange sum. A common
    /// grandparent G contributes the angular overlap ((G b)A a)|((G a)B b).
    fn gram(&mut self, u: Channel, v: Channel, total: i32) -> f64 {
        let mut value = f64::from(u.parent == v.parent && u.orb == v.orb);
        let a = self.angular[u.orb];
        let b = self.angular[v.orb];
        let au = &self.states[u.parent];
        let bv = &self.states[v.parent];
        for x in au.parents.iter().filter(|p| p.orb == v.orb) {
            for y in bv.parents.iter().filter(|p| p.orb == u.orb && p.parent == x.parent) {
                let g = self.states[x.parent].j2;
                let key = [a, g, bv.j2, b, total, au.j2];
                let factor = self.rotations.entry(key).or_insert_with(|| {
                    let [a, g, v, b, j, u] = key.map(|i| 0.5 * f64::from(i));
                    phase(a + b + u + v) * hat(u) * hat(v) * wigner6j(a, g, v, b, j, u)
                });
                value -= x.weight * y.weight * *factor;
            }
        }
        value
    }

    fn many(&mut self, shells: &[usize]) {
        let mut sectors: BTreeMap<i32, Vec<Channel>> = BTreeMap::new();
        for (i, &orb) in shells.iter().enumerate() {
            if i > 0 && shells[i - 1] == orb {
                continue;
            }
            let mut rest = shells.to_vec();
            rest.remove(i);
            for &parent in &self.blocks[&rest] {
                let (j, k) = (self.j(parent), self.angular[orb]);
                for total in ((j - k).abs()..=j + k).step_by(2) {
                    sectors.entry(total).or_default().push(Channel { parent, orb });
                }
            }
        }
        let single = shells.chunk_by(|a, b| a == b).find(|s| s.len() == 1).map(|s| s[0]);
        let spectator = single.unwrap_or(shells[0]);
        for (total, channels) in sectors {
            let candidates: Vec<_> = channels
                .iter()
                .filter(|p| p.orb == spectator)
                .map(|&p| channels.iter().map(|&q| self.gram(p, q, total)).collect::<Vec<_>>())
                .collect();
            let basis = if single.is_some() {
                candidates
            } else {
                // sum |parent><parent| = n I. Its trace determines the
                // dimension independently of any threshold on small pivots.
                let n = shells.len() as f64;
                let rank = (channels.iter().map(|&p| self.gram(p, p, total)).sum::<f64>() / n)
                    .round() as usize;
                orthonormalize(candidates, rank, n)
            };
            for weights in basis {
                let parents = channels
                    .iter()
                    .zip(weights)
                    .filter(|(_, w)| *w != 0.)
                    .map(|(p, weight)| Link { parent: p.parent, orb: p.orb, weight })
                    .collect();
                self.register(shells, total, parents);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::angular::clebsch_gordan;
    use std::collections::BTreeMap;

    type Determinants = BTreeMap<Vec<(usize, i32)>, f64>;

    // Append to a sorted Slater determinant at fixed total projection.
    fn projected(
        side: &Side,
        state: usize,
        m: i32,
        cache: &mut HashMap<(usize, i32), Determinants>,
    ) -> Determinants {
        if let Some(v) = cache.get(&(state, m)) {
            return v.clone();
        }
        if state == 0 {
            return [(Vec::new(), 1.)].into_iter().collect();
        }
        let mut v = Determinants::new();
        let n = side.shells(state).len() as f64;
        let half = |k: i32| 0.5 * f64::from(k);
        for p in &side.states[state].parents {
            let j = side.angular[p.orb];
            let k = side.j(p.parent);
            for s in (-j..=j).step_by(2) {
                if (m - s).abs() > k {
                    continue;
                }
                let cg = clebsch_gordan(
                    half(k),
                    half(m - s),
                    half(j),
                    half(s),
                    half(side.j(state)),
                    half(m),
                );
                for (mut det, w) in projected(side, p.parent, m - s, cache) {
                    let label = (p.orb, s);
                    let Err(pos) = det.binary_search(&label) else {
                        continue;
                    };
                    let sign = if (det.len() - pos).is_multiple_of(2) { 1. } else { -1. };
                    det.insert(pos, label);
                    *v.entry(det).or_default() += sign * cg * p.weight * w / n;
                }
            }
        }
        cache.insert((state, m), v.clone());
        v
    }

    #[test]
    fn four_and_five_fermion_parents_span_the_determinants() {
        let mut s = Side::from_angular(vec![5, 3, 1]);
        for (shells, dimension) in [
            (vec![0, 0, 0, 0], 15),
            (vec![0, 0, 1, 1], 90),
            (vec![0, 0, 1, 2], 120),
            (vec![0, 0, 0, 0, 0], 6),
            (vec![0, 0, 0, 1, 1], 120),
            (vec![1, 1, 1, 1, 1], 0),
        ] {
            s.ensure(&shells);
            let ids = s.blocks[&shells].clone();
            assert_eq!(ids.iter().map(|&i| s.j(i) + 1).sum::<i32>(), dimension);
            let mut cache = HashMap::new();
            let mut previous: Vec<(i32, Determinants)> = Vec::new();
            for id in ids {
                let j = s.j(id);
                let v = projected(&s, id, j, &mut cache);
                assert!((v.values().map(|c| c * c).sum::<f64>() - 1.).abs() < 1e-11);
                for (k, w) in &previous {
                    if *k == j {
                        let overlap: f64 =
                            v.iter().map(|(det, c)| c * w.get(det).unwrap_or(&0.)).sum();
                        assert!(overlap.abs() < 1e-11);
                    }
                }
                previous.push((j, v));
                for &orb in &shells {
                    for (parent, w) in s.remove(id, orb) {
                        assert!(s.add(parent, orb).contains(&(id, w)));
                    }
                }
            }
        }
    }
}
