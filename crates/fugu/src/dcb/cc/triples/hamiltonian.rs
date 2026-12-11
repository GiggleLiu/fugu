//! A scalar Hamiltonian contracted through reduced one- and two-electron
//! removal amplitudes. The intermediate carries one radial multiplet per
//! angular momentum and parent, including attachments to occupied subshells.
use super::moments::bare;
use super::product::{hat, phase, racah, ranks, Ket, Products, Vector};
use crate::dcb::cc::hbar::RadialHBar;
use crate::dcb::cc::tensor::pair_norm;
use std::collections::{BTreeMap, HashMap};

#[derive(Clone, Copy, Ord, PartialOrd, Eq, PartialEq, Hash)]
enum Removed {
    One(usize),
    Pair(usize, usize, i32),
}
type Removals = BTreeMap<(Ket, Removed), f64>;
pub(super) struct Hamiltonian<'a, 'b> {
    h: &'a RadialHBar<'b>,
    g: HashMap<([usize; 4], i32), f64>,
    one: Vec<f64>,
    subtract: f64,
    rotations: HashMap<[i32; 6], f64>,
    transpose: bool,
}
impl<'a, 'b> Hamiltonian<'a, 'b> {
    pub fn new(h: &'a RadialHBar<'b>) -> Self {
        let cs = h.cs;
        let n = cs.orbs.len();
        let mut bare_one = vec![0.; n * n];
        let mut subtract = 0.;
        for p in 0..n {
            for q in 0..=p {
                if cs.orbs[p].kappa != cs.orbs[q].kappa {
                    continue;
                }
                let jp = (2. * cs.orbs[p].j) as i32;
                let mut mean = 0.;
                for &i in &cs.core_indices {
                    let ji = (2. * cs.orbs[i].j) as i32;
                    for j in ranks(jp, ji) {
                        mean += f64::from(j + 1) / f64::from(jp + 1)
                            * bare(h, (j / 2) as usize, [p, i, q, i])
                            / (pair_norm(p, i) * pair_norm(q, i));
                    }
                }
                let eps = if p == q { cs.orbs[p].energy_au } else { 0. };
                bare_one[p * n + q] = eps - mean;
                bare_one[q * n + p] = eps - mean;
                if p == q && cs.orbs[p].is_core {
                    subtract += f64::from(jp + 1) * (eps - 0.5 * mean);
                }
            }
        }
        // A single excitation has t^2=0 in the one-electron basis.
        // The similarity transform is therefore exactly (I-t) h (I+t).
        let mut right = bare_one.clone();
        let nv = cs.virt_indices.len();
        for (u, &i) in cs.core_indices.iter().enumerate() {
            for (v, &a) in cs.virt_indices.iter().enumerate() {
                let t = h.core.core.t1[u * nv + v];
                if t != 0. {
                    for p in 0..n {
                        right[p * n + i] += bare_one[p * n + a] * t;
                    }
                }
            }
        }
        let mut one = right.clone();
        for (u, &i) in cs.core_indices.iter().enumerate() {
            for (v, &a) in cs.virt_indices.iter().enumerate() {
                let t = h.core.core.t1[u * nv + v];
                if t != 0. {
                    for q in 0..n {
                        one[a * n + q] -= t * right[i * n + q];
                    }
                }
            }
        }
        Self { h, g: HashMap::new(), one, subtract, rotations: HashMap::new(), transpose: false }
    }

    pub fn project_transpose(
        &mut self,
        pr: &mut Products,
        x: &Vector,
        rows: &[Ket],
        max_holes: usize,
    ) -> Vector {
        self.transpose = true;
        let out = self.project(pr, x, rows, max_holes);
        self.transpose = false;
        out
    }

    fn pair(&mut self, ids: [usize; 4], j: i32) -> f64 {
        // The pair rows are ordered during the two-electron removal.
        // T₁ transforms the bra and ket with opposite signs, so their
        // order is retained in the Coulomb cache.
        let ids = if self.transpose { [ids[2], ids[3], ids[0], ids[1]] } else { ids };
        *self.g.entry((ids, j)).or_insert_with(|| {
            let [p, q, r, s] = ids;
            self.h.ladders.g((j / 2) as usize, p, q, r, s)
        })
    }

    fn rotation(&mut self, key: [i32; 6]) -> f64 {
        *self.rotations.entry(key).or_insert_with(|| {
            let [a, b, c, d, e, f] = key;
            racah(a, b, c, d, e, f)
        })
    }
    // <remaining; electron | initial>, with the electron coupled last.
    fn strip(
        &mut self,
        pr: &mut Products,
        a: Ket,
        orb: usize,
        max_holes: usize,
    ) -> Vec<(Ket, f64)> {
        let side = &mut pr.side;
        let p = side.j(a.p);
        let h = side.j(a.h);
        let k = a.k;
        let j = (2. * self.h.cs.orbs[orb].j) as i32;
        let count = side.shells(a.p).len();
        let mut out = Vec::new();
        if self.h.cs.orbs[orb].is_core {
            if side.shells(a.h).len() >= max_holes {
                return out;
            }
            for (next, w) in side.add(a.h, orb) {
                let n = side.j(next);
                for s in ranks(k, j).filter(|&s| (p - n).abs() <= s && s <= p + n) {
                    let weight = phase(2 * count as i32 + k - s - j) * hat(s) / hat(k)
                        * self.rotation([p, h, k, j, s, n]);
                    if weight != 0. {
                        out.push((Ket { p: a.p, h: next, k: s }, weight * w))
                    }
                }
            }
        } else {
            for (next, w) in side.remove(a.p, orb) {
                let n = side.j(next);
                for s in ranks(k, j).filter(|&s| (n - h).abs() <= s && s <= n + h) {
                    let weight = phase(2 * (count as i32 - 1) + n + j - p + j + s - k)
                        * self.rotation([j, n, p, h, k, s]);
                    if weight != 0. {
                        out.push((Ket { p: next, h: a.h, k: s }, weight * w))
                    }
                }
            }
        }
        out
    }

    fn occupied(&self, pr: &Products, state: Ket, limit: usize) -> Vec<usize> {
        let mut ids = pr.side.shells(state.p).to_vec();
        ids.dedup();
        if pr.side.shells(state.h).len() < limit {
            ids.extend_from_slice(&self.h.cs.core_indices);
            ids.sort_unstable();
        }
        ids
    }

    fn removals(&mut self, pr: &mut Products, a: Ket, limit: usize) -> Removals {
        let mut out = Removals::new();
        for p in self.occupied(pr, a, limit) {
            let jp = (2. * self.h.cs.orbs[p].j) as i32;
            for (mid, u) in self.strip(pr, a, p, limit) {
                *out.entry((mid, Removed::One(p))).or_default() += u;
                for q in self.occupied(pr, mid, limit).into_iter().filter(|&q| q >= p) {
                    let jq = (2. * self.h.cs.orbs[q].j) as i32;
                    for (end, v) in self.strip(pr, mid, q, limit) {
                        for pair in ranks(jp, jq).filter(|&s| {
                            (end.k - s).abs() <= a.k && a.k <= end.k + s && (p != q || s % 4 == 0)
                        }) {
                            let factor = pair_norm(p, q)
                                * phase(jp + jq - pair)
                                * self.rotation([end.k, jq, mid.k, jp, a.k, pair]);
                            if factor != 0. {
                                *out.entry((end, Removed::Pair(p, q, pair))).or_default() +=
                                    u * v * factor;
                            }
                        }
                    }
                }
            }
        }
        out
    }

    fn channel(&self, removed: Removed) -> Channel {
        let o = &self.h.cs.orbs;
        match removed {
            Removed::One(p) => Channel::One(o[p].kappa),
            Removed::Pair(p, q, j) => Channel::Pair(j, (o[p].l + o[q].l) % 2),
        }
    }

    /// Contract a batch of rows through their common residual multiplets.
    /// A source contributes only if a target row has the same residual state
    /// and removed-electron symmetry. Contract the radial interaction once
    /// per distinct removed orbital or pair before scattering to all rows.
    fn contract(
        &mut self,
        pr: &mut Products,
        x: &Vector,
        limit: usize,
        batch: &mut Batch,
        out: &mut Vector,
    ) {
        for (&a, &w) in x {
            if w == 0. {
                continue;
            }
            let uncached;
            let cuts = if let Some(cuts) = batch.source_cache.get(&a) {
                cuts
            } else {
                uncached = self.removals(pr, a, limit);
                &uncached
            };
            for (&(mid, orb), &v) in cuts {
                if let Some(&index) = batch.index.get(&(mid, self.channel(orb))) {
                    *batch.groups[index].ket.entry(orb).or_default() += v * w;
                }
            }
        }
        for group in &batch.groups {
            for (&bra, rows) in &group.bra {
                let mut sum = 0.;
                for (&ket, &v) in &group.ket {
                    let element = match (bra, ket) {
                        (Removed::One(p), Removed::One(q)) => {
                            let (p, q) = if self.transpose { (q, p) } else { (p, q) };
                            self.one[p * self.h.cs.orbs.len() + q]
                        }
                        (Removed::Pair(p, q, j), Removed::Pair(r, s, _)) => {
                            self.pair([p, q, r, s], j)
                        }
                        _ => unreachable!(),
                    };
                    sum += element * v;
                }
                for &(a, u) in rows {
                    *out.get_mut(&a).unwrap() += u * sum;
                }
            }
        }
    }

    pub fn project(
        &mut self,
        pr: &mut Products,
        x: &Vector,
        rows: &[Ket],
        max_holes: usize,
    ) -> Vector {
        let mut out = Vector::new();
        let mut batch = Batch::default();
        // Bound the temporary target rows. For larger spaces, stream the
        // source through successive batches rather than retaining cuts for
        // the entire five-excitation vector.
        const MAX_LINKS: usize = 250_000;
        let mut links = 0;
        for &a in rows {
            out.insert(a, -self.subtract * x.get(&a).copied().unwrap_or_default());
            let cuts = self.removals(pr, a, max_holes);
            links += cuts.len();
            for (&(mid, orb), &v) in &cuts {
                if v == 0. {
                    continue;
                }
                let next = batch.groups.len();
                let id = *batch.index.entry((mid, self.channel(orb))).or_insert(next);
                if id == next {
                    batch.groups.push(Group::default());
                }
                batch.groups[id].bra.entry(orb).or_default().push((a, v));
            }
            if x.contains_key(&a) {
                batch.source_cache.insert(a, cuts);
            }
            if links >= MAX_LINKS {
                self.contract(pr, x, max_holes, &mut batch, &mut out);
                batch = Batch::default();
                links = 0;
            }
        }
        if !batch.groups.is_empty() {
            self.contract(pr, x, max_holes, &mut batch, &mut out);
        }
        out
    }
}

#[derive(Clone, Copy, Eq, PartialEq, Hash)]
enum Channel {
    One(i32),
    Pair(i32, usize),
}

#[derive(Default)]
struct Group {
    bra: BTreeMap<Removed, Vec<(Ket, f64)>>,
    ket: BTreeMap<Removed, f64>,
}

#[derive(Default)]
struct Batch {
    index: HashMap<(Ket, Channel), usize>,
    groups: Vec<Group>,
    source_cache: HashMap<Ket, Removals>,
}
