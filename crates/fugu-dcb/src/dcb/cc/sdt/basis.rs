//! Exact antisymmetric `J`-coupled bases for active-space `CCSDT` (`3p3h`) and
//! `EA-EOM-CCSDT` (`3p2h`).

use std::collections::HashMap;
use std::sync::Arc;

use crate::dcb::all_order::CoulombSpace;
use crate::dcb::bspline::{j_from_kappa, l_from_kappa};
use crate::dcb::cc::driver::outer_closed_nl_cutoff;
use crate::dcb::cc::tensor::triangle;
use crate::dcb::cc::triples::basis::{triples, Triple};

/// Active core-orbital subset `O_3 <= cs.core_indices` on which connected triples are solved.
///
/// Always includes complete `(n, l)` spin-orbit doublets (never splits `j = l ± 1/2`).
#[derive(Clone, Debug)]
pub(crate) struct ActiveTriplesSpace {
    pub(crate) active_core_ids: Vec<usize>,
    #[allow(dead_code)]
    pub(crate) core_nl_shells: usize,
    pub(crate) is_full_core: bool,
}

/// Maximum active core electron count retained when `triples_core_nl > 0`
/// (always keeping at least the outermost complete `(n, l)` shell).
pub(crate) const MAX_ACTIVE_TRIPLES_CORE_ELECTRONS: usize = 14;

impl ActiveTriplesSpace {
    /// Select up to `triples_core_nl` least-bound complete `(n, l)` shells from `cs.core_indices`,
    /// capped at [`MAX_ACTIVE_TRIPLES_CORE_ELECTRONS`] core electrons (always keeping at least the
    /// outermost complete `(n, l)` shell). Passing `triples_core_nl == 0` retains every active core
    /// orbital in `cs.core_indices` without cap.
    pub(crate) fn new(cs: &CoulombSpace, triples_core_nl: usize) -> Self {
        let mut core_ids = cs.core_indices.clone();
        core_ids.sort_unstable();
        if triples_core_nl == 0 || core_ids.is_empty() {
            return Self {
                active_core_ids: core_ids,
                core_nl_shells: triples_core_nl,
                is_full_core: true,
            };
        }
        // Group complete (n, l) shells strictly within the already-active core space.
        let mut shells: std::collections::BTreeMap<(usize, usize), (f64, usize)> =
            std::collections::BTreeMap::new();
        for &cid in &core_ids {
            let o = &cs.orbs[cid];
            let deg = 2 * o.kappa.unsigned_abs() as usize;
            let entry = shells.entry((o.n, o.l)).or_insert((o.energy_au, 0));
            entry.0 = entry.0.max(o.energy_au);
            entry.1 += deg;
        }
        // Keep up to `triples_core_nl` least-bound complete `(n, l)` shells using their exact
        // orbital energies (matching `outer_closed_nl_cutoff` semantics), stopping before adding
        // another shell would exceed `MAX_ACTIVE_TRIPLES_CORE_ELECTRONS`.
        let _ = outer_closed_nl_cutoff;
        let mut by_energy: Vec<((usize, usize), (f64, usize))> = shells.into_iter().collect();
        by_energy.sort_by(|a, b| b.1 .0.total_cmp(&a.1 .0));
        let mut keep: std::collections::BTreeSet<(usize, usize)> =
            std::collections::BTreeSet::new();
        let mut used_e = 0usize;
        for (nl, (_, shell_e)) in by_energy.into_iter().take(triples_core_nl) {
            if !keep.is_empty() && used_e + shell_e > MAX_ACTIVE_TRIPLES_CORE_ELECTRONS {
                break;
            }
            keep.insert(nl);
            used_e += shell_e;
        }
        let active_core_ids: Vec<usize> = core_ids
            .iter()
            .copied()
            .filter(|&cid| {
                let o = &cs.orbs[cid];
                keep.contains(&(o.n, o.l))
            })
            .collect();
        let is_full_core = active_core_ids.len() == core_ids.len();
        Self { active_core_ids, core_nl_shells: triples_core_nl, is_full_core }
    }

    pub(crate) fn spin_orbital_count(&self, cs: &CoulombSpace) -> usize {
        self.active_core_ids.iter().map(|&i| 2 * cs.orbs[i].kappa.unsigned_abs() as usize).sum()
    }

    /// Sorted unique `(n, l)` shell labels (e.g. `["4s", "4p"]`) retained in this triples space.
    pub(crate) fn nl_shell_labels(&self, cs: &CoulombSpace) -> Vec<String> {
        let mut shells: std::collections::BTreeSet<(usize, usize)> =
            std::collections::BTreeSet::new();
        for &cid in &self.active_core_ids {
            let o = &cs.orbs[cid];
            shells.insert((o.n, o.l));
        }
        shells
            .into_iter()
            .map(|(n, l)| format!("{n}{}", crate::constants::l_letter(l).to_ascii_lowercase()))
            .collect()
    }
}

/// One coupled `(P, H)` `3p3h` basis index in [`CoreT3Basis`].
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) struct CoreT3State {
    pub(crate) p_idx: usize,
    pub(crate) h_idx: usize,
}

/// Packed orthonormal antisymmetric `3p3h` basis for a spherical tensor sector `(k, parity)`.
#[derive(Clone, Debug)]
pub(crate) struct CoreT3Basis {
    pub(crate) k: usize,
    #[allow(dead_code)]
    pub(crate) parity: u8,
    pub(in crate::dcb::cc) particles: Vec<Triple>,
    pub(in crate::dcb::cc) holes: Vec<Triple>,
    #[allow(dead_code)]
    pub(crate) p_energies: Vec<f64>,
    #[allow(dead_code)]
    pub(crate) h_energies: Vec<f64>,
    #[allow(dead_code)]
    pub(crate) p_parity: Vec<u8>,
    #[allow(dead_code)]
    pub(crate) h_parity: Vec<u8>,
    pub(crate) states: Vec<CoreT3State>,
    pub(crate) diagonal: Vec<f64>,
    /// Fast lookup `(p_idx, h_idx) -> flat state index` for `O(1)` scatter/gather.
    index: HashMap<(usize, usize), usize>,
}

fn triple_parity_energy(cs: &CoulombSpace, t: &Triple) -> (u8, f64) {
    let par = (t.shells.iter().map(|&i| cs.orbs[i].l).sum::<usize>() % 2) as u8;
    let e = t.shells.iter().map(|&i| cs.orbs[i].energy_au).sum();
    (par, e)
}

impl CoreT3Basis {
    /// Build the active `3p3h` basis for tensor rank `k` and parity `parity` (`0` even, `1` odd).
    pub(crate) fn new(
        cs: &CoulombSpace,
        active: &ActiveTriplesSpace,
        k: usize,
        parity: u8,
    ) -> Self {
        assert!(parity <= 1);
        let n_virt_so: usize =
            cs.virt_indices.iter().map(|&i| 2 * cs.orbs[i].kappa.unsigned_abs() as usize).sum();
        let n_hole_so = active.spin_orbital_count(cs);
        if n_virt_so < 3 || n_hole_so < 3 {
            return Self {
                k,
                parity,
                particles: Vec::new(),
                holes: Vec::new(),
                p_energies: Vec::new(),
                h_energies: Vec::new(),
                p_parity: Vec::new(),
                h_parity: Vec::new(),
                states: Vec::new(),
                diagonal: Vec::new(),
                index: HashMap::new(),
            };
        }
        let holes = triples(cs, &active.active_core_ids);
        let particles = triples(cs, &cs.virt_indices);
        let (p_parity, p_energies): (Vec<u8>, Vec<f64>) =
            particles.iter().map(|t| triple_parity_energy(cs, t)).unzip();
        let (h_parity, h_energies): (Vec<u8>, Vec<f64>) =
            holes.iter().map(|t| triple_parity_energy(cs, t)).unzip();
        let mut states = Vec::new();
        let mut diagonal = Vec::new();
        let mut index = HashMap::new();
        let kf = k as f64;
        for (h_idx, h) in holes.iter().enumerate() {
            let jh = 0.5 * f64::from(h.j2);
            let ph = h_parity[h_idx];
            let eh = h_energies[h_idx];
            for (p_idx, p) in particles.iter().enumerate() {
                if (p_parity[p_idx] ^ ph) != parity {
                    continue;
                }
                let jp = 0.5 * f64::from(p.j2);
                if !triangle(jp, jh, kf) {
                    continue;
                }
                let idx = states.len();
                states.push(CoreT3State { p_idx, h_idx });
                diagonal.push(p_energies[p_idx] - eh);
                index.insert((p_idx, h_idx), idx);
            }
        }
        Self {
            k,
            parity,
            particles,
            holes,
            p_energies,
            h_energies,
            p_parity,
            h_parity,
            states,
            diagonal,
            index,
        }
    }

    /// Build the scalar `(k = 0, parity = 0)` inactive `3p3h` complement containing hole triples
    /// over `cs.core_indices` with at least one orbital outside `active.active_core_ids`.
    /// Empty when `active.is_full_core`.
    pub(crate) fn inactive_scalar(cs: &CoulombSpace, active: &ActiveTriplesSpace) -> Self {
        if active.is_full_core {
            return Self {
                k: 0,
                parity: 0,
                particles: Vec::new(),
                holes: Vec::new(),
                p_energies: Vec::new(),
                h_energies: Vec::new(),
                p_parity: Vec::new(),
                h_parity: Vec::new(),
                states: Vec::new(),
                diagonal: Vec::new(),
                index: HashMap::new(),
            };
        }
        let n_virt_so: usize =
            cs.virt_indices.iter().map(|&i| 2 * cs.orbs[i].kappa.unsigned_abs() as usize).sum();
        let n_core_so: usize =
            cs.core_indices.iter().map(|&i| 2 * cs.orbs[i].kappa.unsigned_abs() as usize).sum();
        if n_virt_so < 3 || n_core_so < 3 {
            return Self {
                k: 0,
                parity: 0,
                particles: Vec::new(),
                holes: Vec::new(),
                p_energies: Vec::new(),
                h_energies: Vec::new(),
                p_parity: Vec::new(),
                h_parity: Vec::new(),
                states: Vec::new(),
                diagonal: Vec::new(),
                index: HashMap::new(),
            };
        }
        let act: std::collections::HashSet<usize> =
            active.active_core_ids.iter().copied().collect();
        let holes: Vec<Triple> = triples(cs, &cs.core_indices)
            .into_iter()
            .filter(|t| t.shells.iter().any(|h| !act.contains(h)))
            .collect();
        if holes.is_empty() {
            return Self {
                k: 0,
                parity: 0,
                particles: Vec::new(),
                holes: Vec::new(),
                p_energies: Vec::new(),
                h_energies: Vec::new(),
                p_parity: Vec::new(),
                h_parity: Vec::new(),
                states: Vec::new(),
                diagonal: Vec::new(),
                index: HashMap::new(),
            };
        }
        let particles = triples(cs, &cs.virt_indices);
        let (p_parity, p_energies): (Vec<u8>, Vec<f64>) =
            particles.iter().map(|t| triple_parity_energy(cs, t)).unzip();
        let (h_parity, h_energies): (Vec<u8>, Vec<f64>) =
            holes.iter().map(|t| triple_parity_energy(cs, t)).unzip();
        let mut states = Vec::new();
        let mut diagonal = Vec::new();
        let mut index = HashMap::new();
        for (h_idx, h) in holes.iter().enumerate() {
            let ph = h_parity[h_idx];
            let eh = h_energies[h_idx];
            for (p_idx, p) in particles.iter().enumerate() {
                if p_parity[p_idx] != ph || p.j2 != h.j2 {
                    continue;
                }
                let idx = states.len();
                states.push(CoreT3State { p_idx, h_idx });
                diagonal.push(p_energies[p_idx] - eh);
                index.insert((p_idx, h_idx), idx);
            }
        }
        Self {
            k: 0,
            parity: 0,
            particles,
            holes,
            p_energies,
            h_energies,
            p_parity,
            h_parity,
            states,
            diagonal,
            index,
        }
    }

    /// Share the enumerated `(particles, holes)` lists from an existing `CoreT3Basis` when
    /// building another `(k, parity)` sector on the same orbital and active core spaces.
    pub(crate) fn with_symmetry(&self, k: usize, parity: u8) -> Self {
        assert!(parity <= 1);
        let mut states = Vec::new();
        let mut diagonal = Vec::new();
        let mut index = HashMap::new();
        let kf = k as f64;
        for (h_idx, h) in self.holes.iter().enumerate() {
            let jh = 0.5 * f64::from(h.j2);
            let ph = self.h_parity[h_idx];
            let eh = self.h_energies[h_idx];
            for (p_idx, p) in self.particles.iter().enumerate() {
                if (self.p_parity[p_idx] ^ ph) != parity {
                    continue;
                }
                let jp = 0.5 * f64::from(p.j2);
                if !triangle(jp, jh, kf) {
                    continue;
                }
                let idx = states.len();
                states.push(CoreT3State { p_idx, h_idx });
                diagonal.push(self.p_energies[p_idx] - eh);
                index.insert((p_idx, h_idx), idx);
            }
        }
        Self {
            k,
            parity,
            particles: self.particles.clone(),
            holes: self.holes.clone(),
            p_energies: self.p_energies.clone(),
            h_energies: self.h_energies.clone(),
            p_parity: self.p_parity.clone(),
            h_parity: self.h_parity.clone(),
            states,
            diagonal,
            index,
        }
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.states.len()
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.states.is_empty()
    }

    #[inline]
    pub(crate) fn get_index(&self, p_idx: usize, h_idx: usize) -> Option<usize> {
        self.index.get(&(p_idx, h_idx)).copied()
    }

    /// Estimate bytes for one dense `f64` vector in this sector.
    pub(crate) fn vector_bytes(&self) -> u64 {
        (self.states.len() as u64).saturating_mul(8)
    }
}

/// Normalized antisymmetric two-hole pair `(i <= j; jh)`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) struct HolePair {
    pub(crate) i: usize,
    pub(crate) j: usize,
    pub(crate) jh: usize,
}

/// One coupled `(P, H_2)` `3p2h` basis index in [`Ea3p2hBasis`].
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) struct Ea3p2hState {
    pub(crate) p_idx: usize,
    pub(crate) h_idx: usize,
}

/// Packed orthonormal antisymmetric `3p2h` basis for one EA Dirac symmetry `kappa`.
#[derive(Clone, Debug)]
pub(crate) struct Ea3p2hBasis {
    pub(crate) kappa: i32,
    pub(crate) jv: f64,
    pub(crate) parity: u8,
    pub(in crate::dcb::cc) particles: Arc<Vec<Triple>>,
    pub(crate) hole_pairs: Vec<HolePair>,
    #[allow(dead_code)]
    pub(crate) p_energies: Vec<f64>,
    #[allow(dead_code)]
    pub(crate) h_energies: Vec<f64>,
    pub(crate) p_parity: Vec<u8>,
    #[allow(dead_code)]
    pub(crate) h_parity: Vec<u8>,
    pub(crate) states: Vec<Ea3p2hState>,
    pub(crate) diagonal: Vec<f64>,
    #[allow(dead_code)]
    index: HashMap<(usize, usize), usize>,
}

impl Ea3p2hBasis {
    pub(crate) fn new(cs: &CoulombSpace, active: &ActiveTriplesSpace, kappa: i32) -> Self {
        let jv = j_from_kappa(kappa);
        let parity = (l_from_kappa(kappa) % 2) as u8;
        let n_virt_so: usize =
            cs.virt_indices.iter().map(|&i| 2 * cs.orbs[i].kappa.unsigned_abs() as usize).sum();
        let n_hole_so = active.spin_orbital_count(cs);
        if n_virt_so < 3 || n_hole_so < 2 {
            return Self {
                kappa,
                jv,
                parity,
                particles: Arc::new(Vec::new()),
                hole_pairs: Vec::new(),
                p_energies: Vec::new(),
                h_energies: Vec::new(),
                p_parity: Vec::new(),
                h_parity: Vec::new(),
                states: Vec::new(),
                diagonal: Vec::new(),
                index: HashMap::new(),
            };
        }
        let particles = Arc::new(triples(cs, &cs.virt_indices));
        let mut hole_pairs = Vec::new();
        let mut h_parity = Vec::new();
        let mut h_energies = Vec::new();
        for (ii, &i) in active.active_core_ids.iter().enumerate() {
            let oi = &cs.orbs[i];
            for &j in &active.active_core_ids[ii..] {
                let oj = &cs.orbs[j];
                let lo = (oi.j - oj.j).abs().round() as usize;
                let hi = (oi.j + oj.j).round() as usize;
                let par = ((oi.l + oj.l) % 2) as u8;
                let eh = oi.energy_au + oj.energy_au;
                for jh in (lo..=hi).filter(|k| i != j || k.is_multiple_of(2)) {
                    hole_pairs.push(HolePair { i, j, jh });
                    h_parity.push(par);
                    h_energies.push(eh);
                }
            }
        }
        let (p_parity, p_energies): (Vec<u8>, Vec<f64>) =
            particles.iter().map(|t| triple_parity_energy(cs, t)).unzip();
        let mut states = Vec::new();
        let mut diagonal = Vec::new();
        let mut index = HashMap::new();
        for (h_idx, hp) in hole_pairs.iter().enumerate() {
            let jh = hp.jh as f64;
            let ph = h_parity[h_idx];
            let eh = h_energies[h_idx];
            for (p_idx, p) in particles.iter().enumerate() {
                if (p_parity[p_idx] ^ ph) != parity {
                    continue;
                }
                let jp = 0.5 * f64::from(p.j2);
                if !triangle(jp, jh, jv) {
                    continue;
                }
                let idx = states.len();
                states.push(Ea3p2hState { p_idx, h_idx });
                diagonal.push(p_energies[p_idx] - eh);
                index.insert((p_idx, h_idx), idx);
            }
        }
        Self {
            kappa,
            jv,
            parity,
            particles,
            hole_pairs,
            p_energies,
            h_energies,
            p_parity,
            h_parity,
            states,
            diagonal,
            index,
        }
    }

    /// Share enumerated `(particles, hole_pairs)` from an existing `Ea3p2hBasis` when building
    /// another EA Dirac symmetry `kappa` on the same orbital and active core spaces.
    pub(crate) fn with_symmetry(&self, kappa: i32) -> Self {
        let jv = j_from_kappa(kappa);
        let parity = (l_from_kappa(kappa) % 2) as u8;
        let mut states = Vec::new();
        let mut diagonal = Vec::new();
        let mut index = HashMap::new();
        for (h_idx, hp) in self.hole_pairs.iter().enumerate() {
            let jh = hp.jh as f64;
            let ph = self.h_parity[h_idx];
            let eh = self.h_energies[h_idx];
            for (p_idx, p) in self.particles.iter().enumerate() {
                if (self.p_parity[p_idx] ^ ph) != parity {
                    continue;
                }
                let jp = 0.5 * f64::from(p.j2);
                if !triangle(jp, jh, jv) {
                    continue;
                }
                let idx = states.len();
                states.push(Ea3p2hState { p_idx, h_idx });
                diagonal.push(self.p_energies[p_idx] - eh);
                index.insert((p_idx, h_idx), idx);
            }
        }
        Self {
            kappa,
            jv,
            parity,
            particles: self.particles.clone(),
            hole_pairs: self.hole_pairs.clone(),
            p_energies: self.p_energies.clone(),
            h_energies: self.h_energies.clone(),
            p_parity: self.p_parity.clone(),
            h_parity: self.h_parity.clone(),
            states,
            diagonal,
            index,
        }
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.states.len()
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.states.is_empty()
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn get_index(&self, p_idx: usize, h_idx: usize) -> Option<usize> {
        self.index.get(&(p_idx, h_idx)).copied()
    }

    #[allow(dead_code)]
    pub(crate) fn vector_bytes(&self) -> u64 {
        (self.states.len() as u64).saturating_mul(8)
    }
}
