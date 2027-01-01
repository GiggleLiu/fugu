//! Exact antisymmetric `J`-coupled bases for active-space `CCSDT` (`3p3h`) and
//! `EA-EOM-CCSDT` (`3p2h`).

use crate::dcb::cc::dea::FastMap as HashMap;
use std::sync::Arc;

use crate::dcb::all_order::CoulombSpace;
use crate::dcb::bspline::{j_from_kappa, l_from_kappa};
use crate::dcb::cc::driver::outer_closed_nl_cutoff;
use crate::dcb::cc::tensor::triangle;
use crate::dcb::cc::triples::basis::{triples, triples_max_j2, Triple};

/// Active core- and virtual-orbital subsets `(O_3 <= cs.core_indices, V_3 <= cs.virt_indices)`
/// on which connected triples are solved.
///
/// Always includes complete `(n, l)` spin-orbit doublets in the core and selects virtuals
/// uniformly per `kappa` channel (preserving spin-orbit `j = l ± 1/2` doublet parity).
#[derive(Clone, Debug)]
pub struct ActiveTriplesSpace {
    pub(crate) active_core_ids: Vec<usize>,
    pub(crate) active_virt_ids: Vec<usize>,
    #[allow(dead_code)]
    pub(crate) core_nl_shells: usize,
    pub(crate) is_full_core: bool,
    pub(crate) is_full_virt: bool,
}

/// Maximum active core electron count retained when `triples_core_nl > 0`
/// (always keeping at least the outermost complete `(n, l)` shell).
pub(crate) const MAX_ACTIVE_TRIPLES_CORE_ELECTRONS: usize = 14;

impl ActiveTriplesSpace {
    /// Read-only view of the active core orbital indices in `CoulombSpace::orbs`.
    pub fn active_core_ids(&self) -> &[usize] {
        &self.active_core_ids
    }

    /// Read-only view of the active virtual orbital indices in `CoulombSpace::orbs`.
    pub fn active_virt_ids(&self) -> &[usize] {
        &self.active_virt_ids
    }

    /// Select up to `triples_core_nl` least-bound complete `(n, l)` shells from `cs.core_indices`,
    /// capped at [`MAX_ACTIVE_TRIPLES_CORE_ELECTRONS`] core electrons (always keeping at least the
    /// outermost complete `(n, l)` shell). Passing `triples_core_nl == 0` retains every active core
    /// orbital in `cs.core_indices` without cap.
    pub fn new(cs: &CoulombSpace, triples_core_nl: usize) -> Self {
        let mut core_ids = cs.core_indices.clone();
        core_ids.sort_unstable();
        let mut virt_ids = cs.virt_indices.clone();
        virt_ids.sort_unstable();
        if triples_core_nl == 0 || core_ids.is_empty() {
            return Self {
                active_core_ids: core_ids,
                active_virt_ids: virt_ids,
                core_nl_shells: triples_core_nl,
                is_full_core: true,
                is_full_virt: true,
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
        Self {
            active_core_ids,
            active_virt_ids: virt_ids,
            core_nl_shells: triples_core_nl,
            is_full_core,
            is_full_virt: true,
        }
    }

    /// Construct an active triples space restricting virtual orbitals uniformly per `kappa`
    /// channel (preserving spin-orbit `j = l ± 1/2` doublet parity) to the top
    /// `max_virt_per_kappa` orbitals by descending electronic NO projection score
    /// `cs.virt_no_score` (frozen valence = `f64::INFINITY`, tie-broken by ascending energy then
    /// orbital index) with `l <= max_l`. Passing `max_l = Some(0)` strictly excludes `l >= 1`.
    pub fn with_virt_cap(
        cs: &CoulombSpace,
        triples_core_nl: usize,
        max_virt_per_kappa: Option<usize>,
        max_l: Option<usize>,
    ) -> Self {
        if max_virt_per_kappa.is_none() && max_l.is_none() {
            return Self::new(cs, triples_core_nl);
        }
        let mut space = Self::new(cs, triples_core_nl);
        let total_virt = space.active_virt_ids.len();
        let mut by_kap: std::collections::BTreeMap<i32, Vec<usize>> =
            std::collections::BTreeMap::new();
        for &vid in &space.active_virt_ids {
            by_kap.entry(cs.orbs[vid].kappa).or_default().push(vid);
        }
        let mut active_virt_ids = Vec::with_capacity(total_virt);
        for (kap, mut ids) in by_kap {
            let l = l_from_kappa(kap);
            if max_l.is_some_and(|ml| l > ml) {
                continue;
            }
            let keep_n = max_virt_per_kappa.unwrap_or(usize::MAX);
            if keep_n == 0 {
                continue;
            }
            ids.sort_by(|&a, &b| {
                let sa = cs.virt_no_score.get(a).copied().unwrap_or(0.0);
                let sb = cs.virt_no_score.get(b).copied().unwrap_or(0.0);
                sb.total_cmp(&sa)
                    .then_with(|| cs.orbs[a].energy_au.total_cmp(&cs.orbs[b].energy_au))
                    .then_with(|| a.cmp(&b))
            });
            active_virt_ids.extend(ids.into_iter().take(keep_n));
        }
        active_virt_ids.sort_unstable();
        active_virt_ids.truncate(total_virt);
        space.is_full_virt = active_virt_ids.len() == total_virt;
        space.active_virt_ids = active_virt_ids;
        space
    }

    pub fn virt_spin_orbital_count(&self, cs: &CoulombSpace) -> usize {
        self.active_virt_ids.iter().map(|&i| 2 * cs.orbs[i].kappa.unsigned_abs() as usize).sum()
    }

    #[inline]
    pub fn is_full(&self) -> bool {
        self.is_full_core && self.is_full_virt
    }

    pub fn spin_orbital_count(&self, cs: &CoulombSpace) -> usize {
        self.active_core_ids.iter().map(|&i| 2 * cs.orbs[i].kappa.unsigned_abs() as usize).sum()
    }

    /// Sorted unique `(n, l)` shell labels (e.g. `["4s", "4p"]`) retained in this triples space.
    pub fn nl_shell_labels(&self, cs: &CoulombSpace) -> Vec<String> {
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
    /// CSR row offsets by `h_idx` into `states` (which is sorted by `(h_idx, p_idx)`).
    h_offsets: Vec<u32>,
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
        let n_virt_so = active.virt_spin_orbital_count(cs);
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
                h_offsets: vec![0],
            };
        }
        let holes = triples(cs, &active.active_core_ids);
        let particles = triples(cs, &active.active_virt_ids);
        let (p_parity, p_energies): (Vec<u8>, Vec<f64>) =
            particles.iter().map(|t| triple_parity_energy(cs, t)).unzip();
        let (h_parity, h_energies): (Vec<u8>, Vec<f64>) =
            holes.iter().map(|t| triple_parity_energy(cs, t)).unzip();
        let mut states = Vec::new();
        let mut diagonal = Vec::new();
        let mut h_offsets = Vec::with_capacity(holes.len() + 1);
        let kf = k as f64;
        for (h_idx, h) in holes.iter().enumerate() {
            h_offsets.push(states.len() as u32);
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
                states.push(CoreT3State { p_idx, h_idx });
                diagonal.push(p_energies[p_idx] - eh);
            }
        }
        assert!(states.len() <= u32::MAX as usize, "CoreT3Basis state count exceeds u32");
        h_offsets.push(states.len() as u32);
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
            h_offsets,
        }
    }

    /// Build the complete scalar `(k = 0, parity = 0)` inactive `3p3h` complement
    /// `Q_3 = I - P_particles P_holes` over `cs.core_indices x cs.virt_indices`.
    /// Includes all `(P, H)` with at least one orbital outside `active` (never omits
    /// 0-active-particle triples because `eval_q3_core_inact` couples to full SD space).
    /// Empty only when `active.is_full_core && active.is_full_virt`.
    pub(crate) fn inactive_scalar(cs: &CoulombSpace, active: &ActiveTriplesSpace) -> Self {
        if active.is_full() {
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
                h_offsets: vec![0],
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
                h_offsets: vec![0],
            };
        }
        let holes = triples(cs, &cs.core_indices);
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
                h_offsets: vec![0],
            };
        }
        let max_jh2 = holes.iter().map(|h| h.j2).max().unwrap_or(0);
        let particles = triples_max_j2(cs, &cs.virt_indices, max_jh2);
        let act_core: std::collections::HashSet<usize> =
            active.active_core_ids.iter().copied().collect();
        let act_virt: std::collections::HashSet<usize> =
            active.active_virt_ids.iter().copied().collect();
        let h_is_active: Vec<bool> =
            holes.iter().map(|t| t.shells.iter().all(|h| act_core.contains(h))).collect();
        let p_is_active: Vec<bool> =
            particles.iter().map(|t| t.shells.iter().all(|p| act_virt.contains(p))).collect();
        let (p_parity, p_energies): (Vec<u8>, Vec<f64>) =
            particles.iter().map(|t| triple_parity_energy(cs, t)).unzip();
        let (h_parity, h_energies): (Vec<u8>, Vec<f64>) =
            holes.iter().map(|t| triple_parity_energy(cs, t)).unzip();
        let mut states = Vec::new();
        let mut diagonal = Vec::new();
        let mut h_offsets = Vec::with_capacity(holes.len() + 1);
        for (h_idx, h) in holes.iter().enumerate() {
            h_offsets.push(states.len() as u32);
            let h_act = h_is_active[h_idx];
            let ph = h_parity[h_idx];
            let eh = h_energies[h_idx];
            for (p_idx, p) in particles.iter().enumerate() {
                if (h_act && p_is_active[p_idx]) || p_parity[p_idx] != ph || p.j2 != h.j2 {
                    continue;
                }
                states.push(CoreT3State { p_idx, h_idx });
                diagonal.push(p_energies[p_idx] - eh);
            }
        }
        assert!(states.len() <= u32::MAX as usize, "CoreT3Basis state count exceeds u32");
        h_offsets.push(states.len() as u32);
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
            h_offsets,
        }
    }

    /// Share the enumerated `(particles, holes)` lists from an existing `CoreT3Basis` when
    /// building another `(k, parity)` sector on the same orbital and active core spaces.
    pub(crate) fn with_symmetry(&self, k: usize, parity: u8) -> Self {
        assert!(parity <= 1);
        let mut states = Vec::new();
        let mut diagonal = Vec::new();
        let mut h_offsets = Vec::with_capacity(self.holes.len() + 1);
        let kf = k as f64;
        for (h_idx, h) in self.holes.iter().enumerate() {
            h_offsets.push(states.len() as u32);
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
                states.push(CoreT3State { p_idx, h_idx });
                diagonal.push(self.p_energies[p_idx] - eh);
            }
        }
        assert!(states.len() <= u32::MAX as usize, "CoreT3Basis state count exceeds u32");
        h_offsets.push(states.len() as u32);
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
            h_offsets,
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
        let start = *self.h_offsets.get(h_idx)? as usize;
        let end = *self.h_offsets.get(h_idx + 1)? as usize;
        self.states[start..end]
            .binary_search_by_key(&p_idx, |st| st.p_idx)
            .ok()
            .map(|off| start + off)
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
        let n_virt_so = active.virt_spin_orbital_count(cs);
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
                index: HashMap::default(),
            };
        }
        let particles = Arc::new(triples(cs, &active.active_virt_ids));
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
        let mut index = HashMap::default();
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
        let mut index = HashMap::default();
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
