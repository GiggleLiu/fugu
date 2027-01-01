//! Double electron attachment Hamiltonian `Hbar = exp(-T) H exp(T)` projected onto the
//! orthonormal spherical-tensor `2p + 3p1h` basis for a given total angular momentum `J` and
//! parity.

use super::FastMap;
use crate::angular::wigner6j;
use crate::dcb::all_order::{CcsdCore, CoulombSpace};
use crate::dcb::cc::{
    hbar::RadialHBar,
    solver,
    tensor::{hat, pair_norm, phase, triangle},
    triples::basis::{triples_max_j2, Triple},
};
use crate::linalg::matmul;
use anyhow::{ensure, Context, Result};
use colmat::linalg::matmul::matmul as gemm;
use colmat::{Accum, Mat, MatMut, MatRef, Par};
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, OnceLock};

/// Normalized two-particle state `|(a b)_J>` with canonical radial ordering `a <= b`.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct DeaPair {
    pub a: usize,
    pub b: usize,
}

/// Normalized `3p1h` state `|T(J_p) \otimes \tilde{i}; J>` where `triple` indexes the shared
/// 3-particle basis `DeaHamiltonian::triples_basis` and `i` is a core orbital in `cs.core_indices`.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct DeaTriple {
    pub triple: usize,
    pub i: usize,
}

/// Right eigenvector of one `DEA-EOM-CCSD` angular sector.
#[derive(Clone, Debug)]
pub struct DeaRightRoot {
    /// Total energy relative to the `X^{2+}` closed-shell CCSD reference (`E(X) - E(X^{2+})`) in Ha.
    pub energy: f64,
    pub right: Vec<f64>,
    pub two_particle_weight: f64,
    pub(super) sector: (usize, u8),
    pub(super) basis_key: u64,
    /// Optional cached `omega`-independent action `H_base * right` for zero-matvec seeding of
    /// `solve_roots_consistent`.
    pub(super) base_image: Option<Vec<f64>>,
}

/// Biorthogonal `DEA-EOM-CCSD` eigenstate (`L^T R = 1`) with unit-norm right vector.
#[derive(Clone, Debug)]
pub struct DeaRoot {
    pub state: DeaRightRoot,
    pub left: Vec<f64>,
    /// Evaluation energy `omega` (Ha) used for the folded `4p2h` hole self-energy when active.
    pub(in crate::dcb::cc) hole_omega: Option<f64>,
}

impl DeaRoot {
    #[cfg(test)]
    pub(in crate::dcb) fn hole_omega(&self) -> Option<f64> {
        self.hole_omega
    }

    #[cfg(test)]
    pub(in crate::dcb::cc) fn for_test(
        sector: (usize, u8),
        basis_key: u64,
        energy: f64,
        left: Vec<f64>,
        right: Vec<f64>,
        hole_omega: Option<f64>,
    ) -> Self {
        Self {
            state: DeaRightRoot {
                energy,
                right,
                two_particle_weight: 0.0,
                sector,
                basis_key,
                base_image: None,
            },
            left,
            hole_omega,
        }
    }
}

impl std::ops::Deref for DeaRoot {
    type Target = DeaRightRoot;
    fn deref(&self) -> &Self::Target {
        &self.state
    }
}

/// One column leg `(triple_state_idx, row_in_channel, peel_weight)` for chunked ladder/Fock panels.
#[derive(Clone, Copy)]
struct PanelLeg {
    index: usize,
    row: usize,
    weight: f64,
}

/// Flat CSR panel of `PanelLeg` columns (`col_offsets.len() == ncols + 1`).
struct CsrPanel {
    col_offsets: Vec<u32>,
    legs: Vec<PanelLeg>,
}

impl CsrPanel {
    #[inline]
    fn ncols(&self) -> usize {
        self.col_offsets.len().saturating_sub(1)
    }

    #[inline]
    fn col(&self, c: usize) -> &[PanelLeg] {
        let lo = self.col_offsets[c] as usize;
        let hi = self.col_offsets[c + 1] as usize;
        &self.legs[lo..hi]
    }
}

/// Chunked `(pair_row, spectator_col, weight)` work item (at most 64 spectator columns) for one
/// `hbar.ladders` channel acting on `3p1h` pairs `(p, q)_{j_pq}` with spectator `(r, i, J_p)`.
struct LadderChunk {
    channel: usize,
    rows: usize,
    panel: CsrPanel,
}

/// Precomputed spectator-particle virtual Fock subtraction (`-F_vv` on `r`, compensating the factor
/// of 2 from summing `F(1) + F(2)` over all 3 particle pairs in `LadderChunk`).
struct FockSubGroup {
    fvv: Mat<f64>,
    panel: CsrPanel,
}

/// Chunked particle-hole ring contraction (at most 64 spectator columns) on `(r, \tilde{i})_k`
/// with spectator `(p, q)_{j_pq}`.
struct RingChunk {
    rank: usize,
    parity: usize,
    panel: CsrPanel,
}

/// Precomputed 3-body `3p1h -> 3p1h` contraction `-T_2(pq, hi) * g(hj, p'q')` with spectator `r`,
/// grouped by `(spectator r, kappa_h)`.
struct ThreeBodySpectator {
    /// `(n_entries_in_group, n_holes_in_kap)` dense factors for `-T_2` and `g`.
    entries: Vec<usize>,
    hole_t: Mat<f64>,
    hole_g: Mat<f64>,
}

/// Precomputed `(2p <-> 3p1h)` 1-body + 2-body excitation/de-excitation + 3-body excitation maps.
struct Coupling2p3p1h {
    /// Sparse `(triple_idx, pair_idx, val_exc, val_dexc)` for `3p1h <- 2p` (2-body) and
    /// `2p <- 3p1h` (1-body `F_ov` + 2-body `g_ov_vv`), stored per `2p` column for fast dense/sparse
    /// matrix products.
    /// Since `N_{2p}` is small (`~100-400`), storing dense `exc_2b` (`N_{3p1h} x N_{2p}`) would
    /// use ~100 MB; instead we store compressed column-sparse lists `(triple_idx, weight)` per `2p`
    /// state — typically `< 1%` nonzero (`< 5 MB`) and blazing fast in parallel!
    exc_cols: Vec<Vec<(usize, f64)>>,
    dexc_cols: Vec<Vec<(usize, f64)>>,
    /// 3-body `2p -> 3p1h` excitation factored through `(m, r)` pairs:
    /// `X[mr_idx] = sum_{p2} g_mr_2p[(mr_idx, p2)] * x_2p[p2]`,
    /// `y_3p1h[t] += sum_{mr} t_3p1h_mr[(t, mr)] * X[mr]`.
    g_mr_2p: Mat<f64>,
    t_mr_cols: Vec<Vec<(usize, f64)>>,
}

#[derive(Clone)]
pub(in crate::dcb) enum HoleSigmaPair {
    Scalar(f64, f64),
    Dense { sig: Arc<[f64]>, dsig: Arc<[f64]> },
}

/// Shared IP-CCSD `(3p1h -> 4p2h -> 3p1h)` hole self-energy context attached to a `DeaHamiltonian`,
/// memoizing `(Sigma_kap(eps_c), -d Sigma_kap / d eps_c)` across sectors, root energies, norm
/// computations, and folded `4p2h` transition densities.
pub(in crate::dcb) struct DeaHoleContext {
    pub(in crate::dcb) ip_tables: Arc<BTreeMap<i32, crate::dcb::ip_ccsd::IpHoleSelfEnergy>>,
    pub(in crate::dcb) cbs_rem: Option<Arc<crate::dcb::fno::CoreHoleMp2CbsRemainder>>,
    pub(in crate::dcb) triples_ref_omega: Option<f64>,
    cache: BTreeMap<i32, std::sync::RwLock<FastMap<u64, HoleSigmaPair>>>,
    /// Shared memoized omega-independent `IP(T)(a)*` static shift matrices keyed by
    /// `(kap, (triples_ref_omega - e_3p).to_bits())` across all sector instances.
    static_shift_cache: StaticShiftCache,
    q_indices: OnceLock<BTreeMap<i32, super::hole_coupling::ChannelQIndex>>,
}

type StaticShiftCache = std::sync::RwLock<HashMap<(i32, u64), Option<Arc<Mat<f64>>>>>;

impl DeaHoleContext {
    /// Upper bound on cached `(Sigma, -d Sigma / d eps)` entries retained per `kappa` channel so
    /// shared contexts keep converged root energies warm without unbounded memory growth.
    const MAX_CACHE_ENTRIES_PER_KAP: usize = 1_048_576;

    pub(in crate::dcb) fn new(
        ip_tables: Arc<BTreeMap<i32, crate::dcb::ip_ccsd::IpHoleSelfEnergy>>,
        cbs_rem: Option<Arc<crate::dcb::fno::CoreHoleMp2CbsRemainder>>,
    ) -> Self {
        let cache = ip_tables
            .keys()
            .map(|&kap| (kap, std::sync::RwLock::new(FastMap::default())))
            .collect();
        Self {
            ip_tables,
            cbs_rem,
            triples_ref_omega: None,
            cache,
            static_shift_cache: std::sync::RwLock::new(HashMap::new()),
            q_indices: OnceLock::new(),
        }
    }

    /// Look up or evaluate the shared omega-independent `IP(T)(a)*` static shift matrix for
    /// channel `kap` at `eps_ref`, computing outside the write lock on cache miss.
    pub(in crate::dcb) fn static_triples_shift(
        &self,
        kap: i32,
        tbl: &crate::dcb::ip_ccsd::IpHoleSelfEnergy,
        eps_ref: f64,
    ) -> Option<Arc<Mat<f64>>> {
        let key = (kap, eps_ref.to_bits());
        if let Ok(guard) = self.static_shift_cache.read() {
            if let Some(hit) = guard.get(&key) {
                return hit.clone();
            }
        }
        let computed = tbl.eval_static_triples_shift(eps_ref).map(Arc::new);
        match self.static_shift_cache.write() {
            Ok(mut guard) => guard.entry(key).or_insert(computed).clone(),
            Err(_) => computed,
        }
    }

    pub(in crate::dcb) fn with_triples_ref_omega(
        ip_tables: Arc<BTreeMap<i32, crate::dcb::ip_ccsd::IpHoleSelfEnergy>>,
        cbs_rem: Option<Arc<crate::dcb::fno::CoreHoleMp2CbsRemainder>>,
        ref_omega: f64,
    ) -> Self {
        let mut ctx = Self::new(ip_tables, cbs_rem);
        ctx.triples_ref_omega = Some(ref_omega);
        ctx
    }

    /// Return `true` iff `self` and `other` share the exact same IP self-energy tables, triples
    /// reference energy, and optional CBS core-hole remainder.
    pub(in crate::dcb) fn matches(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.ip_tables, &other.ip_tables)
            && self.triples_ref_omega.map(f64::to_bits) == other.triples_ref_omega.map(f64::to_bits)
            && match (&self.cbs_rem, &other.cbs_rem) {
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                (None, None) => true,
                _ => false,
            }
    }

    pub(in crate::dcb::cc) fn q_indices(
        &self,
        hbar: &RadialHBar<'_>,
    ) -> &BTreeMap<i32, super::hole_coupling::ChannelQIndex> {
        self.q_indices.get_or_init(|| {
            let mut map = BTreeMap::new();
            for (&kap, tbl) in self.ip_tables.iter() {
                if !tbl.is_zero() {
                    map.insert(kap, super::hole_coupling::ChannelQIndex::build(hbar, kap, tbl));
                }
            }
            map
        })
    }

    pub(in crate::dcb) fn read_cache(
        &self,
        kap: i32,
    ) -> Result<std::sync::RwLockReadGuard<'_, FastMap<u64, HoleSigmaPair>>> {
        let lock = self
            .cache
            .get(&kap)
            .ok_or_else(|| anyhow::anyhow!("missing IP hole cache for kappa={kap}"))?;
        lock.read().map_err(|e| anyhow::anyhow!("hole cache read lock: {e}"))
    }

    pub(in crate::dcb) fn eval_uncached(
        &self,
        kap: i32,
        hole_keys: &[(usize, i32)],
        tbl: &crate::dcb::ip_ccsd::IpHoleSelfEnergy,
        eps_c: f64,
    ) -> Result<HoleSigmaPair> {
        let (mut s, mut ds) = tbl.eval_sigma_and_overlap_diag(eps_c).map_err(anyhow::Error::msg)?;
        if let Some(rem) = self.cbs_rem.as_deref() {
            rem.add_channel_shift_and_overlap(kap, hole_keys, eps_c, &mut s, &mut ds)
                .map_err(anyhow::Error::msg)?;
        }
        Ok(if tbl.singles.len() == 1 {
            HoleSigmaPair::Scalar(s[0], ds[0])
        } else {
            HoleSigmaPair::Dense { sig: Arc::from(s), dsig: Arc::from(ds) }
        })
    }

    /// Look up or evaluate a sorted, deduplicated batch of clamped `eps_c.to_bits()` keys for
    /// channel `kap` with at most one read lock and one write lock acquisition. When `cache_misses`
    /// is `false` (transient self-consistency iterates), hits are reused without inserting new
    /// entries into the shared cache.
    pub(in crate::dcb) fn batch_lookup_or_eval(
        &self,
        kap: i32,
        hole_keys: &[(usize, i32)],
        tbl: &crate::dcb::ip_ccsd::IpHoleSelfEnergy,
        requests: &[u64],
        cache_misses: bool,
        out: &mut Vec<(u64, HoleSigmaPair)>,
    ) -> Result<()> {
        let lock = self
            .cache
            .get(&kap)
            .ok_or_else(|| anyhow::anyhow!("missing IP hole cache for kappa={kap}"))?;
        let mut misses: Vec<u64> = Vec::new();
        {
            let guard = lock.read().map_err(|e| anyhow::anyhow!("hole cache read lock: {e}"))?;
            for &bits in requests {
                if let Some(val) = guard.get(&bits) {
                    out.push((bits, val.clone()));
                } else {
                    misses.push(bits);
                }
            }
        }
        if misses.is_empty() {
            return Ok(());
        }
        let nh = tbl.singles.len();
        let eval_one = |bits: u64| -> Result<(u64, HoleSigmaPair)> {
            let eps_c = f64::from_bits(bits);
            let (mut s, mut ds) =
                tbl.eval_sigma_and_overlap_diag(eps_c).map_err(anyhow::Error::msg)?;
            if let Some(rem) = self.cbs_rem.as_deref() {
                rem.add_channel_shift_and_overlap(kap, hole_keys, eps_c, &mut s, &mut ds)
                    .map_err(anyhow::Error::msg)?;
            }
            let pair = if nh == 1 {
                HoleSigmaPair::Scalar(s[0], ds[0])
            } else {
                HoleSigmaPair::Dense { sig: Arc::from(s), dsig: Arc::from(ds) }
            };
            Ok((bits, pair))
        };
        #[cfg(not(target_arch = "wasm32"))]
        let computed: Vec<(u64, HoleSigmaPair)> = if misses.len() >= 256 {
            use rayon::prelude::*;
            misses.par_iter().copied().map(eval_one).collect::<Result<Vec<_>>>()?
        } else {
            misses.iter().copied().map(eval_one).collect::<Result<Vec<_>>>()?
        };
        #[cfg(target_arch = "wasm32")]
        let computed: Vec<(u64, HoleSigmaPair)> =
            misses.iter().copied().map(eval_one).collect::<Result<Vec<_>>>()?;
        for (bits, pair) in &computed {
            out.push((*bits, pair.clone()));
        }
        if cache_misses && !computed.is_empty() {
            let mut guard =
                lock.write().map_err(|e| anyhow::anyhow!("hole cache write lock: {e}"))?;
            if guard.len().saturating_add(computed.len()) > Self::MAX_CACHE_ENTRIES_PER_KAP {
                guard.clear();
            }
            for (bits, pair) in computed.into_iter().take(Self::MAX_CACHE_ENTRIES_PER_KAP) {
                guard.entry(bits).or_insert(pair);
            }
        }
        Ok(())
    }
}

/// Connected `DEA-EOM-CCSD` (`2p + 3p1h`) Hamiltonian for one angular momentum and parity `(J, pi)`.
pub struct DeaHamiltonian<'a> {
    pub(in crate::dcb::cc) hbar: Arc<RadialHBar<'a>>,
    pub j_tot: usize,
    pub parity: u8,
    max_j: usize,
    pub pairs: Vec<DeaPair>,
    pub(in crate::dcb::cc) triples_basis: Arc<Vec<Triple>>,
    pub triples: Vec<DeaTriple>,
    pub diagonal: Vec<f64>,
    pair_block: Mat<f64>,
    /// Hole Fock `-F_oo(i, j)` in `cs.core_indices` order, grouped by `triple_idx`.
    hole_fock: Mat<f64>,
    triple_hole_groups: Vec<Vec<(usize, usize)>>,
    /// Optional per-`3p1h` hole-relaxation self-energy matrix entries `(idx_out, idx_in, val)`
    /// from the exact `1h -> 2h1p -> 1h` (`3p1h -> 4p2h -> 3p1h`) IP-EOM-CCSD resolvent.
    hole_self_energy: Vec<(usize, usize, f64)>,
    /// Optional folded off-diagonal `2p <- 4p2h <- 3p1h` coupling entries `(p_idx_2p, t_idx_3p1h, val)`
    /// for non-`Spectral` (`Direct`) IP channels.
    hole_coupling_2p_3p1h: Vec<(usize, usize, f64)>,
    /// Static compact plans for `Spectral` IP channels assembling `hole_coupling_dense`.
    hole_coupling_spectral: Vec<super::hole_coupling::SpectralHoleCouplingChannel>,
    /// Column-major dense `np x nt` folded `2p <- 4p2h <- 3p1h` coupling matrix for `Spectral`
    /// IP channels at the current `omega_ref`, applied via BLAS-3 GEMM.
    hole_coupling_dense: Vec<f64>,
    /// Per-column owner `(ch_idx, gi, h_loc)` in `hole_coupling_spectral`, or `(u16::MAX, 0, 0)`.
    hole_coupling_col_owner: Vec<(u16, u32, u16)>,
    hole_ctx: Option<Arc<DeaHoleContext>>,
    hole_omega: Option<f64>,
    base_triple_diagonal: Vec<f64>,
    ladders: Vec<LadderChunk>,
    fock_sub: Vec<FockSubGroup>,
    rings: Vec<RingChunk>,
    three_body: Vec<ThreeBodySpectator>,
    coupling: Coupling2p3p1h,
    triple_groups: OnceLock<super::operator::TripleSpecIndex>,
    triple_particle_q_groups: OnceLock<super::operator::TripleParticleQIndex>,
}

impl<'a> DeaHamiltonian<'a> {
    /// Build a `DEA-EOM-CCSD` sector `(j_tot, parity)` on the converged closed-shell `X^{2+}` core.
    pub fn new(cs: &'a CoulombSpace, core: &'a CcsdCore, j_tot: usize, parity: u8) -> Result<Self> {
        Self::new_for_max_j(cs, core, j_tot, parity, j_tot.max(3))
    }

    /// Build a `DEA-EOM-CCSD` sector pruning the shared 3-particle parentage basis to angular
    /// momenta reachable from sectors with `J <= max_j.max(j_tot)`.
    #[doc(hidden)]
    pub fn new_for_max_j(
        cs: &'a CoulombSpace,
        core: &'a CcsdCore,
        j_tot: usize,
        parity: u8,
        max_j: usize,
    ) -> Result<Self> {
        let hbar = RadialHBar::checked(cs, core)?;
        let max_j_eff = max_j.max(j_tot);
        let max_core_j2 =
            cs.core_indices.iter().map(|&c| (2.0 * cs.orbs[c].j).round() as i32).max().unwrap_or(0);
        let max_j2 = 2 * (max_j_eff as i32) + max_core_j2;
        let triples_basis = Arc::new(triples_max_j2(cs, &cs.virt_indices, max_j2));
        Self::from_shared(hbar, triples_basis, j_tot, parity, max_j_eff)
    }

    /// Build another `(j_tot, parity)` sector reusing `RadialHBar` and (when `j_tot <= max_j`)
    /// the shared 3-particle parentage basis.
    pub fn with_symmetry(&self, j_tot: usize, parity: u8) -> Result<Self> {
        let (triples_basis, max_j) = if j_tot <= self.max_j {
            (self.triples_basis.clone(), self.max_j)
        } else {
            let max_core_j2 = self
                .hbar
                .cs
                .core_indices
                .iter()
                .map(|&c| (2.0 * self.hbar.cs.orbs[c].j).round() as i32)
                .max()
                .unwrap_or(0);
            let max_j2 = 2 * (j_tot as i32) + max_core_j2;
            (Arc::new(triples_max_j2(self.hbar.cs, &self.hbar.cs.virt_indices, max_j2)), j_tot)
        };
        Self::from_shared(self.hbar.clone(), triples_basis, j_tot, parity, max_j)
    }

    pub(in crate::dcb::cc) fn from_shared(
        hbar: Arc<RadialHBar<'a>>,
        triples_basis: Arc<Vec<Triple>>,
        j_tot: usize,
        parity: u8,
        max_j: usize,
    ) -> Result<Self> {
        ensure!(parity <= 1, "parity must be 0 or 1");
        // Precompute dense per-channel dressed pair matrices once on the shared `RadialHBar` so
        // every DEA sector and Davidson matvec runs dense BLAS-3 GEMMs instead of repeated
        // factorized `virtual_ladder` contractions.
        hbar.ladders.prepare_virtual_matrices();
        let cs = hbar.cs;
        let jf = j_tot as f64;
        let par = usize::from(parity);

        // 1. Enumerate canonical `2p` states `|(a b)_J>` (`a <= b`).
        let mut pairs = Vec::new();
        for (ia, &a) in cs.virt_indices.iter().enumerate() {
            for &b in &cs.virt_indices[ia..] {
                let (oa, ob) = (&cs.orbs[a], &cs.orbs[b]);
                if (oa.l + ob.l) % 2 != par || !triangle(oa.j, ob.j, jf) {
                    continue;
                }
                if a == b && !j_tot.is_multiple_of(2) {
                    continue;
                }
                pairs.push(DeaPair { a, b });
            }
        }

        // 2. Enumerate canonical `3p1h` states `|T(J_p), \tilde{i}; J>`.
        let mut triples_vec = Vec::new();
        for (t_idx, t) in triples_basis.iter().enumerate() {
            let t_par =
                (cs.orbs[t.shells[0]].l + cs.orbs[t.shells[1]].l + cs.orbs[t.shells[2]].l) % 2;
            let jp = 0.5 * f64::from(t.j2);
            for &i in &cs.core_indices {
                let oi = &cs.orbs[i];
                if (t_par + oi.l) % 2 != par || !triangle(jp, oi.j, jf) {
                    continue;
                }
                triples_vec.push(DeaTriple { triple: t_idx, i });
            }
        }

        // 3. Diagonal preconditioner (bare orbital energies; refined with exact `2p` diagonal below).
        let e = |p: usize| cs.orbs[p].energy_au;
        let mut diagonal: Vec<f64> = Vec::with_capacity(pairs.len() + triples_vec.len());
        for p in &pairs {
            diagonal.push(e(p.a) + e(p.b));
        }
        for dt in &triples_vec {
            let s = triples_basis[dt.triple].shells;
            diagonal.push(e(s[0]) + e(s[1]) + e(s[2]) - e(dt.i));
        }

        // 4. Exact dense `2p -> 2p` block (via `hbar.ladders.particle_action`, which includes both
        //    virtual Fock lines and the full dressed `W_vvvv + T_2 g_oovv` particle ladder).
        let pair_block = if pairs.is_empty() {
            Mat::zeros(0, 0)
        } else {
            let (ch, _, rows) = hbar.ladders.particle_row(j_tot, pairs[0].a, pairs[0].b);
            let mut map = Vec::with_capacity(pairs.len());
            for (idx, p) in pairs.iter().enumerate() {
                let (c2, row, _) = hbar.ladders.particle_row(j_tot, p.a, p.b);
                debug_assert_eq!(c2, ch);
                map.push((idx, row));
            }
            let block = if let Some(mat) = hbar.ladders.virtual_matrix(ch) {
                Mat::from_fn(pairs.len(), pairs.len(), |r, c| mat[(map[r].1, map[c].1)])
            } else {
                let mut eye = Mat::zeros(rows, pairs.len());
                for &(idx, row) in &map {
                    eye[(row, idx)] = 1.0;
                }
                let mut out = Mat::zeros(rows, pairs.len());
                hbar.ladders.particle_action(ch, &eye, &mut out, false);
                Mat::from_fn(pairs.len(), pairs.len(), |r, c| out[(map[r].1, c)])
            };
            for i in 0..pairs.len() {
                diagonal[i] = block[(i, i)];
            }
            block
        };

        // 5. Hole Fock `-F_oo` grouped by `triple` index.
        let nc = cs.core_indices.len();
        let hole_fock =
            Mat::from_fn(nc, nc, |r, c| -hbar.f(cs.core_indices[r], cs.core_indices[c]));
        let mut by_triple: BTreeMap<usize, Vec<(usize, usize)>> = BTreeMap::new();
        for (idx, dt) in triples_vec.iter().enumerate() {
            by_triple.entry(dt.triple).or_default().push((idx, hbar.pos[dt.i]));
        }
        let triple_hole_groups: Vec<_> = by_triple.into_values().collect();

        // 6-10. Precompute `3p1h` contraction plans and `2p <-> 3p1h` couplings (parallel on native).
        #[cfg(not(target_arch = "wasm32"))]
        let (ladders, fock_sub, rings, three_body, coupling) = {
            let ((rings, fock_sub), (coupling, (ladders, three_body))) = rayon::join(
                || {
                    rayon::join(
                        || plan_rings(&hbar, &triples_basis, &triples_vec, jf),
                        || plan_fock_sub(&hbar, &triples_basis, &triples_vec),
                    )
                },
                || {
                    rayon::join(
                        || {
                            plan_coupling_2p_3p1h(
                                &hbar,
                                &pairs,
                                &triples_basis,
                                &triples_vec,
                                j_tot,
                            )
                        },
                        || {
                            rayon::join(
                                || plan_ladders(&hbar, &triples_basis, &triples_vec),
                                || plan_three_body(&hbar, &triples_basis, &triples_vec, jf),
                            )
                        },
                    )
                },
            );
            (ladders, fock_sub, rings, three_body, coupling)
        };
        #[cfg(target_arch = "wasm32")]
        let (ladders, fock_sub, rings, three_body, coupling) = (
            plan_ladders(&hbar, &triples_basis, &triples_vec),
            plan_fock_sub(&hbar, &triples_basis, &triples_vec),
            plan_rings(&hbar, &triples_basis, &triples_vec, jf),
            plan_three_body(&hbar, &triples_basis, &triples_vec, jf),
            plan_coupling_2p_3p1h(&hbar, &pairs, &triples_basis, &triples_vec, j_tot),
        );

        let mut ham = Self {
            hbar,
            j_tot,
            parity,
            max_j,
            pairs,
            triples_basis,
            triples: triples_vec,
            diagonal,
            pair_block,
            hole_fock,
            triple_hole_groups,
            hole_self_energy: Vec::new(),
            hole_coupling_2p_3p1h: Vec::new(),
            hole_coupling_spectral: Vec::new(),
            hole_coupling_dense: Vec::new(),
            hole_coupling_col_owner: Vec::new(),
            hole_ctx: None,
            hole_omega: None,
            base_triple_diagonal: Vec::new(),
            ladders,
            fock_sub,
            rings,
            three_body,
            coupling,
            triple_groups: OnceLock::new(),
            triple_particle_q_groups: OnceLock::new(),
        };
        ham.refresh_exact_triple_diagonal();
        Ok(ham)
    }

    /// Populate `self.diagonal[np..]` with the exact `<T, i | H_{3p1h} | T, i>` matrix diagonal
    /// (excluding `hole_self_energy`) for both exact Davidson preconditioning and interacting
    /// `3p1h -> 4p2h -> 3p1h` spectator energies.
    fn refresh_exact_triple_diagonal(&mut self) {
        let np = self.pairs.len();
        let nt = self.triples.len();
        if nt == 0 {
            return;
        }
        let diag = &mut self.diagonal[np..];
        diag.fill(0.0);

        // 1. Hole Fock `-F_oo(i, i)`
        for group in &self.triple_hole_groups {
            for &(idx, ha) in group {
                diag[idx] += self.hole_fock[(ha, ha)];
            }
        }

        // Helper for `y[idx] += sign * sum_{a,b in col, idx_a==idx_b==idx} w_a * M[(r_a, r_b)] * w_b`.
        fn accum_panel(
            diag: &mut [f64],
            scratch: &mut Vec<(usize, usize, f64)>,
            panel: &CsrPanel,
            mat: &Mat<f64>,
            sign: f64,
        ) {
            for c in 0..panel.ncols() {
                let col = panel.col(c);
                if col.is_empty() {
                    continue;
                }
                scratch.clear();
                for leg in col {
                    scratch.push((leg.index, leg.row, leg.weight));
                }
                scratch.sort_unstable_by_key(|&(idx, _, _)| idx);
                let mut i = 0;
                while i < scratch.len() {
                    let idx = scratch[i].0;
                    let mut j = i + 1;
                    while j < scratch.len() && scratch[j].0 == idx {
                        j += 1;
                    }
                    let mut sum = 0.0;
                    for &(_, ra, wa) in &scratch[i..j] {
                        for &(_, rb, wb) in &scratch[i..j] {
                            sum += wa * wb * mat[(ra, rb)];
                        }
                    }
                    diag[idx] += sign * sum;
                    i = j;
                }
            }
        }

        let eval_ladders_fock = || -> Vec<f64> {
            let mut out = vec![0.0_f64; nt];
            let mut scratch = Vec::new();
            let mut lad_mats: HashMap<usize, Mat<f64>> = HashMap::new();
            for g in &self.ladders {
                if let Some(mat) = self.hbar.ladders.virtual_matrix(g.channel) {
                    accum_panel(&mut out, &mut scratch, &g.panel, mat, 1.0);
                } else {
                    let mat = lad_mats.entry(g.channel).or_insert_with(|| {
                        let rows = g.rows;
                        let mut eye = Mat::<f64>::zeros(rows, rows);
                        for r in 0..rows {
                            eye[(r, r)] = 1.0;
                        }
                        let mut m = Mat::<f64>::zeros(rows, rows);
                        self.hbar.ladders.particle_action(g.channel, &eye, &mut m, false);
                        m
                    });
                    accum_panel(&mut out, &mut scratch, &g.panel, mat, 1.0);
                }
            }
            for g in &self.fock_sub {
                accum_panel(&mut out, &mut scratch, &g.panel, &g.fvv, -1.0);
            }
            out
        };
        let eval_rings_3b = || -> Vec<f64> {
            let mut out = vec![0.0_f64; nt];
            let mut scratch = Vec::new();
            for chunk in &self.rings {
                let ph = &self.hbar.core.hbar.w_ph_bar[chunk.rank][chunk.parity];
                accum_panel(&mut out, &mut scratch, &chunk.panel, ph.mat(), 1.0);
            }
            let mut tb_rows: Vec<(usize, usize)> = Vec::new();
            for g in &self.three_body {
                let nh = g.hole_g.ncols();
                tb_rows.clear();
                for (row, &idx) in g.entries.iter().enumerate() {
                    tb_rows.push((idx, row));
                }
                tb_rows.sort_unstable_by_key(|&(idx, _)| idx);
                let mut i = 0;
                while i < tb_rows.len() {
                    let idx = tb_rows[i].0;
                    let mut j = i + 1;
                    while j < tb_rows.len() && tb_rows[j].0 == idx {
                        j += 1;
                    }
                    let mut sum = 0.0;
                    for h in 0..nh {
                        let (mut st, mut sg) = (0.0, 0.0);
                        for &(_, row) in &tb_rows[i..j] {
                            st += g.hole_t[(row, h)];
                            sg += g.hole_g[(row, h)];
                        }
                        sum += st * sg;
                    }
                    out[idx] -= sum;
                    i = j;
                }
            }
            out
        };

        #[cfg(not(target_arch = "wasm32"))]
        let (d_lf, d_r3) = rayon::join(eval_ladders_fock, eval_rings_3b);
        #[cfg(target_arch = "wasm32")]
        let (d_lf, d_r3) = (eval_ladders_fock(), eval_rings_3b());
        for idx in 0..nt {
            diag[idx] += d_lf[idx] + d_r3[idx];
        }
        self.base_triple_diagonal = self.diagonal[np..].to_vec();
    }

    pub(super) fn triple_groups(&self) -> &super::operator::TripleSpecIndex {
        self.triple_groups.get_or_init(|| super::operator::build_triple_spec_index(self))
    }

    pub(super) fn triple_particle_q_groups(&self) -> &super::operator::TripleParticleQIndex {
        self.triple_particle_q_groups
            .get_or_init(|| super::operator::build_triple_particle_q_index(self))
    }

    pub(in crate::dcb) fn warm_triple_indices(&self) {
        let _ = self.triple_groups();
        if self.hole_ctx.is_some() {
            let _ = self.triple_particle_q_groups();
        }
    }

    pub(super) fn hole_context(&self) -> Option<&DeaHoleContext> {
        self.hole_ctx.as_deref()
    }

    pub(super) fn triple_hole_groups(&self) -> &[Vec<(usize, usize)>] {
        &self.triple_hole_groups
    }

    pub(in crate::dcb::cc) fn hole_context_arc(&self) -> Option<Arc<DeaHoleContext>> {
        self.hole_ctx.clone()
    }

    pub(in crate::dcb) fn hole_omega(&self) -> Option<f64> {
        self.hole_omega
    }

    /// Exact biorthogonal norm squared `1 + <L_Q | R_Q>` of the folded `(2p + 3p1h) + 4p2h`
    /// eigenstate (`1.0` when IP hole self-energy is disabled).
    pub(crate) fn folded_norm_sq(&self, root: &DeaRoot) -> Result<f64> {
        self.folded_norm_sq_with_bra_cache(root, None)
    }

    pub(crate) fn folded_norm_sq_with_bra_cache(
        &self,
        root: &DeaRoot,
        bra_cache: Option<&super::operator::BraFoldedCache>,
    ) -> Result<f64> {
        ensure!(root.sector == (self.j_tot, self.parity), "DEA root sector mismatch");
        ensure!(root.basis_key == self.hbar.key, "DEA root reference mismatch");
        ensure!(
            root.left.len() == self.dimension() && root.state.right.len() == self.dimension(),
            "DEA root dimension mismatch"
        );
        let Some(ctx) = &self.hole_ctx else {
            return Ok(1.0);
        };
        let omega = root.hole_omega.or(self.hole_omega).ok_or_else(|| {
            anyhow::anyhow!("missing DEA(4p2h) evaluation energy for folded norm")
        })?;
        ensure!(omega.is_finite(), "non-finite DEA(4p2h) evaluation energy {omega}");
        let np = self.pairs.len();
        let l2 = &root.left[..np];
        let has_l2 = l2.iter().any(|&v| v != 0.0);
        let l3 = &root.left[np..];
        let r3 = &root.state.right[np..];
        let cs = self.hbar.cs;
        // Pass 1: collect unique clamped `eps_t.to_bits()` keys per `kappa` channel so the shared
        // cache is resolved with a single batched call per channel instead of per-group locking.
        type ActiveHoleGroup = (f64, Vec<(i32, usize, usize)>);
        let mut reqs_by_kap: BTreeMap<i32, Vec<u64>> = BTreeMap::new();
        let mut active_groups: Vec<ActiveHoleGroup> = Vec::new();
        for group in &self.triple_hole_groups {
            if group.is_empty() {
                continue;
            }
            if group.iter().all(|&(idx, _)| r3[idx] == 0.0)
                || (!has_l2 && group.iter().all(|&(idx, _)| l3[idx] == 0.0))
            {
                continue;
            }
            let triple_id = self.triples[group[0].0].triple;
            let s = self.triples_basis[triple_id].shells;
            let e_3p = cs.orbs[s[0]].energy_au + cs.orbs[s[1]].energy_au + cs.orbs[s[2]].energy_au;
            let eps_t = omega - e_3p;
            let mut group_items: Vec<(i32, usize, usize)> = Vec::with_capacity(group.len());
            for &(idx, _) in group {
                let cid = self.triples[idx].i;
                group_items.push((cs.orbs[cid].kappa, idx, cid));
            }
            group_items.sort_unstable_by_key(|&(kap, _, _)| kap);
            let mut start = 0usize;
            let mut any_kept = false;
            while start < group_items.len() {
                let kap = group_items[start].0;
                let mut end = start + 1;
                while end < group_items.len() && group_items[end].0 == kap {
                    end += 1;
                }
                let list = &group_items[start..end];
                start = end;
                let Some(tbl) = ctx.ip_tables.get(&kap) else { continue };
                // When `eps_t > tbl.eps_max`, `H_eff(omega)` clamps `Sigma` to the constant
                // `Sigma(tbl.eps_max)`, so `-d Sigma_eff / d omega == 0` identically.
                if eps_t > tbl.eps_max {
                    continue;
                }
                let has_r_list = list.iter().any(|&(_, idx, _)| r3[idx] != 0.0);
                let has_l3_list = list.iter().any(|&(_, idx, _)| l3[idx] != 0.0);
                if !has_r_list || (!has_l2 && !has_l3_list) {
                    continue;
                }
                if has_l3_list {
                    reqs_by_kap.entry(kap).or_default().push(eps_t.to_bits());
                }
                any_kept = true;
            }
            if any_kept {
                active_groups.push((eps_t, group_items));
            }
        }
        let mut resolved_by_kap: BTreeMap<i32, HashMap<u64, HoleSigmaPair>> = BTreeMap::new();
        let mut batch_out: Vec<(u64, HoleSigmaPair)> = Vec::new();
        for (kap, mut bits) in reqs_by_kap {
            let tbl = &ctx.ip_tables[&kap];
            let hole_keys: Vec<(usize, i32)> =
                tbl.singles.iter().map(|&cid| (cs.orbs[cid].n, kap)).collect();
            bits.sort_unstable();
            bits.dedup();
            batch_out.clear();
            ctx.batch_lookup_or_eval(kap, &hole_keys, tbl, &bits, true, &mut batch_out)?;
            let map: HashMap<u64, HoleSigmaPair> = batch_out.drain(..).collect();
            resolved_by_kap.insert(kap, map);
        }
        // Pass 2: accumulate `q_norm` lock-free from the local resolved maps.
        let mut q_norm = 0.0_f64;
        let pair_lut = if has_l2 {
            let n_orb = cs.orbs.len();
            let mut lut = vec![usize::MAX; n_orb * n_orb];
            for (idx, p) in self.pairs.iter().enumerate() {
                lut[p.a * n_orb + p.b] = idx;
            }
            Some(lut)
        } else {
            None
        };
        let q_indices = has_l2.then(|| ctx.q_indices(&self.hbar));
        for (eps_t, group_items) in active_groups {
            let bits = eps_t.to_bits();
            let mut start = 0usize;
            while start < group_items.len() {
                let kap = group_items[start].0;
                let mut end = start + 1;
                while end < group_items.len() && group_items[end].0 == kap {
                    end += 1;
                }
                let list = &group_items[start..end];
                start = end;
                let Some(tbl) = ctx.ip_tables.get(&kap) else { continue };
                if eps_t > tbl.eps_max {
                    continue;
                }
                let has_r = list.iter().any(|&(_, idx, _)| r3[idx] != 0.0);
                if !has_r {
                    continue;
                }
                if list.iter().any(|&(_, idx, _)| l3[idx] != 0.0) {
                    match &resolved_by_kap[&kap][&bits] {
                        HoleSigmaPair::Scalar(_, w00) => {
                            let c_target = tbl.singles[0];
                            for &(_, idx_a, ca) in list {
                                if ca != c_target {
                                    continue;
                                }
                                let la = l3[idx_a];
                                if la == 0.0 {
                                    continue;
                                }
                                for &(_, idx_b, cb) in list {
                                    if cb == c_target {
                                        q_norm += la * (*w00) * r3[idx_b];
                                    }
                                }
                            }
                        }
                        HoleSigmaPair::Dense { dsig, .. } => {
                            let nh = tbl.singles.len();
                            for &(_, idx_a, ca) in list {
                                let Some(ra) = tbl.singles.iter().position(|&id| id == ca) else {
                                    continue;
                                };
                                let la = l3[idx_a];
                                if la == 0.0 {
                                    continue;
                                }
                                for &(_, idx_b, cb) in list {
                                    let Some(rb) = tbl.singles.iter().position(|&id| id == cb)
                                    else {
                                        continue;
                                    };
                                    q_norm += la * dsig[ra * nh + rb] * r3[idx_b];
                                }
                            }
                        }
                    }
                }
                if let (Some(lut), Some(q_map)) = (pair_lut.as_deref(), q_indices) {
                    if let Some(q_idx_tbl) = q_map.get(&kap) {
                        let triple_id = self.triples[list[0].1].triple;
                        if let Some(pre) = bra_cache {
                            if tbl.spectral_basis().is_some() {
                                if let Some(lt) = pre.get_l_tilde(triple_id, kap, true) {
                                    let mut r3_loc = vec![0.0_f64; tbl.singles.len()];
                                    for &(_, idx_b, cb) in list {
                                        if let Some(rb) =
                                            tbl.singles.iter().position(|&id| id == cb)
                                        {
                                            r3_loc[rb] += r3[idx_b];
                                        }
                                    }
                                    if let Some(rt) = tbl.eval_spectral_right_tilde(&r3_loc, eps_t)
                                    {
                                        q_norm += lt
                                            .iter()
                                            .zip(&rt)
                                            .map(|(&a, &b)| (a * b).re)
                                            .sum::<f64>();
                                    }
                                }
                                continue;
                            }
                        }
                        let u_proj = super::hole_coupling::eval_bra_2p_to_q_proj(
                            &self.hbar,
                            self.j_tot,
                            lut,
                            l2,
                            &self.triples_basis[triple_id],
                            kap,
                            q_idx_tbl,
                            tbl,
                        );
                        if u_proj.iter().any(|&v| v != 0.0) {
                            let mut r3_loc = vec![0.0_f64; tbl.singles.len()];
                            for &(_, idx_b, cb) in list {
                                if let Some(rb) = tbl.singles.iter().position(|&id| id == cb) {
                                    r3_loc[rb] += r3[idx_b];
                                }
                            }
                            if let Some(ov) = tbl.eval_spectral_overlap_m(&u_proj, &r3_loc, eps_t) {
                                q_norm += ov;
                            } else {
                                let (_, dr) =
                                    tbl.eval_right_resolvent(eps_t).map_err(anyhow::Error::msg)?;
                                for (r, &uv) in u_proj.iter().enumerate() {
                                    if uv != 0.0 {
                                        let mut s = 0.0;
                                        for (c, &rc) in r3_loc.iter().enumerate() {
                                            s += dr[(r, c)] * rc;
                                        }
                                        q_norm += uv * s;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        let total = 1.0 + q_norm;
        ensure!(total.is_finite() && total > 0.0, "invalid folded DEA(4p2h) norm squared {total}");
        Ok(total)
    }

    pub fn dimension(&self) -> usize {
        self.diagonal.len()
    }

    pub fn n_pairs(&self) -> usize {
        self.pairs.len()
    }

    pub fn n_triples(&self) -> usize {
        self.triples.len()
    }

    /// Build and attach the folded `4p2h` (`IP-EOM-CCSD + IP(T)(a)*`) core-hole self-energy
    /// evaluated at `omega_ref` (typically [`Self::first_ionization_threshold`]) using the same
    /// prescription as the `TwoValenceDea` driver.
    pub fn enable_ip_hole_self_energy(&mut self, omega_ref: f64) -> Result<()> {
        let ip_tables =
            Arc::new(crate::dcb::ip_ccsd::IpHoleSelfEnergy::build_all_with_triples_checked(
                self.hbar.cs,
                self.hbar.core,
                &|| Ok(()),
            )?);
        let ctx = Arc::new(DeaHoleContext::with_triples_ref_omega(ip_tables, None, omega_ref));
        self.set_hole_context(ctx, omega_ref)
    }

    /// Build and attach the pure `CCSD`-level folded `4p2h` (`IP-EOM-CCSD`, `1h -> 2h1p -> 1h`)
    /// core-hole self-energy evaluated at `omega_ref`, using adaptive two-sided Block-Arnoldi
    /// projection (`O(m n_2^2)`) without `5p3h` (`3h2p`) triples overhead.
    pub fn enable_ip_ccsd_hole_self_energy(&mut self, omega_ref: f64) -> Result<()> {
        let mut map = BTreeMap::new();
        for (&kap, ids) in &self.hbar.cs.core_by_kap {
            map.insert(
                kap,
                crate::dcb::ip_ccsd::IpHoleSelfEnergy::build(self.hbar.cs, self.hbar.core, ids[0])
                    .map_err(anyhow::Error::msg)?,
            );
        }
        let ctx = Arc::new(DeaHoleContext::new(Arc::new(map), None));
        self.set_hole_context(ctx, omega_ref)
    }

    /// Share an already-built folded `4p2h` hole self-energy context from `other` onto `self`
    /// evaluated at `omega_ref`, avoiding rebuilding `IpHoleSelfEnergy` across sibling sectors.
    pub fn attach_ip_hole_self_energy_from(
        &mut self,
        other: &DeaHamiltonian<'_>,
        omega_ref: f64,
    ) -> Result<()> {
        ensure!(
            self.hbar.key == other.hbar.key,
            "cannot share IP hole self-energy across mismatched closed-shell CCSD references"
        );
        let ctx = other.hole_ctx.clone().ok_or_else(|| {
            anyhow::anyhow!("source DEA sector has no attached IP hole self-energy")
        })?;
        self.set_hole_context(ctx, omega_ref)
    }

    /// Dress a reduced one-body operator for `self`, automatically attaching folded `4p2h` IP
    /// hole-operator response when `self` has an active IP hole self-energy context without an
    /// external CBS remainder.
    pub fn dress_operator(
        &self,
        rank: usize,
        parity: u8,
        reduced: &[f64],
    ) -> Result<super::operator::DressedDeaOperator> {
        if let Some(ctx) = &self.hole_ctx {
            ensure!(
                ctx.cbs_rem.is_none(),
                "DEA sector has a CBS core-hole remainder; use DressedDeaOperator::for_sector_with_hole_response with the CBS operator"
            );
            super::operator::DressedDeaOperator::for_sector_with_hole_response(
                self,
                rank,
                parity,
                reduced,
                &ctx.ip_tables,
                None,
            )
        } else {
            super::operator::DressedDeaOperator::for_sector(self, rank, parity, reduced)
        }
    }

    /// Evaluate exact core-relaxed diagonal reduced matrix elements (fixed-core `Obar` plus
    /// closed-shell `X^{2+}` core-field polarization response, with zero-double-counting folded
    /// `4p2h` terms whenever IP hole self-energy is active) for a batch of states and even-parity
    /// rank-1 / rank-2 operators, sharing one Krylov subspace per tensor rank.
    pub fn relaxed_moments_batch(
        &self,
        states: &[(&DeaHamiltonian<'_>, &DeaRoot)],
        rank1_ops: &[&[f64]],
        rank2_ops: &[&[f64]],
    ) -> Result<super::operator::DeaRelaxedMomentBatch> {
        self.relaxed_moments_batch_with_tol(states, rank1_ops, rank2_ops, 1e-13)
    }

    /// Variant of [`Self::relaxed_moments_batch`] with configurable closed-shell core-field GMRES
    /// tolerance (clamped to `[1e-13, 1e-6]`).
    pub fn relaxed_moments_batch_with_tol(
        &self,
        states: &[(&DeaHamiltonian<'_>, &DeaRoot)],
        rank1_ops: &[&[f64]],
        rank2_ops: &[&[f64]],
        tol: f64,
    ) -> Result<super::operator::DeaRelaxedMomentBatch> {
        super::operator::dea_relaxed_moments_batch_with_tol(self, states, rank1_ops, rank2_ops, tol)
    }

    /// Evaluate fixed-core and core-relaxed diagonal reduced matrix elements for one root using
    /// precomputed dressed operators and core-field responses, building at most one
    /// `BraFoldedCache` and one `DeaTransitionDensity` per tensor rank.
    pub fn evaluate_relaxed_root_moments(
        &self,
        root: &DeaRoot,
        rank1_fixed: &[&super::operator::DressedDeaOperator],
        rank1_relaxed: &[(
            &super::operator::DressedDeaOperator,
            &super::operator::DeaCoreFieldResponse,
        )],
        rank2_relaxed: &[(
            &super::operator::DressedDeaOperator,
            &super::operator::DeaCoreFieldResponse,
        )],
    ) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
        super::operator::dea_evaluate_relaxed_root_moments(
            self,
            root,
            rank1_fixed,
            rank1_relaxed,
            rank2_relaxed,
        )
    }

    /// Add the exact `1h -> 2h1p -> 1h` (`3p1h -> 4p2h -> 3p1h`) IP-EOM-CCSD hole self-energy
    /// evaluated at `eps_T = omega_ref - E_3p(T)` for each `3p1h` state `|T, i>`, optionally
    /// augmented by the exact bare MP2 FNO-to-CBS core-hole basis-set remainder `cbs_rem`.
    #[cfg(test)]
    pub(crate) fn set_ip_hole_self_energy(
        &mut self,
        ip_tables: Arc<BTreeMap<i32, crate::dcb::ip_ccsd::IpHoleSelfEnergy>>,
        cbs_rem: Option<Arc<crate::dcb::fno::CoreHoleMp2CbsRemainder>>,
        omega_ref: f64,
    ) -> Result<()> {
        let ctx = Arc::new(DeaHoleContext::new(ip_tables, cbs_rem));
        self.set_hole_context(ctx, omega_ref)
    }

    /// Attach a shared `DeaHoleContext` and evaluate the folded `4p2h` hole self-energy at
    /// `omega_ref` so independent sectors, root-consistent iterations, and subsequent transition
    /// densities reuse a single memoized `(Sigma_kap, -d Sigma_kap / d eps)` table.
    pub(in crate::dcb) fn set_hole_context(
        &mut self,
        ctx: Arc<DeaHoleContext>,
        omega_ref: f64,
    ) -> Result<()> {
        let cs = self.hbar.cs;
        self.hole_coupling_spectral.clear();
        self.hole_coupling_dense.clear();
        self.hole_coupling_col_owner.clear();
        let np = self.pairs.len();
        let nt = self.triples.len();
        if np > 0 && nt > 0 {
            let n_orb = cs.orbs.len();
            let mut pair_lut = vec![usize::MAX; n_orb * n_orb];
            for (idx, p) in self.pairs.iter().enumerate() {
                pair_lut[p.a * n_orb + p.b] = idx;
            }
            let q_indices = ctx.q_indices(&self.hbar);
            for (&kap_x, tbl) in ctx.ip_tables.iter() {
                let Some(q_idx_tbl) = q_indices.get(&kap_x) else {
                    continue;
                };
                if let Some(ch) = super::hole_coupling::SpectralHoleCouplingChannel::build_static(
                    &self.hbar,
                    self.j_tot,
                    np,
                    &pair_lut,
                    &self.triples_basis,
                    &self.triples,
                    &self.triple_hole_groups,
                    kap_x,
                    q_idx_tbl,
                    tbl,
                ) {
                    self.hole_coupling_spectral.push(ch);
                }
            }
            if !self.hole_coupling_spectral.is_empty() {
                let mut owners = vec![(u16::MAX, 0u32, 0u16); nt];
                for (ch_idx, ch) in self.hole_coupling_spectral.iter().enumerate() {
                    assert!(
                        ch_idx < usize::from(u16::MAX),
                        "spectral channel index {ch_idx} collides with u16::MAX sentinel"
                    );
                    let ch_u16 = ch_idx as u16;
                    for (gi, (_, _, holes)) in ch.groups.iter().enumerate() {
                        let gi_u32 = u32::try_from(gi).expect("gi fits in u32");
                        for &(t_idx, h_loc) in holes {
                            debug_assert_eq!(owners[t_idx].0, u16::MAX);
                            owners[t_idx] =
                                (ch_u16, gi_u32, u16::try_from(h_loc).expect("h_loc fits in u16"));
                        }
                    }
                }
                self.hole_coupling_col_owner = owners;
                self.hole_coupling_dense = vec![0.0_f64; np * nt];
            }
        }
        self.hole_ctx = Some(ctx);
        self.set_hole_energy(omega_ref)
    }

    /// Re-evaluate the folded `4p2h` hole self-energy block and `3p1h` diagonal at `omega_ref`
    /// without rebuilding `ladders`, `rings`, `three_body`, or `2p <-> 3p1h` contraction plans.
    pub(in crate::dcb) fn set_hole_energy(&mut self, omega_ref: f64) -> Result<()> {
        self.set_hole_energy_inner(omega_ref, true)
    }

    /// Populate the shared `DeaHoleContext` cache for every clamped `(omega_ref - E_3p)` key of
    /// this sector without rebuilding `hole_self_energy` or `hole_coupling_dense`.
    fn warm_hole_cache_for_omega(&self, omega_ref: f64) -> Result<()> {
        let Some(ctx) = self.hole_ctx.as_ref() else {
            return Ok(());
        };
        let cs = self.hbar.cs;
        let mut req_by_kap: BTreeMap<i32, Vec<u64>> = BTreeMap::new();
        for group in &self.triple_hole_groups {
            if group.is_empty() {
                continue;
            }
            let triple_id = self.triples[group[0].0].triple;
            let s = self.triples_basis[triple_id].shells;
            let e_3p = cs.orbs[s[0]].energy_au + cs.orbs[s[1]].energy_au + cs.orbs[s[2]].energy_au;
            let eps_t = omega_ref - e_3p;
            for &(idx, _) in group {
                let kap = cs.orbs[self.triples[idx].i].kappa;
                if let Some(tbl) = ctx.ip_tables.get(&kap) {
                    req_by_kap.entry(kap).or_default().push(eps_t.min(tbl.eps_max).to_bits());
                }
            }
        }
        let mut resolved: Vec<(u64, HoleSigmaPair)> = Vec::new();
        for (kap, mut bits) in req_by_kap {
            let tbl = &ctx.ip_tables[&kap];
            bits.sort_unstable();
            bits.dedup();
            let hole_keys: Vec<(usize, i32)> =
                tbl.singles.iter().map(|&cid| (cs.orbs[cid].n, kap)).collect();
            resolved.clear();
            ctx.batch_lookup_or_eval(kap, &hole_keys, tbl, &bits, true, &mut resolved)?;
        }
        Ok(())
    }

    fn set_hole_energy_inner(&mut self, omega_ref: f64, cache_entries: bool) -> Result<()> {
        ensure!(omega_ref.is_finite(), "non-finite DEA(4p2h) evaluation energy {omega_ref}");
        let ctx = self
            .hole_ctx
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("set_hole_energy requires an attached DeaHoleContext"))?
            .clone();
        if ctx.ip_tables.values().any(|t| t.has_triples()) {
            ensure!(
                ctx.triples_ref_omega.is_some(),
                "DEA(4p2h)+IP(T)(a)* requires triples_ref_omega on DeaHoleContext"
            );
        }
        let cs = self.hbar.cs;
        let np = self.pairs.len();
        if !self.base_triple_diagonal.is_empty() {
            self.diagonal[np..].copy_from_slice(&self.base_triple_diagonal);
        }
        self.hole_self_energy.clear();
        self.hole_coupling_2p_3p1h.clear();

        let mut req_by_kap: BTreeMap<i32, Vec<u64>> = BTreeMap::new();
        for group in &self.triple_hole_groups {
            if group.is_empty() {
                continue;
            }
            let triple_id = self.triples[group[0].0].triple;
            let s = self.triples_basis[triple_id].shells;
            let e_3p = cs.orbs[s[0]].energy_au + cs.orbs[s[1]].energy_au + cs.orbs[s[2]].energy_au;
            let eps_t = omega_ref - e_3p;
            for &(idx, _) in group {
                let kap = cs.orbs[self.triples[idx].i].kappa;
                if let Some(tbl) = ctx.ip_tables.get(&kap) {
                    req_by_kap.entry(kap).or_default().push(eps_t.min(tbl.eps_max).to_bits());
                }
            }
        }
        let mut local_by_kap: HashMap<i32, HashMap<u64, HoleSigmaPair>> =
            HashMap::with_capacity(req_by_kap.len());
        let mut resolved: Vec<(u64, HoleSigmaPair)> = Vec::new();
        for (kap, mut bits) in req_by_kap {
            let tbl = &ctx.ip_tables[&kap];
            bits.sort_unstable();
            bits.dedup();
            let hole_keys: Vec<(usize, i32)> =
                tbl.singles.iter().map(|&cid| (cs.orbs[cid].n, kap)).collect();
            resolved.clear();
            ctx.batch_lookup_or_eval(kap, &hole_keys, tbl, &bits, cache_entries, &mut resolved)?;
            let mut map = HashMap::with_capacity(resolved.len());
            for (b, pair) in resolved.drain(..) {
                map.insert(b, pair);
            }
            local_by_kap.insert(kap, map);
        }

        let mut group_items: Vec<(i32, usize, usize)> = Vec::new();
        for group in &self.triple_hole_groups {
            if group.is_empty() {
                continue;
            }
            let triple_id = self.triples[group[0].0].triple;
            let s = self.triples_basis[triple_id].shells;
            let e_3p = cs.orbs[s[0]].energy_au + cs.orbs[s[1]].energy_au + cs.orbs[s[2]].energy_au;
            let eps_t = omega_ref - e_3p;
            group_items.clear();
            for &(idx, _) in group {
                let cid = self.triples[idx].i;
                group_items.push((cs.orbs[cid].kappa, idx, cid));
            }
            group_items.sort_unstable_by_key(|&(kap, _, _)| kap);
            let mut start = 0usize;
            while start < group_items.len() {
                let kap = group_items[start].0;
                let mut end = start + 1;
                while end < group_items.len() && group_items[end].0 == kap {
                    end += 1;
                }
                let list = &group_items[start..end];
                start = end;
                let Some(tbl) = ctx.ip_tables.get(&kap) else { continue };
                let bits = eps_t.min(tbl.eps_max).to_bits();
                let static_shift = ctx
                    .triples_ref_omega
                    .and_then(|w_ref| ctx.static_triples_shift(kap, tbl, w_ref - e_3p));
                let static_shift = static_shift.as_deref();
                match &local_by_kap[&kap][&bits] {
                    HoleSigmaPair::Scalar(val, _) => {
                        let val = *val + static_shift.map_or(0.0, |m| m[(0, 0)]);
                        if val.abs() > 1e-16 {
                            let c_target = tbl.singles[0];
                            for &(_, idx_a, ca) in list {
                                if ca != c_target {
                                    continue;
                                }
                                for &(_, idx_b, cb) in list {
                                    if cb == c_target {
                                        self.hole_self_energy.push((idx_a, idx_b, val));
                                        if idx_a == idx_b {
                                            self.diagonal[np + idx_a] += val;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    HoleSigmaPair::Dense { sig, .. } => {
                        let nh = tbl.singles.len();
                        for &(_, idx_a, ca) in list {
                            let Some(ra) = tbl.singles.iter().position(|&id| id == ca) else {
                                continue;
                            };
                            for &(_, idx_b, cb) in list {
                                let Some(cb_pos) = tbl.singles.iter().position(|&id| id == cb)
                                else {
                                    continue;
                                };
                                let val = sig[ra * nh + cb_pos]
                                    + static_shift.map_or(0.0, |m| m[(ra, cb_pos)]);
                                if val.abs() > 1e-16 {
                                    self.hole_self_energy.push((idx_a, idx_b, val));
                                    if idx_a == idx_b {
                                        self.diagonal[np + idx_a] += val;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if !self.pairs.is_empty() && !self.triples.is_empty() {
            let nt = self.triples.len();
            if !self.hole_coupling_spectral.is_empty() {
                if self.hole_coupling_dense.len() != np * nt {
                    self.hole_coupling_dense.resize(np * nt, 0.0);
                }
                let q_indices = ctx.q_indices(&self.hbar);
                let mut evals: Vec<(Mat<f64>, Mat<f64>)> =
                    Vec::with_capacity(self.hole_coupling_spectral.len());
                let mut max_n_ij = 0usize;
                for ch in self.hole_coupling_spectral.iter_mut() {
                    let tbl = &ctx.ip_tables[&ch.kap_x];
                    let q_idx_tbl = &q_indices[&ch.kap_x];
                    evals.push(ch.eval_resolvents(tbl, q_idx_tbl, omega_ref));
                    max_n_ij = max_n_ij.max(ch.max_n_ij);
                }
                let spectral = &self.hole_coupling_spectral;
                let owners = &self.hole_coupling_col_owner;
                #[cfg(not(target_arch = "wasm32"))]
                {
                    self.hole_coupling_dense.par_chunks_exact_mut(np).enumerate().for_each_init(
                        || vec![0.0_f64; max_n_ij],
                        |wg_buf, (t_idx, col)| {
                            let (oc, gi, h_loc) = owners[t_idx];
                            if oc == u16::MAX {
                                return;
                            }
                            let ch_idx = oc as usize;
                            let (r_q, t2_mat) = &evals[ch_idx];
                            if r_q.ncols() == 0 {
                                return;
                            }
                            spectral[ch_idx].fill_column(
                                gi as usize,
                                h_loc as usize,
                                r_q,
                                t2_mat,
                                wg_buf,
                                col,
                            );
                        },
                    );
                }
                #[cfg(target_arch = "wasm32")]
                {
                    let mut wg_buf = vec![0.0_f64; max_n_ij];
                    for (t_idx, col) in self.hole_coupling_dense.chunks_exact_mut(np).enumerate() {
                        let (oc, gi, h_loc) = owners[t_idx];
                        if oc == u16::MAX {
                            continue;
                        }
                        let ch_idx = oc as usize;
                        let (r_q, t2_mat) = &evals[ch_idx];
                        if r_q.ncols() == 0 {
                            continue;
                        }
                        spectral[ch_idx].fill_column(
                            gi as usize,
                            h_loc as usize,
                            r_q,
                            t2_mat,
                            &mut wg_buf,
                            col,
                        );
                    }
                }
            }
            if ctx.ip_tables.values().any(|t| !t.is_zero() && t.spectral_basis().is_none()) {
                let n_orb = cs.orbs.len();
                let mut pair_lut = vec![usize::MAX; n_orb * n_orb];
                for (idx, p) in self.pairs.iter().enumerate() {
                    pair_lut[p.a * n_orb + p.b] = idx;
                }
                self.hole_coupling_2p_3p1h = super::hole_coupling::eval_m_2p_3p1h_direct_only(
                    &self.hbar,
                    self.j_tot,
                    self.pairs.len(),
                    &pair_lut,
                    &self.triples_basis,
                    &self.triples,
                    &self.triple_hole_groups,
                    &ctx,
                    omega_ref,
                )?;
            }
        }
        self.hole_omega = Some(omega_ref);
        Ok(())
    }

    /// Release heavy contraction plans only needed by `apply` / `solve` while keeping `pairs`,
    /// `triples`, `triple_hole_groups`, and `hole_ctx` intact for `folded_norm_sq` and subsequent
    /// `DeaTransitionDensity` / `DressedDeaOperator` builds.
    #[doc(hidden)]
    pub fn release_action_plans(&mut self) {
        self.pair_block = Mat::zeros(0, 0);
        self.hole_fock = Mat::zeros(0, 0);
        self.hole_self_energy = Vec::new();
        self.hole_coupling_2p_3p1h = Vec::new();
        self.hole_coupling_spectral = Vec::new();
        self.hole_coupling_dense = Vec::new();
        self.hole_coupling_col_owner = Vec::new();
        self.ladders = Vec::new();
        self.fock_sub = Vec::new();
        self.rings = Vec::new();
        self.three_body = Vec::new();
        self.coupling = Coupling2p3p1h {
            exc_cols: Vec::new(),
            dexc_cols: Vec::new(),
            g_mr_2p: Mat::zeros(0, 0),
            t_mr_cols: Vec::new(),
        };
    }

    /// Move all heavy action plans out into a fresh `DeaHamiltonian` shell (dropping the stale
    /// `hole_coupling_dense` buffer and resetting its `hole_omega` to `None` while parked),
    /// leaving `self` in the exact same lightweight state as `release_action_plans()`.
    pub(in crate::dcb::cc) fn take_action_plans(&mut self) -> Self {
        let pair_block = std::mem::replace(&mut self.pair_block, Mat::zeros(0, 0));
        let hole_fock = std::mem::replace(&mut self.hole_fock, Mat::zeros(0, 0));
        let hole_self_energy = std::mem::take(&mut self.hole_self_energy);
        let hole_coupling_2p_3p1h = std::mem::take(&mut self.hole_coupling_2p_3p1h);
        let hole_coupling_spectral = std::mem::take(&mut self.hole_coupling_spectral);
        // Drop the large `np * nt` dense matrix while parked; `set_hole_energy` reallocates it
        // on first evaluation at the intermediate state's `omega_int`.
        self.hole_coupling_dense = Vec::new();
        let hole_coupling_col_owner = std::mem::take(&mut self.hole_coupling_col_owner);
        let base_triple_diagonal = std::mem::take(&mut self.base_triple_diagonal);
        let ladders = std::mem::take(&mut self.ladders);
        let fock_sub = std::mem::take(&mut self.fock_sub);
        let rings = std::mem::take(&mut self.rings);
        let three_body = std::mem::take(&mut self.three_body);
        let coupling = std::mem::replace(
            &mut self.coupling,
            Coupling2p3p1h {
                exc_cols: Vec::new(),
                dexc_cols: Vec::new(),
                g_mr_2p: Mat::zeros(0, 0),
                t_mr_cols: Vec::new(),
            },
        );
        Self {
            hbar: self.hbar.clone(),
            j_tot: self.j_tot,
            parity: self.parity,
            max_j: self.max_j,
            pairs: self.pairs.clone(),
            triples_basis: self.triples_basis.clone(),
            triples: self.triples.clone(),
            diagonal: self.diagonal.clone(),
            pair_block,
            hole_fock,
            triple_hole_groups: self.triple_hole_groups.clone(),
            hole_self_energy,
            hole_coupling_2p_3p1h,
            hole_coupling_spectral,
            hole_coupling_dense: Vec::new(),
            hole_coupling_col_owner,
            hole_ctx: self.hole_ctx.clone(),
            hole_omega: None,
            base_triple_diagonal,
            ladders,
            fock_sub,
            rings,
            three_body,
            coupling,
            triple_groups: OnceLock::new(),
            triple_particle_q_groups: OnceLock::new(),
        }
    }

    /// Correlated `EA-EOM-CCSD` first ionization threshold (`min_kappa E_EA(X+; kappa)`, clamped
    /// at `<= 0.0`) evaluated on the exact same similarity-transformed `RadialHBar` and FNO basis.
    #[doc(hidden)]
    pub fn first_ionization_threshold(&self) -> Result<f64> {
        let cs = self.hbar.cs;
        let mut channel_min: BTreeMap<i32, f64> = BTreeMap::new();
        for &p in &cs.virt_indices {
            let orb = &cs.orbs[p];
            channel_min
                .entry(orb.kappa)
                .and_modify(|e| *e = e.min(orb.energy_au))
                .or_insert(orb.energy_au);
        }
        let mut e_ion = 0.0_f64;
        for (kappa, min_eps) in channel_min {
            if min_eps >= 0.1 {
                continue;
            }
            let ea = crate::dcb::cc::ea::EaHamiltonian::from_hbar(self.hbar.clone(), kappa)?;
            if ea.dimension() == 0 {
                continue;
            }
            let roots = crate::dcb::davidson::davidson(&ea.diagonal, 1, 1e-8, &[], |x| ea.apply(x))
                .with_context(|| format!("EA ionization threshold kappa={kappa}"))?;
            if let Some(root) = roots.first() {
                e_ion = e_ion.min(root.omega);
            }
        }
        Ok(e_ion)
    }

    /// Diagonalize the bare (undressed) two-valence CI Hamiltonian `H_0 + V_Coulomb` on
    /// `self.pairs` for an exact uncorrelated `2p` CI reference baseline.
    #[doc(hidden)]
    pub fn bare_2p_ci_eigenstates(&self) -> (Vec<f64>, Mat<f64>) {
        let racah = crate::dcb::ip_ccsd::Recoupling::new(self.hbar.cs);
        bare_2p_ci_eigenstates_with(self.hbar.cs, &racah, &self.pairs, self.j_tot)
    }

    pub fn apply(&self, x: &[f64]) -> Vec<f64> {
        self.action_batch(&[x], false).pop().unwrap()
    }

    pub fn apply_transpose(&self, x: &[f64]) -> Vec<f64> {
        self.action_batch(&[x], true).pop().unwrap()
    }

    pub fn apply_batch(&self, xs: &[&[f64]]) -> Vec<Vec<f64>> {
        self.action_batch(xs, false)
    }

    pub fn apply_transpose_batch(&self, xs: &[&[f64]]) -> Vec<Vec<f64>> {
        self.action_batch(xs, true)
    }

    fn action_batch(&self, xs: &[&[f64]], transpose: bool) -> Vec<Vec<f64>> {
        let mut ys = self.action_base_batch(xs, transpose);
        self.add_hole_self_energy_batch(xs, &mut ys, transpose);
        ys
    }

    fn hole_expect_current(&self, rvec: &[f64]) -> f64 {
        let np = self.pairs.len();
        let nt = self.triples.len();
        let (r2, r3) = rvec.split_at(np);
        let mut sum = self.hole_self_energy.iter().map(|&(r, c, v)| r3[r] * v * r3[c]).sum::<f64>()
            + self.hole_coupling_2p_3p1h.iter().map(|&(p, t, v)| r2[p] * v * r3[t]).sum::<f64>();
        if !self.hole_coupling_dense.is_empty() {
            let mut yp = vec![0.0_f64; np];
            let m_ref = MatRef::from_column_major_slice(&self.hole_coupling_dense, np, nt);
            gemm(
                MatMut::from_column_major_slice_mut(&mut yp, np, 1),
                Accum::Replace,
                m_ref,
                MatRef::from_column_major_slice(r3, nt, 1),
                1.0,
                Par::Seq,
            );
            for (&a, &b) in r2.iter().zip(&yp) {
                sum += a * b;
            }
        }
        sum
    }

    fn add_hole_self_energy_batch(&self, xs: &[&[f64]], ys: &mut [Vec<f64>], transpose: bool) {
        let has_dense = !self.hole_coupling_dense.is_empty();
        if (self.hole_self_energy.is_empty() && self.hole_coupling_2p_3p1h.is_empty() && !has_dense)
            || xs.is_empty()
        {
            return;
        }
        let np = self.pairs.len();
        let nt = self.triples.len();
        let k = xs.len();
        if !transpose {
            for (x, y) in xs.iter().zip(ys.iter_mut()) {
                let xt = &x[np..];
                let (yp, yt) = y.split_at_mut(np);
                for &(r, c, v) in &self.hole_self_energy {
                    yt[r] += v * xt[c];
                }
                for &(p_idx, t_idx, v) in &self.hole_coupling_2p_3p1h {
                    yp[p_idx] += v * xt[t_idx];
                }
            }
            if has_dense {
                let m_ref = MatRef::from_column_major_slice(&self.hole_coupling_dense, np, nt);
                if k == 1 {
                    let xt = &xs[0][np..];
                    let yp = &mut ys[0][..np];
                    gemm(
                        MatMut::from_column_major_slice_mut(yp, np, 1),
                        Accum::Add,
                        m_ref,
                        MatRef::from_column_major_slice(xt, nt, 1),
                        1.0,
                        Par::Seq,
                    );
                } else {
                    let mut x_3p = vec![0.0_f64; nt * k];
                    let mut y_2p = vec![0.0_f64; np * k];
                    for (v, x) in xs.iter().enumerate() {
                        x_3p[v * nt..(v + 1) * nt].copy_from_slice(&x[np..]);
                    }
                    gemm(
                        MatMut::from_column_major_slice_mut(&mut y_2p, np, k),
                        Accum::Replace,
                        m_ref,
                        MatRef::from_column_major_slice(&x_3p, nt, k),
                        1.0,
                        Par::Seq,
                    );
                    for (v, y) in ys.iter_mut().enumerate() {
                        let yp = &mut y[..np];
                        let src = &y_2p[v * np..(v + 1) * np];
                        for (dst, &s) in yp.iter_mut().zip(src) {
                            *dst += s;
                        }
                    }
                }
            }
        } else {
            for (x, y) in xs.iter().zip(ys.iter_mut()) {
                let (xp, xt) = x.split_at(np);
                let yt = &mut y[np..];
                for &(r, c, v) in &self.hole_self_energy {
                    yt[c] += v * xt[r];
                }
                for &(p_idx, t_idx, v) in &self.hole_coupling_2p_3p1h {
                    yt[t_idx] += v * xp[p_idx];
                }
            }
            if has_dense {
                let m_ref = MatRef::from_column_major_slice(&self.hole_coupling_dense, np, nt);
                if k == 1 {
                    let xp = &xs[0][..np];
                    let yt = &mut ys[0][np..];
                    gemm(
                        MatMut::from_column_major_slice_mut(yt, nt, 1),
                        Accum::Add,
                        m_ref.transpose(),
                        MatRef::from_column_major_slice(xp, np, 1),
                        1.0,
                        Par::Seq,
                    );
                } else {
                    let mut x_2p = vec![0.0_f64; np * k];
                    let mut y_3p = vec![0.0_f64; nt * k];
                    for (v, x) in xs.iter().enumerate() {
                        x_2p[v * np..(v + 1) * np].copy_from_slice(&x[..np]);
                    }
                    gemm(
                        MatMut::from_column_major_slice_mut(&mut y_3p, nt, k),
                        Accum::Replace,
                        m_ref.transpose(),
                        MatRef::from_column_major_slice(&x_2p, np, k),
                        1.0,
                        Par::Seq,
                    );
                    for (v, y) in ys.iter_mut().enumerate() {
                        let yt = &mut y[np..];
                        let src = &y_3p[v * nt..(v + 1) * nt];
                        for (dst, &s) in yt.iter_mut().zip(src) {
                            *dst += s;
                        }
                    }
                }
            }
        }
    }

    fn hole_self_energy_split_batch(
        &self,
        xs: &[&[f64]],
        transpose: bool,
    ) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
        let np = self.pairs.len();
        let nt = self.triples.len();
        let k = xs.len();
        let mut out_2p = vec![vec![0.0; np]; k];
        let mut out_3p = vec![vec![0.0; nt]; k];
        let has_dense = !self.hole_coupling_dense.is_empty();
        if (self.hole_self_energy.is_empty() && self.hole_coupling_2p_3p1h.is_empty() && !has_dense)
            || k == 0
        {
            return (out_2p, out_3p);
        }
        if !transpose {
            for ((x, yp), yt) in xs.iter().zip(out_2p.iter_mut()).zip(out_3p.iter_mut()) {
                let xt = &x[np..];
                for &(r, c, v) in &self.hole_self_energy {
                    yt[r] += v * xt[c];
                }
                for &(p_idx, t_idx, v) in &self.hole_coupling_2p_3p1h {
                    yp[p_idx] += v * xt[t_idx];
                }
            }
            if has_dense {
                let m_ref = MatRef::from_column_major_slice(&self.hole_coupling_dense, np, nt);
                if k == 1 {
                    let xt = &xs[0][np..];
                    gemm(
                        MatMut::from_column_major_slice_mut(&mut out_2p[0], np, 1),
                        Accum::Add,
                        m_ref,
                        MatRef::from_column_major_slice(xt, nt, 1),
                        1.0,
                        Par::Seq,
                    );
                } else {
                    let mut x_3p = vec![0.0_f64; nt * k];
                    let mut y_2p = vec![0.0_f64; np * k];
                    for (v, x) in xs.iter().enumerate() {
                        x_3p[v * nt..(v + 1) * nt].copy_from_slice(&x[np..]);
                    }
                    gemm(
                        MatMut::from_column_major_slice_mut(&mut y_2p, np, k),
                        Accum::Replace,
                        m_ref,
                        MatRef::from_column_major_slice(&x_3p, nt, k),
                        1.0,
                        Par::Seq,
                    );
                    for (v, yp) in out_2p.iter_mut().enumerate() {
                        let src = &y_2p[v * np..(v + 1) * np];
                        for (dst, &s) in yp.iter_mut().zip(src) {
                            *dst += s;
                        }
                    }
                }
            }
        } else {
            for (x, yt) in xs.iter().zip(out_3p.iter_mut()) {
                let (xp, xt) = x.split_at(np);
                for &(r, c, v) in &self.hole_self_energy {
                    yt[c] += v * xt[r];
                }
                for &(p_idx, t_idx, v) in &self.hole_coupling_2p_3p1h {
                    yt[t_idx] += v * xp[p_idx];
                }
            }
            if has_dense {
                let m_ref = MatRef::from_column_major_slice(&self.hole_coupling_dense, np, nt);
                if k == 1 {
                    let xp = &xs[0][..np];
                    gemm(
                        MatMut::from_column_major_slice_mut(&mut out_3p[0], nt, 1),
                        Accum::Add,
                        m_ref.transpose(),
                        MatRef::from_column_major_slice(xp, np, 1),
                        1.0,
                        Par::Seq,
                    );
                } else {
                    let mut x_2p = vec![0.0_f64; np * k];
                    let mut y_3p = vec![0.0_f64; nt * k];
                    for (v, x) in xs.iter().enumerate() {
                        x_2p[v * np..(v + 1) * np].copy_from_slice(&x[..np]);
                    }
                    gemm(
                        MatMut::from_column_major_slice_mut(&mut y_3p, nt, k),
                        Accum::Replace,
                        m_ref.transpose(),
                        MatRef::from_column_major_slice(&x_2p, np, k),
                        1.0,
                        Par::Seq,
                    );
                    for (v, yt) in out_3p.iter_mut().enumerate() {
                        let src = &y_3p[v * nt..(v + 1) * nt];
                        for (dst, &s) in yt.iter_mut().zip(src) {
                            *dst += s;
                        }
                    }
                }
            }
        }
        (out_2p, out_3p)
    }

    fn action_base_batch(&self, xs: &[&[f64]], transpose: bool) -> Vec<Vec<f64>> {
        let dim = self.dimension();
        if xs.is_empty() {
            return Vec::new();
        }
        for x in xs {
            assert_eq!(x.len(), dim);
        }
        let np = self.pairs.len();
        let nt = self.triples.len();
        const MAX_BATCH: usize = 4;
        let mut out = Vec::with_capacity(xs.len());
        for chunk in xs.chunks(MAX_BATCH) {
            let k = chunk.len();
            let mut ys = vec![vec![0.0; dim]; k];

            // 1. `2p -> 2p` (single BLAS-3 GEMM across the micro-batch).
            if np > 0 {
                let mut x_2p = vec![0.0; np * k];
                let mut y_2p = vec![0.0; np * k];
                for (v, x) in chunk.iter().enumerate() {
                    x_2p[v * np..(v + 1) * np].copy_from_slice(&x[..np]);
                }
                let x_mat = MatRef::from_column_major_slice(&x_2p, np, k);
                let y_mat = MatMut::from_column_major_slice_mut(&mut y_2p, np, k);
                let block = self.pair_block.as_ref();
                gemm(
                    y_mat,
                    Accum::Replace,
                    if transpose { block.transpose() } else { block },
                    x_mat,
                    1.0,
                    Par::Seq,
                );
                for (v, y) in ys.iter_mut().enumerate() {
                    y[..np].copy_from_slice(&y_2p[v * np..(v + 1) * np]);
                }
            }

            if nt == 0 {
                out.extend(ys);
                continue;
            }

            // 2. `2p <-> 3p1h` 1-body + 2-body + 3-body couplings (direct access, zero transpose).
            let (to_3p, from_3p) = if transpose {
                (&self.coupling.dexc_cols, &self.coupling.exc_cols)
            } else {
                (&self.coupling.exc_cols, &self.coupling.dexc_cols)
            };
            for (x, y) in chunk.iter().zip(ys.iter_mut()) {
                let (xp, xt) = x.split_at(np);
                let (yp, yt) = y.split_at_mut(np);
                for (p_idx, col) in to_3p.iter().enumerate() {
                    let xv = xp[p_idx];
                    if xv != 0.0 {
                        for &(t_idx, w) in col {
                            yt[t_idx] += w * xv;
                        }
                    }
                }
                for (p_idx, col) in from_3p.iter().enumerate() {
                    let mut acc = 0.0;
                    for &(t_idx, w) in col {
                        acc += w * xt[t_idx];
                    }
                    yp[p_idx] += acc;
                }
            }
            let n_mr = self.coupling.t_mr_cols.len();
            if n_mr > 0 && np > 0 {
                if !transpose {
                    let mut x_2p = vec![0.0; np * k];
                    for (v, x) in chunk.iter().enumerate() {
                        x_2p[v * np..(v + 1) * np].copy_from_slice(&x[..np]);
                    }
                    let mut x_mr = vec![0.0; n_mr * k];
                    gemm(
                        MatMut::from_column_major_slice_mut(&mut x_mr, n_mr, k),
                        Accum::Replace,
                        self.coupling.g_mr_2p.as_ref(),
                        MatRef::from_column_major_slice(&x_2p, np, k),
                        1.0,
                        Par::Seq,
                    );
                    for v in 0..k {
                        let yt = &mut ys[v][np..];
                        let xm = &x_mr[v * n_mr..(v + 1) * n_mr];
                        for (mr, col) in self.coupling.t_mr_cols.iter().enumerate() {
                            let xv = xm[mr];
                            if xv != 0.0 {
                                for &(t_idx, w) in col {
                                    yt[t_idx] += w * xv;
                                }
                            }
                        }
                    }
                } else {
                    let mut x_mr = vec![0.0; n_mr * k];
                    for v in 0..k {
                        let xt = &chunk[v][np..];
                        let xm = &mut x_mr[v * n_mr..(v + 1) * n_mr];
                        for (mr, col) in self.coupling.t_mr_cols.iter().enumerate() {
                            let mut acc = 0.0;
                            for &(t_idx, w) in col {
                                acc += w * xt[t_idx];
                            }
                            xm[mr] = acc;
                        }
                    }
                    let mut y_2p = vec![0.0; np * k];
                    gemm(
                        MatMut::from_column_major_slice_mut(&mut y_2p, np, k),
                        Accum::Replace,
                        self.coupling.g_mr_2p.as_ref().transpose(),
                        MatRef::from_column_major_slice(&x_mr, n_mr, k),
                        1.0,
                        Par::Seq,
                    );
                    for (v, y) in ys.iter_mut().enumerate() {
                        for p_idx in 0..np {
                            y[p_idx] += y_2p[v * np + p_idx];
                        }
                    }
                }
            }

            // 3–7. Unified single-pass round-robin parallel `3p1h -> 3p1h` (`ladders`, `rings`,
            //      `fock_sub`, `three_body`, and `hole_fock`) with column-major `[rows, ncols * k]`
            //      packing (`v` outer, `c` inner) directly from `&chunk[v][np..]`.
            let col_step = (256 / k).max(1);
            let run_bucket = |acc: &mut [Vec<f64>], b: usize, nb: usize| {
                let mut panel_buf = Vec::<f64>::new();
                let mut out_buf = Vec::<f64>::new();
                let mut tmp_buf = Vec::<f64>::new();

                // Particle-particle ladders (+ 2*F_vv + T_2*g_oovv)
                for g in self.ladders.iter().skip(b).step_by(nb) {
                    let rows = g.rows;
                    let total_cols = g.panel.ncols();
                    for start in (0..total_cols).step_by(col_step) {
                        let ncols = col_step.min(total_cols - start);
                        let gcols = ncols * k;
                        let need = rows * gcols;
                        if panel_buf.len() < need {
                            panel_buf.resize(need, 0.0);
                        }
                        if out_buf.len() < need {
                            out_buf.resize(need, 0.0);
                        }
                        panel_buf[..need].fill(0.0);
                        for v in 0..k {
                            let xv = &chunk[v][np..];
                            let v_base = v * ncols * rows;
                            for c in 0..ncols {
                                let base = v_base + c * rows;
                                for leg in g.panel.col(start + c) {
                                    panel_buf[base + leg.row] += leg.weight * xv[leg.index];
                                }
                            }
                        }
                        let x_view =
                            MatRef::from_column_major_slice(&panel_buf[..need], rows, gcols);
                        let y_view =
                            MatMut::from_column_major_slice_mut(&mut out_buf[..need], rows, gcols);
                        self.hbar
                            .ladders
                            .particle_action_replace(g.channel, x_view, y_view, transpose);
                        for v in 0..k {
                            let av = &mut acc[v];
                            let v_base = v * ncols * rows;
                            for c in 0..ncols {
                                let base = v_base + c * rows;
                                for leg in g.panel.col(start + c) {
                                    av[leg.index] += leg.weight * out_buf[base + leg.row];
                                }
                            }
                        }
                    }
                }

                // Particle-hole rings
                for chunk_r in self.rings.iter().skip(b).step_by(nb) {
                    let ph = &self.hbar.core.hbar.w_ph_bar[chunk_r.rank][chunk_r.parity];
                    let w_mat = ph.mat().as_ref();
                    let w_op = if transpose { w_mat.transpose() } else { w_mat };
                    let rows = ph.rows().len();
                    let total_cols = chunk_r.panel.ncols();
                    for start in (0..total_cols).step_by(col_step) {
                        let ncols = col_step.min(total_cols - start);
                        let gcols = ncols * k;
                        let need = rows * gcols;
                        if panel_buf.len() < need {
                            panel_buf.resize(need, 0.0);
                        }
                        if out_buf.len() < need {
                            out_buf.resize(need, 0.0);
                        }
                        panel_buf[..need].fill(0.0);
                        for v in 0..k {
                            let xv = &chunk[v][np..];
                            let v_base = v * ncols * rows;
                            for c in 0..ncols {
                                let base = v_base + c * rows;
                                for leg in chunk_r.panel.col(start + c) {
                                    panel_buf[base + leg.row] += leg.weight * xv[leg.index];
                                }
                            }
                        }
                        let x_view =
                            MatRef::from_column_major_slice(&panel_buf[..need], rows, gcols);
                        let y_view =
                            MatMut::from_column_major_slice_mut(&mut out_buf[..need], rows, gcols);
                        gemm(y_view, Accum::Replace, w_op, x_view, 1.0, Par::Seq);
                        for v in 0..k {
                            let av = &mut acc[v];
                            let v_base = v * ncols * rows;
                            for c in 0..ncols {
                                let base = v_base + c * rows;
                                for leg in chunk_r.panel.col(start + c) {
                                    av[leg.index] += leg.weight * out_buf[base + leg.row];
                                }
                            }
                        }
                    }
                }

                // Subtract 1*F_vv on spectator `r`
                for g in self.fock_sub.iter().skip(b).step_by(nb) {
                    let nr = g.fvv.nrows();
                    let total_cols = g.panel.ncols();
                    let fvv = g.fvv.as_ref();
                    let f_op = if transpose { fvv.transpose() } else { fvv };
                    for start in (0..total_cols).step_by(col_step) {
                        let ncols = col_step.min(total_cols - start);
                        let gcols = ncols * k;
                        let need = nr * gcols;
                        if panel_buf.len() < need {
                            panel_buf.resize(need, 0.0);
                        }
                        if out_buf.len() < need {
                            out_buf.resize(need, 0.0);
                        }
                        panel_buf[..need].fill(0.0);
                        for v in 0..k {
                            let xv = &chunk[v][np..];
                            let v_base = v * ncols * nr;
                            for c in 0..ncols {
                                let base = v_base + c * nr;
                                for leg in g.panel.col(start + c) {
                                    panel_buf[base + leg.row] += leg.weight * xv[leg.index];
                                }
                            }
                        }
                        let x_view = MatRef::from_column_major_slice(&panel_buf[..need], nr, gcols);
                        let y_view =
                            MatMut::from_column_major_slice_mut(&mut out_buf[..need], nr, gcols);
                        gemm(y_view, Accum::Replace, f_op, x_view, 1.0, Par::Seq);
                        for v in 0..k {
                            let av = &mut acc[v];
                            let v_base = v * ncols * nr;
                            for c in 0..ncols {
                                let base = v_base + c * nr;
                                for leg in g.panel.col(start + c) {
                                    av[leg.index] -= leg.weight * out_buf[base + leg.row];
                                }
                            }
                        }
                    }
                }

                // 3-body spectator contraction `-T_2(pq, hi) g(hj, p'q')`
                for g in self.three_body.iter().skip(b).step_by(nb) {
                    let m = g.entries.len();
                    if m == 0 {
                        continue;
                    }
                    let (left, right) =
                        if transpose { (&g.hole_g, &g.hole_t) } else { (&g.hole_t, &g.hole_g) };
                    let nh = right.ncols();
                    let need_x = m * k;
                    let need_mid = nh * k;
                    if panel_buf.len() < need_x {
                        panel_buf.resize(need_x, 0.0);
                    }
                    if out_buf.len() < need_x {
                        out_buf.resize(need_x, 0.0);
                    }
                    if tmp_buf.len() < need_mid {
                        tmp_buf.resize(need_mid, 0.0);
                    }
                    for v in 0..k {
                        let xv = &chunk[v][np..];
                        let base = v * m;
                        for (row, &idx) in g.entries.iter().enumerate() {
                            panel_buf[base + row] = xv[idx];
                        }
                    }
                    gemm(
                        MatMut::from_column_major_slice_mut(&mut tmp_buf[..need_mid], nh, k),
                        Accum::Replace,
                        right.as_ref().transpose(),
                        MatRef::from_column_major_slice(&panel_buf[..need_x], m, k),
                        1.0,
                        Par::Seq,
                    );
                    gemm(
                        MatMut::from_column_major_slice_mut(&mut out_buf[..need_x], m, k),
                        Accum::Replace,
                        left.as_ref(),
                        MatRef::from_column_major_slice(&tmp_buf[..need_mid], nh, k),
                        1.0,
                        Par::Seq,
                    );
                    for v in 0..k {
                        let av = &mut acc[v];
                        let base = v * m;
                        for (row, &idx) in g.entries.iter().enumerate() {
                            av[idx] -= out_buf[base + row];
                        }
                    }
                }

                // Hole Fock `-F_oo`
                for group in self.triple_hole_groups.iter().skip(b).step_by(nb) {
                    for v in 0..k {
                        let xv = &chunk[v][np..];
                        let av = &mut acc[v];
                        for &(idx_a, ha) in group {
                            let mut sum = 0.0;
                            for &(idx_b, hb) in group {
                                let f = if transpose {
                                    self.hole_fock[(ha, hb)]
                                } else {
                                    self.hole_fock[(hb, ha)]
                                };
                                if f != 0.0 {
                                    sum += f * xv[idx_b];
                                }
                            }
                            av[idx_a] += sum;
                        }
                    }
                }
            };

            #[cfg(not(target_arch = "wasm32"))]
            {
                const MAX_ACC_BYTES: usize = 128 * 1024 * 1024;
                let max_work = self
                    .ladders
                    .len()
                    .max(self.rings.len())
                    .max(self.fock_sub.len())
                    .max(self.three_body.len())
                    .max(self.triple_hole_groups.len())
                    .max(1);
                let acc_bytes = k.saturating_mul(nt).saturating_mul(std::mem::size_of::<f64>());
                let max_by_mem = (MAX_ACC_BYTES / acc_bytes.max(1)).max(1);
                let nb = rayon::current_num_threads().min(max_by_mem).min(max_work).max(1);
                if nb == 1 {
                    let mut acc = vec![vec![0.0_f64; nt]; k];
                    run_bucket(&mut acc, 0, 1);
                    for (y, pv) in ys.iter_mut().zip(acc) {
                        for (dst, src) in y[np..].iter_mut().zip(pv) {
                            *dst += src;
                        }
                    }
                } else {
                    let merged = (0..nb)
                        .into_par_iter()
                        .map(|b| {
                            let mut acc = vec![vec![0.0_f64; nt]; k];
                            run_bucket(&mut acc, b, nb);
                            acc
                        })
                        .reduce_with(|mut a, b| {
                            for (av, bv) in a.iter_mut().zip(b) {
                                for (dst, src) in av.iter_mut().zip(bv) {
                                    *dst += src;
                                }
                            }
                            a
                        })
                        .expect("nb >= 2");
                    for (y, pv) in ys.iter_mut().zip(merged) {
                        for (dst, src) in y[np..].iter_mut().zip(pv) {
                            *dst += src;
                        }
                    }
                }
            }
            #[cfg(target_arch = "wasm32")]
            {
                let mut acc = vec![vec![0.0_f64; nt]; k];
                run_bucket(&mut acc, 0, 1);
                for (y, pv) in ys.iter_mut().zip(acc) {
                    for (dst, src) in y[np..].iter_mut().zip(pv) {
                        *dst += src;
                    }
                }
            }
            out.extend(ys);
        }
        out
    }

    /// Bare `2p`-block eigenvalues (`H_{2p,2p}` symmetrized) in ascending order (Ha).
    pub(in crate::dcb) fn pair_eigenvalues(&self) -> Vec<f64> {
        self.pair_eigen().0
    }

    pub(super) fn spectral_hole_channel(
        &self,
        kap_x: i32,
    ) -> Option<&super::hole_coupling::SpectralHoleCouplingChannel> {
        self.hole_coupling_spectral.iter().find(|ch| ch.kap_x == kap_x)
    }

    pub(super) fn pair_eigen(&self) -> (Vec<f64>, Mat<f64>) {
        if self.pairs.is_empty() {
            (Vec::new(), Mat::zeros(0, 0))
        } else {
            let sym = crate::linalg::symmetrize(&self.pair_block);
            crate::linalg::symmetric_eigen(&sym)
        }
    }

    /// Shifted `2p`-block + `3p1h`-diagonal preconditioner for `(H - omega_int I)^{-1} r`.
    pub(super) fn precondition_shifted(
        &self,
        evals_2p: &[f64],
        evecs_2p: &Mat<f64>,
        omega_int: f64,
        r: &mut [f64],
    ) {
        let np = evals_2p.len();
        if np > 0 {
            let mut proj = vec![0.0; np];
            for (k, slot) in proj.iter_mut().enumerate() {
                let mut acc = 0.0;
                for (i, &ri) in r[..np].iter().enumerate() {
                    acc += evecs_2p[(i, k)] * ri;
                }
                let denom = evals_2p[k] - omega_int;
                *slot =
                    if denom.abs() > 1e-4 { acc / denom } else { acc / 1e-4_f64.copysign(denom) };
            }
            for (i, ri) in r[..np].iter_mut().enumerate() {
                let mut acc = 0.0;
                for (k, &pk) in proj.iter().enumerate() {
                    acc += evecs_2p[(i, k)] * pk;
                }
                *ri = acc;
            }
        }
        for (ri, &d) in r[np..].iter_mut().zip(&self.diagonal[np..]) {
            let denom = d - omega_int;
            if denom.abs() > 1e-8 {
                *ri /= denom;
            }
        }
    }

    fn precondition_block(&self, evals_2p: &[f64], evecs_2p: &Mat<f64>, omega: f64, r: &mut [f64]) {
        let np = evals_2p.len();
        if np > 0 {
            let mut proj = vec![0.0; np];
            for (k, slot) in proj.iter_mut().enumerate() {
                let mut acc = 0.0;
                for (i, &ri) in r[..np].iter().enumerate() {
                    acc += evecs_2p[(i, k)] * ri;
                }
                let denom = omega - evals_2p[k];
                *slot =
                    if denom.abs() > 1e-4 { acc / denom } else { acc / 1e-4_f64.copysign(denom) };
            }
            for (i, ri) in r[..np].iter_mut().enumerate() {
                let mut acc = 0.0;
                for (k, &pk) in proj.iter().enumerate() {
                    acc += evecs_2p[(i, k)] * pk;
                }
                *ri = acc;
            }
        }
        for (ri, &d) in r[np..].iter_mut().zip(&self.diagonal[np..]) {
            let denom = omega - d;
            if denom.abs() > 1e-8 {
                *ri /= denom;
            }
        }
    }

    /// Solve the lowest `nroots` right eigenstates seeded from the exact `2p -> 2p` subspace
    /// augmented by the first-order perturbative `3p1h` coupling (`-H_{3p1h, 2p} c_2p / Delta E`).
    pub fn solve_right(&self, nroots: usize, tol: f64) -> Result<Vec<DeaRightRoot>> {
        let (evals_2p, evecs_2p) = self.pair_eigen();
        self.solve_right_with_pair_eigen(nroots, tol, None, None, &[], true, &evals_2p, &evecs_2p)
    }

    /// Solve the lowest `nroots` right DEA eigenstates with an optional upper-energy guard
    /// horizon `(cutoff_ha, loose_tol)` and optional warm-start eigenvectors from a smaller solve.
    pub fn solve_right_with_horizon(
        &self,
        nroots: usize,
        tol: f64,
        horizon: Option<(f64, f64)>,
        warm_guesses: &[DeaRightRoot],
    ) -> Result<Vec<DeaRightRoot>> {
        let (evals_2p, evecs_2p) = self.pair_eigen();
        self.solve_right_with_pair_eigen(
            nroots,
            tol,
            horizon,
            None,
            warm_guesses,
            true,
            &evals_2p,
            &evecs_2p,
        )
    }

    fn validate_right_roots(&self, roots: &[DeaRightRoot]) -> Result<()> {
        let expected_sector = (self.j_tot, self.parity);
        let dim = self.dimension();
        for root in roots {
            ensure!(root.sector == expected_sector, "DEA root sector mismatch");
            ensure!(root.basis_key == self.hbar.key, "DEA root reference mismatch");
            ensure!(root.right.len() == dim, "DEA root dimension mismatch");
            ensure!(
                root.energy.is_finite() && root.right.iter().all(|v| v.is_finite()),
                "non-finite DEA root"
            );
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_right_with_pair_eigen(
        &self,
        nroots: usize,
        tol: f64,
        horizon: Option<(f64, f64)>,
        root_tols: Option<&[f64]>,
        warm_guesses: &[DeaRightRoot],
        always_seed: bool,
        evals_2p: &[f64],
        evecs_2p: &Mat<f64>,
    ) -> Result<Vec<DeaRightRoot>> {
        ensure!(nroots > 0 && nroots <= self.dimension(), "invalid DEA root count");
        self.validate_right_roots(warm_guesses)?;
        let np = self.pairs.len();
        let nt = self.triples.len();
        let max_subspace = (4 * nroots + 12).max(48).min(self.dimension());
        let seed_fresh =
            (always_seed || warm_guesses.len() < nroots) && nroots < self.dimension() && np > 0;
        let n_seed_2p = if seed_fresh { (nroots + 1).min(np).min(max_subspace) } else { 0 };
        let seed_budget = if seed_fresh {
            (n_seed_2p + if nt > 0 { nroots } else { 0 }).min(max_subspace)
        } else {
            0
        };
        let max_warm = max_subspace.saturating_sub(seed_budget);
        let mut guesses: Vec<Vec<f64>> =
            warm_guesses.iter().take(max_warm).map(|r| r.right.clone()).collect();
        if seed_fresh {
            let n_mr = self.coupling.t_mr_cols.len();
            for root in 0..n_seed_2p {
                if guesses.len() == max_subspace {
                    break;
                }
                let mut v = vec![0.0; self.dimension()];
                for i in 0..np {
                    v[i] = evecs_2p[(i, root)];
                }
                if nt > 0 {
                    let e_ref = evals_2p[root];
                    for (p_idx, col) in self.coupling.exc_cols.iter().enumerate() {
                        let c2 = v[p_idx];
                        if c2 != 0.0 {
                            for &(t_idx, w) in col {
                                v[np + t_idx] += w * c2;
                            }
                        }
                    }
                    if n_mr > 0 {
                        let x_col = Mat::from_fn(np, 1, |i, _| v[i]);
                        let x_mr = matmul(&self.coupling.g_mr_2p, &x_col);
                        for (mr, col) in self.coupling.t_mr_cols.iter().enumerate() {
                            let c_mr = x_mr[(mr, 0)];
                            if c_mr != 0.0 {
                                for &(t_idx, w) in col {
                                    v[np + t_idx] += w * c_mr;
                                }
                            }
                        }
                    }
                    for t_idx in 0..nt {
                        let raw = v[np + t_idx];
                        if raw != 0.0 {
                            let d = self.diagonal[np + t_idx] - e_ref;
                            let denom = if d.abs() < 0.1 { 0.1_f64.copysign(d) } else { d };
                            v[np + t_idx] = -raw / denom;
                        }
                    }
                    let nrm = solver::dot(&v, &v).sqrt();
                    if nrm > 0.0 {
                        v.iter_mut().for_each(|x| *x /= nrm);
                    }
                }
                guesses.push(v);
            }
            // Include any low-lying 3p1h diagonals below the highest seeded 2p root (e.g. core-excited intruders).
            if nt > 0 && n_seed_2p > 0 && guesses.len() < max_subspace {
                let cutoff = evals_2p[n_seed_2p - 1] + 0.05;
                let mut low_3p: Vec<(usize, f64)> = self.diagonal[np..]
                    .iter()
                    .enumerate()
                    .filter(|&(_, &d)| d < cutoff)
                    .map(|(i, &d)| (i, d))
                    .collect();
                low_3p.sort_by(|a, b| a.1.total_cmp(&b.1));
                let room = max_subspace.saturating_sub(guesses.len());
                for (t_idx, _) in low_3p.into_iter().take(nroots.min(room)) {
                    let mut v = vec![0.0; self.dimension()];
                    v[np + t_idx] = 1.0;
                    guesses.push(v);
                }
            }
        }
        let seeds: Vec<_> = guesses.iter().map(Vec::as_slice).collect();
        let extra_unit = seeds.len() < nroots;
        let roots = solver::davidson_preconditioned_targeted_batch(
            &self.diagonal,
            nroots,
            tol,
            horizon,
            root_tols,
            &seeds,
            extra_unit,
            |omega, r| self.precondition_block(evals_2p, evecs_2p, omega, r),
            |xs| self.apply_batch(xs),
        )?;
        Ok(roots
            .into_iter()
            .map(|r| {
                let mut right = r.vector;
                let norm = solver::dot(&right, &right).sqrt();
                let inv_norm = 1.0 / norm;
                right.iter_mut().for_each(|v| *v *= inv_norm);
                let base_image = if !self.hole_self_energy.is_empty()
                    || !self.hole_coupling_2p_3p1h.is_empty()
                    || !self.hole_coupling_dense.is_empty()
                {
                    let mut hole_img = vec![0.0; self.dimension()];
                    self.add_hole_self_energy_batch(
                        &[right.as_slice()],
                        std::slice::from_mut(&mut hole_img),
                        false,
                    );
                    let mut bi = r.image;
                    for (b, h) in bi.iter_mut().zip(&hole_img) {
                        *b = (*b) * inv_norm - h;
                    }
                    Some(bi)
                } else {
                    let mut bi = r.image;
                    bi.iter_mut().for_each(|b| *b *= inv_norm);
                    Some(bi)
                };
                let p2 = &right[..np];
                DeaRightRoot {
                    energy: r.omega,
                    two_particle_weight: solver::dot(p2, p2),
                    right,
                    sector: (self.j_tot, self.parity),
                    basis_key: self.hbar.key,
                    base_image,
                }
            })
            .collect())
    }

    /// Solve biorthogonal left eigenvectors (`L^T R = I`) for an already-converged ascending prefix
    /// of right eigenvectors `right`, avoiding re-running right Davidson.
    pub fn solve_left_from_right(
        &self,
        right: Vec<DeaRightRoot>,
        tol: f64,
    ) -> Result<Vec<DeaRoot>> {
        let nroots = right.len();
        if nroots == 0 {
            return Ok(Vec::new());
        }
        self.validate_right_roots(&right)?;
        ensure!(nroots <= self.dimension(), "invalid DEA root count");
        let (evals_2p, evecs_2p) = self.pair_eigen();
        self.solve_left_with_pair_eigen(right, &[], tol, &evals_2p, &evecs_2p)
    }

    fn solve_left_with_pair_eigen(
        &self,
        right: Vec<DeaRightRoot>,
        warm_left: &[Vec<f64>],
        tol: f64,
        evals_2p: &[f64],
        evecs_2p: &Mat<f64>,
    ) -> Result<Vec<DeaRoot>> {
        let nroots = right.len();
        if nroots == 0 {
            return Ok(Vec::new());
        }
        self.validate_right_roots(&right)?;
        ensure!(nroots <= self.dimension(), "invalid DEA root count");
        let guesses: Vec<&[f64]> = right
            .iter()
            .enumerate()
            .map(|(i, r)| {
                warm_left
                    .get(i)
                    .filter(|v| v.len() == self.dimension())
                    .map(Vec::as_slice)
                    .unwrap_or(r.right.as_slice())
            })
            .collect();
        let left = solver::davidson_preconditioned_targeted_batch(
            &self.diagonal,
            nroots,
            tol,
            None,
            None,
            &guesses,
            false,
            |omega, r| self.precondition_block(evals_2p, evecs_2p, omega, r),
            |xs| self.apply_transpose_batch(xs),
        )?;
        self.biorthogonalize_left_roots(right, &left, tol)
    }

    fn biorthogonalize_left_roots(
        &self,
        right: Vec<DeaRightRoot>,
        left: &[crate::dcb::davidson::Ritz],
        tol: f64,
    ) -> Result<Vec<DeaRoot>> {
        let nroots = right.len();
        for (r, l) in right.iter().zip(left) {
            ensure!(
                (r.energy - l.omega).abs() <= 20.0 * tol.max(1e-14) * (1.0 + r.energy.abs()),
                "unmatched left DEA root at {} Ha (left {} Ha)",
                r.energy,
                l.omega
            );
        }
        let overlap =
            Mat::from_fn(nroots, nroots, |i, j| solver::dot(&left[i].vector, &right[j].right));
        let inverse = crate::linalg::LuFactor::new(&overlap)
            .try_inverse()
            .ok_or_else(|| anyhow::anyhow!("defective DEA eigenspace"))?;
        let mut roots = Vec::with_capacity(nroots);
        for (i, state) in right.into_iter().enumerate() {
            let mut vector = vec![0.0; self.dimension()];
            let mut residual = vec![0.0; self.dimension()];
            for (j, l) in left.iter().enumerate() {
                let weight = inverse[(i, j)];
                for (u, &v) in vector.iter_mut().zip(&l.vector) {
                    *u += weight * v;
                }
                for ((u, &av), &v) in residual.iter_mut().zip(&l.image).zip(&l.vector) {
                    *u += weight * (av - state.energy * v);
                }
            }
            let norm = solver::dot(&vector, &vector).sqrt();
            let err = solver::dot(&residual, &residual).sqrt() / norm;
            ensure!(
                err <= (4.0 * tol).max(50.0 * f64::EPSILON * (1.0 + state.energy.abs())),
                "biorthogonal DEA transpose residual {err:e} at {} Ha",
                state.energy
            );
            roots.push(DeaRoot { state, left: vector, hole_omega: self.hole_omega });
        }
        Ok(roots)
    }

    /// Polish each requested root index `idx` in `target_indices` to an exact root-consistent
    /// eigenpair `(L_idx, R_idx)` of `H_eff(omega = E_idx)` (matching the parent `(2p + 3p1h + 4p2h)`
    /// Hamiltonian eigenproblem when folded hole self-energy is active) using `initial_right` as
    /// warm-start guesses.
    pub fn solve_roots_consistent(
        &mut self,
        target_indices: &[usize],
        initial_right: &[DeaRightRoot],
        tol: f64,
    ) -> Result<Vec<DeaRoot>> {
        let (_, full) =
            self.solve_roots_consistent_inner(target_indices, initial_right, tol, true)?;
        Ok(full)
    }

    pub fn solve_right_roots_consistent(
        &mut self,
        target_indices: &[usize],
        initial_right: &[DeaRightRoot],
        tol: f64,
    ) -> Result<Vec<DeaRightRoot>> {
        let (right, _) =
            self.solve_roots_consistent_inner(target_indices, initial_right, tol, false)?;
        Ok(right)
    }

    fn solve_roots_consistent_inner(
        &mut self,
        target_indices: &[usize],
        initial_right: &[DeaRightRoot],
        tol: f64,
        need_left: bool,
    ) -> Result<(Vec<DeaRightRoot>, Vec<DeaRoot>)> {
        ensure!(tol.is_finite() && tol > 0.0, "invalid DEA tolerance");
        self.validate_right_roots(initial_right)?;
        if target_indices.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        for &idx in target_indices {
            ensure!(idx < initial_right.len(), "DEA target root index {idx} out of range");
        }
        let (evals_2p, evecs_2p) = self.pair_eigen();
        let mut right_cache = PersistentDavidson::new(false);
        let mut left_cache = PersistentDavidson::new(true);
        let multiplet_range = |roots: &[DeaRightRoot], idx: usize| -> (usize, usize) {
            let mut lo = idx;
            while lo > 0 && (roots[lo].energy - roots[lo - 1].energy).abs() < 1e-4 {
                lo -= 1;
            }
            let mut hi = idx + 1;
            while hi < roots.len() && (roots[hi].energy - roots[hi - 1].energy).abs() < 1e-4 {
                hi += 1;
            }
            (lo, hi)
        };
        if self.hole_ctx.is_none() {
            let n_solve = target_indices
                .iter()
                .map(|&idx| multiplet_range(initial_right, idx).1)
                .max()
                .unwrap();
            let right = self.solve_right_with_pair_eigen(
                n_solve,
                tol,
                None,
                None,
                &initial_right[..n_solve],
                false,
                &evals_2p,
                &evecs_2p,
            )?;
            if !need_left {
                let picked = target_indices.iter().map(|&idx| right[idx].clone()).collect();
                return Ok((picked, Vec::new()));
            }
            let left = self.solve_left_with_pair_eigen(right, &[], tol, &evals_2p, &evecs_2p)?;
            let picked = target_indices.iter().map(|&idx| left[idx].clone()).collect();
            return Ok((Vec::new(), picked));
        }

        let np = self.pairs.len();
        let init_omega = self.hole_omega;
        let init_hole_expects: Vec<f64> =
            initial_right.iter().map(|r| self.hole_expect_current(&r.right)).collect();
        let mut warm_left: Vec<Vec<f64>> = Vec::new();
        let mut out_right = Vec::with_capacity(if need_left { 0 } else { target_indices.len() });
        let mut out = Vec::with_capacity(if need_left { target_indices.len() } else { 0 });
        let defl_tol = 1e-3_f64.max(tol);
        let mut seeded_right = false;
        let dim = self.dimension();
        fn right_guess_pair(r: &DeaRightRoot, dim: usize) -> (&[f64], Option<&[f64]>) {
            let bi = r
                .base_image
                .as_deref()
                .filter(|v| v.len() == dim && v.iter().all(|x| x.is_finite()));
            (r.right.as_slice(), bi)
        }
        for &idx in target_indices {
            let (m_lo, m_hi) = multiplet_range(initial_right, idx);
            let n_solve = m_hi;
            if !seeded_right {
                let guesses: Vec<(&[f64], Option<&[f64]>)> =
                    initial_right.iter().map(|r| right_guess_pair(r, dim)).collect();
                right_cache.seed(&guesses, n_solve, dim);
                seeded_right = true;
            } else {
                let target_guesses: Vec<(&[f64], Option<&[f64]>)> =
                    initial_right[m_lo..m_hi].iter().map(|r| right_guess_pair(r, dim)).collect();
                let reset_guesses: Vec<(&[f64], Option<&[f64]>)> =
                    initial_right[..n_solve].iter().map(|r| right_guess_pair(r, dim)).collect();
                right_cache.seed_target(&target_guesses, &reset_guesses, n_solve, dim);
            }
            let mut work_right: Vec<DeaRightRoot> = initial_right[..n_solve].to_vec();

            // Zero-matvec first-order Rayleigh-Schrödinger + secant prediction of the
            // self-consistent root energy `E_idx` (`f(omega) = omega - E(omega) = 0`).
            let e0 = work_right[idx].energy;
            let s_init = init_hole_expects[idx];
            self.set_hole_energy_inner(e0, false)?;
            let s_e0 = self.hole_expect_current(&work_right[idx].right);
            let ds = s_e0 - s_init;
            let slope_est = if let Some(w0) = init_omega {
                let dw = e0 - w0;
                if dw.abs() > 1e-8 {
                    (1.0 - ds / dw).clamp(1.0, 5.0)
                } else {
                    1.0
                }
            } else {
                1.0
            };
            let mut omega = e0 + ds / slope_est;
            let mut need_update = (omega - e0).abs() > 1e-12;
            let mut prev_pt: Option<(f64, f64)> = None;
            let mut converged = false;
            for iter in 0..16 {
                if need_update {
                    self.set_hole_energy_inner(omega, false)?;
                }
                let step_tol = if iter == 0 && (omega - e0).abs() > 2e-3 {
                    tol.max(1e-5)
                } else if let Some((_, pf)) = prev_pt {
                    if pf.abs() > 1e-4 {
                        tol.max(1e-5)
                    } else {
                        tol
                    }
                } else {
                    tol
                };
                let root_tols: Vec<f64> =
                    (0..n_solve).map(|k| if k >= m_lo { step_tol } else { defl_tol }).collect();
                let ritz = right_cache.solve(
                    self,
                    n_solve,
                    step_tol,
                    Some(&root_tols),
                    &evals_2p,
                    &evecs_2p,
                )?;
                work_right = ritz
                    .into_iter()
                    .map(|r| {
                        let mut right = r.vector;
                        let norm = solver::dot(&right, &right).sqrt();
                        right.iter_mut().for_each(|v| *v /= norm);
                        let p2 = &right[..np];
                        DeaRightRoot {
                            energy: r.omega,
                            two_particle_weight: solver::dot(p2, p2),
                            right,
                            sector: (self.j_tot, self.parity),
                            basis_key: self.hbar.key,
                            base_image: None,
                        }
                    })
                    .collect();
                let next = work_right[idx].energy;
                let f = omega - next;
                if step_tol <= tol && f.abs() <= tol * (1.0 + next.abs()) {
                    converged = true;
                    break;
                }
                let omega_next = if let Some((pw, pf)) = prev_pt {
                    let dw = omega - pw;
                    if dw.abs() > 1e-14 {
                        let slope = (f - pf) / dw;
                        if slope.is_finite() && (0.8..=6.0).contains(&slope) {
                            omega - f / slope
                        } else {
                            next
                        }
                    } else {
                        next
                    }
                } else if let Some(w0) = init_omega {
                    let dw = omega - w0;
                    if f.abs() > 5e-4 && dw.abs() > 1e-5 {
                        let f0 = w0 - e0;
                        let slope = (f - f0) / dw;
                        if slope.is_finite() && (0.8..=6.0).contains(&slope) {
                            omega - f / slope
                        } else {
                            next
                        }
                    } else {
                        next
                    }
                } else {
                    next
                };
                prev_pt = Some((omega, f));
                need_update = (omega_next - omega).abs() > 1e-15;
                omega = omega_next;
            }
            ensure!(
                converged,
                "self-consistent DEA(4p2h) root #{idx} failed to converge at {omega:.8} Ha"
            );
            self.warm_hole_cache_for_omega(omega)?;
            if !need_left {
                out_right.push(work_right[idx].clone());
                continue;
            }
            let left_guesses: Vec<(&[f64], Option<&[f64]>)> = work_right[..n_solve]
                .iter()
                .enumerate()
                .map(|(i, r)| {
                    let g = warm_left
                        .get(i)
                        .filter(|v| v.len() == dim)
                        .map(Vec::as_slice)
                        .unwrap_or(r.right.as_slice());
                    (g, None)
                })
                .collect();
            left_cache.seed_target(&left_guesses[m_lo..m_hi], &left_guesses, n_solve, dim);
            let left_tols: Vec<f64> =
                (0..n_solve).map(|k| if k >= m_lo { tol } else { defl_tol }).collect();
            let left_ritz =
                left_cache.solve(self, n_solve, tol, Some(&left_tols), &evals_2p, &evecs_2p)?;
            let left_block = self.biorthogonalize_left_roots(
                work_right[m_lo..m_hi].to_vec(),
                &left_ritz[m_lo..m_hi],
                tol,
            )?;
            if warm_left.len() < m_hi {
                warm_left.resize_with(m_hi, Vec::new);
            }
            for (k, r) in left_block.iter().enumerate() {
                warm_left[m_lo + k] = r.left.clone();
            }
            out.push(left_block[idx - m_lo].clone());
        }
        Ok((out_right, out))
    }

    /// Solve the lowest `nroots` biorthogonal `(L_k, R_k)` eigenstates (`L^T R = I`).
    pub fn solve(&self, nroots: usize, tol: f64) -> Result<Vec<DeaRoot>> {
        let (evals_2p, evecs_2p) = self.pair_eigen();
        let right = self.solve_right_with_pair_eigen(
            nroots,
            tol,
            None,
            None,
            &[],
            true,
            &evals_2p,
            &evecs_2p,
        )?;
        self.solve_left_with_pair_eigen(right, &[], tol, &evals_2p, &evecs_2p)
    }
}

/// Persistent Davidson Krylov subspace caching `base_images[j] = H_base * basis[j]` across
/// `omega` updates in `solve_roots_consistent`.
struct PersistentDavidson {
    basis: Vec<Vec<f64>>,
    base_images: Vec<Vec<f64>>,
    projected_base: Mat<f64>,
    filled_base: usize,
    transpose: bool,
    restarts: usize,
}

impl PersistentDavidson {
    fn new(transpose: bool) -> Self {
        Self {
            basis: Vec::new(),
            base_images: Vec::new(),
            projected_base: Mat::zeros(0, 0),
            filled_base: 0,
            transpose,
            restarts: 0,
        }
    }

    fn max_subspace(nroots: usize, dim: usize) -> usize {
        (3 * nroots + 12).max(28).min(dim)
    }

    fn seed(&mut self, guesses: &[(&[f64], Option<&[f64]>)], nroots: usize, dim: usize) {
        let max_subspace = Self::max_subspace(nroots, dim);
        self.seed_inner(guesses, max_subspace, 1e-13);
    }

    fn seed_target(
        &mut self,
        targets: &[(&[f64], Option<&[f64]>)],
        reset_guesses: &[(&[f64], Option<&[f64]>)],
        nroots: usize,
        dim: usize,
    ) {
        let max_subspace = Self::max_subspace(nroots, dim);
        let min_rel = if self.basis.len() >= nroots { 1e-8 } else { 1e-13 };
        let missing = self.count_unspanned(targets, min_rel);
        if missing == 0 {
            return;
        }
        if self.basis.len() + missing > max_subspace {
            self.basis.clear();
            self.base_images.clear();
            self.filled_base = 0;
            self.restarts = 0;
            self.seed_inner(reset_guesses, max_subspace, 1e-13);
            return;
        }
        self.seed_inner(targets, max_subspace, min_rel);
    }

    fn count_unspanned(&self, guesses: &[(&[f64], Option<&[f64]>)], min_rel: f64) -> usize {
        let mut temp: Vec<Vec<f64>> = Vec::new();
        for &(v, _) in guesses {
            let mut q = v.to_vec();
            let initial = solver::norm(&q);
            if !initial.is_finite() || initial == 0.0 {
                continue;
            }
            for _ in 0..2 {
                for u in self.basis.iter().chain(&temp) {
                    let w = solver::dot(&q, u);
                    solver::axpy(&mut q, -w, u);
                }
            }
            let len = solver::norm(&q);
            if len.is_finite() && len > min_rel * initial {
                let inv = 1.0 / len;
                q.iter_mut().for_each(|x| *x *= inv);
                temp.push(q);
            }
        }
        temp.len()
    }

    fn seed_inner(
        &mut self,
        guesses: &[(&[f64], Option<&[f64]>)],
        max_subspace: usize,
        min_rel: f64,
    ) {
        let mut fallback: Vec<Vec<f64>> = Vec::new();
        for &(v, bi_opt) in guesses {
            if self.basis.len() + fallback.len() >= max_subspace {
                break;
            }
            if let (Some(bi), true) = (bi_opt, self.base_images.len() == self.basis.len()) {
                let mut q = v.to_vec();
                let mut bq = bi.to_vec();
                let initial = solver::norm(&q);
                if !initial.is_finite() || initial == 0.0 {
                    continue;
                }
                for _ in 0..2 {
                    for (u, bu) in self.basis.iter().zip(&self.base_images) {
                        let w = solver::dot(&q, u);
                        solver::axpy(&mut q, -w, u);
                        solver::axpy(&mut bq, -w, bu);
                    }
                }
                let len = solver::norm(&q);
                if !len.is_finite() || len <= min_rel * initial {
                    continue;
                }
                let inv = 1.0 / len;
                q.iter_mut().for_each(|x| *x *= inv);
                if len >= 0.05 * initial {
                    bq.iter_mut().for_each(|x| *x *= inv);
                    self.basis.push(q);
                    self.base_images.push(bq);
                } else {
                    fallback.push(q);
                }
            } else {
                fallback.push(v.to_vec());
            }
        }
        for v in fallback {
            if self.basis.len() >= max_subspace {
                break;
            }
            if let Some(q) = ortho_vec_tol(v, &self.basis, min_rel) {
                self.basis.push(q);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn solve(
        &mut self,
        ham: &DeaHamiltonian<'_>,
        nroots: usize,
        tol: f64,
        root_tols: Option<&[f64]>,
        evals_2p: &[f64],
        evecs_2p: &Mat<f64>,
    ) -> Result<Vec<crate::dcb::davidson::Ritz>> {
        let dim = ham.dimension();
        let np = ham.pairs.len();
        let max_subspace = Self::max_subspace(nroots, dim);
        if self.basis.len() < nroots {
            let mut order: Vec<usize> = (0..dim).collect();
            order.sort_by(|&a, &b| ham.diagonal[a].total_cmp(&ham.diagonal[b]));
            for &k in &order {
                if self.basis.len() >= nroots.min(max_subspace) {
                    break;
                }
                let mut u = vec![0.0; dim];
                u[k] = 1.0;
                if let Some(q) = ortho_vec(u, &self.basis) {
                    self.basis.push(q);
                }
            }
        }

        let has_sigma = !ham.hole_self_energy.is_empty()
            || !ham.hole_coupling_2p_3p1h.is_empty()
            || !ham.hole_coupling_dense.is_empty();
        // Store only the `(2p, 3p1h)` slices `Sigma(omega) * basis[j]` locally during this solve.
        let mut sigma_images_2p: Vec<Vec<f64>> = Vec::new();
        let mut sigma_images_3p: Vec<Vec<f64>> = Vec::new();
        let mut projected = Mat::<f64>::zeros(max_subspace, max_subspace);
        let mut filled = 0usize;
        let mut last = f64::INFINITY;
        let mut checked_drift = false;

        let combine = |vecs: &[Vec<f64>], coeff: &[f64]| -> Vec<f64> {
            let mut out = vec![0.0; dim];
            for (b, &c) in vecs.iter().zip(coeff) {
                solver::axpy(&mut out, c, b);
            }
            out
        };

        for _ in 0..200 {
            if self.base_images.len() < self.basis.len() {
                let pending: Vec<&[f64]> =
                    self.basis[self.base_images.len()..].iter().map(Vec::as_slice).collect();
                let mut new_base = ham.action_base_batch(&pending, self.transpose);
                self.base_images.append(&mut new_base);
            }
            let m = self.basis.len();
            if m > self.projected_base.nrows() {
                let new_cap = m.max(max_subspace);
                let mut grown = Mat::<f64>::zeros(new_cap, new_cap);
                for j in 0..self.filled_base {
                    for i in 0..self.filled_base {
                        grown[(i, j)] = self.projected_base[(i, j)];
                    }
                }
                self.projected_base = grown;
            }
            for j in 0..m {
                let start = if j < self.filled_base { self.filled_base } else { 0 };
                for i in start..m {
                    self.projected_base[(i, j)] = solver::dot(&self.basis[i], &self.base_images[j]);
                }
            }
            self.filled_base = m;

            if has_sigma && sigma_images_3p.len() < m {
                let pending: Vec<&[f64]> =
                    self.basis[sigma_images_3p.len()..m].iter().map(Vec::as_slice).collect();
                let (mut new_2p, mut new_3p) =
                    ham.hole_self_energy_split_batch(&pending, self.transpose);
                sigma_images_2p.append(&mut new_2p);
                sigma_images_3p.append(&mut new_3p);
            }

            if m > projected.nrows() {
                let mut grown = Mat::<f64>::zeros(m, m);
                for j in 0..filled {
                    for i in 0..filled {
                        grown[(i, j)] = projected[(i, j)];
                    }
                }
                projected = grown;
            }
            for j in 0..m {
                let start = if j < filled { filled } else { 0 };
                for i in start..m {
                    let mut v = self.projected_base[(i, j)];
                    if has_sigma {
                        v += solver::dot(&self.basis[i][..np], &sigma_images_2p[j])
                            + solver::dot(&self.basis[i][np..], &sigma_images_3p[j]);
                    }
                    projected[(i, j)] = v;
                }
            }
            filled = m;
            let matrix = projected.submatrix(0, 0, m, m);
            ensure!(
                (0..m).all(|i| (0..m).all(|j| matrix[(i, j)].is_finite())),
                "nonfinite persistent DEA Davidson projection"
            );
            let eig = matrix
                .eigen(Par::Seq)
                .map_err(|e| anyhow::anyhow!("DEA Ritz diagonalization failed: {e:?}"))?;
            let mut ids: Vec<usize> = (0..m)
                .filter(|&j| eig.S()[j].im.abs() < tol.max(1e-12) && eig.S()[j].re.is_finite())
                .collect();
            ids.sort_by(|&a, &b| eig.S()[a].re.total_cmp(&eig.S()[b].re));

            let mut roots = Vec::with_capacity(nroots);
            let mut corrections = Vec::new();
            let mut coefficients = Vec::new();
            last = 0.0;
            let mut all_converged = true;
            for (idx, k) in ids.into_iter().take(nroots).enumerate() {
                let omega = eig.S()[k].re;
                let col = eig.U().col(k);
                let pivot = (0..m)
                    .max_by(|&a, &b| col[a].norm_sqr().total_cmp(&col[b].norm_sqr()))
                    .unwrap();
                let phase = col[pivot].conj() / col[pivot].norm();
                let coeff: Vec<f64> = (0..m).map(|i| (col[i] * phase).re).collect();
                let vector = combine(&self.basis, &coeff);
                let mut image = combine(&self.base_images, &coeff);
                if has_sigma {
                    let (img_2p, img_3p) = image.split_at_mut(np);
                    for (sb, &c) in sigma_images_2p.iter().zip(&coeff) {
                        solver::axpy(img_2p, c, sb);
                    }
                    for (sb, &c) in sigma_images_3p.iter().zip(&coeff) {
                        solver::axpy(img_3p, c, sb);
                    }
                }
                let mut residual = image.clone();
                solver::axpy(&mut residual, -omega, &vector);
                let err = solver::norm(&residual);
                ensure!(err.is_finite(), "nonfinite persistent DEA Ritz residual");
                let root_tol = root_tols.and_then(|t| t.get(idx).copied()).unwrap_or(tol);
                last = last.max(err);
                coefficients.push(coeff);
                if err > root_tol {
                    all_converged = false;
                    ham.precondition_block(evals_2p, evecs_2p, omega, &mut residual);
                    corrections.push(residual);
                }
                roots.push(crate::dcb::davidson::Ritz { omega, vector, image });
            }
            if roots.len() == nroots && all_converged {
                // Verify true full-operator residuals once if cached base images were rotated.
                if self.restarts > 0 && !checked_drift {
                    let vec_refs: Vec<&[f64]> = roots.iter().map(|r| r.vector.as_slice()).collect();
                    let true_imgs = ham.action_batch(&vec_refs, self.transpose);
                    let mut drifted = false;
                    for (idx, (r, t_img)) in roots.iter().zip(&true_imgs).enumerate() {
                        let mut res = t_img.clone();
                        solver::axpy(&mut res, -r.omega, &r.vector);
                        let err = solver::norm(&res);
                        let root_tol = root_tols.and_then(|t| t.get(idx).copied()).unwrap_or(tol);
                        if err > root_tol {
                            drifted = true;
                            break;
                        }
                    }
                    if drifted {
                        let mut fresh: Vec<Vec<f64>> = Vec::with_capacity(roots.len());
                        for r in roots {
                            if let Some(q) = ortho_vec(r.vector, &fresh) {
                                fresh.push(q);
                            }
                        }
                        if fresh.len() < nroots {
                            let mut order: Vec<usize> = (0..dim).collect();
                            order.sort_by(|&a, &b| ham.diagonal[a].total_cmp(&ham.diagonal[b]));
                            for &k in &order {
                                if fresh.len() >= nroots.min(max_subspace) {
                                    break;
                                }
                                let mut u = vec![0.0; dim];
                                u[k] = 1.0;
                                if let Some(q) = ortho_vec(u, &fresh) {
                                    fresh.push(q);
                                }
                            }
                        }
                        self.basis = fresh;
                        self.base_images.clear();
                        self.filled_base = 0;
                        sigma_images_2p.clear();
                        sigma_images_3p.clear();
                        filled = 0;
                        self.restarts = 0;
                        checked_drift = true;
                        continue;
                    }
                }
                return Ok(roots);
            }
            if m == dim {
                anyhow::bail!(
                    "persistent DEA Davidson has {} real roots, requested {nroots}, residual {last:e}",
                    roots.len()
                );
            }
            if m + corrections.len() > max_subspace || m >= max_subspace {
                let mut rotation: Vec<Vec<f64>> = Vec::new();
                for c in coefficients {
                    if let Some(v) = ortho_vec(c, &rotation) {
                        rotation.push(v);
                    }
                }
                let new_basis: Vec<Vec<f64>> =
                    rotation.iter().map(|v| combine(&self.basis, v)).collect();
                let new_base: Vec<Vec<f64>> =
                    rotation.iter().map(|v| combine(&self.base_images, v)).collect();
                self.basis = new_basis;
                self.base_images = new_base;
                self.filled_base = 0;
                sigma_images_2p.clear();
                sigma_images_3p.clear();
                filled = 0;
                self.restarts += 1;
            }
            let before = self.basis.len();
            for c in corrections {
                if let Some(v) = ortho_vec(c, &self.basis) {
                    self.basis.push(v);
                }
                if self.basis.len() >= max_subspace {
                    break;
                }
            }
            if before == self.basis.len() {
                let mut order: Vec<usize> = (0..dim).collect();
                order.sort_by(|&a, &b| ham.diagonal[a].total_cmp(&ham.diagonal[b]));
                if let Some(v) = order.into_iter().find_map(|k| {
                    let mut u = vec![0.0; dim];
                    u[k] = 1.0;
                    ortho_vec(u, &self.basis)
                }) {
                    self.basis.push(v);
                } else {
                    anyhow::bail!("persistent DEA Davidson stagnated at residual {last:e}");
                }
            }
        }
        anyhow::bail!("persistent DEA Davidson exceeded 200 iterations, residual {last:e}")
    }
}

fn ortho_vec(x: Vec<f64>, basis: &[Vec<f64>]) -> Option<Vec<f64>> {
    ortho_vec_tol(x, basis, 1e-13)
}

fn ortho_vec_tol(mut x: Vec<f64>, basis: &[Vec<f64>], min_rel: f64) -> Option<Vec<f64>> {
    let initial = solver::norm(&x);
    if !initial.is_finite() || initial == 0.0 {
        return None;
    }
    for _ in 0..2 {
        for b in basis {
            let w = solver::dot(&x, b);
            solver::axpy(&mut x, -w, b);
        }
    }
    let len = solver::norm(&x);
    if !len.is_finite() || len <= min_rel * initial {
        return None;
    }
    x.iter_mut().for_each(|v| *v /= len);
    Some(x)
}

fn push_csr_chunks<K1: Copy + Ord + Send, K2: Copy + Ord + Send, Out>(
    mut flat: Vec<(K1, K2, PanelLeg)>,
    max_cols: usize,
    mut emit: impl FnMut(K1, CsrPanel) -> Out,
) -> Vec<Out> {
    #[cfg(not(target_arch = "wasm32"))]
    flat.par_sort_unstable_by_key(|&(k1, k2, _)| (k1, k2));
    #[cfg(target_arch = "wasm32")]
    flat.sort_unstable_by_key(|&(k1, k2, _)| (k1, k2));
    let mut out = Vec::new();
    let mut i = 0;
    let init_cap = max_cols.min(64) + 1;
    while i < flat.len() {
        let k1 = flat[i].0;
        let mut col_offsets = Vec::with_capacity(init_cap);
        let mut legs = Vec::new();
        col_offsets.push(0);
        while i < flat.len() && flat[i].0 == k1 {
            let k2 = flat[i].1;
            while i < flat.len() && flat[i].0 == k1 && flat[i].1 == k2 {
                legs.push(flat[i].2);
                i += 1;
            }
            col_offsets.push(legs.len() as u32);
            if col_offsets.len() - 1 == max_cols {
                out.push(emit(k1, CsrPanel { col_offsets, legs }));
                col_offsets = Vec::with_capacity(init_cap);
                legs = Vec::new();
                col_offsets.push(0);
            }
        }
        if col_offsets.len() > 1 {
            out.push(emit(k1, CsrPanel { col_offsets, legs }));
        }
    }
    out
}

fn plan_ladders(
    h: &RadialHBar<'_>,
    triples_basis: &[Triple],
    triples_vec: &[DeaTriple],
) -> Vec<LadderChunk> {
    // Flat `(channel, rows)`, spectator `(r, i, j2_p)`, `PanelLeg` -> sort -> CSR chunks (<= 64 cols).
    let mut flat = Vec::with_capacity(triples_vec.len() * 4);
    for (index, dt) in triples_vec.iter().enumerate() {
        let t = &triples_basis[dt.triple];
        for peel in &t.peel {
            let (ch, row, rows) = h.ladders.particle_row(peel.j, peel.p, peel.q);
            flat.push((
                (ch, rows),
                (peel.spectator, dt.i, t.j2),
                PanelLeg { index, row, weight: peel.weight },
            ));
        }
    }
    push_csr_chunks(flat, 64, |(channel, rows), panel| LadderChunk { channel, rows, panel })
}

fn plan_fock_sub(
    h: &RadialHBar<'_>,
    triples_basis: &[Triple],
    triples_vec: &[DeaTriple],
) -> Vec<FockSubGroup> {
    let cs = h.cs;
    let mut kap_pos = vec![0usize; cs.orbs.len()];
    for ids in cs.virt_by_kap.values() {
        for (pos, &oid) in ids.iter().enumerate() {
            kap_pos[oid] = pos;
        }
    }
    let mut flat = Vec::with_capacity(triples_vec.len() * 4);
    for (index, dt) in triples_vec.iter().enumerate() {
        let t = &triples_basis[dt.triple];
        for peel in &t.peel {
            let kap = cs.orbs[peel.spectator].kappa;
            flat.push((
                kap,
                (peel.p, peel.q, peel.j, dt.i, t.j2),
                PanelLeg { index, row: kap_pos[peel.spectator], weight: peel.weight },
            ));
        }
    }
    push_csr_chunks(flat, usize::MAX / 2, |kap, panel| {
        let ids = &cs.virt_by_kap[&kap];
        let fvv = Mat::from_fn(ids.len(), ids.len(), |r, c| h.f(ids[r], ids[c]));
        FockSubGroup { fvv, panel }
    })
}

fn plan_rings(
    h: &RadialHBar<'_>,
    triples_basis: &[Triple],
    triples_vec: &[DeaTriple],
    jf: f64,
) -> Vec<RingChunk> {
    let cs = h.cs;
    let nv = cs.virt_indices.len();
    let mut flat = Vec::with_capacity(triples_vec.len() * 8);
    let mut angular: HashMap<(usize, usize, usize, usize, usize), f64> = HashMap::new();

    for (index, dt) in triples_vec.iter().enumerate() {
        let t = &triples_basis[dt.triple];
        let jp = 0.5 * f64::from(t.j2);
        let ji = cs.orbs[dt.i].j;
        for peel in &t.peel {
            let r = peel.spectator;
            let jr = cs.orbs[r].j;
            let j_pq = peel.j as f64;
            let par = (cs.orbs[r].l + cs.orbs[dt.i].l) % 2;
            let lo = (jr - ji).abs().max((j_pq - jf).abs()) as usize;
            let hi = (jr + ji).min(j_pq + jf) as usize;
            for k in lo..=hi {
                let key = (
                    peel.j,
                    (2.0 * jr).round() as usize,
                    t.j2 as usize,
                    (2.0 * ji).round() as usize,
                    k,
                );
                let rec = *angular.entry(key).or_insert_with(|| {
                    let kf = k as f64;
                    // Edmonds Eq. (6.1.5): <[j_pq, (j_r j_i)_k]_J | [(j_pq j_r)_{Jp}, j_i]_J>
                    phase(j_pq + jr + ji + jf)
                        * hat(jp)
                        * hat(kf)
                        * wigner6j(j_pq, jr, jp, ji, jf, kf)
                });
                if rec.abs() > 1e-16 {
                    let ph = &h.core.hbar.w_ph_bar[k][par];
                    let row = ph.row_of()[h.pos[dt.i] * nv + h.pos[r]];
                    flat.push((
                        (k, par),
                        (peel.p, peel.q, peel.j),
                        PanelLeg { index, row, weight: peel.weight * rec },
                    ));
                }
            }
        }
    }

    push_csr_chunks(flat, 64, |(rank, parity), panel| RingChunk { rank, parity, panel })
}

use super::operator::recouple_pair_hole;

#[inline]
fn push_sorted_acc(col: &mut Vec<(usize, f64)>, idx: usize, val: f64) {
    if let Some(last) = col.last_mut() {
        if last.0 == idx {
            last.1 += val;
            return;
        }
    }
    col.push((idx, val));
}

fn plan_three_body(
    h: &RadialHBar<'_>,
    triples_basis: &[Triple],
    triples_vec: &[DeaTriple],
    jf: f64,
) -> Vec<ThreeBodySpectator> {
    let cs = h.cs;
    // Group by `(spectator r, kappa_h)` -> monotonic `(triple_state_idx, hole_col, t_val, g_val)`.
    #[allow(clippy::type_complexity)]
    let mut by_spec: HashMap<(usize, i32), Vec<(usize, usize, f64, f64)>> = HashMap::new();
    let mut holes_by_kap: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
    for &hc in &cs.core_indices {
        holes_by_kap.entry(cs.orbs[hc].kappa).or_default().push(hc);
    }
    let mut angular: HashMap<(usize, usize, i32, usize, i32), f64> = HashMap::new();

    for (idx, dt) in triples_vec.iter().enumerate() {
        let t = &triples_basis[dt.triple];
        let jp = 0.5 * f64::from(t.j2);
        let ji = cs.orbs[dt.i].j;
        let ji2 = (2.0 * ji).round() as usize;
        let li = cs.orbs[dt.i].l;
        for peel in &t.peel {
            let r = peel.spectator;
            let jr = cs.orbs[r].j;
            let jr2 = (2.0 * jr).round() as usize;
            let j_pq = peel.j as f64;
            let par_2p1h = (cs.orbs[peel.p].l + cs.orbs[peel.q].l + li) % 2;
            for (&kap_h, h_list) in &holes_by_kap {
                let oh0 = &cs.orbs[h_list[0]];
                if oh0.l % 2 != par_2p1h {
                    continue;
                }
                let jh = oh0.j;
                let base_ang =
                    *angular.entry((peel.j, jr2, t.j2, ji2, kap_h)).or_insert_with(|| {
                        if !triangle(j_pq, ji, jh) || !triangle(jr, jh, jf) {
                            return 0.0;
                        }
                        let rec = recouple_pair_hole(j_pq, jr, jp, ji, jf, jh);
                        if rec.abs() < 1e-16 {
                            return 0.0;
                        }
                        // Identical to `EaPair::pair_factor` (`ea/hamiltonian.rs:34,174`).
                        let ea_fac = phase(j_pq + ji - jh + 1.0) * hat(j_pq) / hat(jh);
                        rec * ea_fac
                    });
                if base_ang == 0.0 {
                    continue;
                }
                let base_w = peel.weight * base_ang;
                let list = by_spec.entry((r, kap_h)).or_default();
                for (col, &hc) in h_list.iter().enumerate() {
                    let w = base_w / pair_norm(hc, dt.i);
                    let tv = w * h.ladders.t2(peel.j, peel.p, peel.q, hc, dt.i);
                    let gv = w * h.ladders.oovv(peel.j, hc, dt.i, peel.p, peel.q);
                    if tv != 0.0 || gv != 0.0 {
                        list.push((idx, col, tv, gv));
                    }
                }
            }
        }
    }

    let mut specs: Vec<_> = by_spec.into_iter().collect();
    specs.sort_unstable_by_key(|&(k, _)| k);
    specs
        .into_iter()
        .filter_map(|((_, kap_h), items)| {
            if items.is_empty() {
                return None;
            }
            let nh = holes_by_kap[&kap_h].len();
            let mut entries = Vec::new();
            for &(idx, _, _, _) in &items {
                if entries.last().copied() != Some(idx) {
                    entries.push(idx);
                }
            }
            let mut hole_t = Mat::zeros(entries.len(), nh);
            let mut hole_g = Mat::zeros(entries.len(), nh);
            let mut row = 0usize;
            for (idx, col, tv, gv) in items {
                while entries[row] != idx {
                    row += 1;
                }
                hole_t[(row, col)] += tv;
                hole_g[(row, col)] += gv;
            }
            Some(ThreeBodySpectator { entries, hole_t, hole_g })
        })
        .collect()
}

fn plan_coupling_2p_3p1h(
    h: &RadialHBar<'_>,
    pairs: &[DeaPair],
    triples_basis: &[Triple],
    triples_vec: &[DeaTriple],
    j_tot: usize,
) -> Coupling2p3p1h {
    let cs = h.cs;
    let jf = j_tot as f64;
    let np = pairs.len();
    let n_orb = cs.orbs.len();
    let mut pair_lut = vec![usize::MAX; n_orb * n_orb];
    for (idx, p) in pairs.iter().enumerate() {
        pair_lut[p.a * n_orb + p.b] = idx;
    }
    let mut rec_cache: HashMap<(usize, usize, i32, usize, usize), f64> = HashMap::new();
    let mut exc_cols: Vec<Vec<(usize, f64)>> = vec![Vec::new(); np];
    let mut dexc_cols: Vec<Vec<(usize, f64)>> = vec![Vec::new(); np];

    // 1. 1-body `F_ov` (`3p1h -> 2p`) and 2-body `vv_ov` / `g_ov_vv` (`2p <-> 3p1h`)
    for (t_idx, dt) in triples_vec.iter().enumerate() {
        let t = &triples_basis[dt.triple];
        let jp = 0.5 * f64::from(t.j2);
        let oi = &cs.orbs[dt.i];
        let ji = oi.j;
        let ji2 = (2.0 * ji).round() as usize;
        for peel in &t.peel {
            let r = peel.spectator;
            let or = &cs.orbs[r];
            let jr = or.j;
            let jr2 = (2.0 * jr).round() as usize;
            let j_pq = peel.j as f64;

            // (a) 1-body `F(i, r)` (`3p1h -> 2p`): requires `kappa_r == kappa_i` and `j_pq == J`.
            if peel.j == j_tot && or.kappa == oi.kappa {
                let f_ir = h.f(dt.i, r);
                if f_ir != 0.0 {
                    let p_idx = pair_lut[peel.p * n_orb + peel.q];
                    if p_idx != usize::MAX {
                        let c1 = phase(jf + jr - jp) * hat(jp) / hat(jf);
                        push_sorted_acc(&mut dexc_cols[p_idx], t_idx, peel.weight * c1 * f_ir);
                    }
                }
            }

            // (b) 2-body `vv_ov` (`2p -> 3p1h`) and `g_ov_vv` (`3p1h -> 2p`) acting on `(p,q,i) <-> x`
            //     with spectator `r`, coupling `(r, x)_J` to canonical `2p` pair `(a, b)_J`.
            let par_2p1h = (cs.orbs[peel.p].l + cs.orbs[peel.q].l + oi.l) % 2;
            for x_ids in cs.virt_by_kap.values() {
                let ox0 = &cs.orbs[x_ids[0]];
                if ox0.l % 2 != par_2p1h {
                    continue;
                }
                let jx = ox0.j;
                let jx2 = (2.0 * jx).round() as usize;
                if !triangle(j_pq, ji, jx) || !triangle(jr, jx, jf) {
                    continue;
                }
                let rec = *rec_cache
                    .entry((peel.j, jr2, t.j2, ji2, jx2))
                    .or_insert_with(|| recouple_pair_hole(j_pq, jr, jp, ji, jf, jx));
                if rec.abs() < 1e-16 {
                    continue;
                }
                let ea_v = -hat(j_pq) / hat(jx);
                let base_w = peel.weight * rec * ea_v;
                for &x in x_ids {
                    let (a, b, pair_w) = if r == x {
                        if !j_tot.is_multiple_of(2) {
                            continue;
                        }
                        (r, r, std::f64::consts::SQRT_2)
                    } else if r < x {
                        (r, x, 1.0)
                    } else {
                        (x, r, -phase(jr + jx - jf))
                    };
                    let p_idx = pair_lut[a * n_orb + b];
                    if p_idx == usize::MAX {
                        continue;
                    }
                    let (exc_v, _) = h.mixed.attachment(peel.j, peel.p, peel.q, dt.i, x);
                    let dexc_v = h.mixed.g_ov_vv(peel.j, dt.i, x, peel.p, peel.q);
                    let w = base_w * pair_w;
                    if exc_v != 0.0 {
                        push_sorted_acc(&mut exc_cols[p_idx], t_idx, w * exc_v);
                    }
                    if dexc_v != 0.0 {
                        push_sorted_acc(&mut dexc_cols[p_idx], t_idx, w * dexc_v);
                    }
                }
            }
        }
    }
    for col in &mut exc_cols {
        col.retain(|&(_, v)| v.abs() > 1e-16);
    }
    for col in &mut dexc_cols {
        col.retain(|&(_, v)| v.abs() > 1e-16);
    }

    // 2. 3-body `2p -> 3p1h`: `-\sum_m T_2(pq, im) g_ov_vv(J, m, r, d, e)` factored through `(m, r)`.
    let mut mr_list: Vec<(usize, usize)> = Vec::new();
    let mut mr_lut = vec![usize::MAX; n_orb * n_orb];
    let par_j = pairs.first().map_or(0, |p| (cs.orbs[p.a].l + cs.orbs[p.b].l) % 2);
    for &m in &cs.core_indices {
        for &r in &cs.virt_indices {
            let (om, or) = (&cs.orbs[m], &cs.orbs[r]);
            if (om.l + or.l) % 2 == par_j && triangle(om.j, or.j, jf) {
                mr_lut[m * n_orb + r] = mr_list.len();
                mr_list.push((m, r));
            }
        }
    }
    let g_mr_2p = Mat::from_fn(mr_list.len(), np, |mr, p_idx| {
        let (m, r) = mr_list[mr];
        let p = pairs[p_idx];
        h.mixed.g_ov_vv(j_tot, m, r, p.a, p.b)
    });
    let mut t_mr_cols: Vec<Vec<(usize, f64)>> = vec![Vec::new(); mr_list.len()];
    for (t_idx, dt) in triples_vec.iter().enumerate() {
        let t = &triples_basis[dt.triple];
        let jp = 0.5 * f64::from(t.j2);
        let ji = cs.orbs[dt.i].j;
        let ji2 = (2.0 * ji).round() as usize;
        for peel in &t.peel {
            let r = peel.spectator;
            let jr = cs.orbs[r].j;
            let jr2 = (2.0 * jr).round() as usize;
            let j_pq = peel.j as f64;
            for &m in &cs.core_indices {
                let mr = mr_lut[m * n_orb + r];
                if mr == usize::MAX {
                    continue;
                }
                let jm = cs.orbs[m].j;
                if !triangle(ji, jm, j_pq)
                    || (cs.orbs[dt.i].l + cs.orbs[m].l) % 2
                        != (cs.orbs[peel.p].l + cs.orbs[peel.q].l) % 2
                {
                    continue;
                }
                let t2 = h.ladders.t2(peel.j, peel.p, peel.q, dt.i, m);
                if t2 == 0.0 {
                    continue;
                }
                let jm2 = (2.0 * jm).round() as usize;
                let rec = *rec_cache
                    .entry((peel.j, jr2, t.j2, ji2, jm2))
                    .or_insert_with(|| recouple_pair_hole(j_pq, jr, jp, ji, jf, jm));
                let ea_fac = phase(j_pq + ji - jm + 1.0) * hat(j_pq) / hat(jm);
                let swap_rm = -phase(jm + jr - jf);
                let swap_mi = -phase(ji + jm - j_pq);
                let w = -peel.weight * rec * ea_fac * swap_rm * swap_mi * t2 / pair_norm(dt.i, m);
                if w != 0.0 {
                    push_sorted_acc(&mut t_mr_cols[mr], t_idx, w);
                }
            }
        }
    }
    for col in &mut t_mr_cols {
        col.retain(|&(_, v)| v.abs() > 1e-16);
    }

    Coupling2p3p1h { exc_cols, dexc_cols, g_mr_2p, t_mr_cols }
}

/// Assemble and diagonalize the bare (undressed) two-valence CI Hamiltonian `H_0 + V_Coulomb`
/// on canonical `(a <= b)` pairs at total angular momentum `j_tot`.
pub(in crate::dcb) fn bare_2p_ci_eigenstates_with(
    cs: &CoulombSpace,
    racah: &crate::dcb::ip_ccsd::Recoupling,
    pairs: &[DeaPair],
    j_tot: usize,
) -> (Vec<f64>, Mat<f64>) {
    let np = pairs.len();
    if np == 0 {
        return (Vec::new(), Mat::zeros(0, 0));
    }
    let direct = |ids: [usize; 4], j: usize| -> f64 {
        let [p, q, r, s] = ids;
        racah
            .coefficients(cs, ids, j)
            .iter()
            .enumerate()
            .filter(|(_, w)| **w != 0.0)
            .map(|(k, w)| w * cs.x_k(k, p, q, r, s))
            .sum()
    };
    let mut h = Mat::zeros(np, np);
    for r in 0..np {
        let pr = pairs[r];
        let nr = pair_norm(pr.a, pr.b);
        for c in r..np {
            let pc = pairs[c];
            let nc = pair_norm(pc.a, pc.b);
            let exch = -phase(cs.orbs[pc.a].j + cs.orbs[pc.b].j - j_tot as f64);
            let mut val = nr
                * nc
                * (direct([pr.a, pr.b, pc.a, pc.b], j_tot)
                    + exch * direct([pr.a, pr.b, pc.b, pc.a], j_tot));
            if r == c {
                val += cs.orbs[pr.a].energy_au + cs.orbs[pr.b].energy_au;
            }
            h[(r, c)] = val;
            h[(c, r)] = val;
        }
    }
    crate::linalg::symmetric_eigen(&h)
}
