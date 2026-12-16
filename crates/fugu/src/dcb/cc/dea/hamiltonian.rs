//! Double electron attachment Hamiltonian `Hbar = exp(-T) H exp(T)` projected onto the
//! orthonormal spherical-tensor `2p + 3p1h` basis for a given total angular momentum `J` and
//! parity.

use crate::angular::wigner6j;
use crate::dcb::all_order::{CcsdCore, CoulombSpace};
use crate::dcb::cc::{
    hbar::RadialHBar,
    solver,
    tensor::{hat, pair_norm, phase, triangle},
    triples::basis::{triples, Triple},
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
}

/// Biorthogonal `DEA-EOM-CCSD` eigenstate (`L^T R = 1`) with unit-norm right vector.
#[derive(Clone, Debug)]
pub struct DeaRoot {
    pub state: DeaRightRoot,
    pub left: Vec<f64>,
    /// Evaluation energy `omega` (Ha) used for the folded `4p2h` hole self-energy when active.
    pub(super) hole_omega: Option<f64>,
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
    cache: BTreeMap<i32, std::sync::RwLock<HashMap<u64, HoleSigmaPair>>>,
}

impl DeaHoleContext {
    /// Upper bound on cached `(Sigma, -d Sigma / d eps)` entries retained per `kappa` channel so
    /// shared contexts keep converged root energies warm without unbounded memory growth.
    const MAX_CACHE_ENTRIES_PER_KAP: usize = 65_536;

    pub(in crate::dcb) fn new(
        ip_tables: Arc<BTreeMap<i32, crate::dcb::ip_ccsd::IpHoleSelfEnergy>>,
        cbs_rem: Option<Arc<crate::dcb::fno::CoreHoleMp2CbsRemainder>>,
    ) -> Self {
        let cache =
            ip_tables.keys().map(|&kap| (kap, std::sync::RwLock::new(HashMap::new()))).collect();
        Self { ip_tables, cbs_rem, cache }
    }

    pub(in crate::dcb) fn get_or_eval(
        &self,
        cs: &CoulombSpace,
        kap: i32,
        eps_t: f64,
    ) -> Result<HoleSigmaPair> {
        let tbl = self
            .ip_tables
            .get(&kap)
            .ok_or_else(|| anyhow::anyhow!("missing IP hole self-energy for kappa={kap}"))?;
        let eps_c = eps_t.min(tbl.eps_max);
        let bits = eps_c.to_bits();
        if let Some(lock) = self.cache.get(&kap) {
            if let Ok(guard) = lock.read() {
                if let Some(val) = guard.get(&bits) {
                    return Ok(val.clone());
                }
            }
        }
        let (mut s, mut ds) = tbl.eval_sigma_and_overlap_diag(eps_c).map_err(anyhow::Error::msg)?;
        if let Some(rem) = self.cbs_rem.as_deref() {
            let nh = tbl.singles.len();
            for (ih, &cid) in tbl.singles.iter().enumerate() {
                let oc = &cs.orbs[cid];
                let (sc, dsc) = rem.shift_and_overlap_2h1p_au((oc.n, oc.kappa), eps_c);
                s[ih * nh + ih] += sc;
                ds[ih * nh + ih] += dsc;
            }
        }
        let pair = if tbl.singles.len() == 1 {
            HoleSigmaPair::Scalar(s[0], ds[0])
        } else {
            HoleSigmaPair::Dense { sig: Arc::from(s), dsig: Arc::from(ds) }
        };
        if let Some(lock) = self.cache.get(&kap) {
            if let Ok(mut guard) = lock.write() {
                if guard.len() >= Self::MAX_CACHE_ENTRIES_PER_KAP && !guard.contains_key(&bits) {
                    guard.clear();
                }
                guard.entry(bits).or_insert_with(|| pair.clone());
            }
        }
        Ok(pair)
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
                for (ih, &hk) in hole_keys.iter().enumerate() {
                    let (sc, dsc) = rem.shift_and_overlap_2h1p_au(hk, eps_c);
                    s[ih * nh + ih] += sc;
                    ds[ih * nh + ih] += dsc;
                }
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
    pub pairs: Vec<DeaPair>,
    pub(in crate::dcb::cc) triples_basis: Arc<Vec<Triple>>,
    pub triples: Vec<DeaTriple>,
    pub diagonal: Vec<f64>,
    pair_channel: Option<(usize, Vec<(usize, usize)>)>,
    pair_block: Mat<f64>,
    /// Hole Fock `-F_oo(i, j)` in `cs.core_indices` order, grouped by `triple_idx`.
    hole_fock: Mat<f64>,
    triple_hole_groups: Vec<Vec<(usize, usize)>>,
    /// Optional per-`3p1h` hole-relaxation self-energy matrix entries `(idx_out, idx_in, val)`
    /// from the exact `1h -> 2h1p -> 1h` (`3p1h -> 4p2h -> 3p1h`) IP-EOM-CCSD resolvent.
    hole_self_energy: Vec<(usize, usize, f64)>,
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
        let hbar = RadialHBar::checked(cs, core)?;
        let triples_basis = Arc::new(triples(cs, &cs.virt_indices));
        Self::from_shared(hbar, triples_basis, j_tot, parity)
    }

    /// Build another `(j_tot, parity)` sector reusing both `RadialHBar` and the shared 3-particle
    /// parentage basis.
    pub fn with_symmetry(&self, j_tot: usize, parity: u8) -> Result<Self> {
        Self::from_shared(self.hbar.clone(), self.triples_basis.clone(), j_tot, parity)
    }

    pub(in crate::dcb::cc) fn from_shared(
        hbar: Arc<RadialHBar<'a>>,
        triples_basis: Arc<Vec<Triple>>,
        j_tot: usize,
        parity: u8,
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
        let mut pair_index: HashMap<(usize, usize), usize> = HashMap::new();
        for (ia, &a) in cs.virt_indices.iter().enumerate() {
            for &b in &cs.virt_indices[ia..] {
                let (oa, ob) = (&cs.orbs[a], &cs.orbs[b]);
                if (oa.l + ob.l) % 2 != par || !triangle(oa.j, ob.j, jf) {
                    continue;
                }
                if a == b && !j_tot.is_multiple_of(2) {
                    continue;
                }
                pair_index.insert((a, b), pairs.len());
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
        let (pair_channel, pair_block) = if pairs.is_empty() {
            (None, Mat::zeros(0, 0))
        } else {
            let (ch, _, rows) = hbar.ladders.particle_row(j_tot, pairs[0].a, pairs[0].b);
            let mut map = Vec::with_capacity(pairs.len());
            for (idx, p) in pairs.iter().enumerate() {
                let (c2, row, _) = hbar.ladders.particle_row(j_tot, p.a, p.b);
                debug_assert_eq!(c2, ch);
                map.push((idx, row));
            }
            let mut eye = Mat::zeros(rows, pairs.len());
            for &(idx, row) in &map {
                eye[(row, idx)] = 1.0;
            }
            let mut out = Mat::zeros(rows, pairs.len());
            hbar.ladders.particle_action(ch, &eye, &mut out, false);
            let block = Mat::from_fn(pairs.len(), pairs.len(), |r, c| out[(map[r].1, c)]);
            for i in 0..pairs.len() {
                diagonal[i] = block[(i, i)];
            }
            (Some((ch, map)), block)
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
            let ((ladders, (fock_sub, three_body)), (rings, coupling)) = rayon::join(
                || {
                    rayon::join(
                        || plan_ladders(&hbar, &triples_basis, &triples_vec),
                        || {
                            rayon::join(
                                || plan_fock_sub(&hbar, &triples_basis, &triples_vec),
                                || plan_three_body(&hbar, &triples_basis, &triples_vec, jf),
                            )
                        },
                    )
                },
                || {
                    rayon::join(
                        || plan_rings(&hbar, &triples_basis, &triples_vec, jf),
                        || {
                            plan_coupling_2p_3p1h(
                                &hbar,
                                &pairs,
                                &pair_index,
                                &triples_basis,
                                &triples_vec,
                                j_tot,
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
            plan_coupling_2p_3p1h(&hbar, &pairs, &pair_index, &triples_basis, &triples_vec, j_tot),
        );

        let mut ham = Self {
            hbar,
            j_tot,
            parity,
            pairs,
            triples_basis,
            triples: triples_vec,
            diagonal,
            pair_channel,
            pair_block,
            hole_fock,
            triple_hole_groups,
            hole_self_energy: Vec::new(),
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

    pub(super) fn hole_context(&self) -> Option<&DeaHoleContext> {
        self.hole_ctx.as_deref()
    }

    pub(in crate::dcb) fn hole_omega(&self) -> Option<f64> {
        self.hole_omega
    }

    /// Exact biorthogonal norm squared `1 + <L_Q | R_Q>` of the folded `(2p + 3p1h) + 4p2h`
    /// eigenstate (`1.0` when IP hole self-energy is disabled).
    pub(crate) fn folded_norm_sq(&self, root: &DeaRoot) -> Result<f64> {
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
        let l3 = &root.left[np..];
        let r3 = &root.state.right[np..];
        let cs = self.hbar.cs;
        let mut q_norm = 0.0_f64;
        let mut group_items: Vec<(i32, usize, usize)> = Vec::new();
        for group in &self.triple_hole_groups {
            if group.is_empty() {
                continue;
            }
            if group.iter().all(|&(idx, _)| l3[idx] == 0.0)
                || group.iter().all(|&(idx, _)| r3[idx] == 0.0)
            {
                continue;
            }
            let triple_id = self.triples[group[0].0].triple;
            let s = self.triples_basis[triple_id].shells;
            let e_3p = cs.orbs[s[0]].energy_au + cs.orbs[s[1]].energy_au + cs.orbs[s[2]].energy_au;
            let eps_t = omega - e_3p;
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
                // When `eps_t > tbl.eps_max`, `H_eff(omega)` clamps `Sigma` to the constant
                // `Sigma(tbl.eps_max)`, so `-d Sigma_eff / d omega == 0` identically.
                if eps_t > tbl.eps_max {
                    continue;
                }
                if list.iter().all(|&(_, idx, _)| l3[idx] == 0.0)
                    || list.iter().all(|&(_, idx, _)| r3[idx] == 0.0)
                {
                    continue;
                }
                match ctx.get_or_eval(cs, kap, eps_t)? {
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
                                    q_norm += la * w00 * r3[idx_b];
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
                                let Some(rb) = tbl.singles.iter().position(|&id| id == cb) else {
                                    continue;
                                };
                                q_norm += la * dsig[ra * nh + rb] * r3[idx_b];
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
        self.hole_ctx = Some(ctx);
        self.set_hole_energy(omega_ref)
    }

    /// Re-evaluate the folded `4p2h` hole self-energy block and `3p1h` diagonal at `omega_ref`
    /// without rebuilding `ladders`, `rings`, `three_body`, or `2p <-> 3p1h` contraction plans.
    pub(in crate::dcb) fn set_hole_energy(&mut self, omega_ref: f64) -> Result<()> {
        self.set_hole_energy_inner(omega_ref, true)
    }

    fn set_hole_energy_inner(&mut self, omega_ref: f64, cache_entries: bool) -> Result<()> {
        ensure!(omega_ref.is_finite(), "non-finite DEA(4p2h) evaluation energy {omega_ref}");
        let ctx = self
            .hole_ctx
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("set_hole_energy requires an attached DeaHoleContext"))?
            .clone();
        let cs = self.hbar.cs;
        let np = self.pairs.len();
        if !self.base_triple_diagonal.is_empty() {
            self.diagonal[np..].copy_from_slice(&self.base_triple_diagonal);
        }
        self.hole_self_energy.clear();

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
                match &local_by_kap[&kap][&bits] {
                    HoleSigmaPair::Scalar(val, _) => {
                        let val = *val;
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
                                let val = sig[ra * nh + cb_pos];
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
        self.hole_omega = Some(omega_ref);
        Ok(())
    }

    /// Release heavy contraction plans only needed by `apply` / `solve` while keeping `pairs`,
    /// `triples`, `triple_hole_groups`, and `hole_ctx` intact for `folded_norm_sq` and subsequent
    /// `DeaTransitionDensity` / `DressedDeaOperator` builds.
    pub(crate) fn release_action_plans(&mut self) {
        self.pair_block = Mat::zeros(0, 0);
        self.hole_fock = Mat::zeros(0, 0);
        self.hole_self_energy = Vec::new();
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

    /// Correlated `EA-EOM-CCSD` first ionization threshold (`min_kappa E_EA(X+; kappa)`, clamped
    /// at `<= 0.0`) evaluated on the exact same similarity-transformed `RadialHBar` and FNO basis.
    pub(crate) fn first_ionization_threshold(&self) -> Result<f64> {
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
    pub(crate) fn bare_2p_ci_eigenstates(&self) -> (Vec<f64>, Mat<f64>) {
        let racah = crate::dcb::ip_ccsd::Recoupling::new(self.hbar.cs);
        bare_2p_ci_eigenstates_with(self.hbar.cs, &racah, &self.pairs, self.j_tot)
    }

    pub fn apply(&self, x: &[f64]) -> Vec<f64> {
        self.action(x, false)
    }

    pub fn apply_transpose(&self, x: &[f64]) -> Vec<f64> {
        self.action(x, true)
    }

    fn action(&self, x: &[f64], transpose: bool) -> Vec<f64> {
        assert_eq!(x.len(), self.dimension());
        let np = self.pairs.len();
        let nt = self.triples.len();
        let (xp, xt) = x.split_at(np);
        let mut y = vec![0.0; np + nt];

        // 1. `2p -> 2p`
        if np > 0 {
            let x_col = MatRef::from_column_major_slice(xp, np, 1);
            let y_col = MatMut::from_column_major_slice_mut(&mut y[..np], np, 1);
            let block = self.pair_block.as_ref();
            gemm(
                y_col,
                Accum::Replace,
                if transpose { block.transpose() } else { block },
                x_col,
                1.0,
                Par::Seq,
            );
        }

        if nt == 0 {
            return y;
        }

        let (yp_slice, yt_slice) = y.split_at_mut(np);

        // 2. `2p <-> 3p1h` 1-body + 2-body + 3-body couplings
        let (to_3p, from_3p) = if transpose {
            (&self.coupling.dexc_cols, &self.coupling.exc_cols)
        } else {
            (&self.coupling.exc_cols, &self.coupling.dexc_cols)
        };
        for (p_idx, col) in to_3p.iter().enumerate() {
            let v = xp[p_idx];
            if v != 0.0 {
                for &(t_idx, w) in col {
                    yt_slice[t_idx] += w * v;
                }
            }
        }
        for (p_idx, col) in from_3p.iter().enumerate() {
            let mut acc = 0.0;
            for &(t_idx, w) in col {
                acc += w * xt[t_idx];
            }
            yp_slice[p_idx] += acc;
        }
        // 3-body `2p -> 3p1h` (or `3p1h -> 2p` under transpose)
        let n_mr = self.coupling.t_mr_cols.len();
        if n_mr > 0 && np > 0 {
            if !transpose {
                let mut x_mr = vec![0.0; n_mr];
                let x_col = MatRef::from_column_major_slice(xp, np, 1);
                let out_mr = MatMut::from_column_major_slice_mut(&mut x_mr, n_mr, 1);
                gemm(out_mr, Accum::Replace, self.coupling.g_mr_2p.as_ref(), x_col, 1.0, Par::Seq);
                for (mr, col) in self.coupling.t_mr_cols.iter().enumerate() {
                    let v = x_mr[mr];
                    if v != 0.0 {
                        for &(t_idx, w) in col {
                            yt_slice[t_idx] += w * v;
                        }
                    }
                }
            } else {
                let mut x_mr = vec![0.0; n_mr];
                for (mr, col) in self.coupling.t_mr_cols.iter().enumerate() {
                    let mut acc = 0.0;
                    for &(t_idx, w) in col {
                        acc += w * xt[t_idx];
                    }
                    x_mr[mr] = acc;
                }
                let x_mr_col = MatRef::from_column_major_slice(&x_mr, n_mr, 1);
                let y_2p_col = MatMut::from_column_major_slice_mut(yp_slice, np, 1);
                gemm(
                    y_2p_col,
                    Accum::Add,
                    self.coupling.g_mr_2p.as_ref().transpose(),
                    x_mr_col,
                    1.0,
                    Par::Seq,
                );
            }
        }

        // 3. `3p1h -> 3p1h` hole Fock `-F_oo` (plus optional `4p2h` hole self-energy `Sigma_IP`):
        //    non-transpose: `y[(T, h_out)] += (-F(h_in, h_out)) * x[(T, h_in)]`
        //    transpose:     `y[(T, h_in)]  += (-F(h_in, h_out)) * x[(T, h_out)]`
        for group in &self.triple_hole_groups {
            for &(idx_a, ha) in group {
                let mut acc = 0.0;
                for &(idx_b, hb) in group {
                    let f =
                        if transpose { self.hole_fock[(ha, hb)] } else { self.hole_fock[(hb, ha)] };
                    if f != 0.0 {
                        acc += f * xt[idx_b];
                    }
                }
                yt_slice[idx_a] += acc;
            }
        }
        if !self.hole_self_energy.is_empty() {
            if !transpose {
                for &(r, c, v) in &self.hole_self_energy {
                    yt_slice[r] += v * xt[c];
                }
            } else {
                for &(r, c, v) in &self.hole_self_energy {
                    yt_slice[c] += v * xt[r];
                }
            }
        }

        // 4. `3p1h -> 3p1h` particle-particle ladders + 2*F_vv (chunked L2-resident CSR panels,
        //    zero-allocation per-worker scratch buffers).
        let apply_ladder_chunk = |acc: &mut [f64],
                                  panel_buf: &mut Vec<f64>,
                                  out_buf: &mut Vec<f64>,
                                  tmp_buf: &mut Vec<f64>,
                                  g: &LadderChunk| {
            let rows = g.rows;
            let ncols = g.panel.ncols();
            let need = rows * ncols;
            if panel_buf.len() < need {
                panel_buf.resize(need, 0.0);
            }
            if out_buf.len() < need {
                out_buf.resize(need, 0.0);
            }
            panel_buf[..need].fill(0.0);
            for c in 0..ncols {
                let base = c * rows;
                for leg in g.panel.col(c) {
                    panel_buf[base + leg.row] += leg.weight * xt[leg.index];
                }
            }
            let x_view = MatRef::from_column_major_slice(&panel_buf[..need], rows, ncols);
            let y_view = MatMut::from_column_major_slice_mut(&mut out_buf[..need], rows, ncols);
            self.hbar
                .ladders
                .particle_action_replace(g.channel, x_view, y_view, tmp_buf, transpose);
            for c in 0..ncols {
                let base = c * rows;
                for leg in g.panel.col(c) {
                    acc[leg.index] += leg.weight * out_buf[base + leg.row];
                }
            }
        };
        #[cfg(not(target_arch = "wasm32"))]
        if !self.ladders.is_empty() {
            let stride = (self.ladders.len() / (2 * rayon::current_num_threads()).max(1)).max(1);
            let lad_sum: Vec<f64> = self
                .ladders
                .par_chunks(stride)
                .map(|batch| {
                    let mut acc = vec![0.0; nt];
                    let mut panel_buf = Vec::new();
                    let mut out_buf = Vec::new();
                    let mut tmp_buf = Vec::new();
                    for g in batch {
                        apply_ladder_chunk(&mut acc, &mut panel_buf, &mut out_buf, &mut tmp_buf, g);
                    }
                    acc
                })
                .reduce(
                    || vec![0.0; nt],
                    |mut a, b| {
                        for (dst, src) in a.iter_mut().zip(b) {
                            *dst += src;
                        }
                        a
                    },
                );
            for (dst, src) in yt_slice.iter_mut().zip(lad_sum) {
                *dst += src;
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            let mut panel_buf = Vec::new();
            let mut out_buf = Vec::new();
            let mut tmp_buf = Vec::new();
            for g in &self.ladders {
                apply_ladder_chunk(yt_slice, &mut panel_buf, &mut out_buf, &mut tmp_buf, g);
            }
        }

        // 5. `3p1h -> 3p1h` subtract 1*F_vv on spectator `r` (chunked 64-column panels, zero alloc).
        {
            let mut panel_buf = Vec::new();
            let mut out_buf = Vec::new();
            for g in &self.fock_sub {
                let nr = g.fvv.nrows();
                let total_cols = g.panel.ncols();
                let fvv = g.fvv.as_ref();
                let f_op = if transpose { fvv.transpose() } else { fvv };
                for start in (0..total_cols).step_by(64) {
                    let ncols = 64.min(total_cols - start);
                    let need = nr * ncols;
                    if panel_buf.len() < need {
                        panel_buf.resize(need, 0.0);
                    }
                    if out_buf.len() < need {
                        out_buf.resize(need, 0.0);
                    }
                    panel_buf[..need].fill(0.0);
                    for c in 0..ncols {
                        let base = c * nr;
                        for leg in g.panel.col(start + c) {
                            panel_buf[base + leg.row] += leg.weight * xt[leg.index];
                        }
                    }
                    let x_view = MatRef::from_column_major_slice(&panel_buf[..need], nr, ncols);
                    let y_view =
                        MatMut::from_column_major_slice_mut(&mut out_buf[..need], nr, ncols);
                    gemm(y_view, Accum::Replace, f_op, x_view, 1.0, Par::Seq);
                    for c in 0..ncols {
                        let base = c * nr;
                        for leg in g.panel.col(start + c) {
                            yt_slice[leg.index] -= leg.weight * out_buf[base + leg.row];
                        }
                    }
                }
            }
        }

        // 6. `3p1h -> 3p1h` particle-hole rings (chunked CSR panels, zero-allocation per-worker scratch).
        let apply_ring_chunk = |acc: &mut [f64],
                                panel_buf: &mut Vec<f64>,
                                out_buf: &mut Vec<f64>,
                                chunk: &RingChunk| {
            let ph = &self.hbar.core.hbar.w_ph_bar[chunk.rank][chunk.parity];
            let w = ph.mat().as_ref();
            let rows = ph.rows().len();
            let ncols = chunk.panel.ncols();
            let need = rows * ncols;
            if panel_buf.len() < need {
                panel_buf.resize(need, 0.0);
            }
            if out_buf.len() < need {
                out_buf.resize(need, 0.0);
            }
            panel_buf[..need].fill(0.0);
            for c in 0..ncols {
                let base = c * rows;
                for leg in chunk.panel.col(c) {
                    panel_buf[base + leg.row] += leg.weight * xt[leg.index];
                }
            }
            let x_view = MatRef::from_column_major_slice(&panel_buf[..need], rows, ncols);
            let y_view = MatMut::from_column_major_slice_mut(&mut out_buf[..need], rows, ncols);
            gemm(
                y_view,
                Accum::Replace,
                if transpose { w.transpose() } else { w },
                x_view,
                1.0,
                Par::Seq,
            );
            for c in 0..ncols {
                let base = c * rows;
                for leg in chunk.panel.col(c) {
                    acc[leg.index] += leg.weight * out_buf[base + leg.row];
                }
            }
        };
        #[cfg(not(target_arch = "wasm32"))]
        if !self.rings.is_empty() {
            let stride = (self.rings.len() / (2 * rayon::current_num_threads()).max(1)).max(1);
            let ring_sum: Vec<f64> = self
                .rings
                .par_chunks(stride)
                .map(|batch| {
                    let mut acc = vec![0.0; nt];
                    let mut panel_buf = Vec::new();
                    let mut out_buf = Vec::new();
                    for chunk in batch {
                        apply_ring_chunk(&mut acc, &mut panel_buf, &mut out_buf, chunk);
                    }
                    acc
                })
                .reduce(
                    || vec![0.0; nt],
                    |mut a, b| {
                        for (dst, src) in a.iter_mut().zip(b) {
                            *dst += src;
                        }
                        a
                    },
                );
            for (dst, src) in yt_slice.iter_mut().zip(ring_sum) {
                *dst += src;
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            let mut panel_buf = Vec::new();
            let mut out_buf = Vec::new();
            for chunk in &self.rings {
                apply_ring_chunk(yt_slice, &mut panel_buf, &mut out_buf, chunk);
            }
        }

        // 7. `3p1h -> 3p1h` 3-body spectator contraction `-T_2(pq, hi) g(hj, p'q')` (allocation-free).
        let mut mid = Vec::new();
        for g in &self.three_body {
            let (left, right) =
                if transpose { (&g.hole_g, &g.hole_t) } else { (&g.hole_t, &g.hole_g) };
            let nh = right.ncols();
            mid.clear();
            mid.resize(nh, 0.0);
            for (row, &idx) in g.entries.iter().enumerate() {
                let xv = xt[idx];
                if xv != 0.0 {
                    for (h, slot) in mid.iter_mut().enumerate() {
                        *slot += right[(row, h)] * xv;
                    }
                }
            }
            for (row, &idx) in g.entries.iter().enumerate() {
                let mut acc = 0.0;
                for (h, &mv) in mid.iter().enumerate() {
                    acc += left[(row, h)] * mv;
                }
                yt_slice[idx] -= acc;
            }
        }

        let _ = &self.pair_channel;
        y
    }

    /// Bare `2p`-block eigenvalues (`H_{2p,2p}` symmetrized) in ascending order (Ha).
    pub(in crate::dcb) fn pair_eigenvalues(&self) -> Vec<f64> {
        self.pair_eigen().0
    }

    fn pair_eigen(&self) -> (Vec<f64>, Mat<f64>) {
        if self.pairs.is_empty() {
            (Vec::new(), Mat::zeros(0, 0))
        } else {
            let sym = crate::linalg::symmetrize(&self.pair_block);
            crate::linalg::symmetric_eigen(&sym)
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
        let roots = solver::davidson_preconditioned_targeted(
            &self.diagonal,
            nroots,
            tol,
            horizon,
            root_tols,
            &seeds,
            extra_unit,
            |omega, r| self.precondition_block(evals_2p, evecs_2p, omega, r),
            |x| self.apply(x),
        )?;
        Ok(roots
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
        let left = solver::davidson_preconditioned(
            &self.diagonal,
            nroots,
            tol,
            &guesses,
            false,
            |omega, r| self.precondition_block(evals_2p, evecs_2p, omega, r),
            |x| self.apply_transpose(x),
        )?;
        for (r, l) in right.iter().zip(&left) {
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

    #[allow(clippy::too_many_arguments)]
    fn solve_left_targeted(
        &self,
        right: &[DeaRightRoot],
        m_lo: usize,
        m_hi: usize,
        warm_left: &[Vec<f64>],
        tol: f64,
        evals_2p: &[f64],
        evecs_2p: &Mat<f64>,
    ) -> Result<Vec<DeaRoot>> {
        let nroots = m_hi;
        ensure!(m_lo < m_hi && m_hi <= right.len(), "invalid DEA left multiplet range");
        self.validate_right_roots(&right[..nroots])?;
        ensure!(nroots <= self.dimension(), "invalid DEA root count");
        let guesses: Vec<&[f64]> = right[..nroots]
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
        let defl_tol = 1e-3_f64.max(tol);
        let root_tols: Vec<f64> =
            (0..nroots).map(|k| if k >= m_lo { tol } else { defl_tol }).collect();
        let left = solver::davidson_preconditioned_targeted(
            &self.diagonal,
            nroots,
            tol,
            None,
            Some(&root_tols),
            &guesses,
            false,
            |omega, r| self.precondition_block(evals_2p, evecs_2p, omega, r),
            |x| self.apply_transpose(x),
        )?;
        let m_len = m_hi - m_lo;
        for k in m_lo..m_hi {
            let (r, l) = (&right[k], &left[k]);
            ensure!(
                (r.energy - l.omega).abs() <= 20.0 * tol.max(1e-14) * (1.0 + r.energy.abs()),
                "unmatched left DEA root at {} Ha (left {} Ha)",
                r.energy,
                l.omega
            );
        }
        let overlap = Mat::from_fn(m_len, m_len, |i, j| {
            solver::dot(&left[m_lo + i].vector, &right[m_lo + j].right)
        });
        let inverse = crate::linalg::LuFactor::new(&overlap)
            .try_inverse()
            .ok_or_else(|| anyhow::anyhow!("defective DEA eigenspace"))?;
        let mut roots = Vec::with_capacity(m_len);
        for i in 0..m_len {
            let state = right[m_lo + i].clone();
            let mut vector = vec![0.0; self.dimension()];
            let mut residual = vec![0.0; self.dimension()];
            for j in 0..m_len {
                let l = &left[m_lo + j];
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
    pub(in crate::dcb) fn solve_roots_consistent(
        &mut self,
        target_indices: &[usize],
        initial_right: &[DeaRightRoot],
        tol: f64,
    ) -> Result<Vec<DeaRoot>> {
        ensure!(tol.is_finite() && tol > 0.0, "invalid DEA tolerance");
        self.validate_right_roots(initial_right)?;
        if target_indices.is_empty() {
            return Ok(Vec::new());
        }
        for &idx in target_indices {
            ensure!(idx < initial_right.len(), "DEA target root index {idx} out of range");
        }
        let (evals_2p, evecs_2p) = self.pair_eigen();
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
            let left = self.solve_left_with_pair_eigen(right, &[], tol, &evals_2p, &evecs_2p)?;
            return Ok(target_indices.iter().map(|&idx| left[idx].clone()).collect());
        }

        let np = self.pairs.len();
        let init_omega = self.hole_omega;
        let init_hole_se = self.hole_self_energy.clone();
        let hole_expect = |entries: &[(usize, usize, f64)], r3: &[f64]| -> f64 {
            entries.iter().map(|&(r, c, v)| r3[r] * v * r3[c]).sum()
        };
        let mut warm_left: Vec<Vec<f64>> = Vec::new();
        let mut out = Vec::with_capacity(target_indices.len());
        let defl_tol = 1e-3_f64.max(tol);
        for &idx in target_indices {
            let (m_lo, m_hi) = multiplet_range(initial_right, idx);
            let n_solve = m_hi;
            let mut work_right: Vec<DeaRightRoot> = initial_right[..n_solve].to_vec();

            // Zero-matvec first-order Rayleigh-Schrödinger + secant prediction of the
            // self-consistent root energy `E_idx` (`f(omega) = omega - E(omega) = 0`).
            let e0 = work_right[idx].energy;
            let s_init = hole_expect(&init_hole_se, &work_right[idx].right[np..]);
            self.set_hole_energy_inner(e0, false)?;
            let s_e0 = hole_expect(&self.hole_self_energy, &work_right[idx].right[np..]);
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
                work_right = self.solve_right_with_pair_eigen(
                    n_solve,
                    step_tol,
                    None,
                    Some(&root_tols),
                    &work_right,
                    false,
                    &evals_2p,
                    &evecs_2p,
                )?;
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
            let left_block = self.solve_left_targeted(
                &work_right,
                m_lo,
                m_hi,
                &warm_left,
                tol,
                &evals_2p,
                &evecs_2p,
            )?;
            if warm_left.len() < m_hi {
                warm_left.resize_with(m_hi, Vec::new);
            }
            for (k, r) in left_block.iter().enumerate() {
                warm_left[m_lo + k] = r.left.clone();
            }
            out.push(left_block[idx - m_lo].clone());
        }
        Ok(out)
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

fn push_csr_chunks<K1: Copy + Ord, K2: Copy + Ord, Out>(
    mut flat: Vec<(K1, K2, PanelLeg)>,
    max_cols: usize,
    mut emit: impl FnMut(K1, CsrPanel) -> Out,
) -> Vec<Out> {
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

/// Exact recoupling `[(j_pq, j_r)_{J_p}, j_i]_J -> [j_r, (j_pq, j_i)_{j_x}]_J`:
/// first swap `(j_pq, j_r) -> (j_r, j_pq)` (bosonic pair `(p,q)` + fermion `r`, sign `(-1)^{j_pq+j_r-Jp}`),
/// then apply Edmonds Eq. (6.1.5): `(-1)^{j_r + j_pq + j_i + J} hat(Jp) hat(jx) {j_r j_pq Jp; j_i J jx}`.
/// Net phase: `(-1)^{2 j_r + 2 j_pq + j_i + J - J_p} = (-1)^{1 + j_i + J - J_p}`.
fn recouple_pair_hole(j_pq: f64, jr: f64, jp: f64, ji: f64, jf: f64, jx: f64) -> f64 {
    phase(1.0 + ji + jf - jp) * hat(jp) * hat(jx) * wigner6j(jr, j_pq, jp, ji, jf, jx)
}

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
    pair_index: &HashMap<(usize, usize), usize>,
    triples_basis: &[Triple],
    triples_vec: &[DeaTriple],
    j_tot: usize,
) -> Coupling2p3p1h {
    let cs = h.cs;
    let jf = j_tot as f64;
    let np = pairs.len();
    let mut exc_cols: Vec<Vec<(usize, f64)>> = vec![Vec::new(); np];
    let mut dexc_cols: Vec<Vec<(usize, f64)>> = vec![Vec::new(); np];

    // 1. 1-body `F_ov` (`3p1h -> 2p`) and 2-body `vv_ov` / `g_ov_vv` (`2p <-> 3p1h`)
    for (t_idx, dt) in triples_vec.iter().enumerate() {
        let t = &triples_basis[dt.triple];
        let jp = 0.5 * f64::from(t.j2);
        let oi = &cs.orbs[dt.i];
        let ji = oi.j;
        for peel in &t.peel {
            let r = peel.spectator;
            let or = &cs.orbs[r];
            let jr = or.j;
            let j_pq = peel.j as f64;

            // (a) 1-body `F(i, r)` (`3p1h -> 2p`): requires `kappa_r == kappa_i` and `j_pq == J`.
            if peel.j == j_tot && or.kappa == oi.kappa {
                let f_ir = h.f(dt.i, r);
                if f_ir != 0.0 {
                    if let Some(&p_idx) = pair_index.get(&(peel.p, peel.q)) {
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
                if !triangle(j_pq, ji, jx) || !triangle(jr, jx, jf) {
                    continue;
                }
                let rec = recouple_pair_hole(j_pq, jr, jp, ji, jf, jx);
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
                    let Some(&p_idx) = pair_index.get(&(a, b)) else {
                        continue;
                    };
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
    let mut mr_index: HashMap<(usize, usize), usize> = HashMap::new();
    let par_j = pairs.first().map_or(0, |p| (cs.orbs[p.a].l + cs.orbs[p.b].l) % 2);
    for &m in &cs.core_indices {
        for &r in &cs.virt_indices {
            let (om, or) = (&cs.orbs[m], &cs.orbs[r]);
            if (om.l + or.l) % 2 == par_j && triangle(om.j, or.j, jf) {
                mr_index.insert((m, r), mr_list.len());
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
        for peel in &t.peel {
            let r = peel.spectator;
            let jr = cs.orbs[r].j;
            let j_pq = peel.j as f64;
            for &m in &cs.core_indices {
                let Some(&mr) = mr_index.get(&(m, r)) else {
                    continue;
                };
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
                let rec = recouple_pair_hole(j_pq, jr, jp, ji, jf, jm);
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
