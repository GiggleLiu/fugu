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
use crate::linalg::{matmul, matmul_tr_a};
use anyhow::{ensure, Context, Result};
use colmat::Mat;
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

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

/// Chunked `(pair_row, spectator_col, weight)` work item (at most 64 spectator columns) for one
/// `hbar.ladders` channel acting on `3p1h` pairs `(p, q)_{j_pq}` with spectator `(r, i, J_p)`.
struct LadderChunk {
    channel: usize,
    rows: usize,
    columns: Vec<Vec<PanelLeg>>,
}

/// Precomputed spectator-particle virtual Fock subtraction (`-F_vv` on `r`, compensating the factor
/// of 2 from summing `F(1) + F(2)` over all 3 particle pairs in `LadderChunk`).
struct FockSubGroup {
    fvv: Mat<f64>,
    columns: Vec<Vec<PanelLeg>>,
}

/// Chunked particle-hole ring contraction (at most 64 spectator columns) on `(r, \tilde{i})_k`
/// with spectator `(p, q)_{j_pq}`.
struct RingChunk {
    rank: usize,
    parity: usize,
    columns: Vec<Vec<PanelLeg>>,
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
    ladders: Vec<LadderChunk>,
    fock_sub: Vec<FockSubGroup>,
    rings: Vec<RingChunk>,
    three_body: Vec<ThreeBodySpectator>,
    coupling: Coupling2p3p1h,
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

        // 6. `3p1h -> 3p1h` particle-particle ladders via `T.peel` + `hbar.ladders`.
        let ladders = plan_ladders(&hbar, &triples_basis, &triples_vec);

        // 7. `3p1h -> 3p1h` virtual Fock subtraction (`-F_vv` on spectator `r`).
        let fock_sub = plan_fock_sub(&hbar, &triples_basis, &triples_vec);

        // 8. `3p1h -> 3p1h` particle-hole rings via `T.peel` + `w_ph_bar`.
        let rings = plan_rings(&hbar, &triples_basis, &triples_vec, jf);

        // 9. `3p1h -> 3p1h` induced 3-body term `-T_2(pq, hi) g(hj, p'q')` (spectator `r`).
        let three_body = plan_three_body(&hbar, &triples_basis, &triples_vec, jf);

        // 10. `2p <-> 3p1h` 1-body, 2-body, and 3-body couplings.
        let coupling =
            plan_coupling_2p_3p1h(&hbar, &pairs, &pair_index, &triples_basis, &triples_vec, j_tot);

        Ok(Self {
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
            ladders,
            fock_sub,
            rings,
            three_body,
            coupling,
        })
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

    /// Release contraction plans only needed by `apply` / `solve` while keeping the `2p`/`3p1h`
    /// basis metadata and `RadialHBar` intact for subsequent `DeaTensor` transition builds.
    pub(crate) fn release_action_plans(&mut self) {
        self.pair_block = Mat::zeros(0, 0);
        self.hole_fock = Mat::zeros(0, 0);
        self.triple_hole_groups = Vec::new();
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
            let x_col = Mat::from_fn(np, 1, |i, _| xp[i]);
            let yp = if transpose {
                matmul_tr_a(&self.pair_block, &x_col)
            } else {
                matmul(&self.pair_block, &x_col)
            };
            for i in 0..np {
                y[i] += yp[(i, 0)];
            }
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
                let x_col = Mat::from_fn(np, 1, |i, _| xp[i]);
                let x_mr = matmul(&self.coupling.g_mr_2p, &x_col);
                for (mr, col) in self.coupling.t_mr_cols.iter().enumerate() {
                    let v = x_mr[(mr, 0)];
                    if v != 0.0 {
                        for &(t_idx, w) in col {
                            yt_slice[t_idx] += w * v;
                        }
                    }
                }
            } else {
                let mut x_mr = Mat::zeros(n_mr, 1);
                for (mr, col) in self.coupling.t_mr_cols.iter().enumerate() {
                    let mut acc = 0.0;
                    for &(t_idx, w) in col {
                        acc += w * xt[t_idx];
                    }
                    x_mr[(mr, 0)] = acc;
                }
                let y_2p = matmul_tr_a(&self.coupling.g_mr_2p, &x_mr);
                for p_idx in 0..np {
                    yp_slice[p_idx] += y_2p[(p_idx, 0)];
                }
            }
        }

        // 3. `3p1h -> 3p1h` hole Fock `-F_oo`:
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

        // 4. `3p1h -> 3p1h` particle-particle ladders + 2*F_vv (chunked L2-resident panels,
        //    parallel across chunks with thread-local accumulation).
        #[cfg(not(target_arch = "wasm32"))]
        let lad_sum: Vec<f64> = self
            .ladders
            .par_iter()
            .fold(
                || vec![0.0; nt],
                |mut acc, g| {
                    let mut panel = Mat::zeros(g.rows, g.columns.len());
                    for (c, col) in g.columns.iter().enumerate() {
                        for leg in col {
                            panel[(leg.row, c)] += leg.weight * xt[leg.index];
                        }
                    }
                    let mut out = Mat::zeros(g.rows, g.columns.len());
                    self.hbar.ladders.particle_action(g.channel, &panel, &mut out, transpose);
                    for (c, col) in g.columns.iter().enumerate() {
                        for leg in col {
                            acc[leg.index] += leg.weight * out[(leg.row, c)];
                        }
                    }
                    acc
                },
            )
            .reduce(
                || vec![0.0; nt],
                |mut a, b| {
                    for (dst, src) in a.iter_mut().zip(b) {
                        *dst += src;
                    }
                    a
                },
            );
        #[cfg(target_arch = "wasm32")]
        let lad_sum: Vec<f64> = {
            let mut acc = vec![0.0; nt];
            for g in &self.ladders {
                let mut panel = Mat::zeros(g.rows, g.columns.len());
                for (c, col) in g.columns.iter().enumerate() {
                    for leg in col {
                        panel[(leg.row, c)] += leg.weight * xt[leg.index];
                    }
                }
                let mut out = Mat::zeros(g.rows, g.columns.len());
                self.hbar.ladders.particle_action(g.channel, &panel, &mut out, transpose);
                for (c, col) in g.columns.iter().enumerate() {
                    for leg in col {
                        acc[leg.index] += leg.weight * out[(leg.row, c)];
                    }
                }
            }
            acc
        };
        for (dst, src) in yt_slice.iter_mut().zip(lad_sum) {
            *dst += src;
        }

        // 5. `3p1h -> 3p1h` subtract 1*F_vv on spectator `r` (chunked 64-column panels).
        for g in &self.fock_sub {
            let nr = g.fvv.nrows();
            for chunk in g.columns.chunks(64) {
                let mut panel = Mat::zeros(nr, chunk.len());
                for (c, col) in chunk.iter().enumerate() {
                    for leg in col {
                        panel[(leg.row, c)] += leg.weight * xt[leg.index];
                    }
                }
                let out =
                    if transpose { matmul_tr_a(&g.fvv, &panel) } else { matmul(&g.fvv, &panel) };
                for (c, col) in chunk.iter().enumerate() {
                    for leg in col {
                        yt_slice[leg.index] -= leg.weight * out[(leg.row, c)];
                    }
                }
            }
        }

        // 6. `3p1h -> 3p1h` particle-hole rings (chunked & parallel with thread-local accumulation).
        #[cfg(not(target_arch = "wasm32"))]
        let ring_sum: Vec<f64> = self
            .rings
            .par_iter()
            .fold(
                || vec![0.0; nt],
                |mut acc, chunk| {
                    let ph = &self.hbar.core.hbar.w_ph_bar[chunk.rank][chunk.parity];
                    let w = ph.mat();
                    let mut panel = Mat::zeros(ph.rows().len(), chunk.columns.len());
                    for (c, col) in chunk.columns.iter().enumerate() {
                        for leg in col {
                            panel[(leg.row, c)] += leg.weight * xt[leg.index];
                        }
                    }
                    let panel = if transpose { matmul_tr_a(w, &panel) } else { matmul(w, &panel) };
                    for (c, col) in chunk.columns.iter().enumerate() {
                        for leg in col {
                            acc[leg.index] += leg.weight * panel[(leg.row, c)];
                        }
                    }
                    acc
                },
            )
            .reduce(
                || vec![0.0; nt],
                |mut a, b| {
                    for (dst, src) in a.iter_mut().zip(b) {
                        *dst += src;
                    }
                    a
                },
            );
        #[cfg(target_arch = "wasm32")]
        let ring_sum: Vec<f64> = {
            let mut acc = vec![0.0; nt];
            for chunk in &self.rings {
                let ph = &self.hbar.core.hbar.w_ph_bar[chunk.rank][chunk.parity];
                let w = ph.mat();
                let mut panel = Mat::zeros(ph.rows().len(), chunk.columns.len());
                for (c, col) in chunk.columns.iter().enumerate() {
                    for leg in col {
                        panel[(leg.row, c)] += leg.weight * xt[leg.index];
                    }
                }
                let panel = if transpose { matmul_tr_a(w, &panel) } else { matmul(w, &panel) };
                for (c, col) in chunk.columns.iter().enumerate() {
                    for leg in col {
                        acc[leg.index] += leg.weight * panel[(leg.row, c)];
                    }
                }
            }
            acc
        };
        for (dst, src) in yt_slice.iter_mut().zip(ring_sum) {
            *dst += src;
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
        self.solve_right_with_pair_eigen(nroots, tol, &evals_2p, &evecs_2p)
    }

    fn solve_right_with_pair_eigen(
        &self,
        nroots: usize,
        tol: f64,
        evals_2p: &[f64],
        evecs_2p: &Mat<f64>,
    ) -> Result<Vec<DeaRightRoot>> {
        ensure!(nroots > 0 && nroots <= self.dimension(), "invalid DEA root count");
        let np = self.pairs.len();
        let nt = self.triples.len();
        let mut guesses = Vec::new();
        if nroots < self.dimension() && np > 0 {
            let n_seed_2p = (nroots + 1).min(np);
            let n_mr = self.coupling.t_mr_cols.len();
            for root in 0..n_seed_2p {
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
            if nt > 0 {
                let cutoff = evals_2p[n_seed_2p - 1] + 0.05;
                let mut low_3p: Vec<(usize, f64)> = self.diagonal[np..]
                    .iter()
                    .enumerate()
                    .filter(|&(_, &d)| d < cutoff)
                    .map(|(i, &d)| (i, d))
                    .collect();
                low_3p.sort_by(|a, b| a.1.total_cmp(&b.1));
                for (t_idx, _) in low_3p.into_iter().take(nroots) {
                    let mut v = vec![0.0; self.dimension()];
                    v[np + t_idx] = 1.0;
                    guesses.push(v);
                }
            }
        }
        let seeds: Vec<_> = guesses.iter().map(Vec::as_slice).collect();
        let extra_unit = seeds.len() < nroots;
        let roots = solver::davidson_preconditioned(
            &self.diagonal,
            nroots,
            tol,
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

    /// Solve the lowest `nroots` biorthogonal `(L_k, R_k)` eigenstates (`L^T R = I`).
    pub fn solve(&self, nroots: usize, tol: f64) -> Result<Vec<DeaRoot>> {
        let (evals_2p, evecs_2p) = self.pair_eigen();
        let right = self.solve_right_with_pair_eigen(nroots, tol, &evals_2p, &evecs_2p)?;
        let guesses: Vec<_> = right.iter().map(|r| r.right.as_slice()).collect();
        let left = solver::davidson_preconditioned(
            &self.diagonal,
            nroots,
            tol,
            &guesses,
            false,
            |omega, r| self.precondition_block(&evals_2p, &evecs_2p, omega, r),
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
            roots.push(DeaRoot { state, left: vector });
        }
        Ok(roots)
    }
}

fn plan_ladders(
    h: &RadialHBar<'_>,
    triples_basis: &[Triple],
    triples_vec: &[DeaTriple],
) -> Vec<LadderChunk> {
    // Group by `(channel, rows)` -> spectator `(r, i, j2_p)` -> `Vec<PanelLeg>`.
    #[allow(clippy::type_complexity)]
    let mut by_ch: BTreeMap<(usize, usize), BTreeMap<(usize, usize, i32), Vec<PanelLeg>>> =
        BTreeMap::new();
    for (index, dt) in triples_vec.iter().enumerate() {
        let t = &triples_basis[dt.triple];
        for peel in &t.peel {
            let (ch, row, rows) = h.ladders.particle_row(peel.j, peel.p, peel.q);
            by_ch
                .entry((ch, rows))
                .or_default()
                .entry((peel.spectator, dt.i, t.j2))
                .or_default()
                .push(PanelLeg { index, row, weight: peel.weight });
        }
    }
    let mut chunks = Vec::new();
    for ((channel, rows), specs) in by_ch {
        let mut cols: Vec<Vec<PanelLeg>> = specs.into_values().collect();
        while !cols.is_empty() {
            let take = cols.len().min(64);
            let rest = cols.split_off(take);
            chunks.push(LadderChunk { channel, rows, columns: cols });
            cols = rest;
        }
    }
    chunks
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
    // Group by `kap_r` -> spectator `(p, q, j_pq, i, j2_p)` -> `Vec<PanelLeg>`.
    #[allow(clippy::type_complexity)]
    let mut by_kap: BTreeMap<i32, BTreeMap<(usize, usize, usize, usize, i32), Vec<PanelLeg>>> =
        BTreeMap::new();
    for (index, dt) in triples_vec.iter().enumerate() {
        let t = &triples_basis[dt.triple];
        for peel in &t.peel {
            let kap = cs.orbs[peel.spectator].kappa;
            by_kap
                .entry(kap)
                .or_default()
                .entry((peel.p, peel.q, peel.j, dt.i, t.j2))
                .or_default()
                .push(PanelLeg { index, row: kap_pos[peel.spectator], weight: peel.weight });
        }
    }
    by_kap
        .into_iter()
        .map(|(kap, specs)| {
            let ids = &cs.virt_by_kap[&kap];
            let fvv = Mat::from_fn(ids.len(), ids.len(), |r, c| h.f(ids[r], ids[c]));
            let columns: Vec<Vec<PanelLeg>> = specs.into_values().collect();
            FockSubGroup { fvv, columns }
        })
        .collect()
}

fn plan_rings(
    h: &RadialHBar<'_>,
    triples_basis: &[Triple],
    triples_vec: &[DeaTriple],
    jf: f64,
) -> Vec<RingChunk> {
    let cs = h.cs;
    let nv = cs.virt_indices.len();
    // Group by `(k, par_ri)` -> spectator `(p, q, j_pq)` -> `Vec<PanelLeg>`.
    #[allow(clippy::type_complexity)]
    let mut blocks: BTreeMap<(usize, usize), BTreeMap<(usize, usize, usize), Vec<PanelLeg>>> =
        BTreeMap::new();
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
                    blocks
                        .entry((k, par))
                        .or_default()
                        .entry((peel.p, peel.q, peel.j))
                        .or_default()
                        .push(PanelLeg { index, row, weight: peel.weight * rec });
                }
            }
        }
    }

    let mut chunks = Vec::new();
    for ((rank, parity), cols) in blocks {
        let mut list: Vec<Vec<PanelLeg>> = cols.into_values().collect();
        while !list.is_empty() {
            let take = list.len().min(64);
            let rest = list.split_off(take);
            chunks.push(RingChunk { rank, parity, columns: list });
            list = rest;
        }
    }
    chunks
}

/// Exact recoupling `[(j_pq, j_r)_{J_p}, j_i]_J -> [j_r, (j_pq, j_i)_{j_x}]_J`:
/// first swap `(j_pq, j_r) -> (j_r, j_pq)` (bosonic pair `(p,q)` + fermion `r`, sign `(-1)^{j_pq+j_r-Jp}`),
/// then apply Edmonds Eq. (6.1.5): `(-1)^{j_r + j_pq + j_i + J} hat(Jp) hat(jx) {j_r j_pq Jp; j_i J jx}`.
/// Net phase: `(-1)^{2 j_r + 2 j_pq + j_i + J - J_p} = (-1)^{1 + j_i + J - J_p}`.
fn recouple_pair_hole(j_pq: f64, jr: f64, jp: f64, ji: f64, jf: f64, jx: f64) -> f64 {
    phase(1.0 + ji + jf - jp) * hat(jp) * hat(jx) * wigner6j(jr, j_pq, jp, ji, jf, jx)
}

fn plan_three_body(
    h: &RadialHBar<'_>,
    triples_basis: &[Triple],
    triples_vec: &[DeaTriple],
    jf: f64,
) -> Vec<ThreeBodySpectator> {
    let cs = h.cs;
    // Group by `(spectator r, kappa_h)` -> `Map<triple_state_idx, Vec<(hole_col, t_val, g_val)>>`.
    #[allow(clippy::type_complexity)]
    let mut by_spec: BTreeMap<(usize, i32), BTreeMap<usize, Vec<(usize, f64, f64)>>> =
        BTreeMap::new();
    let mut holes_by_kap: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
    for &hc in &cs.core_indices {
        holes_by_kap.entry(cs.orbs[hc].kappa).or_default().push(hc);
    }

    for (idx, dt) in triples_vec.iter().enumerate() {
        let t = &triples_basis[dt.triple];
        let jp = 0.5 * f64::from(t.j2);
        let ji = cs.orbs[dt.i].j;
        let li = cs.orbs[dt.i].l;
        for peel in &t.peel {
            let r = peel.spectator;
            let jr = cs.orbs[r].j;
            let j_pq = peel.j as f64;
            let par_2p1h = (cs.orbs[peel.p].l + cs.orbs[peel.q].l + li) % 2;
            for (&kap_h, h_list) in &holes_by_kap {
                let oh0 = &cs.orbs[h_list[0]];
                if oh0.l % 2 != par_2p1h {
                    continue;
                }
                let jh = oh0.j;
                if !triangle(j_pq, ji, jh) || !triangle(jr, jh, jf) {
                    continue;
                }
                let rec = recouple_pair_hole(j_pq, jr, jp, ji, jf, jh);
                if rec.abs() < 1e-16 {
                    continue;
                }
                // Identical to `EaPair::pair_factor` (`ea/hamiltonian.rs:34,174`).
                let ea_fac = phase(j_pq + ji - jh + 1.0) * hat(j_pq) / hat(jh);
                let base_w = peel.weight * rec * ea_fac;
                let entry = by_spec.entry((r, kap_h)).or_default().entry(idx).or_default();
                for (col, &hc) in h_list.iter().enumerate() {
                    let w = base_w / pair_norm(hc, dt.i);
                    let tv = w * h.ladders.t2(peel.j, peel.p, peel.q, hc, dt.i);
                    let gv = w * h.ladders.oovv(peel.j, hc, dt.i, peel.p, peel.q);
                    if tv != 0.0 || gv != 0.0 {
                        entry.push((col, tv, gv));
                    }
                }
            }
        }
    }

    by_spec
        .into_iter()
        .filter_map(|((_, kap_h), map)| {
            let nh = holes_by_kap[&kap_h].len();
            let entries: Vec<usize> = map.keys().copied().collect();
            if entries.is_empty() {
                return None;
            }
            let mut hole_t = Mat::zeros(entries.len(), nh);
            let mut hole_g = Mat::zeros(entries.len(), nh);
            for (row, &idx) in entries.iter().enumerate() {
                for &(col, tv, gv) in &map[&idx] {
                    hole_t[(row, col)] += tv;
                    hole_g[(row, col)] += gv;
                }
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
    let mut exc_map: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); np];
    let mut dexc_map: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); np];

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
                        // Exact scalar contraction of `r` with `\tilde{i}`:
                        // `<(pq)_J | a_i^dag a_r | ((pq)_J, r)_Jp \tilde{i}; J>`
                        // Note `a_i^dag a_r (a_p^dag a_q^dag a_r^dag a_i |0>) = + a_p^dag a_q^dag |0>`.
                        let c1 = phase(jf + jr - jp) * hat(jp) / hat(jf);
                        *dexc_map[p_idx].entry(t_idx).or_insert(0.0) += peel.weight * c1 * f_ir;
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
                // `EaHamiltonian` uses `-hat(j_pq) / hat(j_x)` for `(pq, i) <-> x` in `a_p^dag a_q^dag a_i |0>` order.
                // Here `a_r^dag` sits to the right of `a_p^dag a_q^dag` (or left of `a_i`), giving an extra
                // fermionic sign `-1` from moving `a_i` past `a_r^dag` -> net `+hat(j_pq) / hat(j_x)`?
                // Let's track the exact fermionic operator order:
                //   In `|r, (pq, i)_jx; J>` = `a_r^dag a_p^dag a_q^dag a_i |0>` (since `a_p^dag a_q^dag a_r^dag = +a_r^dag a_p^dag a_q^dag`).
                //   In `|(r, x)_J>` = `eta_{rx} a_r^dag a_x^dag |0>`.
                //   So `a_r^dag` is on the LEFT in BOTH states -> ZERO extra fermionic sign relative to EA!
                //   Thus the EA factor `-hat(j_pq) / hat(j_x)` applies DIRECTLY!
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
                        *exc_map[p_idx].entry(t_idx).or_insert(0.0) += w * exc_v;
                    }
                    if dexc_v != 0.0 {
                        *dexc_map[p_idx].entry(t_idx).or_insert(0.0) += w * dexc_v;
                    }
                }
            }
        }
    }

    let exc_cols: Vec<Vec<(usize, f64)>> = exc_map
        .into_iter()
        .map(|m| m.into_iter().filter(|&(_, v)| v.abs() > 1e-16).collect())
        .collect();
    let dexc_cols: Vec<Vec<(usize, f64)>> = dexc_map
        .into_iter()
        .map(|m| m.into_iter().filter(|&(_, v)| v.abs() > 1e-16).collect())
        .collect();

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
    let mut t_mr_map: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); mr_list.len()];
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
                // Recouple `[((p q)_{j_pq}, \tilde{(i m)}_{j_pq})_0, (m, r)_J]_J` after contracting `a_m`
                // with `a_m^dag` into `[((p q)_{j_pq}, r)_{J_p}, \tilde{i}]_J`.
                // Note: `T_2` normalized pair `(i, m)` has `pair_norm(i, m)` -> divide by `pair_norm(i, m)`.
                let rec = recouple_pair_hole(j_pq, jr, jp, ji, jf, jm);
                let ea_fac = phase(j_pq + ji - jm + 1.0) * hat(j_pq) / hat(jm);
                // Contracting `a_m` (second hole of `(i, m)` in `T_2`) with `a_m^dag` in `(m, r)_J`:
                // swap `(m, r) -> (r, m)` gives `-phase(jm + jr - jf)`; plus `t2(pq, i, m) = -phase(ji+jm-j_pq) t2(pq, m, i)`.
                // Combined factor (verified against exact bitmask `slater_oracle`):
                let swap_rm = -phase(jm + jr - jf);
                let swap_mi = -phase(ji + jm - j_pq);
                let w = -peel.weight * rec * ea_fac * swap_rm * swap_mi * t2 / pair_norm(dt.i, m);
                if w != 0.0 {
                    *t_mr_map[mr].entry(t_idx).or_insert(0.0) += w;
                }
            }
        }
    }
    let t_mr_cols: Vec<Vec<(usize, f64)>> = t_mr_map
        .into_iter()
        .map(|m| m.into_iter().filter(|&(_, v)| v.abs() > 1e-16).collect())
        .collect();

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
