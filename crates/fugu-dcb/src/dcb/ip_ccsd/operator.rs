//! Reduced fixed-amplitude one-body tensor operators `P_IP exp(-T) O^(K) exp(T) P_IP`
//! between spherical `IP-EOM-CCSD` (`1h + 2h1p`) channels, plus their spectral/Arnoldi projection
//! onto `IpHoleSelfEnergy` for folded `DEA-EOM-CCSD(4p2h)` observables.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use colmat::{c64, Mat};

use super::{
    direct_ip_resolvent_left, direct_ip_resolvent_right, phase, BareMp2IpSpace, IpHoleKernel,
    IpHoleSelfEnergy, PairState, Recoupling, Vertices,
};
use crate::angular::wigner6j;
use crate::dcb::all_order::{ActiveOrb, CcsdCore, CoulombSpace};
use crate::dcb::bspline::{j_from_kappa, l_from_kappa};
use crate::dcb::cc::tensor::{hat, lift, pair_norm, triangle};
use crate::dcb::fno::CoreHoleMp2CbsRemainder;
use crate::linalg::{matmul, matmul_c64, matmul_tr_a};

/// The two ordered hole legs of an antisymmetric two-hole pair `(i <= j)_K`.
/// The first orbital is active; for equal holes both contributions coincide.
fn hole_legs(orbs: &[ActiveOrb], s: PairState) -> impl Iterator<Item = (usize, usize, f64)> {
    let norm = 1.0 / pair_norm(s.i, s.j);
    let swap = -phase(orbs[s.i].j + orbs[s.j].j - s.pair as f64);
    [(s.i, s.j, norm), (s.j, s.i, swap)].into_iter().take(if s.i == s.j { 1 } else { 2 })
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum IpSpectators {
    Hole { other: usize, particle: usize },
    Particle { i: usize, j: usize, pair: usize },
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum IpGeometry {
    Hole { other_kap: i32, particle_kap: i32 },
    Particle { pair: usize },
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct IpAxis {
    kappa: i32,
    pair: usize,
}

#[derive(Clone, Copy)]
struct IpLeg {
    index: usize,
    radial: usize,
    weight: f64,
}

type IpColumn = Arc<[IpLeg]>;
type IpGroups = BTreeMap<IpSpectators, BTreeMap<IpAxis, IpColumn>>;

fn ip_groups(orbs: &[ActiveOrb], pairs: &[PairState], local: &[usize]) -> IpGroups {
    let mut groups = BTreeMap::<_, BTreeMap<_, Vec<IpLeg>>>::new();
    for (index, &s) in pairs.iter().enumerate() {
        let mut add = |spec, orb: usize, weight| {
            let axis = IpAxis { kappa: orbs[orb].kappa, pair: s.pair };
            groups.entry(spec).or_default().entry(axis).or_default().push(IpLeg {
                index,
                radial: local[orb],
                weight,
            });
        };
        add(IpSpectators::Particle { i: s.i, j: s.j, pair: s.pair }, s.p, 1.0);
        for (active, other, w) in hole_legs(orbs, s) {
            add(IpSpectators::Hole { other, particle: s.p }, active, w);
        }
    }
    groups
        .into_iter()
        .map(|(s, axes)| (s, axes.into_iter().map(|(k, v)| (k, v.into())).collect()))
        .collect()
}

struct IpPairBlock {
    matrix: Mat<f64>,
    columns: Vec<(IpColumn, IpColumn)>,
}

impl IpPairBlock {
    #[allow(clippy::too_many_arguments)]
    fn new(
        core_by_kap: &BTreeMap<i32, Vec<usize>>,
        virt_by_kap: &BTreeMap<i32, Vec<usize>>,
        z: &Mat<f64>,
        total: (f64, f64),
        shape: IpGeometry,
        rank: f64,
        bra: IpAxis,
        ket: IpAxis,
    ) -> Option<Self> {
        let (jo, ji) = (j_from_kappa(bra.kappa), j_from_kappa(ket.kappa));
        if !triangle(jo, ji, rank) {
            return None;
        }
        let (bo, ki) = total;
        let (po, pi) = (bra.pair as f64, ket.pair as f64);
        let (factor, channels) = match shape {
            IpGeometry::Hole { other_kap, particle_kap } => {
                // Active hole is first in `(h, h_s)_P`, and hole pair `P` is first in `(P, p)_J`.
                let f = lift(jo, ji, j_from_kappa(other_kap), po, pi, rank)
                    * lift(po, pi, j_from_kappa(particle_kap), bo, ki, rank);
                (-phase(jo - ji + rank) * f, core_by_kap)
            }
            IpGeometry::Particle { pair } => {
                let p = pair as f64;
                // Active particle is SECOND in `(P, p)_J`; swap on both sides before active-first lift.
                let swaps = phase(p + jo - bo + p + ji - ki);
                (swaps * lift(jo, ji, p, bo, ki, rank), virt_by_kap)
            }
        };
        if factor == 0.0 {
            return None;
        }
        let (rows, cols) = (&channels[&bra.kappa], &channels[&ket.kappa]);
        let matrix = Mat::from_fn(rows.len(), cols.len(), |r, c| {
            let v = match shape {
                IpGeometry::Particle { .. } => z[(rows[r], cols[c])],
                IpGeometry::Hole { .. } => z[(cols[c], rows[r])],
            };
            factor * v
        });
        if matrix.norm_max() == 0.0 {
            return None;
        }
        Some(Self { matrix, columns: Vec::new() })
    }

    fn apply_mat(&self, x: &Mat<f64>, y: &mut Mat<f64>) {
        let nvec = x.ncols();
        if nvec == 0 {
            return;
        }
        let nrows = self.matrix.nrows();
        let ncols = self.matrix.ncols();
        for columns in self.columns.chunks(64) {
            let batch = columns.len();
            let mut input = Mat::<f64>::zeros(ncols, batch * nvec);
            for (c, (_, ket)) in columns.iter().enumerate() {
                for leg in ket.iter() {
                    let row = leg.radial;
                    let w = leg.weight;
                    for v in 0..nvec {
                        input[(row, c * nvec + v)] += w * x[(leg.index, v)];
                    }
                }
            }
            let output = matmul(&self.matrix, &input);
            for (c, (bra, _)) in columns.iter().enumerate() {
                for leg in bra.iter() {
                    let row = leg.radial;
                    let w = leg.weight;
                    for v in 0..nvec {
                        y[(leg.index, v)] += w * output[(row, c * nvec + v)];
                    }
                }
            }
        }
        let _ = nrows;
    }

    fn apply_transpose_mat(&self, x: &Mat<f64>, y: &mut Mat<f64>) {
        let nvec = x.ncols();
        if nvec == 0 {
            return;
        }
        let nrows = self.matrix.nrows();
        let ncols = self.matrix.ncols();
        let mt = self.matrix.transpose().to_owned();
        for columns in self.columns.chunks(64) {
            let batch = columns.len();
            let mut input = Mat::<f64>::zeros(nrows, batch * nvec);
            for (c, (bra, _)) in columns.iter().enumerate() {
                for leg in bra.iter() {
                    let row = leg.radial;
                    let w = leg.weight;
                    for v in 0..nvec {
                        input[(row, c * nvec + v)] += w * x[(leg.index, v)];
                    }
                }
            }
            let output = matmul(&mt, &input);
            for (c, (_, ket)) in columns.iter().enumerate() {
                for leg in ket.iter() {
                    let row = leg.radial;
                    let w = leg.weight;
                    for v in 0..nvec {
                        y[(leg.index, v)] += w * output[(row, c * nvec + v)];
                    }
                }
            }
        }
        let _ = ncols;
    }
}

/// Exact reduced one-body operator `P_IP exp(-T) O^(K) exp(T) P_IP` between two spherical
/// `IP-EOM-CCSD` (`1h + 2h1p`) channels `bra_kap` and `ket_kap`.
#[cfg(test)]
pub(crate) struct IpTensor {
    pub(crate) one_one: Mat<f64>,
    pub(crate) one_pair: Mat<f64>,
    pub(crate) pair_one: Mat<f64>,
    pair_blocks: Vec<IpPairBlock>,
    n_bra_pairs: usize,
    n_ket_pairs: usize,
}

#[cfg(not(test))]
pub(in crate::dcb::ip_ccsd) struct IpTensor {
    pub(crate) one_pair: Mat<f64>,
    pub(crate) pair_one: Mat<f64>,
    pair_blocks: Vec<IpPairBlock>,
    n_bra_pairs: usize,
    n_ket_pairs: usize,
}

impl IpTensor {
    #[allow(clippy::too_many_arguments, private_interfaces)]
    pub(crate) fn new(
        cs: &CoulombSpace,
        cc: &CcsdCore,
        bra_kap: i32,
        bra_singles: &[usize],
        bra_pairs: &[PairState],
        ket_kap: i32,
        ket_singles: &[usize],
        ket_pairs: &[PairState],
        rank: usize,
        z: &Mat<f64>,
        drive: &Mat<f64>,
    ) -> Self {
        Self::new_inner(
            &cs.orbs,
            &cs.core_by_kap,
            &cs.virt_by_kap,
            Some((cs, cc)),
            bra_kap,
            bra_singles,
            bra_pairs,
            ket_kap,
            ket_singles,
            ket_pairs,
            rank,
            z,
            drive,
        )
    }

    /// Build the exact bare (`T = 0`) one-body tensor operator in `BareMp2IpSpace`.
    pub(in crate::dcb) fn bare(
        space: &BareMp2IpSpace,
        bra_kap: i32,
        ket_kap: i32,
        rank: usize,
        o_mat: &Mat<f64>,
    ) -> Self {
        let empty_s: &[usize] = &[];
        let empty_p: &[PairState] = &[];
        let (bra_singles, bra_pairs) = space
            .channels
            .get(&bra_kap)
            .map_or((empty_s, empty_p), |c| (c.singles.as_slice(), c.pairs.as_slice()));
        let (ket_singles, ket_pairs) = space
            .channels
            .get(&ket_kap)
            .map_or((empty_s, empty_p), |c| (c.singles.as_slice(), c.pairs.as_slice()));
        Self::new_inner(
            &space.orbs,
            &space.core_by_kap,
            &space.virt_by_kap,
            None,
            bra_kap,
            bra_singles,
            bra_pairs,
            ket_kap,
            ket_singles,
            ket_pairs,
            rank,
            o_mat,
            o_mat,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new_inner(
        orbs: &[ActiveOrb],
        core_by_kap: &BTreeMap<i32, Vec<usize>>,
        virt_by_kap: &BTreeMap<i32, Vec<usize>>,
        cc_ctx: Option<(&CoulombSpace, &CcsdCore)>,
        bra_kap: i32,
        bra_singles: &[usize],
        bra_pairs: &[PairState],
        ket_kap: i32,
        ket_singles: &[usize],
        ket_pairs: &[PairState],
        rank: usize,
        z: &Mat<f64>,
        drive: &Mat<f64>,
    ) -> Self {
        let jb = j_from_kappa(bra_kap);
        let jk = j_from_kappa(ket_kap);
        let k = rank as f64;
        let (nb1, nb2) = (bra_singles.len(), bra_pairs.len());
        let (nk1, nk2) = (ket_singles.len(), ket_pairs.len());
        if !triangle(jb, jk, k) {
            return Self {
                #[cfg(test)]
                one_one: Mat::zeros(nb1, nk1),
                one_pair: Mat::zeros(nb1, nk2),
                pair_one: Mat::zeros(nb2, nk1),
                pair_blocks: Vec::new(),
                n_bra_pairs: nb2,
                n_ket_pairs: nk2,
            };
        }

        // 1. `1h' <- 1h`: `-(-1)^(j_b - j_k + K) z[(x_ket, x_bra)]` (test-only; `P_DEA` owns `1h-1h`)
        #[cfg(test)]
        let one_one = Mat::from_fn(nb1, nk1, |r, c| {
            -phase(jb - jk + k) * z[(ket_singles[c], bra_singles[r])]
        });

        // Recouple `[x_spec, (p, \tilde{h})_K]_J -> [(\tilde{x}_spec, \tilde{h})_P, p]_J`
        // including the `-1` convention of `IpMatrix` (`|s> = -|((i j)_P, p)_J>`).
        let create_2h1p = |total_j: f64,
                           s: PairState,
                           x_spec: usize,
                           elem: &dyn Fn(usize, usize) -> f64|
         -> f64 {
            let (jx, jp, p_j) = (orbs[x_spec].j, orbs[s.p].j, s.pair as f64);
            let mut val = 0.0;
            for (h_act, spec, w) in hole_legs(orbs, s) {
                if spec != x_spec {
                    continue;
                }
                let jh = orbs[h_act].j;
                // `hole_legs` places `h_act` first in `(h_act, x_spec)_P`; swap to `(x_spec, h_act)_P`.
                let swap_hx = phase(jx + jh - p_j);
                let recouple = phase(jx + jh + jp + total_j)
                    * hat(total_j)
                    * hat(p_j)
                    * wigner6j(jx, jh, p_j, jp, total_j, k);
                // `|s> = -|((i j)_P, p)_J>` and `[(p, \tilde{h})_K] -> [(\tilde{h}, p)_K]`
                // carries `(-1)^(jp + jh - K)`.
                val += w * swap_hx * phase(jp + jh - k) * recouple * elem(s.p, h_act);
            }
            val
        };

        // 2. `1h' <- 2h1p`: `z[(h_act, p)]` annihilates `(p, \tilde{h}_act)_K` leaving `x_bra`.
        let one_pair = Mat::from_fn(nb1, nk2, |r, c| {
            let x = bra_singles[r];
            let s = ket_pairs[c];
            phase(jb - jk) * create_2h1p(jk, s, x, &|p, h| phase(orbs[p].j - orbs[h].j) * z[(h, p)])
        });

        // 3. `2h1p' <- 1h`: disconnected `drive[(p, h)]` with spectator `x_ket`, plus connected
        //    `[z_1, T_2]` replacing open hole `x_ket` by virtual `e` in `virt_by_kap[bra_kap]`.
        let mut pair_one = Mat::from_fn(nb2, nk1, |r, c| {
            create_2h1p(jb, bra_pairs[r], ket_singles[c], &|p, h| drive[(p, h)])
        });

        if let Some((cs, cc)) = cc_ctx {
            if let Some(virt_bra) = cs.virt_by_kap.get(&bra_kap) {
                if !virt_bra.is_empty() && nb2 > 0 {
                    let mut pos = vec![0usize; cs.orbs.len()];
                    for ids in [&cs.core_indices, &cs.virt_indices] {
                        for (a, &orb) in ids.iter().enumerate() {
                            pos[orb] = a;
                        }
                    }
                    let verts = Vertices { cs, cc, w: Recoupling::new(cs), pos };
                    // Matches `IpMatrix` line 354: `-norm * sum_e z[(x, e)] * t_2(p, e; i, j)_P`,
                    // adjusted by `-phase(jb - jk + k)` for the hole reduced-matrix convention.
                    let t2_mat = Mat::from_fn(nb2, virt_bra.len(), |r, e_idx| {
                        let s = bra_pairs[r];
                        let e = virt_bra[e_idx];
                        s.norm * verts.doubles(s.p, e, s.i, s.j, s.pair)
                    });
                    let z_ev = Mat::from_fn(virt_bra.len(), nk1, |e_idx, c| {
                        phase(jb - jk + k) * z[(ket_singles[c], virt_bra[e_idx])]
                    });
                    pair_one += matmul(&t2_mat, &z_ev);
                }
            }
        }

        // 4. `2h1p' <- 2h1p`: spectator-panel blocks.
        let mut local = vec![0usize; orbs.len()];
        for ids in core_by_kap.values().chain(virt_by_kap.values()) {
            for (pos, &id) in ids.iter().enumerate() {
                local[id] = pos;
            }
        }
        let bra_g = ip_groups(orbs, bra_pairs, &local);
        let ket_g = ip_groups(orbs, ket_pairs, &local);
        let mut blocks: BTreeMap<(IpGeometry, IpAxis, IpAxis), IpPairBlock> = BTreeMap::new();
        for (spec, b_axes) in &bra_g {
            let Some(k_axes) = ket_g.get(spec) else {
                continue;
            };
            let shape = match *spec {
                IpSpectators::Hole { other, particle } => IpGeometry::Hole {
                    other_kap: orbs[other].kappa,
                    particle_kap: orbs[particle].kappa,
                },
                IpSpectators::Particle { pair, .. } => IpGeometry::Particle { pair },
            };
            for (&ba, b_col) in b_axes {
                for (&ka, k_col) in k_axes {
                    let key = (shape, ba, ka);
                    if let Some(blk) = blocks.get_mut(&key) {
                        blk.columns.push((b_col.clone(), k_col.clone()));
                    } else if let Some(mut blk) =
                        IpPairBlock::new(core_by_kap, virt_by_kap, z, (jb, jk), shape, k, ba, ka)
                    {
                        blk.columns.push((b_col.clone(), k_col.clone()));
                        blocks.insert(key, blk);
                    }
                }
            }
        }

        Self {
            #[cfg(test)]
            one_one,
            one_pair,
            pair_one,
            pair_blocks: blocks.into_values().collect(),
            n_bra_pairs: nb2,
            n_ket_pairs: nk2,
        }
    }

    pub(crate) fn apply_pair_pair_mat(&self, x: &Mat<f64>) -> Mat<f64> {
        let mut y = Mat::<f64>::zeros(self.n_bra_pairs, x.ncols());
        for blk in &self.pair_blocks {
            blk.apply_mat(x, &mut y);
        }
        y
    }

    pub(crate) fn apply_pair_pair_transpose_mat(&self, x: &Mat<f64>) -> Mat<f64> {
        let mut y = Mat::<f64>::zeros(self.n_ket_pairs, x.ncols());
        for blk in &self.pair_blocks {
            blk.apply_transpose_mat(x, &mut y);
        }
        y
    }

    #[cfg(test)]
    pub(crate) fn to_dense(&self) -> Mat<f64> {
        let (nb1, nb2) = (self.one_one.nrows(), self.n_bra_pairs);
        let (nk1, nk2) = (self.one_one.ncols(), self.n_ket_pairs);
        let mut out = Mat::<f64>::zeros(nb1 + nb2, nk1 + nk2);
        for c in 0..nk1 {
            for r in 0..nb1 {
                out[(r, c)] = self.one_one[(r, c)];
            }
            for r in 0..nb2 {
                out[(nb1 + r, c)] = self.pair_one[(r, c)];
            }
        }
        for c in 0..nk2 {
            for r in 0..nb1 {
                out[(r, nk1 + c)] = self.one_pair[(r, c)];
            }
        }
        if nk2 > 0 && nb2 > 0 {
            let eye = Mat::from_fn(nk2, nk2, |r, c| if r == c { 1.0 } else { 0.0 });
            let pp = self.apply_pair_pair_mat(&eye);
            for c in 0..nk2 {
                for r in 0..nb2 {
                    out[(nb1 + r, nk1 + c)] = pp[(r, c)];
                }
            }
        }
        out
    }
}

/// Single-side resolvent representation for mixed `Direct`/`Spectral`/`Zero` IP operator blocks,
/// evaluating Arnoldi/spectral sides in their nonsingular `m`-dimensional eigenbasis before lifting
/// back to the full `2h1p` space (avoiding `n2 - m` nullspace singularities and cubic LU solves).
enum DirectIpSide {
    Zero,
    Full {
        coupling: Arc<Mat<f64>>,
        d: Arc<Mat<f64>>,
    },
    Spectral {
        poles: Vec<c64>,
        /// Bra: `B_tilde` (`n1 x m`); ket: `C_tilde` (`m x n1`).
        coeff: Mat<c64>,
        /// Bra: `U^{-1} V^T` (`m x n2`); ket: `V U` (`n2 x m`).
        lift: Mat<c64>,
    },
}

impl DirectIpSide {
    fn from_bra(tbl: &IpHoleSelfEnergy) -> Self {
        match &tbl.kernel {
            IpHoleKernel::Zero => Self::Zero,
            IpHoleKernel::Direct { b, d, .. } => {
                Self::Full { coupling: Arc::clone(b), d: Arc::clone(d) }
            }
            IpHoleKernel::Spectral { poles, b_tilde, v_basis, u_inv, .. } => {
                let lift = match v_basis {
                    Some(v) => {
                        let vt =
                            Mat::from_fn(v.ncols(), v.nrows(), |r, c| c64::new(v[(c, r)], 0.0));
                        matmul_c64(u_inv, &vt)
                    }
                    None => u_inv.clone(),
                };
                Self::Spectral { poles: poles.clone(), coeff: b_tilde.clone(), lift }
            }
        }
    }

    fn from_ket(tbl: &IpHoleSelfEnergy) -> Self {
        match &tbl.kernel {
            IpHoleKernel::Zero => Self::Zero,
            IpHoleKernel::Direct { c_mat, d, .. } => {
                Self::Full { coupling: Arc::clone(c_mat), d: Arc::clone(d) }
            }
            IpHoleKernel::Spectral { poles, c_tilde, v_basis, u_mat, .. } => {
                let lift = match v_basis {
                    Some(v) => {
                        let vc =
                            Mat::from_fn(v.nrows(), v.ncols(), |r, c| c64::new(v[(r, c)], 0.0));
                        matmul_c64(&vc, u_mat)
                    }
                    None => u_mat.clone(),
                };
                Self::Spectral { poles: poles.clone(), coeff: c_tilde.clone(), lift }
            }
        }
    }

    fn eval_left(&self, eps_b: f64, n1_b: usize) -> Result<Mat<f64>, String> {
        match self {
            Self::Zero => Ok(Mat::zeros(n1_b, 0)),
            Self::Full { coupling, d } => {
                if d.nrows() == 0 {
                    return Ok(Mat::zeros(n1_b, 0));
                }
                direct_ip_resolvent_left(coupling, d, eps_b).ok_or_else(|| {
                    format!("direct IP operator left resolvent failed at eps={eps_b:.6} Ha")
                })
            }
            Self::Spectral { poles, coeff, lift } => {
                let m = poles.len();
                let n2 = lift.ncols();
                let eb = c64::new(eps_b, 0.0);
                let mut scaled = Mat::zeros(n1_b, m);
                for nu in 0..m {
                    let denom = eb - poles[nu];
                    if denom.norm() <= 1e-14 {
                        return Err(format!(
                            "spectral IP operator left resolvent hit pole at eps={eps_b:.6} Ha"
                        ));
                    }
                    let inv = c64::new(1.0, 0.0) / denom;
                    for r in 0..n1_b {
                        scaled[(r, nu)] = coeff[(r, nu)] * inv;
                    }
                }
                let prod = matmul_c64(&scaled, lift);
                Ok(Mat::from_fn(n1_b, n2, |r, c| prod[(r, c)].re))
            }
        }
    }

    fn eval_right(&self, eps_k: f64, n1_k: usize) -> Result<Mat<f64>, String> {
        match self {
            Self::Zero => Ok(Mat::zeros(0, n1_k)),
            Self::Full { coupling, d } => {
                if d.nrows() == 0 {
                    return Ok(Mat::zeros(0, n1_k));
                }
                direct_ip_resolvent_right(coupling, d, eps_k).ok_or_else(|| {
                    format!("direct IP operator right resolvent failed at eps={eps_k:.6} Ha")
                })
            }
            Self::Spectral { poles, coeff, lift } => {
                let m = poles.len();
                let n2 = lift.nrows();
                let ek = c64::new(eps_k, 0.0);
                let mut scaled = Mat::zeros(m, n1_k);
                for mu in 0..m {
                    let denom = ek - poles[mu];
                    if denom.norm() <= 1e-14 {
                        return Err(format!(
                            "spectral IP operator right resolvent hit pole at eps={eps_k:.6} Ha"
                        ));
                    }
                    let inv = c64::new(1.0, 0.0) / denom;
                    for c in 0..n1_k {
                        scaled[(mu, c)] = coeff[(mu, c)] * inv;
                    }
                }
                let prod = matmul_c64(lift, &scaled);
                Ok(Mat::from_fn(n2, n1_k, |r, c| prod[(r, c)].re))
            }
        }
    }
}

enum ProjectedIpOpBlock {
    Zero,
    Spectral {
        eps_max_b: f64,
        eps_max_k: f64,
        poles_b: Vec<c64>,
        poles_k: Vec<c64>,
        b_tilde_b: Mat<c64>,
        c_tilde_k: Mat<c64>,
        o_pq: Mat<c64>,
        o_qp: Mat<c64>,
        o_qq: Mat<c64>,
    },
    Direct {
        tensor: IpTensor,
        eps_max_b: f64,
        eps_max_k: f64,
        bra_side: DirectIpSide,
        ket_side: DirectIpSide,
    },
}

/// Compact per-`(kap_b, kap_k, eps_t)` hole transition density block (inline scalar for `1x1`
/// channels, eliminating per-triple heap allocations).
pub(in crate::dcb) enum HoleRhoBlock {
    Scalar(f64),
    Dense(Mat<f64>),
}

/// Tuples `(hole_lift, l_q_dir, r3_local, r_q_dir_opt)` where `r_q_dir_opt` is `Some`
/// only when both bra and ket triples are unclamped (`eps_b <= eps_max_b && eps_k <= eps_max_k`).
type DirectBareMp2Term = (f64, Vec<f64>, Vec<f64>, Option<Vec<f64>>);

/// Accumulated folded `L_{Q, b}^{(2p)}` transition densities for one `(kap_b, kap_k)` pair.
pub(in crate::dcb) enum HoleRho2pBlock {
    Spectral { rho_qp: Mat<c64>, rho_qq: Mat<c64> },
    Direct { terms: Vec<DirectBareMp2Term> },
}

/// Cap on `mb * mk` entries stored in a dense projected `O_QQ` block (`262_144` entries = `2 MiB`).
/// Channel pairs exceeding this cap (or with more than `BARE_MP2_MAX_PROJ_COLS` ket columns, e.g.
/// when rational-Krylov compression declines a large CBS channel) use the matrix-free `Direct`
/// fallback with `O(nb2 + nk2)` memory.
const BARE_MP2_DENSE_QQ_MAX_ENTRIES: usize = 262_144;
const BARE_MP2_MAX_PROJ_COLS: usize = 512;
/// Column chunk size when forming `V_b^T O_QQ V_k` so peak build scratch stays
/// `O(BARE_MP2_PROJ_COL_CHUNK * (nb2 + nk2))` and never allocates an `nk2 x nk2` identity.
const BARE_MP2_PROJ_COL_CHUNK: usize = 64;

/// Bare MP2 `1h <-> 2h1p <-> 1h` operator response block (`O_PQ + O_QP + O_QQ`) for one
/// `(kap_b, kap_k)` pair in either the CBS (`sign = +1`) or FNO (`sign = -1`) bare space.
/// Uses a dense pre-projected Krylov block when `mb * mk` is bounded, and falls back to
/// matrix-free `Direct` evaluation when a large uncompressed channel exceeds the dense cap.
pub(super) enum BareMp2OpBlock {
    Projected {
        poles_b: Vec<f64>,
        b_tilde_b: Mat<f64>,
        poles_k: Vec<f64>,
        b_tilde_k: Mat<f64>,
        o_pq: Mat<f64>,
        o_qp: Mat<f64>,
        o_qq: Mat<f64>,
        eps_max_b: f64,
        eps_max_k: f64,
        sign: f64,
    },
    Direct {
        tensor: IpTensor,
        poles_b: Vec<f64>,
        b_tilde_b: Mat<f64>,
        v_proj_b: Option<Mat<f64>>,
        poles_k: Vec<f64>,
        b_tilde_k: Mat<f64>,
        v_proj_k: Option<Mat<f64>>,
        eps_max_b: f64,
        eps_max_k: f64,
        sign: f64,
    },
}

impl BareMp2OpBlock {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn build(
        tensor: IpTensor,
        ch_b: &super::BareMp2IpChannel,
        ch_k: &super::BareMp2IpChannel,
        eps_max_b: f64,
        eps_max_k: f64,
        sign: f64,
    ) -> Self {
        Self::build_with_limits(
            tensor,
            ch_b,
            ch_k,
            eps_max_b,
            eps_max_k,
            sign,
            BARE_MP2_DENSE_QQ_MAX_ENTRIES,
            BARE_MP2_MAX_PROJ_COLS,
            BARE_MP2_PROJ_COL_CHUNK,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn build_with_limits(
        tensor: IpTensor,
        ch_b: &super::BareMp2IpChannel,
        ch_k: &super::BareMp2IpChannel,
        eps_max_b: f64,
        eps_max_k: f64,
        sign: f64,
        max_dense_entries: usize,
        max_proj_cols: usize,
        col_chunk: usize,
    ) -> Self {
        let mb = ch_b.poles.len();
        let mk = ch_k.poles.len();
        let nb2 = ch_b.pairs.len();
        let nk2 = ch_k.pairs.len();
        if nb2 > 0 && nk2 > 0 && (mb.saturating_mul(mk) > max_dense_entries || mk > max_proj_cols) {
            return Self::Direct {
                tensor,
                poles_b: ch_b.poles.clone(),
                b_tilde_b: ch_b.b_tilde.clone(),
                v_proj_b: ch_b.v_proj.clone(),
                poles_k: ch_k.poles.clone(),
                b_tilde_k: ch_k.b_tilde.clone(),
                v_proj_k: ch_k.v_proj.clone(),
                eps_max_b,
                eps_max_k,
                sign,
            };
        }
        let o_pq = match &ch_k.v_proj {
            Some(vk) => matmul(&tensor.one_pair, vk),
            None => tensor.one_pair.clone(),
        };
        let o_qp = match &ch_b.v_proj {
            Some(vb) => matmul_tr_a(vb, &tensor.pair_one),
            None => tensor.pair_one.clone(),
        };
        let mut o_qq = Mat::zeros(mb, mk);
        if nb2 > 0 && nk2 > 0 && mb > 0 && mk > 0 {
            let chunk = col_chunk.max(1);
            for c0 in (0..mk).step_by(chunk) {
                let c1 = (c0 + chunk).min(mk);
                let w = c1 - c0;
                let x_chunk = match &ch_k.v_proj {
                    Some(vk) => Mat::from_fn(nk2, w, |r, c| vk[(r, c0 + c)]),
                    None => Mat::from_fn(nk2, w, |r, c| if r == c0 + c { 1.0 } else { 0.0 }),
                };
                let y_chunk = tensor.apply_pair_pair_mat(&x_chunk);
                match &ch_b.v_proj {
                    Some(vb) => {
                        let blk = matmul_tr_a(vb, &y_chunk);
                        for c in 0..w {
                            for r in 0..mb {
                                o_qq[(r, c0 + c)] = blk[(r, c)];
                            }
                        }
                    }
                    None => {
                        for c in 0..w {
                            for r in 0..mb {
                                o_qq[(r, c0 + c)] = y_chunk[(r, c)];
                            }
                        }
                    }
                }
            }
        }
        Self::Projected {
            poles_b: ch_b.poles.clone(),
            b_tilde_b: ch_b.b_tilde.clone(),
            poles_k: ch_k.poles.clone(),
            b_tilde_k: ch_k.b_tilde.clone(),
            o_pq,
            o_qp,
            o_qq,
            eps_max_b,
            eps_max_k,
            sign,
        }
    }

    pub(super) fn eval_delta(
        &self,
        n1_b: usize,
        n1_k: usize,
        eps_b_t: f64,
        eps_k_t: f64,
    ) -> Mat<f64> {
        match self {
            Self::Projected {
                poles_b,
                b_tilde_b,
                poles_k,
                b_tilde_k,
                o_pq,
                o_qp,
                o_qq,
                eps_max_b,
                eps_max_k,
                sign,
            } => {
                let eps_b = eps_b_t.min(*eps_max_b);
                let eps_k = eps_k_t.min(*eps_max_k);
                let include_qq = eps_b_t <= *eps_max_b && eps_k_t <= *eps_max_k;
                let (mb, mk) = (poles_b.len(), poles_k.len());
                let r_vec = Mat::from_fn(mk, n1_k, |k, c| b_tilde_k[(c, k)] / (eps_k - poles_k[k]));
                let l_vec = Mat::from_fn(n1_b, mb, |r, k| b_tilde_b[(r, k)] / (eps_b - poles_b[k]));
                let mut acc = Mat::<f64>::zeros(n1_b, n1_k);
                if mk > 0 {
                    acc += matmul(o_pq, &r_vec);
                }
                if mb > 0 {
                    acc += matmul(&l_vec, o_qp);
                }
                if include_qq && mb > 0 && mk > 0 {
                    acc += matmul(&l_vec, &matmul(o_qq, &r_vec));
                }
                if *sign < 0.0 {
                    for c in 0..n1_k {
                        for r in 0..n1_b {
                            acc[(r, c)] = -acc[(r, c)];
                        }
                    }
                }
                acc
            }
            Self::Direct {
                tensor,
                poles_b,
                b_tilde_b,
                v_proj_b,
                poles_k,
                b_tilde_k,
                v_proj_k,
                eps_max_b,
                eps_max_k,
                sign,
            } => {
                let eps_b = eps_b_t.min(*eps_max_b);
                let eps_k = eps_k_t.min(*eps_max_k);
                let include_qq = eps_b_t <= *eps_max_b && eps_k_t <= *eps_max_k;
                let (mb, mk) = (poles_b.len(), poles_k.len());
                let mut acc = Mat::<f64>::zeros(n1_b, n1_k);
                let r_full = if mk > 0 {
                    let r_proj =
                        Mat::from_fn(mk, n1_k, |k, c| b_tilde_k[(c, k)] / (eps_k - poles_k[k]));
                    let rf = match v_proj_k {
                        Some(vk) => matmul(vk, &r_proj),
                        None => r_proj,
                    };
                    acc += matmul(&tensor.one_pair, &rf);
                    Some(rf)
                } else {
                    None
                };
                let l_full_t = if mb > 0 {
                    let l_proj_t =
                        Mat::from_fn(mb, n1_b, |k, r| b_tilde_b[(r, k)] / (eps_b - poles_b[k]));
                    let lft = match v_proj_b {
                        Some(vb) => matmul(vb, &l_proj_t),
                        None => l_proj_t,
                    };
                    acc += matmul_tr_a(&lft, &tensor.pair_one);
                    Some(lft)
                } else {
                    None
                };
                if include_qq {
                    if let (Some(lft), Some(rf)) = (&l_full_t, &r_full) {
                        let o_r = tensor.apply_pair_pair_mat(rf);
                        acc += matmul_tr_a(lft, &o_r);
                    }
                }
                if *sign < 0.0 {
                    for c in 0..n1_k {
                        for r in 0..n1_b {
                            acc[(r, c)] = -acc[(r, c)];
                        }
                    }
                }
                acc
            }
        }
    }

    pub(super) fn eval_delta_batch(
        &self,
        n1_b: usize,
        n1_k: usize,
        eps_pairs: &[(f64, f64)],
        out: &mut [Mat<f64>],
    ) {
        if eps_pairs.is_empty() {
            return;
        }
        match self {
            Self::Projected {
                poles_b,
                b_tilde_b,
                poles_k,
                b_tilde_k,
                o_pq,
                o_qp,
                o_qq,
                eps_max_b,
                eps_max_k,
                sign,
            } => {
                let (mb, mk) = (poles_b.len(), poles_k.len());
                const CHUNK: usize = 256;
                for start in (0..eps_pairs.len()).step_by(CHUNK) {
                    let end = (start + CHUNK).min(eps_pairs.len());
                    let k = end - start;
                    let mut any_qq = false;
                    let mut r_mat = Mat::<f64>::zeros(mk, k * n1_k);
                    let mut l_mat = Mat::<f64>::zeros(k * n1_b, mb);
                    for j in 0..k {
                        let (eb_t, ek_t) = eps_pairs[start + j];
                        if eb_t <= *eps_max_b && ek_t <= *eps_max_k {
                            any_qq = true;
                        }
                        let eb = eb_t.min(*eps_max_b);
                        let ek = ek_t.min(*eps_max_k);
                        let c_off = j * n1_k;
                        for mu in 0..mk {
                            let inv = 1.0 / (ek - poles_k[mu]);
                            for c in 0..n1_k {
                                r_mat[(mu, c_off + c)] = b_tilde_k[(c, mu)] * inv;
                            }
                        }
                        let r_off = j * n1_b;
                        for nu in 0..mb {
                            let inv = 1.0 / (eb - poles_b[nu]);
                            for r in 0..n1_b {
                                l_mat[(r_off + r, nu)] = b_tilde_b[(r, nu)] * inv;
                            }
                        }
                    }
                    let pq = (mk > 0).then(|| matmul(o_pq, &r_mat));
                    let qp = (mb > 0).then(|| matmul(&l_mat, o_qp));
                    let oqq_r = (any_qq && mb > 0 && mk > 0).then(|| matmul(o_qq, &r_mat));
                    let sgn = *sign;
                    for j in 0..k {
                        let (eb_t, ek_t) = eps_pairs[start + j];
                        let include_qq = eb_t <= *eps_max_b && ek_t <= *eps_max_k;
                        let dst = &mut out[start + j];
                        let r_off = j * n1_b;
                        let c_off = j * n1_k;
                        for c in 0..n1_k {
                            for r in 0..n1_b {
                                let mut v = 0.0_f64;
                                if let Some(m) = &pq {
                                    v += m[(r, c_off + c)];
                                }
                                if let Some(m) = &qp {
                                    v += m[(r_off + r, c)];
                                }
                                if include_qq {
                                    if let Some(m) = &oqq_r {
                                        let mut q_dot = 0.0_f64;
                                        for nu in 0..mb {
                                            q_dot += l_mat[(r_off + r, nu)] * m[(nu, c_off + c)];
                                        }
                                        v += q_dot;
                                    }
                                }
                                dst[(r, c)] += sgn * v;
                            }
                        }
                    }
                }
            }
            Self::Direct { .. } => {
                for (j, &(eb_t, ek_t)) in eps_pairs.iter().enumerate() {
                    out[j] += self.eval_delta(n1_b, n1_k, eb_t, ek_t);
                }
            }
        }
    }

    pub(super) fn contract_rho(
        &self,
        eps_entries: &[(u64, &HoleRhoBlock)],
        n1_b: usize,
        n1_k: usize,
        delta_omega: f64,
    ) -> Result<f64, String> {
        let (poles_b, b_tilde_b, poles_k, b_tilde_k, o_pq, o_qp, o_qq, eps_max_b, eps_max_k, sign) =
            match self {
                Self::Projected {
                    poles_b,
                    b_tilde_b,
                    poles_k,
                    b_tilde_k,
                    o_pq,
                    o_qp,
                    o_qq,
                    eps_max_b,
                    eps_max_k,
                    sign,
                } => (
                    poles_b, b_tilde_b, poles_k, b_tilde_k, o_pq, o_qp, o_qq, *eps_max_b,
                    *eps_max_k, *sign,
                ),
                Self::Direct { .. } => {
                    let mut total = 0.0_f64;
                    for &(eps_bits, rho) in eps_entries {
                        let eps_k_t = f64::from_bits(eps_bits);
                        let eps_b_t = eps_k_t + delta_omega;
                        if !eps_k_t.is_finite() || !eps_b_t.is_finite() {
                            return Err(format!(
                                "non-finite CBS IP operator evaluation points eps_b={eps_b_t}, eps_k={eps_k_t}"
                            ));
                        }
                        if matches!(rho, HoleRhoBlock::Scalar(w) if *w == 0.0) {
                            continue;
                        }
                        let delta = self.eval_delta(n1_b, n1_k, eps_b_t, eps_k_t);
                        match rho {
                            HoleRhoBlock::Scalar(w) => total += w * delta[(0, 0)],
                            HoleRhoBlock::Dense(mat) => {
                                for c in 0..n1_k {
                                    for r in 0..n1_b {
                                        let w = mat[(r, c)];
                                        if w != 0.0 {
                                            total += w * delta[(r, c)];
                                        }
                                    }
                                }
                            }
                        }
                    }
                    return Ok(total);
                }
            };
        let (mb, mk) = (poles_b.len(), poles_k.len());
        if mb == 0 && mk == 0 {
            return Ok(0.0);
        }
        let mut unclamped: Vec<(f64, f64, &HoleRhoBlock)> = Vec::with_capacity(eps_entries.len());
        let mut clamped: Vec<(f64, f64, &HoleRhoBlock)> = Vec::new();
        for &(eps_bits, rho) in eps_entries {
            let eps_k_t = f64::from_bits(eps_bits);
            let eps_b_t = eps_k_t + delta_omega;
            if !eps_k_t.is_finite() || !eps_b_t.is_finite() {
                return Err(format!(
                    "non-finite CBS IP operator evaluation points eps_b={eps_b_t}, eps_k={eps_k_t}"
                ));
            }
            if eps_b_t <= eps_max_b && eps_k_t <= eps_max_k {
                unclamped.push((eps_b_t, eps_k_t, rho));
            } else {
                clamped.push((eps_b_t, eps_k_t, rho));
            }
        }

        let mut total = 0.0_f64;
        if !unclamped.is_empty() {
            let n1_bk = n1_b * n1_k;
            let mut a_b = vec![0.0_f64; mb * n1_bk];
            let mut a_k = vec![0.0_f64; mk * n1_bk];
            let same_diag = delta_omega.abs() < 1e-12;
            let mut b_diag = if same_diag { vec![0.0_f64; mb * n1_bk] } else { Vec::new() };

            for &(eps_b, eps_k, rho) in &unclamped {
                match rho {
                    HoleRhoBlock::Scalar(w) => {
                        let w = *w;
                        if w == 0.0 {
                            continue;
                        }
                        for sb in 0..mb {
                            let inv = 1.0 / (eps_b - poles_b[sb]);
                            a_b[sb] += w * inv;
                            if same_diag {
                                b_diag[sb] += w * inv * inv;
                            }
                        }
                        for sk in 0..mk {
                            a_k[sk] += w / (eps_k - poles_k[sk]);
                        }
                    }
                    HoleRhoBlock::Dense(mat) => {
                        for sb in 0..mb {
                            let inv = 1.0 / (eps_b - poles_b[sb]);
                            let inv2 = inv * inv;
                            let base = sb * n1_bk;
                            for r in 0..n1_b {
                                for c in 0..n1_k {
                                    let w = mat[(r, c)];
                                    if w != 0.0 {
                                        let idx = base + r * n1_k + c;
                                        a_b[idx] += w * inv;
                                        if same_diag {
                                            b_diag[idx] += w * inv2;
                                        }
                                    }
                                }
                            }
                        }
                        for sk in 0..mk {
                            let inv = 1.0 / (eps_k - poles_k[sk]);
                            let base = sk * n1_bk;
                            for r in 0..n1_b {
                                for c in 0..n1_k {
                                    let w = mat[(r, c)];
                                    if w != 0.0 {
                                        a_k[base + r * n1_k + c] += w * inv;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            let mut blk_sum = 0.0_f64;
            for sk in 0..mk {
                let base = sk * n1_bk;
                for r in 0..n1_b {
                    let opq = o_pq[(r, sk)];
                    if opq == 0.0 {
                        continue;
                    }
                    for c in 0..n1_k {
                        blk_sum += opq * b_tilde_k[(c, sk)] * a_k[base + r * n1_k + c];
                    }
                }
            }
            for sb in 0..mb {
                let base = sb * n1_bk;
                for c in 0..n1_k {
                    let oqp = o_qp[(sb, c)];
                    if oqp == 0.0 {
                        continue;
                    }
                    for r in 0..n1_b {
                        blk_sum += oqp * b_tilde_b[(r, sb)] * a_b[base + r * n1_k + c];
                    }
                }
            }
            for sk in 0..mk {
                let ek = poles_k[sk];
                for sb in 0..mb {
                    let o_val = o_qq[(sb, sk)];
                    if o_val == 0.0 {
                        continue;
                    }
                    let eb = poles_b[sb];
                    let diff = eb - ek - delta_omega;
                    let use_pf = diff.abs() > 1e-6;
                    let use_diag = !use_pf && same_diag && (eb - ek).abs() < 1e-14;
                    for r in 0..n1_b {
                        let vb = b_tilde_b[(r, sb)];
                        if vb == 0.0 {
                            continue;
                        }
                        for c in 0..n1_k {
                            let vk = b_tilde_k[(c, sk)];
                            if vk == 0.0 {
                                continue;
                            }
                            let slot = r * n1_k + c;
                            let g = if use_pf {
                                (a_b[sb * n1_bk + slot] - a_k[sk * n1_bk + slot]) / diff
                            } else if use_diag {
                                b_diag[sb * n1_bk + slot]
                            } else {
                                let mut s = 0.0_f64;
                                for &(eps_b, eps_k, rho) in &unclamped {
                                    let w = match rho {
                                        HoleRhoBlock::Scalar(w) => *w,
                                        HoleRhoBlock::Dense(mat) => mat[(r, c)],
                                    };
                                    if w != 0.0 {
                                        s += w / ((eps_b - eb) * (eps_k - ek));
                                    }
                                }
                                s
                            };
                            blk_sum += o_val * vb * vk * g;
                        }
                    }
                }
            }
            total += sign * blk_sum;
        }

        for &(eps_b_t, eps_k_t, rho) in &clamped {
            let delta = self.eval_delta(n1_b, n1_k, eps_b_t, eps_k_t);
            match rho {
                HoleRhoBlock::Scalar(w) => total += w * delta[(0, 0)],
                HoleRhoBlock::Dense(mat) => {
                    for c in 0..n1_k {
                        for r in 0..n1_b {
                            let w = mat[(r, c)];
                            if w != 0.0 {
                                total += w * delta[(r, c)];
                            }
                        }
                    }
                }
            }
        }
        Ok(total)
    }
}

/// Pre-projected `1h <-> 2h1p <-> 1h` effective hole operator response for a single rank-`K`
/// operator `O^(K)` across all active core `kappa` channels.
pub(crate) struct DressedIpOperator {
    blocks: BTreeMap<(i32, i32), ProjectedIpOpBlock>,
    /// Exact CBS-minus-FNO bare MP2 `1h <-> 2h1p <-> 1h` operator response pairs
    /// (`(cbs (+1), fno (-1))`) when `CoreHoleMp2CbsRemainder` is active.
    cbs_blocks: BTreeMap<(i32, i32), (BareMp2OpBlock, BareMp2OpBlock)>,
}

fn mat_f64_to_c64(m: &Mat<f64>) -> Mat<c64> {
    Mat::from_fn(m.nrows(), m.ncols(), |r, c| c64::new(m[(r, c)], 0.0))
}

fn flat_to_mat(flat: &[f64], n: usize, label: &str) -> Result<Mat<f64>, String> {
    if flat.len() != n * n {
        return Err(format!("{label} matrix length {} != {n}x{n}", flat.len()));
    }
    Ok(Mat::from_fn(n, n, |r, c| flat[r * n + c]))
}

impl DressedIpOperator {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build(
        cs: &CoulombSpace,
        cc: &CcsdCore,
        ip_tables: &BTreeMap<i32, IpHoleSelfEnergy>,
        cbs_rem: Option<(&CoreHoleMp2CbsRemainder, &[f64])>,
        rank: usize,
        parity: u8,
        bare_o_fno: &[f64],
        z: &Mat<f64>,
        drive: &Mat<f64>,
    ) -> Result<Self, String> {
        let mut blocks = BTreeMap::new();
        let mut cbs_blocks = BTreeMap::new();
        let op_par = usize::from(parity);
        let k = rank as f64;

        let cbs_mats = match cbs_rem {
            Some((rem, o_cbs)) => {
                let m_cbs = flat_to_mat(o_cbs, rem.cbs_2h1p.orbs.len(), "CBS IP operator")?;
                let m_fno =
                    flat_to_mat(bare_o_fno, rem.fno_2h1p.orbs.len(), "FNO bare IP operator")?;
                Some((rem, m_cbs, m_fno))
            }
            None => None,
        };

        for (&kap_b, tbl_b) in ip_tables {
            let (jb, lb) = (j_from_kappa(kap_b), l_from_kappa(kap_b));
            for (&kap_k, tbl_k) in ip_tables {
                let (jk, lk) = (j_from_kappa(kap_k), l_from_kappa(kap_k));
                if (lb + lk) % 2 != op_par || !triangle(jb, jk, k) {
                    continue;
                }
                let block = match (&tbl_b.kernel, &tbl_k.kernel) {
                    (IpHoleKernel::Zero, IpHoleKernel::Zero) => ProjectedIpOpBlock::Zero,
                    (
                        IpHoleKernel::Spectral {
                            poles: poles_b,
                            b_tilde: b_tilde_b,
                            v_basis: v_b,
                            u_inv: u_inv_b,
                            ..
                        },
                        IpHoleKernel::Spectral {
                            poles: poles_k,
                            c_tilde: c_tilde_k,
                            v_basis: v_k,
                            u_mat: u_mat_k,
                            ..
                        },
                    ) => {
                        let tensor = IpTensor::new(
                            cs,
                            cc,
                            kap_b,
                            &tbl_b.singles,
                            &tbl_b.pairs,
                            kap_k,
                            &tbl_k.singles,
                            &tbl_k.pairs,
                            rank,
                            z,
                            drive,
                        );
                        let (nb2, nk2) = (tbl_b.pairs.len(), tbl_k.pairs.len());
                        let opq_sub = match v_k {
                            Some(vk) => matmul(&tensor.one_pair, vk),
                            None => tensor.one_pair.clone(),
                        };
                        let o_pq = matmul_c64(&mat_f64_to_c64(&opq_sub), u_mat_k);

                        let oqp_sub = match v_b {
                            Some(vb) => matmul_tr_a(vb, &tensor.pair_one),
                            None => tensor.pair_one.clone(),
                        };
                        let o_qp = matmul_c64(u_inv_b, &mat_f64_to_c64(&oqp_sub));

                        let ov_k = match v_k {
                            Some(vk) => tensor.apply_pair_pair_mat(vk),
                            None => {
                                let eye =
                                    Mat::from_fn(nk2, nk2, |r, c| if r == c { 1.0 } else { 0.0 });
                                tensor.apply_pair_pair_mat(&eye)
                            }
                        };
                        let oqq_sub = match v_b {
                            Some(vb) => matmul_tr_a(vb, &ov_k),
                            None => {
                                debug_assert_eq!(ov_k.nrows(), nb2);
                                ov_k
                            }
                        };
                        let o_qq =
                            matmul_c64(&matmul_c64(u_inv_b, &mat_f64_to_c64(&oqq_sub)), u_mat_k);
                        ProjectedIpOpBlock::Spectral {
                            eps_max_b: tbl_b.eps_max,
                            eps_max_k: tbl_k.eps_max,
                            poles_b: poles_b.clone(),
                            poles_k: poles_k.clone(),
                            b_tilde_b: b_tilde_b.clone(),
                            c_tilde_k: c_tilde_k.clone(),
                            o_pq,
                            o_qp,
                            o_qq,
                        }
                    }
                    _ => {
                        let tensor = IpTensor::new(
                            cs,
                            cc,
                            kap_b,
                            &tbl_b.singles,
                            &tbl_b.pairs,
                            kap_k,
                            &tbl_k.singles,
                            &tbl_k.pairs,
                            rank,
                            z,
                            drive,
                        );
                        ProjectedIpOpBlock::Direct {
                            tensor,
                            eps_max_b: tbl_b.eps_max,
                            eps_max_k: tbl_k.eps_max,
                            bra_side: DirectIpSide::from_bra(tbl_b),
                            ket_side: DirectIpSide::from_ket(tbl_k),
                        }
                    }
                };
                blocks.insert((kap_b, kap_k), block);

                if let Some((rem, m_cbs, m_fno)) = &cbs_mats {
                    let build_bare = |space: &BareMp2IpSpace,
                                      o_mat: &Mat<f64>,
                                      sign: f64|
                     -> Result<BareMp2OpBlock, String> {
                        let ch_b = space.channels.get(&kap_b).ok_or_else(|| {
                            format!("missing bare MP2 channel for bra kappa={kap_b}")
                        })?;
                        let ch_k = space.channels.get(&kap_k).ok_or_else(|| {
                            format!("missing bare MP2 channel for ket kappa={kap_k}")
                        })?;
                        if ch_b.singles.len() != tbl_b.singles.len()
                            || ch_k.singles.len() != tbl_k.singles.len()
                        {
                            return Err(format!(
                                "CBS bare IP channel core-shell count mismatch for ({kap_b}, {kap_k})"
                            ));
                        }
                        for (&cid_s, &cid_t) in ch_b.singles.iter().zip(&tbl_b.singles) {
                            if (space.orbs[cid_s].n, space.orbs[cid_s].kappa)
                                != (cs.orbs[cid_t].n, cs.orbs[cid_t].kappa)
                            {
                                return Err(format!(
                                    "CBS bare IP bra shell order mismatch in kappa={kap_b}"
                                ));
                            }
                        }
                        for (&cid_s, &cid_t) in ch_k.singles.iter().zip(&tbl_k.singles) {
                            if (space.orbs[cid_s].n, space.orbs[cid_s].kappa)
                                != (cs.orbs[cid_t].n, cs.orbs[cid_t].kappa)
                            {
                                return Err(format!(
                                    "CBS bare IP ket shell order mismatch in kappa={kap_k}"
                                ));
                            }
                        }
                        let tensor = IpTensor::bare(space, kap_b, kap_k, rank, o_mat);
                        Ok(BareMp2OpBlock::build(
                            tensor,
                            ch_b,
                            ch_k,
                            tbl_b.eps_max,
                            tbl_k.eps_max,
                            sign,
                        ))
                    };
                    let blk_cbs = build_bare(&rem.cbs_2h1p, m_cbs, 1.0)?;
                    let blk_fno = build_bare(&rem.fno_2h1p, m_fno, -1.0)?;
                    cbs_blocks.insert((kap_b, kap_k), (blk_cbs, blk_fno));
                }
            }
        }

        Ok(Self { blocks, cbs_blocks })
    }

    fn eval_ccsd_delta(
        blk: &ProjectedIpOpBlock,
        n1_b: usize,
        n1_k: usize,
        eps_b_t: f64,
        eps_k_t: f64,
    ) -> Result<Mat<f64>, String> {
        let out = match blk {
            ProjectedIpOpBlock::Zero => Mat::zeros(n1_b, n1_k),
            ProjectedIpOpBlock::Spectral {
                eps_max_b,
                eps_max_k,
                poles_b,
                poles_k,
                b_tilde_b,
                c_tilde_k,
                o_pq,
                o_qp,
                o_qq,
            } => {
                let eps_b = eps_b_t.min(*eps_max_b);
                let eps_k = eps_k_t.min(*eps_max_k);
                let include_qq = eps_b_t <= *eps_max_b && eps_k_t <= *eps_max_k;
                let mb = poles_b.len();
                let mk = poles_k.len();
                let mut r_vec = Mat::<c64>::zeros(mk, n1_k);
                for k in 0..mk {
                    let inv = c64::new(1.0, 0.0) / (c64::new(eps_k, 0.0) - poles_k[k]);
                    for c in 0..n1_k {
                        r_vec[(k, c)] = c_tilde_k[(k, c)] * inv;
                    }
                }
                let mut l_vec = Mat::<c64>::zeros(n1_b, mb);
                for r in 0..n1_b {
                    for k in 0..mb {
                        let inv = c64::new(1.0, 0.0) / (c64::new(eps_b, 0.0) - poles_b[k]);
                        l_vec[(r, k)] = b_tilde_b[(r, k)] * inv;
                    }
                }
                let term_pq = matmul_c64(o_pq, &r_vec);
                let term_qp = matmul_c64(&l_vec, o_qp);
                let term_qq = if include_qq {
                    Some(matmul_c64(&l_vec, &matmul_c64(o_qq, &r_vec)))
                } else {
                    None
                };
                Mat::from_fn(n1_b, n1_k, |r, c| {
                    let mut val = term_pq[(r, c)] + term_qp[(r, c)];
                    if let Some(qq) = &term_qq {
                        val += qq[(r, c)];
                    }
                    val.re
                })
            }
            ProjectedIpOpBlock::Direct { tensor, eps_max_b, eps_max_k, bra_side, ket_side } => {
                let eps_b = eps_b_t.min(*eps_max_b);
                let eps_k = eps_k_t.min(*eps_max_k);
                let include_qq = eps_b_t <= *eps_max_b && eps_k_t <= *eps_max_k;
                let r_q = ket_side.eval_right(eps_k, n1_k)?;
                let l_q = bra_side.eval_left(eps_b, n1_b)?;
                let mut acc = Mat::<f64>::zeros(n1_b, n1_k);
                if r_q.nrows() > 0 {
                    acc += matmul(&tensor.one_pair, &r_q);
                }
                if l_q.ncols() > 0 {
                    acc += matmul(&l_q, &tensor.pair_one);
                }
                if include_qq && l_q.ncols() > 0 && r_q.nrows() > 0 {
                    let o_r = tensor.apply_pair_pair_mat(&r_q);
                    acc += matmul(&l_q, &o_r);
                }
                acc
            }
        };
        Ok(out)
    }

    /// Evaluate the `n1_b x n1_k` folded `1h <-> 2h1p <-> 1h` effective operator response
    /// `Delta O_IP(kap_b, kap_k; eps_b_t, eps_k_t)` at bra/ket spectator energies `(eps_b_t, eps_k_t)`.
    #[cfg(test)]
    pub(crate) fn eval_delta(
        &self,
        kap_b: i32,
        kap_k: i32,
        n1_b: usize,
        n1_k: usize,
        eps_b_t: f64,
        eps_k_t: f64,
    ) -> Result<Mat<f64>, String> {
        if !eps_b_t.is_finite() || !eps_k_t.is_finite() {
            return Err(format!(
                "non-finite IP operator evaluation points eps_b={eps_b_t}, eps_k={eps_k_t}"
            ));
        }
        let Some(blk) = self.blocks.get(&(kap_b, kap_k)) else {
            return Ok(Mat::zeros(n1_b, n1_k));
        };
        let mut out = Self::eval_ccsd_delta(blk, n1_b, n1_k, eps_b_t, eps_k_t)?;
        if let Some((blk_cbs, blk_fno)) = self.cbs_blocks.get(&(kap_b, kap_k)) {
            out += blk_cbs.eval_delta(n1_b, n1_k, eps_b_t, eps_k_t);
            out += blk_fno.eval_delta(n1_b, n1_k, eps_b_t, eps_k_t);
        }

        for c in 0..n1_k {
            for r in 0..n1_b {
                if !out[(r, c)].is_finite() {
                    return Err(format!(
                        "non-finite folded IP operator response at ({r}, {c}), eps=({eps_b_t:.6}, {eps_k_t:.6}) Ha"
                    ));
                }
            }
        }
        Ok(out)
    }

    /// Batched `eval_delta` over multiple `(eps_b_t, eps_k_t)` evaluation points for one
    /// `(kap_b, kap_k)` pair, using BLAS-3 GEMM on `Spectral` and `Projected` CBS blocks.
    pub(crate) fn eval_delta_batch(
        &self,
        kap_b: i32,
        kap_k: i32,
        n1_b: usize,
        n1_k: usize,
        eps_pairs: &[(f64, f64)],
    ) -> Result<Vec<Mat<f64>>, String> {
        if eps_pairs.is_empty() {
            return Ok(Vec::new());
        }
        for &(eb_t, ek_t) in eps_pairs {
            if !eb_t.is_finite() || !ek_t.is_finite() {
                return Err(format!(
                    "non-finite IP operator evaluation points eps_b={eb_t}, eps_k={ek_t}"
                ));
            }
        }
        let mut out: Vec<Mat<f64>> = (0..eps_pairs.len()).map(|_| Mat::zeros(n1_b, n1_k)).collect();
        if let Some(blk) = self.blocks.get(&(kap_b, kap_k)) {
            match blk {
                ProjectedIpOpBlock::Zero => {}
                ProjectedIpOpBlock::Spectral {
                    eps_max_b,
                    eps_max_k,
                    poles_b,
                    poles_k,
                    b_tilde_b,
                    c_tilde_k,
                    o_pq,
                    o_qp,
                    o_qq,
                } => {
                    let mb = poles_b.len();
                    let mk = poles_k.len();
                    const CHUNK: usize = 256;
                    for start in (0..eps_pairs.len()).step_by(CHUNK) {
                        let end = (start + CHUNK).min(eps_pairs.len());
                        let k = end - start;
                        let mut any_qq = false;
                        let mut r_mat = Mat::<c64>::zeros(mk, k * n1_k);
                        let mut l_mat = Mat::<c64>::zeros(k * n1_b, mb);
                        for j in 0..k {
                            let (eb_t, ek_t) = eps_pairs[start + j];
                            if eb_t <= *eps_max_b && ek_t <= *eps_max_k {
                                any_qq = true;
                            }
                            let eb = eb_t.min(*eps_max_b);
                            let ek = ek_t.min(*eps_max_k);
                            let c_off = j * n1_k;
                            for mu in 0..mk {
                                let inv = c64::new(1.0, 0.0) / (c64::new(ek, 0.0) - poles_k[mu]);
                                for c in 0..n1_k {
                                    r_mat[(mu, c_off + c)] = c_tilde_k[(mu, c)] * inv;
                                }
                            }
                            let r_off = j * n1_b;
                            for nu in 0..mb {
                                let inv = c64::new(1.0, 0.0) / (c64::new(eb, 0.0) - poles_b[nu]);
                                for r in 0..n1_b {
                                    l_mat[(r_off + r, nu)] = b_tilde_b[(r, nu)] * inv;
                                }
                            }
                        }
                        let pq = matmul_c64(o_pq, &r_mat);
                        let qp = matmul_c64(&l_mat, o_qp);
                        let oqq_r = any_qq.then(|| matmul_c64(o_qq, &r_mat));
                        for j in 0..k {
                            let (eb_t, ek_t) = eps_pairs[start + j];
                            let include_qq = eb_t <= *eps_max_b && ek_t <= *eps_max_k;
                            let dst = &mut out[start + j];
                            let r_off = j * n1_b;
                            let c_off = j * n1_k;
                            for c in 0..n1_k {
                                for r in 0..n1_b {
                                    let mut v = pq[(r, c_off + c)] + qp[(r_off + r, c)];
                                    if include_qq {
                                        if let Some(m) = &oqq_r {
                                            for nu in 0..mb {
                                                v += l_mat[(r_off + r, nu)] * m[(nu, c_off + c)];
                                            }
                                        }
                                    }
                                    dst[(r, c)] += v.re;
                                }
                            }
                        }
                    }
                }
                ProjectedIpOpBlock::Direct { .. } => {
                    for (j, &(eb_t, ek_t)) in eps_pairs.iter().enumerate() {
                        out[j] += Self::eval_ccsd_delta(blk, n1_b, n1_k, eb_t, ek_t)?;
                    }
                }
            }
        }
        if let Some((blk_cbs, blk_fno)) = self.cbs_blocks.get(&(kap_b, kap_k)) {
            blk_cbs.eval_delta_batch(n1_b, n1_k, eps_pairs, &mut out);
            blk_fno.eval_delta_batch(n1_b, n1_k, eps_pairs, &mut out);
        }
        for (j, mat) in out.iter().enumerate() {
            let (eb_t, ek_t) = eps_pairs[j];
            for c in 0..n1_k {
                for r in 0..n1_b {
                    if !mat[(r, c)].is_finite() {
                        return Err(format!(
                            "non-finite folded IP operator response at ({r}, {c}), eps=({eb_t:.6}, {ek_t:.6}) Ha"
                        ));
                    }
                }
            }
        }
        Ok(out)
    }
    /// densities against the folded `1h <-> 2h1p <-> 1h` effective operator response with bra
    /// spectator energy `eps_b = eps_k + delta_omega`.
    ///
    /// For spectral blocks, uses the exact partial-fraction identity
    /// `1 / [(eps_b - lam_nu)(eps_k - lam_mu)] = (1 / (lam_nu - lam_mu - delta_omega)) *
    /// [1/(eps_b - lam_nu) - 1/(eps_k - lam_mu)]`
    /// to reduce complexity from `O(n_eps * m^2)` (and `O(n_eps * m)` RAM) to `O(n_eps * m + m^2)`
    /// in `O(m)` workspace, handling diagonal/near-degenerate poles and clamped endpoints exactly.
    pub(in crate::dcb) fn contract_hole_rho(
        &self,
        hole_rho: &BTreeMap<(i32, i32), HashMap<u64, HoleRhoBlock>>,
        delta_omega: f64,
    ) -> Result<f64, String> {
        if !delta_omega.is_finite() {
            return Err(format!("non-finite IP operator energy shift delta_omega={delta_omega}"));
        }
        let mut total = 0.0_f64;
        for (&(kap_b, kap_k), eps_map) in hole_rho {
            let Some(blk) = self.blocks.get(&(kap_b, kap_k)) else {
                continue;
            };
            // Sort hole-energy buckets deterministically so repeated solves produce bit-identical
            // floating-point reductions regardless of HashMap randomization.
            let mut eps_entries: Vec<(u64, &HoleRhoBlock)> =
                eps_map.iter().map(|(&eps_bits, rho)| (eps_bits, rho)).collect();
            eps_entries.sort_unstable_by_key(|&(eps_bits, _)| eps_bits);
            match blk {
                ProjectedIpOpBlock::Zero => {}
                ProjectedIpOpBlock::Spectral {
                    eps_max_b,
                    eps_max_k,
                    poles_b,
                    poles_k,
                    b_tilde_b,
                    c_tilde_k,
                    o_pq,
                    o_qp,
                    o_qq,
                } => {
                    let n1_b = b_tilde_b.nrows();
                    let n1_k = c_tilde_k.ncols();
                    let n12 = n1_b * n1_k;
                    let mb = poles_b.len();
                    let mk = poles_k.len();
                    let same_poles_and_omega = kap_b == kap_k && mb == mk && delta_omega == 0.0;

                    let mut s_b = vec![c64::new(0.0, 0.0); mb * n12];
                    let mut s_k = if same_poles_and_omega {
                        Vec::new()
                    } else {
                        vec![c64::new(0.0, 0.0); mk * n12]
                    };
                    let mut s2_diag = if same_poles_and_omega {
                        vec![c64::new(0.0, 0.0); mb * n12]
                    } else {
                        Vec::new()
                    };
                    let mut unclamped: Vec<(f64, f64, &HoleRhoBlock)> =
                        Vec::with_capacity(eps_map.len());
                    let mut clamped: Vec<(f64, f64, &HoleRhoBlock)> = Vec::new();

                    for &(eps_bits, rho) in &eps_entries {
                        let eps_k_t = f64::from_bits(eps_bits);
                        let eps_b_t = eps_k_t + delta_omega;
                        if !eps_k_t.is_finite() || !eps_b_t.is_finite() {
                            return Err(format!(
                                "non-finite IP operator evaluation points eps_b={eps_b_t}, eps_k={eps_k_t}"
                            ));
                        }
                        if eps_b_t > *eps_max_b || eps_k_t > *eps_max_k {
                            clamped.push((eps_b_t, eps_k_t, rho));
                            continue;
                        }
                        unclamped.push((eps_b_t, eps_k_t, rho));
                        let eb = c64::new(eps_b_t, 0.0);
                        let ek = c64::new(eps_k_t, 0.0);
                        match rho {
                            HoleRhoBlock::Scalar(w) => {
                                if *w == 0.0 {
                                    continue;
                                }
                                let wc = c64::new(*w, 0.0);
                                if same_poles_and_omega {
                                    for nu in 0..mb {
                                        let inv = c64::new(1.0, 0.0) / (eb - poles_b[nu]);
                                        let w_inv = wc * inv;
                                        s_b[nu] += w_inv;
                                        s2_diag[nu] += w_inv * inv;
                                    }
                                } else {
                                    for nu in 0..mb {
                                        s_b[nu] += wc / (eb - poles_b[nu]);
                                    }
                                    for mu in 0..mk {
                                        s_k[mu] += wc / (ek - poles_k[mu]);
                                    }
                                }
                            }
                            HoleRhoBlock::Dense(mat) => {
                                if same_poles_and_omega {
                                    for nu in 0..mb {
                                        let inv = c64::new(1.0, 0.0) / (eb - poles_b[nu]);
                                        let inv2 = inv * inv;
                                        let off = nu * n12;
                                        for rb in 0..n1_b {
                                            for ck in 0..n1_k {
                                                let w = mat[(rb, ck)];
                                                if w != 0.0 {
                                                    let wc = c64::new(w, 0.0);
                                                    let idx = off + rb * n1_k + ck;
                                                    s_b[idx] += wc * inv;
                                                    s2_diag[idx] += wc * inv2;
                                                }
                                            }
                                        }
                                    }
                                } else {
                                    for nu in 0..mb {
                                        let inv = c64::new(1.0, 0.0) / (eb - poles_b[nu]);
                                        let off = nu * n12;
                                        for rb in 0..n1_b {
                                            for ck in 0..n1_k {
                                                let w = mat[(rb, ck)];
                                                if w != 0.0 {
                                                    s_b[off + rb * n1_k + ck] +=
                                                        c64::new(w, 0.0) * inv;
                                                }
                                            }
                                        }
                                    }
                                    for mu in 0..mk {
                                        let inv = c64::new(1.0, 0.0) / (ek - poles_k[mu]);
                                        let off = mu * n12;
                                        for rb in 0..n1_b {
                                            for ck in 0..n1_k {
                                                let w = mat[(rb, ck)];
                                                if w != 0.0 {
                                                    s_k[off + rb * n1_k + ck] +=
                                                        c64::new(w, 0.0) * inv;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    let s_k_ref: &[c64] = if same_poles_and_omega { &s_b } else { &s_k };

                    // Precontract `tb_sb[nu, ck] = sum_{rb} b_tilde_b[rb, nu] * s_b[nu, rb, ck]`
                    // and `tc_sk[mu, rb] = sum_{ck} c_tilde_k[mu, ck] * s_k[mu, rb, ck]`.
                    let mut tb_sb = vec![c64::new(0.0, 0.0); mb * n1_k];
                    for nu in 0..mb {
                        let off = nu * n12;
                        for ck in 0..n1_k {
                            let mut acc = c64::new(0.0, 0.0);
                            for rb in 0..n1_b {
                                acc += b_tilde_b[(rb, nu)] * s_b[off + rb * n1_k + ck];
                            }
                            tb_sb[nu * n1_k + ck] = acc;
                        }
                    }
                    let mut tc_sk = vec![c64::new(0.0, 0.0); mk * n1_b];
                    for mu in 0..mk {
                        let off = mu * n12;
                        for rb in 0..n1_b {
                            let mut acc = c64::new(0.0, 0.0);
                            for ck in 0..n1_k {
                                acc += c_tilde_k[(mu, ck)] * s_k_ref[off + rb * n1_k + ck];
                            }
                            tc_sk[mu * n1_b + rb] = acc;
                        }
                    }

                    let mut blk_sum = 0.0_f64;
                    // O_PQ and O_QP terms from the same 1D pole sums.
                    for mu in 0..mk {
                        for rb in 0..n1_b {
                            blk_sum += (o_pq[(rb, mu)] * tc_sk[mu * n1_b + rb]).re;
                        }
                    }
                    for nu in 0..mb {
                        for ck in 0..n1_k {
                            blk_sum += (o_qp[(nu, ck)] * tb_sb[nu * n1_k + ck]).re;
                        }
                    }

                    // O_QQ term via exact partial fractions over `(nu, mu)`.
                    let d_omega_c = c64::new(delta_omega, 0.0);
                    for nu in 0..mb {
                        for mu in 0..mk {
                            let oqq_val = o_qq[(nu, mu)];
                            if oqq_val.re == 0.0 && oqq_val.im == 0.0 {
                                continue;
                            }
                            let g_nm = if same_poles_and_omega && nu == mu {
                                let off = nu * n12;
                                let mut acc = c64::new(0.0, 0.0);
                                for rb in 0..n1_b {
                                    let bv = b_tilde_b[(rb, nu)];
                                    for ck in 0..n1_k {
                                        acc += bv
                                            * c_tilde_k[(mu, ck)]
                                            * s2_diag[off + rb * n1_k + ck];
                                    }
                                }
                                acc
                            } else {
                                let d_lam = poles_b[nu] - poles_k[mu] - d_omega_c;
                                if (d_lam.re * d_lam.re + d_lam.im * d_lam.im) > 1e-8 {
                                    let mut gb = c64::new(0.0, 0.0);
                                    for ck in 0..n1_k {
                                        gb += tb_sb[nu * n1_k + ck] * c_tilde_k[(mu, ck)];
                                    }
                                    let mut gk = c64::new(0.0, 0.0);
                                    for rb in 0..n1_b {
                                        gk += b_tilde_b[(rb, nu)] * tc_sk[mu * n1_b + rb];
                                    }
                                    (gb - gk) / d_lam
                                } else {
                                    // Rare near-degenerate shifted pole pair: direct exact sum.
                                    let mut acc = c64::new(0.0, 0.0);
                                    for &(eps_b_t, eps_k_t, rho) in &unclamped {
                                        let denom = (c64::new(eps_b_t, 0.0) - poles_b[nu])
                                            * (c64::new(eps_k_t, 0.0) - poles_k[mu]);
                                        let rw = match rho {
                                            HoleRhoBlock::Scalar(w) => {
                                                b_tilde_b[(0, nu)]
                                                    * c_tilde_k[(mu, 0)]
                                                    * c64::new(*w, 0.0)
                                            }
                                            HoleRhoBlock::Dense(mat) => {
                                                let mut rw = c64::new(0.0, 0.0);
                                                for rb in 0..n1_b {
                                                    let bv = b_tilde_b[(rb, nu)];
                                                    for ck in 0..n1_k {
                                                        let w = mat[(rb, ck)];
                                                        if w != 0.0 {
                                                            rw += bv
                                                                * c_tilde_k[(mu, ck)]
                                                                * c64::new(w, 0.0);
                                                        }
                                                    }
                                                }
                                                rw
                                            }
                                        };
                                        acc += rw / denom;
                                    }
                                    acc
                                }
                            };
                            blk_sum += (oqq_val * g_nm).re;
                        }
                    }

                    // Any entries clamped at `eps_max_b` or `eps_max_k`: evaluate CCSD block directly.
                    for &(eps_b_t, eps_k_t, rho) in &clamped {
                        let delta = Self::eval_ccsd_delta(blk, n1_b, n1_k, eps_b_t, eps_k_t)?;
                        match rho {
                            HoleRhoBlock::Scalar(w) => {
                                blk_sum += w * delta[(0, 0)];
                            }
                            HoleRhoBlock::Dense(mat) => {
                                for c in 0..n1_k {
                                    for r in 0..n1_b {
                                        let w = mat[(r, c)];
                                        if w != 0.0 {
                                            blk_sum += w * delta[(r, c)];
                                        }
                                    }
                                }
                            }
                        }
                    }

                    if !blk_sum.is_finite() {
                        return Err(format!(
                            "non-finite folded IP operator contraction in ({kap_b}, {kap_k})"
                        ));
                    }
                    total += blk_sum;
                }
                ProjectedIpOpBlock::Direct { .. } => {
                    for &(eps_bits, rho) in &eps_entries {
                        let eps_k_t = f64::from_bits(eps_bits);
                        let eps_b_t = eps_k_t + delta_omega;
                        if !eps_k_t.is_finite() || !eps_b_t.is_finite() {
                            return Err(format!(
                                "non-finite IP operator evaluation points eps_b={eps_b_t}, eps_k={eps_k_t}"
                            ));
                        }
                        match rho {
                            HoleRhoBlock::Scalar(w) => {
                                if *w != 0.0 {
                                    let delta = Self::eval_ccsd_delta(blk, 1, 1, eps_b_t, eps_k_t)?;
                                    total += w * delta[(0, 0)];
                                }
                            }
                            HoleRhoBlock::Dense(mat) => {
                                let delta = Self::eval_ccsd_delta(
                                    blk,
                                    mat.nrows(),
                                    mat.ncols(),
                                    eps_b_t,
                                    eps_k_t,
                                )?;
                                for c in 0..mat.ncols() {
                                    for r in 0..mat.nrows() {
                                        let w = mat[(r, c)];
                                        if w != 0.0 {
                                            total += w * delta[(r, c)];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if let Some((blk_cbs, blk_fno)) = self.cbs_blocks.get(&(kap_b, kap_k)) {
                if let Some(&(_, first_rho)) = eps_entries.first() {
                    let (n1_b, n1_k) = match first_rho {
                        HoleRhoBlock::Scalar(_) => (1, 1),
                        HoleRhoBlock::Dense(mat) => (mat.nrows(), mat.ncols()),
                    };
                    let cbs_sum = blk_cbs.contract_rho(&eps_entries, n1_b, n1_k, delta_omega)?
                        + blk_fno.contract_rho(&eps_entries, n1_b, n1_k, delta_omega)?;
                    if !cbs_sum.is_finite() {
                        return Err(format!(
                            "non-finite CBS IP operator contraction in ({kap_b}, {kap_k})"
                        ));
                    }
                    total += cbs_sum;
                }
            }
        }
        if !total.is_finite() {
            return Err("non-finite total folded IP operator response".to_string());
        }
        Ok(total)
    }

    /// Contract accumulated folded `L_{Q, b}^{(2p)}` transition densities (`Term 1: O_QP` and
    /// `Term 2: O_QQ^{IP}`) for all `(kap_b, kap_k)` pairs.
    pub(in crate::dcb) fn contract_hole_rho_2p(
        &self,
        hole_rho_2p: &BTreeMap<(i32, i32), HoleRho2pBlock>,
    ) -> Result<f64, String> {
        let mut total = 0.0_f64;
        for (&(kap_b, kap_k), rho) in hole_rho_2p {
            let Some(blk) = self.blocks.get(&(kap_b, kap_k)) else {
                continue;
            };
            match (blk, rho) {
                (ProjectedIpOpBlock::Zero, _) => {}
                (
                    ProjectedIpOpBlock::Spectral { o_qp, o_qq, .. },
                    HoleRho2pBlock::Spectral { rho_qp, rho_qq },
                ) => {
                    let (mb, n1_k) = (o_qp.nrows(), o_qp.ncols());
                    let mk = o_qq.ncols();
                    for c in 0..n1_k {
                        for nu in 0..mb {
                            total += (rho_qp[(nu, c)] * o_qp[(nu, c)]).re;
                        }
                    }
                    for mu in 0..mk {
                        for nu in 0..mb {
                            total += (rho_qq[(nu, mu)] * o_qq[(nu, mu)]).re;
                        }
                    }
                }
                (ProjectedIpOpBlock::Direct { tensor, .. }, HoleRho2pBlock::Direct { terms }) => {
                    for (hole_lift, l_q, r3_loc, r_q_opt) in terms {
                        let nb2 = l_q.len();
                        let nk1 = r3_loc.len();
                        let r3_col = Mat::from_fn(nk1, 1, |r, _| r3_loc[r]);
                        let op_r3 = matmul(&tensor.pair_one, &r3_col);
                        let mut acc = 0.0_f64;
                        for r in 0..nb2 {
                            acc += l_q[r] * op_r3[(r, 0)];
                        }
                        if let Some(r_q) = r_q_opt {
                            let r_col = Mat::from_fn(r_q.len(), 1, |r, _| r_q[r]);
                            let o_r = tensor.apply_pair_pair_mat(&r_col);
                            for r in 0..nb2 {
                                acc += l_q[r] * o_r[(r, 0)];
                            }
                        }
                        total += hole_lift * acc;
                    }
                }
                _ => {
                    return Err(format!(
                        "mismatched HoleRho2pBlock backend for ({kap_b}, {kap_k})"
                    ));
                }
            }
        }
        if !total.is_finite() {
            return Err("non-finite folded 2p IP operator contraction".to_string());
        }
        Ok(total)
    }

    /// For one `Spectral` `(kap_b, kap_k)` pair and unclamped `ek_list`, return `(o_qp, q_e)` where
    /// `q_e` (`mb x (ek_list.len() * n1_k)`) holds `O_QQ * (C_tilde_k[:, c] / (ek_list[slot] - poles_k))`.
    pub(in crate::dcb) fn eval_2p_ip_forward_qq_by_eps(
        &self,
        kap_b: i32,
        kap_k: i32,
        ek_list: &[f64],
    ) -> Option<(&Mat<c64>, Mat<c64>)> {
        let Some(ProjectedIpOpBlock::Spectral { poles_k, c_tilde_k, o_qp, o_qq, .. }) =
            self.blocks.get(&(kap_b, kap_k))
        else {
            return None;
        };
        let mb = o_qp.nrows();
        let n1_k = o_qp.ncols();
        if ek_list.is_empty() {
            return Some((o_qp, Mat::zeros(mb, 0)));
        }
        let mk = poles_k.len();
        let mut p_mat = Mat::<c64>::zeros(mk, ek_list.len() * n1_k);
        for (slot, &ek) in ek_list.iter().enumerate() {
            let ek_c = c64::new(ek, 0.0);
            let off = slot * n1_k;
            for mu in 0..mk {
                let inv = c64::new(1.0, 0.0) / (ek_c - poles_k[mu]);
                for c in 0..n1_k {
                    p_mat[(mu, off + c)] = c_tilde_k[(mu, c)] * inv;
                }
            }
        }
        let q_e = matmul_c64(o_qq, &p_mat);
        Some((o_qp, q_e))
    }

    /// Compute transposed `O_QP` and `O_QQ` action over rows
    /// `(l_tilde_b, eps_k_t, include_qq, hole_lift)` for one `Spectral` `(kap_b, kap_k)` pair.
    /// `include_qq` must be `true` iff both bra and ket triples are unclamped.
    pub(in crate::dcb) fn eval_2p_ip_transpose_1h_batch(
        &self,
        kap_b: i32,
        kap_k: i32,
        rows: &[(&[c64], f64, bool, f64)],
    ) -> Option<Vec<Vec<f64>>> {
        let Some(ProjectedIpOpBlock::Spectral {
            eps_max_k, poles_k, c_tilde_k, o_qp, o_qq, ..
        }) = self.blocks.get(&(kap_b, kap_k))
        else {
            return None;
        };
        if rows.is_empty() {
            return Some(Vec::new());
        }
        let mb = o_qp.nrows();
        let n1_k = o_qp.ncols();
        let mk = poles_k.len();
        let mut out: Vec<Vec<f64>> = vec![vec![0.0_f64; n1_k]; rows.len()];
        const CHUNK: usize = 256;
        for start in (0..rows.len()).step_by(CHUNK) {
            let end = (start + CHUNK).min(rows.len());
            let k = end - start;
            let mut l_mat = Mat::<c64>::zeros(k, mb);
            let mut qq_pos: Vec<(usize, &[c64], f64, f64)> = Vec::new();
            for j in 0..k {
                let (lt, ek, include_qq, hole_lift) = rows[start + j];
                let hc = c64::new(hole_lift, 0.0);
                for (nu, &v) in lt.iter().enumerate().take(mb) {
                    l_mat[(j, nu)] = hc * v;
                }
                if include_qq && ek <= *eps_max_k {
                    qq_pos.push((j, lt, ek, hole_lift));
                }
            }
            let qp = matmul_c64(&l_mat, o_qp);
            for j in 0..k {
                let dst = &mut out[start + j];
                for (c, d) in dst.iter_mut().enumerate().take(n1_k) {
                    *d += qp[(j, c)].re;
                }
            }
            if !qq_pos.is_empty() {
                let k_qq = qq_pos.len();
                let mut l_qq = Mat::<c64>::zeros(k_qq, mb);
                for (q, &(_, lt, _, hole_lift)) in qq_pos.iter().enumerate() {
                    let hc = c64::new(hole_lift, 0.0);
                    for (nu, &v) in lt.iter().enumerate().take(mb) {
                        l_qq[(q, nu)] = hc * v;
                    }
                }
                let mut u = matmul_c64(&l_qq, o_qq);
                for (q, &(_, _, ek, _)) in qq_pos.iter().enumerate() {
                    let ek_c = c64::new(ek, 0.0);
                    for mu in 0..mk {
                        u[(q, mu)] /= ek_c - poles_k[mu];
                    }
                }
                let qq = matmul_c64(&u, c_tilde_k);
                for (q, &(j, _, _, _)) in qq_pos.iter().enumerate() {
                    let dst = &mut out[start + j];
                    for (c, d) in dst.iter_mut().enumerate().take(n1_k) {
                        *d += qq[(q, c)].re;
                    }
                }
            }
        }
        Some(out)
    }

    /// Accumulate `Direct` forward `hole_lift * (O_QP * r3_k + O_QQ * r_q_opt)` into `w_q_b`.
    pub(in crate::dcb) fn add_2p_ip_direct_forward(
        &self,
        kap_b: i32,
        kap_k: i32,
        r3_k: &[f64],
        r_q_opt: Option<&[f64]>,
        hole_lift: f64,
        w_q_b: &mut [f64],
    ) {
        let Some(ProjectedIpOpBlock::Direct { tensor, .. }) = self.blocks.get(&(kap_b, kap_k))
        else {
            return;
        };
        let r3_col = Mat::from_fn(r3_k.len(), 1, |r, _| r3_k[r]);
        let op_r3 = matmul(&tensor.pair_one, &r3_col);
        for (r, dst) in w_q_b.iter_mut().enumerate() {
            *dst += hole_lift * op_r3[(r, 0)];
        }
        if let Some(r_q) = r_q_opt {
            let r_col = Mat::from_fn(r_q.len(), 1, |r, _| r_q[r]);
            let o_r = tensor.apply_pair_pair_mat(&r_col);
            for (r, dst) in w_q_b.iter_mut().enumerate() {
                *dst += hole_lift * o_r[(r, 0)];
            }
        }
    }

    /// Accumulate `Direct` transpose `hole_lift * O_QP^T * l_q_b` into `out3_k` and optionally
    /// `hole_lift * O_QQ^T * l_q_b` into `w_q_k`.
    pub(in crate::dcb) fn add_2p_ip_direct_transpose(
        &self,
        kap_b: i32,
        kap_k: i32,
        l_q_b: &[f64],
        hole_lift: f64,
        out3_k: &mut [f64],
        w_q_k: Option<&mut [f64]>,
    ) {
        let Some(ProjectedIpOpBlock::Direct { tensor, .. }) = self.blocks.get(&(kap_b, kap_k))
        else {
            return;
        };
        let l_col = Mat::from_fn(l_q_b.len(), 1, |r, _| l_q_b[r]);
        let p_t = matmul_tr_a(&tensor.pair_one, &l_col);
        for (c, dst) in out3_k.iter_mut().enumerate() {
            *dst += hole_lift * p_t[(c, 0)];
        }
        if let Some(wk) = w_q_k {
            let ot_l = tensor.apply_pair_pair_transpose_mat(&l_col);
            for (c, dst) in wk.iter_mut().enumerate() {
                *dst += hole_lift * ot_l[(c, 0)];
            }
        }
    }
}
