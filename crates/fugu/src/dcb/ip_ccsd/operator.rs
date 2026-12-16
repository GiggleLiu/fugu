//! Reduced fixed-amplitude one-body tensor operators `P_IP exp(-T) O^(K) exp(T) P_IP`
//! between spherical `IP-EOM-CCSD` (`1h + 2h1p`) channels, plus their spectral/Arnoldi projection
//! onto `IpHoleSelfEnergy` for folded `DEA-EOM-CCSD(4p2h)` observables.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use colmat::{c64, Mat};

use super::{
    direct_ip_resolvent_left, direct_ip_resolvent_right, phase, IpHoleKernel, IpHoleSelfEnergy,
    PairState, Recoupling, Vertices,
};
use crate::angular::wigner6j;
use crate::dcb::all_order::{CcsdCore, CoulombSpace};
use crate::dcb::bspline::{j_from_kappa, l_from_kappa};
use crate::dcb::cc::tensor::{hat, lift, pair_norm, triangle};
use crate::dcb::fno::CoreHoleMp2CbsRemainder;
use crate::linalg::{matmul, matmul_c64, matmul_tr_a};

/// The two ordered hole legs of an antisymmetric two-hole pair `(i <= j)_K`.
/// The first orbital is active; for equal holes both contributions coincide.
fn hole_legs(cs: &CoulombSpace, s: PairState) -> impl Iterator<Item = (usize, usize, f64)> {
    let norm = 1.0 / pair_norm(s.i, s.j);
    let swap = -phase(cs.orbs[s.i].j + cs.orbs[s.j].j - s.pair as f64);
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

fn ip_groups(cs: &CoulombSpace, pairs: &[PairState], local: &[usize]) -> IpGroups {
    let mut groups = BTreeMap::<_, BTreeMap<_, Vec<IpLeg>>>::new();
    for (index, &s) in pairs.iter().enumerate() {
        let mut add = |spec, orb: usize, weight| {
            let axis = IpAxis { kappa: cs.orbs[orb].kappa, pair: s.pair };
            groups.entry(spec).or_default().entry(axis).or_default().push(IpLeg {
                index,
                radial: local[orb],
                weight,
            });
        };
        add(IpSpectators::Particle { i: s.i, j: s.j, pair: s.pair }, s.p, 1.0);
        for (active, other, w) in hole_legs(cs, s) {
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
    fn new(
        cs: &CoulombSpace,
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
                (-phase(jo - ji + rank) * f, &cs.core_by_kap)
            }
            IpGeometry::Particle { pair } => {
                let p = pair as f64;
                // Active particle is SECOND in `(P, p)_J`; swap on both sides before active-first lift.
                let swaps = phase(p + jo - bo + p + ji - ki);
                (swaps * lift(jo, ji, p, bo, ki, rank), &cs.virt_by_kap)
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
}

impl IpTensor {
    #[cfg(test)]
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
            cs,
            cc,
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

    #[cfg(not(test))]
    #[allow(clippy::too_many_arguments)]
    pub(in crate::dcb::ip_ccsd) fn new(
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
            cs,
            cc,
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

    #[allow(clippy::too_many_arguments)]
    fn new_inner(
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
                #[cfg(test)]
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
            let (jx, jp, p_j) = (cs.orbs[x_spec].j, cs.orbs[s.p].j, s.pair as f64);
            let mut val = 0.0;
            for (h_act, spec, w) in hole_legs(cs, s) {
                if spec != x_spec {
                    continue;
                }
                let jh = cs.orbs[h_act].j;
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
            phase(jb - jk)
                * create_2h1p(jk, s, x, &|p, h| phase(cs.orbs[p].j - cs.orbs[h].j) * z[(h, p)])
        });

        // 3. `2h1p' <- 1h`: disconnected `drive[(p, h)]` with spectator `x_ket`, plus connected
        //    `[z_1, T_2]` replacing open hole `x_ket` by virtual `e` in `virt_by_kap[bra_kap]`.
        let mut pair_one = Mat::from_fn(nb2, nk1, |r, c| {
            create_2h1p(jb, bra_pairs[r], ket_singles[c], &|p, h| drive[(p, h)])
        });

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

        // 4. `2h1p' <- 2h1p`: spectator-panel blocks.
        let mut local = vec![0usize; cs.orbs.len()];
        for ids in cs.core_by_kap.values().chain(cs.virt_by_kap.values()) {
            for (pos, &id) in ids.iter().enumerate() {
                local[id] = pos;
            }
        }
        let bra_g = ip_groups(cs, bra_pairs, &local);
        let ket_g = ip_groups(cs, ket_pairs, &local);
        let mut blocks: BTreeMap<(IpGeometry, IpAxis, IpAxis), IpPairBlock> = BTreeMap::new();
        for (spec, b_axes) in &bra_g {
            let Some(k_axes) = ket_g.get(spec) else {
                continue;
            };
            let shape = match *spec {
                IpSpectators::Hole { other, particle } => IpGeometry::Hole {
                    other_kap: cs.orbs[other].kappa,
                    particle_kap: cs.orbs[particle].kappa,
                },
                IpSpectators::Particle { pair, .. } => IpGeometry::Particle { pair },
            };
            for (&ba, b_col) in b_axes {
                for (&ka, k_col) in k_axes {
                    let key = (shape, ba, ka);
                    if let Some(blk) = blocks.get_mut(&key) {
                        blk.columns.push((b_col.clone(), k_col.clone()));
                    } else if let Some(mut blk) =
                        IpPairBlock::new(cs, z, (jb, jk), shape, k, ba, ka)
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
            #[cfg(test)]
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

/// Pre-projected `1h <-> 2h1p <-> 1h` effective hole operator response for a single rank-`K`
/// operator `O^(K)` across all active core `kappa` channels.
pub(crate) struct DressedIpOperator {
    blocks: BTreeMap<(i32, i32), ProjectedIpOpBlock>,
    /// Diagonal `1h-1h` CBS hole operator weights (`(kap, r) -> (n, one_one[(r, r)])`) for even
    /// operators when `CoreHoleMp2CbsRemainder` is active, preserving the exact `O = J` Ward identity.
    cbs_diag: BTreeMap<i32, Vec<(usize, f64)>>,
    cbs_rem: Option<CoreHoleMp2CbsRemainder>,
}

fn mat_f64_to_c64(m: &Mat<f64>) -> Mat<c64> {
    Mat::from_fn(m.nrows(), m.ncols(), |r, c| c64::new(m[(r, c)], 0.0))
}

impl DressedIpOperator {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build(
        cs: &CoulombSpace,
        cc: &CcsdCore,
        ip_tables: &BTreeMap<i32, IpHoleSelfEnergy>,
        cbs_rem: Option<&CoreHoleMp2CbsRemainder>,
        rank: usize,
        parity: u8,
        z: &Mat<f64>,
        drive: &Mat<f64>,
    ) -> Self {
        let mut blocks = BTreeMap::new();
        let mut cbs_diag = BTreeMap::new();
        let op_par = usize::from(parity);
        let k = rank as f64;

        for (&kap_b, tbl_b) in ip_tables {
            let (jb, lb) = (j_from_kappa(kap_b), l_from_kappa(kap_b));
            if cbs_rem.is_some() && op_par == 0 && triangle(jb, jb, k) {
                let diag: Vec<(usize, f64)> = tbl_b
                    .singles
                    .iter()
                    .map(|&cid| (cs.orbs[cid].n, -phase(k) * z[(cid, cid)]))
                    .collect();
                cbs_diag.insert(kap_b, diag);
            }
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
            }
        }

        Self { blocks, cbs_diag, cbs_rem: cbs_rem.cloned() }
    }

    /// Evaluate the `n1_b x n1_k` folded `1h <-> 2h1p <-> 1h` effective operator response
    fn cbs_overlap_two_energy(
        rem: &CoreHoleMp2CbsRemainder,
        key: (usize, i32),
        eb: f64,
        ek: f64,
    ) -> f64 {
        let diff = eb - ek;
        if diff.abs() > 1e-5 {
            let (sb, _) = rem.shift_and_overlap_2h1p_au(key, eb);
            let (sk, _) = rem.shift_and_overlap_2h1p_au(key, ek);
            -(sb - sk) / diff
        } else {
            let (_, dsb) = rem.shift_and_overlap_2h1p_au(key, eb);
            let (_, dsk) = rem.shift_and_overlap_2h1p_au(key, ek);
            0.5 * (dsb + dsk)
        }
    }

    /// `Delta O_IP(kap_b, kap_k; eps_b_t, eps_k_t)` at bra/ket spectator energies `(eps_b_t, eps_k_t)`.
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
        let mut out = match blk {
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

        if kap_b == kap_k {
            if let (Some(rem), Some(diag)) = (&self.cbs_rem, self.cbs_diag.get(&kap_b)) {
                let include_qq = match blk {
                    ProjectedIpOpBlock::Spectral { eps_max_b, eps_max_k, .. }
                    | ProjectedIpOpBlock::Direct { eps_max_b, eps_max_k, .. } => {
                        eps_b_t <= *eps_max_b && eps_k_t <= *eps_max_k
                    }
                    ProjectedIpOpBlock::Zero => true,
                };
                if include_qq {
                    for (r, &(n_orb, o11)) in diag.iter().enumerate() {
                        if r < n1_b && r < n1_k {
                            out[(r, r)] +=
                                Self::cbs_overlap_two_energy(rem, (n_orb, kap_b), eps_b_t, eps_k_t)
                                    * o11;
                        }
                    }
                }
            }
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

    /// Contract a full map of per-`(kap_b, kap_k)` -> `eps_k_bits -> HoleRhoBlock` hole transition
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

                    // Any entries clamped at `eps_max_b` or `eps_max_k`: evaluate directly.
                    for &(eps_b_t, eps_k_t, rho) in &clamped {
                        let delta = self.eval_delta(kap_b, kap_k, n1_b, n1_k, eps_b_t, eps_k_t)?;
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

                    if kap_b == kap_k {
                        if let (Some(rem), Some(diag)) = (&self.cbs_rem, self.cbs_diag.get(&kap_b))
                        {
                            for &(eps_b_t, eps_k_t, rho) in &unclamped {
                                let eb_c = eps_b_t.min(*eps_max_b);
                                let ek_c = eps_k_t.min(*eps_max_k);
                                match rho {
                                    HoleRhoBlock::Scalar(w) => {
                                        if *w != 0.0 && !diag.is_empty() {
                                            let (n_orb, o11) = diag[0];
                                            total +=
                                                w * Self::cbs_overlap_two_energy(
                                                    rem,
                                                    (n_orb, kap_b),
                                                    eb_c,
                                                    ek_c,
                                                ) * o11;
                                        }
                                    }
                                    HoleRhoBlock::Dense(mat) => {
                                        for (r, &(n_orb, o11)) in diag.iter().enumerate() {
                                            if r < mat.nrows() && r < mat.ncols() {
                                                let w = mat[(r, r)];
                                                if w != 0.0 {
                                                    total +=
                                                        w * Self::cbs_overlap_two_energy(
                                                            rem,
                                                            (n_orb, kap_b),
                                                            eb_c,
                                                            ek_c,
                                                        ) * o11;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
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
                                    let delta =
                                        self.eval_delta(kap_b, kap_k, 1, 1, eps_b_t, eps_k_t)?;
                                    total += w * delta[(0, 0)];
                                }
                            }
                            HoleRhoBlock::Dense(mat) => {
                                let delta = self.eval_delta(
                                    kap_b,
                                    kap_k,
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
        }
        if !total.is_finite() {
            return Err("non-finite total folded IP operator response".to_string());
        }
        Ok(total)
    }
}
