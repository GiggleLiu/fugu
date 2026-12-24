//! Exact spherical `J`-coupled `EA-EOM-CCSD(T)(a)*` triples with zero persistent `3p2h`/`3p3h` RAM.
//!
//! Computes all three connected attachment triples terms (`star`, `ground_direct`, `ground_relax`)
//! directly in antisymmetrized `J`-coupled form using BLAS GEMMs and cyclic Racah recoupling
//! (`c_cyc1`). Reproduces the exact determinant and magnetic-substate oracles across pure Coulomb,
//! Breit, relativistic Shabaev nuclear recoil, and QED Hamiltonians.

use std::collections::BTreeMap;
use std::sync::Arc;

use anyhow::{ensure, Result};
use colmat::Mat;
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

use crate::angular::{hat, phase_f, wigner6j};
use crate::dcb::all_order::{CoulombSpace, T1CoulombFactors};
use crate::dcb::bspline::{j_from_kappa, l_from_kappa};
use crate::dcb::cc::ea::{EaHProduct, EaHRows, EaHamiltonian, EaRoot};
use crate::dcb::cc::hbar::RadialHBar;
use crate::dcb::cc::sector_2p2h::Sector;
use crate::dcb::cc::solver;
use crate::dcb::cc::tensor::pair_norm;

use super::{spin_orbitals, EaTriples};

/// Exact cyclic recoupling `<((j1 j2) J12, j3) J | ((j2 j3) J23, j1) J>`.
#[inline]
pub(in crate::dcb::cc) fn c_cyc1(j1: f64, j2: f64, j3: f64, j12: f64, j23: f64, j_tot: f64) -> f64 {
    let w6 = wigner6j(j1, j2, j12, j3, j_tot, j23);
    if w6 == 0.0 {
        return 0.0;
    }
    phase_f(2.0 * j1 + j2 + j3 + j23) * hat(j12) * hat(j23) * w6
}

/// Antisymmetrized pair block map keyed by `(j_p, ikm, ikn, iks)` -> `Mat(nm * nn, ns)`.
pub(in crate::dcb::cc) type VppMap = BTreeMap<(usize, usize, usize, usize), Mat<f64>>;

/// Pair-coupled 2-body tensor `A_J[(ih1, ih2, j_pair, ik1, ik2)]` -> `Mat(n1, n2)`.
pub(in crate::dcb::cc) type PairMatMap = BTreeMap<(usize, usize, usize, usize, usize), Mat<f64>>;

/// One-body-fixed pair tensor `A_J[(ih1, ih2, j_h, ikm, ic)]` -> `Vec<f64>(nm)`.
pub(in crate::dcb::cc) type HcVecMap = BTreeMap<(usize, usize, usize, usize, usize), Vec<f64>>;

/// Valence-fixed pair tensor `A_J[(ib, j2, ik1, ik2)]` -> `Mat(n1, n2)`.
pub(in crate::dcb::cc) type ValPairMap = BTreeMap<(usize, usize, usize, usize), Mat<f64>>;

/// Valence-fixed vector map `A_J[(ia, j2, ikm, ic)]` -> `Vec<f64>(nm)`.
pub(in crate::dcb::cc) type ValHcVecMap = BTreeMap<(usize, usize, usize, usize), Vec<f64>>;

/// Pre-contracted core direct-triples tensor `(G_oovv . T_3^(2))` keyed by
/// `(ih3, j_p, ikm, ikn, ikv)` with `ikm <= ikn` -> `Vec<f64>(nm * nn * nv)`.
pub(super) type DirectValMap = BTreeMap<(usize, usize, usize, usize, usize), Vec<f64>>;

/// Flat dense lookup table for `Vpp` keyed by `(j_p, ikm, ikn, iks)` -> `Mat(nm * nn, ns)`.
pub(in crate::dcb::cc) struct FlatVpp {
    j_len: usize,
    n_kap: usize,
    data: Vec<Option<Mat<f64>>>,
}

impl FlatVpp {
    pub(in crate::dcb::cc) fn from_map(map: VppMap, j_pair_max: usize, n_kap: usize) -> Self {
        let j_len = j_pair_max + 1;
        let total = j_len * n_kap * n_kap * n_kap;
        let mut data: Vec<Option<Mat<f64>>> = (0..total).map(|_| None).collect();
        for ((j_p, ikm, ikn, iks), mat) in map {
            let idx = ((j_p * n_kap + ikm) * n_kap + ikn) * n_kap + iks;
            data[idx] = Some(mat);
        }
        Self { j_len, n_kap, data }
    }

    #[inline]
    pub(in crate::dcb::cc) fn get(
        &self,
        j_p: usize,
        ikm: usize,
        ikn: usize,
        iks: usize,
    ) -> Option<&Mat<f64>> {
        if j_p >= self.j_len {
            return None;
        }
        let idx = ((j_p * self.n_kap + ikm) * self.n_kap + ikn) * self.n_kap + iks;
        self.data[idx].as_ref()
    }
}

/// Flat dense lookup table for pair-coupled 2-body tensors keyed by `(ih1, ih2, j_pair, ik1, ik2)`.
pub(in crate::dcb::cc) struct FlatPairMat {
    nc: usize,
    j_len: usize,
    n_kap: usize,
    data: Vec<Option<Mat<f64>>>,
}

impl FlatPairMat {
    pub(in crate::dcb::cc) fn from_map(
        map: PairMatMap,
        nc: usize,
        j_pair_max: usize,
        n_kap: usize,
    ) -> Self {
        let j_len = j_pair_max + 1;
        let total = nc * nc * j_len * n_kap * n_kap;
        let mut data: Vec<Option<Mat<f64>>> = (0..total).map(|_| None).collect();
        for ((ih1, ih2, j_p, ik1, ik2), mat) in map {
            let idx = (((ih1 * nc + ih2) * j_len + j_p) * n_kap + ik1) * n_kap + ik2;
            data[idx] = Some(mat);
        }
        Self { nc, j_len, n_kap, data }
    }

    #[inline]
    pub(in crate::dcb::cc) fn get(
        &self,
        ih1: usize,
        ih2: usize,
        j_p: usize,
        ik1: usize,
        ik2: usize,
    ) -> Option<&Mat<f64>> {
        if ih1 >= self.nc || ih2 >= self.nc || j_p >= self.j_len {
            return None;
        }
        let idx =
            (((ih1 * self.nc + ih2) * self.j_len + j_p) * self.n_kap + ik1) * self.n_kap + ik2;
        self.data[idx].as_ref()
    }
}

/// Flat dense lookup table for one-body-fixed pair tensors keyed by `(ih1, ih2, j_h, ikm, ic)`.
pub(in crate::dcb::cc) struct FlatHcVec {
    nc: usize,
    j_len: usize,
    n_kap: usize,
    data: Vec<Option<Vec<f64>>>,
}

impl FlatHcVec {
    pub(in crate::dcb::cc) fn from_map(
        map: HcVecMap,
        nc: usize,
        j_pair_max: usize,
        n_kap: usize,
    ) -> Self {
        let j_len = j_pair_max + 1;
        let total = nc * nc * j_len * n_kap * nc;
        let mut data: Vec<Option<Vec<f64>>> = (0..total).map(|_| None).collect();
        for ((ih1, ih2, j_h, ikm, ic), vec) in map {
            let idx = (((ih1 * nc + ih2) * j_len + j_h) * n_kap + ikm) * nc + ic;
            data[idx] = Some(vec);
        }
        Self { nc, j_len, n_kap, data }
    }

    #[inline]
    pub(in crate::dcb::cc) fn get(
        &self,
        ih1: usize,
        ih2: usize,
        j_h: usize,
        ikm: usize,
        ic: usize,
    ) -> Option<&[f64]> {
        if ih1 >= self.nc || ih2 >= self.nc || j_h >= self.j_len || ic >= self.nc {
            return None;
        }
        let idx = (((ih1 * self.nc + ih2) * self.j_len + j_h) * self.n_kap + ikm) * self.nc + ic;
        self.data[idx].as_deref()
    }
}

/// Flat dense 3-particle block table keyed by `(ikm, ikn, j_p, ikr)` with `O(nnz)` iteration.
pub(super) struct FlatTripleBlocks {
    j_len: usize,
    n_kap: usize,
    data: Vec<Option<Vec<f64>>>,
    active: Vec<(usize, usize, usize, usize, usize)>, // (slot, ikm, ikn, j_p, ikr)
}

impl FlatTripleBlocks {
    pub(super) fn new(n_kap: usize, j_pair_max: usize) -> Self {
        let j_len = j_pair_max + 1;
        let total = n_kap * n_kap * j_len * n_kap;
        Self { j_len, n_kap, data: (0..total).map(|_| None).collect(), active: Vec::new() }
    }

    #[inline]
    fn slot(&self, ikm: usize, ikn: usize, j_p: usize, ikr: usize) -> usize {
        ((ikm * self.n_kap + ikn) * self.j_len + j_p) * self.n_kap + ikr
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.active.is_empty()
    }

    #[inline]
    pub(super) fn get(&self, ikm: usize, ikn: usize, j_p: usize, ikr: usize) -> Option<&[f64]> {
        if j_p >= self.j_len {
            return None;
        }
        self.data[self.slot(ikm, ikn, j_p, ikr)].as_deref()
    }

    #[inline]
    pub(super) fn entry_mut(
        &mut self,
        ikm: usize,
        ikn: usize,
        j_p: usize,
        ikr: usize,
        len: usize,
    ) -> &mut [f64] {
        let s = self.slot(ikm, ikn, j_p, ikr);
        if self.data[s].is_none() {
            self.data[s] = Some(vec![0.0; len]);
            self.active.push((s, ikm, ikn, j_p, ikr));
        }
        self.data[s].as_mut().unwrap()
    }

    #[inline]
    pub(super) fn insert(&mut self, ikm: usize, ikn: usize, j_p: usize, ikr: usize, val: Vec<f64>) {
        let s = self.slot(ikm, ikn, j_p, ikr);
        if self.data[s].is_none() {
            self.active.push((s, ikm, ikn, j_p, ikr));
        }
        self.data[s] = Some(val);
    }

    #[inline]
    pub(super) fn iter(&self) -> impl Iterator<Item = (usize, usize, usize, usize, &[f64])> + '_ {
        self.active
            .iter()
            .map(|&(s, ikm, ikn, j_p, ikr)| (ikm, ikn, j_p, ikr, self.data[s].as_deref().unwrap()))
    }
}

/// Packed `J`-coupled core tensors reused across all EA valence channels of one `RadialHBar`.
pub(super) struct EaCoreTriples {
    pub(super) kappas: Vec<i32>,
    pub(super) j_pair_max: usize,
    pub(super) kap_energies: Vec<Vec<f64>>,
    pub(super) kap_orbs: Vec<Vec<usize>>,
    pub(super) core_pos: Vec<usize>,
    /// Un-normalized antisymmetrized `T2_J(s, r; a, b)` for `ia, ib`.
    pub(super) t2_j: FlatPairMat,
    /// Un-normalized antisymmetrized `g_oovv_J(m, n; a, b)` for `ia, ib`.
    pub(super) oovv_j: FlatPairMat,
    /// Dressed `g_ov_vv_J(m, n; s, a)` for `L1` and `down * R2`.
    pub(super) down_pp_a: Vec<FlatVpp>,
    /// Dressed `g_hh_vo_J(m, c; a, b)` for `L2` and `down * R2`.
    pub(super) down_hc_ab: FlatHcVec,
    /// Dressed `W_vv_ov_J(m, n; s, a)` for `D1`.
    pub(super) up_pp_a: Vec<FlatVpp>,
    /// Dressed `W_ov_hh_J(m, c; a, b)` for `D2`.
    pub(super) up_hc_ab: FlatHcVec,
    /// Prepacked `T1`-dressed `b_vv[ch][ik1 * n_kap + ik2]` for `W_vvvv R1`.
    pub(super) b_vv_t1: Vec<Vec<Option<Mat<f64>>>>,
    /// Scalar `0+` ground-state triples relaxation amplitude `dT`, its disconnected
    /// energy shift `⟨0|H̄ dT|0⟩`, and pre-contracted `oovv * T3^(2)` tensors.
    pub(super) dt: Vec<f64>,
    pub(super) core_energy_relax: f64,
    pub(super) y1_core: Vec<f64>,
    pub(super) y2_core: DirectValMap,
    pub(super) has_core_triples: bool,
}

#[inline]
pub(in crate::dcb::cc) fn unnorm_t2(
    h: &RadialHBar<'_>,
    j: usize,
    s: usize,
    r: usize,
    a: usize,
    b: usize,
) -> f64 {
    let v = h.ladders.t2(j, s, r, a, b);
    if v == 0.0 {
        0.0
    } else {
        v / (pair_norm(s, r) * pair_norm(a, b))
    }
}

/// Extract un-normalized antisymmetrized `g_oovv_J(a, b; m, n)` from `Ladders`.
pub(in crate::dcb::cc) fn unnorm_oovv(
    h: &RadialHBar<'_>,
    j: usize,
    a: usize,
    b: usize,
    m: usize,
    n: usize,
) -> f64 {
    let v = h.ladders.oovv(j, a, b, m, n);
    if v == 0.0 {
        0.0
    } else {
        v / (pair_norm(a, b) * pair_norm(m, n))
    }
}

/// Extract un-normalized antisymmetrized bare `X_tilde_J(p, q; r, s)` from `h`.
pub(super) fn unnorm_bare(
    h: &RadialHBar<'_>,
    j: usize,
    p: usize,
    q: usize,
    r: usize,
    s: usize,
) -> f64 {
    let v = super::moments::bare(h, j, [p, q, r, s]);
    if v == 0.0 {
        0.0
    } else {
        v / (pair_norm(p, q) * pair_norm(r, s))
    }
}

/// Extract un-normalized `g_ov_vv_J(m, n; s, a)` = `<a s || g || m n>` (lowering block `<ov|g|vv>`).
pub(in crate::dcb::cc) fn unnorm_down_pp(
    h: &RadialHBar<'_>,
    j: usize,
    m: usize,
    n: usize,
    s: usize,
    a: usize,
) -> f64 {
    let cs = h.cs;
    let (om, on, os, oa) = (&cs.orbs[m], &cs.orbs[n], &cs.orbs[s], &cs.orbs[a]);
    let jf = j as f64;
    if !(om.l + on.l + os.l + oa.l).is_multiple_of(2)
        || jf < (om.j - on.j).abs() - 1.0e-9
        || jf > om.j + on.j + 1.0e-9
        || jf < (oa.j - os.j).abs() - 1.0e-9
        || jf > oa.j + os.j + 1.0e-9
    {
        return 0.0;
    }
    let (p, q, sw) = if m <= n { (m, n, 1.0) } else { (n, m, -phase_f(om.j + on.j - jf)) };
    if p == q && !j.is_multiple_of(2) {
        return 0.0;
    }
    let g = if j > cs.k_max { h.ladders.g(j, a, s, p, q) } else { h.mixed.g_ov_vv(j, a, s, p, q) };
    if g == 0.0 {
        0.0
    } else {
        sw * (-phase_f(os.j + oa.j - jf)) * g / pair_norm(p, q)
    }
}

/// Extract un-normalized `g_hh_vo_J(m, c; a, b)` = `<a b || g || m c>` (lowering block `<hh|g|vo>`).
pub(in crate::dcb::cc) fn unnorm_down_hc(
    h: &RadialHBar<'_>,
    j: usize,
    m: usize,
    c: usize,
    a: usize,
    b: usize,
) -> f64 {
    let cs = h.cs;
    let (om, oc, oa, ob) = (&cs.orbs[m], &cs.orbs[c], &cs.orbs[a], &cs.orbs[b]);
    let jf = j as f64;
    if !(om.l + oc.l + oa.l + ob.l).is_multiple_of(2)
        || jf < (oa.j - ob.j).abs() - 1.0e-9
        || jf > oa.j + ob.j + 1.0e-9
        || jf < (oc.j - om.j).abs() - 1.0e-9
        || jf > oc.j + om.j + 1.0e-9
    {
        return 0.0;
    }
    let (h0, h1, sw) = if a <= b { (a, b, 1.0) } else { (b, a, -phase_f(oa.j + ob.j - jf)) };
    if h0 == h1 && !j.is_multiple_of(2) {
        return 0.0;
    }
    let g =
        if j > cs.k_max { h.ladders.g(j, h0, h1, m, c) } else { h.mixed.g_hh_vo(j, h0, h1, m, c) };
    if g == 0.0 {
        0.0
    } else {
        sw * g / pair_norm(h0, h1)
    }
}

/// Extract un-normalized dressed `W_vv_ov_J(m, n; s, a)` = `<m n || W || s a>`.
pub(super) fn unnorm_up_pp(
    h: &RadialHBar<'_>,
    j: usize,
    m: usize,
    n: usize,
    s: usize,
    a: usize,
) -> f64 {
    let cs = h.cs;
    let (om, on, os, oa) = (&cs.orbs[m], &cs.orbs[n], &cs.orbs[s], &cs.orbs[a]);
    let jf = j as f64;
    if !(om.l + on.l + os.l + oa.l).is_multiple_of(2)
        || jf < (om.j - on.j).abs() - 1.0e-9
        || jf > om.j + on.j + 1.0e-9
        || jf < (os.j - oa.j).abs() - 1.0e-9
        || jf > os.j + oa.j + 1.0e-9
    {
        return 0.0;
    }
    let (p, q, sw) = if m <= n { (m, n, 1.0) } else { (n, m, -phase_f(om.j + on.j - jf)) };
    if p == q && !j.is_multiple_of(2) {
        return 0.0;
    }
    let w = if j <= cs.k_max {
        h.mixed.attachment(j, p, q, a, s).0 * (-phase_f(os.j + oa.j - jf))
    } else {
        h.ladders.g(j, p, q, s, a)
    };
    if w == 0.0 {
        0.0
    } else {
        sw * w / pair_norm(p, q)
    }
}

/// Extract un-normalized dressed `W_ov_hh_J(m, c; a, b)` = `<m c || W || a b>`.
pub(super) fn unnorm_up_hc(
    h: &RadialHBar<'_>,
    j: usize,
    m: usize,
    c: usize,
    a: usize,
    b: usize,
) -> f64 {
    let cs = h.cs;
    let (om, oc, oa, ob) = (&cs.orbs[m], &cs.orbs[c], &cs.orbs[a], &cs.orbs[b]);
    let jf = j as f64;
    if !(om.l + oc.l + oa.l + ob.l).is_multiple_of(2)
        || jf < (oa.j - ob.j).abs() - 1.0e-9
        || jf > oa.j + ob.j + 1.0e-9
        || jf < (om.j - oc.j).abs() - 1.0e-9
        || jf > om.j + oc.j + 1.0e-9
    {
        return 0.0;
    }
    let (h0, h1, sw) = if a <= b { (a, b, 1.0) } else { (b, a, -phase_f(oa.j + ob.j - jf)) };
    if h0 == h1 && !j.is_multiple_of(2) {
        return 0.0;
    }
    let w = if j <= cs.k_max {
        h.mixed.excite_holes(j, m, c, h0, h1)
    } else {
        h.ladders.g(j, m, c, h0, h1)
    };
    if w == 0.0 {
        0.0
    } else {
        sw * w / pair_norm(h0, h1)
    }
}

/// Extract un-normalized dressed `W_vv_vv` or `W_ov_ov` via `Ladders::g`.
pub(in crate::dcb::cc) fn unnorm_g(
    h: &RadialHBar<'_>,
    j: usize,
    p: usize,
    q: usize,
    r: usize,
    s: usize,
) -> f64 {
    let v = h.ladders.g(j, p, q, r, s);
    if v == 0.0 {
        0.0
    } else {
        v / (pair_norm(p, q) * pair_norm(r, s))
    }
}

/// Prepack virtual-virtual `b_factor` matrices `[ch][ik1 * n_kap + ik2]` of shape `(n1 * n2) x rk`.
pub(in crate::dcb::cc) fn prepack_b_vv(
    cs: &CoulombSpace,
    t1_dressed: Option<&T1CoulombFactors>,
    kappas: &[i32],
) -> Vec<Vec<Option<Mat<f64>>>> {
    let n_kap = kappas.len();
    let n_ch = 2 * (cs.max_coulomb_multipole() + 1);
    let build = |ch: usize| {
        let rk = cs.rank_ch(ch);
        let mut out: Vec<Option<Mat<f64>>> = vec![None; n_kap * n_kap];
        if rk == 0 {
            return out;
        }
        for (ik1, &k1) in kappas.iter().enumerate() {
            let v1 = &cs.virt_by_kap[&k1];
            let n1 = v1.len();
            for (ik2, &k2) in kappas.iter().enumerate() {
                let v2 = &cs.virt_by_kap[&k2];
                if cs.pair_channel(ch / 2, v1[0], v2[0]) != ch
                    || !cs.pair_multipoles(v1[0], v2[0]).contains(&(ch / 2))
                {
                    continue;
                }
                let n2 = v2.len();
                let mut mat = Mat::<f64>::zeros(n1 * n2, rk);
                let mut nz = false;
                for (i1, &o1) in v1.iter().enumerate() {
                    for (i2, &o2) in v2.iter().enumerate() {
                        let bf_opt = match t1_dressed {
                            Some(fac) => fac.b_factor_ch(ch, o1, o2),
                            None => cs.b_factor_ch(ch, o1, o2),
                        };
                        if let Some(bf) = bf_opt {
                            let row = i1 * n2 + i2;
                            for alpha in 0..rk {
                                mat[(row, alpha)] = bf[alpha];
                            }
                            nz = true;
                        }
                    }
                }
                if nz {
                    out[ik1 * n_kap + ik2] = Some(mat);
                }
            }
        }
        out
    };
    #[cfg(not(target_arch = "wasm32"))]
    {
        (0..n_ch).into_par_iter().map(build).collect()
    }
    #[cfg(target_arch = "wasm32")]
    {
        (0..n_ch).map(build).collect()
    }
}

/// Fast low-rank `b_factor` GEMM builder for antisymmetrized `J`-coupled blocks
/// `A_J(m, n; q1, q2)` with one leg contracted against `fixed_terms = sum (orb, coef)`.
pub(in crate::dcb::cc) fn build_v_pp_linear_comb_gemm(
    cs: &CoulombSpace,
    t1_dressed: Option<&T1CoulombFactors>,
    kappas: &[i32],
    b_vv: &[Vec<Option<Mat<f64>>>],
    j_pair_max: usize,
    fixed_terms: &[(usize, f64)],
    fixed_is_first: bool,
) -> VppMap {
    if fixed_terms.is_empty() {
        return BTreeMap::new();
    }
    let ofix = &cs.orbs[fixed_terms[0].0];
    let j_fix = ofix.j;
    let l_fix = ofix.l;
    let signed_k1 = t1_dressed
        .map_or_else(|| cs.signed_k1(), T1CoulombFactors::signed_k1)
        .filter(|term| !term.is_zero());
    let k_coul_max = cs.max_coulomb_multipole().max(usize::from(signed_k1.is_some()));
    let n_kap = kappas.len();
    let n_ch = 2 * (cs.max_coulomb_multipole() + 1);

    let b_fix_t: Vec<Vec<Option<Mat<f64>>>> = (0..n_ch)
        .map(|ch| {
            let rk = cs.rank_ch(ch);
            (0..n_kap)
                .map(|ik| {
                    if rk == 0 {
                        return None;
                    }
                    let km = kappas[ik];
                    let vm = &cs.virt_by_kap[&km];
                    if cs.pair_channel(ch / 2, vm[0], ofix.idx) != ch
                        || !cs.pair_multipoles(vm[0], ofix.idx).contains(&(ch / 2))
                    {
                        return None;
                    }
                    let mut mat = Mat::<f64>::zeros(rk, vm.len());
                    let mut nz = false;
                    for (im, &oid) in vm.iter().enumerate() {
                        for &(orb_fix, coef) in fixed_terms {
                            if coef == 0.0 {
                                continue;
                            }
                            let bf_opt = match t1_dressed {
                                Some(fac) => fac.b_factor_ch(ch, oid, orb_fix),
                                None => cs.b_factor_ch(ch, oid, orb_fix),
                            };
                            if let Some(bf) = bf_opt {
                                for alpha in 0..rk {
                                    let sign = if alpha < cs.rank_pos(ch) { 1.0 } else { -1.0 };
                                    mat[(alpha, im)] += sign * coef * bf[alpha];
                                }
                                nz = true;
                            }
                        }
                    }
                    nz.then_some(mat)
                })
                .collect()
        })
        .collect();

    let build_raw_ch = |ch: usize| {
        let k = ch / 2;
        let ph_k = phase_f(k as f64);
        let mut local = Vec::new();
        if cs.rank_ch(ch) == 0 {
            return local;
        }
        for (ikm, &km) in kappas.iter().enumerate() {
            let nm = cs.virt_by_kap[&km].len();
            for (ikn, &kn) in kappas.iter().enumerate() {
                let nn = cs.virt_by_kap[&kn].len();
                for (iks, &ks) in kappas.iter().enumerate() {
                    let ns = cs.virt_by_kap[&ks].len();
                    if fixed_is_first {
                        let Some(bm_t) = &b_fix_t[ch][ikm] else { continue };
                        let Some(b_ns) = &b_vv[ch][ikn * n_kap + iks] else { continue };
                        let prod = crate::linalg::matmul(b_ns, bm_t);
                        let mut mat = Mat::<f64>::zeros(nm * nn, ns);
                        for im in 0..nm {
                            for in_ in 0..nn {
                                let row = im * nn + in_;
                                let p_base = in_ * ns;
                                for is_ in 0..ns {
                                    mat[(row, is_)] = ph_k * prod[(p_base + is_, im)];
                                }
                            }
                        }
                        local.push(((k, ikm, ikn, iks), mat));
                    } else {
                        let Some(bn_t) = &b_fix_t[ch][ikn] else { continue };
                        let Some(b_ms) = &b_vv[ch][ikm * n_kap + iks] else { continue };
                        let prod = crate::linalg::matmul(b_ms, bn_t);
                        let mut mat = Mat::<f64>::zeros(nm * nn, ns);
                        for im in 0..nm {
                            let p_base = im * ns;
                            for in_ in 0..nn {
                                let row = im * nn + in_;
                                for is_ in 0..ns {
                                    mat[(row, is_)] = ph_k * prod[(p_base + is_, in_)];
                                }
                            }
                        }
                        local.push(((k, ikm, ikn, iks), mat));
                    }
                }
            }
        }
        local
    };
    let raw_by_k: BTreeMap<(usize, usize, usize, usize), Mat<f64>> = {
        #[cfg(not(target_arch = "wasm32"))]
        {
            (0..n_ch).into_par_iter().flat_map_iter(build_raw_ch).collect()
        }
        #[cfg(target_arch = "wasm32")]
        {
            (0..n_ch).flat_map(build_raw_ch).collect()
        }
    };

    let build_direct = |j_p: usize, ikm: usize, ikn: usize, iks: usize| -> Option<Mat<f64>> {
        let km = kappas[ikm];
        let kn = kappas[ikn];
        let ks = kappas[iks];
        let (lm, jm) = (l_from_kappa(km), j_from_kappa(km));
        let (ln, jn) = (l_from_kappa(kn), j_from_kappa(kn));
        let (ls, js) = (l_from_kappa(ks), j_from_kappa(ks));
        let jf = j_p as f64;
        if (lm + ln) % 2 != (ls + l_fix) % 2
            || jf < (jm - jn).abs() - 1.0e-9
            || jf > jm + jn + 1.0e-9
            || jf < (js - j_fix).abs() - 1.0e-9
            || jf > js + j_fix + 1.0e-9
        {
            return None;
        }
        let nm = cs.virt_by_kap[&km].len();
        let nn = cs.virt_by_kap[&kn].len();
        let ns = cs.virt_by_kap[&ks].len();
        let m = cs.virt_by_kap[&km][0];
        let n = cs.virt_by_kap[&kn][0];
        let s = cs.virt_by_kap[&ks][0];
        let (q1, q2) = if fixed_is_first { (ofix.idx, s) } else { (s, ofix.idx) };
        let (jq1, jq2) = (cs.orbs[q1].j, cs.orbs[q2].j);
        let ph_base = phase_f(jn + jq1 + jf);
        let mut mat = Mat::<f64>::zeros(nm * nn, ns);
        let mut nz = false;
        for k in cs.two_leg_multipoles(m, n, q1, q2, k_coul_max) {
            let w6 = wigner6j(jm, jn, jf, jq2, jq1, k as f64);
            if w6 == 0.0 {
                continue;
            }
            if let Some(rk_mat) = raw_by_k.get(&(k, ikm, ikn, iks)) {
                // `x_k` includes `(-1)^k` (already in `rk_mat`); recoupling needs an additional `(-1)^k`.
                crate::linalg::axpy_mat(&mut mat, ph_base * phase_f(k as f64) * w6, rk_mat);
                nz = true;
            }
            if k == 1 {
                if let Some(term) = signed_k1 {
                    let coef_s1 = -ph_base * w6;
                    let vm = &cs.virt_by_kap[&km];
                    let vn = &cs.virt_by_kap[&kn];
                    let vs = &cs.virt_by_kap[&ks];
                    for (im, &om) in vm.iter().enumerate() {
                        for (in_, &on) in vn.iter().enumerate() {
                            let row = im * nn + in_;
                            for (is_, &os) in vs.iter().enumerate() {
                                let mut s_val = 0.0;
                                for &(orb_fix, coef) in fixed_terms {
                                    if coef == 0.0 {
                                        continue;
                                    }
                                    let (a1, a2) =
                                        if fixed_is_first { (orb_fix, os) } else { (os, orb_fix) };
                                    s_val += coef * term.x_k(1, om, on, a1, a2);
                                }
                                if s_val != 0.0 {
                                    mat[(row, is_)] += coef_s1 * s_val;
                                    nz = true;
                                }
                            }
                        }
                    }
                }
            }
        }
        nz.then_some(mat)
    };

    let build_jp = |j_p: usize| {
        let jf = j_p as f64;
        let mut local = Vec::new();
        for (iks, &ks) in kappas.iter().enumerate() {
            let js = j_from_kappa(ks);
            if jf < (js - j_fix).abs() - 1.0e-9 || jf > js + j_fix + 1.0e-9 {
                continue;
            }
            let ns = cs.virt_by_kap[&ks].len();
            for (ikm, &km) in kappas.iter().enumerate() {
                let jm = j_from_kappa(km);
                let nm = cs.virt_by_kap[&km].len();
                for (ikn, &kn) in kappas.iter().enumerate().skip(ikm) {
                    let jn = j_from_kappa(kn);
                    let nn = cs.virt_by_kap[&kn].len();
                    let d_mn = build_direct(j_p, ikm, ikn, iks);
                    let d_nm = if ikm == ikn { None } else { build_direct(j_p, ikn, ikm, iks) };
                    if d_mn.is_none() && d_nm.is_none() {
                        continue;
                    }
                    let ex_sign = -phase_f(jm + jn - jf);
                    if ikm == ikn {
                        let d = d_mn.unwrap();
                        let mut anti = Mat::<f64>::zeros(nm * nm, ns);
                        let mut any_nz = false;
                        for im in 0..nm {
                            for in_ in 0..nm {
                                let r_mn = im * nm + in_;
                                let r_nm = in_ * nm + im;
                                for is_ in 0..ns {
                                    let v = d[(r_mn, is_)] + ex_sign * d[(r_nm, is_)];
                                    if v.abs() > 1.0e-18 {
                                        anti[(r_mn, is_)] = v;
                                        any_nz = true;
                                    }
                                }
                            }
                        }
                        if any_nz {
                            local.push(((j_p, ikm, ikm, iks), anti));
                        }
                    } else {
                        let mut anti_mn = Mat::<f64>::zeros(nm * nn, ns);
                        let mut anti_nm = Mat::<f64>::zeros(nn * nm, ns);
                        let mut nz_mn = false;
                        for im in 0..nm {
                            for in_ in 0..nn {
                                let r_mn = im * nn + in_;
                                let r_nm = in_ * nm + im;
                                for is_ in 0..ns {
                                    let vm = d_mn.as_ref().map_or(0.0, |m| m[(r_mn, is_)]);
                                    let vn = d_nm.as_ref().map_or(0.0, |m| m[(r_nm, is_)]);
                                    let v = vm + ex_sign * vn;
                                    if v.abs() > 1.0e-18 {
                                        anti_mn[(r_mn, is_)] = v;
                                        anti_nm[(r_nm, is_)] = ex_sign * v;
                                        nz_mn = true;
                                    }
                                }
                            }
                        }
                        if nz_mn {
                            local.push(((j_p, ikm, ikn, iks), anti_mn));
                            local.push(((j_p, ikn, ikm, iks), anti_nm));
                        }
                    }
                }
            }
        }
        local
    };

    #[cfg(not(target_arch = "wasm32"))]
    {
        (0..=j_pair_max).into_par_iter().flat_map_iter(build_jp).collect()
    }
    #[cfg(target_arch = "wasm32")]
    {
        (0..=j_pair_max).flat_map(build_jp).collect()
    }
}

/// Build a `VppMap` for a fixed core orbital `a` via an arbitrary `f(j_p, m, n, s, a)`.
pub(in crate::dcb::cc) fn build_v_pp_from_fn(
    cs: &CoulombSpace,
    kappas: &[i32],
    j_pair_max: usize,
    a_orb: usize,
    f: impl Fn(usize, usize, usize, usize, usize) -> f64 + Sync,
) -> VppMap {
    let ja = cs.orbs[a_orb].j;
    let la = cs.orbs[a_orb].l;
    let build_jp = |j_p: usize| {
        let jf = j_p as f64;
        let mut local = Vec::new();
        for (iks, &ks) in kappas.iter().enumerate() {
            let js = j_from_kappa(ks);
            let ls = l_from_kappa(ks);
            if jf < (js - ja).abs() - 1.0e-9 || jf > js + ja + 1.0e-9 {
                continue;
            }
            let vs = &cs.virt_by_kap[&ks];
            let ns = vs.len();
            for (ikm, &km) in kappas.iter().enumerate() {
                let jm = j_from_kappa(km);
                let lm = l_from_kappa(km);
                let vm = &cs.virt_by_kap[&km];
                let nm = vm.len();
                for (ikn, &kn) in kappas.iter().enumerate().skip(ikm) {
                    let jn = j_from_kappa(kn);
                    let ln = l_from_kappa(kn);
                    if (lm + ln) % 2 != (ls + la) % 2
                        || jf < (jm - jn).abs() - 1.0e-9
                        || jf > jm + jn + 1.0e-9
                    {
                        continue;
                    }
                    let vn = &cs.virt_by_kap[&kn];
                    let nn = vn.len();
                    let ex_sign = -phase_f(jm + jn - jf);
                    let mut mat = Mat::<f64>::zeros(nm * nn, ns);
                    let mut nz = false;
                    for (im, &m_id) in vm.iter().enumerate() {
                        for (in_, &n_id) in vn.iter().enumerate() {
                            let row = im * nn + in_;
                            for (is_, &s_id) in vs.iter().enumerate() {
                                let v = f(j_p, m_id, n_id, s_id, a_orb);
                                if v.abs() > 1.0e-18 {
                                    mat[(row, is_)] = v;
                                    nz = true;
                                }
                            }
                        }
                    }
                    if nz {
                        if ikm != ikn {
                            let mut mat_tr = Mat::<f64>::zeros(nn * nm, ns);
                            for im in 0..nm {
                                for in_ in 0..nn {
                                    let r0 = im * nn + in_;
                                    let r1 = in_ * nm + im;
                                    for is_ in 0..ns {
                                        mat_tr[(r1, is_)] = ex_sign * mat[(r0, is_)];
                                    }
                                }
                            }
                            local.push(((j_p, ikn, ikm, iks), mat_tr));
                        }
                        local.push(((j_p, ikm, ikn, iks), mat));
                    }
                }
            }
        }
        local
    };
    #[cfg(not(target_arch = "wasm32"))]
    {
        (0..=j_pair_max).into_par_iter().flat_map_iter(build_jp).collect()
    }
    #[cfg(target_arch = "wasm32")]
    {
        (0..=j_pair_max).flat_map(build_jp).collect()
    }
}

/// Build an `HcVecMap` `(ia, ib, j_h, ikm, ic)` -> `Vec<f64>(nm)` via `f(j_h, m, c, a, b)`.
pub(in crate::dcb::cc) fn build_hc_from_fn(
    cs: &CoulombSpace,
    kappas: &[i32],
    f: impl Fn(usize, usize, usize, usize, usize) -> f64 + Sync,
) -> HcVecMap {
    let nc = cs.core_indices.len();
    let pairs: Vec<(usize, usize)> =
        (0..nc).flat_map(|ia| (0..nc).map(move |ib| (ia, ib))).collect();
    let build_pair = |&(ia, ib): &(usize, usize)| {
        let a = cs.core_indices[ia];
        let b = cs.core_indices[ib];
        let oa = &cs.orbs[a];
        let ob = &cs.orbs[b];
        let par_ab = (oa.l + ob.l) % 2;
        let j_lo = (oa.j - ob.j).abs().round() as usize;
        let j_hi = (oa.j + ob.j).round() as usize;
        let mut local = Vec::new();
        for j_h in j_lo..=j_hi {
            if ia == ib && !j_h.is_multiple_of(2) {
                continue;
            }
            let jf = j_h as f64;
            for ic in 0..nc {
                let c = cs.core_indices[ic];
                let oc = &cs.orbs[c];
                for (ikm, &km) in kappas.iter().enumerate() {
                    let lm = l_from_kappa(km);
                    let jm = j_from_kappa(km);
                    if (lm + oc.l) % 2 != par_ab
                        || jf < (jm - oc.j).abs() - 1.0e-9
                        || jf > jm + oc.j + 1.0e-9
                    {
                        continue;
                    }
                    let vm = &cs.virt_by_kap[&km];
                    let mut vec = vec![0.0; vm.len()];
                    let mut nz = false;
                    for (im, &m_id) in vm.iter().enumerate() {
                        let v = f(j_h, m_id, c, a, b);
                        if v.abs() > 1.0e-18 {
                            vec[im] = v;
                            nz = true;
                        }
                    }
                    if nz {
                        local.push(((ia, ib, j_h, ikm, ic), vec));
                    }
                }
            }
        }
        local
    };
    #[cfg(not(target_arch = "wasm32"))]
    {
        pairs.par_iter().flat_map_iter(build_pair).collect()
    }
    #[cfg(target_arch = "wasm32")]
    {
        pairs.iter().flat_map(build_pair).collect()
    }
}

/// Build a `PairMatMap` `(ia, ib, j_pair, ik1, ik2)` -> `Mat(n1, n2)` via `f(j_pair, p1, p2, a, b)`.
pub(in crate::dcb::cc) fn build_pair_mat_from_fn(
    cs: &CoulombSpace,
    kappas: &[i32],
    f: impl Fn(usize, usize, usize, usize, usize) -> f64 + Sync,
) -> PairMatMap {
    let nc = cs.core_indices.len();
    let pairs: Vec<(usize, usize)> =
        (0..nc).flat_map(|ia| (0..nc).map(move |ib| (ia, ib))).collect();
    let build_pair = |&(ia, ib): &(usize, usize)| {
        let a = cs.core_indices[ia];
        let b = cs.core_indices[ib];
        let oa = &cs.orbs[a];
        let ob = &cs.orbs[b];
        let par_ab = (oa.l + ob.l) % 2;
        let j_lo = (oa.j - ob.j).abs().round() as usize;
        let j_hi = (oa.j + ob.j).round() as usize;
        let mut local = Vec::new();
        for j_pair in j_lo..=j_hi {
            if ia == ib && !j_pair.is_multiple_of(2) {
                continue;
            }
            let jf = j_pair as f64;
            for (ik1, &k1) in kappas.iter().enumerate() {
                let l1 = l_from_kappa(k1);
                let j1 = j_from_kappa(k1);
                let v1 = &cs.virt_by_kap[&k1];
                for (ik2, &k2) in kappas.iter().enumerate() {
                    let l2 = l_from_kappa(k2);
                    let j2 = j_from_kappa(k2);
                    if (l1 + l2) % 2 != par_ab
                        || jf < (j1 - j2).abs() - 1.0e-9
                        || jf > j1 + j2 + 1.0e-9
                    {
                        continue;
                    }
                    let v2 = &cs.virt_by_kap[&k2];
                    let mut mat = Mat::<f64>::zeros(v1.len(), v2.len());
                    let mut nz = false;
                    for (i1, &p1) in v1.iter().enumerate() {
                        for (i2, &p2) in v2.iter().enumerate() {
                            let val = f(j_pair, p1, p2, a, b);
                            if val.abs() > 1.0e-18 {
                                mat[(i1, i2)] = val;
                                nz = true;
                            }
                        }
                    }
                    if nz {
                        local.push(((ia, ib, j_pair, ik1, ik2), mat));
                    }
                }
            }
        }
        local
    };
    #[cfg(not(target_arch = "wasm32"))]
    {
        pairs.par_iter().flat_map_iter(build_pair).collect()
    }
    #[cfg(target_arch = "wasm32")]
    {
        pairs.iter().flat_map(build_pair).collect()
    }
}

/// Exact cyclic recouplings for hole triple `((ia ib) J_h, ic) J_tot`.
/// Returns `(b1_holes, b2_holes)`:
/// - `b1_holes`: `(h_s, h_p1, h_p2, J_2, weight)` matching `V_pp_a[h_s]` and `T2_J[h_p1, h_p2, J_2]`
/// - `b2_holes`: `(h_p1, h_p2, h_s, J_2, weight)` matching `V_hc_ab[h_p1, h_p2, J_2]` and `T2_J[d, h_s, J_p]`
pub(super) type HoleRecoupling = (usize, usize, usize, usize, f64);

pub(super) fn core_hole_recouplings(
    cs: &CoulombSpace,
    ia: usize,
    ib: usize,
    ic: usize,
    j_h: usize,
    j_tot: f64,
) -> (Vec<HoleRecoupling>, Vec<HoleRecoupling>) {
    let oa = &cs.orbs[cs.core_indices[ia]];
    let ob = &cs.orbs[cs.core_indices[ib]];
    let oc = &cs.orbs[cs.core_indices[ic]];
    let jhf = j_h as f64;
    let mut b1 = Vec::new();
    let mut b2 = Vec::new();

    // Perm 1: ((a b) J_h, c) -> ((b c) J_2, a)
    let j2_lo = (ob.j - oc.j).abs().round() as usize;
    let j2_hi = (ob.j + oc.j).round() as usize;
    for j2 in j2_lo..=j2_hi {
        let w = c_cyc1(oa.j, ob.j, oc.j, jhf, j2 as f64, j_tot);
        if w.abs() > 1.0e-18 {
            b1.push((ia, ib, ic, j2, w));
            b2.push((ib, ic, ia, j2, w));
        }
    }
    // Perm 2: ((a b) J_h, c) -> ((c a) J_2, b)
    let j2_lo = (oc.j - oa.j).abs().round() as usize;
    let j2_hi = (oc.j + oa.j).round() as usize;
    for j2 in j2_lo..=j2_hi {
        let w = c_cyc1(oc.j, oa.j, ob.j, j2 as f64, jhf, j_tot);
        if w.abs() > 1.0e-18 {
            b1.push((ib, ic, ia, j2, w));
            b2.push((ic, ia, ib, j2, w));
        }
    }
    // Perm 3: ((a b) J_h, c)
    b1.push((ic, ia, ib, j_h, 1.0));
    b2.push((ia, ib, ic, j_h, 1.0));
    (b1, b2)
}

impl EaCoreTriples {
    pub(super) fn new(h: &Arc<RadialHBar<'_>>) -> Result<Self> {
        let cs = h.cs;
        let nc = cs.core_indices.len();
        let kappas: Vec<i32> = cs.virt_by_kap.keys().copied().collect();
        let max_j_virt = kappas.iter().map(|&k| j_from_kappa(k)).fold(0.0_f64, f64::max);
        let max_j_core = cs.core_indices.iter().map(|&id| cs.orbs[id].j).fold(0.0_f64, f64::max);
        let j_pair_max = ((max_j_virt + max_j_virt).max(max_j_virt + max_j_core)).round() as usize;
        let kap_orbs: Vec<Vec<usize>> = kappas.iter().map(|k| cs.virt_by_kap[k].clone()).collect();
        let kap_energies: Vec<Vec<f64>> = kap_orbs
            .iter()
            .map(|ids| ids.iter().map(|&id| cs.orbs[id].energy_au).collect())
            .collect();
        let mut core_pos = vec![usize::MAX; cs.orbs.len()];
        for (i, &c) in cs.core_indices.iter().enumerate() {
            core_pos[c] = i;
        }

        let n_kap = kappas.len();
        let has_core_triples = spin_orbitals(cs, &cs.core_indices) >= 3;
        let t2_j = FlatPairMat::from_map(
            build_pair_mat_from_fn(cs, &kappas, |j, s, r, a, b| unnorm_t2(h, j, s, r, a, b)),
            nc,
            j_pair_max,
            n_kap,
        );
        let oovv_j = FlatPairMat::from_map(
            build_pair_mat_from_fn(cs, &kappas, |j, m, n, a, b| unnorm_oovv(h, j, a, b, m, n)),
            nc,
            j_pair_max,
            n_kap,
        );

        let down_pp_a: Vec<FlatVpp> = (0..nc)
            .map(|ia| {
                let a = cs.core_indices[ia];
                let m = build_v_pp_from_fn(cs, &kappas, j_pair_max, a, |j, m, n, s, ao| {
                    unnorm_down_pp(h, j, m, n, s, ao)
                });
                FlatVpp::from_map(m, j_pair_max, n_kap)
            })
            .collect();
        let down_hc_ab = FlatHcVec::from_map(
            build_hc_from_fn(cs, &kappas, |j, m, c, a, b| unnorm_down_hc(h, j, m, c, a, b)),
            nc,
            j_pair_max,
            n_kap,
        );
        let up_pp_a: Vec<FlatVpp> = (0..nc)
            .map(|ia| {
                let a = cs.core_indices[ia];
                let m = build_v_pp_from_fn(cs, &kappas, j_pair_max, a, |j, m, n, s, ao| {
                    unnorm_up_pp(h, j, m, n, s, ao)
                });
                FlatVpp::from_map(m, j_pair_max, n_kap)
            })
            .collect();
        let up_hc_ab = FlatHcVec::from_map(
            build_hc_from_fn(cs, &kappas, |j, m, c, a, b| unnorm_up_hc(h, j, m, c, a, b)),
            nc,
            j_pair_max,
            n_kap,
        );
        let b_vv_t1 = prepack_b_vv(cs, Some(&h.core.hbar.t1_coul), &kappas);

        let (dt, core_energy_relax, y1_core, y2_core) = if has_core_triples {
            let b_vv_bare = prepack_b_vv(cs, None, &kappas);
            let v_pp_a: Vec<FlatVpp> = (0..nc)
                .map(|ia| {
                    let m = build_v_pp_linear_comb_gemm(
                        cs,
                        None,
                        &kappas,
                        &b_vv_bare,
                        j_pair_max,
                        &[(cs.core_indices[ia], 1.0)],
                        false,
                    );
                    FlatVpp::from_map(m, j_pair_max, n_kap)
                })
                .collect();
            let v_hc_ab = FlatHcVec::from_map(
                build_hc_from_fn(cs, &kappas, |j, m, c, a, b| unnorm_bare(h, j, m, c, a, b)),
                nc,
                j_pair_max,
                n_kap,
            );
            solve_core_relaxation(
                h,
                &kappas,
                &kap_orbs,
                &kap_energies,
                j_pair_max,
                &t2_j,
                &oovv_j,
                &v_pp_a,
                &v_hc_ab,
                &down_pp_a,
                &down_hc_ab,
            )?
        } else {
            (Vec::new(), 0.0, Vec::new(), BTreeMap::new())
        };

        Ok(Self {
            kappas,
            j_pair_max,
            kap_energies,
            kap_orbs,
            core_pos,
            t2_j,
            oovv_j,
            down_pp_a,
            down_hc_ab,
            up_pp_a,
            up_hc_ab,
            b_vv_t1,
            dt,
            core_energy_relax,
            y1_core,
            y2_core,
            has_core_triples,
        })
    }
}

/// Evaluate exact core `(V_N T2)_conn` numerator block `W(ikm, ikn, j_p, ikr)` for hole triple
/// `(ia <= ib, ic, j_h, j_tot)` using flat dense tables and hoisted `wigner6j` couplings.
#[allow(clippy::too_many_arguments)]
pub(super) fn eval_core_vt2_raw(
    cs: &CoulombSpace,
    kappas: &[i32],
    kap_energies: &[Vec<f64>],
    j_pair_max: usize,
    b1_holes: &[HoleRecoupling],
    b2_holes: &[HoleRecoupling],
    par_tot: usize,
    j_tot: f64,
    t2_j: &FlatPairMat,
    v_pp_a: &[FlatVpp],
    v_hc_ab: &FlatHcVec,
) -> FlatTripleBlocks {
    let n_kap = kappas.len();
    let nc = cs.core_indices.len();
    let mut u_map = FlatTripleBlocks::new(n_kap, j_pair_max);
    let par_k: Vec<usize> = kappas.iter().map(|&k| l_from_kappa(k) % 2).collect();
    let j_k: Vec<f64> = kappas.iter().map(|&k| j_from_kappa(k)).collect();
    let n_k: Vec<usize> = kap_energies.iter().map(Vec::len).collect();

    // Precompute valid `(ikm <= ikn, j_p, ikr)` angular tuples once for this `(par_tot, j_tot)`.
    let mut valid_jp_r: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n_kap * n_kap];
    for ikm in 0..n_kap {
        let jm = j_k[ikm];
        for ikn in ikm..n_kap {
            let jn = j_k[ikn];
            let par_mn = par_k[ikm] ^ par_k[ikn];
            let jp_lo = (jm - jn).abs().round() as usize;
            let jp_hi = (jm + jn).round() as usize;
            let list = &mut valid_jp_r[ikm * n_kap + ikn];
            for ikr in 0..n_kap {
                if par_mn ^ par_k[ikr] != par_tot {
                    continue;
                }
                let jr = j_k[ikr];
                for j_p in jp_lo..=jp_hi {
                    let jpf = j_p as f64;
                    if j_tot >= (jpf - jr).abs() - 1.0e-9 && j_tot <= jpf + jr + 1.0e-9 {
                        list.push((j_p, ikr));
                    }
                }
            }
        }
    }

    // 1. `v_pp_a * t2_j`: hoist `(h1, h2, h3, j2, w, iks, ikr, j_p)` & `c_cyc1` outside `(ikm, ikn)`.
    for &(h1, h2, h3, j2, w) in b1_holes {
        let jh1 = cs.orbs[cs.core_indices[h1]].j;
        let j2f = j2 as f64;
        let v_h1 = &v_pp_a[h1];
        for iks in 0..n_kap {
            let js = j_k[iks];
            for ikr in 0..n_kap {
                let Some(t_mat) = t2_j.get(h2, h3, j2, iks, ikr) else {
                    continue;
                };
                let jr = j_k[ikr];
                let nr = n_k[ikr];
                let ns_k = n_k[iks];
                let jp_lo = (jh1 - js).abs().max((j_tot - jr).abs()).round() as usize;
                let jp_hi = (jh1 + js).min(j_tot + jr).min(j_pair_max as f64).round() as usize;
                for j_p in jp_lo..=jp_hi {
                    let jpf = j_p as f64;
                    let c = w * phase_f(jh1 + js - jpf) * c_cyc1(jh1, js, jr, jpf, j2f, j_tot);
                    if c.abs() < 1.0e-18 {
                        continue;
                    }
                    for ikm in 0..n_kap {
                        let nm = n_k[ikm];
                        let par_mr = par_k[ikm] ^ par_k[ikr];
                        for ikn in ikm..n_kap {
                            if par_mr ^ par_k[ikn] != par_tot {
                                continue;
                            }
                            let Some(v_mat) = v_h1.get(j_p, ikm, ikn, iks) else {
                                continue;
                            };
                            let n_rows = nm * n_k[ikn];
                            let dst = u_map.entry_mut(ikm, ikn, j_p, ikr, n_rows * nr);
                            for row in 0..n_rows {
                                let base = row * nr;
                                for is_ in 0..ns_k {
                                    let cv = c * v_mat[(row, is_)];
                                    if cv != 0.0 {
                                        for ir in 0..nr {
                                            dst[base + ir] += cv * t_mat[(is_, ir)];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 2. `v_hc_ab * t2_j`: hoist `(h1, h2, h3, j2, w, id, ikr, j_p)` & `c_cyc1` outside `(ikm, ikn)`.
    for &(h1, h2, h3, j2, w) in b2_holes {
        let jh3 = cs.orbs[cs.core_indices[h3]].j;
        let j2f = j2 as f64;
        for id in 0..nc {
            let jd = cs.orbs[cs.core_indices[id]].j;
            for ikr in 0..n_kap {
                let Some(v_vec) = v_hc_ab.get(h1, h2, j2, ikr, id) else {
                    continue;
                };
                let jr = j_k[ikr];
                let nr = n_k[ikr];
                let jp_lo = (j_tot - jr).abs().max((jd - jh3).abs()).round() as usize;
                let jp_hi = (j_tot + jr).min(jd + jh3).min(j_pair_max as f64).round() as usize;
                for j_p in jp_lo..=jp_hi {
                    let jpf = j_p as f64;
                    let c = w * c_cyc1(jr, jd, jh3, j2f, jpf, j_tot);
                    if c.abs() < 1.0e-18 {
                        continue;
                    }
                    for ikm in 0..n_kap {
                        let nm = n_k[ikm];
                        let par_mr = par_k[ikm] ^ par_k[ikr];
                        for ikn in ikm..n_kap {
                            if par_mr ^ par_k[ikn] != par_tot {
                                continue;
                            }
                            let Some(t_mat) = t2_j.get(id, h3, j_p, ikm, ikn) else {
                                continue;
                            };
                            let nn = n_k[ikn];
                            let dst = u_map.entry_mut(ikm, ikn, j_p, ikr, nm * nn * nr);
                            for im in 0..nm {
                                for in_ in 0..nn {
                                    let tv = c * t_mat[(im, in_)];
                                    if tv != 0.0 {
                                        let base = (im * nn + in_) * nr;
                                        for ir in 0..nr {
                                            dst[base + ir] += tv * v_vec[ir];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 3. Mirror `(ikm < ikn, j_p, ikr)` -> `(ikn, ikm, j_p, ikr)` over active blocks only.
    let n_active = u_map.active.len();
    for i in 0..n_active {
        let (slot, ikm, ikn, j_p, ikr) = u_map.active[i];
        if ikm >= ikn {
            continue;
        }
        let jm = j_k[ikm];
        let jn = j_k[ikn];
        let nm = n_k[ikm];
        let nn = n_k[ikn];
        let nr = n_k[ikr];
        let ex = -phase_f(jm + jn - j_p as f64);
        let src = u_map.data[slot].as_deref().unwrap();
        let mut dst = vec![0.0; nm * nn * nr];
        for im in 0..nm {
            for in_ in 0..nn {
                let s0 = (im * nn + in_) * nr;
                let d0 = (in_ * nm + im) * nr;
                for ir in 0..nr {
                    dst[d0 + ir] = ex * src[s0 + ir];
                }
            }
        }
        u_map.insert(ikn, ikm, j_p, ikr, dst);
    }
    let _ = valid_jp_r;
    u_map
}

/// Antisymmetrize a raw `(ikm, ikn, j_p, ikr)` block map for canonical `(ikm <= ikn <= ikr, j_p)`
/// at fixed `j_tot` and invoke `f(ikm, ikn, ikr, j_p, w_mnr_slice)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn visit_antisym_triples(
    kappas: &[i32],
    kap_energies: &[Vec<f64>],
    par_tot: usize,
    j_tot: f64,
    u_map: &FlatTripleBlocks,
    mut f: impl FnMut(usize, usize, usize, usize, &[f64]),
) {
    let n_kap = kappas.len();
    let mut buf = Vec::new();
    for ikm in 0..n_kap {
        let km = kappas[ikm];
        let (lm, jm) = (l_from_kappa(km), j_from_kappa(km));
        let nm = kap_energies[ikm].len();
        for ikn in ikm..n_kap {
            let kn = kappas[ikn];
            let (ln, jn) = (l_from_kappa(kn), j_from_kappa(kn));
            let nn = kap_energies[ikn].len();
            let jp_lo = (jm - jn).abs().round() as usize;
            let jp_hi = (jm + jn).round() as usize;
            for ikr in ikn..n_kap {
                let kr = kappas[ikr];
                if (lm + ln + l_from_kappa(kr)) % 2 != par_tot {
                    continue;
                }
                let jr = j_from_kappa(kr);
                let nr = kap_energies[ikr].len();
                let jp1_lo = (jn - jr).abs().round() as usize;
                let jp1_hi = (jn + jr).round() as usize;
                let jp2_lo = (jr - jm).abs().round() as usize;
                let jp2_hi = (jr + jm).round() as usize;
                for j_p in jp_lo..=jp_hi {
                    let jpf = j_p as f64;
                    if j_tot < (jpf - jr).abs() - 1.0e-9 || j_tot > jpf + jr + 1.0e-9 {
                        continue;
                    }
                    let u0 = u_map.get(ikm, ikn, j_p, ikr);
                    let mut c1: Vec<(f64, &[f64])> = Vec::new();
                    for j1 in jp1_lo..=jp1_hi {
                        if let Some(v) = u_map.get(ikn, ikr, j1, ikm) {
                            let c = c_cyc1(jm, jn, jr, jpf, j1 as f64, j_tot);
                            if c != 0.0 {
                                c1.push((c, v));
                            }
                        }
                    }
                    let mut c2: Vec<(f64, &[f64])> = Vec::new();
                    for j2 in jp2_lo..=jp2_hi {
                        if let Some(v) = u_map.get(ikr, ikm, j2, ikn) {
                            let c = c_cyc1(jr, jm, jn, j2 as f64, jpf, j_tot);
                            if c != 0.0 {
                                c2.push((c, v));
                            }
                        }
                    }
                    if u0.is_none() && c1.is_empty() && c2.is_empty() {
                        continue;
                    }
                    let blk_len = nm * nn * nr;
                    buf.clear();
                    buf.resize(blk_len, 0.0);
                    let mut any_nz = false;
                    for im in 0..nm {
                        for in_ in 0..nn {
                            let base0 = (im * nn + in_) * nr;
                            for ir in 0..nr {
                                let i0 = base0 + ir;
                                let i1 = (in_ * nr + ir) * nm + im;
                                let i2 = (ir * nm + im) * nn + in_;
                                let mut w = u0.map_or(0.0, |v| v[i0]);
                                for &(c, v) in &c1 {
                                    w += c * v[i1];
                                }
                                for &(c, v) in &c2 {
                                    w += c * v[i2];
                                }
                                if w != 0.0 {
                                    buf[i0] = w;
                                    any_nz = true;
                                }
                            }
                        }
                    }
                    if any_nz {
                        f(ikm, ikn, ikr, j_p, &buf);
                    }
                }
            }
        }
    }
}

/// Enumerate all canonical `(ia <= ib <= ic, j_h, jt2)` hole triples.
pub(super) fn enumerate_hole_triples(
    cs: &CoulombSpace,
) -> Vec<(usize, usize, usize, usize, usize)> {
    let nc = cs.core_indices.len();
    let mut out = Vec::new();
    for ia in 0..nc {
        let oa = &cs.orbs[cs.core_indices[ia]];
        for ib in ia..nc {
            let ob = &cs.orbs[cs.core_indices[ib]];
            let jh_lo = (oa.j - ob.j).abs().round() as usize;
            let jh_hi = (oa.j + ob.j).round() as usize;
            for j_h in jh_lo..=jh_hi {
                if ia == ib && !j_h.is_multiple_of(2) {
                    continue;
                }
                let jhf = j_h as f64;
                for ic in ib..nc {
                    let oc = &cs.orbs[cs.core_indices[ic]];
                    let jt2_lo = ((jhf - oc.j).abs() * 2.0).round() as usize;
                    let jt2_hi = ((jhf + oc.j) * 2.0).round() as usize;
                    let mut jt2 = jt2_lo;
                    while jt2 <= jt2_hi {
                        out.push((ia, ib, ic, j_h, jt2));
                        jt2 += 2;
                    }
                }
            }
        }
    }
    out
}

type TripleBlock = (usize, usize, usize, usize, Vec<f64>);

/// Build an antisymmetrized `T3(ikm, ikn, j_p, ikr)` block list (canonical `(ikm, ikn, ikr)`).
#[allow(clippy::too_many_arguments)]
pub(super) fn expand_core_t3_permutations(
    kappas: &[i32],
    kap_energies: &[Vec<f64>],
    par_tot: usize,
    j_tot: f64,
    e_hole: f64,
    sec_wt: f64,
    u_v: &FlatTripleBlocks,
) -> Result<Vec<TripleBlock>> {
    let mut t3_list: Vec<TripleBlock> = Vec::new();
    let mut err_den = None;
    visit_antisym_triples(
        kappas,
        kap_energies,
        par_tot,
        j_tot,
        u_v,
        |ikm, ikn, ikr, j_p, w_buf| {
            let em_v = &kap_energies[ikm];
            let en_v = &kap_energies[ikn];
            let er_v = &kap_energies[ikr];
            let (nm, nn, nr) = (em_v.len(), en_v.len(), er_v.len());
            let mut blk = vec![0.0_f64; nm * nn * nr];
            let mut nz = false;
            for (im, &em) in em_v.iter().enumerate() {
                for (in_, &en) in en_v.iter().enumerate() {
                    let base = (im * nn + in_) * nr;
                    for (ir, &er) in er_v.iter().enumerate() {
                        let w = w_buf[base + ir];
                        if w != 0.0 {
                            let d = em + en + er - e_hole;
                            if !d.is_finite() || d == 0.0 {
                                err_den = Some("singular ground triples denominator");
                                return;
                            }
                            blk[base + ir] = sec_wt * w / d;
                            nz = true;
                        }
                    }
                }
            }
            if nz {
                t3_list.push((ikm, ikn, j_p, ikr, blk));
            }
        },
    );
    if let Some(msg) = err_den {
        anyhow::bail!("{msg}");
    }
    Ok(t3_list)
}

/// Add antisymmetrized `T3` raw values for a single canonical `(ikm, ikn, j_p, ikr)` block into a
/// target 6-permutation `FlatTripleBlocks` keyed by `(a, b, jp_out, c)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn scatter_t3_all_perms(
    kappas: &[i32],
    kap_energies: &[Vec<f64>],
    j_tot: f64,
    ikm: usize,
    ikn: usize,
    ikr: usize,
    j_p: usize,
    blk: &[f64],
    out: &mut FlatTripleBlocks,
) {
    let jm = j_from_kappa(kappas[ikm]);
    let jn = j_from_kappa(kappas[ikn]);
    let jr = j_from_kappa(kappas[ikr]);
    let (nm, nn, nr) = (kap_energies[ikm].len(), kap_energies[ikn].len(), kap_energies[ikr].len());
    let jpf = j_p as f64;

    let mut emit_pair = |k1: usize,
                         k2: usize,
                         k3: usize,
                         j1_out: usize,
                         n1: usize,
                         n2: usize,
                         n3: usize,
                         wt: f64,
                         idx_fn: &dyn Fn(usize, usize, usize) -> usize| {
        if wt == 0.0 {
            return;
        }
        let j1 = j_from_kappa(kappas[k1]);
        let j2 = j_from_kappa(kappas[k2]);
        let d12 = out.entry_mut(k1, k2, j1_out, k3, n1 * n2 * n3);
        for i1 in 0..n1 {
            for i2 in 0..n2 {
                let base = (i1 * n2 + i2) * n3;
                for i3 in 0..n3 {
                    d12[base + i3] += wt * blk[idx_fn(i1, i2, i3)];
                }
            }
        }
        if k1 != k2 {
            let ex = -phase_f(j1 + j2 - j1_out as f64);
            let d21 = out.entry_mut(k2, k1, j1_out, k3, n2 * n1 * n3);
            for i1 in 0..n1 {
                for i2 in 0..n2 {
                    let base = (i2 * n1 + i1) * n3;
                    for i3 in 0..n3 {
                        d21[base + i3] += ex * wt * blk[idx_fn(i1, i2, i3)];
                    }
                }
            }
        }
    };

    let cyc0_idx = |i1: usize, i2: usize, i3: usize| (i1 * nn + i2) * nr + i3;
    let cyc1_idx = |i1: usize, i2: usize, i3: usize| (i3 * nn + i1) * nr + i2;
    let cyc2_idx = |i1: usize, i2: usize, i3: usize| (i2 * nn + i3) * nr + i1;

    emit_pair(ikm, ikn, ikr, j_p, nm, nn, nr, 1.0, &cyc0_idx);

    if !(ikm == ikn && ikn == ikr) {
        let j1_lo = (jn - jr).abs().round() as usize;
        let j1_hi = (jn + jr).round() as usize;
        if !(ikn == ikm && ikr == ikm) {
            for j1 in j1_lo..=j1_hi {
                let c = c_cyc1(jm, jn, jr, jpf, j1 as f64, j_tot);
                if c != 0.0 {
                    emit_pair(ikn, ikr, ikm, j1, nn, nr, nm, c, &cyc1_idx);
                }
            }
        }
        if ikm != ikn && ikn != ikr {
            let j2_lo = (jr - jm).abs().round() as usize;
            let j2_hi = (jr + jm).round() as usize;
            for j2 in j2_lo..=j2_hi {
                let c = c_cyc1(jr, jm, jn, j2 as f64, jpf, j_tot);
                if c != 0.0 {
                    emit_pair(ikr, ikm, ikn, j2, nr, nm, nn, c, &cyc2_idx);
                }
            }
        }
    }
}

/// Solve the scalar `0+` core-relaxation equation `A dT = -Hbar_{SD,3} T3^(2)`
/// without storing any `3p3h` amplitudes.
#[allow(clippy::too_many_arguments)]
fn solve_core_relaxation(
    h: &Arc<RadialHBar<'_>>,
    kappas: &[i32],
    kap_orbs: &[Vec<usize>],
    kap_energies: &[Vec<f64>],
    j_pair_max: usize,
    t2_j: &FlatPairMat,
    oovv_j: &FlatPairMat,
    v_pp_a: &[FlatVpp],
    v_hc_ab: &FlatHcVec,
    down_pp_a: &[FlatVpp],
    down_hc_ab: &FlatHcVec,
) -> Result<(Vec<f64>, f64, Vec<f64>, DirectValMap)> {
    let cs = h.cs;
    let even = Sector::build(h.clone(), 0, 0);
    let ns = even.basis.singles.len();
    let mut single_idx = std::collections::HashMap::with_capacity(ns);
    for (idx, &s) in even.basis.singles.iter().enumerate() {
        single_idx.insert((s.i, s.a), idx);
    }
    let mut double_idx = std::collections::HashMap::with_capacity(even.basis.doubles.len());
    for (idx, &d) in even.basis.doubles.iter().enumerate() {
        if d.jp == d.jh {
            double_idx.insert((d.i, d.j, d.jh, d.a, d.b), ns + idx);
        }
    }
    let n_kap = kappas.len();
    let nc = cs.core_indices.len();
    let kap_of_core: Vec<Option<usize>> = cs
        .core_indices
        .iter()
        .map(|&cid| kappas.iter().position(|&k| k == cs.orbs[cid].kappa))
        .collect();
    let hole_triples = enumerate_hole_triples(cs);

    let eval_triple = |&(ia, ib, ic, j_h, jt2): &(usize, usize, usize, usize, usize)| -> Result<(Vec<f64>, DirectValMap)> {
        let mut loc_rhs = vec![0.0_f64; even.basis.diagonal.len()];
        let mut loc_y2: DirectValMap = BTreeMap::new();
        let oa = &cs.orbs[cs.core_indices[ia]];
        let ob = &cs.orbs[cs.core_indices[ib]];
        let oc = &cs.orbs[cs.core_indices[ic]];
        let jhf = j_h as f64;
        let j_tot = 0.5 * (jt2 as f64);
        let par_tot = (oa.l + ob.l + oc.l) % 2;
        let e_hole = oa.energy_au + ob.energy_au + oc.energy_au;
        let perm_h = if ia == ib && ib == ic {
            1.0
        } else if ia == ib || ib == ic {
            3.0
        } else {
            6.0
        };
        let sec_wt = perm_h * (jt2 as f64 + 1.0) / 36.0;
        let (b1_holes, b2_holes) = core_hole_recouplings(cs, ia, ib, ic, j_h, j_tot);
        let u_v = eval_core_vt2_raw(
            cs,
            kappas,
            kap_energies,
            j_pair_max,
            &b1_holes,
            &b2_holes,
            par_tot,
            j_tot,
            t2_j,
            v_pp_a,
            v_hc_ab,
        );
        if u_v.is_empty() {
            return Ok((loc_rhs, loc_y2));
        }
        let canon_t3 = expand_core_t3_permutations(
            kappas,
            kap_energies,
            par_tot,
            j_tot,
            e_hole,
            sec_wt,
            &u_v,
        )?;
        if canon_t3.is_empty() {
            return Ok((loc_rhs, loc_y2));
        }
        let mut t3_full = FlatTripleBlocks::new(n_kap, j_pair_max);
        for (ikm, ikn, j_p, ikr, blk) in &canon_t3 {
            scatter_t3_all_perms(
                kappas,
                kap_energies,
                j_tot,
                *ikm,
                *ikn,
                *ikr,
                *j_p,
                blk,
                &mut t3_full,
            );
        }

        // Scatter `oovv * T3 -> Single { i, a }` across all 3 cyclic hole peels in `b2_holes`
        for &(ih1, ih2, ih3, j2, w_h) in &b2_holes {
            let c_id = cs.core_indices[ih3];
            let oh3 = &cs.orbs[c_id];
            let Some(ik_c) = kap_of_core[ih3] else {
                continue;
            };
            let nr = kap_orbs[ik_c].len();
            let s_wt = -3.0 * w_h / hat(oh3.j);
            for ikm in 0..n_kap {
                let nm = kap_orbs[ikm].len();
                for ikn in 0..n_kap {
                    let Some(oovv) = oovv_j.get(ih1, ih2, j2, ikm, ikn) else { continue };
                    let Some(t3) = t3_full.get(ikm, ikn, j2, ik_c) else { continue };
                    let nn = kap_orbs[ikn].len();
                    for (ir, &r_id) in kap_orbs[ik_c].iter().enumerate() {
                        let Some(&idx) = single_idx.get(&(c_id, r_id)) else { continue };
                        let mut acc = 0.0;
                        for im in 0..nm {
                            for in_ in 0..nn {
                                acc += oovv[(im, in_)] * t3[(im * nn + in_) * nr + ir];
                            }
                        }
                        loc_rhs[idx] += s_wt * acc;
                    }
                }
            }
        }

        // Pre-contract `y2_core[(ih3, j_p, ikm, ikn, ikv)]` for EA `ground_direct` Routing 1
        for &(ih1, ih2, ih3, j2, w_h) in &b2_holes {
            let o1 = &cs.orbs[cs.core_indices[ih1]];
            let o2 = &cs.orbs[cs.core_indices[ih2]];
            let jh3 = cs.orbs[cs.core_indices[ih3]].j;
            let par_h12 = (o1.l + o2.l) % 2;
            let j2f = j2 as f64;
            for (ikm, ikn, j_p, ikr, t3) in t3_full.iter() {
                if ikm > ikn {
                    continue;
                }
                let sym_mn = if ikm == ikn { 1.0 } else { 2.0 };
                let jpf = j_p as f64;
                let jr = j_from_kappa(kappas[ikr]);
                let lr = l_from_kappa(kappas[ikr]);
                let (nm, nn, nr) =
                    (kap_orbs[ikm].len(), kap_orbs[ikn].len(), kap_orbs[ikr].len());
                let n_rows = nm * nn;
                for (ikv, &kv) in kappas.iter().enumerate() {
                    let lv = l_from_kappa(kv);
                    let jv = j_from_kappa(kv);
                    if !(par_h12 + lr + lv).is_multiple_of(2)
                        || jv < (jpf - jh3).abs() - 1.0e-9
                        || jv > jpf + jh3 + 1.0e-9
                        || jv < (j2f - jr).abs() - 1.0e-9
                        || jv > j2f + jr + 1.0e-9
                    {
                        continue;
                    }
                    let Some(oovv) = oovv_j.get(ih1, ih2, j2, ikv, ikr) else { continue };
                    let w6 = wigner6j(j2f, jh3, j_tot, jpf, jr, jv);
                    if w6 == 0.0 {
                        continue;
                    }
                    let coef = 3.0
                        * sym_mn
                        * w_h
                        * hat(j2f)
                        * hat(jpf)
                        * phase_f(j2f + jr + jpf + jh3)
                        * w6
                        / (2.0 * jv + 1.0);
                    if coef.abs() < 1.0e-18 {
                        continue;
                    }
                    let nv = kap_orbs[ikv].len();
                    let dst = loc_y2
                        .entry((ih3, j_p, ikm, ikn, ikv))
                        .or_insert_with(|| vec![0.0_f64; n_rows * nv]);
                    for row in 0..n_rows {
                        let t_base = row * nr;
                        let y_base = row * nv;
                        for iv in 0..nv {
                            let mut acc = 0.0;
                            for ir in 0..nr {
                                acc += t3[t_base + ir] * oovv[(iv, ir)];
                            }
                            dst[y_base + iv] += coef * acc;
                        }
                    }
                }
            }
        }

        // Helper to scatter into canonical `Double { i, j, j_d, a, b }` with `pair_norm`
        let mut add_double =
            |h1: usize, h2: usize, j_d: usize, p1: usize, p2: usize, val: f64| {
                if val == 0.0 {
                    return;
                }
                let (di, dj, hs) = if h1 <= h2 {
                    (h1, h2, 1.0)
                } else {
                    (h2, h1, -phase_f(cs.orbs[h1].j + cs.orbs[h2].j - j_d as f64))
                };
                let (da, db, ps) = if p1 <= p2 {
                    (p1, p2, 1.0)
                } else {
                    (p2, p1, -phase_f(cs.orbs[p1].j + cs.orbs[p2].j - j_d as f64))
                };
                if let Some(&idx) = double_idx.get(&(di, dj, j_d, da, db)) {
                    let norm = hs * ps * hat(j_d as f64) / (pair_norm(di, dj) * pair_norm(da, db));
                    loc_rhs[idx] += val * norm;
                }
            };

        // Scatter `down_pp * T3 -> Double` (3 hole peels in `b1_holes`: `((h2, h3) j2, h1)`)
        for &(ih1, ih2, ih3, j2, w_h) in &b1_holes {
            let (h2_id, h3_id) = (cs.core_indices[ih2], cs.core_indices[ih3]);
            let jh1 = cs.orbs[cs.core_indices[ih1]].j;
            let j2f = j2 as f64;
            let inv_hat2 = 3.0 * w_h / hat(j2f).powi(2);
            let down_h1 = &down_pp_a[ih1];
            for (ikm, ikn, j_p, ikr, t3) in t3_full.iter() {
                let (nm, nn, nr) =
                    (kap_orbs[ikm].len(), kap_orbs[ikn].len(), kap_orbs[ikr].len());
                let jr = j_from_kappa(kappas[ikr]);
                let jpf = j_p as f64;
                for (iks, &ks) in kappas.iter().enumerate() {
                    let Some(v_mat) = down_h1.get(j_p, ikm, ikn, iks) else {
                        continue;
                    };
                    let js = j_from_kappa(ks);
                    let c_p = phase_f(jh1 + js - jpf) * c_cyc1(jh1, js, jr, jpf, j2f, j_tot);
                    let coef = inv_hat2 * c_p;
                    if coef == 0.0 {
                        continue;
                    }
                    let ns_k = kap_orbs[iks].len();
                    for is_ in 0..ns_k {
                        let s_id = kap_orbs[iks][is_];
                        for ir in 0..nr {
                            let r_id = kap_orbs[ikr][ir];
                            let mut acc = 0.0;
                            for row in 0..nm * nn {
                                acc += v_mat[(row, is_)] * t3[row * nr + ir];
                            }
                            add_double(h2_id, h3_id, j2, s_id, r_id, coef * acc);
                        }
                    }
                }
            }
        }

        // Scatter `down_hc * T3 -> Double` (3 hole peels in `b2_holes`: `((h1, h2) j2, h3)`)
        for &(ih1, ih2, ih3, j2, w_h) in &b2_holes {
            let h3_id = cs.core_indices[ih3];
            let jh3 = cs.orbs[h3_id].j;
            let j2f = j2 as f64;
            for (ikm, ikn, j_p, ikr, t3) in t3_full.iter() {
                let (nm, nn, nr) =
                    (kap_orbs[ikm].len(), kap_orbs[ikn].len(), kap_orbs[ikr].len());
                let jr = j_from_kappa(kappas[ikr]);
                let jpf = j_p as f64;
                let inv_hatp = 3.0 * w_h / hat(jpf).powi(2);
                for id in 0..nc {
                    let Some(v_vec) = down_hc_ab.get(ih1, ih2, j2, ikr, id) else {
                        continue;
                    };
                    let d_id = cs.core_indices[id];
                    let jd = cs.orbs[d_id].j;
                    let c_p = c_cyc1(jr, jd, jh3, j2f, jpf, j_tot);
                    let coef = inv_hatp * c_p;
                    if coef == 0.0 {
                        continue;
                    }
                    for im in 0..nm {
                        let m_id = kap_orbs[ikm][im];
                        for in_ in 0..nn {
                            let n_id = kap_orbs[ikn][in_];
                            let base = (im * nn + in_) * nr;
                            let mut acc = 0.0;
                            for ir in 0..nr {
                                acc += v_vec[ir] * t3[base + ir];
                            }
                            add_double(d_id, h3_id, j_p, m_id, n_id, coef * acc);
                        }
                    }
                }
            }
        }

        // Scatter `f_ov * T3 -> Double` (3 hole peels in `b2_holes`: spectator `ih3` matches `r`)
        for &(ih1, ih2, ih3, j2, w_h) in &b2_holes {
            let (h1_id, h2_id, h3_id) =
                (cs.core_indices[ih1], cs.core_indices[ih2], cs.core_indices[ih3]);
            let Some(ik_h3) = kap_of_core[ih3] else {
                continue;
            };
            let nr = kap_orbs[ik_h3].len();
            let coef = -3.0 * w_h / hat(j2 as f64).powi(2);
            for (ikm, ikn, j_p, ikr, t3) in t3_full.iter() {
                if j_p != j2 || ikr != ik_h3 {
                    continue;
                }
                let (nm, nn) = (kap_orbs[ikm].len(), kap_orbs[ikn].len());
                for im in 0..nm {
                    let m_id = kap_orbs[ikm][im];
                    for in_ in 0..nn {
                        let n_id = kap_orbs[ikn][in_];
                        let base = (im * nn + in_) * nr;
                        let mut acc = 0.0;
                        for (ir, &r_id) in kap_orbs[ikr].iter().enumerate() {
                            let fv = h.f(h3_id, r_id);
                            if fv != 0.0 {
                                acc += fv * t3[base + ir];
                            }
                        }
                        add_double(h1_id, h2_id, j2, m_id, n_id, coef * acc);
                    }
                }
            }
        }
        let _ = jhf;
        Ok((loc_rhs, loc_y2))
    };

    let mut rhs = vec![0.0_f64; even.basis.diagonal.len()];
    let mut y2_core: DirectValMap = BTreeMap::new();
    #[cfg(not(target_arch = "wasm32"))]
    let batch_size = rayon::current_num_threads().max(1);
    #[cfg(target_arch = "wasm32")]
    let batch_size = 1usize;
    for chunk in hole_triples.chunks(batch_size) {
        #[cfg(not(target_arch = "wasm32"))]
        let blocks: Vec<Result<(Vec<f64>, DirectValMap)>> =
            chunk.par_iter().map(eval_triple).collect();
        #[cfg(target_arch = "wasm32")]
        let blocks: Vec<Result<(Vec<f64>, DirectValMap)>> = chunk.iter().map(eval_triple).collect();
        for blk in blocks {
            let (r, y2) = blk?;
            for (dst, src) in rhs.iter_mut().zip(r) {
                *dst += src;
            }
            for (key, vals) in y2 {
                let dst = y2_core.entry(key).or_insert_with(|| vec![0.0_f64; vals.len()]);
                for (d, s) in dst.iter_mut().zip(vals) {
                    *d += s;
                }
            }
        }
    }
    let dt = if rhs.iter().all(|&x| x == 0.0) {
        vec![0.0; rhs.len()]
    } else {
        solver::linear(&even.basis.diagonal, &rhs, 1e-14, |x| even.apply(x))?
    };
    let core_energy_relax = super::core_energy_relax(h, &even.basis, &dt);
    let y1_core = rhs[..ns].to_vec();
    Ok((dt, core_energy_relax, y1_core, y2_core))
}

/// Convert `EaRoot` doubles into un-normalized `S2_J[(ib, j_pair, iks, ikr)]` -> `Mat(ns, nr)`.
pub(in crate::dcb::cc) fn unpack_ea_doubles(
    cs: &CoulombSpace,
    kappas: &[i32],
    kap_orbs: &[Vec<usize>],
    core_pos: &[usize],
    sector: &EaHamiltonian<'_>,
    amp: &[f64],
) -> ValPairMap {
    let jv = j_from_kappa(sector.kappa);
    let hat_jv = hat(jv);
    let mut map: ValPairMap = BTreeMap::new();
    for (p, &val) in sector.pairs.iter().zip(&amp[sector.singles.len()..]) {
        if val == 0.0 {
            continue;
        }
        let ib = core_pos[p.i];
        let j_pair = p.jp;
        let ji = cs.orbs[p.i].j;
        let fac = phase_f(j_pair as f64 + ji - jv + 1.0) * hat_jv
            / (hat(j_pair as f64) * pair_norm(p.a, p.b));
        let u = fac * val;
        let iks = kappas.iter().position(|&k| k == cs.orbs[p.a].kappa).unwrap();
        let ikr = kappas.iter().position(|&k| k == cs.orbs[p.b].kappa).unwrap();
        let is_ = kap_orbs[iks].iter().position(|&o| o == p.a).unwrap();
        let ir = kap_orbs[ikr].iter().position(|&o| o == p.b).unwrap();
        let ns = kap_orbs[iks].len();
        let nr = kap_orbs[ikr].len();
        map.entry((ib, j_pair, iks, ikr)).or_insert_with(|| Mat::zeros(ns, nr))[(is_, ir)] = u;
        if p.a != p.b {
            let ex = -phase_f(cs.orbs[p.a].j + cs.orbs[p.b].j - j_pair as f64);
            map.entry((ib, j_pair, ikr, iks)).or_insert_with(|| Mat::zeros(nr, ns))[(ir, is_)] =
                ex * u;
        }
    }
    map
}

/// Build the exact `I_pp` (`W_vv_vv R1` + `down_pp * R2` + `(G_oovv R1) * T2`) and `I_ph`
/// (`W_ov_ov R1` + `down_pp * R2` + `down_hh * R2` + `(G_oovv R1) * T2`) intermediates.
#[allow(clippy::too_many_arguments)]
pub(super) fn build_ea_intermediates(
    h: &RadialHBar<'_>,
    core: &EaCoreTriples,
    kappa_v: i32,
    r1_active: &[(usize, f64)],
    r2_j: &ValPairMap,
) -> (VppMap, ValHcVecMap) {
    let cs = h.cs;
    let nc = cs.core_indices.len();
    let kappas = &core.kappas;
    let n_kap = kappas.len();
    let jv = j_from_kappa(kappa_v);
    let lv = l_from_kappa(kappa_v);

    // 1. `I_pp`: `W_vv_vv * R1`
    let mut i_pp = build_v_pp_linear_comb_gemm(
        cs,
        Some(&h.core.hbar.t1_coul),
        kappas,
        &core.b_vv_t1,
        core.j_pair_max,
        r1_active,
        true,
    );

    // 2. `I_pp`: `(G_oovv * R1) * T2`
    if !r1_active.is_empty() {
        for ia in 0..nc {
            let a = cs.core_indices[ia];
            let oa = &cs.orbs[a];
            for ib in ia..nc {
                let b = cs.core_indices[ib];
                let ob = &cs.orbs[b];
                let sym = if ia == ib { 0.5 } else { 1.0 };
                let j_lo = (oa.j - ob.j).abs().round() as usize;
                let j_hi = (oa.j + ob.j).round() as usize;
                for j_p in j_lo..=j_hi {
                    if ia == ib && !j_p.is_multiple_of(2) {
                        continue;
                    }
                    let jf = j_p as f64;
                    // Build `gr1[iks][is] = sum_{x} oovv_J(a, b; x, s) * r1(x)`
                    let mut gr1: Vec<Option<Vec<f64>>> = vec![None; n_kap];
                    let mut any_gr1 = false;
                    for (iks, &ks) in kappas.iter().enumerate() {
                        let js = j_from_kappa(ks);
                        let ls = l_from_kappa(ks);
                        if (lv + ls) % 2 != (oa.l + ob.l) % 2
                            || jf < (jv - js).abs() - 1.0e-9
                            || jf > jv + js + 1.0e-9
                        {
                            continue;
                        }
                        let vs = &core.kap_orbs[iks];
                        let mut vec = vec![0.0; vs.len()];
                        let mut nz = false;
                        for (is_, &s_id) in vs.iter().enumerate() {
                            let mut acc = 0.0;
                            for &(r_orb, rv) in r1_active {
                                acc += rv * unnorm_oovv(h, j_p, a, b, r_orb, s_id);
                            }
                            if acc.abs() > 1.0e-18 {
                                vec[is_] = sym * acc;
                                nz = true;
                            }
                        }
                        if nz {
                            gr1[iks] = Some(vec);
                            any_gr1 = true;
                        }
                    }
                    if !any_gr1 {
                        continue;
                    }
                    for ikm in 0..n_kap {
                        let nm = core.kap_orbs[ikm].len();
                        for ikn in 0..n_kap {
                            let Some(t_mat) = core.t2_j.get(ia, ib, j_p, ikm, ikn) else {
                                continue;
                            };
                            let nn = core.kap_orbs[ikn].len();
                            for (iks, vec_opt) in gr1.iter().enumerate() {
                                let Some(vec) = vec_opt else { continue };
                                let ns_k = vec.len();
                                let dst = i_pp
                                    .entry((j_p, ikm, ikn, iks))
                                    .or_insert_with(|| Mat::zeros(nm * nn, ns_k));
                                for im in 0..nm {
                                    for in_ in 0..nn {
                                        let tv = t_mat[(im, in_)];
                                        if tv != 0.0 {
                                            let row = im * nn + in_;
                                            for (is_, &gv) in vec.iter().enumerate() {
                                                dst[(row, is_)] += tv * gv;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 3. `I_pp`: `down_pp * R2`
    let k_max = ((jv + kappas.iter().map(|&k| j_from_kappa(k)).fold(0.0_f64, f64::max)).round()
        as usize)
        .max(core.j_pair_max);
    let mut r2_ph: BTreeMap<(usize, usize, usize, usize), Mat<f64>> = BTreeMap::new();
    for (&(ia_c, j2, ikn, ika), r_mat) in r2_j {
        let ji = cs.orbs[cs.core_indices[ia_c]].j;
        let jn = j_from_kappa(kappas[ikn]);
        let ja = j_from_kappa(kappas[ika]);
        let j2f = j2 as f64;
        let (nn, na) = (r_mat.nrows(), r_mat.ncols());
        let k_lo = ((jn - jv).abs().max((ji - ja).abs())).round() as usize;
        let k_hi = ((jn + jv).min(ji + ja)).round() as usize;
        for k in k_lo..=k_hi {
            let w6 = wigner6j(jn, ja, j2f, ji, jv, k as f64);
            if w6 == 0.0 {
                continue;
            }
            let wt = phase_f(jv + ja + j2f + k as f64) * (2 * j2 + 1) as f64 * w6;
            let dst = r2_ph.entry((k, ikn, ika, ia_c)).or_insert_with(|| Mat::zeros(nn, na));
            for c in 0..na {
                for r in 0..nn {
                    dst[(r, c)] += wt * r_mat[(r, c)];
                }
            }
        }
    }
    {
        let mut g_ph: BTreeMap<(usize, usize, usize, usize, usize), Mat<f64>> = BTreeMap::new();
        for ia_c in 0..nc {
            let ji = cs.orbs[cs.core_indices[ia_c]].j;
            let dpp = &core.down_pp_a[ia_c];
            for j2 in 0..=core.j_pair_max {
                let j2f = j2 as f64;
                for ikm in 0..n_kap {
                    let jm = j_from_kappa(kappas[ikm]);
                    let nm = core.kap_orbs[ikm].len();
                    for ika in 0..n_kap {
                        let ja = j_from_kappa(kappas[ika]);
                        let na = core.kap_orbs[ika].len();
                        let k_lo = (ji - ja).abs().round() as usize;
                        let k_hi = (ji + ja).round() as usize;
                        for iks in 0..n_kap {
                            let Some(g_mat) = dpp.get(j2, ikm, ika, iks) else {
                                continue;
                            };
                            let js = j_from_kappa(kappas[iks]);
                            let ns = g_mat.ncols();
                            let k_lo2 = k_lo.max((jm - js).abs().round() as usize);
                            let k_hi2 = k_hi.min((jm + js).round() as usize);
                            for k in k_lo2..=k_hi2 {
                                let w6 = wigner6j(js, ji, j2f, ja, jm, k as f64);
                                if w6 == 0.0 {
                                    continue;
                                }
                                let wt =
                                    -phase_f(jm + ja + j2f + k as f64) * (2 * j2 + 1) as f64 * w6;
                                let dst = g_ph
                                    .entry((k, iks, ikm, ika, ia_c))
                                    .or_insert_with(|| Mat::zeros(ns * nm, na));
                                for im in 0..nm {
                                    for ia_l in 0..na {
                                        let row_g = im * na + ia_l;
                                        for is_ in 0..ns {
                                            dst[(is_ * nm + im, ia_l)] += wt * g_mat[(row_g, is_)];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        for k in 0..=k_max {
            let fac_k = (2 * k + 1) as f64;
            for iks in 0..n_kap {
                let ns = core.kap_orbs[iks].len();
                let js = j_from_kappa(kappas[iks]);
                for ikm in 0..n_kap {
                    let nm = core.kap_orbs[ikm].len();
                    let jm = j_from_kappa(kappas[ikm]);
                    for ikn in 0..n_kap {
                        let nn = core.kap_orbs[ikn].len();
                        let jn = j_from_kappa(kappas[ikn]);
                        let mut m_k = Mat::<f64>::zeros(ns * nm, nn);
                        let mut any = false;
                        for ia_c in 0..nc {
                            for ika in 0..n_kap {
                                let Some(gm) = g_ph.get(&(k, iks, ikm, ika, ia_c)) else {
                                    continue;
                                };
                                let Some(rm) = r2_ph.get(&(k, ikn, ika, ia_c)) else {
                                    continue;
                                };
                                crate::linalg::matmul_tr_b_add(&mut m_k, fac_k, gm, rm);
                                any = true;
                            }
                        }
                        if !any {
                            continue;
                        }
                        let jp_lo = (js - jn).abs().round() as usize;
                        let jp_hi = (js + jn).round() as usize;
                        for j_p in jp_lo..=jp_hi {
                            let jpf = j_p as f64;
                            if jpf < (jm - jv).abs() - 1.0e-9 || jpf > jm + jv + 1.0e-9 {
                                continue;
                            }
                            let w6 = wigner6j(js, jn, jpf, jv, jm, k as f64);
                            if w6 == 0.0 {
                                continue;
                            }
                            let wt = -phase_f(jn + jv) * w6;
                            let ex = -phase_f(js + jn - jpf);
                            {
                                let d1 = i_pp
                                    .entry((j_p, iks, ikn, ikm))
                                    .or_insert_with(|| Mat::zeros(ns * nn, nm));
                                for is_ in 0..ns {
                                    for im in 0..nm {
                                        let r_sm = is_ * nm + im;
                                        for in_ in 0..nn {
                                            d1[(is_ * nn + in_, im)] += wt * m_k[(r_sm, in_)];
                                        }
                                    }
                                }
                            }
                            {
                                let d2 = i_pp
                                    .entry((j_p, ikn, iks, ikm))
                                    .or_insert_with(|| Mat::zeros(nn * ns, nm));
                                for is_ in 0..ns {
                                    for im in 0..nm {
                                        let r_sm = is_ * nm + im;
                                        for in_ in 0..nn {
                                            d2[(in_ * ns + is_, im)] += ex * wt * m_k[(r_sm, in_)];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 4. `I_ph[(ia, j2, ikm, ic)]`: `W_ov_ov R1` + `(G_oovv R1) T2` + `down_pp R2` + `down_hh R2`
    let mut i_ph: ValHcVecMap = ValHcVecMap::new();
    let mut add_ph = |ia: usize, j2: usize, ikm: usize, ic: usize, im: usize, val: f64| {
        if val.abs() > 1.0e-18 {
            let v = i_ph
                .entry((ia, j2, ikm, ic))
                .or_insert_with(|| vec![0.0; core.kap_orbs[ikm].len()]);
            v[im] += val;
        }
    };

    // 4a. `W_ov_ov * R1`
    if !r1_active.is_empty() {
        for ia in 0..nc {
            let a = cs.core_indices[ia];
            let oa = &cs.orbs[a];
            let par_va = (lv + oa.l) % 2;
            let j_lo = (jv - oa.j).abs().round() as usize;
            let j_hi = (jv + oa.j).round() as usize;
            for j2 in j_lo..=j_hi {
                let jf = j2 as f64;
                for ic in 0..nc {
                    let c = cs.core_indices[ic];
                    let oc = &cs.orbs[c];
                    for (ikm, &km) in kappas.iter().enumerate() {
                        let (lm, jm) = (l_from_kappa(km), j_from_kappa(km));
                        if (lm + oc.l) % 2 != par_va
                            || jf < (jm - oc.j).abs() - 1.0e-9
                            || jf > jm + oc.j + 1.0e-9
                        {
                            continue;
                        }
                        for (im, &m_id) in core.kap_orbs[ikm].iter().enumerate() {
                            let mut acc = 0.0;
                            for &(r_orb, coef) in r1_active {
                                acc += coef * unnorm_g(h, j2, m_id, c, r_orb, a);
                            }
                            add_ph(ia, j2, ikm, ic, im, acc);
                        }
                    }
                }
            }
        }
    }

    // 4b. `down_pp * R2`: `I_ph(m, c; v, a)_{J_p} = 0.5 * sum_{p,q} r2_j[ia](p,q; v,a)_{J_p} * down_pp_a[ic](p,q; m,c)_{J_p}`
    for (&(ia, j_p, ika, ikb), r_mat) in r2_j {
        let (na, nb) = (r_mat.nrows(), r_mat.ncols());
        for ic in 0..nc {
            for ikm in 0..n_kap {
                let Some(g_mat) = core.down_pp_a[ic].get(j_p, ika, ikb, ikm) else {
                    continue;
                };
                let nm = core.kap_orbs[ikm].len();
                for im in 0..nm {
                    let mut acc = 0.0;
                    for ia_l in 0..na {
                        for ib_l in 0..nb {
                            acc += r_mat[(ia_l, ib_l)] * g_mat[(ia_l * nb + ib_l, im)];
                        }
                    }
                    add_ph(ia, j_p, ikm, ic, im, 0.5 * acc);
                }
            }
        }
    }

    // 4c. `down_hh * R2`: `(c, h; b, a)_{jp} * (m, b; v, h)_{jr} -> (m, c; v, a)_{j2}`
    {
        let mut ghh_ph: BTreeMap<(usize, usize, usize, usize, usize), Vec<f64>> = BTreeMap::new();
        for ic in 0..nc {
            let jc = cs.orbs[cs.core_indices[ic]].j;
            for ih in 0..nc {
                let jh = cs.orbs[cs.core_indices[ih]].j;
                let j_lo = (jc - jh).abs().round() as usize;
                let j_hi = (jc + jh).round().min(core.j_pair_max as f64) as usize;
                for j_p in j_lo..=j_hi {
                    let jpf = j_p as f64;
                    for ikb in 0..n_kap {
                        let jb = j_from_kappa(kappas[ikb]);
                        let k_lo_h = (jh - jb).abs().round() as usize;
                        let k_hi_h = (jh + jb).round() as usize;
                        for ia in 0..nc {
                            let Some(vec) = core.down_hc_ab.get(ic, ih, j_p, ikb, ia) else {
                                continue;
                            };
                            let ja = cs.orbs[cs.core_indices[ia]].j;
                            let nb = vec.len();
                            let k_lo = k_lo_h.max((jc - ja).abs().round() as usize);
                            let k_hi = k_hi_h.min((jc + ja).round() as usize);
                            for k in k_lo..=k_hi {
                                let w6 = wigner6j(jc, jh, jpf, jb, ja, k as f64);
                                if w6 == 0.0 {
                                    continue;
                                }
                                let wt = (2 * j_p + 1) as f64
                                    * phase_f(jb + ja - jpf)
                                    * phase_f(jh + ja + jpf + k as f64)
                                    * phase_f(jb - jh)
                                    * w6;
                                let dst = ghh_ph
                                    .entry((k, ic, ia, ikb, ih))
                                    .or_insert_with(|| vec![0.0; nb]);
                                for ib_l in 0..nb {
                                    dst[ib_l] += wt * vec[ib_l];
                                }
                            }
                        }
                    }
                }
            }
        }
        for k in 0..=k_max {
            let fac_k = (2 * k + 1) as f64;
            for ic in 0..nc {
                let jc = cs.orbs[cs.core_indices[ic]].j;
                for ia in 0..nc {
                    let ja = cs.orbs[cs.core_indices[ia]].j;
                    for ikm in 0..n_kap {
                        let jm = j_from_kappa(kappas[ikm]);
                        let nm = core.kap_orbs[ikm].len();
                        let mut m_k = vec![0.0_f64; nm];
                        let mut any = false;
                        for ih in 0..nc {
                            for ikb in 0..n_kap {
                                let Some(gv) = ghh_ph.get(&(k, ic, ia, ikb, ih)) else {
                                    continue;
                                };
                                let Some(rm) = r2_ph.get(&(k, ikm, ikb, ih)) else {
                                    continue;
                                };
                                for im in 0..nm {
                                    let mut dot = 0.0;
                                    for (ib_l, &g) in gv.iter().enumerate() {
                                        dot += g * rm[(im, ib_l)];
                                    }
                                    m_k[im] += fac_k * dot;
                                }
                                any = true;
                            }
                        }
                        if !any {
                            continue;
                        }
                        let j2_lo = (jm - jc).abs().max((jv - ja).abs()).round() as usize;
                        let j2_hi = (jm + jc).min(jv + ja).round() as usize;
                        for j2 in j2_lo..=j2_hi {
                            let j2f = j2 as f64;
                            let w6 = wigner6j(jc, jm, j2f, jv, ja, k as f64);
                            if w6 == 0.0 {
                                continue;
                            }
                            let wt = phase_f(jm + jv) * phase_f(jm + jc - j2f) * w6;
                            for (im, &val) in m_k.iter().enumerate() {
                                add_ph(ia, j2, ikm, ic, im, wt * val);
                            }
                        }
                    }
                }
            }
        }
    }

    // 4d. `(G_oovv * R1) * T2`: `(c, h; v, b)_{jp} * (m, b; a, h)_{jr} -> (m, c; v, a)_{j2}`
    if !r1_active.is_empty() {
        let mut gr1_ph: BTreeMap<(usize, usize, usize, usize), Vec<f64>> = BTreeMap::new();
        for ic in 0..nc {
            let jc = cs.orbs[cs.core_indices[ic]].j;
            for ih in 0..nc {
                let jh = cs.orbs[cs.core_indices[ih]].j;
                let j_lo = (jc - jh).abs().round() as usize;
                let j_hi = (jc + jh).round() as usize;
                for j_p in j_lo..=j_hi {
                    if ic == ih && !j_p.is_multiple_of(2) {
                        continue;
                    }
                    let jpf = j_p as f64;
                    for (ikb, &kb) in kappas.iter().enumerate() {
                        let jb = j_from_kappa(kb);
                        let nb = core.kap_orbs[ikb].len();
                        let k_lo = ((jc - jv).abs().max((jh - jb).abs())).round() as usize;
                        let k_hi = ((jc + jv).min(jh + jb)).round() as usize;
                        let mut gr1_j = vec![0.0; nb];
                        let mut any = false;
                        for (ib_l, &b_id) in core.kap_orbs[ikb].iter().enumerate() {
                            let mut acc = 0.0;
                            for &(r_orb, rv) in r1_active {
                                acc += rv
                                    * unnorm_oovv(
                                        h,
                                        j_p,
                                        cs.core_indices[ic],
                                        cs.core_indices[ih],
                                        r_orb,
                                        b_id,
                                    );
                            }
                            if acc.abs() > 1.0e-18 {
                                gr1_j[ib_l] = acc;
                                any = true;
                            }
                        }
                        if !any {
                            continue;
                        }
                        for k in k_lo..=k_hi {
                            let w6 = wigner6j(jc, jh, jpf, jb, jv, k as f64);
                            if w6 == 0.0 {
                                continue;
                            }
                            let wt = (2 * j_p + 1) as f64
                                * phase_f(jh + jv + jpf + k as f64)
                                * phase_f(jb - jh)
                                * w6;
                            let dst =
                                gr1_ph.entry((k, ikb, ih, ic)).or_insert_with(|| vec![0.0; nb]);
                            for (ib_l, &g) in gr1_j.iter().enumerate() {
                                dst[ib_l] += wt * g;
                            }
                        }
                    }
                }
            }
        }
        let mut t2_ph: BTreeMap<(usize, usize, usize, usize, usize), Mat<f64>> = BTreeMap::new();
        for ia in 0..nc {
            let ja = cs.orbs[cs.core_indices[ia]].j;
            for ih in 0..nc {
                let jh = cs.orbs[cs.core_indices[ih]].j;
                let j_lo = (ja - jh).abs().round() as usize;
                let j_hi = (ja + jh).round().min(core.j_pair_max as f64) as usize;
                for j_r in j_lo..=j_hi {
                    let jrf = j_r as f64;
                    for ikm in 0..n_kap {
                        let jm = j_from_kappa(kappas[ikm]);
                        let k_lo_m = (jm - ja).abs().round() as usize;
                        let k_hi_m = (jm + ja).round() as usize;
                        for ikb in 0..n_kap {
                            let Some(t_mat) = core.t2_j.get(ia, ih, j_r, ikm, ikb) else {
                                continue;
                            };
                            let jb = j_from_kappa(kappas[ikb]);
                            let (nm, nb) = (t_mat.nrows(), t_mat.ncols());
                            let k_lo = k_lo_m.max((jh - jb).abs().round() as usize);
                            let k_hi = k_hi_m.min((jh + jb).round() as usize);
                            for k in k_lo..=k_hi {
                                let w6 = wigner6j(jm, jb, jrf, jh, ja, k as f64);
                                if w6 == 0.0 {
                                    continue;
                                }
                                let wt =
                                    (2 * j_r + 1) as f64 * phase_f(jb + ja + jrf + k as f64) * w6;
                                let dst = t2_ph
                                    .entry((k, ikm, ia, ikb, ih))
                                    .or_insert_with(|| Mat::zeros(nm, nb));
                                for c in 0..nb {
                                    for r in 0..nm {
                                        dst[(r, c)] += wt * t_mat[(r, c)];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        for (&(k, ikb, ih, ic), gv) in &gr1_ph {
            let jc = cs.orbs[cs.core_indices[ic]].j;
            let fac_k = (2 * k + 1) as f64;
            for ia in 0..nc {
                let ja = cs.orbs[cs.core_indices[ia]].j;
                for ikm in 0..n_kap {
                    let Some(tm) = t2_ph.get(&(k, ikm, ia, ikb, ih)) else { continue };
                    let jm = j_from_kappa(kappas[ikm]);
                    let nm = tm.nrows();
                    let mut m_k = vec![0.0_f64; nm];
                    for im in 0..nm {
                        let mut dot = 0.0;
                        for (ib_l, &g) in gv.iter().enumerate() {
                            dot += g * tm[(im, ib_l)];
                        }
                        m_k[im] = fac_k * dot;
                    }
                    let j2_lo = (jm - jc).abs().max((jv - ja).abs()).round() as usize;
                    let j2_hi = (jm + jc).min(jv + ja).round() as usize;
                    for j2 in j2_lo..=j2_hi {
                        let j2f = j2 as f64;
                        let w6 = wigner6j(jc, jm, j2f, ja, jv, k as f64);
                        if w6 == 0.0 {
                            continue;
                        }
                        let wt =
                            phase_f(jm + ja) * phase_f(jm + jc - j2f) * phase_f(jv + ja - j2f) * w6;
                        for (im, &val) in m_k.iter().enumerate() {
                            add_ph(ia, j2, ikm, ic, im, wt * val);
                        }
                    }
                }
            }
        }
    }

    (i_pp, i_ph)
}

/// Evaluate exact spherical `EA-EOM-CCSD(T)(a)*` triples shifts `(star, ground_direct, ground_relax)`.
pub(super) fn eval_ea_triples<'a>(
    sector: &EaHamiltonian<'a>,
    core: &EaCoreTriples,
    relax_ctx: Option<(&Sector<'a>, &Arc<EaHRows>)>,
    root: &EaRoot,
) -> Result<EaTriples> {
    let h = &sector.hbar;
    let cs = h.cs;
    let nc = cs.core_indices.len();
    let kappas = &core.kappas;
    let n_kap = kappas.len();
    let jv = j_from_kappa(sector.kappa);
    let lv = l_from_kappa(sector.kappa);
    let two_jv_p1 = 2.0 * jv + 1.0;
    let ik_v_opt = kappas.iter().position(|&k| k == sector.kappa);
    let nv_kv = ik_v_opt.map_or(0, |ik| core.kap_orbs[ik].len());

    // 1. Unpack singles `r1_active`, `l1_kv` and doubles `r2_j`, `l2_j`.
    let r1_active: Vec<(usize, f64)> = sector
        .singles
        .iter()
        .zip(&root.right)
        .filter_map(|(&orb, &v)| (v.abs() > 1.0e-18).then_some((orb, v)))
        .collect();
    let mut l1_kv = vec![0.0_f64; nv_kv];
    if let Some(ik_v) = ik_v_opt {
        for (&orb, &v) in sector.singles.iter().zip(&root.left) {
            if let Some(pos) = core.kap_orbs[ik_v].iter().position(|&o| o == orb) {
                l1_kv[pos] = v;
            }
        }
    }
    let r2_j = unpack_ea_doubles(cs, kappas, &core.kap_orbs, &core.core_pos, sector, &root.right);
    let l2_j = unpack_ea_doubles(cs, kappas, &core.kap_orbs, &core.core_pos, sector, &root.left);

    // 2. Build 1-destroy `R`-side intermediates `i_pp` and `i_ph`.
    let (i_pp, i_ph) = build_ea_intermediates(h, core, sector.kappa, &r1_active, &r2_j);

    // 3. Parallel `3p2h` Schur complement over `(ia <= ib, j_h)` hole pairs.
    let mut hole_groups = Vec::new();
    for ia in 0..nc {
        let oa = &cs.orbs[cs.core_indices[ia]];
        for ib in ia..nc {
            let ob = &cs.orbs[cs.core_indices[ib]];
            let jh_lo = (oa.j - ob.j).abs().round() as usize;
            let jh_hi = (oa.j + ob.j).round() as usize;
            for j_h in jh_lo..=jh_hi {
                if ia == ib && !j_h.is_multiple_of(2) {
                    continue;
                }
                hole_groups.push((ia, ib, j_h));
            }
        }
    }

    let eval_hole_group = |&(ia, ib, j_h): &(usize, usize, usize)| -> Result<f64> {
        let oa = &cs.orbs[cs.core_indices[ia]];
        let ob = &cs.orbs[cs.core_indices[ib]];
        let jhf = j_h as f64;
        let par_tot = (oa.l + ob.l + lv) % 2;
        let e_hole = root.energy + oa.energy_au + ob.energy_au;
        let sym_ab = if ia == ib { 1.0 } else { 2.0 };
        let ab_perms: &[(usize, usize, f64)] = if ia == ib {
            &[(ia, ia, 2.0)]
        } else {
            &[(ia, ib, 1.0), (ib, ia, -phase_f(oa.j + ob.j - jhf))]
        };

        let jt2_lo = ((jhf - jv).abs() * 2.0).round() as usize;
        let jt2_hi = ((jhf + jv) * 2.0).round() as usize;
        let mut jt2_list = Vec::new();
        let mut jt2 = jt2_lo;
        while jt2 <= jt2_hi {
            jt2_list.push(jt2);
            jt2 += 2;
        }
        let n_jt = jt2_list.len();
        let jtot_list: Vec<f64> = jt2_list.iter().map(|&x| 0.5 * (x as f64)).collect();

        let mut u_r: Vec<FlatTripleBlocks> =
            (0..n_jt).map(|_| FlatTripleBlocks::new(n_kap, core.j_pair_max)).collect();
        let mut u_l: Vec<FlatTripleBlocks> =
            (0..n_jt).map(|_| FlatTripleBlocks::new(n_kap, core.j_pair_max)).collect();
        let mut active_jts = Vec::with_capacity(n_jt);
        let mut prod_buf: Vec<f64> = Vec::new();

        for ikm in 0..n_kap {
            let km = kappas[ikm];
            let (lm, jm) = (l_from_kappa(km), j_from_kappa(km));
            let nm = core.kap_energies[ikm].len();
            for ikn in ikm..n_kap {
                let kn = kappas[ikn];
                let (ln, jn) = (l_from_kappa(kn), j_from_kappa(kn));
                let nn = core.kap_energies[ikn].len();
                let jp_lo = (jm - jn).abs().round() as usize;
                let jp_hi = (jm + jn).round() as usize;
                let n_rows = nm * nn;
                for ikr in 0..n_kap {
                    let kr = kappas[ikr];
                    if (lm + ln + l_from_kappa(kr)) % 2 != par_tot {
                        continue;
                    }
                    let jr = j_from_kappa(kr);
                    let nr = core.kap_energies[ikr].len();
                    let blk_len = n_rows * nr;
                    for j_p in jp_lo..=jp_hi {
                        let jpf = j_p as f64;
                        active_jts.clear();
                        for (i_jt, &j_tot) in jtot_list.iter().enumerate() {
                            if j_tot >= (jpf - jr).abs() - 1.0e-9 && j_tot <= jpf + jr + 1.0e-9 {
                                active_jts.push(i_jt);
                            }
                        }
                        if active_jts.is_empty() {
                            continue;
                        }

                        // D1 / L1: `pp_a * s2_j`
                        for &(ih1, ih2, pab) in ab_perms {
                            let jh1 = cs.orbs[cs.core_indices[ih1]].j;
                            let jh2 = cs.orbs[cs.core_indices[ih2]].j;
                            let j2_lo = (jv - jh2).abs().round() as usize;
                            let j2_hi = (jv + jh2).round() as usize;
                            for (iks, &ks) in kappas.iter().enumerate() {
                                let js = j_from_kappa(ks);
                                for (v_opt, s_map, out_all) in [
                                    (core.up_pp_a[ih1].get(j_p, ikm, ikn, iks), &r2_j, &mut u_r),
                                    (core.down_pp_a[ih1].get(j_p, ikm, ikn, iks), &l2_j, &mut u_l),
                                ] {
                                    let Some(v_mat) = v_opt else { continue };
                                    for j2 in j2_lo..=j2_hi {
                                        let Some(s_mat) = s_map.get(&(ih2, j2, iks, ikr)) else {
                                            continue;
                                        };
                                        let j2f = j2 as f64;
                                        let mut jts = Vec::new();
                                        for &i_jt in &active_jts {
                                            let j_tot = jtot_list[i_jt];
                                            let c_h = pab
                                                * phase_f(jh2 + jv - j2f)
                                                * c_cyc1(jh1, jh2, jv, jhf, j2f, j_tot);
                                            let c_p = phase_f(jh1 + js - jpf)
                                                * c_cyc1(jh1, js, jr, jpf, j2f, j_tot);
                                            let c = c_h * c_p;
                                            if c.abs() > 1.0e-18 {
                                                jts.push((i_jt, c));
                                            }
                                        }
                                        if jts.is_empty() {
                                            continue;
                                        }
                                        let ns_k = v_mat.ncols();
                                        prod_buf.clear();
                                        prod_buf.resize(n_rows * nr, 0.0);
                                        for row in 0..n_rows {
                                            let p_base = row * nr;
                                            for is_ in 0..ns_k {
                                                let vv = v_mat[(row, is_)];
                                                if vv != 0.0 {
                                                    for ir in 0..nr {
                                                        prod_buf[p_base + ir] +=
                                                            vv * s_mat[(is_, ir)];
                                                    }
                                                }
                                            }
                                        }
                                        for (i_jt, c) in jts {
                                            let dst = out_all[i_jt]
                                                .entry_mut(ikm, ikn, j_p, ikr, blk_len);
                                            for (d, &p) in dst.iter_mut().zip(&prod_buf) {
                                                *d += c * p;
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        // D2 / L2: `hc_ab * s2_j`
                        for ic in 0..nc {
                            let jc = cs.orbs[cs.core_indices[ic]].j;
                            let ph = phase_f(jv + jc - jpf);
                            for (v_opt, s_map, out_all) in [
                                (core.up_hc_ab.get(ia, ib, j_h, ikr, ic), &r2_j, &mut u_r),
                                (core.down_hc_ab.get(ia, ib, j_h, ikr, ic), &l2_j, &mut u_l),
                            ] {
                                let Some(v_vec) = v_opt else { continue };
                                let Some(s_mat) = s_map.get(&(ic, j_p, ikm, ikn)) else {
                                    continue;
                                };
                                for &i_jt in &active_jts {
                                    let c = ph * c_cyc1(jr, jc, jv, jhf, jpf, jtot_list[i_jt]);
                                    if c.abs() < 1.0e-18 {
                                        continue;
                                    }
                                    let dst = out_all[i_jt].entry_mut(ikm, ikn, j_p, ikr, blk_len);
                                    for im in 0..nm {
                                        for in_ in 0..nn {
                                            let sv = c * s_mat[(im, in_)];
                                            if sv != 0.0 {
                                                let base = (im * nn + in_) * nr;
                                                for ir in 0..nr {
                                                    dst[base + ir] += sv * v_vec[ir];
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        // L3: `oovv * L1`
                        if j_p == j_h && ik_v_opt == Some(ikr) {
                            if let Some(v_mat) = core.oovv_j.get(ia, ib, j_h, ikm, ikn) {
                                for &i_jt in &active_jts {
                                    let dst = u_l[i_jt].entry_mut(ikm, ikn, j_p, ikr, blk_len);
                                    for im in 0..nm {
                                        for in_ in 0..nn {
                                            let vv = v_mat[(im, in_)];
                                            if vv != 0.0 {
                                                let base = (im * nn + in_) * nr;
                                                for ir in 0..nr {
                                                    dst[base + ir] += vv * l1_kv[ir];
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        // L4: `f_ov(a, r) * L2_J(m, n; v, b)`
                        for &(ih1, ih2, pab) in ab_perms {
                            let h1_id = cs.core_indices[ih1];
                            let o1 = &cs.orbs[h1_id];
                            if o1.kappa != kr {
                                continue;
                            }
                            let Some(s_mat) = l2_j.get(&(ih2, j_p, ikm, ikn)) else { continue };
                            let j1 = o1.j;
                            let j2 = cs.orbs[cs.core_indices[ih2]].j;
                            for &i_jt in &active_jts {
                                let c = -pab
                                    * phase_f(j2 + jv - jpf)
                                    * c_cyc1(j1, j2, jv, jhf, jpf, jtot_list[i_jt]);
                                if c.abs() < 1.0e-18 {
                                    continue;
                                }
                                let dst = u_l[i_jt].entry_mut(ikm, ikn, j_p, ikr, blk_len);
                                for im in 0..nm {
                                    for in_ in 0..nn {
                                        let sv = c * s_mat[(im, in_)];
                                        if sv != 0.0 {
                                            let base = (im * nn + in_) * nr;
                                            for (ir, &r_id) in core.kap_orbs[ikr].iter().enumerate()
                                            {
                                                let fv = h.f(h1_id, r_id);
                                                if fv != 0.0 {
                                                    dst[base + ir] += sv * fv;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        // D3: `i_pp * T2_J`
                        for (iks, &ks) in kappas.iter().enumerate() {
                            let Some(v_mat) = i_pp.get(&(j_p, ikm, ikn, iks)) else { continue };
                            let Some(t_mat) = core.t2_j.get(ia, ib, j_h, iks, ikr) else {
                                continue;
                            };
                            let js = j_from_kappa(ks);
                            let ns_k = v_mat.ncols();
                            prod_buf.clear();
                            prod_buf.resize(n_rows * nr, 0.0);
                            for row in 0..n_rows {
                                let p_base = row * nr;
                                for is_ in 0..ns_k {
                                    let vv = v_mat[(row, is_)];
                                    if vv != 0.0 {
                                        for ir in 0..nr {
                                            prod_buf[p_base + ir] += vv * t_mat[(is_, ir)];
                                        }
                                    }
                                }
                            }
                            for &i_jt in &active_jts {
                                let c = c_cyc1(jv, js, jr, jpf, jhf, jtot_list[i_jt]);
                                if c.abs() < 1.0e-18 {
                                    continue;
                                }
                                let dst = u_r[i_jt].entry_mut(ikm, ikn, j_p, ikr, blk_len);
                                for (d, &p) in dst.iter_mut().zip(&prod_buf) {
                                    *d += c * p;
                                }
                            }
                        }

                        // D4: `i_ph * T2_J`
                        for &(ih1, ih2, pab) in ab_perms {
                            let jh1 = cs.orbs[cs.core_indices[ih1]].j;
                            let jh2 = cs.orbs[cs.core_indices[ih2]].j;
                            let j2_lo = (jv - jh1).abs().round() as usize;
                            let j2_hi = (jv + jh1).round() as usize;
                            for ic in 0..nc {
                                let Some(t_mat) = core.t2_j.get(ic, ih2, j_p, ikm, ikn) else {
                                    continue;
                                };
                                let jc = cs.orbs[cs.core_indices[ic]].j;
                                for j2 in j2_lo..=j2_hi {
                                    let Some(v_vec) = i_ph.get(&(ih1, j2, ikr, ic)) else {
                                        continue;
                                    };
                                    let j2f = j2 as f64;
                                    for &i_jt in &active_jts {
                                        let j_tot = jtot_list[i_jt];
                                        let c = -pab
                                            * c_cyc1(jv, jh1, jh2, j2f, jhf, j_tot)
                                            * c_cyc1(jr, jc, jh2, j2f, jpf, j_tot);
                                        if c.abs() < 1.0e-18 {
                                            continue;
                                        }
                                        let dst = u_r[i_jt].entry_mut(ikm, ikn, j_p, ikr, blk_len);
                                        for im in 0..nm {
                                            for in_ in 0..nn {
                                                let tv = c * t_mat[(im, in_)];
                                                if tv != 0.0 {
                                                    let base = (im * nn + in_) * nr;
                                                    for ir in 0..nr {
                                                        dst[base + ir] += tv * v_vec[ir];
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        // Mirror `(ikm, ikn)` -> `(ikn, ikm)`
                        if ikm != ikn {
                            let ex = -phase_f(jm + jn - jpf);
                            for &i_jt in &active_jts {
                                for map in [&mut u_r, &mut u_l] {
                                    if let Some(src) = map[i_jt].get(ikm, ikn, j_p, ikr) {
                                        let mut dst = vec![0.0; blk_len];
                                        for im in 0..nm {
                                            for in_ in 0..nn {
                                                let s0 = (im * nn + in_) * nr;
                                                let d0 = (in_ * nm + im) * nr;
                                                for ir in 0..nr {
                                                    dst[d0 + ir] = ex * src[s0 + ir];
                                                }
                                            }
                                        }
                                        map[i_jt].insert(ikn, ikm, j_p, ikr, dst);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Antisymmetrize & accumulate `star`
        let mut grp_star = 0.0_f64;
        for (i_jt, &jt2) in jt2_list.iter().enumerate() {
            let j_tot = jtot_list[i_jt];
            let sec_wt = sym_ab * (jt2 as f64 + 1.0) / (12.0 * two_jv_p1);
            let mut l_blk = Vec::new();
            let mut r_blk = Vec::new();
            for ikm in 0..n_kap {
                let km = kappas[ikm];
                let (lm, jm) = (l_from_kappa(km), j_from_kappa(km));
                let em_v = &core.kap_energies[ikm];
                let nm = em_v.len();
                for ikn in ikm..n_kap {
                    let kn = kappas[ikn];
                    let (ln, jn) = (l_from_kappa(kn), j_from_kappa(kn));
                    let en_v = &core.kap_energies[ikn];
                    let nn = en_v.len();
                    let jp_lo = (jm - jn).abs().round() as usize;
                    let jp_hi = (jm + jn).round() as usize;
                    for ikr in ikn..n_kap {
                        let kr = kappas[ikr];
                        if (lm + ln + l_from_kappa(kr)) % 2 != par_tot {
                            continue;
                        }
                        let perm = if ikm == ikn && ikn == ikr {
                            1.0
                        } else if ikm == ikn || ikn == ikr {
                            3.0
                        } else {
                            6.0
                        };
                        let jr = j_from_kappa(kr);
                        let er_v = &core.kap_energies[ikr];
                        let nr = er_v.len();
                        let jp1_lo = (jn - jr).abs().round() as usize;
                        let jp1_hi = (jn + jr).round() as usize;
                        let jp2_lo = (jr - jm).abs().round() as usize;
                        let jp2_hi = (jr + jm).round() as usize;
                        for j_p in jp_lo..=jp_hi {
                            let jpf = j_p as f64;
                            if j_tot < (jpf - jr).abs() - 1.0e-9 || j_tot > jpf + jr + 1.0e-9 {
                                continue;
                            }
                            let blk_len = nm * nn * nr;
                            let gather = |u: &FlatTripleBlocks, out: &mut Vec<f64>| -> bool {
                                let u0 = u.get(ikm, ikn, j_p, ikr);
                                let mut c1: Vec<(f64, &[f64])> = Vec::new();
                                for j1 in jp1_lo..=jp1_hi {
                                    if let Some(v) = u.get(ikn, ikr, j1, ikm) {
                                        let c = c_cyc1(jm, jn, jr, jpf, j1 as f64, j_tot);
                                        if c != 0.0 {
                                            c1.push((c, v));
                                        }
                                    }
                                }
                                let mut c2: Vec<(f64, &[f64])> = Vec::new();
                                for j2 in jp2_lo..=jp2_hi {
                                    if let Some(v) = u.get(ikr, ikm, j2, ikn) {
                                        let c = c_cyc1(jr, jm, jn, j2 as f64, jpf, j_tot);
                                        if c != 0.0 {
                                            c2.push((c, v));
                                        }
                                    }
                                }
                                if u0.is_none() && c1.is_empty() && c2.is_empty() {
                                    return false;
                                }
                                out.clear();
                                out.resize(blk_len, 0.0);
                                for im in 0..nm {
                                    for in_ in 0..nn {
                                        let base0 = (im * nn + in_) * nr;
                                        for ir in 0..nr {
                                            let i0 = base0 + ir;
                                            let i1 = (in_ * nr + ir) * nm + im;
                                            let i2 = (ir * nm + im) * nn + in_;
                                            let mut w = u0.map_or(0.0, |v| v[i0]);
                                            for &(c, v) in &c1 {
                                                w += c * v[i1];
                                            }
                                            for &(c, v) in &c2 {
                                                w += c * v[i2];
                                            }
                                            out[i0] = w;
                                        }
                                    }
                                }
                                true
                            };
                            if !gather(&u_l[i_jt], &mut l_blk) || !gather(&u_r[i_jt], &mut r_blk) {
                                continue;
                            }
                            let wt = sec_wt * perm;
                            for (im, &em) in em_v.iter().enumerate() {
                                for (in_, &en) in en_v.iter().enumerate() {
                                    let emn = e_hole - em - en;
                                    let base = (im * nn + in_) * nr;
                                    for (ir, &er) in er_v.iter().enumerate() {
                                        let i0 = base + ir;
                                        let wl = l_blk[i0];
                                        let wr = r_blk[i0];
                                        if wl != 0.0 && wr != 0.0 {
                                            let d = emn - er;
                                            ensure!(
                                                d != 0.0,
                                                "singular excited triples denominator"
                                            );
                                            grp_star += wt * wl * wr / d;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(grp_star)
    };

    #[cfg(not(target_arch = "wasm32"))]
    let outs: Vec<Result<f64>> = hole_groups.par_iter().map(eval_hole_group).collect();
    #[cfg(target_arch = "wasm32")]
    let outs: Vec<Result<f64>> = hole_groups.iter().map(eval_hole_group).collect();

    let mut star = 0.0;
    for res in outs {
        star += res?;
    }

    let (ground_direct, ground_relax) = if let Some((scalar, ea_rows)) = relax_ctx {
        let grad = EaHProduct::with_rows(sector, scalar, sector, &root.right, ea_rows.clone())
            .gradient(&root.left);
        let relax = solver::dot(&grad, &core.dt) - core.core_energy_relax;
        let direct = eval_ground_direct(core, scalar, sector.kappa, &r1_active, &l2_j);
        (direct, relax)
    } else {
        (0.0, 0.0)
    };
    let total = star + ground_direct + ground_relax;
    ensure!(total.is_finite(), "nonfinite connected triples shift");
    Ok(EaTriples { star, ground_direct, ground_relax, total })
}

/// Evaluate `ground_direct = <L_2 ^ G_oovv | R_1 ^ T_3^(2)>` from pre-contracted core tensors.
///
/// Combines:
/// - Routing 2 (`ap = 0, ah = 0`): `O(N_c N_v)` dot product between `(L_2 . R_1)` and `core.y1_core`.
/// - Routing 1 (`ap = 1, ah = 0`): `O(N_c N_v^3)` dot product between `(L_2 . R_1)` and `core.y2_core`.
fn eval_ground_direct(
    core: &EaCoreTriples,
    scalar: &Sector<'_>,
    kappa_v: i32,
    r1_active: &[(usize, f64)],
    l2_j: &ValPairMap,
) -> f64 {
    if r1_active.is_empty() {
        return 0.0;
    }
    let cs = scalar.space();
    let kappas = &core.kappas;
    let jv = j_from_kappa(kappa_v);
    let two_jv_p1 = 2.0 * jv + 1.0;

    // Routing 2 (`ap = 0, ah = 0`): `<(L_2 . R_1) | (G_oovv . T_3^(2))>`
    let Some(ik_v) = kappas.iter().position(|&k| k == kappa_v) else {
        return 0.0;
    };
    let mut route2 = 0.0_f64;
    for (idx, &s) in scalar.basis.singles.iter().enumerate() {
        let y1 = core.y1_core[idx];
        if y1 == 0.0 {
            continue;
        }
        let ic = core.core_pos[s.i];
        let jc = cs.orbs[s.i].j;
        let ikm = kappas.iter().position(|&k| k == cs.orbs[s.a].kappa).unwrap();
        let im = core.kap_orbs[ikm].iter().position(|&o| o == s.a).unwrap();
        let jp_lo = (jv - jc).abs().round() as usize;
        let jp_hi = (jv + jc).round() as usize;
        let mut acc = 0.0_f64;
        for j_p in jp_lo..=jp_hi {
            let Some(l_mat) = l2_j.get(&(ic, j_p, ikm, ik_v)) else { continue };
            let wt = (2 * j_p + 1) as f64 * phase_f(j_p as f64 + jc - jv + 1.0);
            for &(r_orb, rv) in r1_active {
                if let Some(ir) = core.kap_orbs[ik_v].iter().position(|&o| o == r_orb) {
                    acc += wt * rv * l_mat[(im, ir)];
                }
            }
        }
        route2 += y1 * acc / (hat(jc) * two_jv_p1);
    }

    // Routing 1 (`ap = 1, ah = 0`): dot `L_2 * R_1` against pre-contracted `core.y2_core`.
    let nv = core.kap_orbs[ik_v].len();
    let mut r1_vec = vec![0.0_f64; nv];
    for &(r_orb, rv) in r1_active {
        if let Some(iv) = core.kap_orbs[ik_v].iter().position(|&o| o == r_orb) {
            r1_vec[iv] += rv;
        }
    }
    let mut route1 = 0.0_f64;
    for (&(ih3, j_p, ikm, ikn, y_ikv), y_blk) in &core.y2_core {
        if y_ikv != ik_v {
            continue;
        }
        let Some(l_mat) = l2_j.get(&(ih3, j_p, ikm, ikn)) else {
            continue;
        };
        let (nm, nn) = (core.kap_orbs[ikm].len(), core.kap_orbs[ikn].len());
        for im in 0..nm {
            for in_ in 0..nn {
                let lv = l_mat[(im, in_)];
                if lv == 0.0 {
                    continue;
                }
                let base = (im * nn + in_) * nv;
                let mut dot_v = 0.0_f64;
                for (iv, &rv) in r1_vec.iter().enumerate() {
                    if rv != 0.0 {
                        dot_v += rv * y_blk[base + iv];
                    }
                }
                route1 += lv * dot_v;
            }
        }
    }
    route1 + route2
}
