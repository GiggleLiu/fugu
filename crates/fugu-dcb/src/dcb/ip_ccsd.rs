//! Right ionization-potential EOM-CCSD for a spherical closed shell.
//!
//! Couple the removed electrons to K and couple the particle to an external
//! spinor x of the target symmetry with the same K. In magnetic components
//! the amplitude on a†_p a_j a_i is CG(p x | K) CG(i j | K) R^K / N,
//! with m_x = -J and N²=(2K+1)/[(2J+1)(1+δ_ij)]. Thus the independent
//! i <= j states form an orthonormal basis, including equivalent holes.
//! The scalar core correlation energy is removed by using connected H-bar
//! blocks. Energies returned by the eigensolver are positive removal costs.

use std::collections::BTreeMap;
use std::sync::Arc;

use colmat::{Mat, Par};

use super::all_order::{ActiveOrb, CcsdCore, CoulombSpace};
use crate::angular::wigner6j;

mod composite;
pub(crate) mod operator;
pub use composite::{solve_cbs_ip_ccsd_core_holes, CbsIpHoleConfig, CbsIpHoleState};
pub(crate) use operator::DressedIpOperator;
#[cfg(test)]
#[path = "../unit_tests/dcb/ip_ccsd/oracle.rs"]
mod oracle;

/// Coefficient of an orthonormal two-hole–one-particle CSF.
#[derive(Debug, Clone, Copy)]
pub struct IpPairAmplitude {
    /// Occupied orbital IDs in canonical pair order.
    pub holes: (usize, usize),
    pub particle: usize,
    /// Angular momentum K of the hole pair.
    pub pair_j: usize,
    pub amplitude: f64,
}

/// IP pole and intermediate-normalized right eigenvector.
#[derive(Debug, Clone)]
pub struct IpHoleState {
    /// Positive removal energy relative to the CCSD reference, in Hartree.
    pub omega_au: f64,
    /// Infinity norm of the intermediate-normalized right residual, in Hartree.
    pub residual_au: f64,
    /// Squared overlap of the unit-normalized right eigenvector with the specified hole.
    pub target_weight: f64,
    /// Intermediate-normalized one-hole amplitudes, keyed by occupied radial ID.
    pub one_hole: Vec<(usize, f64)>,
    /// Two-hole–one-particle amplitudes at the same total J and parity as the target.
    pub two_hole_one_particle: Vec<IpPairAmplitude>,
    #[cfg(test)]
    spin_amplitudes: Vec<SpinAmplitude>,
}

#[cfg(test)]
type SpinAmplitude = (usize, i32, Option<(usize, i32, usize, i32)>, f64);

use crate::angular::phase_f as phase;

/// Recoupling coefficient from the library's particle–hole tensor rank k to pair K.
/// The inverse transform has the additional weight (2K+1)(2k+1).
pub(super) struct Recoupling {
    nj: usize,
    nk: usize,
    weights: Vec<f64>,
}

impl Recoupling {
    pub(super) fn new(cs: &CoulombSpace) -> Self {
        let nj = cs.orbs.iter().map(|o| o.kappa.unsigned_abs() as usize).max().unwrap_or(1);
        let nk = 2 * nj;
        let mut out = Self { nj, nk, weights: vec![0.0; nj.pow(4) * nk * nk] };
        for p in 0..nj {
            for q in 0..nj {
                for i in 0..nj {
                    for j in 0..nj {
                        for pair in p.abs_diff(q).max(i.abs_diff(j))..=(p + q + 1).min(i + j + 1) {
                            let base = out.index([p, q, i, j], pair);
                            for k in p.abs_diff(i).max(q.abs_diff(j))..=(p + i + 1).min(q + j + 1) {
                                let [jp, jq, ji, jj] = [p, q, i, j].map(|x| x as f64 + 0.5);
                                out.weights[base + k] = phase(jq + ji + (pair + k) as f64)
                                    * wigner6j(jp, jq, pair as f64, jj, ji, k as f64);
                            }
                        }
                    }
                }
            }
        }
        out
    }

    fn index(&self, [p, q, i, j]: [usize; 4], pair: usize) -> usize {
        let quartet = ((p * self.nj + q) * self.nj + i) * self.nj + j;
        (quartet * self.nk + pair) * self.nk
    }

    pub(super) fn coefficients(&self, cs: &CoulombSpace, ids: [usize; 4], pair: usize) -> &[f64] {
        let base = self.index(ids.map(|id| cs.orbs[id].kappa.unsigned_abs() as usize - 1), pair);
        &self.weights[base..base + self.nk]
    }
}

#[derive(Clone, Copy)]
pub(crate) struct PairState {
    pub(in crate::dcb) i: usize,
    pub(in crate::dcb) j: usize,
    pub(in crate::dcb) p: usize,
    pub(in crate::dcb) pair: usize,
    pub(in crate::dcb) norm: f64,
}

pub(in crate::dcb::ip_ccsd) struct Vertices<'a> {
    pub(in crate::dcb::ip_ccsd) cs: &'a CoulombSpace,
    pub(in crate::dcb::ip_ccsd) cc: &'a CcsdCore,
    pub(in crate::dcb::ip_ccsd) w: Recoupling,
    pub(in crate::dcb::ip_ccsd) pos: Vec<usize>,
}

impl Vertices<'_> {
    fn exchange(&self, i: usize, j: usize, pair: usize) -> f64 {
        phase(self.cs.orbs[i].j + self.cs.orbs[j].j - pair as f64)
    }

    fn pair_allowed(&self, p: usize, q: usize, pair: usize) -> bool {
        let (jp, jq) = (self.cs.orbs[p].j, self.cs.orbs[q].j);
        (jp - jq).abs() <= pair as f64
            && pair as f64 <= jp + jq
            && (p != q || pair.is_multiple_of(2))
    }

    fn parity(&self, p: usize, q: usize) -> usize {
        (self.cs.orbs[p].l + self.cs.orbs[q].l) % 2
    }

    fn coul(&self, p: usize, q: usize, i: usize, j: usize, pair: usize) -> f64 {
        if self.parity(p, q) != self.parity(i, j) {
            return 0.0;
        }
        let direct = |i, j| {
            self.w
                .coefficients(self.cs, [p, q, i, j], pair)
                .iter()
                .enumerate()
                .filter(|(_, v)| **v != 0.0)
                .map(|(k, w)| w * self.cc.hbar.t1_coul.x_k(k, p, q, i, j))
                .sum::<f64>()
        };
        direct(i, j) - self.exchange(i, j, pair) * direct(j, i)
    }

    pub(in crate::dcb::ip_ccsd) fn doubles(
        &self,
        p: usize,
        q: usize,
        i: usize,
        j: usize,
        pair: usize,
    ) -> f64 {
        self.w
            .coefficients(self.cs, [p, q, i, j], pair)
            .iter()
            .enumerate()
            .map(|(k, w)| {
                w * self.cc.core.t2_tilde.get(k, self.pos[i], self.pos[j], self.pos[p], self.pos[q])
            })
            .sum()
    }

    fn f(&self, p: usize, q: usize) -> f64 {
        let cs = self.cs;
        if cs.orbs[p].kappa != cs.orbs[q].kappa {
            return 0.0;
        }
        let (a, b) = (self.pos[p], self.pos[q]);
        let nv = cs.virt_indices.len();
        let h = &self.cc.hbar;
        let corr = match (cs.orbs[p].is_core, cs.orbs[q].is_core) {
            (true, true) => h.f_ca_bar[a * cs.core_indices.len() + b],
            (false, false) => h.f_mr_bar[a * nv + b],
            (true, false) => h.f_ar[a * nv + b],
            (false, true) => unreachable!("vo is the closed-core singles residual"),
        };
        corr + if p == q { cs.orbs[p].energy_au } else { 0.0 }
    }
}

#[cfg(test)]
pub(crate) struct IpMatrix {
    pub(crate) h: Mat<f64>,
    reference: usize,
    pub(crate) singles: Vec<usize>,
    pub(crate) pairs: Vec<PairState>,
    j2: Vec<i32>,
}

#[cfg(not(test))]
struct IpMatrix {
    h: Mat<f64>,
    reference: usize,
    singles: Vec<usize>,
    pairs: Vec<PairState>,
}

/// Build the T2 correction to W(PQ,ij) for each allowed pair symmetry.
/// With ordered radial virtuals the 1/2 spin sum becomes 1/(1+δ_ef).
fn ladder_blocks(
    v: &Vertices<'_>,
    singles: &[usize],
    pairs: &[PairState],
) -> BTreeMap<(usize, usize, usize, usize, usize), f64> {
    let cs = v.cs;
    let mut result = BTreeMap::new();
    for pair in 0..v.w.nk {
        for parity in 0..2 {
            let allowed = |p, q| v.parity(p, q) == parity && v.pair_allowed(p, q, pair);
            let mut holes = Vec::new();
            let mut virtuals = Vec::new();
            for (ids, dst) in [(&cs.core_indices, &mut holes), (&cs.virt_indices, &mut virtuals)] {
                for (a, &p) in ids.iter().enumerate() {
                    for &q in &ids[a..] {
                        if allowed(p, q) {
                            dst.push((p, q));
                        }
                    }
                }
            }
            if holes.is_empty() || virtuals.is_empty() {
                continue;
            }
            let mut bras = holes.clone();
            for &c in singles {
                for &p in &cs.virt_indices {
                    if allowed(p, c) && pairs.iter().any(|s| s.p == p && s.pair == pair) {
                        bras.push((p, c));
                    }
                }
            }
            let g = Mat::from_fn(bras.len(), virtuals.len(), |a, b| {
                let (p, q) = bras[a];
                let (e, f) = virtuals[b];
                v.coul(p, q, e, f, pair)
            });
            let t = Mat::from_fn(virtuals.len(), holes.len(), |b, d| {
                let (i, j) = holes[d];
                let (e, f) = virtuals[b];
                v.doubles(e, f, i, j, pair) / if e == f { 2.0 } else { 1.0 }
            });
            let product = crate::linalg::matmul(&g, &t);
            for (a, &(p, q)) in bras.iter().enumerate() {
                for (b, &(i, j)) in holes.iter().enumerate() {
                    result.insert((pair, p, q, i, j), product[(a, b)]);
                }
            }
        }
    }
    result
}

/// P(ij) contraction of the T1-transformed ooov vertex with T2. The
/// magnetic sum on the reversed (n,e) tensor lines gives 1/(2k+1).
fn drive_ring(v: &Vertices<'_>, s: PairState, c: usize, ooov: &[f64]) -> f64 {
    let PairState { i, j, p, pair, .. } = s;
    let cs = v.cs;
    let nc = cs.core_indices.len();
    let nv = cs.virt_indices.len();
    let ordered = |i, j| {
        let weights = v.w.coefficients(cs, [p, c, i, j], pair);
        let mut sum = 0.0;
        for (k, &w) in weights.iter().enumerate() {
            if w == 0.0 {
                continue;
            }
            for an in 0..nc {
                let base = ((k * nc + an) * nc + v.pos[j]) * nv;
                for ae in 0..nv {
                    sum +=
                        w * ooov[base + ae] * v.cc.core.t2_tilde.get(k, v.pos[i], an, v.pos[p], ae);
                }
            }
        }
        sum
    };
    ordered(i, j) - v.exchange(i, j, pair) * ordered(j, i)
}

impl IpMatrix {
    #[cfg(test)]
    pub(crate) fn build(cs: &CoulombSpace, cc: &CcsdCore, c: usize) -> Result<Self, String> {
        Self::build_inner(cs, cc, c)
    }

    #[cfg(not(test))]
    fn build(cs: &CoulombSpace, cc: &CcsdCore, c: usize) -> Result<Self, String> {
        Self::build_inner(cs, cc, c)
    }

    pub(crate) fn build_with_triples_r1(
        cs: &CoulombSpace,
        cc_ta: &CcsdCore,
        c: usize,
        core_triples: Option<&crate::dcb::cc::triples::ip_spherical::IpCoreTriplesData>,
    ) -> Result<Self, String> {
        let mut mat = Self::build_inner(cs, cc_ta, c)?;
        if let Some(ct) = core_triples {
            ct.add_ip_direct_r1(&mat.singles, &mat.pairs, &mut mat.h);
        }
        Ok(mat)
    }

    fn build_inner(cs: &CoulombSpace, cc: &CcsdCore, c: usize) -> Result<Self, String> {
        if !cs.core_indices.contains(&c) {
            return Err(format!("orbital {c} is outside the occupied IP space"));
        }
        let nc = cs.core_indices.len();
        let nv = cs.virt_indices.len();
        if cc.core.t2.n_v != nv || cc.core.t2.n_h1 != nc || cc.core.t2.k_max != cs.k_max {
            return Err("CCSD amplitudes and IP orbital dimensions differ".into());
        }
        let mut pos = vec![0; cs.orbs.len()];
        for ids in [&cs.core_indices, &cs.virt_indices] {
            for (a, &p) in ids.iter().enumerate() {
                pos[p] = a;
            }
        }
        let v = Vertices { cs, cc, w: Recoupling::new(cs), pos };
        let singles = cs.core_by_kap[&cs.orbs[c].kappa].clone();
        let reference = singles.iter().position(|&i| i == c).unwrap();
        let deg = 2.0 * cs.orbs[c].j + 1.0;
        let mut pairs = Vec::new();
        for (a, &i) in cs.core_indices.iter().enumerate() {
            for &j in &cs.core_indices[a..] {
                for &p in &cs.virt_indices {
                    if v.parity(i, j) != v.parity(p, c) {
                        continue;
                    }
                    for pair in 0..v.w.nk {
                        if v.pair_allowed(i, j, pair) && v.pair_allowed(p, c, pair) {
                            let norm = (((2 * pair + 1) as f64)
                                / (deg * if i == j { 2.0 } else { 1.0 }))
                            .sqrt();
                            pairs.push(PairState { i, j, p, pair, norm });
                        }
                    }
                }
            }
        }
        let n1 = singles.len();
        let dim = n1 + pairs.len();
        let mut h = Mat::zeros(dim, dim);
        let ladder = ladder_blocks(&v, &singles, &pairs);
        let ladder_at = |pair, p, q, i, j| ladder.get(&(pair, p, q, i, j)).copied().unwrap_or(0.0);
        for (col, &x) in singles.iter().enumerate() {
            for (row, &i) in singles.iter().enumerate() {
                h[(row, col)] = -v.f(x, i);
            }

            let mut ooov = vec![0.0; v.w.nk * nc * nc * nv];
            for k in 0..v.w.nk {
                for (an, &n) in cs.core_indices.iter().enumerate() {
                    for (ai, &i) in cs.core_indices.iter().enumerate() {
                        for (ae, &e) in cs.virt_indices.iter().enumerate() {
                            ooov[((k * nc + an) * nc + ai) * nv + ae] =
                                phase(cs.orbs[e].j - cs.orbs[n].j + k as f64)
                                    / ((2 * k + 1) as f64)
                                    * cc.hbar.t1_coul.x_tilde_k(cs, k, x, n, i, e);
                        }
                    }
                }
            }
            for (a, &s) in pairs.iter().enumerate() {
                let PairState { i, j, p, pair, norm } = s;
                // The relative excitation sign is fixed by a†_p a_j a_i |0>.
                let mut back = v.coul(i, j, p, x, pair);
                if i == x {
                    back += v.exchange(p, x, pair) * v.f(j, p);
                }
                if j == x {
                    back -= v.f(i, p);
                }
                h[(col, n1 + a)] = norm * back;

                // W(pc,ij) = g̃(pc,ij) + ½ g̃(pc,ef)t(ef,ij)
                //          + F(x,e)t(pe,ij) + P(ij) g̃(xn,je)t(pe,in).
                let mut drive = v.coul(p, x, i, j, pair)
                    + ladder_at(pair, p, x, i, j)
                    + drive_ring(&v, s, x, &ooov);
                if let Some(es) = cs.virt_by_kap.get(&cs.orbs[x].kappa) {
                    for &e in es {
                        drive += v.f(x, e) * v.doubles(p, e, i, j, pair);
                    }
                }
                h[(n1 + a, col)] = norm * drive;
            }
        }

        // Particle line, both hole lines and the dressed HH ladder (grouped to avoid O(n2^2)).
        let mut by_ij_pair: BTreeMap<(usize, usize, usize), Vec<usize>> = BTreeMap::new();
        let mut by_p_pair: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
        for (a, s) in pairs.iter().enumerate() {
            by_ij_pair.entry((s.i, s.j, s.pair)).or_default().push(a);
            by_p_pair.entry((s.p, s.pair)).or_default().push(a);
        }
        for group in by_ij_pair.values() {
            for &a in group {
                let p = pairs[a].p;
                for &b in group {
                    let tp = pairs[b].p;
                    let f = v.f(p, tp);
                    if f != 0.0 {
                        h[(n1 + a, n1 + b)] += f;
                    }
                }
            }
        }
        let mut hh = BTreeMap::new();
        for (&(_, pair), group) in &by_p_pair {
            for &a in group {
                let PairState { i, j, norm, .. } = pairs[a];
                for &b in group {
                    let PairState { i: k, j: l, norm: t_norm, .. } = pairs[b];
                    let w = hh.entry((pair, k, l, i, j)).or_insert_with(|| {
                        let one_body = |i, j| {
                            (if l == j { v.f(k, i) } else { 0.0 })
                                + (if k == i { v.f(l, j) } else { 0.0 })
                        };
                        v.coul(k, l, i, j, pair) + ladder_at(pair, k, l, i, j) - one_body(i, j)
                            + v.exchange(i, j, pair) * one_body(j, i)
                    });
                    h[(n1 + a, n1 + b)] += norm / t_norm * (*w) / if k == l { 2.0 } else { 1.0 };
                }
            }
        }

        // P(ij) W(p k, i e) R(k j,e). Recouple to PH rank, contract the
        // precomputed dressed PH block, and recouple to normalized pair CSFs.
        // Both orientations contribute, including the equivalent-hole norm.
        let mut projections = BTreeMap::<_, Vec<(usize, usize, f64)>>::new();
        for (a, s) in pairs.iter().enumerate() {
            for (i, j, sgn) in [(s.i, s.j, 1.0), (s.j, s.i, -v.exchange(s.i, s.j, s.pair))] {
                let parity = v.parity(s.p, i);
                let ws = v.w.coefficients(cs, [s.p, c, i, j], s.pair);
                for (k, &w) in ws.iter().enumerate() {
                    if w == 0.0 {
                        continue;
                    }
                    let block = &cc.hbar.w_ph_bar[k][parity];
                    let row = block.row_of[v.pos[i] * nv + v.pos[s.p]];
                    debug_assert_ne!(row, usize::MAX);
                    projections.entry((j, k, parity)).or_default().push((
                        n1 + a,
                        row,
                        sgn * s.norm * w,
                    ));
                }
            }
        }
        for ((_, k, parity), entries) in projections {
            let block = &cc.hbar.w_ph_bar[k][parity].mat;
            for &(b, col, cb) in &entries {
                let factor = cb * deg * (2 * k + 1) as f64;
                for &(a, row, ca) in &entries {
                    h[(a, b)] += factor * ca * block[(row, col)];
                }
            }
        }

        // Induced three-body term. The internal virtual e carries exactly the
        // external spinor symmetry. Interchanging e and the contracted particle
        // in <ij||ef> supplies the minus sign in this pair convention.
        if let Some(es) = cs.virt_by_kap.get(&cs.orbs[c].kappa) {
            let t = Mat::from_fn(dim, es.len(), |a, e| {
                if a < n1 {
                    return 0.0;
                }
                let s = pairs[a - n1];
                -s.norm * v.doubles(s.p, es[e], s.i, s.j, s.pair)
            });
            let g = Mat::from_fn(es.len(), dim, |e, b| {
                if b < n1 {
                    return 0.0;
                }
                let s = pairs[b - n1];
                s.norm * v.coul(s.i, s.j, s.p, es[e], s.pair)
            });
            crate::linalg::matmul_add(&mut h, 1.0, &t, &g);
        }
        Ok(Self {
            h,
            reference,
            singles,
            pairs,
            #[cfg(test)]
            j2: cs.orbs.iter().map(|o| (2.0 * o.j) as i32).collect(),
        })
    }

    #[cfg(test)]
    fn spin_amplitudes(&self, vec: &[f64]) -> Vec<SpinAmplitude> {
        use crate::angular::clebsch_gordan;
        let x = self.singles[self.reference];
        let mx = -self.j2[x];
        let mut out: Vec<_> =
            self.singles.iter().zip(vec).map(|(&i, &w)| (i, mx, None, w)).collect();
        let mut doubles = BTreeMap::new();
        for (s, &amp) in self.pairs.iter().zip(&vec[self.singles.len()..]) {
            let (i, j, p) = (s.i, s.j, s.p);
            let jf = s.pair as f64;
            for mi in (-self.j2[i]..=self.j2[i]).step_by(2) {
                for mj in (-self.j2[j]..=self.j2[j]).step_by(2) {
                    if i == j && mi >= mj {
                        continue;
                    }
                    let mp = mi + mj - mx;
                    if mp.abs() > self.j2[p] {
                        continue;
                    }
                    let m = (mi + mj) as f64 / 2.0;
                    let cg = |a: usize, ma: i32, b: usize, mb: i32| {
                        clebsch_gordan(
                            self.j2[a] as f64 / 2.0,
                            ma as f64 / 2.0,
                            self.j2[b] as f64 / 2.0,
                            mb as f64 / 2.0,
                            jf,
                            m,
                        )
                    };
                    *doubles.entry((i, mi, j, mj, p, mp)).or_insert(0.0) +=
                        amp / s.norm * cg(i, mi, j, mj) * cg(p, mp, x, mx);
                }
            }
        }
        out.extend(
            doubles.into_iter().map(|((i, mi, j, mj, p, mp), w)| (i, mi, Some((j, mj, p, mp)), w)),
        );
        out
    }
}

/// Non-Hermitian Davidson with a one-hole starting vector. Select the real
/// Ritz pole with the largest normalized target amplitude at each expansion.
fn hole_eigenpair(h: &Mat<f64>, target: usize) -> Result<(f64, Vec<f64>, f64), String> {
    let n = h.nrows();
    if (0..n).any(|j| crate::linalg::mat_col_as_slice(h, j).iter().any(|x| !x.is_finite())) {
        return Err("nonfinite IP Hamiltonian matrix element".into());
    }
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let mut next = vec![0.0; n];
    next[target] = 1.0;
    let mut basis = Vec::<Vec<f64>>::new();
    let mut images = Vec::<Vec<f64>>::new();
    let mut last = f64::INFINITY;
    for _ in 0..160 {
        let mut hv = vec![0.0; n];
        for (j, &coef) in next.iter().enumerate() {
            if coef != 0.0 {
                for (y, x) in hv.iter_mut().zip(crate::linalg::mat_col_as_slice(h, j)) {
                    *y += coef * x;
                }
            }
        }
        images.push(hv);
        basis.push(next);
        let m = basis.len();
        let projected = Mat::from_fn(m, m, |i, j| dot(&basis[i], &images[j]));
        let eig = projected
            .as_ref()
            .eigen(Par::Seq)
            .map_err(|e| format!("IP Ritz diagonalization: {e:?}"))?;
        let mut best = None;
        for a in 0..m {
            let omega = eig.S()[a];
            if omega.im.abs() > 1e-10 || !omega.re.is_finite() {
                continue;
            }
            let u = eig.U().col(a);
            let norm = (0..m).map(|j| u[j].re.powi(2)).sum::<f64>().sqrt();
            let overlap = (0..m).map(|j| u[j].re * basis[j][target]).sum::<f64>() / norm;
            if overlap.is_finite() && best.is_none_or(|(_, _, s): (_, _, f64)| overlap.abs() > s) {
                best = Some((a, omega.re, overlap.abs()));
            }
        }
        let (a, omega, _) = best.ok_or("no real IP Ritz pole")?;
        let mut r = vec![0.0; n];
        let mut res = vec![0.0; n];
        for j in 0..m {
            let weight = eig.U()[(j, a)].re;
            for i in 0..n {
                r[i] += weight * basis[j][i];
                res[i] += weight * (images[j][i] - omega * basis[j][i]);
            }
        }
        let scale = r[target];
        if scale.abs() < 1e-12 {
            return Err("IP pole lost target overlap".into());
        }
        last = res.iter().map(|x| (x / scale).abs()).fold(0.0, f64::max);
        if last < 2e-13 {
            if omega <= 0.0 {
                return Err(format!("unbound IP pole ({omega} Ha)"));
            }
            for x in &mut r {
                *x /= scale
            }
            return Ok((omega, r, last));
        }
        if m >= 40 && m < n {
            let norm = dot(&r, &r).sqrt();
            for x in &mut r {
                *x /= norm
            }
            next = r;
            basis.clear();
            images.clear();
            continue;
        }
        for (i, x) in res.iter_mut().enumerate() {
            let denom = omega - h[(i, i)];
            if denom.abs() > 1e-10 {
                *x /= denom;
            }
        }
        for _ in 0..2 {
            for u in &basis {
                let proj = dot(u, &res);
                for (x, y) in res.iter_mut().zip(u) {
                    *x -= proj * y;
                }
            }
        }
        let norm = dot(&res, &res).sqrt();
        if norm < 1e-16 || !norm.is_finite() {
            break;
        }
        for x in &mut res {
            *x /= norm
        }
        next = res;
    }
    Err(format!("IP Davidson failed to converge, residual {last:e} Ha"))
}

/// Solve the projected closed-core IP problem for the pole connected to hole c.
/// The caller supplies a converged CCSD solution on the same CoulombSpace.
pub fn solve_ip_eom_ccsd(
    cs: &CoulombSpace,
    cc: &CcsdCore,
    c: usize,
) -> Result<IpHoleState, String> {
    let matrix = IpMatrix::build(cs, cc, c)?;
    let (omega_au, r, residual_au) = hole_eigenpair(&matrix.h, matrix.reference)?;
    let target_weight = 1.0 / r.iter().map(|x| x * x).sum::<f64>();
    Ok(IpHoleState {
        omega_au,
        residual_au,
        target_weight,
        one_hole: matrix.singles.iter().copied().zip(r.iter().copied()).collect(),
        two_hole_one_particle: matrix
            .pairs
            .iter()
            .zip(&r[matrix.singles.len()..])
            .map(|(s, &amplitude)| IpPairAmplitude {
                holes: (s.i, s.j),
                particle: s.p,
                pair_j: s.pair,
                amplitude,
            })
            .collect(),
        #[cfg(test)]
        spin_amplitudes: matrix.spin_amplitudes(&r),
    })
}

/// Exact `1h -> 2h1p -> 1h` IP-EOM-CCSD core-hole self-energy
/// `Sigma_kappa(eps) = H_{1h, 2h1p} (eps I - H_{2h1p, 2h1p})^{-1} H_{2h1p, 1h}`.
///
/// For small `2h1p` blocks (`n2 <= 64`), uses the exact spectral decomposition of `H_{2h1p, 2h1p}`.
/// For larger `2h1p` blocks (heavy atoms like Ba/Yb where `n2 ~ 1000..2000`), builds an adaptive
/// Block-Arnoldi Krylov projection `H_m = V_m^T D V_m` (`m << n2`) certified by the exact
/// full-space resolvent residual `||(eps_max I - D)(V_m Y) - C||_F <= 1e-11 ||C||_F`, then
/// stores the exact spectral form of `B_m (eps I - H_m)^{-1} C_m` (`O(m n2^2)` build, `< 1 us`
/// evaluation), falling back to a direct LU solve if ever needed.
pub(crate) struct IpHoleSelfEnergy {
    /// Core orbital ids in this `kappa` channel (matching rows/cols of returned `n1 x n1` matrices).
    pub(crate) singles: Vec<usize>,
    /// `2h1p` CSF basis of this `kappa` channel for exact folded operator projections.
    pub(in crate::dcb) pairs: Vec<PairState>,
    /// Safe upper energy bound `eps_max` below the `2h1p` continuum threshold.
    pub(crate) eps_max: f64,
    pub(in crate::dcb::ip_ccsd) kernel: IpHoleKernel,
    /// Static `H_{1h,1h}^{(T)(a)} - H_{1h,1h}^{(CCSD)}` shift (`None` for plain IP-CCSD).
    sigma_static: Option<Mat<f64>>,
    /// Interpolated `3h2p` `IP-EOM-CCSD(T)*` self-energy (`None` for plain IP-CCSD).
    triples_3h2p: Option<crate::dcb::cc::triples::ip_spherical::IpTriples3h2pTable>,
}

#[allow(clippy::large_enum_variant)]
pub(in crate::dcb::ip_ccsd) enum IpHoleKernel {
    Zero,
    /// Exact spectral form `Sigma(eps)[r, c] = Re[ sum_k residues[k][r*n1 + c] / (eps - poles[k]) ]`
    /// plus orthonormal Krylov basis `v_basis` (`None` when `m == n2`) and eigendecomposition
    /// `(u_mat, u_inv, b_tilde, c_tilde)` for projecting folded `2h1p` operators.
    Spectral {
        poles: Vec<colmat::c64>,
        residues: Vec<Vec<colmat::c64>>,
        b_tilde: Mat<colmat::c64>,
        c_tilde: Mat<colmat::c64>,
        v_basis: Option<Mat<f64>>,
        u_mat: Mat<colmat::c64>,
        u_inv: Mat<colmat::c64>,
    },
    /// Fallback direct LU resolvent `B (eps I - D)^{-1} C` if `D` is ever near-defective.
    /// Matrices are reference-counted so operator blocks and multiple dressed operators share one
    /// immutable quadratic allocation per channel.
    Direct {
        b: Arc<Mat<f64>>,
        c_mat: Arc<Mat<f64>>,
        d: Arc<Mat<f64>>,
    },
}

pub(in crate::dcb::ip_ccsd) struct SpectralKernelData {
    pub(in crate::dcb::ip_ccsd) min_pole: f64,
    pub(in crate::dcb::ip_ccsd) poles: Vec<colmat::c64>,
    pub(in crate::dcb::ip_ccsd) residues: Vec<Vec<colmat::c64>>,
    pub(in crate::dcb::ip_ccsd) b_tilde: Mat<colmat::c64>,
    pub(in crate::dcb::ip_ccsd) c_tilde: Mat<colmat::c64>,
    pub(in crate::dcb::ip_ccsd) u_mat: Mat<colmat::c64>,
    pub(in crate::dcb::ip_ccsd) u_inv: Mat<colmat::c64>,
}

pub(in crate::dcb::ip_ccsd) fn direct_ip_resolvent_right(
    c_mat: &Mat<f64>,
    d: &Mat<f64>,
    eps: f64,
) -> Option<Mat<f64>> {
    let n2 = d.nrows();
    let shifted =
        Mat::from_fn(n2, n2, |r, col| if r == col { eps - d[(r, col)] } else { -d[(r, col)] });
    crate::linalg::LuFactor::new(&shifted).solve_mat(c_mat)
}

pub(in crate::dcb::ip_ccsd) fn direct_ip_resolvent_left(
    b: &Mat<f64>,
    d: &Mat<f64>,
    eps: f64,
) -> Option<Mat<f64>> {
    let n2 = d.nrows();
    let shifted_t =
        Mat::from_fn(n2, n2, |r, col| if r == col { eps - d[(r, col)] } else { -d[(col, r)] });
    let bt = b.transpose().to_owned();
    let x = crate::linalg::LuFactor::new(&shifted_t).solve_mat(&bt)?;
    Some(x.transpose().to_owned())
}

fn direct_ip_self_energy(
    b: &Mat<f64>,
    c_mat: &Mat<f64>,
    d: &Mat<f64>,
    eps: f64,
) -> Option<Mat<f64>> {
    let x = direct_ip_resolvent_right(c_mat, d, eps)?;
    Some(crate::linalg::matmul(b, &x))
}

#[cfg(test)]
fn direct_ip_overlap(
    b: &Mat<f64>,
    c_mat: &Mat<f64>,
    d: &Mat<f64>,
    eps_b: f64,
    eps_k: f64,
) -> Option<Mat<f64>> {
    let xk = direct_ip_resolvent_right(c_mat, d, eps_k)?;
    let xbk = direct_ip_resolvent_right(&xk, d, eps_b)?;
    Some(crate::linalg::matmul(b, &xbk))
}

fn spectral_ip_self_energy(
    n1: usize,
    poles: &[colmat::c64],
    residues: &[Vec<colmat::c64>],
    eps: f64,
) -> Mat<f64> {
    let mut out = Mat::<f64>::zeros(n1, n1);
    for (&pole, res) in poles.iter().zip(residues) {
        let inv = colmat::c64::new(1.0, 0.0) / (colmat::c64::new(eps, 0.0) - pole);
        for r in 0..n1 {
            for c in 0..n1 {
                out[(r, c)] += (res[r * n1 + c] * inv).re;
            }
        }
    }
    out
}

#[cfg(test)]
fn spectral_ip_overlap(
    n1: usize,
    poles: &[colmat::c64],
    residues: &[Vec<colmat::c64>],
    eps_b: f64,
    eps_k: f64,
) -> Mat<f64> {
    let mut out = Mat::<f64>::zeros(n1, n1);
    let eb = colmat::c64::new(eps_b, 0.0);
    let ek = colmat::c64::new(eps_k, 0.0);
    for (&pole, res) in poles.iter().zip(residues) {
        let inv = colmat::c64::new(1.0, 0.0) / ((eb - pole) * (ek - pole));
        for r in 0..n1 {
            for c in 0..n1 {
                out[(r, c)] += (res[r * n1 + c] * inv).re;
            }
        }
    }
    out
}

/// Build spectral pole/residue kernel for a small `m x m` matrix `d_small` with couplings
/// `b_small` (`n1 x m`) and `c_small` (`m x n1`), verified against direct LU at `eps_test`.
fn build_spectral_kernel(
    b_small: &Mat<f64>,
    c_small: &Mat<f64>,
    d_small: &Mat<f64>,
    eps_test: f64,
) -> Option<SpectralKernelData> {
    use colmat::{c64, linalg::solvers::Solve};
    let n1 = b_small.nrows();
    let m = d_small.nrows();
    let eig_d = d_small.as_ref().eigen(Par::Seq).ok()?;
    let min_pole =
        (0..m).map(|k| eig_d.S()[k].re).filter(|v| v.is_finite()).fold(f64::INFINITY, f64::min);
    let u_view = eig_d.U();
    let u_mat = Mat::from_fn(m, m, |r, col| u_view[(r, col)]);
    let lu = u_mat.partial_piv_lu(Par::Seq);
    if !(0..m).all(|i| {
        let v = lu.U()[(i, i)].norm();
        v.is_finite() && v > 0.0
    }) {
        return None;
    }
    let mut u_inv =
        Mat::from_fn(m, m, |r, col| if r == col { c64::new(1.0, 0.0) } else { c64::new(0.0, 0.0) });
    lu.solve_in_place(u_inv.as_mut(), Par::Seq);
    let b_c64 = Mat::from_fn(n1, m, |r, col| c64::new(b_small[(r, col)], 0.0));
    let c_c64 = Mat::from_fn(m, n1, |r, col| c64::new(c_small[(r, col)], 0.0));
    let c_tilde = crate::linalg::matmul_c64(&u_inv, &c_c64);
    let b_tilde = crate::linalg::matmul_c64(&b_c64, &u_mat);
    let poles: Vec<c64> = (0..m).map(|k| eig_d.S()[k]).collect();
    let mut residues = Vec::with_capacity(m);
    for k in 0..m {
        let mut res = vec![c64::new(0.0, 0.0); n1 * n1];
        for r in 0..n1 {
            for col in 0..n1 {
                res[r * n1 + col] = b_tilde[(r, k)] * c_tilde[(k, col)];
            }
        }
        residues.push(res);
    }
    let want = direct_ip_self_energy(b_small, c_small, d_small, eps_test)?;
    let got = spectral_ip_self_energy(n1, &poles, &residues, eps_test);
    let mut err = 0.0_f64;
    for col in 0..n1 {
        for r in 0..n1 {
            let diff = (got[(r, col)] - want[(r, col)]).abs();
            if !diff.is_finite() {
                return None;
            }
            err = err.max(diff);
        }
    }
    (err < 1e-10).then_some(SpectralKernelData {
        min_pole,
        poles,
        residues,
        b_tilde,
        c_tilde,
        u_mat,
        u_inv,
    })
}

/// Twice-iterated Modified Gram-Schmidt orthogonalization of `v` against orthonormal `basis`.
fn orthonormalize_against(basis: &[Vec<f64>], v: &mut [f64]) -> f64 {
    for _ in 0..2 {
        for q in basis {
            let dot: f64 = q.iter().zip(v.iter()).map(|(a, b)| a * b).sum();
            if dot != 0.0 {
                for (dst, &src) in v.iter_mut().zip(q.iter()) {
                    *dst -= dot * src;
                }
            }
        }
    }
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    if norm > 1e-13 {
        let inv = 1.0 / norm;
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
    norm
}

fn direct_ip_self_energy_and_overlap_diag(
    b: &Mat<f64>,
    c_mat: &Mat<f64>,
    d: &Mat<f64>,
    eps: f64,
) -> Option<(Mat<f64>, Mat<f64>)> {
    let n2 = d.nrows();
    let shifted =
        Mat::from_fn(n2, n2, |r, col| if r == col { eps - d[(r, col)] } else { -d[(r, col)] });
    let lu = crate::linalg::LuFactor::new(&shifted);
    let x = lu.solve_mat(c_mat)?;
    let y = lu.solve_mat(&x)?;
    Some((crate::linalg::matmul(b, &x), crate::linalg::matmul(b, &y)))
}

/// Backend-independent, mathematically certified upper energy ceiling
/// `eps_max <= min(max_1h_diag, min_pole(D) - 0.25)` shared identically across Arnoldi, dense
/// spectral, and direct fallback kernels.
///
/// For `n2 <= 256`, uses the exact eigenspectrum of `D`. For `n2 > 256`, certifies a strict lower
/// bound on `Re(lambda(D)) >= lambda_min((D + D^T) / 2)` via Gershgorin's circle theorem and
/// Cholesky positive-definiteness (Bendixson's theorem), so no disconnected or off-diagonal pole
/// can ever lie below `eps_max + 0.25`.
pub(in crate::dcb::ip_ccsd) fn ip_resolvent_eps_max(
    max_1h_diag: f64,
    d: &Mat<f64>,
) -> Result<f64, String> {
    let n2 = d.nrows();
    if n2 == 0 {
        return Ok(f64::INFINITY);
    }
    if !max_1h_diag.is_finite() {
        return Err(format!("non-finite 1h diagonal ceiling {max_1h_diag}"));
    }
    let mut min_diag = f64::INFINITY;
    let mut min_diag_idx = 0usize;
    let mut row_g = f64::INFINITY;
    let mut col_g = f64::INFINITY;
    let mut sym_g = f64::INFINITY;
    for i in 0..n2 {
        let dii = d[(i, i)];
        if !dii.is_finite() {
            return Err(format!("non-finite 2h1p diagonal entry at {i}"));
        }
        if dii < min_diag {
            min_diag = dii;
            min_diag_idx = i;
        }
        let mut r_off = 0.0_f64;
        let mut c_off = 0.0_f64;
        let mut s_off = 0.0_f64;
        for j in 0..n2 {
            if j != i {
                let dij = d[(i, j)];
                let dji = d[(j, i)];
                r_off += dij.abs();
                c_off += dji.abs();
                s_off += 0.5 * (dij + dji).abs();
            }
        }
        row_g = row_g.min(dii - r_off);
        col_g = col_g.min(dii - c_off);
        sym_g = sym_g.min(dii - s_off);
    }
    let gersh_bound = row_g.max(col_g).max(sym_g);
    if !gersh_bound.is_finite() {
        return Err("non-finite 2h1p matrix entries while certifying eps_max".into());
    }
    if n2 <= 256 {
        let eig = d
            .as_ref()
            .eigen(Par::Seq)
            .map_err(|_| "2h1p eigendecomposition failed while certifying eps_max".to_string())?;
        let min_p =
            (0..n2).map(|k| eig.S()[k].re).filter(|v| v.is_finite()).fold(f64::INFINITY, f64::min);
        if !min_p.is_finite() {
            return Err("non-finite 2h1p eigenvalue while certifying eps_max".into());
        }
        return Ok(max_1h_diag.min(min_p - 0.25));
    }
    let target_pole = max_1h_diag + 0.25;
    if gersh_bound >= target_pole {
        return Ok(max_1h_diag);
    }
    // Build the symmetric part `S = (D + D^T) / 2` once and reuse it across Lanczos and Cholesky
    // SPD certification (updating only the diagonal shift in place).
    let mut sym = Mat::from_fn(n2, n2, |r, c| 0.5 * (d[(r, c)] + d[(c, r)]));
    let is_spd_above = |sym: &mut Mat<f64>, shift: f64| -> bool {
        if min_diag <= shift {
            return false;
        }
        for i in 0..n2 {
            sym[(i, i)] = d[(i, i)] - shift;
        }
        let ok = crate::linalg::is_spd_lower(sym);
        for i in 0..n2 {
            sym[(i, i)] = d[(i, i)];
        }
        ok
    };
    if is_spd_above(&mut sym, target_pole) {
        return Ok(max_1h_diag);
    }
    // Estimate `lambda_min(S)` via a 28-step reorthogonalized symmetric Lanczos probe seeded with
    // both the lowest-diagonal coordinate and a deterministic full-support vector (so disconnected
    // low-pole blocks are also sampled), then certify `S - cand * I > 0` with one Cholesky.
    let lanczos_min_est = {
        const STEPS: usize = 28;
        let mut q0 = vec![0.0_f64; n2];
        let mut u_norm_sq = 0.0_f64;
        for (i, slot) in q0.iter_mut().enumerate() {
            let v = (1.618_033_988_75 * ((i + 1) as f64)).cos();
            *slot = v;
            u_norm_sq += v * v;
        }
        let u_inv = if u_norm_sq > 0.0 { 0.5 / u_norm_sq.sqrt() } else { 0.0 };
        for slot in &mut q0 {
            *slot *= u_inv;
        }
        q0[min_diag_idx] += 0.5;
        let n0 = q0.iter().map(|x| x * x).sum::<f64>().sqrt();
        if n0 > 0.0 {
            for slot in &mut q0 {
                *slot /= n0;
            }
        }
        let mut q_basis: Vec<Vec<f64>> = Vec::with_capacity(STEPS);
        q_basis.push(q0);
        let mut alphas = Vec::with_capacity(STEPS);
        let mut betas = Vec::with_capacity(STEPS);
        for step in 0..STEPS {
            let qk = &q_basis[step];
            let q_col = Mat::from_fn(n2, 1, |r, _| qk[r]);
            let w_col = crate::linalg::matmul(&sym, &q_col);
            let mut w: Vec<f64> = (0..n2).map(|r| w_col[(r, 0)]).collect();
            let alpha: f64 = qk.iter().zip(&w).map(|(a, b)| a * b).sum();
            alphas.push(alpha);
            if step + 1 == STEPS {
                break;
            }
            for _ in 0..2 {
                for qj in &q_basis {
                    let dot: f64 = qj.iter().zip(&w).map(|(a, b)| a * b).sum();
                    for (wi, &qji) in w.iter_mut().zip(qj) {
                        *wi -= dot * qji;
                    }
                }
            }
            let beta = w.iter().map(|x| x * x).sum::<f64>().sqrt();
            if !beta.is_finite() || beta <= 1e-13 {
                break;
            }
            betas.push(beta);
            for wi in &mut w {
                *wi /= beta;
            }
            q_basis.push(w);
        }
        let m = alphas.len();
        let mut tri = Mat::<f64>::zeros(m, m);
        for i in 0..m {
            tri[(i, i)] = alphas[i];
            if i < betas.len() {
                tri[(i + 1, i)] = betas[i];
                tri[(i, i + 1)] = betas[i];
            }
        }
        tri.as_ref()
            .self_adjoint_eigen(colmat::Side::Lower, Par::Seq)
            .ok()
            .and_then(|eig| {
                let s = eig.S().column_vector();
                (0..m).map(|k| s[k]).filter(|v| v.is_finite()).reduce(f64::min)
            })
            .unwrap_or(min_diag)
    };
    let hi0 = lanczos_min_est.min(min_diag).min(target_pole);
    let cand_tight = (hi0 - 1e-4).max(sym_g);
    if cand_tight <= sym_g || is_spd_above(&mut sym, cand_tight) {
        return Ok(max_1h_diag.min(cand_tight - 0.25));
    }
    let mut lo = sym_g.min(cand_tight);
    let mut hi = cand_tight;
    let cand_mid = (hi0 - 1e-2).max(lo);
    if cand_mid > lo {
        if is_spd_above(&mut sym, cand_mid) {
            lo = cand_mid;
        } else {
            hi = cand_mid;
        }
    }
    for _ in 0..14 {
        if hi - lo <= 1e-3 {
            break;
        }
        let mid = 0.5 * (lo + hi);
        if is_spd_above(&mut sym, mid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(max_1h_diag.min(lo - 0.25))
}

/// Adaptive two-sided Block-Arnoldi projection of both `(eps I - D)^{-1} C` and `B (eps I - D)^{-1}`
/// into a shared orthonormal subspace `V_m`. Certified when BOTH full-space resolvent residuals at
/// `eps_max` satisfy `<= 1e-11` relative error, ensuring both `Sigma(eps)` and folded `2h1p`
/// operator projections `V_b^T O V_k` are exact to `< 1e-11`.
pub(in crate::dcb::ip_ccsd) fn build_arnoldi_self_energy(
    b: &Mat<f64>,
    c_mat: &Mat<f64>,
    d: &Mat<f64>,
    eps_max: f64,
) -> Option<(f64, Mat<f64>, SpectralKernelData)> {
    let n1 = b.nrows();
    let n2 = d.nrows();
    let b_t = b.transpose().to_owned();
    let frob = |m: &Mat<f64>| -> f64 {
        let mut s = 0.0;
        for col in 0..m.ncols() {
            for r in 0..m.nrows() {
                s += m[(r, col)] * m[(r, col)];
            }
        }
        s.sqrt()
    };
    let c_norm = frob(c_mat);
    let b_norm = frob(&b_t);
    if c_norm <= 1e-30 && b_norm <= 1e-30 {
        let min_diag = (0..n2).map(|i| d[(i, i)]).fold(f64::INFINITY, f64::min);
        return Some((
            eps_max,
            Mat::zeros(n2, 0),
            SpectralKernelData {
                min_pole: min_diag,
                poles: Vec::new(),
                residues: Vec::new(),
                b_tilde: Mat::zeros(n1, 0),
                c_tilde: Mat::zeros(0, n1),
                u_mat: Mat::zeros(0, 0),
                u_inv: Mat::zeros(0, 0),
            },
        ));
    }

    let mut basis_r: Vec<Vec<f64>> = Vec::new();
    let mut basis_l: Vec<Vec<f64>> = Vec::new();
    let mut front_r: Vec<Vec<f64>> = Vec::new();
    let mut front_l: Vec<Vec<f64>> = Vec::new();
    // Seed right Krylov space `K_k(D, [C, e_min])` and left Krylov space `K_k(D^T, B^T)`
    // independently so the joint orthonormal basis grows linearly (`<= 2*n1 + 1` per degree)
    // rather than exponentially.
    for col in 0..n1 {
        let mut vc: Vec<f64> = (0..n2).map(|r| c_mat[(r, col)]).collect();
        if orthonormalize_against(&basis_r, &mut vc) > 1e-13 {
            front_r.push(vc.clone());
            basis_r.push(vc);
        }
        let mut vb: Vec<f64> = (0..n2).map(|r| b_t[(r, col)]).collect();
        if orthonormalize_against(&basis_l, &mut vb) > 1e-13 {
            front_l.push(vb.clone());
            basis_l.push(vb);
        }
    }
    let min_diag_idx =
        (0..n2).min_by(|&a, &b_idx| d[(a, a)].total_cmp(&d[(b_idx, b_idx)])).unwrap_or(0);
    let mut e_min = vec![0.0; n2];
    e_min[min_diag_idx] = 1.0;
    if orthonormalize_against(&basis_r, &mut e_min) > 1e-13 {
        front_r.push(e_min.clone());
        basis_r.push(e_min);
    }

    let max_dim = n2.min(260);
    let mut basis: Vec<Vec<f64>> = Vec::new();
    let mut images_r: Vec<Vec<f64>> = Vec::new();
    let mut images_l: Vec<Vec<f64>> = Vec::new();

    let absorb_into_joint = |candidates: &[Vec<f64>],
                             basis: &mut Vec<Vec<f64>>,
                             images_r: &mut Vec<Vec<f64>>,
                             images_l: &mut Vec<Vec<f64>>| {
        let old_m = basis.len();
        for cand in candidates {
            if basis.len() >= max_dim {
                break;
            }
            let mut v = cand.clone();
            if orthonormalize_against(basis, &mut v) > 1e-13 {
                basis.push(v);
            }
        }
        let added = basis.len() - old_m;
        if added > 0 {
            let q_new = Mat::from_fn(n2, added, |r, c| basis[old_m + c][r]);
            let dq_new = crate::linalg::matmul(d, &q_new);
            let dtq_new = crate::linalg::matmul_tr_a(d, &q_new);
            for c in 0..added {
                images_r.push((0..n2).map(|r| dq_new[(r, c)]).collect());
                images_l.push((0..n2).map(|r| dtq_new[(r, c)]).collect());
            }
        }
    };

    absorb_into_joint(&front_r, &mut basis, &mut images_r, &mut images_l);
    absorb_into_joint(&front_l, &mut basis, &mut images_r, &mut images_l);

    let mut prev_min_pole = f64::INFINITY;
    let mut next_check = (basis.len() + 14).min(max_dim);
    let mut krylov_iters = 0usize;
    const MAX_KRYLOV_ITERS: usize = 80;

    loop {
        let m = basis.len();
        let at_end = (front_r.is_empty() && front_l.is_empty())
            || m >= max_dim
            || krylov_iters >= MAX_KRYLOV_ITERS;
        if m >= next_check || at_end {
            next_check = (m + 14).min(max_dim);

            let v_mat = Mat::from_fn(n2, m, |r, c| basis[c][r]);
            let dv_mat = Mat::from_fn(n2, m, |r, c| images_r[c][r]);
            let dtv_mat = Mat::from_fn(n2, m, |r, c| images_l[c][r]);
            let v_t = v_mat.transpose().to_owned();
            let h_m = crate::linalg::matmul(&v_t, &dv_mat);
            let c_m = crate::linalg::matmul(&v_t, c_mat);
            let b_m_t = crate::linalg::matmul(&v_t, &b_t);

            if let Ok(eig_h) = h_m.as_ref().eigen(Par::Seq) {
                let min_pole = (0..m)
                    .map(|k| eig_h.S()[k].re)
                    .filter(|v| v.is_finite())
                    .fold(f64::INFINITY, f64::min);
                if min_pole.is_finite() && min_pole > eps_max + 0.1 {
                    let shifted = Mat::from_fn(m, m, |r, c| {
                        if r == c {
                            eps_max - h_m[(r, c)]
                        } else {
                            -h_m[(r, c)]
                        }
                    });
                    let shifted_t = shifted.transpose().to_owned();
                    if let (Some(yr), Some(yl)) = (
                        crate::linalg::LuFactor::new(&shifted).solve_mat(&c_m),
                        crate::linalg::LuFactor::new(&shifted_t).solve_mat(&b_m_t),
                    ) {
                        let rel_res =
                            |y: &Mat<f64>, dv: &Mat<f64>, rhs: &Mat<f64>, rhs_norm: f64| -> f64 {
                                if rhs_norm <= 1e-30 {
                                    return 0.0;
                                }
                                let vy = crate::linalg::matmul(&v_mat, y);
                                let dvy = crate::linalg::matmul(dv, y);
                                let mut sq = 0.0_f64;
                                for col in 0..n1 {
                                    for r in 0..n2 {
                                        let diff =
                                            eps_max * vy[(r, col)] - dvy[(r, col)] - rhs[(r, col)];
                                        sq += diff * diff;
                                    }
                                }
                                sq.sqrt() / rhs_norm
                            };
                        let rel_r = rel_res(&yr, &dv_mat, c_mat, c_norm);
                        let rel_l = rel_res(&yl, &dtv_mat, &b_t, b_norm);
                        let max_rel = rel_r.max(rel_l);
                        let pole_stable = (min_pole - prev_min_pole).abs() < 1e-5 || m == n2;
                        prev_min_pole = min_pole;
                        if max_rel <= 1e-11 && (pole_stable || max_rel <= 1e-13) {
                            let b_m = b_m_t.transpose().to_owned();
                            let spec = build_spectral_kernel(&b_m, &c_m, &h_m, eps_max - 0.5)?;
                            return Some((eps_max, v_mat, spec));
                        }
                    } else {
                        prev_min_pole = min_pole;
                    }
                }
            }
            if at_end {
                break;
            }
        }

        krylov_iters += 1;
        let mut next_r: Vec<Vec<f64>> = Vec::new();
        if !front_r.is_empty() {
            let qr = Mat::from_fn(n2, front_r.len(), |r, c| front_r[c][r]);
            let wr = crate::linalg::matmul(d, &qr);
            for c in 0..front_r.len() {
                let mut v: Vec<f64> = (0..n2).map(|r| wr[(r, c)]).collect();
                if orthonormalize_against(&basis_r, &mut v) > 1e-13 {
                    next_r.push(v.clone());
                    basis_r.push(v);
                }
            }
        }
        let mut next_l: Vec<Vec<f64>> = Vec::new();
        if !front_l.is_empty() {
            let ql = Mat::from_fn(n2, front_l.len(), |r, c| front_l[c][r]);
            let wl = crate::linalg::matmul_tr_a(d, &ql);
            for c in 0..front_l.len() {
                let mut v: Vec<f64> = (0..n2).map(|r| wl[(r, c)]).collect();
                if orthonormalize_against(&basis_l, &mut v) > 1e-13 {
                    next_l.push(v.clone());
                    basis_l.push(v);
                }
            }
        }
        front_r = next_r;
        front_l = next_l;
        absorb_into_joint(&front_r, &mut basis, &mut images_r, &mut images_l);
        absorb_into_joint(&front_l, &mut basis, &mut images_r, &mut images_l);
    }
    None
}

impl IpHoleSelfEnergy {
    /// Build the exact `1h -> 2h1p -> 1h` self-energy from an assembled `IpMatrix`.
    fn from_matrix(matrix: IpMatrix) -> Result<Self, String> {
        let n1 = matrix.singles.len();
        let dim = matrix.h.nrows();
        let n2 = dim - n1;
        if n2 == 0 {
            return Ok(Self {
                singles: matrix.singles,
                pairs: matrix.pairs,
                eps_max: f64::INFINITY,
                kernel: IpHoleKernel::Zero,
                sigma_static: None,
                triples_3h2p: None,
            });
        }
        let b = matrix.h.submatrix(0, n1, n1, n2).to_owned();
        let c_mat = matrix.h.submatrix(n1, 0, n2, n1).to_owned();
        let d = matrix.h.submatrix(n1, n1, n2, n2).to_owned();
        let max_1h_diag = (0..n1).map(|i| matrix.h[(i, i)]).fold(f64::NEG_INFINITY, f64::max);
        let eps_max = ip_resolvent_eps_max(max_1h_diag, &d)?;

        // Large 2h1p blocks: certified adaptive two-sided Block-Arnoldi projection (`O(m n2^2)`).
        if n2 > 64 {
            if let Some((arn_eps_max, v_mat, spec)) =
                build_arnoldi_self_energy(&b, &c_mat, &d, eps_max)
            {
                if spec.poles.is_empty() {
                    return Ok(Self {
                        singles: matrix.singles,
                        pairs: matrix.pairs,
                        eps_max: arn_eps_max,
                        kernel: IpHoleKernel::Zero,
                        sigma_static: None,
                        triples_3h2p: None,
                    });
                }
                return Ok(Self {
                    singles: matrix.singles,
                    pairs: matrix.pairs,
                    eps_max: arn_eps_max,
                    kernel: IpHoleKernel::Spectral {
                        poles: spec.poles,
                        residues: spec.residues,
                        b_tilde: spec.b_tilde,
                        c_tilde: spec.c_tilde,
                        v_basis: Some(v_mat),
                        u_mat: spec.u_mat,
                        u_inv: spec.u_inv,
                    },
                    sigma_static: None,
                    triples_3h2p: None,
                });
            }
        }

        // Small 2h1p blocks: exact dense spectral decomposition (avoid O(n2^3) on huge blocks).
        let eps_probe = eps_max - 0.5;
        if n2 <= 256 {
            if let Some(spec) = build_spectral_kernel(&b, &c_mat, &d, eps_probe) {
                if spec.min_pole > eps_max + 0.1 {
                    return Ok(Self {
                        singles: matrix.singles,
                        pairs: matrix.pairs,
                        eps_max,
                        kernel: IpHoleKernel::Spectral {
                            poles: spec.poles,
                            residues: spec.residues,
                            b_tilde: spec.b_tilde,
                            c_tilde: spec.c_tilde,
                            v_basis: None,
                            u_mat: spec.u_mat,
                            u_inv: spec.u_inv,
                        },
                        sigma_static: None,
                        triples_3h2p: None,
                    });
                }
            }
        }
        Ok(Self {
            singles: matrix.singles,
            pairs: matrix.pairs,
            eps_max,
            kernel: IpHoleKernel::Direct { b: Arc::new(b), c_mat: Arc::new(c_mat), d: Arc::new(d) },
            sigma_static: None,
            triples_3h2p: None,
        })
    }

    /// Build the exact `1h -> 2h1p -> 1h` self-energy for the `kappa` channel of core orbital `c`.
    pub(crate) fn build(cs: &CoulombSpace, cc: &CcsdCore, c: usize) -> Result<Self, String> {
        Self::from_matrix(IpMatrix::build_inner(cs, cc, c)?)
    }

    /// Build `IP-EOM-CCSD(T)(a)*` self-energies for every active core `kappa` channel uniformly.
    /// Falls back transparently to plain `IpHoleSelfEnergy::build` when `< 3` active core
    /// spin-orbitals are present (e.g. `Be^{2+}` `1s^2`).
    #[cfg(test)]
    pub(crate) fn build_all_with_triples(
        cs: &CoulombSpace,
        cc: &CcsdCore,
    ) -> Result<BTreeMap<i32, Self>, String> {
        Self::build_all_with_triples_checked(cs, cc, &|| Ok(())).map_err(|e| e.to_string())
    }

    /// Cancellation-aware variant of `build_all_with_triples`, invoking `check_cancel` before
    /// core triples setup and before each core `kappa` channel.
    pub(crate) fn build_all_with_triples_checked(
        cs: &CoulombSpace,
        cc: &CcsdCore,
        check_cancel: &(dyn Fn() -> anyhow::Result<()> + Sync),
    ) -> anyhow::Result<BTreeMap<i32, Self>> {
        use crate::dcb::cc::triples::ip_spherical::{
            solve_ip_core_triples, IpTriples3h2pTable, IpTriplesVertices,
        };
        check_cancel()?;
        let core_so: usize =
            cs.core_indices.iter().map(|&i| 2 * cs.orbs[i].kappa.unsigned_abs() as usize).sum();
        if core_so < 3 {
            let mut out = BTreeMap::new();
            for (&kap, ids) in &cs.core_by_kap {
                check_cancel()?;
                out.insert(kap, Self::build(cs, cc, ids[0]).map_err(anyhow::Error::msg)?);
            }
            return Ok(out);
        }
        let core_triples = solve_ip_core_triples(cs, cc)
            .map_err(anyhow::Error::msg)?
            .expect("core_so >= 3 must produce IpCoreTriplesData");
        check_cancel()?;
        #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
        let t0 = std::env::var_os("FUGU_DEA_TIMING").is_some().then(std::time::Instant::now);
        #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
        let mut t_mark = t0;
        #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
        if t0.is_some() {
            eprintln!("[DEA_TIMING] ip_triples: solve_ip_core_triples done");
        }
        let cc_ta = cc.with_triples_dressing(cs, &core_triples.scalar_basis, &core_triples.dt);
        let verts = IpTriplesVertices::new(cs, &cc_ta);
        #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
        if let Some(tp) = t_mark.as_mut() {
            let now = std::time::Instant::now();
            eprintln!(
                "[DEA_TIMING] ip_triples: with_triples_dressing + IpTriplesVertices: {:.3} s",
                now.duration_since(*tp).as_secs_f64()
            );
            *tp = now;
        }

        let build_one = |(&kap, ids): (&i32, &Vec<usize>)| -> anyhow::Result<(i32, Self)> {
            check_cancel()?;
            let c0 = ids[0];
            #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
            let t_ch = std::time::Instant::now();
            let m_ta = IpMatrix::build_with_triples_r1(cs, &cc_ta, c0, Some(&core_triples))
                .map_err(anyhow::Error::msg)?;
            let n1 = m_ta.singles.len();
            #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
            let (n2, dt_mat) = (m_ta.pairs.len(), t_ch.elapsed().as_secs_f64());
            // Compute static `H_{1h,1h}^{(T)(a)} - H_{1h,1h}^{(CCSD)}` shift using exact
            // `f_ca_bar` differences (zero cost).
            let mut pos = vec![0usize; cs.orbs.len()];
            for (idx, &cid) in cs.core_indices.iter().enumerate() {
                pos[cid] = idx;
            }
            let nc = cs.core_indices.len();
            let sigma_static = Mat::from_fn(n1, n1, |r, c| {
                let (i, x) = (m_ta.singles[r], m_ta.singles[c]);
                let f_cc = cc.hbar.f_ca_bar[pos[x] * nc + pos[i]]
                    + if x == i { cs.orbs[x].energy_au } else { 0.0 };
                m_ta.h[(r, c)] - (-f_cc)
            });
            #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
            let t_fm = std::time::Instant::now();
            let mut tbl = Self::from_matrix(m_ta).map_err(anyhow::Error::msg)?;
            #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
            let dt_fm = t_fm.elapsed().as_secs_f64();
            #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
            let t_3h = std::time::Instant::now();
            let t3_tbl =
                IpTriples3h2pTable::build(&verts, kap, &tbl).map_err(anyhow::Error::msg)?;
            #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
            if t0.is_some() {
                let kind = match tbl.spectral_basis() {
                    Some((m, _)) => format!("Spectral({m})"),
                    None if tbl.is_zero() => "Zero".to_string(),
                    None => "Direct".to_string(),
                };
                eprintln!(
                    "[DEA_TIMING] ip_triples ch kap={kap} n1={n1} n2={n2} {kind}: mat={dt_mat:.3}s from_mat={dt_fm:.3}s t3h2p={:.3}s",
                    t_3h.elapsed().as_secs_f64()
                );
            }
            tbl.sigma_static = Some(sigma_static);
            tbl.triples_3h2p = Some(t3_tbl);
            Ok((kap, tbl))
        };

        // Iterate channels sequentially so `eval_ip_triples_star_batch`'s inner
        // `virt_groups.par_iter()` saturates all cores without nested rayon contention.
        let out: anyhow::Result<BTreeMap<i32, Self>> =
            cs.core_by_kap.iter().map(build_one).collect();
        #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
        if let Some(tp) = t_mark {
            eprintln!(
                "[DEA_TIMING] ip_triples: IpMatrix + IpTriples3h2pTable ({} channels): {:.3} s",
                cs.core_by_kap.len(),
                tp.elapsed().as_secs_f64()
            );
        }
        out
    }

    pub(crate) fn has_triples(&self) -> bool {
        self.sigma_static.is_some() || self.triples_3h2p.is_some()
    }

    /// Evaluate the omega-independent `IP-EOM-CCSD(T)(a)*` shift (`sigma_static + triples_3h2p(eps_ref)`)
    /// or `None` for plain `IP-EOM-CCSD`.
    pub(crate) fn eval_static_triples_shift(&self, eps_ref: f64) -> Option<Mat<f64>> {
        if !self.has_triples() {
            return None;
        }
        let n1 = self.singles.len();
        let mut out = self.sigma_static.clone().unwrap_or_else(|| Mat::zeros(n1, n1));
        if let Some(t3) = &self.triples_3h2p {
            let s3 = t3.eval(eps_ref);
            for c in 0..n1 {
                for r in 0..n1 {
                    out[(r, c)] += s3[(r, c)];
                }
            }
        }
        Some(out)
    }

    /// Evaluate `L(eps_c) = B (eps_c I - D)^{-1}` (`n1 x n2`, real) for `IpTriples3h2pTable`.
    pub(in crate::dcb) fn eval_left_b_resolvent(&self, eps: f64) -> Result<Mat<f64>, String> {
        if !eps.is_finite() {
            return Err(format!("non-finite IP left B resolvent evaluation point eps={eps}"));
        }
        let n1 = self.singles.len();
        let n2 = self.pairs.len();
        let eps_c = eps.min(self.eps_max);
        match &self.kernel {
            IpHoleKernel::Zero => Ok(Mat::zeros(n1, n2)),
            IpHoleKernel::Spectral { poles, b_tilde, v_basis, u_inv, .. } => {
                let m = poles.len();
                let ec = colmat::c64::new(eps_c, 0.0);
                let lb_tilde = Mat::from_fn(n1, m, |r, k| b_tilde[(r, k)] / (ec - poles[k]));
                let l_m = crate::linalg::matmul_c64(&lb_tilde, u_inv);
                let l_re = Mat::from_fn(n1, m, |r, c| l_m[(r, c)].re);
                Ok(match v_basis {
                    Some(v) => crate::linalg::matmul_tr_b(&l_re, v),
                    None => l_re,
                })
            }
            IpHoleKernel::Direct { b, d, .. } => direct_ip_resolvent_left(b, d, eps_c)
                .ok_or_else(|| format!("direct IP left B resolvent failed at eps={eps_c:.6} Ha")),
        }
    }

    #[cfg(test)]
    pub(in crate::dcb) fn from_arnoldi_for_test(
        cs: &CoulombSpace,
        cc: &CcsdCore,
        c: usize,
    ) -> Result<Self, String> {
        let matrix = IpMatrix::build_inner(cs, cc, c)?;
        let n1 = matrix.singles.len();
        let dim = matrix.h.nrows();
        let n2 = dim - n1;
        if n2 == 0 {
            return Ok(Self {
                singles: matrix.singles,
                pairs: matrix.pairs,
                eps_max: f64::INFINITY,
                kernel: IpHoleKernel::Zero,
                sigma_static: None,
                triples_3h2p: None,
            });
        }
        let b = matrix.h.submatrix(0, n1, n1, n2).to_owned();
        let c_mat = matrix.h.submatrix(n1, 0, n2, n1).to_owned();
        let d = matrix.h.submatrix(n1, n1, n2, n2).to_owned();
        let max_1h_diag = (0..n1).map(|i| matrix.h[(i, i)]).fold(f64::NEG_INFINITY, f64::max);
        let eps_max = ip_resolvent_eps_max(max_1h_diag, &d)?;
        let (arn_eps_max, v_mat, spec) = build_arnoldi_self_energy(&b, &c_mat, &d, eps_max)
            .ok_or_else(|| "Block-Arnoldi did not converge in from_arnoldi_for_test".to_string())?;
        Ok(Self {
            singles: matrix.singles,
            pairs: matrix.pairs,
            eps_max: arn_eps_max,
            kernel: IpHoleKernel::Spectral {
                poles: spec.poles,
                residues: spec.residues,
                b_tilde: spec.b_tilde,
                c_tilde: spec.c_tilde,
                v_basis: Some(v_mat),
                u_mat: spec.u_mat,
                u_inv: spec.u_inv,
            },
            sigma_static: None,
            triples_3h2p: None,
        })
    }

    #[cfg(test)]
    pub(in crate::dcb) fn from_direct(
        singles: Vec<usize>,
        pairs: Vec<PairState>,
        eps_max: f64,
        b: Mat<f64>,
        c_mat: Mat<f64>,
        d: Mat<f64>,
    ) -> Self {
        Self {
            singles,
            pairs,
            eps_max,
            kernel: IpHoleKernel::Direct { b: Arc::new(b), c_mat: Arc::new(c_mat), d: Arc::new(d) },
            sigma_static: None,
            triples_3h2p: None,
        }
    }

    /// Evaluate the `n1 x n1` hole self-energy matrix `Sigma_kappa(eps)`.
    #[cfg(test)]
    pub(crate) fn eval(&self, eps: f64) -> Result<Mat<f64>, String> {
        if !eps.is_finite() {
            return Err(format!("non-finite IP hole self-energy evaluation point eps={eps}"));
        }
        let n1 = self.singles.len();
        let eps_c = eps.min(self.eps_max);
        let sig = match &self.kernel {
            IpHoleKernel::Zero => Mat::zeros(n1, n1),
            IpHoleKernel::Spectral { poles, residues, .. } => {
                spectral_ip_self_energy(n1, poles, residues, eps_c)
            }
            IpHoleKernel::Direct { b, c_mat, d } => {
                direct_ip_self_energy(b, c_mat, d, eps_c).ok_or_else(|| {
                    format!(
                        "direct IP-CCSD hole self-energy resolvent failed (singular or non-finite) at eps={eps_c:.6} Ha"
                    )
                })?
            }
        };
        for c in 0..n1 {
            for r in 0..n1 {
                if !sig[(r, c)].is_finite() {
                    return Err(format!(
                        "non-finite IP-CCSD hole self-energy entry at ({r}, {c}), eps={eps_c:.6} Ha"
                    ));
                }
            }
        }
        Ok(sig)
    }

    /// Evaluate BOTH the `n1 x n1` self-energy `Sigma_kappa(eps_c)` and its equal-energy resolvent
    /// overlap kernel `W_kappa(eps_c, eps_c) = B (eps_c I - D)^{-2} C` (flat row-major `n1 * n1`)
    /// at the clamped point `eps_c = eps.min(self.eps_max)`, enabling `O(n1^2)` evaluation of
    /// `W_kappa(eps_b, eps_k) = -(Sigma(eps_b) - Sigma(eps_k)) / (eps_b - eps_k)` via the exact
    /// first resolvent identity. Note that for `eps > self.eps_max`, `Sigma` is clamped to a
    /// constant so `-d Sigma / d eps == 0` (handled by `DeaHamiltonian::folded_norm_sq`), whereas
    /// `W_kappa(eps_max, eps_max)` remains the exact clamped resolvent overlap for `O_QQ`.
    pub(crate) fn eval_sigma_and_overlap_diag(
        &self,
        eps: f64,
    ) -> Result<(Vec<f64>, Vec<f64>), String> {
        if !eps.is_finite() {
            return Err(format!("non-finite IP hole self-energy evaluation point eps={eps}"));
        }
        let n1 = self.singles.len();
        let len = n1 * n1;
        let eps_c = eps.min(self.eps_max);
        let (sig, dsig) = match &self.kernel {
            IpHoleKernel::Zero => (vec![0.0; len], vec![0.0; len]),
            IpHoleKernel::Spectral { poles, residues, .. } => {
                let mut sig = vec![0.0_f64; len];
                let mut dsig = vec![0.0_f64; len];
                let ec = colmat::c64::new(eps_c, 0.0);
                for (pole, res) in poles.iter().zip(residues.iter()) {
                    let inv = colmat::c64::new(1.0, 0.0) / (ec - *pole);
                    let inv2 = inv * inv;
                    for idx in 0..len {
                        let r = res[idx];
                        sig[idx] += (r * inv).re;
                        dsig[idx] += (r * inv2).re;
                    }
                }
                (sig, dsig)
            }
            IpHoleKernel::Direct { b, c_mat, d } => {
                let (s, w) = direct_ip_self_energy_and_overlap_diag(b, c_mat, d, eps_c)
                    .ok_or_else(|| {
                        format!(
                            "direct IP-CCSD hole self-energy/overlap resolvent failed at eps={eps_c:.6} Ha"
                        )
                    })?;
                let mut sig = vec![0.0; len];
                let mut dsig = vec![0.0; len];
                for r in 0..n1 {
                    for c in 0..n1 {
                        sig[r * n1 + c] = s[(r, c)];
                        dsig[r * n1 + c] = w[(r, c)];
                    }
                }
                (sig, dsig)
            }
        };
        if !sig.iter().all(|v| v.is_finite()) || !dsig.iter().all(|v| v.is_finite()) {
            return Err(format!(
                "non-finite IP-CCSD hole self-energy/overlap at eps={eps_c:.6} Ha"
            ));
        }
        Ok((sig, dsig))
    }

    /// Evaluate the right `2h1p` resolvent `R = (eps_c I - D)^{-1} C` and its negative derivative
    /// `dR = (eps_c I - D)^{-2} C` (each `n2 x n1`, real) at the clamped point
    /// `eps_c = eps.min(self.eps_max)`.
    pub(in crate::dcb) fn eval_right_resolvent(
        &self,
        eps: f64,
    ) -> Result<(Mat<f64>, Mat<f64>), String> {
        if !eps.is_finite() {
            return Err(format!("non-finite IP resolvent evaluation point eps={eps}"));
        }
        let n1 = self.singles.len();
        let n2 = self.pairs.len();
        let eps_c = eps.min(self.eps_max);
        let (r_mat, dr_mat) =
            match &self.kernel {
                IpHoleKernel::Zero => (Mat::zeros(n2, n1), Mat::zeros(n2, n1)),
                IpHoleKernel::Spectral { poles, c_tilde, v_basis, u_mat, .. } => {
                    let m = poles.len();
                    let ec = colmat::c64::new(eps_c, 0.0);
                    let rc_tilde = Mat::from_fn(m, n1, |k, c| c_tilde[(k, c)] / (ec - poles[k]));
                    let drc_tilde = Mat::from_fn(m, n1, |k, c| {
                        c_tilde[(k, c)] / ((ec - poles[k]) * (ec - poles[k]))
                    });
                    let rc_m = crate::linalg::matmul_c64(u_mat, &rc_tilde);
                    let drc_m = crate::linalg::matmul_c64(u_mat, &drc_tilde);
                    let r_re = Mat::from_fn(m, n1, |r, c| rc_m[(r, c)].re);
                    let dr_re = Mat::from_fn(m, n1, |r, c| drc_m[(r, c)].re);
                    match v_basis {
                        Some(v) => {
                            (crate::linalg::matmul(v, &r_re), crate::linalg::matmul(v, &dr_re))
                        }
                        None => (r_re, dr_re),
                    }
                }
                IpHoleKernel::Direct { c_mat, d, .. } => {
                    let shifted = Mat::from_fn(n2, n2, |r, col| {
                        if r == col {
                            eps_c - d[(r, col)]
                        } else {
                            -d[(r, col)]
                        }
                    });
                    let lu = crate::linalg::LuFactor::new(&shifted);
                    let x = lu.solve_mat(c_mat).ok_or_else(|| {
                        format!("direct IP right resolvent failed at eps={eps_c:.6} Ha")
                    })?;
                    let y = lu.solve_mat(&x).ok_or_else(|| {
                        format!("direct IP right resolvent^2 failed at eps={eps_c:.6} Ha")
                    })?;
                    (x, y)
                }
            };
        Ok((r_mat, dr_mat))
    }

    /// Evaluate the exact `O(m)` spectral/Arnoldi projection `L_Q = l_q * (eps_c I - D)^{-1}`
    /// (length `n2`) for a row vector `l_q` of length `n2` in `2h1p` coordinates at
    /// `eps_c = eps.min(self.eps_max)`.
    pub(in crate::dcb) fn eval_left_resolvent_row(
        &self,
        l_q: &[f64],
        eps: f64,
    ) -> Result<Vec<f64>, String> {
        if !eps.is_finite() {
            return Err(format!("non-finite IP left resolvent evaluation point eps={eps}"));
        }
        let n2 = self.pairs.len();
        if l_q.len() != n2 {
            return Err(format!(
                "eval_left_resolvent_row dimension mismatch: got {}, expected {n2}",
                l_q.len()
            ));
        }
        let eps_c = eps.min(self.eps_max);
        let out = match &self.kernel {
            IpHoleKernel::Zero => vec![0.0; n2],
            IpHoleKernel::Spectral { poles, v_basis, u_mat, u_inv, .. } => {
                let m = poles.len();
                let l_m = match v_basis {
                    Some(v) => {
                        let mut projected = vec![0.0; m];
                        for col in 0..m {
                            let mut s = 0.0;
                            for r in 0..n2 {
                                s += l_q[r] * v[(r, col)];
                            }
                            projected[col] = s;
                        }
                        projected
                    }
                    None => l_q.to_vec(),
                };
                let mut l_u = vec![colmat::c64::new(0.0, 0.0); m];
                for k in 0..m {
                    let mut s = colmat::c64::new(0.0, 0.0);
                    for r in 0..m {
                        s += colmat::c64::new(l_m[r], 0.0) * u_mat[(r, k)];
                    }
                    l_u[k] = s / (colmat::c64::new(eps_c, 0.0) - poles[k]);
                }
                let mut out_m = vec![0.0; m];
                for c in 0..m {
                    let mut s = colmat::c64::new(0.0, 0.0);
                    for k in 0..m {
                        s += l_u[k] * u_inv[(k, c)];
                    }
                    out_m[c] = s.re;
                }
                match v_basis {
                    Some(v) => {
                        let mut full = vec![0.0; n2];
                        for col in 0..m {
                            let wc = out_m[col];
                            if wc != 0.0 {
                                for r in 0..n2 {
                                    full[r] += v[(r, col)] * wc;
                                }
                            }
                        }
                        full
                    }
                    None => out_m,
                }
            }
            IpHoleKernel::Direct { d, .. } => {
                let b = Mat::from_fn(1, n2, |_, c| l_q[c]);
                let x = direct_ip_resolvent_left(&b, d, eps_c).ok_or_else(|| {
                    format!("direct IP left resolvent failed at eps={eps_c:.6} Ha")
                })?;
                (0..n2).map(|c| x[(0, c)]).collect()
            }
        };
        Ok(out)
    }

    pub(in crate::dcb) fn is_zero(&self) -> bool {
        match &self.kernel {
            IpHoleKernel::Zero => true,
            IpHoleKernel::Spectral { poles, .. } => poles.is_empty(),
            IpHoleKernel::Direct { .. } => false,
        }
    }

    /// Return `(m, v_basis)` for `IpHoleKernel::Spectral`, or `None` for `Zero` / `Direct`.
    pub(in crate::dcb) fn spectral_basis(&self) -> Option<(usize, Option<&Mat<f64>>)> {
        match &self.kernel {
            IpHoleKernel::Spectral { poles, v_basis, .. } if !poles.is_empty() => {
                Some((poles.len(), v_basis.as_ref()))
            }
            _ => None,
        }
    }

    /// Return `(poles, c_tilde)` for `IpHoleKernel::Spectral`, or `None` for `Zero` / `Direct`.
    pub(in crate::dcb) fn spectral_poles_and_c_tilde(
        &self,
    ) -> Option<(&[colmat::c64], &Mat<colmat::c64>)> {
        match &self.kernel {
            IpHoleKernel::Spectral { poles, c_tilde, .. } if !poles.is_empty() => {
                Some((poles.as_slice(), c_tilde))
            }
            _ => None,
        }
    }

    /// Lift a spectral left eigenbasis row `lt` (`L_tilde`, length `m`) back to full `2h1p`
    /// coordinates (`L_Q = Re[lt * U^{-1}] * V^T`, length `n2`).
    pub(in crate::dcb) fn lift_spectral_left_tilde_to_q(&self, lt: &[colmat::c64]) -> Vec<f64> {
        let n2 = self.pairs.len();
        match &self.kernel {
            IpHoleKernel::Spectral { v_basis, u_inv, .. } => {
                let m = u_inv.nrows();
                debug_assert_eq!(lt.len(), m);
                let mut out_m = vec![0.0_f64; m];
                for c in 0..m {
                    let mut s = colmat::c64::new(0.0, 0.0);
                    for k in 0..m {
                        s += lt[k] * u_inv[(k, c)];
                    }
                    out_m[c] = s.re;
                }
                match v_basis {
                    Some(v) => {
                        let mut full = vec![0.0_f64; n2];
                        for col in 0..m {
                            let wc = out_m[col];
                            if wc != 0.0 {
                                for r in 0..n2 {
                                    full[r] += v[(r, col)] * wc;
                                }
                            }
                        }
                        full
                    }
                    None => out_m,
                }
            }
            _ => vec![0.0_f64; n2],
        }
    }

    /// Write the real Krylov-projected right resolvent batch `R_m` (`m x (eps_list.len() * n1)`)
    /// into `out`, reusing caller-owned complex `rhs` and `prod` workspaces.
    pub(in crate::dcb) fn eval_spectral_right_batch_m_into(
        &self,
        eps_list: &[f64],
        rhs: &mut Mat<colmat::c64>,
        prod: &mut Mat<colmat::c64>,
        out: &mut Mat<f64>,
    ) -> bool {
        let IpHoleKernel::Spectral { poles, c_tilde, u_mat, .. } = &self.kernel else {
            return false;
        };
        let m = poles.len();
        let n1 = self.singles.len();
        let k_eps = eps_list.len();
        let ncols = k_eps * n1;
        if m == 0 || k_eps == 0 || n1 == 0 {
            if out.nrows() != m || out.ncols() != ncols {
                *out = Mat::zeros(m, ncols);
            }
            return true;
        }
        if rhs.nrows() != m || rhs.ncols() < ncols {
            *rhs = Mat::zeros(m, ncols);
        }
        if prod.nrows() != m || prod.ncols() < ncols {
            *prod = Mat::zeros(m, ncols);
        }
        if out.nrows() != m || out.ncols() != ncols {
            *out = Mat::zeros(m, ncols);
        }
        for (j, &eps) in eps_list.iter().enumerate() {
            let ec = colmat::c64::new(eps.min(self.eps_max), 0.0);
            let off = j * n1;
            for mu in 0..m {
                let inv = colmat::c64::new(1.0, 0.0) / (ec - poles[mu]);
                for c in 0..n1 {
                    rhs[(mu, off + c)] = c_tilde[(mu, c)] * inv;
                }
            }
        }
        colmat::linalg::matmul::matmul(
            prod.as_mut().subcols_mut(0, ncols),
            colmat::Accum::Replace,
            u_mat.as_ref(),
            rhs.as_ref().subcols(0, ncols),
            colmat::c64::new(1.0, 0.0),
            Par::Seq,
        );
        for c in 0..ncols {
            for r in 0..m {
                out[(r, c)] = prod[(r, c)].re;
            }
        }
        true
    }

    /// Compute the real Krylov-projected right resolvent batch `R_m` (`m x (eps_list.len() * n1)`)
    /// where block `j` equals `Re[ U_m * (C_tilde / (eps_c[j] - poles)) ]`.
    pub(in crate::dcb) fn eval_spectral_right_batch_m(&self, eps_list: &[f64]) -> Option<Mat<f64>> {
        let mut rhs = Mat::<colmat::c64>::zeros(0, 0);
        let mut prod = Mat::<colmat::c64>::zeros(0, 0);
        let mut out = Mat::<f64>::zeros(0, 0);
        self.eval_spectral_right_batch_m_into(eps_list, &mut rhs, &mut prod, &mut out)
            .then_some(out)
    }

    /// Compute `L_tilde[nu] = (u_m * U_m)[nu] / (eps.min(eps_max) - poles[nu])` for `Spectral`.
    pub(in crate::dcb) fn eval_spectral_left_tilde(
        &self,
        u_m: &[f64],
        eps: f64,
    ) -> Option<Vec<colmat::c64>> {
        let IpHoleKernel::Spectral { poles, u_mat, .. } = &self.kernel else {
            return None;
        };
        let m = poles.len();
        let ec = colmat::c64::new(eps.min(self.eps_max), 0.0);
        let mut out = vec![colmat::c64::new(0.0, 0.0); m];
        for nu in 0..m {
            let mut s = colmat::c64::new(0.0, 0.0);
            for r in 0..m {
                let ur = u_m[r];
                if ur != 0.0 {
                    s += colmat::c64::new(ur, 0.0) * u_mat[(r, nu)];
                }
            }
            out[nu] = s / (ec - poles[nu]);
        }
        Some(out)
    }

    /// Batched `eval_spectral_left_tilde` evaluated via `matmul_c64` in chunks of 256 rows.
    pub(in crate::dcb) fn eval_spectral_left_tilde_batch(
        &self,
        u_rows: &[&[f64]],
        eps_list: &[f64],
    ) -> Option<Vec<Vec<colmat::c64>>> {
        let IpHoleKernel::Spectral { poles, u_mat, .. } = &self.kernel else {
            return None;
        };
        if u_rows.is_empty() {
            return Some(Vec::new());
        }
        debug_assert_eq!(u_rows.len(), eps_list.len());
        let m = poles.len();
        let mut out = Vec::with_capacity(u_rows.len());
        const CHUNK: usize = 256;
        for start in (0..u_rows.len()).step_by(CHUNK) {
            let end = (start + CHUNK).min(u_rows.len());
            let k = end - start;
            let u_c = Mat::from_fn(k, m, |r, c| colmat::c64::new(u_rows[start + r][c], 0.0));
            let prod = crate::linalg::matmul_c64(&u_c, u_mat);
            for r in 0..k {
                let ec = colmat::c64::new(eps_list[start + r].min(self.eps_max), 0.0);
                let mut row = Vec::with_capacity(m);
                for nu in 0..m {
                    row.push(prod[(r, nu)] / (ec - poles[nu]));
                }
                out.push(row);
            }
        }
        Some(out)
    }

    /// Compute `R_tilde[mu] = (C_tilde * r3_local)[mu] / (eps.min(eps_max) - poles[mu])` for `Spectral`.
    pub(in crate::dcb) fn eval_spectral_right_tilde(
        &self,
        r3_local: &[f64],
        eps: f64,
    ) -> Option<Vec<colmat::c64>> {
        let IpHoleKernel::Spectral { poles, c_tilde, .. } = &self.kernel else {
            return None;
        };
        let m = poles.len();
        let n1 = r3_local.len();
        let ec = colmat::c64::new(eps.min(self.eps_max), 0.0);
        let mut out = vec![colmat::c64::new(0.0, 0.0); m];
        for mu in 0..m {
            let mut s = colmat::c64::new(0.0, 0.0);
            for c in 0..n1 {
                let rc = r3_local[c];
                if rc != 0.0 {
                    s += c_tilde[(mu, c)] * colmat::c64::new(rc, 0.0);
                }
            }
            out[mu] = s / (ec - poles[mu]);
        }
        Some(out)
    }

    /// Compute `Re[ sum_nu (u_m * U_m)[nu] * (C_tilde * r3_local)[nu] / (eps - poles[nu])^2 ]`.
    pub(in crate::dcb) fn eval_spectral_overlap_m(
        &self,
        u_m: &[f64],
        r3_local: &[f64],
        eps: f64,
    ) -> Option<f64> {
        let IpHoleKernel::Spectral { poles, c_tilde, u_mat, .. } = &self.kernel else {
            return None;
        };
        let m = poles.len();
        let n1 = r3_local.len();
        let ec = colmat::c64::new(eps, 0.0);
        let mut total = 0.0_f64;
        for nu in 0..m {
            let mut lu = colmat::c64::new(0.0, 0.0);
            for r in 0..m {
                let ur = u_m[r];
                if ur != 0.0 {
                    lu += colmat::c64::new(ur, 0.0) * u_mat[(r, nu)];
                }
            }
            let mut cr = colmat::c64::new(0.0, 0.0);
            for c in 0..n1 {
                let rc = r3_local[c];
                if rc != 0.0 {
                    cr += c_tilde[(nu, c)] * colmat::c64::new(rc, 0.0);
                }
            }
            let inv = colmat::c64::new(1.0, 0.0) / (ec - poles[nu]);
            total += (lu * cr * inv * inv).re;
        }
        Some(total)
    }

    /// Map a batch of complex `L_tilde` adjoint vectors `v_rows` (len `m`) back to real `w_m`
    /// vectors in the `V_m` basis such that `dot(u_m, w_m) == Re[ sum_nu (u_m * U_m)[nu] * v_tilde[nu] / (eps_c - poles[nu]) ]`,
    /// evaluated via `matmul_c64` in chunks of 256 columns.
    pub(in crate::dcb) fn eval_spectral_left_adjoint_m_batch(
        &self,
        v_rows: &[&[colmat::c64]],
        eps_list: &[f64],
    ) -> Option<Vec<Vec<f64>>> {
        let IpHoleKernel::Spectral { poles, u_mat, .. } = &self.kernel else {
            return None;
        };
        if v_rows.is_empty() {
            return Some(Vec::new());
        }
        debug_assert_eq!(v_rows.len(), eps_list.len());
        let m = poles.len();
        let mut out = Vec::with_capacity(v_rows.len());
        const CHUNK: usize = 256;
        for start in (0..v_rows.len()).step_by(CHUNK) {
            let end = (start + CHUNK).min(v_rows.len());
            let k = end - start;
            let mut scaled = Mat::<colmat::c64>::zeros(m, k);
            for c in 0..k {
                let ec = colmat::c64::new(eps_list[start + c].min(self.eps_max), 0.0);
                let v = v_rows[start + c];
                for nu in 0..m {
                    scaled[(nu, c)] = v[nu] / (ec - poles[nu]);
                }
            }
            let prod = crate::linalg::matmul_c64(u_mat, &scaled);
            for c in 0..k {
                let mut row = Vec::with_capacity(m);
                for r in 0..m {
                    row.push(prod[(r, c)].re);
                }
                out.push(row);
            }
        }
        Some(out)
    }

    /// Evaluate the full right `2h1p` vector `R_Q = (eps_c I - D)^{-1} C * r3_local` (for `Direct`).
    pub(in crate::dcb) fn eval_direct_right_vec(
        &self,
        r3_local: &[f64],
        eps: f64,
    ) -> Result<Vec<f64>, String> {
        let (r_mat, _) = self.eval_right_resolvent(eps)?;
        let n2 = r_mat.nrows();
        let n1 = r_mat.ncols();
        let mut out = vec![0.0_f64; n2];
        for c in 0..n1 {
            let rc = r3_local[c];
            if rc != 0.0 {
                for r in 0..n2 {
                    out[r] += r_mat[(r, c)] * rc;
                }
            }
        }
        Ok(out)
    }

    /// Solve `(eps_c I - D) x = w_q` (column resolvent for `Direct` and mixed `Spectral` adjoints).
    pub(in crate::dcb) fn eval_right_resolvent_col(
        &self,
        w_q: &[f64],
        eps: f64,
    ) -> Result<Vec<f64>, String> {
        if !eps.is_finite() {
            return Err(format!("non-finite IP right resolvent evaluation point eps={eps}"));
        }
        let n2 = self.pairs.len();
        if w_q.len() != n2 {
            return Err(format!(
                "eval_right_resolvent_col dimension mismatch: got {}, expected {n2}",
                w_q.len()
            ));
        }
        let eps_c = eps.min(self.eps_max);
        let out =
            match &self.kernel {
                IpHoleKernel::Zero => vec![0.0; n2],
                IpHoleKernel::Spectral { poles, v_basis, u_mat, u_inv, .. } => {
                    let m = poles.len();
                    let w_m = match v_basis {
                        Some(v) => {
                            let mut proj = vec![0.0; m];
                            for col in 0..m {
                                let mut s = 0.0;
                                for r in 0..n2 {
                                    let wr = w_q[r];
                                    if wr != 0.0 {
                                        s += v[(r, col)] * wr;
                                    }
                                }
                                proj[col] = s;
                            }
                            proj
                        }
                        None => w_q.to_vec(),
                    };
                    let ec = colmat::c64::new(eps_c, 0.0);
                    let mut u_inv_w = vec![colmat::c64::new(0.0, 0.0); m];
                    for k in 0..m {
                        let mut s = colmat::c64::new(0.0, 0.0);
                        for c in 0..m {
                            let wc = w_m[c];
                            if wc != 0.0 {
                                s += u_inv[(k, c)] * colmat::c64::new(wc, 0.0);
                            }
                        }
                        u_inv_w[k] = s / (ec - poles[k]);
                    }
                    let mut out_m = vec![0.0; m];
                    for r in 0..m {
                        let mut s = colmat::c64::new(0.0, 0.0);
                        for k in 0..m {
                            s += u_mat[(r, k)] * u_inv_w[k];
                        }
                        out_m[r] = s.re;
                    }
                    match v_basis {
                        Some(v) => {
                            let mut full = vec![0.0; n2];
                            for col in 0..m {
                                let wc = out_m[col];
                                if wc != 0.0 {
                                    for r in 0..n2 {
                                        full[r] += v[(r, col)] * wc;
                                    }
                                }
                            }
                            full
                        }
                        None => out_m,
                    }
                }
                IpHoleKernel::Direct { d, .. } => {
                    let shifted = Mat::from_fn(n2, n2, |r, col| {
                        if r == col {
                            eps_c - d[(r, col)]
                        } else {
                            -d[(r, col)]
                        }
                    });
                    let rhs = colmat::Col::from_fn(n2, |r| w_q[r]);
                    let x = crate::linalg::LuFactor::new(&shifted).solve_vec(&rhs).ok_or_else(
                        || format!("direct IP right resolvent col failed at eps={eps_c:.6} Ha"),
                    )?;
                    (0..n2).map(|r| x[r]).collect()
                }
            };
        Ok(out)
    }

    /// Solve `(eps_c I - D) x = w_q` in the projected `m`-dimensional eigenbasis for `Spectral`
    /// kernels (returning length `m` for `scatter_q_proj_to_2p`), or full `n2` for `Direct`.
    pub(in crate::dcb) fn eval_right_resolvent_proj_m(
        &self,
        w_q: &[f64],
        eps: f64,
    ) -> Result<Vec<f64>, String> {
        if !eps.is_finite() {
            return Err(format!("non-finite IP right resolvent evaluation point eps={eps}"));
        }
        let n2 = self.pairs.len();
        if w_q.len() != n2 {
            return Err(format!(
                "eval_right_resolvent_proj_m dimension mismatch: got {}, expected {n2}",
                w_q.len()
            ));
        }
        let eps_c = eps.min(self.eps_max);
        match &self.kernel {
            IpHoleKernel::Zero => Ok(Vec::new()),
            IpHoleKernel::Spectral { poles, v_basis, u_mat, u_inv, .. } => {
                let m = poles.len();
                let w_m = match v_basis {
                    Some(v) => {
                        let mut proj = vec![0.0_f64; m];
                        for col in 0..m {
                            let mut s = 0.0;
                            for r in 0..n2 {
                                let wr = w_q[r];
                                if wr != 0.0 {
                                    s += v[(r, col)] * wr;
                                }
                            }
                            proj[col] = s;
                        }
                        proj
                    }
                    None => w_q.to_vec(),
                };
                let ec = colmat::c64::new(eps_c, 0.0);
                let mut u_inv_w = vec![colmat::c64::new(0.0, 0.0); m];
                for k in 0..m {
                    let mut s = colmat::c64::new(0.0, 0.0);
                    for c in 0..m {
                        let wc = w_m[c];
                        if wc != 0.0 {
                            s += u_inv[(k, c)] * colmat::c64::new(wc, 0.0);
                        }
                    }
                    u_inv_w[k] = s / (ec - poles[k]);
                }
                let mut out_m = vec![0.0_f64; m];
                for r in 0..m {
                    let mut s = colmat::c64::new(0.0, 0.0);
                    for k in 0..m {
                        s += u_mat[(r, k)] * u_inv_w[k];
                    }
                    out_m[r] = s.re;
                }
                Ok(out_m)
            }
            IpHoleKernel::Direct { .. } => self.eval_right_resolvent_col(w_q, eps),
        }
    }

    /// Evaluate `c_vec = C^T * w_q` (for `Direct` and mixed `Spectral` transpose of `R_Q = (eps - D)^{-1} C * r3`).
    pub(in crate::dcb) fn eval_direct_c_transpose_vec(&self, w_q: &[f64]) -> Vec<f64> {
        let n1 = self.singles.len();
        match &self.kernel {
            IpHoleKernel::Direct { c_mat, .. } => {
                let n2 = c_mat.nrows();
                let mut out = vec![0.0_f64; n1];
                for c in 0..n1 {
                    let mut s = 0.0;
                    for r in 0..n2 {
                        s += c_mat[(r, c)] * w_q[r];
                    }
                    out[c] = s;
                }
                out
            }
            IpHoleKernel::Spectral { c_tilde, v_basis, u_mat, .. } => {
                // C = V_m * Re[U_m * C_tilde] => C^T * w_q = Re[C_tilde^T * (U_m^T * (V_m^T * w_q))]
                let m = u_mat.nrows();
                let n2 = self.pairs.len();
                let w_m = match v_basis {
                    Some(v) => {
                        let mut proj = vec![0.0; m];
                        for col in 0..m {
                            let mut s = 0.0;
                            for r in 0..n2 {
                                let wr = w_q[r];
                                if wr != 0.0 {
                                    s += v[(r, col)] * wr;
                                }
                            }
                            proj[col] = s;
                        }
                        proj
                    }
                    None => w_q.to_vec(),
                };
                let mut u_t_w = vec![colmat::c64::new(0.0, 0.0); m];
                for k in 0..m {
                    let mut s = colmat::c64::new(0.0, 0.0);
                    for r in 0..m {
                        let wr = w_m[r];
                        if wr != 0.0 {
                            s += u_mat[(r, k)] * colmat::c64::new(wr, 0.0);
                        }
                    }
                    u_t_w[k] = s;
                }
                let mut out = vec![0.0_f64; n1];
                for c in 0..n1 {
                    let mut s = colmat::c64::new(0.0, 0.0);
                    for k in 0..m {
                        s += c_tilde[(k, c)] * u_t_w[k];
                    }
                    out[c] = s.re;
                }
                out
            }
            IpHoleKernel::Zero => vec![0.0; n1],
        }
    }

    /// Map a real `w_m` vector (len `m`) to full `2h1p` space `w_q = V_m * w_m` (or copy if `v_basis` is `None`).
    pub(in crate::dcb) fn lift_spectral_to_q(&self, w_m: &[f64]) -> Vec<f64> {
        match &self.kernel {
            IpHoleKernel::Spectral { v_basis: Some(v), .. } => {
                let n2 = v.nrows();
                let m = v.ncols();
                let mut out = vec![0.0_f64; n2];
                for col in 0..m {
                    let wc = w_m[col];
                    if wc != 0.0 {
                        for r in 0..n2 {
                            out[r] += v[(r, col)] * wc;
                        }
                    }
                }
                out
            }
            IpHoleKernel::Spectral { v_basis: None, .. } => w_m.to_vec(),
            _ => w_m.to_vec(),
        }
    }
}

/// Bare MP2 `1h <-> 2h1p` core-hole channel (`H_PQ = V_bare`, `H_QQ = diag(eps_p - eps_i - eps_j)`),
/// optionally compressed onto a certified orthonormal Möbius-Lanczos Krylov subspace `V_proj`
/// (`m <= 32 * n1`) so both `Sigma_2h1p` / `-d Sigma_2h1p / d eps` and projected `O_PQ + O_QP + O_QQ`
/// operator responses evaluate in `O(m)` time to `< 1e-11` relative accuracy.
#[derive(Clone)]
pub(in crate::dcb) struct BareMp2IpChannel {
    pub(in crate::dcb) singles: Vec<usize>,
    pub(in crate::dcb) pairs: Vec<PairState>,
    /// Real effective poles (`length m <= n2`), identical to `e_q` when `v_proj` is `None`.
    pub(in crate::dcb) poles: Vec<f64>,
    /// Projected couplings `v_pq * V_proj` (`n1 x m`), identical to `v_pq` when `v_proj` is `None`.
    pub(in crate::dcb) b_tilde: Mat<f64>,
    /// Orthonormal Krylov basis `V_proj` (`n2 x m`, `V^T V = I_m`), or `None` when uncompressed.
    pub(in crate::dcb) v_proj: Option<Mat<f64>>,
    #[cfg(test)]
    pub(in crate::dcb) e_q: Vec<f64>,
    #[cfg(test)]
    pub(in crate::dcb) v_pq: Mat<f64>,
}

/// Compress a diagonal bare MP2 `2h1p` channel `(e_q, v_pq)` onto an orthonormal multi-shift
/// rational Krylov basis `V` (`n2 x m`, `V^T V = I_m`) projected through
/// `M = (diag(e_q) - sigma0 I)^{-1}`, certifying the full resolvent-vector error
/// `||r_proj(eps) - r_exact(eps)||_F <= 1e-10 ||r_exact||_F` across `[e_min - 500, e_min - 0.1]`
/// so every bounded one-body operator response (`O_PQ, O_QP, O_QQ`) and exact `O = J` Ward
/// identity are preserved simultaneously across 5 decades of spectator energy.
fn compress_bare_mp2_channel(
    e_q: &[f64],
    v_pq: &Mat<f64>,
) -> Option<(Vec<f64>, Mat<f64>, Mat<f64>)> {
    const N_SHIFTS: usize = 40;
    let n1 = v_pq.nrows();
    let n2 = e_q.len();
    if n1 == 0 || n2 <= 24 * n1 {
        return None;
    }
    if e_q.iter().any(|&e| !e.is_finite()) {
        return None;
    }
    let e_min = e_q.iter().copied().fold(f64::INFINITY, f64::min);
    let sigma0 = e_min - 0.25;
    let u: Vec<f64> = e_q.iter().map(|&e| 1.0 / (e - sigma0)).collect();
    if u.iter().any(|&v| !(v > 0.0 && v.is_finite())) {
        return None;
    }

    let mut q_cols: Vec<Vec<f64>> = Vec::with_capacity((N_SHIFTS + 1) * n1);
    let ortho_append = |q_cols: &mut Vec<Vec<f64>>, candidates: Vec<Vec<f64>>| {
        for mut v in candidates {
            for _ in 0..2 {
                for q in q_cols.iter() {
                    let dot: f64 = q.iter().zip(&v).map(|(a, b)| a * b).sum();
                    for (vi, &qi) in v.iter_mut().zip(q) {
                        *vi -= dot * qi;
                    }
                }
            }
            let nrm = v.iter().map(|&x| x * x).sum::<f64>().sqrt();
            if nrm.is_finite() && nrm > 1e-14 {
                for vi in &mut v {
                    *vi /= nrm;
                }
                q_cols.push(v);
            }
        }
    };

    let init: Vec<Vec<f64>> = (0..n1).map(|r| (0..n2).map(|a| v_pq[(r, a)]).collect()).collect();
    ortho_append(&mut q_cols, init);
    // 40 geometrically spaced shifts spanning `[e_min - 3500, e_min - 0.02]` (ratio 1.36x)
    // yield `< 4e-12` resolvent-vector accuracy across 5 decades even when `e_max ~ 5e4 Ha`.
    for k in 0..N_SHIFTS {
        if q_cols.len() >= n2 {
            break;
        }
        let s = e_min - 0.02 * 1.36_f64.powi(k as i32);
        let shifted: Vec<Vec<f64>> =
            (0..n1).map(|r| (0..n2).map(|a| v_pq[(r, a)] / (e_q[a] - s)).collect()).collect();
        ortho_append(&mut q_cols, shifted);
    }
    let m = q_cols.len();
    if m == 0 || m >= n2 {
        return None;
    }

    let mut t_mat = Mat::<f64>::zeros(m, m);
    for c in 0..m {
        for r in 0..=c {
            let dot: f64 = (0..n2).map(|a| q_cols[r][a] * u[a] * q_cols[c][a]).sum();
            t_mat[(r, c)] = dot;
            t_mat[(c, r)] = dot;
        }
    }
    let (mu, u_eig) = crate::linalg::symmetric_eigen(&t_mat);
    let mut poles = Vec::with_capacity(m);
    for &mk in &mu {
        if !(mk > 0.0 && mk.is_finite()) {
            return None;
        }
        poles.push(sigma0 + 1.0 / mk);
    }

    let q_mat = Mat::from_fn(n2, m, |a, k| q_cols[k][a]);
    let v_proj = crate::linalg::matmul(&q_mat, &u_eig);
    let b_tilde = crate::linalg::matmul(v_pq, &v_proj);

    // Certify the full resolvent-vector accuracy across `[e_min - 500, e_min - 0.1]`.
    for &offset in &[0.1, 0.5, 5.0, 50.0, 500.0] {
        let eps = e_min - offset;
        let coeff = Mat::from_fn(m, n1, |k, c| b_tilde[(c, k)] / (eps - poles[k]));
        let r_proj = crate::linalg::matmul(&v_proj, &coeff);
        let mut err_sq = 0.0_f64;
        let mut ref_sq = 0.0_f64;
        for c in 0..n1 {
            for a in 0..n2 {
                let re = v_pq[(c, a)] / (eps - e_q[a]);
                let d = r_proj[(a, c)] - re;
                err_sq += d * d;
                ref_sq += re * re;
            }
        }
        if err_sq.sqrt() > 1e-10 * (1e-12 + ref_sq.sqrt()) {
            return None;
        }
    }
    Some((poles, b_tilde, v_proj))
}

/// Compact bare MP2 `2h1p` core-hole space across all active core `kappa` channels.
/// Retains only active spinors and certified Krylov-compressed `(singles, pairs, poles, b_tilde, v_proj)`
/// channel blocks (without storing `y_k` Coulomb factors) so both the `2h1p` CBS-minus-FNO self-energy
/// and its exact one-body operator response (`O_PQ + O_QP + O_QQ`) share the identical parent space.
#[derive(Clone)]
pub(in crate::dcb) struct BareMp2IpSpace {
    pub(in crate::dcb) orbs: Vec<ActiveOrb>,
    pub(in crate::dcb) core_by_kap: BTreeMap<i32, Vec<usize>>,
    pub(in crate::dcb) virt_by_kap: BTreeMap<i32, Vec<usize>>,
    pub(in crate::dcb) z_e1: Vec<f64>,
    pub(in crate::dcb) channels: BTreeMap<i32, BareMp2IpChannel>,
}

impl BareMp2IpSpace {
    pub(in crate::dcb) fn build(cs: &CoulombSpace) -> Self {
        let w = Recoupling::new(cs);
        let pair_allowed = |p: usize, q: usize, pair: usize| {
            let (jp, jq) = (cs.orbs[p].j, cs.orbs[q].j);
            (jp - jq).abs() <= pair as f64
                && pair as f64 <= jp + jq
                && (p != q || pair.is_multiple_of(2))
        };
        let parity = |p: usize, q: usize| (cs.orbs[p].l + cs.orbs[q].l) % 2;
        let bare_coul = |p: usize, q: usize, i: usize, j: usize, pair: usize| -> f64 {
            if parity(p, q) != parity(i, j) {
                return 0.0;
            }
            let direct = |ii: usize, jj: usize| {
                w.coefficients(cs, [p, q, ii, jj], pair)
                    .iter()
                    .enumerate()
                    .filter(|(_, val)| **val != 0.0)
                    .map(|(k, val)| val * cs.x_k(k, p, q, ii, jj))
                    .sum::<f64>()
            };
            let ex = phase(cs.orbs[i].j + cs.orbs[j].j - pair as f64);
            direct(i, j) - ex * direct(j, i)
        };

        let build_channel =
            |(&kap, singles): (&i32, &Vec<usize>)| -> Option<(i32, BareMp2IpChannel)> {
                let &c_ref = singles.first()?;
                let deg = 2.0 * cs.orbs[c_ref].j + 1.0;
                let mut pairs = Vec::new();
                for (a, &i) in cs.core_indices.iter().enumerate() {
                    for &j in &cs.core_indices[a..] {
                        for &p in &cs.virt_indices {
                            if parity(i, j) != parity(p, c_ref) {
                                continue;
                            }
                            for pair in 0..w.nk {
                                if pair_allowed(i, j, pair) && pair_allowed(p, c_ref, pair) {
                                    let norm = (((2 * pair + 1) as f64)
                                        / (deg * if i == j { 2.0 } else { 1.0 }))
                                    .sqrt();
                                    pairs.push(PairState { i, j, p, pair, norm });
                                }
                            }
                        }
                    }
                }
                let n1 = singles.len();
                let n2 = pairs.len();
                let mut e_q = Vec::with_capacity(n2);
                let mut v_pq = Mat::<f64>::zeros(n1, n2);
                for (a, &s) in pairs.iter().enumerate() {
                    e_q.push(
                        cs.orbs[s.p].energy_au - cs.orbs[s.i].energy_au - cs.orbs[s.j].energy_au,
                    );
                    for (r, &x) in singles.iter().enumerate() {
                        v_pq[(r, a)] = s.norm * bare_coul(s.i, s.j, s.p, x, s.pair);
                    }
                }
                let (poles, b_tilde, v_proj) = match compress_bare_mp2_channel(&e_q, &v_pq) {
                    Some((poles, b_tilde, v_proj)) => (poles, b_tilde, Some(v_proj)),
                    None => (e_q.clone(), v_pq.clone(), None),
                };
                Some((
                    kap,
                    BareMp2IpChannel {
                        singles: singles.clone(),
                        pairs,
                        poles,
                        b_tilde,
                        v_proj,
                        #[cfg(test)]
                        e_q,
                        #[cfg(test)]
                        v_pq,
                    },
                ))
            };
        #[cfg(not(target_arch = "wasm32"))]
        let channels: BTreeMap<i32, BareMp2IpChannel> = {
            use rayon::prelude::*;
            let entries: Vec<_> = cs.core_by_kap.iter().collect();
            entries.into_par_iter().filter_map(build_channel).collect()
        };
        #[cfg(target_arch = "wasm32")]
        let channels: BTreeMap<i32, BareMp2IpChannel> =
            cs.core_by_kap.iter().filter_map(build_channel).collect();

        Self {
            orbs: cs.orbs.clone(),
            core_by_kap: cs.core_by_kap.clone(),
            virt_by_kap: cs.virt_by_kap.clone(),
            z_e1: cs.z_e1.clone(),
            channels,
        }
    }

    /// Accumulate `sign * (Sigma_2h1p(eps_t), -d Sigma_2h1p / d eps_t)` in place (zero allocations).
    pub(in crate::dcb) fn add_sigma_and_overlap_2h1p(
        &self,
        kap: i32,
        eps_t: f64,
        sign: f64,
        sig: &mut [f64],
        dsig: &mut [f64],
    ) {
        let Some(ch) = self.channels.get(&kap) else {
            return;
        };
        let n1 = ch.singles.len();
        let m = ch.poles.len();
        if n1 == 1 {
            let mut s0 = 0.0_f64;
            let mut ds0 = 0.0_f64;
            for k in 0..m {
                let inv = 1.0 / (eps_t - ch.poles[k]);
                let b = ch.b_tilde[(0, k)];
                let t = b * b * inv;
                s0 += t;
                ds0 += t * inv;
            }
            sig[0] += sign * s0;
            dsig[0] += sign * ds0;
            return;
        }
        for k in 0..m {
            let inv = 1.0 / (eps_t - ch.poles[k]);
            let inv2 = inv * inv;
            for r in 0..n1 {
                let vr = sign * ch.b_tilde[(r, k)];
                if vr == 0.0 {
                    continue;
                }
                for c in 0..n1 {
                    let prod = vr * ch.b_tilde[(c, k)];
                    sig[r * n1 + c] += prod * inv;
                    dsig[r * n1 + c] += prod * inv2;
                }
            }
        }
    }

    /// Evaluate the `n1 x n1` bare MP2 `2h1p` self-energy `V_PQ (eps_t - E_Q)^{-1} V_QP`
    /// and its negative derivative `V_PQ (eps_t - E_Q)^{-2} V_QP` in channel `kap`.
    #[cfg(test)]
    pub(in crate::dcb) fn eval_sigma_and_overlap_2h1p(
        &self,
        kap: i32,
        eps_t: f64,
    ) -> (Vec<f64>, Vec<f64>) {
        let Some(ch) = self.channels.get(&kap) else {
            return (Vec::new(), Vec::new());
        };
        let n1 = ch.singles.len();
        let mut s = vec![0.0_f64; n1 * n1];
        let mut ds = vec![0.0_f64; n1 * n1];
        self.add_sigma_and_overlap_2h1p(kap, eps_t, 1.0, &mut s, &mut ds);
        (s, ds)
    }
}
