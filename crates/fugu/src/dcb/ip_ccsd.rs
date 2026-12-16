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

use colmat::{Mat, Par};

use super::all_order::{CcsdCore, CoulombSpace};
use crate::angular::wigner6j;

mod composite;
pub use composite::{solve_cbs_ip_ccsd_core_holes, CbsIpHoleConfig, CbsIpHoleState};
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

fn phase(n: f64) -> f64 {
    if n.round() as i32 & 1 == 0 {
        1.0
    } else {
        -1.0
    }
}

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
struct PairState {
    i: usize,
    j: usize,
    p: usize,
    pair: usize,
    norm: f64,
}

struct Vertices<'a> {
    cs: &'a CoulombSpace,
    cc: &'a CcsdCore,
    w: Recoupling,
    pos: Vec<usize>,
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

    fn doubles(&self, p: usize, q: usize, i: usize, j: usize, pair: usize) -> f64 {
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

struct IpMatrix {
    h: Mat<f64>,
    reference: usize,
    singles: Vec<usize>,
    pairs: Vec<PairState>,
    #[cfg(test)]
    j2: Vec<i32>,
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
    fn build(cs: &CoulombSpace, cc: &CcsdCore, c: usize) -> Result<Self, String> {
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

        // Particle line, both hole lines and the dressed HH ladder.
        let mut hh = BTreeMap::new();
        for (a, s) in pairs.iter().enumerate() {
            let PairState { i, j, p, pair, norm } = *s;
            for (b, t) in pairs.iter().enumerate() {
                if pair != t.pair {
                    continue;
                }
                let (k, l) = (t.i, t.j);
                let entry = &mut h[(n1 + a, n1 + b)];
                if i == k && j == l {
                    *entry += v.f(p, t.p);
                }
                if p != t.p {
                    continue;
                }
                let w = hh.entry((pair, k, l, i, j)).or_insert_with(|| {
                    let one_body = |i, j| {
                        (if l == j { v.f(k, i) } else { 0.0 })
                            + (if k == i { v.f(l, j) } else { 0.0 })
                    };
                    v.coul(k, l, i, j, pair) + ladder_at(pair, k, l, i, j) - one_body(i, j)
                        + v.exchange(i, j, pair) * one_body(j, i)
                });
                *entry += norm / t.norm * (*w) / if k == l { 2.0 } else { 1.0 };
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
    /// Safe upper energy bound `eps_max` below the `2h1p` continuum threshold.
    pub(crate) eps_max: f64,
    kernel: IpHoleKernel,
}

enum IpHoleKernel {
    Zero,
    /// Exact spectral form `Sigma(eps)[r, c] = Re[ sum_k residues[k][r*n1 + c] / (eps - poles[k]) ]`.
    Spectral {
        poles: Vec<colmat::c64>,
        residues: Vec<Vec<colmat::c64>>,
    },
    /// Fallback direct LU resolvent `B (eps I - D)^{-1} C` if `D` is ever near-defective.
    Direct {
        b: Mat<f64>,
        c_mat: Mat<f64>,
        d: Mat<f64>,
    },
}

fn direct_ip_self_energy(
    b: &Mat<f64>,
    c_mat: &Mat<f64>,
    d: &Mat<f64>,
    eps: f64,
) -> Option<Mat<f64>> {
    let n2 = d.nrows();
    let shifted =
        Mat::from_fn(n2, n2, |r, col| if r == col { eps - d[(r, col)] } else { -d[(r, col)] });
    let x = crate::linalg::LuFactor::new(&shifted).solve_mat(c_mat)?;
    Some(crate::linalg::matmul(b, &x))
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

/// Build spectral pole/residue kernel for a small `m x m` matrix `d_small` with couplings
/// `b_small` (`n1 x m`) and `c_small` (`m x n1`), verified against direct LU at `eps_test`.
fn build_spectral_kernel(
    b_small: &Mat<f64>,
    c_small: &Mat<f64>,
    d_small: &Mat<f64>,
    eps_test: f64,
) -> Option<(f64, Vec<colmat::c64>, Vec<Vec<colmat::c64>>)> {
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
    let b_c64 = Mat::from_fn(n1, m, |r, col| c64::new(b_small[(r, col)], 0.0));
    let mut c_tilde = Mat::from_fn(m, n1, |r, col| c64::new(c_small[(r, col)], 0.0));
    lu.solve_in_place(c_tilde.as_mut(), Par::Seq);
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
    (err < 1e-10).then_some((min_pole, poles, residues))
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

/// Adaptive Block-Arnoldi projection of `B (eps I - D)^{-1} C` into an orthonormal subspace `V_m`.
/// Returns `Some((eps_max, poles, residues))` when the exact full-space resolvent residual at
/// `eps_max` satisfies `||(eps_max I - D)(V_m Y) - C||_F <= 1e-11 ||C||_F`.
pub(crate) fn build_arnoldi_self_energy(
    b: &Mat<f64>,
    c_mat: &Mat<f64>,
    d: &Mat<f64>,
    max_1h_diag: f64,
) -> Option<(f64, Vec<colmat::c64>, Vec<Vec<colmat::c64>>)> {
    let n1 = b.nrows();
    let n2 = d.nrows();
    let c_norm = {
        let mut s = 0.0;
        for col in 0..n1 {
            for r in 0..n2 {
                s += c_mat[(r, col)] * c_mat[(r, col)];
            }
        }
        s.sqrt()
    };
    if c_norm <= 1e-30 {
        let min_diag = (0..n2).map(|i| d[(i, i)]).fold(f64::INFINITY, f64::min);
        return Some((max_1h_diag.min(min_diag - 0.25), Vec::new(), Vec::new()));
    }

    let mut basis: Vec<Vec<f64>> = Vec::new();
    let mut images: Vec<Vec<f64>> = Vec::new();
    // Seed with all columns of `C` plus the lowest-diagonal 2h1p unit vector (to resolve `min_2h1p`).
    for col in 0..n1 {
        let mut v: Vec<f64> = (0..n2).map(|r| c_mat[(r, col)]).collect();
        if orthonormalize_against(&basis, &mut v) > 1e-13 {
            basis.push(v);
        }
    }
    let min_diag_idx =
        (0..n2).min_by(|&a, &b_idx| d[(a, a)].total_cmp(&d[(b_idx, b_idx)])).unwrap_or(0);
    let mut e_min = vec![0.0; n2];
    e_min[min_diag_idx] = 1.0;
    if orthonormalize_against(&basis, &mut e_min) > 1e-13 {
        basis.push(e_min);
    }

    let max_dim = n2.min(180);
    let mut processed = 0usize;
    let mut prev_min_pole = f64::INFINITY;
    let mut next_check = (basis.len() + 18).min(max_dim);

    while processed < basis.len() {
        let end = basis.len().min(processed + 8);
        let batch_n = end - processed;
        let q_batch = Mat::from_fn(n2, batch_n, |r, c| basis[processed + c][r]);
        let dq_batch = crate::linalg::matmul(d, &q_batch);
        for c in 0..batch_n {
            let mut img: Vec<f64> = (0..n2).map(|r| dq_batch[(r, c)]).collect();
            images.push(img.clone());
            if basis.len() < max_dim && orthonormalize_against(&basis, &mut img) > 1e-13 {
                basis.push(img);
            }
        }
        processed = end;

        let m = images.len();
        let at_end = processed == basis.len() || m >= max_dim;
        if m < next_check && !at_end {
            continue;
        }
        next_check = (m + 12).min(max_dim);

        // Compute `H_m = V_m^T (D V_m)` (`m x m`) and `C_m = V_m^T C` (`m x n1`) using BLAS-3.
        let v_mat = Mat::from_fn(n2, m, |r, c| basis[c][r]);
        let dv_mat = Mat::from_fn(n2, m, |r, c| images[c][r]);
        let v_t = v_mat.transpose().to_owned();
        let h_m = crate::linalg::matmul(&v_t, &dv_mat);
        let c_m = crate::linalg::matmul(&v_t, c_mat);

        let eig_h = match h_m.as_ref().eigen(Par::Seq) {
            Ok(e) => e,
            Err(_) => continue,
        };
        let min_pole =
            (0..m).map(|k| eig_h.S()[k].re).filter(|v| v.is_finite()).fold(f64::INFINITY, f64::min);
        if !min_pole.is_finite() {
            continue;
        }
        let eps_max = max_1h_diag.min(min_pole - 0.25);
        let shifted =
            Mat::from_fn(m, m, |r, c| if r == c { eps_max - h_m[(r, c)] } else { -h_m[(r, c)] });
        let Some(y) = crate::linalg::LuFactor::new(&shifted).solve_mat(&c_m) else {
            prev_min_pole = min_pole;
            continue;
        };
        // Exact full-space residual `R = eps_max (V_m Y) - (D V_m) Y - C` with zero extra matvec.
        let vy = crate::linalg::matmul(&v_mat, &y);
        let dvy = crate::linalg::matmul(&dv_mat, &y);
        let mut res_sq = 0.0_f64;
        for col in 0..n1 {
            for r in 0..n2 {
                let diff = eps_max * vy[(r, col)] - dvy[(r, col)] - c_mat[(r, col)];
                res_sq += diff * diff;
            }
        }
        let rel_res = res_sq.sqrt() / c_norm;
        let pole_stable = (min_pole - prev_min_pole).abs() < 1e-5 || m == n2;
        prev_min_pole = min_pole;
        if rel_res <= 1e-11 && (pole_stable || rel_res <= 1e-13) {
            let b_m = crate::linalg::matmul(b, &v_mat);
            let (_, poles, residues) = build_spectral_kernel(&b_m, &c_m, &h_m, eps_max - 0.5)?;
            return Some((eps_max, poles, residues));
        }
        if m >= max_dim {
            break;
        }
    }
    None
}

impl IpHoleSelfEnergy {
    /// Build the exact `1h -> 2h1p -> 1h` self-energy for the `kappa` channel of core orbital `c`.
    pub(crate) fn build(cs: &CoulombSpace, cc: &CcsdCore, c: usize) -> Result<Self, String> {
        let matrix = IpMatrix::build(cs, cc, c)?;
        let n1 = matrix.singles.len();
        let dim = matrix.h.nrows();
        let n2 = dim - n1;
        if n2 == 0 {
            return Ok(Self { singles: matrix.singles, eps_max: 0.0, kernel: IpHoleKernel::Zero });
        }
        let b = matrix.h.submatrix(0, n1, n1, n2).to_owned();
        let c_mat = matrix.h.submatrix(n1, 0, n2, n1).to_owned();
        let d = matrix.h.submatrix(n1, n1, n2, n2).to_owned();
        let max_1h_diag = (0..n1).map(|i| matrix.h[(i, i)]).fold(f64::NEG_INFINITY, f64::max);

        // Large 2h1p blocks: certified adaptive Block-Arnoldi projection (`O(m n2^2)`).
        if n2 > 64 {
            if let Some((eps_max, poles, residues)) =
                build_arnoldi_self_energy(&b, &c_mat, &d, max_1h_diag)
            {
                return Ok(Self {
                    singles: matrix.singles,
                    eps_max,
                    kernel: IpHoleKernel::Spectral { poles, residues },
                });
            }
        }

        // Small 2h1p blocks (or rare Arnoldi non-convergence): exact dense spectral decomposition.
        let min_diag = (0..n2).map(|i| d[(i, i)]).fold(f64::INFINITY, f64::min);
        let eps_probe = max_1h_diag.min(min_diag - 0.75);
        if let Some((min_2h1p, poles, residues)) = build_spectral_kernel(&b, &c_mat, &d, eps_probe)
        {
            let eps_max = max_1h_diag.min(min_2h1p - 0.25);
            return Ok(Self {
                singles: matrix.singles,
                eps_max,
                kernel: IpHoleKernel::Spectral { poles, residues },
            });
        }
        let eps_max = max_1h_diag.min(min_diag - 0.5);
        Ok(Self { singles: matrix.singles, eps_max, kernel: IpHoleKernel::Direct { b, c_mat, d } })
    }

    /// Evaluate the `n1 x n1` hole self-energy matrix `Sigma_kappa(eps)`.
    pub(crate) fn eval(&self, eps: f64) -> Result<Mat<f64>, String> {
        if !eps.is_finite() {
            return Err(format!("non-finite IP hole self-energy evaluation point eps={eps}"));
        }
        let n1 = self.singles.len();
        let eps_c = eps.min(self.eps_max);
        let sig = match &self.kernel {
            IpHoleKernel::Zero => Mat::zeros(n1, n1),
            IpHoleKernel::Spectral { poles, residues } => {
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
}
