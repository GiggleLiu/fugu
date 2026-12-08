//! Connected electron-attachment Hamiltonian in normalized 1p and 2p1h CSFs.
//! Pair angular momentum handles the particle ladder. The particle-hole terms
//! use a Racah transform to the rank of the stored CCSD ring intermediate.

use super::coupling::Channel;
use super::radial::{ea_from_radial, ea_labels, ea_to_radial, ea_weight_j, RadialAmplitudes};
use crate::angular::wigner6j;
use crate::dcb::all_order::{CcsdCore, CoulombSpace, LccsdValence};
use crate::dcb::bspline::j_from_kappa;
use crate::dcb::ip_ccsd::Recoupling;
use crate::linalg::{col_as_slice, col_from_slice, lu_solve_vec, matvec, matvec_tr};
use colmat::{Col, Mat, Scale};
use std::collections::HashMap;

#[derive(Clone, Copy)]
struct Pair {
    a: usize,
    b: usize,
    i: usize,
    j: usize,
    weight: f64,
}

struct Vertices<'a> {
    cs: &'a CoulombSpace,
    cc: &'a CcsdCore,
    pos: Vec<usize>,
    angular: Recoupling,
    kappa: i32,
    // Each pair needs two ordered 6j rows for coupling its hole to the total J.
    // Index by |κ|, independent of the number of radial orbitals.
    external: HashMap<([u32; 3], usize), Vec<f64>>,
}

fn phase(n: f64) -> f64 {
    if n.round() as i32 & 1 == 0 {
        1.
    } else {
        -1.
    }
}

impl Vertices<'_> {
    fn swap(&self, a: usize, b: usize, j: usize) -> f64 {
        -phase(self.cs.orbs[a].j + self.cs.orbs[b].j - j as f64)
    }

    fn f(&self, p: usize, q: usize) -> f64 {
        let cs = self.cs;
        let (op, oq) = (&cs.orbs[p], &cs.orbs[q]);
        if op.kappa != oq.kappa {
            return 0.;
        }
        let h = &self.cc.hbar;
        let (rp, rq) = (self.pos[p], self.pos[q]);
        let nv = cs.virt_indices.len();
        let bare = if p == q { op.energy_au } else { 0. };
        bare + match (op.is_core, oq.is_core) {
            (false, false) => h.f_mr_bar[rp * nv + rq],
            (true, true) => h.f_ca_bar[rp * cs.core_indices.len() + rq],
            (true, false) => h.f_ar[rp * nv + rq],
            (false, true) => unreachable!("vo singles residual"),
        }
    }

    fn pair_value(&self, ids: [usize; 4], pair: usize, mut value: impl FnMut(usize) -> f64) -> f64 {
        self.angular
            .coefficients(self.cs, ids, pair)
            .iter()
            .enumerate()
            .filter(|(_, w)| **w != 0.)
            .map(|(k, w)| w * value(k))
            .sum()
    }

    fn g(&self, a: usize, b: usize, r: usize, s: usize, pair: usize) -> f64 {
        self.pair_value([a, b, r, s], pair, |k| {
            self.cc.hbar.t1_coul.x_tilde_k(self.cs, k, a, b, r, s)
        })
    }

    fn t(&self, a: usize, b: usize, i: usize, j: usize, pair: usize) -> f64 {
        self.pair_value([a, b, i, j], pair, |k| {
            self.cc.core.t2_tilde.get(k, self.pos[i], self.pos[j], self.pos[a], self.pos[b])
        })
    }

    // W(ab,rs) = g'(ab,rs) + 1/2 sum_kl t(ab,kl) g'(kl,rs).
    fn ladder(&self, out: Pair, r: usize, s: usize) -> f64 {
        let holes = &self.cs.core_indices;
        let mut value = self.g(out.a, out.b, r, s, out.j);
        for (x, &h) in holes.iter().enumerate() {
            for &i in &holes[x..] {
                let t = self.t(out.a, out.b, h, i, out.j);
                if t != 0. {
                    value += t * self.g(h, i, r, s, out.j) / if h == i { 2. } else { 1. };
                }
            }
        }
        value
    }

    // Project a direct particle-hole multipole, antisymmetrizing its two particles.
    fn project(&self, p: Pair, w: impl Fn(usize, usize, usize) -> f64) -> f64 {
        let direct = |a, b| {
            self.external_row(a, b, p)
                .iter()
                .enumerate()
                .filter(|(_, c)| **c != 0.)
                .map(|(k, c)| c * w(a, b, k))
                .sum::<f64>()
        };
        (direct(p.a, p.b) + self.swap(p.a, p.b, p.j) * direct(p.b, p.a)) / p.weight
    }

    fn external_row(&self, a: usize, b: usize, p: Pair) -> &[f64] {
        &self.external[&([a, b, p.i].map(|i| self.cs.orbs[i].kappa.unsigned_abs()), p.j)]
    }

    // Ordered pair amplitude for the radial pair (a,b) in an incoming unit CSF.
    fn ordered_pair(&self, p: Pair, a: usize, b: usize) -> f64 {
        if (a, b) == (p.a, p.b) {
            p.weight
        } else if (a, b) == (p.b, p.a) {
            self.swap(a, b, p.j) * p.weight
        } else {
            0.
        }
    }

    // Antisymmetrized incoming particle-hole multipole in the requested ordering.
    fn incoming(&self, p: Pair, a: usize, b: usize, k: usize) -> f64 {
        let w = self.ordered_pair(p, a, b);
        if w == 0. {
            return 0.;
        }
        w * ((2 * p.j + 1) * (2 * k + 1)) as f64 * self.external_row(a, b, p)[k]
    }

    fn pair_to_one(&self, x: usize, p: Pair) -> f64 {
        let mut value = self.g(x, p.i, p.a, p.b, p.j) / p.weight;
        let deg = |a: usize| 2. * self.cs.orbs[a].j + 1.;
        let fac = (deg(p.i) / deg(x)).sqrt();
        if x == p.a {
            value += fac * self.f(p.i, p.b) * self.incoming(p, x, p.b, 0);
        } else if x == p.b {
            value += fac * self.f(p.i, p.a) * self.incoming(p, x, p.a, 0);
        }
        value
    }

    fn one_to_pair(&self, p: Pair, x: usize) -> f64 {
        let mut pair = self.ladder(p, x, p.i);
        for &h in &self.cs.core_indices {
            if self.cs.orbs[h].kappa == self.cs.orbs[x].kappa {
                pair -= self.f(h, x) * self.t(p.a, p.b, h, p.i, p.j);
            }
        }
        // P(ab) g'(a h, x e) t(e b,h i) in the particle-hole coupling.
        pair / p.weight
            + self.project(p, |a, b, k| {
                let mut sum = 0.;
                for &h in &self.cs.core_indices {
                    for &e in &self.cs.virt_indices {
                        let t = self.cc.core.t2_tilde.get(
                            k,
                            self.pos[h],
                            self.pos[p.i],
                            self.pos[e],
                            self.pos[b],
                        );
                        if t != 0. {
                            let g = self.cc.hbar.t1_coul.x_tilde_k(self.cs, k, a, h, x, e);
                            sum += phase(self.cs.orbs[h].j + self.cs.orbs[e].j + k as f64 + 1.)
                                * g
                                * t;
                        }
                    }
                }
                sum / (2 * k + 1) as f64
            })
    }

    fn pair_to_pair(&self, out: Pair, ket: Pair) -> f64 {
        let mut value = 0.;
        if out.j == ket.j {
            let overlap = self.ordered_pair(ket, out.a, out.b);
            value -= self.f(ket.i, out.i) * overlap;
            if out.i == ket.i {
                for r in [Some(ket.a), (ket.a != ket.b).then_some(ket.b)].into_iter().flatten() {
                    value += self.f(out.a, r) * self.ordered_pair(ket, r, out.b);
                    value += self.f(out.b, r) * self.ordered_pair(ket, out.a, r);
                }
                value += self.ladder(out, ket.a, ket.b) * ket.weight
                    / if ket.a == ket.b { 2. } else { 1. };
            }
        }
        // The contracted three-body vertex factors through one internal core
        // spinor of the external symmetry.
        for &h in &self.cs.core_indices {
            if self.cs.orbs[h].kappa == self.kappa {
                value -= self.t(out.a, out.b, h, out.i, out.j)
                    * self.g(h, ket.i, ket.a, ket.b, ket.j)
                    / ket.weight;
            }
        }
        // Dress the PH pair with the same Wbar(k) used by the valence amplitude solve.
        value / out.weight
            + self.project(out, |a, b, k| {
                let e = if a == ket.a {
                    ket.b
                } else if a == ket.b {
                    ket.a
                } else {
                    return 0.;
                };
                let parity = (self.cs.orbs[b].l + self.cs.orbs[out.i].l) % 2;
                let block = &self.cc.hbar.w_ph_bar[k][parity];
                let nv = self.cs.virt_indices.len();
                let row = block.row_of[self.pos[out.i] * nv + self.pos[b]];
                let col = block.row_of[self.pos[ket.i] * nv + self.pos[e]];
                if row == usize::MAX || col == usize::MAX {
                    return 0.;
                }
                block.mat[(row, col)] * self.incoming(ket, a, e, k)
            })
    }
}

/// Connected EA-EOM-CCSD Hamiltonian for one Dirac symmetry. Its eigenvalues
/// are attachment energies relative to the closed CCSD reference.
pub struct SphericalEaHamiltonian {
    /// Rows and columns are normalized 1p and 2p1h configurations.
    pub matrix: Mat<f64>,
    labels: Vec<Channel>,
    kappa: i32,
    reference_key: u64,
}

/// Left EA-EOM root with LᵀR = 1 for the supplied all-order right root.
#[derive(Debug, Clone)]
pub struct SphericalEaLeft {
    pub radial: RadialAmplitudes,
    pub coupled: Vec<f64>,
    /// Infinity norm of the left eigenvector residual, in Hartree.
    pub residual: f64,
    /// Infinity norm of the supplied right eigenvector residual, in Hartree.
    pub right_residual: f64,
}

impl SphericalEaHamiltonian {
    /// Assemble Hbar − E_CC directly from the radial CCSD intermediates.
    pub fn new(cs: &CoulombSpace, cc: &CcsdCore, kappa: i32) -> Result<Self, String> {
        if !cc.is_converged() || cc.hbar.reference_key != cs.reference_key() {
            return Err("EA requires a converged CCSD core in the supplied space".into());
        }
        if kappa == 0 || kappa == i32::MIN {
            return Err("invalid Dirac symmetry for attachment".into());
        }
        let jv = j_from_kappa(kappa);
        let mut pos = vec![0; cs.orbs.len()];
        for ids in [&cs.core_indices, &cs.virt_indices] {
            for (idx, &orb) in ids.iter().enumerate() {
                pos[orb] = idx;
            }
        }
        let labels = ea_labels(cs, kappa);
        let mut external = HashMap::new();
        for &label in &labels {
            if let Channel::PairHole { i, a, b, particle_rank: pair } = label {
                for orbitals in [[a, b, i], [b, a, i]] {
                    let key = (orbitals.map(|p| cs.orbs[p].kappa.unsigned_abs()), pair);
                    external.entry(key).or_insert_with(|| {
                        let [ja, jb, ji] = orbitals.map(|p| cs.orbs[p].j);
                        (0..=cs.k_max)
                            .map(|k| {
                                phase(jb + jv + (pair + k) as f64)
                                    * wigner6j(ja, jb, pair as f64, ji, jv, k as f64)
                            })
                            .collect()
                    });
                }
            }
        }
        let v = Vertices { cs, cc, pos, kappa, external, angular: Recoupling::new(cs) };
        let pair = |z: Channel| match z {
            Channel::PairHole { i, a, b, particle_rank: j } => {
                Pair { i, a, b, j, weight: ea_weight_j(cs, jv, i, a, b, j) }
            }
            _ => unreachable!("expected an EA pair"),
        };
        let matrix =
            Mat::from_fn(labels.len(), labels.len(), |r, c| match (labels[r], labels[c]) {
                (Channel::Attachment { a }, Channel::Attachment { a: b }) => v.f(a, b),
                (Channel::Attachment { a }, y) => v.pair_to_one(a, pair(y)),
                (x, Channel::Attachment { a }) => v.one_to_pair(pair(x), a),
                (x, y) => v.pair_to_pair(pair(x), pair(y)),
            });
        Ok(Self { matrix, labels, kappa, reference_key: cc.hbar.reference_key })
    }

    /// Form the left eigenvector at the supplied CCSD attachment energy. The
    /// extra row of the bordered system fixes normalization against the right
    /// vector, including its unit coefficient on the reference orbital.
    pub fn left(&self, cs: &CoulombSpace, val: &LccsdValence) -> Result<SphericalEaLeft, String> {
        let nv = cs.virt_indices.len();
        let t = &val.s2;
        if cs.reference_key() != self.reference_key
            || cs.virt_indices.get(val.v_pos) != Some(&val.v_idx)
            || cs.orbs[val.v_idx].kappa != self.kappa
            || val.s1.len() != nv
            || (t.k_max, t.n_h1, t.n_h2, t.n_v) != (cs.k_max, 1, cs.core_indices.len(), nv)
            || !val.delta_e_au.is_finite()
        {
            return Err("EA right root does not match this orbital space and symmetry".into());
        }
        let right = ea_from_radial(cs, &self.labels, val.v_idx, 1., &val.s1, t);
        let r = col_from_slice(&right);
        let omega = cs.orbs[val.v_idx].energy_au + val.delta_e_au;
        let right_residual = (matvec(&self.matrix, &r) - Scale(omega) * &r).norm_max();
        let scale = r.norm_max();
        if !right.iter().all(|x| x.is_finite())
            || !right_residual.is_finite()
            || right_residual > 1e-7 * scale
        {
            return Err(format!("EA right eigenvector residual {right_residual:e} Ha"));
        }
        let n = right.len();
        let bordered = Mat::from_fn(n + 1, n + 1, |i, j| match (i == n, j == n) {
            (false, false) => self.matrix[(j, i)] - if i == j { omega } else { 0. },
            (false, true) => right[i] / scale,
            (true, false) => right[j] / scale,
            (true, true) => 0.,
        });
        let rhs = Col::from_fn(n + 1, |i| if i == n { 1. } else { 0. });
        let sol = lu_solve_vec(&bordered, &rhs).ok_or("singular bordered EA left eigenproblem")?;
        let coupled: Vec<_> = col_as_slice(&sol)[..n].iter().map(|x| x / scale).collect();
        let overlap: f64 = coupled.iter().zip(&right).map(|(l, r)| l * r).sum();
        let l = col_from_slice(&coupled);
        let residual = (matvec_tr(&self.matrix, &l) - Scale(omega) * &l).norm_max();
        if !coupled.iter().all(|x| x.is_finite())
            || !residual.is_finite()
            || (overlap - 1.).abs() > 1e-10
            || residual > 1e-7 * l.norm_max()
        {
            return Err(format!(
                "EA left eigenvector residual {residual:e} Ha, overlap {overlap:e}"
            ));
        }
        let radial = ea_to_radial(cs, &self.labels, val.v_idx, &coupled)?;
        Ok(SphericalEaLeft { radial, coupled, residual, right_residual })
    }
}
