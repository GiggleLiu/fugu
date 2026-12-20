//! Finite-field EA quasienergy on determinant CCSD. A Floquet basis with
//! photons -1, 0, +1 contains all paths of second order in a monochromatic
//! field. At zero frequency the problem uses one static photon sector.
#[path = "field/vertices.rs"]
mod vertices;

use super::*;
use crate::linalg::LuFactor;

type Link = (usize, usize, f64);

/// Similarity transforms act on the full N- or N+1-electron determinant space;
/// the 1p+2p1h and core SD projections are imposed only in the root equations.
struct FockSector {
    dets: Vec<u32>,
    h: Mat<f64>,
    d: Mat<f64>,
    links: Vec<Vec<Link>>,
    electrons: usize,
}

impl FockSector {
    fn new(
        cs: &CoulombSpace,
        o: &Oracle,
        dets: Vec<u32>,
        op: &[(Term, f64)],
        cluster: &[(Term, f64)],
    ) -> Self {
        let links: Vec<_> = cluster
            .iter()
            .map(|&(op, _)| {
                let (_, phase) = op.apply(o.reference).unwrap();
                dets.iter()
                    .enumerate()
                    .filter_map(|(src, &det)| {
                        let (out, sign) = op.apply(det)?;
                        Some((dets.binary_search(&out).unwrap(), src, sign * phase))
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        // These core excitation operators commute and square to zero. The product
        // of their finite exponentials gives the full zero-field similarity.
        let exponential = |sign: f64| {
            let mut e = Mat::<f64>::identity(dets.len(), dets.len());
            for (map, &(op, t)) in links.iter().zip(cluster) {
                let (_, phase) = op.apply(o.reference).unwrap();
                for &(dst, src, s) in map {
                    for col in 0..dets.len() {
                        let v = sign * phase * t * s * e[(src, col)];
                        e[(dst, col)] += v;
                    }
                }
            }
            e
        };
        let plus = exponential(1.);
        let minus = exponential(-1.);
        let dressed = |terms: &[(Term, f64)], constant: f64| {
            matmul(&minus, &matmul(&bare_matrix(&dets, &dets, terms, constant), &plus))
        };
        let h = matmul(&minus, &matmul(&normal_hamiltonian(cs, o, &dets), &plus));
        let d = dressed(op, 0.);
        Self { electrons: o.core.len(), dets, h, d, links }
    }

    // Return (exp(S)-I) ket without subtracting two order-one vectors.
    fn exp_minus_identity(&self, t: &[f64], sign: f64, ket: &[f64], ph: usize) -> Vec<f64> {
        let n = self.dets.len();
        let nx = self.links.len();
        let mut term = ket.to_vec();
        let mut total = vec![0.; ket.len()];
        for rank in 1..=self.electrons {
            let mut next = vec![0.; ket.len()];
            for a in 0..ph {
                for b in 0..ph {
                    let harm = a as isize - b as isize + (ph / 2) as isize;
                    if !(0..ph as isize).contains(&harm) {
                        continue;
                    }
                    let coeff = &t[(harm as usize * nx)..][..nx];
                    for (map, &x) in self.links.iter().zip(coeff) {
                        if x == 0. {
                            continue;
                        }
                        let w = x * sign / rank as f64;
                        for &(i, j, s) in map {
                            next[a * n + i] += w * s * term[b * n + j];
                        }
                    }
                }
            }
            for (v, &c) in total.iter_mut().zip(&next) {
                *v += c;
            }
            term = next;
        }
        total
    }

    fn free_action(&self, ket: &[f64], ph: usize, omega: f64) -> Vec<f64> {
        let n = self.dets.len();
        ket.chunks_exact(n)
            .enumerate()
            .flat_map(|(a, part)| {
                let mut h = mul_vec(&self.h, part);
                let freq = (a as f64 - (ph / 2) as f64) * omega;
                for (v, &x) in h.iter_mut().zip(part) {
                    *v += freq * x;
                }
                h
            })
            .collect()
    }

    /// Evaluate (e^-S (H_F+fD) e^S - H_F) ket directly. Removing the
    /// unperturbed contribution before summation preserves small quadratic shifts.
    fn change(&self, t: &[f64], f: f64, omega: f64, ph: usize, ket: &[f64]) -> Vec<f64> {
        let n = self.dets.len();
        let sigma = self.exp_minus_identity(t, 1., ket, ph);
        let dressed: Vec<_> = ket.iter().zip(&sigma).map(|(a, b)| a + b).collect();
        let mut delta = self.free_action(&sigma, ph, omega);
        for (a, mu) in dressed.chunks_exact(n).map(|p| mul_vec(&self.d, p)).enumerate() {
            for b in 0..ph {
                if ph == 1 || a.abs_diff(b) == 1 {
                    for (out, &x) in delta[b * n..][..n].iter_mut().zip(&mu) {
                        *out += f * x;
                    }
                }
            }
        }
        let mut h = self.free_action(ket, ph, omega);
        for (v, &x) in h.iter_mut().zip(&delta) {
            *v += x;
        }
        let minus = self.exp_minus_identity(t, -1., &h, ph);
        for (v, z) in delta.iter_mut().zip(minus) {
            *v += z;
        }
        delta
    }
}

pub(super) struct FiniteField {
    core: FockSector,
    ea: FockSector,
    reference: usize,
    exc: Vec<usize>,
    keep: Vec<usize>,
    jac: Mat<f64>,
}

impl FiniteField {
    pub(super) fn new(
        cs: &CoulombSpace,
        o: &Oracle,
        terms: &[(Term, f64)],
        cluster: &[(Term, f64)],
    ) -> Self {
        Self::with_projection(cs, o, terms, cluster, 1)
    }

    pub(super) fn with_projection(
        cs: &CoulombSpace,
        o: &Oracle,
        terms: &[(Term, f64)],
        cluster: &[(Term, f64)],
        m2: i32,
    ) -> Self {
        let make = |n, m| {
            FockSector::new(
                cs,
                o,
                electron_determinants(cs, o, n, m, None, u32::MAX),
                terms,
                cluster,
            )
        };
        let ne = o.reference.count_ones();
        let core = make(ne, 0);
        let ea = make(ne + 1, m2);
        let reference = core.dets.binary_search(&o.reference).unwrap();
        let exc: Vec<_> = cluster
            .iter()
            .map(|&(op, _)| core.dets.binary_search(&op.apply(o.reference).unwrap().0).unwrap())
            .collect();
        let keep = ea
            .dets
            .iter()
            .enumerate()
            .filter_map(|(i, &d)| ((o.reference & !d).count_ones() <= 1).then_some(i))
            .collect();
        let jac = Mat::from_fn(exc.len(), exc.len(), |i, j| {
            core.h[(exc[i], exc[j])]
                - core.links[j]
                    .iter()
                    .filter(|&&(a, _, _)| a == exc[i])
                    .map(|&(_, b, s)| s * core.h[(b, reference)])
                    .sum::<f64>()
        });
        assert!(exc.iter().all(|&k| core.h[(k, reference)].abs() < 2e-15));
        Self { core, ea, reference, exc, keep, jac }
    }

    /// Differentiate the determinant CC and EA equations twice at zero
    /// field. The first derivative of a parity eigenstate only requires the
    /// opposite-parity resolvent, even within a narrow fine-structure doublet.
    pub(super) fn static_alpha(
        &self,
        cs: &CoulombSpace,
        o: &Oracle,
        energy: f64,
        parity: usize,
        l: &[f64],
        r: &[f64],
    ) -> f64 {
        let core = &self.core;
        let ea = &self.ea;
        let solve = |a: &Mat<f64>, b: &[f64]| {
            lu_solve_vec(a, &Col::from_fn(b.len(), |i| b[i]))
                .unwrap()
                .iter()
                .copied()
                .collect::<Vec<_>>()
        };
        let rhs: Vec<_> = self.exc.iter().map(|&i| -core.d[(i, self.reference)]).collect();
        let x = solve(&self.jac, &rhs);
        let commutator = |s: &FockSector, h: &Mat<f64>, t: &[f64], v: &[f64]| {
            let hx = mul_vec(h, &s.direction_action(t, v));
            let xh = s.direction_action(t, &mul_vec(h, v));
            hx.iter().zip(xh).map(|(a, b)| a - b).collect::<Vec<_>>()
        };
        let w = |s: &FockSector, v: &[f64]| {
            let delta = commutator(s, &s.h, &x, v);
            mul_vec(&s.d, v).iter().zip(delta).map(|(a, b)| a + b).collect::<Vec<_>>()
        };
        let k = |s: &FockSector, v: &[f64]| {
            let xv = s.direction_action(&x, v);
            let wx = w(s, &xv);
            let xw = s.direction_action(&x, &w(s, v));
            let dx = commutator(s, &s.d, &x, v);
            wx.iter().zip(xw).zip(dx).map(|((a, b), c)| a - b + c).collect::<Vec<_>>()
        };
        let mut reference = vec![0.; core.dets.len()];
        reference[self.reference] = 1.;
        let kv = k(core, &reference);
        let y = solve(&self.jac, &self.exc.iter().map(|&i| -kv[i]).collect::<Vec<_>>());
        let embed = |v: &[f64]| {
            let mut all = vec![0.; ea.dets.len()];
            for (&row, &val) in self.keep.iter().zip(v) {
                all[row] = val;
            }
            all
        };
        let (l, r) = (embed(l), embed(r));
        let other: Vec<_> = self
            .keep
            .iter()
            .copied()
            .filter(|&i| {
                let mask = ea.dets[i];
                let ell: usize = o
                    .orbitals
                    .iter()
                    .enumerate()
                    .filter(|(q, _)| mask & (1 << q) != 0)
                    .map(|(_, so)| cs.orbs[so.radial].l)
                    .sum();
                ell % 2 != parity
            })
            .collect();
        let a = Mat::from_fn(other.len(), other.len(), |i, j| {
            ea.h[(other[i], other[j])] - if i == j { energy } else { 0. }
        });
        let wr = w(ea, &r);
        let driven = solve(&a, &other.iter().map(|&i| -wr[i]).collect::<Vec<_>>());
        let mut u = vec![0.; ea.dets.len()];
        for (&i, v) in other.iter().zip(driven) {
            u[i] = v;
        }
        -inner(&l, &k(ea, &r))
            - inner(&l, &commutator(ea, &ea.h, &y, &r))
            - 2. * inner(&l, &w(ea, &u))
    }

    pub(super) fn root_in_sector(&self, u: &Mat<f64>, target: usize) -> (f64, Vec<f64>, Vec<f64>) {
        let p = Mat::from_fn(self.keep.len(), self.keep.len(), |i, j| {
            self.ea.h[(self.keep[i], self.keep[j])]
        });
        let h = projected(u, &p, u);
        let (energy, l, r) = independent_root(&h, target);
        (energy, mul_vec(u, &l), mul_vec(u, &r))
    }

    /// Project L[Hbar,tau]R into the supplied orthonormal core sector. The
    /// derivative uses the full N+1 determinant complement on both sides.
    pub(super) fn gradient(
        &self,
        core_dets: &[u32],
        u: &Mat<f64>,
        left: &[f64],
        right: &[f64],
    ) -> (Vec<f64>, Vec<f64>) {
        let mut l = vec![0.; self.ea.dets.len()];
        let mut r = l.clone();
        for (i, &row) in self.keep.iter().enumerate() {
            l[row] = left[i];
            r[row] = right[i];
        }
        let hl = mul_vec(&self.ea.h.transpose().to_owned(), &l);
        let hr = mul_vec(&self.ea.h, &r);
        let g: Vec<_> = self
            .ea
            .links
            .iter()
            .map(|map| map.iter().map(|&(a, b, s)| s * (hl[a] * r[b] - l[a] * hr[b])).sum::<f64>())
            .collect();
        // The full determinant Jacobian contains all ranks allowed at M=0.
        let z = lu_solve_vec(&self.jac.transpose().to_owned(), &Col::from_fn(g.len(), |i| -g[i]))
            .unwrap();
        let project = |x: &[f64]| {
            let mut det = vec![0.; core_dets.len()];
            for (&row, &v) in self.exc.iter().zip(x) {
                if let Ok(i) = core_dets.binary_search(&self.core.dets[row]) {
                    det[i] = v;
                }
            }
            mul_vec(&u.transpose().to_owned(), &det)
        };
        (project(&g), project(crate::linalg::col_as_slice(&z)))
    }

    fn solve_core(&self, f: f64, omega: f64, ph: usize, jac: &[LuFactor]) -> (Vec<f64>, f64) {
        let n = self.core.dets.len();
        let nx = self.exc.len();
        let mut t = vec![0.; ph * nx];
        let mut ket = vec![0.; ph * n];
        ket[ph / 2 * n + self.reference] = 1.;
        for _ in 0..35 {
            let action = self.core.change(&t, f, omega, ph, &ket);
            let mut error = 0_f64;
            for (a, lu) in jac.iter().enumerate() {
                let residual = Col::from_fn(nx, |i| action[a * n + self.exc[i]]);
                error = error.max(residual.iter().map(|r| r.abs()).fold(0., f64::max));
                let step = lu.solve_vec(&residual).unwrap();
                for i in 0..nx {
                    t[a * nx + i] -= step[i];
                }
            }
            // Residual tolerance scales with f. At f=0 the change vanishes exactly.
            if error < 5e-15 * f.abs().max(1e-10) {
                return (t, action[ph / 2 * n + self.reference]);
            }
        }
        panic!("Finite-field core residual did not converge at f={f:e}, omega={omega:e}");
    }

    fn ea_shift(&self, t: &[f64], f: f64, omega: f64, ph: usize, state: &FieldRoot) -> f64 {
        let n = self.ea.dets.len();
        let p = self.keep.len();
        let centre = ph / 2;
        let mut r = vec![0.; ph * p];
        r[centre * p..][..p].copy_from_slice(&state.right);
        // Project the inhomogeneous response orthogonally to the left root.
        // The rank-one update lifts the reference pole in the central block.
        let mut last = 0.;
        for _ in 0..60 {
            let mut ket = vec![0.; ph * n];
            for a in 0..ph {
                for (i, &j) in self.keep.iter().enumerate() {
                    ket[a * n + j] = r[a * p + i];
                }
            }
            let delta = self.ea.change(t, f, omega, ph, &ket);
            let delta: Vec<_> = (0..ph)
                .flat_map(|a| self.keep.iter().map(|&j| delta[a * n + j]).collect::<Vec<_>>())
                .collect();
            let energy = inner(&state.left, &delta[centre * p..][..p]);
            let mut change = 0_f64;
            for a in 0..ph {
                let rhs = Col::from_fn(p, |i| energy * r[a * p + i] - delta[a * p + i]);
                let sol = state.preconditioner[a].solve_vec(&rhs).unwrap();
                for i in 0..p {
                    let new = sol[i] + if a == centre { state.right[i] } else { 0. };
                    change = change.max((r[a * p + i] - new).abs());
                    r[a * p + i] = new;
                }
            }
            // Within a nearly degenerate fine-structure pair a tiny rotation can
            // be less precise than the associated energy; both must settle.
            if change < 5e-14 && ((energy - last).abs() <= 1e-15 * energy.abs()) {
                return energy;
            }
            last = energy;
        }
        panic!("Finite-field EA root did not converge at f={f:e}, omega={omega:e}");
    }

    fn core_preconditioners(&self, omega: f64, ph: usize) -> Vec<LuFactor> {
        (0..ph)
            .map(|a| {
                let mut h = self.jac.clone();
                for i in 0..h.nrows() {
                    h[(i, i)] += (a as f64 - (ph / 2) as f64) * omega;
                }
                LuFactor::new(&h)
            })
            .collect()
    }

    fn root(&self, omega: f64, ph: usize, energy: f64, left: &[f64], right: &[f64]) -> FieldRoot {
        let p = self.keep.len();
        assert_eq!(left.len(), p);
        let prec = (0..ph)
            .map(|a| {
                let shift = (a as f64 - (ph / 2) as f64) * omega - energy;
                let h = Mat::from_fn(p, p, |i, j| {
                    self.ea.h[(self.keep[i], self.keep[j])]
                        + if i == j { shift } else { 0. }
                        + if a == ph / 2 { right[i] * left[j] } else { 0. }
                });
                LuFactor::new(&h)
            })
            .collect();
        FieldRoot { preconditioner: prec, right: right.to_vec(), left: left.to_vec() }
    }

    pub(super) fn derivative(
        &self,
        order: usize,
        omega: f64,
        step: f64,
        energy: f64,
        left: &[f64],
        right: &[f64],
    ) -> [f64; 2] {
        let ph = if omega == 0. { 1 } else { 3 };
        let core_lu = self.core_preconditioners(omega, ph);
        let state = self.root(omega, ph, energy, left, right);
        let shift = |f: f64| {
            let (t, core) = self.solve_core(f, omega, ph, &core_lu);
            [core, self.ea_shift(&t, f, omega, ph, &state)]
        };
        let weights = if order == 1 {
            [4. / 5., -1. / 5., 4. / 105., -1. / 280.]
        } else {
            [8. / 5., -1. / 5., 8. / 315., -1. / 560.]
        };
        let scale = if order == 1 {
            1. / step
        } else if ph == 1 {
            -1. / step.powi(2)
        } else {
            -0.5 / step.powi(2)
        };
        let mut answer = [0.; 2];
        for (i, w) in weights.into_iter().enumerate() {
            let f = (i + 1) as f64 * step;
            let plus = shift(f);
            let minus = shift(-f);
            for k in 0..2 {
                answer[k] += w * scale * (plus[k] + if order == 1 { -minus[k] } else { minus[k] });
            }
        }
        answer
    }
}

struct FieldRoot {
    preconditioner: Vec<LuFactor>,
    right: Vec<f64>,
    left: Vec<f64>,
}

#[test]
fn test_relaxed_e2_agrees_with_determinant_finite_field() {
    use crate::dcb::hyperfine::{reduced_e2_hfs_matrix, NuclearQuadrupoleModel};

    for (z, mass, l_max) in [(3, 7, 2), (11, 23, 1)] {
        let (df, cs, cc, cfg) = fixture_with_l(z, mass, l_max);
        let o = Oracle::new(&cs, &cc);
        let cluster = finite_field::zero_field_cluster(&cs, &o);
        let reduced = reduced_e2_hfs_matrix(&df, &cs, NuclearQuadrupoleModel::Point);
        // A stretched P3/2 state excludes the nearby P1/2 root.
        let projection = 3;
        let field = FiniteField::with_projection(
            &cs,
            &o,
            &rank_tensor(&cs, &o, 2, &reduced),
            &cluster,
            projection,
        );
        let dets =
            electron_determinants(&cs, &o, o.reference.count_ones() + 1, projection, None, 1);
        let sector = EaHamiltonian::new(&cs, &cc, -2).unwrap();
        let columns = coupled_columns_at(&o, &dets, &sector, projection);
        let valence = solve_ccsd_valence(&cs, &cc, cs.lowest_valence_idx(-2).unwrap(), &cfg);
        let root = sector.root(&valence).unwrap();
        let index = sector.singles.iter().position(|&i| i == valence.v_idx).unwrap();
        let (energy, left, right) = field.root_in_sector(&columns, index);
        let state = field.root(0., 1, energy, &left, &right);
        let lu = field.core_preconditioners(0., 1);
        let shift = |f| {
            let (t, _) = field.solve_core(f, 0., 1, &lu);
            field.ea_shift(&t, f, 0., 1, &state)
        };
        let derivative = |step| {
            (shift(step) - shift(-step)) / (2. * step) / wigner3j(1.5, 2., 1.5, -1.5, 0., 1.5)
        };
        let step = 2e-7;
        let want = derivative(step);
        let step_error = (want - derivative(step / 2.)).abs();
        assert!(step_error < 1e-11, "Z={z} central difference step error={step_error:e}");
        let got = sector.relaxed_e2(&root, &reduced).unwrap();
        let error = (got.relaxed - want).abs();
        eprintln!(
            "EA relaxed E2 Z={z} fixed={:.12e} relaxed={:.12e} finite-field error={error:.3e}",
            got.fixed, got.relaxed
        );
        assert!(error < 1e-11);
        if z == 3 {
            // Symmetry-forbidden J = 1/2 quadrupole moment returns exact zeros.
            let s_sector = EaHamiltonian::new(&cs, &cc, -1).unwrap();
            let s_val = solve_ccsd_valence(&cs, &cc, cs.lowest_valence_idx(-1).unwrap(), &cfg);
            let s_root = s_sector.root(&s_val).unwrap();
            let zero = s_sector.relaxed_e2(&s_root, &reduced).unwrap();
            assert_eq!(zero.fixed, 0.);
            assert_eq!(zero.relaxed, 0.);
            assert!(!zero.gradient.is_empty());
            assert!(zero.gradient.iter().all(|&v| v == 0.));
            assert!(zero.z.iter().all(|&v| v == 0.));
        }
    }
}

impl FiniteField {
    /// On-shell Floquet matrix element on the full determinant space.
    /// Keep both commutator terms and the time derivative explicitly.
    pub(super) fn transition_vertex(&self, left: &[f64], right: &[f64], omega: f64) -> f64 {
        let mut a = self.jac.clone();
        for i in 0..a.nrows() {
            a[(i, i)] -= omega;
        }
        let b = Col::from_fn(self.exc.len(), |i| -self.core.d[(self.exc[i], self.reference)]);
        let x = lu_solve_vec(&a, &b).unwrap();
        let ea = &self.ea;
        let mut r = vec![0.; ea.dets.len()];
        for (&i, &v) in self.keep.iter().zip(right) {
            r[i] = v;
        }
        let apply_x = |v: &[f64]| ea.direction_action(crate::linalg::col_as_slice(&x), v);
        let xr = apply_x(&r);
        let hxr = mul_vec(&ea.h, &xr);
        let xhr = apply_x(&mul_vec(&ea.h, &r));
        let dr = mul_vec(&ea.d, &r);
        self.keep
            .iter()
            .zip(left)
            .map(|(&i, &l)| l * (dr[i] + hxr[i] - xhr[i] - omega * xr[i]))
            .sum()
    }
}
