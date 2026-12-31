//! Electron attachment in normalized one-particle and two-particle–one-hole
//! coordinates. Particle ladders and particle-hole rings share their radial
//! vertices and matrix products with the neutral Jacobian.

use crate::dcb::all_order::{CcsdCore, CoulombSpace, LccsdValence};
use crate::dcb::bspline::{j_from_kappa, l_from_kappa};
use crate::dcb::cc::{
    hbar::RadialHBar,
    rings::Rings,
    solver,
    tensor::{hat, pair_norm, phase},
};
use crate::linalg::{matmul, matmul_add, matmul_tr_a, matmul_tr_a_add, matmul_tr_b};
use anyhow::{ensure, Result};
use colmat::Mat;
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::sync::Arc;

/// Normalized configuration coupling the canonical particle pair (a,b) of
/// angular momentum jp to the time-reversed hole i.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct EaPair {
    pub i: usize,
    pub a: usize,
    pub b: usize,
    pub jp: usize,
}

impl EaPair {
    /// Conversion from the antisymmetric reduced two-line pair matrix element
    /// to a normalized EA coefficient. The external spinor has angular momentum jv.
    fn pair_factor(self, h: &RadialHBar<'_>, jv: f64) -> f64 {
        let jp = self.jp as f64;
        phase(jp + h.cs.orbs[self.i].j - jv + 1.) * hat(jp) * pair_norm(self.a, self.b) / hat(jv)
    }
}

struct PairPanel {
    channel: usize,
    rows: usize,
    hole_fock: Mat<f64>,
    entries: Vec<(usize, usize, usize)>,
}

impl PairPanel {
    fn plan(h: &RadialHBar<'_>, pairs: &[EaPair]) -> Vec<Self> {
        let mut panels = BTreeMap::<(usize, usize), BTreeMap<usize, Vec<(usize, usize)>>>::new();
        for (idx, p) in pairs.iter().enumerate() {
            let (ch, row, rows) = h.ladders.particle_row(p.jp, p.a, p.b);
            panels.entry((ch, rows)).or_default().entry(p.i).or_default().push((idx, row));
        }
        panels
            .into_iter()
            .map(|((channel, rows), by_hole)| {
                let ids: Vec<_> = by_hole.keys().copied().collect();
                let hole_fock = Mat::from_fn(ids.len(), ids.len(), |i, j| -h.f(ids[i], ids[j]));
                let entries = by_hole
                    .into_values()
                    .enumerate()
                    .flat_map(|(col, rows)| rows.into_iter().map(move |(idx, row)| (idx, row, col)))
                    .collect();
                Self { channel, rows, hole_fock, entries }
            })
            .collect()
    }

    fn action(&self, h: &RadialHBar<'_>, x: &[f64], transpose: bool) -> Mat<f64> {
        let mut panel = Mat::zeros(self.rows, self.hole_fock.nrows());
        for &(idx, row, col) in &self.entries {
            panel[(row, col)] = x[idx];
        }
        let mut y = if transpose {
            matmul_tr_b(&panel, &self.hole_fock)
        } else {
            matmul(&panel, &self.hole_fock)
        };
        h.ladders.particle_action(self.channel, &panel, &mut y, transpose);
        y
    }
}

/// Connected radial EA Hamiltonian for one Dirac symmetry.
pub struct EaHamiltonian<'a> {
    pub(in crate::dcb::cc) hbar: Arc<RadialHBar<'a>>,
    #[doc(hidden)]
    pub kappa: i32,
    pub(crate) singles: Vec<usize>,
    pub(crate) pairs: Vec<EaPair>,
    pub(crate) diagonal: Vec<f64>,
    fvv: Mat<f64>,
    excitation: Mat<f64>,
    deexcitation: Mat<f64>,
    pub(super) hole_t: Mat<f64>,
    hole_g: Mat<f64>,
    panels: Vec<PairPanel>,
    rings: Rings,
}

/// Unit-norm right EA eigenstate produced by multiroot Davidson.
#[derive(Clone, Debug)]
pub struct EaRightRoot {
    pub energy: f64,
    pub right: Vec<f64>,
    pub singles_weight: f64,
    pub right_residual: f64,
    basis_key: u64,
    kappa: i32,
}

/// Biorthogonal EA eigenstate with energies and infinity-norm residuals in Hartree.
#[derive(Clone, Debug)]
pub struct EaRoot {
    pub energy: f64,
    pub right: Vec<f64>,
    pub left: Vec<f64>,
    pub residual: f64,
    pub right_residual: f64,
    basis_key: u64,
    kappa: i32,
}

impl<'a> EaHamiltonian<'a> {
    pub fn new(cs: &'a CoulombSpace, core: &'a CcsdCore, kappa: i32) -> Result<Self> {
        Self::from_hbar(RadialHBar::checked(cs, core)?, kappa)
    }

    /// Build another angular sector on the same similarity-transformed reference.
    pub fn with_symmetry(&self, kappa: i32) -> Result<Self> {
        Self::from_hbar(self.hbar.clone(), kappa)
    }

    /// Precompute the four-virtual ladder matrices on the shared reference for fast repeated
    /// Hamiltonian actions across sectors and response solves.
    pub fn prepare_virtual_matrices(&self) {
        self.hbar.ladders.prepare_virtual_matrices();
    }

    pub(in crate::dcb::cc) fn from_hbar(hbar: Arc<RadialHBar<'a>>, kappa: i32) -> Result<Self> {
        ensure!(kappa != 0 && kappa != i32::MIN, "invalid Dirac symmetry for attachment");
        let cs = hbar.cs;
        let jv = j_from_kappa(kappa);
        let parity = l_from_kappa(kappa) % 2;
        let singles: Vec<_> =
            cs.virt_indices.iter().copied().filter(|&p| cs.orbs[p].kappa == kappa).collect();
        let mut pairs = Vec::new();
        for &i in &cs.core_indices {
            let ji = cs.orbs[i].j;
            for (start, &a) in cs.virt_indices.iter().enumerate() {
                for &b in &cs.virt_indices[start..] {
                    if (cs.orbs[i].l + cs.orbs[a].l + cs.orbs[b].l) % 2 != parity {
                        continue;
                    }
                    let [ja, jb] = [a, b].map(|x| cs.orbs[x].j);
                    let lo = (ja - jb).abs().max((jv - ji).abs()) as usize;
                    let hi = (ja + jb).min(jv + ji) as usize;
                    for jp in (lo..=hi).filter(|k| a != b || k.is_multiple_of(2)) {
                        pairs.push(EaPair { i, a, b, jp });
                    }
                }
            }
        }
        let energy = |p: usize| cs.orbs[p].energy_au;
        let diagonal = singles
            .iter()
            .map(|&p| energy(p))
            .chain(pairs.iter().map(|p| energy(p.a) + energy(p.b) - energy(p.i)))
            .collect();
        let fvv = Mat::from_fn(singles.len(), singles.len(), |i, j| hbar.f(singles[i], singles[j]));
        let mut excitation = Mat::zeros(pairs.len(), singles.len());
        let mut deexcitation = Mat::zeros(pairs.len(), singles.len());
        for (d, p) in pairs.iter().enumerate() {
            // Reordering (xi) into the stored (ix) convention cancels the
            // time-reversed-hole phase, leaving a minus sign for every J.
            let factor = -hat(p.jp as f64) / hat(jv);
            for (s, &x) in singles.iter().enumerate() {
                let (exc, dexc) = hbar.mixed.attachment(p.jp, p.a, p.b, p.i, x);
                excitation[(d, s)] = factor * exc;
                deexcitation[(d, s)] = factor * dexc;
            }
        }
        // The induced three-body term factors through holes of the external
        // symmetry: -T(ab,hi) G(hj,cd). The two arrays have only n_h columns.
        let holes: Vec<_> =
            cs.core_indices.iter().copied().filter(|&i| cs.orbs[i].kappa == kappa).collect();
        let mut hole_t = Mat::zeros(pairs.len(), holes.len());
        let mut hole_g = Mat::zeros(pairs.len(), holes.len());
        for (d, &p) in pairs.iter().enumerate() {
            for (col, &h) in holes.iter().enumerate() {
                let w = p.pair_factor(&hbar, jv) / (pair_norm(p.a, p.b) * pair_norm(h, p.i));
                hole_t[(d, col)] = w * hbar.ladders.t2(p.jp, p.a, p.b, h, p.i);
                hole_g[(d, col)] = w * hbar.ladders.oovv(p.jp, h, p.i, p.a, p.b);
            }
        }
        let panels = PairPanel::plan(&hbar, &pairs);
        let rings = Rings::attachment(&hbar, &pairs, jv);
        Ok(Self {
            hbar,
            kappa,
            singles,
            pairs,
            diagonal,
            fvv,
            excitation,
            deexcitation,
            hole_t,
            hole_g,
            panels,
            rings,
        })
    }

    pub fn dimension(&self) -> usize {
        self.diagonal.len()
    }

    pub fn apply(&self, x: &[f64]) -> Vec<f64> {
        self.action(x, false)
    }

    pub fn apply_transpose(&self, x: &[f64]) -> Vec<f64> {
        self.action(x, true)
    }

    fn action(&self, x: &[f64], transpose: bool) -> Vec<f64> {
        assert_eq!(x.len(), self.dimension());
        let (xs, xd) = x.split_at(self.singles.len());
        let (s, d) =
            (Mat::from_fn(xs.len(), 1, |i, _| xs[i]), Mat::from_fn(xd.len(), 1, |i, _| xd[i]));
        let (exc, dexc, t, g) = if transpose {
            (&self.deexcitation, &self.excitation, &self.hole_g, &self.hole_t)
        } else {
            (&self.excitation, &self.deexcitation, &self.hole_t, &self.hole_g)
        };
        let mut ys = if transpose { matmul_tr_a(&self.fvv, &s) } else { matmul(&self.fvv, &s) };
        matmul_tr_a_add(&mut ys, 1., dexc, &d);
        let mut yd = matmul(exc, &s);
        matmul_add(&mut yd, -1., t, &matmul_tr_a(g, &d));
        let mut y: Vec<_> =
            (0..xs.len()).map(|i| ys[(i, 0)]).chain((0..xd.len()).map(|i| yd[(i, 0)])).collect();
        let yd = &mut y[self.singles.len()..];
        #[cfg(not(target_arch = "wasm32"))]
        let iter = self.panels.par_iter();
        #[cfg(target_arch = "wasm32")]
        let iter = self.panels.iter();
        let parts: Vec<_> = iter.map(|p| p.action(&self.hbar, xd, transpose)).collect();
        for (panel, part) in self.panels.iter().zip(parts) {
            for &(idx, row, col) in &panel.entries {
                yd[idx] += part[(row, col)];
            }
        }
        self.rings.apply(&self.hbar, xd, yd, transpose);
        y
    }

    pub(in crate::dcb::cc) fn apply_1_from_2(&self, d: &[f64]) -> Vec<f64> {
        assert_eq!(d.len(), self.pairs.len());
        let dm = Mat::from_fn(d.len(), 1, |i, _| d[i]);
        let ys = matmul_tr_a(&self.deexcitation, &dm);
        (0..self.singles.len()).map(|i| ys[(i, 0)]).collect()
    }

    pub(in crate::dcb::cc) fn apply_1_from_2_transpose(&self, s: &[f64]) -> Vec<f64> {
        assert_eq!(s.len(), self.singles.len());
        let sm = Mat::from_fn(s.len(), 1, |i, _| s[i]);
        let yd = matmul(&self.deexcitation, &sm);
        (0..self.pairs.len()).map(|i| yd[(i, 0)]).collect()
    }

    pub(in crate::dcb::cc) fn check_root(&self, root: &EaRoot) -> Result<()> {
        ensure!(
            root.basis_key == self.hbar.key
                && root.kappa == self.kappa
                && root.left.len() == self.dimension()
                && root.right.len() == self.dimension(),
            "EA root belongs to another sector or reference"
        );
        Ok(())
    }

    /// Convert the converged valence amplitudes into these coordinates and
    /// solve the biorthogonal bordered left eigenproblem by GMRES.
    pub fn root(&self, val: &LccsdValence) -> Result<EaRoot> {
        let h = &self.hbar;
        let cs = h.cs;
        let nv = cs.virt_indices.len();
        let t = &val.s2;
        ensure!(
            cs.virt_indices.get(val.v_pos) == Some(&val.v_idx)
                && cs.orbs[val.v_idx].kappa == self.kappa
                && val.s1.len() == nv
                && (t.k_max, t.n_h1, t.n_h2, t.n_v) == (cs.k_max, 1, cs.core_indices.len(), nv)
                && val.delta_e_au.is_finite(),
            "EA root does not match the supplied sector"
        );
        let jv = cs.orbs[val.v_idx].j;
        let mut right: Vec<_> = self
            .singles
            .iter()
            .map(|&a| if a == val.v_idx { 1. } else { val.s1[h.pos[a]] })
            .collect();
        for &p in &self.pairs {
            let direct = |a: usize, b: usize| {
                h.ladders
                    .coefficients([a, b, val.v_idx, p.i], p.jp)
                    .iter()
                    .enumerate()
                    .map(|(k, &w)| w * t.get(k, 0, h.pos[p.i], h.pos[a], h.pos[b]))
                    .sum::<f64>()
            };
            let swap = -phase(cs.orbs[p.a].j + cs.orbs[p.b].j - p.jp as f64);
            right.push(p.pair_factor(h, jv) * (direct(p.a, p.b) + swap * direct(p.b, p.a)));
        }
        let energy = cs.orbs[val.v_idx].energy_au + val.delta_e_au;
        self.finish_root(energy, right)
    }

    /// Solve the right and bordered-left EA-EOM-CCSD eigenproblem directly on the precomputed
    /// coupled `1p + 2p1h` sector Hamiltonian for the quasiparticle state attached to `v_idx`.
    ///
    /// Uses intermediate normalization (`right[s_pos] = 1.0`, `E = (H right)[s_pos]`) with Pulay
    /// DIIS driven directly by `self.apply(&right)`, matching [`Self::root`] from
    /// `solve_ccsd_valence` to machine precision without unbatched scalar valence loops.
    pub fn solve_for_orbital(&self, v_idx: usize, tol: f64, max_iters: usize) -> Result<EaRoot> {
        let s_pos = self.singles.iter().position(|&p| p == v_idx).ok_or_else(|| {
            anyhow::anyhow!("EA orbital {v_idx} is absent from sector kappa={}", self.kappa)
        })?;
        let dim = self.dimension();
        let n1 = self.singles.len();
        let mut right = vec![0.0; dim];
        right[s_pos] = 1.0;
        let mut diis = crate::dcb::all_order::DiisMixer::new(8);
        let step_tol = tol.clamp(1e-13, 1e-12);
        let mut energy = self.fvv[(s_pos, s_pos)];
        let mut converged = false;
        let mut x_old = Vec::with_capacity(dim.saturating_sub(1));
        let mut x_new = Vec::with_capacity(dim.saturating_sub(1));
        const GAP_MIN: f64 = 0.05;
        for iter in 0..max_iters {
            let ax = self.apply(&right);
            let e_new = ax[s_pos];
            ensure!(e_new.is_finite(), "nonfinite EA energy at orbital {v_idx}");
            let de = if iter == 0 { f64::INFINITY } else { (e_new - energy).abs() };
            let scale = right.iter().map(|v| v.abs()).fold(1.0, f64::max);
            let mut res_inf = 0.0_f64;
            let mut step_inf = de;
            x_old.clear();
            x_new.clear();
            for i in 0..dim {
                if i == s_pos {
                    continue;
                }
                let r_i = ax[i] - e_new * right[i];
                ensure!(r_i.is_finite(), "nonfinite EA residual at orbital {v_idx}");
                res_inf = res_inf.max(r_i.abs());
                let d_i = if i < n1 { self.fvv[(i, i)] } else { self.diagonal[i] };
                let gap = d_i - e_new;
                let denom = if gap.abs() < GAP_MIN {
                    if gap >= 0.0 {
                        GAP_MIN
                    } else {
                        -GAP_MIN
                    }
                } else {
                    gap
                };
                let delta = -r_i / denom;
                step_inf = step_inf.max(delta.abs());
                x_old.push(right[i]);
                x_new.push(right[i] + delta);
            }
            energy = e_new;
            if dim == 1 || (iter > 0 && step_inf <= step_tol && res_inf <= step_tol * scale) {
                converged = true;
                break;
            }
            let next = diis.extrapolate(&x_old, &x_new, 0.7);
            let mut k = 0;
            for (i, slot) in right.iter_mut().enumerate() {
                if i != s_pos {
                    *slot = next[k];
                    k += 1;
                }
            }
        }
        ensure!(
            converged,
            "EA orbital {v_idx} (kappa={}) DIIS did not converge in {max_iters} iterations",
            self.kappa
        );
        self.finish_root(energy, right)
    }

    fn finish_root(&self, energy: f64, right: Vec<f64>) -> Result<EaRoot> {
        let residual_norm = |ax: &[f64], x: &[f64]| {
            ax.iter()
                .zip(x)
                .map(|(a, v)| {
                    let r = (a - energy * v).abs();
                    if r.is_finite() {
                        r
                    } else {
                        f64::INFINITY
                    }
                })
                .fold(0., f64::max)
        };
        let right_residual = residual_norm(&self.apply(&right), &right);
        let scale = right.iter().map(|x| x.abs()).fold(0., f64::max);
        ensure!(
            right.iter().all(|x| x.is_finite()) && right_residual <= 1e-7 * scale,
            "EA right root residual {right_residual:e} Ha"
        );

        let n = self.dimension();
        let r_norm = solver::norm(&right);
        ensure!(r_norm.is_finite() && r_norm > 0.0, "zero EA right eigenvector");
        let u: Vec<f64> = right.iter().map(|&v| v / r_norm).collect();
        const D_MIN: f64 = 0.25;
        let mut inv_d: Vec<f64> = self
            .diagonal
            .iter()
            .map(|&e| {
                let d = e - energy;
                let reg = if d.abs() < D_MIN {
                    if d >= 0.0 {
                        D_MIN
                    } else {
                        -D_MIN
                    }
                } else {
                    d
                };
                1.0 / reg
            })
            .collect();
        let mut alpha: f64 = u.iter().zip(&inv_d).map(|(&ui, &id)| ui * ui * id).sum();
        if !alpha.is_finite() || alpha.abs() < 0.1 {
            for id in &mut inv_d {
                *id = id.abs();
            }
            alpha = u.iter().zip(&inv_d).map(|(&ui, &id)| ui * ui * id).sum();
        }
        let pre_bordered = |z: &mut [f64]| {
            let (zv, zb) = z.split_at_mut(n);
            let b_val = zb[0];
            let wa: f64 =
                u.iter().zip(&inv_d).zip(zv.iter()).map(|((&ui, &id), &ai)| ui * id * ai).sum();
            let mu = (wa - b_val) / alpha;
            for ((zi, &id), &ui) in zv.iter_mut().zip(&inv_d).zip(&u) {
                *zi = id * (*zi - mu * ui);
            }
            zb[0] = mu;
        };
        let apply_bordered = |y: &[f64]| -> Vec<f64> {
            let (v, border) = y.split_at(n);
            let mut out = self.apply_transpose(v);
            let b0 = border[0];
            for ((oi, &ui), &vi) in out.iter_mut().zip(&u).zip(v) {
                *oi += ui * b0 - energy * vi;
            }
            out.push(solver::dot(&u, v));
            out
        };
        let mut rhs = vec![0.0; n + 1];
        rhs[n] = 1.0;
        let mut x0 = Vec::with_capacity(n + 1);
        x0.extend_from_slice(&u);
        x0.push(0.0);
        let mut left = solver::linear_preconditioned_fast_trial(
            &rhs,
            Some(&x0),
            1e-13,
            1.0 + energy.abs(),
            32,
            pre_bordered,
            apply_bordered,
        )?;
        left.truncate(n);
        let overlap = solver::dot(&left, &right);
        ensure!(overlap.is_finite() && overlap.abs() > 1e-14, "singular EA biorthogonal overlap");
        left.iter_mut().for_each(|x| *x /= overlap);
        let residual = residual_norm(&self.apply_transpose(&left), &left);
        ensure!(
            left.iter().all(|x| x.is_finite())
                && residual <= 1e-7 * left.iter().map(|x| x.abs()).fold(0., f64::max),
            "EA left root residual {residual:e} Ha"
        );
        ensure!(
            (solver::dot(&left, &right) - 1.).abs() < 1e-13,
            "EA left/right normalization failed"
        );
        Ok(EaRoot {
            energy,
            right,
            left,
            residual,
            right_residual,
            basis_key: self.hbar.key,
            kappa: self.kappa,
        })
    }

    /// Fraction of the right eigenvector norm in the one-particle (`1p`) sector.
    pub fn singles_weight(&self, root: &EaRoot) -> f64 {
        let n1 = self.singles.len();
        let s2 = solver::dot(&root.right[..n1], &root.right[..n1]);
        let t2 = solver::dot(&root.right, &root.right);
        if t2 > 0.0 {
            s2 / t2
        } else {
            0.0
        }
    }

    /// Fraction of the right eigenvector norm in the `2p1h` sector.
    pub fn doubles_weight(&self, root: &EaRoot) -> f64 {
        let n1 = self.singles.len();
        let d2 = solver::dot(&root.right[n1..], &root.right[n1..]);
        let t2 = solver::dot(&root.right, &root.right);
        if t2 > 0.0 {
            d2 / t2
        } else {
            0.0
        }
    }

    /// Canonical spectroscopic label for an EA root, handling both `1p`-dominated valence states
    /// (`"6S1/2"`, `"5D5/2"`) and `2p1h`-dominated inner-shell hole states (`"4f13_6s2_2F7/2"`).
    pub fn dominant_label(&self, root: &EaRoot) -> String {
        self.dominant_label_with_weight(self.singles_weight(root), &root.right)
    }

    pub(in crate::dcb::cc) fn dominant_label_with_weight(
        &self,
        singles_weight: f64,
        right: &[f64],
    ) -> String {
        let cs = self.hbar.cs;
        let n1 = self.singles.len();
        let lv = l_from_kappa(self.kappa);
        let two_jv = 2 * self.kappa.abs() - 1;
        if singles_weight >= 0.5 && n1 > 0 {
            let best_s =
                (0..n1).max_by(|&a, &b| right[a].abs().total_cmp(&right[b].abs())).unwrap_or(0);
            let orb = &cs.orbs[self.singles[best_s]];
            return format!(
                "{}{}{}/2",
                orb.n,
                crate::constants::l_letter(orb.l).to_uppercase(),
                (2.0 * orb.j).round() as usize
            );
        }
        let np = self.pairs.len();
        if np == 0 {
            return format!("{}2{}/2", crate::constants::l_letter(lv).to_uppercase(), two_jv);
        }
        let best_p = (0..np)
            .max_by(|&a, &b| right[n1 + a].abs().total_cmp(&right[n1 + b].abs()))
            .unwrap_or(0);
        let p = self.pairs[best_p];
        let oi = &cs.orbs[p.i];
        let oa = &cs.orbs[p.a];
        let ob = &cs.orbs[p.b];
        if p.a == p.b {
            format!(
                "{}{}{}_{}{}2_2{}{}/2",
                oi.n,
                crate::constants::l_letter(oi.l).to_lowercase(),
                4 * oi.l + 1,
                oa.n,
                crate::constants::l_letter(oa.l).to_lowercase(),
                crate::constants::l_letter(lv).to_uppercase(),
                two_jv
            )
        } else {
            let par = if lv % 2 == 1 { "o" } else { "e" };
            format!(
                "{}{}-1_{}{}_{}{}_{}/2{}",
                oi.n,
                crate::constants::l_letter(oi.l).to_lowercase(),
                oa.n,
                crate::constants::l_letter(oa.l).to_lowercase(),
                ob.n,
                crate::constants::l_letter(ob.l).to_lowercase(),
                two_jv,
                par
            )
        }
    }

    /// Compute the lowest `nroots` right EA eigenstates by block Davidson, seeded with both the
    /// lowest `1p` (`fvv`) eigenvectors and lowest-diagonal `2p1h` (`pairs`) configurations so
    /// inner-shell hole states such as `Yb+ 4f13 6s2 2F7/2` are captured immediately.
    pub fn solve_right(&self, nroots: usize, tol: f64) -> Result<Vec<EaRightRoot>> {
        let dim = self.dimension();
        ensure!(nroots > 0 && nroots <= dim, "requested {nroots} EA roots in dimension {dim}");
        let n1 = self.singles.len();
        let mut guesses = Vec::new();
        if n1 > 0 {
            let fvv_sym = Mat::from_fn(n1, n1, |i, j| 0.5 * (self.fvv[(i, j)] + self.fvv[(j, i)]));
            let (_, evecs) = crate::linalg::symmetric_eigen(&fvv_sym);
            for r in 0..nroots.min(n1) {
                let mut v = vec![0.0; dim];
                for i in 0..n1 {
                    v[i] = evecs[(i, r)];
                }
                guesses.push(v);
            }
        }
        if !self.pairs.is_empty() {
            let mut p_order: Vec<usize> = (n1..dim).collect();
            p_order.sort_by(|&a, &b| self.diagonal[a].total_cmp(&self.diagonal[b]));
            for &idx in p_order.iter().take(nroots.max(2)) {
                let mut v = vec![0.0; dim];
                v[idx] = 1.0;
                guesses.push(v);
            }
        }
        let seeds: Vec<&[f64]> = guesses.iter().map(Vec::as_slice).collect();
        let ritz = solver::davidson_bounded(
            &self.diagonal,
            nroots,
            tol,
            48.max(4 * nroots),
            &seeds,
            |x| self.apply(x),
        )?;
        Ok(ritz
            .into_iter()
            .map(|r| {
                let mut right = r.vector;
                let nrm = solver::norm(&right);
                right.iter_mut().for_each(|v| *v /= nrm);
                let mut res = r.image;
                for (rv, &xv) in res.iter_mut().zip(&right) {
                    *rv = *rv / nrm - r.omega * xv;
                }
                let singles_weight = solver::dot(&right[..n1], &right[..n1]);
                EaRightRoot {
                    energy: r.omega,
                    right,
                    singles_weight,
                    right_residual: solver::norm(&res),
                    basis_key: self.hbar.key,
                    kappa: self.kappa,
                }
            })
            .collect())
    }

    /// Compute the lowest `nroots` biorthogonal EA eigenstates (`L_i^T R_j = delta_ij`) using
    /// multiroot right and transpose block Davidson.
    pub fn solve(&self, nroots: usize, tol: f64) -> Result<Vec<EaRoot>> {
        let right = self.solve_right(nroots, tol)?;
        self.solve_left_from_right(right, tol)
    }

    /// Solve the transpose block Davidson left eigenproblem for pre-selected lowest right roots
    /// from this sector and biorthogonalize them (`L_i^T R_j = delta_ij`).
    pub(in crate::dcb::cc) fn solve_left_from_right(
        &self,
        right: Vec<EaRightRoot>,
        tol: f64,
    ) -> Result<Vec<EaRoot>> {
        let nroots = right.len();
        ensure!(nroots > 0, "requested 0 EA roots");
        for r in &right {
            ensure!(
                r.basis_key == self.hbar.key
                    && r.kappa == self.kappa
                    && r.right.len() == self.dimension(),
                "EA right root belongs to another sector or reference"
            );
        }
        let guesses: Vec<&[f64]> = right.iter().map(|r| r.right.as_slice()).collect();
        let left = solver::davidson_bounded(
            &self.diagonal,
            nroots,
            tol,
            48.max(4 * nroots),
            &guesses,
            |x| self.apply_transpose(x),
        )?;
        for (r, l) in right.iter().zip(&left) {
            ensure!(
                (r.energy - l.omega).abs() <= 20.0 * tol.max(1e-14) * (1.0 + r.energy.abs()),
                "unmatched left EA root at {} Ha (left {} Ha)",
                r.energy,
                l.omega
            );
        }
        let overlap = colmat::Mat::from_fn(nroots, nroots, |i, j| {
            solver::dot(&left[i].vector, &right[j].right)
        });
        let inverse = crate::linalg::LuFactor::new(&overlap)
            .try_inverse()
            .ok_or_else(|| anyhow::anyhow!("defective EA eigenspace"))?;
        let dim = self.dimension();
        let mut roots = Vec::with_capacity(nroots);
        for (i, state) in right.into_iter().enumerate() {
            let mut vector = vec![0.0; dim];
            let mut residual_vec = vec![0.0; dim];
            for (j, l) in left.iter().enumerate() {
                let w = inverse[(i, j)];
                for (u, &v) in vector.iter_mut().zip(&l.vector) {
                    *u += w * v;
                }
                for ((u, &av), &v) in residual_vec.iter_mut().zip(&l.image).zip(&l.vector) {
                    *u += w * (av - state.energy * v);
                }
            }
            let nrm = solver::norm(&vector);
            let residual = solver::norm(&residual_vec) / nrm.max(1e-30);
            ensure!(
                residual <= (8.0 * tol).max(1e-10 * (1.0 + state.energy.abs())),
                "biorthogonal EA left residual {residual:e} at {} Ha",
                state.energy
            );
            roots.push(EaRoot {
                energy: state.energy,
                right: state.right,
                left: vector,
                residual,
                right_residual: state.right_residual,
                basis_key: state.basis_key,
                kappa: state.kappa,
            });
        }
        for (i, li) in roots.iter().enumerate() {
            for (j, rj) in roots.iter().enumerate() {
                let want = if i == j { 1.0 } else { 0.0 };
                let got = solver::dot(&li.left, &rj.right);
                ensure!(
                    (got - want).abs() < 1e-11,
                    "EA biorthogonalization failed at ({i},{j}): {got} vs {want}"
                );
            }
        }
        Ok(roots)
    }
}
