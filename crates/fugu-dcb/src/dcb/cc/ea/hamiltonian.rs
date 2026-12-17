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
        let mut diag: Vec<_> = self.diagonal.iter().map(|&e| e - energy).collect();
        diag.push(1.);
        let mut rhs = vec![0.; n + 1];
        rhs[n] = 1.;
        let mut left = solver::linear(&diag, &rhs, 2e-15, |y| {
            let (v, border) = y.split_at(n);
            let mut out = self.apply_transpose(v);
            for i in 0..n {
                out[i] += right[i] * border[0] / scale - energy * v[i];
            }
            out.push(solver::dot(&right, v) / scale);
            out
        })?;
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
            basis_key: h.key,
            kappa: self.kappa,
        })
    }
}
