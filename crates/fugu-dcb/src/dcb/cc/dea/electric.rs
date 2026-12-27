//! Linear-response dynamic scalar (`alpha_0`) and tensor (`alpha_2`) electric dipole
//! polarizabilities and magic wavelengths for `DEA-EOM-CCSD` (`2p + 3p1h`, with optional folded
//! `4p2h` IP hole self-energy) eigenstates.
//!
//! No closed-shell `EeResponse` polarizability is added on top: applying `DressedDeaOperator`
//! across the `2p + 3p1h` basis already excites core `1p1h` pairs into `3p1h` and accounts for
//! core, valence, and core-valence Pauli-blocking response consistently without double counting.

use super::hamiltonian::{DeaHamiltonian, DeaRoot};
use super::operator::DressedDeaOperator;
use crate::angular::wigner6j;
use crate::constants::omega_au_to_wavelength_nm;
use crate::dcb::cc::solver;
use anyhow::{bail, ensure, Result};

/// Dynamic scalar and tensor electric dipole polarizabilities in atomic units (`e^2 a_0^2 / E_h`).
#[derive(Clone, Copy, Debug)]
pub struct DeaStatePolarizability {
    /// Rotation-invariant scalar polarizability `alpha_0(omega)`.
    pub alpha0: f64,
    /// Tensor polarizability `alpha_2(omega)` (`0.0` for `J < 1`).
    pub alpha2: f64,
}

/// Magic wavelength where `alpha_0(upper, omega) == alpha_0(lower, omega)` inside a pole-free
/// frequency window.
#[derive(Clone, Copy, Debug)]
pub struct DeaMagicWavelength {
    pub omega_au: f64,
    pub wavelength_nm: f64,
    pub alpha0_au: f64,
    pub residual_au: f64,
    pub evaluations: usize,
}

/// Linear-response electric dipole polarizability evaluator for a single bound `DEA-EOM-CCSD`
/// eigenstate.
pub struct DeaElectric<'r, 'a> {
    e_state: f64,
    hole_omega: Option<f64>,
    norm_sq: f64,
    j_state: usize,
    left: Vec<f64>,
    right: Vec<f64>,
    /// Intermediate E1-allowed sectors `(J_int, sector)` with parity `pi_state ^ 1`.
    intermediates: Vec<(usize, DeaHamiltonian<'a>)>,
    /// Precomputed `2p`-block eigendecompositions for shifted GMRES preconditioning.
    int_pair_eigs: Vec<(Vec<f64>, colmat::Mat<f64>)>,
    /// Last converged GMRES solutions per `(int_idx, sign_slot)` for warm-starting scans.
    warm_x: Vec<[Option<Vec<f64>>; 2]>,
    /// Precomputed `omega`-independent `rhs` and `lhs` when `hole_context` is inactive.
    static_drives: Option<Vec<(Vec<f64>, Vec<f64>)>>,
    /// Dressed E1 operator (`rank = 1, parity = 1`) for `hole_context`-active evaluations.
    dipole_op: &'r DressedDeaOperator,
    /// Immutable precomputed folded bra cache reused across all `omega_int` evaluations.
    bra_cache: Option<super::operator::BraFoldedCache>,
    #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
    timing: Option<DeaElectricTiming>,
}

#[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
#[derive(Default)]
struct DeaElectricTiming {
    j_state: usize,
    n_calls: usize,
    t_hole_s: f64,
    t_apply_s: f64,
    t_apply_t_s: f64,
    t_gmres_s: f64,
    total_matvecs: usize,
}

#[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
impl Drop for DeaElectric<'_, '_> {
    fn drop(&mut self) {
        if let Some(tm) = &self.timing {
            if tm.n_calls > 0 {
                eprintln!(
                    "[DEA_TIMING] DeaElectric(J={}): calls={} matvecs={} hole={:.3}s apply={:.3}s apply_t={:.3}s gmres={:.3}s",
                    tm.j_state,
                    tm.n_calls,
                    tm.total_matvecs,
                    tm.t_hole_s,
                    tm.t_apply_s,
                    tm.t_apply_t_s,
                    tm.t_gmres_s
                );
            }
        }
    }
}

impl<'r, 'a> DeaElectric<'r, 'a> {
    /// Build an electric-response evaluator for `root` on `state_sector`.
    ///
    /// When `state_sector` carries a folded `4p2h` hole context, `dipole_op` must be constructed
    /// with `DressedDeaOperator::for_sector_with_hole_response`.
    pub fn new(
        state_sector: &DeaHamiltonian<'a>,
        root: &DeaRoot,
        dipole_op: &'r DressedDeaOperator,
    ) -> Result<Self> {
        ensure!(
            root.sector == (state_sector.j_tot, state_sector.parity),
            "DEA root sector mismatch"
        );
        ensure!(root.basis_key == state_sector.hbar.key, "DEA root reference mismatch");
        let bra_cache = super::operator::BraFoldedCache::build_for_root(state_sector, root)?;
        let norm_sq = state_sector.folded_norm_sq_with_bra_cache(root, bra_cache.as_ref())?;
        ensure!(norm_sq.is_finite() && norm_sq > 0.0, "invalid DEA folded norm squared {norm_sq}");
        let j_state = state_sector.j_tot;
        let pi_int = state_sector.parity ^ 1;
        let j_lo = j_state.saturating_sub(1);
        let j_hi = j_state + 1;
        let mut intermediates = Vec::new();
        for j_int in j_lo..=j_hi {
            if j_state == 0 && j_int == 0 {
                continue;
            }
            let mut int_sec = state_sector.with_symmetry(j_int, pi_int)?;
            if let Some(ctx) = state_sector.hole_context_arc() {
                int_sec.set_hole_context(ctx, root.hole_omega.unwrap_or(root.energy))?;
            }
            if int_sec.dimension() == 0 {
                continue;
            }
            intermediates.push((j_int, int_sec));
        }

        let static_drives = if state_sector.hole_context().is_none() {
            let mut drives = Vec::with_capacity(intermediates.len());
            for (_, int_sec) in &intermediates {
                let rhs = dipole_op.apply(int_sec, state_sector, None, None, &root.right)?;
                let lhs =
                    dipole_op.apply_transpose(state_sector, int_sec, None, None, &root.left)?;
                drives.push((rhs, lhs));
            }
            Some(drives)
        } else {
            None
        };

        let int_pair_eigs: Vec<_> = intermediates.iter().map(|(_, sec)| sec.pair_eigen()).collect();
        let warm_x: Vec<[Option<Vec<f64>>; 2]> =
            (0..intermediates.len()).map(|_| [None, None]).collect();

        Ok(Self {
            e_state: root.energy,
            hole_omega: root.hole_omega,
            norm_sq,
            j_state,
            left: root.left.clone(),
            right: root.right.clone(),
            intermediates,
            int_pair_eigs,
            warm_x,
            static_drives,
            dipole_op,
            bra_cache,
            #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
            timing: std::env::var_os("FUGU_DEA_TIMING")
                .is_some()
                .then_some(DeaElectricTiming { j_state, ..Default::default() }),
        })
    }

    /// Build using an existing list of `DeaHamiltonian` intermediate sectors (useful when
    /// `state_sector` is shared with `DeaHoleContext` via `Arc` without cloning).
    pub fn with_hole_context(
        state_sector: &DeaHamiltonian<'a>,
        root: &DeaRoot,
        dipole_op: &'r DressedDeaOperator,
        intermediates: Vec<(usize, DeaHamiltonian<'a>)>,
    ) -> Result<Self> {
        ensure!(
            root.sector == (state_sector.j_tot, state_sector.parity),
            "DEA root sector mismatch"
        );
        ensure!(root.basis_key == state_sector.hbar.key, "DEA root reference mismatch");
        let bra_cache = super::operator::BraFoldedCache::build_for_root(state_sector, root)?;
        let norm_sq = state_sector.folded_norm_sq_with_bra_cache(root, bra_cache.as_ref())?;
        ensure!(norm_sq.is_finite() && norm_sq > 0.0, "invalid DEA folded norm squared {norm_sq}");
        let static_drives = if state_sector.hole_context().is_none() {
            let mut drives = Vec::with_capacity(intermediates.len());
            for (_, int_sec) in &intermediates {
                let rhs = dipole_op.apply(int_sec, state_sector, None, None, &root.right)?;
                let lhs =
                    dipole_op.apply_transpose(state_sector, int_sec, None, None, &root.left)?;
                drives.push((rhs, lhs));
            }
            Some(drives)
        } else {
            None
        };
        let int_pair_eigs: Vec<_> = intermediates.iter().map(|(_, sec)| sec.pair_eigen()).collect();
        let warm_x: Vec<[Option<Vec<f64>>; 2]> =
            (0..intermediates.len()).map(|_| [None, None]).collect();
        let j_state = state_sector.j_tot;
        Ok(Self {
            e_state: root.energy,
            hole_omega: root.hole_omega,
            norm_sq,
            j_state,
            left: root.left.clone(),
            right: root.right.clone(),
            intermediates,
            int_pair_eigs,
            warm_x,
            static_drives,
            dipole_op,
            bra_cache,
            #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
            timing: std::env::var_os("FUGU_DEA_TIMING")
                .is_some()
                .then_some(DeaElectricTiming { j_state, ..Default::default() }),
        })
    }

    /// Extract an intermediate sector Hamiltonian by total angular momentum `j_int` so a
    /// subsequent `DeaElectric` sharing the same `(j_int, parity)` intermediate can reuse it
    /// without rebuilding action plans.
    pub(in crate::dcb::cc) fn take_intermediate(
        &mut self,
        j_int: usize,
    ) -> Option<DeaHamiltonian<'a>> {
        let pos = self.intermediates.iter().position(|&(j, _)| j == j_int)?;
        self.int_pair_eigs.remove(pos);
        self.warm_x.remove(pos);
        if let Some(drives) = self.static_drives.as_mut() {
            drives.remove(pos);
        }
        Some(self.intermediates.remove(pos).1)
    }

    /// Evaluate a single signed resolvent term
    /// `T(J_int, s) = <L_a || Obar(E_a, omega_int) (H_int(omega_int) - omega_int)^{-1} Obar(omega_int, E_a) || R_a> / norm_sq`
    /// where `omega_int = E_a + s * omega`.
    pub fn resolvent_term(
        &mut self,
        state_sector: &DeaHamiltonian<'a>,
        int_idx: usize,
        omega: f64,
        sign: f64,
        tol: f64,
    ) -> Result<f64> {
        ensure!(omega.is_finite(), "non-finite frequency {omega}");
        let omega_int = self.e_state + sign * omega;
        let has_hole = self.hole_omega.is_some();
        #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
        let mut t_hole = 0.0_f64;
        #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
        let mut t_apply = 0.0_f64;
        #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
        let mut t_apply_t = 0.0_f64;
        let (rhs, lhs) = if let Some(drives) = &self.static_drives {
            (drives[int_idx].0.clone(), drives[int_idx].1.clone())
        } else {
            if has_hole {
                #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
                let t0 = self.timing.is_some().then(std::time::Instant::now);
                if self.intermediates[int_idx].1.hole_omega() != Some(omega_int) {
                    self.intermediates[int_idx].1.set_hole_energy(omega_int)?;
                }
                #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
                if let Some(t0) = t0 {
                    t_hole = t0.elapsed().as_secs_f64();
                }
            }
            let (_, int_sec) = &self.intermediates[int_idx];
            #[cfg(not(target_arch = "wasm32"))]
            let (rhs, lhs) = {
                let (r_res, l_res) = rayon::join(
                    || {
                        #[cfg(any(test, feature = "benchmark-timing"))]
                        let t0 = self.timing.is_some().then(std::time::Instant::now);
                        let res = self.dipole_op.apply(
                            int_sec,
                            state_sector,
                            Some(omega_int),
                            self.hole_omega,
                            &self.right,
                        );
                        #[cfg(any(test, feature = "benchmark-timing"))]
                        let dt = t0.map_or(0.0, |t| t.elapsed().as_secs_f64());
                        #[cfg(any(test, feature = "benchmark-timing"))]
                        {
                            (res, dt)
                        }
                        #[cfg(not(any(test, feature = "benchmark-timing")))]
                        {
                            res
                        }
                    },
                    || {
                        #[cfg(any(test, feature = "benchmark-timing"))]
                        let t0 = self.timing.is_some().then(std::time::Instant::now);
                        let res = self.dipole_op.apply_transpose_with_bra_cache(
                            state_sector,
                            int_sec,
                            self.hole_omega,
                            Some(omega_int),
                            &self.left,
                            self.bra_cache.as_ref(),
                        );
                        #[cfg(any(test, feature = "benchmark-timing"))]
                        let dt = t0.map_or(0.0, |t| t.elapsed().as_secs_f64());
                        #[cfg(any(test, feature = "benchmark-timing"))]
                        {
                            (res, dt)
                        }
                        #[cfg(not(any(test, feature = "benchmark-timing")))]
                        {
                            res
                        }
                    },
                );
                #[cfg(any(test, feature = "benchmark-timing"))]
                {
                    t_apply = r_res.1;
                    t_apply_t = l_res.1;
                    (r_res.0?, l_res.0?)
                }
                #[cfg(not(any(test, feature = "benchmark-timing")))]
                {
                    (r_res?, l_res?)
                }
            };
            #[cfg(target_arch = "wasm32")]
            let (rhs, lhs) = {
                let rhs = self.dipole_op.apply(
                    int_sec,
                    state_sector,
                    Some(omega_int),
                    self.hole_omega,
                    &self.right,
                )?;
                let lhs = self.dipole_op.apply_transpose_with_bra_cache(
                    state_sector,
                    int_sec,
                    self.hole_omega,
                    Some(omega_int),
                    &self.left,
                    self.bra_cache.as_ref(),
                )?;
                (rhs, lhs)
            };
            (rhs, lhs)
        };
        let (_, int_sec) = &self.intermediates[int_idx];
        let (evals_2p, evecs_2p) = &self.int_pair_eigs[int_idx];
        let max_diag = int_sec
            .diagonal
            .iter()
            .map(|&d| (d - omega_int).abs())
            .fold(1.0_f64, f64::max)
            .max(evals_2p.iter().map(|&d| (d - omega_int).abs()).fold(1.0_f64, f64::max));
        let neg_rhs: Vec<f64> = rhs.iter().map(|&v| -v).collect();
        let sign_slot = usize::from(sign >= 0.0);
        let warm_guess = self.warm_x[int_idx][sign_slot].as_deref();
        #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
        let matvecs = std::cell::Cell::new(0usize);
        #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
        let t_gmres_0 = self.timing.is_some().then(std::time::Instant::now);
        let x = solver::linear_preconditioned_with_guess(
            &neg_rhs,
            warm_guess,
            tol,
            max_diag,
            |v| int_sec.precondition_shifted(evals_2p, evecs_2p, omega_int, v),
            |v| {
                #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
                matvecs.set(matvecs.get() + 1);
                let mut y = int_sec.apply(v);
                for (yi, &vi) in y.iter_mut().zip(v) {
                    *yi -= omega_int * vi;
                }
                y
            },
        )?;
        #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
        if let (Some(tm), Some(t0)) = (self.timing.as_mut(), t_gmres_0) {
            tm.n_calls += 1;
            tm.t_hole_s += t_hole;
            tm.t_apply_s += t_apply;
            tm.t_apply_t_s += t_apply_t;
            tm.t_gmres_s += t0.elapsed().as_secs_f64();
            tm.total_matvecs += matvecs.get();
        }
        let val = -solver::dot(&lhs, &x) / self.norm_sq;
        self.warm_x[int_idx][sign_slot] = Some(x);
        Ok(val)
    }

    /// Evaluate dynamic scalar (`alpha_0`) and tensor (`alpha_2`) polarizabilities in atomic units
    /// at real frequency `omega` (Ha).
    pub fn polarizability(
        &mut self,
        state_sector: &DeaHamiltonian<'a>,
        omega: f64,
    ) -> Result<DeaStatePolarizability> {
        self.polarizability_with_tol(state_sector, omega, 1e-8)
    }

    pub fn polarizability_with_tol(
        &mut self,
        state_sector: &DeaHamiltonian<'a>,
        omega: f64,
        tol: f64,
    ) -> Result<DeaStatePolarizability> {
        ensure!(omega.is_finite(), "non-finite frequency {omega}");
        let j = self.j_state as f64;
        let pre_tensor = if self.j_state >= 1 {
            (40.0 * j * (2.0 * j - 1.0) / (3.0 * (j + 1.0) * (2.0 * j + 1.0) * (2.0 * j + 3.0)))
                .sqrt()
        } else {
            0.0
        };
        let mut alpha0 = 0.0_f64;
        let mut alpha2 = 0.0_f64;
        let n_int = self.intermediates.len();
        for idx in 0..n_int {
            let j_int = self.intermediates[idx].0;
            let sign_j = if self.j_state.abs_diff(j_int).is_multiple_of(2) { 1.0 } else { -1.0 };
            let w0 = sign_j / (3.0 * (2.0 * j + 1.0));
            let w2 = if self.j_state >= 1 {
                0.5 * pre_tensor * wigner6j(1.0, 1.0, 2.0, j, j, j_int as f64)
            } else {
                0.0
            };
            let term = if omega == 0.0 {
                2.0 * self.resolvent_term(state_sector, idx, 0.0, 1.0, tol)?
            } else {
                self.resolvent_term(state_sector, idx, omega, 1.0, tol)?
                    + self.resolvent_term(state_sector, idx, omega, -1.0, tol)?
            };
            alpha0 += w0 * term;
            alpha2 += w2 * term;
        }
        Ok(DeaStatePolarizability { alpha0, alpha2 })
    }

    /// Find a magic wavelength (`alpha_0(a, omega) == alpha_0(b, omega)`) inside the pole-free
    /// frequency interval `[omega_lo, omega_hi]` (Ha) via Brent's method.
    pub fn magic_wavelength_between(
        a: &mut Self,
        sector_a: &DeaHamiltonian<'a>,
        b: &mut Self,
        sector_b: &DeaHamiltonian<'a>,
        omega_lo: f64,
        omega_hi: f64,
        tol: f64,
    ) -> Result<DeaMagicWavelength> {
        ensure!(
            omega_lo.is_finite() && omega_hi.is_finite() && omega_lo > 0.0 && omega_hi > omega_lo,
            "invalid magic-wavelength frequency bracket [{omega_lo}, {omega_hi}] Ha"
        );
        let mut evals = 0usize;
        let mut f = |w: f64| -> Result<(f64, f64)> {
            evals += 1;
            let pa = a.polarizability_with_tol(sector_a, w, 1e-7)?;
            let pb = b.polarizability_with_tol(sector_b, w, 1e-7)?;
            Ok((pa.alpha0 - pb.alpha0, pa.alpha0))
        };
        let (mut x_a, mut f_a) = (omega_lo, f(omega_lo)?.0);
        let (mut x_b, f_b_pair) = (omega_hi, f(omega_hi)?);
        let mut f_b = f_b_pair.0;
        let alpha_b = f_b_pair.1;
        ensure!(
            f_a.is_finite() && f_b.is_finite(),
            "non-finite polarizability difference at bracket endpoints"
        );
        if f_a == 0.0 {
            let alpha0 = a.polarizability_with_tol(sector_a, x_a, 1e-8)?.alpha0;
            return Ok(DeaMagicWavelength {
                omega_au: x_a,
                wavelength_nm: omega_au_to_wavelength_nm(x_a),
                alpha0_au: alpha0,
                residual_au: 0.0,
                evaluations: evals,
            });
        }
        if f_b == 0.0 {
            return Ok(DeaMagicWavelength {
                omega_au: x_b,
                wavelength_nm: omega_au_to_wavelength_nm(x_b),
                alpha0_au: alpha_b,
                residual_au: 0.0,
                evaluations: evals,
            });
        }
        if f_a.signum() == f_b.signum() {
            bail!(
                "magic wavelength bracket [{omega_lo:.6}, {omega_hi:.6}] Ha does not change sign \
                 (diff {f_a:+.4e} to {f_b:+.4e} au)"
            );
        }
        let (mut x_c, mut f_c) = (x_a, f_a);
        let (mut d, mut e) = (x_b - x_a, x_b - x_a);
        for _ in 0..48 {
            if f_b.signum() == f_c.signum() {
                x_c = x_a;
                f_c = f_a;
                d = x_b - x_a;
                e = d;
            }
            if f_c.abs() < f_b.abs() {
                x_a = x_b;
                x_b = x_c;
                x_c = x_a;
                f_a = f_b;
                f_b = f_c;
                f_c = f_a;
            }
            let tol1 = 2.0 * f64::EPSILON * x_b.abs() + 0.5 * tol;
            let xm = 0.5 * (x_c - x_b);
            if xm.abs() <= tol1 || f_b.abs() <= 1e-4 {
                let alpha0_au = a.polarizability_with_tol(sector_a, x_b, 1e-7)?.alpha0;
                return Ok(DeaMagicWavelength {
                    omega_au: x_b,
                    wavelength_nm: omega_au_to_wavelength_nm(x_b),
                    alpha0_au,
                    residual_au: f_b,
                    evaluations: evals,
                });
            }
            if e.abs() >= tol1 && f_a.abs() > f_b.abs() {
                let s = f_b / f_a;
                let (mut p, mut q) = if (x_a - x_c).abs() == 0.0 {
                    (2.0 * xm * s, 1.0 - s)
                } else {
                    let q1 = f_a / f_c;
                    let r = f_b / f_c;
                    (
                        s * (2.0 * xm * q1 * (q1 - r) - (x_b - x_a) * (r - 1.0)),
                        (q1 - 1.0) * (r - 1.0) * (s - 1.0),
                    )
                };
                if p > 0.0 {
                    q = -q;
                }
                p = p.abs();
                let min1 = 3.0 * xm * q - (tol1 * q).abs();
                let min2 = (e * q).abs();
                if 2.0 * p < min1.min(min2) {
                    e = d;
                    d = p / q;
                } else {
                    d = xm;
                    e = d;
                }
            } else {
                d = xm;
                e = d;
            }
            x_a = x_b;
            f_a = f_b;
            x_b += if d.abs() > tol1 { d } else { tol1.copysign(xm) };
            f_b = f(x_b)?.0;
        }
        bail!("magic wavelength solver did not converge (residual {f_b:+.3e} au at {x_b:.6} Ha)")
    }
}
