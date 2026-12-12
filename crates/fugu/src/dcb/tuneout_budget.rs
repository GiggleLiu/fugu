//! Scalar polarizability near the first tune-out of an energy-matched monovalent
//! ground state. Every trial frequency uses the full even and odd TDHF response.
//! A row separates the two resonant poles from the bound and continuum tail.

use anyhow::{ensure, Result};

use super::bspline::DiracSpinor;
use super::dirac_fock::DiracFockAtom;
use super::rpa4c::{Rpa4cSolution, Rpa4cWorkspace};
use super::sigma_inf::{EnergyMatched4cMonovalent, SigmaInfEngine};
use crate::angular::wigner6j;
use crate::constants::omega_au_to_wavelength_nm;

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct DipolePole {
    pub gap_au: f64,
    pub even_au: f64,
    pub odd_au: f64,
}

impl DipolePole {
    pub(super) fn scalar(self, w: f64) -> f64 {
        let absorption = (self.even_au + self.odd_au).powi(2) / (self.gap_au - w);
        let emission = (self.even_au - self.odd_au).powi(2) / (self.gap_au + w);
        (absorption + emission) / 6.0
    }
}

#[derive(Debug, Default)]
pub(super) struct PoleTerms {
    pub principal: [DipolePole; 2],
    pub next: [Option<DipolePole>; 2],
    pub higher_alpha_au: f64,
}

/// First-order magnetic dipole and electric quadrupole hyperfine constants for
/// the two principal P states, in Hartree. Channel order is P1/2, P3/2.
#[derive(Debug, Clone, Copy)]
pub struct ExcitedHyperfine {
    pub nuclear_spin: f64,
    pub ground_f: f64,
    pub a_au: [f64; 2],
    pub b_au: [f64; 2],
}

impl ExcitedHyperfine {
    pub(super) fn components(self, j: f64, mut visit: impl FnMut(f64, f64)) {
        let i = self.nuclear_spin;
        let f = self.ground_f;
        let channel = usize::from(j > 1.);
        let ii = i * (i + 1.);
        let jj = j * (j + 1.);
        let lo = (i - j).abs();
        for step in 0..=(i + j - lo).round() as usize {
            let fp = lo + step as f64;
            let weight = 2. * (2. * fp + 1.) * wigner6j(j, fp, i, f, 0.5, 1.).powi(2);
            if weight == 0. {
                continue;
            }
            let k = fp * (fp + 1.) - ii - jj;
            let mut shift = self.a_au[channel] * k / 2.;
            if j >= 1. && i >= 1. {
                shift += self.b_au[channel] * (0.75 * k * (k + 1.) - ii * jj)
                    / (2. * i * (2. * i - 1.) * j * (2. * j - 1.));
            }
            visit(weight, shift);
        }
    }

    fn scalar(self, line: DipolePole, j: f64, w: f64) -> f64 {
        let mut alpha = 0.;
        self.components(j, |weight, shift| {
            alpha += weight * DipolePole { gap_au: line.gap_au + shift, ..line }.scalar(w)
        });
        alpha
    }
}

/// Optional contributions for a differential budget. All wavelengths use the
/// same ground-state shift, including the higher poles and valence-core term.
#[derive(Debug, Clone, Default)]
pub struct TuneOutOptions {
    /// Ground HF level energy relative to the center of gravity (Hartree).
    pub ground_shift_au: f64,
    /// Replace only the first *higher* P doublet excitation energies relative
    /// to the electronic ground center of gravity. Dipoles are held fixed.
    pub next_p_gaps_au: Option<[f64; 2]>,
    pub excited_hfs: Option<ExcitedHyperfine>,
    pub omit_tail: bool,
    pub omit_core: bool,
    pub omit_valence_core: bool,
    // Linked normalization and time-even static vertex. The convergence
    // benchmark can isolate these terms; production uses with_ccsd_vertex.
    #[doc(hidden)]
    pub norm_delta: [f64; 2],
    #[doc(hidden)]
    pub vertex_au: [f64; 2],
}

impl TuneOutOptions {
    /// Solve the configured core and three valence CCSD systems and include
    /// their identifiable internal E1 insertions and residual linked norms.
    /// Reuse the resulting options across frequencies on the same reference.
    pub fn with_ccsd_sr_norm(
        self,
        df: &DiracFockAtom,
        cfg: &super::all_order::LccsdConfig,
    ) -> Result<Self> {
        let vertex =
            super::all_order::principal_ccsd_vertex(df, cfg).map_err(anyhow::Error::msg)?;
        Ok(self.with_ccsd_vertex(&vertex))
    }

    /// Add the internal, normalized CCSD vertex and the linked norm left after
    /// removing the orbital-singles norm. The CC amplitudes and Brueckner
    /// orbitals must originate from the same phase convention and DF spectrum.
    pub fn with_ccsd_vertex(mut self, cc: &super::all_order::PrincipalCcsdVertex) -> Self {
        self.norm_delta = cc.lines.each_ref().map(|d| d.differential_norm);
        self.vertex_au = cc.lines.each_ref().map(|d| d.z_sr);
        self
    }
}

/// Signed reduced E1 vertices and scalar contributions at the same live root.
/// For line strengths use the time-even vertices, the convention of
/// EnergyMatched4cMonovalent::d1_rpa_au. The root also uses the odd vertices.
#[derive(Debug, Clone)]
pub struct TuneOutRow {
    pub wavelength_nm: f64,
    pub even_au: [f64; 2],
    pub odd_au: [f64; 2],
    pub strength_ratio: f64,
    pub epsilon: f64,
    pub principal_alpha_au: [f64; 2],
    pub alpha_core_au: f64,
    pub delta_alpha_vc_au: f64,
    pub alpha_tail_au: f64,
}

impl TuneOutRow {
    pub fn alpha_scalar_au(&self) -> f64 {
        self.principal_alpha_au.iter().sum::<f64>()
            + self.alpha_core_au
            + self.delta_alpha_vc_au
            + self.alpha_tail_au
    }
}

impl EnergyMatched4cMonovalent {
    /// Time-even and odd reduced dipoles at the individual electronic D-line
    /// frequencies. Each entry is [even, odd], in P1/2, P3/2 order. The
    /// absorption vertex at resonance is their sum.
    pub fn principal_line_vertices(
        &self,
        df: &DiracFockAtom,
        ws: &Rpa4cWorkspace,
        opts: &TuneOutOptions,
    ) -> Result<[[f64; 2]; 2]> {
        ensure!(
            ws.is_dipole_for(df),
            "line vertices require an E1 workspace on the supplied DF reference"
        );
        let mut out = [[0.; 2]; 2];
        let mut warm = None;
        for (k, p) in [&self.br_p1_spec[0], &self.br_p3_spec[0]].into_iter().enumerate() {
            let rpa = ws.solve_real(p.energy_au - self.e_s_au, warm.as_ref());
            ensure!(rpa.converged, "4c RPA failed at a D-line frequency");
            let (even, odd) = rpa.apply_to_spinor_even_odd(df, p.l, p.j, &self.br_s);
            out[k] = [even, odd].map(|(ep, eq)| {
                df.grid
                    .w
                    .iter()
                    .enumerate()
                    .map(|(i, &w)| w * (p.p[i] * ep[i] + p.q[i] * eq[i]))
                    .sum::<f64>()
                    * (1. + opts.norm_delta[k])
            });
            out[k][0] += opts.vertex_au[k];
            warm = Some(rpa);
        }
        Ok(out)
    }

    /// Resolve the first inter-doublet zero, evaluating all frequency-dependent
    /// vertices at each trial. A Newton step using the resonant denominators
    /// accelerates convergence; bisection safeguards the interior bracket.
    pub fn tune_out_budget(
        &self,
        df: &DiracFockAtom,
        ws: &Rpa4cWorkspace,
        opts: &TuneOutOptions,
    ) -> Result<TuneOutRow> {
        self.tune_out_with_principal(df, ws, opts, |_, _| {})
    }

    fn tune_out_with_principal(
        &self,
        df: &DiracFockAtom,
        ws: &Rpa4cWorkspace,
        opts: &TuneOutOptions,
        mut update: impl FnMut(&Rpa4cSolution, &mut [DipolePole; 2]),
    ) -> Result<TuneOutRow> {
        ensure!(
            ws.is_dipole_for(df),
            "tune-out requires an E1 workspace on the supplied DF reference"
        );
        let gaps = [self.e_p1_au, self.e_p3_au].map(|e| e - self.e_s_au - opts.ground_shift_au);
        let [mut lo, mut hi] = gaps;
        ensure!(lo > 0. && hi > lo, "expected ordered positive D1 and D2 gaps");
        if let Some(hfs) = opts.excited_hfs {
            let i = hfs.nuclear_spin;
            ensure!(
                i >= 0.
                    && (2. * i).fract() == 0.
                    && ((i + 0.5 == hfs.ground_f) || ((i - 0.5).abs() == hfs.ground_f))
                    && hfs.a_au.iter().chain(&hfs.b_au).all(|x| x.is_finite()),
                "invalid hyperfine inputs"
            );
            hfs.components(0.5, |_, de| lo = lo.max(gaps[0] + de));
            hfs.components(1.5, |_, de| hi = hi.min(gaps[1] + de));
        }
        ensure!(hi > lo, "overlapping hyperfine multiplets");
        if let Some(next) = opts.next_p_gaps_au {
            ensure!(
                next.iter().all(|g| g.is_finite() && *g - opts.ground_shift_au > hi),
                "next P excitation energies must lie above the principal doublet"
            );
        }
        let mut w = lo + (hi - lo) / 3.;
        let mut warm = None;
        for _ in 0..48 {
            let (pol, rpa, terms) =
                self.resolved_real_frequency(df, ws, w, opts.ground_shift_au, warm.as_ref())?;
            let mut principal_alpha_au = [0.; 2];
            let mut principal = terms.principal;
            update(&rpa, &mut principal);
            warm = Some(rpa);
            let mut slope = 0.;
            for (k, pole) in principal.iter_mut().enumerate() {
                pole.even_au = pole.even_au * (1. + opts.norm_delta[k]) + opts.vertex_au[k];
                pole.odd_au *= 1. + opts.norm_delta[k];
                principal_alpha_au[k] = match opts.excited_hfs {
                    Some(hfs) => hfs.scalar(*pole, 0.5 + k as f64, w),
                    None => pole.scalar(w),
                };
                slope += ((pole.even_au + pole.odd_au) / (pole.gap_au - w)).powi(2) / 6.
                    - ((pole.even_au - pole.odd_au) / (pole.gap_au + w)).powi(2) / 6.;
            }
            let mut tail = terms.higher_alpha_au;
            for (k, pole) in terms.next.into_iter().enumerate() {
                if let Some(mut pole) = pole {
                    if let Some(gaps) = opts.next_p_gaps_au {
                        pole.gap_au = gaps[k] - opts.ground_shift_au;
                    }
                    tail += pole.scalar(w);
                } else {
                    ensure!(opts.next_p_gaps_au.is_none(), "missing next P state");
                }
            }
            let even_au = principal.map(|d| d.even_au);
            let strength_ratio = (even_au[1] / even_au[0]).powi(2);
            let row = TuneOutRow {
                wavelength_nm: omega_au_to_wavelength_nm(w),
                even_au,
                odd_au: principal.map(|d| d.odd_au),
                principal_alpha_au,
                strength_ratio,
                epsilon: strength_ratio / 2. - 1.,
                alpha_tail_au: if opts.omit_tail { 0. } else { tail },
                alpha_core_au: if opts.omit_core { 0. } else { pol.alpha_core_au },
                delta_alpha_vc_au: if opts.omit_valence_core { 0. } else { pol.delta_alpha_vc_au },
            };
            let alpha = row.alpha_scalar_au();
            ensure!(alpha.is_finite() && slope.is_finite(), "nonfinite tune-out response");
            if alpha.abs() < 2e-8 {
                return Ok(row);
            }
            if alpha < 0. {
                lo = w;
            } else {
                hi = w;
            }
            let trial = w - alpha / slope;
            w = if trial > lo && trial < hi { trial } else { (lo + hi) / 2. };
        }
        anyhow::bail!("tune-out root failed to converge")
    }
}

impl SigmaInfEngine {
    /// Evaluate the Dyson residue of a normalized energy-matched Brueckner
    /// orbital. Both the fitted scale and the screening factors are held fixed
    /// in the central energy difference. The bra and ket never vary with E.
    pub fn brueckner_residue(
        &self,
        df: &DiracFockAtom,
        orbital: &DiracSpinor,
        scale: f64,
        step_au: f64,
    ) -> Result<f64> {
        ensure!(step_au.is_finite() && step_au > 0., "derivative step must be positive");
        ensure!(
            orbital.p.len() == df.grid.n_quad()
                && orbital.q.len() == df.grid.n_quad()
                && self.cs.orbs.first().is_some_and(|o| o.p.len() == df.grid.n_quad()),
            "inconsistent radial grids"
        );
        let k = orbital.kappa;
        let ids = self
            .cs
            .virt_by_kap
            .get(&k)
            .ok_or_else(|| anyhow::anyhow!("missing Brueckner channel"))?;
        let ids = &ids[..ids.len().min(self.cfg.n_brueckner_orbs)];
        ensure!(!ids.is_empty(), "empty Brueckner channel");
        let c: Vec<f64> = ids
            .iter()
            .map(|&id| {
                let ob = &self.cs.orbs[id];
                df.grid
                    .w
                    .iter()
                    .enumerate()
                    .map(|(q, &wt)| wt * (orbital.p[q] * ob.p[q] + orbital.q[q] * ob.q[q]))
                    .sum()
            })
            .collect();
        ensure!(
            (c.iter().map(|x| x * x).sum::<f64>() - 1.).abs() < 1e-7,
            "orbital outside the Brueckner space"
        );
        let fk = self.compute_state_screening_factors(ids[0], self.cs.orbs[ids[0]].energy_au);
        let expectation = |energy| {
            let sigma = self.sigma_total_matrix_with_fk(ids, energy, &fk);
            c.iter()
                .enumerate()
                .map(|(r, cr)| {
                    c.iter().enumerate().map(|(s, cs)| cr * sigma[(r, s)] * cs).sum::<f64>()
                })
                .sum::<f64>()
        };
        let deriv = scale
            * (expectation(orbital.energy_au + step_au) - expectation(orbital.energy_au - step_au))
            / (2. * step_au);
        ensure!(deriv.is_finite() && deriv < 1., "invalid self-energy derivative {deriv}");
        Ok(1. / (1. - deriv))
    }
}

#[cfg(test)]
#[path = "../unit_tests/dcb/tuneout_budget.rs"]
pub(crate) mod tests;

pub mod cbs_ccsd_dipole;

#[cfg(test)]
#[path = "../unit_tests/dcb/tuneout_budget/active_rpa_tests.rs"]
mod active_rpa_tests;

#[cfg(test)]
#[path = "../unit_tests/dcb/tuneout_budget/dynamic_cc_tests.rs"]
mod dynamic_cc_tests;
