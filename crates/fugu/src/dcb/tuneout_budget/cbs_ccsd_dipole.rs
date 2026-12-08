//! Composite principal-line vertices, D_CC(active,0) + D_Br(full,ω) − D_Br(active,0).
//! Both Brueckner terms use the same self-energy prescription and TDHF kernel.
//! The active CC functional uses the bare length-form E1 operator.

use anyhow::{ensure, Context, Result};

use super::{DipolePole, TuneOutOptions, TuneOutRow};
use crate::dcb::all_order::{
    principal_cc_dipoles, CoulombSpace, LccsdConfig, PrincipalCcDipoles, PrincipalCcMethod,
};
use crate::dcb::bspline::DiracSpinor;
use crate::dcb::dirac_fock::DiracFockAtom;
use crate::dcb::fno::{build_fno_coulomb_space, FnoConfig};
use crate::dcb::rpa4c::{Rpa4cSolution, Rpa4cWorkspace};
use crate::dcb::sigma_inf::{
    EnergyMatched4cInput, EnergyMatched4cMonovalent, SigmaInfConfig, SigmaInfEngine,
};

const STATES: [(i32, usize); 3] = [(-1, 0), (1, 0), (-2, 0)];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BruecknerPrescription {
    Unscaled,
    EnergyMatched,
}

#[derive(Clone, Copy, Debug)]
pub enum VirtualBasis {
    /// Use the lowest canonical virtuals in each partial wave.
    Canonical,
    /// Construct valence-weighted natural orbitals from this many canonical
    /// candidates per κ. The CC configuration gives the number retained.
    Fno { candidates: usize },
}

#[derive(Clone, Copy, Debug)]
pub enum ValenceSingles {
    AbInitio,
    EnergyScaled,
}

/// Full-space reference shared across active-space calculations. The tune-out
/// background and pole positions always use the supplied spectroscopy.
pub struct CbsDipoleReference<'df> {
    df: &'df DiracFockAtom,
    model: EnergyMatched4cMonovalent,
    workspace: Rpa4cWorkspace<'df>,
    sigma: SigmaInfConfig,
    gaunt: bool,
    unscaled: [DiracSpinor; 3],
}

fn unscaled_states(df: &DiracFockAtom, eng: &SigmaInfEngine) -> Result<[DiracSpinor; 3]> {
    let state = |k| {
        eng.solve_brueckner_state(df, k, 0)
            .map(|s| s.spinor)
            .with_context(|| format!("missing Brueckner κ={k}"))
    };
    Ok([state(-1)?, state(1)?, state(-2)?])
}

fn vertices(
    df: &DiracFockAtom,
    rpa: &Rpa4cSolution,
    [s, p1, p3]: [&DiracSpinor; 3],
) -> [[f64; 2]; 2] {
    [p1, p3].map(|p| {
        let (even, odd) = rpa.apply_to_spinor_even_odd(df, p.l, p.j, s);
        [even, odd].map(|(ep, eq)| {
            df.grid.w.iter().enumerate().map(|(i, &w)| w * (p.p[i] * ep[i] + p.q[i] * eq[i])).sum()
        })
    })
}

impl<'df> CbsDipoleReference<'df> {
    pub fn new(
        df: &'df DiracFockAtom,
        input: EnergyMatched4cInput,
        sigma: SigmaInfConfig,
        residual_gaunt: bool,
    ) -> Result<Self> {
        ensure!(df.scf_converged && df.cfg.l_max >= sigma.l_max, "invalid full-space DF reference");
        ensure!(
            input.e_s_au < input.e_p1_au && input.e_p1_au < input.e_p3_au && input.e_p3_au < 0.,
            "expected bound, ordered S, P1/2, P3/2 energies"
        );
        ensure!(
            sigma.n_brueckner_orbs > 0 && sigma.n_virt_per_kappa > 0 && sigma.n_omega > 0,
            "empty self-energy space or quadrature"
        );
        let engine = SigmaInfEngine::build(df, sigma.clone());
        let model = EnergyMatched4cMonovalent::build_from_engine(df, &engine, input)?;
        let unscaled = unscaled_states(df, &engine)?;
        let workspace = if residual_gaunt {
            Rpa4cWorkspace::new_with_gaunt(df, 1)
        } else {
            Rpa4cWorkspace::new(df, 1)
        };
        Ok(Self { df, model, workspace, sigma, gaunt: residual_gaunt, unscaled })
    }

    fn targets(&self) -> [f64; 3] {
        [self.model.e_s_au, self.model.e_p1_au, self.model.e_p3_au]
    }

    fn full_states(&self, prescription: BruecknerPrescription) -> [&DiracSpinor; 3] {
        match prescription {
            BruecknerPrescription::Unscaled => self.unscaled.each_ref(),
            BruecknerPrescription::EnergyMatched => {
                [&self.model.br_s, &self.model.br_p1_spec[0], &self.model.br_p3_spec[0]]
            }
        }
    }

    /// Solve CC and both static Brueckner subtractions on one orbital space.
    pub fn solve(
        &self,
        basis: VirtualBasis,
        cc: &LccsdConfig,
        methods: &[PrincipalCcMethod],
    ) -> Result<Vec<CbsPrincipalDipoles<'_, 'df>>> {
        let active = self.active_space(basis, cc)?;
        let rows = principal_cc_dipoles(&active.engine.cs, cc, self.targets(), methods)?;
        Ok(rows
            .into_iter()
            .map(|wavefunction| CbsPrincipalDipoles {
                reference: self,
                wavefunction,
                active_static: active.static_d,
            })
            .collect())
    }

    fn active_space(&self, basis: VirtualBasis, cc: &LccsdConfig) -> Result<ActiveSpace> {
        ensure!(
            cc.l_max > 0
                && cc.l_max <= self.sigma.l_max
                && cc.n_virt_per_kappa > 0
                && cc.k_max == 2 * cc.l_max,
            "invalid CC basis or Coulomb rank cutoff"
        );
        let candidates = match basis {
            VirtualBasis::Canonical => cc.n_virt_per_kappa,
            VirtualBasis::Fno { candidates } => candidates,
        };
        ensure!(
            candidates <= self.sigma.n_virt_per_kappa.min(self.sigma.n_brueckner_orbs),
            "active candidates must lie inside the full Brueckner basis"
        );
        ensure!(
            self.sigma
                .core_min_energy_au
                .is_none_or(|outer| cc.core_min_energy_au.is_some_and(|inner| inner >= outer)),
            "active core extends beyond the full self-energy space"
        );
        let cs = match basis {
            VirtualBasis::Canonical => CoulombSpace::build(self.df, cc),
            VirtualBasis::Fno { candidates } => {
                ensure!(candidates >= cc.n_virt_per_kappa, "too few FNO candidates");
                let cfg = FnoConfig {
                    n_virt_full_per_kappa: candidates,
                    kernel_rank_tol: cc.kernel_rank_tol,
                    compute_fno_mp2_diagnostics: false,
                    ..FnoConfig::for_valence_states(
                        &STATES,
                        cc.l_max,
                        cc.n_virt_per_kappa,
                        cc.core_min_energy_au,
                    )
                };
                build_fno_coulomb_space(self.df, &cfg).cs_fno
            }
        };
        ensure!(!cs.core_indices.is_empty(), "empty CC core");
        let rpa = Rpa4cSolution::solve_active_e1(self.df, &cs, 0., self.gaunt)?;
        let sigma = SigmaInfConfig {
            l_max: cc.l_max,
            n_virt_per_kappa: cc.n_virt_per_kappa,
            n_brueckner_orbs: cc.n_virt_per_kappa,
            core_min_energy_au: cc.core_min_energy_au,
            ..self.sigma.clone()
        };
        let engine = SigmaInfEngine::build_from_cs(self.df, cs, sigma);
        let targets = self.targets();
        let matched_state = |i: usize| {
            engine
                .checked_principal_spectrum(self.df, STATES[i].0, targets[i])
                .map(|(mut spectrum, _)| spectrum.swap_remove(0))
        };
        let matched = [matched_state(0)?, matched_state(1)?, matched_state(2)?];
        let unscaled = unscaled_states(self.df, &engine)?;
        let static_d = [unscaled.each_ref(), matched.each_ref()]
            .map(|orbs| vertices(self.df, &rpa, orbs).map(|z| z[0]));
        Ok(ActiveSpace {
            engine,
            static_d,
            #[cfg(test)]
            matched,
            #[cfg(test)]
            rpa,
        })
    }
}

struct ActiveSpace {
    engine: SigmaInfEngine,
    static_d: [[f64; 2]; 2],
    #[cfg(test)]
    matched: [DiracSpinor; 3],
    #[cfg(test)]
    rpa: Rpa4cSolution,
}

/// One complete active-space CC wavefunction with both Brueckner subtractions.
pub struct CbsPrincipalDipoles<'r, 'df> {
    reference: &'r CbsDipoleReference<'df>,
    wavefunction: PrincipalCcDipoles,
    active_static: [[f64; 2]; 2],
}

impl CbsPrincipalDipoles<'_, '_> {
    pub fn wavefunction(&self) -> &PrincipalCcDipoles {
        &self.wavefunction
    }

    /// Signed static correction to the full-space even vertex. The odd vertex
    /// comes entirely from the frequency-dependent full-space TDHF solve.
    pub fn static_correction(
        &self,
        br: BruecknerPrescription,
        singles: ValenceSingles,
    ) -> [f64; 2] {
        let cc = match singles {
            ValenceSingles::AbInitio => self.wavefunction.dipoles_au,
            ValenceSingles::EnergyScaled => self.wavefunction.scaled_dipoles_au,
        };
        let active = self.active_static[usize::from(br == BruecknerPrescription::EnergyMatched)];
        std::array::from_fn(|k| cc[k] - active[k])
    }

    /// [even, odd] for each of D1 and D2 at an arbitrary real frequency (Hartree).
    pub fn vertices(
        &self,
        omega_au: f64,
        br: BruecknerPrescription,
        singles: ValenceSingles,
    ) -> Result<[[f64; 2]; 2]> {
        ensure!(omega_au.is_finite() && omega_au >= 0., "expected a finite nonnegative frequency");
        let r = self.reference;
        let rpa = r.workspace.solve_real(omega_au, None);
        ensure!(rpa.converged, "full-space TDHF failed at ω={omega_au}");
        let mut d = vertices(r.df, &rpa, r.full_states(br));
        for (line, shift) in d.iter_mut().zip(self.static_correction(br, singles)) {
            line[0] += shift;
        }
        Ok(d)
    }

    pub fn tune_out(
        &self,
        opts: &TuneOutOptions,
        br: BruecknerPrescription,
        singles: ValenceSingles,
    ) -> Result<TuneOutRow> {
        ensure!(
            opts.vertex_au == [0.; 2] && opts.norm_delta == [0.; 2],
            "composite E1 already includes vertex and normalization"
        );
        let shift = self.static_correction(br, singles);
        let r = self.reference;
        r.model.tune_out_with_principal(
            r.df,
            &r.workspace,
            opts,
            |rpa, poles: &mut [DipolePole; 2]| {
                if br == BruecknerPrescription::Unscaled {
                    for (pole, [even, odd]) in
                        poles.iter_mut().zip(vertices(r.df, rpa, r.full_states(br)))
                    {
                        pole.even_au = even;
                        pole.odd_au = odd;
                    }
                }
                for (pole, offset) in poles.iter_mut().zip(shift) {
                    pole.even_au += offset;
                }
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use crate::dcb::fno::{build_fno_coulomb_space, FnoConfig};
    use crate::dcb::sigma_inf::{SigmaInfConfig, SigmaInfEngine};
    use crate::{DcbConfig, DiracFockAtom};

    #[test]
    fn brueckner_orbital_uses_rotated_virtual_spinors() {
        let mut cfg = DcbConfig::standard(11, Some(23), 1);
        cfg.l_max = 1;
        cfg.n_spans = 22;
        let df = DiracFockAtom::solve(cfg);
        let fno = FnoConfig {
            n_virt_full_per_kappa: 8,
            ..FnoConfig::for_valence_states(&[(-1, 0)], 1, 4, None)
        };
        let cs = build_fno_coulomb_space(&df, &fno).cs_fno;
        let eng = SigmaInfEngine::build_from_cs(
            &df,
            cs,
            SigmaInfConfig { l_max: 1, ..Default::default() },
        );
        let ids = &eng.cs.virt_by_kap[&-1];
        let state = eng.solve_brueckner_state(&df, -1, 0).unwrap();
        let matched =
            eng.solve_brueckner_state_to_target(&df, -1, 0, state.e_brueckner_au).unwrap().0;
        for sp in [&state.spinor, &matched] {
            let overlaps: Vec<_> = ids
                .iter()
                .map(|&id| {
                    let orb = &eng.cs.orbs[id];
                    df.grid
                        .w
                        .iter()
                        .enumerate()
                        .map(|(q, w)| w * (orb.p[q] * sp.p[q] + orb.q[q] * sp.q[q]))
                        .sum::<f64>()
                })
                .collect();
            let retained = overlaps.iter().map(|c| c * c).sum::<f64>();
            assert!((retained - 1.).abs() < 1e-10, "projection onto FNO space = {retained}");
            if std::ptr::eq(sp, &state.spinor) {
                for (a, b) in overlaps.iter().zip(&state.orb_coeffs) {
                    assert!((a - b).abs() < 1e-10);
                }
            }
        }
    }
}

#[cfg(test)]
mod closure_tests;
#[cfg(test)]
mod sweep;
