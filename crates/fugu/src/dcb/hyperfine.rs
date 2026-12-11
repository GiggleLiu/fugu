//! Four-component magnetic-dipole hyperfine constants for a single valence electron.

mod active_response;
mod ccsd;
mod composite;
mod operator;
pub use active_response::compute_hfs_a_active;
pub use ccsd::{m1_ccsd_blocks, reduced_e2_hfs_matrix, reduced_m1_matrix, M1CcsdBlocks};
pub use composite::{
    compute_hfs_a_4c_ccsd, CbsHyperfineLevel, CbsHyperfineMethod, StructureRadiation,
};
pub use operator::{
    a_mhz, b_mhz, e2_hfs_angular, reduced_e2_hfs, reduced_m1, NuclearMagnetizationModel,
    NuclearQuadrupoleModel, UniformBall,
};

#[cfg(test)]
pub(super) mod ccsd_oracle;
#[cfg(test)]
mod oracle;

#[cfg(test)]
pub(super) mod benchmarks;

use super::bspline::DiracSpinor;
use super::dirac_fock::DiracFockAtom;
use super::rpa4c::{Rpa4cSolution, Rpa4cWorkspace};
use super::sigma_inf::{BruecknerState, SigmaInfEngine};
pub(super) use operator::m1_angular;

/// Static response of a closed-shell core to the electronic M1 tensor.
pub struct Rpa4cM1Solution {
    response: Rpa4cSolution,
    field: Vec<f64>,
    pub converged: bool,
    pub iterations: usize,
    /// Maximum quadrature L2 norm of the undamped update of a response channel.
    pub residual: f64,
}

impl Rpa4cM1Solution {
    /// Solve in all same-parity, rank-one channels of the no-pair DF spectrum.
    /// The magnetic density changes sign between time-reversed substates.
    /// Its rank-one charge multipole vanishes. The two exchange contractions
    /// come from |δc><c| and its Hermitian conjugate |c><δc|. In real q=0
    /// matrix elements they add with the phase for reversing the reduced
    /// indices, (−1)^(j_particle−j_hole), already included in the Y kernel.
    pub fn solve(df: &DiracFockAtom, model: NuclearMagnetizationModel) -> Self {
        let field = operator::radial_weights(df, model);
        let response = Rpa4cWorkspace::solve_m1(df, field.clone());
        Self {
            iterations: response.iterations,
            converged: response.converged,
            residual: response.final_residual,
            response,
            field,
        }
    }

    /// Electronic reduced matrix element, with the same units as [`reduced_m1`].
    /// Both external spinors must use the DF grid on which this response was solved.
    pub fn reduced_matrix_element(
        &self,
        df: &DiracFockAtom,
        a: &DiracSpinor,
        b: &DiracSpinor,
    ) -> f64 {
        let angular = m1_angular(a.kappa, b.kappa);
        if angular == 0.0 {
            return 0.0;
        }
        let mut p: Vec<_> = self.field.iter().zip(&b.q).map(|(f, q)| angular * f * q).collect();
        let mut q: Vec<_> = self.field.iter().zip(&b.p).map(|(f, p)| angular * f * p).collect();
        self.response.add_static_exchange(df, a.l, a.j, b, &mut p, &mut q);
        df.grid.w.iter().enumerate().map(|(i, w)| w * (a.p[i] * p[i] + a.q[i] * q[i])).sum()
    }
}

/// Contributions to the signed magnetic dipole constant in H_hfs = A I·J.
#[derive(Debug, Clone)]
pub struct HyperfineAResult {
    pub(crate) brueckner_energy_au: f64,
    pub(crate) brueckner_box_edge_weight: f64,
    pub a_df_mhz: f64,
    pub a_rpa_mhz: f64,
    pub a_brueckner_bare_mhz: f64,
    pub a_brueckner_rpa_mhz: f64,
    pub a_brueckner_rpa_znorm_mhz: f64,
    /// Quasiparticle residue, 1 / (1 − <v|∂Σ/∂E|v>).
    pub z_v: f64,
    /// Relative finite-magnetization shift of Brueckner + RPA at fixed charge
    /// distribution. Set to zero for a point dipole or zero nuclear moment.
    pub bohr_weisskopf_rel_shift: f64,
    /// Both the selected magnetization and point-reference solves converged.
    pub rpa_converged: bool,
    /// Larger of the iteration counts for the two magnetization solves.
    pub rpa_iterations: usize,
    /// Larger of the last fixed-point residuals for those solves.
    pub rpa_residual: f64,
}

/// Fraction of the orbital norm inside the outer tenth of the radial box.
pub(crate) fn orbital_box_edge_weight(df: &DiracFockAtom, orbital: &DiracSpinor) -> f64 {
    let edge = 0.9 * df.cfg.r_max;
    let mut total = 0.0;
    let mut outer = 0.0;
    for (i, (&r, &w)) in df.grid.r.iter().zip(&df.grid.w).enumerate() {
        let probability = w * (orbital.p[i].powi(2) + orbital.q[i].powi(2));
        total += probability;
        if r >= edge {
            outer += probability;
        }
    }
    outer / total
}

fn quasiparticle_residue(eng: &SigmaInfEngine, state: &BruecknerState, ord: usize) -> f64 {
    let coeffs = &state.orb_coeffs;
    let mut ids = eng.cs.virt_by_kap[&state.kappa][..coeffs.len()].to_vec();
    // sigma_total_matrix derives its exchange screening factors from ids[0].
    // Use the same reference orbital as the Dyson solve, also for excited states.
    ids.swap(0, ord);
    let mut c = coeffs.clone();
    c.swap(0, ord);
    let energy = state.e_brueckner_au;
    let delta = f64::EPSILON.cbrt() * (1.0 + energy.abs());
    let plus = eng.sigma_total_matrix(&ids, energy + delta);
    let minus = eng.sigma_total_matrix(&ids, energy - delta);
    let mut derivative = 0.0;
    for (i, ci) in c.iter().enumerate() {
        for (j, cj) in c.iter().enumerate() {
            derivative += ci * cj * (plus[(i, j)] - minus[(i, j)]) / (2.0 * delta);
        }
    }
    1.0 / (1.0 - derivative)
}

/// Compute A in MHz for the zero-based valence ordinal in a Dirac κ channel.
/// Supply the correlation engine for this DF atom, nuclear spin in units of ℏ,
/// and signed nuclear moment in nuclear magnetons. The Dyson solve uses no target energy.
/// Returns `None` for an unavailable state or inconsistent nuclear spin/moment.
pub fn compute_hfs_a_4c(
    df: &DiracFockAtom,
    eng: &SigmaInfEngine,
    kappa: i32,
    ord: usize,
    nuclear_spin_i: f64,
    nuclear_mu_nm: f64,
    mag_model: NuclearMagnetizationModel,
) -> Option<HyperfineAResult> {
    if !nuclear_spin_i.is_finite()
        || !nuclear_mu_nm.is_finite()
        || nuclear_spin_i < 0.0
        || (nuclear_spin_i == 0.0 && nuclear_mu_nm != 0.0)
    {
        return None;
    }
    let occupied = df.n_core_by_kappa.get(&kappa).copied().unwrap_or(0);
    let bare = df.spectrum.get(&kappa)?.get(occupied.checked_add(ord)?)?;
    let br = eng.solve_brueckner_state(df, kappa, ord)?;
    let z_v = quasiparticle_residue(eng, &br, ord);
    let mhz = |r| a_mhz(r, bare.j, nuclear_spin_i, nuclear_mu_nm);
    let rpa = Rpa4cM1Solution::solve(df, mag_model);
    let dressed = rpa.reduced_matrix_element(df, &br.spinor, &br.spinor);
    let mut result = HyperfineAResult {
        brueckner_energy_au: br.spinor.energy_au,
        brueckner_box_edge_weight: orbital_box_edge_weight(df, &br.spinor),
        a_df_mhz: mhz(reduced_m1(df, bare, bare, mag_model)),
        a_rpa_mhz: mhz(rpa.reduced_matrix_element(df, bare, bare)),
        a_brueckner_bare_mhz: mhz(reduced_m1(df, &br.spinor, &br.spinor, mag_model)),
        a_brueckner_rpa_mhz: mhz(dressed),
        a_brueckner_rpa_znorm_mhz: mhz(dressed) * z_v,
        z_v,
        bohr_weisskopf_rel_shift: 0.0,
        rpa_converged: rpa.converged,
        rpa_iterations: rpa.iterations,
        rpa_residual: rpa.residual,
    };
    if mag_model != NuclearMagnetizationModel::Point && nuclear_mu_nm != 0.0 {
        let point = Rpa4cM1Solution::solve(df, NuclearMagnetizationModel::Point);
        let reference = point.reduced_matrix_element(df, &br.spinor, &br.spinor);
        result.bohr_weisskopf_rel_shift = (dressed - reference) / reference;
        result.rpa_converged &= point.converged;
        result.rpa_iterations = result.rpa_iterations.max(point.iterations);
        result.rpa_residual = result.rpa_residual.max(point.residual);
    }
    Some(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dcb::dirac_fock::DcbConfig;
    use crate::dcb::sigma_inf::SigmaInfConfig;

    #[test]
    fn excited_state_residue_matches_derivative_of_dyson_eigenvalue() {
        let mut cfg = DcbConfig::coulomb_only(3, Some(7), 1);
        cfg.n_spans = 24;
        cfg.l_max = 1;
        let df = DiracFockAtom::solve(cfg);
        let eng = SigmaInfEngine::build(
            &df,
            SigmaInfConfig {
                l_max: 1,
                n_virt_per_kappa: 10,
                n_brueckner_orbs: 8,
                n_omega: 10,
                extrapolate_l_max: false,
                ..Default::default()
            },
        );
        let ord = 1;
        let state = eng.solve_brueckner_state(&df, -1, ord).unwrap();
        let ids = &eng.cs.virt_by_kap[&-1][..state.orb_coeffs.len()];
        let fk = eng.compute_state_screening_factors(ids[ord], state.e_dhf_au);
        let eigenvalue = |energy| {
            let mut h = eng.sigma_total_matrix_with_fk(ids, energy, &fk);
            for (i, id) in ids.iter().enumerate() {
                h[(i, i)] += eng.cs.orbs[*id].energy_au;
            }
            crate::linalg::symmetric_eigenvalues(&h)[ord]
        };
        // An independent Hellmann–Feynman check, with full rediagonalization
        // at both displaced energies and a different finite-difference step.
        let h = 1e-4;
        let e = state.e_brueckner_au;
        let slope = (eigenvalue(e + h) - eigenvalue(e - h)) / (2.0 * h);
        let z = quasiparticle_residue(&eng, &state, ord);
        assert!(slope.abs() > 1e-5 && (1.0 - 1.0 / z - slope).abs() < 1e-7, "Z={z}, slope={slope}");
    }
}
