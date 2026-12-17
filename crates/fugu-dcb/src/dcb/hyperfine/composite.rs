//! Replace the Brueckner + TDHF contribution in a common FNO subspace by
//! the normalized, linked SD operator evaluated with three sets of amplitudes.

use anyhow::{ensure, Context, Result};

use super::{
    a_mhz, compute_hfs_a_4c, compute_hfs_a_active, m1_ccsd_blocks, reduced_m1_matrix,
    HyperfineAResult, M1CcsdBlocks, NuclearMagnetizationModel,
};
use crate::dcb::all_order::{
    residual_converged, solve_ccsd_core, solve_ccsd_valence, solve_lccsd_core, solve_lccsd_valence,
    solve_sdpt_valence, LccsdConfig, LccsdCore, LccsdValence,
};
use crate::dcb::dirac_fock::DiracFockAtom;
use crate::dcb::fno::{build_fno_coulomb_space_from_full, FnoConfig};
use crate::dcb::sigma_inf::{SigmaInfConfig, SigmaInfEngine};

/// Internal insertions in MHz, in the order particle/hole for each pair of doubles.
#[derive(Debug, Clone, Copy)]
pub struct StructureRadiation {
    pub s2_particle_mhz: f64,
    pub s2_hole_mhz: f64,
    pub t2_particle_mhz: f64,
    pub t2_hole_mhz: f64,
}

impl StructureRadiation {
    fn from_blocks(b: &M1CcsdBlocks, scale: f64) -> Self {
        Self {
            s2_particle_mhz: scale * b.valence_particle,
            s2_hole_mhz: scale * b.valence_hole,
            t2_particle_mhz: scale * b.core_particle,
            t2_hole_mhz: scale * b.core_hole,
        }
    }
    pub fn total_mhz(&self) -> f64 {
        self.s2_particle_mhz + self.s2_hole_mhz + self.t2_particle_mhz + self.t2_hole_mhz
    }
}

#[derive(Debug, Clone)]
pub struct CbsHyperfineMethod {
    /// All 25 raw reduced matrix elements with the linked normalization reported separately.
    pub tensor: M1CcsdBlocks,
    pub fno_mhz: f64,
    pub cbs_mhz: f64,
    /// Internal doubles insertions with the same linked normalization as A.
    pub sr: StructureRadiation,
    pub core_residual: f64,
    pub valence_residual: f64,
}

#[derive(Debug, Clone)]
pub struct CbsHyperfineLevel {
    pub kappa: i32,
    pub ordinal: usize,
    pub core_shells: usize,
    pub virtual_shells: usize,
    pub full: HyperfineAResult,
    pub active: HyperfineAResult,
    /// Quadratic in the residual Coulomb interaction. Both doubles are X/Δ.
    /// At this order the normalization multiplying this insertion is unity.
    pub sr_second_order: StructureRadiation,
    pub lccsd: CbsHyperfineMethod,
    pub sdpt: CbsHyperfineMethod,
    pub ccsd: CbsHyperfineMethod,
}

/// Compute focal hyperfine constants on a single DF atom, in input state order.
/// Each pair is (Dirac κ, zero-based ordinal among unoccupied states of that κ).
/// All targets are frozen during FNO compression. Core solves and the MP2 natural
/// orbitals are shared by the states. Supply a canonical full-basis Sigma engine
/// built on this DF grid. Its basis defines the finite outer limit of the CBS tail.
/// The full M1 TDHF includes every DF core shell even when Σ has an energy cutoff.
pub fn compute_hfs_a_4c_ccsd(
    df: &DiracFockAtom,
    full: &SigmaInfEngine,
    states: &[(i32, usize)],
    cc: &LccsdConfig,
    nuclear_spin_i: f64,
    nuclear_mu_nm: f64,
    model: NuclearMagnetizationModel,
) -> Result<Vec<CbsHyperfineLevel>> {
    ensure!(df.scf_converged, "unconverged DF atom");
    ensure!(
        nuclear_spin_i.is_finite()
            && nuclear_spin_i >= 0.0
            && nuclear_mu_nm.is_finite()
            && (nuclear_spin_i > 0.0 || nuclear_mu_nm == 0.0),
        "invalid nuclear spin or moment"
    );
    ensure!(
        cc.l_max <= full.cfg.l_max
            && cc.k_max == 2 * cc.l_max
            && cc.n_virt_per_kappa > 0
            && cc.max_iters > 0
            && cc.tol > 0.0
            && cc.tol.is_finite()
            && cc.mixing > 0.0
            && cc.mixing <= 1.0
            && cc.kernel_rank_tol > 0.0
            && cc.kernel_rank_tol < 1.0
            && cc.core_min_energy_au.is_none_or(f64::is_finite),
        "invalid FNO space or iteration controls"
    );
    for &(k, ord) in states {
        ensure!(
            full.cs.virt_by_kap.get(&k).and_then(|ids| ids.get(ord)).is_some_and(|&id| full
                .cs
                .orbs[id]
                .l
                <= cc.l_max)
                && ord < full.cfg.n_brueckner_orbs
                && ord < cc.n_virt_per_kappa,
            "target κ={k}, ordinal={ord} outside the active space"
        );
    }
    if states.is_empty() {
        return Ok(Vec::new());
    }
    let mut fno =
        FnoConfig::for_valence_states(states, cc.l_max, cc.n_virt_per_kappa, cc.core_min_energy_au);
    fno.kernel_rank_tol = cc.kernel_rank_tol;
    fno.compute_fno_mp2_diagnostics = false;
    let space = build_fno_coulomb_space_from_full(df, &full.cs, &fno).cs_fno;
    let expected_core = df
        .core_orbitals
        .iter()
        .filter(|a| cc.core_min_energy_au.is_none_or(|cut| a.energy_au >= cut))
        .count();
    ensure!(
        space.core_indices.len() == expected_core,
        "full Σ basis omits a requested CC core shell"
    );
    let active = SigmaInfEngine::build_from_cs(
        df,
        space,
        SigmaInfConfig {
            l_max: cc.l_max,
            n_virt_per_kappa: cc.n_virt_per_kappa,
            n_brueckner_orbs: cc.n_virt_per_kappa,
            core_min_energy_au: cc.core_min_energy_au,
            kernel_rank_tol: cc.kernel_rank_tol,
            extrapolate_l_max: false,
            ..full.cfg.clone()
        },
    );
    let cs = &active.cs;
    let z = reduced_m1_matrix(df, cs, model);
    let mut references = Vec::with_capacity(states.len());
    for &(k, ord) in states {
        let full_a = compute_hfs_a_4c(df, full, k, ord, nuclear_spin_i, nuclear_mu_nm, model)
            .context("full Brueckner/RPA level unavailable")?;
        let active_a =
            compute_hfs_a_active(df, &active, k, ord, nuclear_spin_i, nuclear_mu_nm, model)
                .context("active Brueckner/RPA level unavailable")?;
        for a in [&full_a, &active_a] {
            ensure!(
                a.rpa_converged && a.a_brueckner_rpa_znorm_mhz.is_finite(),
                "invalid Brueckner/RPA reference for κ={k}, ordinal={ord}, residual={:e}",
                a.rpa_residual
            );
        }
        references.push((full_a, active_a));
    }
    let targets: Vec<_> = states.iter().map(|&(k, ord)| cs.virt_by_kap[&k][ord]).collect();
    let mhz = |v: usize| a_mhz(1.0, cs.orbs[v].j, nuclear_spin_i, nuclear_mu_nm);
    // With zero iterations the SD solvers return the bare first-order doubles.
    let first_order = LccsdConfig { max_iters: 0, ..cc.clone() };
    let sr2: Vec<_> = {
        let core = solve_lccsd_core(cs, &first_order);
        targets
            .iter()
            .map(|&v| {
                let val = solve_lccsd_valence(cs, &core, v, &first_order);
                StructureRadiation::from_blocks(&m1_ccsd_blocks(cs, &z, &core, &val, &val), mhz(v))
            })
            .collect()
    };

    let evaluate = |label: &str,
                    core: &LccsdCore,
                    solve: &dyn Fn(usize) -> LccsdValence|
     -> Result<Vec<CbsHyperfineMethod>> {
        ensure!(
            residual_converged(core.final_residual, cc.tol),
            "{label} core residual {:e} after {} iterations",
            core.final_residual,
            core.iterations
        );
        targets
            .iter()
            .zip(&references)
            .map(|(&v, (full_a, active_a))| {
                let val = solve(v);
                ensure!(
                    residual_converged(val.final_residual, cc.tol)
                        && val.norm_n_v.is_finite()
                        && val.norm_n_v > -1.0,
                    "{label} κ={} n={} residual {:e} after {} iterations, N_v={}",
                    cs.orbs[v].kappa,
                    cs.orbs[v].n,
                    val.final_residual,
                    val.iterations,
                    val.norm_n_v
                );
                let tensor = m1_ccsd_blocks(cs, &z, core, &val, &val);
                let fno_mhz = tensor.normalized * mhz(v);
                let cbs_mhz = fno_mhz
                    + (full_a.a_brueckner_rpa_znorm_mhz - active_a.a_brueckner_rpa_znorm_mhz);
                ensure!(cbs_mhz.is_finite(), "nonfinite {label} matrix element");
                let sr = StructureRadiation::from_blocks(&tensor, mhz(v) * tensor.norm_factor);
                Ok(CbsHyperfineMethod {
                    tensor,
                    fno_mhz,
                    cbs_mhz,
                    sr,
                    core_residual: core.final_residual,
                    valence_residual: val.final_residual,
                })
            })
            .collect()
    };
    let (sd, pt) = {
        let core = solve_lccsd_core(cs, cc);
        (
            evaluate("LCCSD", &core, &|v| solve_lccsd_valence(cs, &core, v, cc))?,
            evaluate("SDpT", &core, &|v| solve_sdpt_valence(cs, &core, v, cc))?,
        )
    };
    let nonlinear = {
        let core = solve_ccsd_core(cs, cc);
        evaluate("CCSD", &core.core, &|v| solve_ccsd_valence(cs, &core, v, cc))?
    };
    Ok(references
        .into_iter()
        .enumerate()
        .map(|(i, (full, active))| {
            let (kappa, ordinal) = states[i];
            CbsHyperfineLevel {
                kappa,
                ordinal,
                full,
                active,
                core_shells: cs.core_indices.len(),
                virtual_shells: cs.virt_indices.len(),
                sr_second_order: sr2[i],
                lccsd: sd[i].clone(),
                sdpt: pt[i].clone(),
                ccsd: nonlinear[i].clone(),
            }
        })
        .collect())
}
