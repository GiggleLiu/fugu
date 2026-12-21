//! Replace the finite-space core-hole correlation potential by the IP-EOM-CCSD
//! removal energy in the same space. All returned orbital energies are signed.

use std::collections::BTreeMap;

use super::solve_ip_eom_ccsd;
use crate::dcb::all_order::{
    outer_core_cutoff_from_energies, residual_converged, solve_ccsd_core, CoulombSpace, LccsdConfig,
};
use crate::dcb::dirac_fock::DiracFockAtom;
use crate::dcb::fno::{build_fno_coulomb_space_with_multipoles, FnoConfig};
use crate::dcb::sigma_inf::{SigmaInfConfig, SigmaInfEngine};

/// Size of the shared nonlinear CCSD and IP-EOM space.
#[derive(Debug, Clone)]
pub struct CbsIpHoleConfig {
    /// Maximum virtual angular momentum.
    pub l_ip: usize,
    /// Maximum number of virtual orbitals per Dirac channel.
    pub n_virt_ip: usize,
    /// Number of least-bound occupied subshells retained. Zero includes the full active core.
    pub max_outer_shells: usize,
    /// Use semicanonical natural orbitals of the closed-core MP2 virtual density.
    pub use_fno: bool,
    pub max_cc_iters: usize,
    pub cc_tol: f64,
}

impl Default for CbsIpHoleConfig {
    fn default() -> Self {
        Self {
            l_ip: 4,
            n_virt_ip: 12,
            max_outer_shells: 5,
            use_fno: true,
            max_cc_iters: 60,
            cc_tol: 1e-7,
        }
    }
}

/// Signed quasihole orbital energies and their finite-space CCSD replacement.
#[derive(Debug, Clone)]
pub struct CbsIpHoleState {
    pub e_df_au: f64,
    /// Positive energy to remove the target electron in the smaller space.
    pub omega_ip_au: f64,
    pub e_sigma_full_au: f64,
    pub e_sigma_ip_au: f64,
    pub e_hole_cbs_au: f64,
    /// Squared overlap of the selected right IP eigenvector with the specified hole.
    pub target_weight: f64,
    pub ip_residual_au: f64,
    pub cc_residual: f64,
    pub n_core_subshells: usize,
    pub n_virtual_subshells: usize,
}

/// Retain the lowest virtual orbitals per channel of the supplied engine, including
/// its core freeze. A caller may have built that engine from an explicit orbital list.
fn canonical_subset(df: &DiracFockAtom, cs: &CoulombSpace, cfg: &LccsdConfig) -> CoulombSpace {
    let mut orbs = Vec::new();
    let mut core = Vec::new();
    let mut virt = Vec::new();
    let mut core_by_kap = BTreeMap::<_, Vec<_>>::new();
    let mut virt_by_kap = BTreeMap::<_, Vec<_>>::new();
    for &id in &cs.core_indices {
        let o = &cs.orbs[id];
        if cfg.core_min_energy_au.is_some_and(|emin| o.energy_au < emin) {
            continue;
        }
        let mut o = o.clone();
        o.idx = orbs.len();
        core.push(o.idx);
        core_by_kap.entry(o.kappa).or_default().push(o.idx);
        orbs.push(o);
    }
    for ids in cs.virt_by_kap.values() {
        for &id in ids.iter().take(cfg.n_virt_per_kappa) {
            let o = &cs.orbs[id];
            if o.l <= cfg.l_max {
                let mut o = o.clone();
                o.idx = orbs.len();
                virt.push(o.idx);
                virt_by_kap.entry(o.kappa).or_default().push(o.idx);
                orbs.push(o);
            }
        }
    }
    CoulombSpace::build_from_parts(
        df,
        orbs,
        core,
        virt,
        core_by_kap,
        virt_by_kap,
        cfg.k_max,
        cfg.kernel_rank_tol,
        cs.breit_mode(),
        cs.recoil_mode(),
        cs.recoil_mass_me(),
    )
}

/// Compute `-omega_IP(small) + e_hole_Sigma(full) - e_hole_Sigma(small)`.
/// Indices in both `core_ids` and the result refer to `eng_full.cs.orbs`. All requested
/// holes share one closed-core CCSD solution. Both small-space terms use identical
/// occupied and virtual spinors, including any FNO rotations.
pub fn solve_cbs_ip_ccsd_core_holes(
    df: &DiracFockAtom,
    eng_full: &SigmaInfEngine,
    core_ids: &[usize],
    cfg: &CbsIpHoleConfig,
) -> Result<BTreeMap<usize, CbsIpHoleState>, String> {
    solve_with_full_holes(df, eng_full, core_ids, cfg, None)
}

fn solve_with_full_holes(
    df: &DiracFockAtom,
    eng_full: &SigmaInfEngine,
    core_ids: &[usize],
    cfg: &CbsIpHoleConfig,
    full_holes: Option<&BTreeMap<usize, f64>>,
) -> Result<BTreeMap<usize, CbsIpHoleState>, String> {
    if core_ids.is_empty() {
        return Ok(BTreeMap::new());
    }
    if !df.scf_converged {
        return Err(format!(
            "IP-CCSD requires a converged closed-shell DF reference (residual {:e})",
            df.scf_final_dv
        ));
    }
    if cfg.n_virt_ip == 0
        || cfg.n_virt_ip > eng_full.cfg.n_virt_per_kappa
        || cfg.l_ip > eng_full.cfg.l_max
    {
        return Err(format!(
            "invalid IP virtual cutoffs l={}, n={} for full l={}, n={}",
            cfg.l_ip, cfg.n_virt_ip, eng_full.cfg.l_max, eng_full.cfg.n_virt_per_kappa
        ));
    }
    if cfg.max_cc_iters == 0 || !cfg.cc_tol.is_finite() || cfg.cc_tol <= 0.0 {
        return Err(
            "IP-CCSD requires positive CC iteration count and finite positive tolerance".into()
        );
    }
    let cs_full = &eng_full.cs;
    let core_cut = outer_core_cutoff_from_energies(
        cs_full.core_indices.iter().map(|&c| cs_full.orbs[c].energy_au),
        cfg.max_outer_shells,
    );
    for &id in core_ids {
        if !eng_full.cs.core_indices.contains(&id) {
            return Err(format!("IP target {id} is not occupied in the full correlation space"));
        }
        let o = &eng_full.cs.orbs[id];
        if core_cut.is_some_and(|emin| o.energy_au < emin) {
            return Err(format!(
                "IP target n={} kappa={} is frozen with max_outer_shells={}",
                o.n, o.kappa, cfg.max_outer_shells
            ));
        }
    }
    let cc_cfg = LccsdConfig {
        l_max: cfg.l_ip,
        n_virt_per_kappa: cfg.n_virt_ip,
        k_max: cs_full.max_coulomb_multipole(),
        breit_mode: cs_full.breit_mode(),
        recoil_mode: cs_full.recoil_mode(),
        recoil_mass_me: cs_full.recoil_mass_me(),
        kernel_rank_tol: eng_full.cfg.kernel_rank_tol,
        core_min_energy_au: core_cut,
        max_iters: cfg.max_cc_iters,
        tol: cfg.cc_tol,
        ..Default::default()
    };
    let cs = if cfg.use_fno {
        let fc = FnoConfig {
            l_max: cfg.l_ip,
            n_virt_keep_per_kappa: cfg.n_virt_ip,
            core_min_energy_au: core_cut,
            kernel_rank_tol: cc_cfg.kernel_rank_tol,
            core_weight: 1.0,
            valence_weight: 0.0,
            compute_fno_mp2_diagnostics: false,
            ..Default::default()
        };
        build_fno_coulomb_space_with_multipoles(df, cs_full, &fc, cc_cfg.k_max).cs_fno
    } else {
        canonical_subset(df, &eng_full.cs, &cc_cfg)
    };
    let n_core = cs.core_indices.len();
    let n_virt = cs.virt_indices.len();
    if n_virt == 0 {
        return Err("IP space contains no virtual orbitals".into());
    }
    let targets: BTreeMap<_, _> = core_ids
        .iter()
        .map(|&full_id| {
            let o = &eng_full.cs.orbs[full_id];
            let small_id = cs
                .core_indices
                .iter()
                .copied()
                .find(|&c| cs.orbs[c].kappa == o.kappa && cs.orbs[c].n == o.n)
                .ok_or_else(|| format!("missing IP target n={} kappa={}", o.n, o.kappa))?;
            Ok((full_id, small_id))
        })
        .collect::<Result<_, String>>()?;

    let cc = solve_ccsd_core(&cs, &cc_cfg);
    let cc_residual = cc.core.final_residual;
    if !cc.e_corr_core_au.is_finite() || !residual_converged(cc_residual, cc_cfg.tol) {
        return Err(format!(
            "IP closed-core CCSD failed to converge after {} iterations (residual {cc_residual:e})",
            cc.core.iterations
        ));
    }
    let ip_roots: BTreeMap<_, _> = targets
        .iter()
        .map(|(&id, &c)| {
            let root = solve_ip_eom_ccsd(&cs, &cc, c)?;
            if !root.omega_au.is_finite() || root.omega_au <= 0.0 || !root.residual_au.is_finite() {
                return Err(format!(
                    "invalid IP root for core {id}: omega={}, residual={}",
                    root.omega_au, root.residual_au
                ));
            }
            Ok((id, root))
        })
        .collect::<Result<_, String>>()?;
    drop(cc);

    let small_eng = SigmaInfEngine::build_from_cs(
        df,
        cs,
        SigmaInfConfig {
            l_max: cfg.l_ip,
            n_virt_per_kappa: cfg.n_virt_ip,
            core_min_energy_au: core_cut,
            ..eng_full.cfg.clone()
        },
    );
    let small_sigma =
        small_eng.try_solve_core_hole_energies(&targets.values().copied().collect::<Vec<_>>())?;
    drop(small_eng);
    let full_sigma;
    let full = match full_holes {
        Some(full) => full,
        None => {
            full_sigma = eng_full.try_solve_core_hole_energies(core_ids)?;
            &full_sigma
        }
    };
    let mut states = BTreeMap::new();
    for (id, c) in targets {
        let ip = &ip_roots[&id];
        let e_sigma_full_au = full[&id];
        let e_sigma_ip_au = small_sigma[&c];
        let e_hole_cbs_au = -ip.omega_au + (e_sigma_full_au - e_sigma_ip_au);
        if [e_sigma_full_au, e_sigma_ip_au, e_hole_cbs_au]
            .iter()
            .any(|e| !e.is_finite() || *e >= 0.0)
        {
            return Err(format!(
                "invalid CBS-IP energy for core {id}: Sigma(full)={e_sigma_full_au}, Sigma(IP)={e_sigma_ip_au}, CBS={e_hole_cbs_au}"
            ));
        }
        states.insert(
            id,
            CbsIpHoleState {
                e_df_au: eng_full.cs.orbs[id].energy_au,
                omega_ip_au: ip.omega_au,
                e_sigma_full_au,
                e_sigma_ip_au,
                e_hole_cbs_au,
                target_weight: ip.target_weight,
                ip_residual_au: ip.residual_au,
                cc_residual,
                n_core_subshells: n_core,
                n_virtual_subshells: n_virt,
            },
        );
    }
    Ok(states)
}

#[cfg(test)]
#[path = "../../unit_tests/dcb/ip_ccsd/composite.rs"]
mod tests;
