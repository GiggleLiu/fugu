//! Shared high-level four-component EA-EOM-CCSD hyperfine solver with protected
//! response FNOs, exact biorthogonal core-response adjoint (`EaMomentResponse`), and
//! relativistic Shabaev nuclear recoil.

use std::collections::BTreeMap;
use std::sync::Arc;

use anyhow::{ensure, Result};

use super::driver::{build_ea_fno_config, EA_CHANNELS};
use super::ea::{
    ea_moment_gradient, EaCoreFieldResponse, EaHRows, EaHamiltonian, EaMomentResponse,
};
use super::sector_2p2h::Sector;
use super::tensor::triangle;
use crate::constants::l_letter;
use crate::dcb::all_order::{
    residual_converged, solve_ccsd_core, solve_ccsd_valence, CoulombSpace, LccsdConfig,
};
use crate::dcb::breit::BreitMode;
use crate::dcb::bspline::{l_from_kappa, DiracSpinor};
use crate::dcb::dirac_fock::{DcbConfig, DiracFockAtom};
use crate::dcb::fno::build_fno_coulomb_space_with_multipoles;
use crate::dcb::hyperfine::{
    a_mhz, b_mhz, orbital_box_edge_weight, reduced_e2_hfs, reduced_e2_hfs_on_orbs, reduced_m1,
    reduced_m1_on_orbs, NuclearMagnetizationModel, UniformBall,
};
use crate::{Method, RecoilMode};

/// Upper bound on probability inside the outer 10% of the cavity for localized orbitals.
const MAX_LOCALIZED_EDGE_WEIGHT: f64 = 1.0e-3;

/// Configuration for [`compute_ea_hyperfine_table`].
#[derive(Debug, Clone)]
pub struct EaHyperfineConfig {
    pub df_cfg: DcbConfig,
    pub requested: (i32, usize),
    pub targets: Vec<(i32, usize)>,
    pub l_max: usize,
    pub n_fno: usize,
    pub n_virt_full_per_kappa: usize,
    pub core_min_energy_au: Option<f64>,
    pub spin: f64,
    pub mu_nm: f64,
    pub q_barn: Option<f64>,
}

/// Converged correlated hyperfine constants for one `(kappa, ordinal)` EA valence state.
#[derive(Debug, Clone)]
pub struct EaHyperfineEntry {
    pub methods: Vec<Method>,
    pub a_mhz: f64,
    pub a_fixed_mhz: f64,
    pub a_df_mhz: f64,
    pub b_mhz: Option<f64>,
    pub b_fixed_mhz: Option<f64>,
    pub b_df_mhz: Option<f64>,
    pub bohr_weisskopf_rel_shift: f64,
    pub box_edge_weight: f64,
}

fn localized_df_orbital(
    df: &DiracFockAtom,
    kappa: i32,
    ordinal: usize,
) -> Result<&DiracSpinor, String> {
    let occupied = df.core_orbitals.iter().filter(|o| o.kappa == kappa).count();
    let r_max = df.cfg.r_max;
    let l = l_from_kappa(kappa);
    let n = l + 1 + occupied + ordinal;
    let label = format!("{n}{}{}/2", l_letter(l), 2 * kappa.abs() - 1);
    let bare = df
        .spectrum
        .get(&kappa)
        .and_then(|orbitals| orbitals.get(occupied + ordinal))
        .ok_or_else(|| format!("{label} is absent from the {r_max} a0 radial box spectrum"))?;
    let edge = orbital_box_edge_weight(df, bare);
    if bare.energy_au >= 0.0 || !(0.0..=MAX_LOCALIZED_EDGE_WEIGHT).contains(&edge) {
        return Err(format!(
            "{label} outside the radial box range: the Dirac-Fock orbital must be bound and have at most \
             {MAX_LOCALIZED_EDGE_WEIGHT} probability in the outer 10% of the {r_max} a0 cavity \
             (energy {:.5} Ha, probability {edge:.3e})",
            bare.energy_au
        ));
    }
    Ok(bare)
}

/// Solve DF, protected-response FNOs, nonlinear CCSD, and relaxed EA-EOM-CCSD hyperfine
/// constants (magnetic dipole `A`, optional electric quadrupole `B`, DF baselines, and
/// finite-magnetization Bohr-Weisskopf shift) for every target in `cfg.targets`.
///
/// Uses a single shared rank-1 `EaMomentResponse` adjoint solve for both finite-magnetization
/// (`UniformBall`) and `Point` M1 evaluations, and keeps channel solves sequential to stay well
/// within host memory budgets.
pub fn compute_ea_hyperfine_table(
    cfg: &EaHyperfineConfig,
) -> Result<BTreeMap<i32, Result<EaHyperfineEntry, String>>, String> {
    let mut df_cfg = cfg.df_cfg.clone();
    if df_cfg.recoil_mode == RecoilMode::None {
        df_cfg.recoil_mode = RecoilMode::RelativisticShabaev;
        df_cfg.recoil_in_scf = true;
    }
    let df = DiracFockAtom::solve(df_cfg);
    if !df.scf_converged {
        return Err(format!(
            "four-component Dirac-Fock failed to converge (residual {:.3e})",
            df.scf_final_dv
        ));
    }
    let _bare = localized_df_orbital(&df, cfg.requested.0, cfg.requested.1)?;
    let ball = UniformBall::from_nuclear_model(&df.cfg.nuclear);
    let point = NuclearMagnetizationModel::Point;
    let quadrupole = UniformBall::quadrupole_from_nuclear_model(&df.cfg.nuclear);
    let q_active = cfg.q_barn.filter(|_| cfg.spin >= 1.0);

    let active_l = df
        .core_orbitals
        .iter()
        .filter(|o| cfg.core_min_energy_au.is_none_or(|min| o.energy_au >= min))
        .map(|o| o.l)
        .max()
        .unwrap_or(0);
    let (recoil_mode, recoil_mass_me) = df.correlated_recoil();
    let mut solver_cfg = LccsdConfig {
        l_max: cfg.l_max,
        k_max: 2 * cfg.l_max.max(active_l)
            + usize::from(df.correlated_breit_mode() != BreitMode::None),
        breit_mode: df.correlated_breit_mode(),
        recoil_mode,
        recoil_mass_me,
        n_virt_per_kappa: cfg.n_virt_full_per_kappa.max(cfg.n_fno + 2),
        core_min_energy_au: cfg.core_min_energy_au,
        kernel_rank_tol: 1e-12,
        max_iters: 160,
        tol: 1e-10,
        ..Default::default()
    };
    let full = CoulombSpace::build(&df, &solver_cfg);

    // Freeze the lowest canonical valence orbitals across EA channels alongside requested excited
    // targets so core-valence relaxation is never degraded for ordinal >= 1.
    let mut frozen_by_kap: BTreeMap<i32, usize> = BTreeMap::new();
    for k in EA_CHANNELS {
        if full.virt_by_kap.get(&k).is_some_and(|orbs| !orbs.is_empty()) {
            frozen_by_kap.insert(k, 1);
        }
    }
    let targets_in_space: Vec<(i32, usize)> = cfg
        .targets
        .iter()
        .copied()
        .filter(|&(k, ord)| full.virt_by_kap.get(&k).is_some_and(|orbs| ord < orbs.len()))
        .collect();
    for &(k, ord) in &targets_in_space {
        let entry = frozen_by_kap.entry(k).or_insert(0);
        if ord + 1 > *entry {
            *entry = ord + 1;
        }
    }
    // Keep at least 2 secondary NOs on s/p/d while keeping f/g pyramid caps strict.
    let mut min_secondary_by_l = BTreeMap::new();
    for l in 0..=2.min(cfg.l_max) {
        min_secondary_by_l.insert(l, 2);
    }
    for l in 3..=cfg.l_max {
        min_secondary_by_l.insert(l, 0);
    }
    let fno = build_ea_fno_config(
        &df,
        &full,
        &targets_in_space,
        &frozen_by_kap,
        cfg.l_max,
        cfg.n_fno,
        cfg.core_min_energy_au,
        solver_cfg.kernel_rank_tol,
        min_secondary_by_l,
    );
    let cs = build_fno_coulomb_space_with_multipoles(&df, &full, &fno, solver_cfg.k_max).cs_fno;
    drop(full);
    solver_cfg.n_virt_per_kappa = cfg.n_fno;
    let cc = solve_ccsd_core(&cs, &solver_cfg);
    if !cc.is_converged() {
        return Err(format!(
            "CCSD core failed to converge (residual {:.3e})",
            cc.core.final_residual
        ));
    }

    let base = EaHamiltonian::new(&cs, &cc, cfg.requested.0).map_err(|e| e.to_string())?;
    let scalar = Sector::build(base.hbar.clone(), 0, 0);
    let sec1 = Sector::build(base.hbar.clone(), 1, 0);
    let sec2 = q_active.map(|_| Sector::build(base.hbar.clone(), 2, 0));
    let vertices = Arc::new(EaHRows::new(&base.hbar));
    let m1_ball = reduced_m1_on_orbs(&df, &cs.orbs, ball);
    let m1_point = reduced_m1_on_orbs(&df, &cs.orbs, point);
    let e2_hfs = q_active.map(|q| (q, reduced_e2_hfs_on_orbs(&df, &cs.orbs, quadrupole)));

    let use_forward = cfg.targets.len() >= 2;
    let needs_e2 = q_active.is_some()
        && cfg.targets.iter().any(|&(k, _)| crate::dcb::bspline::j_from_kappa(k) >= 1.0);
    let forward_fields = if use_forward {
        let fb = EaCoreFieldResponse::new(&scalar, &sec1, &m1_ball).map_err(|e| e.to_string())?;
        let fp = EaCoreFieldResponse::new(&scalar, &sec1, &m1_point).map_err(|e| e.to_string())?;
        let fe = if needs_e2 {
            let (_, mat) = e2_hfs.as_ref().unwrap();
            let s2 = sec2.as_ref().unwrap();
            Some(EaCoreFieldResponse::new(&scalar, s2, mat).map_err(|e| e.to_string())?)
        } else {
            None
        };
        Some((fb, fp, fe))
    } else {
        None
    };

    let mut out = BTreeMap::new();
    for &(k, ord) in &cfg.targets {
        let entry = (|| -> Result<EaHyperfineEntry> {
            let bare = localized_df_orbital(&df, k, ord).map_err(anyhow::Error::msg)?;
            let v_idx = cs.virt_by_kap.get(&k).and_then(|orbs| orbs.get(ord)).copied().ok_or_else(
                || {
                    anyhow::anyhow!(
                        "EA orbital kappa={k}, ordinal={ord} is absent from the FNO basis"
                    )
                },
            )?;
            let other_sector;
            let sector = if k == cfg.requested.0 {
                &base
            } else {
                other_sector = base.with_symmetry(k)?;
                &other_sector
            };
            let valence = solve_ccsd_valence(&cs, &cc, v_idx, &solver_cfg);
            ensure!(
                residual_converged(valence.final_residual, solver_cfg.tol),
                "EA kappa={k}, ordinal={ord} failed to converge (residual {:.3e})",
                valence.final_residual
            );
            let root = sector.root(&valence)?;
            ensure!(
                root.energy < 0.0,
                "EA root kappa={k}, ordinal={ord} is unbound (energy {:.5} Ha)",
                root.energy
            );
            let j = bare.j;
            // Reuse forward core-field solutions across multi-target runs; for a single target,
            // one rank-1 adjoint solve serves both `UniformBall` and `Point`.
            let (m1_ball_fixed, m1_ball_rel, m1_point_rel) = if triangle(j, j, 1.0) {
                if let Some((fb, fp, _)) = &forward_fields {
                    let g1 = ea_moment_gradient(sector, &root, &sec1, vertices.clone(), None);
                    let (bf, br) =
                        fb.evaluate_with_gradient(sector, &root, &scalar, &m1_ball, &g1, None)?;
                    let (_, pr) =
                        fp.evaluate_with_gradient(sector, &root, &scalar, &m1_point, &g1, None)?;
                    (bf, br, pr)
                } else {
                    let r1 =
                        EaMomentResponse::new(sector, &root, &sec1, &scalar, vertices.clone())?;
                    let (bf, br) = r1.evaluate(&m1_ball)?;
                    let (_, pr) = r1.evaluate(&m1_point)?;
                    (bf, br, pr)
                }
            } else {
                (0.0, 0.0, 0.0)
            };
            let a = a_mhz(m1_ball_rel, j, cfg.spin, cfg.mu_nm);
            let a_fixed = a_mhz(m1_ball_fixed, j, cfg.spin, cfg.mu_nm);
            let a_point = a_mhz(m1_point_rel, j, cfg.spin, cfg.mu_nm);
            let a_df = a_mhz(reduced_m1(&df, bare, bare, ball), j, cfg.spin, cfg.mu_nm);
            let (b, b_fixed, b_df) = match (e2_hfs.as_ref(), sec2.as_ref()) {
                (Some((q, mat)), Some(s2)) if j >= 1.0 && triangle(j, j, 2.0) => {
                    let (bf, br) = if let Some((_, _, Some(fe))) = &forward_fields {
                        let g2 = ea_moment_gradient(sector, &root, s2, vertices.clone(), None);
                        fe.evaluate_with_gradient(sector, &root, &scalar, mat, &g2, None)?
                    } else {
                        let r2 =
                            EaMomentResponse::new(sector, &root, s2, &scalar, vertices.clone())?;
                        r2.evaluate(mat)?
                    };
                    (
                        Some(b_mhz(j, *q, br)),
                        Some(b_mhz(j, *q, bf)),
                        Some(b_mhz(j, *q, reduced_e2_hfs(&df, bare, bare, quadrupole))),
                    )
                }
                _ => (None, None, None),
            };
            let edge = orbital_box_edge_weight(&df, bare);
            let shift = if a_point != 0.0 { (a - a_point) / a_point } else { 0.0 };
            ensure!(
                [a, a_fixed, a_df, a_point, shift, edge]
                    .into_iter()
                    .chain(b)
                    .chain(b_fixed)
                    .chain(b_df)
                    .all(f64::is_finite),
                "nonphysical four-component hyperfine result"
            );
            Ok(EaHyperfineEntry {
                methods: vec![Method::EaEomCcsd, Method::EaCcsdResponse],
                a_mhz: a,
                a_fixed_mhz: a_fixed,
                a_df_mhz: a_df,
                b_mhz: b,
                b_fixed_mhz: b_fixed,
                b_df_mhz: b_df,
                bohr_weisskopf_rel_shift: shift,
                box_edge_weight: edge,
            })
        })();
        out.insert(k, entry.map_err(|e| e.to_string()));
    }
    Ok(out)
}
