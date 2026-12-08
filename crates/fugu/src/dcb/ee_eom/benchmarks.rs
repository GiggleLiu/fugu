//! Run the neutral clock spectrum on a specified active space, retaining every
//! computed odd-parity root and its radial one-particle–one-hole components.
//! Set FUGU_EE_Z to run a single atom, FUGU_EE_FNO for virtuals per κ,
//! FUGU_EE_L_MAX for the virtual angular cutoff, and FUGU_EE_SHELLS for the
//! number of occupied (n,l) shells correlated, counted from the least bound.
//! FUGU_EE_ROOTS sets the root count per sector. FUGU_EE_J selects one J
//! and FUGU_EE_ENERGIES_ONLY=1 omits the response solve for timing runs.
//! FUGU_EE_RESPONSE_ONLY=1 computes the static response without solving for excited roots.
//! FUGU_EE_TIMING=1 also measures one application of the sector Jacobian.
//! FUGU_EE_TRIPLES=1 evaluates both triples shifts for each reported root.
//! FUGU_EE_MP2_ONLY=1 selects the original ground-state-only FNO control.

use super::{build_neutral_fno_space, EeResponse, EeRightRoot, EeSector};
use crate::constants::HA_TO_CM;
use crate::dcb::all_order::{solve_ccsd_core, CoulombSpace, LccsdConfig};
use crate::dcb::dirac_fock::{DcbConfig, DiracFockAtom};
use crate::dcb::fno::{build_fno_coulomb_space_with_multipoles, FnoConfig};
use anyhow::{ensure, Result};
use serde_json::json;
use std::collections::BTreeMap;
use std::time::Instant;

const ATOMS: [(u32, u32); 8] =
    [(2, 4), (4, 9), (12, 24), (20, 40), (38, 88), (48, 114), (70, 174), (80, 200)];

fn setting(name: &str, fallback: usize) -> Result<usize> {
    match std::env::var(name) {
        Ok(raw) => Ok(raw.parse()?),
        Err(std::env::VarError::NotPresent) => Ok(fallback),
        Err(e) => Err(e.into()),
    }
}

/// Select whole nonrelativistic shells using degeneracy-weighted mean orbital
/// energies. The DF spectrum, occupied counts, and frozen mean field remain
/// those of the neutral N-electron reference.
fn select_outer_shells(df: &mut DiracFockAtom, count: usize) -> Vec<(usize, usize)> {
    let mut sums = BTreeMap::new();
    for o in &df.core_orbitals {
        let weight = 2.0 * o.kappa.unsigned_abs() as f64;
        let (energy, mult) = sums.entry((o.n, o.l)).or_insert((0.0, 0.0));
        *energy += weight * o.energy_au;
        *mult += weight;
    }
    let mut ordered: Vec<_> = sums.into_iter().map(|(nl, (e, g))| (nl, e / g)).collect();
    ordered.sort_by(|a, b| b.1.total_cmp(&a.1));
    let active: Vec<_> = ordered.into_iter().take(count).map(|p| p.0).collect();
    df.core_orbitals.retain(|o| active.contains(&(o.n, o.l)));
    active
}

#[test]
#[ignore = "live neutral EE-EOM-CCSD clock spectra and response; choose a basis with FUGU_EE_*"]
fn clock_spectra() -> Result<()> {
    clock_points(false)
}

#[test]
#[ignore = "live triples moments on the eight neutral clock atoms"]
fn clock_triples() -> Result<()> {
    clock_points(true)
}

fn clock_points(triples_default: bool) -> Result<()> {
    let only_z = setting("FUGU_EE_Z", 0)?;
    let n_fno = setting("FUGU_EE_FNO", if triples_default { 1 } else { 3 })?;
    let l_max = setting("FUGU_EE_L_MAX", if triples_default { 1 } else { 2 })?;
    let n_shells = setting("FUGU_EE_SHELLS", if triples_default { 2 } else { 4 })?;
    let root_count = setting("FUGU_EE_ROOTS", if triples_default { 2 } else { 5 })?;
    let only_j = setting("FUGU_EE_J", if triples_default { 1 } else { usize::MAX })?;
    let with_triples = setting("FUGU_EE_TRIPLES", usize::from(triples_default))? != 0;
    let energies_only = setting("FUGU_EE_ENERGIES_ONLY", 0)? != 0;
    let response_only = setting("FUGU_EE_RESPONSE_ONLY", 0)? != 0;
    let timing = setting("FUGU_EE_TIMING", 0)? != 0;
    let mp2_only = setting("FUGU_EE_MP2_ONLY", 0)? != 0;
    ensure!(!(energies_only && response_only), "select energies only or response only");
    ensure!(only_j <= 2 || only_j == usize::MAX);
    ensure!(n_fno >= 1 && l_max >= 1 && n_shells >= 1 && root_count >= 2);
    ensure!(only_z == 0 || ATOMS.iter().any(|&(z, _)| only_z == z as usize));
    for (z, a) in ATOMS {
        if only_z != 0 && only_z != z as usize {
            continue;
        }
        let start = Instant::now();
        let mut cfg = DcbConfig::standard(z, Some(a), 0);
        cfg.l_max = l_max.max(3);
        cfg.n_spans = 32;
        cfg.r_max = 26.0;
        let mut df = DiracFockAtom::solve(cfg);
        ensure!(df.scf_converged, "neutral DF did not converge at Z={z}");
        let active = select_outer_shells(&mut df, n_shells);
        if timing {
            eprintln!(
                "EE_DF {}",
                json!({"active":active,"elapsed_seconds":start.elapsed().as_secs_f64()})
            );
        }
        let l_occ = active.iter().map(|nl| nl.1).max().unwrap();
        let k_max = 2 * l_max.max(l_occ);
        let n_full = 24.max(n_fno);
        // Keep the full Coulomb multipoles of active f holes even in a small virtual space.
        let full_cfg = LccsdConfig {
            l_max,
            n_virt_per_kappa: n_full,
            k_max,
            kernel_rank_tol: 1.0e-12,
            max_iters: 160,
            tol: 1.0e-10,
            ..Default::default()
        };
        let full = CoulombSpace::build(&df, &full_cfg);
        let cs = if mp2_only {
            let control = FnoConfig {
                l_max,
                n_virt_keep_per_kappa: n_fno,
                core_weight: 1.0,
                valence_weight: 0.0,
                kernel_rank_tol: full_cfg.kernel_rank_tol,
                compute_fno_mp2_diagnostics: false,
                ..Default::default()
            };
            build_fno_coulomb_space_with_multipoles(&df, &full, &control, k_max).cs_fno
        } else {
            build_neutral_fno_space(&df, &full, &full_cfg, n_fno)
        };
        drop(full);
        if timing {
            eprintln!(
                "EE_FNO {}",
                json!({"n_occ":cs.core_indices.len(),"n_virt":cs.virt_indices.len(),"elapsed_seconds":start.elapsed().as_secs_f64()})
            );
        }
        let core = solve_ccsd_core(&cs, &full_cfg);
        eprintln!(
            "EE_SPACE {}",
            json!({"z":z,"a":a,"active":active,"l_max":l_max,"n_fno":n_fno,
            "mp2_only":mp2_only,"full_virtuals_per_kappa":n_full,"ccsd_residual":core.core.final_residual,
            "ccsd_iterations":core.core.iterations,"setup_seconds":start.elapsed().as_secs_f64()})
        );
        ensure!(
            core.core.final_residual <= full_cfg.tol,
            "CCSD residual {} at Z={z}",
            core.core.final_residual
        );
        let response = if energies_only { None } else { Some(EeResponse::new(&cs, &core)?) };
        for j in [1, 0, 2] {
            if response_only || (only_j != usize::MAX && j != only_j) {
                continue;
            }
            let other_sector;
            let sector = match response.as_ref() {
                Some(op) if j == 1 => op.dipole_sector(),
                Some(op) => {
                    other_sector = op.dipole_sector().with_symmetry(j, 1)?;
                    &other_sector
                }
                None => {
                    other_sector = EeSector::new(&cs, &core, j, 1)?;
                    &other_sector
                }
            };
            eprintln!(
                "EE_SECTOR {}",
                json!({"z":z,"j":j,"dimension":sector.dimension(),"elapsed_seconds":start.elapsed().as_secs_f64()})
            );
            if timing {
                let then = Instant::now();
                let mut probe: Vec<_> = (0..sector.dimension())
                    .map(|k| ((31 * (k % 127) + 11) % 127) as f64 - 63.0)
                    .collect();
                let norm = probe.iter().map(|x| x * x).sum::<f64>().sqrt();
                probe.iter_mut().for_each(|x| *x /= norm);
                let image = sector.apply(&probe, false);
                let norm = image.iter().map(|x| x * x).sum::<f64>().sqrt();
                ensure!(norm.is_finite());
                eprintln!(
                    "EE_APPLY {}",
                    json!({"j":j,"probe":"dense","image_norm":norm,"seconds":then.elapsed().as_secs_f64()})
                );
            }
            let nroots = root_count.min(sector.dimension());
            let print_root = |index: usize, r: &EeRightRoot, dipole: Option<f64>| {
                let mut components = sector.single_weights(r);
                components.sort_by(|a, b| b.2.total_cmp(&a.2));
                // The first semicanonical p spinor in each κ channel defines
                // the radial ns→np overlap used to track the clock levels.
                let valence_np_weight: f64 = components
                    .iter()
                    .filter_map(|&(h, p, w)| {
                        let hole = &cs.orbs[h];
                        let particle = &cs.orbs[p];
                        ((hole.n, hole.l) == active[0]
                            && hole.l == 0
                            && particle.l == 1
                            && cs.virt_by_kap[&particle.kappa][0] == p)
                            .then_some(w)
                    })
                    .sum();
                let weights: Vec<_> = components
                    .iter()
                    .map(|&(h, p, w)| {
                        let (h, p) = (&cs.orbs[h], &cs.orbs[p]);
                        json!({"hole":[h.n,h.kappa],"particle":[p.n,p.kappa],"weight":w})
                    })
                    .collect();
                eprintln!(
                    "EE_ROOT {}",
                    json!({"z":z,"j":j,"index":index,"omega_cm":r.omega*HA_TO_CM,
                    "singles_weight":r.singles_weight,"valence_np_weight":valence_np_weight,
                    "reduced_d_au":dipole,"components":weights})
                );
            };
            let dipole = response.as_ref().filter(|_| j == 1);
            if with_triples || dipole.is_some() {
                let roots = sector.solve(nroots, 1e-9)?;
                for (index, root) in roots.iter().enumerate() {
                    print_root(index, root, dipole.map(|op| op.transition(root)).transpose()?);
                }
                if with_triples {
                    for (index, root) in roots.iter().enumerate() {
                        let then = Instant::now();
                        let corr = sector.triples(root)?;
                        eprintln!(
                            "EE_TRIPLES {}",
                            json!({"z":z,"j":j,"index":index,"ccsd_cm":root.omega*HA_TO_CM,
                                "star_shift_cm":corr.delta_star*HA_TO_CM,
                                "ground_t3_shift_cm":corr.delta_t3*HA_TO_CM,
                                "star_cm":(root.omega+corr.delta_star)*HA_TO_CM,
                                "combined_cm":(root.omega+corr.delta_star+corr.delta_t3)*HA_TO_CM,
                                "excited_triples":corr.n_excited_triples,"ground_triples":corr.n_ground_triples,
                                "seconds":then.elapsed().as_secs_f64(),"elapsed_seconds":start.elapsed().as_secs_f64()})
                        );
                    }
                }
            } else {
                for (index, root) in sector.solve_right(nroots, 1e-9)?.iter().enumerate() {
                    print_root(index, root, None);
                }
            }
        }
        if let Some(response) = response {
            let alpha = response.polarizabilities()?;
            eprintln!(
                "EE_ALPHA {}",
                json!({"z":z,"alpha0_au":alpha.ccsd,"alpha_eom_au":alpha.eom,"elapsed_seconds":start.elapsed().as_secs_f64()})
            );
        }
        eprintln!("EE_DONE {}", json!({"z":z,"wall_seconds":start.elapsed().as_secs_f64()}));
    }
    Ok(())
}
