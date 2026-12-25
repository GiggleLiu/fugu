//! Two-point partial-wave extrapolation on a shared Dirac–Fock reference.

use super::{
    cbs_partial_wave_weight, ea_label, ea_root, CcConfig, CcReport, CcSectorKind, CcStateReport,
    CcsdCore, CoreHoleMp2CbsRemainder, CoreTriples, CoulombSpace, DeaHamiltonian, EaHamiltonian,
    EeSector, IpHoleSelfEnergy, LccsdConfig, PropertiesLimits, DEA_SECTORS, EA_CHANNELS,
    EE_SECTORS, HA_TO_CM,
};
use crate::dcb::all_order::{residual_converged, solve_ccsd_valence};
use crate::dcb::cc::basis::Single;
use crate::dcb::cc::dea::{DeaHoleContext, DeaPair, DeaRoot};
use crate::dcb::cc::sdt::{solve_ccsdt_core_from_ccsd, EaSdtHamiltonian};
use crate::dcb::cc::tensor::{pair_norm, phase};
use crate::dcb::cc::EeRoot;
use crate::dcb::dirac_fock::DiracFockAtom;
use crate::Method;
use anyhow::{Context, Result};
use std::collections::BTreeMap;
use std::sync::Arc;

type Energy = (f64, Option<f64>);

struct EeGroup {
    singles: Vec<Single>,
    roots: Vec<(Energy, Vec<f64>)>,
}

struct VirtualSpinor {
    index: usize,
    kappa: i32,
    p: Vec<f64>,
    q: Vec<f64>,
}

struct DeaGroup {
    pairs: Vec<DeaPair>,
    j_orbs: Vec<f64>,
    roots: Vec<(f64, Vec<f64>)>,
}

enum States {
    Ea {
        states: BTreeMap<String, Energy>,
        is_sdt: bool,
    },
    Ee {
        core: Vec<(usize, usize, i32)>,
        virtuals: Vec<VirtualSpinor>,
        groups: BTreeMap<(usize, u8), EeGroup>,
    },
    Dea {
        virtuals: Vec<VirtualSpinor>,
        groups: BTreeMap<(usize, u8), DeaGroup>,
    },
}

pub(super) struct LowRung {
    core_corr_au: f64,
    states: States,
}

type DeaSolvedGroup =
    ((usize, u8), Vec<DeaPair>, Vec<crate::dcb::cc::dea::hamiltonian::DeaRightRoot>);

impl LowRung {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn solve(
        cfg: &CcConfig,
        kind: CcSectorKind,
        _df: &DiracFockAtom,
        cs: &CoulombSpace,
        cc: &CcsdCore,
        solver: &LccsdConfig,
        dea_cbs_rem: Option<&CoreHoleMp2CbsRemainder>,
        limits: PropertiesLimits<'_>,
    ) -> Result<Self> {
        let mut core_corr_au = cc.e_corr_core_au;
        let states = match kind {
            CcSectorKind::OneValenceEa if cfg.include_triples => {
                limits.check("cbs_low_ea_ccsdt")?;
                let ccsdt = solve_ccsdt_core_from_ccsd(cs, cc, solver, cfg.triples_core_nl)?;
                anyhow::ensure!(
                    ccsdt.is_converged(),
                    "CBS low-rung CCSDT residual {:e}",
                    ccsdt.final_residual
                );
                core_corr_au = ccsdt.e_corr_core_au;
                let base = EaSdtHamiltonian::new(&ccsdt, cs, -1)?;
                let mut states = BTreeMap::new();
                for kappa in EA_CHANNELS {
                    limits.check("cbs_low_ea_sdt")?;
                    let Some(i) = cs.lowest_valence_idx(kappa) else { continue };
                    let sector = base.with_symmetry(kappa, &ccsdt.active)?;
                    let sd_seed = ea_root(&sector.ea_sd, &ccsdt.ccsd, i, solver)?;
                    let mut solved = sector.solve(1, 1e-9, &[sd_seed])?;
                    let Some(root) = solved.pop() else { continue };
                    if root.energy < 0.0 {
                        states.insert(ea_label(&cs.orbs[i]), (-root.energy, None));
                    }
                }
                if cfg.l_max > 3 {
                    for kappa in super::EA_F_CHANNELS {
                        limits.check("cbs_low_ea_sdt")?;
                        let sector = base.with_symmetry(kappa, &ccsdt.active)?;
                        if sector.dimension() == 0 {
                            continue;
                        }
                        let mut sd_solved = sector.ea_sd.solve(1, 1e-9)?;
                        let Some(sd_seed) = sd_solved.pop() else { continue };
                        let mut solved = sector.solve(1, 1e-9, &[sd_seed])?;
                        let Some(root) = solved.pop() else { continue };
                        if root.energy < 0.0 {
                            let label = sector.dominant_label(&root);
                            states.insert(label, (-root.energy, None));
                        }
                    }
                }
                States::Ea { states, is_sdt: true }
            }
            CcSectorKind::OneValenceEa => {
                let mut states = BTreeMap::new();
                for kappa in EA_CHANNELS {
                    limits.check("cbs_low_ea")?;
                    let Some(i) = cs.lowest_valence_idx(kappa) else { continue };
                    let val = solve_ccsd_valence(cs, cc, i, solver);
                    anyhow::ensure!(
                        residual_converged(val.final_residual, solver.tol),
                        "CBS low-rung EA kappa={kappa} residual {:e}",
                        val.final_residual
                    );
                    let energy = cs.orbs[i].energy_au + val.delta_e_au;
                    if energy < 0.0 {
                        states.insert(ea_label(&cs.orbs[i]), (-energy, None));
                    }
                }
                if cfg.l_max > 3 {
                    let base = EaHamiltonian::new(cs, cc, -1)?;
                    base.hbar.ladders.prepare_virtual_matrices();
                    for kappa in super::EA_F_CHANNELS {
                        limits.check("cbs_low_ea")?;
                        let sector = base.with_symmetry(kappa)?;
                        if sector.dimension() == 0 {
                            continue;
                        }
                        let mut solved = sector.solve_right(1, 1e-9)?;
                        let Some(root) = solved.pop() else { continue };
                        if root.energy < 0.0 {
                            let label =
                                sector.dominant_label_with_weight(root.singles_weight, &root.right);
                            states.insert(label, (-root.energy, None));
                        }
                    }
                }
                States::Ea { states, is_sdt: false }
            }
            CcSectorKind::ClosedShellEe => {
                let base = EeSector::new(cs, cc, 1, 1)?;
                let triples = cfg
                    .include_triples
                    .then(|| CoreTriples::new(base.inner.hbar.clone()))
                    .transpose()?;
                let mut groups = BTreeMap::new();
                for (j, parity, count) in EE_SECTORS {
                    limits.check("cbs_low_ee")?;
                    let sector = base.with_symmetry(j, parity)?;
                    let n = count.min(sector.dimension());
                    if n == 0 {
                        continue;
                    }
                    let singles = sector.inner.basis.singles.clone();
                    let mut roots = Vec::with_capacity(n);
                    for root in sector
                        .solve(n, 1e-9)
                        .with_context(|| format!("CBS low-rung EE J={j}, parity={parity}"))?
                    {
                        let shift = triples
                            .as_ref()
                            .map(|core| {
                                limits.check("cbs_low_ee_triples")?;
                                sector.triples_with_core(&root, core).map(|t| t.total)
                            })
                            .transpose()?;
                        roots.push(((root.omega, shift), root.right[..singles.len()].to_vec()));
                    }
                    groups.insert((j, parity), EeGroup { singles, roots });
                }
                let core =
                    cs.core_indices.iter().map(|&i| (i, cs.orbs[i].n, cs.orbs[i].kappa)).collect();
                let virtuals = cs
                    .virt_indices
                    .iter()
                    .map(|&a| {
                        let orb = &cs.orbs[a];
                        VirtualSpinor {
                            index: a,
                            kappa: orb.kappa,
                            p: orb.p.clone(),
                            q: orb.q.clone(),
                        }
                    })
                    .collect();
                States::Ee { core, virtuals, groups }
            }
            CcSectorKind::TwoValenceDea => {
                limits.check("cbs_low_dea_hole_response")?;
                let ip_tables =
                    Arc::new(IpHoleSelfEnergy::build_all_with_triples_checked(cs, cc, &|| {
                        limits.check("cbs_low_dea_hole_response")
                    })?);
                let mut first_sector: Option<DeaHamiltonian<'_>> = None;
                let mut threshold: Option<f64> = None;
                let mut shared_ctx: Option<Arc<DeaHoleContext>> = None;
                let mut solved_groups: Vec<DeaSolvedGroup> = Vec::new();
                let mut e0 = f64::INFINITY;
                for (j, parity, count) in DEA_SECTORS {
                    limits.check("cbs_low_dea")?;
                    let mut sector = match &first_sector {
                        None => DeaHamiltonian::new(cs, cc, j, parity)?,
                        Some(first) => first.with_symmetry(j, parity)?,
                    };
                    let thr = match threshold {
                        Some(v) => v,
                        None => {
                            let v = sector.first_ionization_threshold()?;
                            threshold = Some(v);
                            v
                        }
                    };
                    let ctx = shared_ctx
                        .get_or_insert_with(|| {
                            Arc::new(DeaHoleContext::with_triples_ref_omega(
                                ip_tables.clone(),
                                dea_cbs_rem.cloned().map(Arc::new),
                                thr,
                            ))
                        })
                        .clone();
                    sector.set_hole_context(ctx, thr)?;
                    let n = count.min(sector.dimension());
                    if n == 0 {
                        if first_sector.is_none() {
                            sector.release_action_plans();
                            first_sector = Some(sector);
                        }
                        continue;
                    }
                    let right = sector
                        .solve_right(n, 1e-6)
                        .with_context(|| format!("CBS low-rung DEA J={j}, parity={parity}"))?;
                    let bound_indices: Vec<usize> = right
                        .iter()
                        .enumerate()
                        .filter(|(_, root)| root.energy < thr + 0.02)
                        .map(|(idx, _)| idx)
                        .collect();
                    let bound_roots: Vec<_> = if bound_indices.is_empty() {
                        Vec::new()
                    } else {
                        sector
                            .solve_right_roots_consistent(&bound_indices, &right, 1e-8)
                            .with_context(|| {
                                format!("CBS low-rung DEA(4p2h) J={j}, parity={parity}")
                            })?
                            .into_iter()
                            .filter(|root| root.energy < thr)
                            .collect()
                    };
                    for root in &bound_roots {
                        e0 = e0.min(root.energy);
                    }
                    let pairs = sector.pairs.clone();
                    if first_sector.is_none() {
                        sector.release_action_plans();
                        first_sector = Some(sector);
                    }
                    if !bound_roots.is_empty() {
                        solved_groups.push(((j, parity), pairs, bound_roots));
                    }
                }
                let j_orbs: Vec<f64> = cs.orbs.iter().map(|o| o.j).collect();
                let mut groups = BTreeMap::new();
                for ((j, parity), pairs, bound_roots) in solved_groups {
                    let np = pairs.len();
                    let roots = bound_roots
                        .into_iter()
                        .map(|r| ((r.energy - e0).max(0.0), r.right[..np].to_vec()))
                        .collect();
                    groups.insert((j, parity), DeaGroup { pairs, j_orbs: j_orbs.clone(), roots });
                }
                let virtuals = cs
                    .virt_indices
                    .iter()
                    .map(|&a| {
                        let orb = &cs.orbs[a];
                        VirtualSpinor {
                            index: a,
                            kappa: orb.kappa,
                            p: orb.p.clone(),
                            q: orb.q.clone(),
                        }
                    })
                    .collect();
                States::Dea { virtuals, groups }
            }
        };
        Ok(Self { core_corr_au, states })
    }

    pub(super) fn apply(self, report: &mut CcReport) {
        let pair = (report.l_max - 1, report.l_max);
        let w = cbs_partial_wave_weight(pair.0, pair.1);
        report.cbs_l_pair = Some(pair);
        report.core_corr_cbs_au =
            Some(report.core_corr_au + w * (report.core_corr_au - self.core_corr_au));
        let core_method = if matches!(self.states, States::Ea { is_sdt: true, .. }) {
            Method::Ccsdt
        } else {
            Method::Ccsd
        };
        report
            .field_methods
            .insert("core_corr_cbs_au".into(), vec![core_method, Method::CbsExtrapolation]);
        match self.states {
            States::Ea { states: energies, is_sdt } => {
                let ea_method = if is_sdt { Method::EaEomCcsdt } else { Method::EaEomCcsd };
                let triples_method =
                    if is_sdt { Method::EaEomCcsdt } else { Method::EaEomCcsdTriples };
                for state in &mut report.states {
                    if let Some(&low) = energies.get(&state.label) {
                        extrapolate(state, low, w, ea_method, triples_method);
                    }
                }
            }
            States::Ee { .. } => {
                if let Some(ground) = report.states.first_mut() {
                    if ground.label == "1S0" {
                        extrapolate(ground, (0., None), w, Method::Ccsd, Method::EeEomCcsdTriples);
                    }
                }
            }
            States::Dea { .. } => {}
        }
    }

    pub(super) fn dea_matching(
        &self,
        cs: &CoulombSpace,
        weights: &[f64],
        l_max: usize,
    ) -> DeaMatching<'_> {
        let States::Dea { virtuals, groups } = &self.states else {
            unreachable!("DEA pair overlap requires a DEA low rung");
        };
        let mut radial = BTreeMap::new();
        for left in virtuals {
            for &b in &cs.virt_indices {
                let right = &cs.orbs[b];
                if left.kappa == right.kappa {
                    let overlap = (0..weights.len())
                        .map(|r| weights[r] * (left.p[r] * right.p[r] + left.q[r] * right.q[r]))
                        .sum::<f64>();
                    radial.insert((left.index, b), overlap);
                }
            }
        }
        DeaMatching { radial, groups, weight: cbs_partial_wave_weight(l_max - 1, l_max) }
    }

    pub(super) fn ee_matching(
        &self,
        cs: &CoulombSpace,
        weights: &[f64],
        l_max: usize,
    ) -> EeMatching<'_> {
        let States::Ee { core, virtuals, groups } = &self.states else {
            unreachable!("EE singles overlap requires an EE low rung");
        };
        let core_hi = core
            .iter()
            .filter_map(|&(i, n, kappa)| {
                cs.core_indices
                    .iter()
                    .find(|&&j| (cs.orbs[j].n, cs.orbs[j].kappa) == (n, kappa))
                    .map(|&j| (i, j))
            })
            .collect();
        let mut radial = BTreeMap::new();
        for left in virtuals {
            for &b in &cs.virt_indices {
                let right = &cs.orbs[b];
                if left.kappa == right.kappa {
                    let overlap = (0..weights.len())
                        .map(|r| weights[r] * (left.p[r] * right.p[r] + left.q[r] * right.q[r]))
                        .sum::<f64>();
                    radial.insert((left.index, b), overlap);
                }
            }
        }
        EeMatching { core_hi, radial, groups, weight: cbs_partial_wave_weight(l_max - 1, l_max) }
    }
}

pub(super) struct EeMatching<'a> {
    core_hi: BTreeMap<usize, usize>,
    radial: BTreeMap<(usize, usize), f64>,
    groups: &'a BTreeMap<(usize, u8), EeGroup>,
    weight: f64,
}

pub(super) struct DeaMatching<'a> {
    radial: BTreeMap<(usize, usize), f64>,
    groups: &'a BTreeMap<(usize, u8), DeaGroup>,
    weight: f64,
}

impl DeaMatching<'_> {
    pub(super) fn apply(
        &self,
        sector: &DeaHamiltonian<'_>,
        high: &[DeaRoot],
        states: &mut [CcStateReport],
    ) {
        let Some(low) = self.groups.get(&(sector.j_tot, sector.parity)) else { return };
        let j_tot = sector.j_tot as f64;
        let ov = |a, b| self.radial.get(&(a, b)).copied().unwrap_or(0.0);
        let overlaps: Vec<Vec<f64>> = low
            .pairs
            .iter()
            .map(|p| {
                let n1 = pair_norm(p.a, p.b);
                let ex = phase(low.j_orbs[p.a] + low.j_orbs[p.b] - j_tot);
                sector
                    .pairs
                    .iter()
                    .map(|q| {
                        let n2 = pair_norm(q.a, q.b);
                        let direct = ov(p.a, q.a) * ov(p.b, q.b);
                        let exchange = ov(p.a, q.b) * ov(p.b, q.a);
                        (direct - ex * exchange) * (n1 * n2)
                    })
                    .collect()
            })
            .collect();
        let scores: Vec<Vec<f64>> = low
            .roots
            .iter()
            .map(|(_, left)| {
                high.iter()
                    .map(|right| {
                        overlaps
                            .iter()
                            .zip(left)
                            .map(|(row, l)| {
                                l * row.iter().zip(&right.right).map(|(s, r)| s * r).sum::<f64>()
                            })
                            .sum::<f64>()
                            .abs()
                    })
                    .collect()
            })
            .collect();
        for (i, j) in best_ee_assignment(&scores, 0.5) {
            extrapolate(
                &mut states[j],
                (low.roots[i].0, None),
                self.weight,
                Method::DeaEomCcsd,
                Method::DeaEomCcsd,
            );
        }
    }
}

impl EeMatching<'_> {
    pub(super) fn apply(
        &self,
        sector: &EeSector<'_>,
        high: &[EeRoot],
        states: &mut [CcStateReport],
    ) {
        let basis = &sector.inner.basis;
        let Some(low) = self.groups.get(&(basis.k, basis.parity)) else { return };
        let overlaps: Vec<_> = low
            .singles
            .iter()
            .map(|a| {
                basis
                    .singles
                    .iter()
                    .map(|b| {
                        if self.core_hi.get(&a.i) == Some(&b.i) {
                            self.radial.get(&(a.a, b.a)).copied().unwrap_or_default()
                        } else {
                            0.0
                        }
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        let scores: Vec<Vec<f64>> = low
            .roots
            .iter()
            .map(|(_, left)| {
                high.iter()
                    .map(|right| {
                        overlaps
                            .iter()
                            .zip(left)
                            .map(|(row, l)| {
                                l * row.iter().zip(&right.right).map(|(s, r)| s * r).sum::<f64>()
                            })
                            .sum::<f64>()
                            .abs()
                    })
                    .collect()
            })
            .collect();
        for (i, j) in best_ee_assignment(&scores, 0.5) {
            extrapolate(
                &mut states[j],
                low.roots[i].0,
                self.weight,
                Method::EeEomCcsd,
                Method::EeEomCcsdTriples,
            );
        }
    }
}

/// Exact one-to-one assignment maximizing `(accepted_count, total_overlap)` among pairs `>= min_overlap`.
pub(super) fn best_ee_assignment(scores: &[Vec<f64>], min_overlap: f64) -> Vec<(usize, usize)> {
    fn search(
        row: usize,
        scores: &[Vec<f64>],
        min_overlap: f64,
        used_col: &mut [bool],
        cur: &mut Vec<(usize, usize)>,
        cur_sum: f64,
        best: &mut (usize, f64, Vec<(usize, usize)>),
    ) {
        if row == scores.len() {
            if cur.len() > best.0 || (cur.len() == best.0 && cur_sum > best.1) {
                *best = (cur.len(), cur_sum, cur.clone());
            }
            return;
        }
        for (col, &ov) in scores[row].iter().enumerate() {
            if !used_col[col] && ov >= min_overlap {
                used_col[col] = true;
                cur.push((row, col));
                search(row + 1, scores, min_overlap, used_col, cur, cur_sum + ov, best);
                cur.pop();
                used_col[col] = false;
            }
        }
        search(row + 1, scores, min_overlap, used_col, cur, cur_sum, best);
    }
    let n_cols = scores.first().map_or(0, Vec::len);
    let mut used_col = vec![false; n_cols];
    let mut cur = Vec::new();
    let mut best = (0usize, 0.0_f64, Vec::new());
    search(0, scores, min_overlap, &mut used_col, &mut cur, 0.0, &mut best);
    best.2
}

fn extrapolate(
    state: &mut CcStateReport,
    (e_low, t_low): Energy,
    weight: f64,
    base: Method,
    triples: Method,
) {
    let shift = weight * (state.energy_au - e_low) * HA_TO_CM;
    state.cbs_shift_cm = Some(shift);
    let mut energy = state.energy_cm + shift;
    let mut methods = vec![base];
    state.field_methods.insert("cbs_shift_cm".into(), vec![base, Method::CbsExtrapolation]);
    if let Some((t_high, t_low)) = state.triples_shift_cm.zip(t_low) {
        let shift = weight * (t_high - t_low * HA_TO_CM);
        state.triples_cbs_shift_cm = Some(shift);
        energy += t_high + shift;
        methods.push(triples);
        state
            .field_methods
            .insert("triples_cbs_shift_cm".into(), vec![triples, Method::CbsExtrapolation]);
    }
    methods.push(Method::CbsExtrapolation);
    state.cbs_energy_cm = Some(energy);
    state.field_methods.insert("cbs_energy_cm".into(), methods);
}
