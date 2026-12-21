//! Two-point partial-wave extrapolation on a shared Dirac–Fock reference.

use super::{
    cbs_partial_wave_weight, ea_label, ea_root, CcConfig, CcReport, CcSectorKind, CcStateReport,
    CcsdCore, CoreTriples, CoulombSpace, EaHamiltonian, EeSector, LccsdConfig, PropertiesLimits,
    EA_CHANNELS, EE_SECTORS, HA_TO_CM,
};
use crate::dcb::cc::basis::Single;
use crate::dcb::cc::EeRoot;
use crate::Method;
use anyhow::{Context, Result};
use std::collections::BTreeMap;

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

enum States {
    Ea(BTreeMap<String, Energy>),
    Ee {
        core: Vec<(usize, usize, i32)>,
        virtuals: Vec<VirtualSpinor>,
        groups: BTreeMap<(usize, u8), EeGroup>,
    },
}

pub(super) struct LowRung {
    core_corr_au: f64,
    states: States,
}

impl LowRung {
    pub(super) fn solve(
        cfg: &CcConfig,
        kind: CcSectorKind,
        cs: &CoulombSpace,
        cc: &CcsdCore,
        solver: &LccsdConfig,
        limits: PropertiesLimits<'_>,
    ) -> Result<Self> {
        let states = match kind {
            CcSectorKind::OneValenceEa => {
                let base = EaHamiltonian::new(cs, cc, -1)?;
                let triples =
                    cfg.include_triples.then(|| CoreTriples::new(base.hbar.clone())).transpose()?;
                let mut states = BTreeMap::new();
                for kappa in EA_CHANNELS {
                    limits.check("cbs_low_ea")?;
                    let Some(i) = cs.lowest_valence_idx(kappa) else { continue };
                    let sector = base.with_symmetry(kappa)?;
                    let root = ea_root(&sector, cc, i, solver)?;
                    if root.energy < 0.0 {
                        let shift = triples
                            .as_ref()
                            .map(|core| {
                                limits.check("cbs_low_ea_triples")?;
                                sector.triples_with_core(&root, core).map(|t| -t.total)
                            })
                            .transpose()?;
                        states.insert(ea_label(&cs.orbs[i]), (-root.energy, shift));
                    }
                }
                States::Ea(states)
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
            CcSectorKind::TwoValenceDea => unreachable!("validated CBS sector"),
        };
        Ok(Self { core_corr_au: cc.e_corr_core_au, states })
    }

    pub(super) fn apply(self, report: &mut CcReport) {
        let pair = (report.l_max - 1, report.l_max);
        let w = cbs_partial_wave_weight(pair.0, pair.1);
        report.cbs_l_pair = Some(pair);
        report.core_corr_cbs_au =
            Some(report.core_corr_au + w * (report.core_corr_au - self.core_corr_au));
        report
            .field_methods
            .insert("core_corr_cbs_au".into(), vec![Method::Ccsd, Method::CbsExtrapolation]);
        match self.states {
            States::Ea(energies) => {
                for state in &mut report.states {
                    if let Some(&low) = energies.get(&state.label) {
                        extrapolate(state, low, w, Method::EaEomCcsd, Method::EaEomCcsdTriples);
                    }
                }
            }
            States::Ee { .. } => {
                let ground = &mut report.states[0];
                extrapolate(ground, (0., None), w, Method::Ccsd, Method::EeEomCcsdTriples);
            }
        }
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
