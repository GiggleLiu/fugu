//! Two-point partial-wave extrapolation on a shared Dirac–Fock reference.

use super::{
    cbs_partial_wave_weight, ea_label, CcConfig, CcReport, CcSectorKind, CcStateReport, CcsdCore,
    CoreHoleMp2CbsRemainder, CoreTriples, CoulombSpace, DeaHamiltonian, EaHamiltonian, EeSector,
    IpHoleSelfEnergy, LccsdConfig, PropertiesLimits, DEA_SECTORS, EA_CHANNELS, EE_SECTORS,
    HA_TO_CM,
};
use crate::angular::wigner6j;
use crate::dcb::all_order::{residual_converged, solve_ccsd_valence};
use crate::dcb::cc::basis::Single;
use crate::dcb::cc::dea::{DeaHoleContext, DeaPair, DeaRoot, DeaTriple};
use crate::dcb::cc::sdt::EaSdtHamiltonian;
use crate::dcb::cc::tensor::{hat, pair_norm, phase};
use crate::dcb::cc::triples::basis::Triple;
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
    triples_basis: Arc<Vec<Triple>>,
    triples: Vec<DeaTriple>,
    roots: Vec<(f64, Vec<f64>)>,
}

struct KappaOverlap {
    lo_pos: BTreeMap<usize, usize>,
    hi_pos: BTreeMap<usize, usize>,
    /// Row-major `n_lo x n_hi` radial overlap matrix `S[a * n_hi + a'] = <lo[a] | hi[a']>`.
    data: Vec<f64>,
    n_lo: usize,
    n_hi: usize,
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
        core: Vec<(usize, usize, i32)>,
        virtuals: Vec<VirtualSpinor>,
        j_orbs: Vec<f64>,
        kappas: Vec<i32>,
        groups: BTreeMap<(usize, u8), DeaGroup>,
    },
}

pub(super) struct LowRung {
    core_corr_au: f64,
    states: States,
}

struct DeaSolvedGroup {
    key: (usize, u8),
    pairs: Vec<DeaPair>,
    triples_basis: Arc<Vec<Triple>>,
    triples: Vec<DeaTriple>,
    roots: Vec<crate::dcb::cc::dea::hamiltonian::DeaRightRoot>,
}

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
                let active = super::super::sdt::ActiveTriplesSpace::with_virt_cap(
                    cs,
                    cfg.triples_core_nl,
                    cfg.triples_virt_per_kappa,
                    cfg.triples_virt_l_max,
                );
                let ccsdt =
                    super::super::sdt::solve_ccsdt_core_with_active(cs, cc, solver, active)?;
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
                    if sector.ea_sd.dimension() == 0 {
                        continue;
                    }
                    let mut sd_solved = sector.ea_sd.solve_right(1, 1e-6)?;
                    let Some(sd_seed) = sd_solved.pop() else { continue };
                    let mut solved = sector.solve_right_with_right_seeds(1, 1e-9, &[sd_seed])?;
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
                        let mut sd_solved = sector.ea_sd.solve_right(1, 1e-6)?;
                        let Some(sd_seed) = sd_solved.pop() else { continue };
                        let mut solved =
                            sector.solve_right_with_right_seeds(1, 1e-9, &[sd_seed])?;
                        let Some(root) = solved.pop() else { continue };
                        if root.energy < 0.0 {
                            let label = sector.dominant_label_from_right(&root.right);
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
                    let triples_basis = sector.triples_basis.clone();
                    let triples = sector.triples.clone();
                    if first_sector.is_none() {
                        sector.release_action_plans();
                        first_sector = Some(sector);
                    }
                    if !bound_roots.is_empty() {
                        solved_groups.push(DeaSolvedGroup {
                            key: (j, parity),
                            pairs,
                            triples_basis,
                            triples,
                            roots: bound_roots,
                        });
                    }
                }
                let core =
                    cs.core_indices.iter().map(|&i| (i, cs.orbs[i].n, cs.orbs[i].kappa)).collect();
                let j_orbs: Vec<f64> = cs.orbs.iter().map(|o| o.j).collect();
                let kappas: Vec<i32> = cs.orbs.iter().map(|o| o.kappa).collect();
                let mut groups = BTreeMap::new();
                for solved in solved_groups {
                    let roots = solved
                        .roots
                        .into_iter()
                        .map(|r| ((r.energy - e0).max(0.0), r.right))
                        .collect();
                    groups.insert(
                        solved.key,
                        DeaGroup {
                            pairs: solved.pairs,
                            triples_basis: solved.triples_basis,
                            triples: solved.triples,
                            roots,
                        },
                    );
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
                States::Dea { core, virtuals, j_orbs, kappas, groups }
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
        let States::Dea { core, virtuals, j_orbs, kappas, groups } = &self.states else {
            unreachable!("DEA pair overlap requires a DEA low rung");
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
        let mut lo_by_kappa: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
        for left in virtuals {
            lo_by_kappa.entry(left.kappa).or_default().push(left.index);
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
        let mut hi_by_kappa: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
        for &b in &cs.virt_indices {
            hi_by_kappa.entry(cs.orbs[b].kappa).or_default().push(b);
        }
        let mut kappa_ov = BTreeMap::new();
        for (kappa, lo_orbs) in lo_by_kappa {
            let Some(hi_orbs) = hi_by_kappa.get(&kappa) else { continue };
            let n_lo = lo_orbs.len();
            let n_hi = hi_orbs.len();
            let lo_pos = lo_orbs.iter().enumerate().map(|(pos, &idx)| (idx, pos)).collect();
            let hi_pos = hi_orbs.iter().enumerate().map(|(pos, &idx)| (idx, pos)).collect();
            let mut data = Vec::with_capacity(n_lo * n_hi);
            for &a in &lo_orbs {
                for &b in hi_orbs {
                    data.push(radial.get(&(a, b)).copied().unwrap_or(0.0));
                }
            }
            kappa_ov.insert(kappa, KappaOverlap { lo_pos, hi_pos, data, n_lo, n_hi });
        }
        DeaMatching {
            core_hi,
            radial,
            kappa_ov,
            j_orbs,
            kappas,
            groups,
            weight: cbs_partial_wave_weight(l_max - 1, l_max),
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

pub(super) struct DeaMatching<'a> {
    core_hi: BTreeMap<usize, usize>,
    radial: BTreeMap<(usize, usize), f64>,
    kappa_ov: BTreeMap<i32, KappaOverlap>,
    j_orbs: &'a [f64],
    kappas: &'a [i32],
    groups: &'a BTreeMap<(usize, u8), DeaGroup>,
    weight: f64,
}

fn cyclic(a: f64, b: f64, c: f64, x: f64, y: f64, total: f64) -> f64 {
    phase(2. * a + b + c + y) * hat(x) * hat(y) * wigner6j(a, b, x, c, total, y)
}

fn pair_ranks(a: i32, b: i32, c: i32, total: i32) -> impl Iterator<Item = usize> {
    let lo = (a - b).abs().max((total - c).abs()) / 2;
    let hi = (a + b).min(total + c) / 2;
    (lo..=hi).map(|j| j as usize)
}

impl DeaMatching<'_> {
    fn dea_3p1h_overlap(
        &self,
        low: &DeaGroup,
        sector: &DeaHamiltonian<'_>,
        high_vecs: &[&[f64]],
    ) -> Vec<Vec<f64>> {
        let n_lo_roots = low.roots.len();
        let n_hi_roots = high_vecs.len();
        let mut s_3p1h = vec![vec![0.0; n_hi_roots]; n_lo_roots];
        if low.triples.is_empty() || sector.triples.is_empty() || n_lo_roots == 0 || n_hi_roots == 0
        {
            return s_3p1h;
        }
        let np_lo = low.pairs.len();
        let np_hi = sector.pairs.len();
        let hi_orbs = &sector.hbar.cs.orbs;

        let mut hi_groups: BTreeMap<(usize, i32), Vec<(usize, &Triple)>> = BTreeMap::new();
        for (t_idx, dt) in sector.triples.iter().enumerate() {
            let t = &sector.triples_basis[dt.triple];
            hi_groups.entry((dt.i, t.j2)).or_default().push((t_idx, t));
        }

        let mut lo_groups: BTreeMap<(usize, i32), Vec<(usize, &Triple)>> = BTreeMap::new();
        for (t_idx, dt) in low.triples.iter().enumerate() {
            let Some(&i_hi) = self.core_hi.get(&dt.i) else { continue };
            let t = &low.triples_basis[dt.triple];
            let key = (i_hi, t.j2);
            if hi_groups.contains_key(&key) {
                lo_groups.entry(key).or_default().push((t_idx, t));
            }
        }

        type BlockKey = (i32, i32, i32, usize);
        type BlockEntry = (usize, usize, usize, usize, f64);

        let mut buf0: Vec<f64> = Vec::new();
        let mut buf1: Vec<f64> = Vec::new();
        let mut buf2: Vec<f64> = Vec::new();
        let mut buf3: Vec<f64> = Vec::new();

        for (group_key, lo_list) in lo_groups {
            let Some(hi_list) = hi_groups.get(&group_key) else { continue };
            let j2_total = group_key.1;
            let j_tot = 0.5 * f64::from(j2_total);

            let mut hi_blocks: BTreeMap<BlockKey, Vec<BlockEntry>> = BTreeMap::new();
            for &(t_idx, triple) in hi_list {
                for peel in &triple.peel {
                    let kp = hi_orbs[peel.p].kappa;
                    let kq = hi_orbs[peel.q].kappa;
                    let kr = hi_orbs[peel.spectator].kappa;
                    let (Some(sp), Some(sq), Some(sr)) =
                        (self.kappa_ov.get(&kp), self.kappa_ov.get(&kq), self.kappa_ov.get(&kr))
                    else {
                        continue;
                    };
                    let (Some(&pa), Some(&pb), Some(&pc)) = (
                        sp.hi_pos.get(&peel.p),
                        sq.hi_pos.get(&peel.q),
                        sr.hi_pos.get(&peel.spectator),
                    ) else {
                        continue;
                    };
                    let coeff = peel.weight * pair_norm(peel.p, peel.q) / 3.0;
                    if coeff != 0.0 {
                        hi_blocks
                            .entry((kp, kq, kr, peel.j))
                            .or_default()
                            .push((t_idx, pa, pb, pc, coeff));
                    }
                }
            }
            if hi_blocks.is_empty() {
                continue;
            }

            let mut lo_blocks: BTreeMap<BlockKey, Vec<BlockEntry>> = BTreeMap::new();
            let mut push_lo = |t_idx: usize, orbs: [usize; 3], ks: [i32; 3], x: usize, val: f64| {
                if val == 0.0 {
                    return;
                }
                let key = (ks[0], ks[1], ks[2], x);
                if !hi_blocks.contains_key(&key) {
                    return;
                }
                if let (Some(&pa), Some(&pb), Some(&pc)) = (
                    self.kappa_ov[&ks[0]].lo_pos.get(&orbs[0]),
                    self.kappa_ov[&ks[1]].lo_pos.get(&orbs[1]),
                    self.kappa_ov[&ks[2]].lo_pos.get(&orbs[2]),
                ) {
                    lo_blocks.entry(key).or_default().push((t_idx, pa, pb, pc, val));
                }
            };

            for &(t_idx, triple) in &lo_list {
                for peel in &triple.peel {
                    let (p, q, r) = (peel.p, peel.q, peel.spectator);
                    let (jp, jq, jr) = (self.j_orbs[p], self.j_orbs[q], self.j_orbs[r]);
                    let (kp, kq, kr) = (self.kappas[p], self.kappas[q], self.kappas[r]);
                    let jp2 = (2.0 * jp).round() as i32;
                    let jq2 = (2.0 * jq).round() as i32;
                    let jr2 = (2.0 * jr).round() as i32;
                    let jf = peel.j as f64;
                    let c1 = peel.weight * pair_norm(p, q) / 3.0;
                    let ex_pq = phase(jp + jq - jf);

                    push_lo(t_idx, [p, q, r], [kp, kq, kr], peel.j, c1);
                    push_lo(t_idx, [q, p, r], [kq, kp, kr], peel.j, -ex_pq * c1);

                    for x in pair_ranks(jq2, jr2, jp2, j2_total) {
                        let xf = x as f64;
                        let c2 = c1 * cyclic(jp, jq, jr, jf, xf, j_tot);
                        let ex_qr = phase(jq + jr - xf);
                        push_lo(t_idx, [q, r, p], [kq, kr, kp], x, c2);
                        push_lo(t_idx, [r, q, p], [kr, kq, kp], x, -ex_qr * c2);
                    }

                    for x in pair_ranks(jp2, jr2, jq2, j2_total) {
                        let xf = x as f64;
                        let c3 = -ex_pq * c1 * cyclic(jq, jp, jr, jf, xf, j_tot);
                        let ex_pr = phase(jp + jr - xf);
                        push_lo(t_idx, [p, r, q], [kp, kr, kq], x, c3);
                        push_lo(t_idx, [r, p, q], [kr, kp, kq], x, -ex_pr * c3);
                    }
                }
            }

            for (key, lo_entries) in lo_blocks {
                let hi_entries = &hi_blocks[&key];
                let (ka, kb, kc, _) = key;
                let sa = &self.kappa_ov[&ka];
                let sb = &self.kappa_ov[&kb];
                let sc = &self.kappa_ov[&kc];
                let (na0, nb0, nc0) = (sa.n_lo, sb.n_lo, sc.n_lo);
                let (na1, nb1, nc1) = (sa.n_hi, sb.n_hi, sc.n_hi);
                let nbc0 = nb0 * nc0;
                let nab1 = na1 * nb1;

                buf0.resize(na0 * nbc0, 0.0);
                buf1.resize(na1 * nbc0, 0.0);
                buf2.resize(nab1 * nc0, 0.0);
                buf3.resize(nab1 * nc1, 0.0);

                for (li, (_, left)) in low.roots.iter().enumerate() {
                    buf0.fill(0.0);
                    let mut has_nz = false;
                    for &(t_idx, a, b, c, coeff) in &lo_entries {
                        let v = left[np_lo + t_idx] * coeff;
                        if v != 0.0 {
                            buf0[a * nbc0 + b * nc0 + c] += v;
                            has_nz = true;
                        }
                    }
                    if !has_nz {
                        continue;
                    }

                    buf1.fill(0.0);
                    for a in 0..na0 {
                        let src = &buf0[a * nbc0..(a + 1) * nbc0];
                        for a1 in 0..na1 {
                            let s = sa.data[a * na1 + a1];
                            if s == 0.0 {
                                continue;
                            }
                            let dst = &mut buf1[a1 * nbc0..(a1 + 1) * nbc0];
                            for (d, &x) in dst.iter_mut().zip(src) {
                                *d += s * x;
                            }
                        }
                    }

                    buf2.fill(0.0);
                    for a1 in 0..na1 {
                        let src_a = &buf1[a1 * nbc0..(a1 + 1) * nbc0];
                        for b in 0..nb0 {
                            let src = &src_a[b * nc0..(b + 1) * nc0];
                            for b1 in 0..nb1 {
                                let s = sb.data[b * nb1 + b1];
                                if s == 0.0 {
                                    continue;
                                }
                                let dst =
                                    &mut buf2[(a1 * nb1 + b1) * nc0..(a1 * nb1 + b1 + 1) * nc0];
                                for (d, &x) in dst.iter_mut().zip(src) {
                                    *d += s * x;
                                }
                            }
                        }
                    }

                    buf3.fill(0.0);
                    for ab1 in 0..nab1 {
                        let src = &buf2[ab1 * nc0..(ab1 + 1) * nc0];
                        let dst = &mut buf3[ab1 * nc1..(ab1 + 1) * nc1];
                        for c in 0..nc0 {
                            let x = src[c];
                            if x == 0.0 {
                                continue;
                            }
                            let row = &sc.data[c * nc1..(c + 1) * nc1];
                            for (d, &s) in dst.iter_mut().zip(row) {
                                *d += s * x;
                            }
                        }
                    }

                    for &(t_idx, a1, b1, c1, coeff) in hi_entries {
                        let val = buf3[(a1 * nb1 + b1) * nc1 + c1] * coeff;
                        if val == 0.0 {
                            continue;
                        }
                        for (hi_idx, right) in high_vecs.iter().enumerate() {
                            s_3p1h[li][hi_idx] += val * right[np_hi + t_idx];
                        }
                    }
                }
            }
        }
        s_3p1h
    }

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
                let ex = phase(self.j_orbs[p.a] + self.j_orbs[p.b] - j_tot);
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
        let high_vecs: Vec<&[f64]> = high.iter().map(|r| r.right.as_slice()).collect();
        let s_3p1h = self.dea_3p1h_overlap(low, sector, &high_vecs);
        let np_lo = low.pairs.len();
        let np_hi = sector.pairs.len();
        let scores: Vec<Vec<f64>> = low
            .roots
            .iter()
            .enumerate()
            .map(|(li, (_, left))| {
                let left_2p = &left[..np_lo];
                high.iter()
                    .enumerate()
                    .map(|(hi_idx, right)| {
                        let s_2p: f64 = overlaps
                            .iter()
                            .zip(left_2p)
                            .map(|(row, l)| {
                                l * row
                                    .iter()
                                    .zip(&right.right[..np_hi])
                                    .map(|(s, r)| s * r)
                                    .sum::<f64>()
                            })
                            .sum();
                        (s_2p + s_3p1h[li][hi_idx]).abs()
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

#[cfg(test)]
pub(super) fn dea_3p1h_identity_max_err(sector: &DeaHamiltonian<'_>) -> f64 {
    let cs = &sector.hbar.cs;
    let nt = sector.triples.len();
    assert!(nt > 0, "expected nonempty 3p1h triples basis for overlap identity check");
    let np = sector.pairs.len();
    let core_hi: BTreeMap<usize, usize> = cs.core_indices.iter().map(|&i| (i, i)).collect();
    let mut by_kap: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
    for &v in &cs.virt_indices {
        by_kap.entry(cs.orbs[v].kappa).or_default().push(v);
    }
    let mut kappa_ov = BTreeMap::new();
    for (kap, orbs) in by_kap {
        let n = orbs.len();
        let pos: BTreeMap<usize, usize> =
            orbs.iter().enumerate().map(|(p, &idx)| (idx, p)).collect();
        let mut data = vec![0.0; n * n];
        for i in 0..n {
            data[i * n + i] = 1.0;
        }
        kappa_ov
            .insert(kap, KappaOverlap { lo_pos: pos.clone(), hi_pos: pos, data, n_lo: n, n_hi: n });
    }
    let j_orbs: Vec<f64> = cs.orbs.iter().map(|o| o.j).collect();
    let kappas: Vec<i32> = cs.orbs.iter().map(|o| o.kappa).collect();
    let sample = nt.min(24);
    let roots_lo: Vec<(f64, Vec<f64>)> = (0..sample)
        .map(|a| {
            let mut v = vec![0.0; np + nt];
            v[np + a] = 1.0;
            (0.0, v)
        })
        .collect();
    let high_vecs: Vec<Vec<f64>> = (0..sample)
        .map(|b| {
            let mut v = vec![0.0; np + nt];
            v[np + b] = 1.0;
            v
        })
        .collect();
    let high_refs: Vec<&[f64]> = high_vecs.iter().map(Vec::as_slice).collect();
    let low = DeaGroup {
        pairs: sector.pairs.clone(),
        triples_basis: sector.triples_basis.clone(),
        triples: sector.triples.clone(),
        roots: roots_lo,
    };
    let groups = BTreeMap::new();
    let matcher = DeaMatching {
        core_hi,
        radial: BTreeMap::new(),
        kappa_ov,
        j_orbs: &j_orbs,
        kappas: &kappas,
        groups: &groups,
        weight: 1.0,
    };
    let s = matcher.dea_3p1h_overlap(&low, sector, &high_refs);
    let mut max_err = 0.0_f64;
    for (a, row) in s.iter().enumerate() {
        for (b, &got) in row.iter().enumerate() {
            let want = f64::from(a == b);
            max_err = max_err.max((got - want).abs());
        }
    }
    max_err
}
