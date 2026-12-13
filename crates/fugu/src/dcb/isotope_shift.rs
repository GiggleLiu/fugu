//! Signed state2 − state1 isotope shifts. These calculations are independent of the King fit.

use super::all_order::{
    residual_converged, solve_ccsd_core, solve_ccsd_valence, CoulombSpace, LccsdConfig,
};
use super::bspline::{kappa_from_lj, DiracSpinor};
use super::dirac_fock::{validate_closed_core, DcbConfig, DiracFockAtom};
use super::hyperfine::orbital_box_edge_weight;
use super::nucleus::{NuclearModel, DEFAULT_FERMI_SKIN_FM, FM_TO_BOHR};
use crate::constants::{HA_TO_MHZ, M_E_AMU};
use crate::nuclear_data::{NuclearData, NuclearRecord, NuclearValue};
use crate::{AtomData, StateSpec};
use anyhow::{ensure, Context, Result};
use serde::Serialize;

/// Leading normal mass contribution, using evaluated neutral atomic masses even for ions.
#[derive(Debug, Serialize)]
pub struct NormalMassShift {
    pub requested_a: u32,
    pub reference_a: u32,
    pub requested_mass_u: f64,
    pub reference_mass_u: f64,
    pub requested_mass_source: &'static str,
    pub reference_mass_source: &'static str,
    pub frequency_mhz: f64,
    pub k_nms_mhz_u: f64,
    pub normal_mass_shift_mhz: f64,
    pub convention: &'static str,
}

fn inverse_mass_difference(requested_u: f64, reference_u: f64) -> Result<f64> {
    ensure!(
        requested_u.is_finite()
            && requested_u > 0.0
            && reference_u.is_finite()
            && reference_u > 0.0,
        "atomic masses must be finite and positive"
    );
    // Subtract masses before division to retain the separation of nearby isotopes.
    Ok((requested_u - reference_u) / (requested_u * reference_u))
}

fn requested_isotope(data: &AtomData) -> Result<&'static NuclearRecord> {
    let (nucleus, charge) = NuclearData::for_species(&data.species)
        .filter(|(record, _)| record.z == data.atomic_number())
        .context("no evaluated nuclear data for requested isotope")?;
    ensure!(
        data.z_net == charge + 1 && (data.atom_class == "ion") == (charge == 1),
        "isotope shift requires a core charge consistent with the isotope and atom class"
    );
    Ok(nucleus)
}

/// Normal mass shift for a supplied signed electronic frequency in MHz.
/// For positive frequency, a heavier requested isotope gives a positive shift.
/// Do not add this term to a shift that already includes reduced-mass scaling.
pub fn normal_mass_shift(
    data: &AtomData,
    reference_a: u32,
    frequency_mhz: f64,
) -> Result<NormalMassShift> {
    ensure!(frequency_mhz.is_finite(), "electronic transition frequency must be finite");
    let requested = requested_isotope(data)?;
    let reference = NuclearData::get(requested.z, reference_a).with_context(|| {
        format!("no evaluated atomic mass for Z={}, A={reference_a}", requested.z)
    })?;
    let requested_mass_u = requested.mass_u.value;
    let reference_mass_u = reference.mass_u.value;
    let k_nms_mhz_u = frequency_mhz * M_E_AMU;
    let normal_mass_shift_mhz =
        k_nms_mhz_u * inverse_mass_difference(requested_mass_u, reference_mass_u)?;
    Ok(NormalMassShift {
        requested_a: requested.a,
        reference_a,
        requested_mass_u,
        reference_mass_u,
        requested_mass_source: &requested.mass_u.source,
        reference_mass_source: &reference.mass_u.source,
        frequency_mhz,
        k_nms_mhz_u,
        normal_mass_shift_mhz,
        convention:
            "frequency = state2 - state1, shift = requested - reference, neutral atomic masses",
    })
}

/// Dirac–Coulomb valence energies share a relaxed closed core, so its energy cancels.
#[derive(Debug, Serialize)]
pub struct FieldShift {
    pub reference_a: u32,
    pub reference_radius_fm: f64,
    pub radius_fm: f64,
    pub reference_radius_source: &'static str,
    pub radius_source: &'static str,
    pub delta_r2_fm2: f64,
    pub field_factor_mhz_per_fm2: f64,
    pub field_shift_mhz: f64,
    pub step_fm2: f64,
    pub step_spread_mhz_per_fm2: f64,
    pub basis_spread_mhz_per_fm2: f64,
}

fn radius(z: u32, a: u32) -> Result<&'static NuclearValue> {
    NuclearData::get(z, a)
        .and_then(|record| record.r_rms_fm.as_ref())
        .with_context(|| format!("no evaluated charge radius for Z={z}, A={a}"))
}

/// Central difference on a common basis. Check the result at half the step.
fn derivative(x: f64, h: f64, energy: impl Fn(f64) -> Result<f64>) -> Result<(f64, f64)> {
    ensure!(x.is_finite() && h.is_finite() && h > 0.0, "invalid finite-field step");
    let slope = |d: f64| -> Result<f64> { Ok((energy(x + d)? - energy(x - d)?) / (2.0 * d)) };
    let (fine, spread) = check_step_halving(slope(h)?, slope(h / 2.0)?, "finite-field")?;
    ensure!(fine != 0.0, "unresolved zero derivative");
    Ok((fine, spread))
}

fn bound<'a>(atom: &'a DiracFockAtom, state: &StateSpec) -> Result<&'a DiracSpinor> {
    ensure!(atom.scf_converged, "field-shift Dirac–Fock core did not converge");
    atom.orbital(state.n, state.l, state.j)
        .filter(|orb| orb.j == state.j && orb.energy_au.is_finite() && orb.energy_au < 0.0)
        .context("field shift requires a bound orbital")
}

fn energy_change(center: &DiracFockAtom, atom: &DiracFockAtom, state: &StateSpec) -> Result<f64> {
    let reference = bound(center, state)?;
    let v = bound(atom, state)?;
    // Compare to the central spinor, not just the energy-sorted root index.
    let overlap: f64 = atom
        .grid
        .w
        .iter()
        .enumerate()
        .map(|(i, w)| w * (v.p[i] * reference.p[i] + v.q[i] * reference.q[i]))
        .sum();
    ensure!(overlap.abs() > 0.99, "lost orbital identity under finite-field perturbation");
    // Subtract the two generalized eigenvalue equations on the common
    // basis: (E - E0) <v0|v> = v0^T (H - H0) v. Directly subtracting
    // eigenvalues loses precision on the scale of light-atom field shifts.
    let h = &atom.fock_mats[&v.kappa];
    let h0 = &center.fock_mats[&v.kappa];
    let mut delta = 0.;
    for (j, y) in v.coeffs.iter().enumerate() {
        for (i, x) in reference.coeffs.iter().enumerate() {
            delta += x * y * (h[(i, j)] - h0[(i, j)]);
        }
    }
    Ok(delta / overlap)
}

fn response(center: &DiracFockAtom, states: [&StateSpec; 2], h: f64) -> Result<(f64, f64)> {
    let NuclearModel::Fermi { r_rms_fm, a_bohr, .. } = center.cfg.nuclear else {
        anyhow::bail!("field shift requires a finite nucleus");
    };
    // No cached solutions: every perturbation re-solves the core on this grid.
    for state in states {
        bound(center, state)?;
    }
    derivative(r_rms_fm.powi(2), h, |r2| {
        let mut cfg = center.cfg.clone();
        cfg.nuclear = NuclearModel::fermi_with_diffuseness(cfg.z, r2.sqrt(), a_bohr / FM_TO_BOHR);
        ensure!(
            matches!(cfg.nuclear, NuclearModel::Fermi { a_bohr: a, .. } if (a / a_bohr - 1.0).abs() < 1e-12),
            "radius displacement changed Fermi diffuseness"
        );
        let atom = DiracFockAtom::solve_on_grid(cfg, center.grid.clone());
        Ok(energy_change(center, &atom, states[1])? - energy_change(center, &atom, states[0])?)
    })
}

/// Independent-atom Dirac–Fock transition shift, requested isotope minus reference.
/// The normal and specific mass factors both multiply (1/M_ref − 1/M_requested).
#[derive(Debug, Serialize)]
pub struct DfIsotopeShift {
    pub normal: NormalMassShift,
    pub field: FieldShift,
    pub k_sms_mhz_u: f64,
    pub sms_step_spread_mhz_u: f64,
    pub sms_basis_spread_mhz_u: f64,
    pub specific_mass_shift_mhz: f64,
    pub isotope_shift_mhz: f64,
}

fn sms_response(center: &DiracFockAtom, states: [&StateSpec; 2]) -> Result<(f64, f64)> {
    if center.core_orbitals.is_empty() {
        // The two-body operator vanishes identically for one electron.
        return Ok((0.0, 0.0));
    }
    let (slope, spread) = derivative(0.0, 1.0e-4, |lambda| {
        let atom =
            DiracFockAtom::solve_on_grid_with_sms(center.cfg.clone(), center.grid.clone(), lambda);
        Ok(energy_change(center, &atom, states[1])? - energy_change(center, &atom, states[0])?)
    })?;
    // The perturbation is +m_e/M times p_i·p_j, opposite to the NMS convention.
    let scale = HA_TO_MHZ * M_E_AMU;
    Ok((-slope * scale, spread * scale))
}

/// Leading mass and field contributions on a common Dirac–Coulomb reference.
/// The core relaxes for every perturbation. Correlation and relativistic SMS
/// corrections are omitted. Numerical spreads do not bound these errors.
pub fn df_isotope_shift(
    data: &AtomData,
    reference_a: u32,
    states: [&StateSpec; 2],
) -> Result<DfIsotopeShift> {
    let (fine, coarse, field) = field_calculation(data, reference_a, states)?;
    let frequency = bound(&fine, states[1])?.energy_au - bound(&fine, states[0])?.energy_au;
    let normal = normal_mass_shift(data, reference_a, frequency * HA_TO_MHZ)?;
    let (k_sms_mhz_u, sms_step_spread_mhz_u) = sms_response(&fine, states)?;
    let (other, _) = sms_response(&coarse, states)?;
    let sms_basis_spread_mhz_u = (k_sms_mhz_u - other).abs();
    ensure!(
        sms_basis_spread_mhz_u <= 0.01 * k_sms_mhz_u.abs(),
        "specific mass derivative unresolved under basis refinement ({other:e} vs {k_sms_mhz_u:e})"
    );
    let specific_mass_shift_mhz =
        k_sms_mhz_u * inverse_mass_difference(normal.requested_mass_u, normal.reference_mass_u)?;
    let isotope_shift_mhz =
        normal.normal_mass_shift_mhz + specific_mass_shift_mhz + field.field_shift_mhz;
    Ok(DfIsotopeShift {
        normal,
        field,
        k_sms_mhz_u,
        sms_step_spread_mhz_u,
        sms_basis_spread_mhz_u,
        specific_mass_shift_mhz,
        isotope_shift_mhz,
    })
}

/// Basis settings for opt-in correlated EA-CCSD isotope shifts.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct CcsdIsotopeConfig {
    pub l_max: usize,
    pub n_virt_per_kappa: usize,
    pub n_spans: usize,
    pub r_max: f64,
    pub core_min_energy_au: Option<f64>,
}

impl Default for CcsdIsotopeConfig {
    fn default() -> Self {
        Self { l_max: 3, n_virt_per_kappa: 14, n_spans: 32, r_max: 40.0, core_min_energy_au: None }
    }
}

/// Correlated four-component EA-CCSD transition isotope shift (`state2 - state1`,
/// requested isotope minus reference). Independent of the empirical King fit.
#[derive(Debug, Serialize)]
pub struct CcsdIsotopeShift {
    pub normal: NormalMassShift,
    pub reference_a: u32,
    pub reference_radius_fm: f64,
    pub radius_fm: f64,
    pub delta_r2_fm2: f64,
    pub field_factor_mhz_per_fm2: f64,
    pub field_step_spread_mhz_per_fm2: f64,
    pub field_shift_mhz: f64,
    pub k_sms_mhz_u: f64,
    pub sms_step_spread_mhz_u: f64,
    pub specific_mass_shift_mhz: f64,
    pub isotope_shift_mhz: f64,
    pub rydberg_extrapolated: [bool; 2],
    pub max_valence_edge_weight: f64,
    pub min_continuum_virtuals_per_kappa: usize,
    pub basis: CcsdIsotopeConfig,
}

/// Maximum outer-10% cavity probability allowed for valence anchors in CCSD isotope shifts.
const MAX_CCSD_ISOTOPE_EDGE_WEIGHT: f64 = 1.0e-4;

fn min_continuum_virtuals(cs: &CoulombSpace) -> usize {
    cs.virt_by_kap
        .values()
        .map(|indices| indices.iter().filter(|&&idx| cs.orbs[idx].energy_au > 0.0).count())
        .min()
        .unwrap_or(0)
}

/// Closed-shell Dirac-Coulomb total core energy `E_DF = 1/2 sum_c (2 j_c + 1) (<c|h_1|c> + eps_c)`
/// in Hartrees (valid for any purely two-body exchange term including `lambda * p_i . p_j`).
pub(crate) fn closed_core_df_energy_au(atom: &DiracFockAtom) -> f64 {
    let mut e_tot = 0.0_f64;
    let mut h1_cache = std::collections::BTreeMap::<i32, colmat::Mat<f64>>::new();
    for orb in &atom.core_orbitals {
        let h1 = h1_cache.entry(orb.kappa).or_insert_with(|| {
            let bas = &atom.bases[&orb.kappa];
            &bas.h_free + bas.build_local_potential(&atom.grid, &atom.v_nuc)
        });
        let mut h1_exp = 0.0_f64;
        for (j, &cj) in orb.coeffs.iter().enumerate() {
            let mut row_acc = 0.0_f64;
            for (i, &ci) in orb.coeffs.iter().enumerate() {
                row_acc += ci * h1[(i, j)];
            }
            h1_exp += cj * row_acc;
        }
        e_tot += 0.5 * (2.0 * orb.j + 1.0) * (h1_exp + orb.energy_au);
    }
    e_tot
}

fn ccsd_core_and_valence(
    atom: &DiracFockAtom,
    anchors: &[&StateSpec],
    lambda: f64,
    cfg: &CcsdIsotopeConfig,
) -> Result<(f64, Vec<f64>, usize)> {
    if atom.core_orbitals.is_empty() {
        return Ok((0.0, vec![0.0; anchors.len()], 0));
    }
    let lccsd = LccsdConfig {
        l_max: cfg.l_max,
        n_virt_per_kappa: cfg.n_virt_per_kappa,
        k_max: 2 * cfg.l_max,
        kernel_rank_tol: 1.0e-12,
        max_iters: 120,
        tol: 1.0e-12,
        mixing: 0.65,
        core_min_energy_au: cfg.core_min_energy_au,
    };
    let cs = CoulombSpace::build(atom, &lccsd).with_sms(atom, lambda)?;
    let min_continuum = min_continuum_virtuals(&cs);
    ensure!(
        min_continuum >= 1,
        "CCSD isotope shift basis has 0 positive-energy continuum virtuals in at least one channel (n_virt={}, r_max={} a0); increase n_virt or reduce r_max so core-valence SMS is not starved",
        cfg.n_virt_per_kappa,
        cfg.r_max
    );
    let core = solve_ccsd_core(&cs, &lccsd);
    ensure!(
        core.is_converged(),
        "CCSD core did not converge during isotope shift (residual {:e})",
        core.core.final_residual
    );
    let mut deltas = Vec::with_capacity(anchors.len());
    for state in anchors {
        let kap = kappa_from_lj(state.l, state.j);
        let occupied = atom.core_orbitals.iter().filter(|o| o.kappa == kap).count();
        let ord = state
            .n
            .checked_sub(state.l + 1 + occupied)
            .context("requested state is occupied in the core")?;
        let v_idx = cs.virt_by_kap.get(&kap).and_then(|list| list.get(ord)).copied().with_context(
            || format!("orbital {} missing from CCSD virtual space", state.display_label()),
        )?;
        let val = solve_ccsd_valence(&cs, &core, v_idx, &lccsd);
        ensure!(
            residual_converged(val.final_residual, lccsd.tol),
            "EA-CCSD valence {} did not converge (residual {:e})",
            state.display_label(),
            val.final_residual
        );
        deltas.push(val.delta_e_au);
    }
    Ok((core.e_corr_core_au, deltas, min_continuum))
}

fn validate_ccsd_isotope_basis(basis: &CcsdIsotopeConfig, max_l: usize) -> Result<()> {
    ensure!(
        basis.l_max >= max_l.max(1)
            && basis.n_virt_per_kappa >= 2
            && basis.n_spans >= 12
            && basis.r_max.is_finite()
            && basis.r_max >= 10.0,
        "CCSD isotope shift requires l_max >= max(state l, 1), n_virt >= 2, n_spans >= 12 and r_max >= 10 a0"
    );
    Ok(())
}

/// First-principles correlated EA-CCSD mass and field shifts on a common finite-field
/// Dirac–Coulomb basis. Core orbitals relax and two-body `lambda * p_i . p_j` enters
/// both Dirac–Fock exchange and the CCSD/EA-CCSD contractions.
///
/// States at `n == n_base(l)` are solved directly by EA-CCSD; single-channel Rydberg
/// states (`n > n_base(l)`) are evaluated relative to the same closed-shell ion core via
/// [`RydbergFiniteFieldSample::from_series_anchor`] anchored at `n_base(l)`.
pub fn ccsd_isotope_shift(
    data: &AtomData,
    reference_a: u32,
    states: [&StateSpec; 2],
    basis: CcsdIsotopeConfig,
) -> Result<CcsdIsotopeShift> {
    ensure!(
        data.is_one_valence() && data.z_net > 0,
        "CCSD isotope shift requires one valence electron"
    );
    let nucleus = requested_isotope(data)?;
    let [a, b] = states;
    ensure!(
        a.n != b.n || a.l != b.l || a.j != b.j,
        "CCSD isotope shift requires distinct electronic states"
    );
    validate_closed_core(nucleus.z, data.z_net).map_err(anyhow::Error::msg)?;
    validate_ccsd_isotope_basis(&basis, states[0].l.max(states[1].l))?;
    let mut anchors = Vec::with_capacity(2);
    let mut rydberg_extrapolated = [false; 2];
    for (idx, state) in states.iter().enumerate() {
        let n_base = data.n_base(state.l);
        ensure!(
            state.s == 0.5 && state.f.is_none() && state.l <= basis.l_max && state.n >= n_base,
            "CCSD isotope shift requires one-valence electronic states with n >= n_base(l) and l <= l_max"
        );
        rydberg_extrapolated[idx] = state.n > n_base;
        anchors.push(StateSpec {
            n: n_base,
            l: state.l,
            s: state.s,
            j: state.j,
            f: None,
            nu_target: None,
        });
    }
    let anchor_refs = [&anchors[0], &anchors[1]];
    let r = radius(nucleus.z, nucleus.a)?;
    let reference = radius(nucleus.z, reference_a)?;
    let mut cfg = DcbConfig::coulomb_only(nucleus.z, Some(reference_a), data.z_net);
    cfg.n_spans = basis.n_spans;
    cfg.r_max = basis.r_max;
    cfg.l_max = basis.l_max;
    cfg.nuclear = NuclearModel::fermi_with_diffuseness(
        nucleus.z,
        reference.value,
        DEFAULT_FERMI_SKIN_FM / (4.0 * 3.0_f64.ln()),
    );
    let NuclearModel::Fermi { r_rms_fm, a_bohr, .. } = cfg.nuclear else {
        anyhow::bail!("CCSD isotope shift requires a finite Fermi nucleus");
    };
    let center = DiracFockAtom::solve(cfg);
    let mut max_valence_edge_weight = 0.0_f64;
    for anchor in anchor_refs {
        let orb = bound(&center, anchor)?;
        let edge = orbital_box_edge_weight(&center, orb);
        ensure!(
            (0.0..=MAX_CCSD_ISOTOPE_EDGE_WEIGHT).contains(&edge),
            "{} is compressed by the {} a0 radial box (outer-10% probability {:.3e} > {:.1e}); enlarge r_max",
            anchor.display_label(),
            center.cfg.r_max,
            edge,
            MAX_CCSD_ISOTOPE_EDGE_WEIGHT
        );
        max_valence_edge_weight = max_valence_edge_weight.max(edge);
    }
    let (_, center_corr, min_continuum_virtuals_per_kappa) =
        ccsd_core_and_valence(&center, &anchor_refs, 0.0, &basis)?;
    let r_ha = 0.5 * (data.z_net as f64).powi(2);

    let level_energy_rel_ion = |idx: usize, anchor_e: f64| -> Result<f64> {
        if !rydberg_extrapolated[idx] {
            return Ok(anchor_e);
        }
        let sample = RydbergFiniteFieldSample::from_series_anchor(
            data.z_net,
            anchors[idx].n as u32,
            0.0,
            anchor_e,
        )?;
        let nu = (states[idx].n as f64) - sample.quantum_defect;
        ensure!(nu.is_finite() && nu > 0.0, "Rydberg effective principal quantum number invalid");
        Ok(-r_ha / (nu * nu))
    };

    let center_anchor_e = [
        bound(&center, anchor_refs[0])?.energy_au + center_corr[0],
        bound(&center, anchor_refs[1])?.energy_au + center_corr[1],
    ];
    let center_level_e = [
        level_energy_rel_ion(0, center_anchor_e[0])?,
        level_energy_rel_ion(1, center_anchor_e[1])?,
    ];
    let freq_au = center_level_e[1] - center_level_e[0];
    let normal = normal_mass_shift(data, reference_a, freq_au * HA_TO_MHZ)?;

    let perturbed_transition_delta = |atom: &DiracFockAtom, lambda: f64| -> Result<f64> {
        let (_, corr, _) = ccsd_core_and_valence(atom, &anchor_refs, lambda, &basis)?;
        let mut level_delta = [0.0; 2];
        for idx in 0..2 {
            let anchor_delta =
                energy_change(&center, atom, anchor_refs[idx])? + (corr[idx] - center_corr[idx]);
            level_delta[idx] = if !rydberg_extrapolated[idx] {
                anchor_delta
            } else {
                level_energy_rel_ion(idx, center_anchor_e[idx] + anchor_delta)?
                    - center_level_e[idx]
            };
        }
        Ok(level_delta[1] - level_delta[0])
    };

    // Field shift via central finite difference in <r^2> at fixed Fermi diffuseness.
    let h_r2 = 0.08 * r_rms_fm.powi(2);
    let (field_slope, field_step_spread) = derivative(r_rms_fm.powi(2), h_r2, |r2| {
        let mut c = center.cfg.clone();
        c.nuclear = NuclearModel::fermi_with_diffuseness(c.z, r2.sqrt(), a_bohr / FM_TO_BOHR);
        let atom = DiracFockAtom::solve_on_grid(c, center.grid.clone());
        perturbed_transition_delta(&atom, 0.0)
    })?;
    let delta_r2_fm2 = r.value.powi(2) - reference.value.powi(2);
    let field_factor_mhz_per_fm2 = field_slope * HA_TO_MHZ;
    let field_step_spread_mhz_per_fm2 = field_step_spread * HA_TO_MHZ;
    let field_shift_mhz = field_factor_mhz_per_fm2 * delta_r2_fm2;

    // Specific mass shift via central finite difference in lambda * sum_{i < j} p_i . p_j.
    let (k_sms_mhz_u, sms_step_spread_mhz_u) = if center.core_orbitals.is_empty() {
        (0.0, 0.0)
    } else {
        let (slope, spread) = derivative(0.0, 1.0e-4, |lambda| {
            let atom = DiracFockAtom::solve_on_grid_with_sms(
                center.cfg.clone(),
                center.grid.clone(),
                lambda,
            );
            perturbed_transition_delta(&atom, lambda)
        })?;
        let scale = HA_TO_MHZ * M_E_AMU;
        (-slope * scale, spread * scale)
    };

    let specific_mass_shift_mhz =
        k_sms_mhz_u * inverse_mass_difference(normal.requested_mass_u, normal.reference_mass_u)?;
    let isotope_shift_mhz =
        normal.normal_mass_shift_mhz + specific_mass_shift_mhz + field_shift_mhz;
    Ok(CcsdIsotopeShift {
        normal,
        reference_a,
        reference_radius_fm: reference.value,
        radius_fm: r.value,
        delta_r2_fm2,
        field_factor_mhz_per_fm2,
        field_step_spread_mhz_per_fm2,
        field_shift_mhz,
        k_sms_mhz_u,
        sms_step_spread_mhz_u,
        specific_mass_shift_mhz,
        isotope_shift_mhz,
        rydberg_extrapolated,
        max_valence_edge_weight,
        min_continuum_virtuals_per_kappa,
        basis,
    })
}

/// Compute single-channel correlated CCSD/EA-CCSD Rydberg isotope derivatives (`dE_ion/dxi`,
/// `dmu/dxi`) for channel `(l, j)` anchored at `n_base(l)`.
pub fn ccsd_rydberg_isotope_derivatives(
    data: &AtomData,
    reference_a: u32,
    l: usize,
    j: f64,
    basis: CcsdIsotopeConfig,
) -> Result<RydbergIsotopeDerivatives> {
    ensure!(
        data.is_one_valence() && data.z_net > 0,
        "CCSD Rydberg isotope derivatives require one valence electron"
    );
    let nucleus = requested_isotope(data)?;
    validate_closed_core(nucleus.z, data.z_net).map_err(anyhow::Error::msg)?;
    validate_ccsd_isotope_basis(&basis, l)?;
    let anchor = StateSpec { n: data.n_base(l), l, s: 0.5, j, f: None, nu_target: None };
    let reference = radius(nucleus.z, reference_a)?;
    let mut cfg = DcbConfig::coulomb_only(nucleus.z, Some(reference_a), data.z_net);
    cfg.n_spans = basis.n_spans;
    cfg.r_max = basis.r_max;
    cfg.l_max = basis.l_max;
    cfg.nuclear = NuclearModel::fermi_with_diffuseness(
        nucleus.z,
        reference.value,
        DEFAULT_FERMI_SKIN_FM / (4.0 * 3.0_f64.ln()),
    );
    let NuclearModel::Fermi { r_rms_fm, a_bohr, .. } = cfg.nuclear else {
        anyhow::bail!("CCSD Rydberg isotope derivatives require a finite Fermi nucleus");
    };
    let center = DiracFockAtom::solve(cfg);
    let center_orb = bound(&center, &anchor)?;
    let edge = orbital_box_edge_weight(&center, center_orb);
    ensure!(
        (0.0..=MAX_CCSD_ISOTOPE_EDGE_WEIGHT).contains(&edge),
        "{} is compressed by the {} a0 radial box (outer-10% probability {:.3e} > {:.1e}); enlarge r_max",
        anchor.display_label(),
        center.cfg.r_max,
        edge,
        MAX_CCSD_ISOTOPE_EDGE_WEIGHT
    );
    let center_e_df_anchor = center_orb.energy_au;
    let (_, center_val_deltas, _) = ccsd_core_and_valence(&center, &[&anchor], 0.0, &basis)?;
    let center_e_val = center_e_df_anchor + center_val_deltas[0];
    let r2_ref = r_rms_fm.powi(2);

    let sample_at = |atom: &DiracFockAtom, lambda: f64| -> Result<RydbergFiniteFieldSample> {
        let (e_corr_core, val_deltas, _) = ccsd_core_and_valence(atom, &[&anchor], lambda, &basis)?;
        let e_ion = closed_core_df_energy_au(atom) + e_corr_core;
        let e_val = center_e_val
            + energy_change(&center, atom, &anchor)?
            + (val_deltas[0] - center_val_deltas[0]);
        RydbergFiniteFieldSample::from_series_anchor(
            data.z_net,
            anchor.n as u32,
            e_ion,
            e_ion + e_val,
        )
    };

    rydberg_isotope_derivatives_from_finite_field(
        data.z_net,
        r2_ref,
        0.08 * r2_ref,
        1.0e-4,
        |r2| {
            let mut c = center.cfg.clone();
            c.nuclear = NuclearModel::fermi_with_diffuseness(c.z, r2.sqrt(), a_bohr / FM_TO_BOHR);
            let atom = DiracFockAtom::solve_on_grid(c, center.grid.clone());
            sample_at(&atom, 0.0)
        },
        |lambda| {
            let atom = DiracFockAtom::solve_on_grid_with_sms(
                center.cfg.clone(),
                center.grid.clone(),
                lambda,
            );
            sample_at(&atom, lambda)
        },
    )
}

/// Linear field shift relative to an evaluated reference isotope. Restricted
/// to the lowest valence orbital of each channel to exclude cavity Rydberg
/// states. Numerical spreads are diagnostics, not a method uncertainty.
pub fn field_shift(
    data: &AtomData,
    reference_a: u32,
    states: [&StateSpec; 2],
) -> Result<FieldShift> {
    Ok(field_calculation(data, reference_a, states)?.2)
}

fn field_calculation(
    data: &AtomData,
    reference_a: u32,
    states: [&StateSpec; 2],
) -> Result<(DiracFockAtom, DiracFockAtom, FieldShift)> {
    ensure!(data.is_one_valence() && data.z_net > 0, "field shift requires one valence electron");
    let nucleus = requested_isotope(data)?;
    let [a, b] = states;
    ensure!(
        a.n != b.n || a.l != b.l || a.j != b.j,
        "field shift requires distinct electronic states"
    );
    validate_closed_core(nucleus.z, data.z_net).map_err(anyhow::Error::msg)?;
    for state in states {
        ensure!(
            state.s == 0.5
                && state.f.is_none()
                && state.l <= DcbConfig::COMMAND_L_MAX
                && state.n == data.n_base(state.l),
            "field shift requires the lowest electronic valence orbital of each channel (l <= 4)"
        );
    }
    let r = radius(nucleus.z, nucleus.a)?;
    let reference = radius(nucleus.z, reference_a)?;
    let mut cfg = DcbConfig::coulomb_only(nucleus.z, Some(reference_a), data.z_net);
    cfg.nuclear = NuclearModel::fermi_with_diffuseness(
        nucleus.z,
        reference.value,
        DEFAULT_FERMI_SKIN_FM / (4.0 * 3.0_f64.ln()),
    );
    cfg.l_max = states[0].l.max(states[1].l);
    let h = 0.04 * reference.value.powi(2);
    let center = DiracFockAtom::solve(cfg.clone());
    let (fine, step) = response(&center, states, h)?;
    cfg.n_spans = DcbConfig::COMMAND_N_SPANS;
    let reduced = DiracFockAtom::solve(cfg);
    let (coarse, _) = response(&reduced, states, h)?;
    let basis = (fine - coarse).abs();
    ensure!(
        basis <= 0.01 * fine.abs(),
        "field derivative unresolved under basis refinement ({coarse:e} vs {fine:e})"
    );
    let delta_r2_fm2 = r.value.powi(2) - reference.value.powi(2);
    let field = FieldShift {
        reference_a,
        reference_radius_fm: reference.value,
        radius_fm: r.value,
        reference_radius_source: &reference.source,
        radius_source: &r.source,
        delta_r2_fm2,
        field_factor_mhz_per_fm2: fine * HA_TO_MHZ,
        field_shift_mhz: fine * HA_TO_MHZ * delta_r2_fm2,
        step_fm2: h / 2.0,
        step_spread_mhz_per_fm2: step * HA_TO_MHZ,
        basis_spread_mhz_per_fm2: basis * HA_TO_MHZ,
    };
    Ok((center, reduced, field))
}

/// Computed ion-core ground energy and single-channel short-range quantum defect
/// at one finite-field perturbation point.
///
/// Units: `ion_ground_energy_au` in Hartree (infinite nuclear mass); `quantum_defect` dimensionless.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct RydbergFiniteFieldSample {
    pub ion_ground_energy_au: f64,
    pub quantum_defect: f64,
}

impl RydbergFiniteFieldSample {
    /// Derive a short-range quantum defect from a computed ion-core ground energy
    /// `E_ion` (Hartree) and a computed matched same-series anchor energy `E_{n_a}`
    /// (Hartree) via `E_{n_a} = E_ion - R / (n_a - mu)^2` with infinite-mass
    /// `R = z_net^2 / 2` Ha.
    pub fn from_series_anchor(
        z_net: u32,
        anchor_n: u32,
        ion_ground_energy_au: f64,
        anchor_energy_au: f64,
    ) -> Result<Self> {
        ensure!(z_net >= 1, "Rydberg anchor requires positive asymptotic core charge z_net");
        ensure!(anchor_n >= 1, "Rydberg anchor principal quantum number must be positive");
        ensure!(
            ion_ground_energy_au.is_finite() && anchor_energy_au.is_finite(),
            "Rydberg anchor energies must be finite"
        );
        let binding_au = ion_ground_energy_au - anchor_energy_au;
        ensure!(binding_au > 0.0, "Rydberg anchor state must be bound below the ion threshold");
        let r_ha = 0.5 * (z_net as f64).powi(2);
        let nu_anchor = (r_ha / binding_au).sqrt();
        ensure!(nu_anchor.is_finite() && nu_anchor > 0.0, "unresolved anchor binding energy");
        Ok(Self { ion_ground_energy_au, quantum_defect: f64::from(anchor_n) - nu_anchor })
    }
}

/// Computed single-channel Rydberg isotope derivatives at the unperturbed reference point.
///
/// Input units (all infinite nuclear mass; normal recoil is handled separately via
/// [`normal_mass_shift`]):
/// - `z_net`: asymptotic core charge (`1` neutral, `2` singly charged ion, ...).
/// - `quantum_defect`: unperturbed single-channel quantum defect `mu` (dimensionless).
/// - `d_e_ion_d_r2_au_per_fm2`: `dE_ion / d<r^2>` in `Hartree / fm^2`.
/// - `d_mu_d_r2_per_fm2`: `dmu / d<r^2>` in `fm^-2`.
/// - `d_e_ion_d_lambda_au`: `dE_ion / dlambda` in `Hartree` for
///   `H_SMS(lambda) = lambda * sum_{i < j} p_i . p_j` with `lambda = 1 / M_au = m_e / M_u`.
/// - `d_mu_d_lambda`: `dmu / dlambda` (dimensionless).
///
/// Assumptions and missing upstream solver needs:
/// - Assumes a single unperturbed Rydberg channel `E_n = E_ion - R / (n - mu)^2` with
///   energy-independent `mu`; invalid across MQDT channel crossings or perturbers.
/// - Opt-in only: upstream ab initio finite-field ion-core total-energy solvers and
///   short-range quantum-defect / K-matrix solvers under nuclear-radius and signed SMS
///   perturbations are not yet wired into default energy or isotope-shift dispatch.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct RydbergIsotopeDerivatives {
    pub z_net: u32,
    pub quantum_defect: f64,
    pub d_e_ion_d_r2_au_per_fm2: f64,
    pub d_mu_d_r2_per_fm2: f64,
    pub d_e_ion_d_lambda_au: f64,
    pub d_mu_d_lambda: f64,
    pub r2_step_spread_au_per_fm2: f64,
    pub mu_r2_step_spread_per_fm2: f64,
    pub lambda_step_spread_au: f64,
    pub mu_lambda_step_spread: f64,
}

/// Level field-shift factor `F_n` and specific-mass-shift factor `K_SMS,n` for a
/// single-channel Rydberg level `n`.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct RydbergIsotopeFactors {
    pub n: u32,
    pub nu: f64,
    pub core_field_factor_mhz_per_fm2: f64,
    pub defect_field_factor_mhz_per_fm2: f64,
    pub field_factor_mhz_per_fm2: f64,
    pub core_k_sms_mhz_u: f64,
    pub defect_k_sms_mhz_u: f64,
    pub k_sms_mhz_u: f64,
    pub convention: &'static str,
}

/// Field and specific-mass shifts for a Rydberg level `n` between `requested` and `reference_a`.
/// Normal mass recoil is intentionally excluded; apply [`normal_mass_shift`] separately.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct RydbergIsotopeShift {
    pub requested_a: u32,
    pub reference_a: u32,
    pub delta_r2_fm2: f64,
    pub inverse_mass_diff_per_u: f64,
    pub factors: RydbergIsotopeFactors,
    pub field_shift_mhz: f64,
    pub specific_mass_shift_mhz: f64,
}

fn check_step_halving(coarse: f64, fine: f64, label: &str) -> Result<(f64, f64)> {
    let spread = (fine - coarse).abs();
    ensure!(
        coarse.is_finite() && fine.is_finite() && spread <= 0.01 * fine.abs(),
        "{label} derivative unresolved under step halving ({coarse:e} vs {fine:e})"
    );
    Ok((fine, spread))
}

fn sample_derivatives(
    x: f64,
    h: f64,
    label: &str,
    sample: impl Fn(f64) -> Result<RydbergFiniteFieldSample>,
) -> Result<((f64, f64), (f64, f64))> {
    ensure!(x.is_finite() && h.is_finite() && h > 0.0, "{label} step must be finite and positive");
    let slope = |d: f64| -> Result<(f64, f64)> {
        ensure!(
            x - d < x && x < x + d && (x + d).is_finite() && (x - d).is_finite(),
            "{label} step is not resolvable at this reference"
        );
        let plus = sample(x + d)?;
        let minus = sample(x - d)?;
        ensure!(
            plus.ion_ground_energy_au.is_finite()
                && minus.ion_ground_energy_au.is_finite()
                && plus.quantum_defect.is_finite()
                && minus.quantum_defect.is_finite(),
            "{label} finite-field sample must be finite"
        );
        Ok((
            (plus.ion_ground_energy_au - minus.ion_ground_energy_au) / (2.0 * d),
            (plus.quantum_defect - minus.quantum_defect) / (2.0 * d),
        ))
    };
    let (e_coarse, mu_coarse) = slope(h)?;
    let (e_fine, mu_fine) = slope(h / 2.0)?;
    Ok((
        check_step_halving(e_coarse, e_fine, &format!("{label} ion energy"))?,
        check_step_halving(mu_coarse, mu_fine, &format!("{label} quantum defect"))?,
    ))
}

/// Extract `RydbergIsotopeDerivatives` from general finite-field callables for nuclear
/// mean-square radius (`r2_fm2` in `fm^2`) and signed SMS coupling (`lambda = m_e / M_u`).
pub fn rydberg_isotope_derivatives_from_finite_field(
    z_net: u32,
    reference_r2_fm2: f64,
    r2_step_fm2: f64,
    lambda_step: f64,
    field_solver: impl Fn(f64) -> Result<RydbergFiniteFieldSample>,
    sms_solver: impl Fn(f64) -> Result<RydbergFiniteFieldSample>,
) -> Result<RydbergIsotopeDerivatives> {
    ensure!(z_net >= 1, "Rydberg rule requires positive asymptotic core charge z_net");
    ensure!(
        reference_r2_fm2.is_finite() && reference_r2_fm2 > 0.0,
        "reference mean-square charge radius must be finite and positive"
    );
    ensure!(
        r2_step_fm2.is_finite() && r2_step_fm2 > 0.0 && r2_step_fm2 < reference_r2_fm2,
        "radius step must be finite, positive, and smaller than reference <r^2>"
    );
    ensure!(lambda_step.is_finite() && lambda_step > 0.0, "SMS step must be finite and positive");
    let field_center = field_solver(reference_r2_fm2)?;
    let sms_center = sms_solver(0.0)?;
    ensure!(
        field_center.ion_ground_energy_au.is_finite()
            && field_center.quantum_defect.is_finite()
            && sms_center.ion_ground_energy_au.is_finite()
            && sms_center.quantum_defect.is_finite(),
        "unperturbed finite-field reference sample must be finite"
    );
    ensure!(
        (field_center.ion_ground_energy_au - sms_center.ion_ground_energy_au).abs()
            <= 1e-9 * (1.0 + field_center.ion_ground_energy_au.abs())
            && (field_center.quantum_defect - sms_center.quantum_defect).abs() <= 1e-9,
        "field and SMS finite-field solvers disagree at the unperturbed reference point"
    );
    let ((d_e_r2, r2_spread), (d_mu_r2, mu_r2_spread)) =
        sample_derivatives(reference_r2_fm2, r2_step_fm2, "field", field_solver)?;
    let ((d_e_lam, lam_spread), (d_mu_lam, mu_lam_spread)) =
        sample_derivatives(0.0, lambda_step, "SMS", sms_solver)?;
    Ok(RydbergIsotopeDerivatives {
        z_net,
        quantum_defect: field_center.quantum_defect,
        d_e_ion_d_r2_au_per_fm2: d_e_r2,
        d_mu_d_r2_per_fm2: d_mu_r2,
        d_e_ion_d_lambda_au: d_e_lam,
        d_mu_d_lambda: d_mu_lam,
        r2_step_spread_au_per_fm2: r2_spread,
        mu_r2_step_spread_per_fm2: mu_r2_spread,
        lambda_step_spread_au: lam_spread,
        mu_lambda_step_spread: mu_lam_spread,
    })
}

/// Evaluate single-channel Rydberg field-shift factor `F_n` (`MHz / fm^2`) and specific-mass
/// factor `K_SMS,n` (`MHz * u`) from `E_n = E_ion - R / (n - mu)^2`:
/// `dE_n / dxi = dE_ion / dxi - (2 R / nu^3) (dmu / dxi)` with `nu = n - mu`, `R = z_net^2 / 2` Ha,
/// and `K_SMS = -m_e * (dE_n / dlambda)` matching [`normal_mass_shift`]'s `(1/M_ref - 1/M_req)` sign.
pub fn rydberg_isotope_factors(
    derivs: &RydbergIsotopeDerivatives,
    n: u32,
) -> Result<RydbergIsotopeFactors> {
    ensure!(derivs.z_net >= 1, "Rydberg rule requires positive asymptotic core charge z_net");
    ensure!(n >= 1, "principal quantum number n must be positive");
    ensure!(
        derivs.quantum_defect.is_finite()
            && derivs.d_e_ion_d_r2_au_per_fm2.is_finite()
            && derivs.d_mu_d_r2_per_fm2.is_finite()
            && derivs.d_e_ion_d_lambda_au.is_finite()
            && derivs.d_mu_d_lambda.is_finite(),
        "Rydberg isotope derivatives must be finite"
    );
    let nu = f64::from(n) - derivs.quantum_defect;
    ensure!(
        nu.is_finite() && nu > 0.0,
        "effective principal quantum number nu = n - mu must be positive"
    );
    let r_ha = 0.5 * (derivs.z_net as f64).powi(2);
    let defect_prefactor_ha = -2.0 * r_ha / nu.powi(3);
    let core_field_factor_mhz_per_fm2 = derivs.d_e_ion_d_r2_au_per_fm2 * HA_TO_MHZ;
    let defect_field_factor_mhz_per_fm2 =
        defect_prefactor_ha * derivs.d_mu_d_r2_per_fm2 * HA_TO_MHZ;
    let core_k_sms_mhz_u = -M_E_AMU * derivs.d_e_ion_d_lambda_au * HA_TO_MHZ;
    let defect_k_sms_mhz_u = -M_E_AMU * defect_prefactor_ha * derivs.d_mu_d_lambda * HA_TO_MHZ;
    ensure!(
        (core_field_factor_mhz_per_fm2 + defect_field_factor_mhz_per_fm2).is_finite()
            && (core_k_sms_mhz_u + defect_k_sms_mhz_u).is_finite(),
        "non-finite Rydberg isotope factors"
    );
    Ok(RydbergIsotopeFactors {
        n,
        nu,
        core_field_factor_mhz_per_fm2,
        defect_field_factor_mhz_per_fm2,
        field_factor_mhz_per_fm2: core_field_factor_mhz_per_fm2 + defect_field_factor_mhz_per_fm2,
        core_k_sms_mhz_u,
        defect_k_sms_mhz_u,
        k_sms_mhz_u: core_k_sms_mhz_u + defect_k_sms_mhz_u,
        convention:
            "E_n=E_ion-R/(n-mu)^2 (R=z_net^2/2 Ha); K_SMS*(1/M_ref-1/M_req)+F*d<r^2>; NMS separate",
    })
}

/// Apply single-channel Rydberg field and specific-mass factors to an evaluated isotope pair.
pub fn rydberg_isotope_shift(
    data: &AtomData,
    reference_a: u32,
    derivs: &RydbergIsotopeDerivatives,
    n: u32,
) -> Result<RydbergIsotopeShift> {
    let requested = requested_isotope(data)?;
    ensure!(
        derivs.z_net == data.z_net,
        "Rydberg derivatives z_net ({}) does not match atom core charge ({})",
        derivs.z_net,
        data.z_net
    );
    let reference = NuclearData::get(requested.z, reference_a).with_context(|| {
        format!("no evaluated atomic mass for Z={}, A={reference_a}", requested.z)
    })?;
    let r_req = radius(requested.z, requested.a)?;
    let r_ref = radius(requested.z, reference_a)?;
    let delta_r2_fm2 = r_req.value.powi(2) - r_ref.value.powi(2);
    let inverse_mass_diff_per_u =
        inverse_mass_difference(requested.mass_u.value, reference.mass_u.value)?;
    let factors = rydberg_isotope_factors(derivs, n)?;
    Ok(RydbergIsotopeShift {
        requested_a: requested.a,
        reference_a,
        delta_r2_fm2,
        inverse_mass_diff_per_u,
        field_shift_mhz: factors.field_factor_mhz_per_fm2 * delta_r2_fm2,
        specific_mass_shift_mhz: factors.k_sms_mhz_u * inverse_mass_diff_per_u,
        factors,
    })
}

#[cfg(test)]
#[path = "../unit_tests/dcb/isotope_shift.rs"]
mod tests;
