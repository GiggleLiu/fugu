//! Magnetic-dipole hyperfine A for a bound state outside a closed-shell core.

use crate::Method;
use serde::Serialize;

use crate::atoms::{load_atom, AtomData};
use crate::constants::StateSpec;
use crate::dcb::bspline::kappa_from_lj;
use crate::dcb::dirac_fock::{
    validate_closed_core, DcbConfig, DiracFockAtom, VALID_CLOSED_CORE_ELECTRONS,
};
use crate::dcb::hyperfine::{
    compute_hfs_a_4c, orbital_box_edge_weight, HyperfineAResult, NuclearMagnetizationModel,
    UniformBall,
};
use crate::dcb::nucleus::{NuclearModel, DEFAULT_FERMI_SKIN_FM};
use crate::dcb::sigma_inf::{SigmaInfConfig, SigmaInfEngine};
use crate::nuclear_data::{NuclearData, NuclearRecord};

#[derive(Debug, Clone, Serialize)]
pub struct NuclearInputs {
    pub spin: f64,
    pub spin_source: String,
    pub mu_n: f64,
    pub sigma: Option<f64>,
    pub source: String,
    pub locator: String,
    pub magnetization_model: NuclearMagnetizationModel,
}

#[derive(Debug, Clone, Serialize)]
pub struct StoredHyperfine {
    #[serde(rename = "method")]
    pub methods: [Method; 1],
    pub a_mhz: f64,
    pub source: String,
    pub kind: &'static str,
}

#[derive(Debug, Clone)]
pub struct HyperfineAOutput {
    pub methods: [Method; 1],
    pub species: String,
    pub state: String,
    pub a_mhz: f64,
    pub levels_of_theory: HyperfineAResult,
    pub nuclear: NuclearInputs,
    pub stored_measurement: Option<StoredHyperfine>,
}

pub(crate) fn stored_hyperfine(
    atom: &AtomData,
    state: &StateSpec,
    nucleus: &NuclearRecord,
) -> Option<StoredHyperfine> {
    let spin = nucleus.spin.value;
    if state.l != 0 || state.j != 0.5 || state.n != atom.n_base(0) || spin <= 0.0 {
        return None;
    }
    let interval = atom.ground_hfs_ghz.as_ref()?;
    let moment = nucleus.mu_n.as_ref()?.value;
    // Atom data stores the magnitude of the ground-state interval. For
    // this S1/2 state, its length is (I + 1/2)|A|.
    let a_mhz = (interval.value * 1000.0 / (spin + 0.5)).copysign(moment);
    Some(StoredHyperfine {
        methods: [Method::StoredCatalog],
        a_mhz,
        source: interval.source.clone(),
        kind: "stored measurement",
    })
}

/// Maximum probability in the outer tenth of the cavity. An occupied tail
/// there is sensitive to the reflecting boundary and disqualifies the orbital.
const MAX_EDGE_WEIGHT: f64 = 1e-3;

fn require_localized_orbital(
    label: &str,
    orbital: &str,
    energy: f64,
    edge: f64,
    r_max: f64,
) -> Result<(), String> {
    if energy < 0.0 && (0.0..=MAX_EDGE_WEIGHT).contains(&edge) {
        return Ok(());
    }
    Err(format!(
        "{label} outside the radial box range: the {orbital} orbital must be bound and have at most \
         {MAX_EDGE_WEIGHT} probability in the outer 10% of the {r_max} a0 cavity \
         (energy {energy:.5} Ha, probability {edge:.3e})"
    ))
}

/// Compute A from the four-component Brueckner orbital and M1 core response.
pub fn hyperfine_a(species: &str, state: &str) -> Result<HyperfineAOutput, String> {
    let (nucleus, charge) = NuclearData::for_species(species)
        .ok_or_else(|| format!("no evaluated nuclear data for {species:?}"))?;
    let z = nucleus.z;
    let electrons = z.checked_sub(charge).ok_or_else(|| format!("invalid charge for {species}"))?;
    let closed_shell =
        VALID_CLOSED_CORE_ELECTRONS.iter().rfind(|&&count| count <= electrons).unwrap();
    let valence = electrons - closed_shell;
    if valence != 1 {
        return Err(format!(
            "hyperfine A requires one valence electron; {species} has {valence} valence electrons"
        ));
    }
    let z_net = charge + 1;
    let core = validate_closed_core(z, z_net)?;
    let spin = nucleus.spin.value;
    if spin == 0.0 {
        return Err(format!("hyperfine A is undefined for {species}: nuclear spin is zero"));
    }
    let mu = nucleus
        .mu_n
        .as_ref()
        .filter(|mu| mu.value != 0.0)
        .ok_or_else(|| format!("no nonzero nuclear magnetic moment for {species}"))?;
    let radius = nucleus
        .r_rms_fm
        .as_ref()
        .ok_or_else(|| format!("no evaluated nuclear charge radius for {species}"))?;
    let state = StateSpec::parse(state).map_err(|err| err.to_string())?;
    if state.f.is_some()
        || state.s != 0.5
        || state.n <= state.l
        || 2.0 * (state.j - state.l as f64).abs() != 1.0
        || state.j < 0.0
    {
        return Err("hyperfine A requires a fine-structure state with J = L ± 1/2 and no F".into());
    }
    let label = state.display_label();
    let kappa = kappa_from_lj(state.l, state.j);
    let occupied = core.iter().filter(|&&(_, _, _, k)| k == kappa).count();
    let ordinal = state
        .n
        .checked_sub(state.l + 1 + occupied)
        .ok_or_else(|| format!("{label} is occupied in the closed-shell core"))?;

    let mut cfg = DcbConfig::standard(z, Some(nucleus.a), z_net);
    cfg.set_command_basis(
        DcbConfig::COMMAND_R_MAX,
        DcbConfig::COMMAND_N_SPANS,
        DcbConfig::COMMAND_L_MAX,
    );
    cfg.nuclear = NuclearModel::fermi_with_diffuseness(
        z,
        radius.value,
        DEFAULT_FERMI_SKIN_FM / (4.0 * 3.0_f64.ln()),
    );
    if state.l > cfg.l_max || ordinal >= DcbConfig::COMMAND_N_VIRT {
        return Err(format!("{label} outside the radial box basis (maximum L = {}, {} virtual orbitals per channel)", cfg.l_max, DcbConfig::COMMAND_N_VIRT));
    }
    let df = DiracFockAtom::solve(cfg);
    if !df.scf_converged {
        return Err(format!(
            "four-component Dirac-Fock failed to converge for {species} (residual {:.3e})",
            df.scf_final_dv
        ));
    }
    let r_max = df.cfg.r_max;
    let bare = df
        .spectrum
        .get(&kappa)
        .and_then(|orbitals| orbitals.get(occupied + ordinal))
        .ok_or_else(|| format!("{label} is absent from the {r_max} a0 radial box spectrum"))?;
    require_localized_orbital(
        &label,
        "Dirac-Fock",
        bare.energy_au,
        orbital_box_edge_weight(&df, bare),
        r_max,
    )?;

    let engine = SigmaInfEngine::build(
        &df,
        SigmaInfConfig {
            l_max: df.cfg.l_max,
            n_virt_per_kappa: DcbConfig::COMMAND_N_VIRT,
            core_min_energy_au: Some(DcbConfig::COMMAND_CORE_MIN_HA),
            ..Default::default()
        },
    );
    let magnetization_model = UniformBall::from_nuclear_model(&df.cfg.nuclear);
    let levels =
        compute_hfs_a_4c(&df, &engine, kappa, ordinal, spin, mu.value, magnetization_model)
            .ok_or_else(|| {
                format!("could not construct the Brueckner orbital for {species} {label}")
            })?;
    require_localized_orbital(
        &label,
        "Brueckner",
        levels.brueckner_energy_au,
        levels.brueckner_box_edge_weight,
        r_max,
    )?;
    if !levels.rpa_converged {
        return Err(format!(
            "M1 core polarization did not converge for {species} {label} (residual {:.3e})",
            levels.rpa_residual
        ));
    }
    let a_mhz = levels.a_brueckner_rpa_znorm_mhz;
    if levels.z_v <= 0.0
        || ![
            a_mhz,
            levels.a_df_mhz,
            levels.a_rpa_mhz,
            levels.a_brueckner_bare_mhz,
            levels.a_brueckner_rpa_mhz,
            levels.bohr_weisskopf_rel_shift,
            levels.z_v,
        ]
        .iter()
        .all(|x| x.is_finite())
    {
        return Err(format!("nonphysical four-component hyperfine result for {species} {label}"));
    }
    let suffix = if charge == 1 { "+" } else { "" };
    let species = format!("{}{suffix}", nucleus.isotope);
    let stored_measurement =
        load_atom(&species).ok().and_then(|atom| stored_hyperfine(&atom, &state, nucleus));
    Ok(HyperfineAOutput {
        methods: [Method::DcbHyperfine],
        species,
        state: label,
        a_mhz,
        levels_of_theory: levels,
        nuclear: NuclearInputs {
            spin,
            spin_source: nucleus.spin.source.clone(),
            mu_n: mu.value,
            sigma: mu.sigma,
            source: mu.source.clone(),
            locator: mu.locator.clone(),
            magnetization_model,
        },
        stored_measurement,
    })
}

#[cfg(all(test, feature = "embedded-data"))]
mod tests {
    use super::*;

    #[test]
    fn dirac_fock_supplies_a_fraction_of_the_correlated_hyperfine_constant() {
        let mut failures = Vec::new();
        for (species, state) in [("87Rb", "5S1/2"), ("133Cs", "6S1/2"), ("133Cs", "6P1/2")] {
            match hyperfine_a(species, state) {
                Ok(hfs) => {
                    let ratio = hfs.levels_of_theory.a_df_mhz / hfs.a_mhz;
                    if hfs.a_mhz.signum() != hfs.nuclear.mu_n.signum()
                        || !(0.35..0.95).contains(&ratio)
                    {
                        failures.push(format!(
                            "{species} {state}: A={}, mu_N={}, DF/final={ratio}",
                            hfs.a_mhz, hfs.nuclear.mu_n,
                        ));
                    }
                }
                Err(reason) => failures.push(format!("{species} {state}: {reason}")),
            }
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }

    #[test]
    fn negative_nuclear_moment_gives_negative_ground_state_a() {
        let hfs = hyperfine_a("43Ca+", "4S1/2").unwrap();
        assert!(hfs.nuclear.mu_n < 0.0 && hfs.a_mhz < 0.0);
    }

    #[test]
    fn atoms_with_two_valence_electrons_are_refused() {
        let error = hyperfine_a("88Sr", "5S1/2").unwrap_err();
        assert!(error.contains("2 valence electrons"), "{error}");
    }

    #[test]
    fn spin_zero_is_refused() {
        let error = hyperfine_a("88Sr+", "5S1/2").unwrap_err();
        assert!(error.contains("nuclear spin is zero"), "{error}");
    }

    #[test]
    fn a_state_that_does_not_fit_the_radial_box_is_refused() {
        for state in ["100S1/2", "15S1/2"] {
            let error = hyperfine_a("87Rb", state).unwrap_err();
            assert!(error.contains("radial box"), "{error}");
        }
    }
}
