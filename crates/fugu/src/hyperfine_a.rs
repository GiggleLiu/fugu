//! Magnetic dipole A and electric quadrupole B for a bound valence electron.

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::atoms::{load_atom, AtomData};
use crate::constants::StateSpec;
use crate::dcb::all_order::{
    residual_converged, solve_ccsd_core, solve_ccsd_valence, CoulombSpace, LccsdConfig,
};
use crate::dcb::bspline::{kappa_from_lj, l_from_kappa, DiracSpinor};
use crate::dcb::cc::driver::EA_CHANNELS;
use crate::dcb::cc::ea::{EaHamiltonian, EaTensor};
use crate::dcb::dirac_fock::{
    validate_closed_core, DcbConfig, DiracFockAtom, VALID_CLOSED_CORE_ELECTRONS,
};
use crate::dcb::fno::{build_fno_coulomb_space_with_multipoles, FnoConfig};
use crate::dcb::hyperfine::{
    a_mhz, b_mhz, orbital_box_edge_weight, reduced_e2_hfs, reduced_e2_hfs_matrix, reduced_m1,
    reduced_m1_matrix, NuclearMagnetizationModel, UniformBall,
};
use crate::dcb::nucleus::{NuclearModel, DEFAULT_FERMI_SKIN_FM};
use crate::nuclear_data::{NuclearData, NuclearRecord};
use crate::Method;

#[derive(Debug, Clone, Serialize)]
pub struct NuclearInputs {
    pub spin: f64,
    pub spin_source: String,
    pub mu_n: f64,
    pub sigma: Option<f64>,
    pub source: String,
    pub locator: String,
    pub q_barn: Option<f64>,
    pub q_sigma: Option<f64>,
    pub q_source: Option<String>,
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
    pub a_df_mhz: f64,
    pub b_mhz: Option<f64>,
    pub b_df_mhz: Option<f64>,
    pub b_reason: Option<String>,
    pub bohr_weisskopf_rel_shift: f64,
    pub ccsd_converged: bool,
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

/// Compute magnetic dipole A and, where defined, electric quadrupole B.
pub fn hyperfine_a(species: &str, state: &str) -> Result<HyperfineAOutput, String> {
    #[cfg(not(target_arch = "wasm32"))]
    let cache = crate::core_df::default_cache_dir();
    #[cfg(target_arch = "wasm32")]
    let cache: Option<std::path::PathBuf> = None;
    hyperfine_a_with_cache(species, state, cache.as_deref())
}

/// Compute hyperfine constants, optionally reusing a disk-cached EA-EOM-CCSD table.
pub fn hyperfine_a_with_cache(
    species: &str,
    state: &str,
    cache_dir: Option<&Path>,
) -> Result<HyperfineAOutput, String> {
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
    cfg.r_max = DcbConfig::COMMAND_R_MAX;
    cfg.n_spans = DcbConfig::COMMAND_N_SPANS;
    cfg.l_max = 3;
    cfg.nuclear = NuclearModel::fermi_with_diffuseness(
        z,
        radius.value,
        DEFAULT_FERMI_SKIN_FM / (4.0 * 3.0_f64.ln()),
    );
    if state.l > cfg.l_max || ordinal >= DcbConfig::COMMAND_N_VIRT {
        return Err(format!("{label} outside the radial box basis (maximum L = {}, {} virtual orbitals per channel)", cfg.l_max, DcbConfig::COMMAND_N_VIRT));
    }
    let q = nucleus.q_barn.as_ref();
    let q_value = q.map(|q| q.value);
    let magnetization_model = UniformBall::from_nuclear_model(&cfg.nuclear);
    let principal = !core.is_empty() && ordinal == 0 && EA_CHANNELS.contains(&kappa);
    let targets =
        if principal { EA_CHANNELS.map(|k| (k, 0)).to_vec() } else { vec![(kappa, ordinal)] };
    #[cfg(not(target_arch = "wasm32"))]
    let box_cfg = (cfg.r_max, cfg.n_spans, cfg.l_max);
    let solve = || solve_hyperfine_table(cfg, (kappa, ordinal), &targets, spin, mu.value, q_value);
    #[cfg(not(target_arch = "wasm32"))]
    let table = if let Some(dir) = cache_dir {
        let key = (
            env!("CARGO_PKG_VERSION"),
            z,
            nucleus.a,
            charge,
            radius.value,
            spin,
            mu.value,
            q_value,
            box_cfg,
            &targets,
        );
        let inputs = serde_json::to_vec(&key).map_err(|err| err.to_string())?;
        let hash = crate::disk_cache::fnv1a(&inputs);
        let path =
            dir.join(format!("hyperfine_ccsd_v1_z{z}_a{}_q{charge}_{hash:016x}.json", nucleus.a));
        let cached = std::fs::read(&path)
            .ok()
            .and_then(|bytes| serde_json::from_slice::<HyperfineTable>(&bytes).ok())
            .filter(|table| targets.iter().all(|(k, _)| table.contains_key(k)));
        if let Some(table) = cached {
            table
        } else {
            let table = solve()?;
            serde_json::to_vec(&table)
                .ok()
                .and_then(|bytes| {
                    let cached = serde_json::from_slice(&bytes).ok()?;
                    let _ = crate::disk_cache::write_atomic(&path, dir, &bytes);
                    Some(cached)
                })
                .unwrap_or(table)
        }
    } else {
        solve()?
    };
    #[cfg(target_arch = "wasm32")]
    let table = {
        let _ = cache_dir;
        solve()?
    };
    let constants = table[&kappa].as_ref().map_err(Clone::clone)?;
    let b_reason = if state.j < 1.0 {
        Some("J < 1 (no electric quadrupole interaction)")
    } else if spin < 1.0 {
        Some("I < 1 (no nuclear electric quadrupole moment)")
    } else if q.is_none() {
        Some("no evaluated nuclear quadrupole moment Q_barn")
    } else {
        None
    };
    let suffix = if charge == 1 { "+" } else { "" };
    let species = format!("{}{suffix}", nucleus.isotope);
    let stored_measurement =
        load_atom(&species).ok().and_then(|atom| stored_hyperfine(&atom, &state, nucleus));
    Ok(HyperfineAOutput {
        methods: [if core.is_empty() { Method::DiracFock } else { Method::EaEomCcsd }],
        species,
        state: label,
        a_mhz: constants.a_mhz,
        a_df_mhz: constants.a_df_mhz,
        b_mhz: constants.b_mhz,
        b_df_mhz: constants.b_df_mhz,
        b_reason: b_reason.map(str::to_owned),
        bohr_weisskopf_rel_shift: constants.bohr_weisskopf_rel_shift,
        ccsd_converged: true,
        nuclear: NuclearInputs {
            spin,
            spin_source: nucleus.spin.source.clone(),
            mu_n: mu.value,
            sigma: mu.sigma,
            source: mu.source.clone(),
            locator: mu.locator.clone(),
            q_barn: q_value,
            q_sigma: q.and_then(|q| q.sigma),
            q_source: q.map(|q| q.source.clone()),
            magnetization_model,
        },
        stored_measurement,
    })
}

#[derive(Debug, Serialize, Deserialize)]
struct HyperfineConstants {
    a_mhz: f64,
    a_df_mhz: f64,
    b_mhz: Option<f64>,
    b_df_mhz: Option<f64>,
    bohr_weisskopf_rel_shift: f64,
}

// An unbound or nonlocal orbital in one channel need not invalidate the others.
type HyperfineTable = BTreeMap<i32, Result<HyperfineConstants, String>>;

fn localized_df_orbital(
    df: &DiracFockAtom,
    kappa: i32,
    ordinal: usize,
) -> Result<&DiracSpinor, String> {
    let occupied = df.core_orbitals.iter().filter(|o| o.kappa == kappa).count();
    let r_max = df.cfg.r_max;
    let l = l_from_kappa(kappa);
    let n = l + 1 + occupied + ordinal;
    let label = format!("{n}{}{}/2", crate::constants::l_letter(l), 2 * kappa.abs() - 1);
    let bare = df
        .spectrum
        .get(&kappa)
        .and_then(|orbitals| orbitals.get(occupied + ordinal))
        .ok_or_else(|| format!("{label} is absent from the {r_max} a0 radial box spectrum"))?;
    require_localized_orbital(
        &label,
        "Dirac-Fock",
        bare.energy_au,
        orbital_box_edge_weight(df, bare),
        r_max,
    )?;
    Ok(bare)
}

fn solve_hyperfine_table(
    cfg: DcbConfig,
    requested: (i32, usize),
    targets: &[(i32, usize)],
    spin: f64,
    mu: f64,
    q: Option<f64>,
) -> Result<HyperfineTable, String> {
    let df = DiracFockAtom::solve(cfg);
    if !df.scf_converged {
        return Err(format!(
            "four-component Dirac-Fock failed to converge (residual {:.3e})",
            df.scf_final_dv
        ));
    }
    let (kappa, ordinal) = requested;
    let bare = localized_df_orbital(&df, kappa, ordinal)?;
    let ball = UniformBall::from_nuclear_model(&df.cfg.nuclear);
    let point = NuclearMagnetizationModel::Point;
    let quadrupole = UniformBall::quadrupole_from_nuclear_model(&df.cfg.nuclear);
    let q = q.filter(|_| spin >= 1.0);
    if df.core_orbitals.is_empty() {
        let j = bare.j;
        let a = a_mhz(reduced_m1(&df, bare, bare, ball), j, spin, mu);
        let a_point = a_mhz(reduced_m1(&df, bare, bare, point), j, spin, mu);
        let b = q
            .filter(|_| j >= 1.0)
            .map(|q| b_mhz(j, q, reduced_e2_hfs(&df, bare, bare, quadrupole)));
        return Ok(BTreeMap::from([(kappa, hyperfine_constants(a, a, a_point, b, b))]));
    }

    let l_max = df.cfg.l_max;
    let occupied_l = df.core_orbitals.iter().map(|o| o.l).max().unwrap_or(0);
    let n_fno = 8.max(ordinal + 2);
    let mut solver_cfg = LccsdConfig {
        l_max,
        k_max: 2 * l_max.max(occupied_l),
        n_virt_per_kappa: 24.max(n_fno + 1),
        core_min_energy_au: None,
        kernel_rank_tol: 1e-12,
        max_iters: 160,
        tol: 1e-10,
        ..Default::default()
    };
    let full = CoulombSpace::build(&df, &solver_cfg);
    let targets_in_space: Vec<_> = targets
        .iter()
        .copied()
        .filter(|&(k, ord)| full.virt_by_kap.get(&k).is_some_and(|orbs| ord < orbs.len()))
        .collect();
    let fno = FnoConfig {
        compute_fno_mp2_diagnostics: false,
        kernel_rank_tol: solver_cfg.kernel_rank_tol,
        ..FnoConfig::for_valence_states(&targets_in_space, l_max, n_fno, None)
    };
    let cs = build_fno_coulomb_space_with_multipoles(&df, &full, &fno, solver_cfg.k_max).cs_fno;
    drop(full);
    solver_cfg.n_virt_per_kappa = n_fno;
    let cc = solve_ccsd_core(&cs, &solver_cfg);
    if !cc.is_converged() {
        return Err(format!(
            "CCSD core failed to converge (residual {:.3e})",
            cc.core.final_residual
        ));
    }
    let base = EaHamiltonian::new(&cs, &cc, kappa).map_err(|err| err.to_string())?;
    let m1_ball = reduced_m1_matrix(&df, &cs, ball);
    let m1_point = reduced_m1_matrix(&df, &cs, point);
    let e2 = q.map(|q| (q, reduced_e2_hfs_matrix(&df, &cs, quadrupole)));

    let solve_channel = |k, ord| -> anyhow::Result<HyperfineConstants> {
        let bare = localized_df_orbital(&df, k, ord).map_err(anyhow::Error::msg)?;
        let v_idx =
            cs.virt_by_kap.get(&k).and_then(|orbs| orbs.get(ord)).copied().ok_or_else(|| {
                anyhow::anyhow!("EA orbital kappa={k}, ordinal={ord} is absent from the FNO basis")
            })?;
        let other_sector;
        let sector = if k == kappa {
            &base
        } else {
            other_sector = base.with_symmetry(k)?;
            &other_sector
        };
        let valence = solve_ccsd_valence(&cs, &cc, v_idx, &solver_cfg);
        anyhow::ensure!(
            residual_converged(valence.final_residual, solver_cfg.tol),
            "EA kappa={k}, ordinal={ord} failed to converge (residual {:.3e})",
            valence.final_residual
        );
        let root = sector.root(&valence)?;
        anyhow::ensure!(
            root.energy < 0.0,
            "EA root kappa={k}, ordinal={ord} is unbound (energy {:.5} Ha)",
            root.energy
        );
        let moment = |rank, matrix: &[f64]| {
            Ok::<_, anyhow::Error>(
                EaTensor::new(sector, sector, rank, matrix)?.moment(&root.left, &root.right),
            )
        };
        let j = bare.j;
        let a = a_mhz(moment(1, &m1_ball)?, j, spin, mu);
        let a_df = a_mhz(reduced_m1(&df, bare, bare, ball), j, spin, mu);
        let a_point = a_mhz(moment(1, &m1_point)?, j, spin, mu);
        let (b, b_df) = if let Some((q, matrix)) = e2.as_ref().filter(|_| j >= 1.0) {
            (
                Some(b_mhz(j, *q, moment(2, matrix)?)),
                Some(b_mhz(j, *q, reduced_e2_hfs(&df, bare, bare, quadrupole))),
            )
        } else {
            (None, None)
        };
        hyperfine_constants(a, a_df, a_point, b, b_df).map_err(anyhow::Error::msg)
    };
    Ok(targets
        .iter()
        .map(|&(k, ord)| (k, solve_channel(k, ord).map_err(|err| err.to_string())))
        .collect())
}

fn hyperfine_constants(
    a: f64,
    a_df: f64,
    a_point: f64,
    b: Option<f64>,
    b_df: Option<f64>,
) -> Result<HyperfineConstants, String> {
    let shift = if a_point != 0.0 { (a - a_point) / a_point } else { 0.0 };
    if ![a, a_df, a_point, shift].into_iter().chain(b).chain(b_df).all(f64::is_finite) {
        return Err("nonphysical four-component hyperfine result".into());
    }
    Ok(HyperfineConstants {
        a_mhz: a,
        a_df_mhz: a_df,
        b_mhz: b,
        b_df_mhz: b_df,
        bohr_weisskopf_rel_shift: shift,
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
                    let ratio = hfs.a_df_mhz / hfs.a_mhz;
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
    fn hydrogen_uses_dirac_fock_and_excited_lithium_ordinal_one_converges() {
        let h = hyperfine_a("1H", "1S1/2").unwrap();
        assert_eq!(h.methods, [Method::DiracFock]);
        assert!((h.a_mhz - 1420.4).abs() < 5.0, "1H 1S1/2 A = {} MHz", h.a_mhz);
        assert_eq!(h.b_mhz, None);

        let li = hyperfine_a("7Li", "3S1/2").unwrap();
        assert_eq!(li.methods, [Method::EaEomCcsd]);
        assert!((li.a_mhz - 93.1).abs() < 3.0, "7Li 3S1/2 A = {} MHz", li.a_mhz);
    }

    #[test]
    fn a_state_that_does_not_fit_the_radial_box_is_refused() {
        for state in ["100S1/2", "15S1/2"] {
            let error = hyperfine_a("87Rb", state).unwrap_err();
            assert!(error.contains("radial box"), "{error}");
        }
    }
}
