use super::*;
use serde_json::json;

type Out = (Vec<LevelRow>, Vec<TransitionRow>, PolSection);

fn write_ci_fixture(cache: &Path, z: u32, clock: bool, magic: bool) {
    // Distinct spectra expose a ground-state cell that uses the clock cache by mistake.
    let oscillator = if clock { 2.5 } else { 1.0 };
    let mut ci = json!({
        "z": z,
        "n_core": z - 2,
        "r_max": 32.0,
        "r_corr": 10.0,
        "gamma_lf": 1.0,
        "ground_energy_ha": -0.5,
        "alpha0_1s0_au": 8.0,
        "alpha_core_0_au": 1.0,
        "delta_alpha_vc_1s0_0": 0.0,
        "e_1p1_cm": 20_000.0,
        "d_1s0_1p1_au": oscillator,
        "osc_1s0": [{"de_au": 0.1, "d_au": oscillator}],
        "imag_pol_1s0_au": vec![0.0; fugu::ci_rpa::DIVALENT_C6_GRID_N],
    });
    if clock {
        ci["alpha0_3p0_au"] = json!(12.0);
        ci["e_3p0_cm"] = json!(14_000.0);
        ci["osc_3p0"] = json!([{"de_au": 0.2, "d_au": 2.0}]);
        if magic {
            ci["magic_wavelength_zero_shot_nm"] = json!(810.0);
        }
    }
    let name = format!("ci_rpa_v2_z{}_m{}_zs.json", 1000 * z, usize::from(clock));
    std::fs::write(cache.join(name), serde_json::to_vec(&ci).unwrap()).unwrap();
}

fn build(species: &str, low_levels: &[&str], magic: bool) -> (Out, Option<f64>) {
    let mut data = fugu::load_atom(species).unwrap();
    let mqdt = data.mqdt.as_mut().unwrap();
    mqdt.single_series.clear();
    mqdt.coupled_d2 = None;
    mqdt.low_n_levels_cm.retain(|label, _| low_levels.contains(&label.as_str()));
    // A missing isotope mass makes the separate low-lying E1 solver reject this fixture.
    // The catalog can still use the stored resonance dipole and the precomputed reduced mass.
    data.mass_amu.value = 0.0;
    let z = data.atomic_number();
    let cache =
        std::env::temp_dir().join(format!("fugu-catalog-ci-{species}-{}", std::process::id()));
    std::fs::create_dir_all(&cache).unwrap();
    write_ci_fixture(&cache, z, true, magic);
    write_ci_fixture(&cache, z, false, magic);
    let refs = RefTable::embedded().unwrap();
    let out = divalent_sections(&data, Some(&cache), &refs).unwrap();
    let ground = magic.then(|| {
        solve_divalent_ci_rpa_cached(data.z.value, false, None, Some(&cache))
            .unwrap()
            .dynamic_pol_au(false, 1064.0)
    });
    std::fs::remove_dir_all(cache).unwrap();
    (out, ground)
}

fn sr() -> &'static (Out, Option<f64>) {
    static F: std::sync::OnceLock<(Out, Option<f64>)> = std::sync::OnceLock::new();
    F.get_or_init(|| build("88Sr", &["5_1S0", "5_1P1", "5_3P0", "5_3P1"], true))
}
fn yb() -> &'static Out {
    static F: std::sync::OnceLock<Out> = std::sync::OnceLock::new();
    F.get_or_init(|| build("174Yb", &[], true).0)
}
fn ba() -> &'static Out {
    static F: std::sync::OnceLock<Out> = std::sync::OnceLock::new();
    F.get_or_init(|| build("138Ba", &["6_1S0", "6_1P1", "6_3P0"], false).0)
}

fn pol_cell<'a>(o: &'a Out, key: &str) -> Option<&'a Cell> {
    o.2.cells.iter().find(|c| c.key == key)
}

#[test]
fn test_ground_state_cells_use_the_ground_state_solve_like_fugu_pol() {
    let (out, ground) = sr();
    let c = pol_cell(out, "pol.5_1S0.alpha_scalar_au@1064").unwrap();
    let expected = ground.unwrap();
    assert!(
        (c.value - expected).abs() < 1.0e-12,
        "cached ground-state polarizability mismatch: {} vs {expected}",
        c.value
    );
}

#[test]
fn test_sr_magic_is_ab_initio_and_bracketed() {
    let c = pol_cell(&sr().0, "clock.1S0-3P0.magic_wavelength_nm").unwrap();
    assert_eq!(c.method, Method::AbInitio);
    assert_eq!(c.value, 810.0);
    let r = c.reference.as_ref().unwrap();
    assert!((r.value - 813.427373).abs() < 1e-9);
    assert!(r.unc.is_none());
    assert!(r.citation.contains("Pucher"));
    assert!(c.unc.is_some() && c.bracket == r.unc.is_some_and(|u| u < c.unc.unwrap()));
    assert!(!c.bracket);
    assert_eq!(c.cmd, "fugu tuneout 88Sr --ab-initio-ci --zero-shot --json");
}

#[test]
fn test_sr_energy_is_nist_reference_not_primary_for_3p1() {
    let (levels, _, _) = &sr().0;
    let row = levels.iter().find(|r| r.state == "5_3P1").unwrap();
    assert!(row.omitted.iter().any(|(q, _)| q == "energy_cm"));
    assert!(row.cells.iter().all(|c| !c.key.ends_with("energy_cm")));
    assert!(row.cells.iter().any(|c| c.key == "levels.5_3P1.lifetime_us"));
    // Because this fixture sets `mass_amu = 0.0` to disable the low-n DEA solver, correlated
    // `lande_gj` is honestly omitted with the solver error instead of silently falling back to LS.
    assert!(row.omitted.iter().any(|(q, r)| q == "lande_gj" && r.contains("correlated Lande g_J")));
    assert!(row.cells.iter().all(|c| c.key != "levels.5_3P1.lande_gj"));
    let p1 = levels.iter().find(|r| r.state == "5_1P1").unwrap();
    let e = p1.cells.iter().find(|c| c.key == "levels.5_1P1.energy_cm").unwrap();
    assert_eq!(e.method, Method::AbInitio);
    assert_eq!(e.value, 20_000.0);
    let r = e.reference.as_ref().unwrap();
    assert!((r.value - 21698.452).abs() < 1e-9 && r.citation == "NIST ASD");
}

#[test]
fn test_yb_ground_static_pol_has_sigma() {
    let c = pol_cell(yb(), "pol.6_1S0.alpha_scalar_au@static").unwrap();
    assert!(c.unc.is_some_and(f64::is_finite) && c.value.is_finite());
    assert!(pol_cell(yb(), "pol.6_3P0.alpha_scalar_au@813").is_some());
    assert!(yb().1.iter().any(|t| t.lower == "6_1S0" && t.upper == "6_1P1"));
}

#[test]
fn test_ba_energy_reasons_blame_ci_only_for_clock_states() {
    let o = ba();
    let reason = |state: &str| {
        let row = o.0.iter().find(|r| r.state == state).unwrap();
        row.omitted.iter().find(|(q, _)| q == "energy_cm").unwrap().1.as_str()
    };
    assert!(reason("6_1P1").contains("CI+RPA unavailable"));
    assert!(reason("6_3P0").contains("CI+RPA unavailable"));
    assert_eq!(reason("6_1S0"), "input value (NIST); no ab initio mode");
}

#[test]
fn test_catalog_ci_cells_follow_clock_availability() {
    for ((levels, transitions, pol), available) in [(&sr().0, true), (ba(), false)] {
        assert_eq!(!pol.cells.is_empty(), available);
        assert_eq!(!transitions.is_empty(), available);
        assert_eq!(
            levels.iter().any(|r| r.cells.iter().any(|c| c.key.ends_with("energy_cm"))),
            available
        );
    }
    assert!(ba().2.omitted.iter().any(|(q, r)| q == "clock" && r.contains("magic")));
}

#[test]
fn test_dea_low_n_lifetime_reports_no_sigma_and_never_brackets() {
    let mut data = fugu::load_atom("88Sr").unwrap();
    let mqdt = data.mqdt.as_mut().unwrap();
    mqdt.single_series.clear();
    mqdt.coupled_d2 = None;
    mqdt.low_n_levels_cm.retain(|label, _| label == "5_1S0" || label == "5_3P1");
    let cfg = fugu::LowNE1Config::default();
    let inputs = serde_json::to_vec(&(&cfg, Some(&mqdt.low_n_levels_cm))).unwrap();
    let hash = inputs
        .iter()
        .fold(0xcbf29ce484222325_u64, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x100000001b3));
    let cache = std::env::temp_dir().join(format!("fugu-catalog-dea-sigma-{}", std::process::id()));
    std::fs::create_dir_all(&cache).unwrap();
    write_ci_fixture(&cache, 38, true, true);
    write_ci_fixture(&cache, 38, false, true);
    let table = fugu::LowNE1Table {
        z: 38,
        mass_number: 88,
        method: fugu::Method::DeaEomCcsd,
        config: cfg,
        states: vec![
            fugu::LowNState {
                label: Some("5_1S0".into()),
                j: 0,
                parity: 0,
                root: 0,
                e_ci_cm: 0.0,
                e_ref_cm: Some(0.0),
                dominant_l: (0, 0),
                dominant_weight: 0.95,
                g_j: Some(0.0),
            },
            fugu::LowNState {
                label: Some("5_3P1".into()),
                j: 1,
                parity: 1,
                root: 0,
                e_ci_cm: 14504.3,
                e_ref_cm: Some(14504.3),
                dominant_l: (0, 1),
                dominant_weight: 0.95,
                g_j: Some(1.499),
            },
        ],
        amplitudes: vec![(0, 1, 0.150)],
        e2_amplitudes: Vec::new(),
        m1_amplitudes: Vec::new(),
        clock_quench_couplings: Vec::new(),
        basis_spread_rel: None,
    };
    let name = format!("divalent_low_n_e1_v14_z38_a88_{hash:016x}.json");
    std::fs::write(cache.join(name), serde_json::to_vec(&table).unwrap()).unwrap();

    let refs = RefTable::embedded().unwrap();
    let (levels, _, _) = divalent_sections(&data, Some(&cache), &refs).unwrap();
    std::fs::remove_dir_all(cache).unwrap();

    let row = levels.iter().find(|r| r.state == "5_3P1").unwrap();
    let tau = row.cells.iter().find(|c| c.key == "levels.5_3P1.lifetime_us").unwrap();
    assert!(tau.value.is_finite() && tau.value > 0.0);
    assert!(
        tau.unc.is_none() && !tau.bracket,
        "DEA-backed lifetime cell must report no sigma and never bracket: {tau:?}"
    );
    let gj = row.cells.iter().find(|c| c.key == "levels.5_3P1.lande_gj").unwrap();
    assert!((gj.value - 1.499).abs() < 1e-12);
}
