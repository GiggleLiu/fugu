use super::*;
use crate::{list_atoms, load_atom, low_n_e1_supported, solve_low_n_e1, StateSpec};
use std::collections::BTreeMap;

fn populate_ci(atom: &DivalentAtom, levels: &BTreeMap<String, f64>, config: &LowNE1Config) {
    let table = solve_low_n_e1(
        atom.data.atomic_number(),
        atom.data.mass_amu.value.round() as u32,
        Some(levels),
        config,
    )
    .unwrap_or_else(|err| panic!("{}: {err}", atom.data.species));
    atom.low_n_e1.set(Ok(table)).unwrap();
}

fn compact_ci_config() -> LowNE1Config {
    LowNE1Config {
        n_spans: 20,
        l_max: 3,
        n_orb_per_kappa: 3,
        n_roots_per_sector: 2,
        dress_rpa: false,
        brueckner_z_norm: false,
        ..LowNE1Config::default()
    }
}

fn sr() -> &'static DivalentAtom {
    static ATOM: OnceLock<DivalentAtom> = OnceLock::new();
    ATOM.get_or_init(|| {
        let atom = DivalentAtom::new(load_atom("88Sr").unwrap()).unwrap();
        let levels = &atom.data.mqdt.as_ref().unwrap().low_n_levels_cm;
        populate_ci(&atom, levels, &compact_ci_config());
        atom
    })
}

fn level(atom: &DivalentAtom, name: &str) -> DivalentLevel {
    let state = StateSpec::parse(name).unwrap();
    atom.level(state.n, state.l, state.s as usize, state.j).unwrap()
}

fn source(atom: &DivalentAtom, a: &str, b: &str) -> E1Source {
    atom.e1_source(&level(atom, a), &level(atom, b))
}

#[test]
fn test_sr_e1_dispatch_sources() {
    for (a, b, expected) in [
        ("5_3P0", "6_3S1", E1Source::Ci),
        ("5_1S0", "5_1P1", E1Source::Ci),
        ("5_1S0", "5_3P1", E1Source::Ci),
        ("4_1D2", "5_1P1", E1Source::Ci),
        ("5_3P2", "7_3S1", E1Source::CoulombLowLevel),
        ("5_1P1", "30_1D2", E1Source::CoulombLowLevel),
        ("40_3S1", "41_3P0", E1Source::Coulomb),
    ] {
        let (a, b) = (level(sr(), a), level(sr(), b));
        assert_eq!(sr().e1_source(&a, &b), expected, "{a:?} {b:?}");
        if matches!(expected, E1Source::Coulomb | E1Source::CoulombLowLevel) {
            assert_eq!(
                sr().reduced_e1(&a, &b).to_bits(),
                DivalentAtom::coulomb_e1(&a, &b).to_bits()
            );
        }
    }
}

#[test]
fn test_sr_lifetimes_include_expected_decay_channels() {
    let atom = sr();
    let d_lifetime = atom.compute_lifetime(4, 2, 0, 2.0, 0.0).unwrap();
    assert!(d_lifetime.tau_radiative_us.is_finite() && d_lifetime.tau_radiative_us > 0.0);
    let p_lifetime = atom.compute_lifetime(5, 1, 0, 1.0, 0.0).unwrap();
    for (upper, lower, channels) in [
        ("4_1D2", "5_3P1", &d_lifetime.top_channels),
        ("4_1D2", "5_3P2", &d_lifetime.top_channels),
        ("5_1P1", "4_1D2", &p_lifetime.top_channels),
        ("5_1P1", "4_3D1", &p_lifetime.top_channels),
        ("5_1P1", "4_3D2", &p_lifetime.top_channels),
    ] {
        let (a, b) = (level(atom, upper), level(atom, lower));
        assert_eq!(atom.e1_source(&a, &b), E1Source::Ci, "{upper} to {lower}");
        let amplitude = atom.reduced_e1(&a, &b);
        eprintln!("88Sr {upper} to {lower}: {amplitude:+.9e} e a0");
        assert!(amplitude.abs() > 1.0e-6, "{upper} to {lower}: {amplitude:e} e a0");
        assert!(
            channels.iter().any(|c| c.final_state == lower && c.rate_s_inv > 0.0),
            "{upper} to {lower}"
        );
    }
}

#[test]
fn test_ci_e1_sign_follows_coulomb_convention() {
    let sr = sr();
    let mut signs = [false; 2];
    let mut data = sr.data.clone();
    let labels = std::mem::take(&mut data.mqdt.as_mut().unwrap().low_n_levels_cm);
    let coulomb = DivalentAtom::new_data_free(data).unwrap();
    // Resolve levels with the original catalog and remove only dispatch to the CI table.
    for a in labels.keys().map(|label| level(sr, label)) {
        for b in labels.keys().map(|label| level(sr, label)) {
            if sr.e1_source(&a, &b) == E1Source::Ci {
                let baseline = coulomb.reduced_e1(&a, &b);
                let expected_negative = baseline != 0.0 && baseline.is_sign_negative();
                let dispatched = sr.reduced_e1(&a, &b);
                let table = sr.low_n_e1.get().unwrap().as_ref().unwrap();
                let ci = table.amplitude(&a.display_label(), &b.display_label()).unwrap();
                assert_eq!(dispatched.abs(), ci.abs());
                signs[usize::from(expected_negative)] = true;
                assert_eq!(
                    dispatched.is_sign_negative(),
                    expected_negative,
                    "{} {}",
                    a.display_label(),
                    b.display_label(),
                );
            }
        }
    }
    assert!(signs.into_iter().all(|seen| seen));
}

#[test]
fn test_open_core_e1_dispatch_uses_literature() {
    let atom = DivalentAtom::new(load_atom("174Yb").unwrap()).unwrap();
    for (b, literature) in [("6_1P1", 4.148_f64), ("6_3P1", 0.544_f64)] {
        assert_eq!(source(&atom, "6_1S0", b), E1Source::StoredLiterature);
        assert_eq!(
            atom.reduced_e1(&level(&atom, "6_1S0"), &level(&atom, b)).to_bits(),
            literature.to_bits(),
            "{b}"
        );
    }
}

#[test]
#[ignore = "all-species CI solve, run with make validate-physics"]
fn test_stored_table_has_no_entry_a_table_replaces() {
    for data in list_atoms().unwrap() {
        let z = data.atomic_number();
        if data.mqdt.is_none() || !low_n_e1_supported(z) || data.is_one_valence() {
            continue;
        }
        let atom = DivalentAtom::new(data).unwrap();
        let n = atom.ground_n();
        let ground = format!("{n}_1S0");
        let singlet = format!("{n}_1P1");
        let triplet = format!("{n}_3P1");
        let catalog = &atom.data.mqdt.as_ref().unwrap().low_n_levels_cm;
        let levels = [&ground, &singlet, &triplet]
            .into_iter()
            .map(|label| (label.clone(), catalog[label]))
            .collect();
        populate_ci(&atom, &levels, &compact_ci_config());
        let atom = &atom;
        for excited in [&singlet, &triplet] {
            let (a, b) = (level(atom, &ground), level(atom, excited));
            let amp = atom.reduced_e1(&a, &b);
            assert_eq!(atom.e1_source(&a, &b), E1Source::Ci, "{} {excited}", atom.data.species);
            assert!(amp.abs() > 1.0e-6, "{} {excited}: {amp:e} e a0", atom.data.species);
        }
    }
}
