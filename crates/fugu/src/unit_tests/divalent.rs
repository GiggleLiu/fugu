use super::*;
use crate::{load_atom, LowNState, StateSpec};

fn sr() -> &'static DivalentAtom {
    static ATOM: OnceLock<DivalentAtom> = OnceLock::new();
    ATOM.get_or_init(|| {
        let atom = DivalentAtom::new(load_atom("88Sr").unwrap()).unwrap();
        let levels = &atom.data.mqdt.as_ref().unwrap().low_n_levels_cm;
        let states: Vec<_> = levels
            .iter()
            .map(|(label, &energy)| {
                let term = StateSpec::parse(label).unwrap();
                LowNState {
                    label: Some(label.clone()),
                    j: term.j as usize,
                    parity: term.l % 2,
                    root: 0,
                    e_ci_cm: energy,
                    e_ref_cm: Some(energy),
                    dominant_l: (0, term.l),
                    dominant_weight: 1.0,
                }
            })
            .collect();
        let index = |label| levels.keys().position(|key| key == label).unwrap();
        let amplitudes = [
            ("5_3P0", "6_3S1"),
            ("5_1S0", "5_1P1"),
            ("5_1S0", "5_3P1"),
            ("4_1D2", "5_1P1"),
            ("4_1D2", "5_3P1"),
            ("4_1D2", "5_3P2"),
            ("4_3D1", "5_1P1"),
            ("4_3D2", "5_1P1"),
        ]
        .map(|(a, b)| {
            let (a, b) = (index(a), index(b));
            (a.min(b), a.max(b), 1.0)
        })
        .to_vec();
        // Dispatch only needs a populated CI table. The CI solver has its own tests.
        atom.low_n_e1
            .set(Ok(LowNE1Table {
                z: 38,
                mass_number: 88,
                config: LowNE1Config::default(),
                states,
                amplitudes,
                basis_spread_rel: None,
            }))
            .unwrap();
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
    let d_lifetime = sr().compute_lifetime(4, 2, 0, 2.0, 0.0).unwrap();
    assert!(d_lifetime.tau_radiative_us.is_finite() && d_lifetime.tau_radiative_us > 0.0);
    for label in ["5_3P1", "5_3P2"] {
        assert!(
            d_lifetime.top_channels.iter().any(|c| c.final_state == label && c.rate_s_inv > 0.0),
            "{label}"
        );
    }

    let lifetime = sr().compute_lifetime(5, 1, 0, 1.0, 0.0).unwrap();
    for label in ["4_1D2", "4_3D1", "4_3D2"] {
        assert!(
            lifetime.top_channels.iter().any(|c| c.final_state == label && c.rate_s_inv > 0.0),
            "{label}"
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
                assert_eq!(dispatched.abs(), 1.0);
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
    for b in ["6_1P1", "6_3P1"] {
        assert_eq!(source(&atom, "6_1S0", b), E1Source::StoredLiterature);
    }
}
