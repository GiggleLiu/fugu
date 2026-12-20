use super::*;
use fugu::atoms::QuantumDefectTable;
use fugu::AtomData;
use std::path::Path;
use std::sync::OnceLock;

struct Fixture {
    levels: Vec<LevelRow>,
    transitions: Vec<TransitionRow>,
    anchors: Vec<f64>,
    p32_calibrated: f64,
}

fn build(data: AtomData, anchors: Vec<f64>) -> Fixture {
    let atom = AlkaliAtom::new_with_cache(data, None).unwrap();
    let refs = RefTable::load(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/catalog_test_references.json"),
    )
    .unwrap();
    Fixture {
        levels: one_valence_levels(&atom, &refs, None),
        transitions: one_valence_transitions(&atom, &refs),
        anchors,
        p32_calibrated: atom.level(atom.data.n_base(1), 1, 1.5).binding_energy_cm,
    }
}

fn hydrogen_data() -> AtomData {
    let mut data = fugu::load_atom("1H").unwrap();
    let rmu = data.r_mu_cm.value;
    let low_n_anchors = &mut data.quantum_defects.as_mut().unwrap().low_n_anchors;
    *low_n_anchors = [
        ("1S1/2".into(), (rmu - 1.0, "ground test anchor".into())),
        ("2P1/2".into(), (rmu / 4.0 + 1.0, "D1 test anchor".into())),
        ("2P3/2".into(), (rmu / 4.0 - 1.0, "D2 test anchor".into())),
    ]
    .into();
    data
}

fn hydrogen() -> &'static Fixture {
    static F: OnceLock<Fixture> = OnceLock::new();
    F.get_or_init(|| {
        let mut data = hydrogen_data();
        let low_n_anchors = &mut data.quantum_defects.as_mut().unwrap().low_n_anchors;
        let anchors = low_n_anchors.values().map(|(value, _)| *value).collect();
        low_n_anchors.remove("2P1/2");
        build(data, anchors)
    })
}

fn he_ion() -> &'static Fixture {
    static F: OnceLock<Fixture> = OnceLock::new();
    F.get_or_init(|| {
        let mut data = AtomData::ab_initio(2, 4.0, 1).unwrap();
        let energies = [4.0 * data.r_mu_cm.value, 4.0 * data.r_mu_cm.value / 9.0];
        let source = "Coulomb binding energies for the test fixture";
        data.quantum_defects = Some(QuantumDefectTable {
            source: source.into(),
            convention: Default::default(),
            n_min_by_series: Default::default(),
            series_meta: Default::default(),
            series: Default::default(),
            low_n_anchors: ["1S1/2", "3D5/2"]
                .into_iter()
                .zip(energies)
                .map(|(label, value)| (label.into(), (value, source.into())))
                .collect(),
            low_n_anchor_unc_cm: Default::default(),
        });
        build(data, energies.into())
    })
}

#[test]
fn test_levels_have_ab_initio_primary_and_reference_bracket() {
    let rows = &hydrogen().levels;
    let p32 = rows.iter().find(|r| r.state == "2P3/2").unwrap();
    let e = p32.cells.iter().find(|c| c.key.ends_with("binding_energy_cm")).unwrap();
    assert_eq!(e.method, Method::AbInitio);
    assert!(e.bracket);
    let r = e.reference.as_ref().unwrap();
    assert!((r.value - hydrogen().p32_calibrated).abs() < 0.01);
    assert!(!r.citation.is_empty());
    assert!(e.cmd.contains("--ab-initio"));
    assert_eq!(e.key, "levels.2P3/2.binding_energy_cm");
}

#[test]
fn test_multielectron_principal_levels_use_correlated_ea_eom_ccsd() {
    let data = fugu::load_atom("7Li").unwrap();
    let atom = AlkaliAtom::new_with_cache(data, None).unwrap();
    let refs = RefTable::load(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/catalog_test_references.json"),
    )
    .unwrap();
    let rows = one_valence_levels(&atom, &refs, None);
    let ground = rows.iter().find(|r| r.state == "2S1/2").unwrap();
    let e = ground.cells.iter().find(|c| c.key == "levels.2S1/2.binding_energy_cm").unwrap();
    assert_eq!(e.method, Method::AbInitio);
    assert!(e.unc.is_some_and(|u| u > 0.0), "EA-EOM-CCSD catalog level must carry non-null sigma");
    assert!(e.bracket, "EA-EOM-CCSD ground level should bracket the measured anchor");
    assert!(e.cmd.contains("fugu dcb") && e.cmd.contains("--cc"), "unexpected cmd: {}", e.cmd);
    assert!(
        e.json_path.starts_with("states.") && e.json_path.ends_with(".energy_cm"),
        "unexpected json_path: {}",
        e.json_path
    );
    assert!(e.value.is_finite() && e.value > 0.0, "expected finite positive binding energy");
}

#[test]
fn test_anchor_source_rejects_empty_and_circular_tags() {
    let mut data = hydrogen_data();
    let qd = data.quantum_defects.as_mut().unwrap();
    qd.low_n_anchors.get_mut("2P3/2").unwrap().1 = "ARC 3.10".into();
    qd.low_n_anchors.get_mut("1S1/2").unwrap().1 = " ".into();
    let atom = AlkaliAtom::new_with_cache(data, None).unwrap();
    let st = |n, l, j: f64| State { n, l, j, label: label(n, l, j), eb_cm: 0.0 };
    assert_eq!(anchor_source(&atom, &st(2, 1, 1.5)), None);
    assert_eq!(anchor_source(&atom, &st(1, 0, 0.5)), None);
    assert!(anchor_source(&atom, &st(2, 1, 0.5)).is_some());
}

#[test]
fn test_levels_omit_ground_lifetime_and_report_excited_lifetime() {
    let rows = &hydrogen().levels;
    let s = rows.iter().find(|r| r.state == "1S1/2").unwrap();
    assert!(s.omitted.iter().any(|(q, _)| q == "lifetime_us"));
    let p = rows.iter().find(|r| r.state == "2P3/2").unwrap();
    let t = p.cells.iter().find(|c| c.key.ends_with("lifetime_us")).unwrap();
    assert_eq!(t.method, Method::SemiEmpirical);
    assert_eq!(t.json_path, "tau_radiative_us");
    assert!(t.cmd.contains("--temp 0"));
}

#[test]
fn test_d2_transition_reports_linewidth_and_branching_ratio() {
    let t = hydrogen()
        .transitions
        .iter()
        .find(|t| t.lower == "1S1/2" && t.upper == "2P3/2" && t.multipole == "e1")
        .unwrap();
    let d = t.cells.iter().find(|c| c.key.ends_with("reduced_e1_ea0")).unwrap();
    assert_eq!(d.key, "transitions.1S1/2-2P3/2.reduced_e1_ea0");
    assert_eq!(d.method, Method::SemiEmpirical);
    assert!(
        d.value > 0.0,
        "catalog reduced E1 cell should report unsigned magnitude, got {}",
        d.value
    );
    assert_eq!(d.json_path, "");
    assert_eq!(d.reference.as_ref().unwrap().citation, "Synthetic dipole reference");
    let a = t.cells.iter().find(|c| c.key.ends_with("einstein_a_s_inv")).unwrap();
    let w = t.cells.iter().find(|c| c.key.ends_with("linewidth_mhz")).unwrap();
    assert!((w.value - a.value / (2.0 * PI) * 1e-6).abs() < 1e-12);
    assert_eq!(w.json_path, "");
    let b = t.cells.iter().find(|c| c.key.ends_with("branching_ratio")).unwrap();
    assert!(b.unc.is_none() && !b.bracket && b.value > 0.0 && b.value <= 1.0);
}

#[test]
fn test_ion_has_e2_ground_to_3d() {
    let t = he_ion()
        .transitions
        .iter()
        .find(|t| t.lower == "1S1/2" && t.upper == "3D5/2" && t.multipole == "e2")
        .unwrap();
    assert!(t.cells.iter().any(|c| c.key == "transitions.1S1/2-3D5/2.reduced_e2_ea02"));
}

#[test]
fn test_no_cell_is_input_echo() {
    for f in [hydrogen(), he_ion()] {
        for r in &f.levels {
            for c in &r.cells {
                for anchor in &f.anchors {
                    assert!(
                        (c.value - anchor).abs() > 1e-6,
                        "{} echoes an anchor ({anchor})",
                        c.key
                    );
                }
            }
        }
    }
}

#[test]
fn test_keys_are_canonical_and_cells_carry_commands() {
    for f in [hydrogen(), he_ion()] {
        for r in &f.levels {
            for c in &r.cells {
                assert!(c.key.starts_with(&format!("levels.{}.", r.state)));
                assert!(c.cmd.starts_with("fugu "));
            }
        }
        for t in &f.transitions {
            for c in &t.cells {
                assert!(c.key.starts_with(&format!("transitions.{}-{}.", t.lower, t.upper)));
                assert!(c.cmd.starts_with("fugu transition "));
            }
        }
    }
}
