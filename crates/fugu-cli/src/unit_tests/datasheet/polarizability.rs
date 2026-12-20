use super::*;
use fugu::atoms::QuantumDefectTable;
use fugu::constants::HA_TO_CM;
use std::path::Path;
use std::sync::OnceLock;

fn ion_atom() -> AlkaliAtom {
    let mut data = fugu::AtomData::ab_initio(2, 3.0, 1).unwrap();
    data.species = "fixture-He+".into();
    data.nuclear_spin_i.value = 0.5;
    data.ground_hfs_ghz = fugu::load_atom("1H").unwrap().ground_hfs_ghz;
    let mut atom = AlkaliAtom::new_with_cache(data, None).unwrap();
    // Match the fine-structure poles of the coreless ZORA Hamiltonian so the
    // tune-out scan has a bracket. Its Sternheimer solver uses ordinary Hartrees.
    let scale = HA_TO_CM / atom.data.hartree_mu_cm();
    let source = "Coreless FE-DVR eigenvalues for the test fixture";
    atom.data.quantum_defects = Some(QuantumDefectTable {
        source: source.into(),
        convention: Default::default(),
        n_min_by_series: Default::default(),
        series_meta: Default::default(),
        series: Default::default(),
        low_n_anchors: [("1S1/2", 1, 0, 0.5), ("2P1/2", 2, 1, 0.5), ("2P3/2", 2, 1, 1.5)]
            .into_iter()
            .map(|(label, n, l, j)| {
                (
                    label.into(),
                    (scale * atom.level_ab_initio_dfcp(n, l, j).binding_energy_cm, source.into()),
                )
            })
            .collect(),
        low_n_anchor_unc_cm: Default::default(),
    });
    atom
}

fn build(atom: &AlkaliAtom) -> PolSection {
    let refs = RefTable::load(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/catalog_test_references.json"),
    )
    .unwrap();
    one_valence_pol(atom, &refs)
}

fn ion() -> &'static PolSection {
    static F: OnceLock<PolSection> = OnceLock::new();
    F.get_or_init(|| build(&ion_atom()))
}

fn cell<'a>(s: &'a PolSection, key: &str) -> &'a Cell {
    s.cells.iter().find(|c| c.key == key).unwrap_or_else(|| panic!("no cell {key}"))
}

#[test]
fn test_static_alpha_carries_reference_and_command() {
    let c = cell(ion(), "pol.1S1/2.alpha_scalar_au@static");
    assert_eq!(c.reference.as_ref().unwrap().citation, "Synthetic static polarizability reference");
    assert_eq!(c.method, Method::SemiEmpirical);
    assert!(c.unc.is_some());
    assert_eq!(c.cmd, "fugu pol fixture-He+ 1S1/2 --wavelength 0 --json");
    assert_eq!(c.json_path, "alpha_scalar_au");
}

#[test]
fn test_hyperfine_tuneout_cells_match_markers() {
    for (f, reference_nm) in [("F0", 31.0), ("F1", 32.0)] {
        let c = cell(ion(), &format!("tuneout.1S1/2_{f}.wavelength_nm"));
        assert_eq!(c.cmd, format!("fugu tuneout fixture-He+ --state 1S1/2_{f} --json"));
        let reference = c.reference.as_ref().unwrap();
        assert_eq!(reference.value, reference_nm);
        assert_eq!(reference.citation, format!("Synthetic {f} tune-out reference"));
        assert!(ion()
            .markers
            .iter()
            .any(|m| m.kind == "tune_out" && (m.wavelength_nm - c.value).abs() < 0.05));
    }
}

#[test]
fn test_resonant_lasers_are_omitted_with_reason() {
    let mut atom = ion_atom();
    let anchors = &mut atom.data.quantum_defects.as_mut().unwrap().low_n_anchors;
    // Put one resonance at a tabulated laser wavelength.
    let ground = anchors["1S1/2"].0;
    anchors.get_mut("2P3/2").unwrap().0 = ground - 1.0e7 / 780.0;
    let s = build(&atom);
    let key = "pol.1S1/2.alpha_scalar_au@780";
    assert!(s.cells.iter().all(|c| c.key != key), "{key}");
    assert!(s.omitted.iter().any(|(q, r)| q == key && r.contains("resonance")));
    assert!(s.cells.iter().any(|c| c.key == "pol.1S1/2.alpha_scalar_au@1064"));
    assert!(s.cells.iter().any(|c| c.key == "pol.1S1/2.alpha_scalar_au@852"));
}

#[test]
fn test_polarizability_curve_matches_legacy_grid() {
    let s = ion();
    assert!(s.curve.iter().any(|(w, _, _)| *w == 500.0));
    assert!(s
        .curve
        .iter()
        .all(|(w, a, u)| (500.0..=1600.0).contains(w) && a.abs() < 2.0e4 && u.is_some()));
}

#[test]
fn test_ion_ground_has_no_tensor_and_p32_does() {
    let s = ion();
    assert!(s.cells.iter().all(|c| !c.key.starts_with("pol.1S1/2.alpha_tensor")));
    assert!(s.cells.iter().any(|c| c.key == "pol.2P3/2.alpha_tensor_au@static"));
    assert!(s.cells.iter().any(|c| c.key == "pol.1S1/2.alpha_scalar_au@static"));
}
