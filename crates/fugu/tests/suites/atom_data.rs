use fugu::{
    list_atoms, load_atom, load_atom_file, AlkaliAtom, RitzConvention, SeriesSource, StateSpec,
    ATOM_SCHEMA_VERSION,
};

#[test]
fn test_state_parser_accepts_alkali_divalent_and_hyperfine_labels() {
    let s1 = StateSpec::parse("70S1/2").unwrap();
    assert_eq!((s1.n, s1.l, s1.j), (70, 0, 0.5));
    let s2 = StateSpec::parse("15_1D2").unwrap();
    assert_eq!((s2.n, s2.l, s2.s, s2.j), (15, 2, 0.0, 2.0));
    let s3 = StateSpec::parse("5S1/2_F1").unwrap();
    assert_eq!(s3.f, Some(1.0));
}

#[test]
fn test_atom_catalog_has_valid_schema_and_series_metadata() {
    let atoms = list_atoms().unwrap();
    assert_eq!(atoms.len(), 28, "expected 28 built-in species");
    let mut one_valence = 0usize;
    let mut divalent = 0usize;

    for atom in &atoms {
        assert_eq!(
            atom.schema_version, ATOM_SCHEMA_VERSION,
            "{} must be schema_version={}",
            atom.species, ATOM_SCHEMA_VERSION
        );
        if atom.atom_class == "divalent" {
            divalent += 1;
            assert!(
                atom.quantum_defects.is_none(),
                "divalent {} must not attach single-channel Ritz table",
                atom.species
            );
            assert!(atom.mqdt.is_some(), "divalent {} must have MQDT table", atom.species);
        } else {
            one_valence += 1;
            let qd = atom
                .quantum_defects
                .as_ref()
                .unwrap_or_else(|| panic!("{} missing quantum_defects", atom.species));
            assert_eq!(
                qd.series_meta.len(),
                qd.series.len(),
                "{}: series_meta count mismatch",
                atom.species
            );
            for key in qd.series.keys() {
                let meta = qd
                    .series_meta
                    .get(key)
                    .unwrap_or_else(|| panic!("{} missing series_meta for {key}", atom.species));
                assert!(meta.n_min.is_some_and(|v| v >= 1), "{} {key} missing n_min", atom.species);
                assert!(
                    meta.sigma_mu.is_some_and(|s| s >= 0.0 && s.is_finite()),
                    "{} {key} missing valid sigma_mu",
                    atom.species
                );
                assert!(
                    meta.threshold_cm.is_some_and(|t| t > 1000.0),
                    "{} {key} missing threshold_cm",
                    atom.species
                );
                if atom.species == "1H" {
                    assert_eq!(meta.source, SeriesSource::Analytic);
                    assert_eq!(meta.sigma_mu, Some(0.0));
                } else if meta.citation.as_ref().is_some_and(|citation| {
                    let citation = citation.to_ascii_lowercase();
                    citation.contains("ab initio") || citation.contains("bloch-qdt")
                }) {
                    assert_eq!(meta.source, SeriesSource::Computed);
                } else {
                    assert_eq!(meta.source, SeriesSource::Measured);
                }
            }
        }
    }
    assert_eq!(one_valence, 17);
    assert_eq!(divalent, 11);
}

#[test]
fn test_legacy_atom_file_migrates_to_current_schema() {
    let mut raw: serde_json::Value =
        serde_json::to_value(load_atom("87Rb").unwrap()).expect("serialize 87Rb");
    let obj = raw.as_object_mut().unwrap();
    obj.remove("schema_version");
    let qd_obj = obj.get_mut("quantum_defects").unwrap().as_object_mut().unwrap();
    qd_obj.remove("series_meta");

    let tmp = std::env::temp_dir().join(format!("fugu-v1-migrate-{}.json", std::process::id()));
    std::fs::write(&tmp, serde_json::to_string_pretty(&raw).unwrap()).unwrap();
    let migrated = load_atom_file(&tmp).expect("load_atom_file must migrate v1 -> v2");
    let _ = std::fs::remove_file(&tmp);

    assert_eq!(migrated.schema_version, ATOM_SCHEMA_VERSION);
    let meta_s = migrated.series_meta("S1/2").expect("migrated S1/2 series_meta");
    assert_eq!(meta_s.source, SeriesSource::Measured);
    assert_eq!(meta_s.convention, RitzConvention::FixedNMinusDelta0);
    assert_eq!(meta_s.n_min, Some(19));
    assert_eq!(migrated.n_min_for_series("S1/2"), Some(19));

    // The Ritz evaluator only needs the migrated table. Use a coreless solver
    // to exercise it without calculating the rubidium core.
    let mut atom = AlkaliAtom::new(load_atom("1H").unwrap()).unwrap();
    atom.data.quantum_defects = migrated.quantum_defects;
    let lv = atom.level(60, 0, 0.5);
    assert_eq!(lv.method, "calibrated_ritz_rmu");
    assert!((lv.quantum_defect - 3.131235).abs() < 1e-4);
}
