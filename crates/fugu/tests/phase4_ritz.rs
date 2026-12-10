//! Phase 4 acceptance tests:
//! - Schema v2 `series_meta` inventory across all 28 built-in species
//! - Legacy schema v1 -> v2 migration on external `--atom-file` inputs
//! - Computed `40Ca+` F5/2 & F7/2 and `138Ba` Stark/polarizability consumer parity
//! - Certified `try_compute_ab_initio_ritz_table_bloch_qdt` fail-loud diagnostics
//! - R4-aligned residual and coverage audit across independent series

use fugu::{
    compute_stark_map, list_atoms, load_atom, load_atom_file,
    try_compute_ab_initio_ritz_table_bloch_qdt, AlkaliAtom, DivalentAtom, RitzConvention,
    SeriesSource, ATOM_SCHEMA_VERSION,
};

#[test]
fn all_28_builtin_atoms_have_schema_v2_and_valid_series_meta() {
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
fn legacy_v1_atom_file_migrates_cleanly_to_v2() {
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

    let atom = AlkaliAtom::new(migrated).unwrap();
    let lv = atom.level(60, 0, 0.5);
    assert_eq!(lv.method, "calibrated_ritz_rmu");
    assert!((lv.quantum_defect - 3.131235).abs() < 1e-4);
}

#[test]
fn computed_ca40_plus_f_series_and_ba138_divalent_consumer_parity() {
    // 1. 40Ca+ computed F5/2 & F7/2 series work across level, polarizability, and Stark consumers.
    let ca_data = load_atom("40Ca+").unwrap();
    for key in ["F5/2", "F7/2"] {
        let meta = ca_data.series_meta(key).unwrap();
        assert_eq!(meta.source, SeriesSource::Computed);
        assert!(meta.n_min.unwrap() <= 10);
    }
    let ca = AlkaliAtom::new(ca_data).unwrap();
    let lv_f5 = ca.level(20, 3, 2.5);
    let lv_f7 = ca.level(20, 3, 3.5);
    assert_eq!(lv_f5.method, "ab_initio_4c_bloch_qdt");
    assert_eq!(lv_f7.method, "ab_initio_4c_bloch_qdt");
    assert!(
        (lv_f5.quantum_defect - 0.029).abs() < 0.005,
        "40Ca+ 20F5/2 qd={}",
        lv_f5.quantum_defect
    );
    assert!(
        (lv_f7.quantum_defect - 0.029).abs() < 0.005,
        "40Ca+ 20F7/2 qd={}",
        lv_f7.quantum_defect
    );

    let pol_f5 = ca.polarizability(20, 3, 2.5, None, 0.0);
    assert!(pol_f5.alpha_scalar_au.is_finite() && pol_f5.alpha_scalar_au.abs() > 1.0);
    let stark_f5 = compute_stark_map(&ca, 20, 3, 2.5, 0.5, 0.0, 20.0, 5, 2, 5);
    assert_eq!(stark_f5.points.len(), 5);
    assert!(stark_f5.alpha_dc_mhz_per_vcm2.is_finite());

    // 2. 138Ba divalent consumer parity (MQDT level + DC Stark polarizability).
    let ba = DivalentAtom::new(load_atom("138Ba").unwrap()).unwrap();
    let lv_ba = ba.level(40, 0, 0, 0.0).unwrap();
    assert!(lv_ba.binding_energy_cm > 10.0 && lv_ba.binding_energy_cm.is_finite());
    let stark_ba = ba.compute_stark_map(40, 0, 0, 0.0, 0.0, 0.0, 5.0, 5, 2, 3).unwrap();
    assert_eq!(stark_ba.points.len(), 5);
    assert!(stark_ba.alpha_dc_mhz_per_vcm2.is_finite());
}

#[test]
fn certified_bloch_qdt_generator_and_r4_aligned_residual_check() {
    // Evaluate certified 4c Bloch-QDT generator on 7Li and 23Na (14 independent S..F channels)
    // and verify fail-loud diagnostics, empirical n_min, and R4-aligned residual statistics.
    let cases = [("7Li", 3u32, 7u32), ("23Na", 11u32, 23u32)];
    let mut z_scores = Vec::new();

    for (name, z, a) in cases {
        let t0 = std::time::Instant::now();
        let kappas = [-1, 1, -2, 2, -3, 3, -4];
        let tab = try_compute_ab_initio_ritz_table_bloch_qdt(z, Some(a), 1, &kappas, None)
            .unwrap_or_else(|e| panic!("certified Bloch-QDT failed for {name}: {e}"));
        let elapsed_s = t0.elapsed().as_secs_f64();
        assert!(
            tab.failed_channels.is_empty(),
            "{name} had failed channels: {:?}",
            tab.failed_channels
        );
        assert!(elapsed_s < 120.0, "{name} generator unexpectedly slow: {elapsed_s:.2}s");

        let ref_atom = load_atom(name).unwrap();
        let ref_qd = ref_atom.quantum_defects.as_ref().unwrap();
        for s in tab.series.values() {
            assert!(
                s.validated_n_min >= s.n_min,
                "{name} {}: validated_n_min {} < n_min {}",
                s.label,
                s.validated_n_min,
                s.n_min
            );
            assert!(
                s.fit_rms_mu.is_finite() && s.fit_rms_mu < 5.0e-4,
                "{name} {}: fit_rms_mu = {:.3e} too large",
                s.label,
                s.fit_rms_mu
            );
            if let Some(ref_coefs) = ref_qd.series.get(&s.label) {
                let d0_ref = ref_coefs[0];
                // Honest uncalibrated 4c Bloch-QDT sigma scale: 2e-3 for penetrating l<=1,
                // 5e-4 for weakly penetrating l>=2.
                let sigma = if s.l <= 1 { 2.0e-3 } else { 5.0e-4 };
                let z_res = (s.ritz[0] - d0_ref) / sigma;
                z_scores.push((name, s.label.clone(), s.ritz[0] - d0_ref, z_res));
            }
        }
    }

    assert_eq!(z_scores.len(), 14, "expected 14 S..F channels across 7Li + 23Na");
    let n = z_scores.len() as f64;
    let z_rms = (z_scores.iter().map(|t| t.3 * t.3).sum::<f64>() / n).sqrt();
    let cov_1s = z_scores.iter().filter(|t| t.3.abs() <= 1.0).count() as f64 / n;
    let cov_2s = z_scores.iter().filter(|t| t.3.abs() <= 2.0).count() as f64 / n;
    eprintln!(
        "Phase 4.5 R4-aligned residual report (14 independent 7Li+23Na channels): z_rms={z_rms:.3}, cov_1sigma={:.1}%, cov_2sigma={:.1}%",
        cov_1s * 100.0,
        cov_2s * 100.0
    );
    assert!(z_rms.is_finite() && z_rms < 2.5, "standardized residual z_rms={z_rms:.3} too large");
    assert!(cov_2s >= 0.70, "2-sigma coverage too low: {:.1}%", cov_2s * 100.0);
}
