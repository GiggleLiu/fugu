use super::*;
use crate::dcb::breit::BreitMode;
use crate::dcb::nucleus::NuclearModel;
use crate::dcb::qed::QedConfig;
#[cfg(not(target_arch = "wasm32"))]
use crate::provenance::CalculationProvenance;

fn sample_spectrum() -> PoleSpectrumCache {
    PoleSpectrumCache {
        e_s_au: -0.15,
        d1_omega_au: 0.057,
        d2_omega_au: 0.058,
        alpha_core_0_au: 9.0,
        alpha_core_w2_au: 15.0,
        valid_omega_max_au: 0.12,
        poles: vec![
            PoleEntry { jp: 0.5, de_au: 0.057, d_rpa_au: 4.2, is_core: false },
            PoleEntry { jp: 1.5, de_au: 0.058, d_rpa_au: 5.9, is_core: false },
            PoleEntry { jp: 1.5, de_au: 0.650, d_rpa_au: 0.3, is_core: true },
        ],
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn sample_record(key: &DcbCacheKey) -> DcbCacheRecord {
    DcbCacheRecord {
        schema_version: DCB_CACHE_SCHEMA_VERSION,
        solver_version: key.solver_version.clone(),
        input_hash: key.hash_hex(),
        z: key.z,
        z_net: key.z_net,
        basis_summary: format!("l{}n{}r{}", key.l_max, key.n_spans, key.r_max_bohr),
        valid_domain: key.valid_domain.clone(),
        provenance: CalculationProvenance::pure_ab_initio("Z=37, A=87", None),
        lambda_s: 1.0,
        lambda_p1: 1.0,
        lambda_p3: 1.0,
        d1_rpa_au: 4.2,
        d2_rpa_au: 5.9,
        alpha0_au: 318.0,
        pole_spectrum: sample_spectrum(),
    }
}

#[test]
fn test_dcb_cache_key_invalidates_on_isotope_basis_method_domain_and_external_file() {
    let base_cfg = DcbConfig::standard(37, Some(87), 1);
    let base = DcbCacheKey::from_dcb_config(&base_cfg, Some(87), None);
    let base_hash = base.hash_hex();

    // Isotope mass number change invalidates key.
    let mut iso_cfg = base_cfg.clone();
    iso_cfg.nuclear = NuclearModel::standard_fermi(37, Some(85));
    assert_ne!(DcbCacheKey::from_dcb_config(&iso_cfg, Some(85), None).hash_hex(), base_hash);

    // Basis change invalidates key.
    let mut basis_cfg = base_cfg.clone();
    basis_cfg.l_max += 1;
    assert_ne!(DcbCacheKey::from_dcb_config(&basis_cfg, Some(87), None).hash_hex(), base_hash);

    // Method (Breit/recoil/QED/tag) and validity domain changes invalidate key.
    let mut method_cfg = base_cfg.clone();
    method_cfg.breit_mode = BreitMode::None;
    assert_ne!(DcbCacheKey::from_dcb_config(&method_cfg, Some(87), None).hash_hex(), base_hash);
    let mut recoil_cfg = base_cfg.clone();
    recoil_cfg.recoil_mode = crate::dcb::sms::RecoilMode::RelativisticShabaev;
    recoil_cfg.recoil_in_scf = true;
    let recoil_hash = DcbCacheKey::from_dcb_config(&recoil_cfg, Some(87), None).hash_hex();
    assert_ne!(recoil_hash, base_hash);
    let mut recoil_mass_cfg = recoil_cfg.clone();
    recoil_mass_cfg.nuclear_mass_amu += 0.5;
    assert_ne!(
        DcbCacheKey::from_dcb_config(&recoil_mass_cfg, Some(87), None).hash_hex(),
        recoil_hash
    );
    let mut qed_cfg = base_cfg.clone();
    qed_cfg.qed = QedConfig::none();
    assert_ne!(DcbCacheKey::from_dcb_config(&qed_cfg, Some(87), None).hash_hex(), base_hash);
    assert_ne!(
        base.clone()
            .with_method_and_domain("custom_method", "field_free_ground_real_omega")
            .hash_hex(),
        base_hash
    );
    assert_ne!(
        base.clone().with_method_and_domain(&base.method, "omega_au in [0, 0.05]").hash_hex(),
        base_hash
    );

    // Measured energies and external atom file content hash invalidate key.
    assert_ne!(
        DcbCacheKey::from_dcb_config(&base_cfg, Some(87), Some([-0.15, -0.09, -0.09])).hash_hex(),
        base_hash
    );
    let ext_a = base.clone().with_external_atom_bytes(br#"{"species":"87Rb","ip_cm":33690.8}"#);
    let ext_b = base.clone().with_external_atom_bytes(br#"{"species":"87Rb","ip_cm":33690.9}"#);
    assert_ne!(ext_a.hash_hex(), base_hash);
    assert_ne!(ext_a.hash_hex(), ext_b.hash_hex());
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn test_dcb_cache_cold_warm_and_corrupt_recovery() {
    let dir = std::env::temp_dir().join(format!("fugu-dcb-cache-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let cfg = DcbConfig::standard(37, Some(87), 1);
    let key = DcbCacheKey::from_dcb_config(&cfg, Some(87), None);
    let rec = sample_record(&key);

    // Cold miss -> put -> warm hit (memory + fresh disk reader).
    let mut store = DcbCacheStore::at_dir(&dir);
    assert!(store.get(&key).is_none());
    store.put(rec.clone()).unwrap();
    assert_eq!(store.get(&key).unwrap().alpha0_au, rec.alpha0_au);

    let mut warm_reader = DcbCacheStore::at_dir(&dir);
    assert_eq!(warm_reader.get(&key).unwrap().alpha0_au, rec.alpha0_au);

    // Corrupt JSON on disk must be ignored cleanly and recovered on the next put.
    let file = dir.join(format!("{}.json", key.hash_hex()));
    std::fs::write(&file, b"{corrupt truncated json").unwrap();
    let mut corrupt_reader = DcbCacheStore::at_dir(&dir);
    assert!(corrupt_reader.get(&key).is_none());

    // Wrong schema version on disk must also be rejected cleanly.
    let mut wrong_schema = rec.clone();
    wrong_schema.schema_version = DCB_CACHE_SCHEMA_VERSION + 99;
    std::fs::write(&file, serde_json::to_vec(&wrong_schema).unwrap()).unwrap();
    let mut wrong_reader = DcbCacheStore::at_dir(&dir);
    assert!(wrong_reader.get(&key).is_none());

    // Atomic rewrite restores the warm entry cleanly.
    wrong_reader.put(rec.clone()).unwrap();
    let mut recovered = DcbCacheStore::at_dir(&dir);
    assert_eq!(recovered.get(&key).unwrap().alpha0_au, rec.alpha0_au);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_pole_spectrum_batch_matches_scalar_and_guards_poles_and_domain() {
    let spec = sample_spectrum();
    let grid = [0.0, 0.02, 0.0428, 0.0574, 0.08, 0.119];
    let batched = spec.eval_real_frequency_batch(&grid, 0.0).unwrap();
    assert_eq!(batched.len(), grid.len());
    for (&w, &batch_val) in grid.iter().zip(&batched) {
        let scalar_val = spec.eval_real_frequency(w, 0.0).unwrap();
        assert_eq!(batch_val, scalar_val, "batch vs scalar mismatch at omega={w}");
    }
    // Near-pole guard rejects frequency within 1e-6 Ha of a transition pole.
    let near_pole = spec.eval_real_frequency_batch(&[0.02, 0.057 + 1e-7], 0.0);
    assert!(near_pole.unwrap_err().to_string().contains("pole-proximity"));

    // Out-of-domain guard rejects frequency above valid_omega_max_au and negative/NaN.
    assert!(spec
        .eval_real_frequency_batch(&[0.02, 0.15], 0.0)
        .unwrap_err()
        .to_string()
        .contains("exceeds cached valid domain"));
    assert!(spec.eval_real_frequency(-0.01, 0.0).is_err());
    assert!(spec.eval_real_frequency(f64::NAN, 0.0).is_err());
}
