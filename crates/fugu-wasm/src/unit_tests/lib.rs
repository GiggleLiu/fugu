use super::*;

#[test]
fn test_wasm_rpc_handles_alkali_and_divalent_live_queries() {
    let atoms: Value = serde_json::from_str(&eval_json(r#"{"op":"list_atoms"}"#)).unwrap();
    assert_eq!(atoms["ok"], true);
    assert_eq!(atoms["species"].as_array().unwrap().len(), 28);

    let pol_sr: Value = serde_json::from_str(&eval_json(
        r#"{"op":"pol","species":"87Sr","wavelength_nm":813.427}"#,
    ))
    .unwrap();
    assert_eq!(pol_sr["ok"], true);
    assert!(pol_sr["result"]["alpha_scalar_au"].is_number());
    assert_eq!(pol_sr["kind"], "divalent");
    assert!(pol_sr["uncertainty"].is_null());
    assert_eq!(pol_sr["uncertainty_status"], "unavailable");

    let br_h: Value = serde_json::from_str(&eval_json(
        r#"{"op":"breit_rabi","species":"1H","b_min":0.0,"b_max":5.0,"steps":3}"#,
    ))
    .unwrap();
    assert_eq!(br_h["ok"], true);
    assert!(br_h["uncertainty"].is_null());
    assert_eq!(br_h["uncertainty_status"], "unavailable");

    let ryd_yb: Value = serde_json::from_str(&eval_json(
        r#"{"op":"rydberg_state","species":"174Yb","n":50,"l":0,"j":0.0,"temp_k":300.0}"#,
    ))
    .unwrap();
    assert_eq!(ryd_yb["ok"], true);
    assert!(ryd_yb["level"]["energy_cm"].is_number());
}

#[test]
fn test_removed_ops_return_the_unknown_op_error() {
    for op in ["molecule", "surface", "coherence", "raman_gate", "two_photon"] {
        let v: Value =
            serde_json::from_str(&eval_json(&format!(r#"{{"op":"{op}","species":"87Rb"}}"#)))
                .unwrap();
        assert_eq!(v["ok"], false, "removed op `{op}` must fail");
        let err = v["error"].as_str().unwrap_or("");
        assert!(
            err.contains("unknown variant"),
            "removed op `{op}` should fail with unknown variant, got: {err}"
        );
    }
}

#[test]
fn test_wasm_pair_rejects_retired_surface_fields() {
    for (field, payload) in [
        (
            "surface_z_um",
            r#"{"op":"pair","species":"87Rb","n":70,"l":0,"j":0.5,"steps":3,"surface_z_um":5.0}"#,
        ),
        (
            "surface_material",
            r#"{"op":"pair","species":"87Rb","n":70,"l":0,"j":0.5,"steps":3,"surface_material":"gold"}"#,
        ),
    ] {
        let v: Value = serde_json::from_str(&eval_json(payload)).unwrap();
        assert_eq!(v["ok"], false, "retired pair field `{field}` must fail");
        let err = v["error"].as_str().unwrap_or("");
        assert!(
            err.contains("unknown field") && err.contains(field),
            "retired pair field `{field}` should name unknown field, got: {err}"
        );
    }
}

#[test]
fn test_wasm_matches_native_shared_fixtures_and_marks_unavailable_pi_null() {
    // 1. Shared 1H polarizability fixture matches native AlkaliAtom directly.
    let h_data = load_atom("1H").unwrap();
    let h_native = AlkaliAtom::new_with_cache(h_data, None).unwrap();
    let native_pol = h_native.polarizability(1, 0, 0.5, None, 0.0);
    let wasm_pol: Value =
        serde_json::from_str(&eval_json(r#"{"op":"pol","species":"1H","wavelength_nm":0.0}"#))
            .unwrap();
    assert_eq!(wasm_pol["ok"], true);
    let got_alpha = wasm_pol["result"]["alpha_scalar_au"].as_f64().unwrap();
    assert!(
        (got_alpha - native_pol.alpha_scalar_au).abs() < 1e-12,
        "WASM vs native 1H alpha0 mismatch: {got_alpha} vs {}",
        native_pol.alpha_scalar_au
    );

    // 2. Shared 88Sr Rydberg state matches native DivalentAtom and distinguishes
    //    unavailable BBR PI (null at 300 K) from exact zero (0.0 at 0 K).
    let sr_native = DivalentAtom::new(load_atom("88Sr").unwrap()).unwrap();
    let native_lv = sr_native.level(50, 0, 0, 0.0).unwrap();
    let wasm_warm: Value = serde_json::from_str(&eval_json(
        r#"{"op":"rydberg_state","species":"88Sr","n":50,"l":0,"j":0.0,"temp_k":300.0}"#,
    ))
    .unwrap();
    assert_eq!(wasm_warm["ok"], true);
    assert_eq!(
        wasm_warm["level"]["energy_cm"].as_f64().unwrap().to_bits(),
        native_lv.energy_cm.to_bits()
    );
    assert!(wasm_warm["lifetime"]["rate_bbr_pi_s_inv"].is_null());
    assert!(wasm_warm["lifetime"]["tau_total_with_pi_us"].is_null());

    let wasm_cold: Value = serde_json::from_str(&eval_json(
        r#"{"op":"rydberg_state","species":"88Sr","n":50,"l":0,"j":0.0,"temp_k":0.0}"#,
    ))
    .unwrap();
    assert_eq!(wasm_cold["ok"], true);
    assert_eq!(wasm_cold["lifetime"]["rate_bbr_pi_s_inv"], 0.0);
    assert_eq!(
        wasm_cold["lifetime"]["tau_total_with_pi_us"],
        wasm_cold["lifetime"]["tau_total_us"]
    );
}
