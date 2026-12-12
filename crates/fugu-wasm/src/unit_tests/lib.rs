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
