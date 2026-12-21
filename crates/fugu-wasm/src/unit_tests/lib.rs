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

#[test]
fn test_wasm_transition_alkali_divalent_rydberg_and_low_n_ci_guard() {
    // Fast one-valence E1 + optional laser intensity -> Rabi rate + linewidth
    let h_e1: Value = serde_json::from_str(&eval_json(
        r#"{"op":"transition","species":"1H","state1":"1S1/2","state2":"2P3/2","intensity_w_cm2":10.0}"#,
    ))
    .unwrap();
    assert_eq!(h_e1["ok"], true, "got: {h_e1}");
    assert_eq!(h_e1["result"]["multipole"], "E1");
    assert!((h_e1["result"]["wavelength_nm"].as_f64().unwrap() - 121.567).abs() < 0.05);
    assert!(h_e1["result"]["omega_rabi_mhz"].as_f64().unwrap() > 0.0);
    assert!(h_e1["linewidth_mhz"].as_f64().unwrap() > 50.0);

    // Auto-detect E2 when E1 is forbidden (|dl| == 2)
    let h_e2: Value = serde_json::from_str(&eval_json(
        r#"{"op":"transition","species":"1H","state1":"1S1/2","state2":"3D5/2"}"#,
    ))
    .unwrap();
    assert_eq!(h_e2["ok"], true, "got: {h_e2}");
    assert_eq!(h_e2["result"]["multipole"], "E2");

    // Fast divalent Rydberg transition (not both in low_n_levels_cm)
    let sr_ryd: Value = serde_json::from_str(&eval_json(
        r#"{"op":"transition","species":"88Sr","state1":"5_3P1","state2":"50_3S1"}"#,
    ))
    .unwrap();
    assert_eq!(sr_ryd["ok"], true, "got: {sr_ryd}");
    assert!(sr_ryd["result"]["wavelength_nm"].as_f64().unwrap() > 300.0);

    // Guard low-n divalent Mg/Ca/Sr/Ba E1 without launching uncached 4c-CI
    let sr_low: Value = serde_json::from_str(&eval_json(
        r#"{"op":"transition","species":"88Sr","state1":"5_1S0","state2":"5_1P1"}"#,
    ))
    .unwrap();
    assert_eq!(sr_low["ok"], false);
    assert!(sr_low["error"].as_str().unwrap().contains("fugu transition 88Sr 5_1S0 5_1P1"));
}

#[test]
fn test_wasm_pol_frequency_state_light_shift_and_validation() {
    // frequency_thz matches equivalent wavelength_nm = c / nu
    let wl = 1064.0_f64;
    let freq_thz = 299_792.458 / wl;
    let by_wl: Value = serde_json::from_str(&eval_json(&format!(
        r#"{{"op":"pol","species":"1H","wavelength_nm":{wl},"power_mw":50.0,"waist_um":1.0}}"#
    )))
    .unwrap();
    let by_freq_g: Value = serde_json::from_str(&eval_json(&format!(
        r#"{{"op":"pol","species":"1H","frequency_thz":{freq_thz}}}"#
    )))
    .unwrap();
    let by_freq_exc: Value = serde_json::from_str(&eval_json(&format!(
        r#"{{"op":"pol","species":"1H","frequency_thz":{freq_thz},"state":"2P3/2"}}"#
    )))
    .unwrap();
    assert_eq!(by_wl["ok"], true, "got: {by_wl}");
    assert_eq!(by_freq_g["ok"], true, "got: {by_freq_g}");
    assert!(
        (by_wl["result"]["alpha_scalar_au"].as_f64().unwrap()
            - by_freq_g["result"]["alpha_scalar_au"].as_f64().unwrap())
        .abs()
            < 1e-10
    );
    assert!(by_wl["trap_depth_uk"].as_f64().unwrap().is_finite());
    assert!(by_wl["light_shift_mhz"].as_f64().unwrap().is_finite());
    assert_eq!(by_freq_exc["ok"], true, "got: {by_freq_exc}");
    assert_eq!(by_freq_exc["result"]["state"], "2P3/2");

    // Divalent clock state selection + Mg CLI error
    let sr_3p0: Value = serde_json::from_str(&eval_json(
        r#"{"op":"pol","species":"87Sr","wavelength_nm":813.427,"state":"5_3P0","intensity_w_cm2":1000.0}"#,
    ))
    .unwrap();
    assert_eq!(sr_3p0["ok"], true, "got: {sr_3p0}");
    assert_eq!(sr_3p0["selected_state"], "5_3P0");
    assert_eq!(sr_3p0["selected_alpha_au"], sr_3p0["result"]["alpha_3p0_au"]);
    assert!(sr_3p0["light_shift_mhz"].is_number());

    let mg_pol: Value =
        serde_json::from_str(&eval_json(r#"{"op":"pol","species":"24Mg","wavelength_nm":1064.0}"#))
            .unwrap();
    assert_eq!(mg_pol["ok"], false);
    let mg_err = mg_pol["error"].as_str().unwrap();
    assert!(mg_err.contains("fugu pol 24Mg 3_1S0"), "got: {mg_err}");
    assert!(!mg_err.contains("--ab-initio-ci"), "invalid flag in: {mg_err}");

    let sr_bad_state: Value = serde_json::from_str(&eval_json(
        r#"{"op":"pol","species":"87Sr","wavelength_nm":813.427,"state":"5_1P1"}"#,
    ))
    .unwrap();
    assert_eq!(sr_bad_state["ok"], false);
    assert!(
        !sr_bad_state["error"].as_str().unwrap().contains("fugu pol 87Sr 5_1P1"),
        "should not suggest invalid native pol command: {}",
        sr_bad_state["error"]
    );

    // Invalid/conflicting inputs fail cleanly
    for bad in [
        r#"{"op":"pol","species":"1H"}"#,
        r#"{"op":"pol","species":"1H","wavelength_nm":1064.0,"frequency_thz":281.7}"#,
        r#"{"op":"pol","species":"1H","frequency_thz":-10.0}"#,
        r#"{"op":"pol","species":"1H","wavelength_nm":-5.0}"#,
        r#"{"op":"pol","species":"1H","wavelength_nm":1064.0,"power_mw":10.0,"waist_um":0.0}"#,
        r#"{"op":"pol","species":"87Sr","wavelength_nm":813.427,"state":"5_1P1"}"#,
        r#"{"op":"pol","species":"1H","wavelength_nm":1064.0,"state":"0D3/2"}"#,
        r#"{"op":"pol","species":"1H","wavelength_nm":1064.0,"state":"5_1S0"}"#,
    ] {
        let v: Value = serde_json::from_str(&eval_json(bad)).unwrap();
        assert_eq!(v["ok"], false, "expected error for {bad}, got {v}");
    }
}

#[test]
fn test_wasm_rydberg_state_singlet_lifetime_parity_and_low_n_guard() {
    let trip: Value = serde_json::from_str(&eval_json(
        r#"{"op":"rydberg_state","species":"88Sr","n":50,"l":0,"s":1,"j":1.0,"temp_k":300.0}"#,
    ))
    .unwrap();
    assert_eq!(trip["ok"], true, "got: {trip}");
    assert_eq!(trip["level"]["s"], 1);
    assert_eq!(trip["level"]["j"], 1.0);
    assert_eq!(trip["lifetime"]["state"], "50_3S1");

    // Singlet n_1S0 must compute n_1S0 lifetime, never silently substitute n_3S1
    let sing: Value = serde_json::from_str(&eval_json(
        r#"{"op":"rydberg_state","species":"88Sr","n":50,"l":0,"s":0,"j":0.0,"temp_k":300.0}"#,
    ))
    .unwrap();
    assert_eq!(sing["ok"], true, "got: {sing}");
    assert_eq!(sing["level"]["s"], 0);
    assert_eq!(sing["lifetime"]["state"], "50_1S0");
    let native = DivalentAtom::new(load_atom("88Sr").unwrap())
        .unwrap()
        .compute_lifetime(50, 0, 0, 0.0, 300.0)
        .unwrap();
    assert!(
        (sing["lifetime"]["tau_radiative_us"].as_f64().unwrap() - native.tau_radiative_us).abs()
            < 1e-6,
        "singlet lifetime mismatch: wasm={} native={}",
        sing["lifetime"]["tau_radiative_us"],
        native.tau_radiative_us
    );

    // Low-n divalent lifetime must fail fast without launching uncached 4c-CI
    let low_sr: Value = serde_json::from_str(&eval_json(
        r#"{"op":"rydberg_state","species":"88Sr","n":5,"l":1,"s":0,"j":1.0,"temp_k":300.0}"#,
    ))
    .unwrap();
    assert_eq!(low_sr["ok"], false, "expected low-n guard, got: {low_sr}");

    // Perturbed Rydberg state with significant closed-channel admixture (88Sr 17_3D2) must fail
    // explicitly when built without `dcb` rather than returning an incomplete open-channel-only lifetime.
    let pert_sr: Value = serde_json::from_str(&eval_json(
        r#"{"op":"rydberg_state","species":"88Sr","n":17,"l":2,"s":1,"j":2.0,"temp_k":300.0}"#,
    ))
    .unwrap();
    assert_eq!(pert_sr["ok"], false, "expected closed-channel guard, got: {pert_sr}");
    assert!(
        pert_sr["error"].as_str().unwrap_or("").contains("closed-channel"),
        "expected closed-channel explanation, got: {pert_sr}"
    );
}

#[test]
fn test_wasm_transition_validation_and_pair_j2_asymmetry() {
    // Reject hyperfine _F suffixes, invalid quantum numbers, model mismatch, and forbidden explicit multipoles
    for bad in [
        r#"{"op":"transition","species":"1H","state1":"1S1/2_F1","state2":"2P3/2"}"#,
        r#"{"op":"transition","species":"1H","state1":"0D3/2","state2":"2P3/2"}"#,
        r#"{"op":"transition","species":"1H","state1":"5_1S0","state2":"2P3/2"}"#,
        r#"{"op":"transition","species":"1H","state1":"1S1/2","state2":"2S1/2","multipole":"e1"}"#,
        r#"{"op":"transition","species":"1H","state1":"1S1/2","state2":"2P1/2","multipole":"e2"}"#,
    ] {
        let v: Value = serde_json::from_str(&eval_json(bad)).unwrap();
        assert_eq!(v["ok"], false, "expected error for {bad}, got {v}");
    }

    // Homonuclear j2-only asymmetric pair must enter the asymmetric manifold (not silently drop j2)
    let asym: Value = serde_json::from_str(&eval_json(
        r#"{"op":"pair","species":"1H","n":30,"l":1,"j":0.5,"j2":1.5,"r_min":4.0,"r_max":6.0,"steps":2,"omega_mhz":1.0}"#,
    ))
    .unwrap();
    assert_eq!(asym["ok"], true, "got: {asym}");
    assert_eq!(asym["kind"], "heteronuclear_3d", "expected asymmetric pair branch, got: {asym}");
    let sym: Value = serde_json::from_str(&eval_json(
        r#"{"op":"pair","species":"1H","n":30,"l":1,"j":0.5,"r_min":4.0,"r_max":6.0,"steps":2,"omega_mhz":1.0}"#,
    ))
    .unwrap();
    assert_eq!(sym["kind"], "alkali");
    assert_ne!(asym["result"]["c6_ghz_um6"], sym["result"]["c6_ghz_um6"]);
}

#[test]
fn test_wasm_pulse_rabi_blockade_sr_clock_custom_and_guards() {
    // 1. 1H damped Rabi flop
    let h: Value = serde_json::from_str(&eval_json(
        r#"{"op":"pulse","species":"1H","lower":"1S1/2","upper":"2P3/2","intensity_w_cm2":10.0,"duration_us":0.05,"include_decay":true,"samples":11}"#,
    ))
    .unwrap();
    assert_eq!(h["ok"], true, "got: {h}");
    assert_eq!(h["result"]["mode_used"], "lindblad");

    // 2. 88Sr 2-atom Rydberg blockade at R = 5 um (fast in WASM without uncached alkali core)
    let sr_blk: Value = serde_json::from_str(&eval_json(
        r#"{"op":"pulse","species":"88Sr","lower":"5_3P1","upper":"70_3S1","n_atoms":2,"r_um":5.0,"omega_mhz":2.0,"duration_us":0.1767767,"include_decay":true,"samples":11}"#,
    ))
    .unwrap();
    assert_eq!(sr_blk["ok"], true, "got: {sr_blk}");
    assert!(sr_blk["outcome"]["v_rr_mhz"].as_f64().unwrap().abs() > 10.0);
    assert!(sr_blk["result"]["two_atom"]["bell_w_fidelity"].as_f64().unwrap() > 0.99);

    // 3. 87Sr clock pi-pulse
    let sr: Value = serde_json::from_str(&eval_json(
        r#"{"op":"pulse","species":"87Sr","lower":"5_1S0","upper":"5_3P0","omega_mhz":0.1,"duration_us":5.0,"samples":11}"#,
    ))
    .unwrap();
    assert_eq!(sr["ok"], true, "got: {sr}");
    assert!(sr["result"]["final_populations"][1].as_f64().unwrap() > 0.9999);

    // 4. Custom 2-level Blackman pi-pulse
    let custom: Value = serde_json::from_str(&eval_json(
        r#"{"op":"pulse","custom":{"n_atoms":1,"levels":[{"label":"g"},{"label":"e"}],"drives":[{"lower":0,"upper":1,"omega_mhz":1.19047619,"duration_us":1.0,"envelope":{"kind":"blackman"}}],"duration_us":1.0,"samples":11}}"#,
    ))
    .unwrap();
    assert_eq!(custom["ok"], true, "got: {custom}");
    assert!(custom["result"]["final_populations"][1].as_f64().unwrap() > 0.999);

    // 5. Reject Hilbert dim > 16 (5^2 = 25) and unmodeled low-n divalent decay
    let too_big: Value = serde_json::from_str(&eval_json(
        r#"{"op":"pulse","custom":{"n_atoms":2,"levels":[{"label":"0"},{"label":"1"},{"label":"2"},{"label":"3"},{"label":"4"}],"duration_us":1.0,"samples":5}}"#,
    ))
    .unwrap();
    assert_eq!(too_big["ok"], false);
    assert!(too_big["error"].as_str().unwrap().contains("16"));

    let low_sr_decay: Value = serde_json::from_str(&eval_json(
        r#"{"op":"pulse","species":"87Sr","lower":"5_1S0","upper":"5_3P0","omega_mhz":0.1,"duration_us":5.0,"include_decay":true,"samples":5}"#,
    ))
    .unwrap();
    assert_eq!(low_sr_decay["ok"], false);
    assert!(low_sr_decay["error"].as_str().unwrap().contains("gamma_decay_us_inv"));

    let low_sr_intensity: Value = serde_json::from_str(&eval_json(
        r#"{"op":"pulse","species":"88Sr","lower":"5_1S0","upper":"5_1P1","intensity_w_cm2":10.0,"duration_us":0.1,"include_decay":false,"samples":5}"#,
    ))
    .unwrap();
    assert_eq!(low_sr_intensity["ok"], false);
    assert!(low_sr_intensity["error"].as_str().unwrap().contains("DEA-EOM-CCSD"));
}
