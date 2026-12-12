//! End-to-end CLI contract and JSON schema tests for the `fugu` binary.

use std::path::PathBuf;
use std::process::Command;

use serde_json::Value;

fn fugu_bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_fugu"))
}

fn run_raw(args: &[&str]) -> std::process::Output {
    fugu_bin().args(args).output().expect("failed to execute fugu")
}

fn run_json(args: &[&str]) -> Value {
    let out = fugu_bin().arg("--json").args(args).output().expect("failed to execute fugu");
    assert!(
        out.status.success(),
        "fugu --json {:?} failed:\nstdout: {}\nstderr: {}",
        args,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).expect("stdout must be valid JSON")
}

#[test]
fn divalent_e1_json_reports_ci_transition() {
    let output = run_json(&["transition", "88Sr", "5_3P0", "6_3S1"]);
    assert_eq!(output["e1_source"], "ci");
    assert_eq!(output["stored_literature"], false);
    assert!(output["e1_note"].as_str().unwrap().contains("four-component"));
    assert!(output["uncertainty"].get("reduced_e1_ea0_unc").is_none());
    assert_eq!(
        output["uncertainty_note"],
        "uncertainty not available: no tested error model for this method"
    );
}

#[test]
fn divalent_e1_json_reports_ci_lifetime_channels() {
    let output = run_json(&["lifetime", "88Sr", "6_3S1", "--temp", "0"]);
    let channels = output["top_channels"].as_array().unwrap();
    assert!(!channels.is_empty());
    assert!(channels.iter().all(|ch| ch["e1_source"] == "ci"));
    assert_eq!(output["stored_literature"], false);
    assert!(output.get("uncertainty").is_none());
    assert_eq!(
        output["uncertainty_note"],
        "uncertainty not available: no tested error model for this method"
    );
}

#[test]
fn divalent_e1_json_reports_yb_literature_fallback() {
    let transition = run_json(&["transition", "174Yb", "6_1S0", "6_1P1"]);
    assert_eq!(transition["e1_source"], "stored_literature");
    assert_eq!(transition["stored_literature"], true);
    assert_eq!(
        transition["stored_literature_fields"],
        serde_json::json!(["reduced_e1_ea0", "max_m_coupling_au", "einstein_a_s_inv"])
    );
    let note = transition["e1_note"].as_str().unwrap();
    assert!(note.contains("Beloy") && note.contains("open-core species"));
    assert!(transition["uncertainty"].get("reduced_e1_ea0_unc").is_none());

    let driven = run_json(&["transition", "174Yb", "6_1S0", "6_1P1", "--e-field-v-m", "1"]);
    assert_eq!(
        driven["stored_literature_fields"],
        serde_json::json!([
            "reduced_e1_ea0",
            "max_m_coupling_au",
            "einstein_a_s_inv",
            "omega_rabi_mhz",
            "pi_pulse_us"
        ])
    );

    let lifetime = run_json(&["lifetime", "174Yb", "6_1P1", "--temp", "0"]);
    assert_eq!(lifetime["stored_literature"], true);
    let ground_channel = lifetime["top_channels"]
        .as_array()
        .unwrap()
        .iter()
        .position(|ch| ch["final_state"] == "6_1S0" && ch["e1_source"] == "stored_literature")
        .unwrap();
    assert_eq!(
        lifetime["stored_literature_fields"],
        serde_json::json!([
            "tau_total_us",
            "tau_total_with_pi_us",
            "rate_radiative_s_inv",
            "tau_radiative_us",
            format!("top_channels.{ground_channel}.rate_s_inv")
        ])
    );
}

#[test]
fn divalent_e1_json_preserves_rydberg_transition() {
    // Unchanged release of eb96eb6, fugu --json transition 88Sr 40_3S1 41_3P0.
    let before: Value = serde_json::from_str(r#"{
        "species": "88Sr",
        "isotope_shift_reason": "Sr level 40_3S1 is not connected to ground 5_1S0 by retained transitions",
        "state1": "40_3S1",
        "state2": "41_3P0",
        "multipole": "E1",
        "frequency_ghz": 187.05452973682588,
        "wavelength_nm": 1602700.8724236158,
        "reduced_e1_ea0": 109.95464927459031,
        "max_m_coupling_au": 63.482346357335615,
        "einstein_a_s_inv": 5.950266472436262,
        "uncertainty": {
            "frequency_ghz_unc": 0.12726548091808948,
            "wavelength_nm_unc": 1090.4226568787403,
            "reduced_e1_ea0_unc": 5.497732463729516,
            "basis": "MQDT level quadrature + channel-weighted E1 dipole (5%)"
        }
    }"#).unwrap();
    let command = ["transition", "88Sr", "40_3S1", "41_3P0"];
    let frozen_atom =
        concat!(env!("CARGO_MANIFEST_DIR"), "/../fugu/tests/fixtures/sr-e1-c5ca1ef.json");
    let mut frozen_command = vec!["--atom-file", frozen_atom];
    frozen_command.extend(command);

    let mut frozen = run_json(&frozen_command);
    let mut live = run_json(&command);
    for output in [&mut frozen, &mut live] {
        let fields = output.as_object_mut().unwrap();
        assert_eq!(fields.remove("e1_source").unwrap(), "coulomb");
        assert_eq!(
            fields.remove("method").unwrap(),
            serde_json::json!(["two_electron_mqdt", "coulomb_radial"])
        );
        assert!(fields.remove("field_methods").is_some());
        assert!(fields.remove("e1_note").is_some());
        assert_eq!(fields.remove("stored_literature").unwrap(), false);
        assert_eq!(fields.remove("stored_literature_fields").unwrap(), serde_json::json!([]));
    }
    // An external atom file has no isotope-shift fit. Check the live diagnostic separately.
    assert_eq!(frozen["isotope_shift_reason"], "no isotope-shift fit for this electronic model");
    assert_eq!(live["isotope_shift_reason"], before["isotope_shift_reason"]);
    frozen["isotope_shift_reason"] = live["isotope_shift_reason"].take();
    assert_eq!(frozen, before);
}

#[test]
fn lifetime_refuses_excited_states_without_modeled_decay() {
    for (species, state) in [("171Yb+", "2D5/2"), ("88Sr", "5_3P0"), ("88Sr", "5_3P2")] {
        let args = ["--json", "lifetime", species, state, "--temp", "0"];
        let output = run_raw(&args);
        assert!(!output.status.success(), "{args:?}");
        assert!(output.stdout.is_empty(), "{args:?}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains("no decay channel in the model for this state"), "{stderr}");
    }
    for (species, state) in [("88Sr", "4_1D2"), ("24Mg", "4_3S1")] {
        let result = run_json(&["lifetime", species, state, "--temp", "0"]);
        assert!(result["tau_radiative_us"].as_f64().is_some_and(|tau| tau > 0.0));
    }
    for (species, state) in [("87Rb", "5S1/2"), ("88Sr", "5_1S0")] {
        let result = run_json(&["lifetime", species, state, "--temp", "0"]);
        assert_eq!(result["rate_radiative_s_inv"], 0.0);
        assert_eq!(result["top_channels"].as_array().unwrap().len(), 0);
    }
}

#[test]
fn lifetime_json_lists_every_bound_bound_rate_in_the_totals() {
    for (species, state) in [("87Rb", "70S1/2"), ("88Sr", "61_3S1"), ("171Yb", "54_F1/2")] {
        let result = run_json(&["lifetime", species, state, "--temp", "300"]);
        let channels = result["top_channels"].as_array().unwrap();
        assert!(channels.len() > 10, "{species} {state}");
        for (prefix, field) in [("spontaneous", "rate_radiative_s_inv"), ("bbr_", "rate_bbr_s_inv")]
        {
            let sum: f64 = channels
                .iter()
                .filter(|channel| channel["kind"].as_str().unwrap().starts_with(prefix))
                .map(|channel| channel["rate_s_inv"].as_f64().unwrap())
                .sum();
            let total = result[field].as_f64().unwrap();
            assert!(
                (sum - total).abs() <= 1e-12 * total,
                "{species} {state} {field}: {sum} vs. {total}"
            );
        }
    }
}

#[test]
fn cli_every_subcommand_emits_valid_json() {
    let atoms = run_json(&["atom", "list"]);
    assert_eq!(atoms.as_array().unwrap().len(), 28);

    let rb = run_json(&["atom", "show", "87Rb"]);
    assert_eq!(rb["species"], "87Rb");
    assert_eq!(rb["class"], "alkali");

    let lv = run_json(&["level", "87Rb", "70S1/2"]);
    assert!(lv["binding_energy_cm"].as_f64().unwrap() > 24.0);
    assert!(lv["uncertainty"]["binding_energy_cm_unc"].as_f64().unwrap() > 0.0);

    let sr_lv = run_json(&["level", "88Sr", "16_1D2"]);
    assert!(sr_lv["open_channel_fraction"].as_f64().unwrap() < 0.99);
    assert!(sr_lv["uncertainty"]["binding_energy_cm_unc"].as_f64().unwrap() > 0.0);

    let yb_lv = run_json(&["level", "171Yb", "26_3D2"]);
    assert!(yb_lv["uncertainty"]["caveat"].as_str().unwrap().contains("FJ"));

    let ser =
        run_json(&["series", "133Cs", "--l", "4", "--j", "4.5", "--n-min", "12", "--n-max", "14"]);
    assert_eq!(ser.as_array().unwrap().len(), 3);
    assert!(ser[0]["uncertainty"]["binding_energy_cm_unc"].as_f64().unwrap() > 0.0);

    let tr = run_json(&["transition", "87Rb", "5S1/2", "5P3/2"]);
    assert!((tr["wavelength_nm"].as_f64().unwrap() - 780.24).abs() < 0.1);
    assert!(tr["reduced_e1_ea0"].as_f64().unwrap().abs() > 5.9);
    assert!(tr["uncertainty"]["reduced_e1_ea0_unc"].as_f64().unwrap() > 0.0);

    let tr_e2 = run_json(&["transition", "87Rb", "5S1/2", "4D5/2", "--multipole", "e2"]);
    assert_eq!(tr_e2["multipole"], "E2");
    assert!((tr_e2["reduced_e2_ea02"].as_f64().unwrap().abs() - 40.37).abs() < 1.5);
    assert!(tr_e2["uncertainty"]["reduced_e2_ea02_unc"].as_f64().unwrap() > 0.0);

    let tr_mw = run_json(&["transition", "87Rb", "70S1/2", "70P3/2", "--e-field-v-m", "1.0"]);
    assert!(tr_mw["omega_rabi_mhz"].as_f64().unwrap() > 30.0);
    assert!(tr_mw["uncertainty"]["omega_rabi_mhz_unc"].as_f64().unwrap() > 0.0);

    let lf = run_json(&["lifetime", "87Rb", "70S1/2", "--temp", "300"]);
    assert!(lf["tau_total_us"].as_f64().unwrap() > 140.0);
    assert!(lf["uncertainty"]["tau_total_us_unc"].as_f64().unwrap() > 0.0);

    let cool = run_json(&["cooling", "87Rb"]);
    assert!((cool["transitions"][0]["gamma_mhz"].as_f64().unwrap() - 6.065).abs() < 0.2);

    let cool_sr = run_json(&["cooling", "88Sr"]);
    assert_eq!(cool_sr["transitions"].as_array().unwrap().len(), 2);
    assert!(
        (cool_sr["transitions"][0]["wavelength_vac_nm"].as_f64().unwrap() - 460.862).abs() < 0.05
    );
    assert!(
        (cool_sr["transitions"][1]["wavelength_vac_nm"].as_f64().unwrap() - 689.449).abs() < 0.05
    );

    let br = run_json(&["breit-rabi", "87Rb", "--b-min", "0", "--b-max", "10", "--steps", "3"]);
    assert_eq!(br["points"].as_array().unwrap().len(), 3);
    assert!((br["points"][2]["clock_shift_khz"].as_f64().unwrap() - 57.5).abs() < 0.5);

    let pol = run_json(&["pol", "87Rb", "5S1/2", "--wavelength", "0", "--density", "1e18"]);
    assert!(pol["alpha_scalar_au"].as_f64().unwrap() > 315.0);
    assert!(pol["dielectric"]["epsilon_r"].as_f64().unwrap() > 1.0);
    assert!(pol["uncertainty"]["alpha_scalar_au_unc"].as_f64().unwrap() > 0.0);

    let pol_tw = run_json(&[
        "pol",
        "87Rb",
        "70S1/2",
        "--wavelength",
        "1064",
        "--waist-um",
        "0.8",
        "--beam",
        "bottle",
        "--power-mw",
        "5.0",
    ]);
    assert_eq!(pol_tw["tweezer"]["trap_character"], "attractive");
    assert!(pol_tw["tweezer"]["trap_depth_mhz"].as_f64().unwrap() > 0.5);
    assert!(pol_tw["tweezer_uncertainty"]["alpha_eff_center_au_unc"].as_f64().unwrap() > 0.0);

    let to = run_json(&["tuneout", "87Rb", "--state", "5S1/2_F2"]);
    assert!((to["wavelength_nm"].as_f64().unwrap() - 790.0324).abs() < 0.005);
    assert!(to["uncertainty"]["wavelength_nm_unc"].as_f64().unwrap() > 0.0);

    let magic = run_json(&["tuneout", "88Sr"]);
    assert!((magic["magic_wavelength_nm"].as_f64().unwrap() - 813.42).abs() < 0.05);
    assert!(magic["uncertainty"]["wavelength_nm_unc"].as_f64().unwrap() > 0.0);

    let st =
        run_json(&["stark", "87Rb", "70S1/2", "--e-min", "0", "--e-max", "0.3", "--steps", "3"]);
    assert_eq!(st["points"].as_array().unwrap().len(), 3);
    assert!(st["uncertainty"]["max_point_shift_mhz_unc"].as_f64().unwrap() > 0.0);

    let zm =
        run_json(&["zeeman", "87Rb", "70S1/2", "--b-min", "0", "--b-max", "50", "--steps", "3"]);
    assert_eq!(zm["points"].as_array().unwrap().len(), 3);
    assert!(zm["uncertainty"]["max_linear_mhz_unc"].as_f64().unwrap() > 0.0);

    let pair = run_json(&["pair", "87Rb", "70S1/2", "--steps", "3"]);
    assert!(pair["c6_ghz_um6"].as_f64().unwrap() > 800.0);
    assert!(pair["uncertainty"]["c6_ghz_um6_unc"].as_f64().unwrap() > 0.0);

    // Azimuthal invariance regression: ground-state isotropic H(1S)+H(1S) dispersion must match at phi=0 and phi=90.
    let h_phi0 = run_json(&[
        "pair", "1H", "1S1/2", "--theta", "0", "--phi", "0", "--steps", "2", "--dn", "3",
    ]);
    let h_phi90 = run_json(&[
        "pair", "1H", "1S1/2", "--theta", "0", "--phi", "90", "--steps", "2", "--dn", "3",
    ]);
    let c6_p0 = h_phi0["c6_au"].as_f64().unwrap();
    let c6_p90 = h_phi90["c6_au"].as_f64().unwrap();
    assert!((c6_p0 - 6.499026705406).abs() / 6.499026705406 < 1.0e-11);
    assert!((c6_p0 - c6_p90).abs() < 1.0e-12, "phi=0 ({c6_p0}) vs phi=90 ({c6_p90}) mismatch");

    let pair_het = run_json(&[
        "pair",
        "87Rb",
        "70S1/2",
        "--species2",
        "133Cs",
        "--state2",
        "70S1/2",
        "--steps",
        "3",
    ]);
    assert!((pair_het["c6_ghz_um6"].as_f64().unwrap() - 1127.3).abs() < 35.0);

    let pair_m5 = run_json(&["pair", "87Rb", "53D3/2", "--multipole-order", "5", "--steps", "3"]);
    assert!(pair_m5["c5_ghz_um5"].as_f64().unwrap() > 0.15);
    // Complete order-5 C8 = C8^(dq) + C8^(dd-do) includes coherent dipole-octupole interference (~ -0.65 GHz um^8)
    assert!(pair_m5["c8_ghz_um8"].as_f64().unwrap() < -0.2);
    assert!(pair_m5["uncertainty"]["c5_ghz_um5_unc"].as_f64().unwrap() > 0.0);

    // Polar azimuthal invariance regression: identical physical geometry at theta=0, phi=0 vs phi=90
    // must dispatch identically and agree to machine precision on 87Rb 53D3/2 order-5 V(4 um).
    let d53_p0 = run_json(&[
        "pair",
        "87Rb",
        "53D3/2",
        "--theta",
        "0",
        "--phi",
        "0",
        "--multipole-order",
        "5",
        "--dn",
        "5",
        "--r-min",
        "4",
        "--r-max",
        "4",
        "--steps",
        "1",
    ]);
    let d53_p90 = run_json(&[
        "pair",
        "87Rb",
        "53D3/2",
        "--theta",
        "0",
        "--phi",
        "90",
        "--multipole-order",
        "5",
        "--dn",
        "5",
        "--r-min",
        "4",
        "--r-max",
        "4",
        "--steps",
        "1",
    ]);
    let v_p0 = d53_p0["curve"][0]["energy_shift_mhz"].as_f64().unwrap();
    let v_p90 = d53_p90["curve"][0]["energy_shift_mhz"].as_f64().unwrap();
    assert!(
        (v_p0 - v_p90).abs() < 1.0e-12,
        "polar azimuthal invariance broken on 53D3/2: phi=0 ({v_p0}) vs phi=90 ({v_p90})"
    );
    assert_eq!(d53_p0["basis_size"], d53_p90["basis_size"]);

    let forster = run_json(&["forster", "87Rb", "59D3/2", "--max-defect-mhz", "100"]);
    assert!((forster["candidates"][0]["e_res_mv_cm"].as_f64().unwrap() - 32.0).abs() <= 4.0);
    assert!(forster["uncertainty"]["defect_mhz_unc"].as_f64().unwrap() > 0.0);

    let sr_pair = run_json(&["pair", "88Sr", "60_1S0"]);
    assert!(sr_pair["c6_ghz_um6"].as_f64().unwrap() < -70.0);
    assert!(sr_pair["curve"].as_array().unwrap().len() >= 2);
    assert!(sr_pair["uncertainty"]["c6_ghz_um6_unc"].as_f64().unwrap() > 0.0);

    let sr_lf = run_json(&["lifetime", "88Sr", "61_3S1", "--temp", "300"]);
    assert!((sr_lf["tau_total_us"].as_f64().unwrap() - 96.5).abs() < 8.0);
    assert!(sr_lf["top_channels"].as_array().unwrap().iter().any(|ch| {
        ch["e1_source"] == "coulomb_low_level" && ch["rate_s_inv"].as_f64().unwrap() > 0.0
    }));
    assert!(sr_lf.get("uncertainty").is_none());

    let sr_zm =
        run_json(&["zeeman", "88Sr", "16_1D2", "--b-min", "0", "--b-max", "50", "--steps", "3"]);
    assert!((sr_zm["lande_gj"].as_f64().unwrap() - 1.05).abs() <= 0.05);

    let sr_st =
        run_json(&["stark", "88Sr", "61_3S1", "--e-min", "0", "--e-max", "0.1", "--steps", "3"]);
    let a_sr61 = sr_st["alpha_dc_mhz_per_vcm2"].as_f64().unwrap();
    assert!(a_sr61 > 125.0 && a_sr61 < 180.0, "88Sr 61_3S1 alpha_dc={a_sr61}");

    let sr_tr1 = run_json(&["transition", "88Sr", "5_1S0", "5_3P1"]);
    assert!((sr_tr1["wavelength_nm"].as_f64().unwrap() - 689.45).abs() < 0.05);
    let sr_tr2 = run_json(&["transition", "88Sr", "5_3P1", "61_3S1"]);
    assert!((sr_tr2["wavelength_nm"].as_f64().unwrap() - 318.52).abs() < 0.15);

    let yb_fj_lv = run_json(&["level", "171Yb", "54.28_S_F1/2"]);
    assert!((yb_fj_lv["nu"].as_f64().unwrap() - 54.284).abs() < 0.02);
    assert!(yb_fj_lv["lande_gf"].as_f64().unwrap() > 0.5);

    let yb_fj_pair = run_json(&[
        "pair",
        "171Yb",
        "54_F1/2",
        "--mj",
        "-0.5",
        "--b-field",
        "4.88",
        "--theta",
        "90",
        "--steps",
        "3",
    ]);
    assert!((yb_fj_pair["c6_ghz_um6"].as_f64().unwrap() - 34.0).abs() <= 4.5);

    let yb_fj_forster = run_json(&["forster", "171Yb", "54_F3/2", "--max-defect-mhz", "50"]);
    assert!(
        (yb_fj_forster["candidates"][0]["defect_zero_field_mhz"].as_f64().unwrap().abs() - 3.0)
            .abs()
            <= 3.0
    );

    let sr87_ser =
        run_json(&["series", "87Sr", "--l", "0", "--f", "4.5", "--n-min", "48", "--n-max", "51"]);
    assert!(sr87_ser.as_array().unwrap().len() >= 4);

    // M3 checks: 1H exact, 40Ca+ & 88Sr+ trapped ions (Z_net=2), 24Mg divalent, and --ab-initio-z
    let h_pol = run_json(&["pol", "1H", "1S1/2", "--wavelength", "0"]);
    assert!((h_pol["alpha_scalar_au"].as_f64().unwrap() - 4.5).abs() < 1.0e-8);
    assert!(h_pol["uncertainty"]["rel_unc"].as_f64().unwrap() <= 1.0e-8);
    assert_eq!(h_pol["uncertainty"]["alpha_core_au_unc"].as_f64().unwrap(), 0.0);

    let ca_pol = run_json(&["pol", "40Ca+", "4S1/2", "--wavelength", "0"]);
    assert!((ca_pol["alpha_scalar_au"].as_f64().unwrap() - 76.1).abs() < 1.5);

    let sr_ion_pol = run_json(&["pol", "88Sr+", "5S1/2", "--wavelength", "0"]);
    assert!((sr_ion_pol["alpha_scalar_au"].as_f64().unwrap() - 91.3).abs() < 1.8);

    let ab_z = run_json(&["level", "--ab-initio-z", "37", "--mass", "86.90918", "15G9/2"]);
    assert!((ab_z["binding_energy_cm"].as_f64().unwrap() - 487.8).abs() < 0.2);

    let ab_z_pen = run_json(&["level", "--ab-initio-z", "37", "--mass", "86.90918", "5S1/2"]);
    assert_eq!(ab_z_pen["method_detail"], "ab_initio_zora_dfcp");
    assert!(ab_z_pen["uncertainty"]["rel_unc"].as_f64().unwrap() >= 0.01);

    // M4 checks: pole-safe MQDT fitter (#8) and two-electron CI+MBPT+RPA (#7)
    let fit_sr = run_json(&["fit-mqdt", "--species", "88Sr", "--series", "1D2,3D2"]);
    assert_eq!(fit_sr["status"], "ok");
    assert_eq!(fit_sr["stray_poles_detected"].as_u64().unwrap(), 0);
    assert_eq!(fit_sr["branch_swaps_detected"].as_u64().unwrap(), 0);

    let mg_magic = run_json(&["tuneout", "24Mg", "--ab-initio-ci"]);
    assert!((mg_magic["magic_wavelength_zero_shot_nm"].as_f64().unwrap() - 468.46).abs() < 2.5);
    assert!((mg_magic["magic_wavelength_calibrated_nm"].as_f64().unwrap() - 468.46).abs() < 0.35);
    assert!(mg_magic["uncertainty"]["wavelength_nm_unc"].as_f64().unwrap() > 0.0);

    let mg_pol = run_json(&["pol", "24Mg", "3_1S0", "--wavelength", "0"]);
    assert!((mg_pol["alpha_scalar_au"].as_f64().unwrap() - 71.22).abs() < 1.2);
    assert!(mg_pol["uncertainty"]["alpha_scalar_au_unc"].as_f64().unwrap() > 0.0);

    let rdoc = run_json(&["reference"]);
    assert_eq!(rdoc["binary"], "fugu");
    assert_eq!(rdoc["contract_version"], "0.6.0");
    assert!(rdoc["commands"].as_array().unwrap().len() >= 14);

    let ver = run_json(&["verify"]);
    assert!(ver.as_array().unwrap().iter().all(|c| c["pass"].as_bool() == Some(true)));
}

fn export_dir(tag: &str, species: &str, n_step: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("fugu-catalog-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let summary = run_json(&[
        "catalog-export",
        "--species",
        species,
        "--n-step",
        n_step,
        "--out-dir",
        dir.to_str().unwrap(),
    ]);
    assert_eq!(summary["species_count"].as_u64(), Some(species.split(',').count() as u64));
    dir
}

fn read_json(path: &std::path::Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// Minimal RFC 4180 parser (quoted fields, doubled quotes, CRLF or LF rows).
fn parse_csv(text: &str) -> Vec<Vec<String>> {
    let (mut rows, mut row, mut field) = (Vec::new(), Vec::new(), String::new());
    let mut chars = text.chars().peekable();
    let mut quoted = false;
    while let Some(c) = chars.next() {
        match (quoted, c) {
            (true, '"') if chars.peek() == Some(&'"') => {
                field.push('"');
                chars.next();
            }
            (true, '"') => quoted = false,
            (true, _) => field.push(c),
            (false, '"') => quoted = true,
            (false, ',') => row.push(std::mem::take(&mut field)),
            (false, '\r') => {}
            (false, '\n') => {
                row.push(std::mem::take(&mut field));
                rows.push(std::mem::take(&mut row));
            }
            (false, _) => field.push(c),
        }
    }
    rows
}

fn collect_keys(v: &Value, out: &mut Vec<String>) {
    match v {
        Value::Object(m) => {
            if let Some(k) = m.get("key").and_then(Value::as_str) {
                out.push(k.to_string());
            }
            m.values().for_each(|x| collect_keys(x, out));
        }
        Value::Array(a) => a.iter().for_each(|x| collect_keys(x, out)),
        _ => {}
    }
}

#[test]
fn catalog_export_writes_datasheet_v1() {
    let dir = export_dir("v1", "87Rb,88Sr,40Ca+", "10");
    let bundle = read_json(&dir.join("catalog.json"));
    assert_eq!(bundle["schema"], "datasheet-v1");
    assert!(bundle["commit"].as_str().is_some_and(|c| !c.is_empty()));
    assert!(bundle["generated"].as_str().is_some_and(|c| c.ends_with('Z')));
    let sp = bundle["species"].as_array().unwrap();
    assert_eq!(sp.len(), 3);
    assert_eq!(sp[0]["ground_alpha0"]["unit"], "a0^3");

    for name in ["87Rb", "88Sr", "40Cap"] {
        let sheet = read_json(&dir.join(format!("{name}.json")));
        for k in ["header", "levels", "transitions", "polarizability", "rydberg", "pair_curve"] {
            assert!(sheet.get(k).is_some(), "{name} missing {k}");
        }
        let mut keys = Vec::new();
        collect_keys(&sheet, &mut keys);
        assert!(!keys.is_empty());
        for k in &keys {
            for bad in ["coherence", "raman", "cooling", "breit_rabi"] {
                assert!(!k.contains(bad), "{name}: key {k} contains {bad}");
            }
        }
        for suffix in ["levels", "transitions", "polarizability", "rydberg"] {
            assert!(dir.join(format!("{name}-{suffix}.csv")).is_file(), "{name}-{suffix}.csv");
        }
    }
    let ca = read_json(&dir.join("40Cap.json"));
    assert!(ca["rydberg"].as_array().unwrap().is_empty());
    assert!(!read_json(&dir.join("87Rb.json"))["rydberg"].as_array().unwrap().is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn catalog_records_why_empty_sections_are_empty() {
    let dir = export_dir("empty", "1H,87Rb,40Ca+", "35");
    let h = read_json(&dir.join("1H.json"));
    assert!(h["levels"].as_array().unwrap().is_empty());
    let why = &h["section_omitted"];
    assert!(why["levels"].as_str().unwrap().contains("no quantum-defect data"), "{why}");
    assert!(why["transitions"].as_str().is_some_and(|s| !s.is_empty()), "{why}");
    assert!(why["rydberg"].as_str().is_some_and(|s| !s.is_empty()), "{why}");
    // Populated sections and ions (no Rydberg section by design) record nothing.
    assert!(read_json(&dir.join("87Rb.json"))["section_omitted"].as_object().unwrap().is_empty());
    let ca = read_json(&dir.join("40Cap.json"));
    assert!(ca["section_omitted"].get("rydberg").is_none());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn catalog_csv_quotes_commas() {
    let dir = export_dir("csv", "87Rb", "10");
    let sheet = read_json(&dir.join("87Rb.json"));
    let cell = sheet["polarizability"]["cells"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["reference"]["citation"].as_str().is_some_and(|s| s.contains(',')))
        .expect("a polarizability cell whose citation has a comma");
    let key = cell["key"].as_str().unwrap();
    let citation = cell["reference"]["citation"].as_str().unwrap();

    let rows = parse_csv(&std::fs::read_to_string(dir.join("87Rb-polarizability.csv")).unwrap());
    assert_eq!(
        rows[0].join(","),
        "key,label,value,unc,unit,method,reference_value,reference_unc,citation,bracket,cmd,\
         json_path,omitted_reason"
    );
    assert!(rows.iter().all(|r| r.len() == 13), "ragged CSV row");
    let row = rows.iter().find(|r| r[0] == key).expect("row for the cell");
    assert_eq!(row[8], citation);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn catalog_csv_carries_json_path_and_omitted_rows() {
    let dir = export_dir("csvpath", "87Rb", "10");
    let sheet = read_json(&dir.join("87Rb.json"));

    let tr = parse_csv(&std::fs::read_to_string(dir.join("87Rb-transitions.csv")).unwrap());
    let col = |name: &str| tr[0].iter().position(|h| h == name).unwrap();
    let (kc, jc, oc) = (col("key"), col("json_path"), col("omitted_reason"));
    let width = tr[0].len();
    let find = |suffix: &str| tr.iter().skip(1).find(|r| r[kc].ends_with(suffix)).unwrap();
    // A command-printed quantity names its JSON path; a derived one leaves it empty.
    assert_eq!(find(".reduced_e1_ea0")[jc], "reduced_e1_ea0");
    assert_eq!(find(".linewidth_mhz")[jc], "");
    assert!(tr.iter().skip(1).all(|r| r.len() == width && r[oc].is_empty()));

    // Every JSON cell round-trips its json_path through the CSV.
    let mut cells = Vec::new();
    for c in sheet["transitions"].as_array().unwrap() {
        cells.extend(c["cells"].as_array().unwrap().iter());
    }
    for c in cells {
        let row = tr.iter().find(|r| r[kc] == c["key"].as_str().unwrap()).unwrap();
        assert_eq!(row[jc], c["json_path"].as_str().unwrap());
    }

    // Omitted quantities become value-less rows with a reason.
    let lv = parse_csv(&std::fs::read_to_string(dir.join("87Rb-levels.csv")).unwrap());
    let om = lv.iter().skip(1).find(|r| r[0] == "levels.5S1/2.lifetime_us").expect("omitted row");
    assert!(om[2].is_empty() && om[10].is_empty() && !om[12].is_empty(), "{om:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Collect every cell with a non-empty `json_path` under `v`.
fn collect_cells<'a>(v: &'a Value, out: &mut Vec<&'a Value>) {
    match v {
        Value::Object(m) => {
            if m.contains_key("key") && m.get("json_path").is_some_and(|p| p != "") {
                out.push(v);
            } else {
                m.values().for_each(|x| collect_cells(x, out));
            }
        }
        Value::Array(a) => a.iter().for_each(|x| collect_cells(x, out)),
        _ => {}
    }
}

fn lookup<'a>(v: &'a Value, path: &str) -> Option<&'a Value> {
    path.split('.').try_fold(v, |cur, seg| match seg.parse::<usize>() {
        Ok(i) if cur.is_array() => cur.get(i),
        _ => cur.get(seg),
    })
}

#[test]
fn catalog_cells_reproduce_via_cli() {
    let dir = export_dir("repro", "87Rb,88Sr", "10");
    let mut picked: Vec<Value> = Vec::new();
    for name in ["87Rb", "88Sr"] {
        let sheet = read_json(&dir.join(format!("{name}.json")));
        let mut cells = Vec::new();
        collect_cells(&sheet, &mut cells);
        // Deterministic, evenly spread sample of at most 6 cells per species.
        let step = cells.len().div_ceil(6).max(1);
        picked.extend(cells.iter().step_by(step).map(|c| (*c).clone()));
        if name == "88Sr" {
            // A reviewer flagged this one: the sheet and `fugu pol` must solve the same CI problem.
            let key = "pol.5_1S0.alpha_scalar_au@1064";
            let c = cells.iter().find(|c| c["key"] == key).expect("88Sr 1064 nm alpha");
            if !picked.iter().any(|p| p["key"] == key && p["cmd"] == c["cmd"]) {
                picked.push((*c).clone());
            }
        }
    }
    assert!(picked.len() >= 10 && picked.len() <= 13, "{} cells", picked.len());
    for c in &picked {
        let cmd = c["cmd"].as_str().unwrap();
        let args: Vec<&str> = cmd.split(' ').skip(1).filter(|a| *a != "--json").collect();
        let out = run_json(&args);
        let path = c["json_path"].as_str().unwrap();
        let got = lookup(&out, path)
            .and_then(Value::as_f64)
            .unwrap_or_else(|| panic!("{cmd}: no number at {path}"));
        let want = c["value"].as_f64().unwrap();
        assert!(
            (got - want).abs() <= 1e-9 * want.abs().max(1.0),
            "{} via `{cmd}`: sheet {want} vs CLI {got}",
            c["key"]
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_atom_file_override_and_error_exit_codes() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let rb_json = manifest_dir.join("../../atoms/87Rb.json");
    let out = fugu_bin()
        .args(["--json", "--atom-file", rb_json.to_str().unwrap(), "level", "87Rb", "70S1/2"])
        .output()
        .expect("run with --atom-file");
    assert!(out.status.success());
    let val: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(val["species"], "87Rb");

    let bad_species = fugu_bin().args(["level", "999Unobtanium", "10S1/2"]).output().unwrap();
    assert!(!bad_species.status.success());

    let bad_state = fugu_bin().args(["level", "87Rb", "not_a_state"]).output().unwrap();
    assert!(!bad_state.status.success());
}

#[test]
fn cli_dcb_json_contract_and_error_paths() {
    // 1. Happy-path DF-only JSON on 7Li with ablation flags (--no-breit --no-qed)
    let df_li = run_json(&[
        "dcb",
        "--z",
        "3",
        "--mass-number",
        "7",
        "--no-breit",
        "--no-qed",
        "--df-only",
        "--l-max",
        "2",
        "--n-spans",
        "18",
    ]);
    assert_eq!(df_li["z"].as_u64(), Some(3));
    assert_eq!(df_li["z_net"].as_u64(), Some(1));
    assert_eq!(df_li["breit"].as_str(), Some("none"));
    assert_eq!(df_li["qed"].as_str(), Some("none"));
    assert_eq!(df_li["method_detail"].as_str(), Some("4c-DKB-DC+RPA"));
    assert_eq!(df_li["scf_converged"].as_bool(), Some(true));
    assert_eq!(df_li["rpa_converged"].as_bool(), Some(true));
    assert!(df_li["i_s_sd_cm"].is_null());
    assert!((df_li["i_s_df_cm"].as_f64().unwrap() - 43087.0).abs() < 30.0);

    // 2. Happy-path full LCCSD JSON on 7Li (small fast cavity)
    let sd_li = run_json(&[
        "dcb",
        "--z",
        "3",
        "--mass-number",
        "7",
        "--l-max",
        "3",
        "--n-spans",
        "20",
        "--n-virt",
        "14",
    ]);
    assert_eq!(sd_li["lccsd_converged"].as_bool(), Some(true));
    assert_eq!(
        sd_li["method_detail"].as_str(),
        Some("4c-DKB-DCB+QED(fg2005)+RPA+LCCSD (zero lambda_l scaling)")
    );
    assert!((sd_li["i_s_sd_cm"].as_f64().unwrap() - 43487.15).abs() < 80.0);
    assert!((sd_li["alpha0_sd_au"].as_f64().unwrap() - 164.11).abs() < 2.0);

    // 3. Actionable error paths (no panics)
    let bad_cases: &[&[&str]] = &[
        &["dcb", "--z", "0"],
        &["dcb", "--z", "20"], // 19 core electrons (needs --ion-charge 1)
        &["dcb", "--z", "10"], // 9 core electrons (not closed shell)
        &["dcb", "--z", "3", "--no-breit", "--gaunt-only"],
        &["dcb", "--z", "3", "--no-qed", "--qed-model", "bogus"],
        &["dcb", "--z", "3", "--n-spans", "2"],
        &["dcb", "--z", "3", "--r-max", "-5"],
        &["dcb", "--z", "3", "--l-max", "0"],
        &["dcb", "--z", "3", "--n-virt", "0"],
    ];
    for args in bad_cases {
        let out = fugu_bin().args(*args).output().unwrap();
        assert!(!out.status.success(), "expected failure for args {args:?}, got success");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            !stderr.contains("panicked at"),
            "CLI panicked instead of returning an error for {args:?}: {stderr}"
        );
    }
}

#[test]
fn cli_dcb_ccsdpt_and_bloch_contracts() {
    // 1. Focal nonlinear CBS-EA-CCSD(T) + Brueckner + 4c RPA on 7Li
    let cc_li = run_json(&["dcb", "--z", "3", "--mass-number", "7", "--ccsdpt"]);
    assert_eq!(cc_li["ccsd_converged"].as_bool(), Some(true));
    assert!((cc_li["i_s_ccsdpt_cm"].as_f64().unwrap() - 43487.2).abs() < 60.0);
    assert!((cc_li["d1_au"].as_f64().unwrap() - 3.317).abs() < 0.02);
    assert!((cc_li["alpha0_ccsdpt_au"].as_f64().unwrap() - 164.2).abs() < 1.5);

    // 2. Pure ab initio 4c Dirac-Bloch QDT on 7Li
    let bq_li = run_json(&["dcb", "--z", "3", "--mass-number", "7", "--bloch-qdt"]);
    let d0_s = bq_li["series"]["S1/2"]["ritz"][0].as_f64().unwrap();
    assert!((d0_s - 0.3995).abs() < 0.015, "7Li Bloch-QDT S1/2 delta_0={d0_s}");

    // 3. Pure ab initio 4c divalent Dirac-Bloch MQDT on 4He
    let bm_he = run_json(&["dcb", "--z", "2", "--mass-number", "4", "--bloch-mqdt"]);
    let secs = bm_he["sectors"].as_array().unwrap();
    assert!(secs.len() >= 8);
    let mu_1s0 = secs[0]["eigen_mus_nu40"][0].as_f64().unwrap();
    assert!((mu_1s0 - 0.140).abs() < 0.02, "4He Bloch-MQDT 1S0 mu={mu_1s0}");

    // 4. Global --ab-initio-dcb bridge into Rydberg level calculation on 7Li
    let lv_li =
        run_json(&["--ab-initio-z", "3", "--mass", "7.016", "--ab-initio-dcb", "level", "70S1/2"]);
    assert_eq!(lv_li["method_detail"].as_str(), Some("ab_initio_4c_bloch_qdt"));
    let qd = lv_li["quantum_defect"].as_f64().unwrap();
    assert!((qd - 0.3995).abs() < 0.015, "7Li --ab-initio-dcb 70S1/2 qd={qd}");
}

#[test]
fn fit_mqdt_train_n_max_reports_holdout() {
    let base =
        run_json(&["fit-mqdt", "--species", "88Sr", "--series", "1D2,3D2", "--from-anchors"]);
    let held = run_json(&[
        "fit-mqdt",
        "--species",
        "88Sr",
        "--series",
        "1D2,3D2",
        "--from-anchors",
        "--train-n-max",
        "12",
    ]);
    let holdout = held["holdout"].as_array().expect("holdout array");
    assert!(!holdout.is_empty());
    for h in holdout {
        assert!(h["n"].as_u64().unwrap() > 12);
        let exp = h["exp_cm"].as_f64().unwrap();
        let pred = h["pred_cm"].as_f64().unwrap();
        assert!((h["resid_cm"].as_f64().unwrap() - (pred - exp)).abs() < 1e-9);
    }
    assert!(held["n_train"].as_u64().unwrap() < base["n_train"].as_u64().unwrap());
    let rms = held["holdout_rms_cm"].as_f64().unwrap();
    let want = (holdout.iter().map(|h| h["resid_cm"].as_f64().unwrap().powi(2)).sum::<f64>()
        / holdout.len() as f64)
        .sqrt();
    assert!(rms.is_finite() && (rms - want).abs() < 1e-9);
}

#[test]
fn fit_mqdt_from_anchors_trains_on_measured_levels() {
    // 88Sr catalog anchors: 7 measured 1D2 + 7 measured 3D2 levels (n = 8..18)
    let v = run_json(&["fit-mqdt", "--species", "88Sr", "--series", "1D2,3D2", "--from-anchors"]);
    assert_eq!(v["n_train"].as_u64().unwrap(), 14);
}

#[test]
fn fit_mqdt_without_flag_has_no_holdout_key() {
    let v = run_json(&["fit-mqdt", "--species", "88Sr", "--series", "1D2,3D2"]);
    assert!(v.get("holdout").is_none());
    assert!(v.get("holdout_rms_cm").is_none());
}

#[test]
fn fit_mqdt_holdout_lists_every_held_out_level_even_if_unpredicted() {
    // n <= 5 leaves no training levels: the fit refuses, but all 14 measured
    // anchors must still be listed as held out, with pred_cm = null.
    let v = run_json(&[
        "fit-mqdt",
        "--species",
        "88Sr",
        "--series",
        "1D2,3D2",
        "--from-anchors",
        "--train-n-max",
        "5",
    ]);
    let holdout = v["holdout"].as_array().expect("holdout array");
    assert_eq!(holdout.len(), 14);
    assert!(holdout.iter().all(|h| h["pred_cm"].is_null() && h["resid_cm"].is_null()));
    assert_eq!(v["holdout_missing"].as_u64().unwrap(), 14);
    assert!(v["holdout_rms_cm"].is_null());
}

#[test]
fn cli_level_ab_initio_is_not_the_calibrated_anchor() {
    let cal = run_json(&["level", "87Rb", "5P3/2"]);
    let ab = run_json(&["level", "87Rb", "5P3/2", "--ab-initio"]);
    assert_eq!(ab["method_detail"], "ab_initio_zora_dfcp");
    let diff = (ab["binding_energy_cm"].as_f64().unwrap()
        - cal["binding_energy_cm"].as_f64().unwrap())
    .abs();
    assert!(diff > 1.0, "--ab-initio echoes the calibrated anchor (diff {diff})");
}

#[test]
fn cli_removed_commands_are_rejected() {
    for args in [
        &["molecule", "87Rb", "35S1/2"][..],
        &["surface", "87Rb"][..],
        &["coherence", "87Rb"][..],
        &["raman-gate", "87Rb"][..],
        &["rabi", "87Rb", "--ground", "5S1/2", "--inter", "6P3/2", "--rydberg", "70S1/2"][..],
    ] {
        let out = run_raw(args);
        assert!(!out.status.success(), "removed command {args:?} unexpectedly succeeded");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("unrecognized subcommand"),
            "removed command {args:?} should fail with unrecognized subcommand, got:\n{stderr}"
        );
    }
}

#[test]
fn cli_pair_refuses_states_outside_the_rydberg_domain() {
    let cases = [
        &["pair", "174Yb", "6_1S0", "--state2", "6_1S0"][..],
        &["pair", "88Sr", "5_1S0", "--state2", "5_1S0"],
        &["pair", "40Ca", "4_1S0"],
        &["pair", "88Sr", "60_1S0", "--state2", "5_3P1"],
        &["pair", "88Sr", "5_1S0", "--e-vec", "1,0,1", "--b-field", "1"],
        &["pair", "87Rb", "60S1/2", "--state2", "5P3/2"],
        &["pair", "87Rb", "15S1/2"],
    ];
    let mut failures = Vec::new();
    for args in cases {
        let out = fugu_bin().arg("--json").args(args).output().unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        if out.status.success()
            || !out.stdout.is_empty()
            || !stderr.contains("pair interaction not available")
            || !stderr.contains("outside the Rydberg model domain")
            || !stderr.contains("no applicable imaginary-frequency polarizability method")
        {
            failures.push(format!("{args:?}: exit {}, stderr {stderr:?}", out.status));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn cli_pair_preserves_ground_casimir_polder_and_divalent_rydberg() {
    let rb = run_json(&["pair", "87Rb", "5S1/2", "--state2", "5S1/2"]);
    assert_eq!(rb["method"], serde_json::json!(["casimir_polder"]));
    let c6 = rb["c6_au"].as_f64().unwrap();
    assert!((c6 - 4725.971254).abs() < 1e-6, "Rb ground C6 = {c6}");

    let sr = run_json(&["pair", "88Sr", "60_1S0", "--steps", "2"]);
    assert!(sr["method"].as_array().unwrap().contains(&serde_json::json!("two_electron_mqdt")));
    let c6 = sr["c6_ghz_um6"].as_f64().unwrap();
    assert!((c6 + 87.64519545483404).abs() < 1e-10, "Sr Rydberg C6 = {c6}");
}

#[test]
fn cli_pair_rejects_surface_flags() {
    for args in [
        &["pair", "87Rb", "70S1/2", "--steps", "2", "--surface-z-um", "5"][..],
        &["pair", "87Rb", "70S1/2", "--steps", "2", "--surface-material", "gold"][..],
    ] {
        let out = run_raw(args);
        assert!(!out.status.success(), "pair with retired surface flag {args:?} succeeded");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("unexpected argument"),
            "pair with retired surface flag {args:?} should fail with unexpected argument, got:\n{stderr}"
        );
    }
}

#[test]
fn cli_solve_conformance_fixture_works() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let prob = manifest_dir.join("../../benchmarks/solve_conformance.json");
    let out_path = std::env::temp_dir().join(format!("fugu-solve-out-{}.json", std::process::id()));
    let _ = std::fs::remove_file(&out_path);
    let out = run_raw(&[
        "solve",
        "--problem",
        prob.to_str().unwrap(),
        "--output",
        out_path.to_str().unwrap(),
    ]);
    assert!(
        out.status.success(),
        "fugu solve failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let v: Value = serde_json::from_str(&std::fs::read_to_string(&out_path).unwrap()).unwrap();
    let _ = std::fs::remove_file(&out_path);
    assert_eq!(v["schema_version"], 1);
    assert_eq!(v["mode"], "spectrum_free");
    assert_eq!(v["results"].as_array().unwrap().len(), 2);
    assert_eq!(v["results"][0]["provenance"]["input_mode"], "spectrum_free");
    assert_eq!(v["results"][0]["provenance"]["uses_measured_energies"], false);
    assert!((v["results"][0]["values"]["quantum_defect"].as_f64().unwrap() - 0.3995).abs() < 0.015);
    assert!((v["results"][1]["values"]["i_s_ccsdpt_cm"].as_f64().unwrap() - 43487.15).abs() < 50.0);
}

#[test]
fn cli_ritz_generator_round_trip_works() {
    let out_path = std::env::temp_dir().join(format!("fugu-ritz-li7-{}.json", std::process::id()));
    let _ = std::fs::remove_file(&out_path);
    let out = run_raw(&[
        "ritz",
        "--z",
        "3",
        "--mass-number",
        "7",
        "--method",
        "bloch-qdt",
        "--out",
        out_path.to_str().unwrap(),
    ]);
    assert!(
        out.status.success(),
        "fugu ritz failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let v: Value = serde_json::from_str(&std::fs::read_to_string(&out_path).unwrap()).unwrap();
    assert_eq!(v["schema_version"], 2);
    assert_eq!(v["quantum_defects"]["series_meta"]["S1/2"]["source"], "computed");

    // Round-trip generated AtomData JSON through `--atom-file` into `level`.
    let lv = run_json(&["--atom-file", out_path.to_str().unwrap(), "level", "7Li", "30S1/2"]);
    let _ = std::fs::remove_file(&out_path);
    assert_eq!(lv["method_detail"], "ab_initio_4c_bloch_qdt");
    assert!((lv["quantum_defect"].as_f64().unwrap() - 0.3995).abs() < 0.01);

    // Verify unified `--ab-initio-mode dcb` flag produces identical 4c Bloch-QDT route:
    let lv_mode = run_json(&[
        "--ab-initio-z",
        "3",
        "--mass",
        "7.016003",
        "--ab-initio-mode",
        "dcb",
        "level",
        "30S1/2",
    ]);
    assert_eq!(lv_mode["method_detail"], "ab_initio_4c_bloch_qdt");
    assert!((lv_mode["quantum_defect"].as_f64().unwrap() - 0.3995).abs() < 0.01);
}

#[test]
fn cli_pair_forster_and_tuneout_provenance_contracts() {
    // 1. Unified `pair --forster` flag works cleanly:
    let f_out = run_json(&["pair", "87Rb", "59D3/2", "--forster", "--max-defect-mhz", "200"]);
    assert_eq!(f_out["species1"], "87Rb");
    assert!(!f_out["candidates"].as_array().unwrap().is_empty());

    // 2. Clock tuneout provenance clearly distinguishes PublishedReference vs SpectrumFree CI+RPA:
    let sr_ref = run_json(&["tuneout", "88Sr"]);
    assert_eq!(sr_ref["provenance"]["input_mode"], "published_reference");
    assert_eq!(sr_ref["provenance"]["uses_empirical_amplitudes"], true);

    let rb_to = run_json(&["tuneout", "87Rb", "--state", "5S1/2_F2"]);
    assert_eq!(rb_to["provenance"]["input_mode"], "measured_assisted");
    assert_eq!(rb_to["provenance"]["uses_empirical_amplitudes"], false);

    // 3. Phase 6 stratified verify ref_class + derived uncertainty components:
    let ver = run_json(&["verify"]);
    let arr = ver.as_array().unwrap();
    assert!(!arr.is_empty());
    for row in arr {
        let rc = row["ref_class"].as_str().unwrap();
        assert!(
            matches!(rc, "experimental" | "theoretical" | "exact_identity"),
            "unexpected ref_class={rc}"
        );
    }
    let lv = run_json(&["level", "87Rb", "60S1/2"]);
    assert_eq!(lv["uncertainty"]["components"]["model_discrepancy_status"], "derived_input_only");
}

#[test]
fn hyperfine_reports_theory_and_the_separate_stored_measurement() {
    let result = run_json(&["hyperfine", "7Li", "2S1/2"]);
    let levels = result["levels_of_theory"].as_object().unwrap();
    assert_eq!(result["method"], serde_json::json!(["ea_eom_ccsd"]));
    assert_eq!(levels.len(), 2);
    for name in ["a_df_mhz", "a_ccsd_mhz"] {
        assert!(levels[name].as_f64().unwrap().is_finite());
    }
    assert_eq!(result["a_mhz"], levels["a_ccsd_mhz"]);
    assert!(result["bohr_weisskopf_rel_shift"].is_number());
    assert_eq!(result["ccsd_converged"], true);
    assert_eq!(result["nuclear"]["spin"], 1.5);
    assert!(result["nuclear"]["mu_n"].is_number());
    assert!(result["nuclear"]["sigma"].is_number());
    assert_eq!(result["nuclear"]["magnetization_model"]["kind"], "uniform_ball");
    let stored = &result["stored"];
    assert_eq!(stored["kind"], "stored measurement");
    let interval = fugu::load_atom("7Li").unwrap().ground_hfs_ghz.unwrap();
    let value = interval.value * 1000.0 / 2.0;
    // Compare like with like. The JSON reader can round a decimal at the
    // last bit, so exercise the same wire conversion on the expected value.
    let expected: Value = serde_json::from_str(&serde_json::to_string(&value).unwrap()).unwrap();
    assert_eq!(stored["a_mhz"], expected);
    assert_eq!(stored["source"], interval.source);
    assert_ne!(result["a_mhz"], stored["a_mhz"]);
    assert_eq!(result.get("b_mhz"), Some(&Value::Null));
    assert_eq!(result["b_reason"], "J < 1 (no electric quadrupole interaction)");
    let reference = run_json(&["reference"]);
    assert!(reference["commands"].as_array().unwrap().iter().any(|cmd| cmd["name"] == "hyperfine"));
}

#[test]
fn hyperfine_refuses_unsupported_species_and_states() {
    for (species, state, reason) in [
        ("88Sr", "5S1/2", "2 valence electrons"),
        ("88Sr+", "5S1/2", "nuclear spin is zero"),
        ("87Rb", "100S1/2", "radial box"),
        ("87Rb", "5S1/2_F2", "requires a fine-structure state"),
        ("135Cs", "6S1/2", "no evaluated nuclear data"),
    ] {
        let output = run_raw(&["hyperfine", species, state, "--json"]);
        assert!(!output.status.success(), "{species} {state}");
        assert!(output.stdout.is_empty(), "{species} {state}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains(reason), "{species} {state}: {stderr}");
    }
}

#[test]
fn level_checks_hyperfine_f_values() {
    for (species, state, allowed) in [
        ("87Rb", "5S1/2_F0", "1, 2"),
        ("87Rb", "5S1/2_F3/2", "1, 2"),
        ("87Sr", "50_F4", "7/2, 9/2, 11/2"),
    ] {
        let output = run_raw(&["level", species, state, "--json"]);
        assert!(!output.status.success(), "{species} {state}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains("allowed F values") && stderr.contains(allowed), "{stderr}");
    }
}

#[test]
fn ground_hyperfine_levels_use_the_stored_interval() {
    let centre = run_json(&["level", "87Rb", "5S1/2"]);
    let lower = run_json(&["level", "87Rb", "5S1/2_F1"]);
    let upper = run_json(&["level", "87Rb", "5S1/2_F2"]);
    let lj = lower["binding_energy_ghz"].as_f64().unwrap();
    let uj = upper["binding_energy_ghz"].as_f64().unwrap();
    let cj = centre["binding_energy_ghz"].as_f64().unwrap();
    assert!((lj - uj - 6.8346826109).abs() < 1e-9);
    assert!(((3.0 * lj + 5.0 * uj) / 8.0 - cj).abs() < 1e-9);
    assert_eq!(lower["hyperfine"]["kind"], "stored measurement");
    assert_eq!(upper["hyperfine"]["kind"], "stored measurement");
    assert!(centre.get("hyperfine").is_none());
}

#[test]
fn a_supported_excited_hyperfine_level_uses_the_calculated_a() {
    let result = run_json(&["level", "87Rb", "5P1/2_F2"]);
    let hfs = run_json(&["hyperfine", "87Rb", "5P1/2"]);
    assert_eq!(result["hyperfine"]["kind"], "calculated");
    let observed = result["hyperfine"]["a_mhz"].as_f64().unwrap();
    let expected = hfs["a_mhz"].as_f64().unwrap();
    assert!((observed - expected).abs() <= 8.0 * f64::EPSILON * expected.abs());
    assert!(hfs.get("stored").is_none());
}

#[test]
fn valid_f_needs_a_hyperfine_constant() {
    for state in ["20S1/2_F1", "20S1/2_F2"] {
        let output = run_raw(&["level", "87Rb", state, "--json"]);
        assert!(!output.status.success(), "{state}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("no hyperfine constant for this state; give the state without F for the centre of gravity"),
            "{stderr}",
        );
    }
}

#[test]
fn level_fj_shorthand_requires_nonzero_nuclear_spin() {
    let output = run_raw(&["level", "88Sr", "50_F1", "--json"]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("FJ shorthand requires"));
}

#[test]
fn hyperfine_transition_matches_resolved_levels() {
    let lower = run_json(&["level", "87Rb", "5S1/2_F2"]);
    let upper = run_json(&["level", "87Rb", "5P1/2_F1"]);
    let tr = run_json(&["transition", "87Rb", "5S1/2_F2", "5P1/2_F1"]);
    let expected = lower["binding_energy_ghz"].as_f64().unwrap()
        - upper["binding_energy_ghz"].as_f64().unwrap();
    let frequency = tr["frequency_ghz"].as_f64().unwrap();
    assert!((frequency - expected).abs() < 1e-9, "{frequency} vs {expected}");
    assert!(tr.get("reduced_e1_ea0").is_none());
}

#[test]
fn hyperfine_labels_are_used_or_refused() {
    for (species, state) in
        [("87Rb", "5S1/2_F2"), ("87Rb", "5P1/2_F1"), ("87Sr", "30_3S1_F11/2"), ("171Yb", "54_F1/2")]
    {
        for command in
            ["level", "transition", "lifetime", "pol", "stark", "zeeman", "pair", "forster"]
        {
            // Use the one-valence model for pair and Forster refusal checks.
            if matches!(command, "pair" | "forster") && species != "87Rb" {
                continue;
            }
            let mut args = vec!["--json", command, species, state];
            if command == "transition" {
                args.push(state);
            }
            if matches!(command, "stark" | "zeeman") {
                args.extend(["--steps", "1", "--dn", "0"]);
            }
            let output = run_raw(&args);
            if output.status.success() {
                let value: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
                assert!(
                    value.get("hyperfine").is_some()
                        || value.get("f").is_some()
                        || value["state"].as_str().is_some_and(|s| s.contains("_F"))
                        || value["state1"].as_str().is_some_and(|s| s.contains("_F")),
                    "{args:?}: {value}"
                );
            } else {
                let stderr = String::from_utf8_lossy(&output.stderr);
                assert!(stderr.contains('F'), "{args:?}: {stderr}");
            }
        }
    }
}

#[test]
fn hyperfine_energy_requires_quadrupole_when_both_spins_allow_it() {
    let hfs = run_json(&["hyperfine", "87Rb", "5P3/2"]);
    let a = hfs["a_mhz"].as_f64().unwrap();
    let b = hfs["b_mhz"].as_f64().unwrap();
    assert!((a - 83.0).abs() < 12.0, "A = {a} MHz");
    assert!((b - 11.9).abs() < 3.0, "B = {b} MHz");
    assert_eq!(hfs["levels_of_theory"]["b_ccsd_mhz"], hfs["b_mhz"]);
    assert!(hfs["levels_of_theory"]["b_df_mhz"].is_number());
    assert!(hfs.get("b_reason").is_none());

    let mut centroid = 0.0;
    for f in 0..=3 {
        let level = run_json(&["level", "87Rb", &format!("5P3/2_F{f}")]);
        let shift = &level["hyperfine"];
        assert!((shift["b_mhz"].as_f64().unwrap() - b).abs() < 1e-12);
        centroid += (2 * f + 1) as f64 * shift["shift_mhz"].as_f64().unwrap();
    }
    assert!(centroid.abs() < 1e-12, "weighted shift = {centroid} MHz");

    let upper = run_json(&["level", "87Rb", "5P3/2_F3"]);
    let shift = upper["hyperfine"]["shift_mhz"].as_f64().unwrap();
    assert!((shift - (2.25 * a + 0.25 * b)).abs() < 1e-12);
    let lower = run_json(&["level", "87Rb", "5S1/2_F2"]);
    let transition = run_json(&["transition", "87Rb", "5S1/2_F2", "5P3/2_F3"]);
    let expected = lower["binding_energy_ghz"].as_f64().unwrap()
        - upper["binding_energy_ghz"].as_f64().unwrap();
    assert!((transition["frequency_ghz"].as_f64().unwrap() - expected).abs() < 1e-9);

    let missing_q = run_raw(&["level", "41K", "4P3/2_F3", "--json"]);
    assert!(!missing_q.status.success());
    let stderr = String::from_utf8_lossy(&missing_q.stderr);
    assert!(stderr.contains("no evaluated nuclear quadrupole moment Q_barn"), "{stderr}");

    let allowed = run_json(&["level", "1H", "2P3/2_F2"]);
    assert_eq!(allowed["hyperfine"]["f"], 2.0);
    assert_eq!(
        allowed["hyperfine"]["method"],
        serde_json::json!(["dirac_fock", "angular_algebra"])
    );
}

#[test]
fn principal_hyperfine_labels_resolve_the_named_term() {
    for (species, parent, state, character) in [
        ("87Sr", "30_3S1", "30_3S1_F11/2", "triplet_fraction"),
        ("87Sr", "30_1S0", "30_1S0_F9/2", "singlet_fraction"),
        ("171Yb", "60_3S1", "60_3S1_F3/2", "triplet_fraction"),
        ("173Yb", "60_3S1", "60_3S1_F7/2", "triplet_fraction"),
    ] {
        let centre = run_json(&["level", species, parent]);
        let level = run_json(&["level", species, state]);
        let nu = level["nu"].as_f64().unwrap();
        let centre_nu = centre["nu"].as_f64().unwrap();
        assert!((nu - centre_nu).abs() < 0.5, "{species} {state}: {nu} vs {centre_nu}");
        assert!(level[character].as_f64().unwrap() > 0.5, "{species} {state}: {level}");
        assert_eq!(level["input_number_kind"], "principal_quantum_number");
    }
    let invalid = run_raw(&["level", "87Sr", "30_1S0_F11/2", "--json"]);
    assert!(!invalid.status.success());
    assert!(String::from_utf8_lossy(&invalid.stderr).contains("allowed F values are 9/2"));
    let effective = run_json(&["level", "87Sr", "50_F9/2"]);
    assert_eq!(effective["input_number_kind"], "effective_quantum_number");
    assert!((50.0..51.0).contains(&effective["nu"].as_f64().unwrap()));
}

#[test]
fn principal_hyperfine_label_refuses_alias_across_ionic_thresholds() {
    let output = run_raw(&["level", "87Sr", "120_3S1_F11/2", "--json"]);
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("principal-n window") && stderr.contains("candidate roots: nu="),
        "{stderr}"
    );
}

#[test]
fn principal_hyperfine_transition_matches_resolved_levels() {
    let args = ["87Sr", "30_3S1_F11/2", "30_1S0_F9/2"];
    let first = run_json(&["level", args[0], args[1]]);
    let second = run_json(&["level", args[0], args[2]]);
    let transition = run_json(&["transition", args[0], args[1], args[2]]);
    let interval = (second["energy_cm"].as_f64().unwrap() - first["energy_cm"].as_f64().unwrap())
        .abs()
        * fugu::constants::CM_TO_GHZ;
    assert!((transition["frequency_ghz"].as_f64().unwrap() - interval).abs() < 1e-9);
}

#[test]
fn cli_dcb_cc_report() {
    for (z, mass, l, r, sector) in
        [("3", "7", "1", "25", "OneValenceEa"), ("4", "9", "2", "20", "ClosedShellEe")]
    {
        let report = run_json(&[
            "dcb",
            "--z",
            z,
            "--mass-number",
            mass,
            "--cc",
            "--l-max",
            l,
            "--n-virt",
            "2",
            "--n-spans",
            "20",
            "--r-max",
            r,
        ]);
        assert_eq!(report["sector_kind"], sector);
        assert_eq!(report["method"], serde_json::json!(["ccsd"]));
        assert_eq!(report["mass_number"].as_u64(), Some(mass.parse().unwrap()));
        assert_eq!(report["n_fno"], 2);
        assert!(report["core_corr_au"].as_f64().unwrap() < 0.0);
        let states = report["states"].as_array().unwrap();
        let sector_method = if sector == "OneValenceEa" { "ea_eom_ccsd" } else { "ee_eom_ccsd" };
        assert!(states.iter().any(|state| state["method"] == serde_json::json!([sector_method])));
        assert!(states[0]["alpha0_au"].as_f64().unwrap() > 0.0);
        assert!(states.iter().any(|state| state["lifetime_s"].as_f64().is_some_and(|t| t > 0.0)));
        assert!(states[0]["hfs_a_per_gi_mhz"].as_f64().unwrap().is_finite());
        assert!(states[0]["hfs_b_mhz"].is_null());
        assert!(report["transitions"]
            .as_array()
            .unwrap()
            .iter()
            .any(|line| line["multipole"] == "E1"
                && line["einstein_a_s_inv"].as_f64().unwrap() > 0.0));
    }
}
