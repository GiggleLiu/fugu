use crate::command::{assert_error, run_json};

#[test]
fn test_cooling_transition_rows() {
    let output = run_json(&["cooling", "7Li"]);
    let rows = output["transitions"].as_array().unwrap();
    assert!(!rows.is_empty());
    assert!(rows[0]["gamma_mhz"].is_number());
}

#[test]
fn test_breit_rabi_scan_points() {
    let output = run_json(&["breit-rabi", "7Li", "--b-min", "0", "--b-max", "10", "--steps", "3"]);
    let points = output["points"].as_array().unwrap();
    assert_eq!(points.len(), 3);
    assert_eq!(points[0]["clock_shift_khz"], 0.0);
    assert!(points[2]["clock_shift_khz"].is_number());
}

#[test]
fn test_polarizability_hydrogen_static_limit() {
    let output = run_json(&["pol", "1H", "1S1/2", "--wavelength", "0"]);
    assert!((output["alpha_scalar_au"].as_f64().unwrap() - 4.5).abs() < 1e-8);
    assert!(output["uncertainty"]["rel_unc"].as_f64().unwrap() <= 1.0e-8);
    assert_eq!(output["uncertainty"]["alpha_core_au_unc"], 0.0);
}

#[test]
fn test_tuneout_reference_provenance() {
    let output = run_json(&["tuneout", "88Sr"]);
    assert!(output["magic_wavelength_nm"].is_number());
    assert_eq!(output["provenance"]["input_mode"], "published_reference");
    assert_eq!(output["provenance"]["uses_empirical_amplitudes"], true);
}

#[test]
fn test_stark_scan_points() {
    let output =
        run_json(&["stark", "7Li", "15S1/2", "--e-min", "0", "--e-max", "0.3", "--steps", "3"]);
    assert_eq!(output["points"].as_array().unwrap().len(), 3);
    assert!(output["uncertainty"]["max_point_shift_mhz_unc"].as_f64().unwrap() > 0.0);
    assert_error(
        &["--json", "stark", "87Rb", "70S1/2", "--mj", "0"],
        "invalid magnetic projection",
    );
    assert_error(
        &["--json", "stark", "87Rb", "4S1/2", "--steps", "2"],
        "below the lowest valence shell",
    );
    assert_error(
        &["--json", "stark", "87Rb", "70H11/2", "--l-max", "4", "--steps", "2"],
        "excludes target state",
    );
    assert_error(
        &["--json", "stark", "171Yb", "54_F1/2", "--l-max", "4", "--steps", "2"],
        "--l-max is not supported",
    );
    // Default `--l-max` expands to max(4, l + 1) so stretched high-L states couple to l + 1.
    let stretched = run_json(&[
        "stark", "87Rb", "70H11/2", "--e-min", "0", "--e-max", "0.05", "--steps", "2", "--dn", "1",
    ]);
    assert!(stretched["alpha_dc_au"].as_f64().unwrap().abs() > 1.0);
    // Explicit `--l-max` is preserved verbatim for basis-convergence studies.
    let p_l1 = run_json(&[
        "stark", "87Rb", "40P3/2", "--mj", "0.5", "--l-max", "1", "--e-min", "0", "--e-max",
        "0.05", "--steps", "2", "--dn", "1",
    ]);
    let p_l2 = run_json(&[
        "stark", "87Rb", "40P3/2", "--mj", "0.5", "--l-max", "2", "--e-min", "0", "--e-max",
        "0.05", "--steps", "2", "--dn", "1",
    ]);
    assert!(p_l1["basis_size"].as_u64().unwrap() < p_l2["basis_size"].as_u64().unwrap());
}

#[test]
fn test_zeeman_scan_points() {
    let output =
        run_json(&["zeeman", "7Li", "15S1/2", "--b-min", "0", "--b-max", "50", "--steps", "3"]);
    assert_eq!(output["points"].as_array().unwrap().len(), 3);
    assert!(output["uncertainty"]["max_linear_mhz_unc"].as_f64().unwrap() > 0.0);
    assert_error(
        &["--json", "zeeman", "87Rb", "70S1/2", "--mj", "0"],
        "invalid magnetic projection",
    );
    assert_error(
        &["--json", "zeeman", "87Rb", "4S1/2", "--steps", "2"],
        "below the lowest valence shell",
    );
}
