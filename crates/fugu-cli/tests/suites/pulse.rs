use crate::command::run_json;

#[test]
fn test_pulse_cli_json_rabi_blockade_sr_clock_and_custom_json() {
    // 1. 1H damped Rabi oscillation via intensity + decay
    let h = run_json(&[
        "pulse",
        "1H",
        "1S1/2",
        "2P3/2",
        "--intensity",
        "10",
        "--duration",
        "0.05",
        "--decay",
        "--samples",
        "11",
    ]);
    assert_eq!(h["species"], "1H");
    assert_eq!(h["result"]["mode_used"], "lindblad");
    assert!(h["gamma_in_basis_us_inv"].as_f64().unwrap() > 100.0);
    assert!(h["result"]["max_trace_error"].as_f64().unwrap() < 1.0e-7);

    // 2. 88Sr 2-atom Rydberg blockade at R = 5 um (fast on cold CI runners)
    let sr_blk = run_json(&[
        "pulse",
        "88Sr",
        "5_3P1",
        "70_3S1",
        "--atoms",
        "2",
        "--r",
        "5",
        "--omega",
        "2",
        "--duration",
        "0.1767767",
        "--decay",
        "--samples",
        "11",
    ]);
    assert_eq!(sr_blk["result"]["hilbert_dim"], 4);
    assert!(sr_blk["v_rr_mhz"].as_f64().unwrap().abs() > 10.0);
    assert!(sr_blk["result"]["two_atom"]["bell_w_fidelity"].as_f64().unwrap() > 0.99);

    // 3. 87Sr clock pi-pulse
    let sr = run_json(&[
        "pulse",
        "87Sr",
        "5_1S0",
        "5_3P0",
        "--omega",
        "0.1",
        "--duration",
        "5.0",
        "--samples",
        "11",
    ]);
    assert_eq!(sr["result"]["mode_used"], "schrodinger");
    assert!(sr["result"]["final_populations"][1].as_f64().unwrap() > 0.9999);

    // 4. Levine-Pichler CZ gate preset on 88Sr
    let cz = run_json(&[
        "pulse",
        "88Sr",
        "5_3P1",
        "50_3S1",
        "--atoms",
        "2",
        "--v-rr",
        "1000",
        "--omega",
        "2",
        "--sequence",
        "cz",
        "--samples",
        "11",
    ]);
    assert!(cz["result"]["two_atom"]["cz_gate"]["avg_gate_fidelity"].as_f64().unwrap() > 0.999);

    // 5. Custom 3-level PulseProblem JSON
    let dir = std::env::temp_dir().join(format!("fugu-pulse-cli-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let json_path = dir.join("custom_pulse.json");
    let custom = serde_json::json!({
        "n_atoms": 1,
        "levels": [
            {"label": "g", "detuning_mhz": 0.0},
            {"label": "e", "detuning_mhz": 0.0},
            {"label": "s", "detuning_mhz": 0.0}
        ],
        "initial_state": 0,
        "drives": [
            {"lower": 0, "upper": 1, "omega_mhz": 1.0, "duration_us": 0.5, "start_us": 0.0},
            {"lower": 1, "upper": 2, "omega_mhz": 1.0, "duration_us": 0.5, "start_us": 0.5}
        ],
        "duration_us": 1.0,
        "samples": 11
    });
    std::fs::write(&json_path, serde_json::to_string(&custom).unwrap()).unwrap();
    let out = run_json(&["pulse", "--pulse-json", json_path.to_str().unwrap()]);
    std::fs::remove_dir_all(&dir).ok();
    assert_eq!(out["hilbert_dim"], 3);
    assert!(out["final_populations"][2].as_f64().unwrap() > 0.9999);
}
