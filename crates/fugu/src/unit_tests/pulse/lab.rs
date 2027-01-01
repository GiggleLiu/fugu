use super::*;
use crate::pulse::{solve_pulse, PulseProblem};
use serde_json::{json, Value};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

fn problem(mut setup: Value) -> LabProblem {
    setup["system"] = json!("resolved pair");
    setup["calibration"] = json!("analytic test");
    serde_json::from_value(setup).unwrap()
}

fn last(setup: Value) -> LabSample {
    simulate(&problem(setup)).unwrap().samples.pop().unwrap()
}

fn close(actual: f64, expected: f64) {
    assert!((actual - expected).abs() < 1e-8, "{actual} expected {expected}");
}

#[test]
fn test_lab_driven_clock_matches_full_lindblad_matrix() {
    // Independent full matrix calculation in the generic pulse engine, including
    // recycling, loss from all three trapped levels and coherence damping.
    let full: PulseProblem = serde_json::from_value(json!({
        "n_atoms":1,"levels":[{"label":"g"},{"label":"e","detuning_mhz":-1.2e-6},{"label":"d"}],
        "duration_us":600000,"samples":7,
        "drives":[{"lower":0,"upper":1,"omega_mhz":3.4e-6,"phase_rad":0.3,"duration_us":600000}],
        "decays":[
           {"kind":"jump","from":1,"to":0,"rate_us_inv":2e-6},
           {"kind":"jump","from":1,"to":2,"rate_us_inv":3e-6},
           {"kind":"leakage","from":0,"rate_us_inv":0.4e-6},
           {"kind":"leakage","from":1,"rate_us_inv":0.5e-6},
           {"kind":"leakage","from":2,"rate_us_inv":0.6e-6},
           {"kind":"dephasing","state":1,"rate_us_inv":1.5e-6}
        ]
    }))
    .unwrap();
    let reference = solve_pulse(&full).unwrap();
    let result = simulate(&problem(json!({
        "rates_s_inv":{"return_to_ground":2,"shelving":3,"ground_loss":0.4,"excited_loss":0.5,
            "dark_loss":0.6,"dephasing":1.5},
        "segments":[{"duration_s":0.6,"intervals":6,
            "controls":{"rabi_hz":3.4,"detuning_hz":-1.2,"phase_rad":0.3}}]
    })))
    .unwrap();
    for (i, s) in result.samples.iter().enumerate() {
        for (j, x) in [s.ground, s.excited, s.dark].into_iter().enumerate() {
            close(x, reference.populations[j][i]);
        }
        close(s.lost, reference.leakage[i]);
        close(s.recapture + s.lost, 1.0);
        close(s.flows.shelving, s.dark + s.flows.dark_loss);
        close(s.flows.return_to_ground * 1.5, s.flows.shelving);
    }
}

#[test]
fn test_lab_dark_hold_equal_rates_and_repeated_readout() {
    let p = problem(json!({
        "initial":[0,1,0,0],
        "rates_s_inv":{"return_to_ground":0.02,"shelving":0.03,"ground_loss":0.05,"dark_loss":0.05},
        "segments":[{"duration_s":20,"clear_ground":true},{"duration_s":20}],
        "readout":[[1,0,0,0],[0,1,0,0],[0,0,0,1],[0,0,0,1]]
    }));
    let r = simulate(&p).unwrap();
    let a = (-1.0f64).exp();
    close(r.samples[1].ground, 0.4 * a);
    let s = &r.samples[2];
    close(s.ground, 0.4 * a * a);
    close(s.dark, 1.2 * a * a);
    close(s.excited, a * a);
    close(s.flows.cleared_ground, 0.4 * a);
    close(s.detected[3], s.dark + s.lost);
    close(s.detected.iter().sum(), 1.0);
    close(s.flows.return_to_ground, s.ground + s.flows.ground_loss + s.flows.cleared_ground);
}

#[test]
fn test_lab_density_loss_matches_analytic_decay() {
    let s = last(json!({"initial":[0,1,0,0],"rates_s_inv":{"two_body":0.3},
        "segments":[{"duration_s":10}]}));
    close(s.excited, 0.25);
    close(s.lost, 0.75);
    close(s.flows.two_body, 0.75);
}

#[test]
fn test_lab_ramp_integrates_quadratic_phase_and_variable_rates() {
    let s = last(json!({
        "response":{"quadratic_zeeman_hz_per_t2":0.75,"magnetic_return_s_inv_per_t2":1.5,
            "shelving_s_inv_per_er":0.1},
        "segments":[{"duration_s":0.25,"controls":{"rabi_hz":1}},
          {"duration_s":1,"end_controls":{"magnetic_t":[1,0,0],"trap_depth_er":2}}]
    }));
    // Integrals of t² and t are 1/3 and 1/2. The coherence acquires -π/2 after preparation.
    close(s.excited, 0.5 * (-0.6f64).exp());
    close(s.coherence[0], -0.5 * (-0.3f64).exp());
    close(s.coherence[1], 0.0);
    close(s.ground + s.excited + s.dark, 1.0);
}

#[test]
fn test_lab_magnetic_coupling_projection_and_phase_reversal() {
    for (field, expected) in [([0, 1, 0], 1.0), ([0, -1, 0], 0.0), ([0, 0, 1], 0.5)] {
        let s = last(json!({
            "response":{"magnetic_rabi_hz_per_t_sqrt_mw_cm2":1},
            "probe_polarization":[0,1,0],
            "segments":[{"duration_s":0.25,"controls":{"rabi_hz":1}},
              {"duration_s":0.25,"controls":{"magnetic_t":field,"probe_mw_cm2":1}}]
        }));
        close(s.excited, expected);
    }
}

#[test]
fn test_lab_replay_echo_and_ensemble_coherence() {
    // The two phases differ by pi at the end of the first free precession.
    let p = problem(json!({
        "segments":[
            {"duration_s":0.25,"controls":{"rabi_hz":1}},
            {"duration_s":1},
            {"duration_s":0.5,"controls":{"rabi_hz":1}},
            {"duration_s":1},
            {"duration_s":0.25,"controls":{"rabi_hz":1}}],
        "noise":{"kind":"replay","histories":[
            [{"time_s":0}],
            [{"time_s":0},{"time_s":0.25,"detuning_hz":0.5},{"time_s":1.25},
             {"time_s":1.75,"detuning_hz":0.5},{"time_s":2.75}]]}
    }));
    let r = simulate(&p).unwrap();
    close(r.samples[2].ramsey_amplitude, 0.0);
    close(r.samples[2].excited, 0.5);
    assert!(r.samples[2].ramsey_phase_rad.is_none());
    close(r.samples[4].ramsey_amplitude, 1.0);
    close(r.samples[5].ground, 1.0);
}

#[test]
fn test_lab_subsegment_noise_and_analysis_phase_have_signed_response() {
    let s = last(json!({"segments":[
        {"duration_s":0.25,"controls":{"rabi_hz":1}},
        {"duration_s":1},
        {"duration_s":0.25,"controls":{"rabi_hz":1,"phase_rad":FRAC_PI_2}}],
        "noise":{"kind":"replay","histories":[[
            {"time_s":0},{"time_s":0.75,"detuning_hz":0.5},{"time_s":1.25}]]}
    }));
    close(s.excited, 0.0);
}

#[test]
fn test_lab_joint_field_replay_updates_drive_shift_and_phase() {
    // The replay doubles the magnetic bias and the optical amplitude. The probe shift is
    // quadratic in optical amplitude. The DC field shift uses the total squared field.
    let s = last(json!({
        "response":{"delta_alpha_si": crate::constants::H_SI, "linear_zeeman_hz_per_t":3.0,
            "quadratic_zeeman_hz_per_t2":0.5, "probe_shift_hz_per_mw_cm2":1.5,
            "magnetic_rabi_hz_per_t_sqrt_mw_cm2":1.0},
        "segments":[{"duration_s":0.0625,"controls":{"magnetic_t":[0,0,1],
            "electric_v_m":[1,0,0],"probe_mw_cm2":1,"detuning_hz":12}}],
        "noise":{"kind":"replay","histories":[[{"time_s":0,"magnetic_t":[0,0,1],
            "electric_v_m":[1,0,0],"amplitude_fraction":1,"phase_rad":FRAC_PI_2}]]}
    }));
    // Shift = 6 + 2 + 6 - 2 Hz, f_R = 4 Hz and phase = π/2.
    close(s.excited, 0.5);
    close(s.coherence[0], -0.5);
    close(s.coherence[1], 0.0);
}

#[test]
fn test_lab_pure_dephasing_and_rate_override_preserve_dark_populations() {
    let s = last(json!({
        "rates_s_inv":{"ground_loss":1,"excited_loss":2},
        "segments":[{"duration_s":0.25,"controls":{"rabi_hz":1},"rates_s_inv":{}},
            {"duration_s":5,"rates_s_inv":{"dephasing":0.2}}]
    }));
    close(s.excited, 0.5);
    close(s.ground, 0.5);
    close(s.ramsey_amplitude, (-1.0_f64).exp());
    close(s.lost, 0.0);
}

#[test]
fn test_lab_amplitude_noise_and_shaped_pulse_area() {
    let s = last(json!({"segments":[{"duration_s":1,"controls":{"rabi_hz":100},
      "envelope":{"kind":"piecewise","points":[[0,0],[0.31,0],[0.3125,1],[0.315,0],[1,0]]}}],
      "noise":{"kind":"replay","histories":[[{"time_s":0,"amplitude_fraction":1}]]}
    }));
    close(s.excited, 1.0);
}

#[test]
fn test_lab_linear_phase_ramp_matches_changing_rotating_frame() {
    let s = last(json!({"segments":[{"duration_s":0.5,"intervals":9,
        "controls":{"rabi_hz":1,"detuning_hz":-2},
        "end_controls":{"rabi_hz":1,"detuning_hz":-2,"phase_rad":TAU}}]}));
    close(s.excited, 1.0);
}

#[test]
fn test_lab_seeded_noise_is_independent_of_output_grid() {
    let mut p = problem(json!({"segments":[
        {"duration_s":0.25,"controls":{"rabi_hz":1}},
        {"duration_s":2.0,"controls":{"detuning_hz":1e4}}],
        "noise":{"kind":"gaussian","histories":8,"seed":41,"sigma_hz":0.13,
            "step_s":0.03,"correlation_s":0.2}
    }));
    let a = simulate(&p).unwrap().samples.pop().unwrap();
    assert!(a.ramsey_amplitude > 0.0 && a.ramsey_amplitude < 0.999);
    p.segments[1].intervals = 37;
    let b = simulate(&p).unwrap().samples.pop().unwrap();
    close(a.coherence[0], b.coherence[0]);
    close(a.coherence[1], b.coherence[1]);
}

#[test]
fn test_lab_gaussian_detuning_has_expected_ramsey_envelope() {
    let noise = Noise::Gaussian {
        seed: 42,
        histories: 8192,
        sigma_hz: 0.1,
        step_s: None,
        correlation_s: 0.0,
    };
    let contrast = (0..noise.count())
        .map(|i| (TAU * noise.history(i).next().unwrap().detuning_hz).cos())
        .sum::<f64>()
        / noise.count() as f64;
    assert!((contrast - (-2.0 * PI * PI * 0.01).exp()).abs() < 0.012);
}

#[test]
fn test_lab_rejects_invalid_probabilities_rates_and_timing() {
    for setup in [
        json!({"initial":[0,0,0,0]}),
        json!({"rates_s_inv":{"shelving":-0.1}}),
        json!({"probe_polarization":[0,0,0]}),
        json!({"noise":{"kind":"gaussian","histories":1,"seed":1,"sigma_hz":0.1,"step_s":0}}),
        json!({"noise":{"kind":"replay","histories":[[{"time_s":0},{"time_s":0}]]}}),
        json!({"noise":{"kind":"replay","histories":[]}}),
        json!({"segments":[{"duration_s":1,"intervals":0}]}),
        json!({"segments":[{"duration_s":-1}]}),
        json!({"response":{"rabi_hz_per_sqrt_mw_cm2":1},
            "segments":[{"duration_s":1,"controls":{"rabi_hz":1,"probe_mw_cm2":1}}]}),
        json!({"readout":[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,0]]}),
    ] {
        let mut value = setup;
        if value.get("segments").is_none() {
            value["segments"] = json!([{"duration_s":1}]);
        }
        assert!(simulate(&problem(value.clone())).is_err(), "{value}");
    }
    assert!(serde_json::from_value::<LabProblem>(json!({"system":"a","calibration":"b",
        "segments":[{"duration_s":1,"controls":{"detuning_mhz":1}}]}))
    .is_err());
}
