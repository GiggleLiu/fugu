use super::*;
use crate::atoms::load_atom;

fn two_level_problem(omega_mhz: f64, detuning_mhz: f64, duration_us: f64) -> PulseProblem {
    PulseProblem {
        n_atoms: 1,
        levels: vec![
            PulseLevel { label: "g".into(), detuning_mhz: 0.0 },
            PulseLevel { label: "e".into(), detuning_mhz },
        ],
        initial_state: 0,
        target: Some(TargetSpec::BasisIndex(1)),
        drives: vec![PulseDrive {
            lower: 0,
            upper: 1,
            omega_mhz,
            detuning_mhz: 0.0,
            chirp_mhz_per_us: 0.0,
            phase_rad: 0.0,
            envelope: PulseEnvelope::Square,
            start_us: 0.0,
            duration_us,
            atom_mask: AtomMask::Both,
        }],
        pair_shifts: Vec::new(),
        pair_exchanges: Vec::new(),
        decays: Vec::new(),
        duration_us,
        samples: 51,
        mode: EvolutionMode::Auto,
    }
}

#[test]
fn test_pulse_rabi_oscillation_matches_analytic_resonant_and_detuned() {
    for (omega, det) in [(2.0, 0.0), (2.0, 1.5), (1.3, -2.1)] {
        let mut p = two_level_problem(omega, det, 1.25);
        p.mode = EvolutionMode::Schrodinger;
        let sch = solve_pulse(&p).unwrap();
        p.mode = EvolutionMode::Lindblad;
        let lin = solve_pulse(&p).unwrap();

        let om_eff = (omega * omega + det * det).sqrt();
        let amp = (omega / om_eff).powi(2);
        for (k, &t) in sch.times_us.iter().enumerate() {
            let exact = amp * (PI * om_eff * t).sin().powi(2);
            assert!(
                (sch.populations[1][k] - exact).abs() < 1.0e-8,
                "Schrodinger Rabi mismatch at (ω={omega}, Δ={det}, t={t}): {} vs {exact}",
                sch.populations[1][k]
            );
            assert!(
                (lin.populations[1][k] - exact).abs() < 1.0e-8,
                "Lindblad Rabi mismatch at (ω={omega}, Δ={det}, t={t}): {} vs {exact}",
                lin.populations[1][k]
            );
            assert!(
                (sch.populations[1][k] - lin.populations[1][k]).abs() < 1.0e-8,
                "Schrodinger vs Lindblad mismatch at t={t}"
            );
        }
        assert!(sch.max_trace_error < 1.0e-9);
        assert!(lin.max_trace_error < 1.0e-9);
        assert!((lin.final_purity - 1.0).abs() < 1.0e-9);
    }
}

#[test]
fn test_pulse_smooth_envelopes_preserve_exact_pulse_area() {
    let envs = [
        PulseEnvelope::Gaussian { sigma_frac: Some(0.18) },
        PulseEnvelope::Blackman,
        PulseEnvelope::Sin2,
        PulseEnvelope::Piecewise { points: vec![(0.0, 0.0), (0.25, 1.0), (0.75, 1.0), (1.0, 0.0)] },
    ];
    let dur = 1.0;
    let target_area = 0.73 * PI;
    for env in envs {
        let area_fac = env.area_factor();
        let omega = target_area / (TWO_PI * dur * area_fac);
        let mut p = two_level_problem(omega, 0.0, dur);
        p.drives[0].envelope = env.clone();
        let res = solve_pulse(&p).unwrap();
        let exact = (0.5 * target_area).sin().powi(2);
        assert!(
            (res.final_populations[1] - exact).abs() < 1.0e-7,
            "envelope {env:?} area mismatch: got {}, exact {exact}",
            res.final_populations[1]
        );
    }
}

#[test]
fn test_pulse_ramsey_fringes_match_analytic_formula() {
    let omega = 250.0; // short π/2 pulses (dur = 0.001 us)
    let dur = 0.25 / omega;
    let wait = 0.5;
    for (det, phi2) in [(0.0, 0.0), (0.0, PI), (1.25, 0.0), (0.7, 0.9)] {
        let p = PulseProblem {
            n_atoms: 1,
            levels: vec![
                PulseLevel { label: "g".into(), detuning_mhz: 0.0 },
                PulseLevel { label: "e".into(), detuning_mhz: det },
            ],
            initial_state: 0,
            target: Some(TargetSpec::BasisIndex(1)),
            drives: vec![
                PulseDrive {
                    lower: 0,
                    upper: 1,
                    omega_mhz: omega,
                    detuning_mhz: 0.0,
                    chirp_mhz_per_us: 0.0,
                    phase_rad: 0.0,
                    envelope: PulseEnvelope::Square,
                    start_us: 0.0,
                    duration_us: dur,
                    atom_mask: AtomMask::Both,
                },
                PulseDrive {
                    lower: 0,
                    upper: 1,
                    omega_mhz: omega,
                    detuning_mhz: 0.0,
                    chirp_mhz_per_us: 0.0,
                    phase_rad: phi2,
                    envelope: PulseEnvelope::Square,
                    start_us: dur + wait,
                    duration_us: dur,
                    atom_mask: AtomMask::Both,
                },
            ],
            pair_shifts: Vec::new(),
            pair_exchanges: Vec::new(),
            decays: Vec::new(),
            duration_us: 2.0 * dur + wait,
            samples: 25,
            mode: EvolutionMode::Auto,
        };
        let res = solve_pulse(&p).unwrap();
        // Exact finite-pulse Ramsey formula (Foot / Ramsey 1950):
        let om_eff = (omega * omega + det * det).sqrt();
        let half_p = PI * om_eff * dur;
        let half_free = 0.5 * (TWO_PI * det * wait + phi2);
        let exact = 4.0
            * (omega / om_eff).powi(2)
            * half_p.sin().powi(2)
            * (half_free.cos() * half_p.cos() - (det / om_eff) * half_free.sin() * half_p.sin())
                .powi(2);
        assert!(
            (res.final_populations[1] - exact).abs() < 1.0e-8,
            "Ramsey mismatch (Δ={det}, φ2={phi2}): got {}, exact {exact}",
            res.final_populations[1]
        );
    }

    // Pure dephasing decays Ramsey contrast as exp(-γ_φ * wait).
    let gamma_phi = 1.5;
    let p_deph = PulseProblem {
        n_atoms: 1,
        levels: vec![
            PulseLevel { label: "g".into(), detuning_mhz: 0.0 },
            PulseLevel { label: "e".into(), detuning_mhz: 0.0 },
        ],
        initial_state: 0,
        target: None,
        drives: vec![
            PulseDrive {
                lower: 0,
                upper: 1,
                omega_mhz: 500.0,
                detuning_mhz: 0.0,
                chirp_mhz_per_us: 0.0,
                phase_rad: 0.0,
                envelope: PulseEnvelope::Square,
                start_us: 0.0,
                duration_us: 0.25 / 500.0,
                atom_mask: AtomMask::Both,
            },
            PulseDrive {
                lower: 0,
                upper: 1,
                omega_mhz: 500.0,
                detuning_mhz: 0.0,
                chirp_mhz_per_us: 0.0,
                phase_rad: 0.0,
                envelope: PulseEnvelope::Square,
                start_us: 0.25 / 500.0 + wait,
                duration_us: 0.25 / 500.0,
                atom_mask: AtomMask::Both,
            },
        ],
        pair_shifts: Vec::new(),
        pair_exchanges: Vec::new(),
        decays: vec![DecaySpec::Dephasing { state: 1, rate_us_inv: gamma_phi }],
        duration_us: 2.0 * (0.25 / 500.0) + wait,
        samples: 21,
        mode: EvolutionMode::Lindblad,
    };
    let res = solve_pulse(&p_deph).unwrap();
    let exact = 0.5 * (1.0 + (-gamma_phi * wait).exp());
    assert!(
        (res.final_populations[1] - exact).abs() < 2.0e-3,
        "Ramsey dephasing mismatch: got {}, exact {exact}",
        res.final_populations[1]
    );
}

#[test]
fn test_pulse_damped_optical_bloch_matches_torrey_and_steady_state() {
    // 1. Resonant damped Rabi (Torrey solution): Ω = 2π*1.0, Γ = 1.0 -> underdamped ν = sqrt(Ω^2 - (Γ/4)^2)
    let omega_mhz = 1.0;
    let omega = TWO_PI * omega_mhz;
    let gamma = 1.5;
    let mut p = two_level_problem(omega_mhz, 0.0, 4.0);
    p.decays = vec![DecaySpec::Jump { from: 1, to: 0, rate_us_inv: gamma }];
    p.samples = 41;
    let res = solve_pulse(&p).unwrap();
    assert_eq!(res.mode_used, "lindblad");

    let s = omega * omega / (0.5 * gamma * gamma);
    let ss = 0.5 * s / (1.0 + s);
    let nu = (omega * omega - (0.25 * gamma).powi(2)).sqrt();
    for (k, &t) in res.times_us.iter().enumerate() {
        let exact = ss
            * (1.0
                - (-0.75 * gamma * t).exp()
                    * ((nu * t).cos() + (0.75 * gamma / nu) * (nu * t).sin()));
        assert!(
            (res.populations[1][k] - exact).abs() < 1.0e-7,
            "Torrey mismatch at t={t}: {} vs {exact}",
            res.populations[1][k]
        );
    }
    assert!(res.max_trace_error < 1.0e-9);
    assert!(res.min_population > -1.0e-9);

    // 2. Detuned steady-state check
    let det_mhz = 0.8;
    let det = TWO_PI * det_mhz;
    let mut p_ss = two_level_problem(omega_mhz, det_mhz, 16.0);
    p_ss.decays = vec![DecaySpec::Jump { from: 1, to: 0, rate_us_inv: gamma }];
    p_ss.samples = 2;
    let res_ss = solve_pulse(&p_ss).unwrap();
    let exact_ss = 0.25 * omega * omega / (det * det + 0.25 * gamma * gamma + 0.5 * omega * omega);
    assert!(
        (res_ss.final_populations[1] - exact_ss).abs() < 1.0e-6,
        "steady-state mismatch: {} vs {exact_ss}",
        res_ss.final_populations[1]
    );

    // 3. Out-of-basis leakage conserves Tr(ρ) + P_leak == 1 exactly
    let mut p_lk = two_level_problem(0.0, 0.0, 2.0);
    p_lk.initial_state = 1;
    p_lk.decays = vec![
        DecaySpec::Jump { from: 1, to: 0, rate_us_inv: 0.4 },
        DecaySpec::Leakage { from: 1, rate_us_inv: 0.6 },
    ];
    p_lk.samples = 21;
    let res_lk = solve_pulse(&p_lk).unwrap();
    for (k, &t) in res_lk.times_us.iter().enumerate() {
        let sum = res_lk.populations[0][k] + res_lk.populations[1][k] + res_lk.leakage[k];
        assert!((sum - 1.0).abs() < 1.0e-9, "leakage sum != 1 at t={t}: {sum}");
        assert!((res_lk.populations[1][k] - (-t).exp()).abs() < 1.0e-8);
        assert!((res_lk.leakage[k] - 0.6 * (1.0 - (-t).exp())).abs() < 1.0e-8);
    }
}

#[test]
fn test_pulse_two_atom_rydberg_blockade_sqrt2_omega_and_product_limit() {
    let omega_mhz = 2.0;
    let t_pi_w = 1.0 / (2.0 * 2.0_f64.sqrt() * omega_mhz);

    // 1. V = 0 product limit: P(rr) = P_1(e)^2
    let p_free = PulseProblem {
        n_atoms: 2,
        levels: vec![
            PulseLevel { label: "g".into(), detuning_mhz: 0.0 },
            PulseLevel { label: "r".into(), detuning_mhz: 0.0 },
        ],
        initial_state: 0,
        target: Some(TargetSpec::BasisIndex(3)),
        drives: vec![PulseDrive {
            lower: 0,
            upper: 1,
            omega_mhz,
            detuning_mhz: 0.0,
            chirp_mhz_per_us: 0.0,
            phase_rad: 0.0,
            envelope: PulseEnvelope::Square,
            start_us: 0.0,
            duration_us: 0.25,
            atom_mask: AtomMask::Both,
        }],
        pair_shifts: Vec::new(),
        pair_exchanges: Vec::new(),
        decays: Vec::new(),
        duration_us: 0.25,
        samples: 21,
        mode: EvolutionMode::Schrodinger,
    };
    let r_free = solve_pulse(&p_free).unwrap();
    for (k, &t) in r_free.times_us.iter().enumerate() {
        let pe = (PI * omega_mhz * t).sin().powi(2);
        assert!(
            (r_free.populations[3][k] - pe * pe).abs() < 1.0e-8,
            "product limit mismatch at t={t}"
        );
    }
    assert!(r_free.two_atom.unwrap().concurrence.unwrap() < 1.0e-9);

    // 2. Deep blockade V = 500 * Ω -> collective √2 Ω oscillation into Bell |W>
    let mut p_blk = p_free;
    p_blk.pair_shifts =
        vec![PairShift { state1: 1, state2: 1, shift_mhz: 500.0 * omega_mhz, symmetric: false }];
    p_blk.target = Some(TargetSpec::BellW { ground: 0, excited: 1 });
    p_blk.duration_us = t_pi_w;
    let r_blk = solve_pulse(&p_blk).unwrap();
    let two = r_blk.two_atom.as_ref().unwrap();
    assert!(
        two.bell_w_fidelity.unwrap() > 0.999,
        "expected Bell |W> fidelity > 0.999, got {:?}",
        two.bell_w_fidelity
    );
    assert!(two.concurrence.unwrap() > 0.999);
    assert!(two.double_excitation_max.unwrap() < 1.0e-5);
    assert!((r_blk.target_fidelity.unwrap() - two.bell_w_fidelity.unwrap()).abs() < 1.0e-12);
}

#[test]
fn test_pulse_levine_pichler_cz_gate_fidelity_and_arp_sweep() {
    let omega_mhz = 2.0;
    let (drives, det_mhz, total_us) = levine_pichler_cz_drives(omega_mhz, None).unwrap();
    let cz_prob = PulseProblem {
        n_atoms: 2,
        levels: vec![
            PulseLevel { label: "0".into(), detuning_mhz: 0.0 },
            PulseLevel { label: "1".into(), detuning_mhz: 0.0 },
            PulseLevel { label: "r".into(), detuning_mhz: det_mhz },
        ],
        initial_state: 4,
        target: None,
        drives,
        pair_shifts: vec![PairShift {
            state1: 2,
            state2: 2,
            shift_mhz: 1000.0 * omega_mhz,
            symmetric: false,
        }],
        pair_exchanges: Vec::new(),
        decays: Vec::new(),
        duration_us: total_us,
        samples: 21,
        mode: EvolutionMode::Schrodinger,
    };
    let cz = evaluate_cz_gate_fidelity(&cz_prob).unwrap();
    assert!(cz.avg_gate_fidelity > 0.9995, "Levine–Pichler CZ gate fidelity too low: {cz:?}");
    assert!((cz.controlled_phase_rad - PI).abs() < 0.03, "controlled phase: {cz:?}");

    // Adiabatic rapid passage (Blackman envelope + linear chirp)
    let p_arp = PulseProblem {
        n_atoms: 1,
        levels: vec![
            PulseLevel { label: "g".into(), detuning_mhz: 0.0 },
            PulseLevel { label: "e".into(), detuning_mhz: 0.0 },
        ],
        initial_state: 0,
        target: Some(TargetSpec::BasisIndex(1)),
        drives: vec![PulseDrive {
            lower: 0,
            upper: 1,
            omega_mhz: 4.0,
            detuning_mhz: 0.0,
            chirp_mhz_per_us: 10.0,
            phase_rad: 0.0,
            envelope: PulseEnvelope::Blackman,
            start_us: 0.0,
            duration_us: 2.0,
            atom_mask: AtomMask::Both,
        }],
        pair_shifts: Vec::new(),
        pair_exchanges: Vec::new(),
        decays: Vec::new(),
        duration_us: 2.0,
        samples: 41,
        mode: EvolutionMode::Schrodinger,
    };
    let r_arp = solve_pulse(&p_arp).unwrap();
    assert!(
        r_arp.final_populations[1] > 0.999,
        "ARP population transfer too low: {}",
        r_arp.final_populations[1]
    );
}

#[test]
fn test_pulse_atomic_builders_hydrogen_rb_blockade_and_sr_clock() {
    // 1. 1H 1S1/2 <-> 2P3/2 with intensity & spontaneous decay
    let h = AlkaliAtom::new_with_cache(load_atom("1H").unwrap(), None).unwrap();
    let h_out = simulate_alkali_pulse(
        &h,
        &AtomicPulseSpec {
            lower: "1S1/2".into(),
            upper: "2P3/2".into(),
            n_atoms: 1,
            r_um: None,
            v_rr_mhz: None,
            omega_mhz: None,
            intensity_w_cm2: Some(10.0),
            detuning_mhz: 0.0,
            chirp_mhz_per_us: 0.0,
            phase_rad: 0.0,
            envelope: PulseEnvelope::Square,
            duration_us: 0.05,
            sequence: PulseSequence::Single,
            include_decay: true,
            temp_k: 300.0,
            gamma_decay_us_inv: None,
            dephasing_us_inv: 0.0,
            samples: 21,
            mode: EvolutionMode::Auto,
            theta_deg: 0.0,
            b_field_gauss: 0.0,
            e_field_v_cm: 0.0,
        },
    )
    .unwrap();
    assert!(h_out.omega_mhz > 0.0 && h_out.gamma_in_basis_us_inv > 100.0);
    assert_eq!(h_out.result.mode_used, "lindblad");

    // 2. 88Sr 5_3P1 <-> 70_3S1 2-atom blockade at R = 5 um (fast CI unit test without cold 87Rb core)
    let sr88 = DivalentAtom::new(load_atom("88Sr").unwrap()).unwrap();
    let om = 2.0;
    let sr_blk = simulate_divalent_pulse(
        &sr88,
        &AtomicPulseSpec {
            lower: "5_3P1".into(),
            upper: "70_3S1".into(),
            n_atoms: 2,
            r_um: Some(5.0),
            v_rr_mhz: None,
            omega_mhz: Some(om),
            intensity_w_cm2: None,
            detuning_mhz: 0.0,
            chirp_mhz_per_us: 0.0,
            phase_rad: 0.0,
            envelope: PulseEnvelope::Square,
            duration_us: 1.0 / (2.0 * 2.0_f64.sqrt() * om),
            sequence: PulseSequence::Single,
            include_decay: true,
            temp_k: 300.0,
            gamma_decay_us_inv: None,
            dephasing_us_inv: 0.0,
            samples: 21,
            mode: EvolutionMode::Auto,
            theta_deg: 0.0,
            b_field_gauss: 0.0,
            e_field_v_cm: 0.0,
        },
    )
    .unwrap();
    assert!(sr_blk.v_rr_mhz.unwrap().abs() > 10.0);
    assert!(sr_blk.result.two_atom.unwrap().bell_w_fidelity.unwrap() > 0.99);

    // 3. Reject intensity_w_cm2 on forbidden transition & r_um on non-Rydberg upper state
    let forb = simulate_alkali_pulse(
        &h,
        &AtomicPulseSpec {
            lower: "1S1/2".into(),
            upper: "2S1/2".into(),
            n_atoms: 1,
            r_um: None,
            v_rr_mhz: None,
            omega_mhz: None,
            intensity_w_cm2: Some(10.0),
            detuning_mhz: 0.0,
            chirp_mhz_per_us: 0.0,
            phase_rad: 0.0,
            envelope: PulseEnvelope::Square,
            duration_us: 0.1,
            sequence: PulseSequence::Single,
            include_decay: false,
            temp_k: 300.0,
            gamma_decay_us_inv: None,
            dephasing_us_inv: 0.0,
            samples: 5,
            mode: EvolutionMode::Auto,
            theta_deg: 0.0,
            b_field_gauss: 0.0,
            e_field_v_cm: 0.0,
        },
    );
    assert!(forb.is_err(), "forbidden intensity_w_cm2 should be rejected");
    let non_ryd = simulate_alkali_pulse(
        &h,
        &AtomicPulseSpec {
            lower: "2P3/2".into(),
            upper: "1S1/2".into(),
            n_atoms: 2,
            r_um: Some(5.0),
            v_rr_mhz: None,
            omega_mhz: Some(1.0),
            intensity_w_cm2: None,
            detuning_mhz: 0.0,
            chirp_mhz_per_us: 0.0,
            phase_rad: 0.0,
            envelope: PulseEnvelope::Square,
            duration_us: 0.1,
            sequence: PulseSequence::Single,
            include_decay: false,
            temp_k: 300.0,
            gamma_decay_us_inv: None,
            dephasing_us_inv: 0.0,
            samples: 5,
            mode: EvolutionMode::Auto,
            theta_deg: 0.0,
            b_field_gauss: 0.0,
            e_field_v_cm: 0.0,
        },
    );
    assert!(non_ryd.is_err(), "r_um on non-Rydberg upper state should be rejected");

    // 4. 87Sr 5_1S0 <-> 5_3P0 clock π-pulse
    let sr = DivalentAtom::new(load_atom("87Sr").unwrap()).unwrap();
    let sr_out = simulate_divalent_pulse(
        &sr,
        &AtomicPulseSpec {
            lower: "5_1S0".into(),
            upper: "5_3P0".into(),
            n_atoms: 1,
            r_um: None,
            v_rr_mhz: None,
            omega_mhz: Some(0.1),
            intensity_w_cm2: None,
            detuning_mhz: 0.0,
            chirp_mhz_per_us: 0.0,
            phase_rad: 0.0,
            envelope: PulseEnvelope::Square,
            duration_us: 5.0,
            sequence: PulseSequence::Single,
            include_decay: false,
            temp_k: 300.0,
            gamma_decay_us_inv: None,
            dephasing_us_inv: 0.0,
            samples: 21,
            mode: EvolutionMode::Auto,
            theta_deg: 0.0,
            b_field_gauss: 0.0,
            e_field_v_cm: 0.0,
        },
    )
    .unwrap();
    assert!(sr_out.result.final_populations[1] > 0.9999);
    assert_eq!(sr_out.result.mode_used, "schrodinger");
}

#[test]
fn test_pulse_rejects_invalid_inputs_and_mode_mismatch() {
    // Schrodinger mode rejects nonzero decay
    let mut p = two_level_problem(1.0, 0.0, 1.0);
    p.decays = vec![DecaySpec::Dephasing { state: 1, rate_us_inv: 0.1 }];
    p.mode = EvolutionMode::Schrodinger;
    assert!(solve_pulse(&p).is_err());

    // Atom2 on single atom rejected
    let mut p2 = two_level_problem(1.0, 0.0, 1.0);
    p2.drives[0].atom_mask = AtomMask::Atom2;
    assert!(solve_pulse(&p2).is_err());

    // Hilbert dim > MAX_HILBERT_DIM rejected (9^2 = 81 > 64)
    let big = PulseProblem {
        n_atoms: 2,
        levels: (0..9).map(|i| PulseLevel { label: format!("s{i}"), detuning_mhz: 0.0 }).collect(),
        initial_state: 0,
        target: None,
        drives: Vec::new(),
        pair_shifts: Vec::new(),
        pair_exchanges: Vec::new(),
        decays: Vec::new(),
        duration_us: 1.0,
        samples: 2,
        mode: EvolutionMode::Auto,
    };
    assert!(solve_pulse(&big).is_err());

    // Negative duration and non-finite detuning rejected
    let mut p_neg = two_level_problem(1.0, 0.0, -1.0);
    assert!(solve_pulse(&p_neg).is_err());
    p_neg.duration_us = 1.0;
    p_neg.levels[1].detuning_mhz = f64::NAN;
    assert!(solve_pulse(&p_neg).is_err());
}

#[test]
fn test_pulse_review_regressions_narrow_gaussian_cz_channel_and_bbr_methods() {
    // 1. Narrow Gaussian pi-pulse must be resolved independently of `samples = 2`.
    let env = PulseEnvelope::Gaussian { sigma_frac: Some(0.001) };
    let omega_pi = 0.5 / env.area_factor();
    let p_g = PulseProblem {
        n_atoms: 1,
        levels: vec![
            PulseLevel { label: "g".into(), detuning_mhz: 0.0 },
            PulseLevel { label: "e".into(), detuning_mhz: 0.0 },
        ],
        initial_state: 0,
        target: Some(TargetSpec::BasisIndex(1)),
        drives: vec![PulseDrive {
            lower: 0,
            upper: 1,
            atom_mask: AtomMask::Both,
            omega_mhz: omega_pi,
            detuning_mhz: 0.0,
            chirp_mhz_per_us: 0.0,
            phase_rad: 0.0,
            envelope: env,
            start_us: 0.0,
            duration_us: 1.0,
        }],
        pair_shifts: Vec::new(),
        pair_exchanges: Vec::new(),
        decays: Vec::new(),
        duration_us: 1.0,
        samples: 2,
        mode: EvolutionMode::Schrodinger,
    };
    let out_g = solve_pulse(&p_g).unwrap();
    assert!(
        out_g.final_populations[1] > 0.9999,
        "narrow Gaussian pi-pulse missed: P1={:.6}",
        out_g.final_populations[1]
    );

    // 2. Dissipative CZ reset |1> -> |0>: exact Choi average gate fidelity is 0.25 (not 0.4).
    let p_reset = PulseProblem {
        n_atoms: 2,
        levels: vec![
            PulseLevel { label: "0".into(), detuning_mhz: 0.0 },
            PulseLevel { label: "1".into(), detuning_mhz: 0.0 },
            PulseLevel { label: "r".into(), detuning_mhz: 0.0 },
        ],
        initial_state: 0,
        target: None,
        drives: Vec::new(),
        pair_shifts: Vec::new(),
        pair_exchanges: Vec::new(),
        decays: vec![DecaySpec::Jump { from: 1, to: 0, rate_us_inv: 100.0 }],
        duration_us: 1.0,
        samples: 2,
        mode: EvolutionMode::Lindblad,
    };
    let cz_reset = evaluate_cz_gate_fidelity(&p_reset).unwrap();
    assert!(
        (cz_reset.avg_gate_fidelity - 0.25).abs() < 1.0e-3
            && (cz_reset.bell_fidelity - 0.0625).abs() < 1.0e-3,
        "reset channel CZ fidelity wrong: avg={:.6}, bell={:.6}",
        cz_reset.avg_gate_fidelity,
        cz_reset.bell_fidelity
    );

    // 3. Atom1-only resonant pi pulse |1> <-> |r>: |01> stays untouched, |10> transfers out.
    let p_asym = PulseProblem {
        n_atoms: 2,
        levels: vec![
            PulseLevel { label: "0".into(), detuning_mhz: 0.0 },
            PulseLevel { label: "1".into(), detuning_mhz: 0.0 },
            PulseLevel { label: "r".into(), detuning_mhz: 0.0 },
        ],
        initial_state: 0,
        target: None,
        drives: vec![PulseDrive {
            lower: 1,
            upper: 2,
            atom_mask: AtomMask::Atom1,
            omega_mhz: 1.0,
            detuning_mhz: 0.0,
            chirp_mhz_per_us: 0.0,
            phase_rad: 0.0,
            envelope: PulseEnvelope::Square,
            start_us: 0.0,
            duration_us: 0.5,
        }],
        pair_shifts: Vec::new(),
        pair_exchanges: Vec::new(),
        decays: Vec::new(),
        duration_us: 0.5,
        samples: 2,
        mode: EvolutionMode::Schrodinger,
    };
    let cz_asym = evaluate_cz_gate_fidelity(&p_asym).unwrap();
    // |00>, |01> stay in comp space; |10>, |11> leave comp space => leakage = 0.5, M = diag(1,1,0,0).
    assert!(
        (cz_asym.rydberg_leakage - 0.5).abs() < 1.0e-6
            && (cz_asym.avg_gate_fidelity - 0.3).abs() < 1.0e-6,
        "Atom1-addressed CZ wrong: leak={:.6}, avg={:.6}",
        cz_asym.rydberg_leakage,
        cz_asym.avg_gate_fidelity
    );

    // 4. Finite-T alkali Rydberg decay attributes photoionization method when included.
    let h = AlkaliAtom::new_with_cache(load_atom("1H").unwrap(), None).unwrap();
    let h_pi = simulate_alkali_pulse(
        &h,
        &AtomicPulseSpec {
            lower: "1S1/2".into(),
            upper: "30P3/2".into(),
            n_atoms: 1,
            r_um: None,
            v_rr_mhz: None,
            omega_mhz: Some(1.0),
            intensity_w_cm2: None,
            detuning_mhz: 0.0,
            chirp_mhz_per_us: 0.0,
            phase_rad: 0.0,
            envelope: PulseEnvelope::Square,
            duration_us: 0.5,
            sequence: PulseSequence::Single,
            include_decay: true,
            temp_k: 300.0,
            gamma_decay_us_inv: None,
            dephasing_us_inv: 0.0,
            samples: 5,
            mode: EvolutionMode::Auto,
            theta_deg: 0.0,
            b_field_gauss: 0.0,
            e_field_v_cm: 0.0,
        },
    )
    .unwrap();
    let lf = compute_lifetime(&h, 30, 1, 1.5, 300.0);
    if lf.rate_bbr_pi_s_inv.is_some() {
        for m in &lf.pi_methods {
            assert!(
                h_pi.methods.contains(m),
                "missing PI method {m:?} in pulse outcome methods: {:?}",
                h_pi.methods
            );
        }
    }
}
