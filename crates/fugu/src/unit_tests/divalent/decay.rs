use std::f64::consts::{FRAC_1_SQRT_2, PI};

use super::*;
use crate::constants::{C_AU, TIME_AU_S};

fn exact_planck_xk_tail(k: u32, a: f64) -> f64 {
    // Exact polylogarithm series for int_a^inf x^k / (exp(x) - 1) dx (k = 0, 1, 2, 3).
    let mut sum = 0.0_f64;
    for m_u in 1..=2000u32 {
        let m = f64::from(m_u);
        let em = (-m * a).exp();
        if em == 0.0 {
            break;
        }
        let m2 = m * m;
        let m3 = m2 * m;
        let m4 = m2 * m2;
        let poly = match k {
            0 => 1.0 / m,
            1 => a / m + 1.0 / m2,
            2 => a * a / m + 2.0 * a / m2 + 2.0 / m3,
            3 => a.powi(3) / m + 3.0 * a * a / m2 + 6.0 * a / m3 + 6.0 / m4,
            _ => unreachable!(),
        };
        let term = em * poly;
        sum += term;
        if term <= 1.0e-16 * sum {
            break;
        }
    }
    sum
}

fn two_channel_state(j: f64, energy_au: f64, z_open: f64, z_closed: f64) -> DivalentChannelState {
    DivalentChannelState {
        species: "Analytic".to_string(),
        label: "test_initial".to_string(),
        j,
        energy_au,
        is_ground: false,
        channels: vec![
            DivalentChannel {
                label: "open".to_string(),
                kind: ChannelKind::Open,
                amplitude: ChannelAmplitude::Signed(z_open),
            },
            DivalentChannel {
                label: "closed".to_string(),
                kind: ChannelKind::Closed,
                amplitude: ChannelAmplitude::Signed(z_closed),
            },
        ],
        energy_methods: vec![Method::TwoElectronMqdt],
    }
}

fn bound_target(
    label: &str,
    j: f64,
    energy_au: f64,
    dipoles: Vec<ChannelDipole>,
) -> BoundDecayTarget {
    BoundDecayTarget {
        label: label.to_string(),
        j,
        energy_au,
        channel_dipoles_au: dipoles,
        energy_methods: vec![Method::TwoElectronMqdt],
        matrix_method: Some(Method::CoulombRadial),
        e1_source: None,
    }
}

#[test]
fn test_bound_bound_coherent_open_closed_interference_and_cancellation() {
    let e_i = -0.02;
    let j_i = 2.0;
    let pref = 4.0 / (3.0 * C_AU.powi(3) * (2.0 * j_i + 1.0) * TIME_AU_S);

    let targets = vec![
        bound_target(
            "lower_a",
            1.0,
            -0.05,
            vec![ChannelDipole::Signed(3.0), ChannelDipole::Signed(4.0)],
        ),
        bound_target(
            "lower_b",
            2.0,
            -0.04,
            vec![ChannelDipole::Signed(2.0), ChannelDipole::Signed(1.0)],
        ),
    ];

    // Destructive sign: Z_o = 0.8, Z_c = -0.6 => D_a = 0.8*3 - 0.6*4 = 0, D_b = 0.8*2 - 0.6*1 = 1.
    let state_neg = two_channel_state(j_i, e_i, 0.8, -0.6);
    let d_a_neg = coherent_reduced_e1(&state_neg, &targets[0]).unwrap().unwrap();
    let d_b_neg = coherent_reduced_e1(&state_neg, &targets[1]).unwrap().unwrap();
    assert!(d_a_neg.abs() < 1.0e-14, "expected destructive cancellation, got {d_a_neg:e}");
    assert!((d_b_neg - 1.0).abs() < 1.0e-14, "got {d_b_neg}");

    let life_neg = compute_multichannel_lifetime(
        &state_neg,
        &targets,
        &DivalentContinuumSpec::Unavailable,
        0.0,
    )
    .unwrap();
    let expected_neg = pref * 0.02_f64.powi(3) * 1.0;
    assert!((life_neg.rate_radiative_s_inv - expected_neg).abs() / expected_neg < 1.0e-13);

    // Constructive sign: Z_o = 0.8, Z_c = +0.6 => D_a = 4.8, D_b = 2.2.
    let state_pos = two_channel_state(j_i, e_i, 0.8, 0.6);
    let life_pos = compute_multichannel_lifetime(
        &state_pos,
        &targets,
        &DivalentContinuumSpec::Unavailable,
        0.0,
    )
    .unwrap();
    let expected_pos =
        pref * (0.03_f64.powi(3) * 4.8_f64.powi(2) + 0.02_f64.powi(3) * 2.2_f64.powi(2));
    assert!((life_pos.rate_radiative_s_inv - expected_pos).abs() / expected_pos < 1.0e-13);

    // Average of (+) and (-) coherent rates equals the incoherent channel sum (cross terms cancel).
    let incoherent = pref
        * (0.03_f64.powi(3) * (0.64 * 9.0 + 0.36 * 16.0)
            + 0.02_f64.powi(3) * (0.64 * 4.0 + 0.36 * 1.0));
    let avg = 0.5 * (life_pos.rate_radiative_s_inv + life_neg.rate_radiative_s_inv);
    assert!((avg - incoherent).abs() / incoherent < 1.0e-13);

    // Exact IEEE-754 zero cancellation on a single modeled lower decay channel.
    let state_exact_cancel = two_channel_state(1.0, e_i, FRAC_1_SQRT_2, -FRAC_1_SQRT_2);
    let cancel_target = vec![bound_target(
        "cancel_only",
        0.0,
        -0.05,
        vec![ChannelDipole::Signed(3.0), ChannelDipole::Signed(3.0)],
    )];
    let life_zero = compute_multichannel_lifetime(
        &state_exact_cancel,
        &cancel_target,
        &DivalentContinuumSpec::Unavailable,
        0.0,
    )
    .unwrap();
    assert_eq!(life_zero.rate_radiative_s_inv, 0.0);
    assert!(life_zero.tau_radiative_us.is_infinite());
    assert_eq!(life_zero.rate_bbr_pi_s_inv, Some(0.0));
    assert!(life_zero.tau_total_with_pi_us.unwrap().is_infinite());
}

#[test]
fn test_bound_bound_bbr_absorption_stimulated_emission_and_t0_limit() {
    let initial = DivalentChannelState {
        species: "Analytic".to_string(),
        label: "initial".to_string(),
        j: 1.0,
        energy_au: -0.002,
        is_ground: false,
        channels: vec![DivalentChannel {
            label: "open".to_string(),
            kind: ChannelKind::Open,
            amplitude: ChannelAmplitude::Signed(1.0),
        }],
        energy_methods: vec![Method::TwoElectronMqdt],
    };
    let targets = vec![
        bound_target("lower", 0.0, -0.003, vec![ChannelDipole::Signed(5.0)]),
        bound_target("upper", 2.0, -0.0005, vec![ChannelDipole::Signed(4.0)]),
    ];
    let pref = 4.0 / (3.0 * C_AU.powi(3) * 3.0 * TIME_AU_S);
    let a_lower = pref * 0.001_f64.powi(3) * 25.0;
    let a_upper = pref * 0.0015_f64.powi(3) * 16.0;

    let cold =
        compute_multichannel_lifetime(&initial, &targets, &DivalentContinuumSpec::Unavailable, 0.0)
            .unwrap();
    assert!((cold.rate_radiative_s_inv - a_lower).abs() / a_lower < 1.0e-13);
    assert_eq!(cold.rate_bbr_s_inv, 0.0);
    assert!(cold.tau_bbr_us.is_infinite());
    assert_eq!(cold.tau_total_us, cold.tau_radiative_us);
    assert_eq!(cold.rate_bbr_pi_s_inv, Some(0.0));
    assert_eq!(cold.tau_total_with_pi_us, Some(cold.tau_total_us));
    assert_eq!(cold.top_channels.len(), 1);
    assert_eq!(cold.top_channels[0].kind, "spontaneous");

    let temp_k = 300.0;
    let kbt = KB_AU_PER_K * temp_k;
    let warm = compute_multichannel_lifetime(
        &initial,
        &targets,
        &DivalentContinuumSpec::Unavailable,
        temp_k,
    )
    .unwrap();
    let bbr_stim = a_lower / (0.001 / kbt).exp_m1();
    let bbr_abs = a_upper / (0.0015 / kbt).exp_m1();
    let expected_bbr = bbr_stim + bbr_abs;
    assert!((warm.rate_radiative_s_inv - a_lower).abs() / a_lower < 1.0e-13);
    assert!((warm.rate_bbr_s_inv - expected_bbr).abs() / expected_bbr < 1.0e-13);
    assert_eq!(warm.rate_bbr_pi_s_inv, None);
    assert_eq!(warm.tau_total_with_pi_us, None);
    assert!(warm.rate_methods(true, true, true).is_empty());
    let has_stim =
        warm.top_channels.iter().any(|c| c.kind == "bbr_stim_emit" && c.final_state == "lower");
    let has_abs =
        warm.top_channels.iter().any(|c| c.kind == "bbr_absorb" && c.final_state == "upper");
    assert!(has_stim && has_abs);
}

#[test]
fn test_continuum_pi_matches_exact_analytic_planck_kramers_and_thermal_scaling() {
    let pref = 4.0 / (3.0 * C_AU.powi(3) * TIME_AU_S); // J_i = 0 => 2 J_i + 1 = 1
    let d0 = 2.5;
    let temp_k = 300.0;
    let kbt = KB_AU_PER_K * temp_k;

    // 1. Constant energy-normalized dipole D(E) = d0 across small, intermediate, and Wien regimes.
    for &a in &[0.05, 1.0, 8.0] {
        let ion_au = a * kbt;
        let initial = DivalentChannelState {
            species: "Analytic".to_string(),
            label: "s0".to_string(),
            j: 0.0,
            energy_au: -ion_au,
            is_ground: true,
            channels: vec![DivalentChannel {
                label: "open".to_string(),
                kind: ChannelKind::Open,
                amplitude: ChannelAmplitude::Signed(1.0),
            }],
            energy_methods: vec![],
        };
        let continuum = DivalentContinuumSpec::Complete(vec![ContinuumFinalChannel {
            label: "ep_1P1".to_string(),
            j_final: 1.0,
            threshold_au: 0.0,
            phase_shift_pi: None,
            channel_couplings: vec![ContinuumCoupling::constant(d0)],
        }]);
        let got = compute_multichannel_bbr_pi_rate(&initial, &continuum, temp_k).unwrap().unwrap();
        let exact = pref * d0 * d0 * kbt.powi(4) * exact_planck_xk_tail(3, a);
        let rel = (got - exact).abs() / exact;
        assert!(
            rel < 1.0e-10,
            "constant D(E) at a={a}: got={got:.12e}, exact={exact:.12e}, rel={rel:.3e}"
        );
    }

    // 2. Exact Kramers-like D(E) = d0 * (Delta_I / (Delta_I + E))^(3/2):
    //    exact integral = pref * d0^2 * Delta_I^3 * k_B T * (-ln(1 - exp(-a))).
    for &a in &[0.02, 0.5, 5.0] {
        let ion_au = a * kbt;
        let initial = DivalentChannelState {
            species: "Analytic".to_string(),
            label: "s0".to_string(),
            j: 0.0,
            energy_au: -ion_au,
            is_ground: true,
            channels: vec![DivalentChannel {
                label: "open".to_string(),
                kind: ChannelKind::Open,
                amplitude: ChannelAmplitude::Signed(1.0),
            }],
            energy_methods: vec![],
        };
        let continuum = DivalentContinuumSpec::Complete(vec![ContinuumFinalChannel {
            label: "kramers".to_string(),
            j_final: 1.0,
            threshold_au: 0.0,
            phase_shift_pi: None,
            channel_couplings: vec![ContinuumCoupling::supplied(move |e| {
                d0 * (ion_au / (ion_au + e)).powf(1.5)
            })],
        }]);
        let got = compute_multichannel_bbr_pi_rate(&initial, &continuum, temp_k).unwrap().unwrap();
        let exact = pref * d0 * d0 * ion_au.powi(3) * kbt * (-(-(-a).exp()).ln_1p());
        let rel = (got - exact).abs() / exact;
        assert!(
            rel < 1.0e-10,
            "Kramers D(E) at a={a}: got={got:.12e}, exact={exact:.12e}, rel={rel:.3e}"
        );
    }

    // 3. Thermal scaling: T^4 Stefan-Boltzmann limit (a << 1) and Wien exponential suppression.
    let ion_small = 1.0e-4 * kbt;
    let state_small = DivalentChannelState {
        species: "Analytic".to_string(),
        label: "s0_small_I".to_string(),
        j: 0.0,
        energy_au: -ion_small,
        is_ground: true,
        channels: vec![DivalentChannel {
            label: "open".to_string(),
            kind: ChannelKind::Open,
            amplitude: ChannelAmplitude::Signed(1.0),
        }],
        energy_methods: vec![],
    };
    let cont_const = DivalentContinuumSpec::Complete(vec![ContinuumFinalChannel {
        label: "ep".to_string(),
        j_final: 1.0,
        threshold_au: 0.0,
        phase_shift_pi: None,
        channel_couplings: vec![ContinuumCoupling::constant(1.0)],
    }]);
    let r_t1 = compute_multichannel_bbr_pi_rate(&state_small, &cont_const, 300.0).unwrap().unwrap();
    let r_t2 = compute_multichannel_bbr_pi_rate(&state_small, &cont_const, 600.0).unwrap().unwrap();
    let ratio = r_t2 / r_t1;
    assert!((ratio - 16.0).abs() < 1.0e-4, "expected T^4 scaling (16x), got {ratio}");
    let stefan_t2 = pref * (PI.powi(4) / 15.0) * (KB_AU_PER_K * 600.0).powi(4);
    assert!((r_t2 - stefan_t2).abs() / stefan_t2 < 1.0e-4);

    // 4. Multi-threshold continuum: excited threshold is exponentially suppressed vs ground threshold.
    let e_i = -0.001;
    let state_mt = DivalentChannelState {
        species: "Analytic".to_string(),
        label: "mt".to_string(),
        j: 0.0,
        energy_au: e_i,
        is_ground: true,
        channels: vec![DivalentChannel {
            label: "open".to_string(),
            kind: ChannelKind::Open,
            amplitude: ChannelAmplitude::Signed(1.0),
        }],
        energy_methods: vec![],
    };
    let ch_ground = ContinuumFinalChannel {
        label: "ground_ion".to_string(),
        j_final: 1.0,
        threshold_au: 0.0,
        phase_shift_pi: None,
        channel_couplings: vec![ContinuumCoupling::constant(1.0)],
    };
    let ch_excited = ContinuumFinalChannel {
        label: "excited_ion".to_string(),
        j_final: 1.0,
        threshold_au: 0.009,
        phase_shift_pi: None,
        channel_couplings: vec![ContinuumCoupling::constant(1.0)],
    };
    let r_g = compute_multichannel_bbr_pi_rate(
        &state_mt,
        &DivalentContinuumSpec::Complete(vec![ch_ground.clone()]),
        temp_k,
    )
    .unwrap()
    .unwrap();
    let r_e = compute_multichannel_bbr_pi_rate(
        &state_mt,
        &DivalentContinuumSpec::Complete(vec![ch_excited.clone()]),
        temp_k,
    )
    .unwrap()
    .unwrap();
    let r_both = compute_multichannel_bbr_pi_rate(
        &state_mt,
        &DivalentContinuumSpec::Complete(vec![ch_ground, ch_excited]),
        temp_k,
    )
    .unwrap()
    .unwrap();
    assert!(r_e > 0.0 && r_e < 1.0e-2 * r_g);
    assert!((r_both - (r_g + r_e)).abs() / r_both < 1.0e-13);
}

#[test]
fn test_continuum_pi_coherent_destructive_and_constructive_interference() {
    let temp_k = 300.0;
    let kbt = KB_AU_PER_K * temp_k;
    let ion_au = 1.5 * kbt;

    // 1. Exact destructive cancellation between open and closed channels at T > 0.
    let state_destr = two_channel_state(0.0, -ion_au, FRAC_1_SQRT_2, -FRAC_1_SQRT_2);
    let state_constr = two_channel_state(0.0, -ion_au, FRAC_1_SQRT_2, FRAC_1_SQRT_2);
    let cont_equal = DivalentContinuumSpec::Complete(vec![ContinuumFinalChannel {
        label: "ep".to_string(),
        j_final: 1.0,
        threshold_au: 0.0,
        phase_shift_pi: None,
        channel_couplings: vec![ContinuumCoupling::constant(2.5), ContinuumCoupling::constant(2.5)],
    }]);
    let cont_open_only = DivalentContinuumSpec::Complete(vec![ContinuumFinalChannel {
        label: "ep".to_string(),
        j_final: 1.0,
        threshold_au: 0.0,
        phase_shift_pi: None,
        channel_couplings: vec![ContinuumCoupling::constant(2.5), ContinuumCoupling::Zero],
    }]);
    let r_destr =
        compute_multichannel_bbr_pi_rate(&state_destr, &cont_equal, temp_k).unwrap().unwrap();
    let r_constr =
        compute_multichannel_bbr_pi_rate(&state_constr, &cont_equal, temp_k).unwrap().unwrap();
    let r_open =
        compute_multichannel_bbr_pi_rate(&state_constr, &cont_open_only, temp_k).unwrap().unwrap();
    assert_eq!(r_destr, 0.0);
    assert!((r_constr - 4.0 * r_open).abs() / r_constr < 1.0e-13);

    // 2. Energy-dependent sign crossing (Cooper/Fano-like node at E = Delta_I / 3):
    //    d_o(E) = (I / (I + E))^(3/2), d_c(E) = d_o(E) * ((I + E) / I).
    let state_mix = two_channel_state(0.0, -ion_au, 0.8, -0.6);
    let cont_crossing = DivalentContinuumSpec::Complete(vec![ContinuumFinalChannel {
        label: "crossing".to_string(),
        j_final: 1.0,
        threshold_au: 0.0,
        phase_shift_pi: None,
        channel_couplings: vec![
            ContinuumCoupling::supplied(move |e| (ion_au / (ion_au + e)).powf(1.5)),
            ContinuumCoupling::supplied(move |e| {
                (ion_au / (ion_au + e)).powf(1.5) * ((ion_au + e) / ion_au)
            }),
        ],
    }]);
    let got_mix =
        compute_multichannel_bbr_pi_rate(&state_mix, &cont_crossing, temp_k).unwrap().unwrap();
    let a = ion_au / kbt;
    let pref = 4.0 / (3.0 * C_AU.powi(3) * TIME_AU_S);
    let i0 = exact_planck_xk_tail(0, a);
    let i1 = exact_planck_xk_tail(1, a);
    let i2 = exact_planck_xk_tail(2, a);
    let exact_mix = pref
        * ion_au.powi(3)
        * kbt
        * (0.64 * i0 + (2.0 * 0.8 * (-0.6) / a) * i1 + (0.36 / (a * a)) * i2);
    let incoherent_mix = pref * ion_au.powi(3) * kbt * (0.64 * i0 + (0.36 / (a * a)) * i2);
    assert!((got_mix - exact_mix).abs() / exact_mix < 1.0e-10);
    assert!(got_mix < 0.25 * incoherent_mix);

    // 3. Coherent cancellation using signed Numerov bound-free radial wavefunctions.
    let state_num_destr = two_channel_state(0.0, -0.5, FRAC_1_SQRT_2, -FRAC_1_SQRT_2);
    let state_num_constr = two_channel_state(0.0, -0.5, FRAC_1_SQRT_2, FRAC_1_SQRT_2);
    let c_num = ContinuumCoupling::coulomb_lsj(1.0, 0, 0, 0.0, 1, 1.0, 0.0, 1.0e-5, 1.0);
    let cont_num_both = DivalentContinuumSpec::Complete(vec![ContinuumFinalChannel {
        label: "num_ep".to_string(),
        j_final: 1.0,
        threshold_au: 0.0,
        phase_shift_pi: Some(0.15),
        channel_couplings: vec![c_num.clone(), c_num.clone()],
    }]);
    let cont_num_one = DivalentContinuumSpec::Complete(vec![ContinuumFinalChannel {
        label: "num_ep".to_string(),
        j_final: 1.0,
        threshold_au: 0.0,
        phase_shift_pi: Some(0.15),
        channel_couplings: vec![c_num, ContinuumCoupling::Zero],
    }]);
    let r_num_destr = compute_multichannel_bbr_pi_rate(&state_num_destr, &cont_num_both, 50_000.0)
        .unwrap()
        .unwrap();
    let r_num_constr =
        compute_multichannel_bbr_pi_rate(&state_num_constr, &cont_num_both, 50_000.0)
            .unwrap()
            .unwrap();
    let r_num_one = compute_multichannel_bbr_pi_rate(&state_num_constr, &cont_num_one, 50_000.0)
        .unwrap()
        .unwrap();
    assert_eq!(r_num_destr, 0.0);
    assert!(r_num_one > 0.0);
    assert!((r_num_constr - 4.0 * r_num_one).abs() / r_num_constr < 1.0e-13);
}

#[test]
fn test_continuum_pi_hydrogenic_numerov_matches_exact_stobbe_singlet_and_triplet() {
    // Independent exact Stobbe (1930) hydrogen 1s -> Ep photoionization rate at T = 50,000 K,
    // integrated via independent composite Simpson quadrature.
    let temp_k = 50_000.0;
    let kbt = KB_AU_PER_K * temp_k;
    let ion_au = 0.5;
    let pref_unit = 4.0 / (3.0 * C_AU.powi(3) * TIME_AU_S);

    let stobbe_integrand = |u: f64| -> f64 {
        let e = u * kbt;
        let k2 = 2.0 * e;
        let rad_sq = if k2 > 1.0e-24 {
            let k = k2.sqrt();
            let num = (-4.0 * k.atan() / k).exp();
            let den = -(-2.0 * PI / k).exp_m1();
            256.0 / (1.0 + k2).powi(5) * (num / den)
        } else {
            256.0 / std::f64::consts::E.powi(4)
        };
        let omega = ion_au + e;
        let x = omega / kbt;
        if x > 700.0 {
            0.0
        } else {
            pref_unit * omega.powi(3) / x.exp_m1() * rad_sq * kbt
        }
    };
    let n_simpson = 2000usize;
    let u_max = 30.0;
    let h = u_max / (n_simpson as f64);
    let mut exact_stobbe = stobbe_integrand(0.0) + stobbe_integrand(u_max);
    for i in 1..n_simpson {
        let w = if i.is_multiple_of(2) { 2.0 } else { 4.0 };
        exact_stobbe += w * stobbe_integrand(h * (i as f64));
    }
    exact_stobbe *= h / 3.0;

    // 1. Pure singlet 1S0 -> e 1P1 (J_i = 0, J_f = 1): angular weight / (2 J_i + 1) = 1.
    let singlet = DivalentChannelState {
        species: "H-like".to_string(),
        label: "1_1S0".to_string(),
        j: 0.0,
        energy_au: -ion_au,
        is_ground: true,
        channels: vec![DivalentChannel {
            label: "open_1S0".to_string(),
            kind: ChannelKind::Open,
            amplitude: ChannelAmplitude::Signed(1.0),
        }],
        energy_methods: vec![Method::HydrogenAnalytic],
    };
    let singlet_cont = DivalentContinuumSpec::Complete(vec![ContinuumFinalChannel {
        label: "e_1P1".to_string(),
        j_final: 1.0,
        threshold_au: 0.0,
        phase_shift_pi: Some(0.0),
        channel_couplings: vec![ContinuumCoupling::coulomb_lsj(
            1.0, 0, 0, 0.0, 1, 1.0, 0.0, 1.0e-5, 1.0,
        )],
    }]);
    let rate_singlet =
        compute_multichannel_bbr_pi_rate(&singlet, &singlet_cont, temp_k).unwrap().unwrap();
    let rel_singlet = (rate_singlet - exact_stobbe).abs() / exact_stobbe;
    assert!(
        rel_singlet < 5.0e-3,
        "1S0 hydrogenic PI mismatch: got={rate_singlet:.6e}, exact={exact_stobbe:.6e}, rel={rel_singlet:.3e}"
    );

    // 2. Pure triplet 3S1 -> e 3P_{0,1,2} (J_i = 1): total equals singlet, branches follow 1:3:5.
    let triplet = DivalentChannelState {
        species: "H-like".to_string(),
        label: "1_3S1".to_string(),
        j: 1.0,
        energy_au: -ion_au,
        is_ground: true,
        channels: vec![DivalentChannel {
            label: "open_3S1".to_string(),
            kind: ChannelKind::Open,
            amplitude: ChannelAmplitude::Signed(1.0),
        }],
        energy_methods: vec![Method::HydrogenAnalytic],
    };
    let triplet_channels: Vec<ContinuumFinalChannel> = [0.0_f64, 1.0, 2.0]
        .into_iter()
        .enumerate()
        .map(|(idx, jf)| ContinuumFinalChannel {
            label: format!("e_3P{idx}"),
            j_final: jf,
            threshold_au: 0.0,
            phase_shift_pi: Some(0.0),
            channel_couplings: vec![ContinuumCoupling::coulomb_lsj(
                1.0, 0, 1, 1.0, 1, jf, 0.0, 1.0e-5, 1.0,
            )],
        })
        .collect();
    let partial_rates: Vec<f64> = triplet_channels
        .iter()
        .map(|ch| {
            compute_multichannel_bbr_pi_rate(
                &triplet,
                &DivalentContinuumSpec::Complete(vec![ch.clone()]),
                temp_k,
            )
            .unwrap()
            .unwrap()
        })
        .collect();
    let total_triplet = compute_multichannel_bbr_pi_rate(
        &triplet,
        &DivalentContinuumSpec::Complete(triplet_channels),
        temp_k,
    )
    .unwrap()
    .unwrap();
    assert!((total_triplet - rate_singlet).abs() / rate_singlet < 1.0e-12);
    assert!((partial_rates[1] / partial_rates[0] - 3.0).abs() < 1.0e-12);
    assert!((partial_rates[2] / partial_rates[0] - 5.0).abs() < 1.0e-12);
}

#[test]
fn test_incomplete_cases_and_missing_phases_preserve_unavailability_and_zero_t_limit() {
    let signed_state = two_channel_state(0.0, -0.01, 0.8, 0.6);
    let lower_target = vec![bound_target(
        "lower",
        1.0,
        -0.02,
        vec![ChannelDipole::Signed(1.0), ChannelDipole::Signed(0.5)],
    )];

    // 1. Unavailable continuum: None at T > 0, exact Some(0.0) at T == 0.
    let life_unavail_warm = compute_multichannel_lifetime(
        &signed_state,
        &lower_target,
        &DivalentContinuumSpec::Unavailable,
        300.0,
    )
    .unwrap();
    assert_eq!(life_unavail_warm.rate_bbr_pi_s_inv, None);
    assert_eq!(life_unavail_warm.tau_total_with_pi_us, None);
    assert!(life_unavail_warm.rate_methods(true, true, true).is_empty());

    let life_unavail_cold = compute_multichannel_lifetime(
        &signed_state,
        &lower_target,
        &DivalentContinuumSpec::Unavailable,
        0.0,
    )
    .unwrap();
    assert_eq!(life_unavail_cold.rate_bbr_pi_s_inv, Some(0.0));
    assert_eq!(life_unavail_cold.tau_total_with_pi_us, Some(life_unavail_cold.tau_total_us));

    // 2. Empty Complete(vec![]) continuum is incomplete, NOT zero PI at T > 0.
    let empty_cont = DivalentContinuumSpec::Complete(vec![]);
    let r_empty_warm = compute_multichannel_bbr_pi_rate(&signed_state, &empty_cont, 300.0).unwrap();
    let r_empty_cold = compute_multichannel_bbr_pi_rate(&signed_state, &empty_cont, 0.0).unwrap();
    assert_eq!(r_empty_warm, None);
    assert_eq!(r_empty_cold, Some(0.0));

    // 3. Missing continuum phase shift (phase_shift_pi: None) with CoulombNumerov.
    let missing_cont_phase = DivalentContinuumSpec::Complete(vec![ContinuumFinalChannel {
        label: "ep".to_string(),
        j_final: 1.0,
        threshold_au: 0.0,
        phase_shift_pi: None,
        channel_couplings: vec![
            ContinuumCoupling::coulomb_lsj(5.0, 0, 0, 0.0, 1, 1.0, 0.0, 1.0e-5, 1.0),
            ContinuumCoupling::Zero,
        ],
    }]);
    assert_eq!(
        compute_multichannel_bbr_pi_rate(&signed_state, &missing_cont_phase, 300.0).unwrap(),
        None
    );
    assert_eq!(
        compute_multichannel_bbr_pi_rate(&signed_state, &missing_cont_phase, 0.0).unwrap(),
        Some(0.0)
    );

    // 4. Missing continuum coupling phase (ContinuumCoupling::MissingPhase).
    let missing_coupling_phase = DivalentContinuumSpec::Complete(vec![ContinuumFinalChannel {
        label: "ep".to_string(),
        j_final: 1.0,
        threshold_au: 0.0,
        phase_shift_pi: Some(0.2),
        channel_couplings: vec![ContinuumCoupling::constant(1.0), ContinuumCoupling::MissingPhase],
    }]);
    assert_eq!(
        compute_multichannel_bbr_pi_rate(&signed_state, &missing_coupling_phase, 300.0).unwrap(),
        None
    );
    assert_eq!(
        compute_multichannel_bbr_pi_rate(&signed_state, &missing_coupling_phase, 0.0).unwrap(),
        Some(0.0)
    );

    // 5. Missing initial closed-channel sign (ChannelAmplitude::UnsignedFraction).
    let unsigned_state = DivalentChannelState {
        species: "Analytic".to_string(),
        label: "unsigned_closed".to_string(),
        j: 0.0,
        energy_au: -0.01,
        is_ground: false,
        channels: vec![
            DivalentChannel {
                label: "open".to_string(),
                kind: ChannelKind::Open,
                amplitude: ChannelAmplitude::Signed(0.8),
            },
            DivalentChannel {
                label: "closed".to_string(),
                kind: ChannelKind::Closed,
                amplitude: ChannelAmplitude::UnsignedFraction(0.36),
            },
        ],
        energy_methods: vec![Method::TwoElectronMqdt],
    };
    let complete_cont = DivalentContinuumSpec::Complete(vec![ContinuumFinalChannel {
        label: "ep".to_string(),
        j_final: 1.0,
        threshold_au: 0.0,
        phase_shift_pi: None,
        channel_couplings: vec![ContinuumCoupling::constant(1.0), ContinuumCoupling::constant(1.0)],
    }]);
    assert_eq!(coherent_reduced_e1(&unsigned_state, &lower_target[0]).unwrap(), None);
    assert_eq!(
        compute_multichannel_bbr_pi_rate(&unsigned_state, &complete_cont, 300.0).unwrap(),
        None
    );
    assert_eq!(
        compute_multichannel_bbr_pi_rate(&unsigned_state, &complete_cont, 0.0).unwrap(),
        Some(0.0)
    );
    let unsigned_life =
        compute_multichannel_lifetime(&unsigned_state, &lower_target, &complete_cont, 0.0);
    assert!(unsigned_life.is_err());

    // 6. Missing bound-bound dipole phase (ChannelDipole::MissingPhase).
    let incomplete_target = vec![bound_target(
        "lower",
        1.0,
        -0.02,
        vec![ChannelDipole::Signed(1.0), ChannelDipole::MissingPhase],
    )];
    assert_eq!(coherent_reduced_e1(&signed_state, &incomplete_target[0]).unwrap(), None);
    let incomplete_life = compute_multichannel_lifetime(
        &signed_state,
        &incomplete_target,
        &DivalentContinuumSpec::Unavailable,
        0.0,
    );
    assert!(incomplete_life.is_err());
}

#[test]
fn test_invalid_data_rejected_loudly() {
    let valid_state = two_channel_state(0.0, -0.01, 0.8, 0.6);
    let valid_target = vec![bound_target(
        "lower",
        1.0,
        -0.02,
        vec![ChannelDipole::Signed(1.0), ChannelDipole::Signed(0.5)],
    )];
    let valid_cont = DivalentContinuumSpec::Complete(vec![ContinuumFinalChannel {
        label: "ep".to_string(),
        j_final: 1.0,
        threshold_au: 0.0,
        phase_shift_pi: Some(0.0),
        channel_couplings: vec![ContinuumCoupling::constant(1.0), ContinuumCoupling::Zero],
    }]);

    // Negative or non-finite temperatures.
    for bad_t in [-1.0, f64::NAN, f64::INFINITY] {
        assert!(compute_multichannel_bbr_pi_rate(&valid_state, &valid_cont, bad_t).is_err());
        let bad_life =
            compute_multichannel_lifetime(&valid_state, &valid_target, &valid_cont, bad_t);
        assert!(bad_life.is_err());
    }

    // Unnormalized channels (< 1 and > 1) and empty channel vector.
    assert!(two_channel_state(0.0, -0.01, 0.5, 0.5).signed_amplitudes().is_err());
    assert!(two_channel_state(0.0, -0.01, 0.9, 0.9).signed_amplitudes().is_err());
    let mut empty_ch = valid_state.clone();
    empty_ch.channels.clear();
    assert!(empty_ch.signed_amplitudes().is_err());

    // Negative unsigned fraction and NaN amplitude.
    let mut bad_frac = valid_state.clone();
    bad_frac.channels[1].amplitude = ChannelAmplitude::UnsignedFraction(-0.1);
    assert!(bad_frac.signed_amplitudes().is_err());
    let mut nan_amp = valid_state.clone();
    nan_amp.channels[0].amplitude = ChannelAmplitude::Signed(f64::NAN);
    assert!(nan_amp.signed_amplitudes().is_err());

    // Invalid angular momentum J.
    for bad_j in [-1.0, 0.3, f64::NAN] {
        assert!(two_channel_state(bad_j, -0.01, 0.8, 0.6).signed_amplitudes().is_err());
    }

    // Continuum threshold at or below initial energy must fail even at T == 0.
    for bad_thr in [-0.01, -0.02, f64::NAN] {
        let bad_cont = DivalentContinuumSpec::Complete(vec![ContinuumFinalChannel {
            label: "bad_thr".to_string(),
            j_final: 1.0,
            threshold_au: bad_thr,
            phase_shift_pi: Some(0.0),
            channel_couplings: vec![ContinuumCoupling::constant(1.0), ContinuumCoupling::Zero],
        }]);
        assert!(compute_multichannel_bbr_pi_rate(&valid_state, &bad_cont, 0.0).is_err());
    }

    // Mismatched coupling/dipole counts and duplicate labels.
    let short_target = bound_target("short", 1.0, -0.02, vec![ChannelDipole::Signed(1.0)]);
    assert!(coherent_reduced_e1(&valid_state, &short_target).is_err());
    let dup_targets = vec![valid_target[0].clone(), valid_target[0].clone()];
    let dup_life = compute_multichannel_lifetime(
        &valid_state,
        &dup_targets,
        &DivalentContinuumSpec::Unavailable,
        0.0,
    );
    assert!(dup_life.is_err());

    // Nonzero E1 coupling for J-forbidden transitions (0 -> 0 and 0 -> 2).
    for forbidden_j in [0.0, 2.0] {
        let forbidden_bound = bound_target(
            "forb",
            forbidden_j,
            -0.02,
            vec![ChannelDipole::Signed(1.0), ChannelDipole::Signed(0.0)],
        );
        assert!(coherent_reduced_e1(&valid_state, &forbidden_bound).is_err());
        let forbidden_cont = DivalentContinuumSpec::Complete(vec![ContinuumFinalChannel {
            label: "forb_c".to_string(),
            j_final: forbidden_j,
            threshold_au: 0.0,
            phase_shift_pi: None,
            channel_couplings: vec![ContinuumCoupling::constant(1.0), ContinuumCoupling::Zero],
        }]);
        assert!(compute_multichannel_bbr_pi_rate(&valid_state, &forbidden_cont, 0.0).is_err());
    }

    // Invalid CoulombNumerov parameters (bad delta l, non-finite phase, bad nu/r_in/z_net/alpha_d).
    let bad_dl_cont = DivalentContinuumSpec::Complete(vec![ContinuumFinalChannel {
        label: "bad_dl".to_string(),
        j_final: 1.0,
        threshold_au: 0.0,
        phase_shift_pi: Some(0.0),
        channel_couplings: vec![
            ContinuumCoupling::CoulombNumerov {
                nu_initial: 5.0,
                l_initial: 0,
                l_final: 2,
                angular_factor: 1.0,
                alpha_d_au: 0.0,
                r_in_au: 1.0e-5,
                z_net: 1.0,
            },
            ContinuumCoupling::Zero,
        ],
    }]);
    assert!(compute_multichannel_bbr_pi_rate(&valid_state, &bad_dl_cont, 0.0).is_err());

    let bad_phase_cont = DivalentContinuumSpec::Complete(vec![ContinuumFinalChannel {
        label: "bad_phase".to_string(),
        j_final: 1.0,
        threshold_au: 0.0,
        phase_shift_pi: Some(f64::NAN),
        channel_couplings: vec![ContinuumCoupling::constant(1.0), ContinuumCoupling::Zero],
    }]);
    assert!(compute_multichannel_bbr_pi_rate(&valid_state, &bad_phase_cont, 0.0).is_err());

    let nan_supplied_cont = DivalentContinuumSpec::Complete(vec![ContinuumFinalChannel {
        label: "nan_sup".to_string(),
        j_final: 1.0,
        threshold_au: 0.0,
        phase_shift_pi: None,
        channel_couplings: vec![ContinuumCoupling::constant(f64::NAN), ContinuumCoupling::Zero],
    }]);
    assert!(compute_multichannel_bbr_pi_rate(&valid_state, &nan_supplied_cont, 0.0).is_err());

    // Non-ground state with no lower bound decay targets.
    let no_lower =
        compute_multichannel_lifetime(&valid_state, &[], &DivalentContinuumSpec::Unavailable, 0.0);
    assert!(no_lower.is_err());
}

#[cfg(feature = "embedded-data")]
#[test]
fn test_divalent_atom_opt_in_bridge_and_default_unavailability() {
    // 1. Perturbed 88Sr 16_1D2: default compute_lifetime preserves unavailable PI at T > 0 and
    //    exact 0 at T == 0 when `dcb` is enabled (and rejects incomplete closed-channel decay
    //    without `dcb`); from_divalent_level marks unsigned closed channels honestly.
    let sr = DivalentAtom::new(crate::load_atom("88Sr").unwrap()).unwrap();
    #[cfg(feature = "dcb")]
    {
        let sr_warm = sr.compute_lifetime(16, 2, 0, 2.0, 300.0).unwrap();
        assert_eq!(sr_warm.rate_bbr_pi_s_inv, None);
        assert_eq!(sr_warm.tau_total_with_pi_us, None);
        let sr_cold = sr.compute_lifetime(16, 2, 0, 2.0, 0.0).unwrap();
        assert_eq!(sr_cold.rate_bbr_pi_s_inv, Some(0.0));
        assert_eq!(sr_cold.tau_total_with_pi_us, Some(sr_cold.tau_total_us));
    }
    #[cfg(not(feature = "dcb"))]
    {
        let err_warm = sr.compute_lifetime(16, 2, 0, 2.0, 300.0).unwrap_err().to_string();
        assert!(err_warm.contains("closed-channel"), "unexpected error: {err_warm}");
        let err_cold = sr.compute_lifetime(16, 2, 0, 2.0, 0.0).unwrap_err().to_string();
        assert!(err_cold.contains("closed-channel"), "unexpected error: {err_cold}");
        let clean_warm = sr.compute_lifetime(50, 0, 0, 0.0, 300.0).unwrap();
        assert_eq!(clean_warm.rate_bbr_pi_s_inv, None);
        assert_eq!(clean_warm.tau_total_with_pi_us, None);
        let clean_cold = sr.compute_lifetime(50, 0, 0, 0.0, 0.0).unwrap();
        assert_eq!(clean_cold.rate_bbr_pi_s_inv, Some(0.0));
        assert_eq!(clean_cold.tau_total_with_pi_us, Some(clean_cold.tau_total_us));
    }

    let lv_16d = sr.level(16, 2, 0, 2.0).unwrap();
    assert!(lv_16d.closed_channel_fractions.iter().any(|&f| f > 0.0));
    let sr_state = DivalentChannelState::from_divalent_level(&sr.data.species, &lv_16d, false);
    assert_eq!(sr_state.signed_amplitudes().unwrap(), None);
    let dummy_cont = DivalentContinuumSpec::Complete(vec![ContinuumFinalChannel {
        label: "e_p".to_string(),
        j_final: 1.0,
        threshold_au: 0.0,
        phase_shift_pi: None,
        channel_couplings: vec![ContinuumCoupling::constant(1.0); sr_state.channels.len()],
    }]);
    assert_eq!(compute_multichannel_bbr_pi_rate(&sr_state, &dummy_cont, 300.0).unwrap(), None);
    assert_eq!(compute_multichannel_bbr_pi_rate(&sr_state, &dummy_cont, 0.0).unwrap(), Some(0.0));

    let mut state = two_channel_state(0.0, -0.001, 0.8, 0.6);
    state.species = sr.data.species.clone();
    let mut input = SuppliedDivalentDecayInput {
        state,
        bound_final_states: vec![bound_target(
            "lower",
            1.0,
            -0.002,
            vec![ChannelDipole::Signed(1.0), ChannelDipole::Signed(0.0)],
        )],
        continuum: DivalentContinuumSpec::Complete(vec![ContinuumFinalChannel {
            label: "synthetic".into(),
            j_final: 1.0,
            threshold_au: 0.0,
            phase_shift_pi: None,
            channel_couplings: vec![ContinuumCoupling::constant(1.0), ContinuumCoupling::Zero],
        }]),
    };
    let result = sr.compute_lifetime_with_supplied_channels(&input, 300.0).unwrap();
    assert!(result.tau_total_with_pi_us.unwrap() < result.tau_total_us);
    let methods = result.rate_methods(true, true, true);
    assert!(methods.contains(&Method::SuppliedContinuum));
    assert!(!methods.contains(&Method::BoundFreeNumerov));
    input.state.species = "other".into();
    assert!(sr.compute_lifetime_with_supplied_channels(&input, 300.0).is_err());
}

#[test]
fn test_ambiguous_channels_and_forbidden_e1_are_rejected() {
    let mut state = two_channel_state(1.0, -0.001, 0.8, 0.6);
    let target = bound_target(
        "lower",
        0.5,
        -0.002,
        vec![ChannelDipole::Signed(1.0), ChannelDipole::Signed(1.0)],
    );
    assert!(coherent_reduced_e1(&state, &target).is_err());
    state.channels[1].label = state.channels[0].label.clone();
    assert!(state.signed_amplitudes().is_err());
}
