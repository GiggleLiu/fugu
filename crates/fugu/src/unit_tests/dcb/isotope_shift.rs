use super::*;

#[test]
fn test_normal_mass_shift_near_equal_and_invalid_masses() {
    let reference = 7.0_f64;
    let requested = reference.next_up();
    // These distinct masses round to the same reciprocal in binary64.
    assert_eq!(requested.recip(), reference.recip());
    assert!(inverse_mass_difference(requested, reference).unwrap() > 0.0);
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(inverse_mass_difference(bad, reference).is_err());
        assert!(inverse_mass_difference(requested, bad).is_err());
    }
}

#[cfg(feature = "embedded-data")]
#[test]
fn test_normal_mass_shift_signed_frequency_and_isotope_reversal() {
    let light = crate::atoms::load_atom("6Li").unwrap();
    let mut heavy = crate::atoms::load_atom("7Li").unwrap();
    heavy.mass_amu.value = 7.0; // The atom file cannot override the evaluated mass.
    let frequency = 1.0e8;
    let result = normal_mass_shift(&heavy, 6, frequency).unwrap();
    let m6 = &NuclearData::get(3, 6).unwrap().mass_u;
    let m7 = &NuclearData::get(3, 7).unwrap().mass_u;
    let expected = frequency * (M_E_AMU / m6.value - M_E_AMU / m7.value);
    let shift = result.normal_mass_shift_mhz;
    assert!(shift > 0.0 && (shift / expected - 1.0).abs() < 1e-14);
    assert_eq!(result.k_nms_mhz_u, frequency * M_E_AMU);
    assert_eq!(result.requested_mass_source, m7.source);
    assert_eq!(result.reference_mass_source, m6.source);
    assert_eq!(normal_mass_shift(&heavy, 6, -frequency).unwrap().normal_mass_shift_mhz, -shift);
    assert_eq!(normal_mass_shift(&light, 7, frequency).unwrap().normal_mass_shift_mhz, -shift);
    assert_eq!(normal_mass_shift(&heavy, 7, frequency).unwrap().normal_mass_shift_mhz, 0.0);
    assert_eq!(normal_mass_shift(&heavy, 6, 0.0).unwrap().normal_mass_shift_mhz, 0.0);
}

#[cfg(feature = "embedded-data")]
#[test]
fn test_normal_mass_shift_rejects_missing_isotopes_and_nonfinite_frequencies() {
    let mut atom = crate::atoms::load_atom("88Sr").unwrap();
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(normal_mass_shift(&atom, 86, bad).is_err());
    }
    assert!(normal_mass_shift(&atom, 999, 1.0).is_err());
    let mut ion = crate::atoms::load_atom("40Ca+").unwrap();
    assert!(normal_mass_shift(&ion, 44, 1.0).is_ok());
    ion.z_net = 1;
    assert!(normal_mass_shift(&ion, 44, 1.0).unwrap_err().to_string().contains("core charge"));
    atom.species = "999Sr".into();
    assert!(normal_mass_shift(&atom, 86, 1.0).is_err());
}

#[test]
fn test_radius_derivative_second_order_and_unresolved() {
    let slope = |h| derivative(2., h, |x| Ok(x.powi(3))).unwrap();
    let (fine, spread) = slope(0.25);
    assert!((fine - 12.0 - 0.125_f64.powi(2)).abs() < 1e-13);
    assert!((spread / slope(0.125).1 - 4.).abs() < 1e-13);
    assert!(derivative(2., 1., |x| Ok(x.powi(3))).is_err());
    assert!(derivative(2., 0.1, |_| Ok(f64::NAN)).is_err());
    assert!(derivative(2., 0.1, |_| Ok(1.)).is_err());
}

#[cfg(feature = "embedded-data")]
#[test]
fn test_field_shift_evaluated_radii_and_domain() {
    for a in [84, 86] {
        let r = radius(38, a).unwrap();
        assert!(r.source.contains("Angeli"));
        assert_ne!(r.value, super::super::nucleus::default_r_rms_fm(38, Some(a)));
    }
    assert!(radius(38, 999).is_err());
    let s = StateSpec::parse("5S1/2").unwrap();
    let p = StateSpec::parse("5P3/2").unwrap();
    let sr = crate::atoms::load_atom("88Sr").unwrap();
    assert!(field_shift(&sr, 86, [&s, &p]).is_err());
    let rb = crate::atoms::load_atom("87Rb").unwrap();
    assert!(field_shift(&rb, 85, [&s, &s]).unwrap_err().to_string().contains("distinct"));
    let mut invalid = rb.clone();
    invalid.z_net = 3;
    assert!(field_shift(&invalid, 85, [&s, &p]).unwrap_err().to_string().contains("core charge"));
    let high = StateSpec::parse("70P3/2").unwrap();
    assert!(field_shift(&rb, 85, [&s, &high]).is_err());
}

#[test]
fn test_field_shift_one_electron_contact_limit() {
    // Low-Z 1s -> 2p3/2: p density vanishes at the origin in the
    // nonrelativistic limit. The lower level thus contributes with a minus sign.
    let mut cfg = DcbConfig::coulomb_only(3, Some(7), 3);
    cfg.l_max = 1;
    let s = StateSpec::parse("1S1/2").unwrap();
    let p = StateSpec::parse("2P3/2").unwrap();
    let (slope, _) = response(&DiracFockAtom::solve(cfg), [&s, &p], 0.25).unwrap();
    let expected = -2. / 3. * 3_f64.powi(4) * FM_TO_BOHR.powi(2);
    assert!((slope / expected - 1.).abs() < 0.01, "{slope:e} vs {expected:e}");
}

#[test]
fn test_field_shift_rejects_root_swap_and_failed_core() {
    let mut cfg = DcbConfig::coulomb_only(1, Some(1), 1);
    cfg.l_max = 0;
    let mut atom = DiracFockAtom::solve(cfg);
    let s = StateSpec::parse("1S1/2").unwrap();
    let center = atom.clone();
    let channel = atom.spectrum.get_mut(&-1).unwrap();
    channel[0] = channel[1].clone();
    channel[0].n = 1;
    assert!(energy_change(&center, &atom, &s).is_err());
    atom.scf_converged = false;
    assert!(energy_change(&center, &atom, &s).unwrap_err().to_string().contains("converge"));
}

#[test]
fn test_sms_signed_exchange_against_hydrogenic_integral() {
    use crate::angular::wigner3j;
    use crate::dcb::breit::{reduced_nabla_matrix_element, sigma_sms_matrix};
    let mut cfg = DcbConfig::coulomb_only(1, Some(1), 1);
    cfg.l_max = 1;
    let atom = DiracFockAtom::solve(cfg);
    assert_eq!(sigma_sms_matrix(&atom, -1, 2, 1.).norm_max(), 0.0);
    // Two-electron test space constructed from one-electron orbitals.
    // m_a = m_b = 1/2 selects q = 0. p_z = -i grad_z.
    let s = atom.orbital(1, 0, 0.5).unwrap();
    let p = atom.orbital(2, 1, 1.5).unwrap();
    let grad = |a: &DiracSpinor, b: &DiracSpinor| {
        let phase = if a.j == 0.5 { 1. } else { -1. };
        phase
            * wigner3j(a.j, 1., b.j, -0.5, 0., 0.5)
            * reduced_nabla_matrix_element(&atom.grid, a, b)
    };
    // Direct integration of hydrogen 1s and 2p_z gives
    // |<2p_z|d/dz|1s>| = 32/(81 sqrt(2)), with spin-up weight 2/3.
    let exchange = (2. / 3.) * (32_f64 / 81.).powi(2) / 2.;
    for lambda in [-0.01, 0.0, 0.01] {
        let direct = -lambda * grad(s, s) * grad(p, p);
        let swapped = -lambda * grad(s, p) * grad(p, s);
        assert_eq!(direct, 0.);
        assert!((swapped - lambda * exchange).abs() <= 1e-3 * (lambda * exchange).abs());
    }
}

#[test]
fn test_rydberg_rule_matches_independent_analytic_finite_differences() {
    let r2_ref = 17.5_f64;
    let mu0 = 3.131_f64;
    let e_ion = |r2: f64, lam: f64| {
        let dr2 = r2 - r2_ref;
        -1.5 + 1.2e-3 * dr2 + 5.0e-6 * dr2 * dr2 + 0.42 * lam + 1.0e-3 * lam * lam
    };
    let mu = |r2: f64, lam: f64| {
        let dr2 = r2 - r2_ref;
        mu0 - 2.5e-4 * dr2 + 1.0e-6 * dr2 * dr2 + 0.18 * lam - 2.0e-4 * lam * lam
    };
    for z_net in [1u32, 2u32] {
        let r_ha = 0.5 * (z_net as f64).powi(2);
        let energy_n = |n: u32, r2: f64, lam: f64| {
            let nu = f64::from(n) - mu(r2, lam);
            e_ion(r2, lam) - r_ha / (nu * nu)
        };
        let derivs = rydberg_isotope_derivatives_from_finite_field(
            z_net,
            r2_ref,
            0.05,
            1e-4,
            |r2| {
                Ok(RydbergFiniteFieldSample {
                    ion_ground_energy_au: e_ion(r2, 0.0),
                    quantum_defect: mu(r2, 0.0),
                })
            },
            |lam| {
                Ok(RydbergFiniteFieldSample {
                    ion_ground_energy_au: e_ion(r2_ref, lam),
                    quantum_defect: mu(r2_ref, lam),
                })
            },
        )
        .unwrap();
        let anchor_n = 12u32;
        let anchor_derivs = rydberg_isotope_derivatives_from_finite_field(
            z_net,
            r2_ref,
            0.05,
            1e-4,
            |r2| {
                RydbergFiniteFieldSample::from_series_anchor(
                    z_net,
                    anchor_n,
                    e_ion(r2, 0.0),
                    energy_n(anchor_n, r2, 0.0),
                )
            },
            |lam| {
                RydbergFiniteFieldSample::from_series_anchor(
                    z_net,
                    anchor_n,
                    e_ion(r2_ref, lam),
                    energy_n(anchor_n, r2_ref, lam),
                )
            },
        )
        .unwrap();
        for n in [10u32, 30, 80] {
            let factors = rydberg_isotope_factors(&derivs, n).unwrap();
            let from_anchor = rydberg_isotope_factors(&anchor_derivs, n).unwrap();
            let dr2 = 1e-4;
            let dlam = 1e-5;
            let f_fd = (energy_n(n, r2_ref + dr2, 0.0) - energy_n(n, r2_ref - dr2, 0.0))
                / (2.0 * dr2)
                * HA_TO_MHZ;
            let k_fd = -M_E_AMU * (energy_n(n, r2_ref, dlam) - energy_n(n, r2_ref, -dlam))
                / (2.0 * dlam)
                * HA_TO_MHZ;
            assert!((factors.field_factor_mhz_per_fm2 / f_fd - 1.0).abs() < 1e-7);
            assert!((factors.k_sms_mhz_u / k_fd - 1.0).abs() < 1e-7);
            assert!((from_anchor.field_factor_mhz_per_fm2 / f_fd - 1.0).abs() < 1e-6);
            assert!((from_anchor.k_sms_mhz_u / k_fd - 1.0).abs() < 1e-6);
        }
    }
}

#[test]
fn test_rydberg_rule_signs_and_large_n_asymptotics() {
    let base = RydbergIsotopeDerivatives {
        z_net: 1,
        quantum_defect: 3.13,
        d_e_ion_d_r2_au_per_fm2: 1.0e-7,
        d_mu_d_r2_per_fm2: -4.0e-5,
        d_e_ion_d_lambda_au: -0.25,
        d_mu_d_lambda: 0.30,
        r2_step_spread_au_per_fm2: 0.0,
        mu_r2_step_spread_per_fm2: 0.0,
        lambda_step_spread_au: 0.0,
        mu_lambda_step_spread: 0.0,
    };
    let f10 = rydberg_isotope_factors(&base, 10).unwrap();
    let f40 = rydberg_isotope_factors(&base, 40).unwrap();
    // Negative dmu/d<r^2> raises E_n (positive defect field shift); positive dmu/dlambda lowers
    // dE_n/dlambda, giving a positive defect contribution to K_SMS = -m_e * dE_n/dlambda.
    assert!(f10.defect_field_factor_mhz_per_fm2 > 0.0);
    assert!(f10.defect_k_sms_mhz_u > 0.0);
    let flipped = RydbergIsotopeDerivatives {
        d_mu_d_r2_per_fm2: -base.d_mu_d_r2_per_fm2,
        d_mu_d_lambda: -base.d_mu_d_lambda,
        ..base
    };
    let f10_flip = rydberg_isotope_factors(&flipped, 10).unwrap();
    assert_eq!(f10_flip.defect_field_factor_mhz_per_fm2, -f10.defect_field_factor_mhz_per_fm2);
    assert_eq!(f10_flip.defect_k_sms_mhz_u, -f10.defect_k_sms_mhz_u);
    let inv_ratio = (f40.nu / f10.nu).powi(3);
    let df_ratio =
        f40.defect_field_factor_mhz_per_fm2 * inv_ratio / f10.defect_field_factor_mhz_per_fm2;
    let dk_ratio = f40.defect_k_sms_mhz_u * inv_ratio / f10.defect_k_sms_mhz_u;
    assert!((df_ratio - 1.0).abs() < 1e-14);
    assert!((dk_ratio - 1.0).abs() < 1e-14);
    let f500 = rydberg_isotope_factors(&base, 500).unwrap();
    let f1000 = rydberg_isotope_factors(&base, 1000).unwrap();
    let df500 = (f500.field_factor_mhz_per_fm2 - f500.core_field_factor_mhz_per_fm2).abs();
    let df1000 = (f1000.field_factor_mhz_per_fm2 - f1000.core_field_factor_mhz_per_fm2).abs();
    let dk500 = (f500.k_sms_mhz_u - f500.core_k_sms_mhz_u).abs();
    let dk1000 = (f1000.k_sms_mhz_u - f1000.core_k_sms_mhz_u).abs();
    assert!(df1000 < df500 && dk1000 < dk500);
    // Subtracting nearly equal totals loses digits. Check scaling directly on
    // the small terms, and convergence to the core separately on the totals.
    let ratio = (f1000.nu / f500.nu).powi(3);
    assert!(
        (f500.defect_field_factor_mhz_per_fm2 / f1000.defect_field_factor_mhz_per_fm2 - ratio)
            .abs()
            < 1e-12
    );
    assert!((f500.defect_k_sms_mhz_u / f1000.defect_k_sms_mhz_u - ratio).abs() < 1e-12);
    assert!(df1000 < 1e-4 * f1000.core_field_factor_mhz_per_fm2.abs());
    assert!(dk1000 < 1e-4 * f1000.core_k_sms_mhz_u.abs());
}

#[test]
fn test_rydberg_rule_rejects_missing_and_invalid_inputs() {
    let valid = RydbergIsotopeDerivatives {
        z_net: 1,
        quantum_defect: 3.13,
        d_e_ion_d_r2_au_per_fm2: 1.0e-7,
        d_mu_d_r2_per_fm2: -1.0e-5,
        d_e_ion_d_lambda_au: 0.1,
        d_mu_d_lambda: 0.05,
        r2_step_spread_au_per_fm2: 0.0,
        mu_r2_step_spread_per_fm2: 0.0,
        lambda_step_spread_au: 0.0,
        mu_lambda_step_spread: 0.0,
    };
    assert!(rydberg_isotope_factors(&valid, 0).is_err());
    assert!(rydberg_isotope_factors(&valid, 3).is_err()); // nu = 3 - 3.13 < 0
    assert!(rydberg_isotope_factors(&RydbergIsotopeDerivatives { z_net: 0, ..valid }, 10).is_err());
    let nan_mu = RydbergIsotopeDerivatives { quantum_defect: f64::NAN, ..valid };
    let inf_lam = RydbergIsotopeDerivatives { d_mu_d_lambda: f64::INFINITY, ..valid };
    assert!(rydberg_isotope_factors(&nan_mu, 10).is_err());
    assert!(rydberg_isotope_factors(&inf_lam, 10).is_err());
    assert!(RydbergFiniteFieldSample::from_series_anchor(0, 10, -1.0, -1.01).is_err());
    assert!(RydbergFiniteFieldSample::from_series_anchor(1, 0, -1.0, -1.01).is_err());
    assert!(RydbergFiniteFieldSample::from_series_anchor(1, 10, -1.0, -1.0).is_err());
    assert!(RydbergFiniteFieldSample::from_series_anchor(1, 10, -1.0, -0.5).is_err());
    assert!(RydbergFiniteFieldSample::from_series_anchor(1, 10, f64::NAN, -1.01).is_err());
    let ok = |x: f64| {
        Ok(RydbergFiniteFieldSample { ion_ground_energy_au: -10.0 + x, quantum_defect: 1.0 })
    };
    assert!(rydberg_isotope_derivatives_from_finite_field(0, 10.0, 0.1, 1e-3, ok, ok).is_err());
    assert!(rydberg_isotope_derivatives_from_finite_field(1, 0.0, 0.1, 1e-3, ok, ok).is_err());
    assert!(rydberg_isotope_derivatives_from_finite_field(1, 10.0, 10.0, 1e-3, ok, ok).is_err());
    assert!(rydberg_isotope_derivatives_from_finite_field(1, 10.0, 0.1, 0.0, ok, ok).is_err());
    // Mismatched unperturbed reference between field and SMS solvers.
    let base_s =
        |_| Ok(RydbergFiniteFieldSample { ion_ground_energy_au: -10.0, quantum_defect: 1.0 });
    assert!(rydberg_isotope_derivatives_from_finite_field(1, 10.0, 1e-30, 0.01, base_s, base_s)
        .is_err());
    assert!(rydberg_isotope_factors(
        &RydbergIsotopeDerivatives { d_e_ion_d_lambda_au: f64::MAX, ..valid },
        10
    )
    .is_err());
    let shifted =
        |_| Ok(RydbergFiniteFieldSample { ion_ground_energy_au: -10.0, quantum_defect: 1.5 });
    assert!(
        rydberg_isotope_derivatives_from_finite_field(1, 10.0, 0.1, 1e-3, base_s, shifted).is_err()
    );
    // Unresolved step halving (cubic curvature at large step).
    let cubic = |x: f64| {
        Ok(RydbergFiniteFieldSample {
            ion_ground_energy_au: (x - 10.0).powi(3),
            quantum_defect: 1.0,
        })
    };
    let flat = |_| Ok(RydbergFiniteFieldSample { ion_ground_energy_au: 0.0, quantum_defect: 1.0 });
    assert!(rydberg_isotope_derivatives_from_finite_field(1, 10.0, 2.0, 1e-3, cubic, flat).is_err());
}

#[cfg(feature = "embedded-data")]
#[test]
fn test_rydberg_isotope_shift_isotope_pair_and_reversibility() {
    let rb87 = crate::atoms::load_atom("87Rb").unwrap();
    let rb85 = crate::atoms::load_atom("85Rb").unwrap();
    let r2_85 = radius(37, 85).unwrap().value.powi(2);
    let r2_87 = radius(37, 87).unwrap().value.powi(2);
    let m85 = NuclearData::get(37, 85).unwrap().mass_u.value;
    let m87 = NuclearData::get(37, 87).unwrap().mass_u.value;
    let derivs = RydbergIsotopeDerivatives {
        z_net: 1,
        quantum_defect: 3.131,
        d_e_ion_d_r2_au_per_fm2: 1.5e-7,
        d_mu_d_r2_per_fm2: -3.0e-5,
        d_e_ion_d_lambda_au: 0.35,
        d_mu_d_lambda: -0.12,
        r2_step_spread_au_per_fm2: 0.0,
        mu_r2_step_spread_per_fm2: 0.0,
        lambda_step_spread_au: 0.0,
        mu_lambda_step_spread: 0.0,
    };
    let n = 40u32;
    let fwd = rydberg_isotope_shift(&rb87, 85, &derivs, n).unwrap();
    let rev = rydberg_isotope_shift(&rb85, 87, &derivs, n).unwrap();
    let same = rydberg_isotope_shift(&rb87, 87, &derivs, n).unwrap();
    assert!((fwd.field_shift_mhz + rev.field_shift_mhz).abs() < 1e-12);
    assert!((fwd.specific_mass_shift_mhz + rev.specific_mass_shift_mhz).abs() < 1e-12);
    assert_eq!(same.field_shift_mhz, 0.0);
    assert_eq!(same.specific_mass_shift_mhz, 0.0);
    // Direct linear energy difference E_n(r2_87, m_e/m87) - E_n(r2_85, m_e/m85) in MHz.
    let nu = f64::from(n) - derivs.quantum_defect;
    let pre = -1.0 / nu.powi(3);
    let d_e_r2 = derivs.d_e_ion_d_r2_au_per_fm2 + pre * derivs.d_mu_d_r2_per_fm2;
    let d_e_lam = derivs.d_e_ion_d_lambda_au + pre * derivs.d_mu_d_lambda;
    let expected_fs = d_e_r2 * (r2_87 - r2_85) * HA_TO_MHZ;
    let expected_sms = d_e_lam * (M_E_AMU / m87 - M_E_AMU / m85) * HA_TO_MHZ;
    assert!((fwd.field_shift_mhz - expected_fs).abs() <= 1e-12 * expected_fs.abs().max(1.0));
    let sms_err = (fwd.specific_mass_shift_mhz - expected_sms).abs();
    assert!(sms_err <= 1e-12 * expected_sms.abs().max(1.0));
    // Ion z_net = 2 works with matching derivatives and rejects mismatched z_net or missing isotope.
    let ca40 = crate::atoms::load_atom("40Ca+").unwrap();
    assert!(rydberg_isotope_shift(&ca40, 44, &derivs, n).is_err());
    let ion_derivs = RydbergIsotopeDerivatives { z_net: 2, ..derivs };
    assert!(rydberg_isotope_shift(&ca40, 44, &ion_derivs, n).is_ok());
    assert!(rydberg_isotope_shift(&ca40, 999, &ion_derivs, n).is_err());
}

fn small_df(z: u32, a: u32, z_net: u32) -> DiracFockAtom {
    let mut cfg = DcbConfig::coulomb_only(z, Some(a), z_net);
    cfg.r_max = 22.;
    cfg.n_spans = 20;
    cfg.order_k = 7;
    cfg.n_gauss = 9;
    cfg.l_max = 1;
    let df = DiracFockAtom::solve(cfg);
    assert!(df.scf_converged);
    df
}

#[test]
fn test_sms_response_one_electron_is_exactly_zero() {
    let ion = small_df(3, 7, 3);
    let s = StateSpec::parse("1S1/2").unwrap();
    let p = StateSpec::parse("2P3/2").unwrap();
    assert_eq!(sms_response(&ion, [&s, &p]).unwrap(), (0., 0.));
}

#[test]
fn test_sms_response_closed_s_core_matches_first_order_exchange() {
    use crate::dcb::sms::nonrel_sms_exchange_matrix;
    // Momentum has odd parity. The occupied 1s shell and the 2s valence
    // orbital therefore have zero response. Only the 2p exchange remains.
    let li = small_df(3, 7, 1);
    let s = StateSpec::parse("2S1/2").unwrap();
    let p = StateSpec::parse("2P3/2").unwrap();
    let expected = -nonrel_sms_exchange_matrix(&li, -2, 1, 1.)[(0, 0)] * HA_TO_MHZ * M_E_AMU;
    let (factor, _) = sms_response(&li, [&s, &p]).unwrap();
    assert!(expected > 0.);
    assert!((factor / expected - 1.).abs() < 1e-6, "{factor} vs {expected}");
}

#[test]
fn test_sms_perturbation_relaxes_closed_sp_core() {
    let na = small_df(11, 23, 1);
    let change = |lambda| {
        let atom = DiracFockAtom::solve_on_grid_with_sms(na.cfg.clone(), na.grid.clone(), lambda);
        assert!(atom.scf_converged);
        atom.v_dir[0] - na.v_dir[0]
    };
    let plus = change(1e-4);
    let minus = change(-1e-4);
    assert!(plus * minus < 0., "{plus} vs {minus}");
    assert!((plus / minus + 1.).abs() < 0.01);
}

#[test]
fn test_ccsd_core_with_sms_matches_exact_two_electron_fci_on_helium() {
    use crate::angular::wigner6j;
    use crate::dcb::all_order::{solve_ccsd_core, CoulombSpace, LccsdConfig};
    use crate::dcb::sms::NonrelSmsOperator;

    let mut cfg = DcbConfig::coulomb_only(2, Some(4), 0);
    cfg.r_max = 12.0;
    cfg.n_spans = 18;
    cfg.order_k = 7;
    cfg.n_gauss = 9;
    cfg.l_max = 1;
    let df = DiracFockAtom::solve(cfg);
    assert!(df.scf_converged);
    assert_eq!(df.core_orbitals.len(), 1);

    let lcc = LccsdConfig {
        l_max: 1,
        n_virt_per_kappa: 4,
        k_max: 2,
        kernel_rank_tol: 1.0e-13,
        max_iters: 120,
        tol: 1.0e-12,
        ..LccsdConfig::default()
    };
    // Unperturbed bit-for-bit check
    let cs0 = CoulombSpace::build(&df, &lcc);
    let cc_plain = solve_ccsd_core(&cs0, &lcc);
    assert!(cc_plain.is_converged());
    let cs_zero = CoulombSpace::build(&df, &lcc).with_sms(&df, 0.0).unwrap();
    let cc_zero = solve_ccsd_core(&cs_zero, &lcc);
    assert_eq!(cc_plain.e_corr_core_au, cc_zero.e_corr_core_au);

    // Exact J = 0+ two-electron FCI on the relaxed DF(lambda) active space must match CCSD
    // to machine precision for lambda < 0, lambda == 0, and lambda > 0.
    let mut energies = Vec::new();
    for lambda in [-1.0e-3_f64, 0.0, 1.0e-3] {
        let df_l = DiracFockAtom::solve_on_grid_with_sms(df.cfg.clone(), df.grid.clone(), lambda);
        assert!(df_l.scf_converged);
        let cs_l = CoulombSpace::build(&df_l, &lcc).with_sms(&df_l, lambda).unwrap();
        let sms = NonrelSmsOperator::from_coulomb_space(&df_l, &cs_l, lambda).unwrap();
        let c0 = cs_l.core_indices[0];
        let n_orb = cs_l.orbs.len();

        // Closed-shell 1s^2 total Fock potential (Coulomb + lambda * p_1 . p_2 exchange)
        // in cs_l so h1 = F(lambda) - V_HF(lambda) is exact in this active space.
        let v_hf_l = |p: usize, q: usize| -> f64 {
            let op = &cs_l.orbs[p];
            if op.kappa != cs_l.orbs[q].kappa {
                return 0.0;
            }
            let two_jp1 = 2.0 * op.j + 1.0;
            let dir = (2.0 / two_jp1).sqrt() * cs_l.x_k(0, p, c0, q, c0);
            let k = op.l; // 1s has l = 0, so only k = l_p contributes to exchange.
            let ph = if ((op.j + 0.5 + k as f64 + 1.0).round() as i32).rem_euclid(2) == 0 {
                1.0
            } else {
                -1.0
            };
            let ex = ph * cs_l.x_k(k, p, c0, c0, q) / two_jp1;
            dir - ex
        };
        let e_df_l = 2.0 * cs_l.orbs[c0].energy_au - v_hf_l(c0, c0);

        let mut pairs = Vec::new();
        for a in 0..n_orb {
            for b in a..n_orb {
                if cs_l.orbs[a].kappa == cs_l.orbs[b].kappa {
                    pairs.push((a, b));
                }
            }
        }
        let v_tot_j0 = |a: usize, b: usize, c: usize, d: usize| -> f64 {
            let v_dir = |ia: usize, ib: usize, ic: usize, id: usize| -> f64 {
                let (oa, ob, oc, od) =
                    (&cs_l.orbs[ia], &cs_l.orbs[ib], &cs_l.orbs[ic], &cs_l.orbs[id]);
                let ph = if ((ob.j + oc.j).round() as i32).rem_euclid(2) == 0 { 1.0 } else { -1.0 };
                let mut sum = 0.0;
                for k in 0..=cs_l.k_max {
                    let w6 = wigner6j(oa.j, ob.j, 0.0, od.j, oc.j, k as f64);
                    if w6 != 0.0 {
                        let ph_k = if k % 2 == 0 { 1.0 } else { -1.0 };
                        // Pure Coulomb part here; SMS added below via independent NonrelSmsOperator.
                        let xk_coul = cs_l.x_k(k, ia, ib, ic, id) - sms.x_k(k, ia, ib, ic, id);
                        sum += w6 * ph_k * xk_coul;
                    }
                }
                ph * sum
            };
            let na = if a == b { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
            let nc = if c == d { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
            let ex_sign = -if ((cs_l.orbs[c].j + cs_l.orbs[d].j).round() as i32).rem_euclid(2) == 0
            {
                1.0
            } else {
                -1.0
            };
            na * nc * (v_dir(a, b, c, d) + ex_sign * v_dir(a, b, d, c))
                + sms.jj_antisym_matrix_element(0, a, b, c, d)
        };

        let n = pairs.len();
        let mut h = colmat::Mat::<f64>::zeros(n, n);
        for (i, &(a, b)) in pairs.iter().enumerate() {
            for (j, &(c, d)) in pairs.iter().enumerate().skip(i) {
                let mut val = v_tot_j0(a, b, c, d);
                let h1 = |p: usize, q: usize| -> f64 {
                    (if p == q { cs_l.orbs[p].energy_au } else { 0.0 }) - v_hf_l(p, q)
                };
                let na = if a == b { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
                let nc = if c == d { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
                let s_ab = if ((cs_l.orbs[a].j + cs_l.orbs[b].j).round() as i32).rem_euclid(2) == 0
                {
                    -1.0
                } else {
                    1.0
                };
                let mut one = 0.0;
                if b == d {
                    one += h1(a, c);
                }
                if a == c {
                    one += h1(b, d);
                }
                if a == d {
                    one += s_ab * h1(b, c);
                }
                if b == c {
                    one += s_ab * h1(a, d);
                }
                val += na * nc * one;
                h[(i, j)] = val;
                h[(j, i)] = val;
            }
        }
        let e_fci = crate::linalg::symmetric_eigenvalues(&h)[0];

        let e_df_helper = closed_core_df_energy_au(&df_l);
        assert!(
            (e_df_helper - e_df_l).abs() < 1.0e-9,
            "closed_core_df_energy_au mismatch: {e_df_helper:.14} vs {e_df_l:.14}"
        );
        let cc_l = solve_ccsd_core(&cs_l, &lcc);
        assert!(cc_l.is_converged());
        let e_ccsd = e_df_l + cc_l.e_corr_core_au;
        assert!(
            (e_ccsd - e_fci).abs() < 1.0e-11,
            "He CCSD(lambda={lambda})={e_ccsd:.14} != FCI={e_fci:.14} (diff {:.3e})",
            (e_ccsd - e_fci).abs()
        );
        energies.push(e_ccsd);
    }
    // Check positive finite-field <p1 . p2> slope on He 1s^2 (tiny l1v4 basis matches FCI exactly).
    let slope = (energies[2] - energies[0]) / 2.0e-3;
    assert!(slope > 0.005 && slope < 0.25, "unexpected He <p1.p2> slope {slope}");
}

#[cfg(feature = "embedded-data")]
#[test]
fn test_ccsd_isotope_shift_one_electron_and_rydberg_dispatch() {
    // 1. One-electron limit: 1H - 2H must have identically zero SMS and negative NMS.
    let h1 = crate::atoms::load_atom("1H").unwrap();
    let s1 = StateSpec::parse("1S1/2").unwrap();
    let p2 = StateSpec::parse("2P3/2").unwrap();
    let compact = CcsdIsotopeConfig {
        l_max: 1,
        n_virt_per_kappa: 5,
        n_spans: 18,
        r_max: 30.0,
        core_min_energy_au: None,
        include_breit: false,
        include_qed: false,
        include_triples: false,
    };
    let h_shift = ccsd_isotope_shift(&h1, 2, [&s1, &p2], compact).unwrap();
    assert_eq!(h_shift.recoil_mode, RecoilMode::RelativisticShabaev);
    assert_eq!(h_shift.k_sms_mhz_u, 0.0);
    assert_eq!(h_shift.sms_step_spread_mhz_u, 0.0);
    assert!(h_shift.recoil_step_spread_mhz_u.is_finite());
    assert_eq!(h_shift.specific_mass_shift_mhz, 0.0);
    assert_eq!(h_shift.k_recoil_mhz_u, h_shift.normal.k_nms_mhz_u);
    assert!(h_shift.normal.normal_mass_shift_mhz < 0.0);
    assert!(!h_shift.rydberg_extrapolated[0] && !h_shift.rydberg_extrapolated[1]);
    assert!(h_shift.max_valence_edge_weight <= 1.0e-4);

    // 2. Correlated Rydberg dispatch on 7Li-6Li: 2S1/2 -> 30P3/2 extrapolates state2 cleanly
    //    and partitions exact Shabaev recoil into NMS + SMS without double counting.
    let li7 = crate::atoms::load_atom("7Li").unwrap();
    let s2 = StateSpec::parse("2S1/2").unwrap();
    let ryd_p = StateSpec::parse("30P3/2").unwrap();
    let ryd_shift = ccsd_isotope_shift(&li7, 6, [&s2, &ryd_p], compact).unwrap();
    assert_eq!(ryd_shift.recoil_mode, RecoilMode::RelativisticShabaev);
    assert!(!ryd_shift.rydberg_extrapolated[0] && ryd_shift.rydberg_extrapolated[1]);
    assert!(ryd_shift.min_continuum_virtuals_per_kappa >= 1);
    assert!(ryd_shift.max_valence_edge_weight <= 1.0e-4);
    assert!(
        (ryd_shift.k_recoil_mhz_u - (ryd_shift.normal.k_nms_mhz_u + ryd_shift.k_sms_mhz_u)).abs()
            < 1e-9
    );
    let expected_total = ryd_shift.normal.normal_mass_shift_mhz
        + ryd_shift.specific_mass_shift_mhz
        + ryd_shift.field_shift_mhz;
    assert!((ryd_shift.isotope_shift_mhz - expected_total).abs() < 1e-9);
    // Antisymmetry under state swap.
    let rev = ccsd_isotope_shift(&li7, 6, [&ryd_p, &s2], compact).unwrap();
    assert!((rev.isotope_shift_mhz + ryd_shift.isotope_shift_mhz).abs() < 1e-6);

    // 3. Reject continuum-starved bases and wall-compressed valence anchors explicitly.
    let starved = CcsdIsotopeConfig {
        l_max: 1,
        n_virt_per_kappa: 2,
        n_spans: 18,
        r_max: 50.0,
        core_min_energy_au: None,
        include_breit: false,
        include_qed: false,
        include_triples: false,
    };
    let starved_err = ccsd_isotope_shift(&li7, 6, [&s2, &p2], starved).unwrap_err();
    assert!(
        starved_err.to_string().contains("0 positive-energy continuum virtuals"),
        "expected continuum guard error, got: {starved_err}"
    );
    let cramped = CcsdIsotopeConfig {
        l_max: 1,
        n_virt_per_kappa: 5,
        n_spans: 18,
        r_max: 10.0,
        core_min_energy_au: None,
        include_breit: false,
        include_qed: false,
        include_triples: false,
    };
    let cramped_err = ccsd_isotope_shift(&li7, 6, [&s2, &p2], cramped).unwrap_err();
    assert!(
        cramped_err.to_string().contains("compressed by the"),
        "expected cavity localization error, got: {cramped_err}"
    );

    // 4. Direct Rydberg derivatives helper feeds rydberg_isotope_shift cleanly on nS1/2.
    let derivs = ccsd_rydberg_isotope_derivatives(&li7, 6, 0, 0.5, compact).unwrap();
    let lvl_shift = rydberg_isotope_shift(&li7, 6, &derivs, 30).unwrap();
    assert!(lvl_shift.field_shift_mhz.is_finite() && lvl_shift.specific_mass_shift_mhz.is_finite());
    assert!(derivs.d_e_ion_d_lambda_au > 0.0);
    assert!(derivs.d_e_ion_d_r2_au_per_fm2 > 0.0);
}

#[cfg(all(feature = "embedded-data", not(target_arch = "wasm32")))]
#[test]
fn test_ccsd_isotope_shift_disk_cache_roundtrip_matches_uncached() {
    let li7 = crate::atoms::load_atom("7Li").unwrap();
    let s2 = StateSpec::parse("2S1/2").unwrap();
    let p3 = StateSpec::parse("2P3/2").unwrap();
    let p1 = StateSpec::parse("2P1/2").unwrap();
    let ryd_p = StateSpec::parse("30P3/2").unwrap();
    let compact = CcsdIsotopeConfig {
        l_max: 1,
        n_virt_per_kappa: 5,
        n_spans: 18,
        r_max: 30.0,
        core_min_energy_au: None,
        include_breit: false,
        include_qed: false,
        include_triples: false,
    };
    let dir = std::env::temp_dir().join(format!(
        "fugu-ccsd-isotope-cache-test-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    let cold = ccsd_isotope_shift_cached(&li7, 6, [&s2, &p3], compact, Some(&dir)).unwrap();
    assert!(cold.methods.contains(&Method::EaEomCcsd));
    assert!(!cold.methods.contains(&Method::EaEomCcsdt));
    let cache_files: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().starts_with("ccsd_isotope_v6_"))
        .collect();
    assert_eq!(cache_files.len(), 1, "expected one species CCSD isotope cache file");

    let hit = ccsd_isotope_shift_cached(&li7, 6, [&s2, &p3], compact, Some(&dir)).unwrap();
    let d_shift = (hit.isotope_shift_mhz - cold.isotope_shift_mhz).abs();
    let d_sms = (hit.k_sms_mhz_u - cold.k_sms_mhz_u).abs();
    let d_field = (hit.field_factor_mhz_per_fm2 - cold.field_factor_mhz_per_fm2).abs();
    assert!(
        d_shift <= 1e-12 * cold.isotope_shift_mhz.abs().max(1.0),
        "cache roundtrip shift diff {d_shift:e} (cold={}, hit={}, d_sms={d_sms:e}, d_field={d_field:e})",
        cold.isotope_shift_mhz,
        hit.isotope_shift_mhz
    );
    assert!(d_sms <= 1e-12 * cold.k_sms_mhz_u.abs().max(1.0), "cache roundtrip sms diff {d_sms:e}");
    assert!(
        d_field <= 1e-12 * cold.field_factor_mhz_per_fm2.abs().max(1.0),
        "cache roundtrip field diff {d_field:e}"
    );

    // Sibling fine-structure and Rydberg transitions reuse the same cached species table.
    let sibling = ccsd_isotope_shift_cached(&li7, 6, [&s2, &p1], compact, Some(&dir)).unwrap();
    let ryd = ccsd_isotope_shift_cached(&li7, 6, [&s2, &ryd_p], compact, Some(&dir)).unwrap();
    let uncached = ccsd_isotope_shift(&li7, 6, [&s2, &p1], compact).unwrap();
    assert!((sibling.isotope_shift_mhz - uncached.isotope_shift_mhz).abs() < 1e-10);
    assert!(ryd.rydberg_extrapolated == [false, true] && ryd.isotope_shift_mhz.is_finite());

    // Invalid angular momentum must be rejected even when a nearby j channel is cached.
    let bad_j =
        StateSpec { n: 2, l: 1, s: 0.5, j: 0.6, f: None, nu_target: None, odd_parity: false };
    let bad_j_eps = StateSpec {
        n: 2,
        l: 0,
        s: 0.5,
        j: 0.5 + 1e-13,
        f: None,
        nu_target: None,
        odd_parity: false,
    };
    let bad_s =
        StateSpec { n: 2, l: 0, s: 0.5, j: 1.5, f: None, nu_target: None, odd_parity: false };
    assert!(ccsd_isotope_shift_cached(&li7, 6, [&s2, &bad_j], compact, Some(&dir)).is_err());
    assert!(ccsd_isotope_shift_cached(&li7, 6, [&bad_j_eps, &p3], compact, Some(&dir)).is_err());
    assert!(ccsd_isotope_shift_cached(&li7, 6, [&bad_s, &p1], compact, Some(&dir)).is_err());
    // Nonfinite or nonnegative core_min_energy_au must be rejected before cache lookup.
    for bad_cut in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, 1.0] {
        let bad_cfg = CcsdIsotopeConfig { core_min_energy_au: Some(bad_cut), ..compact };
        assert!(ccsd_isotope_shift_cached(&li7, 6, [&s2, &p3], bad_cfg, Some(&dir)).is_err());
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_stable_core_cutoff_uses_actual_active_and_frozen_shell_midpoint() {
    let make_orb = |n: usize, kappa: i32, energy_au: f64| DiracSpinor {
        n,
        kappa,
        l: crate::dcb::bspline::l_from_kappa(kappa),
        j: crate::dcb::bspline::j_from_kappa(kappa),
        energy_au,
        p: Vec::new(),
        q: Vec::new(),
        dp_plus: Vec::new(),
        dq_minus: Vec::new(),
        coeffs: Vec::new(),
    };
    let orbitals = vec![
        make_orb(1, -1, -40.0), // 1s
        make_orb(2, -1, -5.0),  // 2s
        make_orb(2, 1, -2.0),   // 2p1/2
        make_orb(2, -2, -1.9),  // 2p3/2
    ];
    // Even if the user asks for a threshold just above the frozen 2s shell (-4.999),
    // the stabilized cutoff must sit halfway between deepest active (-2.0) and frozen (-5.0).
    let mid = stable_core_cutoff(&orbitals, Some(-4.999)).unwrap();
    assert!((mid - (-3.5)).abs() < 1e-12, "expected midpoint -3.5, got {mid}");
    // When all shells are active, no cutoff is needed.
    assert_eq!(stable_core_cutoff(&orbitals, Some(-50.0)), None);
}

#[test]
fn test_align_spinor_sign_negates_derivatives_preserving_sms_gauge() {
    let mut cfg = DcbConfig::coulomb_only(3, Some(7), 1);
    cfg.n_spans = 12;
    cfg.r_max = 20.0;
    cfg.l_max = 1;
    let atom = DiracFockAtom::solve(cfg);
    let s1 = &atom.core_orbitals[0];
    let p2 = &atom.spectrum[&1][0];

    let mut flipped = p2.clone();
    for x in &mut flipped.p {
        *x = -*x;
    }
    for x in &mut flipped.q {
        *x = -*x;
    }
    for x in &mut flipped.dp_plus {
        *x = -*x;
    }
    for x in &mut flipped.dq_minus {
        *x = -*x;
    }
    for x in &mut flipped.coeffs {
        *x = -*x;
    }

    assert!(align_spinor_sign(&atom.grid.w, p2, &mut flipped));
    let sms_ref = crate::dcb::sms::NonrelSmsOperator::from_spinors(
        &atom.grid,
        &[s1, p2],
        &[true, false],
        1.0e-4,
    );
    let sms_aligned = crate::dcb::sms::NonrelSmsOperator::from_spinors(
        &atom.grid,
        &[s1, &flipped],
        &[true, false],
        1.0e-4,
    );
    let me_ref = sms_ref.nabla_reduced(0, 1);
    let me_aligned = sms_aligned.nabla_reduced(0, 1);
    assert!(me_ref.abs() > 1e-3, "expected nonzero 1s-2p nabla element, got {me_ref}");
    assert!(
        (me_aligned - me_ref).abs() <= 1e-13 * me_ref.abs(),
        "aligned spinor corrupted SMS nabla element: ref={me_ref}, aligned={me_aligned}"
    );
}

#[cfg(feature = "embedded-data")]
#[test]
fn test_ccsd_isotope_shift_shabaev_recoil_hydrogen_nms() {
    let h1 = crate::atoms::load_atom("1H").unwrap();
    let s1 = StateSpec::parse("1S1/2").unwrap();
    let p2 = StateSpec::parse("2P3/2").unwrap();
    let basis = CcsdIsotopeConfig {
        l_max: 1,
        n_virt_per_kappa: 5,
        n_spans: 32,
        r_max: 40.0,
        core_min_energy_au: None,
        include_breit: false,
        include_qed: false,
        include_triples: false,
    };
    let shift = ccsd_isotope_shift(&h1, 2, [&s1, &p2], basis).unwrap();
    assert_eq!(shift.methods, vec![Method::DiracFock, Method::NormalMassShift]);
    assert_eq!(shift.recoil_mode, RecoilMode::RelativisticShabaev);
    assert_eq!(shift.k_sms_mhz_u, 0.0);
    assert_eq!(shift.specific_mass_shift_mhz, 0.0);
    // Nonrel one-electron virial NMS: K_NMS = (E_2p - E_1s) * m_e * HA_TO_MHZ.
    // Shabaev relativistic correction at Z = 1 is O((alpha Z)^2) ~ 5e-5 relative;
    // at n_spans = 32, r_max = 40.0 the sinh-grid discretization error is ~1e-5.
    let e_diff_ha = 0.5 * (1.0 - 0.25);
    let k_nonrel = e_diff_ha * HA_TO_MHZ * M_E_AMU;
    let rel_diff = (shift.k_recoil_mhz_u / k_nonrel - 1.0).abs();
    assert!(
        rel_diff < 2.0e-4,
        "1H Shabaev recoil K={} vs nonrel {} (rel {rel_diff:e})",
        shift.k_recoil_mhz_u,
        k_nonrel
    );
    assert!(
        (shift.isotope_shift_mhz - (shift.normal.normal_mass_shift_mhz + shift.field_shift_mhz))
            .abs()
            < 1.0e-9
    );
}

#[cfg(feature = "embedded-data")]
#[test]
fn test_ccsd_isotope_shift_lithium_dcb_qed_triples() {
    let default_cfg = CcsdIsotopeConfig::default();
    assert!(!default_cfg.include_breit && default_cfg.include_qed && !default_cfg.include_triples);

    let li7 = crate::atoms::load_atom("7Li").unwrap();
    let s2 = StateSpec::parse("2S1/2").unwrap();
    let p3 = StateSpec::parse("2P3/2").unwrap();
    let ccsd_only = CcsdIsotopeConfig {
        l_max: 1,
        n_virt_per_kappa: 5,
        n_spans: 18,
        r_max: 30.0,
        core_min_energy_au: None,
        include_breit: false,
        include_qed: false,
        include_triples: false,
    };
    let dcb_qed_triples = CcsdIsotopeConfig {
        include_breit: true,
        include_qed: true,
        include_triples: true,
        ..ccsd_only
    };
    #[cfg(not(target_arch = "wasm32"))]
    let dir = std::env::temp_dir().join(format!(
        "fugu-ccsdt-isotope-cache-test-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    #[cfg(not(target_arch = "wasm32"))]
    let _ = std::fs::remove_dir_all(&dir);
    #[cfg(not(target_arch = "wasm32"))]
    let cache = Some(dir.as_path());
    #[cfg(target_arch = "wasm32")]
    let cache: Option<&Path> = None;

    let base = ccsd_isotope_shift_cached(&li7, 6, [&s2, &p3], ccsd_only, cache).unwrap();
    let full = ccsd_isotope_shift_cached(&li7, 6, [&s2, &p3], dcb_qed_triples, cache).unwrap();

    assert!(base.methods.contains(&Method::Ccsd) && base.methods.contains(&Method::EaEomCcsd));
    assert!(!base.methods.contains(&Method::EaEomCcsdt));
    assert!(full.methods.contains(&Method::Ccsdt) && full.methods.contains(&Method::EaEomCcsdt));
    assert!(
        (9_300.0..11_500.0).contains(&full.isotope_shift_mhz),
        "7Li-6Li DCB+QED+CCSDT compact shift {} MHz out of physical range",
        full.isotope_shift_mhz
    );
    assert!(full.k_sms_mhz_u > 0.0 && full.field_factor_mhz_per_fm2 < 0.0);
    assert!(
        (full.isotope_shift_mhz - base.isotope_shift_mhz).abs() > 1e-4,
        "expected DCB+QED+triples shift ({}) to differ from pure Coulomb CCSD ({})",
        full.isotope_shift_mhz,
        base.isotope_shift_mhz
    );

    #[cfg(not(target_arch = "wasm32"))]
    {
        let hit_full =
            ccsd_isotope_shift_cached(&li7, 6, [&s2, &p3], dcb_qed_triples, cache).unwrap();
        let cache_files: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().starts_with("ccsd_isotope_v6_"))
            .collect();
        assert_eq!(cache_files.len(), 2, "distinct Hamiltonian switches must not collide in cache");
        assert!((hit_full.isotope_shift_mhz - full.isotope_shift_mhz).abs() < 1e-10);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[test]
fn test_closed_core_df_energy_au_includes_qed_potential() {
    let mut cfg = DcbConfig::coulomb_only(2, Some(4), 0);
    cfg.r_max = 12.0;
    cfg.n_spans = 18;
    cfg.order_k = 7;
    cfg.n_gauss = 9;
    cfg.l_max = 0;
    let df_plain = DiracFockAtom::solve(cfg.clone());
    assert!(df_plain.scf_converged);

    let mut qed = QedConfig::uehling_only(true);
    qed.wichmann_kroll = true;
    cfg.qed = qed;
    cfg.qed_in_scf = true;
    let df_qed = DiracFockAtom::solve(cfg);
    assert!(df_qed.scf_converged);

    let lcc = LccsdConfig {
        l_max: 0,
        n_virt_per_kappa: 1,
        k_max: 0,
        kernel_rank_tol: 1.0e-13,
        ..LccsdConfig::default()
    };
    let cs = CoulombSpace::build(&df_qed, &lcc);
    let c0 = cs.core_indices[0];
    // For closed 1s^2 (j = 1/2), V_HF(1s, 1s) = R^0(1s, 1s; 1s, 1s) = X_0(1s, 1s; 1s, 1s) / 2.
    let v_hf_1s = 0.5 * cs.x_k(0, c0, c0, c0, c0);
    let expected = 2.0 * cs.orbs[c0].energy_au - v_hf_1s;
    let got = closed_core_df_energy_au(&df_qed);
    assert!(
        (got - expected).abs() < 1.0e-9,
        "closed_core_df_energy_au with QED mismatch: {got:.14} vs {expected:.14}"
    );
    assert!(
        (got - closed_core_df_energy_au(&df_plain)).abs() > 1.0e-7,
        "expected QED to shift closed-core DF energy"
    );
}

#[cfg(feature = "embedded-data")]
#[test]
#[ignore = "literature benchmark comparing correlated EA-EOM-CCSDT 7Li-6Li D2 shift to experiment"]
fn test_ccsd_isotope_shift_lithium_closes_df_correlation_gap() {
    let li7 = crate::atoms::load_atom("7Li").unwrap();
    let s = StateSpec::parse("2S1/2").unwrap();
    let p = StateSpec::parse("2P3/2").unwrap();
    let basis = CcsdIsotopeConfig::default();
    let shift = ccsd_isotope_shift(&li7, 6, [&s, &p], basis).unwrap();
    eprintln!(
        "7Li-6Li 2S1/2->2P3/2 EA-CCSD (default l{}v{}, r_max={}): NMS={:+.3} SMS={:+.3} (K_SMS={:+.3} MHz*u) F_shift={:+.3} (F={:+.3} MHz/fm^2) TOTAL={:+.3} MHz (ref +10534.293 MHz, DF +9358.59 MHz)",
        basis.l_max,
        basis.n_virt_per_kappa,
        basis.r_max,
        shift.normal.normal_mass_shift_mhz,
        shift.specific_mass_shift_mhz,
        shift.k_sms_mhz_u,
        shift.field_shift_mhz,
        shift.field_factor_mhz_per_fm2,
        shift.isotope_shift_mhz,
    );
    assert!(
        (shift.isotope_shift_mhz - 10_534.293).abs() < 200.0,
        "7Li-6Li EA-CCSD shift {} MHz unexpectedly far from +10534.293 MHz",
        shift.isotope_shift_mhz
    );
}
