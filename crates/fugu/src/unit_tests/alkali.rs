use super::*;
use crate::atoms::load_atom;

#[test]
fn test_ground_polarizability_static_limit_and_vector_response() {
    // Na is the lightest neutral alkali with occupied p orbitals for the
    // valence-core Pauli-blocking term.
    let data = load_atom("23Na").unwrap();
    let edges = FeDvr::graded_edges(45.0, 8, 6, 0.005, 5.0, 1.4);
    let grid = FeDvr::new(edges, 7, true);
    let g_k = grid.build_poisson_kernels(6);
    let core = load_or_solve_core_znet(11, 1, &grid, &g_k, None).unwrap();
    let mut na = AlkaliAtom {
        data,
        grid,
        g_k,
        core,
        rho_by_lj: BTreeMap::new(),
        low_spec: BTreeMap::new(),
        h_by_lj: BTreeMap::new(),
        h_df_by_lj: BTreeMap::new(),
        rho_dfcp_by_lj: BTreeMap::new(),
        f_spec: CachedFChannels::default(),
        calibrate_brueckner: true,
        cache_dir: None,
    };
    na.calibrate_low_channels();
    let (_, blocking) = na.delta_alpha_vc_au(0.0);
    assert!(blocking < -1e-6, "expected a nonzero Pauli-blocking term, got {blocking}");

    let (a_real0, a_vector0, _) = na.ground_dynamic_pol_full_au(0.0, 0.0);
    let (a_imag0, _) = na.ground_imag_pol_au(0.0);
    assert!(
        (a_real0 - a_imag0).abs() < 1.0e-3,
        "real vs imag static polarizability mismatch: {a_real0:.6} vs {a_imag0:.6}"
    );
    assert_eq!(a_vector0, 0.0);
    let (_, a_vector, _) = na.ground_dynamic_pol_full_au(0.04, 0.0);
    assert!(a_vector.is_finite() && a_vector < 0.0, "vector response below D1 is {a_vector}");
}

#[test]
fn test_catalog_ritz_evaluates_each_series_convention() {
    let mut file: serde_json::Value =
        serde_json::from_str(include_str!("../../../../atoms/1H.json")).unwrap();
    let qd = &mut file["quantum_defects"];
    qd["convention"] = serde_json::json!("fixed_n_minus_delta0");
    qd["series_meta"]["P1/2"]["convention"] = qd["convention"].clone();
    qd["series"]["P1/2"] = serde_json::json!([1.5, 0.25, -0.75, 12.5]);
    let data: AtomData = serde_json::from_value(file.clone()).unwrap();
    let mut atom = AlkaliAtom::new_with_cache(data, None).unwrap();
    let n = 12;
    let x: f64 = 10.5;
    let rmu = atom.data.r_mu_cm.value;
    let nu = n as f64 - (1.5 + 0.25 / x.powi(2) - 0.75 / x.powi(4) + 12.5 / x.powi(6));
    let expected = -rmu / (nu * nu) / HA_TO_CM;
    let energy = atom.level(n, 1, 0.5).energy_au;
    assert_eq!(energy.to_bits(), expected.to_bits(), "{energy:.17} != {expected:.17}");

    file["quantum_defects"]["series"]["P1/2"] = serde_json::json!([1.5, 0.25, -0.75]);
    atom.data = serde_json::from_value(file.clone()).unwrap();
    let legacy = |nu: f64| 1.5 + 0.25 / (nu * nu) + -0.75 / nu.powi(4);
    let fixed = n as f64 - legacy(x);
    assert_eq!(
        atom.level(n, 1, 0.5).energy_au.to_bits(),
        (-rmu / (fixed * fixed) / HA_TO_CM).to_bits(),
    );

    // A series can use a different form from the table default.
    file["quantum_defects"]["series_meta"]["P1/2"]["convention"] =
        serde_json::json!("iterative_n_star");
    atom.data = serde_json::from_value(file).unwrap();
    let mut iterative = x;
    for _ in 0..16 {
        let next = n as f64 - legacy(iterative);
        let converged = (next - iterative).abs() < 1.0e-13;
        iterative = next;
        if converged {
            break;
        }
    }
    assert_eq!(
        atom.level(n, 1, 0.5).energy_au.to_bits(),
        (-rmu / (iterative * iterative) / HA_TO_CM).to_bits(),
    );
}

#[test]
fn test_polarizability_sum_includes_lower_allowed_valence_levels() {
    use std::collections::BTreeSet;

    for data in crate::atoms::list_atoms().unwrap().into_iter().filter(AtomData::is_one_valence) {
        for n in 1..=data.n_base(0) + 3 {
            for l in (0..n).filter(|&l| n >= data.n_base(l)) {
                for j2 in [(2 * l).saturating_sub(1), 2 * l + 1].into_iter().filter(|&j| j > 0) {
                    let included: BTreeSet<_> =
                        polarizability_channels(&data, 1..=n + 14, l, j2 as f64 / 2.0)
                            .flat_map(|(lp, jp, levels)| {
                                levels.map(move |np| (np, lp, (2.0 * jp) as usize))
                            })
                            .collect();

                    // Check every allowed bound level up to the upper cutoff, including
                    // same-n and higher-n levels that can lie lower in energy.
                    for lp in (0..=n).filter(|&lp| l.abs_diff(lp) == 1) {
                        for jp2 in [(2 * lp).saturating_sub(1), 2 * lp + 1]
                            .into_iter()
                            .filter(|&jp| jp > 0 && j2.abs_diff(jp) <= 2)
                        {
                            for np in data.n_base(lp)..=n + 14 {
                                assert!(
                                    included.contains(&(np, lp, jp2)),
                                    "{} {n}{}{j2}/2 omitted {np}{}{jp2}/2",
                                    data.species,
                                    l_letter(l),
                                    l_letter(lp),
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn test_tensor_polarizability_weight_matches_stretched_state_response() {
    for j in [1.5, 2.5] {
        let scalar = 1.0 / (3.0 * (2.0 * j + 1.0));
        // q=0 squared angular matrix elements for M=J and J'=J-1, J, J+1.
        let lines = [
            (j - 1.0, 0.0),
            (j, j / ((j + 1.0) * (2.0 * j + 1.0))),
            (j + 1.0, 1.0 / ((j + 1.0) * (2.0 * j + 3.0))),
        ];
        for (jp, stretched) in lines {
            // For a unit gap and reduced dipole, alpha_2 = alpha(J, J) - alpha_0.
            let expected = 2.0 * (stretched - scalar);
            let weight = tensor_polarizability_weight(j, jp);
            assert!(
                (weight - expected).abs() < 1.0e-14,
                "J={j}, J'={jp}: tensor weight {weight:.16e}, expected {expected:.16e}"
            );
        }
    }
}

#[test]
fn test_hybrid_fedvr_matched_hydrogen_e1_matches_exact_gordon_formula() {
    let h = AlkaliAtom::new_with_cache(load_atom("1H").unwrap(), None).unwrap();
    // Exact analytical Gordon radial dipole <1s | r | n p> = sqrt(2^8 n^7 (n-1)^(2n-5) / (n+1)^(2n+5))
    for n in [6usize, 10, 20, 40] {
        let nf = n as f64;
        let exact_rad = (256.0 * nf.powi(7) * (nf - 1.0).powi(2 * (n as i32) - 5)
            / (nf + 1.0).powi(2 * (n as i32) + 5))
        .sqrt();
        let c1 = ck_j(0, 0.5, 1, 1.5, 1).abs();
        let exact_red = c1 * exact_rad;
        let got_red = h.reduced_e1(1, 0, 0.5, n, 1, 1.5).abs();
        let rel = (got_red - exact_red).abs() / exact_red;
        assert!(
            rel < 1.0e-5,
            "1H 1S1/2 -> {n}P3/2 hybrid FE-DVR matched |<||d||>|={got_red:.10} vs exact {exact_red:.10} (rel={rel:.2e})"
        );
    }
    // Also check high-n Rydberg-Rydberg shared-grid Simpson dipole: exact <50S | r | 50P> = 1.5 * 50 * sqrt(50^2 - 1)
    let exact_50_rad = 1.5 * 50.0 * (50.0_f64 * 50.0 - 1.0).sqrt();
    let c1 = ck_j(0, 0.5, 1, 1.5, 1).abs();
    let got_50 = h.reduced_e1(50, 0, 0.5, 50, 1, 1.5).abs();
    let rel_50 = (got_50 - c1 * exact_50_rad).abs() / (c1 * exact_50_rad);
    assert!(
        rel_50 < 1.0e-6,
        "1H 50S -> 50P shared-grid Simpson |<||d||>|={got_50:.8} vs exact {:.8} (rel={rel_50:.2e})",
        c1 * exact_50_rad
    );
}

#[test]
fn test_sturmian_r4_matches_the_closed_form() {
    // 1. Verify exact tridiagonal J^-3 <r^-4> against closed-form hydrogenic formula
    let (n, l) = (15usize, 4usize);
    let nf = n as f64;
    let lf = l as f64;
    let r4_exact = (3.0 * nf * nf - lf * (lf + 1.0))
        / (2.0 * nf.powi(5) * lf * (lf + 0.5) * (lf + 1.0) * (lf + 1.5) * (lf - 0.5));
    let k0 = n - l - 1;
    let a = (2 * l + 1) as f64;
    let m = 300usize;
    let diag: Vec<f64> = (0..m).map(|k| 2.0 * (k as f64) + a + 1.0).collect();
    let off: Vec<f64> = (1..m).map(|k| -((k as f64) * ((k as f64) + a)).sqrt()).collect();
    let mut e_k0 = vec![0.0; m];
    e_k0[k0] = 1.0;
    let y3 = solve_sym_tridiag(
        &diag,
        &off,
        &solve_sym_tridiag(&diag, &off, &solve_sym_tridiag(&diag, &off, &e_k0)),
    );
    let lam = 1.0 / nf;
    let r4_sturm = (lam / nf) * (2.0 * lam).powi(3) * y3[k0];
    assert!(
        (r4_sturm - r4_exact).abs() / r4_exact < 1.0e-7,
        "Sturmian <r^-4>={r4_sturm:.12e} vs exact {r4_exact:.12e}"
    );
}

#[test]
fn test_point_dirac_binding_degeneracy_and_fine_structure() {
    let h = load_atom("1H").unwrap();
    let binding = |label| point_dirac_binding_cm(&h, &StateSpec::parse(label).unwrap()).unwrap();
    let s = binding("2S1/2");
    let p = binding("2P1/2");
    let upper = binding("2P3/2");
    assert_eq!(s, p); // Equal |kappa|. A Lamb shift would lift this degeneracy.
    assert!(upper < p);
    // Leading fine structure in Hartrees: alpha² Z⁴ / (2 n³) times
    // [1/(j_lower+1/2) - 1/(j_upper+1/2)]. Residual is relative O(alpha²).
    let leading = h.hartree_mu_cm() * ALPHA_FS.powi(2) / 32.0;
    assert!(((p - upper) / leading - 1.0).abs() < ALPHA_FS.powi(2));
}

#[test]
fn test_point_dirac_binding_mass_charge_and_high_n() {
    let ion = AtomData::ab_initio(2, 4.0, 1).unwrap();
    let heavy = AtomData::ab_initio(2, 8.0, 1).unwrap();
    let state = StateSpec::parse("1S1/2").unwrap();
    let light = point_dirac_binding_cm(&ion, &state).unwrap();
    let ratio = point_dirac_binding_cm(&heavy, &state).unwrap() / light;
    assert!(ratio > 1.0);
    assert!((ratio - heavy.r_mu_cm.value / ion.r_mu_cm.value).abs() < 1e-14);
    let n = 1_000_000.0_f64;
    let high = point_dirac_binding_cm(&ion, &StateSpec::parse("1000000S1/2").unwrap()).unwrap();
    let bohr = 4.0 * ion.r_mu_cm.value / n.powi(2);
    assert!((high / bohr - 1.0).abs() < 1e-9);
}

#[test]
fn test_point_dirac_binding_rejects_bad_states_and_preserves_response() {
    let h = load_atom("1H").unwrap();
    for label in ["1P1/2", "2P5/2", "2S1/2_F1"] {
        assert!(point_dirac_binding_cm(&h, &StateSpec::parse(label).unwrap()).is_err());
    }
    let state = StateSpec::parse("2P3/2").unwrap();
    assert!(point_dirac_binding_cm(&load_atom("7Li").unwrap(), &state).is_err());
    let atom = AlkaliAtom::new_with_cache(h, None).unwrap();
    let bohr = atom.data.r_mu_cm.value / 4.0;
    assert_eq!(atom.binding_energy_cm(2, 1, 1.5), bohr);
    assert_eq!(atom.level_resolved(&state, false).unwrap().binding_energy_cm, bohr);
    assert!(point_dirac_binding_cm(&atom.data, &state).unwrap() > bohr);
}

#[test]
fn test_point_dirac_level_hyperfine_shift_and_validation() {
    let h = load_atom("1H").unwrap();
    let parse = |label| StateSpec::parse(label).unwrap();
    let base = point_dirac_level(&h, &parse("1S1/2"), None).unwrap();
    let f0 = point_dirac_level(&h, &parse("1S1/2_F0"), None).unwrap();
    let f1 = point_dirac_level(&h, &parse("1S1/2_F1"), None).unwrap();

    assert_eq!(base.binding_energy_cm, point_dirac_binding_cm(&h, &parse("1S1/2")).unwrap());
    assert_eq!(base.methods, vec![Method::HydrogenAnalytic]);
    assert_eq!(base.method, "point_dirac_reduced_mass");
    assert!(base.hyperfine.is_none());

    let hf0 = f0.hyperfine.as_ref().unwrap();
    let hf1 = f1.hyperfine.as_ref().unwrap();
    assert!(hf0.shift_mhz < 0.0 && hf1.shift_mhz > 0.0);
    assert_eq!(
        f0.methods,
        vec![Method::HydrogenAnalytic, Method::StoredCatalog, Method::AngularAlgebra]
    );
    assert_eq!(
        f1.methods,
        vec![Method::HydrogenAnalytic, Method::StoredCatalog, Method::AngularAlgebra]
    );
    assert!(((f0.energy_au - base.energy_au) - hf0.shift_mhz / HA_TO_MHZ).abs() < 1e-15);
    assert!(((f1.energy_au - base.energy_au) - hf1.shift_mhz / HA_TO_MHZ).abs() < 1e-15);
    assert!(((f0.energy_au + 3.0 * f1.energy_au) / 4.0 - base.energy_au).abs() < 1e-15);

    assert_eq!(f0.binding_energy_ghz, base.binding_energy_ghz - hf0.shift_mhz / 1000.0);
    assert_eq!(f1.binding_energy_ghz, base.binding_energy_ghz - hf1.shift_mhz / 1000.0);
    let split_ghz = f0.transition_frequency_ghz(&f1);
    assert_eq!(split_ghz, f1.transition_frequency_ghz(&f0));
    assert_eq!(base.transition_frequency_ghz(&f0), hf0.shift_mhz.abs() / 1000.0);
    let excited = point_dirac_level(&h, &parse("2S1/2"), None).unwrap();
    assert_eq!(
        f0.transition_frequency_ghz(&excited),
        (f0.binding_energy_ghz - excited.binding_energy_ghz).abs()
    );
    let hfs_ghz = h.ground_hfs_ghz.as_ref().unwrap().value;
    assert!((split_ghz - (hf1.shift_mhz - hf0.shift_mhz) / 1000.0).abs() < 1e-10);
    assert!((split_ghz - hfs_ghz).abs() < 1e-10);

    for bad in ["1S1/2_F2", "2P3/2_F0", "2P3/2_F3", "1P1/2_F1"] {
        assert!(point_dirac_level(&h, &parse(bad), None).is_err(), "{bad} should fail");
    }
    assert!(point_dirac_level(&load_atom("7Li").unwrap(), &parse("2S1/2_F1"), None).is_err());

    let atom = AlkaliAtom::new_with_cache(h, None).unwrap();
    let resp_f1 = atom.level_resolved(&parse("1S1/2_F1"), false).unwrap();
    assert!(f1.binding_energy_cm - resp_f1.binding_energy_cm > 1.0);
}

#[test]
fn test_polarizability_window_uses_each_channels_valence_floor() {
    let channels = |species: &str, window| {
        let data = load_atom(species).unwrap();
        polarizability_channels(&data, window, 1, 1.5).collect::<Vec<_>>()
    };
    // K 4P3/2 couples to both 3D levels, even though its lowest S level is 4S.
    assert_eq!(channels("39K", 3..=5), [(0, 0.5, 4..=5), (2, 1.5, 3..=5), (2, 2.5, 3..=5)]);
    assert_eq!(channels("39K", 5..=7), [(0, 0.5, 5..=7), (2, 1.5, 5..=7), (2, 2.5, 5..=7)]);
    // Na 3P3/2 has a common floor for S and D.
    assert_eq!(channels("23Na", 2..=4), [(0, 0.5, 3..=4), (2, 1.5, 3..=4), (2, 2.5, 3..=4)]);
}

#[test]
fn test_polarizability_vector_sign_matches_sternheimer_and_sum_rules() {
    // A complete two-line S1/2 model. Strengths 6 and 12 make the scalar
    // oscillator strength unity and the vector commutator exactly zero.
    let lines = [(0.5, 0.1, 6.0, -1.0 / 3.0), (1.5, 0.2, 12.0, 1.0 / 6.0)];
    for omega in [0.0_f64, 0.045, 0.15, 0.35] {
        let mut expected = (0.0, 0.0);
        let mut direct = (0.0, 0.0);
        let mut subtracted = (0.0, 0.0);
        for (jp, gap, d2, angular) in lines {
            // Independent absorption and emission denominators.
            let plus = d2 / (gap - omega);
            let minus = d2 / (gap + omega);
            expected.0 += (plus + minus) / 6.0;
            expected.1 += angular * (plus - minus) / 2.0;
            let weight = vector_polarizability_weight(0.5, jp);
            let (s, v) = dipole_response(0.5, weight, gap, d2, omega, false);
            direct.0 += s;
            direct.1 += v;
            if omega > 0.0 {
                let (s, v) = dipole_response(0.5, weight, gap, d2, omega, true);
                subtracted.0 += s;
                subtracted.1 += v;
            }
        }
        assert!((direct.0 - expected.0).abs() < 1e-12);
        assert!((direct.1 - expected.1).abs() < 1e-12);
        if omega > 0.0 {
            assert!((subtracted.0 - omega.powi(-2) - expected.0).abs() < 1e-12);
            assert!((subtracted.1 - expected.1).abs() < 1e-12);
        }
    }
}

#[test]
fn test_bound_qed_uses_signed_energy_and_resolves_the_dirac_degeneracy() {
    let h = load_atom("1H").unwrap();
    let binding = |label| {
        let state = StateSpec::parse(label).unwrap();
        HydrogenSpectrum::BoundQed.binding_cm(&h, &state).unwrap()
    };
    // The electronic 2S state moves above 2P1/2. Compare the sign before
    // taking an absolute transition frequency.
    let split = (binding("2P1/2") - binding("2S1/2")) * CM_TO_GHZ;
    assert!((1.05..1.07).contains(&split), "Lamb interval {split} GHz");
    assert!(binding("2P3/2") < binding("2S1/2"));
    let correction = |label| {
        let dirac = point_dirac_binding_cm(&h, &StateSpec::parse(label).unwrap()).unwrap();
        (dirac - binding(label)) * CM_TO_GHZ
    };
    assert!((8.0..8.3).contains(&correction("1S1/2")));
    // A40 changes sign with kappa. Verify both the leading (A40 + kinematic recoil) interval
    // and the exact CODATA 2022 higher-order 2P3/2 - 2P1/2 contributions (two-photon B40,
    // finite-mass spin recoil, one-loop (Zα)² A61 + G_SE + G_VP1, and three-loop C40) to < 100 Hz.
    let diff = correction("2P3/2") - correction("2P1/2");
    let mu = h.hartree_mu_cm() / HA_TO_CM;
    let eta = (1.0 - mu) / mu;
    let pi = std::f64::consts::PI;
    let ln2 = std::f64::consts::LN_2;
    let zeta3 = 1.202_056_903_159_594_2;
    let a40 = HA_TO_GHZ * ALPHA_FS.powi(3) * mu.powi(2) / (32.0 * pi);
    let dirac = |k| mu * crate::constants::exact_dirac_hydrogen_energy_au(1.0, 2, k);
    let recoil =
        HA_TO_GHZ * (1.0 - mu) * ALPHA_FS.powi(2) * (dirac(1).powi(2) - dirac(-2).powi(2)) / 2.0;
    let me_c2_ghz = HA_TO_GHZ * C_AU * C_AU;
    let scale1 = (ALPHA_FS / pi) * (ALPHA_FS.powi(4) / 8.0) * mu.powi(3) * me_c2_ghz;
    let scale2 = (ALPHA_FS / pi) * scale1;
    let b40_diff = scale2
        * (0.5 * pi * pi * ln2 - pi * pi / 12.0 - 197.0 / 144.0 - 0.75 * zeta3)
        * (-0.5 / mu);
    let spin_recoil_diff = -0.5 * ALPHA_FS.powi(4) * mu.powi(3) * eta * eta / 16.0 * me_c2_ghz;
    let cal_l = -2.0 * ALPHA_FS.ln() - mu.ln();
    let se_vp6_diff = scale1
        * ALPHA_FS.powi(2)
        * (-0.25 * cal_l + (-0.486_50 - (-0.973_50)) + (-0.014_132 - (-0.064_006)));
    let c40_diff = (ALPHA_FS / pi)
        * scale2
        * (-100.0 * 0.517_479_061_673_899_4 / 3.0 + 215.0 * 1.036_927_755_143_37 / 24.0
            - 83.0 * pi * pi * zeta3 / 72.0
            - 139.0 * zeta3 / 18.0
            - 25.0 * ln2.powi(4) / 18.0
            + 25.0 * pi * pi * ln2 * ln2 / 18.0
            + 298.0 * pi * pi * ln2 / 9.0
            + 239.0 * pi.powi(4) / 2160.0
            - 17_101.0 * pi * pi / 810.0
            - 28_259.0 / 5184.0)
        * (-0.5 / mu);
    let expected_higher = b40_diff + spin_recoil_diff + se_vp6_diff + c40_diff;
    let actual_higher = diff - a40 - recoil;
    assert!(
        (actual_higher - expected_higher).abs() < 1.0e-7,
        "2P higher-order QED diff = {:.6} kHz vs expected {:.6} kHz",
        actual_higher * 1.0e6,
        expected_higher * 1.0e6
    );

    // Fine-structure D doublets (including 4D3/2 and 6D3/2) remain supported with signed ordering.
    assert!(binding("4D3/2") > binding("4D5/2"));
    assert!(binding("6D3/2") > binding("6D5/2"));

    // F-resolved BoundQed levels apply analytic bound-state QED hyperfine shifts with exact ordering.
    let s2_f0 =
        HydrogenSpectrum::BoundQed.level(&h, &StateSpec::parse("2S1/2_F0").unwrap(), None).unwrap();
    let s2_f1 =
        HydrogenSpectrum::BoundQed.level(&h, &StateSpec::parse("2S1/2_F1").unwrap(), None).unwrap();
    assert!(s2_f0.energy_au < s2_f1.energy_au);
    assert!(s2_f0.methods.contains(&Method::BoundStateQed));
    assert!(s2_f0.methods.contains(&Method::AngularAlgebra));
    assert!(!s2_f0.methods.contains(&Method::DiracFock));

    // Normalized QED hyperfine difference D_21 = 8 A(2S) - A(1S) includes Breit (+47.222 kHz),
    // additive state-dependent α(Zα)²/π SE (+1.936 kHz) and VP (-0.058 kHz), and state-dependent
    // (Zα)²(m_e/m_N) recoil (-0.1629 kHz; Karshenboim & Ivanov, EPJD 19, 13 (2002), Eqs. 11–12),
    // without a spurious a_e * (Zα)² cross term (+55 Hz).
    let nuc = h.nuclear_record().unwrap();
    let a1s =
        spectrum::bound_qed_hyperfine_a_mhz(&h, &StateSpec::parse("1S1/2").unwrap(), nuc).unwrap();
    let a2s =
        spectrum::bound_qed_hyperfine_a_mhz(&h, &StateSpec::parse("2S1/2").unwrap(), nuc).unwrap();
    let d21_khz = (8.0 * a2s - a1s) * 1.0e3;
    assert!(
        (d21_khz - 48.943).abs() < 0.020,
        "1H D_21 = {d21_khz:.4} kHz vs expected ~48.943 kHz (exp 48.959 kHz)"
    );
    // 1H 1S relative residual vs experiment (1420.405751768 MHz) drops from -2.06 ppm to ~+0.26 ppm
    // after including evaluated Bonn r_Z^p, Tomalak Δ_pol, hadronic VP, and weak exchange.
    let rel_1s_ppm = (a1s - 1_420.405_751_768) / 1_420.405_751_768 * 1.0e6;
    assert!(
        rel_1s_ppm.abs() < 1.0,
        "1H 1S relative residual = {rel_1s_ppm:.3} ppm (expected within ±1.0 ppm)"
    );

    // Non-S hyperfine includes Breit–Pauli nuclear spin-orbit recoil μ³[1 + (m_e/m_N)(g_N-1)/g_N],
    // shifting 1H 2P1/2 by -2.88 kHz below the naive μ² orbital scaling to 59.1720 MHz.
    let a2p1 =
        spectrum::bound_qed_hyperfine_a_mhz(&h, &StateSpec::parse("2P1/2").unwrap(), nuc).unwrap();
    assert!((a2p1 - 59.172_003).abs() < 5.0e-4, "1H 2P1/2 A = {a2p1:.6} MHz vs 59.172003 MHz");

    // Spin-1 deuterium (2H, I=1): state-dependent D_21 recoil (-9.38 Hz) applies, while the
    // spin-1/2 elastic/static Bodwin–Yennie recoil and rad Zemach must NOT be applied.
    let d_nuc = crate::nuclear_data::NuclearData::get(1, 2).unwrap();
    let d_atom = AtomData::ab_initio(1, d_nuc.mass_u.value, 0).unwrap();
    let d_a1s =
        spectrum::bound_qed_hyperfine_a_mhz(&d_atom, &StateSpec::parse("1S1/2").unwrap(), d_nuc)
            .unwrap();
    let d_a2s =
        spectrum::bound_qed_hyperfine_a_mhz(&d_atom, &StateSpec::parse("2S1/2").unwrap(), d_nuc)
            .unwrap();
    // Compare absolute 2H A(1S) against an independent no-spin-1/2-recoil Fermi+Dirac+QED+Zemach
    // expression (tight 0.05 ppm bound) AND confirm the spin-1/2 terms exceed 1 ppm.
    let mu_d = d_atom.hartree_mu_cm() / HA_TO_CM;
    let eta_d = (1.0 - mu_d) / mu_d;
    let za = ALPHA_FS;
    let g_d = d_nuc.mu_n.as_ref().unwrap().value / d_nuc.spin.value;
    let kappa_d = 0.5 * g_d - 1.0;
    let r_d_fm = d_nuc.r_rms_fm.as_ref().unwrap().value;
    let a0_fm = crate::constants::A0_M * 1.0e15;
    let lambda_d = 12.0_f64.sqrt() / (r_d_fm / (za * a0_fm));
    let spin_half_leak =
        spectrum::spin_half_elastic_recoil_delta5(za, mu_d, eta_d, kappa_d, lambda_d, 64)
            + spectrum::spin_half_bodwin_yennie_delta6(za, eta_d, kappa_d);
    assert!(
        spin_half_leak.abs() > 1.0e-6,
        "spin-1/2 recoil leak probe too small for 2H: {spin_half_leak:.3e}"
    );
    let mu_n_d = d_nuc.mu_n.as_ref().unwrap().value;
    let i_d = d_nuc.spin.value;
    let pref_d_mhz =
        za * za * crate::constants::M_E_OVER_M_P * (mu_n_d / i_d) * HA_TO_MHZ * mu_d.powi(3);
    let a_e = 0.5 * (crate::constants::G_S - 2.0);
    let gam = (1.0 - za * za).sqrt();
    let dirac_1s = -(2.0 * (-gam) - 1.0) / (0.75 * gam * (4.0 * gam * gam - 1.0));
    let ln2 = std::f64::consts::LN_2;
    let log_za = -2.0 * za.ln();
    let c21_1s = 281.0 / 360.0 - 8.0 / 3.0 * ln2;
    let c20_se_1s = 17.122_338_75 + 71.0 / 48.0 - 79.0 / 72.0 - 55.0 / 144.0;
    let c20_vp_1s = 34.0 / 225.0 - 8.0 / 15.0 * ln2;
    let qed_1s = a_e
        + za * za * (ln2 - 2.5)
        + (za.powi(3) / std::f64::consts::PI)
            * (-2.0 / 3.0 * log_za * log_za + c21_1s * log_za + c20_se_1s + c20_vp_1s)
        + 0.7718 * (za.powi(3) / std::f64::consts::PI)
        + 0.75 * za * za / 206.768_282_7;
    let zemach_d = -2.0 * mu_d * (35.0 / (8.0 * 12.0_f64.sqrt())) * r_d_fm / a0_fm;
    let nr_rel = 4.0 / 3.0;
    let d_a1s_no_sh = pref_d_mhz * (dirac_1s + nr_rel * (qed_1s + zemach_d));
    let d_a1s_rel_diff = (d_a1s - d_a1s_no_sh).abs() / d_a1s_no_sh;
    assert!(
        d_a1s_rel_diff < 1.0e-12,
        "2H A(1S) = {d_a1s:.12} MHz deviated by {d_a1s_rel_diff:.3e} from spin-1 no-spin-1/2-recoil baseline {d_a1s_no_sh:.12} MHz (leak={:.3} ppm)",
        spin_half_leak * 1.0e6
    );
    let d_d21_khz = (8.0 * d_a2s - d_a1s) * 1.5 * 1.0e3;
    // 2H D_21 (interval = 3/2 * A) ≈ 11.3069 kHz; tight 2 Hz bound catches missing -9.38 Hz recoil.
    assert!(
        (d_d21_khz - 11.306_9).abs() < 0.002,
        "2H D_21 = {d_d21_khz:.6} kHz vs expected 11.3069 kHz"
    );

    // Spin-0 4He+ (I=0): must refuse to construct a nonzero magnetic hyperfine constant.
    let he4_nuc = crate::nuclear_data::NuclearRecord {
        isotope: "4He".into(),
        z: 2,
        a: 4,
        mass_u: crate::nuclear_data::NuclearValue {
            value: 4.002_603_254_13,
            sigma: None,
            printed: "4.00260325413".into(),
            source: "AME2020".into(),
            locator: "test".into(),
        },
        spin: crate::nuclear_data::NuclearValue {
            value: 0.0,
            sigma: None,
            printed: "0".into(),
            source: "NNDC".into(),
            locator: "test".into(),
        },
        parity: "+".into(),
        mu_n: None,
        q_barn: None,
        r_rms_fm: None,
        abundance_percent: None,
    };
    assert!(spectrum::bound_qed_hyperfine_a_with_mu(
        2.0,
        crate::constants::bare_nucleus_rydberg_cm(he4_nuc.mass_u.value, 2)
            / crate::constants::R_INF_CM,
        &StateSpec::parse("1S1/2").unwrap(),
        &he4_nuc,
    )
    .is_err());

    // Direct numerical checks for spin-1/2 equal-dipole elastic recoil Δ_rec^(5) and static
    // Bodwin–Yennie recoil Δ_BY^(6) on 1H (r_rms = 0.84075 fm), plus GL64 vs GL128 convergence.
    let za = ALPHA_FS;
    let mu_h = h.hartree_mu_cm() / HA_TO_CM;
    let eta_h = (1.0 - mu_h) / mu_h;
    let g_p = (nuc.mu_n.as_ref().unwrap().value / 0.5) * (crate::constants::M_E_OVER_M_P / eta_h);
    let kappa_p = 0.5 * g_p - 1.0;
    let r_p_fm = nuc.r_rms_fm.as_ref().unwrap().value;
    let lbar_c_fm = ALPHA_FS * crate::constants::A0_M * 1.0e15;
    let lambda_me = 12.0_f64.sqrt() / (r_p_fm / lbar_c_fm);
    let rec5_64 =
        spectrum::spin_half_elastic_recoil_delta5(za, mu_h, eta_h, kappa_p, lambda_me, 64);
    let rec5_128 =
        spectrum::spin_half_elastic_recoil_delta5(za, mu_h, eta_h, kappa_p, lambda_me, 128);
    let by6 = spectrum::spin_half_bodwin_yennie_delta6(za, eta_h, kappa_p);
    assert!(
        (rec5_64 - 5.262e-6).abs() < 0.01e-6,
        "1H Δ_rec^(5) = {:.6} ppm vs expected +5.262 ppm",
        rec5_64 * 1.0e6
    );
    assert!(
        (rec5_64 - rec5_128).abs() < 1.0e-13,
        "1H Δ_rec^(5) GL64 vs GL128 diff = {:.3e}",
        (rec5_64 - rec5_128).abs()
    );
    assert!(
        (by6 - 0.46442e-6).abs() < 0.001e-6,
        "1H Δ_BY^(6) = {:.6} ppm vs expected +0.46442 ppm",
        by6 * 1.0e6
    );
}

#[test]
fn test_bound_qed_hydrogen_transitions_and_proton_hfs() {
    let h = load_atom("1H").unwrap();
    let d_nuc = crate::nuclear_data::NuclearData::get(1, 2).unwrap();
    let d = AtomData::ab_initio(1, d_nuc.mass_u.value, 0).unwrap();
    let freq_khz = |atom: &AtomData, lo: &str, hi: &str| {
        let b_lo = HydrogenSpectrum::BoundQed.binding_cm(atom, &StateSpec::parse(lo).unwrap());
        let b_hi = HydrogenSpectrum::BoundQed.binding_cm(atom, &StateSpec::parse(hi).unwrap());
        (b_lo.unwrap() - b_hi.unwrap()) * CM_TO_GHZ * 1.0e6
    };

    // 1H 1S-2S vs Parthey et al. (2011): 2466061413187.035(10) kHz; CODATA 2022 residual ~+0.71 kHz
    // (within ±1.47 kHz r_p input uncertainty and ~1.6 kHz uncomputed higher-order QED).
    let h_1s2s = freq_khz(&h, "1S1/2", "2S1/2");
    assert!(
        (h_1s2s - 2_466_061_413_187.035).abs() < 1.0,
        "1H 1S-2S = {h_1s2s:.4} kHz vs Parthey 2011 2466061413187.035(10) kHz"
    );

    // 1H 2S-8D5/2 vs Brandt et al. (2022): 770649561570.9(2.0) kHz; CODATA 2022 yields -6.66 kHz
    // (known 13.3(6.7) kHz CSU-vs-LKB tension with de Beauvoir 1997, not a missing QED term).
    let h_2s8d5 = freq_khz(&h, "2S1/2", "8D5/2");
    assert!(
        (h_2s8d5 - 770_649_561_564.238).abs() < 0.05,
        "1H 2S-8D5/2 = {h_2s8d5:.4} kHz drifted from CODATA 2022 value 770649561564.238 kHz"
    );

    // D-H 1S-2S isotope shift vs Parthey et al. (2010): 670994334.606(15) kHz; residual ~-0.069 kHz
    // (well within ±1.57 kHz r_d and ±0.69 kHz r_d²-r_p² input uncertainties).
    let iso_dh = freq_khz(&d, "1S1/2", "2S1/2") - h_1s2s;
    assert!(
        (iso_dh - 670_994_334.606).abs() < 0.10,
        "D-H 1S-2S = {iso_dh:.5} kHz vs Parthey 2010 670994334.606(15) kHz"
    );

    // 1H 1S and 2S HFS with evaluated Bonn r_Z^p = 1.054 fm, Tomalak (2019) Δ_pol = +1.91(54) ppm,
    // hadronic VP (+0.054 ppm), and weak exchange (+0.058 ppm).
    let p_nuc = h.nuclear_record().unwrap();
    let mu_h = h.hartree_mu_cm() / HA_TO_CM;
    let s1 = StateSpec::parse("1S1/2").unwrap();
    let s2 = StateSpec::parse("2S1/2").unwrap();
    let h1s = spectrum::bound_qed_hyperfine_a_with_mu(1.0, mu_h, &s1, p_nuc).unwrap();
    let h2s_mhz = spectrum::bound_qed_hyperfine_a_mhz(&h, &s2, p_nuc).unwrap();
    let expected_rz_bohr = 1.054 / (crate::constants::A0_M * 1.0e15);
    assert!(
        (h1s.r_zemach_bohr.unwrap() - expected_rz_bohr).abs() < 1.0e-12,
        "1H r_zemach_bohr = {:?} vs Bonn 1.054 fm ({expected_rz_bohr:.10e})",
        h1s.r_zemach_bohr
    );
    let h1s_hz = h1s.a_mhz * 1.0e6;
    let h2s_hz = h2s_mhz * 1.0e6;
    assert!(
        (h1s_hz - 1_420_405_751.768).abs() < 767.0,
        "1H 1S HFS = {h1s_hz:.3} Hz vs 1420405751.768(1) Hz (Δ_pol unc ±766 Hz)"
    );
    assert!(
        (h2s_hz - 177_556_838.87).abs() < 96.0,
        "1H 2S HFS = {h2s_hz:.3} Hz vs Bullis 2023 177556838.87(85) Hz (Δ_pol unc ±96 Hz)"
    );
}

#[test]
fn test_bound_qed_refuses_missing_inputs_and_invalid_masses() {
    let model = HydrogenSpectrum::BoundQed;
    let mut h = load_atom("1H").unwrap();
    let state = StateSpec::parse("5S1/2").unwrap();
    assert!(model.binding_cm(&h, &state).unwrap_err().to_string().contains("Bethe logarithm"));
    let state = StateSpec::parse("2P1/2").unwrap();
    assert!(model.binding_cm(&load_atom("7Li").unwrap(), &state).is_err());
    // Unlisted hydrogen isotope mass must be refused rather than silently dropping nuclear size.
    let unknown_h = AtomData::ab_initio(1, 3.016_049_28, 0).unwrap();
    assert!(model.binding_cm(&unknown_h, &state).is_err());
    // Unsupported higher-Z charge or untabulated 4He+ excited state is refused explicitly.
    let he4 = AtomData::ab_initio(2, 4.002_603_254, 1).unwrap();
    assert!(model.binding_cm(&he4, &StateSpec::parse("2S1/2").unwrap()).is_ok());
    assert!(model.binding_cm(&he4, &StateSpec::parse("3S1/2").unwrap()).is_err());
    let he3 = AtomData::ab_initio(2, 3.016_029_32, 1).unwrap();
    assert!(model.binding_cm(&he3, &state).is_err());
    // Contradictory named isotope label and mass (1H label with deuterium mass) must be refused.
    let mut mismatched = load_atom("1H").unwrap();
    mismatched.mass_amu.value = 2.014_101_777_844;
    assert!(model.binding_cm(&mismatched, &state).is_err());
    // Unnamed ab-initio hydrogenic records have no isotope identity for F-resolved hyperfine.
    let unnamed_d = AtomData::ab_initio(1, 2.014_101_777_844, 0).unwrap();
    assert!(model.level(&unnamed_d, &StateSpec::parse("2S1/2_F1/2").unwrap(), None).is_err());
    h.r_mu_cm.value = HA_TO_CM / 2.0;
    assert!(model.binding_cm(&h, &state).is_err());
}

#[test]
fn test_low_n_sternheimer_hydrogen_2p_exact_scalar_and_tensor() {
    let h = AlkaliAtom::new_with_cache(load_atom("1H").unwrap(), None).unwrap();
    let p1 = h.polarizability(2, 1, 0.5, None, 0.0);
    let p3 = h.polarizability(2, 1, 1.5, None, 0.0);
    assert_eq!(p1.method, "sternheimer_rpa_continuum_hydrogenic_excited");
    assert_eq!(p3.method, "sternheimer_rpa_continuum_hydrogenic_excited");
    // Exact reduced-mass nonrelativistic hydrogen 2p static polarizabilities (excluding degenerate 2s):
    // alpha_0(2p) = 176 * (m_e/mu)^3 a0^3, alpha_2(2p3/2) = -20 * (m_e/mu)^3 a0^3.
    let mu_scale = HA_TO_CM / h.data.hartree_mu_cm();
    let s3 = mu_scale.powi(3);
    assert!(
        (p1.alpha_scalar_au - 176.0 * s3).abs() < 1.0e-5,
        "1H 2P1/2 alpha_0={:.8} != {:.8}",
        p1.alpha_scalar_au,
        176.0 * s3
    );
    assert!(
        (p3.alpha_scalar_au - 176.0 * s3).abs() < 1.0e-5,
        "1H 2P3/2 alpha_0={:.8} != {:.8}",
        p3.alpha_scalar_au,
        176.0 * s3
    );
    assert!(
        (p3.alpha_tensor_au - (-20.0 * s3)).abs() < 1.0e-5,
        "1H 2P3/2 alpha_2={:.8} != {:.8}",
        p3.alpha_tensor_au,
        -20.0 * s3
    );
    assert_eq!(p1.alpha_tensor_au, 0.0);
    assert_eq!(p3.alpha_vector_au, 0.0);

    // Dynamic 1H 2P3/2 at omega = 0.05 au: verify reduced-mass continuum spectral Sternheimer
    // matches exact complete FE-DVR bound + discretized-continuum sum for scalar, vector, tensor.
    let omega = 0.05_f64;
    let omega_mu = omega * mu_scale;
    let st = h.low_n_dynamic_pol_full_au(2, 1, 1.5, omega, 0.0).unwrap();
    let (a0_st, a1_st, a2_st) = (st.alpha_scalar, st.alpha_vector, st.alpha_tensor);
    let (ev0, v0) = &h.low_spec[&(1, -2)];
    let e0 = ev0[0];
    let psi0 = crate::linalg::mat_col_as_slice(v0, 0);
    let zero_dv = vec![0.0; h.grid.n()];
    let (mut a0_ref, mut a1_ref, mut a2_ref) = (0.0, 0.0, 0.0);
    for (lp, jp) in [(0usize, 0.5f64), (2, 1.5), (2, 2.5)] {
        let kap = kappa_for(lp, jp);
        let (ev_p, v_p) = &h.low_spec[&(lp, kap)];
        let d_vec = apply_rpa_dipole_to_vec(
            lp,
            jp,
            1,
            1.5,
            psi0,
            &h.grid,
            &h.g_k,
            &h.core.orbitals,
            &zero_dv,
            &[],
        );
        let proj = crate::linalg::matvec_tr(v_p, &d_vec);
        let w1 = vector_polarizability_weight(1.5, jp);
        let w2 = tensor_polarizability_weight(1.5, jp);
        for (m, &em) in ev_p.iter().enumerate() {
            let de = em - e0;
            let d2 = proj[m] * proj[m];
            let denom = de * de - omega_mu * omega_mu;
            a0_ref += (2.0 / 12.0) * de * d2 / denom;
            a1_ref += w1 * omega_mu * d2 / denom;
            a2_ref += w2 * de * d2 / denom;
        }
    }
    a0_ref *= s3;
    a1_ref *= s3;
    a2_ref *= s3;
    assert!((a0_st - a0_ref).abs() < 5.0e-3, "scalar {a0_st} vs {a0_ref}");
    assert!((a1_st - a1_ref).abs() < 5.0e-3, "vector {a1_st} vs {a1_ref}");
    assert!((a2_st - a2_ref).abs() < 5.0e-3, "tensor {a2_st} vs {a2_ref}");

    // Low-frequency limit (wavelength = 1e10 nm, omega ~ 4.56e-9 au): degenerate 2S-2P
    // subspace must separate cleanly so scalar/tensor converge smoothly to 176*(m_e/mu)^3 / -20*(m_e/mu)^3
    // while retaining the exact -w1 * |<2S1/2 || d || 2P3/2>|^2 * (m_e/mu)^2 / omega vector term.
    let low_f = h.polarizability(2, 1, 1.5, None, 1.0e10);
    assert_eq!(low_f.method, "sternheimer_rpa_continuum_hydrogenic_excited");
    assert_eq!(low_f.methods, vec![Method::SternheimerRpa]);
    assert!(
        (low_f.alpha_scalar_au - 176.0 * s3).abs() < 1.0e-5,
        "1H 2P3/2 low-omega scalar={:.8} != {:.8}",
        low_f.alpha_scalar_au,
        176.0 * s3
    );
    assert!(
        (low_f.alpha_tensor_au - (-20.0 * s3)).abs() < 1.0e-5,
        "1H 2P3/2 low-omega tensor={:.8} != {:.8}",
        low_f.alpha_tensor_au,
        -20.0 * s3
    );
    let d_2s_2p3 = h.reduced_e1(2, 0, 0.5, 2, 1, 1.5);
    let expected_vec =
        -vector_polarizability_weight(1.5, 0.5) * d_2s_2p3 * d_2s_2p3 * (mu_scale * mu_scale)
            / low_f.omega_au;
    assert!(
        (low_f.alpha_vector_au - expected_vec).abs() / expected_vec.abs() < 1.0e-8,
        "1H 2P3/2 low-omega vector={:.6e} vs exact {:.6e}",
        low_f.alpha_vector_au,
        expected_vec
    );

    // Continuity regression across 875.2 -> 875.3 nm (no physical resonance): zero solver-switch jump.
    let p_875_2 = h.polarizability(2, 1, 1.5, None, 875.2);
    let p_875_3 = h.polarizability(2, 1, 1.5, None, 875.3);
    assert_eq!(p_875_2.method, "sternheimer_rpa_continuum_hydrogenic_excited");
    assert_eq!(p_875_3.method, "sternheimer_rpa_continuum_hydrogenic_excited");
    assert!(
        (p_875_2.alpha_scalar_au - p_875_3.alpha_scalar_au).abs() < 0.5,
        "nonphysical discontinuity between 875.2 nm ({}) and 875.3 nm ({})",
        p_875_2.alpha_scalar_au,
        p_875_3.alpha_scalar_au
    );

    // 1H 1S1/2 real-frequency vs imaginary-frequency analytic continuation identity:
    // (alpha(w) - alpha(0)) / w^2 == (alpha(0) - alpha(i w)) / w^2 as w -> 0.
    let eps_w = 1.0e-3_f64;
    let a0_s = h.ground_dynamic_pol_au(0.0, 0.0).0;
    let a_real_w = h.ground_dynamic_pol_au(eps_w, 0.0).0;
    let a_imag_w = h.ground_imag_pol_au(eps_w).0;
    let c2_real = (a_real_w - a0_s) / (eps_w * eps_w);
    let c2_imag = (a0_s - a_imag_w) / (eps_w * eps_w);
    assert!(
        (c2_real - c2_imag).abs() / c2_real.abs() < 1.0e-4,
        "1H real/imag analytic continuation mismatch: c2_real={c2_real:.8} vs c2_imag={c2_imag:.8}"
    );

    // 1H 1S1/2 at 105 nm (between Lyman-alpha and Lyman-beta) must retain continuum Sternheimer
    // and return the physical positive polarizability (never Rydberg -1/omega^2 negative sign).
    let p_105 = h.polarizability(1, 0, 0.5, None, 105.0);
    assert_eq!(p_105.method, "sternheimer_rpa_continuum");
    assert!(
        p_105.alpha_scalar_au > 0.0,
        "1H 1S1/2 @105nm must be positive (continuum), got {}",
        p_105.alpha_scalar_au
    );

    // 1H 2P3/2 across the reduced-mass H-alpha (2P3/2-3D5/2) resonance at 656.4696 nm:
    // blue side (656.3 nm, omega > gap) must be negative; red side (656.6 nm, omega < gap) positive.
    let ha_blue = h.polarizability(2, 1, 1.5, None, 656.3);
    let ha_red = h.polarizability(2, 1, 1.5, None, 656.6);
    assert!(
        ha_blue.alpha_scalar_au < -1.0e4,
        "1H 2P3/2 @656.3nm (blue of H-alpha) must be strongly negative, got {}",
        ha_blue.alpha_scalar_au
    );
    assert!(
        ha_red.alpha_scalar_au > 1.0e4,
        "1H 2P3/2 @656.6nm (red of H-alpha) must be strongly positive, got {}",
        ha_red.alpha_scalar_au
    );

    // 1H 1S1/2 at 96 nm: ground_dynamic_pol_au and polarizability() stay consistent (never 0.0).
    let w_96 = wavelength_nm_to_omega_au(96.0);
    let p_96 = h.polarizability(1, 0, 0.5, None, 96.0);
    let (g_96, _) = h.ground_dynamic_pol_au(w_96, 0.0);
    assert!(
        (g_96 - p_96.alpha_scalar_au).abs() < 1.0e-10 && g_96 < -5.0,
        "1H 1S1/2 @96nm ground_dynamic_pol_au={g_96} vs polarizability={}",
        p_96.alpha_scalar_au
    );

    // Bare Z >= 2 ion (4He+) uses ZORA (real 2S1/2-2P3/2 fine-structure splitting), NOT
    // nonrelativistic Coulomb degeneracy:
    // 1) ground 1S1/2 is tagged ZORA with unquantified model discrepancy (not 1e-9 hydrogen);
    // 2) static 2P1/2 rejects ZORA's spurious O(alpha^4) split of the Dirac-degenerate 2S1/2 pair;
    // 3) static 2P3/2 reproduces the physical Dirac 2S1/2-2P3/2 fine-structure response (~ -56336 a.u.)
    //    with ModelDiscrepancyUnquantified (never claiming exact 1e-4 hydrogenic cavity bounds).
    let he_plus =
        AlkaliAtom::new_with_cache(AtomData::ab_initio(2, 4.002_603_254, 1).unwrap(), None)
            .unwrap();
    assert!(!he_plus.uses_nonrel_coulomb());
    let he_1s = he_plus.polarizability(1, 0, 0.5, None, 0.0);
    assert_eq!(he_1s.method, "sternheimer_rpa_continuum_zora");
    assert_eq!(
        crate::uncertainty::polarizability_unc(1, &he_1s)
            .components
            .as_ref()
            .unwrap()
            .model_discrepancy_status,
        crate::uncertainty::ModelDiscrepancyStatus::ModelDiscrepancyUnquantified
    );
    let he_2p1_static = he_plus.polarizability(2, 1, 0.5, None, 0.0);
    assert_eq!(he_2p1_static.method, "sternheimer_rpa_continuum_zora_excited");
    let he_2p1_unc = crate::uncertainty::polarizability_unc(2, &he_2p1_static);
    assert_eq!(he_2p1_unc.alpha_core_au_unc, 0.0);
    assert_eq!(
        he_2p1_unc.components.as_ref().unwrap().model_discrepancy_status,
        crate::uncertainty::ModelDiscrepancyStatus::ModelDiscrepancyUnquantified
    );
    assert!(
        he_2p1_static.alpha_scalar_au > 5.0 && he_2p1_static.alpha_scalar_au < 20.0,
        "He+ 2P1/2 static should omit Dirac-degenerate 2S1/2 pole (~11 a0^3), got {}",
        he_2p1_static.alpha_scalar_au
    );
    let he_2p3_static = he_plus.polarizability(2, 1, 1.5, None, 0.0);
    assert_eq!(he_2p3_static.method, "sternheimer_rpa_continuum_zora_excited");
    assert!(
        (he_2p3_static.alpha_scalar_au - (-56_336.5)).abs() / 56_336.5 < 2.0e-3,
        "He+ 2P3/2 static scalar={} vs exact Dirac ~ -56336.5",
        he_2p3_static.alpha_scalar_au
    );
    let he_2p3_unc = crate::uncertainty::polarizability_unc(2, &he_2p3_static);
    assert_eq!(he_2p3_unc.alpha_core_au_unc, 0.0);
    assert_eq!(
        he_2p3_unc.components.as_ref().unwrap().model_discrepancy_status,
        crate::uncertainty::ModelDiscrepancyStatus::ModelDiscrepancyUnquantified
    );
    let he_st = he_plus.low_n_dynamic_pol_full_au(2, 1, 1.5, 0.05, 0.0).unwrap();
    let (he_a0, he_a1) = (he_st.alpha_scalar, he_st.alpha_vector);
    assert!(he_a0.is_finite() && he_a1.is_finite());

    // 1H 3D5/2 static: outer FE-DVR extension resolves the dipole-weighted 3D tail to < 1e-14 so
    // static scalar and tensor match exact reduced-mass analytic 1863*(m_e/mu)^3 and -486*(m_e/mu)^3
    // to < 1e-5, and dynamic response across the 1107.953 nm tune-out zero matches exact reduced-mass
    // Coulomb-Sturmian Green's-function values (including sign flip and cancellation-aware sigma).
    let d3 = h.polarizability(3, 2, 2.5, None, 0.0);
    assert_eq!(d3.method, "sternheimer_rpa_continuum_hydrogenic_excited");
    assert!(
        (d3.alpha_scalar_au - 1863.0 * s3).abs() < 1.0e-4,
        "1H 3D5/2 static scalar={:.8} != {:.8}",
        d3.alpha_scalar_au,
        1863.0 * s3
    );
    assert!(
        (d3.alpha_tensor_au - (-486.0 * s3)).abs() < 1.0e-4,
        "1H 3D5/2 static tensor={:.8} != {:.8}",
        d3.alpha_tensor_au,
        -486.0 * s3
    );
    let d3_1100 = h.polarizability(3, 2, 2.5, None, 1100.0);
    assert!(
        (d3_1100.alpha_scalar_au - 1_734.557_482_7).abs() < 5.0e-3,
        "1H 3D5/2 @1100nm={} vs exact Coulomb-Sturmian 1734.5574827",
        d3_1100.alpha_scalar_au
    );
    let d3_zero_lo = h.polarizability(3, 2, 2.5, None, 1_107.948_014_814_951_6);
    let d3_zero = h.polarizability(3, 2, 2.5, None, 1_107.953_014_814_951_8);
    let d3_zero_hi = h.polarizability(3, 2, 2.5, None, 1_107.958_014_814_951_9);
    assert!(
        (d3_zero_lo.alpha_scalar_au - 0.481_325_8).abs() < 1.0e-3,
        "1H 3D5/2 blue of 1107.953nm zero={} vs exact +0.4813258",
        d3_zero_lo.alpha_scalar_au
    );
    assert!(
        d3_zero.alpha_scalar_au.abs() < 1.0e-3,
        "1H 3D5/2 at 1107.953nm zero={} should vanish",
        d3_zero.alpha_scalar_au
    );
    assert!(
        (d3_zero_hi.alpha_scalar_au - (-0.481_000_3)).abs() < 1.0e-3,
        "1H 3D5/2 red of 1107.953nm zero={} vs exact -0.4810003",
        d3_zero_hi.alpha_scalar_au
    );
    let unc_zero = crate::uncertainty::polarizability_unc(3, &d3_zero);
    assert!(
        unc_zero.alpha_scalar_au_unc > 0.05 && unc_zero.alpha_core_au_unc == 0.0,
        "cancellation-aware sigma at 1107.953nm zero must reflect cancelling channels, got {:?}",
        unc_zero
    );
    // JSON serialization round-trip must preserve cancellation_scale_au and min_pole_detuning_au
    // so recomputing uncertainty from a persisted PolarizabilityResult is lossless.
    let d3_zero_rt: PolarizabilityResult =
        serde_json::from_str(&serde_json::to_string(&d3_zero).unwrap()).unwrap();
    assert_eq!(d3_zero_rt.cancellation_scale_au, d3_zero.cancellation_scale_au);
    assert_eq!(d3_zero_rt.min_pole_detuning_au, d3_zero.min_pole_detuning_au);
    let unc_zero_rt = crate::uncertainty::polarizability_unc(3, &d3_zero_rt);
    assert!(
        (unc_zero_rt.alpha_scalar_au_unc - unc_zero.alpha_scalar_au_unc).abs()
            <= 1.0e-14 * unc_zero.alpha_scalar_au_unc.max(1.0)
    );
    assert!((unc_zero_rt.rel_unc - unc_zero.rel_unc).abs() <= 1.0e-14 * unc_zero.rel_unc.max(1.0));
    let unc_d3 = crate::uncertainty::polarizability_unc(3, &d3);
    assert_eq!(
        unc_d3.components.as_ref().unwrap().model_discrepancy_status,
        crate::uncertainty::ModelDiscrepancyStatus::NumericalPlusInput
    );

    // 1H 2P3/2 across reduced-mass Balmer resonances H-beta (486.2683 nm), H-gamma (434.168 nm,
    // 5S/5D turning point ~50 a0), and H-delta (410.289 nm, 6S/6D turning point ~72 a0 > r_max):
    // exact Bloch-Whittaker boundary matching resolves every Rydberg pole without box distortion.
    for (label, wl_blue, wl_red) in [
        ("H-beta (n=4)", 486.26, 486.30),
        ("H-gamma (n=5)", 434.15, 434.20),
        ("H-delta (n=6)", 410.28, 410.30),
    ] {
        let p_blue = h.polarizability(2, 1, 1.5, None, wl_blue);
        let p_red = h.polarizability(2, 1, 1.5, None, wl_red);
        assert_eq!(p_blue.method, "sternheimer_rpa_continuum_hydrogenic_excited");
        assert_eq!(p_red.method, "sternheimer_rpa_continuum_hydrogenic_excited");
        assert!(
            p_blue.alpha_scalar_au < 0.0,
            "1H 2P3/2 @{wl_blue}nm blue of {label} must be negative, got {}",
            p_blue.alpha_scalar_au
        );
        assert!(
            p_red.alpha_scalar_au > 0.0,
            "1H 2P3/2 @{wl_red}nm red of {label} must be positive, got {}",
            p_red.alpha_scalar_au
        );
    }

    // Exact undamped resonance poles across strong (H-alpha), weaker (H-gamma, H-delta), and
    // high-n Rydberg (n = 60, 65, 70) Balmer transitions must signal an unresolved pole (`INFINITY`
    // + `sternheimer_rpa_unresolved_pole`) independently of both line strength and `n`, while
    // micro-detuned wavelengths on either side retain the opposite-sign divergence (> 1e12).
    let e_2p_red = h.level(2, 1, 1.5).energy_au;
    let h_delta_exact_nm =
        omega_au_to_wavelength_nm((h.level(6, 2, 2.5).energy_au - e_2p_red).abs());
    let r_h_cm = h.data.r_mu_cm.value;
    for (label, wl_pole) in [
        ("H-alpha (n=3)", 656.469_606_333_075_3),
        ("H-gamma (n=5)", 434.173_020_061_557_8),
        ("H-delta (n=6)", h_delta_exact_nm),
        ("2P-60D", 1.0e7 / (r_h_cm * (0.25 - 1.0 / (60.0 * 60.0)))),
        ("2P-65D", 1.0e7 / (r_h_cm * (0.25 - 1.0 / (65.0 * 65.0)))),
        ("2P-70D", 1.0e7 / (r_h_cm * (0.25 - 1.0 / (70.0 * 70.0)))),
    ] {
        let p_pole = h.polarizability(2, 1, 1.5, None, wl_pole);
        assert_eq!(p_pole.method, "sternheimer_rpa_unresolved_pole", "{label}");
        assert!(
            p_pole.alpha_scalar_au.is_infinite(),
            "exact {label} pole @{wl_pole}nm must be flagged infinite, got {}",
            p_pole.alpha_scalar_au
        );
        assert!(p_pole.check_finite().is_err());
        let u_pole = crate::uncertainty::polarizability_unc(2, &p_pole);
        assert_eq!(u_pole.alpha_core_au_unc, 0.0);
        assert!(u_pole.alpha_scalar_au_unc.is_nan() && u_pole.rel_unc.is_nan());
    }
    let ha_micro_blue = h.polarizability(2, 1, 1.5, None, 656.469_606_33);
    let ha_micro_red = h.polarizability(2, 1, 1.5, None, 656.469_606_34);
    assert!(
        ha_micro_blue.alpha_scalar_au < -1.0e12,
        "micro-blue H-alpha must diverge negatively, got {}",
        ha_micro_blue.alpha_scalar_au
    );
    assert!(
        ha_micro_red.alpha_scalar_au > 1.0e12,
        "micro-red H-alpha must diverge positively, got {}",
        ha_micro_red.alpha_scalar_au
    );
    // Near-pole uncertainty must propagate the inverse-power detuning estimate rather than
    // reporting a flat 1e-4 relative bound, and must survive JSON round-trip intact.
    let unc_micro_blue = crate::uncertainty::polarizability_unc(2, &ha_micro_blue);
    assert!(
        ha_micro_blue.min_pole_detuning_au.is_some_and(|d| d > 0.0 && d < 1.0e-12),
        "expected sub-1e-12 Ha detuning at 656.46960633nm, got {:?}",
        ha_micro_blue.min_pole_detuning_au
    );
    assert!(
        unc_micro_blue.rel_unc > 0.01,
        "near-pole rel_unc must exceed actual ~0.36% discrepancy, got {:?}",
        unc_micro_blue
    );
    assert_eq!(
        unc_micro_blue.components.as_ref().unwrap().pole_proximity,
        Some(crate::uncertainty::PoleProximityStatus::UnresolvedNearPole)
    );
    assert!(unc_micro_blue.caveat.is_some());
    let ha_micro_rt: PolarizabilityResult =
        serde_json::from_str(&serde_json::to_string(&ha_micro_blue).unwrap()).unwrap();
    let unc_micro_rt = crate::uncertainty::polarizability_unc(2, &ha_micro_rt);
    assert!(
        (unc_micro_rt.alpha_scalar_au_unc - unc_micro_blue.alpha_scalar_au_unc).abs()
            <= 1.0e-14 * unc_micro_blue.alpha_scalar_au_unc.max(1.0)
    );
    assert_eq!(
        unc_micro_rt.components.as_ref().unwrap().pole_proximity,
        Some(crate::uncertainty::PoleProximityStatus::UnresolvedNearPole)
    );
    let ha_off = h.polarizability(2, 1, 1.5, None, 656.47);
    let unc_off = crate::uncertainty::polarizability_unc(2, &ha_off);
    assert!(
        unc_off.rel_unc <= 2.0e-4,
        "off-resonance 656.47nm should stay at ~1e-4 baseline, got {:?}",
        unc_off
    );
    assert_eq!(unc_off.components.as_ref().unwrap().pole_proximity, None);
    // Verify physical-Hartree chain-rule scaling (`mu_scale^4` for excited 1H) by comparing
    // `pole_sensitivity_au_per_ha` against a physical-frequency finite difference near H-alpha
    // (where the `+omega` resonant pole dominates over `-omega`).
    let dw_phys = 1.0e-11;
    let ha_off_p =
        h.polarizability(2, 1, 1.5, None, omega_au_to_wavelength_nm(ha_off.omega_au + dw_phys));
    let ha_off_m =
        h.polarizability(2, 1, 1.5, None, omega_au_to_wavelength_nm(ha_off.omega_au - dw_phys));
    let fd_sens = ((ha_off_p.alpha_scalar_au - ha_off_m.alpha_scalar_au) / (2.0 * dw_phys)).abs();
    let an_sens = ha_off.pole_sensitivity_au_per_ha.unwrap();
    assert!(
        (an_sens - fd_sens).abs() <= 1.0e-4 * fd_sens,
        "excited 1H pole_sensitivity_au_per_ha ({an_sens:.8e}) must match physical-frequency fd ({fd_sens:.8e}) with mu_scale^4"
    );
    // Verify coherent shared initial-state energy derivative `d alpha / d E_0 == sum_ch d alpha_ch / d E_0`
    // against a simultaneous initial-state energy perturbation `de_hfs_au = +-1e-9` across both P channels.
    let de0_fd = 1.0e-9;
    let p1s_0 = h.low_n_dynamic_pol_full_au(1, 0, 0.5, 0.05, 0.0).unwrap();
    let p1s_p = h.low_n_dynamic_pol_full_au(1, 0, 0.5, 0.05, de0_fd).unwrap();
    let p1s_m = h.low_n_dynamic_pol_full_au(1, 0, 0.5, 0.05, -de0_fd).unwrap();
    let fd_de0 = (p1s_p.alpha_scalar - p1s_m.alpha_scalar) / (2.0 * de0_fd);
    let an_de0 = p1s_0.pole_sensitivity_au_per_ha.unwrap();
    assert!(
        (an_de0 - fd_de0).abs() <= 1.0e-5 * fd_de0,
        "shared d alpha / d E_0 ({an_de0:.8e}) must match simultaneous initial-energy fd ({fd_de0:.8e})"
    );

    // Exact ground-state 1H 1S Lyman poles (infinite-mass Hartree scale matching `1S` Sternheimer)
    // must likewise be flagged unresolved across both low-n and high-n Rydberg lines (n = 2..70).
    for n_ly in [2usize, 5, 10, 30, 60, 70] {
        let wl_ly = omega_au_to_wavelength_nm(0.5 * (1.0 - 1.0 / ((n_ly * n_ly) as f64)));
        let p_ly = h.polarizability(1, 0, 0.5, None, wl_ly);
        assert_eq!(
            p_ly.method, "sternheimer_rpa_unresolved_pole",
            "1H 1S->{n_ly}P @{wl_ly}nm must be rejected as exact pole, got alpha={} det={:?}",
            p_ly.alpha_scalar_au, p_ly.min_pole_detuning_au
        );
        assert!(p_ly.alpha_scalar_au.is_infinite() && p_ly.check_finite().is_err());
    }
    // Near a tune-out zero (`|alpha| < 1e-12`), relative uncertainty must preserve `abs_unc / |alpha|`
    // instead of capping at 1.0, and an exact floating-point zero must report `INFINITY`.
    let wl_near_zero = omega_au_to_wavelength_nm(0.429_537_652_167_904_5);
    let h1s_near_zero = h.polarizability(1, 0, 0.5, None, wl_near_zero);
    assert!(
        h1s_near_zero.alpha_scalar_au.abs() < 1.0e-12,
        "expected near-zero alpha, got {}",
        h1s_near_zero.alpha_scalar_au
    );
    let u_h1s_nz = crate::uncertainty::polarizability_unc(1, &h1s_near_zero);
    assert!(
        u_h1s_nz.rel_unc > 1.0e4 && u_h1s_nz.rel_unc.is_finite(),
        "near-zero 1H 1S rel_unc must not cap at 1.0, got {:?}",
        u_h1s_nz
    );
    let mut h1s_exact_zero = h1s_near_zero;
    h1s_exact_zero.alpha_scalar_au = 0.0;
    let u_h1s_ez = crate::uncertainty::polarizability_unc(1, &h1s_exact_zero);
    assert!(u_h1s_ez.rel_unc.is_infinite() && u_h1s_ez.alpha_scalar_au_unc > 0.0);

    // Same-channel radial cancellation near high-n Rydberg states (`1H 1S @ 91.15142049518926 nm`,
    // between 60P and 61P): exact resolvent L^2 energy derivative `pole_sensitivity_au_per_ha`
    // must match finite-difference `|d alpha / d omega|` and bound the 1e-12 Ha shift (~6.12e-6).
    let wl_ryd_zero = 91.151_420_495_189_26;
    let h1s_rz = h.polarizability(1, 0, 0.5, None, wl_ryd_zero);
    let u_rz = crate::uncertainty::polarizability_unc(1, &h1s_rz);
    let dw = 1.0e-12;
    let wl_shift = omega_au_to_wavelength_nm(h1s_rz.omega_au + dw);
    let h1s_rz_p = h.polarizability(1, 0, 0.5, None, wl_shift);
    let fd_shift = (h1s_rz_p.alpha_scalar_au - h1s_rz.alpha_scalar_au).abs();
    assert!(
        u_rz.alpha_scalar_au_unc >= 0.95 * fd_shift,
        "same-channel cancellation sigma ({:.3e}) must bound 1e-12 Ha shift ({:.3e}); sens={:?}",
        u_rz.alpha_scalar_au_unc,
        fd_shift,
        h1s_rz.pole_sensitivity_au_per_ha
    );
    let h1s_rz_rt: PolarizabilityResult =
        serde_json::from_str(&serde_json::to_string(&h1s_rz).unwrap()).unwrap();
    let u_rz_rt = crate::uncertainty::polarizability_unc(1, &h1s_rz_rt);
    assert!(
        (u_rz_rt.alpha_scalar_au_unc - u_rz.alpha_scalar_au_unc).abs()
            <= 1.0e-14 * u_rz.alpha_scalar_au_unc.max(1.0)
    );

    // Near-threshold Rydberg accumulation band (`nu >= 70`, e0 + |omega| >= -1e-4 * z^2) and
    // photoionization continuum must be reported explicitly as unresolved (`NaN`), never falling
    // back to truncated `sum_rule_subtracted_rydberg` (`-11.99`) with a discontinuity or missed 71P pole,
    // and `polarizability_unc` must report zero core uncertainty + NaN (never Patenotte 0.6%).
    let w_71p_nm = omega_au_to_wavelength_nm(0.5 * (1.0 - 1.0 / (71.0 * 71.0)));
    for wl_thr in [91.144_933_945, w_71p_nm, 80.0] {
        let p_thr = h.polarizability(1, 0, 0.5, None, wl_thr);
        assert_eq!(p_thr.method, "sternheimer_rpa_unresolved_threshold");
        assert!(
            p_thr.alpha_scalar_au.is_nan(),
            "near-threshold/continuum @{wl_thr}nm must return NaN, got {}",
            p_thr.alpha_scalar_au
        );
        assert!(p_thr.check_finite().is_err());
        let u_thr = crate::uncertainty::polarizability_unc(1, &p_thr);
        assert_eq!(u_thr.alpha_core_au_unc, 0.0);
        assert!(u_thr.alpha_scalar_au_unc.is_nan() && u_thr.rel_unc.is_nan());
        assert_eq!(
            u_thr.components.as_ref().unwrap().model_discrepancy_status,
            crate::uncertainty::ModelDiscrepancyStatus::ModelDiscrepancyUnquantified
        );
    }

    // Problem-file `SolveTask::Polarizability` must reject unresolved wavelengths cleanly instead
    // of emitting JSON nulls with a successful task result.
    #[cfg(feature = "dcb")]
    for wl_bad in [300.0, 434.173_020_061_557_8] {
        let problem: crate::solve::SolveProblem = serde_json::from_value(serde_json::json!({
            "mode": "spectrum_free",
            "species": {
                "1H": { "z": 1, "mass_amu": h.data.mass_amu.value, "charge": 0 }
            },
            "tasks": [{
                "kind": "polarizability",
                "id": "h2p_bad",
                "species": "1H",
                "n": 2, "l": 1, "j": 1.5,
                "wavelength_nm": wl_bad
            }]
        }))
        .unwrap();
        assert!(
            crate::solve::execute_solve_problem(&problem).is_err(),
            "SolveTask::Polarizability must error on unresolved 1H 2P3/2 @{wl_bad} nm"
        );
    }

    // Signed negative frequencies on `ground_dynamic_pol_full_au`:
    // 1) exact parity: alpha_0(-w) = +alpha_0(w), alpha_1(-w) = -alpha_1(w);
    // 2) large negative frequency (`|w| > |E_0|`) returns unresolved NaN immediately (never calling
    //    bound-state Numerov with positive energy `e0 - w > 0`).
    let (a0_pos, a1_pos, ac_pos) = h.ground_dynamic_pol_full_au(0.05, 0.0);
    let (a0_neg, a1_neg, ac_neg) = h.ground_dynamic_pol_full_au(-0.05, 0.0);
    assert!((a0_pos - a0_neg).abs() < 1.0e-12);
    assert!((a1_pos + a1_neg).abs() < 1.0e-12);
    assert!((ac_pos - ac_neg).abs() < 1.0e-12);
    let (a0_over, a1_over, _) = h.ground_dynamic_pol_full_au(-0.6, 0.0);
    assert!(a0_over.is_nan() && a1_over.is_nan());

    // Tweezer & radial-profile APIs must propagate unresolved polarizability explicitly rather
    // than classifying NaN as a physical "repulsive" trap.
    let tw_unres = h.ponderomotive_polarizability(
        2,
        1,
        1.5,
        1.5,
        300.0,
        1.0,
        TweezerBeam::Gaussian,
        Some(5.0),
    );
    assert_eq!(tw_unres.trap_character, "unresolved");
    assert!(tw_unres.point_dipole_alpha_au.is_nan() && tw_unres.alpha_eff_center_au.is_nan());
    assert!(tw_unres.shift_center_mhz.is_none() && tw_unres.trap_depth_mhz.is_none());
    let tw_unc = crate::uncertainty::tweezer_pol_unc(&tw_unres);
    assert!(tw_unc.rel_unc.is_nan() && tw_unc.alpha_eff_center_au_unc.is_nan());
    let prof_unres = h.ponderomotive_radial_profile(
        2,
        1,
        1.5,
        1.5,
        300.0,
        1.0,
        TweezerBeam::Gaussian,
        5.0,
        &[0.0, 0.5],
    );
    assert_eq!(prof_unres.len(), 2);
    assert!(prof_unres.iter().all(|&(_, u_pt, u_p)| u_pt.is_nan() && u_p.is_nan()));
}

#[test]
fn test_low_n_sternheimer_pauli_blocking_and_f_channel_regularization() {
    // 23Na 3P3/2 has occupied 1s/2s core shells (Pauli blocking in S1/2 channel) and nonzero
    // scalar, vector, and tensor responses. Use a compact grid so the test runs in < 0.2 s.
    let data = load_atom("23Na").unwrap();
    let edges = FeDvr::graded_edges(45.0, 8, 6, 0.005, 5.0, 1.4);
    let grid = FeDvr::new(edges, 7, true);
    let g_k = grid.build_poisson_kernels(6);
    let core = load_or_solve_core_znet(11, 1, &grid, &g_k, None).unwrap();
    let mut na = AlkaliAtom {
        data,
        grid,
        g_k,
        core,
        rho_by_lj: BTreeMap::new(),
        low_spec: BTreeMap::new(),
        h_by_lj: BTreeMap::new(),
        h_df_by_lj: BTreeMap::new(),
        rho_dfcp_by_lj: BTreeMap::new(),
        f_spec: CachedFChannels::default(),
        calibrate_brueckner: true,
        cache_dir: None,
    };
    na.calibrate_low_channels();

    // Verify Pauli-blocking sign on all three multipoles (scalar, vector, tensor) by comparing
    // Sternheimer (core projected out + explicit delta_alpha_vc) against keeping bare core poles
    // at Delta = e_c - e_0 inside the unprojected spectral sum (with zero RPA screening so the
    // independent-particle Slater-determinant cancellation is exact).
    let omega = 0.03_f64;
    let zero_dv = vec![0.0; na.grid.n()];
    let na_st =
        na.low_n_dynamic_pol_full_with_rpa(3, 1, 1.5, omega, 0.0, 0.0, &zero_dv, &[]).unwrap();
    let (a0_st, a1_st, a2_st) = (na_st.alpha_scalar, na_st.alpha_vector, na_st.alpha_tensor);
    let mass_scale = HA_TO_CM / na.data.hartree_mu_cm();
    let omega_mu = omega * mass_scale;
    let (ev0, v0) = &na.low_spec[&(1, -2)];
    let e0 = ev0[1]; // 3P3/2 (index n - l - 1 = 1)
    let psi0 = crate::linalg::mat_col_as_slice(v0, 1);
    let (mut a0_full, mut a1_full, mut a2_full) = (0.0, 0.0, 0.0);
    for (lp, jp) in [(0usize, 0.5f64), (2, 1.5), (2, 2.5)] {
        let kap = kappa_for(lp, jp);
        let (ev_p, v_p) = &na.low_spec[&(lp, kap)];
        let d_vec = apply_rpa_dipole_to_vec(
            lp,
            jp,
            1,
            1.5,
            psi0,
            &na.grid,
            &na.g_k,
            &na.core.orbitals,
            &zero_dv,
            &[],
        );
        let proj = crate::linalg::matvec_tr(v_p, &d_vec);
        let w1 = vector_polarizability_weight(1.5, jp);
        let w2 = tensor_polarizability_weight(1.5, jp);
        for (m, &em) in ev_p.iter().enumerate() {
            let de = em - e0;
            let d2 = proj[m] * proj[m];
            let denom = de * de - omega_mu * omega_mu;
            a0_full += (2.0 / 12.0) * de * d2 / denom;
            a1_full += w1 * omega_mu * d2 / denom;
            a2_full += w2 * de * d2 / denom;
        }
    }
    // Infinite-domain Bloch-boundary Sternheimer matches the `r_max = 45 a0` Dirichlet Slater
    // determinant sum to ~8e-7 relative (small remaining difference is the finite-box tail beyond 45 a0,
    // orders of magnitude smaller than the Pauli-blocking shift itself).
    assert!((a0_st - a0_full).abs() < 2.0e-3, "Pauli scalar {a0_st} vs {a0_full}");
    assert!((a1_st - a1_full).abs() < 2.0e-3, "Pauli vector {a1_st} vs {a1_full}");
    assert!((a2_st - a2_full).abs() < 2.0e-3, "Pauli tensor {a2_st} vs {a2_full}");

    // Verify regularized r^-6 quadrupole cutoff in v_pol produces clean physical 4F channels
    // (no spurious collapsed negative-energy state) on a cold compact grid for 88Sr+.
    let sr_data = load_atom("88Sr+").unwrap();
    let sr_edges = FeDvr::graded_edges(35.0, 8, 4, 0.005, 5.0, 1.4);
    let sr_grid = FeDvr::new(sr_edges, 7, true);
    let sr_gk = sr_grid.build_poisson_kernels(6);
    let sr_core = load_or_solve_core_znet(38, 2, &sr_grid, &sr_gk, None).unwrap();
    let mut sr = AlkaliAtom {
        data: sr_data,
        grid: sr_grid,
        g_k: sr_gk,
        core: sr_core,
        rho_by_lj: BTreeMap::new(),
        low_spec: BTreeMap::new(),
        h_by_lj: BTreeMap::new(),
        h_df_by_lj: BTreeMap::new(),
        rho_dfcp_by_lj: BTreeMap::new(),
        f_spec: CachedFChannels::default(),
        calibrate_brueckner: true,
        cache_dir: None,
    };
    sr.calibrate_low_channels();
    assert!(sr.f_spec.0.get().is_none(), "f_spec must remain uninitialized before D-state queries");
    let rho_f = 0.75 * rho_seed_for_z(sr.data.atomic_number());
    let hf = sr.build_channel_hamiltonian(3, 2.5, rho_f);
    let e4f = crate::linalg::symmetric_eigenvalues(&hf)[0];
    assert!(e4f > -0.5 && e4f < -0.05, "Sr+ 4F5/2 lowest eigenvalue unphysical: {e4f}");
    let pol_5s = sr.polarizability(5, 0, 0.5, None, 0.0);
    assert!(sr.f_spec.0.get().is_none(), "S-state queries must not initialize f_spec");
    let pol_4d_default = sr.polarizability(4, 2, 2.5, None, 0.0);
    assert!(
        pol_4d_default.methods.contains(&Method::SumOverStates),
        "default 4D5/2 polarizability must use Method::SumOverStates, got {:?}",
        pol_4d_default.methods
    );
    assert!(
        sr.f_spec.0.get().is_none(),
        "default 4D5/2 SumOverStates query must leave f_spec uninitialized"
    );
    assert!(
        sr.sternheimer_polarizability(5, 2, 2.5, None, 0.0).is_none(),
        "higher 5D5/2 state must return None from explicit Sternheimer solver"
    );
    let pol_4d = sr.sternheimer_polarizability(4, 2, 2.5, None, 0.0).unwrap();
    assert!(sr.f_spec.0.get().is_some(), "D-state query must lazily populate f_spec cache");
    assert_eq!(pol_4d.method, "sternheimer_rpa_continuum_excited");
    assert!(
        pol_4d.methods.contains(&Method::StoredCatalog)
            && pol_4d.methods.contains(&Method::DiracBlochQdt)
            && pol_4d.methods.contains(&Method::OneElectronModelPotential)
            && pol_4d.methods.contains(&Method::SternheimerRpa),
        "expected Sr+ 4D5/2 calibration + DFCP f-channel provenance, got {:?}",
        pol_4d.methods
    );
    let unc_4d = crate::uncertainty::polarizability_unc(4, &pol_4d);
    assert_eq!(
        unc_4d.components.as_ref().unwrap().model_discrepancy_status,
        crate::uncertainty::ModelDiscrepancyStatus::ModelDiscrepancyUnquantified
    );
    // Above the near-threshold / photoionization limit (e0 + |omega| >= -1e-4 * z^2), low-n states
    // report an explicit unresolved threshold status instead of falling back to truncated SOS.
    let na_hi_a0 = na.low_n_dynamic_pol_full_au(3, 1, 1.5, 0.15, 0.0).unwrap().alpha_scalar;
    assert!(na_hi_a0.is_nan());
    // Excited-alkali uncertainty near a dynamic tune-out zero (opposing 3P->3S and 3P->3D/4S
    // channels) must scale with `cancellation_scale_au` rather than collapsing to `core_unc`.
    // Also verify uncalibrated channels (without low_n_anchors) do not leak Ritz extrapolation caveats.
    let na_3p_dc = na.polarizability(3, 1, 1.5, None, 0.0);
    let unc_na_dc = crate::uncertainty::polarizability_unc(3, &na_3p_dc);
    assert_eq!(unc_na_dc.components.as_ref().unwrap().pole_proximity, None);
    let na_3p_dyn = na.polarizability(3, 1, 1.5, None, 980.0);
    assert_eq!(na_3p_dyn.method, "sternheimer_rpa_continuum_excited");
    let mut na_3p_zero = na_3p_dyn.clone();
    na_3p_zero.alpha_scalar_au = 0.01;
    na_3p_zero.cancellation_scale_au = 1_000.0;
    let unc_na_zero = crate::uncertainty::polarizability_unc(3, &na_3p_zero);
    assert!(
        unc_na_zero.alpha_scalar_au_unc > 5.0
            && unc_na_zero.alpha_scalar_au_unc > 50.0 * unc_na_zero.alpha_core_au_unc,
        "excited alkali near tune-out zero must reflect cancellation_scale_au (~6.0), got {:?}",
        unc_na_zero
    );
    let na_3p_zero_rt: PolarizabilityResult =
        serde_json::from_str(&serde_json::to_string(&na_3p_zero).unwrap()).unwrap();
    let unc_na_zero_rt = crate::uncertainty::polarizability_unc(3, &na_3p_zero_rt);
    assert!(
        (unc_na_zero_rt.alpha_scalar_au_unc - unc_na_zero.alpha_scalar_au_unc).abs()
            <= 1.0e-14 * unc_na_zero.alpha_scalar_au_unc.max(1.0)
    );
    let na_uv = na.polarizability(3, 1, 1.5, None, 300.0);
    assert_eq!(na_uv.method, "sternheimer_rpa_unresolved_threshold");
    assert!(na_uv.alpha_scalar_au.is_nan());

    // Exact calibrated D1/D2 transition poles must coincide in BOTH forward (3S -> 3P) and reverse
    // (3P -> 3S) directions to < 1e-13 Ha and be rejected as unresolved poles in both directions;
    // slightly detuned wavelengths must match detuning symmetrically and propagate near-pole
    // sensitivity into derived ponderomotive tweezer uncertainties.
    let e_na_3s = na.level(3, 0, 0.5).energy_au;
    let na_d1_nm = omega_au_to_wavelength_nm((na.level(3, 1, 0.5).energy_au - e_na_3s).abs());
    let na_d2_nm = omega_au_to_wavelength_nm((na.level(3, 1, 1.5).energy_au - e_na_3s).abs());
    for (lbl, n_st, l_st, j_st, wl) in [
        ("3S1/2 @ D1", 3usize, 0usize, 0.5f64, na_d1_nm),
        ("3P1/2 @ D1", 3, 1, 0.5, na_d1_nm),
        ("3S1/2 @ D2", 3, 0, 0.5, na_d2_nm),
        ("3P3/2 @ D2", 3, 1, 1.5, na_d2_nm),
    ] {
        let p_res = na.polarizability(n_st, l_st, j_st, None, wl);
        assert_eq!(
            p_res.method, "sternheimer_rpa_unresolved_pole",
            "{lbl} must hit exact calibrated pole, got alpha={} det={:?}",
            p_res.alpha_scalar_au, p_res.min_pole_detuning_au
        );
        assert!(p_res.alpha_scalar_au.is_infinite() && p_res.check_finite().is_err());
    }
    let na_d1_det = na_d1_nm - 1.0e-5;
    let p_3s_near = na.polarizability(3, 0, 0.5, None, na_d1_det);
    let p_3p_near = na.polarizability(3, 1, 0.5, None, na_d1_det);
    let det_fwd = p_3s_near.min_pole_detuning_au.unwrap();
    let det_rev = p_3p_near.min_pole_detuning_au.unwrap();
    assert!(
        (det_fwd - det_rev).abs() <= 1.0e-3 * det_fwd,
        "forward/reverse D1 detuning mismatch: fwd={det_fwd:.6e} vs rev={det_rev:.6e}"
    );
    let tw_near = na.ponderomotive_polarizability(
        3,
        0,
        0.5,
        0.5,
        na_d1_det,
        1.0,
        TweezerBeam::Gaussian,
        None,
    );
    let tw_near_unc = crate::uncertainty::tweezer_pol_unc(&tw_near);
    assert!(
        tw_near_unc.rel_unc > 0.5,
        "near-pole tweezer rel_unc must propagate atomic sensitivity, got {:?}",
        tw_near_unc
    );
    assert_eq!(
        tw_near_unc.pole_proximity,
        Some(crate::uncertainty::PoleProximityStatus::UnresolvedNearPole)
    );
    assert!(tw_near_unc.caveat.is_some());
    let tw_near_rt: TweezerPolarizabilityResult =
        serde_json::from_str(&serde_json::to_string(&tw_near).unwrap()).unwrap();
    let tw_near_rt_unc = crate::uncertainty::tweezer_pol_unc(&tw_near_rt);
    assert!(
        (tw_near_rt_unc.alpha_eff_center_au_unc - tw_near_unc.alpha_eff_center_au_unc).abs()
            <= 1.0e-14 * tw_near_unc.alpha_eff_center_au_unc.max(1.0)
    );
    assert_eq!(tw_near_rt_unc.pole_proximity, tw_near_unc.pole_proximity);
    assert!(
        pol_4d.alpha_scalar_au > 50.0 && pol_4d.alpha_scalar_au < 75.0,
        "Sr+ 4D5/2 alpha_0 out of physical range: {}",
        pol_4d.alpha_scalar_au
    );
    assert!(
        pol_4d.alpha_tensor_au < -30.0 && pol_4d.alpha_tensor_au > -65.0,
        "Sr+ 4D5/2 alpha_2 out of physical range: {}",
        pol_4d.alpha_tensor_au
    );
    assert!(
        pol_4d.alpha_scalar_au < pol_5s.alpha_scalar_au,
        "expected Sr+ 4D5/2 ({}) < 5S1/2 ({})",
        pol_4d.alpha_scalar_au,
        pol_5s.alpha_scalar_au
    );

    // Real-axis and imaginary-axis static polarizabilities must agree on heavy ions with deep
    // occupied p shells (consistent low_spec core-eigenstate Pauli blocking).
    let (sr_real0, _) = sr.ground_dynamic_pol_au(0.0, 0.0);
    let (sr_imag0, _) = sr.ground_imag_pol_au(0.0);
    assert!(
        (sr_real0 - sr_imag0).abs() < 1.0e-4,
        "88Sr+ real vs imag static polarizability mismatch: {sr_real0:.8} vs {sr_imag0:.8}"
    );

    // Calibrated D-F transition poles must match the open-boundary Bloch Hamiltonian (`4D5/2 -> 4F7/2`).
    let sr_df_nm = omega_au_to_wavelength_nm(
        (sr.level(4, 3, 3.5).energy_au - sr.level(4, 2, 2.5).energy_au).abs(),
    );
    let sr_df_pol = sr.sternheimer_polarizability(4, 2, 2.5, None, sr_df_nm).unwrap();
    assert_eq!(
        sr_df_pol.method, "sternheimer_rpa_unresolved_pole",
        "88Sr+ 4D5/2 @ 4F7/2 ({sr_df_nm} nm) must hit exact calibrated F-channel pole, got alpha={} det={:?}",
        sr_df_pol.alpha_scalar_au, sr_df_pol.min_pole_detuning_au
    );
    assert!(sr_df_pol.alpha_scalar_au.is_infinite() && sr_df_pol.check_finite().is_err());

    // Averaged ponderomotive tweezer uncertainty for high-n Rydberg states must not echo the
    // point-dipole-only "need ponderomotive averaging" caveat.
    let tw_ryd =
        na.ponderomotive_polarizability(50, 0, 0.5, 0.5, 1064.0, 1.0, TweezerBeam::Gaussian, None);
    let tw_ryd_unc = crate::uncertainty::tweezer_pol_unc(&tw_ryd);
    assert!(
        tw_ryd_unc.caveat.as_deref().is_none_or(|c| !c.contains("need ponderomotive averaging")),
        "tweezer uncertainty must not echo point-dipole-only caveat, got {:?}",
        tw_ryd_unc.caveat
    );

    // Channel calibration-target energy uncertainties (e.g. extrapolated Ritz F levels) must
    // propagate into `alpha_scalar_au_unc`, `input_unc`, `pole_proximity`, and `caveat` (and
    // survive JSON round-trip).
    let mut pol_extrap = pol_4d.clone();
    pol_extrap.calibration_energy_unc_au = Some(2_500.0);
    pol_extrap.calibration_energy_caveat =
        Some("4F7/2 calibration target: out-of-domain Ritz extrapolation".to_string());
    let u_extrap = crate::uncertainty::polarizability_unc(4, &pol_extrap);
    assert!(u_extrap.alpha_scalar_au_unc >= 2_500.0);
    assert_eq!(u_extrap.components.as_ref().unwrap().input_unc, Some(2_500.0));
    assert_eq!(
        u_extrap.components.as_ref().unwrap().pole_proximity,
        Some(crate::uncertainty::PoleProximityStatus::UnresolvedNearPole)
    );
    assert!(u_extrap.caveat.as_deref().is_some_and(|c| c.contains("4F7/2 calibration target")));
    let pol_extrap_rt: PolarizabilityResult =
        serde_json::from_str(&serde_json::to_string(&pol_extrap).unwrap()).unwrap();
    let u_extrap_rt = crate::uncertainty::polarizability_unc(4, &pol_extrap_rt);
    assert!(
        (u_extrap_rt.alpha_scalar_au_unc - u_extrap.alpha_scalar_au_unc).abs()
            <= 1.0e-14 * u_extrap.alpha_scalar_au_unc
    );
}

#[test]
fn test_calibration_energy_sensitivity_matches_hellmann_feynman_fd() {
    // Verify `calibration_energy_unc_au` matches exact Hellmann-Feynman finite-difference
    // derivatives `d(alpha) / d(e_target)` across:
    //   1. shared-doublet Brueckner channels (`23Na 3S1/2 -> 3P/4P`, including cross-j coupling),
    //   2. single-channel Brueckner + unvisited doublet partner (`23Na 3P1/2 -> 4S, 4D3/2`),
    //   3. DFCP `l = 3` F-channels (`88Sr+ 4D5/2 -> 4F7/2, 5F7/2`),
    // and does NOT spuriously inflate higher radial resonances as a rigid channel shift would.
    let edges = FeDvr::graded_edges(45.0, 8, 6, 0.005, 5.0, 1.4);
    let grid = FeDvr::new(edges, 7, true);
    let g_k = grid.build_poisson_kernels(6);

    let rebuild_atom = |data: AtomData, core: &RelativisticCoreData| -> AlkaliAtom {
        let mut atom = AlkaliAtom {
            data,
            grid: grid.clone(),
            g_k: g_k.clone(),
            core: core.clone(),
            rho_by_lj: BTreeMap::new(),
            low_spec: BTreeMap::new(),
            h_by_lj: BTreeMap::new(),
            h_df_by_lj: BTreeMap::new(),
            rho_dfcp_by_lj: BTreeMap::new(),
            f_spec: CachedFChannels::default(),
            calibrate_brueckner: true,
            cache_dir: None,
        };
        atom.calibrate_low_channels();
        atom
    };

    // 1 & 2. 23Na Brueckner channels (shared doublet P & D, single-channel S),
    // tested at off-resonant static (`wl = 0`), dynamic (`1064 nm`), and near-pole wavelengths.
    // Set `ip_cm.uncertainty = Some(1.0)` so S, P, and D anchors contribute with equal weight
    // rather than being masked by the 50x larger D-anchor floor.
    let mut na_data = load_atom("23Na").unwrap();
    na_data.ip_cm.uncertainty = Some(1.0);
    na_data.quantum_defects.as_mut().unwrap().low_n_anchor_unc_cm.clear();
    let na_core = load_or_solve_core_znet(11, 1, &grid, &g_k, None).unwrap();
    let na = rebuild_atom(na_data.clone(), &na_core);
    // Pre-build `+-de_cm` shifted `AlkaliAtom`s once per anchor so every state/wavelength
    // finite difference is an instant Sternheimer solve.
    let de_cm = 1.0e-2_f64;
    let de_ha = de_cm / HA_TO_CM;
    let shifted_na: BTreeMap<&str, (AlkaliAtom, AlkaliAtom)> =
        ["3S1/2", "3P1/2", "3P3/2", "3D3/2", "3D5/2"]
            .into_iter()
            .map(|key| {
                let make = |sign: f64| {
                    let mut d = na_data.clone();
                    let entry =
                        d.quantum_defects.as_mut().unwrap().low_n_anchors.get_mut(key).unwrap();
                    // Binding energy `eb_cm > 0` corresponds to `e_target = -eb_cm / HA_TO_CM`.
                    entry.0 -= sign * de_cm;
                    rebuild_atom(d, &na_core)
                };
                (key, (make(1.0), make(-1.0)))
            })
            .collect();
    let fd_anchor = |key: &str, n_st: usize, l_st: usize, j_st: f64, wl_nm: f64| -> f64 {
        let (ap, am) = &shifted_na[key];
        let vp = ap.polarizability(n_st, l_st, j_st, None, wl_nm).alpha_scalar_au;
        let vm = am.polarizability(n_st, l_st, j_st, None, wl_nm).alpha_scalar_au;
        ((vp - vm) / (2.0 * de_ha)).abs()
    };
    let analytic_sens_map = |atom: &AlkaliAtom,
                             n_st: usize,
                             l_st: usize,
                             j_st: f64,
                             wl_nm: f64|
     -> BTreeMap<String, f64> {
        let omega_au =
            if wl_nm > 0.0 { fugu_core::constants::wavelength_nm_to_omega_au(wl_nm) } else { 0.0 };
        let out = atom.low_n_dynamic_pol_full_au(n_st, l_st, j_st, omega_au, 0.0).unwrap();
        out.cal_sensitivities.into_iter().collect()
    };

    // Static (off-resonant), 1064 nm, near 3P3/2, and near higher radial pole 4P3/2 from 3S1/2.
    let e_3s = na.level(3, 0, 0.5).energy_au;
    let wl_3p32 = omega_au_to_wavelength_nm((na.level(3, 1, 1.5).energy_au - e_3s).abs());
    let wl_4p32 = omega_au_to_wavelength_nm((na.level(4, 1, 1.5).energy_au - e_3s).abs());
    let sig_ha = |n_t: usize, l_t: usize, j_t: f64| -> f64 {
        let lv = na.level(n_t, l_t, j_t);
        crate::uncertainty::alkali_level_unc(&na.data, &lv).binding_energy_cm_unc / HA_TO_CM
    };
    let s_3s = sig_ha(3, 0, 0.5);
    let s_3p1 = sig_ha(3, 1, 0.5);
    let s_3p3 = sig_ha(3, 1, 1.5);

    for (tag, wl_nm, require_sub_rigid) in [
        ("3S1/2 static off-resonance", 0.0, false),
        ("3S1/2 @ 1064 nm off-resonance", 1064.0, false),
        ("3S1/2 near 3P3/2", wl_3p32 - 0.5, false),
        ("3S1/2 near 4P3/2", wl_4p32 - 0.5, true),
    ] {
        let p = na.polarizability(3, 0, 0.5, None, wl_nm);
        let analytic = p.calibration_energy_unc_au.unwrap();
        let sens_map = analytic_sens_map(&na, 3, 0, 0.5, wl_nm);
        let fd_3s = fd_anchor("3S1/2", 3, 0, 0.5, wl_nm);
        let fd_3p1 = fd_anchor("3P1/2", 3, 0, 0.5, wl_nm);
        let fd_3p3 = fd_anchor("3P3/2", 3, 0, 0.5, wl_nm);
        for (k, fd_k) in [("3S1/2", fd_3s), ("3P1/2", fd_3p1), ("3P3/2", fd_3p3)] {
            let an_k = sens_map[k];
            let r_k = (an_k - fd_k).abs() / fd_k.max(1.0e-6);
            assert!(
                r_k < 0.015,
                "{tag} anchor {k}: analytic={an_k:.6e} vs FD={fd_k:.6e} (rel={r_k:.4})"
            );
        }
        let fd_total =
            ((fd_3s * s_3s).powi(2) + (fd_3p1 * s_3p1).powi(2) + (fd_3p3 * s_3p3).powi(2)).sqrt();
        let rel_err = (analytic - fd_total).abs() / fd_total.max(1.0e-12);
        assert!(
            rel_err < 0.015,
            "{tag}: analytic cal_unc={analytic:.6e} vs FD={fd_total:.6e} (rel={rel_err:.4})"
        );
        if wl_nm == 0.0 {
            let pole_sens = p.pole_sensitivity_au_per_ha.unwrap();
            assert!(
                fd_3s > 1.15 * pole_sens,
                "expected significant initial-eigenvector response at static limit: fd_3s={fd_3s:.3e} vs pole_sens={pole_sens:.3e}"
            );
        }
        if require_sub_rigid {
            let rigid_3p3 = p.pole_sensitivity_au_per_ha.unwrap();
            assert!(
                fd_3p3 < 0.35 * rigid_3p3 && fd_3p1 > 0.0,
                "{tag}: expected sub-rigid Brueckner derivative and nonzero cross-j coupling, got fd_3p3={fd_3p3:.3e}, fd_3p1={fd_3p1:.3e}, rigid={rigid_3p3:.3e}"
            );
        }
    }

    // 3P1/2 off-resonance (static) AND near 4D3/2:
    // verifies every individual calibrated anchor including `3P3/2` initial doublet partner,
    // single-channel `3S1/2`, and unvisited intermediate doublet partner `3D5/2`.
    let e_3p1 = na.level(3, 1, 0.5).energy_au;
    let wl_4d32 = omega_au_to_wavelength_nm((na.level(4, 2, 1.5).energy_au - e_3p1).abs());
    for (tag, wl_nm) in [("3P1/2 static off-resonance", 0.0), ("3P1/2 near 4D3/2", wl_4d32 - 0.5)] {
        let p_3p = na.polarizability(3, 1, 0.5, None, wl_nm);
        let analytic_3p = p_3p.calibration_energy_unc_au.unwrap();
        let sens_map = analytic_sens_map(&na, 3, 1, 0.5, wl_nm);
        let anchors_3p = [
            ("3P1/2", sig_ha(3, 1, 0.5)),
            ("3P3/2", sig_ha(3, 1, 1.5)),
            ("3S1/2", sig_ha(3, 0, 0.5)),
            ("3D3/2", sig_ha(3, 2, 1.5)),
            ("3D5/2", sig_ha(3, 2, 2.5)),
        ];
        let mut fd_sq = 0.0;
        for (k, s) in anchors_3p {
            let fd_k = fd_anchor(k, 3, 1, 0.5, wl_nm);
            let an_k = sens_map[k];
            let r_k = (an_k - fd_k).abs() / fd_k.max(1.0e-3);
            assert!(
                r_k < 0.02,
                "{tag} anchor {k}: analytic={an_k:.6e} vs FD={fd_k:.6e} (rel={r_k:.4})"
            );
            fd_sq += (fd_k * s).powi(2);
        }
        let fd_3p_total = fd_sq.sqrt();
        let rel_3p = (analytic_3p - fd_3p_total).abs() / fd_3p_total.max(1.0e-12);
        assert!(
            rel_3p < 0.015,
            "{tag}: analytic={analytic_3p:.6e} vs FD={fd_3p_total:.6e} (rel={rel_3p:.4})"
        );
    }

    // 3. 88Sr+ heavy-ion verification:
    //   (a) 5S1/2 between 5P and 6P (large fine-structure residual `e_fs_shift`, directly verifying
    //       the moving fine-structure projector derivative `e_fs_shift * dP_min/dlam` per anchor!),
    //   (b) 4D5/2 DFCP `l = 3` F-channel (complete ZORA+V_pol Hamiltonian `dh_det`).
    let sr_data = load_atom("88Sr+").unwrap();
    let sr_core = load_or_solve_core_znet(38, 2, &grid, &g_k, None).unwrap();
    let sr = rebuild_atom(sr_data.clone(), &sr_core);
    let de_sr_cm = 2.0e-2_f64;
    let de_sr_ha = de_sr_cm / HA_TO_CM;
    let fd_sr_anchor = |key: &str, n_st: usize, l_st: usize, j_st: f64, wl_nm: f64| -> f64 {
        let eval = |sign: f64| {
            let mut d = sr_data.clone();
            d.quantum_defects.as_mut().unwrap().low_n_anchors.get_mut(key).unwrap().0 -=
                sign * de_sr_cm;
            let a = rebuild_atom(d, &sr_core);
            a.polarizability(n_st, l_st, j_st, None, wl_nm).alpha_scalar_au
        };
        ((eval(1.0) - eval(-1.0)) / (2.0 * de_sr_ha)).abs()
    };
    // Test 88Sr+ 5S1/2 at 300 nm (between 5P at 408/422 nm and 6P at 177 nm, strong 5P+6P overlap
    // where `e_fs_shift * dP_min/dlam` contributes cleanly to individual `5P1/2` and `5P3/2` derivatives).
    let sr_5s_sens = analytic_sens_map(&sr, 5, 0, 0.5, 300.0);
    for key in ["5S1/2", "5P1/2", "5P3/2"] {
        let fd_k = fd_sr_anchor(key, 5, 0, 0.5, 300.0);
        let an_k = sr_5s_sens[key];
        let r_k = (an_k - fd_k).abs() / fd_k.max(1.0e-3);
        assert!(
            r_k < 0.01,
            "Sr+ 5S1/2 @ 300 nm anchor {key}: analytic={an_k:.6e} vs FD={fd_k:.6e} (rel={r_k:.4})"
        );
    }

    let e_4d5 = sr.level(4, 2, 2.5).energy_au;
    let wl_4f7 = omega_au_to_wavelength_nm((sr.level(4, 3, 3.5).energy_au - e_4d5).abs());
    let wl_5f7 = omega_au_to_wavelength_nm((sr.level(5, 3, 3.5).energy_au - e_4d5).abs());
    let wl_7f7 = omega_au_to_wavelength_nm((sr.level(7, 3, 3.5).energy_au - e_4d5).abs());
    let s_4f7 = crate::uncertainty::alkali_level_unc(&sr.data, &sr.level(4, 3, 3.5))
        .binding_energy_cm_unc
        / HA_TO_CM;

    // Pre-build `+-de_cm` shifted `4F7/2` `AlkaliAtom`s once (reusing S/P/D channels).
    let eb_4f7_base = -sr.level(4, 3, 3.5).energy_au * HA_TO_CM;
    let make_sr_f = |sign: f64| {
        let mut a = sr.clone();
        a.f_spec = CachedFChannels::default();
        a.data
            .quantum_defects
            .as_mut()
            .unwrap()
            .low_n_anchors
            .insert("4F7/2".to_string(), (eb_4f7_base - sign * de_sr_cm, "test".to_string()));
        a
    };
    let sr_fp = make_sr_f(1.0);
    let sr_fm = make_sr_f(-1.0);
    let fd_sr_4f7 = |wl_nm: f64| -> f64 {
        let vp = sr_fp.sternheimer_polarizability(4, 2, 2.5, None, wl_nm).unwrap().alpha_scalar_au;
        let vm = sr_fm.sternheimer_polarizability(4, 2, 2.5, None, wl_nm).unwrap().alpha_scalar_au;
        ((vp - vm) / (2.0 * de_sr_ha)).abs()
    };

    for (tag, wl_nm, max_rigid_ratio) in [
        ("Sr+ 4D5/2 static off-resonance", 0.0, None),
        ("Sr+ 4D5/2 near 4F7/2", wl_4f7 - 1.0, None),
        ("Sr+ 4D5/2 near 5F7/2", wl_5f7 - 0.2, Some(0.85)),
        ("Sr+ 4D5/2 near 7F7/2", wl_7f7 - 0.05, Some(0.45)),
    ] {
        let p = sr.sternheimer_polarizability(4, 2, 2.5, None, wl_nm).unwrap();
        let analytic = p.calibration_energy_unc_au.unwrap();
        let fd_4f = fd_sr_4f7(wl_nm);
        let fd_4f_unc = fd_4f * s_4f7;
        let rel_err = (analytic - fd_4f_unc).abs() / fd_4f_unc.max(1.0e-12);
        assert!(
            rel_err < 0.02,
            "{tag}: analytic cal_unc={analytic:.6e} vs FD={fd_4f_unc:.6e} (rel={rel_err:.4})"
        );
        if let Some(cap) = max_rigid_ratio {
            let rigid_unc = p.pole_sensitivity_au_per_ha.unwrap() * s_4f7;
            assert!(
                analytic < cap * rigid_unc,
                "{tag}: Hellmann-Feynman cal_unc={analytic:.4e} must stay below {cap:.2} * rigid shift ({rigid_unc:.4e})"
            );
        }
    }
    // Verify `dh_det` for calibrated `4F7/2` differentiates the non-diagonal ZORA kinetic operator too.
    let f_entry = sr.f_spec.0.get().unwrap().get(&kappa_for(3, 3.5)).unwrap();
    let dh = f_entry.dh_det.as_ref().expect("calibrated 88Sr+ 4F7/2 must build full dh_det matrix");
    let mut off_diag_max = 0.0_f64;
    for col in 0..dh.ncols() {
        for row in 0..dh.nrows() {
            if row != col {
                off_diag_max = off_diag_max.max(dh[(row, col)].abs());
            }
        }
    }
    assert!(
        off_diag_max > 0.0,
        "calibrated F-channel dh_det must include nonzero off-diagonal ZORA kinetic derivatives"
    );
}

#[test]
fn test_tune_out_rejects_nonfinite_bracket() {
    let mut li = AlkaliAtom::new_with_cache(load_atom("7Li").unwrap(), None).unwrap();
    let d1 = li.level(2, 1, 0.5).energy_au;
    let d2 = li.level(2, 1, 1.5).energy_au;
    // Put an unpinned anchor inside the doublet so its disagreement with
    // the D1 model pole covers the lower bracket endpoint.
    let anchor = d1 + 0.1 * (d2 - d1);
    li.data
        .quantum_defects
        .as_mut()
        .unwrap()
        .low_n_anchors
        .insert("3P1/2".into(), (-anchor * HA_TO_CM, "synthetic bracket anchor".into()));
    let w_lo = d1 - li.level(2, 0, 0.5).energy_au + 0.03 * (d2 - d1);
    assert!(!li.ground_dynamic_pol_au(w_lo, 0.0).0.is_finite());
    let err = li.find_tune_out_nm(None).unwrap_err().to_string();
    assert!(err.contains("tune-out bracket contains an unresolved resonance"), "{err}");
}

#[test]
fn test_sternheimer_rejects_wide_band_beyond_nearest_anchor() {
    let mut li = AlkaliAtom::new_with_cache(load_atom("7Li").unwrap(), None).unwrap();
    let p = li.level(3, 1, 1.5);
    let gap = li.data.z_net_f().powi(2) / p.nu.powi(3);
    // Keep 3P closer, but place 4P within one model search window of
    // the 3P pole. Both catalog detunings exceed the old fixed cutoff.
    let anchor = p.energy_au + 0.25 * gap;
    let e_eval = p.energy_au + 0.1 * gap;
    assert!(anchor - e_eval > e_eval - p.energy_au && e_eval - p.energy_au > 2.0e-3);
    li.data
        .quantum_defects
        .as_mut()
        .unwrap()
        .low_n_anchors
        .insert("4P3/2".into(), (-anchor * HA_TO_CM, "synthetic shifted anchor".into()));
    let wl = omega_au_to_wavelength_nm(e_eval - li.level(2, 0, 0.5).energy_au);
    let pol = li.polarizability(2, 0, 0.5, None, wl);
    assert_eq!(pol.method, "sternheimer_rpa_unresolved_model_pole_band");
    let reason = pol.calibration_energy_caveat.unwrap();
    assert!(reason.contains("4P3/2") && reason.contains("pole-shift band"), "{reason}");
}

#[test]
fn test_model_pole_uncertainty_is_continuous_at_zero_frequency() {
    // Both branches of the 3D5/2 response probe the same unpinned 3P3/2 pole.
    let li = AlkaliAtom::new_with_cache(load_atom("7Li").unwrap(), None).unwrap();
    let unc = |omega| {
        li.low_n_dynamic_pol_full_au(3, 2, 2.5, omega, 0.0).unwrap().model_pole_unc_au.unwrap()
    };
    let dc = unc(0.0);
    let ac = unc(1.0e-9);
    assert!((ac / dc - 1.0).abs() < 1.0e-3, "static {dc}, small positive frequency {ac}");
}

#[test]
fn test_model_pole_residue_is_level_specific() {
    let mut h = Mat::<f64>::zeros(3, 3);
    h[(0, 0)] = -0.20;
    h[(1, 1)] = -0.15;
    h[(2, 2)] = 1.0;
    let pole = |target: f64, rhs: &Col<f64>| {
        polarizability::find_bloch_model_pole_near(
            &h,
            2,
            1.0,
            1.0,
            0.0,
            1,
            45.0,
            0.0,
            0.0,
            1.0,
            target + 0.001,
            target - 0.01,
            target + 0.01,
            0.04,
            rhs,
        )
    };
    let mut rhs = Col::<f64>::zeros(3);
    rhs[0] = 2.0;
    rhs[1] = 3.0;
    rhs[2] = 0.0;
    for (target, strength) in [(-0.20, 4.0), (-0.15, 9.0)] {
        let (e, s) = pole(target, &rhs).unwrap();
        assert!((e - target).abs() < 1.0e-10, "target {target}, pole {e}");
        assert!((s - strength).abs() < 1.0e-10, "target {target}, strength {s}");
    }
    rhs[0] = 0.0;
    let (e, s) = pole(-0.20, &rhs).unwrap();
    assert!((e + 0.20).abs() < 1.0e-10, "first pole {e}");
    assert!(s.abs() < 1.0e-10, "zeroed source strength {s}");
}

#[test]
fn test_excited_sternheimer_guards_unpinned_higher_shell_resonances() {
    // Verify that unpinned higher-shell measured/Ritz resonances (`n > n_base(lp)`) are uniformly
    // guarded without breaking TRK consistency in `H`: the exact resonance AND the wrong-sign band
    // `det_known <= 2 * pole_offset` are explicitly rejected as `sternheimer_rpa_unresolved_pole`,
    // while wavelengths outside `2 * pole_offset` return the guaranteed right sign with
    // `model_pole_unc_au` propagated into `alpha_scalar_au_unc` and `UnresolvedNearPole`.
    let data = load_atom("87Rb").unwrap();
    let edges = FeDvr::graded_edges(55.0, 8, 6, 0.005, 6.0, 1.4);
    let grid = FeDvr::new(edges, 7, true);
    let g_k = grid.build_poisson_kernels(6);
    let core = load_or_solve_core_znet(37, 1, &grid, &g_k, None).unwrap();
    let mut rb = AlkaliAtom {
        data,
        grid,
        g_k,
        core,
        rho_by_lj: BTreeMap::new(),
        low_spec: BTreeMap::new(),
        h_by_lj: BTreeMap::new(),
        h_df_by_lj: BTreeMap::new(),
        rho_dfcp_by_lj: BTreeMap::new(),
        f_spec: CachedFChannels::default(),
        calibrate_brueckner: true,
        cache_dir: None,
    };
    rb.calibrate_low_channels();

    // 1. Exact measured higher-shell resonance `87Rb 5P3/2 -> 5D5/2` (775.9788815441854 nm)
    // hits `sternheimer_rpa_unresolved_pole` (`inf`), whereas finite-detuning wavelengths in the
    // model-vs-catalog disagreement band (e.g. `775.5 nm`) return the distinct status
    // `sternheimer_rpa_unresolved_model_pole_band` (`NaN`, finite `min_pole_detuning_au`, explicit
    // model-discrepancy diagnostic, and catalog provenance).
    let e_5p3 = rb.level(5, 1, 1.5).energy_au;
    let wl_5d5 = omega_au_to_wavelength_nm((rb.level(5, 2, 2.5).energy_au - e_5p3).abs());
    let p_exact = rb.polarizability(5, 1, 1.5, None, wl_5d5);
    assert_eq!(p_exact.method, "sternheimer_rpa_unresolved_pole");
    assert!(p_exact.alpha_scalar_au.is_infinite() && p_exact.check_finite().is_err());
    assert!(p_exact.methods.contains(&Method::StoredCatalog));

    let p_band = rb.polarizability(5, 1, 1.5, None, 775.5);
    assert_eq!(
        p_band.method, "sternheimer_rpa_unresolved_model_pole_band",
        "87Rb 5P3/2 @ 775.5 nm (disagreement gap) must return distinct model-pole-band status, got {:?}",
        p_band
    );
    assert!(p_band.alpha_scalar_au.is_nan());
    assert!(p_band.min_pole_detuning_au.is_some_and(|d| d > 1.0e-6 && d.is_finite()));
    let band_err = p_band.check_finite().unwrap_err().to_string();
    assert!(
        band_err.contains("model-vs-catalog resonance band"),
        "expected model-band diagnostic, got: {band_err}"
    );
    let u_band = crate::uncertainty::polarizability_unc(5, &p_band);
    assert!(u_band.basis.contains("model-vs-catalog resonance disagreement band"));
    assert_eq!(
        u_band.components.as_ref().unwrap().pole_proximity,
        Some(crate::uncertainty::PoleProximityStatus::UnresolvedNearPole)
    );

    // Outside the disagreement band (`+3.2 nm` red / `-3.2 nm` blue): finite with honest
    // propagated `model_pole_unc_au` flagging `UnresolvedNearPole` (and positive red-minus-blue
    // dispersion across `5D5/2`, even atop the strong positive D2 `5S1/2` background at 780 nm).
    let p_red = rb.polarizability(5, 1, 1.5, None, wl_5d5 + 3.2);
    let p_blue = rb.polarizability(5, 1, 1.5, None, wl_5d5 - 3.2);
    assert!(
        p_red.alpha_scalar_au.is_finite()
            && p_blue.alpha_scalar_au.is_finite()
            && p_red.alpha_scalar_au > p_blue.alpha_scalar_au + 1.0e3,
        "5P3/2 outside 5D5/2 guard must be finite with positive red-minus-blue dispersion, got red={} blue={}",
        p_red.alpha_scalar_au,
        p_blue.alpha_scalar_au
    );
    assert!(p_red.model_pole_unc_au.is_some_and(|u| u > 0.0));
    assert!(p_blue.model_pole_unc_au.is_some_and(|u| u > 0.0));
    let u_red = crate::uncertainty::polarizability_unc(5, &p_red);
    assert_eq!(
        u_red.components.as_ref().unwrap().pole_proximity,
        Some(crate::uncertainty::PoleProximityStatus::UnresolvedNearPole)
    );
    let u_blue = crate::uncertainty::polarizability_unc(5, &p_blue);
    assert_eq!(
        u_blue.components.as_ref().unwrap().pole_proximity,
        Some(crate::uncertainty::PoleProximityStatus::UnresolvedNearPole)
    );

    // 2. Ground-state `87Rb 5S1/2 @ 421 nm` (near uncalibrated higher-shell `6P1/2` anchor):
    // must propagate catalog provenance (`Method::StoredCatalog`), mark model discrepancy
    // unquantified, and keep `model_pole_unc_au` OUT of `components.numerical_unc`.
    let p_421 = rb.polarizability(5, 0, 0.5, None, 421.0);
    assert!(p_421.alpha_scalar_au.is_finite());
    assert!(
        p_421.methods.contains(&Method::StoredCatalog),
        "ground-state higher-shell guard must record StoredCatalog provenance, got {:?}",
        p_421.methods
    );
    let m_unc_421 =
        p_421.model_pole_unc_au.expect("421 nm near 6P1/2 must report model_pole_unc_au");
    assert!(m_unc_421 > 10.0, "expected sizable model_pole_unc_au at 421 nm, got {m_unc_421}");
    let u_421 = crate::uncertainty::polarizability_unc(5, &p_421);
    let c_421 = u_421.components.as_ref().unwrap();
    assert_eq!(
        c_421.model_discrepancy_status,
        crate::uncertainty::ModelDiscrepancyStatus::ModelDiscrepancyUnquantified
    );
    assert!(
        c_421.numerical_unc.unwrap() < 0.25 * m_unc_421,
        "model_pole_unc ({m_unc_421}) must not be misclassified as numerical_unc ({:?})",
        c_421.numerical_unc
    );
    assert!(
        u_421.alpha_scalar_au_unc >= m_unc_421,
        "total alpha_scalar_au_unc ({}) must bound model_pole_unc ({m_unc_421})",
        u_421.alpha_scalar_au_unc
    );

    // 3. Unpinned higher-shell Ritz resonance `87Rb 5P3/2 -> 8D5/2`: must reject explicitly with
    // `Method::RitzQuantumDefect` provenance.
    let wl_8d5 = omega_au_to_wavelength_nm((rb.level(8, 2, 2.5).energy_au - e_5p3).abs());
    let p_8d = rb.polarizability(5, 1, 1.5, None, wl_8d5);
    assert_eq!(
        p_8d.method, "sternheimer_rpa_unresolved_pole",
        "87Rb 5P3/2 @ unpinned Ritz 8D5/2 ({wl_8d5} nm) must reject as unresolved pole, got alpha={}",
        p_8d.alpha_scalar_au
    );
    assert!(p_8d.alpha_scalar_au.is_infinite() && p_8d.check_finite().is_err());
    assert!(p_8d.methods.contains(&Method::RitzQuantumDefect));
}

#[test]
fn test_tweezer_pol_unc_separates_core_and_valence_without_double_counting() {
    let data = load_atom("23Na").unwrap();
    let edges = FeDvr::graded_edges(45.0, 8, 6, 0.005, 5.0, 1.4);
    let grid = FeDvr::new(edges, 7, true);
    let g_k = grid.build_poisson_kernels(6);
    let core = load_or_solve_core_znet(11, 1, &grid, &g_k, None).unwrap();
    let mut na = AlkaliAtom {
        data,
        grid,
        g_k,
        core,
        rho_by_lj: BTreeMap::new(),
        low_spec: BTreeMap::new(),
        h_by_lj: BTreeMap::new(),
        h_df_by_lj: BTreeMap::new(),
        rho_dfcp_by_lj: BTreeMap::new(),
        f_spec: CachedFChannels::default(),
        calibrate_brueckner: true,
        cache_dir: None,
    };
    na.calibrate_low_channels();

    for (n_st, wl_nm) in [(3usize, 1064.0_f64), (50usize, 1064.0_f64)] {
        let base_pol = na.polarizability(n_st, 0, 0.5, None, wl_nm);
        let base_unc = crate::uncertainty::polarizability_unc(n_st, &base_pol);
        let expected_core_unc = base_unc.alpha_core_au_unc;
        let expected_val_unc =
            (base_unc.alpha_scalar_au_unc.powi(2) - expected_core_unc.powi(2)).max(0.0).sqrt();

        for beam in [TweezerBeam::Gaussian, TweezerBeam::Bottle] {
            let tw = na.ponderomotive_polarizability(n_st, 0, 0.5, 0.5, wl_nm, 1.0, beam, None);
            assert!((tw.point_dipole_core_au_unc.unwrap() - expected_core_unc).abs() < 1.0e-14);
            assert!((tw.point_dipole_valence_au_unc.unwrap() - expected_val_unc).abs() < 1.0e-14);

            let u = crate::uncertainty::tweezer_pol_unc(&tw);
            let (f_c, f_r) = match beam {
                TweezerBeam::Gaussian => (1.0, (-1.0_f64).exp()),
                TweezerBeam::Bottle => (0.0, 1.0),
            };
            let want_c = (0.015 * tw.alpha_eff_center_au.abs())
                .hypot(expected_core_unc * f_c)
                .hypot(expected_val_unc * tw.eta_pond_center.abs());
            let want_r = (0.015 * tw.alpha_eff_ring_au.abs())
                .hypot(expected_core_unc * f_r)
                .hypot(expected_val_unc * tw.eta_pond_ring.abs());
            assert!(
                (u.alpha_eff_center_au_unc - want_c).abs() <= 1.0e-12 * want_c.max(1.0),
                "n={n_st} {beam:?} center unc mismatch: got {} vs want {want_c}",
                u.alpha_eff_center_au_unc
            );
            assert!(
                (u.alpha_eff_ring_au_unc - want_r).abs() <= 1.0e-12 * want_r.max(1.0),
                "n={n_st} {beam:?} ring unc mismatch: got {} vs want {want_r}",
                u.alpha_eff_ring_au_unc
            );

            // At a dark bottle-beam center for ground-state 3S1/2 (`eta_pond_center ~ 0`,
            // `f_core_center == 0`), core uncertainty must NOT leak into center uncertainty.
            if n_st == 3 && beam == TweezerBeam::Bottle {
                assert!(
                    u.alpha_eff_center_au_unc < 0.5 * expected_core_unc,
                    "bottle center must not inherit core_unc={expected_core_unc}, got {}",
                    u.alpha_eff_center_au_unc
                );
            }

            // Round-trip through JSON preserves exact separated uncertainties.
            let rt: TweezerPolarizabilityResult =
                serde_json::from_str(&serde_json::to_string(&tw).unwrap()).unwrap();
            let u_rt = crate::uncertainty::tweezer_pol_unc(&rt);
            assert!(
                (u_rt.alpha_eff_center_au_unc - u.alpha_eff_center_au_unc).abs()
                    <= 1.0e-14 * u.alpha_eff_center_au_unc.max(1.0)
            );
            assert!(
                (u_rt.alpha_eff_ring_au_unc - u.alpha_eff_ring_au_unc).abs()
                    <= 1.0e-14 * u.alpha_eff_ring_au_unc.max(1.0)
            );
        }
    }
}

#[test]
fn test_sparse_anchor_resonance_guard_and_missing_model_pole_rejection() {
    // 1. Sparse external atom (`87Rb` with ONLY `5S1/2` and `6P3/2` anchors, NO `series` and NO
    // `5P3/2` base anchor): the higher-shell guard must still inspect explicit `low_n_anchors`
    // in `(lp, jp)` independently of `n_guess +- 1`.
    let full_rb = load_atom("87Rb").unwrap();
    let full_qd = full_rb.quantum_defects.as_ref().unwrap();
    let e_5s_cm = full_qd.low_n_anchors["5S1/2"].0;
    let e_6p32_cm = full_qd.low_n_anchors["6P3/2"].0;

    let mut sparse = full_rb.clone();
    sparse.quantum_defects = Some(crate::atoms::QuantumDefectTable {
        source: "sparse external anchor test".to_string(),
        convention: crate::atoms::RitzConvention::IterativeNStar,
        n_min_by_series: BTreeMap::new(),
        series_meta: BTreeMap::new(),
        series: BTreeMap::new(),
        low_n_anchors: BTreeMap::from([
            ("5S1/2".to_string(), (e_5s_cm, "sparse test".to_string())),
            ("6P3/2".to_string(), (e_6p32_cm, "sparse test".to_string())),
        ]),
        low_n_anchor_unc_cm: BTreeMap::new(),
    });

    let edges = FeDvr::graded_edges(55.0, 8, 6, 0.005, 6.0, 1.4);
    let grid = FeDvr::new(edges, 7, true);
    let g_k = grid.build_poisson_kernels(6);
    let core = load_or_solve_core_znet(37, 1, &grid, &g_k, None).unwrap();
    let build_rb = |data: AtomData| {
        let mut atom = AlkaliAtom {
            data,
            grid: grid.clone(),
            g_k: g_k.clone(),
            core: core.clone(),
            rho_by_lj: BTreeMap::new(),
            low_spec: BTreeMap::new(),
            h_by_lj: BTreeMap::new(),
            h_df_by_lj: BTreeMap::new(),
            rho_dfcp_by_lj: BTreeMap::new(),
            f_spec: CachedFChannels::default(),
            calibrate_brueckner: true,
            cache_dir: None,
        };
        atom.calibrate_low_channels();
        atom
    };

    let rb_sparse = build_rb(sparse);
    let wl_6p32 = omega_au_to_wavelength_nm(
        (rb_sparse.level(6, 1, 1.5).energy_au - rb_sparse.level(5, 0, 0.5).energy_au).abs(),
    );
    let p_exact = rb_sparse.polarizability(5, 0, 0.5, None, wl_6p32);
    assert_eq!(
        p_exact.method, "sternheimer_rpa_unresolved_pole",
        "sparse 87Rb with only 5S1/2 + 6P3/2 must reject exact 6P3/2 resonance ({wl_6p32} nm), got {:?}",
        p_exact
    );
    assert!(p_exact.alpha_scalar_au.is_infinite() && p_exact.check_finite().is_err());
    assert!(p_exact.methods.contains(&Method::StoredCatalog));

    // 2. When an uncalibrated higher-shell anchor lies halfway between two model eigenvalues so
    // `find_bloch_model_pole_near` cannot establish a model pole within `+-0.45` level spacing,
    // the guard must explicitly reject as `sternheimer_rpa_unresolved_model_pole_band` rather
    // than fabricating an approximate offset.
    let mut shifted = full_rb.clone();
    let e_6p_au = -e_6p32_cm / HA_TO_CM;
    let e_7p_au = -full_qd.low_n_anchors["7P3/2"].0 / HA_TO_CM;
    let e_mid_cm = -0.5 * (e_6p_au + e_7p_au) * HA_TO_CM;
    shifted
        .quantum_defects
        .as_mut()
        .unwrap()
        .low_n_anchors
        .insert("6P3/2".to_string(), (e_mid_cm, "synthetic mid-gap anchor".to_string()));
    let rb_shifted = build_rb(shifted);
    let e_5s_au = rb_shifted.level(5, 0, 0.5).energy_au;
    let e_mid_au = rb_shifted.level(6, 1, 1.5).energy_au;
    let wl_near_mid = omega_au_to_wavelength_nm((e_mid_au - e_5s_au).abs() + 1.0e-4);
    let p_unest = rb_shifted.polarizability(5, 0, 0.5, None, wl_near_mid);
    assert_eq!(
        p_unest.method, "sternheimer_rpa_unresolved_model_pole_band",
        "unestablished model pole must reject explicitly, got {:?}",
        p_unest
    );
    assert!(p_unest.alpha_scalar_au.is_nan() && p_unest.check_finite().is_err());
    assert!(
        p_unest
            .calibration_energy_caveat
            .as_deref()
            .is_some_and(|c| c.contains("open-boundary model pole could not be established")),
        "expected explicit unestablished-pole caveat, got {:?}",
        p_unest.calibration_energy_caveat
    );
}

#[test]
fn test_supplied_anchor_uncertainties_preserved_in_catalog_and_solve() {
    // 1. Embedded catalog sourced anchor uncertainties (`133Cs 6P1/2` has `1.402e-6 cm^-1` in JSON)
    // must be preserved in `low_n_anchor_unc_cm`, survive JSON round-trip, and be used directly
    // by `alkali_level_unc` rather than overwritten by a coarser `1e-4 cm^-1` floor.
    let cs_data = load_atom("133Cs").unwrap();
    let cs_qd = cs_data.quantum_defects.as_ref().unwrap();
    let u_6p1_stored = cs_qd
        .low_n_anchor_unc_cm
        .get("6P1/2")
        .copied()
        .expect("133Cs 6P1/2 uncertainty must be preserved from atoms/133Cs.json");
    assert!(
        (u_6p1_stored - 1.4022870121066046e-6).abs() < 1.0e-12,
        "unexpected 133Cs 6P1/2 anchor unc: {u_6p1_stored}"
    );
    let cs_rt: AtomData = serde_json::from_str(&serde_json::to_string(&cs_data).unwrap()).unwrap();
    assert_eq!(
        cs_rt.quantum_defects.as_ref().unwrap().low_n_anchor_unc_cm.get("6P1/2").copied(),
        Some(u_6p1_stored)
    );
    let lv_6p1 = AlkaliLevel {
        species: "133Cs".to_string(),
        n: 6,
        l: 1,
        j: 0.5,
        energy_au: -cs_qd.low_n_anchors["6P1/2"].0 / HA_TO_CM,
        binding_energy_cm: cs_qd.low_n_anchors["6P1/2"].0,
        binding_energy_ghz: cs_qd.low_n_anchors["6P1/2"].0 * fugu_core::constants::CM_TO_GHZ,
        nu: 2.329,
        quantum_defect: 3.671,
        hyperfine: None,
        method: "calibrated_anchor".to_string(),
        methods: vec![Method::StoredCatalog],
    };
    let u_lv = crate::uncertainty::alkali_level_unc(&cs_data, &lv_6p1);
    assert!(
        (u_lv.binding_energy_cm_unc - u_6p1_stored).abs() < 1.0e-12,
        "alkali_level_unc must use supplied 133Cs 6P1/2 sigma ({u_6p1_stored}), got {}",
        u_lv.binding_energy_cm_unc
    );

    // 2. `SolveProblem` (`measured_assisted`) must propagate `TrainingLevel.uncertainty_cm` into
    // both `SolveTask::Level` and `SolveTask::Polarizability` (`calibration_energy_unc_au`).
    let na_data = load_atom("23Na").unwrap();
    let na_qd = na_data.quantum_defects.as_ref().unwrap();
    let run_problem = |sigma_cm: f64| -> (f64, f64) {
        let mut species = BTreeMap::new();
        species.insert(
            "X".to_string(),
            crate::solve::ProblemSpecies {
                z: 11,
                mass_amu: na_data.mass_amu.value,
                mass_number: Some(23),
                charge: 0,
                valence_electrons: 1,
                nuclear_radius_fm: None,
                nuclear_radius_unc_fm: None,
                nuclear_spin_i: Some(1.5),
                nuclear_mu_n: None,
                nuclear_q_barn: None,
                ip_cm: Some(na_data.ip_cm.value),
                training_levels: vec![
                    crate::solve::TrainingLevel {
                        n: 3,
                        l: 0,
                        s: None,
                        j: 0.5,
                        binding_energy_cm: na_qd.low_n_anchors["3S1/2"].0,
                        uncertainty_cm: Some(sigma_cm),
                    },
                    crate::solve::TrainingLevel {
                        n: 3,
                        l: 1,
                        s: None,
                        j: 0.5,
                        binding_energy_cm: na_qd.low_n_anchors["3P1/2"].0,
                        uncertainty_cm: Some(sigma_cm),
                    },
                    crate::solve::TrainingLevel {
                        n: 3,
                        l: 1,
                        s: None,
                        j: 1.5,
                        binding_energy_cm: na_qd.low_n_anchors["3P3/2"].0,
                        uncertainty_cm: Some(sigma_cm),
                    },
                ],
                self_energy_model: crate::solve::SelfEnergyModel::ZoraBrueckner,
            },
        );
        let prob = crate::solve::SolveProblem {
            schema_version: 1,
            mode: crate::solve::SolveMode::MeasuredAssisted,
            hyperfine_policy: crate::solve::HyperfinePolicy::ElectronicFactorsOnly,
            species,
            tasks: vec![
                crate::solve::SolveTask::Level {
                    id: "lv_3p1".to_string(),
                    species: "X".to_string(),
                    n: 3,
                    l: 1,
                    s: None,
                    j: 0.5,
                },
                crate::solve::SolveTask::Polarizability {
                    id: "pol_3s".to_string(),
                    species: "X".to_string(),
                    n: 3,
                    l: 0,
                    j: 0.5,
                    wavelength_nm: 590.5,
                },
            ],
        };
        let out = crate::solve::execute_solve_problem(&prob).unwrap();
        let lv_unc = out.results[0].sigma["binding_energy_cm_unc"].as_f64().unwrap();
        let pol_unc = out.results[1].sigma["alpha_scalar_au_unc"].as_f64().unwrap();
        (lv_unc, pol_unc)
    };
    let (lv_lo, pol_lo) = run_problem(1.0e-3);
    let (lv_hi, pol_hi) = run_problem(2.0);
    assert!((lv_lo - 1.0e-3).abs() < 1.0e-12 && (lv_hi - 2.0).abs() < 1.0e-12);
    assert!(
        pol_hi > 5.0 * pol_lo,
        "larger TrainingLevel.uncertainty_cm must propagate into near-resonance polarizability sigma: lo={pol_lo:.6e} hi={pol_hi:.6e}"
    );
}

#[test]
fn test_lithium_d1_anchors_and_fine_structure_splitting() {
    // Regression guard: 6Li and 7Li must keep distinct, sub-MHz 2P1/2 anchors (not a shared
    // rounded NIST value that collapses the 6Li 2P fine structure to 356 MHz and shifts 7Li D1
    // by +518 MHz).
    for (species, want_d1_ghz, want_fs_ghz) in
        [("6Li", 446_789.596_109_4_f64, 10.052_780_4_f64), ("7Li", 446_800.129_853_f64, 10.053_310)]
    {
        let data = load_atom(species).unwrap();
        let qd = data.quantum_defects.as_ref().unwrap();
        let e_2s = qd.low_n_anchors["2S1/2"].0;
        let e_2p1 = qd.low_n_anchors["2P1/2"].0;
        let e_2p3 = qd.low_n_anchors["2P3/2"].0;
        let d1_ghz = (e_2s - e_2p1) * fugu_core::constants::CM_TO_GHZ;
        let fs_ghz = (e_2p1 - e_2p3) * fugu_core::constants::CM_TO_GHZ;
        assert!(
            (d1_ghz - want_d1_ghz).abs() < 1.0e-3,
            "{species} D1 frequency mismatch: got {d1_ghz:.6} GHz vs expected {want_d1_ghz:.6} GHz"
        );
        assert!(
            (fs_ghz - want_fs_ghz).abs() < 1.0e-3,
            "{species} 2P fine-structure mismatch: got {fs_ghz:.6} GHz vs expected {want_fs_ghz:.6} GHz"
        );
    }
}

#[test]
fn test_be9_plus_2p3_2_anchor_matches_fairbank_2023() {
    let data = load_atom("9Be+").unwrap();
    let qd = data.quantum_defects.as_ref().unwrap();
    let e_2s = qd.low_n_anchors["2S1/2"].0;
    let e_2p3 = qd.low_n_anchors["2P3/2"].0;
    let d2_mhz = (e_2s - e_2p3) * fugu_core::constants::CM_TO_GHZ * 1000.0;
    assert!((d2_mhz - 957_396_617.40).abs() < 0.1, "9Be+ D2 anchor mismatch: got {d2_mhz:.4} MHz");
    let atom = AlkaliAtom::new(data).unwrap();
    let lv1 = atom.level(2, 0, 0.5);
    let lv2 = atom.level(2, 1, 1.5);
    let unc_mhz =
        crate::uncertainty::alkali_transition_freq_unc_ghz(&atom.data, &lv1, &lv2) * 1000.0;
    assert!((unc_mhz - 0.05).abs() < 1.0e-4, "9Be+ D2 unc mismatch: got {unc_mhz:.6} MHz");
}
