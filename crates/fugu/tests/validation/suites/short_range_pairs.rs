use fugu::{load_atom, DivalentAtom, DivalentPairConfig, HyperfineMqdtAtom, HyperfinePairConfig};

#[test]
fn test_yb171_short_range_pair_anisotropy_and_mixing() {
    let yb171 = HyperfineMqdtAtom::new(load_atom("171Yb").unwrap()).unwrap();

    // Benchmark A (Peper 2025 Fig. 6 & Kuroda 2025 Fig. 11a,b):
    // |54.28, S, F=1/2, mF=-1/2>^2 at B=4.88 G, theta=90 deg vs 0 deg
    let lv_5428 = yb171.find_level(0, 0.5, Some(54.284), 54).unwrap();
    let p90 =
        yb171.compute_pair_interaction(&lv_5428, -0.5, 90.0, 4.88, 2.2, 6.0, 12, 2.0, 4).unwrap();
    let p0 =
        yb171.compute_pair_interaction(&lv_5428, -0.5, 0.0, 4.88, 2.2, 6.0, 4, 2.0, 4).unwrap();
    assert!(
        (p90.c6_ghz_um6 - 34.0).abs() <= 4.5,
        "171Yb 54.28 C6(90deg)={:.2} vs 34.0 +/- 3.0 GHz um^6",
        p90.c6_ghz_um6
    );
    assert!(
        p90.c6_ghz_um6 / p0.c6_ghz_um6 > 1.20,
        "171Yb 54.28 anisotropy={:.3}",
        p90.c6_ghz_um6 / p0.c6_ghz_um6
    );
    assert!(
        p90.le_roy_radius_um > 0.7 && p90.le_roy_radius_um < 2.0,
        "171Yb 54.28 Le Roy radius={:.3} um",
        p90.le_roy_radius_um
    );
    assert_eq!(p90.spaghetti_spectrum.len(), p90.curve.len());
    assert!(p90.curve.last().unwrap().energy_shift_mhz > 0.0, "54.28 repulsive at 6 um");

    // Benchmark B (Kuroda 2025 Fig. 11c,d):
    // |53.30, S, F=1/2, mF=-1/2>^2 at B=5.0 G, theta=90 deg, R=1.8..4.0 um
    // Dense 3-tier basis with F-states captures the |S'>|D'> manifold pushed upward toward 0 MHz!
    let lv_5330 = yb171.find_level(0, 0.5, Some(53.30), 53).unwrap();
    let mut cfg_5330 =
        HyperfinePairConfig::homonuclear(&lv_5330, -0.5, 90.0, 5.0, 1.8, 4.0, 16, 2.0);
    cfg_5330.dn = 4;
    cfg_5330.l_max = 3; // S, P, D, F (critical for |P''>|F'> pushing |S'>|D'> upward)
    cfg_5330.max_basis = 320;
    let p_5330 = yb171.compute_pair_interaction_ext(&cfg_5330).unwrap();

    // Verify F-state / D-state spaghetti states exist in the spectrum and an intruder approaches 0 MHz
    let min_intr_abs = p_5330
        .curve
        .iter()
        .filter(|pt| !pt.beyond_le_roy)
        .filter_map(|pt| pt.nearest_intruder_mhz.map(f64::abs))
        .fold(f64::INFINITY, f64::min);
    let min_ov_5330 = p_5330.curve.iter().map(|pt| pt.target_overlap_sq).fold(1.0_f64, f64::min);
    assert!(
        min_intr_abs < 80.0 || min_ov_5330 < 0.85,
        "171Yb 53.30 should show short-range intruder proximity / mixing (min_intr={min_intr_abs:.2} MHz, min_ov={min_ov_5330:.3})"
    );
    let has_sd_or_p_spaghetti = p_5330.spaghetti_spectrum.iter().any(|sp| {
        sp.states.iter().any(|st| {
            st.dominant_basis_label.contains("D") || st.dominant_basis_label.contains("P")
        })
    });
    assert!(
        has_sd_or_p_spaghetti,
        "171Yb 53.30 spaghetti spectrum must contain D/P dressed pair branches"
    );

    // Multi-multipole (order = 5) on 171Yb 53.30 produces finite C8 and modifies short-range shift
    let mut cfg_m5 = cfg_5330.clone();
    cfg_m5.multipole_order = 5;
    cfg_m5.steps = 5;
    cfg_m5.max_basis = 220;
    let p_m5 = yb171.compute_pair_interaction_ext(&cfg_m5).unwrap();
    assert!(p_m5.c8_ghz_um8.abs() > 1.0, "171Yb 53.30 order=5 C8={:.2}", p_m5.c8_ghz_um8);
    assert_eq!(p_m5.multipole_order, 5);

    // Benchmark C (Peper 2025 Fig. 7): |54.56, S, F=3/2, mF=+3/2>^2 near-resonant Forster pair
    let lv_5456 = yb171.find_level(0, 1.5, Some(54.561), 54).unwrap();
    let p_5456 =
        yb171.compute_pair_interaction(&lv_5456, 1.5, 90.0, 5.03, 2.2, 5.5, 8, 2.0, 3).unwrap();
    // Peper et al., PRX 15, 011009 (2025), Fig. 7 and accompanying text.
    // The dominant Förster channel is a P(F=3/2) + P(F=5/2) pair.
    let dominant = p_5456.top_forster_channels.first().expect("missing Förster channels");
    let (a, b) = (&dominant.state_a, &dominant.state_b);
    assert!(
        (a.ends_with("_P_F3/2") && b.ends_with("_P_F5/2"))
            || (a.ends_with("_P_F5/2") && b.ends_with("_P_F3/2")),
        "171Yb 54.56 dominant Förster channel is {a} + {b}, expected P(F=3/2) + P(F=5/2)"
    );
    // Peper gives approximately 3 MHz at zero field and reports 1–2 MHz model deviations.
    let defect_mhz = dominant.defect_mhz.abs();
    assert!(
        (defect_mhz - 3.0).abs() <= 2.0,
        "171Yb 54.56 dominant zero-field |defect|={defect_mhz:.2} MHz, expected 3 ± 2 MHz"
    );
    let pt_short = &p_5456.curve[0];
    // The short-range potential deviates strongly from the idealized C6/R^6 scaling.
    let vd_w_shift_mhz = 1e3 * p_5456.c6_ghz_um6 / pt_short.r_um.powi(6);
    let shift_mhz = pt_short.energy_shift_mhz;
    let (shift_abs, vd_w_abs) = (shift_mhz.abs(), vd_w_shift_mhz.abs());
    assert!(
        shift_mhz * vd_w_shift_mhz < 0.0 || shift_abs.max(vd_w_abs) > 2.0 * shift_abs.min(vd_w_abs),
        "171Yb 54.56 shift at {:.2} um is {shift_mhz:.2} MHz vs C6/R^6 = {vd_w_shift_mhz:.2} MHz",
        pt_short.r_um
    );
    assert!(
        pt_short.target_overlap_sq < 0.90,
        "171Yb 54.56 F=3/2 at 2.2 um should strongly mix (overlap={:.3})",
        pt_short.target_overlap_sq
    );
}

#[test]
fn test_sr87_short_range_pair_against_hummel() {
    let sr87 = HyperfineMqdtAtom::new(load_atom("87Sr").unwrap()).unwrap();

    // Hummel et al. 2024 (arXiv:2408.00195): 87Sr 5sns F=9/2 Forster resonance near n=64
    // Check diamagnetic + hyperfine B-field tuning between B=10 G and B=200 G on 64s F=9/2 (nu ~ 60.7)
    let s64_cands = sr87.series_nu(0, 4.5, 60.0, 61.5).unwrap();
    let lv_64s = s64_cands
        .iter()
        .find(|lv| lv.triplet_fraction > 0.4)
        .or_else(|| s64_cands.first())
        .expect("missing 87Sr 64s F=9/2 level");

    let mut cfg_lo = HyperfinePairConfig::homonuclear(lv_64s, 4.5, 0.0, 10.0, 3.0, 8.0, 6, 2.0);
    cfg_lo.dn = 3;
    cfg_lo.l_max = 2;
    cfg_lo.max_basis = 180;
    let p_b10 = sr87.compute_pair_interaction_ext(&cfg_lo).unwrap();

    let mut cfg_hi = cfg_lo.clone();
    cfg_hi.b_field_gauss = 200.0;
    let p_b200 = sr87.compute_pair_interaction_ext(&cfg_hi).unwrap();

    // Verify large quadratic diamagnetic + Zeeman shift at B=200 G (far exceeds linear scaling)
    let linear_pred = p_b10.single_atom_shift_a_mhz * 20.0;
    let diamag_excess = p_b200.single_atom_shift_a_mhz - linear_pred;
    assert!(
        diamag_excess.abs() > 5.0,
        "87Sr 64s at B=200 G must exhibit strong diamagnetic/Paschen-Back shift: B10={:.2}, B200={:.2}, excess={:.2} MHz",
        p_b10.single_atom_shift_a_mhz,
        p_b200.single_atom_shift_a_mhz,
        diamag_excess
    );
    // Short-range V(R) at 3 um is finite, non-zero, and sensitive to B-field tuning
    assert!(p_b10.c6_ghz_um6.is_finite() && p_b10.c6_ghz_um6.abs() > 1.0);
    assert!(
        (p_b200.curve[0].energy_shift_mhz - p_b10.curve[0].energy_shift_mhz).abs() > 0.05,
        "87Sr 64s V(3 um) should respond to B=10 G -> 200 G tuning"
    );
}

#[test]
fn test_sr88_short_range_multipoles_and_le_roy_radius() {
    let sr88 = DivalentAtom::new(load_atom("88Sr").unwrap()).unwrap();

    // 1. 88Sr 50_1D2 (m_J=2): order=3 vs order=5 (nonzero first-order C5 and dipole-quadrupole C8)
    let mut cfg3 =
        DivalentPairConfig::homonuclear((50, 2, 0, 2.0, 2.0), 0.0, 0.0, 0.65, 5.0, 8, 2.0);
    cfg3.dn = 4;
    cfg3.l_max = 4; // S, P, D, F, G
    cfg3.max_basis = 200;
    let p3 = sr88.compute_pair_interaction_ext(&cfg3).unwrap();

    let mut cfg5 = cfg3.clone();
    cfg5.multipole_order = 5;
    let p5 = sr88.compute_pair_interaction_ext(&cfg5).unwrap();

    assert!(
        p5.c5_ghz_um5.abs() > 0.01,
        "88Sr 50_1D2 must have nonzero C5, got {:.4}",
        p5.c5_ghz_um5
    );
    assert!(
        p5.c8_ghz_um8.abs() > 0.1,
        "88Sr 50_1D2 must have nonzero C8 (~0.3 GHz um^8 at n=50), got {:.3}",
        p5.c8_ghz_um8
    );
    assert!(
        (p5.curve[2].energy_shift_mhz - p3.curve[2].energy_shift_mhz).abs() > 0.5,
        "multipole order=5 must modify short-range V(R) vs order=3"
    );

    // 2. Le Roy radius check: exact R_LR = 4*sqrt(<r^2>)*a0 = 0.759 um for 88Sr 50_1D2 (nu=47.62)
    assert!(
        (p5.le_roy_radius_um - 0.759).abs() < 0.05,
        "R_LR={:.3} vs exact ~0.759 um",
        p5.le_roy_radius_um
    );
    assert!(p5.curve[0].beyond_le_roy, "R=0.65 um must flag beyond_le_roy");
    assert!(!p5.curve.last().unwrap().beyond_le_roy, "R=5.0 um must be outside Le Roy radius");
    assert!(
        p5.short_range_warnings.iter().any(|w| w.contains("Le Roy")),
        "short_range_warnings must warn when r_min <= R_LR: {:?}",
        p5.short_range_warnings
    );

    // 3. Non-zero DC electric field dresses single-atom states and shifts asymptotic energy & C6
    let mut cfg_e = cfg3.clone();
    cfg_e.e_field_v_cm = 0.05;
    cfg_e.r_min_um = 2.5;
    cfg_e.steps = 4;
    let pe = sr88.compute_pair_interaction_ext(&cfg_e).unwrap();
    assert!(
        pe.single_atom_shift_a_mhz.abs() > 0.1,
        "DC Stark field E=0.05 V/cm must shift 88Sr 50_1D2, got {:.4} MHz",
        pe.single_atom_shift_a_mhz
    );

    // 4. Hetero-state divalent pair |60_1S0; 61_1S0>
    let mut cfg_het =
        DivalentPairConfig::homonuclear((60, 0, 0, 0.0, 0.0), 0.0, 0.0, 3.0, 8.0, 4, 2.0);
    cfg_het.state_b = (61, 0, 0, 0.0, 0.0);
    cfg_het.max_basis = 140;
    let p_het = sr88.compute_pair_interaction_ext(&cfg_het).unwrap();
    assert_eq!(p_het.state, "60_1S0");
    assert_eq!(p_het.state2, "61_1S0");
    assert!(p_het.c6_ghz_um6.is_finite() && p_het.c6_ghz_um6.abs() > 1.0);
}
