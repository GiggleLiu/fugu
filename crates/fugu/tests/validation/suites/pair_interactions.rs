use super::rel_err;
use fugu::{
    compute_ground_c6_au, compute_pair_interaction, compute_pair_interaction_ext,
    compute_resonant_c3, compute_single_photon_drive, compute_zeeman_map, load_atom,
    scan_forster_resonances, AlkaliAtom, DivalentAtom, PairConfig,
};

fn alkali(species: &str) -> AlkaliAtom {
    AlkaliAtom::new(load_atom(species).unwrap()).unwrap()
}

#[test]
fn test_pair_anisotropy_and_forster_coupling_against_references() {
    let rb = alkali("87Rb");

    // 70S1/2 isotropic repulsive blockade and asymptotic convergence V(12 um) -> C6/R^6
    let p70 = compute_pair_interaction(&rb, 70, 0, 0.5, 0.5, 0.0, 4.0, 12.0, 9, 2.0, 5);
    assert!(rel_err(p70.c6_ghz_um6, 858.0) < 0.03, "70S C6={}", p70.c6_ghz_um6);
    let far = p70.curve.last().unwrap();
    assert!(rel_err(far.energy_shift_mhz, far.perturbative_c6_mhz) < 0.01);

    // Beguin et al., PRL 110, 263201 (2013) Table I: 53D3/2, 62D3/2, 82D3/2
    let p53_0 = compute_pair_interaction(&rb, 53, 2, 1.5, 1.5, 0.0, 4.0, 8.0, 3, 2.0, 5);
    let p53_90 = compute_pair_interaction(&rb, 53, 2, 1.5, 1.5, 90.0, 4.0, 8.0, 3, 2.0, 5);
    assert!(rel_err(p53_0.c6_ghz_um6.abs(), 16.9) < 0.05, "53D C6={}", p53_0.c6_ghz_um6);
    assert!(p53_0.c6_ghz_um6 < 0.0 && p53_90.c6_ghz_um6 < 0.0);
    assert!(
        p53_0.c6_ghz_um6.abs() / p53_90.c6_ghz_um6.abs() > 2.5,
        "expected strong 53D anisotropy"
    );

    let p62 = compute_pair_interaction(&rb, 62, 2, 1.5, 1.5, 0.0, 5.0, 10.0, 3, 2.0, 5);
    assert!(rel_err(p62.c6_ghz_um6.abs(), 766.0) < 0.03, "62D C6={}", p62.c6_ghz_um6);

    let p82 = compute_pair_interaction(&rb, 82, 2, 1.5, 1.5, 0.0, 8.0, 14.0, 3, 2.0, 5);
    assert!(rel_err(p82.c6_ghz_um6.abs(), 8870.0) < 0.03, "82D C6={}", p82.c6_ghz_um6);

    // Ravets et al., Nature Physics 10, 914 (2014): |59D3/2,59D3/2> <-> |61P1/2,57F5/2>
    let c3 = compute_resonant_c3(
        &rb,
        (59, 2, 1.5, 1.5),
        (59, 2, 1.5, 1.5),
        (61, 1, 0.5, 0.5),
        (57, 3, 2.5, 2.5),
        0.0,
    );
    assert!(rel_err(c3, 2.54) < 0.03, "59D Forster C3={c3}");

    // 88Sr 60 1S0 attractive interaction (Vaillant et al., JPB 45, 135004, 2012)
    let sr = DivalentAtom::new(load_atom("88Sr").unwrap()).unwrap();
    let c6_sr60 = sr.pair_c6_1s0(60).unwrap();
    assert!(c6_sr60 < -70.0 && c6_sr60 > -110.0, "Sr 60 1S0 C6={c6_sr60}");
}

#[test]
fn test_ground_c6_and_order5_pair_against_references() {
    // 2. Ground-state alkali homonuclear C6 vs Yan (1996) / Derevianko & Porsev (PRA 82, 012516, 2010)
    for (sp, c6_ref) in [
        ("7Li", 1393.39_f64),
        ("23Na", 1556.0_f64),
        ("39K", 3897.0_f64),
        ("87Rb", 4691.0_f64),
        ("133Cs", 6851.0_f64),
    ] {
        let a = alkali(sp);
        let c6 = compute_ground_c6_au(&a, &a);
        let err = rel_err(c6, c6_ref);
        println!("{sp:5} ground C6 = {c6:8.2} (ref {c6_ref:6.1}, rel_err = {err:.3e})");
        assert!(err < 0.015, "{sp} ground C6={c6:.2} vs {c6_ref}");
    }

    // 3. Order-5 87Rb 53D3/2 V(4 um) with off-diagonal qq fine-structure partners + SW downfolding
    let rb = alkali("87Rb");
    let p53 = compute_pair_interaction_ext(&PairConfig {
        atom1: &rb,
        state1: (53, 2, 1.5, 1.5),
        atom2: &rb,
        state2: (53, 2, 1.5, 1.5),
        theta_deg: 0.0,
        e_field_v_cm: 0.0,
        b_field_gauss: 0.0,
        multipole_order: 5,
        r_min_um: 4.0,
        r_max_um: 8.0,
        steps: 3,
        omega_mhz: 2.0,
        dn_cut: 5,
    });
    let v4 = p53.curve[0].energy_shift_mhz;
    println!(
        "87Rb 53D3/2 order-5: C6={:.4}, C5={:.5}, V(4um)={:.4} MHz (PairInt ref -3.476, rel_err={:.3e}), basis={}",
        p53.c6_ghz_um6,
        p53.c5_ghz_um5,
        v4,
        rel_err(v4, -3.476),
        p53.basis_size
    );
    assert!(rel_err(v4, -3.476) < 0.03, "53D3/2 V(4um)={v4}");
}

#[test]
fn test_pair_resonances_and_heteronuclear_interactions() {
    let rb = AlkaliAtom::new(load_atom("87Rb").unwrap()).unwrap();
    let cs = AlkaliAtom::new(load_atom("133Cs").unwrap()).unwrap();

    // 1. Ravets 2014 electric-field Forster tuning of 87Rb 59D3/2 (E_res = 32 +/- 4 mV/cm)
    let f59 = scan_forster_resonances(
        &rb,
        (59, 2, 1.5, 1.5),
        &rb,
        (59, 2, 1.5, 1.5),
        0.0,
        100.0,
        4,
        0.2,
        5,
    );
    let top = &f59.candidates[0];
    let e_res_v = top.e_res_v_cm.expect("59D3/2 must have electric Forster resonance");
    let e_res_mv = top.e_res_mv_cm.unwrap();
    assert!((e_res_mv - 32.0).abs() <= 4.0, "59D3/2 E_res={e_res_mv:.2} mV/cm vs 32 +/- 4");
    assert!(rel_err(top.c3_ghz_um3, 2.54) < 0.03, "59D3/2 C3={:.4}", top.c3_ghz_um3);

    // At E = E_res, the pair diagonalizer exhibits resonant C3/R^3 splitting
    let p59_res = compute_pair_interaction_ext(&PairConfig {
        atom1: &rb,
        state1: (59, 2, 1.5, 1.5),
        atom2: &rb,
        state2: (59, 2, 1.5, 1.5),
        theta_deg: 0.0,
        e_field_v_cm: e_res_v,
        b_field_gauss: 0.0,
        multipole_order: 3,
        r_min_um: 5.0,
        r_max_um: 10.0,
        steps: 3,
        omega_mhz: 2.0,
        dn_cut: 4,
    });
    let v5_res = p59_res.curve[0].energy_shift_mhz.abs();
    // Bose-enhanced symmetric splitting sqrt(2) * C3 / 5^3 * 1000 ~ 28.8 MHz (+ background channels)
    assert!(
        v5_res > 24.0 && v5_res < 42.0 && p59_res.curve[0].target_overlap_sq < 0.65,
        "resonant |V(5um)|={v5_res:.2} MHz, overlap={:.3}",
        p59_res.curve[0].target_overlap_sq
    );

    // Negative control: E = 0 recovers zero-field homonuclear pair identically to < 1e-9
    let p70_base = compute_pair_interaction(&rb, 70, 0, 0.5, 0.5, 0.0, 5.0, 10.0, 3, 2.0, 5);
    let p70_ext = compute_pair_interaction_ext(&PairConfig {
        atom1: &rb,
        state1: (70, 0, 0.5, 0.5),
        atom2: &rb,
        state2: (70, 0, 0.5, 0.5),
        theta_deg: 0.0,
        e_field_v_cm: 0.0,
        b_field_gauss: 0.0,
        multipole_order: 3,
        r_min_um: 5.0,
        r_max_um: 10.0,
        steps: 3,
        omega_mhz: 2.0,
        dn_cut: 5,
    });
    assert!(rel_err(p70_ext.c6_ghz_um6, p70_base.c6_ghz_um6) < 1.0e-9);

    // 2. Magnetic field B = +/-10 G asymptotic separability and Zeeman parity negative control
    let p70_bp = compute_pair_interaction_ext(&PairConfig {
        atom1: &rb,
        state1: (70, 0, 0.5, 0.5),
        atom2: &rb,
        state2: (70, 0, 0.5, 0.5),
        theta_deg: 0.0,
        e_field_v_cm: 0.0,
        b_field_gauss: 10.0,
        multipole_order: 3,
        r_min_um: 10.0,
        r_max_um: 50.0,
        steps: 3,
        omega_mhz: 2.0,
        dn_cut: 5,
    });
    let p70_bm = compute_pair_interaction_ext(&PairConfig {
        atom1: &rb,
        state1: (70, 0, 0.5, 0.5),
        atom2: &rb,
        state2: (70, 0, 0.5, 0.5),
        theta_deg: 0.0,
        e_field_v_cm: 0.0,
        b_field_gauss: -10.0,
        multipole_order: 3,
        r_min_um: 10.0,
        r_max_um: 50.0,
        steps: 3,
        omega_mhz: 2.0,
        dn_cut: 5,
    });
    let zm10 = compute_zeeman_map(&rb, 70, 0, 0.5, 0.5, 0.0, 10.0, 2, 1);
    let single_tot = zm10.points.last().unwrap().total_shift_mhz;
    let single_dia = zm10.points.last().unwrap().diamagnetic_shift_mhz;
    assert!(rel_err(p70_bp.asymptotic_field_shift_mhz, 2.0 * single_tot) < 5.0e-4);
    // Sum of +B and -B asymptotic shifts isolates 2x diamagnetic shift (linear term cancels)
    let dia_sum = 0.5 * (p70_bp.asymptotic_field_shift_mhz + p70_bm.asymptotic_field_shift_mhz);
    assert!(
        rel_err(dia_sum, 2.0 * single_dia) < 1.0e-3,
        "diamagnetic parity: got {dia_sum:.4} vs {:.4}",
        2.0 * single_dia
    );

    // 3. Heteronuclear 87Rb + 133Cs interspecies C6:
    //    - Beterov & Saffman (2015, PRA 92, 042710, Sec. II): Rb 77S + Cs 81S (+105900 GHz um^6)
    //      and Rb 84S + Cs 89S (+54300 GHz um^6) at theta=0, m_a=m_b=1/2
    //    - Plus sign-change / cross-code checks on Rb 70S+Cs 70S (repulsive) & Rb 68S+Cs 71S (attractive)
    for (n_rb, n_cs, ref_c6, tol) in [
        (77, 81, 105_900.0, 0.03),
        (84, 89, 54_300.0, 0.05),
        (70, 70, 1127.4, 0.03),
        (68, 71, -1787.8, 0.03),
    ] {
        let pr = compute_pair_interaction_ext(&PairConfig {
            atom1: &rb,
            state1: (n_rb, 0, 0.5, 0.5),
            atom2: &cs,
            state2: (n_cs, 0, 0.5, 0.5),
            theta_deg: 0.0,
            e_field_v_cm: 0.0,
            b_field_gauss: 0.0,
            multipole_order: 3,
            r_min_um: 10.0,
            r_max_um: 25.0,
            steps: 3,
            omega_mhz: 2.0,
            dn_cut: 5,
        });
        assert!(
            rel_err(pr.c6_ghz_um6, ref_c6) < tol,
            "Rb {n_rb}S + Cs {n_cs}S C6={:.2} vs {ref_c6:.2}",
            pr.c6_ghz_um6
        );
    }

    // 4. Higher multipoles C5 (R^-5) and C8 (R^-4 -> R^-8) on 87Rb 53D3/2
    let p53_m3 = compute_pair_interaction_ext(&PairConfig {
        atom1: &rb,
        state1: (53, 2, 1.5, 1.5),
        atom2: &rb,
        state2: (53, 2, 1.5, 1.5),
        theta_deg: 0.0,
        e_field_v_cm: 0.0,
        b_field_gauss: 0.0,
        multipole_order: 3,
        r_min_um: 4.0,
        r_max_um: 20.0,
        steps: 2,
        omega_mhz: 2.0,
        dn_cut: 5,
    });
    let p53_m5 = compute_pair_interaction_ext(&PairConfig {
        atom1: &rb,
        state1: (53, 2, 1.5, 1.5),
        atom2: &rb,
        state2: (53, 2, 1.5, 1.5),
        theta_deg: 0.0,
        e_field_v_cm: 0.0,
        b_field_gauss: 0.0,
        multipole_order: 5,
        r_min_um: 4.0,
        r_max_um: 20.0,
        steps: 2,
        omega_mhz: 2.0,
        dn_cut: 5,
    });
    assert!(p53_m5.c5_ghz_um5 > 0.15 && p53_m5.c5_ghz_um5 < 0.25);
    // Complete order-5 C8 = C8^(dq) + C8^(dd-do) (~ -0.65 GHz um^8); order-4 dq-only is ~ -3.0 GHz um^8
    assert!(p53_m5.c8_ghz_um8 < -0.2 && p53_m5.c8_ghz_um8 > -5.0);
    // At R = 4.0 um, matches PairInteraction v2 order-5 (-3.476 MHz) within 5%
    assert!(rel_err(p53_m5.curve[0].energy_shift_mhz, -3.476) < 0.05);
    // Negative control: at R = 20 um, C8/R^8 is negligible (< 0.1% of C6/R^6)
    let c8_at_20 = (p53_m5.c8_ghz_um8 * 1e3) / 20.0_f64.powi(8);
    let c6_at_20 = (p53_m3.c6_ghz_um6 * 1e3) / 20.0_f64.powi(6);
    assert!(c8_at_20.abs() / c6_at_20.abs() < 1.0e-3);
}

#[test]
fn test_forster_scanner_and_transition_references() {
    let rb = AlkaliAtom::new(load_atom("87Rb").unwrap()).unwrap();

    // 1. Forster scanner ranks 61P1/2 + 57F5/2 #1 for 87Rb 59D3/2
    let scan = scan_forster_resonances(
        &rb,
        (59, 2, 1.5, 1.5),
        &rb,
        (59, 2, 1.5, 1.5),
        0.0,
        150.0,
        4,
        0.2,
        5,
    );
    assert!(!scan.candidates.is_empty());
    let top = &scan.candidates[0];
    let pair_set = [top.state_a.as_str(), top.state_b.as_str()];
    assert!(pair_set.contains(&"61P1/2") && pair_set.contains(&"57F5/2"));
    assert!((top.defect_zero_field_mhz - 8.5).abs() <= 1.0);
    assert!(rel_err(top.c3_ghz_um3, 2.54) < 0.03);

    // Negative control: perturbing nuclear mass shifts Forster defect via R_mu scaling
    let mut rb_heavy_data = load_atom("87Rb").unwrap();
    rb_heavy_data.r_mu_cm.value *= 1.001;
    let rb_heavy = AlkaliAtom::new(rb_heavy_data).unwrap();
    let scan_heavy = scan_forster_resonances(
        &rb_heavy,
        (59, 2, 1.5, 1.5),
        &rb_heavy,
        (59, 2, 1.5, 1.5),
        0.0,
        150.0,
        4,
        0.0,
        3,
    );
    assert!(
        (scan_heavy.candidates[0].defect_zero_field_mhz - top.defect_zero_field_mhz).abs() > 0.005
    );

    // 3. 87Rb 5S1/2 -> 4D5/2 and 4D3/2 E2 reduced matrix elements vs Safronova 2004
    let q_5s4d5 = rb.reduced_e2(5, 0, 0.5, 4, 2, 2.5).abs();
    let q_5s4d3 = rb.reduced_e2(5, 0, 0.5, 4, 2, 1.5).abs();
    assert!(rel_err(q_5s4d5, 40.37) < 0.03, "5S->4D5/2 E2={q_5s4d5:.3} vs 40.37");
    assert!(rel_err(q_5s4d3, 32.94) < 0.03, "5S->4D3/2 E2={q_5s4d3:.3} vs 32.94");

    // 4. Microwave single-photon drive linearity check on 87Rb 70S1/2 <-> 70P3/2
    let mw1 = compute_single_photon_drive(&rb, (70, 0, 0.5), (70, 1, 1.5), "e1", Some(1.0));
    let mw2 = compute_single_photon_drive(&rb, (70, 0, 0.5), (70, 1, 1.5), "e1", Some(2.0));
    assert!((mw1.frequency_ghz - 10.654).abs() < 0.005);
    assert!(rel_err(mw2.omega_rabi_mhz.unwrap(), 2.0 * mw1.omega_rabi_mhz.unwrap()) < 1.0e-12);
}
