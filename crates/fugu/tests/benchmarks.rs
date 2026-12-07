//! Comprehensive user-case physics benchmark suite for `fugu`.
//!
//! Every benchmark checks an advertised user workflow against published experimental
//! measurements, high-precision many-body theory, or exact analytical limits.

use std::f64::consts::PI;

use fugu::fedvr::FeDvr;
use fugu::seaton::SeatonInterpolator;
use fugu::{
    clausius_mossotti, compute_ground_c6_au, compute_lifetime, compute_pair_interaction,
    compute_pair_interaction_ext, compute_resonant_c3, compute_single_photon_drive,
    compute_stark_map, compute_zeeman_map, load_atom, AlkaliAtom, DivalentAtom, PairConfig,
};

fn alkali(species: &str) -> AlkaliAtom {
    AlkaliAtom::new(load_atom(species).unwrap()).unwrap()
}

fn rel_err(measured: f64, reference: f64) -> f64 {
    (measured - reference).abs() / reference.abs()
}

#[test]
fn benchmark_exact_numerical_foundations() {
    let r0 = 35.0;
    let g_rm = FeDvr::new(FeDvr::graded_edges(r0, 10, 10, 0.005, 6.0, 1.25), 8, false);
    let seaton = SeatonInterpolator::new(r0, 2);
    let nh = g_rm.n();
    let mut h0 = g_rm.t_kin.clone();
    for i in 0..nh {
        h0[(i, i)] += -1.0 / g_rm.r[i];
    }
    let (eig_vals, eig_vecs) = FeDvr::checked_symmetric_eigen(&h0);
    let b_amp = g_rm.boundary_amp;
    let e150 = seaton.verify_exact_hydrogen(150, 0, |e_au| {
        let mut rm = 0.0;
        for (k, &ev) in eig_vals.iter().enumerate() {
            let p = eig_vecs[(nh - 1, k)] * b_amp;
            rm += p * p / (ev - e_au);
        }
        0.5 * rm
    });
    assert!(rel_err(e150, -0.5 / (150.0 * 150.0)) < 1.0e-9);

    let gd = FeDvr::new(FeDvr::graded_edges(40.0, 10, 10, 0.01, 6.0, 1.3), 8, true);
    let nd = gd.n();
    let mut hs = gd.t_kin.clone();
    let mut hp = gd.t_kin.clone();
    for i in 0..nd {
        let r = gd.r[i];
        hs[(i, i)] += -1.0 / r;
        hp[(i, i)] += -1.0 / r + 1.0 / (r * r);
    }
    let (ge, te) = gd.check_commutator_gauge(&hs, &hp);
    assert!(ge < 1.0e-11 && te < 1.0e-11, "gauge={ge:.2e}, trk={te:.2e}");
}

#[test]
fn benchmark_spectra_alkali_high_l_and_divalent() {
    // 87Rb 70S1/2 (Mack et al., PRA 83, 052515, 2011)
    let rb = alkali("87Rb");
    let rb70 = rb.level(70, 0, 0.5);
    assert!(
        (rb70.binding_energy_cm - 24.5417).abs() < 0.002,
        "Rb 70S eb={}",
        rb70.binding_energy_cm
    );

    // 39K 50S1/2 (Peper et al., PRA 100, 012501, 2019)
    let k39 = alkali("39K");
    let k50 = k39.level(50, 0, 0.5);
    assert!((k50.binding_energy_cm - 47.9881).abs() < 0.005, "K 50S eb={}", k50.binding_energy_cm);

    // 133Cs zero-shot high-l 15G9/2 (Allinson 2025 Table I: 488.16353 cm^-1) &
    // 15H11/2 (Allinson 2025 App. C: 487.87308 cm^-1), plus 87Rb 18G7/2->18H9/2 (Berl 2020: 2870.4 MHz)
    let cs = alkali("133Cs");
    let cs15g = cs.level(15, 4, 4.5);
    assert_eq!(cs15g.method, "ab_initio_rpa_pol_dirac");
    assert!(
        (cs15g.binding_energy_cm - 488.16353).abs() < 0.01,
        "Cs 15G9/2 eb={}",
        cs15g.binding_energy_cm
    );
    let cs15h = cs.level(15, 5, 5.5);
    assert_eq!(cs15h.method, "ab_initio_rpa_pol_dirac");
    assert!(
        (cs15h.binding_energy_cm - 487.87308).abs() < 0.003,
        "Cs 15H11/2 eb={}",
        cs15h.binding_energy_cm
    );
    let rb_18gh_mhz =
        (rb.level(18, 4, 3.5).binding_energy_ghz - rb.level(18, 5, 4.5).binding_energy_ghz) * 1.0e3;
    assert!(
        (rb_18gh_mhz - 2870.4).abs() < 3.0,
        "Rb 18G7/2->18H9/2 = {rb_18gh_mhz:.2} MHz vs Berl 2020 2870.4(6)"
    );

    // 88Sr coupled 6-channel MQDT avoided crossing (Vaillant et al., JPB 57, 2024)
    let sr = DivalentAtom::new(load_atom("88Sr").unwrap()).unwrap();
    let sr14_1 = sr.level(14, 2, 0, 2.0).unwrap();
    let sr14_3 = sr.level(14, 2, 1, 2.0).unwrap();
    let sr16_1 = sr.level(16, 2, 0, 2.0).unwrap();
    let sr16_3 = sr.level(16, 2, 1, 2.0).unwrap();
    assert!(sr14_1.energy_cm < sr14_3.energy_cm);
    assert!(sr16_1.energy_cm > sr16_3.energy_cm);
    assert!((sr16_1.energy_cm - 45362.1413).abs() < 0.02);
    assert!((sr16_3.energy_cm - 45350.5239).abs() < 0.02);

    // 174Yb coupled MQDT (Peper et al., PRX 15, 011009, 2025)
    let yb = DivalentAtom::new(load_atom("174Yb").unwrap()).unwrap();
    let yb26 = yb.level(26, 2, 1, 2.0).unwrap();
    assert!((yb26.energy_cm - 50240.0358).abs() < 0.05, "Yb 26 3D2 E={}", yb26.energy_cm);
}

#[test]
fn benchmark_e1_dipoles_polarizabilities_and_tuneouts() {
    // Reduced E1 matrix elements vs Steck / Safronova (< 1%)
    let rb = alkali("87Rb");
    assert!(rel_err(rb.reduced_e1(5, 0, 0.5, 5, 1, 0.5).abs(), 4.231) < 0.01);
    assert!(rel_err(rb.reduced_e1(5, 0, 0.5, 5, 1, 1.5).abs(), 5.978) < 0.01);

    let k39 = alkali("39K");
    assert!(rel_err(k39.reduced_e1(4, 0, 0.5, 4, 1, 0.5).abs(), 4.106) < 0.01);
    assert!(rel_err(k39.reduced_e1(4, 0, 0.5, 4, 1, 1.5).abs(), 5.807) < 0.01);

    let cs = alkali("133Cs");
    assert!(rel_err(cs.reduced_e1(6, 0, 0.5, 6, 1, 0.5).abs(), 4.505) < 0.01);
    assert!(rel_err(cs.reduced_e1(6, 0, 0.5, 6, 1, 1.5).abs(), 6.335) < 0.01);

    let na = alkali("23Na");
    assert!(rel_err(na.reduced_e1(3, 0, 0.5, 3, 1, 1.5).abs(), 4.984) < 0.01);

    let li = alkali("7Li");

    // Ab initio RPA ionic core polarizabilities
    assert!((rb.core.alpha_d_rpa_0 - 9.076).abs() < 0.25);
    assert!((cs.core.alpha_d_rpa_0 - 15.73).abs() < 0.35);
    assert!((k39.core.alpha_d_rpa_0 - 5.488).abs() < 0.25);
    assert!((na.core.alpha_d_rpa_0 - 0.945).abs() < 0.05);

    // Continuum Sternheimer ground-state static polarizabilities vs atom interferometry
    assert!((li.polarizability(2, 0, 0.5, None, 0.0).alpha_scalar_au - 164.2).abs() < 2.5);
    assert!((na.polarizability(3, 0, 0.5, None, 0.0).alpha_scalar_au - 162.7).abs() < 2.5);
    assert!((k39.polarizability(4, 0, 0.5, None, 0.0).alpha_scalar_au - 290.6).abs() < 4.0);
    assert!((rb.polarizability(5, 0, 0.5, None, 0.0).alpha_scalar_au - 319.8).abs() < 4.0);
    assert!((cs.polarizability(6, 0, 0.5, None, 0.0).alpha_scalar_au - 400.8).abs() < 4.0);

    // Excited Rydberg 1064 nm optical tweezer polarizability (Patenotte et al., PRA 2026)
    let p_rb_1064 = rb.polarizability(70, 0, 0.5, None, 1064.0);
    assert!((p_rb_1064.alpha_scalar_au - (-536.2)).abs() < 3.0);
    assert!(p_rb_1064.alpha_vector_au.abs() < 0.05);

    // Clausius-Mossotti dilute vapor dielectric constant analytical identity
    let cm = clausius_mossotti(318.0, 1.0e18);
    assert!(cm.n_minus_1 > 2.9e-10 && cm.n_minus_1 < 3.0e-10);
    assert!((cm.epsilon_r - (1.0 + 2.0 * cm.n_minus_1)).abs() < 1.0e-15);

    // Tune-out and clock magic wavelengths
    assert!((k39.find_tune_out_nm(None).unwrap().wavelength_nm - 768.971).abs() < 0.005);
    assert!((rb.find_tune_out_nm(Some(2.0)).unwrap().wavelength_nm - 790.032326).abs() < 0.005);
    assert!((rb.find_tune_out_nm(Some(1.0)).unwrap().wavelength_nm - 790.01858).abs() < 0.005);
    assert!((cs.find_tune_out_nm(Some(4.0)).unwrap().wavelength_nm - 880.25).abs() < 0.05);
    // Cooper-minimum 87Rb 5S1/2 -> 6P3/2 dipole (Herold 2012: 0.5230 +/- 0.0008 e a0)
    assert!(rel_err(rb.reduced_e1(5, 0, 0.5, 6, 1, 1.5).abs(), 0.5230) < 0.01);

    let sr = DivalentAtom::new(load_atom("88Sr").unwrap()).unwrap();
    let yb = DivalentAtom::new(load_atom("174Yb").unwrap()).unwrap();
    assert!((sr.clock_magic_wavelength_nm().unwrap().0 - 813.427).abs() < 0.02);
    assert!((yb.clock_magic_wavelength_nm().unwrap().0 - 759.354).abs() < 0.02);
}

#[test]
fn benchmark_lifetimes_stark_zeeman_and_rabi() {
    let rb = alkali("87Rb");
    let cs = alkali("133Cs");

    // Natural D2 linewidths via RPA-screened FE-DVR dipoles vs Steck (< 1%)
    let lf_rb5p = compute_lifetime(&rb, 5, 1, 1.5, 0.0);
    let gamma_rb5p_mhz = lf_rb5p.rate_radiative_s_inv / (2.0 * PI * 1.0e6);
    assert!(rel_err(gamma_rb5p_mhz, 6.065) < 0.015, "Rb 5P3/2 Gamma={gamma_rb5p_mhz}");

    let lf_cs6p = compute_lifetime(&cs, 6, 1, 1.5, 0.0);
    let gamma_cs6p_mhz = lf_cs6p.rate_radiative_s_inv / (2.0 * PI * 1.0e6);
    assert!(rel_err(gamma_cs6p_mhz, 5.222) < 0.015, "Cs 6P3/2 Gamma={gamma_cs6p_mhz}");

    // 0 K radiative and 300 K BBR Rydberg lifetimes vs quantum-mechanical ARC (Šibalić 2017) (< 1.5%)
    let lf_rb50 = compute_lifetime(&rb, 50, 0, 0.5, 300.0);
    assert!(
        rel_err(lf_rb50.tau_radiative_us, 128.759) < 0.01,
        "Rb 50S 0K={}",
        lf_rb50.tau_radiative_us
    );
    assert!(rel_err(lf_rb50.tau_total_us, 62.432) < 0.015, "Rb 50S 300K={}", lf_rb50.tau_total_us);
    let lf_rb70 = compute_lifetime(&rb, 70, 0, 0.5, 300.0);
    assert!(
        rel_err(lf_rb70.tau_radiative_us, 374.036) < 0.01,
        "Rb 70S 0K={}",
        lf_rb70.tau_radiative_us
    );
    assert!(rel_err(lf_rb70.tau_total_us, 146.509) < 0.015, "Rb 70S 300K={}", lf_rb70.tau_total_us);
    // Hybrid C^1 FE-DVR bridge-matched dipole vs Safronova 2011 all-order (< 1.5%)
    assert!(rel_err(rb.reduced_e1(5, 1, 1.5, 8, 0, 0.5).abs(), 0.710) < 0.015);

    // DC Stark polarizabilities vs O'Sullivan & Stoicheff, PRA 31, 2718 (1985) (< 4%)
    let st50 = compute_stark_map(&rb, 50, 0, 0.5, 0.5, 0.0, 1.0, 5, 2, 4);
    assert!(
        rel_err(st50.alpha_dc_mhz_per_vcm2, 51.5) < 0.04,
        "Rb 50S alpha_DC={}",
        st50.alpha_dc_mhz_per_vcm2
    );
    let st70 = compute_stark_map(&rb, 70, 0, 0.5, 0.5, 0.0, 0.5, 5, 2, 4);
    assert!(
        rel_err(st70.alpha_dc_mhz_per_vcm2, 532.0) < 0.04,
        "Rb 70S alpha_DC={}",
        st70.alpha_dc_mhz_per_vcm2
    );

    // Magnetic Zeeman + diamagnetic shift vs exact analytical S-state formula (< 0.5%)
    let zm70 = compute_zeeman_map(&rb, 70, 0, 0.5, 0.5, 0.0, 100.0, 3, 1);
    let pt100 = zm70.points.last().unwrap();
    assert!(rel_err(pt100.linear_shift_mhz, 140.125) < 0.002);
    assert!(rel_err(pt100.diamagnetic_shift_mhz, 49.596) < 0.005);

    // Two-photon excitation ladder legs (420 + 1013 nm and 780 + 480 nm) and intermediate linewidths
    let tr_5s_6p = compute_single_photon_drive(&rb, (5, 0, 0.5), (6, 1, 1.5), "e1", None);
    let tr_6p_70s = compute_single_photon_drive(&rb, (6, 1, 1.5), (70, 0, 0.5), "e1", None);
    assert!((tr_5s_6p.wavelength_nm - 420.298).abs() < 0.02);
    assert!((tr_6p_70s.wavelength_nm - 1012.79).abs() < 0.05);
    assert!(tr_5s_6p.reduced_me_au.abs() > 0.5 && tr_6p_70s.reduced_me_au.abs() > 0.01);
    let gamma_6p_mhz =
        compute_lifetime(&rb, 6, 1, 1.5, 0.0).rate_radiative_s_inv / (2.0 * PI * 1.0e6);
    assert!(rel_err(gamma_6p_mhz, 1.42) < 0.05, "87Rb 6P3/2 Gamma={gamma_6p_mhz} MHz");

    let tr_5s_5p = compute_single_photon_drive(&rb, (5, 0, 0.5), (5, 1, 1.5), "e1", None);
    let tr_5p_70s = compute_single_photon_drive(&rb, (5, 1, 1.5), (70, 0, 0.5), "e1", None);
    assert!((tr_5s_5p.wavelength_nm - 780.241).abs() < 0.02);
    assert!((tr_5p_70s.wavelength_nm - 479.62).abs() < 0.05);
    let gamma_5p_mhz =
        compute_lifetime(&rb, 5, 1, 1.5, 0.0).rate_radiative_s_inv / (2.0 * PI * 1.0e6);
    assert!(rel_err(gamma_5p_mhz, 6.065) < 0.015, "87Rb 5P3/2 Gamma={gamma_5p_mhz} MHz");
}

#[test]
fn benchmark_pair_interactions_anisotropy_and_forster_c3() {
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
fn benchmark_continuum_ground_c6_and_order5_pair() {
    // 1. Exact continuum Casimir-Polder H(1S)+H(1S) C6 vs Yan et al. (1996): 6.499026705405839 a.u.
    let h = alkali("1H");
    let c6_h = compute_ground_c6_au(&h, &h);
    let c6_h_ref = 6.499_026_705_405_839;
    let err_h = rel_err(c6_h, c6_h_ref);
    println!("H(1S)+H(1S) C6 = {c6_h:.12} (ref {c6_h_ref:.12}, rel_err = {err_h:.3e})");
    assert!(err_h < 1.0e-11, "H(1S) continuum C6={c6_h:.12}, rel_err={err_h:.3e}");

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

    // 4. Honest uncertainty bound on hybrid C^1-matched 1H 1S1/2 -> 10P3/2 vs exact Gordon (0.0805377712914)
    let d_h10 = h.reduced_e1(1, 0, 0.5, 10, 1, 1.5).abs();
    let (u_rel_h10, _) = fugu::uncertainty::alkali_e1_rel_unc(&h, 1, 0, 10, 1);
    let err_h10 = rel_err(d_h10, 0.0805377712914);
    assert!(
        err_h10 < u_rel_h10,
        "1H 1S->10P3/2 rel_err={err_h10:.3e} must be bounded by reported rel_unc={u_rel_h10:.3e}"
    );
}
