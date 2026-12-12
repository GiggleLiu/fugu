use super::rel_err;
use fugu::{
    compute_lifetime, compute_pair_interaction, compute_single_photon_drive, compute_stark_map,
    compute_zeeman_map, load_atom, AlkaliAtom, DivalentAtom,
};
use std::f64::consts::PI;

fn alkali(species: &str) -> AlkaliAtom {
    AlkaliAtom::new(load_atom(species).unwrap()).unwrap()
}

#[test]
fn test_rb87_observables_against_reference_values() {
    let data = load_atom("87Rb").unwrap();
    let rb = AlkaliAtom::new_with_cache(data, None).unwrap();

    // Relativistic j-subshell RPA Rb+ core polarizability (exp ~ 9.076 a.u.)
    assert!(
        (rb.core.alpha_d_rpa_0 - 9.076).abs() < 0.25,
        "Rb+ RPA alpha_d = {}",
        rb.core.alpha_d_rpa_0
    );

    // 70S1/2 binding energy (Mack 2011: nu = 70 - 3.13118 = 66.86882 -> eb ~ 24.542 cm^-1)
    let lv70 = rb.level(70, 0, 0.5);
    assert!((lv70.nu - 66.8688).abs() < 1.0e-3);

    // Ground-state static polarizability (exp 319.8 a.u.) and F=2 tune-out wavelength (790.032326 nm, Leonard 2015 erratum)
    let pol0 = rb.polarizability(5, 0, 0.5, None, 0.0);
    assert!((pol0.alpha_scalar_au - 319.8).abs() < 2.0, "87Rb alpha0 = {}", pol0.alpha_scalar_au);

    // Stretched-state vector response below both D lines and between them.
    let p_1064 = rb.polarizability(5, 0, 0.5, None, 1064.0);
    let p_790 = rb.polarizability(5, 0, 0.5, None, 790.032326);
    assert!(
        p_1064.alpha_vector_au < -10.0 && p_1064.alpha_vector_au > -20.0,
        "unexpected 87Rb vector polarizability at 1064 nm: {}",
        p_1064.alpha_vector_au
    );
    assert!(
        p_790.alpha_vector_au.abs() > 200.0,
        "unexpected 87Rb vector polarizability at 790.03 nm: {}",
        p_790.alpha_vector_au
    );
    // 70S1/2 lifetime at 300 K (literature ~ 145 us)
    let lf = compute_lifetime(&rb, 70, 0, 0.5, 300.0);
    assert!(lf.tau_total_us > 80.0 && lf.tau_total_us < 220.0, "tau={}", lf.tau_total_us);

    // 70S1/2 + 70S1/2 C6 (literature ~ +858 GHz um^6)
    let pair = compute_pair_interaction(&rb, 70, 0, 0.5, 0.5, 0.0, 4.0, 10.0, 7, 2.0, 5);
    assert!(pair.c6_ghz_um6 > 700.0 && pair.c6_ghz_um6 < 1000.0, "C6={}", pair.c6_ghz_um6);

    // DC Stark and Zeeman maps run cleanly
    let st = compute_stark_map(&rb, 70, 0, 0.5, 0.5, 0.0, 0.5, 5, 2, 3);
    assert!(st.alpha_dc_mhz_per_vcm2 > 300.0 && st.alpha_dc_mhz_per_vcm2 < 800.0);
    let zm = compute_zeeman_map(&rb, 70, 0, 0.5, 0.5, 0.0, 20.0, 5, 1);
    assert!((zm.lande_gj - 2.0023).abs() < 1.0e-3);

    // Single-photon E1 excitation legs 5S1/2 -> 6P3/2 -> 70S1/2
    let leg1 = compute_single_photon_drive(&rb, (5, 0, 0.5), (6, 1, 1.5), "e1", None);
    let leg2 = compute_single_photon_drive(&rb, (6, 1, 1.5), (70, 0, 0.5), "e1", None);
    assert!((leg1.wavelength_nm - 420.298).abs() < 0.02);
    assert!((leg2.wavelength_nm - 1012.79).abs() < 0.05);
    assert!(leg1.reduced_me_au.abs() > 0.5 && leg2.reduced_me_au.abs() > 0.01);
}

#[test]
fn test_rubidium_low_n_anchors_and_uncertainty() {
    let rb87_data = load_atom("87Rb").unwrap();
    let rb87 = AlkaliAtom::new_with_cache(rb87_data.clone(), None).unwrap();

    // 1. 87Rb 7S1/2 against Sansonetti (2006) JPCRD 35, 301 (term 26311.437 -> Eb = 7379.3678 cm^-1).
    let lv7s = rb87.level(7, 0, 0.5);
    assert_eq!(lv7s.method, "calibrated_anchor");
    assert!(
        (lv7s.binding_energy_cm - 7379.3678).abs() < 0.01,
        "87Rb 7S1/2 Eb = {:.4} cm^-1 (ref 7379.3678)",
        lv7s.binding_energy_cm
    );

    // 5. Even if an external atom file omits the 7S1/2 anchor, Mack Eq. (2) extrapolates to ~7376.99
    //    (not 7346.32) and the out-of-domain sigma covers the 2.38 cm^-1 truncation error.
    let mut no_anchor = rb87_data.clone();
    no_anchor.quantum_defects.as_mut().unwrap().low_n_anchors.remove("7S1/2");
    let rb_no_anc = AlkaliAtom::new_with_cache(no_anchor.clone(), None).unwrap();
    let lv7_ext = rb_no_anc.level(7, 0, 0.5);
    assert_eq!(lv7_ext.method, "calibrated_ritz_extrapolated");
    assert!(
        (lv7_ext.binding_energy_cm - 7376.99).abs() < 0.05,
        "7S ext={}",
        lv7_ext.binding_energy_cm
    );
    let unc7_ext = fugu::uncertainty::alkali_level_unc(&no_anchor, &lv7_ext);
    assert!(
        unc7_ext.binding_energy_cm_unc > (7379.3678 - lv7_ext.binding_energy_cm).abs(),
        "out-of-domain 7S sigma {} must cover truncation miss {}",
        unc7_ext.binding_energy_cm_unc,
        (7379.3678 - lv7_ext.binding_energy_cm).abs()
    );
}

#[test]
fn test_dipoles_polarizabilities_and_tuneouts_against_references() {
    // Reduced E1 matrix elements vs Steck / Safronova (< 1%)
    let rb = alkali("87Rb");
    assert!(rel_err(rb.reduced_e1(5, 0, 0.5, 5, 1, 0.5).abs(), 4.231) < 0.01);
    assert!(rel_err(rb.reduced_e1(5, 0, 0.5, 5, 1, 1.5).abs(), 5.978) < 0.01);

    let k39 = alkali("39K");
    assert!(rel_err(k39.reduced_e1(4, 0, 0.5, 4, 1, 0.5).abs(), 4.106) < 0.01);
    assert!(rel_err(k39.reduced_e1(4, 0, 0.5, 4, 1, 1.5).abs(), 5.807) < 0.01);

    let cs = alkali("133Cs");

    let na = alkali("23Na");
    assert!(rel_err(na.reduced_e1(3, 0, 0.5, 3, 1, 1.5).abs(), 4.984) < 0.01);

    // Ab initio RPA ionic core polarizabilities
    assert!((rb.core.alpha_d_rpa_0 - 9.076).abs() < 0.25);
    assert!((cs.core.alpha_d_rpa_0 - 15.73).abs() < 0.35);
    assert!((k39.core.alpha_d_rpa_0 - 5.488).abs() < 0.25);
    assert!((na.core.alpha_d_rpa_0 - 0.945).abs() < 0.05);

    // Continuum Sternheimer ground-state static polarizabilities vs atom interferometry
    assert!((na.polarizability(3, 0, 0.5, None, 0.0).alpha_scalar_au - 162.7).abs() < 2.5);
    assert!((k39.polarizability(4, 0, 0.5, None, 0.0).alpha_scalar_au - 290.6).abs() < 4.0);
    assert!((rb.polarizability(5, 0, 0.5, None, 0.0).alpha_scalar_au - 319.8).abs() < 4.0);

    // Excited Rydberg 1064 nm optical tweezer polarizability (Patenotte et al., PRA 2026)
    let p_rb_1064 = rb.polarizability(70, 0, 0.5, None, 1064.0);
    assert!((p_rb_1064.alpha_scalar_au - (-536.2)).abs() < 3.0);
    assert!(p_rb_1064.alpha_vector_au.abs() < 0.05);

    // Tune-out and clock magic wavelengths
    assert!((k39.find_tune_out_nm(None).unwrap().wavelength_nm - 768.971).abs() < 0.005);
    assert!((rb.find_tune_out_nm(Some(1.0)).unwrap().wavelength_nm - 790.01858).abs() < 0.005);
    assert!((cs.find_tune_out_nm(Some(4.0)).unwrap().wavelength_nm - 880.25).abs() < 0.05);
    // Cooper-minimum 87Rb 5S1/2 -> 6P3/2 dipole (Herold 2012: 0.5230 +/- 0.0008 e a0)
    assert!(rel_err(rb.reduced_e1(5, 0, 0.5, 6, 1, 1.5).abs(), 0.5230) < 0.01);

    let yb = DivalentAtom::new(load_atom("174Yb").unwrap()).unwrap();
    assert!((yb.clock_magic_wavelength_nm().unwrap().0 - 759.354).abs() < 0.02);
}

#[test]
fn test_alkali_lifetimes_stark_shifts_and_drive_against_references() {
    let rb = alkali("87Rb");
    // Natural D2 linewidths via RPA-screened FE-DVR dipoles vs Steck (< 1%)
    let lf_rb5p = compute_lifetime(&rb, 5, 1, 1.5, 0.0);
    let gamma_rb5p_mhz = lf_rb5p.rate_radiative_s_inv / (2.0 * PI * 1.0e6);
    assert!(rel_err(gamma_rb5p_mhz, 6.065) < 0.015, "Rb 5P3/2 Gamma={gamma_rb5p_mhz}");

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
}

struct FrozenMonovalentRow {
    species: &'static str,
    n_g: usize,
    d1_ref: f64,
    d1_tol_rel: f64,
    d2_ref: f64,
    d2_tol_rel: f64,
    alpha0_ref: f64,
    alpha0_tol_rel: f64,
    alpha1064_frozen: f64,
    alpha1064_tol_rel: f64,
}

#[test]
fn test_monovalent_polarizability_and_dipole_residuals() {
    // Frozen experimental references and separate non-loosened tolerances:
    // - D1/D2 dipoles: Falke 2006 (39K), Volz & Schmoranzer 1996 (87Rb), Rafac 1999 (133Cs)
    // - Static alpha_0: Holmgren 2010 (39K), Gregoire 2015 (87Rb), Amini & Gould 2003 (133Cs)
    // - Dynamic alpha(1064 nm): Safronova / Arora benchmarks (~604 K, ~687 Rb, ~1163 Cs)
    let rows = [
        FrozenMonovalentRow {
            species: "39K",
            n_g: 4,
            d1_ref: 4.106,
            d1_tol_rel: 0.015,
            d2_ref: 5.807,
            d2_tol_rel: 0.015,
            alpha0_ref: 290.6,
            alpha0_tol_rel: 0.015,
            alpha1064_frozen: 604.0,
            alpha1064_tol_rel: 0.025,
        },
        FrozenMonovalentRow {
            species: "87Rb",
            n_g: 5,
            d1_ref: 4.231,
            d1_tol_rel: 0.010,
            d2_ref: 5.978,
            d2_tol_rel: 0.010,
            alpha0_ref: 319.8,
            alpha0_tol_rel: 0.012,
            alpha1064_frozen: 687.3,
            alpha1064_tol_rel: 0.020,
        },
    ];

    for row in &rows {
        let atom = AlkaliAtom::new(load_atom(row.species).unwrap()).unwrap();
        let d1 = atom.reduced_e1(row.n_g, 0, 0.5, row.n_g, 1, 0.5).abs();
        let d2 = atom.reduced_e1(row.n_g, 0, 0.5, row.n_g, 1, 1.5).abs();
        let a0 = atom.polarizability(row.n_g, 0, 0.5, None, 0.0).alpha_scalar_au;
        let a1064 = atom.polarizability(row.n_g, 0, 0.5, None, 1064.0).alpha_scalar_au;

        let e_d1 = (d1 - row.d1_ref).abs() / row.d1_ref;
        let e_d2 = (d2 - row.d2_ref).abs() / row.d2_ref;
        let e_a0 = (a0 - row.alpha0_ref).abs() / row.alpha0_ref;
        let e_a1064 = (a1064 - row.alpha1064_frozen).abs() / row.alpha1064_frozen;
        eprintln!(
            "[5.2 frozen gate {}] D1={d1:.4} ({:.2}%), D2={d2:.4} ({:.2}%), a0={a0:.2} ({:.2}%), a(1064)={a1064:.2} ({:.2}%)",
            row.species,
            100.0 * e_d1,
            100.0 * e_d2,
            100.0 * e_a0,
            100.0 * e_a1064
        );
        assert!(
            e_d1 < row.d1_tol_rel,
            "{} D1 rel err {:.4} >= {}",
            row.species,
            e_d1,
            row.d1_tol_rel
        );
        assert!(
            e_d2 < row.d2_tol_rel,
            "{} D2 rel err {:.4} >= {}",
            row.species,
            e_d2,
            row.d2_tol_rel
        );
        assert!(
            e_a0 < row.alpha0_tol_rel,
            "{} alpha0 rel err {:.4} >= {}",
            row.species,
            e_a0,
            row.alpha0_tol_rel
        );
        assert!(
            e_a1064 < row.alpha1064_tol_rel,
            "{} alpha(1064) rel err {:.4} >= {}",
            row.species,
            e_a1064,
            row.alpha1064_tol_rel
        );
    }

    // Cs D1, D2 and static polarizability are scored in the ground-truth workflow.
    let cs = AlkaliAtom::new(load_atom("133Cs").unwrap()).unwrap();
    let a1064 = cs.polarizability(6, 0, 0.5, None, 1064.0).alpha_scalar_au;
    let e_a1064 = (a1064 - 1163.0).abs() / 1163.0;
    assert!(e_a1064 < 0.025, "133Cs alpha(1064) rel err {e_a1064:.4}");

    // Sub-2-pm potassium tune-out check.
    let k39 = AlkaliAtom::new(load_atom("39K").unwrap()).unwrap();
    let rb87 = AlkaliAtom::new(load_atom("87Rb").unwrap()).unwrap();
    let to_k = k39.find_tune_out_nm(None).unwrap().wavelength_nm;
    let res_k_pm = (to_k - 768.971).abs() * 1000.0;
    assert!(
        res_k_pm < 1.0,
        "39K tune-out residual {res_k_pm:.3} pm regressed past frozen 1.0 pm gate"
    );

    // Cooper-minimum 87Rb 5S1/2 -> 6P3/2 (Herold 2012: 0.5230 +/- 0.0008 e a0)
    // and high-n 6P3/2 -> 70S1/2 radial matrix element:
    let d_5s_6p3 = rb87.reduced_e1(5, 0, 0.5, 6, 1, 1.5).abs();
    assert!(
        (d_5s_6p3 - 0.5230).abs() / 0.5230 < 0.01,
        "87Rb 5S-6P3/2 dipole {d_5s_6p3:.5} drifted > 1% from 0.5230"
    );
    let d_6p3_70s = rb87.reduced_e1(6, 1, 1.5, 70, 0, 0.5).abs();
    assert!(
        d_6p3_70s > 0.005 && d_6p3_70s < 0.03 && d_6p3_70s.is_finite(),
        "87Rb 6P3/2->70S1/2 high-n dipole out of range: {d_6p3_70s:.6}"
    );
}
