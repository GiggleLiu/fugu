//! End-to-end physics verification tests for `fugu`.

use fugu::angular::{angular_e1_me, wigner3j, wigner6j};
use fugu::fedvr::FeDvr;
use fugu::numerov::RydbergRadialCache;
use fugu::seaton::SeatonInterpolator;
use fugu::{
    compute_lifetime, compute_pair_interaction, compute_single_photon_drive, compute_stark_map,
    compute_zeeman_map, list_atoms, load_atom, AlkaliAtom, DivalentAtom, StateSpec,
};

#[test]
fn wigner_identities_and_sum_rules() {
    let w3 = wigner3j(1.0, 1.0, 2.0, 0.0, 0.0, 0.0);
    assert!((w3 - (2.0 / 15.0f64).sqrt()).abs() < 1.0e-14);
    let w6 = wigner6j(1.0, 1.0, 1.0, 0.5, 0.5, 0.5);
    assert!((w6 + (1.0 / 3.0)).abs() < 1.0e-14);
    // Dipole angular norm from 1S1/2 (m=+1/2) to all P_j m' sums to 1
    let mut sum = 0.0;
    for j in [0.5, 1.5] {
        for q in [-1, 0, 1] {
            let m = 0.5 + q as f64;
            if m.abs() <= j + 1.0e-9 {
                let a = angular_e1_me(1, j, m, 0, 0.5, 0.5, q);
                sum += a * a;
            }
        }
    }
    assert!((sum - 1.0).abs() < 1.0e-13);
}

#[test]
fn exact_hydrogen_seaton_n150_and_trk_gauge() {
    let r0 = 35.0;
    let edges = FeDvr::graded_edges(r0, 10, 10, 0.005, 6.0, 1.25);
    let grid = FeDvr::new(edges, 8, false);
    let seaton = SeatonInterpolator::new(r0, 3);

    // Pure hydrogen s-wave inner R-matrix on [0, 35 a0]
    let n = grid.n();
    let mut h0 = grid.t_kin.clone();
    for i in 0..n {
        h0[(i, i)] += -1.0 / grid.r[i];
    }
    let (eig_vals, eig_vecs) = FeDvr::checked_symmetric_eigen(&h0);
    let b_amp = grid.boundary_amp;
    let eval_rmat = |e_au: f64| -> f64 {
        let mut r_mat = 0.0;
        for (k, &ev) in eig_vals.iter().enumerate() {
            let phi_r0 = eig_vecs[(n - 1, k)] * b_amp;
            r_mat += (phi_r0 * phi_r0) / (ev - e_au);
        }
        0.5 * r_mat
    };

    for &nq in &[20usize, 70, 150] {
        let e_pred = seaton.verify_exact_hydrogen(nq, 0, eval_rmat);
        let e_exact = -0.5 / ((nq * nq) as f64);
        let rel = (e_pred - e_exact).abs() / e_exact.abs();
        assert!(rel < 1.0e-9, "hydrogen n={nq} rel_err={rel:.3e}");
    }

    // Commutator TRK gauge check on Dirichlet cavity
    let g_dir = FeDvr::new(FeDvr::graded_edges(40.0, 10, 10, 0.01, 6.0, 1.3), 8, true);
    let nd = g_dir.n();
    let mut hs = g_dir.t_kin.clone();
    let mut hp = g_dir.t_kin.clone();
    for i in 0..nd {
        let r = g_dir.r[i];
        hs[(i, i)] += -1.0 / r;
        hp[(i, i)] += -1.0 / r + 1.0 / (r * r);
    }
    let (gauge_err, trk_err) = g_dir.check_commutator_gauge(&hs, &hp);
    assert!(gauge_err < 1.0e-11, "gauge_err={gauge_err:.3e}");
    assert!(trk_err < 1.0e-11, "trk_err={trk_err:.3e}");
}

#[test]
fn atom_catalog_and_state_parser() {
    let all = list_atoms().unwrap();
    assert_eq!(all.len(), 28);
    assert!(all.iter().any(|a| a.species == "173Yb"));
    let s1 = StateSpec::parse("70S1/2").unwrap();
    assert_eq!((s1.n, s1.l, s1.j), (70, 0, 0.5));
    let s2 = StateSpec::parse("15_1D2").unwrap();
    assert_eq!((s2.n, s2.l, s2.s, s2.j), (15, 2, 0.0, 2.0));
    let s3 = StateSpec::parse("5S1/2_F1").unwrap();
    assert_eq!(s3.f, Some(1.0));
}

#[test]
fn rb87_physics_benchmarks() {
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
    let to = rb.find_tune_out_nm(Some(2.0)).unwrap();
    assert!(
        (to.wavelength_nm - 790.032326).abs() < 0.005,
        "87Rb F=2 tuneout = {}",
        to.wavelength_nm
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
fn sr88_and_yb174_mqdt_benchmarks() {
    let sr = DivalentAtom::new(load_atom("88Sr").unwrap()).unwrap();
    // 14..16 1D2 / 3D2 cross the 4d6s perturber and invert ordering between n=15 and n=16.
    let lv14_1 = sr.level(14, 2, 0, 2.0).unwrap();
    let lv14_3 = sr.level(14, 2, 1, 2.0).unwrap();
    let lv16_1 = sr.level(16, 2, 0, 2.0).unwrap();
    let lv16_3 = sr.level(16, 2, 1, 2.0).unwrap();
    assert!(lv14_1.energy_cm < lv14_3.energy_cm);
    assert!(lv16_1.energy_cm > lv16_3.energy_cm);
    assert!((lv16_1.energy_cm - 45362.14128).abs() < 0.02, "16 1D2 E={}", lv16_1.energy_cm);
    assert!((lv16_3.energy_cm - 45350.52392).abs() < 0.02, "16 3D2 E={}", lv16_3.energy_cm);
    assert!(lv16_1.open_channel_fraction < 0.99, "16 1D2 should show closed-channel mixing");
    let (magic_sr, _) = sr.clock_magic_wavelength_nm().unwrap();
    assert!((magic_sr - 813.427).abs() < 0.05, "Sr magic = {magic_sr}");

    let yb = DivalentAtom::new(load_atom("174Yb").unwrap()).unwrap();
    let lv_yb = yb.level(30, 0, 0, 0.0).unwrap();
    assert!(lv_yb.binding_energy_cm > 100.0 && lv_yb.binding_energy_cm < 200.0);
    let (magic_yb, _) = yb.clock_magic_wavelength_nm().unwrap();
    assert!((magic_yb - 759.354).abs() < 0.05, "Yb magic = {magic_yb}");
}

#[test]
fn rb87_and_rb85_low_n_anchors_convention_and_out_of_domain_ritz() {
    let rb87_data = load_atom("87Rb").unwrap();
    let rb85_data = load_atom("85Rb").unwrap();
    let rb87 = AlkaliAtom::new_with_cache(rb87_data.clone(), None).unwrap();
    let rb85 = AlkaliAtom::new_with_cache(rb85_data.clone(), None).unwrap();

    // 1. 87Rb 7S1/2 against Sansonetti (2006) JPCRD 35, 301 (term 26311.437 -> Eb = 7379.3678 cm^-1).
    let lv7s = rb87.level(7, 0, 0.5);
    assert_eq!(lv7s.method, "calibrated_anchor");
    assert!(
        (lv7s.binding_energy_cm - 7379.3678).abs() < 0.01,
        "87Rb 7S1/2 Eb = {:.4} cm^-1 (ref 7379.3678)",
        lv7s.binding_energy_cm
    );

    // 2. 87Rb vs 85Rb carry distinct Mack (2011) / Li (2003) Table I quantum defects.
    let qd87 = rb87_data.quantum_defects.as_ref().unwrap();
    let qd85 = rb85_data.quantum_defects.as_ref().unwrap();
    assert_ne!(qd87.series["S1/2"], qd85.series["S1/2"]);
    assert_ne!(qd87.series["D3/2"], qd85.series["D3/2"]);
    assert_ne!(qd87.series["D5/2"], qd85.series["D5/2"]);

    // 3. Mack Eq. (2) fixed (n - delta_0) evaluation at n=60S1/2 agrees with Mack 2011 (< 1 MHz).
    let lv60_87 = rb87.level(60, 0, 0.5);
    let lv60_85 = rb85.level(60, 0, 0.5);
    assert_eq!(lv60_87.method, "calibrated_ritz_rmu");
    assert_eq!(lv60_85.method, "calibrated_ritz_rmu");
    assert!(
        (lv60_87.quantum_defect - (3.1311807 + 0.1787 / (60.0 - 3.1311807_f64).powi(2))).abs()
            < 1.0e-12
    );
    assert!(
        (lv60_85.quantum_defect - (3.1311804 + 0.1784 / (60.0 - 3.1311804_f64).powi(2))).abs()
            < 1.0e-12
    );

    // 4. Unanchored state below n_min=19 is flagged calibrated_ritz_extrapolated with honest sigma & caveat.
    let lv14 = rb87.level(14, 0, 0.5);
    assert_eq!(lv14.method, "calibrated_ritz_extrapolated");
    let unc14 = fugu::uncertainty::alkali_level_unc(&rb87_data, &lv14);
    assert!(unc14.caveat.is_some(), "out-of-domain Ritz must attach a caveat");
    assert!(
        unc14.binding_energy_cm_unc > 0.05,
        "out-of-domain Ritz sigma must not claim 0.22 ppm: got {}",
        unc14.binding_energy_cm_unc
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
fn test_rydberg_radial_wf_and_derivative_match_exact_hydrogen() {
    let mut cache = RydbergRadialCache::new(0.0, 1.0);
    // Exact hydrogen 2p: R_{2p}(r) = (1 / (2 sqrt(6))) r exp(-r/2)
    // dR/dr = (1 / (2 sqrt(6))) (1 - r/2) exp(-r/2)
    let c2p = 1.0 / (2.0 * 6.0_f64.sqrt());
    // Determine overall sign from Numerov boundary convention at r = 3.0
    let (r_probe, _) = cache.eval_radial_and_deriv(2.0, 1, 3.0);
    let sgn_2p = if r_probe >= 0.0 { 1.0 } else { -1.0 };
    for &r in &[1.5, 3.0, 6.0, 10.0] {
        let (rv, drv) = cache.eval_radial_and_deriv(2.0, 1, r);
        let exact_r = sgn_2p * c2p * r * (-0.5 * r).exp();
        let exact_dr = sgn_2p * c2p * (1.0 - 0.5 * r) * (-0.5 * r).exp();
        assert!((rv - exact_r).abs() < 2.0e-5, "H 2p R({r})={rv:.8} vs exact {exact_r:.8}");
        assert!((drv - exact_dr).abs() < 2.0e-5, "H 2p R'({r})={drv:.8} vs exact {exact_dr:.8}");
    }

    // Exact hydrogen 3d: R_{3d}(r) = (4 / (81 sqrt(30))) r^2 exp(-r/3)
    // dR/dr = (4 / (81 sqrt(30))) r (2 - r/3) exp(-r/3)
    let c3d = 4.0 / (81.0 * 30.0_f64.sqrt());
    let (r_probe3, _) = cache.eval_radial_and_deriv(3.0, 2, 6.0);
    let sgn_3d = if r_probe3 >= 0.0 { 1.0 } else { -1.0 };
    for &r in &[3.0, 6.0, 10.0, 15.0] {
        let (rv, drv) = cache.eval_radial_and_deriv(3.0, 2, r);
        let exact_r = sgn_3d * c3d * r * r * (-r / 3.0).exp();
        let exact_dr = sgn_3d * c3d * r * (2.0 - r / 3.0) * (-r / 3.0).exp();
        assert!((rv - exact_r).abs() < 2.0e-5, "H 3d R({r})={rv:.8} vs exact {exact_r:.8}");
        assert!((drv - exact_dr).abs() < 2.0e-5, "H 3d R'({r})={drv:.8} vs exact {exact_dr:.8}");
    }
}
