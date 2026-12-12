use fugu::{compute_breit_rabi, compute_cooling_properties, load_atom, AlkaliAtom};

#[test]
fn test_rb87_cooling_and_breit_rabi_match_steck() {
    let rb = AlkaliAtom::new(load_atom("87Rb").unwrap()).unwrap();

    // 1. Cooling parameters vs Steck 87Rb D2 benchmarks
    let cool = compute_cooling_properties(&rb);
    let d2 = &cool.transitions[0];
    assert_eq!(d2.label, "D2");
    assert!((d2.wavelength_vac_nm - 780.241).abs() < 0.05);
    assert!((d2.gamma_mhz - 6.065).abs() < 0.15, "Gamma = {} MHz", d2.gamma_mhz);
    assert!((d2.lifetime_ns - 26.24).abs() < 0.7, "tau = {} ns", d2.lifetime_ns);
    assert!((d2.i_sat_mw_cm2 - 1.669).abs() < 0.05, "I_sat = {}", d2.i_sat_mw_cm2);
    assert!((d2.t_doppler_uk - 145.5).abs() < 4.0, "T_D = {} uK", d2.t_doppler_uk);
    assert!((d2.v_recoil_mm_s - 5.885).abs() < 0.02, "v_rec = {}", d2.v_recoil_mm_s);

    // 2. Breit-Rabi at B = 0 and B = 10 G matches exact quadratic Zeeman 575.15 Hz/G^2
    let br = compute_breit_rabi(&rb, 0.0, 10.0, 3).unwrap();
    assert_eq!(br.points[0].levels.len(), 8); // (2*1.5 + 1)*2 = 8 states
    assert!(br.points[0].clock_shift_khz.abs() < 1e-12);
    // At 10 G, Delta nu ~ 57.5 kHz -> beta_Z = 575.15 Hz/G^2
    assert!((br.points[2].clock_shift_khz - 57.5).abs() < 0.5);
    let beta_rb = br.points[2].clock_shift_khz * 1.0e3 / 100.0;
    assert!((beta_rb - 575.15).abs() < 1.0, "87Rb beta_Z = {beta_rb} Hz/G^2");
}

#[test]
fn test_cs133_breit_rabi_clock_quadratic_zeeman() {
    // 133Cs exact Breit-Rabi clock quadratic Zeeman benchmark: 427.45 Hz/G^2
    let cs = AlkaliAtom::new(load_atom("133Cs").unwrap()).unwrap();
    let br = compute_breit_rabi(&cs, 0.0, 10.0, 3).unwrap();
    assert_eq!(br.points[0].levels.len(), 16); // (2*3.5 + 1)*2 = 16 states
    assert!(br.points[0].clock_shift_khz.abs() < 1e-12);
    let beta_cs = br.points[2].clock_shift_khz * 1.0e3 / 100.0;
    assert!((beta_cs - 427.45).abs() < 1.0, "133Cs beta_Z = {beta_cs} Hz/G^2");
}
