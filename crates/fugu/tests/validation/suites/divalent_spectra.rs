use fugu::{load_atom, DivalentAtom};

#[test]
fn test_divalent_mqdt_perturber_and_singlet_series() {
    let sr = DivalentAtom::new(load_atom("88Sr").unwrap()).unwrap();
    // 14..16 1D2 / 3D2 cross the 4d6s perturber and invert ordering between n=15 and n=16.
    let lv14_1 = sr.level(14, 2, 0, 2.0).unwrap();
    let lv14_3 = sr.level(14, 2, 1, 2.0).unwrap();
    let lv16_1 = sr.level(16, 2, 0, 2.0).unwrap();
    let lv16_3 = sr.level(16, 2, 1, 2.0).unwrap();
    assert!(lv14_1.energy_cm < lv14_3.energy_cm);
    assert!(lv16_1.energy_cm > lv16_3.energy_cm);
    assert!((lv16_3.energy_cm - 45350.52392).abs() < 0.02, "16 3D2 E={}", lv16_3.energy_cm);
    assert!(lv16_1.open_channel_fraction < 0.99, "16 1D2 should show closed-channel mixing");
    let yb = DivalentAtom::new(load_atom("174Yb").unwrap()).unwrap();
    let lv_yb = yb.level(30, 0, 0, 0.0).unwrap();
    assert!(lv_yb.binding_energy_cm > 100.0 && lv_yb.binding_energy_cm < 200.0);
    let (magic_yb, _) = yb.clock_magic_wavelength_nm().unwrap();
    assert!((magic_yb - 759.354).abs() < 0.05, "Yb magic = {magic_yb}");
}

#[test]
fn test_yb174_singlet_mqdt_energies_against_references() {
    // Peper et al., PRX 15, 011009 (2025) Table S11 & Lehec et al. (2018) Table VIII measured 174Yb 6sns 1S0.
    let yb = DivalentAtom::new(load_atom("174Yb").unwrap()).unwrap();
    let refs = [
        (30usize, 50277.32224_f64),
        (40, 50357.09389),
        (50, 50390.58279),
        (60, 50407.72959),
        (70, 50417.66546),
        (80, 50423.93220),
    ];
    for (n, e_ref) in refs {
        let lv = yb.level(n, 0, 0, 0.0).unwrap();
        let diff_cm = (lv.energy_cm - e_ref).abs();
        assert!(
            diff_cm < 0.005,
            "174Yb {n}_1S0 E={:.6} cm^-1 vs Peper/Lehec {e_ref:.6} (diff={diff_cm:.6} cm^-1)",
            lv.energy_cm
        );
    }

    // Specific 50_1S0 quantum defect check (Lehec Table VIII: 4.275615 vs old broken 4.63575).
    let lv50 = yb.level(50, 0, 0, 0.0).unwrap();
    assert!(
        (lv50.quantum_defect - 4.275615).abs() < 0.002,
        "174Yb 50_1S0 defect = {:.6} (ref 4.275615)",
        lv50.quantum_defect
    );

    // On-demand high-n root above pre-solved window (n=95) converges smoothly toward the series limit.
    let lv95 = yb.level(95, 0, 0, 0.0).unwrap();
    assert!(
        (lv95.quantum_defect - 4.276).abs() < 0.005,
        "174Yb 95_1S0 defect = {:.6}",
        lv95.quantum_defect
    );
    assert!(lv95.energy_cm > 50423.93220 && lv95.energy_cm < yb.data.ip_cm.value);

    // Low-lying valence anchors 6_1S0 and 7_1S0 remain exact NIST anchors.
    let lv6 = yb.level(6, 0, 0, 0.0).unwrap();
    let lv7 = yb.level(7, 0, 0, 0.0).unwrap();
    assert!(lv6.energy_cm.abs() < 1.0e-6);
    assert!((lv7.energy_cm - 34350.65).abs() < 0.01);
}
