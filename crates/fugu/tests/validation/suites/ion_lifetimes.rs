use fugu::{compute_lifetime, load_atom, AlkaliAtom};

#[test]
fn test_metastable_ion_lifetimes_and_channels() {
    // 1. 40Ca+ 3D5/2: Kreuter 2005 / Barton 2000 measured 1.168(7) s (E2 dominated + tiny M1)
    let ca = AlkaliAtom::new(load_atom("40Ca+").unwrap()).unwrap();
    let life_ca = compute_lifetime(&ca, 3, 2, 2.5, 0.0);
    let tau_ca_s = life_ca.tau_radiative_us * 1.0e-6;
    eprintln!("[5.8 40Ca+ 3D5/2] tau={tau_ca_s:.3} s, channels={:?}", life_ca.top_channels);
    assert!(
        tau_ca_s > 0.8 && tau_ca_s < 1.6,
        "40Ca+ 3D5/2 radiative lifetime {tau_ca_s:.3} s outside [0.8, 1.6] s (expt 1.168 s)"
    );
    assert!(
        life_ca.top_channels.iter().any(|c| c.kind == "spontaneous_e2"),
        "40Ca+ 3D5/2 must report spontaneous_e2 channel"
    );

    // 2. 88Sr+ 4D5/2: Letchumanan 2005 measured 0.3908(16) s
    let sr = AlkaliAtom::new(load_atom("88Sr+").unwrap()).unwrap();
    let life_sr = compute_lifetime(&sr, 4, 2, 2.5, 0.0);
    let tau_sr_s = life_sr.tau_radiative_us * 1.0e-6;
    eprintln!("[5.8 88Sr+ 4D5/2] tau={tau_sr_s:.3} s");
    assert!(
        tau_sr_s > 0.25 && tau_sr_s < 0.60,
        "88Sr+ 4D5/2 radiative lifetime {tau_sr_s:.3} s outside [0.25, 0.60] s (expt 0.391 s)"
    );

    // 3. 138Ba+ 5D5/2: has BOTH spontaneous_e2 (6S1/2) AND spontaneous_m1 (5D3/2, ~801 cm^-1)
    let ba = AlkaliAtom::new(load_atom("138Ba+").unwrap()).unwrap();
    let life_ba = compute_lifetime(&ba, 5, 2, 2.5, 0.0);
    let tau_ba_s = life_ba.tau_radiative_us * 1.0e-6;
    eprintln!("[5.8 138Ba+ 5D5/2] tau={tau_ba_s:.2} s, channels={:?}", life_ba.top_channels);
    assert!(tau_ba_s > 15.0 && tau_ba_s < 60.0, "138Ba+ 5D5/2 tau={tau_ba_s:.2} s");
    assert!(life_ba.top_channels.iter().any(|c| c.kind == "spontaneous_e2"));
    assert!(life_ba.top_channels.iter().any(|c| c.kind == "spontaneous_m1"));
}
