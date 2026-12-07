//! Phase 5B acceptance tests (Tasks 5.5, 5.6, 5.7, 5.8):
//! - Order-5 dipole-octupole `(1,3)+(3,1)` and `C8^(dd-do)` parity in `pair_3d.rs` vs `pair.rs`,
//!   plus SO(3) invariance and discarded-space `truncation_est_c6_ghz_um6`
//! - Real-frequency valence-core Pauli-blocking counterterm matching `lim_{xi->0} alpha(i*xi)`
//! - Non-zero continuum-complete ground-state vector polarizability `alpha_vector_au`
//! - Metastable ion E2 + fine-structure M1 lifetimes (`40Ca+ 3D5/2`, `88Sr+ 4D5/2`, `138Ba+ 5D5/2`)
//! - Hyperfine-resolved multichannel `FJ` transition strengths and lifetimes (`171Yb`)
//! - Typed provenance boundary enforcement on divalent clock calculations

use fugu::pair::{compute_pair_interaction_ext, PairConfig};
use fugu::pair_3d::{compute_pair_3d, FieldGeometry3D, Pair3DConfig, SingleAtomManifold};
use fugu::provenance::InputMode;
use fugu::{compute_lifetime, load_atom, AlkaliAtom, DivalentAtom, HyperfineMqdtAtom};

#[test]
fn pair_3d_order5_dipole_octupole_so3_and_truncation_estimate() {
    let rb = AlkaliAtom::new(load_atom("87Rb").unwrap()).unwrap();

    // 1. Compare order-5 `87Rb 53D3/2 (mj=+3/2)` between `pair.rs` and `pair_3d.rs` at theta=0.
    let res_col = compute_pair_interaction_ext(&PairConfig {
        atom1: &rb,
        state1: (53, 2, 1.5, 1.5),
        atom2: &rb,
        state2: (53, 2, 1.5, 1.5),
        theta_deg: 0.0,
        e_field_v_cm: 0.0,
        b_field_gauss: 0.0,
        multipole_order: 5,
        r_min_um: 3.0,
        r_max_um: 8.0,
        steps: 6,
        omega_mhz: 2.0,
        dn_cut: 4,
    });
    assert!(res_col.truncation_est_c6_ghz_um6.is_some());
    assert!(res_col.truncation_est_rel.is_some_and(|r| r >= 0.0 && r.is_finite()));

    let man = SingleAtomManifold::from_alkali(&rb, (53, 2, 1.5, 1.5), 4, 5, true).unwrap();
    let cfg_z = Pair3DConfig {
        geometry: FieldGeometry3D {
            e_vec_v_cm: [0.0, 0.0, 0.0],
            b_vec_gauss: [0.0, 0.0, 0.0],
            theta_deg: 0.0,
            phi_deg: 0.0,
            quantization_axis: None,
        },
        multipole_order: 5,
        r_min_um: 3.0,
        r_max_um: 8.0,
        steps: 6,
        omega_mhz: 2.0,
        max_basis: 240,
        pair_window_ghz: 2.0,
    };
    let res_3d = compute_pair_3d(&man, &man, &cfg_z).unwrap();
    assert!(res_3d.truncation_est_c6_ghz_um6.is_some());
    assert!(res_3d.truncation_est_rel.is_some_and(|r| r >= 0.0 && r.is_finite()));

    eprintln!(
        "[5.5 order-5 87Rb 53D3/2] pair.rs: C5={:.4}, C6={:.4}, C8={:.4} | pair_3d: C5={:.4}, C6={:.4}, C8={:.4} | trunc_rel={:.3e}",
        res_col.c5_ghz_um5,
        res_col.c6_ghz_um6,
        res_col.c8_ghz_um8,
        res_3d.c5_ghz_um5,
        res_3d.c6_ghz_um6,
        res_3d.c8_ghz_um8,
        res_3d.truncation_est_rel.unwrap()
    );
    assert!(
        (res_3d.c5_ghz_um5 - res_col.c5_ghz_um5).abs() < 1.0e-3 * res_col.c5_ghz_um5.abs().max(1.0),
        "C5 mismatch: {} vs {}",
        res_3d.c5_ghz_um5,
        res_col.c5_ghz_um5
    );
    assert!(
        (res_3d.c6_ghz_um6 - res_col.c6_ghz_um6).abs() < 0.05 * res_col.c6_ghz_um6.abs().max(1.0),
        "C6 mismatch: {} vs {}",
        res_3d.c6_ghz_um6,
        res_col.c6_ghz_um6
    );
    // Order-5 dipole-octupole interference C8^(dd-do) makes C8 match pair.rs in sign and magnitude:
    assert!(
        (res_3d.c8_ghz_um8 - res_col.c8_ghz_um8).abs() < 0.15 * res_col.c8_ghz_um8.abs().max(0.5),
        "order-5 C8 (including dd-do cross term) mismatch: pair_3d={} vs pair.rs={}",
        res_3d.c8_ghz_um8,
        res_col.c8_ghz_um8
    );

    // 2. Exact azimuthal invariance at theta=45 deg, phi=0 vs phi=73 deg with order=5:
    let mut cfg_phi0 = cfg_z.clone();
    cfg_phi0.geometry.theta_deg = 45.0;
    cfg_phi0.geometry.phi_deg = 0.0;
    let mut cfg_phi73 = cfg_phi0.clone();
    cfg_phi73.geometry.phi_deg = 73.0;
    let r_p0 = compute_pair_3d(&man, &man, &cfg_phi0).unwrap();
    let r_p73 = compute_pair_3d(&man, &man, &cfg_phi73).unwrap();
    assert!(
        (r_p0.c8_ghz_um8 - r_p73.c8_ghz_um8).abs() < 1.0e-9,
        "order-5 C8 violated azimuthal invariance: {} vs {}",
        r_p0.c8_ghz_um8,
        r_p73.c8_ghz_um8
    );
    for (a, b) in r_p0.curve.iter().zip(r_p73.curve.iter()) {
        assert!(
            (a.energy_shift_mhz - b.energy_shift_mhz).abs() < 1.0e-7,
            "order-5 V(R) violated azimuthal invariance at R={}: {} vs {}",
            a.r_um,
            a.energy_shift_mhz,
            b.energy_shift_mhz
        );
    }
}

#[test]
fn real_frequency_valence_core_counterterm_and_ground_vector_polarizability() {
    let rb = AlkaliAtom::new(load_atom("87Rb").unwrap()).unwrap();

    // 1. Static limit continuity: real-frequency ground_dynamic_pol_au(0) == imag-frequency ground_imag_pol_au(0)
    let (a_real0, _) = rb.ground_dynamic_pol_au(0.0, 0.0);
    let (a_imag0, _) = rb.ground_imag_pol_au(0.0);
    assert!(
        (a_real0 - a_imag0).abs() < 1.0e-3,
        "real vs imag static polarizability mismatch (valence-core counterterm): {a_real0:.6} vs {a_imag0:.6}"
    );

    // 2. Ground-state vector polarizability:
    // - Identically 0 at static omega = 0
    // - Non-zero and matches analytical D1/D2 stretched-state formula at 1064 nm and 790.03 nm
    let p_dc = rb.polarizability(5, 0, 0.5, None, 0.0);
    assert_eq!(p_dc.alpha_vector_au, 0.0);

    let p_1064 = rb.polarizability(5, 0, 0.5, None, 1064.0);
    let p_790 = rb.polarizability(5, 0, 0.5, None, 790.032326);
    eprintln!(
        "[5.8 87Rb 5S1/2 vector pol] 1064 nm: a_s={:.2}, a_v={:.2} a0^3 | 790.03 nm: a_s={:.2}, a_v={:.2} a0^3",
        p_1064.alpha_scalar_au, p_1064.alpha_vector_au, p_790.alpha_scalar_au, p_790.alpha_vector_au
    );
    // Stretched-state alpha_v(1064 nm) ~ -14.7 a0^3 (negative because D1 is closer than D2 and carries -1/3 vs +1/6)
    assert!(
        p_1064.alpha_vector_au < -10.0 && p_1064.alpha_vector_au > -20.0,
        "unexpected 87Rb 5S1/2 vector pol at 1064 nm: {}",
        p_1064.alpha_vector_au
    );
    // At the 790.03 nm tune-out wavelength between D1 (795 nm) and D2 (780 nm), D1 has de < w
    // (negative denom => + contribution) and D2 has de > w (+ contribution): both ADD positively!
    assert!(
        p_790.alpha_vector_au.abs() > 200.0,
        "87Rb 5S1/2 vector pol at 790.03 nm should be large (> 200 a0^3), got {}",
        p_790.alpha_vector_au
    );
}

#[test]
fn metastable_ion_e2_and_m1_lifetimes() {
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

#[test]
fn hyperfine_multichannel_transition_strengths_lifetimes_and_clock_provenance() {
    // 1. 171Yb FJ hyperfine-resolved multichannel lifetime
    let hf = HyperfineMqdtAtom::new(load_atom("171Yb").unwrap()).unwrap();
    let lv = hf.find_level(0, 0.5, None, 54).unwrap();
    let life = hf.compute_lifetime(&lv, 300.0).unwrap();
    eprintln!(
        "[5.8 171Yb 54_F1/2] tau_rad={:.2} us, tau_bbr={:.2} us, tau_tot={:.2} us ({} channels)",
        life.tau_radiative_us,
        life.tau_bbr_us,
        life.tau_total_us,
        life.top_channels.len()
    );
    assert!(life.tau_radiative_us.is_finite() && life.tau_radiative_us > 10.0);
    assert!(life.tau_total_us.is_finite() && life.tau_total_us < life.tau_radiative_us);
    assert!(!life.top_channels.is_empty());

    // 2. Typed provenance enforcement for divalent clock calculations (5.6 / 5.7)
    let sr_default = DivalentAtom::new(load_atom("88Sr").unwrap()).unwrap();
    let (wl, src) = sr_default.clock_magic_wavelength_nm().unwrap();
    assert!((wl - 813.427).abs() < 0.05);
    let prov = sr_default.provenance_for_clock_magic_reference(src);
    assert_eq!(prov.input_mode, InputMode::PublishedReference);
    assert!(prov.uses_empirical_amplitudes);

    let sr_free = DivalentAtom::new_data_free(load_atom("88Sr").unwrap()).unwrap();
    assert!(
        sr_free.clock_magic_wavelength_nm().is_err(),
        "data-free DivalentAtom must refuse embedded published clock dipole tables"
    );
}
