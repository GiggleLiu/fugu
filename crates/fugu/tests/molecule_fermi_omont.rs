//! Verification tests for sub-Le-Roy (`R <= R_LR`) Fermi-Omont `s`-wave + `p`-wave
//! ultra-long-range Rydberg molecule and trilobite potential energy curves (`molecule.rs`).

use fugu::numerov::RydbergRadialCache;
use fugu::{
    compute_alkali_rydberg_molecule, compute_divalent_rydberg_molecule, load_atom, AlkaliAtom,
    DivalentAtom, MoleculeConfig, ScatteringParams,
};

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

#[test]
fn test_rb87_35s_36s_bendkowsky_dimer_and_trilobite() {
    let rb87 = AlkaliAtom::new_with_cache(load_atom("87Rb").unwrap(), None).unwrap();
    let scatt = ScatteringParams::for_species("87Rb").unwrap();
    let mut cfg = MoleculeConfig::new(scatt);
    cfg.steps = 160;

    let m35 = compute_alkali_rydberg_molecule(&rb87, (35, 0, 0.5), rb87.data.mass_amu.value, &cfg)
        .unwrap();
    let m36 = compute_alkali_rydberg_molecule(&rb87, (36, 0, 0.5), rb87.data.mass_amu.value, &cfg)
        .unwrap();

    // Bendkowsky et al., Nature 458, 1005 (2009):
    // 87Rb 35S outer-well dimer lies near ~1880-1900 a0 with binding ~ -24.5..-27 MHz,
    // and 36S outer-well dimer lies near ~2020 a0 with shallower binding ~ -19.3..-22 MHz.
    assert!(
        !m35.vibrational_states.is_empty() && !m36.vibrational_states.is_empty(),
        "87Rb 35S and 36S must support bound vibrational states"
    );
    let outer35 = m35
        .vibrational_states
        .iter()
        .find(|v| v.mean_r_a0 > 1700.0)
        .expect("missing 87Rb 35S outer-lobe dimer state near 1880 a0");
    let outer36 = m36
        .vibrational_states
        .iter()
        .find(|v| v.mean_r_a0 > 1850.0)
        .expect("missing 87Rb 36S outer-lobe dimer state near 2020 a0");
    assert!(
        outer35.binding_energy_mhz < -15.0 && outer35.binding_energy_mhz > -35.0,
        "87Rb 35S outer-lobe binding={:.2} MHz vs Bendkowsky 2009 (-24.5 MHz)",
        outer35.binding_energy_mhz
    );
    assert!(
        outer36.binding_energy_mhz < -12.0 && outer36.binding_energy_mhz > -30.0,
        "87Rb 36S outer-lobe binding={:.2} MHz vs Bendkowsky 2009 (-19.3 MHz)",
        outer36.binding_energy_mhz
    );
    assert!(
        outer35.binding_energy_mhz.abs() > outer36.binding_energy_mhz.abs(),
        "35S binding |{:.2}| must exceed 36S binding |{:.2}| (nu^-6 scaling)",
        outer35.binding_energy_mhz,
        outer36.binding_energy_mhz
    );

    // Giant trilobite PEC (GHz-scale deep well) & kilodebye permanent electric dipole
    assert!(
        m35.trilobite_well_depth_ghz < -0.5,
        "87Rb n=32 trilobite well={:.3} GHz should exceed 0.5 GHz depth",
        m35.trilobite_well_depth_ghz
    );
    assert!(
        m35.trilobite_max_dipole_debye > 500.0,
        "87Rb n=32 trilobite permanent dipole={:.1} D should exceed 500 Debye",
        m35.trilobite_max_dipole_debye
    );
}

#[test]
fn test_divalent_sr88_yb174_and_cs133_pwave_molecules() {
    // 1. 88Sr 30_3S1 (DeSalvo et al., PRA 92, 031403(R) (2015))
    let sr88 = DivalentAtom::new(load_atom("88Sr").unwrap()).unwrap();
    let cfg_sr = MoleculeConfig::new(ScatteringParams::for_species("88Sr").unwrap());
    let m_sr = compute_divalent_rydberg_molecule(
        &sr88,
        (30, 0, 1, 1.0),
        sr88.data.mass_amu.value,
        &cfg_sr,
    )
    .unwrap();
    assert!(
        !m_sr.vibrational_states.is_empty()
            && m_sr.vibrational_states[0].binding_energy_mhz < -8.0
            && m_sr.vibrational_states[0].binding_energy_mhz > -60.0,
        "88Sr 30_3S1 must support bound vibrational state matching DeSalvo 2015, got {:?}",
        m_sr.vibrational_states
    );
    assert!(m_sr.trilobite_max_dipole_debye > 400.0);

    // 2. 174Yb 35_1S0 divalent Rydberg molecule
    let yb174 = DivalentAtom::new(load_atom("174Yb").unwrap()).unwrap();
    let cfg_yb = MoleculeConfig::new(ScatteringParams::for_species("174Yb").unwrap());
    let m_yb = compute_divalent_rydberg_molecule(
        &yb174,
        (35, 0, 0, 0.0),
        yb174.data.mass_amu.value,
        &cfg_yb,
    )
    .unwrap();
    assert!(
        !m_yb.vibrational_states.is_empty() && m_yb.vibrational_states[0].binding_energy_mhz < -2.0,
        "174Yb 35_1S0 must support bound vibrational state, got {:?}",
        m_yb.vibrational_states
    );

    // 3. 133Cs 32S1/2 p-wave shape-resonance ablation (include_p_wave=true vs false)
    let cs133 = AlkaliAtom::new_with_cache(load_atom("133Cs").unwrap(), None).unwrap();
    let mut cfg_cs_full = MoleculeConfig::new(ScatteringParams::for_species("133Cs").unwrap());
    cfg_cs_full.steps = 120;
    let mut cfg_cs_swave = cfg_cs_full.clone();
    cfg_cs_swave.include_p_wave = false;
    let m_cs_full = compute_alkali_rydberg_molecule(
        &cs133,
        (32, 0, 0.5),
        cs133.data.mass_amu.value,
        &cfg_cs_full,
    )
    .unwrap();
    let m_cs_s = compute_alkali_rydberg_molecule(
        &cs133,
        (32, 0, 0.5),
        cs133.data.mass_amu.value,
        &cfg_cs_swave,
    )
    .unwrap();
    assert!(
        (m_cs_full.trilobite_well_depth_ghz - m_cs_s.trilobite_well_depth_ghz).abs() > 0.1
            || (m_cs_full.target_well_depth_mhz - m_cs_s.target_well_depth_mhz).abs() > 0.5,
        "133Cs low-energy p-wave shape resonance must measurably modify sub-Le-Roy PECs"
    );
}
