use fugu::pair::{compute_pair_interaction_ext, PairConfig};
use fugu::{
    compute_pair_3d, load_atom, solve_single_atom_3d, AlkaliAtom, DivalentAtom, DivalentPairConfig,
    FieldGeometry3D, HyperfineMqdtAtom, HyperfinePairConfig, Pair3DConfig, SingleAtomManifold,
};

fn euler_so3(alpha: f64, beta: f64, gamma: f64) -> [[f64; 3]; 3] {
    let (sa, ca) = alpha.sin_cos();
    let (sb, cb) = beta.sin_cos();
    let (sg, cg) = gamma.sin_cos();
    [
        [ca * cb, ca * sb * sg - sa * cg, ca * sb * cg + sa * sg],
        [sa * cb, sa * sb * sg + ca * cg, sa * sb * cg - ca * sg],
        [-sb, cb * sg, cb * cg],
    ]
}

fn mat_vec3(q: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        q[0][0] * v[0] + q[0][1] * v[1] + q[0][2] * v[2],
        q[1][0] * v[0] + q[1][1] * v[1] + q[1][2] * v[2],
        q[2][0] * v[0] + q[2][1] * v[1] + q[2][2] * v[2],
    ]
}

#[test]
fn test_exact_so3_rotational_invariance_3d_noncollinear_fields_and_pair() {
    // E, B, and the internuclear axis span all three Cartesian dimensions.
    let e_vec: [f64; 3] = [1.4, -0.9, 1.1]; // V/cm
    let b_vec: [f64; 3] = [-18.0, 24.0, 32.0]; // Gauss
    let b_norm = (b_vec[0].powi(2) + b_vec[1].powi(2) + b_vec[2].powi(2)).sqrt();
    let b_hat = [b_vec[0] / b_norm, b_vec[1] / b_norm, b_vec[2] / b_norm];

    let geom0 = FieldGeometry3D {
        e_vec_v_cm: e_vec,
        b_vec_gauss: b_vec,
        theta_deg: 47.0,
        phi_deg: 31.0,
        quantization_axis: Some(b_hat),
    };
    let q_rot = euler_so3(1.13, 0.77, -0.62);
    let geom1 = geom0.rotate(&q_rot);

    // The 25P3/2 target has a quadrupole moment and Stark and Zeeman response.
    let li = AlkaliAtom::new(load_atom("7Li").unwrap()).unwrap();
    let m_li = SingleAtomManifold::from_alkali(&li, (25, 1, 1.5, 1.5), 1, 2, true).unwrap();

    // Single-atom 3D SO(3) invariance: energy, overlap, induced dipole vector, magnetic moment vector
    let s0 =
        solve_single_atom_3d(&m_li, geom0.e_vec_v_cm, geom0.b_vec_gauss, geom0.quantization_axis);
    let s1 =
        solve_single_atom_3d(&m_li, geom1.e_vec_v_cm, geom1.b_vec_gauss, geom1.quantization_axis);

    assert!(
        (s0.energy_shift_mhz - s1.energy_shift_mhz).abs() < 1.0e-8,
        "Single-atom 3D shift not SO(3)-invariant: {:.12} vs {:.12} MHz",
        s0.energy_shift_mhz,
        s1.energy_shift_mhz
    );
    assert!(
        (s0.target_overlap_sq - s1.target_overlap_sq).abs() < 1.0e-9,
        "Single-atom overlap not SO(3)-invariant: {:.12} vs {:.12}",
        s0.target_overlap_sq,
        s1.target_overlap_sq
    );
    assert!(s0.induced_dipole_ea0.iter().any(|d| d.abs() > 1.0e-3));
    assert!(s0.magnetic_moment_mub.iter().any(|mu| mu.abs() > 0.1));
    let d_expected = mat_vec3(&q_rot, s0.induced_dipole_ea0);
    let mu_expected = mat_vec3(&q_rot, s0.magnetic_moment_mub);
    for axis in 0..3 {
        assert!(
            (s1.induced_dipole_ea0[axis] - d_expected[axis]).abs() < 1.0e-6,
            "Induced 3D dipole axis {axis} failed SO(3) covariance: {:?} vs {:?}",
            s1.induced_dipole_ea0,
            d_expected
        );
        assert!(
            (s1.magnetic_moment_mub[axis] - mu_expected[axis]).abs() < 1.0e-8,
            "Magnetic moment axis {axis} failed SO(3) covariance: {:?} vs {:?}",
            s1.magnetic_moment_mub,
            mu_expected
        );
    }

    // Rotate the order-5 pair Hamiltonian along with the fields.
    let mut cfg0 = Pair3DConfig::new(geom0, 5, 0.35, 0.6, 2, 2.0);
    cfg0.max_basis = 48;
    let mut cfg1 = cfg0.clone();
    cfg1.geometry = geom1;

    let p0 = compute_pair_3d(&m_li, &m_li, &cfg0).unwrap();
    assert!(p0.c5_ghz_um5.abs() > 1.0e-6);
    assert!(p0.c6_ghz_um6.abs() > 1.0e-3);
    assert!(p0.c8_ghz_um8.abs() > 1.0e-5);
    assert!(p0.curve[0].energy_shift_mhz.abs() > 1.0);
    let p1 = compute_pair_3d(&m_li, &m_li, &cfg1).unwrap();

    assert!(
        (p0.c5_ghz_um5 - p1.c5_ghz_um5).abs() < 1.0e-8,
        "Order-5 C5 not SO(3)-invariant: {:.10} vs {:.10}",
        p0.c5_ghz_um5,
        p1.c5_ghz_um5
    );
    assert!(
        (p0.c6_ghz_um6 - p1.c6_ghz_um6).abs() < 1.0e-6 * p0.c6_ghz_um6.abs().max(1.0),
        "C6 not SO(3)-invariant: {:.10} vs {:.10}",
        p0.c6_ghz_um6,
        p1.c6_ghz_um6
    );
    assert!(
        (p0.c8_ghz_um8 - p1.c8_ghz_um8).abs() < 1.0e-6 * p0.c8_ghz_um8.abs().max(1.0),
        "C8 not SO(3)-invariant: {:.10} vs {:.10}",
        p0.c8_ghz_um8,
        p1.c8_ghz_um8
    );
    for (pt0, pt1) in p0.curve.iter().zip(p1.curve.iter()) {
        assert!(
            (pt0.energy_shift_mhz - pt1.energy_shift_mhz).abs() < 1.0e-4,
            "Pair V(R={:.2} um) not SO(3)-invariant: {:.8} vs {:.8} MHz",
            pt0.r_um,
            pt0.energy_shift_mhz,
            pt1.energy_shift_mhz
        );
    }

    // Check rotational invariance for the hyperfine-coupled 171Yb S, F=1/2 pair as well.
    let yb171 = HyperfineMqdtAtom::new(load_atom("171Yb").unwrap()).unwrap();
    let lv = yb171.find_level(0, 0.5, Some(11.4), 12).unwrap();
    let m_yb = SingleAtomManifold::from_hyperfine(&yb171, &lv, -0.5, 2, 1, false).unwrap();
    let mut cfg_y0 = Pair3DConfig::new(geom0, 3, 0.15, 0.25, 2, 2.0);
    cfg_y0.max_basis = 48;
    let mut cfg_y1 = cfg_y0.clone();
    cfg_y1.geometry = geom1;
    let py0 = compute_pair_3d(&m_yb, &m_yb, &cfg_y0).unwrap();
    assert!(py0.c6_ghz_um6.abs() > 1.0e-8);
    assert!(py0.curve[0].energy_shift_mhz.abs() > 1.0);
    let py1 = compute_pair_3d(&m_yb, &m_yb, &cfg_y1).unwrap();
    assert!(
        (py0.c6_ghz_um6 - py1.c6_ghz_um6).abs() < 1.0e-5 * py0.c6_ghz_um6.abs().max(1.0),
        "171Yb 3D C6 not SO(3)-invariant: {:.8} vs {:.8}",
        py0.c6_ghz_um6,
        py1.c6_ghz_um6
    );
    assert!(
        (py0.curve[0].energy_shift_mhz - py1.curve[0].energy_shift_mhz).abs() < 1.0e-4,
        "171Yb 3D V(R) not SO(3)-invariant: {:.8} vs {:.8}",
        py0.curve[0].energy_shift_mhz,
        py1.curve[0].energy_shift_mhz
    );
}

#[test]
fn test_crossed_fields_produce_tensor_stark_shift() {
    let sr88 = DivalentAtom::new(load_atom("88Sr").unwrap()).unwrap();
    let state = (13, 2, 0, 2.0, 2.0);
    let field_basis = SingleAtomManifold::from_divalent(&sr88, state, 0, 2, false).unwrap();

    // Crossed and parallel fields produce different Stark shifts.
    let s_par = solve_single_atom_3d(&field_basis, [0.0, 0.0, 30.0], [0.0, 0.0, 40.0], None);
    let s_perp = solve_single_atom_3d(&field_basis, [30.0, 0.0, 0.0], [0.0, 0.0, 40.0], None);
    assert!(
        (s_par.energy_shift_mhz - s_perp.energy_shift_mhz).abs() > 0.2,
        "E || B ({:.3} MHz) and E perp B ({:.3} MHz) must differ via tensor polarizability",
        s_par.energy_shift_mhz,
        s_perp.energy_shift_mhz
    );
    assert!(
        s_perp.induced_dipole_ea0[0].abs() > 1.0 && s_perp.induced_dipole_ea0[2].abs() < 1.0e-6,
        "E along x must induce x-dipole, got {:?}",
        s_perp.induced_dipole_ea0
    );
}

#[test]
fn test_divalent_pair_matches_collinear_limit() {
    let sr88 = DivalentAtom::new(load_atom("88Sr").unwrap()).unwrap();
    let state = (13, 2, 0, 2.0, 2.0);
    let m_sr = SingleAtomManifold::from_divalent(&sr88, state, 0, 3, true).unwrap();
    let mut dcfg = DivalentPairConfig::homonuclear(state, 35.0, 25.0, 0.3, 0.45, 2, 2.0);
    dcfg.dn = 3;
    dcfg.l_max = 3;
    dcfg.multipole_order = 5;
    dcfg.max_basis = 48;
    let p_div = sr88.compute_pair_interaction_ext(&dcfg).unwrap();

    let mut cfg3d =
        Pair3DConfig::new(FieldGeometry3D::collinear(0.0, 25.0, 35.0), 5, 0.3, 0.45, 2, 2.0);
    cfg3d.max_basis = 48;
    let p_3d = compute_pair_3d(&m_sr, &m_sr, &cfg3d).unwrap();

    assert!(p_div.c5_ghz_um5.abs() > 1.0e-8);
    assert!(p_div.c6_ghz_um6.abs() > 1.0e-7);
    assert!(p_div.curve[0].energy_shift_mhz.abs() > 1.0);
    assert!(
        (p_div.c5_ghz_um5 - p_3d.c5_ghz_um5).abs() < 1.0e-5,
        "Collinear C5 mismatch: {:.6e} vs {:.6e}",
        p_div.c5_ghz_um5,
        p_3d.c5_ghz_um5
    );
    assert!(
        (p_div.c6_ghz_um6 - p_3d.c6_ghz_um6).abs() / p_div.c6_ghz_um6.abs().max(1.0) < 0.01,
        "Collinear C6 mismatch: {:.6e} vs {:.6e}",
        p_div.c6_ghz_um6,
        p_3d.c6_ghz_um6
    );
    assert!(
        (p_div.curve[0].energy_shift_mhz - p_3d.curve[0].energy_shift_mhz).abs()
            / p_div.curve[0].energy_shift_mhz.abs().max(1.0)
            < 0.02,
        "Collinear V(0.3 um) mismatch: {:.4} vs {:.4}",
        p_div.curve[0].energy_shift_mhz,
        p_3d.curve[0].energy_shift_mhz
    );
}

#[test]
fn test_hyperfine_pair_matches_collinear_limit() {
    let yb171 = HyperfineMqdtAtom::new(load_atom("171Yb").unwrap()).unwrap();
    let lv = yb171.find_level(0, 0.5, Some(11.4), 12).unwrap();
    let mut hcfg = HyperfinePairConfig::homonuclear(&lv, -0.5, 90.0, 4.88, 0.15, 0.25, 2, 2.0);
    hcfg.dn = 3;
    hcfg.l_max = 1;
    hcfg.max_basis = 48;
    let p_hf = yb171.compute_pair_interaction_ext(&hcfg).unwrap();

    let m_yb = SingleAtomManifold::from_hyperfine(&yb171, &lv, -0.5, 3, 1, false).unwrap();
    let mut cfg_hf3d =
        Pair3DConfig::new(FieldGeometry3D::collinear(0.0, 4.88, 90.0), 3, 0.15, 0.25, 2, 2.0);
    cfg_hf3d.max_basis = 48;
    let p_hf3d = compute_pair_3d(&m_yb, &m_yb, &cfg_hf3d).unwrap();
    assert!(p_hf.c6_ghz_um6.abs() > 1.0e-8);
    assert!(
        (p_hf.c6_ghz_um6 - p_hf3d.c6_ghz_um6).abs() / p_hf.c6_ghz_um6.abs() < 0.01,
        "171Yb collinear C6 mismatch: {:.6e} vs {:.6e}",
        p_hf.c6_ghz_um6,
        p_hf3d.c6_ghz_um6
    );
}

#[test]
fn test_heteronuclear_divalent_and_mixed_species_pairs_and_swap_symmetry() {
    let li7 = AlkaliAtom::new(load_atom("7Li").unwrap()).unwrap();
    let sr88 = DivalentAtom::new(load_atom("88Sr").unwrap()).unwrap();
    let yb174 = DivalentAtom::new(load_atom("174Yb").unwrap()).unwrap();
    let yb171 = HyperfineMqdtAtom::new(load_atom("171Yb").unwrap()).unwrap();

    let m_li = SingleAtomManifold::from_alkali(&li7, (70, 0, 0.5, 0.5), 1, 2, true).unwrap();
    let m_sr = SingleAtomManifold::from_divalent(&sr88, (60, 0, 0, 0.0, 0.0), 0, 2, true).unwrap();
    let m_yb174 =
        SingleAtomManifold::from_divalent(&yb174, (60, 0, 0, 0.0, 0.0), 0, 1, false).unwrap();
    let lv_171 = yb171.find_level(0, 0.5, Some(54.284), 54).unwrap();
    let m_yb171 = SingleAtomManifold::from_hyperfine(&yb171, &lv_171, -0.5, 2, 1, false).unwrap();

    let mut cfg =
        Pair3DConfig::new(FieldGeometry3D::collinear(0.0, 0.0, 30.0), 3, 3.0, 8.0, 2, 2.0);
    cfg.max_basis = 48;

    // 1. Divalent + Divalent (88Sr 60_1S0 + 174Yb 60_1S0) with exact (A, B) == (B, A) swap symmetry
    let p_sr_yb = compute_pair_3d(&m_sr, &m_yb174, &cfg).unwrap();
    let p_yb_sr = compute_pair_3d(&m_yb174, &m_sr, &cfg).unwrap();
    assert_eq!(p_sr_yb.species, "88Sr");
    assert_eq!(p_sr_yb.species2, "174Yb");
    assert!(p_sr_yb.c6_ghz_um6.is_finite() && p_sr_yb.c6_ghz_um6.abs() > 1.0);
    assert!(
        (p_sr_yb.c6_ghz_um6 - p_yb_sr.c6_ghz_um6).abs() < 1.0e-8,
        "88Sr+174Yb C6 swap symmetry broken: {:.8} vs {:.8}",
        p_sr_yb.c6_ghz_um6,
        p_yb_sr.c6_ghz_um6
    );
    assert!(
        (p_sr_yb.curve[0].energy_shift_mhz - p_yb_sr.curve[0].energy_shift_mhz).abs() < 1.0e-6,
        "88Sr+174Yb V(R) swap symmetry broken"
    );
    assert!((p_sr_yb.le_roy_radius_um - p_yb_sr.le_roy_radius_um).abs() < 1.0e-12);

    // 2. Alkali + Even Divalent (7Li 70S1/2 + 88Sr 60_1S0) + order 5
    let mut cfg5 = cfg.clone();
    cfg5.multipole_order = 5;
    let p_li_sr = compute_pair_3d(&m_li, &m_sr, &cfg5).unwrap();
    let p_sr_li = compute_pair_3d(&m_sr, &m_li, &cfg5).unwrap();
    assert_eq!(p_li_sr.species, "7Li");
    assert_eq!(p_li_sr.species2, "88Sr");
    assert!(p_li_sr.c6_ghz_um6.is_finite() && p_li_sr.c6_ghz_um6.abs() > 1.0);
    assert!(p_li_sr.c8_ghz_um8.is_finite() && p_li_sr.c8_ghz_um8.abs() > 0.1);
    assert!(
        (p_li_sr.c6_ghz_um6 - p_sr_li.c6_ghz_um6).abs() < 1.0e-8,
        "7Li+88Sr C6 swap symmetry broken"
    );

    // 3. Alkali + Hyperfine Divalent (7Li 70S1/2 + 171Yb 54.28_S_F1/2)
    let p_li_yb = compute_pair_3d(&m_li, &m_yb171, &cfg).unwrap();
    assert_eq!(p_li_yb.species, "7Li");
    assert_eq!(p_li_yb.species2, "171Yb");
    assert!(p_li_yb.c6_ghz_um6.is_finite() && p_li_yb.c6_ghz_um6.abs() > 1.0);
}

#[test]
fn test_heteronuclear_hyperfine_pairs_and_swap_symmetry() {
    let yb171 = HyperfineMqdtAtom::new(load_atom("171Yb").unwrap()).unwrap();
    let yb173 = HyperfineMqdtAtom::new(load_atom("173Yb").unwrap()).unwrap();
    let sr87 = HyperfineMqdtAtom::new(load_atom("87Sr").unwrap()).unwrap();

    let lv_171 = yb171.find_level(0, 0.5, Some(54.284), 54).unwrap();
    let m_yb171 = SingleAtomManifold::from_hyperfine(&yb171, &lv_171, -0.5, 2, 1, false).unwrap();
    let lv_173 = yb173.find_level(0, 2.5, Some(54.3), 54).unwrap();
    let m_yb173 = SingleAtomManifold::from_hyperfine(&yb173, &lv_173, 2.5, 2, 1, false).unwrap();
    let lv_sr87 = sr87.find_level(0, 4.5, Some(60.7), 60).unwrap();
    let m_sr87 = SingleAtomManifold::from_hyperfine(&sr87, &lv_sr87, 4.5, 2, 1, false).unwrap();

    let mut cfg =
        Pair3DConfig::new(FieldGeometry3D::collinear(0.0, 0.0, 30.0), 3, 3.0, 8.0, 2, 2.0);
    cfg.max_basis = 48;

    // Pair two fermionic Yb isotopes.
    let p_171_173 = compute_pair_3d(&m_yb171, &m_yb173, &cfg).unwrap();
    assert_eq!(p_171_173.species, "171Yb");
    assert_eq!(p_171_173.species2, "173Yb");
    assert!(p_171_173.c6_ghz_um6.is_finite() && p_171_173.c6_ghz_um6.abs() > 0.5);

    // Check Förster channels and swap symmetry for fermionic Yb and Sr.
    let p_171_sr87 = compute_pair_3d(&m_yb171, &m_sr87, &cfg).unwrap();
    let p_sr87_171 = compute_pair_3d(&m_sr87, &m_yb171, &cfg).unwrap();
    assert_eq!(p_171_sr87.species, "171Yb");
    assert_eq!(p_171_sr87.species2, "87Sr");
    assert!(p_171_sr87.c6_ghz_um6.is_finite());
    assert!(
        p_171_sr87.top_forster_channels.first().is_some_and(|ch| ch.c6_contrib_ghz_um6.abs() > 2.0),
        "171Yb + 87Sr should resolve strong opposing Forster channels: {:?}",
        p_171_sr87.top_forster_channels
    );
    assert!(
        (p_171_sr87.c6_ghz_um6 - p_sr87_171.c6_ghz_um6).abs() < 1.0e-8,
        "171Yb + 87Sr swap symmetry broken: {:.8} vs {:.8}",
        p_171_sr87.c6_ghz_um6,
        p_sr87_171.c6_ghz_um6
    );
}

#[test]
fn test_order5_pair_matches_collinear_and_azimuthal_invariants() {
    let li = AlkaliAtom::new(load_atom("7Li").unwrap()).unwrap();

    // 1. Compare order-5 `7Li 35D3/2 (mj=+3/2)` between `pair.rs` and `pair_3d.rs` at theta=0.
    let res_col = compute_pair_interaction_ext(&PairConfig {
        atom1: &li,
        state1: (35, 2, 1.5, 1.5),
        atom2: &li,
        state2: (35, 2, 1.5, 1.5),
        theta_deg: 0.0,
        e_field_v_cm: 0.0,
        b_field_gauss: 0.0,
        multipole_order: 5,
        r_min_um: 1.0,
        r_max_um: 2.0,
        steps: 2,
        omega_mhz: 2.0,
        dn_cut: 1,
    });
    assert!(res_col.truncation_est_c6_ghz_um6.is_some());
    assert!(res_col.truncation_est_rel.is_some_and(|r| r >= 0.0 && r.is_finite()));

    // The target shell already contains the dipole and octupole channels.
    let man = SingleAtomManifold::from_alkali(&li, (35, 2, 1.5, 1.5), 0, 5, true).unwrap();
    let cfg_z = Pair3DConfig {
        geometry: FieldGeometry3D {
            e_vec_v_cm: [0.0, 0.0, 0.0],
            b_vec_gauss: [0.0, 0.0, 0.0],
            theta_deg: 0.0,
            phi_deg: 0.0,
            quantization_axis: None,
        },
        multipole_order: 5,
        r_min_um: 1.0,
        r_max_um: 2.0,
        steps: 2,
        omega_mhz: 2.0,
        max_basis: 48,
        pair_window_ghz: 2.0,
    };
    let res_3d = compute_pair_3d(&man, &man, &cfg_z).unwrap();
    assert!(res_3d.truncation_est_c6_ghz_um6.is_some());
    assert!(res_3d.truncation_est_rel.is_some_and(|r| r >= 0.0 && r.is_finite()));

    assert!(res_col.c5_ghz_um5.abs() > 1.0e-3);
    assert!(res_col.c6_ghz_um6.abs() > 0.1);
    assert!(res_col.c8_ghz_um8.abs() > 1.0e-2);
    eprintln!(
        "[order-5 7Li 35D3/2] pair.rs: C5={:.4}, C6={:.4}, C8={:.4} | pair_3d: C5={:.4}, C6={:.4}, C8={:.4} | trunc_rel={:.3e}",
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
    assert!(r_p0.c8_ghz_um8.abs() > 1.0e-2);
    assert!(r_p0.curve[0].energy_shift_mhz.abs() > 1.0);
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
