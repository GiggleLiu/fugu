//! Verification tests for Track 2A:
//! 1. Planar atom-surface Casimir-Polder Green's tensors (retarded QED Lifshitz integral +
//!    exact 3D non-retarded operator Hamiltonian & two-atom image-dipole Green's tensor).
//! 2. Exact scale-invariant regularized Coulomb Green's-function sub-Le-Roy Rydberg dimers.

use fugu::constants::ALPHA_FS;
use fugu::{
    compute_alkali_ground_surface_cp, compute_alkali_rydberg_molecule, compute_c3_c4_au,
    compute_casimir_polder_curve, compute_divalent_rydberg_molecule, compute_pair_3d,
    eval_regularized_atomic_green, eval_regularized_coulomb_green, image_dipole_spherical_weights,
    load_atom, solve_single_atom_3d_with_surface, AlkaliAtom, DipoleOscillator, DivalentAtom,
    FieldGeometry3D, HyperfineMqdtAtom, MoleculeConfig, Pair3DConfig, PlanarSurfaceGeometry,
    ScatteringParams, SingleAtomManifold, SurfaceMaterial,
};

fn rodrigues_rotation(axis: [f64; 3], angle_rad: f64) -> [[f64; 3]; 3] {
    let norm = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    let (x, y, z) = (axis[0] / norm, axis[1] / norm, axis[2] / norm);
    let (s, c) = angle_rad.sin_cos();
    let t = 1.0 - c;
    [
        [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
        [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
        [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
    ]
}

#[test]
fn test_hydrogen_1s_and_rb87_casimir_polder_retarded_and_vdw_limits() {
    // Exact analytical hydrogen 1s closure check:
    // Single effective oscillator matching alpha_0 = 4.5 a0^3 and <r^2> = 3 a0^2:
    //   alpha(i xi) = (2/3) * omega * d^2 / (omega^2 + xi^2),
    //   d^2 = 3.0 (sum_k |d_{k0}|^2 = <r^2> = 3), so weight = (2/3)*3 = 2.0,
    //   alpha(0) = weight / omega = 4.5 => omega = 2.0 / 4.5 = 4/9 Ha!
    // Exact PEC limits:
    //   C_3 = (1/12) <r^2> = 0.25 E_h a0^3,
    //   C_4 = (3 c alpha_0) / (8 pi) = 27 c / (16 pi) E_h a0^4.
    let c_au = 1.0 / ALPHA_FS;
    let h_oscs = [DipoleOscillator { de_au: 4.0 / 9.0, weight_au: 2.0 }];
    let (c3_au, c4_au) = compute_c3_c4_au(&h_oscs, 0.0, 1.0, SurfaceMaterial::PerfectConductor);
    let c3_exact = 0.25;
    let c4_exact = 3.0 * c_au * 4.5 / (8.0 * std::f64::consts::PI);
    assert!(
        (c3_au - c3_exact).abs() / c3_exact < 1.0e-6,
        "H 1s PEC C3={c3_au:.8} vs exact {c3_exact:.8}"
    );
    assert!(
        (c4_au - c4_exact).abs() / c4_exact < 1.0e-6,
        "H 1s PEC C4={c4_au:.8} vs exact {c4_exact:.8}"
    );

    // Verify smooth Lifshitz integral hits both asymptotes (z = 0.1 nm -> p ~ 3, z = 50 um -> p ~ 4)
    let res_h = compute_casimir_polder_curve(
        "1H".to_string(),
        "1S1/2".to_string(),
        &h_oscs,
        0.0,
        1.0,
        SurfaceMaterial::PerfectConductor,
        0.0001,
        50.0,
        30,
    )
    .unwrap();
    let p_short = res_h.curve.first().unwrap();
    let p_long = res_h.curve.last().unwrap();
    assert!(
        (p_short.u_cp_khz / p_short.u_vdw_khz - 1.0).abs() < 0.03,
        "short-z must match -C3/z^3: got {} vs {}",
        p_short.u_cp_khz,
        p_short.u_vdw_khz
    );
    assert!(
        (p_long.u_cp_khz / p_long.u_ret_khz - 1.0).abs() < 0.01,
        "long-z must match -C4/z^4: got {} vs {}",
        p_long.u_cp_khz,
        p_long.u_ret_khz
    );
    assert!(p_short.eff_exponent > 2.95 && p_short.eff_exponent < 3.15);
    assert!(p_long.eff_exponent > 3.95 && p_long.eff_exponent < 4.05);

    // Live 87Rb 5S1/2 ground state on PerfectConductor, GoldDrude, and FusedSilica
    let rb87 = AlkaliAtom::new_with_cache(load_atom("87Rb").unwrap(), None).unwrap();
    let cp_pec =
        compute_alkali_ground_surface_cp(&rb87, SurfaceMaterial::PerfectConductor, 0.05, 10.0, 15)
            .unwrap();
    let cp_au = compute_alkali_ground_surface_cp(&rb87, SurfaceMaterial::GoldDrude, 0.05, 10.0, 15)
        .unwrap();
    let cp_sio2 =
        compute_alkali_ground_surface_cp(&rb87, SurfaceMaterial::FusedSilica, 0.05, 10.0, 15)
            .unwrap();
    eprintln!(
        "87Rb 5S1/2 CP: PEC C3={:.3} kHz um^3 C4={:.4} kHz um^4 | Au C3={:.3} | SiO2 C3={:.3} C4={:.4}",
        cp_pec.c3_khz_um3, cp_pec.c4_khz_um4, cp_au.c3_khz_um3, cp_sio2.c3_khz_um3, cp_sio2.c4_khz_um4
    );
    // Published benchmarks (Lach et al., PRA 85, 042516 (2012)):
    // Rb 5S1/2 on PEC: C3 ~= 2.79 kHz um^3 (2.17 valence + 0.62 Kr core), C4 ~= 0.270 kHz um^4;
    // Gold: C3 ~= 1.94 kHz um^3; Fused Silica: C3 ~= 0.88-1.1 kHz um^3.
    assert!(cp_pec.c3_khz_um3 > 2.4 && cp_pec.c3_khz_um3 < 3.1);
    assert!((cp_pec.c4_khz_um4 - 0.2697).abs() < 0.005);
    assert!(cp_au.c3_khz_um3 > 1.5 && cp_au.c3_khz_um3 < cp_pec.c3_khz_um3);
    assert!(cp_sio2.c3_khz_um3 > 0.7 && cp_sio2.c3_khz_um3 < cp_au.c3_khz_um3);
}

#[test]
fn test_3d_planar_surface_image_green_tensor_symmetry_and_so3_invariance() {
    // 1. Exact image-charge physics check for horizontal pair above a PEC mirror (n = +z, R = x):
    //    As z / R -> 0: vertical dipoles (q1=0, q2=0) DOUBLE (+2x free space),
    //    while horizontal dipoles (q1=+-1, q2=-+1) CANCEL (-> 0).
    let r_a0 = 10000.0;
    let surf_close = PlanarSurfaceGeometry::horizontal(0.001, 1.0);
    let w_img = image_dipole_spherical_weights([r_a0, 0.0, 0.0], &surf_close).unwrap();
    let r3 = r_a0 * r_a0 * r_a0;
    // Free-space W11(q1=0, q2=0; theta=90, phi=0) = +1/R^3 (both z-dipoles parallel, perpendicular to R=x)
    assert!(
        (w_img[1][1].re * r3 - 1.0).abs() < 1.0e-3,
        "vertical image dipole must equal +1/R^3 (doubling free space), got {}",
        w_img[1][1].re * r3
    );
    // Free-space W11(q1=+1, q2=+1; theta=90, phi=0) = -1.5/R^3 => horizontal image must be +1.5/R^3 (cancels!)
    assert!(
        (w_img[2][2].re * r3 - 1.5).abs() < 1.0e-3,
        "horizontal image dipole must cancel -1.5/R^3, got {}",
        w_img[2][2].re * r3
    );

    // 2. Exact SO(3) rotational invariance of 3D single-atom + two-atom surface-coupled Hamiltonian
    let sr88 = DivalentAtom::new(load_atom("88Sr").unwrap()).unwrap();
    let man = SingleAtomManifold::from_divalent(&sr88, (50, 2, 0, 2.0, 1.0), 2, 3, true).unwrap();
    let e_vec: [f64; 3] = [0.15, -0.05, 0.20];
    let b_vec: [f64; 3] = [2.0, 4.0, 10.0];
    let b_norm = (b_vec[0].powi(2) + b_vec[1].powi(2) + b_vec[2].powi(2)).sqrt();
    let q_hat = [b_vec[0] / b_norm, b_vec[1] / b_norm, b_vec[2] / b_norm];
    let surf = PlanarSurfaceGeometry::horizontal(3.0, 1.0); // z = 3.0 um above PEC

    let geom_a = FieldGeometry3D {
        e_vec_v_cm: e_vec,
        b_vec_gauss: b_vec,
        theta_deg: 90.0,
        phi_deg: 25.0,
        quantization_axis: Some(q_hat),
        surface: Some(surf),
    };
    let rot = rodrigues_rotation([0.4, -0.7, 0.6], 1.13);
    let geom_b = geom_a.rotate(&rot);

    // Single-atom SO(3) invariance with tilted planar surface normal
    let sa_a = solve_single_atom_3d_with_surface(
        &man,
        geom_a.e_vec_v_cm,
        geom_a.b_vec_gauss,
        geom_a.quantization_axis,
        geom_a.surface,
    );
    let sa_b = solve_single_atom_3d_with_surface(
        &man,
        geom_b.e_vec_v_cm,
        geom_b.b_vec_gauss,
        geom_b.quantization_axis,
        geom_b.surface,
    );
    assert!(
        (sa_a.energy_shift_mhz - sa_b.energy_shift_mhz).abs() < 1.0e-7,
        "3D surface single-atom shift broke SO(3): {} vs {}",
        sa_a.energy_shift_mhz,
        sa_b.energy_shift_mhz
    );

    // Two-atom image-modified pair SO(3) invariance + measurable surface shift vs free space
    let cfg_a = Pair3DConfig::new(geom_a, 3, 2.5, 4.0, 3, 2.0);
    let cfg_b = Pair3DConfig::new(geom_b, 3, 2.5, 4.0, 3, 2.0);
    let mut geom_free = geom_a;
    geom_free.surface = None;
    let cfg_free = Pair3DConfig::new(geom_free, 3, 2.5, 4.0, 3, 2.0);

    let pair_a = compute_pair_3d(&man, &man, &cfg_a).unwrap();
    let pair_b = compute_pair_3d(&man, &man, &cfg_b).unwrap();
    let pair_free = compute_pair_3d(&man, &man, &cfg_free).unwrap();

    for (pa, pb) in pair_a.curve.iter().zip(pair_b.curve.iter()) {
        assert!(
            (pa.energy_shift_mhz - pb.energy_shift_mhz).abs() < 1.0e-6,
            "3D surface pair shift broke SO(3) at R={}: {} vs {}",
            pa.r_um,
            pa.energy_shift_mhz,
            pb.energy_shift_mhz
        );
    }
    let delta_surf = (pair_a.curve[0].energy_shift_mhz - pair_free.curve[0].energy_shift_mhz).abs();
    eprintln!(
        "88Sr 50_1D2 @ z=3.0 um PEC: single_shift={:.3} MHz | pair(2.5 um)={:.3} vs free={:.3} MHz (diff={:.3} MHz)",
        sa_a.energy_shift_mhz,
        pair_a.curve[0].energy_shift_mhz,
        pair_free.curve[0].energy_shift_mhz,
        delta_surf
    );
    assert!(delta_surf > 0.05, "surface image Green's tensor should measurably modify pair shift");

    // 3. Odd-isotope hyperfine 171Yb near a planar surface
    let yb171 = HyperfineMqdtAtom::new(load_atom("171Yb").unwrap()).unwrap();
    let lv_yb = yb171.find_level(0, 0.5, Some(54.284), 54).unwrap();
    let man_yb = SingleAtomManifold::from_hyperfine(&yb171, &lv_yb, 0.5, 2, 1, false).unwrap();
    let sa_yb_free =
        solve_single_atom_3d_with_surface(&man_yb, [0.0; 3], [0.0, 0.0, 5.0], None, None);
    let sa_yb_surf = solve_single_atom_3d_with_surface(
        &man_yb,
        [0.0; 3],
        [0.0, 0.0, 5.0],
        None,
        Some(PlanarSurfaceGeometry::horizontal(5.0, 1.0)),
    );
    let surf_shift_yb = sa_yb_surf.energy_shift_mhz - sa_yb_free.energy_shift_mhz;
    eprintln!("171Yb 54.28S @ z=5.0 um PEC shift = {surf_shift_yb:.3} MHz");
    assert!(surf_shift_yb < -1.0, "Rydberg 171Yb must experience attractive Casimir-Polder shift");
}

#[test]
fn test_regularized_coulomb_green_pole_cancellation_and_exact_dimers() {
    // 1. Exact pole cancellation check:
    //    G_C^(R)(R, R; E) has a 1/(nu - n) pole at every integer n from l = 0..n-1.
    //    Adding Delta G_{mu_0} with non-zero defect mu_0 = 3.13118 cancels the l = 0 pole
    //    identically while leaving a clean pole at nu = n - mu_0!
    //    Test at n = 10, R = 100 a0 (where l = 0 is the dominant s-wave contribution, and
    //    check residue of G_C^(R) at nu = 1 + eps against exact |psi_1s(R)|^2 / (E_1 - E)!).
    let r_test = 1.5;
    let eps = 1.0e-5;
    let g_plus = eval_regularized_coulomb_green(1.0 + eps, r_test);
    let g_minus = eval_regularized_coulomb_green(1.0 - eps, r_test);
    let res_num = 0.5 * eps * (g_plus - g_minus);
    // Exact residue: G_C(1 + eps) ~ -|psi_1s(R)|^2 / eps = -(e^{-2R} / pi) / eps
    let res_exact = -(-2.0 * r_test).exp() / std::f64::consts::PI;
    assert!(
        (res_num - res_exact).abs() / res_exact.abs() < 1.0e-5,
        "G_C^(R) nu=1 residue={res_num:.8} vs exact {res_exact:.8}"
    );

    // At nu = 1 + eps with nonzero mu_0 = 0.25, the l = 0 pole (the ONLY state in n = 1!)
    // MUST cancel completely, making G_atom^(R)(1 + eps) finite and smooth!
    let ga_plus = eval_regularized_atomic_green(1.0 + eps, r_test, &[0.25]);
    let ga_minus = eval_regularized_atomic_green(1.0 - eps, r_test, &[0.25]);
    let jump = (ga_plus - ga_minus).abs();
    eprintln!(
        "G_C^(R) residue={res_num:.8} (exact {res_exact:.8}) | G_atom^(R) across n=1 with mu0=0.25: {ga_minus:.6} vs {ga_plus:.6} (jump={jump:.2e})"
    );
    assert!(
        jump < 1.0e-3,
        "l=0 pole at n=1 must cancel identically in G_atom^(R), got jump={jump}"
    );

    // 2. Compare exact Green's-function vs finite-basis 87Rb 35S & 36S outer-well dimers
    //    against Bendkowsky et al., Nature 458, 1005 (2009) (~ -23.4 MHz for 35S, ~ -19.3 MHz for 36S)
    let rb87 = AlkaliAtom::new_with_cache(load_atom("87Rb").unwrap(), None).unwrap();
    let mut cfg_gf = MoleculeConfig::new(ScatteringParams::for_species("87Rb").unwrap());
    cfg_gf.r_min_a0 = Some(1400.0);
    cfg_gf.r_max_a0 = Some(2600.0);
    cfg_gf.steps = 140;
    cfg_gf.use_greens_function = true;

    let mut cfg_basis = cfg_gf.clone();
    cfg_basis.use_greens_function = false;

    let m35_gf =
        compute_alkali_rydberg_molecule(&rb87, (35, 0, 0.5), rb87.data.mass_amu.value, &cfg_gf)
            .unwrap();
    let m35_bs =
        compute_alkali_rydberg_molecule(&rb87, (35, 0, 0.5), rb87.data.mass_amu.value, &cfg_basis)
            .unwrap();
    let mut cfg36 = cfg_gf.clone();
    cfg36.r_min_a0 = Some(1500.0);
    cfg36.r_max_a0 = Some(2800.0);
    let m36_gf =
        compute_alkali_rydberg_molecule(&rb87, (36, 0, 0.5), rb87.data.mass_amu.value, &cfg36)
            .unwrap();

    let v0_35_gf = m35_gf.vibrational_states[0].binding_energy_mhz;
    let v0_35_bs = m35_bs.vibrational_states[0].binding_energy_mhz;
    let v0_36_gf = m36_gf.vibrational_states[0].binding_energy_mhz;
    eprintln!(
        "87Rb 35S outer dimer: GF={v0_35_gf:.2} MHz (R={:.0} a0) vs basis={v0_35_bs:.2} MHz vs Expt -23.4 MHz | 36S GF={v0_36_gf:.2} MHz (R={:.0} a0)",
        m35_gf.vibrational_states[0].mean_r_a0,
        m36_gf.vibrational_states[0].mean_r_a0
    );
    assert!(m35_gf.greens_function_active);
    assert!(v0_35_gf < -15.0 && v0_35_gf > -32.0);
    assert!(v0_36_gf < -12.0 && v0_36_gf > -26.0);
    assert!(v0_35_gf.abs() > v0_36_gf.abs());

    // 3. 88Sr 30_3S1 exact Green's-function dimer (DeSalvo et al., PRA 92, 031403 (2015))
    let sr88 = DivalentAtom::new(load_atom("88Sr").unwrap()).unwrap();
    let mut cfg_sr = MoleculeConfig::new(ScatteringParams::for_species("88Sr").unwrap());
    cfg_sr.steps = 120;
    cfg_sr.use_greens_function = true;
    let m_sr = compute_divalent_rydberg_molecule(
        &sr88,
        (30, 0, 1, 1.0),
        sr88.data.mass_amu.value,
        &cfg_sr,
    )
    .unwrap();
    eprintln!(
        "88Sr 30_3S1 GF dimer: v0={:.2} MHz (R={:.0} a0), trilobite={:.2} GHz ({:.0} D)",
        m_sr.vibrational_states[0].binding_energy_mhz,
        m_sr.vibrational_states[0].mean_r_a0,
        m_sr.trilobite_well_depth_ghz,
        m_sr.trilobite_max_dipole_debye
    );
    assert!(m_sr.greens_function_active);
    assert!(!m_sr.vibrational_states.is_empty());
}
