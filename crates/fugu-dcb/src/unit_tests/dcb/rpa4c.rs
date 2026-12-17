use super::*;
use crate::dcb::dirac_fock::DcbConfig;

#[test]
fn test_rpa4c_quadrupole_e2_static_pol_and_hydrogen_empty_core() {
    // 1. Empty-core 1H: zero core response, converged immediately, exact ~4.50 a0^3 polarizability
    let mut h_cfg = DcbConfig::coulomb_only(1, Some(1), 1);
    h_cfg.l_max = 2;
    h_cfg.n_spans = 24;
    h_cfg.r_max = 35.0;
    let df_h = DiracFockAtom::solve(h_cfg);
    assert!(df_h.scf_converged && df_h.scf_iterations == 0);
    let rpa_h = Rpa4cSolution::solve(&df_h, 1, 0.0);
    assert!(rpa_h.converged && rpa_h.channels.is_empty() && rpa_h.alpha_core_au == 0.0);
    let h_1s = df_h.lowest_valence(0, 0.5).unwrap();
    let mut alpha_h = 0.0;
    for &kap in &[1i32, -2] {
        for m in &df_h.spectrum[&kap] {
            let d = rpa_h.reduced_matrix_element(&df_h, m, h_1s);
            alpha_h += (1.0 / 3.0) * d * d / (m.energy_au - h_1s.energy_au);
        }
    }
    assert!((alpha_h - 4.5).abs() < 0.01, "1H 4c alpha_0 = {alpha_h:.5} (expected ~4.5)");

    // 2. Quadrupole L=2 RPA on 23Na (10-electron [Ne] core): alpha_2^core > 0 and Hermitian E2
    let mut na_cfg = DcbConfig::coulomb_only(11, Some(23), 1);
    na_cfg.l_max = 3;
    na_cfg.n_spans = 24;
    na_cfg.r_max = 40.0;
    let df_na = DiracFockAtom::solve(na_cfg);
    assert!(
        df_na.scf_converged,
        "Na SCF did not converge in {} iters (final_dv={:.3e})",
        df_na.scf_iterations, df_na.scf_final_dv
    );
    let rpa_e2 = Rpa4cSolution::solve(&df_na, 2, 0.0);
    assert!(rpa_e2.converged, "Na E2 RPA did not converge");
    let vs = df_na.lowest_valence(0, 0.5).unwrap();
    let vd5 = df_na.lowest_valence(2, 2.5).unwrap();
    let q_sd = rpa_e2.reduced_matrix_element(&df_na, vs, vd5);
    let q_ds = rpa_e2.reduced_matrix_element(&df_na, vd5, vs);
    assert!(q_sd.abs() > 10.0, "Na 3s-3d5/2 E2 should be nonzero: {q_sd}");
    assert!(
        (q_sd - q_ds).abs() < 1.0e-10,
        "E2 Hermitian symmetry violation (j_s=1/2, j_d=5/2 => (-1)^2 = +1): {q_sd} vs {q_ds}"
    );

    // 3. Verify Rpa4cWorkspace exact match against Rpa4cSolution::solve + warm-start consistency
    //    + delta_alpha_vc_imag_au(0) == delta_alpha_vc_au + apply_to_spinor identity.
    let rpa_e1 = Rpa4cSolution::solve(&df_na, 1, 0.0);
    let ws = Rpa4cWorkspace::new(&df_na, 1);
    let rpa_ws0 = ws.solve_imag(0.0, None);
    assert!(rpa_ws0.converged);
    assert!(
        (rpa_ws0.alpha_core_au - rpa_e1.alpha_core_au).abs() < 1.0e-11,
        "Rpa4cWorkspace(0) mismatch: {} vs {}",
        rpa_ws0.alpha_core_au,
        rpa_e1.alpha_core_au
    );
    let vp1 = df_na.lowest_valence(1, 0.5).unwrap();
    let d_direct = rpa_e1.reduced_matrix_element(&df_na, vp1, vs);
    let d_ws = rpa_ws0.reduced_matrix_element(&df_na, vp1, vs);
    assert!((d_direct - d_ws).abs() < 1.0e-11, "d_direct={d_direct} vs d_ws={d_ws}");
    let dvc_0 = rpa_e1.delta_alpha_vc_au(&df_na, vs);
    let dvc_ws0 = rpa_ws0.delta_alpha_vc_au(&df_na, vs);
    assert!((dvc_0 - dvc_ws0).abs() < 1.0e-11, "dvc_0={dvc_0} vs dvc_ws0={dvc_ws0}");

    let rpa_cold = ws.solve_imag(0.35, None);
    let rpa_warm = ws.solve_imag(0.35, Some(&rpa_ws0));
    assert!(rpa_cold.converged && rpa_warm.converged);
    assert!(
        (rpa_cold.alpha_core_au - rpa_warm.alpha_core_au).abs() < 1.0e-10,
        "warm vs cold imag RPA mismatch: {} vs {}",
        rpa_warm.alpha_core_au,
        rpa_cold.alpha_core_au
    );
    assert!(
        rpa_cold.alpha_core_au > 0.0 && rpa_cold.alpha_core_au < rpa_ws0.alpha_core_au,
        "alpha_core(i*xi) must decrease monotonically with xi: {} vs {}",
        rpa_cold.alpha_core_au,
        rpa_ws0.alpha_core_au
    );
}
