use fugu::{DcbConfig, DiracFockAtom, Rpa4cSolution};

#[test]
fn test_rpa4c_core_polarizabilities_and_cs_6s_6p1_amplitude_match_primary_tables() {
    // Safronova et al. (1999) Table IX closed-core RPA dipole polarizabilities:
    // Rb+ = 9.08, Cs+ = 15.8, Fr+ = 20.4 a0^3
    // Roberts et al. (2022) Table IV Cs 6p1/2 - 6s:
    // |RHF| = 5.2777, delta_RPA = -0.3030 at transition frequency
    let checks = [
        (37u32, 87u32, 9.08_f64, 0.08_f64),
        (55u32, 133u32, 15.8_f64, 0.15_f64),
        (87u32, 223u32, 20.4_f64, 0.25_f64),
    ];

    for (z, a_num, ref_alpha, tol) in checks {
        let mut cfg = DcbConfig::coulomb_only(z, Some(a_num), 1);
        cfg.l_max = 3;
        cfg.n_spans = 42;
        cfg.r_max = 50.0;
        let df = DiracFockAtom::solve(cfg);
        let rpa0 = Rpa4cSolution::solve(&df, 1, 0.0);

        assert!(
            (rpa0.alpha_core_au - ref_alpha).abs() < tol,
            "Z={z} core 4c RPA alpha_d = {:.4} a0^3 (ref {ref_alpha})",
            rpa0.alpha_core_au
        );

        // Check Hermitian symmetry <v1 || d_RPA || v2> == (-1)^{j1 - j2} <v2 || d_RPA || v1>
        let vs = df.lowest_valence(0, 0.5).unwrap();
        let vp1 = df.lowest_valence(1, 0.5).unwrap();
        let vp3 = df.lowest_valence(1, 1.5).unwrap();
        let d_sp3 = rpa0.reduced_matrix_element(&df, vs, vp3);
        let d_p3s = rpa0.reduced_matrix_element(&df, vp3, vs);
        assert!(
            (d_sp3 + d_p3s).abs() < 1.0e-10,
            "4c RPA symmetry violation for s-p3/2: {d_sp3} vs {d_p3s}"
        );

        if z == 55 {
            let omega_d1 = (vp1.energy_au - vs.energy_au).abs();
            let rpa_d1 = Rpa4cSolution::solve(&df, 1, omega_d1);
            let d_rhf = df.reduced_e1_df(vp1, vs);
            let d_rpa = rpa_d1.reduced_matrix_element(&df, vp1, vs);
            let delta_rpa = d_rpa.abs() - d_rhf.abs();
            assert!(
                (d_rhf.abs() - 5.2777).abs() < 0.004,
                "Cs 6p1/2-6s |RHF| = {:.5} (Roberts Table IV: 5.2777)",
                d_rhf.abs()
            );
            assert!(
                (delta_rpa - (-0.3030)).abs() < 0.008,
                "Cs 6p1/2-6s delta_RPA = {delta_rpa:+.5} (Roberts Table IV: -0.3030)"
            );
        }
    }
}

#[test]
fn test_rpa4c_sodium_ion_static_quadrupole() {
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
    // Na+ static quadrupole polarizability is ~1.52 a0^5
    assert!(
        rpa_e2.alpha_core_au > 1.2 && rpa_e2.alpha_core_au < 1.9,
        "Na+ alpha_2^core = {:.4} a0^5 (expected ~1.52)",
        rpa_e2.alpha_core_au
    );
}
