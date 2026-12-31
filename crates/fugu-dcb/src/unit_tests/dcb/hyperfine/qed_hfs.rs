use super::*;
use crate::dcb::dirac_fock::{DcbConfig, DiracFockAtom};
use crate::dcb::hyperfine::{reduced_m1, UniformBall};

#[test]
fn test_qed_hfs_angular_and_uehling_limits() {
    // s1/2 (kappa = -1): <sigma> = sqrt(6), <dipole_sigma> = 0
    assert!((sigma_angular(-1, -1) - 6.0_f64.sqrt()).abs() < 1e-12);
    assert!(dipole_sigma_angular(-1, -1).abs() < 1e-12);
    // p1/2 (kappa = +1) vs p3/2 (kappa = -2): finite values, non-zero dipole_sigma
    assert!(sigma_angular(1, 1).abs() > 0.0);
    assert!(dipole_sigma_angular(1, 1).abs() > 0.0);
    assert!(dipole_sigma_angular(-2, -2).abs() > 0.0);
    // Uehling M1 kernel vanishes at large r and is strictly positive at small r
    assert!(uehling_m1_kernel(0.0) == 0.0);
    assert!(uehling_m1_kernel(1.0e-4) > 1.0e-4);
    assert!(uehling_m1_kernel(1.0) < 1e-100);
    assert!(uehling_m1_kernel(5.0) == 0.0);
    // ELECTRON_ANOMALY_AE matches CODATA 2022 value derived from G_S
    assert!((ELECTRON_ANOMALY_AE - 1.159_652_180_59e-3).abs() < 1e-12);
}

#[test]
fn test_qed_hfs_hydrogen_pauli_ae_and_uehling_m1() {
    let mut cfg = DcbConfig::standard(1, Some(1), 1);
    cfg.r_max = 45.0;
    cfg.n_spans = 32;
    cfg.l_max = 2;
    let df = DiracFockAtom::solve(cfg);
    assert!(df.scf_converged);
    let mag = UniformBall::from_nuclear_model(&df.cfg.nuclear);
    let norm = contact_normalization(&df, mag);
    assert!((norm - 1.0).abs() < 1e-10, "UniformBall contact normalization={norm:.12}");

    let mk_orb = |sp: &crate::dcb::bspline::DiracSpinor| ActiveOrb {
        idx: 0,
        n: sp.n,
        l: sp.l,
        j: sp.j,
        kappa: sp.kappa,
        energy_au: sp.energy_au,
        is_core: false,
        p: sp.p.clone(),
        q: sp.q.clone(),
        dp_plus: vec![],
        dq_minus: vec![],
    };

    // Diagonal checks: 1S1/2 (+a_e), 2P1/2 (+a_e/2), 2P3/2 (-a_e/4)
    for (kappa, ord, expected_rel_ae) in [(-1, 0, 1.0), (1, 0, 0.5), (-2, 0, -0.25)] {
        let sp = &df.spectrum[&kappa][ord];
        let ao = mk_orb(sp);
        let bare = reduced_m1(&df, sp, sp, mag);
        let mut m_ae = [bare];
        add_radiative_m1_hfs_on_orbs(&df, std::slice::from_ref(&ao), mag, true, false, &mut m_ae);
        let rel_ae = (m_ae[0] - bare) / bare;
        let expected = expected_rel_ae * ELECTRON_ANOMALY_AE;
        assert!(
            ((rel_ae - expected) / expected).abs() < 0.01,
            "1H kappa={kappa}: got rel_ae={rel_ae:.6e} vs expected={expected:.6e}"
        );

        let mut m_ueh = [bare];
        add_radiative_m1_hfs_on_orbs(&df, std::slice::from_ref(&ao), mag, false, true, &mut m_ueh);
        let rel_ueh = (m_ueh[0] - bare) / bare;
        if sp.l == 0 {
            assert!(rel_ueh > 1.0e-5 && rel_ueh < 3.0e-5, "1H 1S uehM1={rel_ueh:.3e}");
        } else {
            // Relativistic 2P small component is s-like, giving a tiny ~4e-8 tail (<< 1S).
            assert!((0.0..1.0e-7).contains(&rel_ueh), "1H 2P uehM1={rel_ueh:.3e}");
        }
    }

    // Off-diagonal check: 1S1/2 (kappa = -1) <-> 3D3/2 (kappa = +2) pure spin-dipole term
    // must shift by +a_e relative to bare reduced_m1 in the nonrelativistic limit.
    let s1 = &df.spectrum[&-1][0];
    let d3 = &df.spectrum[&2][0];
    let orbs = [mk_orb(s1), mk_orb(d3)];
    let bare_sd = reduced_m1(&df, s1, d3, mag);
    let mut m_sd = [0.0, bare_sd, bare_sd, 0.0];
    add_radiative_m1_hfs_on_orbs(&df, &orbs, mag, true, false, &mut m_sd);
    let rel_sd = (m_sd[1] - bare_sd) / bare_sd;
    assert!(
        ((rel_sd - ELECTRON_ANOMALY_AE) / ELECTRON_ANOMALY_AE).abs() < 0.01,
        "1H 1S1/2-3D3/2 off-diag rel_ae={rel_sd:.6e} vs expected={ELECTRON_ANOMALY_AE:.6e}"
    );
}

#[test]
fn test_finite_source_uehling_m1_continuity_and_limits() {
    let r_mag = 1.0e-4;
    let m = 2.0 * C_AU * 5.0;
    // Continuity at r = R_mag
    let f_in = yukawa_dipole_uniform_ball(r_mag * (1.0 - 1.0e-12), r_mag, m);
    let f_out = yukawa_dipole_uniform_ball(r_mag * (1.0 + 1.0e-12), r_mag, m);
    assert!(
        ((f_in - f_out) / f_out).abs() < 1.0e-10,
        "discontinuity at r=R: f_in={f_in:.15e}, f_out={f_out:.15e}"
    );
    // Point-dipole limit as R -> 0
    let r = 1.0e-3;
    let f_small = yukawa_dipole_uniform_ball(r, 1.0e-8, m);
    let f_pt = (1.0 + m * r) * (-m * r).exp() / (r * r);
    assert!(
        ((f_small - f_pt) / f_pt).abs() < 1.0e-10,
        "point limit mismatch: f_small={f_small:.15e}, f_pt={f_pt:.15e}"
    );
    // SingleParticleShell split-panel quadrature with c_ln == 0 matches closed-form UniformBall
    let model_sps = NuclearMagnetizationModel::SingleParticleShell {
        r_mag_bohr: r_mag,
        l_nuc: 1,
        aligned: true,
        g_s_eff: 1.0,
        c_ln: 0.0,
    };
    let src = MagneticSource::from_model(model_sps, &crate::dcb::nucleus::NuclearModel::Point, 1)
        .expect("single-particle shell source");
    let (sgx, sgw) = gauss_legendre_nodes_weights(32);
    for rr in [0.2 * r_mag, 0.7 * r_mag, 1.05 * r_mag, 5.0 * r_mag] {
        let (r_src, wf_src) =
            src.build_quad_for_r(rr, &crate::dcb::nucleus::NuclearModel::Point, &sgx, &sgw);
        let q: f64 =
            r_src.iter().zip(&wf_src).map(|(&rp, &wf)| wf * yukawa_dipole_kernel(rr, rp, m)).sum();
        let exact = yukawa_dipole_uniform_ball(rr, r_mag, m);
        assert!(
            ((q - exact) / exact).abs() < 1.0e-11,
            "c_ln=0 quadrature mismatch at r={rr:.3e}: q={q:.15e} vs exact={exact:.15e}"
        );
    }
    // Check high-t overflow safety (y = m * R >> 700)
    let f_high_t = yukawa_dipole_uniform_ball(0.5 * r_mag, r_mag, 2.0 * C_AU * 1.0e5);
    assert!(f_high_t.is_finite() && f_high_t >= 0.0);
    // Verify Uehling finite-source weight vs point-dipole limit for r >> R_mag
    // (finite nuclear size strictly enhances the Yukawa dipole field by 1 + y^2/10 + ...).
    let mut cfg = DcbConfig::standard(1, Some(1), 1);
    cfg.r_max = 10.0;
    cfg.n_spans = 16;
    cfg.l_max = 0;
    let df = DiracFockAtom::solve(cfg);
    let mag = UniformBall::from_nuclear_model(&df.cfg.nuclear);
    let w_fin = uehling_m1_finite_source_weights(&df, mag);
    for (i, &ri) in df.grid.r.iter().enumerate() {
        if ri > 1.0e-2 && ri < 0.5 {
            let w_pt = uehling_m1_kernel(ri) / (ri * ri);
            assert!(
                w_fin[i] >= w_pt && ((w_fin[i] - w_pt) / w_pt).abs() < 1.0e-5,
                "far-field mismatch at r={ri:.3e}: fin={:.6e} pt={w_pt:.6e}",
                w_fin[i]
            );
        }
    }
    // Verify SingleParticleShell with c_ln = 1.5 is finite, positive, and smooth across r = R_mag.
    let sps_nonzero = NuclearMagnetizationModel::SingleParticleShell {
        r_mag_bohr: r_mag,
        l_nuc: 1,
        aligned: true,
        g_s_eff: 1.0,
        c_ln: 1.5,
    };
    let sps_src =
        MagneticSource::from_model(sps_nonzero, &crate::dcb::nucleus::NuclearModel::Point, 1)
            .expect("single-particle shell source");
    let v_in: f64 = sps_src
        .build_quad_for_r(
            r_mag * (1.0 - 1.0e-9),
            &crate::dcb::nucleus::NuclearModel::Point,
            &sgx,
            &sgw,
        )
        .0
        .into_iter()
        .zip(
            sps_src
                .build_quad_for_r(
                    r_mag * (1.0 - 1.0e-9),
                    &crate::dcb::nucleus::NuclearModel::Point,
                    &sgx,
                    &sgw,
                )
                .1,
        )
        .map(|(rp, wf)| wf * yukawa_dipole_kernel(r_mag * (1.0 - 1.0e-9), rp, m))
        .sum();
    let (r_out, w_out) = sps_src.build_quad_for_r(
        r_mag * (1.0 + 1.0e-9),
        &crate::dcb::nucleus::NuclearModel::Point,
        &sgx,
        &sgw,
    );
    let v_out: f64 = r_out
        .iter()
        .zip(&w_out)
        .map(|(&rp, &wf)| wf * yukawa_dipole_kernel(r_mag * (1.0 + 1.0e-9), rp, m))
        .sum();
    assert!(
        v_in.is_finite() && v_in > 0.0 && ((v_in - v_out) / v_out).abs() < 1.0e-6,
        "c_ln=1.5 discontinuity at r=R: v_in={v_in:.6e}, v_out={v_out:.6e}"
    );
}

#[test]
fn test_integrated_finite_source_uehling_matches_uniform_ball() {
    let mut cfg = DcbConfig::coulomb_only(55, Some(133), 1);
    cfg.r_max = 45.0;
    cfg.n_spans = 32;
    cfg.l_max = 1;
    let mut df = DiracFockAtom::solve(cfg);
    let r_mag = 1.0e-4;
    df.grid.r = vec![0.01 * r_mag, 0.5 * r_mag, 0.99 * r_mag, 2.0 * r_mag];
    let ball = NuclearMagnetizationModel::UniformBall { r_mag_bohr: r_mag };
    let sps_zero = NuclearMagnetizationModel::SingleParticleShell {
        r_mag_bohr: r_mag,
        l_nuc: 1,
        aligned: true,
        g_s_eff: 1.0,
        c_ln: 0.0,
    };
    let w_ball = uehling_m1_finite_source_weights(&df, ball);
    let w_sps = uehling_m1_finite_source_weights(&df, sps_zero);
    for (idx, (&r, (&wb, &ws))) in df.grid.r.iter().zip(w_ball.iter().zip(&w_sps)).enumerate() {
        let rel = (ws - wb).abs() / wb.abs().max(1.0e-30);
        assert!(
            rel < 1.0e-6,
            "integrated finite-source Uehling mismatch at idx={idx}, r/R={:.3}: sps={ws:.10e}, ball={wb:.10e}, rel={rel:.3e}",
            r / r_mag
        );
    }
}

#[test]
#[ignore = "opt-in literature comparison against Hasted et al., arXiv:2409.17979v2 Table II"]
fn test_finite_source_uehling_m1_alkali_vs_hasted2024() {
    // Compare DF electric-loop (Uehling in SCF) + finite-source magnetic-loop Uehling M1
    // relative shifts in units of (alpha / pi):
    // - Leading nonrelativistic H-like limit: F_VP = (3/4) * pi * Z * alpha (Li ~0.052)
    // - Hasted et al., arXiv:2409.17979v2 Table II (H-like totals):
    //   Na 3S: 0.190, K 4S: 0.342, Rb 5S: 0.747
    let alpha_over_pi = ALPHA_FS / std::f64::consts::PI;
    for (z, a, expected_total) in
        [(3, 7, 0.0516), (11, 23, 0.190), (19, 39, 0.342), (37, 87, 0.747)]
    {
        let mut cfg_base = DcbConfig::coulomb_only(z, Some(a), 1);
        cfg_base.r_max = 45.0;
        cfg_base.n_spans = 32;
        cfg_base.l_max = 1;
        let mut cfg_ueh = cfg_base.clone();
        cfg_ueh.qed = crate::dcb::qed::QedConfig::uehling_only(true);
        cfg_ueh.qed_in_scf = true;
        let df_base = DiracFockAtom::solve(cfg_base);
        let df_ueh = DiracFockAtom::solve(cfg_ueh);
        let occ = df_base.n_core_by_kappa.get(&-1).copied().unwrap_or(0);
        let v_base = &df_base.spectrum[&-1][occ];
        let v_ueh = &df_ueh.spectrum[&-1][occ];
        let mag = UniformBall::from_nuclear_model(&df_base.cfg.nuclear);
        let a_base = reduced_m1(&df_base, v_base, v_base, mag);
        let a_elec = reduced_m1(&df_ueh, v_ueh, v_ueh, mag);
        let ao = ActiveOrb {
            idx: 0,
            n: v_ueh.n,
            l: v_ueh.l,
            j: v_ueh.j,
            kappa: v_ueh.kappa,
            energy_au: v_ueh.energy_au,
            is_core: false,
            p: v_ueh.p.clone(),
            q: v_ueh.q.clone(),
            dp_plus: vec![],
            dq_minus: vec![],
        };
        let mut m = [a_elec];
        add_radiative_m1_hfs_on_orbs(&df_ueh, std::slice::from_ref(&ao), mag, false, true, &mut m);
        let f_el = ((a_elec - a_base) / a_base) / alpha_over_pi;
        let f_mag = ((m[0] - a_elec) / a_base) / alpha_over_pi;
        let f_total = ((m[0] - a_base) / a_base) / alpha_over_pi;
        assert!(
            (f_total - expected_total).abs() / expected_total < 0.20,
            "Z={z}: got F_VP={f_total:.3} (el={f_el:.3}, mag={f_mag:.3}) (alpha/pi) vs expected={expected_total:.3}"
        );
    }
}
