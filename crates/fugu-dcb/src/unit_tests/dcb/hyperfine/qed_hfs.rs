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
