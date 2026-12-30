use super::*;
use crate::dcb::bspline::kappa_from_lj;
use crate::dcb::dirac_fock::{DcbConfig, DiracFockAtom};
use crate::dcb::hyperfine::operator::{reduced_m1, UniformBall};
use crate::dcb::nucleus::NuclearModel;

#[test]
fn test_qed_hfs_angular_and_uehling_limits() {
    // Magnetic Uehling VP kernel vanishes at large r and is strictly positive at small r.
    assert!(uehling_m1_kernel(1.0e-4) > 0.0);
    assert!(uehling_m1_kernel(1.0e-3) > 0.0);
    assert!(uehling_m1_kernel(1.0e-4) > uehling_m1_kernel(1.0e-3));
    assert_eq!(uehling_m1_kernel(10.0), 0.0);
    assert_eq!(uehling_m1_kernel(0.0), 0.0);

    // Selection rules: sigma^(1) preserves l; dipole_sigma^(1) vanishes on s-s.
    let k_s = kappa_from_lj(0, 0.5);
    let k_p1 = kappa_from_lj(1, 0.5);
    let k_p3 = kappa_from_lj(1, 1.5);
    assert_ne!(sigma_angular(k_s, k_s), 0.0);
    assert_eq!(sigma_angular(k_s, k_p1), 0.0);
    assert_eq!(dipole_sigma_angular(k_s, k_s), 0.0);
    assert_ne!(dipole_sigma_angular(k_p1, k_p1), 0.0);
    assert_ne!(dipole_sigma_angular(k_p3, k_p3), 0.0);
}

#[test]
fn test_qed_hfs_hydrogen_pauli_ae_and_uehling_m1() {
    // Validate exact 4c Pauli a_e shifts on hydrogen 1S1/2 (+a_e), 2P1/2 (+a_e/2), 2P3/2 (-a_e/4)
    // and magnetic-loop Uehling VP (~+18 ppm on 1S1/2, ~0 on 2P).
    let mut cfg = DcbConfig::coulomb_only(1, Some(1), 1);
    cfg.r_max = 45.0;
    cfg.n_spans = 32;
    cfg.l_max = 1;
    cfg.nuclear = NuclearModel::fermi_with_diffuseness(1, 0.84075, 0.52);
    let df = DiracFockAtom::solve(cfg);
    assert!(df.scf_converged);
    let mag = UniformBall::from_nuclear_model(&df.cfg.nuclear);

    for (l, j, ord, expect_ae_frac) in
        [(0usize, 0.5f64, 0usize, 1.0f64), (1, 0.5, 0, 0.5), (1, 1.5, 0, -0.25)]
    {
        let k = kappa_from_lj(l, j);
        let sp = &df.spectrum[&k][ord];
        let bare = reduced_m1(&df, sp, sp, mag);
        let ao = ActiveOrb {
            idx: 0,
            n: l + 1 + ord,
            l,
            j,
            kappa: k,
            energy_au: sp.energy_au,
            is_core: false,
            p: sp.p.clone(),
            q: sp.q.clone(),
            dp_plus: Vec::new(),
            dq_minus: Vec::new(),
        };
        let mut m_ae = [bare];
        add_radiative_m1_hfs_on_orbs(&df, std::slice::from_ref(&ao), mag, true, false, &mut m_ae);
        let rel_ae = (m_ae[0] - bare) / bare;
        let expected = ELECTRON_ANOMALY_AE * expect_ae_frac;
        let tol = if l == 0 { 1.5e-4 } else { 5.0e-6 };
        assert!(
            (rel_ae - expected).abs() < tol,
            "1H l={l} j={j}: got rel_ae={rel_ae:.6e}, expected={expected:.6e}"
        );

        let mut m_ueh = [bare];
        add_radiative_m1_hfs_on_orbs(&df, std::slice::from_ref(&ao), mag, false, true, &mut m_ueh);
        let rel_ueh = (m_ueh[0] - bare) / bare;
        if l == 0 {
            assert!(rel_ueh > 1.0e-5 && rel_ueh < 3.0e-5, "1H 1S uehM1={rel_ueh:.3e}");
        } else {
            // Relativistic 2P1/2 small component is s-like, giving a tiny ~4e-8 tail (<< 1S).
            assert!(rel_ueh >= 0.0 && rel_ueh < 1.0e-7, "1H 2P uehM1={rel_ueh:.3e}");
        }
    }
}
