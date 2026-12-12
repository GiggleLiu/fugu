use super::*;
use crate::dcb::{dirac_fock::DcbConfig, sigma_inf::SigmaInfConfig};

#[test]
fn test_cbs_ip_clock_requires_the_requested_shell_in_the_sigma_space() {
    let mut dcfg = DcbConfig::coulomb_only(12, Some(24), 2);
    dcfg.n_spans = 12;
    dcfg.order_k = 5;
    dcfg.n_gauss = 6;
    dcfg.l_max = 1;
    let df = DiracFockAtom::solve(dcfg);
    let eng = SigmaInfEngine::build(
        &df,
        SigmaInfConfig { l_max: 1, n_virt_per_kappa: 3, ..SigmaInfConfig::default() },
    );
    let cfg = DivalentClock4cConfig {
        ci_cfg: DivalentCiConfig { l_ci: 1, n_orb_per_kappa: 2, ..DivalentCiConfig::default() },
        open_core_shells: vec![(2, 1), (4, 3)],
        use_ip_ccsd_core_holes: true,
        ..DivalentClock4cConfig::default()
    };
    let error = try_solve_divalent_clock_4c(&df, &eng, &cfg).unwrap_err();
    assert!(error.contains("n=4 l=3"), "{error}");
}

#[test]
fn test_cbs_ip_clock_uses_the_available_virtual_space() {
    let mut grid = DcbConfig::coulomb_only(12, Some(24), 2);
    grid.n_spans = 20;
    grid.order_k = 6;
    grid.n_gauss = 7;
    grid.l_max = 1;
    let df = DiracFockAtom::solve(grid);
    let eng = SigmaInfEngine::build(
        &df,
        SigmaInfConfig {
            l_max: 1,
            n_virt_per_kappa: 4,
            n_omega: 6,
            n_brueckner_orbs: 4,
            ..SigmaInfConfig::default()
        },
    );
    let mut cfg = DivalentClock4cConfig {
        ci_cfg: DivalentCiConfig { l_ci: 1, n_orb_per_kappa: 3, ..DivalentCiConfig::default() },
        open_core_shells: vec![(2, 1)],
        compute_magic: false,
        ..DivalentClock4cConfig::default()
    };
    let baseline = try_solve_divalent_clock_4c(&df, &eng, &cfg).unwrap();
    cfg.use_ip_ccsd_core_holes = true;
    let ip = try_solve_divalent_clock_4c(&df, &eng, &cfg).unwrap();
    assert!(ip.n_csf_3p1h_1o > 0 && ip.n_csf_4p1h_1e > 0);
    assert!(ip.e_1p1_cm.is_finite() && ip.alpha0_3p0_au.is_finite());
    assert!((ip.e_1p1_cm - baseline.e_1p1_cm).abs() > 1e-6);
    assert!((ip.alpha0_3p0_au - baseline.alpha0_3p0_au).abs() > 1e-8);
}
