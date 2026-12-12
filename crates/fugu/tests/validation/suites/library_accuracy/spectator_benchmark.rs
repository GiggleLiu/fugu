use fugu::dcb::ci_mbpt::{try_solve_divalent_clock_4c, DivalentClock4cConfig};
use fugu::dcb::sigma_inf::{SigmaInfConfig, SigmaInfEngine};
use fugu::{DcbConfig, DiracFockAtom};

fn catalog_atom(z: u32, a: u32) -> (DiracFockAtom, SigmaInfEngine) {
    let mut dcfg = DcbConfig::standard(z, Some(a), 2);
    dcfg.r_max = 26.0;
    dcfg.n_spans = 36;
    dcfg.order_k = 8;
    dcfg.n_gauss = 9;
    dcfg.l_max = 6;
    let df = DiracFockAtom::solve(dcfg);
    let eng = SigmaInfEngine::build(
        &df,
        SigmaInfConfig {
            l_max: 6,
            n_virt_per_kappa: 30,
            n_omega: 14,
            core_min_energy_au: Some(-80.0),
            kernel_rank_tol: 1.0e-10,
            n_brueckner_orbs: 16,
            extrapolate_l_max: true,
            ..SigmaInfConfig::default()
        },
    );
    (df, eng)
}

fn compare_clock(z: u32, a: u32, shell: (usize, usize), ip: bool) {
    let (df, eng) = catalog_atom(z, a);
    let mut cfg = DivalentClock4cConfig {
        open_core_shells: vec![shell],
        use_ip_ccsd_core_holes: ip,
        ..DivalentClock4cConfig::default()
    };
    for correlated in [false, true] {
        cfg.correlate_open_core_spectator = correlated;
        let result = try_solve_divalent_clock_4c(&df, &eng, &cfg).unwrap();
        assert!(result.n_csf_3p1h_1o > 0 && result.n_csf_4p1h_1e > 0);
        eprintln!(
            "CLOCK ip={ip} correlated={correlated} {}",
            serde_json::to_string(&result).unwrap()
        );
    }
}

#[test]
#[ignore = "full catalog-grid paired comparison"]
fn test_yb174_spectator_clock_and_budget() {
    compare_clock(70, 174, (4, 3), false);
}

#[test]
#[ignore = "full catalog-grid paired comparison"]
fn test_cd114_spectator_clock() {
    compare_clock(48, 114, (4, 2), false);
}

#[test]
#[ignore = "full catalog-grid paired comparison"]
fn test_hg200_spectator_clock() {
    compare_clock(80, 200, (5, 2), false);
}

#[test]
#[ignore = "full catalog-grid CBS-IP-CCSD clock and Yb II excitation energies"]
fn test_yb174_ip_clock() {
    compare_clock(70, 174, (4, 3), true);
}

#[test]
#[ignore = "full catalog-grid CBS-IP-CCSD clock"]
fn test_cd114_ip_clock() {
    compare_clock(48, 114, (4, 2), true);
}

#[test]
#[ignore = "full catalog-grid CBS-IP-CCSD clock"]
fn test_hg200_ip_clock() {
    compare_clock(80, 200, (5, 2), true);
}
