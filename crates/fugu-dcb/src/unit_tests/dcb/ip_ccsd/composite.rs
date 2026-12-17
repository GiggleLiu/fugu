use super::*;
use crate::dcb::dirac_fock::DcbConfig;
use crate::dcb::fno::build_fno_coulomb_space_from_full;

fn lithium_core() -> (DiracFockAtom, SigmaInfEngine, CbsIpHoleConfig) {
    let mut grid = DcbConfig::coulomb_only(3, Some(7), 1);
    grid.l_max = 1;
    grid.n_spans = 18;
    grid.order_k = 5;
    grid.n_gauss = 7;
    let df = DiracFockAtom::solve(grid);
    let eng = SigmaInfEngine::build(
        &df,
        SigmaInfConfig {
            l_max: 1,
            n_virt_per_kappa: 2,
            n_omega: 8,
            include_screening: false,
            include_hole_particle: false,
            extrapolate_l_max: false,
            ..Default::default()
        },
    );
    let cfg = CbsIpHoleConfig {
        l_ip: 1,
        n_virt_ip: 2,
        max_outer_shells: 1,
        use_fno: false,
        ..Default::default()
    };
    (df, eng, cfg)
}

#[test]
fn test_identical_canonical_spaces_cancel_the_entire_sigma_remainder() {
    let (df, eng, cfg) = lithium_core();
    let c = eng.cs.core_indices[0];
    let state = solve_cbs_ip_ccsd_core_holes(&df, &eng, &[c], &cfg).unwrap().remove(&c).unwrap();
    assert!((state.e_sigma_full_au - state.e_sigma_ip_au).abs() < 1e-11);
    assert!((state.e_hole_cbs_au + state.omega_ip_au).abs() < 1e-11);
    assert!(state.e_hole_cbs_au < 0.0);
    assert!(solve_cbs_ip_ccsd_core_holes(&df, &eng, &[eng.cs.virt_indices[0]], &cfg).is_err());
    let invalid = CbsIpHoleConfig { n_virt_ip: 0, ..cfg };
    assert!(solve_cbs_ip_ccsd_core_holes(&df, &eng, &[c], &invalid).is_err());
    let unconverged = CbsIpHoleConfig { cc_tol: 1e-20, max_cc_iters: 1, ..cfg };
    assert!(solve_cbs_ip_ccsd_core_holes(&df, &eng, &[c], &unconverged).is_err());
}

#[test]
fn test_truncated_fno_remainder_subtracts_the_rotated_small_space() {
    let (df, eng, cfg) = lithium_core();
    let cfg = CbsIpHoleConfig { use_fno: true, n_virt_ip: 1, ..cfg };
    let c = eng.cs.core_indices[0];
    let state = solve_cbs_ip_ccsd_core_holes(&df, &eng, &[c], &cfg).unwrap().remove(&c).unwrap();
    let small_fno = build_fno_coulomb_space_from_full(
        &df,
        &eng.cs,
        &FnoConfig {
            l_max: 1,
            n_virt_keep_per_kappa: 1,
            core_weight: 1.0,
            valence_weight: 0.0,
            kernel_rank_tol: eng.cfg.kernel_rank_tol,
            ..Default::default()
        },
    )
    .cs_fno;
    let small = SigmaInfEngine::build_from_cs(&df, small_fno, eng.cfg.clone());
    let tail = eng.solve_core_hole_energy(c) - small.solve_core_hole_energy(0);
    assert!(tail.abs() > 1e-8);
    assert!((state.e_hole_cbs_au + state.omega_ip_au - tail).abs() < 1e-11);
}

#[test]
fn test_partial_full_core_keeps_its_outer_p_hole_and_dipole_with_s_only_virtuals() {
    let mut grid = DcbConfig::coulomb_only(11, Some(23), 1);
    grid.l_max = 1;
    grid.n_spans = 20;
    grid.order_k = 6;
    grid.n_gauss = 8;
    let df = DiracFockAtom::solve(grid);
    let mut subset = df.clone();
    // Freeze 2p3/2 even though it is less bound than the active 2p1/2.
    subset.core_orbitals.retain(|o| o.kappa == 1);
    let sigma = SigmaInfConfig {
        l_max: 1,
        n_virt_per_kappa: 2,
        n_omega: 8,
        include_screening: false,
        include_hole_particle: false,
        ..Default::default()
    };
    for k_max in [0, 2] {
        let space = |l_max| {
            CoulombSpace::build(
                &subset,
                &LccsdConfig {
                    l_max,
                    n_virt_per_kappa: 2,
                    k_max,
                    kernel_rank_tol: sigma.kernel_rank_tol,
                    ..Default::default()
                },
            )
        };
        let full = SigmaInfEngine::build_from_cs(&df, space(1), sigma.clone());
        let reduced = space(0);
        assert_eq!(reduced.rank(1) > 0, k_max == 2);
        let expected =
            SigmaInfEngine::build_from_cs(&df, reduced, sigma.clone()).solve_core_hole_energy(0);
        assert_eq!((expected - full.cs.orbs[0].energy_au).abs() > 1e-8, k_max == 2);
        for use_fno in [false, true] {
            let cfg = CbsIpHoleConfig {
                l_ip: 0,
                n_virt_ip: 2,
                max_outer_shells: 1,
                use_fno,
                ..Default::default()
            };
            let states = solve_cbs_ip_ccsd_core_holes(&df, &full, &[0], &cfg).unwrap();
            assert_eq!(states[&0].n_core_subshells, 1);
            assert!((states[&0].e_sigma_ip_au - expected).abs() < 1e-10);
        }
    }
}
