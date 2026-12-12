use fugu::{
    residual_converged, try_run_tier1_monovalent_ccsdpt, DcbConfig, DiracFockAtom,
    Tier1CcsdptConfig,
};

#[test]
fn test_ccsdpt_reports_convergence_errors_and_accepts_last_iteration() {
    // 1. Non-finite residual checks (NaN/Inf must never pass as converged).
    assert!(!residual_converged(f64::NAN, 1.0e-5));
    assert!(!residual_converged(f64::INFINITY, 1.0e-5));
    assert!(residual_converged(1.0e-5, 1.0e-5));

    // 2. Forced iteration failure (max_cc_iters = 1) returns Err rather than silent output,
    //    and converging on the exact final permitted iteration returns Ok (no `< max` off-by-one).
    let mut dcfg = DcbConfig::standard(3, Some(7), 1);
    dcfg.r_max = 16.0;
    dcfg.n_spans = 12;
    dcfg.order_k = 7;
    dcfg.n_gauss = 9;
    dcfg.l_max = 1;
    let df = DiracFockAtom::solve(dcfg);

    let fail_cfg = Tier1CcsdptConfig {
        l_cc: 1,
        n_virt_cc: 2,
        n_virt_full: 3,
        n_omega: 4,
        max_cc_iters: 1,
        cc_tol: 1.0e-12,
        ..Tier1CcsdptConfig::default()
    };
    let err = try_run_tier1_monovalent_ccsdpt(&df, &fail_cfg)
        .expect_err("max_cc_iters=1 with tol=1e-12 must return Err");
    let msg = format!("{err}");
    assert!(
        msg.contains("failed to converge"),
        "expected convergence diagnostic error, got: {msg}"
    );

    let base_cfg = Tier1CcsdptConfig {
        l_cc: 1,
        n_virt_cc: 2,
        n_virt_full: 3,
        n_omega: 4,
        max_cc_iters: 24,
        cc_tol: 1.0e-5,
        ..Tier1CcsdptConfig::default()
    };
    let ok_base = try_run_tier1_monovalent_ccsdpt(&df, &base_cfg).unwrap();
    let exact_limit = ok_base
        .core_cc_iterations
        .max(ok_base.s_state.iterations)
        .max(ok_base.p1_state.iterations)
        .max(ok_base.p3_state.iterations)
        .max(1);
    let exact_cfg = Tier1CcsdptConfig { max_cc_iters: exact_limit, ..base_cfg };
    let ok_exact = try_run_tier1_monovalent_ccsdpt(&df, &exact_cfg)
        .expect("converging on the exact final permitted iteration must succeed");
    assert!(ok_exact.ccsd_converged);
}
