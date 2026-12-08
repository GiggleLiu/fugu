use crate::dcb::all_order::{
    lccsd_reduced_e1, residual_converged, solve_lccsd_core, solve_lccsd_valence, CoulombSpace,
    LccsdConfig,
};
use crate::dcb::fno::{build_fno_coulomb_space_from_full, FnoConfig};
use crate::{DcbConfig, DiracFockAtom};

#[test]
fn sodium_fno_reproduces_canonical_sd_dipoles() {
    let mut dc = DcbConfig::standard(11, Some(23), 1);
    dc.n_spans = 22;
    dc.r_max = 45.;
    dc.l_max = 2;
    let df = DiracFockAtom::solve(dc);
    assert!(df.scf_converged);
    let cfg = LccsdConfig {
        l_max: 2,
        k_max: 4,
        n_virt_per_kappa: 18,
        kernel_rank_tol: 1e-11,
        tol: 1e-8,
        max_iters: 60,
        ..Default::default()
    };
    let canonical = CoulombSpace::build(&df, &cfg);
    let targets = [(-1, 0), (1, 0), (-2, 0)];
    let fno = build_fno_coulomb_space_from_full(
        &df,
        &canonical,
        &FnoConfig {
            compute_fno_mp2_diagnostics: false,
            kernel_rank_tol: cfg.kernel_rank_tol,
            ..FnoConfig::for_valence_states(&targets, cfg.l_max, 12, None)
        },
    );
    assert!(fno.channels.values().all(|c| c.n_full == 18 && c.n_kept_total == 12));
    let evaluate = |cs: &CoulombSpace| {
        let core = solve_lccsd_core(cs, &cfg);
        assert!(residual_converged(core.final_residual, cfg.tol));
        let [s, p1, p3] = targets.map(|(kappa, _)| {
            let v = solve_lccsd_valence(cs, &core, cs.lowest_valence_idx(kappa).unwrap(), &cfg);
            assert!(residual_converged(v.final_residual, cfg.tol));
            v
        });
        [&p1, &p3].map(|p| lccsd_reduced_e1(cs, &core, p, &s).d_sd_au)
    };
    let canonical_d = evaluate(&canonical);
    let fno_d = evaluate(&fno.cs_fno);
    eprintln!("23Na canonical(18) {canonical_d:.10?}, FNO(12) {fno_d:.10?}");
    for (full, compressed) in canonical_d.into_iter().zip(fno_d) {
        assert!((full - compressed).abs() < 1e-4);
    }
}
