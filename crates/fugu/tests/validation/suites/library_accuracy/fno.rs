use fugu::dcb::all_order::{
    lccsd_reduced_e1, residual_converged, solve_lccsd_core, solve_lccsd_valence, CoulombSpace,
    LccsdConfig,
};
use fugu::dcb::fno::{build_fno_coulomb_space_from_full, FnoConfig};
use fugu::{DcbConfig, DiracFockAtom};

#[test]
#[ignore = "heavy 87Rb + 133Cs FNO benchmark sweep (~20s)"]
fn test_fno_compression_benchmark_rb87_and_cs133() {
    use fugu::constants::HA_TO_CM;
    use fugu::dcb::all_order::outer_core_energy_cutoff;
    use fugu::dcb::sigma_inf::{
        solve_cbs_ccsdpt_states_fno_with_eng, solve_cbs_ccsdpt_states_with_eng, SigmaInfConfig,
        SigmaInfEngine,
    };
    use std::time::Instant;

    let states = [(-1, 0), (1, 0), (-2, 0)];
    for &(name, z, mass_a, ip_exp, fs_exp) in &[
        ("87Rb", 37u32, 87u32, 33690.805_f64, 237.595_f64),
        ("133Cs", 55u32, 133u32, 31406.468_f64, 554.039_f64),
    ] {
        let mut df_cfg = DcbConfig::standard(z, Some(mass_a), 1);
        df_cfg.n_spans = 32;
        df_cfg.r_max = 60.0;
        df_cfg.l_max = 6;
        let df = DiracFockAtom::solve(df_cfg);
        let scfg_full = SigmaInfConfig {
            l_max: 6,
            n_virt_per_kappa: 34,
            n_omega: 14,
            core_min_energy_au: Some(-80.0),
            kernel_rank_tol: 1.0e-10,
            n_brueckner_orbs: 16,
            extrapolate_l_max: false,
            ..SigmaInfConfig::default()
        };
        let eng_full = SigmaInfEngine::build(&df, scfg_full);
        let core_cut = outer_core_energy_cutoff(&df, 5);

        eprintln!(
            "\n=== FNO R3-a Benchmark: {name} (exp I_s={ip_exp:.2}, FS={fs_exp:.2} cm^-1) ==="
        );
        eprintln!(
            "{:<22} {:>6} {:>9} {:>9} {:>9} {:>8} {:>9} {:>8} {:>7}",
            "Method", "n_v", "I_bare", "I_CBS", "dI_CBS%", "FS_CBS", "dFS%", "tail_s", "time_s"
        );

        for &nv in &[10usize, 12, 14, 18, 22] {
            let t0 = Instant::now();
            let m = solve_cbs_ccsdpt_states_with_eng(&df, &eng_full, &states, 4, nv, 5);
            let dt = t0.elapsed().as_secs_f64();
            let s = &m[&(-1, 0)];
            let p1 = &m[&(1, 0)];
            let p3 = &m[&(-2, 0)];
            let i_bare = -(s.e_final_au - s.de_cbs_tail_au) * HA_TO_CM;
            let i_cbs = -s.e_final_au * HA_TO_CM;
            let fs_cbs = (p3.e_final_au - p1.e_final_au) * HA_TO_CM;
            let tail_s = -s.de_cbs_tail_au * HA_TO_CM;
            eprintln!(
                "{:<22} {:>6} {:>9.2} {:>9.2} {:>+8.3}% {:>8.2} {:>+8.3}% {:>8.2} {:>7.2}",
                "Canonical",
                nv,
                i_bare,
                i_cbs,
                100.0 * (i_cbs - ip_exp) / ip_exp,
                fs_cbs,
                100.0 * (fs_cbs - fs_exp) / fs_exp,
                tail_s,
                dt
            );
        }

        for &(label, wc, wv) in &[
            ("FNO(core-only)", 1.0_f64, 0.0_f64),
            ("FNO(val-only)", 0.0_f64, 1.0_f64),
            ("FNO(0.25c+0.75v)", 0.25_f64, 0.75_f64),
        ] {
            for &nv in &[10usize, 12, 14, 16, 18] {
                let mut fc = FnoConfig::for_valence_states(&states, 4, nv, core_cut);
                fc.core_weight = wc;
                fc.valence_weight = wv;
                let t0 = Instant::now();
                let m = solve_cbs_ccsdpt_states_fno_with_eng(&df, &eng_full, &states, &fc, 5);
                let dt = t0.elapsed().as_secs_f64();
                let s = &m[&(-1, 0)];
                let p1 = &m[&(1, 0)];
                let p3 = &m[&(-2, 0)];
                let i_bare = -(s.e_final_au - s.de_cbs_tail_au) * HA_TO_CM;
                let i_cbs = -s.e_final_au * HA_TO_CM;
                let fs_cbs = (p3.e_final_au - p1.e_final_au) * HA_TO_CM;
                let tail_s = -s.de_cbs_tail_au * HA_TO_CM;
                eprintln!(
                    "{:<22} {:>6} {:>9.2} {:>9.2} {:>+8.3}% {:>8.2} {:>+8.3}% {:>8.2} {:>7.2}",
                    label,
                    nv,
                    i_bare,
                    i_cbs,
                    100.0 * (i_cbs - ip_exp) / ip_exp,
                    fs_cbs,
                    100.0 * (fs_cbs - fs_exp) / fs_exp,
                    tail_s,
                    dt
                );
            }
        }
    }
}

/// Convergence comparison on `23Na`: verifies that FNO (`n_v = 8`) reproduces the
/// converged canonical (`n_v = 16`) `CBS-EA-CCSD(T)` ionization energy and fine structure
/// far more accurately than energy-ordered canonical (`n_v = 8`).
#[test]
fn test_fno_cbs_ccsdpt_matches_converged_canonical_on_na23() {
    use fugu::constants::HA_TO_CM;
    use fugu::dcb::sigma_inf::{
        solve_cbs_ccsdpt_states_fno_with_eng, solve_cbs_ccsdpt_states_with_eng, SigmaInfConfig,
        SigmaInfEngine,
    };

    let mut df_cfg = DcbConfig::standard(11, Some(23), 1);
    df_cfg.n_spans = 24;
    df_cfg.r_max = 45.0;
    df_cfg.l_max = 4;
    let df = DiracFockAtom::solve(df_cfg);
    let scfg_full = SigmaInfConfig {
        l_max: 4,
        n_virt_per_kappa: 24,
        n_omega: 12,
        core_min_energy_au: Some(-80.0),
        kernel_rank_tol: 1.0e-10,
        n_brueckner_orbs: 12,
        extrapolate_l_max: false,
        ..SigmaInfConfig::default()
    };
    let eng_full = SigmaInfEngine::build(&df, scfg_full);
    let states = [(-1, 0), (1, 0), (-2, 0)];

    let m_ref = solve_cbs_ccsdpt_states_with_eng(&df, &eng_full, &states, 3, 16, 4);
    let m_can8 = solve_cbs_ccsdpt_states_with_eng(&df, &eng_full, &states, 3, 8, 4);
    let mut fno_cfg = FnoConfig::for_valence_states(&states, 3, 8, None);
    fno_cfg.compute_fno_mp2_diagnostics = false;
    let m_fno8 = solve_cbs_ccsdpt_states_fno_with_eng(&df, &eng_full, &states, &fno_cfg, 4);

    let i_ref = -m_ref[&(-1, 0)].e_final_au * HA_TO_CM;
    let i_can8 = -m_can8[&(-1, 0)].e_final_au * HA_TO_CM;
    let i_fno8 = -m_fno8[&(-1, 0)].e_final_au * HA_TO_CM;
    let fs_ref = (m_ref[&(-2, 0)].e_final_au - m_ref[&(1, 0)].e_final_au) * HA_TO_CM;
    let fs_fno8 = (m_fno8[&(-2, 0)].e_final_au - m_fno8[&(1, 0)].e_final_au) * HA_TO_CM;

    assert!(
        (i_fno8 - i_ref).abs() < 0.5,
        "23Na FNO(8) CBS-CCSD(T) I_s mismatch vs canonical(16): fno8={i_fno8:.3}, ref={i_ref:.3}"
    );
    assert!(
        (fs_fno8 - fs_ref).abs() < 0.1,
        "23Na FNO(8) CBS-CCSD(T) FS mismatch vs canonical(16): fno8={fs_fno8:.4}, ref={fs_ref:.4}"
    );
    assert!(
        (i_fno8 - i_ref).abs() < (i_can8 - i_ref).abs(),
        "23Na FNO(8) ({i_fno8:.3}) should beat canonical(8) ({i_can8:.3}) toward canonical(16) ({i_ref:.3})"
    );
}

#[test]
fn test_sodium_fno_reproduces_canonical_sd_dipoles() {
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
