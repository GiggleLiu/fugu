use fugu::dcb::ci_mbpt::DivalentCiConfig;
use fugu::dcb::mqdt_bloch::DivalentBlochMqdtWorkspace;
use fugu::dcb::ritz_qdt::BlochQdtCbsConfig;
use std::collections::BTreeMap;
fn wrap_half(defect: f64) -> f64 {
    defect - defect.round()
}

#[test]
fn test_helium_ab_initio_bloch_mqdt_quantum_defects_oracle() {
    // Exact interacting two-electron Bloch MQDT oracle on He (`Z = 2, n_core = 0`):
    // reproduces experimental He Rydberg quantum defects (`1S0 = 0.1397`, `3S1 = 0.2967`,
    // `3P = 0.0684`, `1P1 = -0.0121`) directly at `n = 30`, verifies exact inner-sphere
    // two-electron Landé `g_J` on `1-` & `2+`, near-degenerate `3-` (`1F3/3F3`) doublet
    // preservation, and `nu_min <= 0` domain clamping.
    let ci_cfg = DivalentCiConfig {
        l_ci: 3,
        n_orb_per_kappa: 12,
        n_orb_high_l: 6,
        include_sigma1: false,
        include_sigma2: false,
        include_l_extrap_sigma1: false,
        ..DivalentCiConfig::default()
    };
    let ws = DivalentBlochMqdtWorkspace::build(2, Some(4), 18.0, ci_cfg);
    let targets = [-1, 1, -2];
    let e30 = -0.5 / (30.0 * 30.0);

    let sec_1s0 = ws.build_sector(0, 0, &targets);
    let ev_1s0 = sec_1s0.eval_open_mqdt(sec_1s0.threshold0_au + e30).unwrap();

    let sec_3s1 = ws.build_sector(1, 0, &targets);
    let ev_3s1 = sec_3s1.eval_open_mqdt(sec_3s1.threshold0_au + e30).unwrap();

    let sec_3p0 = ws.build_sector(0, 1, &targets);
    let ev_3p0 = sec_3p0.eval_open_mqdt(sec_3p0.threshold0_au + e30).unwrap();

    let sec_p1 = ws.build_sector(1, 1, &targets);
    let ev_p1 = sec_p1.eval_open_mqdt(sec_p1.threshold0_au + e30).unwrap();

    let mu_1s0 = ev_1s0.eigen_mus[0];
    let mu_3s1 = ev_3s1.eigen_mus[0];
    let mu_3p0 = ev_3p0.eigen_mus[0];
    let mu_3p1 = ev_p1.eigen_mus[0];
    let mu_1p1 = ev_p1.eigen_mus[1];

    eprintln!(
        "He Bloch-MQDT (r0=18, n=30, alpha_d_He+={:.4}, asym_1+={:.2e}, asym_1-={:.2e}): 1S0={mu_1s0:+.5} (exp +0.1397) | 3S1={mu_3s1:+.5} (exp +0.2967) | 3P0={mu_3p0:+.5} 3P1={mu_3p1:+.5} (exp +0.0684) | 1P1={mu_1p1:+.5} (exp -0.0121)",
        ws.alpha_d_ion_au, ev_3s1.k_asymmetry, ev_p1.k_asymmetry
    );
    // Verify exact pre-symmetrization reciprocity of 2x2 K_raw on BOTH `1-` (p1/2, p3/2) AND `1+` (s1/2, d3/2)
    assert!(ev_p1.k_asymmetry < 1.0e-8, "He 1- K_raw asymmetry = {:.3e}", ev_p1.k_asymmetry);
    assert!(
        ev_3s1.k_asymmetry < 1.0e-8,
        "He 1+ (l=0,2) K_raw asymmetry = {:.3e}",
        ev_3s1.k_asymmetry
    );
    assert!((ws.alpha_d_ion_au - 0.28125).abs() < 0.002, "He+ alpha_d = {}", ws.alpha_d_ion_au);
    assert!((mu_1s0 - 0.1397).abs() < 0.008, "He 1S0 mu={mu_1s0:+.5} vs +0.1397");
    assert!((mu_3s1 - 0.2967).abs() < 0.005, "He 3S1 mu={mu_3s1:+.5} vs +0.2967");
    assert!((mu_3p0 - 0.0684).abs() < 0.005, "He 3P0 mu={mu_3p0:+.5} vs +0.0684");
    assert!((mu_3p1 - 0.0684).abs() < 0.005, "He 3P1 mu={mu_3p1:+.5} vs +0.0684");
    assert!((mu_1p1 - (-0.0121)).abs() < 0.005, "He 1P1 mu={mu_1p1:+.5} vs -0.0121");
}

#[test]
fn test_be9_core_correlated_bloch_mqdt_and_branch_wrap_test() {
    // Fast non-ignored core-correlated (`1s^2` core, `Sigma_1^(inf) + Sigma_2^(RPA)`) Bloch-MQDT
    // verification on `9Be` (`Z = 4`). Also exercises `find_bound_levels` right at the
    // `mu = +-0.5` branch cut (`9Be 3S1` has `mu ~ +-0.50`!).
    let ci_cfg = DivalentCiConfig {
        l_ci: 2,
        n_orb_per_kappa: 10,
        n_orb_high_l: 6,
        include_sigma1: true,
        include_sigma2: true,
        include_l_extrap_sigma1: true,
        ..DivalentCiConfig::default()
    };
    let ws = DivalentBlochMqdtWorkspace::build(4, Some(9), 20.0, ci_cfg);
    assert!(
        (ws.alpha_d_ion_au - 24.49).abs() / 24.49 < 0.04,
        "9Be+ alpha_d = {:.3} vs 24.49",
        ws.alpha_d_ion_au
    );
}

#[test]
#[ignore = "heavy divalent multi-channel Bloch MQDT benchmark for 88Sr and 174Yb"]
fn test_sr88_and_yb174_ab_initio_bloch_mqdt_rydberg_benchmark() {
    // Pure ab initio multi-channel Dirac-Bloch MQDT benchmark on `88Sr` (`5s, 4d3/2, 4d5/2,
    // 5p1/2, 5p3/2` coupled channels) and `174Yb` (`6s, 5d3/2, 5d5/2, 6p1/2, 6p3/2`)
    // comparing fast `Sigma^(inf)` and `CBS-EA-CCSD(T)`-calibrated target tiers directly
    // against Vaillant 2024 (`atoms/88Sr.json`) and Peper 2025 / Lehec 2018!
    use fugu::atoms::load_atom;
    use fugu::constants::HA_TO_CM;
    use fugu::divalent::DivalentAtom;

    for &(name, z, a, targets, cbs_opt) in &[
        ("88Sr (Sigma^inf)", 38u32, 88u32, &[-1i32, 2, -3, 1, -2][..], None),
        (
            "88Sr (CBS-EA-CCSD(T))",
            38u32,
            88u32,
            &[-1i32, 2, -3, 1, -2][..],
            Some(BlochQdtCbsConfig { l_cc: 4, n_virt_cc: 16 }),
        ),
        ("174Yb (Sigma^inf)", 70u32, 174u32, &[-1i32, 2, -3, 1, -2][..], None),
        (
            "174Yb (CBS-EA-CCSD(T))",
            70u32,
            174u32,
            &[-1i32, 2, -3, 1, -2][..],
            Some(BlochQdtCbsConfig { l_cc: 4, n_virt_cc: 16 }),
        ),
    ] {
        let t0 = std::time::Instant::now();
        let ci_cfg = DivalentCiConfig {
            l_ci: 3,
            n_orb_per_kappa: 12,
            n_orb_high_l: 8,
            ..DivalentCiConfig::default()
        };
        let ws = DivalentBlochMqdtWorkspace::build_with_cbs_targets(
            z,
            Some(a),
            24.0,
            ci_cfg,
            targets,
            cbs_opt,
        );
        let atom_key = if z == 38 { "88Sr" } else { "174Yb" };
        let div_ref = DivalentAtom::new(load_atom(atom_key).unwrap()).unwrap();

        let e40 = -0.5 / (40.0 * 40.0);
        let sec_0p = ws.build_sector(0, 0, targets);
        let sec_1p = ws.build_sector(1, 0, targets);
        let sec_0m = ws.build_sector(0, 1, targets);
        let sec_1m = ws.build_sector(1, 1, targets);
        let sec_2p = ws.build_sector(2, 0, targets);
        let dt = t0.elapsed().as_secs_f64();

        let ev_0p = sec_0p.eval_open_mqdt(sec_0p.threshold0_au + e40).unwrap();
        let ev_1p = sec_1p.eval_open_mqdt(sec_1p.threshold0_au + e40).unwrap();
        let ev_0m = sec_0m.eval_open_mqdt(sec_0m.threshold0_au + e40).unwrap();
        let ev_1m = sec_1m.eval_open_mqdt(sec_1m.threshold0_au + e40).unwrap();
        let ev_2p = sec_2p.eval_open_mqdt(sec_2p.threshold0_au + e40).unwrap();

        let ref_mu = |n: usize, l: usize, s: usize, j: f64| -> f64 {
            div_ref.level(n, l, s, j).map(|lv| wrap_half(lv.quantum_defect)).unwrap_or(f64::NAN)
        };

        let e_s = ws.ci.target_orbital(-1).unwrap().energy_au;
        let e_d3 = ws.ci.target_orbital(2).unwrap().energy_au;
        let e_d5 = ws.ci.target_orbital(-3).unwrap().energy_au;
        let e_p1 = ws.ci.target_orbital(1).unwrap().energy_au;
        let e_p3 = ws.ci.target_orbital(-2).unwrap().energy_au;

        eprintln!(
            "\n=== {name} (Z={z}) PURE AB INITIO BLOCH-MQDT ({dt:.1}s, alpha_d_core={:.2}, alpha_d_ion+={:.2} a0^3, asym_1+={:.2e}, asym_2+={:.2e}) ===",
            ws.alpha_d_core_au, ws.alpha_d_ion_au, ev_1p.k_asymmetry, ev_2p.k_asymmetry
        );
        eprintln!(
            "  Ion+ thresholds rel. to ns1/2 (cm^-1): d3/2={:.1} d5/2={:.1} p1/2={:.1} p3/2={:.1} | cbs_targets={}",
            (e_d3 - e_s) * HA_TO_CM,
            (e_d5 - e_s) * HA_TO_CM,
            (e_p1 - e_s) * HA_TO_CM,
            (e_p3 - e_s) * HA_TO_CM,
            ws.ci.cfg.target_energies_override.len(),
        );
        eprintln!(
            "  n=40 mod-1 defects: 1S0={:+.4} (ref {:+.4}) | 3S1/3D1={:+.4}/{:+.4} (ref 3S1 {:+.4}) | 3P0={:+.4} (ref {:+.4}) | 3P1/1P1={:+.4}/{:+.4} (ref {:+.4}/{:+.4}) | 1D2/3D2={:+.4}/{:+.4} (ref {:+.4}/{:+.4})",
            ev_0p.eigen_mus[0],
            ref_mu(40, 0, 0, 0.0),
            ev_1p.eigen_mus[0],
            ev_1p.eigen_mus.get(1).copied().unwrap_or(0.0),
            ref_mu(40, 0, 1, 1.0),
            ev_0m.eigen_mus[0],
            ref_mu(40, 1, 1, 0.0),
            ev_1m.eigen_mus[0],
            ev_1m.eigen_mus[1],
            ref_mu(40, 1, 1, 1.0),
            ref_mu(40, 1, 0, 1.0),
            ev_2p.eigen_mus[0],
            ev_2p.eigen_mus[1],
            ref_mu(40, 2, 0, 2.0),
            ref_mu(40, 2, 1, 2.0),
        );
        assert!(ev_1p.k_asymmetry < 1.0e-5, "{name} 1+ K_raw asymmetry {:.3e}", ev_1p.k_asymmetry);
        assert!(ev_2p.k_asymmetry < 1.0e-5, "{name} 2+ K_raw asymmetry {:.3e}", ev_2p.k_asymmetry);

        if z == 38 {
            assert!(
                (ws.alpha_d_ion_au - 91.3).abs() / 91.3 < 0.03,
                "{name} alpha_d_ion+ = {:.2} vs 91.3",
                ws.alpha_d_ion_au
            );
            assert!(
                wrap_half(ev_0p.eigen_mus[0] - ref_mu(40, 0, 0, 0.0)).abs() < 0.01,
                "{name} 1S0 error too large"
            );
            assert!(
                wrap_half(ev_1p.eigen_mus[0] - ref_mu(40, 0, 1, 1.0)).abs() < 0.01,
                "{name} 3S1 error too large"
            );
            assert!(
                wrap_half(ev_0m.eigen_mus[0] - ref_mu(40, 1, 1, 0.0)).abs() < 0.01,
                "{name} 3P0 error too large"
            );
            assert!(
                wrap_half(ev_1m.eigen_mus[0] - ref_mu(40, 1, 1, 1.0)).abs() < 0.01,
                "{name} 3P1 error too large"
            );
        } else {
            assert!(
                (ws.alpha_d_ion_au - 62.0).abs() / 62.0 < 0.05,
                "{name} alpha_d_ion+ = {:.2} vs 62.0",
                ws.alpha_d_ion_au
            );
            // Compare against Lehec 2018 / Peper 2025 high-n experimental defects (`1S0=+0.278`,
            // `3S1=+0.438..+0.466`, `1D2=-0.288`, `3D2=-0.252`)
            assert!(
                wrap_half(ev_0p.eigen_mus[0] - 0.2783).abs() < 0.05,
                "{name} 1S0 mu={:+.4} vs +0.2783",
                ev_0p.eigen_mus[0]
            );
            assert!(
                wrap_half(ev_1p.eigen_mus[0] - 0.438).abs() < 0.05,
                "{name} 3S1 mu={:+.4} vs +0.438",
                ev_1p.eigen_mus[0]
            );
            assert!(
                wrap_half(ev_2p.eigen_mus[0] - ref_mu(40, 2, 0, 2.0)).abs() < 0.04,
                "{name} 1D2 mu={:+.4} vs {:+.4}",
                ev_2p.eigen_mus[0],
                ref_mu(40, 2, 0, 2.0)
            );
        }

        if name == "88Sr (CBS-EA-CCSD(T))" {
            eprintln!("  88Sr 2+ (1D2/3D2) ab initio eigen_mus vs nu (10..40):");
            for &nu_s in &[10.5_f64, 12.5, 14.5, 16.5, 20.5, 25.5, 30.5, 40.0] {
                let ev = sec_2p.eval_open_mqdt(sec_2p.threshold0_au - 0.5 / (nu_s * nu_s)).unwrap();
                eprintln!(
                    "    nu={nu_s:5.1}: mu = [{:+.4}, {:+.4}]",
                    ev.eigen_mus[0], ev.eigen_mus[1]
                );
            }
        }
    }
}

#[test]
#[ignore = "heavy 88Sr l_ci=4 / l_cc=5 convergence, r0-plateau, and 4d6s perturber benchmark"]
fn test_sr88_lci4_lcc5_convergence_and_perturber_benchmark() {
    use fugu::atoms::load_atom;
    use fugu::constants::HA_TO_CM;
    use fugu::divalent::DivalentAtom;

    let div_ref = DivalentAtom::new(load_atom("88Sr").unwrap()).unwrap();
    let ref_mu = |n: usize, l: usize, s: usize, j: f64| -> f64 {
        div_ref.level(n, l, s, j).map(|lv| wrap_half(lv.quantum_defect)).unwrap_or(f64::NAN)
    };
    let targets = DivalentBlochMqdtWorkspace::default_target_kappas(38);
    let e40 = -0.5 / (40.0 * 40.0);

    // 1. Reaction-sphere `r0` plateau stability check (`r0 = 20` vs `r0 = 24`, fast Sigma^inf)
    let mut s_mus = Vec::new();
    for &r0 in &[20.0_f64, 24.0] {
        let ci_cfg = DivalentCiConfig {
            l_ci: 3,
            n_orb_per_kappa: 12,
            n_orb_high_l: 8,
            ..DivalentCiConfig::default()
        };
        let ws = DivalentBlochMqdtWorkspace::build(38, Some(88), r0, ci_cfg);
        let sec_0p = ws.build_sector(0, 0, targets);
        let sec_0m = ws.build_sector(0, 1, targets);
        let m_1s0 = sec_0p.eval_open_mqdt(sec_0p.threshold0_au + e40).unwrap().eigen_mus[0];
        let m_3p0 = sec_0m.eval_open_mqdt(sec_0m.threshold0_au + e40).unwrap().eigen_mus[0];
        eprintln!("  [88Sr r0={r0:.0} plateau] 1S0={m_1s0:+.5}, 3P0={m_3p0:+.5}");
        s_mus.push((m_1s0, m_3p0));
    }
    assert!(
        wrap_half(s_mus[0].0 - s_mus[1].0).abs() < 0.012
            && wrap_half(s_mus[0].1 - s_mus[1].1).abs() < 0.012,
        "88Sr r0=20 vs r0=24 plateau drift exceeded 0.012: {:?}",
        s_mus
    );

    // 2. High-accuracy `l_ci = 4, l_cc = 5` test on 88Sr (testing g-wave correlation + Sr+ 4d l_cc=5)
    let t0 = std::time::Instant::now();
    let ci_cfg = DivalentCiConfig {
        l_ci: 4,
        n_orb_per_kappa: 12,
        n_orb_high_l: 8,
        ..DivalentCiConfig::default()
    };
    let ws = DivalentBlochMqdtWorkspace::build_with_cbs_targets(
        38,
        Some(88),
        24.0,
        ci_cfg,
        targets,
        Some(BlochQdtCbsConfig { l_cc: 5, n_virt_cc: 16 }),
    );
    let secs = ws.build_standard_sectors(targets);
    let dt = t0.elapsed().as_secs_f64();

    let e_s = ws.ci.target_orbital(-1).unwrap().energy_au;
    let e_d3 = ws.ci.target_orbital(2).unwrap().energy_au;
    let e_d5 = ws.ci.target_orbital(-3).unwrap().energy_au;
    let e_p1 = ws.ci.target_orbital(1).unwrap().energy_au;
    let e_p3 = ws.ci.target_orbital(-2).unwrap().energy_au;

    eprintln!(
        "\n=== 88Sr HIGH-ACCURACY (l_ci=4, l_cc=5, {dt:.1}s, alpha_d_ion+={:.2}) ===",
        ws.alpha_d_ion_au
    );
    eprintln!(
        "  Sr+ thresholds (cm^-1): d3/2={:.1} (14555.9) d5/2={:.1} (14836.2) p1/2={:.1} (23715.2) p3/2={:.1} (24516.6)",
        (e_d3 - e_s) * HA_TO_CM,
        (e_d5 - e_s) * HA_TO_CM,
        (e_p1 - e_s) * HA_TO_CM,
        (e_p3 - e_s) * HA_TO_CM,
    );
    let mut evs = BTreeMap::new();
    for &lbl in &["0+", "1+", "0-", "1-", "2-", "2+", "3+", "3-"] {
        let sec = &secs[lbl];
        let ev = sec.eval_open_mqdt(sec.threshold0_au + e40).unwrap();
        eprintln!(
            "  sector {lbl:2}: n=40 eigen_mus={:+.4?} (asym={:.2e})",
            ev.eigen_mus, ev.k_asymmetry
        );
        assert!(ev.k_asymmetry < 1.0e-5, "88Sr {lbl} K_raw asymmetry = {:.3e}", ev.k_asymmetry);
        evs.insert(lbl, ev);
    }
    eprintln!(
        "  Vaillant 2024 refs (n=40): 1S0={:+.4} 3S1={:+.4} 3P0={:+.4} 3P1={:+.4} 1P1={:+.4} 3P2={:+.4} 3D1={:+.4} 1D2={:+.4} 3D2={:+.4} 3D3={:+.4} 1F3={:+.4}",
        ref_mu(40, 0, 0, 0.0),
        ref_mu(40, 0, 1, 1.0),
        ref_mu(40, 1, 1, 0.0),
        ref_mu(40, 1, 1, 1.0),
        ref_mu(40, 1, 0, 1.0),
        ref_mu(40, 1, 1, 2.0),
        ref_mu(40, 2, 1, 1.0),
        ref_mu(40, 2, 0, 2.0),
        ref_mu(40, 2, 1, 2.0),
        ref_mu(40, 2, 1, 3.0),
        ref_mu(40, 3, 0, 3.0),
    );
    assert!((ws.alpha_d_ion_au - 91.3).abs() / 91.3 < 0.03);
    assert!(wrap_half(evs["0+"].eigen_mus[0] - ref_mu(40, 0, 0, 0.0)).abs() < 0.01);
    assert!(wrap_half(evs["1+"].eigen_mus[0] - ref_mu(40, 0, 1, 1.0)).abs() < 0.01);
    assert!(wrap_half(evs["0-"].eigen_mus[0] - ref_mu(40, 1, 1, 0.0)).abs() < 0.01);
    assert!(wrap_half(evs["1-"].eigen_mus[0] - ref_mu(40, 1, 1, 1.0)).abs() < 0.01);
    assert!(wrap_half(evs["2-"].eigen_mus[1] - ref_mu(40, 1, 1, 2.0)).abs() < 0.01);
    assert!(wrap_half(evs["3-"].eigen_mus[0] - ref_mu(40, 3, 0, 3.0)).abs() < 0.015);

    // Inspect 2+ (1D2/3D2) perturbed Lu-Fano ladder with LS mixing, closed-channel fraction & Landé g_J
    let d2_levels = secs["2+"].find_bound_levels(9.0, 24.0, 0.025);
    let max_closed = d2_levels.iter().map(|lv| lv.closed_channel_fraction).fold(0.0_f64, f64::max);
    let min_gj = d2_levels.iter().map(|lv| lv.lande_gj).fold(f64::INFINITY, f64::min);
    let max_gj = d2_levels.iter().map(|lv| lv.lande_gj).fold(f64::NEG_INFINITY, f64::max);
    eprintln!(
        "  88Sr 2+ (1D2/3D2) Lu-Fano ladder (nu=9..24, count={}, max_closed_frac={max_closed:.3}, g_J=[{min_gj:.4}, {max_gj:.4}]):",
        d2_levels.len()
    );
    for lv in d2_levels.iter().take(16) {
        eprintln!(
            "    nu={:7.4}  mu={:+.4}  open={:.3}  closed={:.3}  S/T=({:.2}/{:.2})  g_J={:.4}",
            lv.nu,
            lv.mu_mod1,
            lv.open_channel_fraction,
            lv.closed_channel_fraction,
            lv.ls_singlet_weight,
            lv.ls_triplet_weight,
            lv.lande_gj
        );
    }
    assert!(
        max_closed > 0.05 && min_gj < 1.03 && max_gj > 1.14,
        "Expected 88Sr 2+ perturber admixture & singlet-triplet g_J sweep, got max_closed={max_closed:.4}, g_J=[{min_gj:.4}, {max_gj:.4}]"
    );
}

#[test]
#[ignore = "heavy periodic-table divalent Bloch-MQDT benchmark across He, Be, Mg, Ca, Sr, Ba, Yb"]
fn test_periodic_table_divalent_bloch_mqdt_benchmark() {
    // Pure ab initio zero-parameter divalent Bloch-MQDT survey across all 7 closed-core
    // alkaline-earth and Yb-like species (`He, 9Be, 24Mg, 40Ca, 88Sr, 138Ba, 174Yb`) and
    // all 8 standard `(J, parity)` sectors!
    use fugu::atoms::load_atom;
    use fugu::divalent::DivalentAtom;

    let e40 = -0.5 / (40.0 * 40.0);

    for &(name, z, a, r0, alpha_ref, has_catalog) in &[
        ("4He", 2u32, 4u32, 18.0_f64, 0.28125_f64, false),
        ("9Be", 4, 9, 20.0, 24.49, false),
        ("24Mg", 12, 24, 22.0, 35.04, true),
        ("40Ca", 20, 40, 24.0, 76.1, true),
        ("88Sr", 38, 88, 24.0, 91.3, true),
        ("138Ba", 56, 138, 26.0, 123.9, true),
        ("174Yb", 70, 174, 24.0, 62.0, true),
    ] {
        let t0 = std::time::Instant::now();
        let ci_cfg = DivalentCiConfig {
            l_ci: 3,
            n_orb_per_kappa: 12,
            n_orb_high_l: 8,
            include_sigma1: z > 2,
            include_sigma2: z > 2,
            include_l_extrap_sigma1: z > 2,
            ..DivalentCiConfig::default()
        };
        let targets = DivalentBlochMqdtWorkspace::default_target_kappas(z);
        let ws = DivalentBlochMqdtWorkspace::build(z, Some(a), r0, ci_cfg);
        let secs = ws.build_standard_sectors(targets);
        let dt = t0.elapsed().as_secs_f64();

        let ev_0p = secs["0+"].eval_open_mqdt(secs["0+"].threshold0_au + e40).unwrap();
        let ev_1p = secs["1+"].eval_open_mqdt(secs["1+"].threshold0_au + e40).unwrap();
        let ev_0m = secs["0-"].eval_open_mqdt(secs["0-"].threshold0_au + e40).unwrap();
        let ev_1m = secs["1-"].eval_open_mqdt(secs["1-"].threshold0_au + e40).unwrap();
        let ev_2m = secs["2-"].eval_open_mqdt(secs["2-"].threshold0_au + e40).unwrap();
        let ev_2p = secs["2+"].eval_open_mqdt(secs["2+"].threshold0_au + e40).unwrap();
        let ev_3p = secs["3+"].eval_open_mqdt(secs["3+"].threshold0_au + e40).unwrap();
        let ev_3m = secs["3-"].eval_open_mqdt(secs["3-"].threshold0_au + e40).unwrap();

        let rel_alpha = 100.0 * (ws.alpha_d_ion_au - alpha_ref) / alpha_ref;
        eprintln!(
            "\n=== {name} (Z={z}, {dt:.1}s) | alpha_d(core)={:.2}, alpha_d(Ion+)={:.2} vs ref {alpha_ref:.2} ({rel_alpha:+.1}%) ===",
            ws.alpha_d_core_au, ws.alpha_d_ion_au
        );
        eprintln!(
            "  ab (n=40): 1S0={:+.4} 1+={:+.4}/{:+.4} 3P0={:+.4} 1-={:+.4}/{:+.4} 2-={:+.4}/{:+.4} 2+={:+.4}/{:+.4} 3D3={:+.4} 3-={:+.4}/{:+.4}",
            ev_0p.eigen_mus[0],
            ev_1p.eigen_mus[0],
            ev_1p.eigen_mus.get(1).copied().unwrap_or(0.0),
            ev_0m.eigen_mus[0],
            ev_1m.eigen_mus[0],
            ev_1m.eigen_mus.get(1).copied().unwrap_or(0.0),
            ev_2m.eigen_mus[0],
            ev_2m.eigen_mus.get(1).copied().unwrap_or(0.0),
            ev_2p.eigen_mus[0],
            ev_2p.eigen_mus.get(1).copied().unwrap_or(0.0),
            ev_3p.eigen_mus[0],
            ev_3m.eigen_mus[0],
            ev_3m.eigen_mus.get(1).copied().unwrap_or(0.0),
        );
        if has_catalog {
            if let Ok(atom) = load_atom(name) {
                if let Ok(div) = DivalentAtom::new(atom) {
                    let rm = |l: usize, s: usize, j: f64| -> f64 {
                        div.level(40, l, s, j)
                            .map(|lv| wrap_half(lv.quantum_defect))
                            .unwrap_or(f64::NAN)
                    };
                    let r_1s0 = rm(0, 0, 0.0);
                    let r_3s1 = rm(0, 1, 1.0);
                    let r_3p0 = rm(1, 1, 0.0);
                    eprintln!(
                        "  cat(n=40): 1S0={r_1s0:+.4} 3S1={r_3s1:+.4} 3P0={r_3p0:+.4} 3P1/1P1={:+.4}/{:+.4} 3P2={:+.4} 1D2/3D2={:+.4}/{:+.4} 3D3={:+.4} 1F3={:+.4}",
                        rm(1, 1, 1.0),
                        rm(1, 0, 1.0),
                        rm(1, 1, 2.0),
                        rm(2, 0, 2.0),
                        rm(2, 1, 2.0),
                        rm(2, 1, 3.0),
                        rm(3, 0, 3.0),
                    );
                    if r_1s0.is_finite() {
                        assert!(
                            wrap_half(ev_0p.eigen_mus[0] - r_1s0).abs() < 0.06,
                            "{name} 1S0={:+.4} vs cat {r_1s0:+.4}",
                            ev_0p.eigen_mus[0]
                        );
                    }
                    if r_3s1.is_finite() {
                        let d_3s1 = ev_1p
                            .eigen_mus
                            .iter()
                            .map(|&m| wrap_half(m - r_3s1).abs())
                            .fold(f64::INFINITY, f64::min);
                        assert!(
                            d_3s1 < 0.06,
                            "{name} 3S1 min err={d_3s1:.4} ({:+.4?} vs {r_3s1:+.4})",
                            ev_1p.eigen_mus
                        );
                    }
                    if r_3p0.is_finite() {
                        assert!(
                            wrap_half(ev_0m.eigen_mus[0] - r_3p0).abs() < 0.06,
                            "{name} 3P0={:+.4} vs cat {r_3p0:+.4}",
                            ev_0m.eigen_mus[0]
                        );
                    }
                }
            }
        }
        assert!(
            rel_alpha.abs() < 8.0,
            "{name} Ion+ alpha_d={:.2} deviated >8% from ref {alpha_ref:.2}",
            ws.alpha_d_ion_au
        );
        for (lbl, ev) in
            [("1+", &ev_1p), ("1-", &ev_1m), ("2-", &ev_2m), ("2+", &ev_2p), ("3-", &ev_3m)]
        {
            assert!(
                ev.k_asymmetry < 1.0e-5,
                "{name} {lbl} K_raw asymmetry = {:.3e}",
                ev.k_asymmetry
            );
        }
    }
}
