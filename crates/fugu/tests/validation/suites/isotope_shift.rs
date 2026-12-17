//! Basis-limited helium check for the opt-in recoil operator (issue #18).
use fugu::angular::wigner6j;
use fugu::dcb::all_order::{CoulombSpace, LccsdConfig};
use fugu::dcb::dirac_fock::{DcbConfig, DiracFockAtom};
use fugu::dcb::sms::NonrelSmsOperator;
use fugu::Mat;

#[test]
fn test_helium_specific_mass_shift_finite_field() {
    // The nonrelativistic reference is a check on the sign and scale. The
    // finite DKB basis and relativistic orbitals limit the attainable accuracy.
    const REFERENCE: f64 = 0.159069;
    let mut cfg = DcbConfig::coulomb_only(2, Some(4), 2);
    cfg.r_max = 10.0;
    cfg.n_spans = 18;
    cfg.order_k = 7;
    cfg.n_gauss = 9;
    cfg.l_max = 3;
    let df = DiracFockAtom::solve(cfg);
    let mut cs = CoulombSpace::build(
        &df,
        &LccsdConfig {
            l_max: 3,
            n_virt_per_kappa: 10,
            k_max: 6,
            kernel_rank_tol: 1.0e-13,
            ..LccsdConfig::default()
        },
    );
    let sms = NonrelSmsOperator::from_coulomb_space(&df, &cs, 1.0).unwrap();
    // J = 0 even pairs `(a, b)` with `a <= b`, `j_a == j_b`, and `l_a == l_b`.
    let mut pairs = Vec::new();
    for (ia, &a) in cs.virt_indices.iter().enumerate() {
        for &b in &cs.virt_indices[ia..] {
            if cs.orbs[a].kappa == cs.orbs[b].kappa {
                pairs.push((a, b));
            }
        }
    }
    let build_j0 = |cs_eff: &CoulombSpace, only_sms: bool| -> Mat<f64> {
        let np = pairs.len();
        let mut h = Mat::zeros(np, np);
        let dir = |a: usize, b: usize, c: usize, d: usize| -> f64 {
            let (oa, ob, oc, od) =
                (&cs_eff.orbs[a], &cs_eff.orbs[b], &cs_eff.orbs[c], &cs_eff.orbs[d]);
            let k_lo = oa.l.abs_diff(oc.l).max(ob.l.abs_diff(od.l));
            let k_hi = (oa.l + oc.l).min(ob.l + od.l).min(cs_eff.k_max);
            let mut sum = 0.0;
            for k in k_lo..=k_hi {
                if only_sms && k != 1 {
                    continue;
                }
                let w6 = wigner6j(oa.j, ob.j, 0.0, od.j, oc.j, k as f64);
                if w6 == 0.0 {
                    continue;
                }
                let ph = if ((ob.j + oc.j).round() as i32).rem_euclid(2) == 0 { 1.0 } else { -1.0 };
                let xk = if only_sms { sms.x_k(k, a, b, c, d) } else { cs_eff.x_k(k, a, b, c, d) };
                sum += ph * w6 * xk;
            }
            sum
        };
        for r in 0..np {
            let (a, b) = pairs[r];
            let nr = if a == b { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
            for c in r..np {
                let (p, q) = pairs[c];
                let nc = if p == q { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
                let exch =
                    -if ((cs_eff.orbs[p].j + cs_eff.orbs[q].j).round() as i32).rem_euclid(2) == 0 {
                        1.0
                    } else {
                        -1.0
                    };
                let mut val = nr * nc * (dir(a, b, p, q) + exch * dir(a, b, q, p));
                if !only_sms && r == c {
                    val += cs_eff.orbs[a].energy_au + cs_eff.orbs[b].energy_au;
                }
                h[(r, c)] = val;
                h[(c, r)] = val;
            }
        }
        h
    };
    let eig0 = build_j0(&cs, false)
        .as_ref()
        .self_adjoint_eigen(colmat::Side::Lower, colmat::Par::Seq)
        .unwrap();
    let vectors = eig0.U();
    let recoil = build_j0(&cs, true);
    let mut expectation = 0.0;
    for i in 0..pairs.len() {
        for j in 0..pairs.len() {
            expectation += vectors[(i, 0)] * recoil[(i, j)] * vectors[(j, 0)];
        }
    }
    let step = 1.0e-4;
    let mut ground = |lambda: f64| {
        cs.with_signed_k1((lambda != 0.0).then(|| sms.channel().with_coupling(lambda))).unwrap();
        let e0 = build_j0(&cs, false)
            .as_ref()
            .self_adjoint_eigenvalues(colmat::Side::Lower, colmat::Par::Seq)
            .unwrap()[0];
        cs.with_signed_k1(None).unwrap();
        e0
    };
    let slope = (ground(step) - ground(-step)) / (2.0 * step);
    eprintln!("He 1s² K_SMS in a.u.  finite field {slope:.9}, expectation {expectation:.9}, reference {REFERENCE}");
    assert!((slope - expectation).abs() < 1.0e-7);
    assert!((slope / REFERENCE - 1.0).abs() < 0.02);
}

#[test]
fn test_hydrogen_bound_qed_lamb_shift_and_deuterium_isotope_shift() {
    use fugu::alkali::HydrogenSpectrum;
    use fugu::constants::CM_TO_GHZ;
    use fugu::{load_atom, AtomData, StateSpec};

    let h1 = load_atom("1H").unwrap();
    let d_mass = fugu::nuclear_data::NuclearData::get(1, 2).unwrap().mass_u.value;
    let h2 = AtomData::ab_initio(1, d_mass, 0).unwrap();
    let freq_mhz = |atom: &AtomData, a: &str, b: &str| -> f64 {
        let sa = StateSpec::parse(a).unwrap();
        let sb = StateSpec::parse(b).unwrap();
        let ea = HydrogenSpectrum::BoundQed.binding_cm(atom, &sa).unwrap();
        let eb = HydrogenSpectrum::BoundQed.binding_cm(atom, &sb).unwrap();
        (ea - eb).abs() * CM_TO_GHZ * 1000.0
    };

    // 1H 2S1/2 - 2P1/2 Lamb shift (Bezginov et al., Science 2019: 1057.8298(32) MHz).
    let lamb_2s_2p1 = freq_mhz(&h1, "2S1/2", "2P1/2");
    assert!(
        (lamb_2s_2p1 - 1057.8298).abs() < 0.005,
        "1H 2S-2P1/2 Lamb shift {lamb_2s_2p1:.6} MHz vs 1057.8298 MHz"
    );

    // 1H 2S1/2 - 2P3/2 interval (Hagley & Pipkin, PRL 1994: 9911.200(12) MHz).
    let int_2s_2p3 = freq_mhz(&h1, "2S1/2", "2P3/2");
    assert!(
        (int_2s_2p3 - 9911.200).abs() < 0.015,
        "1H 2S-2P3/2 interval {int_2s_2p3:.6} MHz vs 9911.200 MHz"
    );

    // 1H 1S1/2 - 2S1/2 (Parthey et al., PRL 2011: 2 466 061 413.187 035 MHz).
    let f_1s_2s = freq_mhz(&h1, "1S1/2", "2S1/2");
    assert!(
        (f_1s_2s - 2_466_061_413.187_035).abs() < 0.003,
        "1H 1S-2S {f_1s_2s:.6} MHz vs 2466061413.187035 MHz"
    );

    // 1H 1S1/2 - 3S1/2 (Grinin et al., Science 2020: 2 922 743 278.665 79(72) MHz).
    let f_1s_3s = freq_mhz(&h1, "1S1/2", "3S1/2");
    assert!(
        (f_1s_3s - 2_922_743_278.665_79).abs() < 0.002,
        "1H 1S-3S {f_1s_3s:.6} MHz vs 2922743278.66579 MHz"
    );

    // 1H F-resolved 2S1/2_F0 - 4P1/2_F1 (Beyer et al., Science 2017: 616 520 152.555 1(30) MHz).
    let level_freq_mhz = |atom: &AtomData, a: &str, b: &str| -> f64 {
        let la =
            HydrogenSpectrum::BoundQed.level(atom, &StateSpec::parse(a).unwrap(), None).unwrap();
        let lb =
            HydrogenSpectrum::BoundQed.level(atom, &StateSpec::parse(b).unwrap(), None).unwrap();
        la.transition_frequency_ghz(&lb) * 1000.0
    };
    let f_2sf0_4p1f1 = level_freq_mhz(&h1, "2S1/2_F0", "4P1/2_F1");
    assert!(
        (f_2sf0_4p1f1 - 616_520_152.555_1).abs() < 0.006,
        "1H 2S1/2_F0-4P1/2_F1 {f_2sf0_4p1f1:.6} MHz vs 616520152.5551 MHz"
    );

    // 2H - 1H 1S1/2 - 2S1/2 isotope shift (Parthey et al., PRL 2010: 670 994.334 606(15) MHz).
    let hd_shift = freq_mhz(&h2, "1S1/2", "2S1/2") - f_1s_2s;
    assert!(
        (hd_shift - 670_994.334_606).abs() < 0.0005,
        "2H-1H 1S-2S shift {hd_shift:.6} MHz vs 670994.334606 MHz"
    );

    // Light H-like ion 4He+ 2S1/2 - 2P1/2 Lamb shift (van Wijngaarden et al. 2000: 14 041.13(17) MHz).
    let he_plus = AtomData::ab_initio(2, 4.002_603_254, 1).unwrap();
    let he_lamb = freq_mhz(&he_plus, "2S1/2", "2P1/2");
    assert!(
        (he_lamb - 14_041.13).abs() < 1.0,
        "4He+ 2S-2P1/2 Lamb shift {he_lamb:.4} MHz vs 14041.13 MHz"
    );
}

#[test]
fn test_ccsd_isotope_shift_potassium_and_rubidium() {
    use fugu::dcb::isotope_shift::{ccsd_isotope_shift_cached, CcsdIsotopeConfig};
    use fugu::{load_atom, StateSpec};

    let cfg = CcsdIsotopeConfig::default();
    let cache = std::env::temp_dir().join(format!("fugu-val-cc-iso-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&cache);

    let k41 = load_atom("41K").unwrap();
    let k_d1 = ccsd_isotope_shift_cached(
        &k41,
        39,
        [&StateSpec::parse("4S1/2").unwrap(), &StateSpec::parse("4P1/2").unwrap()],
        cfg,
        Some(&cache),
    )
    .unwrap();
    assert!(
        (k_d1.isotope_shift_mhz / 235.27 - 1.0).abs() < 0.15,
        "41K-39K 4S-4P1/2 EA-CCSD {:.2} MHz vs +235.27 MHz",
        k_d1.isotope_shift_mhz
    );
    let k_5p = ccsd_isotope_shift_cached(
        &k41,
        39,
        [&StateSpec::parse("4S1/2").unwrap(), &StateSpec::parse("5P1/2").unwrap()],
        cfg,
        Some(&cache),
    )
    .unwrap();
    assert!(
        (k_5p.isotope_shift_mhz / 454.2 - 1.0).abs() < 0.15,
        "41K-39K 4S-5P1/2 EA-CCSD {:.2} MHz vs +454.2 MHz",
        k_5p.isotope_shift_mhz
    );

    let rb87 = load_atom("87Rb").unwrap();
    let rb_d1 = ccsd_isotope_shift_cached(
        &rb87,
        85,
        [&StateSpec::parse("5S1/2").unwrap(), &StateSpec::parse("5P1/2").unwrap()],
        cfg,
        Some(&cache),
    )
    .unwrap();
    assert!(
        (rb_d1.isotope_shift_mhz / 77.583 - 1.0).abs() < 0.20,
        "87Rb-85Rb 5S-5P1/2 EA-CCSD {:.2} MHz vs +77.583 MHz",
        rb_d1.isotope_shift_mhz
    );
    let rb_7s = ccsd_isotope_shift_cached(
        &rb87,
        85,
        [&StateSpec::parse("5S1/2").unwrap(), &StateSpec::parse("7S1/2").unwrap()],
        cfg,
        Some(&cache),
    )
    .unwrap();
    assert!(
        (rb_7s.isotope_shift_mhz / 131.533 - 1.0).abs() < 0.15,
        "87Rb-85Rb 5S-7S1/2 EA-CCSD {:.2} MHz vs +131.533 MHz",
        rb_7s.isotope_shift_mhz
    );
    let _ = std::fs::remove_dir_all(&cache);
}
