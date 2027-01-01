use super::*;
use crate::dcb::hyperfine::SingleParticleShell;

#[test]
fn test_divalent_hyperfine_input_validation_and_refusals() {
    let spin_zero = hyperfine_a("88Sr", "5_3P1").unwrap_err();
    assert!(spin_zero.contains("nuclear spin is zero"), "{spin_zero}");
    let bad_state = hyperfine_a("87Sr", "5S1/2").unwrap_err();
    assert!(bad_state.contains("integer-J LSJ state"), "{bad_state}");
    let j_zero = hyperfine_a("87Sr", "5_3P0").unwrap_err();
    assert!(j_zero.contains("J = 0"), "{j_zero}");
    let pauli = hyperfine_a("87Sr", "5_3S1").unwrap_err();
    assert!(pauli.contains("Pauli-forbidden"), "{pauli}");
    let core_occ = hyperfine_a("87Sr", "3_3D2").unwrap_err();
    assert!(core_occ.contains("occupied in the closed-shell core"), "{core_occ}");
    let high_ord = hyperfine_a("87Sr", "6_3P1").unwrap_err();
    assert!(high_ord.contains("principal valence states"), "{high_ord}");
    let high_l = hyperfine_a("87Sr", "4_3F2").unwrap_err();
    assert!(high_l.contains("l <= 2"), "{high_l}");
}

#[test]
fn test_divalent_hyperfine_sector_9be_invariants_and_json_cache_round_trip() {
    let (nuc, charge) = NuclearData::for_species("9Be").unwrap();
    let radius = nuc.r_rms_fm.as_ref().unwrap().value;
    let mu = nuc.mu_n.as_ref().unwrap().value;
    let q = nuc.q_barn.as_ref().map(|q| q.value);
    let mut cfg = DcbConfig::standard(nuc.z, Some(nuc.a), charge + 2);
    cfg.l_max = 2;
    cfg.r_max = 25.0;
    cfg.n_spans = 16;
    cfg.order_k = 5;
    cfg.n_gauss = 7;
    cfg.nuclear = NuclearModel::fermi_with_diffuseness(
        nuc.z,
        radius,
        DEFAULT_FERMI_SKIN_FM / (4.0 * 3.0_f64.ln()),
    );
    let mag_model = SingleParticleShell::from_nuclear_data(
        &cfg.nuclear,
        nuc.z,
        nuc.a,
        nuc.spin.value,
        &nuc.parity,
        mu,
    );
    assert!(matches!(
        mag_model,
        NuclearMagnetizationModel::SingleParticleShell { l_nuc: 1, aligned: true, .. }
    ));
    let (table, complete) = solve_divalent_hyperfine_sector(
        cfg.clone(),
        2,
        3,
        3,
        1,
        1,
        8,
        nuc.spin.value,
        mu,
        q,
        mag_model,
    )
    .unwrap();
    assert!(complete, "9Be J=1 odd sector must resolve completely");

    // Adaptive root search must step past 2p^2 3P1 in 9Be J=1 even to resolve both 3S1 and 3D1.
    let mut cfg_d = cfg;
    cfg_d.r_max = 35.0;
    cfg_d.n_spans = 24;
    let (even_j1, even_j1_complete) =
        solve_divalent_hyperfine_sector(cfg_d, 2, 4, 3, 1, 0, 8, nuc.spin.value, mu, q, mag_model)
            .unwrap();
    assert!(even_j1_complete, "9Be J=1 even sector must resolve completely");
    assert!(find_divalent_entry(&even_j1, 0, 1).is_some(), "9Be 3_3S1 must resolve");
    assert!(find_divalent_entry(&even_j1, 2, 1).is_some(), "9Be 3_3D1 must resolve past 2p^2 3P1");

    // JSON disk-cache serialization must succeed and round-trip without loss.
    let bytes =
        serde_json::to_vec(&table).expect("divalent sector table must be JSON-serializable");
    let decoded: DivalentHyperfineSectorTable =
        serde_json::from_slice(&bytes).expect("divalent sector table must deserialize");
    assert_eq!(decoded.len(), 2);

    let p1 = find_divalent_entry(&decoded, 1, 1).expect("9Be 2_3P1 must resolve");
    let sing = find_divalent_entry(&decoded, 1, 0).expect("9Be 2_1P1 must resolve");
    // Signs follow negative mu_n on 3P1, bare 2p CI differs from correlated DEA, and cavity is localized.
    assert!(p1.a_mhz < 0.0 && p1.a_df_mhz < 0.0 && (p1.a_mhz - p1.a_df_mhz).abs() > 1.0);
    assert!(p1.b_mhz.is_some_and(|b| b < 0.0) && p1.b_df_mhz.is_some_and(|b| b < 0.0));
    assert!(sing.a_mhz.is_finite() && sing.a_mhz.abs() < p1.a_mhz.abs());
    assert!(p1.box_edge_weight >= 0.0 && p1.box_edge_weight < WARN_EDGE_WEIGHT);

    // Coherent outer-10% edge overlap must include off-diagonal radial interference terms.
    let mut cfg_box = DcbConfig::coulomb_only(4, Some(9), 2);
    cfg_box.l_max = 1;
    cfg_box.r_max = 14.0;
    cfg_box.n_spans = 14;
    cfg_box.order_k = 5;
    cfg_box.n_gauss = 7;
    let df = DiracFockAtom::solve(cfg_box);
    let lcc = LccsdConfig { l_max: 1, n_virt_per_kappa: 3, k_max: 2, ..LccsdConfig::default() };
    let cs = CoulombSpace::build(&df, &lcc);
    let edge_mats = virtual_edge_overlap_matrices(&df, &cs);
    let s0 = cs.virt_by_kap[&-1][0];
    let p0 = cs.virt_by_kap[&-2][0];
    let p1_orb = cs.virt_by_kap[&-2][1];
    let pairs = [
        crate::dcb::cc::dea::DeaPair { a: s0, b: p0 },
        crate::dcb::cc::dea::DeaPair { a: s0, b: p1_orb },
    ];
    let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
    let w_plus = coherent_2p_box_edge_weight(&cs, &edge_mats, &pairs, 1, &[inv_sqrt2, inv_sqrt2]);
    let w_minus = coherent_2p_box_edge_weight(&cs, &edge_mats, &pairs, 1, &[inv_sqrt2, -inv_sqrt2]);
    assert!(
        (w_plus - w_minus).abs() > 1e-8,
        "coherent 2p edge diagnostic must reflect radial interference: plus={w_plus:e} minus={w_minus:e}"
    );

    // Neutral-screened principal-orbital verification must accept `ns np` and `ns (n+1)s` while
    // rejecting excited `ns (n+1)p` and `ns (n+2)s` states so higher series members can never
    // be substituted for unresolved principal terms.
    let s1 = cs.virt_by_kap[&-1][1];
    let s2 = cs.virt_by_kap[&-1][2];
    let principal = ScreenedPrincipalOrbitals::build(&df, &cs);
    assert!(principal.matches_principal(&cs, &pairs, 1, &[1.0, 0.0], 1));
    assert!(!principal.matches_principal(&cs, &pairs, 1, &[0.0, 1.0], 1));
    let s_pairs = [
        crate::dcb::cc::dea::DeaPair { a: s0, b: s1 },
        crate::dcb::cc::dea::DeaPair { a: s0, b: s2 },
    ];
    assert!(principal.matches_principal(&cs, &s_pairs, 1, &[1.0, 0.0], 0));
    assert!(!principal.matches_principal(&cs, &s_pairs, 1, &[0.0, 1.0], 0));
}

#[test]
fn test_spin_zero_is_refused() {
    let error = hyperfine_a("88Sr+", "5S1/2").unwrap_err();
    assert!(error.contains("nuclear spin is zero"), "{error}");
}

#[test]
fn test_radial_box_requires_a_bound_state_and_a_localized_tail() {
    let check = |energy, edge| require_localized_orbital("S", "test", energy, edge, 30.0);
    assert!(check(-0.1, 0.0).is_ok());
    assert!(check(-0.1, MAX_EDGE_WEIGHT).is_ok());
    for (energy, edge) in
        [(0.0, 0.0), (0.1, 0.0), (-0.1, MAX_EDGE_WEIGHT.next_up()), (-0.1, -0.01), (-0.1, f64::NAN)]
    {
        let error = check(energy, edge).unwrap_err();
        assert!(error.contains("radial box"), "{error}");
    }
}

#[test]
fn test_hyperfine_scales_cavity_for_excited_hydrogen_and_warns_near_ceiling() {
    let h2p = hyperfine_a_with_cache("1H", "2P1/2", None).unwrap();
    let h2p_df = h2p.a_df_mhz.expect("1H 2P1/2 DF baseline");
    assert!(h2p.df_box_edge_weight.is_some_and(|w| w < WARN_EDGE_WEIGHT));
    assert!(h2p.box_warning.is_none());

    // Automatic cavity scaling keeps 1H 4P1/2 and 8P1/2 DF baselines cleanly localized and exact (<0.2%).
    let h4p = hyperfine_a_with_cache("1H", "4P1/2", None).unwrap();
    let h4p_df = h4p.a_df_mhz.expect("1H 4P1/2 DF baseline");
    assert!(
        h4p.df_box_edge_weight.is_some_and(|w| w < WARN_EDGE_WEIGHT),
        "expected scaled 1H 4P1/2 DF edge weight < {WARN_EDGE_WEIGHT:e}, got {:?}",
        h4p.df_box_edge_weight
    );
    assert!(h4p.box_warning.is_none());
    assert!(
        (h4p_df - h2p_df / 8.0).abs() / (h2p_df / 8.0) < 1e-3,
        "1H 4P1/2 DF A = {h4p_df} vs exact {}",
        h2p_df / 8.0
    );

    let h8p = hyperfine_a_with_cache("1H", "8P1/2", None).unwrap();
    let h8p_df = h8p.a_df_mhz.expect("1H 8P1/2 DF baseline");
    assert!(h8p.df_box_edge_weight.is_some_and(|w| w < WARN_EDGE_WEIGHT));
    assert!(
        (h8p_df - h2p_df / 64.0).abs() / (h2p_df / 64.0) < 2e-3,
        "1H 8P1/2 DF A = {h8p_df} vs exact {}",
        h2p_df / 64.0
    );

    // Analytic bound-state QED for 1H 9P1/2 and 10P1/2 is independent of DF radial-box limits:
    // no clamped-wall warning is emitted, while 9P1/2 still records its DF baseline diagnostic.
    let h9p = hyperfine_a_with_cache("1H", "9P1/2", None).unwrap();
    assert_eq!(h9p.methods, vec![Method::HydrogenAnalytic, Method::BoundStateQed]);
    assert_eq!(h9p.box_edge_weight, 0.0);
    assert!(h9p.box_warning.is_none());
    assert!(
        h9p.df_box_edge_weight.is_some_and(|w| w > WARN_EDGE_WEIGHT),
        "expected DF baseline edge diagnostic on 1H 9P1/2 > {WARN_EDGE_WEIGHT:e}, got {:?}",
        h9p.df_box_edge_weight
    );
    let h10p = hyperfine_a_with_cache("1H", "10P1/2", None).unwrap();
    assert_eq!(h10p.methods, vec![Method::HydrogenAnalytic, Method::BoundStateQed]);
    assert_eq!(h10p.box_edge_weight, 0.0);
    assert!(h10p.box_warning.is_none());
    assert!(h10p.a_df_mhz.is_none());

    // Untabulated 1H nS (n >= 5) uses the Dirac-Fock radial cavity directly: near the 230 a0
    // ceiling, 1H 9S1/2 triggers the compression warning and 10S1/2 is refused.
    let h9s = hyperfine_a_with_cache("1H", "9S1/2", None).unwrap();
    assert_eq!(h9s.methods, vec![Method::DiracFock]);
    assert!(
        h9s.box_edge_weight > WARN_EDGE_WEIGHT,
        "expected 1H 9S1/2 edge weight > {WARN_EDGE_WEIGHT:e}, got {:e}",
        h9s.box_edge_weight
    );
    assert!(
        h9s.box_warning.as_deref().is_some_and(|w| w.contains("clamped-wall compression")),
        "expected clamped-wall compression warning on 1H 9S1/2, got {:?}",
        h9s.box_warning
    );
    let h10s = hyperfine_a_with_cache("1H", "10S1/2", None).unwrap_err();
    assert!(h10s.contains("outside the radial box range"), "{h10s}");
}

#[test]
fn test_missing_quadrupole_moment_reports_reason_on_7be_ion() {
    let out = hyperfine_a_with_cache("7Be+", "2P3/2", None).unwrap();
    assert_eq!(out.methods, vec![Method::EaEomCcsd, Method::EaCcsdResponse]);
    assert!(out.b_mhz.is_none());
    assert_eq!(out.b_reason.as_deref(), Some("no evaluated nuclear quadrupole moment Q_barn"));
}

#[test]
fn test_single_particle_shell_conversion_and_7li_nuclear_data() {
    let (nuc, _) = NuclearData::for_species("7Li").unwrap();
    let r_fm = nuc.r_rms_fm.as_ref().unwrap().value;
    let mu = nuc.mu_n.as_ref().unwrap().value;
    let nuclear = NuclearModel::fermi_with_diffuseness(
        nuc.z,
        r_fm,
        DEFAULT_FERMI_SKIN_FM / (4.0 * 3.0_f64.ln()),
    );
    let dcb_model = SingleParticleShell::from_nuclear_data(
        &nuclear,
        nuc.z,
        nuc.a,
        nuc.spin.value,
        &nuc.parity,
        mu,
    );
    let api_model: HyperfineMagnetizationModel = dcb_model.into();
    assert!(matches!(
        api_model,
        HyperfineMagnetizationModel::SingleParticleShell { l_nuc: 1, aligned: true, .. }
    ));
}

#[test]
fn test_ritz_qdt_state_derivative_matches_finite_difference() {
    // 133Cs S1/2 (iterative_n_star) and 87Rb S1/2 (fixed_n_minus_delta0)
    let cases = [
        (vec![4.049_353_2, 0.2391, 0.06, 11.0, -209.0], RitzConvention::IterativeNStar, 7usize),
        (vec![4.049_353_2, 0.2391, 0.06, 11.0, -209.0], RitzConvention::IterativeNStar, 12usize),
        (vec![3.131_180_4, 0.1784], RitzConvention::FixedNMinusDelta0, 6usize),
        (vec![3.131_180_4, 0.1784], RitzConvention::FixedNMinusDelta0, 12usize),
    ];
    let eps = 1e-5;
    for (coefs, conv, n) in cases {
        let state = ritz_qdt_state(n, &coefs, conv).unwrap();
        // Continuous finite difference in n via the exact Ritz equation.
        let nu_of = |nf: f64| -> f64 {
            match conv {
                RitzConvention::FixedNMinusDelta0 => {
                    let x = nf - coefs[0];
                    let mu: f64 =
                        coefs.iter().enumerate().map(|(k, &c)| c / x.powi((2 * k) as i32)).sum();
                    nf - mu
                }
                RitzConvention::IterativeNStar => {
                    let mut nu = nf - coefs[0];
                    for _ in 0..64 {
                        let mu: f64 = coefs
                            .iter()
                            .enumerate()
                            .map(|(k, &c)| c / nu.powi((2 * k) as i32))
                            .sum();
                        let next = nf - mu;
                        if (next - nu).abs() < 1e-14 {
                            return next;
                        }
                        nu = next;
                    }
                    nu
                }
            }
        };
        let fd = (nu_of(n as f64 + eps) - nu_of(n as f64 - eps)) / (2.0 * eps);
        assert!(
            (state.dnu_dn - fd).abs() < 1e-9,
            "dnu/dn mismatch for {conv:?} n={n}: analytic={} vs fd={}",
            state.dnu_dn,
            fd
        );
    }
}

#[test]
fn test_hyperfine_a_qdt_scaled_hydrogen_and_validation() {
    let h2p = hyperfine_a_with_cache("1H", "2P1/2", None).unwrap();
    let scaled = hyperfine_a_qdt_scaled(
        "1H",
        "4P1/2",
        "2P1/2",
        QdtState { nu: 2.0, dnu_dn: 1.0 },
        QdtState { nu: 4.0, dnu_dn: 1.0 },
        Method::HydrogenAnalytic,
        None,
    )
    .unwrap();
    assert_eq!(scaled.methods, vec![Method::HydrogenAnalytic, Method::BoundStateQed]);
    assert!(scaled.box_warning.is_none());
    let qdt = scaled.qdt_scaling.as_ref().unwrap();
    assert!((qdt.scale_factor - 0.125).abs() < 1e-15);
    assert!((scaled.a_mhz - h2p.a_mhz * 0.125).abs() < 1e-12);

    // Channel mismatch is rejected.
    let mismatch = hyperfine_a_qdt_scaled(
        "1H",
        "4P1/2",
        "2S1/2",
        QdtState { nu: 2.0, dnu_dn: 1.0 },
        QdtState { nu: 4.0, dnu_dn: 1.0 },
        Method::HydrogenAnalytic,
        None,
    )
    .unwrap_err();
    assert!(mismatch.contains("same (l, j) channel"), "{mismatch}");

    // Unlocalized DF anchor (1H 9S1/2 near the 230 a0 ceiling has box_edge_weight > WARN_EDGE_WEIGHT) is rejected.
    let diffuse = hyperfine_a_qdt_scaled(
        "1H",
        "12S1/2",
        "9S1/2",
        QdtState { nu: 9.0, dnu_dn: 1.0 },
        QdtState { nu: 12.0, dnu_dn: 1.0 },
        Method::HydrogenAnalytic,
        None,
    )
    .unwrap_err();
    assert!(diffuse.contains("not cleanly localized"), "{diffuse}");
}

#[test]
fn test_one_electron_bound_qed_hyperfine_and_fallback() {
    let h1s = hyperfine_a_with_cache("1H", "1S1/2", None).unwrap();
    assert_eq!(h1s.methods, vec![Method::HydrogenAnalytic, Method::BoundStateQed]);
    assert!((h1s.a_mhz - 1_420.402_8).abs() < 0.005, "1H 1S1/2 A = {} MHz", h1s.a_mhz);
    assert!(
        h1s.a_df_mhz.is_some_and(|df| (df - 1420.339).abs() < 0.02),
        "1H 1S1/2 DF baseline = {:?}",
        h1s.a_df_mhz
    );
    assert!(
        matches!(
            h1s.nuclear.magnetization_model,
            HyperfineMagnetizationModel::EvaluatedZemach { r_zemach_bohr, source }
                if r_zemach_bohr > 0.0 && source.contains("2211.05419")
        ),
        "expected EvaluatedZemach model for 1H 1S1/2 bound-QED result, got {:?}",
        h1s.nuclear.magnetization_model
    );
    assert!(
        (-5e-5..-2e-5).contains(&h1s.bohr_weisskopf_rel_shift),
        "expected 1H 1S1/2 Zemach shift ≈ -3.57e-5, got {}",
        h1s.bohr_weisskopf_rel_shift
    );
    assert!(
        matches!(
            h1s.df_magnetization_model,
            Some(HyperfineMagnetizationModel::UniformBall { r_mag_bohr }) if r_mag_bohr > 0.0
        ),
        "expected DF baseline UniformBall model on 1H 1S1/2, got {:?}",
        h1s.df_magnetization_model
    );
    assert!(
        h1s.df_bohr_weisskopf_rel_shift.is_some_and(|s| s < 0.0 && s.abs() < 1e-4),
        "unexpected DF baseline Bohr-Weisskopf shift: {:?}",
        h1s.df_bohr_weisskopf_rel_shift
    );

    let h2s = hyperfine_a_with_cache("1H", "2S1/2", None).unwrap();
    assert_eq!(h2s.methods, vec![Method::HydrogenAnalytic, Method::BoundStateQed]);
    assert!((h2s.a_mhz - 177.5565).abs() < 0.001, "1H 2S1/2 A = {} MHz", h2s.a_mhz);

    // Untabulated nS (no N(5S) entry in CODATA Table X) gracefully falls back to Dirac-Fock.
    let h5s = hyperfine_a_with_cache("1H", "5S1/2", None).unwrap();
    assert_eq!(h5s.methods, vec![Method::DiracFock]);
    assert!(matches!(
        h5s.nuclear.magnetization_model,
        HyperfineMagnetizationModel::UniformBall { .. }
    ));
    assert!(h5s.df_magnetization_model.is_none());
    assert!((h5s.a_mhz - 1420.34 / 125.0).abs() < 0.05, "1H 5S1/2 A = {} MHz", h5s.a_mhz);

    // Huge untabulated nS is rejected in O(1) time without summing an O(n) harmonic series.
    let huge = hyperfine_a_with_cache("1H", "100000000000S1/2", None).unwrap_err();
    assert!(huge.contains("outside the radial box basis"), "{huge}");

    // 2H 2P3/2 carries both analytic bound-state QED A and quadrupole B with point magnetic dipole.
    let d2p3 = hyperfine_a_with_cache("2H", "2P3/2", None).unwrap();
    assert_eq!(d2p3.methods, vec![Method::HydrogenAnalytic, Method::BoundStateQed]);
    assert_eq!(d2p3.nuclear.magnetization_model, HyperfineMagnetizationModel::Point);
    assert_eq!(d2p3.bohr_weisskopf_rel_shift, 0.0);
    assert!(d2p3.b_mhz.is_some_and(|b| b.is_finite() && b > 0.0));
}

#[test]
fn test_alkali_df_anchor_localization_rule() {
    // Representative fast routine-CI check of the universal turning-point localization rule
    // (r+(ν, l) <= 45.0 a0 sits cleanly inside the automatically scaled cavity); heavier
    // closed-core alkalis (23Na, 39K) are covered in opt-in physics validation.
    const R_PLUS_LOCALIZED_MAX: f64 = 45.0;
    for species in ["1H", "7Li"] {
        let atom = load_atom(species).unwrap();
        let (nucleus, charge) = NuclearData::for_species(species).unwrap();
        let radius = nucleus.r_rms_fm.as_ref().unwrap().value;
        let z_net = charge + 1;
        let core = validate_closed_core(nucleus.z, z_net).unwrap();
        let bare_core = core.is_empty();
        let mut df_by_cavity: BTreeMap<(u64, usize), DiracFockAtom> = BTreeMap::new();
        let qd = atom.quantum_defects.as_ref().unwrap();
        for (ch, l, j) in [
            ("S1/2", 0usize, 0.5f64),
            ("P1/2", 1, 0.5),
            ("P3/2", 1, 1.5),
            ("D3/2", 2, 1.5),
            ("D5/2", 2, 2.5),
        ] {
            let Some(coefs) = qd.series.get(ch) else { continue };
            let conv = atom.series_meta(ch).map_or(qd.convention, |m| m.convention);
            let kappa = kappa_from_lj(l, j);
            let occupied = core.iter().filter(|&&(_, _, _, k)| k == kappa).count();
            let n_base = l + 1 + occupied;
            let highest_localized = (0..=3)
                .filter_map(|ord| {
                    let n = n_base + ord;
                    let qdt = ritz_qdt_state(n, coefs, conv).ok()?;
                    let r_plus = qdt.nu
                        * qdt.nu
                        * (1.0 + (1.0 - (l * (l + 1)) as f64 / (qdt.nu * qdt.nu)).max(0.0).sqrt());
                    (r_plus <= R_PLUS_LOCALIZED_MAX).then_some((ord, n, r_plus))
                })
                .next_back();
            if let Some((ord, n, r_plus)) = highest_localized {
                let principal = !bare_core && ord == 0 && EA_CHANNELS.contains(&kappa);
                let (r_max, n_spans) = cavity_for_state(l, ord, z_net, bare_core, principal);
                let df = df_by_cavity.entry((r_max.to_bits(), n_spans)).or_insert_with(|| {
                    let mut cfg = DcbConfig::standard(nucleus.z, Some(nucleus.a), z_net);
                    cfg.r_max = r_max;
                    cfg.n_spans = n_spans;
                    cfg.l_max = 2;
                    cfg.nuclear = NuclearModel::fermi_with_diffuseness(
                        nucleus.z,
                        radius,
                        DEFAULT_FERMI_SKIN_FM / (4.0 * 3.0_f64.ln()),
                    );
                    let solved = DiracFockAtom::solve(cfg);
                    assert!(solved.scf_converged, "{species} DF did not converge");
                    solved
                });
                let orb = df
                    .spectrum
                    .get(&kappa)
                    .and_then(|v| v.get(occupied + ord))
                    .unwrap_or_else(|| panic!("{species} {n}{ch} missing from DF spectrum"));
                let edge = orbital_box_edge_weight(df, orb);
                assert!(
                    edge <= WARN_EDGE_WEIGHT,
                    "{species} {n}{ch} (r+={r_plus:.2}, r_max={r_max}) exceeded WARN_EDGE_WEIGHT: {edge:.3e}"
                );
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn test_hyperfine_ea_ccsdt_excited_and_cross_isotope_core_seed() {
    // 1. Direct gauge-invariance and overlap-threshold check for the cross-isotope CCSD core seed.
    let mut cfg = DcbConfig::coulomb_only(3, Some(7), 1);
    cfg.l_max = 1;
    cfg.r_max = 20.0;
    cfg.n_spans = 14;
    cfg.order_k = 5;
    cfg.n_gauss = 7;
    let df = DiracFockAtom::solve(cfg);
    let lcc = LccsdConfig { l_max: 1, n_virt_per_kappa: 3, k_max: 2, ..LccsdConfig::default() };
    let mut cs = CoulombSpace::build(&df, &lcc);
    let cc = solve_ccsd_core(&cs, &lcc);
    assert!(cc.is_converged());
    let encoded = encode_ccsd_core_seed(&df, &cs, &cc);
    let (t1_same, t2_same) =
        decode_ccsd_core_seed(&encoded, &df, &cs).expect("identical space must decode seed");
    assert_eq!(t1_same, cc.core.t1);
    assert_eq!(t2_same.data, cc.core.t2.data);

    // Direct check of public `sdt` excited/ground root solver & batched core-field response on 7Li.
    {
        use crate::dcb::cc::sdt::{
            solve_ccsdt_core_with_active, ActiveTriplesSpace, EaSdtHamiltonian,
        };
        let active = ActiveTriplesSpace::with_virt_cap(&cs, 2, Some(2), Some(2));
        let ccsdt = solve_ccsdt_core_with_active(&cs, &cc, &lcc, active).unwrap();
        assert!(ccsdt.is_converged());
        let sdt_ham = EaSdtHamiltonian::new(&ccsdt, &cs, -1).unwrap();
        let v_idx = cs.virt_by_kap[&-1][0];
        let sd_root = sdt_ham.ea_sd().solve_for_orbital(v_idx, lcc.tol, lcc.max_iters).unwrap();
        let sdt_root =
            sdt_ham.solve_for_orbital_with_sd_root(v_idx, &sd_root, 1e-9, lcc.max_iters).unwrap();
        assert!(sdt_root.energy < 0.0);
        let m1_pt = reduced_m1_matrix(&df, &cs, NuclearMagnetizationModel::Point);
        let (r1, r2) = sdt_ham
            .relaxed_moments_batch(&[(&sdt_ham, &sdt_root)], &[m1_pt.as_slice()], &[])
            .unwrap();
        assert!(r1.len() == 1 && r1[0].len() == 1 && r1[0][0].is_finite() && r1[0][0] != 0.0);
        assert!(r2.is_empty());
    }

    // Flip orbital signs arbitrarily and verify exact gauge transformation of (t1, t2).
    let signs: Vec<f64> =
        (0..cs.orbs.len()).map(|i| if !i.is_multiple_of(2) { -1.0 } else { 1.0 }).collect();
    for (i, &s) in signs.iter().enumerate() {
        if s < 0.0 {
            for v in &mut cs.orbs[i].p {
                *v = -*v;
            }
            for v in &mut cs.orbs[i].q {
                *v = -*v;
            }
        }
    }
    let (t1_flip, t2_flip) =
        decode_ccsd_core_seed(&encoded, &df, &cs).expect("sign-flipped orbitals must decode seed");
    let nc = cs.core_indices.len();
    let nv = cs.virt_indices.len();
    for ia in 0..nc {
        let sa = signs[cs.core_indices[ia]];
        for im in 0..nv {
            let sm = signs[cs.virt_indices[im]];
            let want = sa * sm * cc.core.t1[ia * nv + im];
            assert!((t1_flip[ia * nv + im] - want).abs() < 1e-14);
        }
        for ib in 0..nc {
            let sb = signs[cs.core_indices[ib]];
            for im in 0..nv {
                let sm = signs[cs.virt_indices[im]];
                for in_ in 0..nv {
                    let sn = signs[cs.virt_indices[in_]];
                    let want_s = sa * sb * sm * sn;
                    for k in 0..=cs.k_max {
                        let want = want_s * cc.core.t2.get(k, ia, ib, im, in_);
                        assert!((t2_flip.get(k, ia, ib, im, in_) - want).abs() < 1e-14);
                    }
                }
            }
        }
    }

    // Perturb an orbital below the 0.99 overlap gate and verify the seed is safely rejected.
    for v in &mut cs.orbs[0].p {
        *v *= 0.95;
    }
    for v in &mut cs.orbs[0].q {
        *v *= 0.95;
    }
    assert!(decode_ccsd_core_seed(&encoded, &df, &cs).is_none());

    // 2. End-to-end cross-isotope warm start (6Li -> 7Li), v14 disk-cache hit, and excited 7Li 3S1/2.
    let dir = std::env::temp_dir().join(format!("fugu_hfs_w1_seed_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let li6 = hyperfine_a_with_cache("6Li", "2S1/2", Some(&dir)).unwrap();
    assert_eq!(li6.methods, vec![Method::EaEomCcsd, Method::EaCcsdResponse]);

    let entries: Vec<String> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok().and_then(|e| e.file_name().into_string().ok()))
        .collect();
    assert!(
        entries.iter().any(|name| name.starts_with("hyperfine_core_seed_v1_z3_q0_")),
        "expected cross-isotope core seed file in {entries:?}"
    );
    assert!(
        entries.iter().any(|name| name.starts_with("hyperfine_ccsd_v14_z3_a6_q0_")),
        "expected v14 hyperfine table file in {entries:?}"
    );

    let li7_warm = hyperfine_a_with_cache("7Li", "2S1/2", Some(&dir)).unwrap();
    let li7_hit = hyperfine_a_with_cache("7Li", "2S1/2", Some(&dir)).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let li7_cold = hyperfine_a_with_cache("7Li", "2S1/2", None).unwrap();

    assert_eq!(li7_warm.methods, vec![Method::EaEomCcsd, Method::EaCcsdResponse]);
    assert_eq!(li7_hit.methods, vec![Method::EaEomCcsd, Method::EaCcsdResponse]);
    assert_eq!(li7_cold.methods, vec![Method::EaEomCcsd, Method::EaCcsdResponse]);
    assert_eq!(li7_hit.a_mhz, li7_warm.a_mhz);
    assert!(
        (li7_warm.a_mhz - li7_cold.a_mhz).abs() < 1e-6,
        "warm={:.9} vs cold={:.9}",
        li7_warm.a_mhz,
        li7_cold.a_mhz
    );
    assert!(
        (li7_warm.bohr_weisskopf_rel_shift - li7_cold.bohr_weisskopf_rel_shift).abs() < 1e-9,
        "bw warm={:.9e} vs cold={:.9e}",
        li7_warm.bohr_weisskopf_rel_shift,
        li7_cold.bohr_weisskopf_rel_shift
    );

    // Excited ordinal >= 1 root tracking (7Li 3S1/2 ≈ 93.1 MHz, distinct from 2S1/2 ≈ 401.7 MHz).
    let li7_3s = hyperfine_a_with_cache("7Li", "3S1/2", None).unwrap();
    assert_eq!(li7_3s.methods, vec![Method::EaEomCcsd, Method::EaCcsdResponse]);
    assert!(
        (85.0..100.0).contains(&li7_3s.a_mhz),
        "expected 7Li 3S1/2 EA-EOM-CCSD A ≈ 93.1 MHz, got {} MHz",
        li7_3s.a_mhz
    );
}

#[test]
fn test_hyperfine_qdt_turning_point_and_typed_box_error() {
    assert!((HYPERFINE_R_PLUS_LOCALIZED_MAX - 45.0).abs() < 1e-12);
    // At fixed effective quantum number a doubly charged core halves the radius.
    assert_eq!(ritz_outer_turning_point(6.0, 0, 1), 72.0);
    assert_eq!(ritz_outer_turning_point(6.0, 0, 2), 36.0);
    assert!(ritz_outer_turning_point(6.0, 2, 1) < 72.0);
    // Typed radial-box refusal classifies cleanly without matching arbitrary errors.
    let out_of_box = hyperfine_a_inner("87Rb", "60S1/2", None, false).unwrap_err();
    assert!(matches!(out_of_box, DirectHyperfineError::OutsideRadialBox(_)));
    let spin_zero = hyperfine_a_inner("88Sr+", "5S1/2", None, false).unwrap_err();
    assert!(matches!(spin_zero, DirectHyperfineError::Other(_)));
}
