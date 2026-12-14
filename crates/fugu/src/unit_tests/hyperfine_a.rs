use super::*;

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
fn test_divalent_hyperfine_sector_9be_small_basis_matches_signs_and_scale() {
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
    let table =
        solve_divalent_hyperfine_sector(cfg, 2, 3, 3, 1, 1, 2, nuc.spin.value, mu, q).unwrap();
    let p1 = table.get(&(1, 1)).expect("9Be 2_3P1 must resolve");
    let sing = table.get(&(1, 0)).expect("9Be 2_1P1 must resolve");
    // Blachman & Lurio (1967): 9Be 2s2p 3P1 A = -139.373 MHz, B = -0.71 MHz.
    assert!(
        (p1.a_mhz - (-139.373)).abs() / 139.373 < 0.15,
        "9Be 2_3P1 A = {} MHz (ref -139.373)",
        p1.a_mhz
    );
    assert!(p1.b_mhz.is_some_and(|b| b < 0.0 && b > -2.0), "9Be 2_3P1 B = {:?}", p1.b_mhz);
    assert!(sing.a_mhz < 0.0 && sing.a_mhz.is_finite(), "9Be 2_1P1 A = {}", sing.a_mhz);
    assert!(p1.box_edge_weight < WARN_EDGE_WEIGHT);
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
    assert!(h2p.box_edge_weight < WARN_EDGE_WEIGHT);
    assert!(h2p.box_warning.is_none());

    // Automatic cavity scaling keeps 1H 4P1/2 and 8P1/2 cleanly localized and exact (<0.2%).
    let h4p = hyperfine_a_with_cache("1H", "4P1/2", None).unwrap();
    assert!(
        h4p.box_edge_weight < WARN_EDGE_WEIGHT,
        "expected scaled 1H 4P1/2 edge weight < {WARN_EDGE_WEIGHT:e}, got {:e}",
        h4p.box_edge_weight
    );
    assert!(h4p.box_warning.is_none());
    assert!(
        (h4p.a_mhz - h2p.a_mhz / 8.0).abs() / (h2p.a_mhz / 8.0) < 1e-3,
        "1H 4P1/2 A = {} vs exact {}",
        h4p.a_mhz,
        h2p.a_mhz / 8.0
    );

    let h8p = hyperfine_a_with_cache("1H", "8P1/2", None).unwrap();
    assert!(h8p.box_edge_weight < WARN_EDGE_WEIGHT);
    assert!(
        (h8p.a_mhz - h2p.a_mhz / 64.0).abs() / (h2p.a_mhz / 64.0) < 2e-3,
        "1H 8P1/2 A = {} vs exact {}",
        h8p.a_mhz,
        h2p.a_mhz / 64.0
    );

    // Near the 230 a0 ceiling, 1H 9P1/2 triggers the compression warning and 10P1/2 is refused.
    let h9p = hyperfine_a_with_cache("1H", "9P1/2", None).unwrap();
    assert!(
        h9p.box_edge_weight > WARN_EDGE_WEIGHT,
        "expected 1H 9P1/2 edge weight > {WARN_EDGE_WEIGHT:e}, got {:e}",
        h9p.box_edge_weight
    );
    assert!(
        h9p.box_warning.as_deref().is_some_and(|w| w.contains("clamped-wall compression")),
        "expected clamped-wall compression warning on 1H 9P1/2, got {:?}",
        h9p.box_warning
    );
    let h10p = hyperfine_a_with_cache("1H", "10P1/2", None).unwrap_err();
    assert!(h10p.contains("outside the radial box range"), "{h10p}");
}

#[test]
fn test_missing_quadrupole_moment_reports_reason_on_7be_ion() {
    let out = hyperfine_a_with_cache("7Be+", "2P3/2", None).unwrap();
    assert!(out.b_mhz.is_none());
    assert_eq!(out.b_reason.as_deref(), Some("no evaluated nuclear quadrupole moment Q_barn"));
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
    assert_eq!(scaled.methods, vec![Method::DiracFock, Method::HydrogenAnalytic]);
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

    // Unlocalized anchor (1H 9P1/2 near the 230 a0 ceiling has box_edge_weight > WARN_EDGE_WEIGHT) is rejected.
    let diffuse = hyperfine_a_qdt_scaled(
        "1H",
        "12P1/2",
        "9P1/2",
        QdtState { nu: 9.0, dnu_dn: 1.0 },
        QdtState { nu: 12.0, dnu_dn: 1.0 },
        Method::HydrogenAnalytic,
        None,
    )
    .unwrap_err();
    assert!(diffuse.contains("not cleanly localized"), "{diffuse}");
}

#[test]
fn test_alkali_df_anchor_localization_rule() {
    // Universal turning-point localization rule used by table mappings:
    // every state with outer classical turning point r+(ν, l) <= 21.3 a0 sits cleanly
    // inside the 45 a0 radial cavity (outer-10% weight <= WARN_EDGE_WEIGHT).
    const R_PLUS_LOCALIZED_MAX: f64 = 21.3;
    for species in ["1H", "7Li", "23Na", "39K"] {
        let atom = load_atom(species).unwrap();
        let (nucleus, charge) = NuclearData::for_species(species).unwrap();
        let radius = nucleus.r_rms_fm.as_ref().unwrap().value;
        let mut cfg = DcbConfig::standard(nucleus.z, Some(nucleus.a), charge + 1);
        cfg.r_max = DcbConfig::COMMAND_R_MAX;
        cfg.n_spans = DcbConfig::COMMAND_N_SPANS;
        cfg.l_max = 3;
        cfg.nuclear = NuclearModel::fermi_with_diffuseness(
            nucleus.z,
            radius,
            DEFAULT_FERMI_SKIN_FM / (4.0 * 3.0_f64.ln()),
        );
        let df = DiracFockAtom::solve(cfg);
        assert!(df.scf_converged, "{species} DF did not converge");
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
            let occupied = df.core_orbitals.iter().filter(|o| o.kappa == kappa).count();
            let n_base = l + 1 + occupied;
            for ord in 0..3 {
                let n = n_base + ord;
                let Ok(qdt) = ritz_qdt_state(n, coefs, conv) else { continue };
                let r_plus = qdt.nu
                    * qdt.nu
                    * (1.0 + (1.0 - (l * (l + 1)) as f64 / (qdt.nu * qdt.nu)).max(0.0).sqrt());
                if r_plus <= R_PLUS_LOCALIZED_MAX {
                    let orb =
                        df.spectrum.get(&kappa).and_then(|v| v.get(occupied + ord)).unwrap_or_else(
                            || panic!("{species} {n}{ch} missing from DF spectrum"),
                        );
                    let edge = orbital_box_edge_weight(&df, orb);
                    assert!(
                        edge <= WARN_EDGE_WEIGHT,
                        "{species} {n}{ch} (r+={r_plus:.2}) exceeded WARN_EDGE_WEIGHT: {edge:.3e}"
                    );
                }
            }
        }
    }
}
