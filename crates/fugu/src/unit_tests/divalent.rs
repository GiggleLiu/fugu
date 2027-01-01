use super::*;
#[cfg(feature = "dcb")]
use crate::{list_atoms, low_n_e1_supported, solve_low_n_e1};
use crate::{load_atom, StateSpec};
#[cfg(feature = "dcb")]
use std::collections::BTreeMap;

#[cfg(feature = "dcb")]
fn populate_ci(atom: &DivalentAtom, levels: &BTreeMap<String, f64>, config: &LowNE1Config) {
    let table = solve_low_n_e1(
        atom.data.atomic_number(),
        atom.data.mass_amu.value.round() as u32,
        Some(levels),
        config,
    )
    .unwrap_or_else(|err| panic!("{}: {err}", atom.data.species));
    atom.low_n_e1.set(Ok(table)).unwrap();
}

#[cfg(feature = "dcb")]
fn compact_dea_config() -> LowNE1Config {
    LowNE1Config {
        r_max: 28.0,
        n_spans: 14,
        l_max: 2,
        n_orb_per_kappa: 3,
        n_roots_per_sector: 5,
        occ_threshold: None,
        core_min_energy_au: -1.6,
        include_hole_self_energy: false,
        ..LowNE1Config::default()
    }
}

#[cfg(feature = "dcb")]
fn compact_validation_dea_config() -> LowNE1Config {
    LowNE1Config {
        r_max: 35.0,
        n_spans: 22,
        l_max: 4,
        n_orb_per_kappa: 4,
        n_roots_per_sector: 2,
        occ_threshold: Some(1.0e-4),
        core_min_energy_au: -5.0,
        include_hole_self_energy: true,
        id_tolerance_cm: 1500.0,
        ..LowNE1Config::default()
    }
}

#[cfg(feature = "dcb")]
const COMPACT_SR_LABELS: &[&str] = &[
    "5_1S0", "5_3P0", "5_3P1", "5_3P2", "4_3D1", "4_3D2", "4_3D3", "4_1D2", "5_1P1", "6_3S1",
    "6_1S0",
];

#[cfg(feature = "dcb")]
fn compact_sr_data() -> crate::atoms::AtomData {
    let mut data = load_atom("88Sr").unwrap();
    data.mqdt
        .as_mut()
        .unwrap()
        .low_n_levels_cm
        .retain(|label, _| COMPACT_SR_LABELS.contains(&label.as_str()));
    data
}

#[cfg(feature = "dcb")]
fn sr() -> &'static DivalentAtom {
    static ATOM: OnceLock<DivalentAtom> = OnceLock::new();
    ATOM.get_or_init(|| {
        let atom = DivalentAtom::new(compact_sr_data()).unwrap();
        let cfg = compact_dea_config();
        let mut table = solve_low_n_e1(38, 88, None, &cfg).unwrap();
        // Match the lowest 11 `5s nl` catalog labels to the ordered singly-excited `(0, l)` roots
        // in the compact 28 a0 test cavity (skipping doubly-excited `4d^2`/`5p^2` intruders and
        // higher levels added for full 45 a0 production tables).
        let mut by_sector: BTreeMap<(usize, usize, usize), Vec<(String, f64)>> = BTreeMap::new();
        for (label, &e_cm) in &atom.data.mqdt.as_ref().unwrap().low_n_levels_cm {
            let sp = StateSpec::parse(label).unwrap();
            by_sector
                .entry((sp.j as usize, sp.l % 2, sp.l))
                .or_default()
                .push((label.clone(), e_cm));
        }
        for ((j, parity, l), mut entries) in by_sector {
            entries.sort_by(|a, b| a.1.total_cmp(&b.1));
            let matching: Vec<usize> = table
                .states
                .iter()
                .enumerate()
                .filter(|(_, s)| (s.j, s.parity) == (j, parity) && s.dominant_l == (0, l))
                .map(|(idx, _)| idx)
                .collect();
            for (k, (label, e_cm)) in entries.into_iter().enumerate() {
                let &idx = matching.get(k).unwrap_or_else(|| {
                    panic!("missing 88Sr (0, {l}) root #{k} in ({j}, {parity}) for {label}")
                });
                table.states[idx].label = Some(label);
                table.states[idx].e_ref_cm = Some(e_cm);
            }
        }
        atom.low_n_e1.set(Ok(table)).unwrap();
        atom
    })
}

fn level(atom: &DivalentAtom, name: &str) -> DivalentLevel {
    let state = StateSpec::parse(name).unwrap();
    atom.level(state.n, state.l, state.s as usize, state.j).unwrap()
}

fn source(atom: &DivalentAtom, a: &str, b: &str) -> E1Source {
    atom.e1_source(&level(atom, a), &level(atom, b))
}

#[test]
fn test_divalent_series_results_preserves_errors_and_successes() {
    let atom = DivalentAtom::new(load_atom("88Sr").unwrap()).unwrap();

    let missing = atom.series_results(2, 0, 1.0, 20, 21);
    assert_eq!(missing.len(), 2);
    for ((n, res), expected_n) in missing.iter().zip(20..=21) {
        assert_eq!(*n, expected_n);
        let err = res.as_ref().unwrap_err().to_string();
        assert!(err.contains("no MQDT channel for 88Sr"), "{err}");
    }
    assert!(atom.series(2, 0, 1.0, 20, 21).is_empty());

    let mixed = atom.series_results(0, 0, 0.0, 4, 5);
    assert_eq!(mixed.len(), 2);
    assert_eq!(mixed[0].0, 4);
    assert!(mixed[0].1.as_ref().unwrap_err().to_string().contains("n=4, l=0, s=0, j=0"));
    assert_eq!(mixed[1].0, 5);
    assert_eq!(mixed[1].1.as_ref().unwrap().n, 5);
    let mixed_ok = atom.series(0, 0, 0.0, 4, 5);
    assert_eq!(mixed_ok.len(), 1);
    assert_eq!(mixed_ok[0].n, 5);

    let ok_results = atom.series_results(0, 0, 0.0, 30, 32);
    let ok_series = atom.series(0, 0, 0.0, 30, 32);
    assert_eq!(ok_results.len(), 3);
    assert_eq!(ok_series.len(), 3);
    for (((n, res), lv), expected_n) in ok_results.iter().zip(&ok_series).zip(30..=32) {
        assert_eq!(*n, expected_n);
        let res_lv = res.as_ref().unwrap();
        assert_eq!(res_lv.n, lv.n);
        assert_eq!(res_lv.energy_cm.to_bits(), lv.energy_cm.to_bits());
    }
}

#[cfg(feature = "dcb")]
#[test]
fn test_sr_e1_dispatch_sources() {
    for (a, b, expected) in [
        ("5_3P0", "6_3S1", E1Source::DeaEomCcsd),
        ("5_1S0", "5_1P1", E1Source::DeaEomCcsd),
        ("5_1S0", "5_3P1", E1Source::DeaEomCcsd),
        ("4_1D2", "5_1P1", E1Source::DeaEomCcsd),
        ("5_1S0", "5_3P0", E1Source::Coulomb),
        ("5_3P2", "7_3S1", E1Source::CoulombLowLevel),
        ("5_1P1", "30_1D2", E1Source::CoulombLowLevel),
        ("40_3S1", "41_3P0", E1Source::Coulomb),
    ] {
        let (a, b) = (level(sr(), a), level(sr(), b));
        assert_eq!(sr().e1_source(&a, &b), expected, "{a:?} {b:?}");
        if matches!(expected, E1Source::Coulomb | E1Source::CoulombLowLevel) {
            assert_eq!(sr().reduced_e1(&a, &b).to_bits(), sr().coulomb_e1(&a, &b).to_bits());
        }
    }

    // Correlated Landé g_J dispatch on low-lying J > 0 levels uses the cached DEA table.
    let mut p1 = level(sr(), "5_3P1");
    sr().resolve_correlated_gj(&mut p1).unwrap();
    assert_eq!(p1.field_methods.get("lande_gj"), Some(&vec![Method::DeaEomCcsd]));
    assert!((p1.lande_gj - 1.5).abs() < 0.02, "5_3P1 g_J={}", p1.lande_gj);

    // Failures or missing states in the low-n correlated table must surface as Err rather than
    // silently retaining an LS-coupling fallback with a misleading 0.05% linear-shift sigma.
    let failed_sr = DivalentAtom::new(load_atom("88Sr").unwrap()).unwrap().with_cache_dir(None);
    failed_sr.low_n_e1.set(Err("synthetic DEA convergence failure".into())).unwrap();
    let mut p1_fail = level(&failed_sr, "5_3P1");
    assert!(failed_sr.resolve_correlated_gj(&mut p1_fail).is_err());
    assert!(failed_sr.compute_zeeman_map(5, 1, 1, 1.0, 1.0, 0.0, 100.0, 3, 0).is_err());

    let incomplete_sr = DivalentAtom::new(load_atom("88Sr").unwrap()).unwrap().with_cache_dir(None);
    let mut partial_table = sr().low_n_e1.get().unwrap().as_ref().unwrap().clone();
    partial_table.states.retain(|s| s.label.as_deref() != Some("5_3P1"));
    incomplete_sr.low_n_e1.set(Ok(partial_table)).unwrap();
    let mut p1_missing = level(&incomplete_sr, "5_3P1");
    assert!(incomplete_sr.resolve_correlated_gj(&mut p1_missing).is_err());

    // Low-n Zeeman maps (n0 < 6) must include the target state itself with its correlated g_J so
    // the reported diamagnetic shift contains no spurious linear contamination, even at dn = 0.
    for dn in [0usize, 2usize] {
        let z = sr().compute_zeeman_map(5, 1, 1, 1.0, 1.0, 0.0, 2000.0, 3, dn).unwrap();
        assert!(z.basis_size >= 1);
        assert_eq!(z.field_methods.get("lande_gj"), Some(&vec![Method::DeaEomCcsd]));
        assert!(z.methods.contains(&Method::DeaEomCcsd));
        let zu = crate::uncertainty::zeeman_unc(&z);
        assert!(zu.max_linear_mhz_unc.is_none());
        assert!(zu.basis.contains("DEA-EOM-CCSD"));
        assert!(zu.caveat.as_deref().is_some_and(|c| c.contains("DEA-EOM-CCSD")));
        assert!((z.lande_gj - p1.lande_gj).abs() < 1e-12);
        let mid = &z.points[1]; // B = 1000 G
        let hi = &z.points[2]; // B = 2000 G
        assert!((mid.overlap_sq - 1.0).abs() < 1e-4, "dn={dn} ov={}", mid.overlap_sq);
        assert!(
            mid.diamagnetic_shift_mhz > 0.0
                && mid.diamagnetic_shift_mhz.abs() < 1e-3 * mid.linear_shift_mhz.abs(),
            "dn={dn} spurious linear shift in diamagnetic term: lin={}, dia={}",
            mid.linear_shift_mhz,
            mid.diamagnetic_shift_mhz
        );
        let ratio = hi.diamagnetic_shift_mhz / mid.diamagnetic_shift_mhz;
        assert!(
            (ratio - 4.0).abs() < 1e-3,
            "dn={dn} diamagnetic shift should scale quadratically with B: mid={}, hi={}, ratio={ratio}",
            mid.diamagnetic_shift_mhz,
            hi.diamagnetic_shift_mhz
        );
    }
    assert!(sr().compute_zeeman_map(5, 1, 1, 1.0, 2.0, 0.0, 10.0, 3, 1).is_err());

    // Zeeman maps for non-catalog states whose dn window touches catalog levels must resolve those
    // catalog basis levels identically whether `low_n_e1` was already populated or loaded lazily,
    // while `mj = 0` and pure-Rydberg windows avoid triggering the low-n solver altogether.
    let cache_dir =
        std::env::temp_dir().join(format!("fugu_sr_zeeman_cache_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&cache_dir);
    std::fs::create_dir_all(&cache_dir).unwrap();
    let compact_table = sr().low_n_e1.get().unwrap().as_ref().unwrap();
    let sr_levels = &sr().data.mqdt.as_ref().unwrap().low_n_levels_cm;
    let cache_path = crate::dcb::divalent_e1::low_n_e1_cache_path(
        &cache_dir,
        38,
        88,
        Some(sr_levels),
        &LowNE1Config::default(),
    )
    .unwrap();
    std::fs::write(&cache_path, serde_json::to_vec(compact_table).unwrap()).unwrap();

    let fresh_sr =
        DivalentAtom::new(compact_sr_data()).unwrap().with_cache_dir(Some(cache_dir.clone()));
    assert!(fresh_sr.low_n_e1.get().is_none());
    let z_fresh = fresh_sr.compute_zeeman_map(7, 1, 1, 1.0, 1.0, 0.0, 100.0, 3, 2).unwrap();
    assert!(fresh_sr.low_n_e1.get().is_some());
    let z_warm = sr().compute_zeeman_map(7, 1, 1, 1.0, 1.0, 0.0, 100.0, 3, 2).unwrap();
    assert_eq!(z_fresh.basis_size, z_warm.basis_size);
    assert_eq!(z_fresh.lande_gj.to_bits(), z_warm.lande_gj.to_bits());
    for (a, b) in z_fresh.points.iter().zip(&z_warm.points) {
        assert_eq!(a.total_shift_mhz.to_bits(), b.total_shift_mhz.to_bits());
        assert_eq!(a.diamagnetic_shift_mhz.to_bits(), b.diamagnetic_shift_mhz.to_bits());
    }

    let fresh_mj0 = DivalentAtom::new(compact_sr_data()).unwrap().with_cache_dir(None);
    let _ = fresh_mj0.compute_zeeman_map(7, 1, 1, 1.0, 0.0, 0.0, 100.0, 3, 2).unwrap();
    assert!(fresh_mj0.low_n_e1.get().is_none());

    let fresh_ryd = DivalentAtom::new(compact_sr_data()).unwrap().with_cache_dir(None);
    let _ = fresh_ryd.compute_zeeman_map(12, 1, 1, 1.0, 1.0, 0.0, 100.0, 3, 1).unwrap();
    assert!(fresh_ryd.low_n_e1.get().is_none());
    let _ = std::fs::remove_dir_all(&cache_dir);

    // Collinear pair and 3D pair manifolds must use the same correlated DEA g_J on low-n
    // catalog targets in a magnetic field.
    let pair_cfg =
        DivalentPairConfig::homonuclear((5, 1, 1, 1.0, 1.0), 0.0, 100.0, 4.0, 5.0, 2, 1.0);
    let pair_res = sr().compute_pair_interaction_ext(&pair_cfg).unwrap();
    let expected_asymp_mhz = 2.0 * 0.5 * p1.lande_gj * (100.0 / B_AU_GAUSS) * HA_TO_MHZ;
    assert!(
        (pair_res.asymptotic_field_shift_mhz - expected_asymp_mhz).abs() < 1e-3,
        "pair asymptotic shift={} expected={}",
        pair_res.asymptotic_field_shift_mhz,
        expected_asymp_mhz
    );
    let manifold =
        crate::SingleAtomManifold::from_divalent(sr(), (5, 1, 1, 1.0, 1.0), 2, 2, true).unwrap();
    let n_bare = manifold.bare.len();
    let mu_diag = manifold.mu_red[manifold.target_bare * n_bare + manifold.target_bare];
    let expected_mu = p1.lande_gj * (1.0_f64 * 2.0 * 3.0).sqrt();
    assert!(
        (mu_diag - expected_mu).abs() < 1e-12,
        "3D manifold mu_red={mu_diag} expected={expected_mu}"
    );
    // Correlated magnetic methods must flow into both collinear and 3D pair provenance only when
    // a magnetic field activates the correlated Landé g_J coupling.
    let pair_b0 = sr()
        .compute_pair_interaction_ext(&DivalentPairConfig {
            b_field_gauss: 0.0,
            steps: 2,
            dn: 1,
            max_basis: 40,
            ..DivalentPairConfig::homonuclear((5, 1, 1, 1.0, 1.0), 0.0, 0.0, 3.0, 4.0, 2, 1.0)
        })
        .unwrap();
    assert!(!pair_b0.methods.contains(&Method::DeaEomCcsd));
    let pair_b1 = sr()
        .compute_pair_interaction_ext(&DivalentPairConfig {
            b_field_gauss: 100.0,
            steps: 2,
            dn: 1,
            max_basis: 40,
            ..DivalentPairConfig::homonuclear((5, 1, 1, 1.0, 1.0), 0.0, 100.0, 3.0, 4.0, 2, 1.0)
        })
        .unwrap();
    assert!(pair_b1.methods.contains(&Method::DeaEomCcsd));
    let m3d =
        crate::pair_3d::SingleAtomManifold::from_divalent(sr(), (5, 1, 1, 1.0, 1.0), 1, 2, false)
            .unwrap();
    assert!(m3d.magnetic_methods.contains(&Method::DeaEomCcsd));
    assert!(!m3d.energy_methods.contains(&Method::DeaEomCcsd));

    // Zero-projection Zeeman maps on J = 0 catalog states and zero-field 3D pair manifolds must
    // not trigger DEA-EOM-CCSD solves when paramagnetic couplings cannot contribute.
    let fresh_sr = DivalentAtom::new(load_atom("88Sr").unwrap()).unwrap();
    let z0 = fresh_sr.compute_zeeman_map(5, 1, 1, 0.0, 0.0, 0.0, 1000.0, 3, 2).unwrap();
    assert!(fresh_sr.low_n_e1.get().is_none(), "mj = 0 Zeeman on 5_3P0 must not build DEA table");
    assert!(!z0.methods.contains(&Method::DeaEomCcsd));
    assert!(crate::uncertainty::zeeman_unc(&z0).max_linear_mhz_unc.is_some());
    let m3d_b0 = crate::pair_3d::SingleAtomManifold::from_divalent_with_magnetic(
        &fresh_sr,
        (5, 1, 1, 1.0, 1.0),
        1,
        2,
        false,
        false,
    )
    .unwrap();
    assert!(fresh_sr.low_n_e1.get().is_none(), "zero-field 3D manifold must not build DEA table");
    assert!(m3d_b0.magnetic_methods.is_empty());
    assert!(!m3d_b0.magnetic_ready);
    assert!(m3d_b0.mu_red.iter().all(|&v| v == 0.0));
    let mut cfg_b0 = crate::pair_3d::Pair3DConfig::new(
        crate::pair_3d::FieldGeometry3D::collinear(0.0, 0.0, 0.0),
        3,
        5.0,
        5.0,
        2,
        1.0,
    );
    cfg_b0.max_basis = 40;
    assert!(crate::pair_3d::compute_pair_3d(&m3d_b0, &m3d_b0, &cfg_b0).is_ok());
    let mut cfg_bz = cfg_b0;
    cfg_bz.geometry.b_vec_gauss = [0.0, 0.0, 1.0];
    let err = crate::pair_3d::compute_pair_3d(&m3d_b0, &m3d_b0, &cfg_bz).unwrap_err();
    assert!(
        err.to_string().contains("magnetic moments"),
        "expected unprepared magnetic manifold error, got: {err}"
    );
}

#[cfg(feature = "dcb")]
#[test]
fn test_sr_lifetimes_include_expected_decay_channels() {
    let atom = sr();
    let d_lifetime = atom.compute_lifetime(4, 2, 0, 2.0, 0.0).unwrap();
    assert!(d_lifetime.tau_radiative_us.is_finite() && d_lifetime.tau_radiative_us > 0.0);
    let p_lifetime = atom.compute_lifetime(5, 1, 0, 1.0, 0.0).unwrap();
    for (upper, lower, channels) in [
        ("4_1D2", "5_3P1", &d_lifetime.top_channels),
        ("4_1D2", "5_3P2", &d_lifetime.top_channels),
        ("5_1P1", "4_1D2", &p_lifetime.top_channels),
        ("5_1P1", "4_3D1", &p_lifetime.top_channels),
        ("5_1P1", "4_3D2", &p_lifetime.top_channels),
    ] {
        let (a, b) = (level(atom, upper), level(atom, lower));
        assert_eq!(atom.e1_source(&a, &b), E1Source::DeaEomCcsd, "{upper} to {lower}");
        let amplitude = atom.reduced_e1(&a, &b);
        eprintln!("88Sr {upper} to {lower}: {amplitude:+.9e} e a0");
        assert!(amplitude.abs() > 1.0e-6, "{upper} to {lower}: {amplitude:e} e a0");
        assert!(
            channels.iter().any(|c| c.final_state == lower && c.rate_s_inv > 0.0),
            "{upper} to {lower}"
        );
    }
}

#[cfg(feature = "dcb")]
#[test]
fn test_ci_e1_sign_follows_coulomb_convention() {
    let sr = sr();
    let mut signs = [false; 2];
    let mut saw_intercombination = false;
    let mut data = sr.data.clone();
    let labels = std::mem::take(&mut data.mqdt.as_mut().unwrap().low_n_levels_cm);
    let coulomb = DivalentAtom::new_data_free(data).unwrap();
    // Resolve levels with the original catalog and remove only dispatch to the CI table.
    for a in labels.keys().map(|label| level(sr, label)) {
        for b in labels.keys().map(|label| level(sr, label)) {
            if sr.e1_source(&a, &b) == E1Source::DeaEomCcsd {
                let baseline = coulomb.reduced_e1(&a, &b);
                let dispatched = sr.reduced_e1(&a, &b);
                let reverse = sr.reduced_e1(&b, &a);
                let table = sr.low_n_e1.get().unwrap().as_ref().unwrap();
                let ci = table.amplitude(&a.display_label(), &b.display_label()).unwrap();
                assert_eq!(dispatched.abs(), ci.abs());
                let phase =
                    if ((a.j - b.j).round() as i32).rem_euclid(2) == 0 { 1.0 } else { -1.0 };
                assert!(
                    (dispatched - phase * reverse).abs() < 1e-12,
                    "Hermitian E1 reciprocity failed for {} <-> {}: {dispatched} vs {reverse}",
                    a.display_label(),
                    b.display_label(),
                );
                if baseline != 0.0 {
                    let expected_negative = baseline.is_sign_negative();
                    signs[usize::from(expected_negative)] = true;
                    assert_eq!(
                        dispatched.is_sign_negative(),
                        expected_negative,
                        "{} {}",
                        a.display_label(),
                        b.display_label(),
                    );
                } else if dispatched.abs() > 1e-6 {
                    saw_intercombination = true;
                }
            }
        }
    }
    assert!(signs.into_iter().all(|seen| seen));
    assert!(saw_intercombination, "expected nonzero intercombination E1 reciprocity check");

    // Verify per-state gauge consistency: flipping the phase of any DEA eigenstate (e.g. `5_3P1`)
    // in `LowNE1Table` must leave every closed transition loop (including mixed spin-allowed and
    // intercombination loops) invariant!
    let orig_table = sr.low_n_e1.get().unwrap().as_ref().unwrap();
    let flip_idx = orig_table
        .states
        .iter()
        .position(|s| s.label.as_deref() == Some("5_3P1"))
        .expect("5_3P1 in Sr table");
    let mut rephased_table = orig_table.clone();
    for (i, k, d) in &mut rephased_table.amplitudes {
        if *i == flip_idx || *k == flip_idx {
            *d = -*d;
        }
    }
    let rephased = DivalentAtom::new(sr.data.clone()).unwrap();
    rephased.low_n_e1.set(Ok(rephased_table)).unwrap();
    let loop_labels = ["5_1S0", "5_1P1", "4_3D2", "5_3P1"];
    let loop_prod = |atom: &DivalentAtom| -> f64 {
        let mut prod = 1.0_f64;
        for w in 0..loop_labels.len() {
            let a = level(atom, loop_labels[w]);
            let b = level(atom, loop_labels[(w + 1) % loop_labels.len()]);
            prod *= atom.reduced_e1(&a, &b);
        }
        prod
    };
    let p_orig = loop_prod(sr);
    let p_rephased = loop_prod(&rephased);
    let p_raw: f64 = (0..loop_labels.len())
        .map(|w| {
            orig_table.amplitude(loop_labels[w], loop_labels[(w + 1) % loop_labels.len()]).unwrap()
        })
        .product();
    assert!(p_raw.abs() > 1e-8, "expected nonzero mixed spin-allowed/intercombination loop");
    assert!(
        (p_orig - p_raw).abs() < 1e-12 && (p_rephased - p_raw).abs() < 1e-12,
        "closed E1 loop must be invariant under DEA eigenstate rephasing: raw={p_raw:.12e} orig={p_orig:.12e} rephased={p_rephased:.12e}"
    );

    // Mixed DEA + MQDT gauge invariance: flipping the ENTIRE triplet component of a DEA table
    // must leave mixed-model loops (two DEA legs + two Coulomb/MQDT legs through a singlet-triplet
    // mixed Rydberg state like `174Yb 26_1D2`) bit-for-bit invariant and physically signed.
    let yb_data = load_atom("174Yb").unwrap();
    let yb_table = crate::LowNE1Table {
        z: 70,
        mass_number: 174,
        method: Method::DeaEomCcsd,
        config: compact_dea_config(),
        states: vec![
            crate::LowNState {
                label: Some("6_1S0".into()),
                j: 0,
                parity: 0,
                root: 0,
                e_ci_cm: 0.0,
                e_ref_cm: Some(0.0),
                dominant_l: (0, 0),
                dominant_weight: 0.9,
                g_j: Some(0.0),
            },
            crate::LowNState {
                label: Some("6_3P1".into()),
                j: 1,
                parity: 1,
                root: 0,
                e_ci_cm: 17992.0,
                e_ref_cm: Some(17992.0),
                dominant_l: (0, 1),
                dominant_weight: 0.9,
                g_j: Some(1.493),
            },
            crate::LowNState {
                label: Some("6_1P1".into()),
                j: 1,
                parity: 1,
                root: 1,
                e_ci_cm: 25068.2,
                e_ref_cm: Some(25068.2),
                dominant_l: (0, 1),
                dominant_weight: 0.9,
                g_j: Some(1.024),
            },
            crate::LowNState {
                label: Some("5_3D2".into()),
                j: 2,
                parity: 0,
                root: 0,
                e_ci_cm: 24751.9,
                e_ref_cm: Some(24751.9),
                dominant_l: (0, 2),
                dominant_weight: 0.9,
                g_j: Some(1.165),
            },
        ],
        amplitudes: vec![
            (0, 1, 0.547),  // 6_1S0 -> 6_3P1
            (0, 2, -4.370), // 6_1S0 -> 6_1P1
            (1, 3, -4.335), // 6_3P1 -> 5_3D2
            (2, 3, -0.329), // 6_1P1 -> 5_3D2
        ],
        e2_amplitudes: Vec::new(),
        m1_amplitudes: Vec::new(),
        clock_quench_couplings: Vec::new(),
        basis_spread_rel: None,
    };
    let mut yb_triplet_flipped = yb_table.clone();
    // Flip BOTH triplet states (indices 1 and 3): spin-allowed (1, 3) is unchanged, while
    // intercombination edges (0, 1) and (2, 3) flip sign.
    for (i, k, d) in &mut yb_triplet_flipped.amplitudes {
        let fi = *i == 1 || *i == 3;
        let fk = *k == 1 || *k == 3;
        if fi ^ fk {
            *d = -*d;
        }
    }
    let yb_a = DivalentAtom::new(yb_data.clone()).unwrap().with_cache_dir(None);
    yb_a.low_n_e1.set(Ok(yb_table)).unwrap();
    let yb_b = DivalentAtom::new(yb_data).unwrap().with_cache_dir(None);
    yb_b.low_n_e1.set(Ok(yb_triplet_flipped)).unwrap();
    let mixed_loop = ["6_1S0", "6_3P1", "26_1D2", "6_1P1"];
    let mixed_prod = |atom: &DivalentAtom| -> f64 {
        let mut prod = 1.0_f64;
        for w in 0..mixed_loop.len() {
            let a = level(atom, mixed_loop[w]);
            let b = level(atom, mixed_loop[(w + 1) % mixed_loop.len()]);
            prod *= atom.reduced_e1(&a, &b);
        }
        prod
    };
    let m_a = mixed_prod(&yb_a);
    let m_b = mixed_prod(&yb_b);
    assert!(
        m_a < -1e-4,
        "expected negative physical 6_1S0->6_3P1->26_1D2->6_1P1->6_1S0 loop, got {m_a}"
    );
    assert_eq!(
        m_a.to_bits(),
        m_b.to_bits(),
        "mixed DEA+MQDT loop must be invariant under flipping the entire triplet DEA manifold: {m_a} vs {m_b}"
    );

    // Partial catalog containing ONLY `{5_1D2, 6_3P2}` (no `1S0-3P1` bridge and zero Coulomb E1)
    // must still bridge via `5_1D2 <-> 5_3D2` spin-orbit mixing so rephasing either DEA state
    // leaves the dispatched intercombination amplitude bit-for-bit invariant.
    let partial_table = crate::LowNE1Table {
        z: 70,
        mass_number: 174,
        method: Method::DeaEomCcsd,
        config: compact_dea_config(),
        states: vec![
            crate::LowNState {
                label: Some("6_3P2".into()),
                j: 2,
                parity: 1,
                root: 0,
                e_ci_cm: 19710.4,
                e_ref_cm: Some(19710.4),
                dominant_l: (0, 1),
                dominant_weight: 0.9,
                g_j: Some(1.501),
            },
            crate::LowNState {
                label: Some("5_1D2".into()),
                j: 2,
                parity: 0,
                root: 0,
                e_ci_cm: 27677.7,
                e_ref_cm: Some(27677.7),
                dominant_l: (0, 2),
                dominant_weight: 0.9,
                g_j: Some(1.003),
            },
        ],
        amplitudes: vec![(0, 1, -0.253)],
        e2_amplitudes: Vec::new(),
        m1_amplitudes: Vec::new(),
        clock_quench_couplings: Vec::new(),
        basis_spread_rel: None,
    };
    let mut partial_flipped = partial_table.clone();
    partial_flipped.amplitudes[0].2 = -partial_flipped.amplitudes[0].2;
    let yb_p1 = DivalentAtom::new(load_atom("174Yb").unwrap()).unwrap().with_cache_dir(None);
    yb_p1.low_n_e1.set(Ok(partial_table)).unwrap();
    let yb_p2 = DivalentAtom::new(load_atom("174Yb").unwrap()).unwrap().with_cache_dir(None);
    yb_p2.low_n_e1.set(Ok(partial_flipped)).unwrap();
    let d_p1 = yb_p1.reduced_e1(&level(&yb_p1, "5_1D2"), &level(&yb_p1, "6_3P2"));
    let d_p2 = yb_p2.reduced_e1(&level(&yb_p2, "5_1D2"), &level(&yb_p2, "6_3P2"));
    assert!(
        d_p1 > 0.0,
        "expected positive aligned 5_1D2-6_3P2 E1 matching 5_3D2-6_3P2, got {d_p1}"
    );
    assert_eq!(
        d_p1.to_bits(),
        d_p2.to_bits(),
        "partial-catalog 1D2-3P2 amplitude must be invariant under DEA eigenstate rephasing: {d_p1} vs {d_p2}"
    );

    // Even when a stripped AtomData omits the opposite-spin partner (`5_1P1` removed completely),
    // `{5_1S0, 5_3P1}` must still bridge via the same-shell synthetic LS partner so rephasing
    // either state leaves the dispatched intercombination amplitude bit-for-bit invariant.
    let mut stripped_data = load_atom("88Sr").unwrap();
    let mqdt = stripped_data.mqdt.as_mut().unwrap();
    mqdt.low_n_levels_cm.retain(|k, _| k == "5_1S0" || k == "5_3P1");
    mqdt.single_series.clear();
    mqdt.coupled_d2 = None;
    let stripped_table = crate::LowNE1Table {
        z: 38,
        mass_number: 88,
        method: Method::DeaEomCcsd,
        config: compact_dea_config(),
        states: vec![
            crate::LowNState {
                label: Some("5_1S0".into()),
                j: 0,
                parity: 0,
                root: 0,
                e_ci_cm: 0.0,
                e_ref_cm: Some(0.0),
                dominant_l: (0, 0),
                dominant_weight: 0.9,
                g_j: Some(0.0),
            },
            crate::LowNState {
                label: Some("5_3P1".into()),
                j: 1,
                parity: 1,
                root: 0,
                e_ci_cm: 14504.3,
                e_ref_cm: Some(14504.3),
                dominant_l: (0, 1),
                dominant_weight: 0.9,
                g_j: Some(1.501),
            },
        ],
        amplitudes: vec![(0, 1, 0.150)],
        e2_amplitudes: Vec::new(),
        m1_amplitudes: Vec::new(),
        clock_quench_couplings: Vec::new(),
        basis_spread_rel: None,
    };
    let mut stripped_flipped = stripped_table.clone();
    stripped_flipped.amplitudes[0].2 = -stripped_flipped.amplitudes[0].2;
    let sr_s1 = DivalentAtom::new(stripped_data.clone()).unwrap().with_cache_dir(None);
    assert!(sr_s1.level(5, 1, 0, 1.0).is_err(), "stripped atom must lack 5_1P1 partner");
    sr_s1.low_n_e1.set(Ok(stripped_table)).unwrap();
    let sr_s2 = DivalentAtom::new(stripped_data).unwrap().with_cache_dir(None);
    sr_s2.low_n_e1.set(Ok(stripped_flipped)).unwrap();
    let ds1 = sr_s1.reduced_e1(&level(&sr_s1, "5_1S0"), &level(&sr_s1, "5_3P1"));
    let ds2 = sr_s2.reduced_e1(&level(&sr_s2, "5_1S0"), &level(&sr_s2, "5_3P1"));
    let full_sign = sr.reduced_e1(&level(sr, "5_1S0"), &level(sr, "5_3P1")).signum();
    assert_eq!(ds1.signum(), full_sign);
    assert_eq!(
        ds1.to_bits(),
        ds2.to_bits(),
        "partnerless partial-catalog 5_1S0-5_3P1 amplitude must be invariant under rephasing: {ds1} vs {ds2}"
    );

    // Partial catalog containing ONLY `{5_1P1, 4_3D2}` (opposing spin-orbit terms from both
    // endpoints, with no single-channel bridge) must still resolve deterministically via the
    // perturbation-weighted opposing-bridge fallback so rephasing leaves the amplitude invariant.
    let mut opp_data = load_atom("88Sr").unwrap();
    let opp_mqdt = opp_data.mqdt.as_mut().unwrap();
    opp_mqdt.low_n_levels_cm.retain(|k, _| k == "5_1P1" || k == "4_3D2");
    opp_mqdt.single_series.clear();
    opp_mqdt.coupled_d2 = None;
    let opp_table = crate::LowNE1Table {
        z: 38,
        mass_number: 88,
        method: Method::DeaEomCcsd,
        config: compact_dea_config(),
        states: vec![
            crate::LowNState {
                label: Some("4_3D2".into()),
                j: 2,
                parity: 0,
                root: 0,
                e_ci_cm: 18253.8,
                e_ref_cm: Some(18253.8),
                dominant_l: (0, 2),
                dominant_weight: 0.9,
                g_j: Some(1.167),
            },
            crate::LowNState {
                label: Some("5_1P1".into()),
                j: 1,
                parity: 1,
                root: 0,
                e_ci_cm: 21698.5,
                e_ref_cm: Some(21698.5),
                dominant_l: (0, 1),
                dominant_weight: 0.9,
                g_j: Some(1.000),
            },
        ],
        amplitudes: vec![(0, 1, 0.088)],
        e2_amplitudes: Vec::new(),
        m1_amplitudes: Vec::new(),
        clock_quench_couplings: Vec::new(),
        basis_spread_rel: None,
    };
    let mut opp_flipped = opp_table.clone();
    opp_flipped.amplitudes[0].2 = -opp_flipped.amplitudes[0].2;
    let sr_o1 = DivalentAtom::new(opp_data.clone()).unwrap().with_cache_dir(None);
    sr_o1.low_n_e1.set(Ok(opp_table)).unwrap();
    let sr_o2 = DivalentAtom::new(opp_data).unwrap().with_cache_dir(None);
    sr_o2.low_n_e1.set(Ok(opp_flipped)).unwrap();
    let do1 = sr_o1.reduced_e1(&level(&sr_o1, "5_1P1"), &level(&sr_o1, "4_3D2"));
    let do2 = sr_o2.reduced_e1(&level(&sr_o2, "5_1P1"), &level(&sr_o2, "4_3D2"));
    assert_eq!(
        do1.to_bits(),
        do2.to_bits(),
        "opposing-term partial-catalog 5_1P1-4_3D2 amplitude must be invariant under rephasing: {do1} vs {do2}"
    );
    // Also check with the full 88Sr AtomData (resolved opposite-spin partners `5_3P1` and `4_1D2`)
    // when the table itself contains only `{5_1P1, 4_3D2}`.
    let sr_f1 = DivalentAtom::new(load_atom("88Sr").unwrap()).unwrap().with_cache_dir(None);
    sr_f1.low_n_e1.set(Ok(sr_o1.low_n_e1_table().as_ref().unwrap().clone())).unwrap();
    let sr_f2 = DivalentAtom::new(load_atom("88Sr").unwrap()).unwrap().with_cache_dir(None);
    sr_f2.low_n_e1.set(Ok(sr_o2.low_n_e1_table().as_ref().unwrap().clone())).unwrap();
    let df1 = sr_f1.reduced_e1(&level(&sr_f1, "5_1P1"), &level(&sr_f1, "4_3D2"));
    let df2 = sr_f2.reduced_e1(&level(&sr_f2, "5_1P1"), &level(&sr_f2, "4_3D2"));
    assert!(do1.abs() > 0.0 && df1.abs() > 0.0);
    assert_eq!(
        df1.to_bits(),
        df2.to_bits(),
        "resolved opposing-term 5_1P1-4_3D2 amplitude must be invariant under rephasing: {df1} vs {df2}"
    );

    // Switching cache directories must reset `low_n_e1_phases` alongside `low_n_e1` so a newly
    // attached table cannot inherit stale gauge signs from the previous table.
    let switched = rephased
        .clone()
        .with_cache_dir(Some(std::path::PathBuf::from("/tmp/fugu-phase-reset-test")));
    assert!(switched.low_n_e1_phases.get().is_none());
    switched.low_n_e1.set(Ok(orig_table.clone())).unwrap();
    assert!((loop_prod(&switched) - p_raw).abs() < 1e-12);

    // Non-catalog Zeeman target (`8_3S1`, outside `low_n_levels_cm`) with `mj != 0` and `dn = 2`
    // includes catalog basis levels (`6_3S1`, `4_3D1`, ...) and must resolve their correlated g_J
    // independently of target eligibility.
    let z_non_cat = sr.compute_zeeman_map(8, 0, 1, 1.0, 1.0, 0.0, 1000.0, 2, 2).unwrap();
    assert!(z_non_cat.methods.contains(&Method::DeaEomCcsd));
}

#[cfg(feature = "dcb")]
#[test]
fn test_coreless_helium_e1_dispatch_and_gj_report_dcb_ci() {
    let mut data = load_atom("88Sr").unwrap();
    data.species = "4He".into();
    data.z.value = 2.0;
    data.mass_amu.value = 4.00260325413;
    let he_cfg = LowNE1Config {
        r_max: 22.0,
        n_spans: 10,
        l_max: 1,
        n_orb_per_kappa: 3,
        n_roots_per_sector: 2,
        occ_threshold: None,
        id_tolerance_cm: 2000.0,
        ..LowNE1Config::default()
    };
    let bare = solve_low_n_e1(2, 4, None, &he_cfg).unwrap();
    let e_1p1 = bare.states.iter().find(|s| (s.j, s.parity, s.root) == (1, 1, 1)).unwrap().e_ci_cm;
    data.ip_cm.value = e_1p1 + 30_000.0;
    let levels = BTreeMap::from([("1_1S0".into(), 0.0), ("2_1P1".into(), e_1p1)]);
    data.mqdt.as_mut().unwrap().low_n_levels_cm = levels.clone();
    let atom = DivalentAtom::new(data).unwrap();
    populate_ci(&atom, &levels, &he_cfg);

    let s0 = level(&atom, "1_1S0");
    let mut p1 = level(&atom, "2_1P1");
    assert_eq!(atom.e1_source(&s0, &p1), E1Source::Ci);
    assert_eq!(atom.e1_source(&s0, &p1).method(), Method::DcbCi);
    assert!(atom.reduced_e1(&s0, &p1).abs() > 0.1);
    let prov = atom.provenance_for_e1(&s0, &p1);
    assert!(
        prov.notes.as_deref().is_some_and(|n| n.contains("coreless")),
        "expected coreless CI provenance note, got {:?}",
        prov.notes
    );
    atom.resolve_correlated_gj(&mut p1).unwrap();
    assert_eq!(p1.field_methods.get("lande_gj"), Some(&vec![Method::DcbCi]));
    assert!((p1.lande_gj - 1.0).abs() < 1e-2, "He 2_1P1 g_J={}", p1.lande_gj);
}

#[test]
fn test_unsupported_species_e1_dispatch_uses_literature() {
    let mut data = load_atom("174Yb").unwrap();
    data.z.value = 80.0;
    data.mass_amu.value = 202.0;
    let atom = DivalentAtom::new(data).unwrap();
    for (b, literature) in [("6_1P1", 4.148_f64), ("6_3P1", 0.544_f64)] {
        assert_eq!(source(&atom, "6_1S0", b), E1Source::StoredLiterature);
        assert_eq!(
            atom.reduced_e1(&level(&atom, "6_1S0"), &level(&atom, b)).to_bits(),
            literature.to_bits(),
            "{b}"
        );
    }
}

#[cfg(feature = "dcb")]
#[test]
#[ignore = "all-species CI solve, run with make validate-physics"]
fn test_stored_table_has_no_entry_a_table_replaces() {
    for data in list_atoms().unwrap() {
        let z = data.atomic_number();
        if data.mqdt.is_none() || !low_n_e1_supported(z) || data.is_one_valence() {
            continue;
        }
        let atom = DivalentAtom::new(data).unwrap();
        let n = atom.ground_n();
        let ground = format!("{n}_1S0");
        let singlet = format!("{n}_1P1");
        let triplet = format!("{n}_3P1");
        let catalog = &atom.data.mqdt.as_ref().unwrap().low_n_levels_cm;
        let levels = [&ground, &singlet, &triplet]
            .into_iter()
            .map(|label| (label.clone(), catalog[label]))
            .collect();
        populate_ci(&atom, &levels, &compact_validation_dea_config());
        let atom = &atom;
        for excited in [&singlet, &triplet] {
            let (a, b) = (level(atom, &ground), level(atom, excited));
            let amp = atom.reduced_e1(&a, &b);
            assert_eq!(
                atom.e1_source(&a, &b),
                E1Source::DeaEomCcsd,
                "{} {excited}",
                atom.data.species
            );
            assert!(amp.abs() > 1.0e-6, "{} {excited}: {amp:e} e a0", atom.data.species);
        }
    }
}

#[test]
fn test_p1_series_tracking_smooth_drift_across_rounding_boundary() {
    // Quantum defect drifts smoothly from 3.70 to 4.80 (+0.05 per n), crossing both 4.0 and 4.5.
    let expected: Vec<(usize, f64)> =
        (20..=42).map(|n| (n, (n as f64) - (3.70 + 0.05 * ((n - 20) as f64)))).collect();
    // Reorder input deterministically to verify order invariance.
    let mut shuffled = Vec::with_capacity(expected.len());
    for offset in [2, 0, 1] {
        for item in expected.iter().skip(offset).step_by(3).rev() {
            shuffled.push(*item);
        }
    }

    let tracked = track_series_roots(shuffled, |&(_, nu)| nu, &[(20, 16.30)]);
    assert!(tracked.collisions.is_empty(), "unexpected collisions: {:?}", tracked.collisions);
    assert!(tracked.unlabeled.is_empty(), "unexpected unlabeled: {:?}", tracked.unlabeled);
    assert_eq!(tracked.labeled.len(), expected.len());
    for (n, nu) in expected {
        let &(got_n, got_nu) = tracked.labeled.get(&n).unwrap_or_else(|| panic!("missing n={n}"));
        assert_eq!(got_n, n);
        assert!((got_nu - nu).abs() < 1.0e-12);
    }
}

#[test]
fn test_p1_series_tracking_handles_missing_roots_and_collisions() {
    // Missing n=22, 25, 26; colliding pair at n=23; input intentionally out of order.
    let roots = vec![23.08, 17.08, 19.18, 20.08, 16.08, 19.06];
    let tracked = track_series_roots(roots, |&nu| nu, &[(20, 16.08)]);

    assert!(tracked.unlabeled.is_empty(), "unexpected unlabeled: {:?}", tracked.unlabeled);
    let labeled_ns: Vec<usize> = tracked.labeled.keys().copied().collect();
    assert_eq!(labeled_ns, vec![20, 21, 24, 27]);
    assert!((tracked.labeled[&20] - 16.08).abs() < 1.0e-12);
    assert!((tracked.labeled[&21] - 17.08).abs() < 1.0e-12);
    assert!((tracked.labeled[&24] - 20.08).abs() < 1.0e-12);
    assert!((tracked.labeled[&27] - 23.08).abs() < 1.0e-12);

    assert_eq!(tracked.collisions.len(), 1);
    let colliding = &tracked.collisions[&23];
    assert_eq!(colliding.len(), 2);
    assert!((colliding[0] - 19.06).abs() < 1.0e-12);
    assert!((colliding[1] - 19.18).abs() < 1.0e-12);
}

#[test]
fn test_p1_series_tracking_rejects_ambiguous_steps_and_conflicting_anchors() {
    // Ambiguous half-integer step (Delta nu = 1.50) leaves the unanchored upper segment unlabeled.
    let split = track_series_roots(vec![16.08, 17.08, 18.58, 19.58], |&nu| nu, &[(20, 16.08)]);
    assert_eq!(split.labeled.keys().copied().collect::<Vec<_>>(), vec![20, 21]);
    assert!(split.collisions.is_empty());
    assert_eq!(split.unlabeled, vec![18.58, 19.58]);

    // Conflicting anchors on one contiguous segment reject the segment rather than guessing.
    let conflict =
        track_series_roots(vec![16.08, 17.08, 18.08], |&nu| nu, &[(20, 16.08), (22, 17.08)]);
    assert!(conflict.labeled.is_empty());
    assert!(conflict.collisions.is_empty());
    assert_eq!(conflict.unlabeled.len(), 3);

    // Missing or out-of-range anchors leave roots unlabeled.
    let no_anchor = track_series_roots(vec![16.08, 17.08], |&nu| nu, &[]);
    assert!(no_anchor.labeled.is_empty());
    assert_eq!(no_anchor.unlabeled.len(), 2);
    let far_anchor = track_series_roots(vec![16.08, 17.08], |&nu| nu, &[(6, 2.08)]);
    assert!(far_anchor.labeled.is_empty());
    assert_eq!(far_anchor.unlabeled.len(), 2);

    // Non-finite nu is isolated in unlabeled without disrupting finite roots.
    let with_nan = track_series_roots(vec![f64::NAN, 17.08, 16.08], |&nu| nu, &[(20, 16.08)]);
    assert_eq!(with_nan.labeled.keys().copied().collect::<Vec<_>>(), vec![20, 21]);
    assert_eq!(with_nan.unlabeled.len(), 1);
    assert!(with_nan.unlabeled[0].is_nan());
}

#[test]
fn test_yb174_p1_labels_match_anchored_series() {
    let atom = DivalentAtom::new(load_atom("174Yb").unwrap()).unwrap();
    if !atom.allow_embedded_tables {
        return;
    }

    for (s, fano_map) in [(0usize, &atom.p1_singlet), (1usize, &atom.p1_triplet)] {
        let single = &atom.single_ladders[&(1, s, 1)];
        // Check absolute numbering against the neighboring ladder levels.
        // A single-channel ladder cannot predict the multichannel energy
        // shift near an avoided crossing, but it fixes the local order.
        for n in 16..=20 {
            let fano = &fano_map[&n];
            let nearest = single
                .iter()
                .min_by(|a, b| (a.1.nu - fano.nu).abs().total_cmp(&(b.1.nu - fano.nu).abs()))
                .unwrap();
            assert_eq!(*nearest.0, n, "wrong P1 label at s={s} nu={}", fano.nu);
            assert_eq!(fano.ls_singlet_amp.abs() >= fano.ls_triplet_amp.abs(), s == 0);
        }

        let mut prev: Option<DivalentLevel> = None;
        for n in 16..=60 {
            let lv = atom.level(n, 1, s, 1.0).unwrap();
            assert_eq!(lv.nu, fano_map[&n].nu);
            assert_eq!(lv.n, n);
            if let Some(ref p) = prev {
                assert!(
                    lv.energy_cm > p.energy_cm && lv.nu > p.nu,
                    "s={s} n={n} not strictly increasing: prev={p:?} cur={lv:?}"
                );
                if (35..=55).contains(&n) {
                    assert!(
                        (lv.quantum_defect - p.quantum_defect).abs() < 0.35,
                        "s={s} n={n} discontinuous quantum defect: prev={} cur={}",
                        p.quantum_defect,
                        lv.quantum_defect
                    );
                }
            }
            prev = Some(lv);
        }
    }
}

#[test]
fn test_p1_series_tracking_reanchors_across_an_extra_root() {
    let roots = vec![10.0, 11.0, 11.7, 12.4, 13.4];
    let tracked = track_series_roots(roots, |&nu| nu, &[(14, 10.0), (16, 12.4)]);
    assert_eq!(tracked.unlabeled, [11.7]);
    assert_eq!(tracked.labeled[&15], 11.0);
    assert_eq!(tracked.labeled[&16], 12.4);
    assert_eq!(tracked.labeled[&17], 13.4);
}

#[test]
fn test_divalent_ground_s2_equivalent_electron_sqrt2_factor() {
    let atom = DivalentAtom::new(load_atom("88Sr").unwrap()).unwrap();
    let g = level(&atom, "5_1S0");
    let mut non_ground_same_nu = g.clone();
    non_ground_same_nu.n = 6;

    // E1: 5s^2 1S0 <-> 5s 15p 1P1 carries exact fermionic sqrt(2) vs a singly-excited 1S0 state.
    let p15 = level(&atom, "15_1P1");
    let d_ground = atom.coulomb_e1(&g, &p15);
    let d_excited = atom.coulomb_e1(&non_ground_same_nu, &p15);
    assert!(d_excited.abs() > 1.0e-6);
    assert!((d_ground / d_excited - std::f64::consts::SQRT_2).abs() < 1.0e-12);

    // E2: 5s^2 1S0 <-> 5s 15d 1D2 carries the same exact sqrt(2) factor.
    let d15 = level(&atom, "15_1D2");
    let q_ground = atom.reduced_e2(&g, &d15);
    let q_excited = atom.reduced_e2(&non_ground_same_nu, &d15);
    assert!(q_excited.abs() > 1.0e-6);
    assert!((q_ground / q_excited - std::f64::consts::SQRT_2).abs() < 1.0e-12);

    // NIST 88Sr 5s^2 1S0 <-> 5s 20p 1P1 Einstein-A rate is 2.56(15)e5 s^-1.
    let p20 = level(&atom, "20_1P1");
    let drive = atom.compute_single_photon_drive(&g, &p20, "e1", None);
    assert!(
        (drive.einstein_a_s_inv - 2.56e5).abs() / 2.56e5 < 0.05,
        "88Sr 5s^2 1S0 - 5s20p 1P1 A = {:.4e} s^-1, expected ~2.56e5",
        drive.einstein_a_s_inv
    );
}

#[test]
fn test_yb174_unified_fano_triplet_series_and_3s1_stark_resonance() {
    let atom = DivalentAtom::new(load_atom("174Yb").unwrap()).unwrap();
    if !atom.allow_embedded_tables {
        return;
    }

    // Kuroda 2025 Table S3 (3P0) & Table S5 (3P2) microwave intervals vs Peper 2025 / Lehec 2017.
    let d30 = level(&atom, "30_3D2");
    let p31_0 = level(&atom, "31_3P0");
    let p31_2 = level(&atom, "31_3P2");
    let f_3p0_mhz = (p31_0.energy_cm - d30.energy_cm) * CM_TO_GHZ * 1.0e3;
    let f_3p2_mhz = (p31_2.energy_cm - d30.energy_cm) * CM_TO_GHZ * 1.0e3;
    assert!((f_3p0_mhz - (-218_431.0)).abs() < 2.0, "30_3D2-31_3P0 = {f_3p0_mhz:.2} MHz");
    assert!((f_3p2_mhz - (-54_957.4)).abs() < 1.0, "30_3D2-31_3P2 = {f_3p2_mhz:.2} MHz");

    // Peper 2025 Table S6 (3S1) & Kuroda 2025 Table S1 (3D3) high-n energies.
    let s100 = level(&atom, "100_3S1");
    assert!((s100.energy_cm - 50_431.054_5).abs() < 0.002, "100_3S1 = {:.5}", s100.energy_cm);
    let d70_3 = level(&atom, "70_3D3");
    let d70_3_mhz = d70_3.energy_cm * CM_TO_GHZ * 1.0e3;
    assert!((d70_3_mhz - 1_511_518_236.0).abs() < 10.0, "70_3D3 = {d70_3_mhz:.2} MHz");

    // 174Yb 6s31s..35s 3S1 Stark crossing with 3P0: positive at n=31,32, strong negative pole at n=33.
    let a31 = atom.compute_stark_map(31, 0, 1, 1.0, 0.0, 0.0, 0.1, 2, 4, 3).unwrap();
    let a32 = atom.compute_stark_map(32, 0, 1, 1.0, 0.0, 0.0, 0.1, 2, 4, 3).unwrap();
    let a33 = atom.compute_stark_map(33, 0, 1, 1.0, 0.0, 0.0, 0.1, 2, 4, 3).unwrap();
    let a34 = atom.compute_stark_map(34, 0, 1, 1.0, 0.0, 0.0, 0.1, 2, 4, 3).unwrap();
    assert!(
        (a31.alpha_dc_mhz_per_vcm2 - 29.9).abs() < 5.0,
        "31_3S1 mj=0: {}",
        a31.alpha_dc_mhz_per_vcm2
    );
    assert!(
        (a32.alpha_dc_mhz_per_vcm2 - 83.4).abs() < 12.0,
        "32_3S1 mj=0: {}",
        a32.alpha_dc_mhz_per_vcm2
    );
    assert!(a33.alpha_dc_mhz_per_vcm2 < -500.0, "33_3S1 mj=0 pole: {}", a33.alpha_dc_mhz_per_vcm2);
    assert!(
        (a34.alpha_dc_mhz_per_vcm2 - (-113.4)).abs() < 15.0,
        "34_3S1 mj=0: {}",
        a34.alpha_dc_mhz_per_vcm2
    );
}

#[test]
fn test_divalent_rejects_ghost_sub_valence_roots_and_divergent_ritz() {
    let sr = DivalentAtom::new(load_atom("88Sr").unwrap()).unwrap();
    assert!(sr.level(4, 1, 0, 1.0).is_err(), "88Sr ghost 4_1P1 must not exist");
    assert!(sr.level(3, 2, 1, 1.0).is_err(), "88Sr ghost 3_3D1 must not exist");

    // Low-n 88Sr 4_3F_{2,3,4} must stay on the physical valence branch (~38.7-39.2k cm^-1),
    // never diverging to a negative-energy pole from the asymptotic d4 / nu^4 Ritz term.
    for j in [2.0_f64, 3.0, 4.0] {
        let lv = sr.level(4, 3, 1, j).unwrap();
        assert!(
            (38_500.0..=39_500.0).contains(&lv.energy_cm) && lv.nu > 3.8,
            "88Sr 4_3F{} unphysical: E={:.1} cm^-1 nu={:.4}",
            j as usize,
            lv.energy_cm,
            lv.nu
        );
    }

    let yb = DivalentAtom::new(load_atom("174Yb").unwrap()).unwrap();
    assert!(yb.level(5, 1, 1, 1.0).is_err(), "174Yb ghost 5_3P1 must not exist");
    assert!(yb.level(3, 2, 1, 1.0).is_err(), "174Yb ghost 3_3D1 must not exist");
    assert!(yb.level(4, 2, 1, 1.0).is_err(), "174Yb ghost 4_3D1 must not exist");
    assert!(yb.level(4, 3, 1, 3.0).is_err(), "174Yb filled-core 4_3F3 must not exist");
    let f5 = yb.level(5, 3, 1, 3.0).unwrap();
    assert!(f5.energy_cm > 40_000.0 && f5.nu > 3.5);
}

#[test]
fn test_coupled_d2_signed_closed_channel_amplitudes_preserve_norm_and_parity() {
    let sr = DivalentAtom::new(load_atom("88Sr").unwrap()).unwrap();
    for (n, s, expect_same_sign) in [
        (14usize, 1usize, Some(true)),
        (15, 1, Some(true)),
        (16, 1, Some(true)),
        (17, 1, Some(true)),
        (18, 0, Some(false)),
        (19, 0, Some(false)),
        (20, 0, Some(false)),
        (21, 0, Some(false)),
        (22, 0, Some(false)),
    ] {
        let lv = sr.level(n, 2, s, 2.0).unwrap();
        assert_eq!(lv.closed_channel_amps.len(), 4);
        assert_eq!(lv.closed_channel_fractions.len(), 4);
        let mut closed_sum = 0.0;
        for (&z, &f) in lv.closed_channel_amps.iter().zip(&lv.closed_channel_fractions) {
            assert!((z * z - f).abs() < 1.0e-12, "n={n} s={s}: z^2={} != f={}", z * z, f);
            closed_sum += z * z;
        }
        assert!((lv.open_channel_fraction + closed_sum - 1.0).abs() < 1.0e-11);
        if let Some(same_sign) = expect_same_sign {
            let prod = lv.closed_channel_amps[0] * lv.closed_channel_amps[1];
            assert_eq!(
                prod > 0.0,
                same_sign,
                "n={n} s={s}: expected 4d6s doublet same_sign={same_sign}, got z0={}, z1={}",
                lv.closed_channel_amps[0],
                lv.closed_channel_amps[1]
            );
        }
    }
}

#[cfg(feature = "dcb")]
#[test]
fn test_sr_closed_channel_perturber_radiative_decay() {
    let sr = DivalentAtom::new(load_atom("88Sr").unwrap()).unwrap();

    // 88Sr 19_1D2 (Millen 2011: 880 +- 30 ns; Grafstrom 1983: 738 +- 37 ns; open-only: 8195 ns).
    let l19 = sr.compute_lifetime(19, 2, 0, 2.0, 300.0).unwrap();
    let tau19_ns = l19.tau_total_us * 1.0e3;
    assert!(
        (720.0..=1020.0).contains(&tau19_ns),
        "88Sr 19_1D2 lifetime = {tau19_ns:.1} ns (expected 720..1020 ns)"
    );
    assert_eq!(l19.rate_bbr_pi_s_inv, None);
    assert!(l19
        .top_channels
        .iter()
        .any(|c| c.e1_source == Some(E1Source::Ci) && c.matrix_method == Some(Method::DcbCi)));

    // 88Sr 16_1D2 (Grafstrom 1983: 365 +- 15 ns; open-only: 2012 ns).
    let l16 = sr.compute_lifetime(16, 2, 0, 2.0, 300.0).unwrap();
    let tau16_ns = l16.tau_total_us * 1.0e3;
    assert!(
        (250.0..=450.0).contains(&tau16_ns),
        "88Sr 16_1D2 lifetime = {tau16_ns:.1} ns (expected 250..450 ns)"
    );

    // 88Sr 17_3D2 (Grafstrom 1983: 319 +- 15 ns; open-only: 6502 ns).
    let l17t = sr.compute_lifetime(17, 2, 1, 2.0, 300.0).unwrap();
    let tau17t_ns = l17t.tau_total_us * 1.0e3;
    assert!(
        (170.0..=380.0).contains(&tau17t_ns),
        "88Sr 17_3D2 lifetime = {tau17t_ns:.1} ns (expected 170..380 ns)"
    );

    // 88Sr 10_1P1 (Grafstrom 1983: 92 +- 5 ns; open-only: 152.5 ns).
    let l10p = sr.compute_lifetime(10, 1, 0, 1.0, 300.0).unwrap();
    let tau10p_ns = l10p.tau_total_us * 1.0e3;
    assert!(
        (60.0..=115.0).contains(&tau10p_ns),
        "88Sr 10_1P1 lifetime = {tau10p_ns:.1} ns (expected 60..115 ns)"
    );
}

#[cfg(not(feature = "dcb"))]
#[test]
fn test_non_dcb_lifetime_rejects_closed_channel_perturber() {
    let sr = DivalentAtom::new(load_atom("88Sr").unwrap()).unwrap();
    let err = sr.compute_lifetime(17, 2, 1, 2.0, 300.0).unwrap_err().to_string();
    assert!(
        err.contains("closed-channel") && err.contains("dcb"),
        "expected explicit closed-channel dcb error, got: {err}"
    );
    // Clean Rydberg states with negligible closed-channel admixture still succeed without `dcb`.
    let clean = sr.compute_lifetime(50, 0, 0, 0.0, 300.0).unwrap();
    assert!(clean.tau_total_us.is_finite() && clean.tau_total_us > 0.0);
}

#[test]
fn test_divalent_high_n_mqdt_exact_continuation() {
    let sr = DivalentAtom::new(load_atom("88Sr").unwrap()).unwrap();
    let d126 = sr.level(126, 2, 0, 2.0).unwrap();
    assert!(
        (d126.quantum_defect - 2.378171).abs() < 1.0e-5,
        "88Sr 126_1D2 mu = {:.6}, expected ~2.378171 (not frozen at 2.374605)",
        d126.quantum_defect
    );
    let f160 = sr.level(160, 3, 0, 3.0).unwrap();
    let d164 = sr.level(164, 2, 0, 2.0).unwrap();
    let freq_mhz = (d164.energy_cm - f160.energy_cm) * CM_TO_GHZ * 1000.0;
    assert!(
        (freq_mhz - 2704.0).abs() < 3.0,
        "88Sr 160_1F3 -> 164_1D2 = {freq_mhz:.2} MHz, expected 2704(1) MHz"
    );
}

#[test]
fn test_yb174_high_n_continuation_continuity() {
    let yb = DivalentAtom::new(load_atom("174Yb").unwrap()).unwrap();
    let cases = [
        ("1S0", 0usize, 0usize, 0.0_f64, 88usize),
        ("3S1", 0, 1, 1.0, 120),
        ("3P0", 1, 1, 0.0, 90),
        ("3P1", 1, 1, 1.0, 80),
        ("1P1", 1, 0, 1.0, 80),
        ("3P2", 1, 1, 2.0, 90),
        ("3D1", 2, 1, 1.0, 120),
        ("1D2", 2, 0, 2.0, 78),
        ("3D2", 2, 1, 2.0, 78),
        ("3D3", 2, 1, 3.0, 120),
    ];
    for (name, l, s, j, n_edge) in cases {
        let lo = yb.level(n_edge, l, s, j).unwrap();
        let hi = yb.level(n_edge + 1, l, s, j).unwrap();
        let dmu = (hi.quantum_defect - lo.quantum_defect).abs();
        assert!(
            hi.energy_cm > lo.energy_cm && dmu < 0.01,
            "174Yb {name} discontinuity at n={n_edge}->{}: mu {:.6} -> {:.6} (dmu={dmu:.6})",
            n_edge + 1,
            lo.quantum_defect,
            hi.quantum_defect
        );
    }
}

#[test]
fn test_divalent_ground_pair_input_validation_and_uncertainty() {
    let sr = DivalentAtom::new(load_atom("88Sr").unwrap()).unwrap();
    assert!(sr.compute_ground_pair_interaction(&sr, 0.0, 5.0, 2, 1.0).is_err());
    assert!(sr.compute_ground_pair_interaction(&sr, 5.0, 2.0, 2, 1.0).is_err());
    assert!(sr.compute_ground_pair_interaction(&sr, 1.0, 5.0, 2, 0.0).is_err());

    let mock = crate::pair::PairInteractionResult {
        methods: vec![Method::CiRpa, Method::CasimirPolder],
        field_methods: Default::default(),
        species: "88Sr".into(),
        state: "5_1S0".into(),
        mj: 0.0,
        species2: "88Sr".into(),
        state2: "5_1S0".into(),
        mj2: 0.0,
        theta_deg: 0.0,
        phi_deg: None,
        e_field_v_cm: 0.0,
        b_field_gauss: 0.0,
        e_vec_v_cm: None,
        b_vec_gauss: None,
        multipole_order: 3,
        single_atom_shift_a_mhz: 0.0,
        single_atom_shift_b_mhz: 0.0,
        asymptotic_field_shift_mhz: 0.0,
        c5_ghz_um5: 0.0,
        c6_ghz_um6: -1.0e-12,
        c6_au: Some(3100.0),
        c8_ghz_um8: 0.0,
        forster_cancellation_factor: 1.0,
        blockade_radius_um: 0.01,
        le_roy_radius_um: 0.002,
        omega_mhz: 1.0,
        basis_size: 100,
        top_forster_channels: Vec::new(),
        curve: Vec::new(),
        spaghetti_spectrum: Vec::new(),
        short_range_warnings: Vec::new(),
        truncation_est_c6_ghz_um6: None,
        truncation_est_rel: None,
    };
    let unc = crate::uncertainty::divalent_pair_ext_unc(&mock, false);
    assert!(unc.basis.contains("Casimir-Polder"), "unexpected basis: {}", unc.basis);
    assert!(!unc.basis.contains("MQDT"), "must not misattribute MQDT basis: {}", unc.basis);
    assert!((unc.c6_rel_unc - 0.03).abs() < 1e-12);
}

#[test]
fn test_mg24_3p0_anchor_matches_kulosa_2015() {
    let data = load_atom("24Mg").unwrap();
    let mqdt = data.mqdt.as_ref().unwrap();
    let e_3p0_khz = mqdt.low_n_levels_cm["3_3P0"] * fugu_core::constants::CM_TO_GHZ * 1.0e6;
    assert!(
        (e_3p0_khz - 655_058_646_691.0).abs() < 1.0,
        "24Mg 3_3P0 anchor mismatch: got {e_3p0_khz:.3} kHz"
    );
    let u_khz = mqdt.low_n_level_unc_cm["3_3P0"] * fugu_core::constants::CM_TO_GHZ * 1.0e6;
    assert!((u_khz - 101.0).abs() < 1.0e-3, "24Mg 3_3P0 unc mismatch: got {u_khz:.4} kHz");
    assert!(
        mqdt.low_n_level_sources["3_3P0"].contains("Kulosa"),
        "expected Kulosa source, got {:?}",
        mqdt.low_n_level_sources.get("3_3P0")
    );
    let atom = DivalentAtom::new(data).unwrap();
    let lv1 = atom.level(3, 0, 0, 0.0).unwrap();
    let lv2 = atom.level(3, 1, 1, 0.0).unwrap();
    let tr_u_khz =
        crate::uncertainty::divalent_transition_freq_unc_ghz(&atom.data, &lv1, &lv2) * 1.0e6;
    assert!((tr_u_khz - 101.0).abs() < 1.0e-3, "24Mg clock unc mismatch: got {tr_u_khz:.4} kHz");
}

#[test]
fn test_divalent_stark_nu_window_and_e1_symmetry() {
    let sr = DivalentAtom::new(load_atom("88Sr").unwrap()).unwrap();

    // Cross-defect convergence: in 88Sr, mu(D) ~ 2.4 vs mu(F) ~ 0.08, so raw n0 +- 2 truncation
    // drops the primary (n-3)_F partner and causes 32-42% Stark polarizability errors on 3D states.
    // Effective-nu windowing converges dn = 2 to within < 0.5% of dn = 5 across D and F states.
    for (n, l, s, j, mj, l_max) in [
        (50usize, 2usize, 1usize, 1.0_f64, 0.0_f64, 4usize),
        (50, 2, 1, 3.0, 0.0, 4),
        (50, 3, 1, 2.0, 0.0, 4),
    ] {
        let s2 = sr.compute_stark_map(n, l, s, j, mj, 0.0, 0.05, 2, 2, l_max).unwrap();
        let s5 = sr.compute_stark_map(n, l, s, j, mj, 0.0, 0.05, 2, 5, l_max).unwrap();
        let rel = (s2.alpha_dc_mhz_per_vcm2 - s5.alpha_dc_mhz_per_vcm2).abs()
            / s5.alpha_dc_mhz_per_vcm2.abs();
        assert!(
            rel < 5.0e-3,
            "88Sr ({n}, l={l}, s={s}, j={j}) Stark nu-window did not converge at dn=2: dn2={:.3} vs dn5={:.3} ({:.2}%)",
            s2.alpha_dc_mhz_per_vcm2,
            s5.alpha_dc_mhz_per_vcm2,
            100.0 * rel
        );
    }

    // Invalid magnetic sublevels are rejected cleanly, and low-n targets (n0 < 6) remain tracked.
    assert!(sr.compute_stark_map(50, 2, 1, 1.0, 2.0, 0.0, 0.1, 2, 2, 3).is_err());
    assert!(sr.compute_stark_map(50, 2, 1, 1.0, 0.5, 0.0, 0.1, 2, 2, 3).is_err());
    assert!(sr.scan_forster_resonances((50, 2, 1, 1.0, 2.0), 0.0, 500.0, 2, 5).is_err());
    let low_s0 = sr.compute_stark_map(5, 0, 0, 0.0, 0.0, 0.0, 10.0, 2, 0, 0).unwrap();
    assert_eq!(low_s0.state, "5_1S0");
    assert_eq!(low_s0.basis_size, 1);

    // Orbital-dependent n_min includes 138Ba 4_1F3 in 5_1G4 Stark basis, and huge l_max is bounded.
    let ba = DivalentAtom::new(load_atom("138Ba").unwrap()).unwrap();
    let ba_g4 = ba.compute_stark_map(5, 4, 0, 4.0, 3.0, 0.0, 0.1, 2, 2, usize::MAX).unwrap();
    assert!(
        ba_g4.alpha_dc_mhz_per_vcm2.abs() > 1.0e-6,
        "138Ba 5_1G4 Stark basis must include 4_1F3 partner, got alpha_dc={}",
        ba_g4.alpha_dc_mhz_per_vcm2
    );

    // Forster scan at dn = 2 also uses nu-windowing and reaches cross-defect 47_3F2 (n < n0 - 2).
    let forster = sr.scan_forster_resonances((50, 2, 1, 1.0, 0.0), 0.0, 50_000.0, 2, 20).unwrap();
    assert!(
        forster.candidates.iter().any(|c| c.state_a == "47_3F2" || c.state_b == "47_3F2"),
        "88Sr 50_3D1 dn=2 Forster scan missed cross-defect 47_3F2 partner: {:?}",
        forster.candidates.iter().map(|c| (&c.state_a, &c.state_b)).collect::<Vec<_>>()
    );

    // MQDT open-channel normalization and Hermitian E1 dipole reciprocity on 174Yb and 88Sr.
    let yb = DivalentAtom::new(load_atom("174Yb").unwrap()).unwrap();
    if yb.allow_embedded_tables {
        for (a_lbl, b_lbl) in
            [("58_1D2", "58_1P1"), ("58_1D2", "57_1F3"), ("59_3D2", "59_3P2"), ("36_3S1", "36_3P1")]
        {
            let a = level(&yb, a_lbl);
            let b = level(&yb, b_lbl);
            let norm_a = a.ls_singlet_amp.powi(2) + a.ls_triplet_amp.powi(2);
            let norm_b = b.ls_singlet_amp.powi(2) + b.ls_triplet_amp.powi(2);
            assert!(
                (norm_a - a.open_channel_fraction).abs() < 1.0e-12
                    && (norm_b - b.open_channel_fraction).abs() < 1.0e-12,
                "open-channel amplitude norm mismatch for {a_lbl} / {b_lbl}"
            );
            let d_ab = yb.reduced_e1(&a, &b);
            let d_ba = yb.reduced_e1(&b, &a);
            let phase = if ((a.j - b.j).round() as i32).rem_euclid(2) == 0 { 1.0 } else { -1.0 };
            assert!(
                (d_ab - phase * d_ba).abs() < 1.0e-10,
                "E1 reciprocity violated for 174Yb {a_lbl} <-> {b_lbl}: {d_ab} vs {d_ba}"
            );
        }
    }
}

#[cfg(feature = "embedded-data")]
#[test]
fn test_hyperfine_stark_map_two_hop_basis_and_mf_validation() {
    let yb171 = crate::HyperfineMqdtAtom::new(load_atom("171Yb").unwrap()).unwrap();
    let lv = yb171.find_level(0, 0.5, Some(58.214_635_5), 58).unwrap();

    // Invalid magnetic sublevels (|mf| > F or wrong parity of F - mf) must fail cleanly.
    assert!(yb171.compute_stark_map(&lv, 1.5, 0.0, 0.1, 2, 2).is_err());
    assert!(yb171.compute_stark_map(&lv, 0.0, 0.0, 0.1, 2, 2).is_err());

    let stark = yb171.compute_stark_map(&lv, 0.5, 0.0, 0.05, 2, 2).unwrap();
    // Includes 1-hop odd-parity (P/F) plus 2-hop even-parity (S'/D) manifolds.
    assert!(
        stark.basis_size > 40,
        "expected 2-hop hyperfine Stark basis (S+P+D), got basis_size={}",
        stark.basis_size
    );
    // Perturbative polarizability agrees with Peper 2025 Table S27 MQDT (-1034.95 MHz/(V/cm)^2).
    assert!(
        (stark.alpha_dc_mhz_per_vcm2 - (-1034.95)).abs() / 1034.95 < 0.005,
        "171Yb 58.215 S F=1/2 alpha_dc={:.2} vs Peper MQDT -1034.95",
        stark.alpha_dc_mhz_per_vcm2
    );
    // Weak-field non-perturbative shift matches -0.5 * alpha * E^2.
    let pt = &stark.points[1];
    let quad = -0.5 * stark.alpha_dc_mhz_per_vcm2 * pt.e_field_v_cm.powi(2);
    assert!(
        (pt.energy_shift_mhz - quad).abs() / quad.abs() < 0.01,
        "weak-field Stark shift {:.4} MHz vs -0.5*alpha*E^2={quad:.4} MHz",
        pt.energy_shift_mhz
    );

    // Near-degenerate 171Yb G, F=9/2 roots (~3.9e-4 apart in nu) must not deduplicate each other.
    let g_lo = yb171.find_level(4, 4.5, Some(55.974_18), 56).unwrap();
    let g_hi = yb171.find_level(4, 4.5, Some(55.974_57), 56).unwrap();
    assert!((g_hi.nu - g_lo.nu).abs() < 1.0e-3 && (g_hi.nu - g_lo.nu).abs() > 1.0e-4);
    let g_stark = yb171.compute_stark_map(&g_lo, 4.5, 0.0, 0.01, 2, 1).unwrap();
    assert!(g_stark.basis_size >= 10);

    // Increasing dn across a series's lower nu bound (87Sr D series min_nu=22) must never shrink the basis.
    let sr87 = crate::HyperfineMqdtAtom::new(load_atom("87Sr").unwrap()).unwrap();
    let sr_d = sr87.find_level(2, 4.5, Some(25.35), 28).unwrap();
    let sr_dn2 = sr87.compute_stark_map(&sr_d, 4.5, 0.0, 0.05, 2, 2).unwrap();
    let sr_dn3 = sr87.compute_stark_map(&sr_d, 4.5, 0.0, 0.05, 2, 3).unwrap();
    assert!(
        sr_dn3.basis_size >= sr_dn2.basis_size,
        "87Sr D Stark basis shrank from dn=2 ({}) to dn=3 ({})",
        sr_dn2.basis_size,
        sr_dn3.basis_size
    );
}
