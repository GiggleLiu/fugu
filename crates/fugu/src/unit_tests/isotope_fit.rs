use super::*;
use std::collections::BTreeMap;

const ISOTOPES: [u32; 5] = [40, 42, 43, 44, 48];
const RADII: [f64; 5] = [12.0, 12.08, 12.16, 12.11, 12.30];
const LEVELS: [(&str, f64, f64); 3] =
    [("ground", 0.0, 0.0), ("p", -95_000.0, 410.0), ("d", -70_000.0, -275.0)];
const SIGMA: f64 = 0.10;

fn shift(lower: usize, upper: usize, a: usize, b: usize) -> f64 {
    let (_, kl, fl) = LEVELS[lower];
    let (_, ku, fu) = LEVELS[upper];
    (ku - kl) * (f64::from(ISOTOPES[b]).recip() - f64::from(ISOTOPES[a]).recip())
        + (fu - fl) * (RADII[b] - RADII[a])
}

fn row(lower: usize, upper: usize, a: usize, b: usize) -> ShiftRow {
    ShiftRow {
        id: format!("{lower}-{upper}-{a}-{b}"),
        species: "Ca".into(),
        lower: LEVELS[lower].0.into(),
        upper: LEVELS[upper].0.into(),
        iso_a: ISOTOPES[a],
        iso_b: ISOTOPES[b],
        mhz: shift(lower, upper, a, b),
        sigma_mhz: SIGMA,
    }
}

fn data() -> Vec<ShiftRow> {
    (0..3)
        .flat_map(|l| (l + 1..3).flat_map(move |u| (1..5).map(move |b| row(l, u, 0, b))))
        .collect()
}

fn masses() -> BTreeMap<u32, f64> {
    ISOTOPES.into_iter().map(|a| (a, f64::from(a))).collect()
}

fn priors() -> BTreeMap<u32, (f64, f64)> {
    ISOTOPES.into_iter().zip(RADII.map(|r| (r, 0.015))).collect()
}

#[test]
fn test_held_out_pair_and_affine_gauge() {
    let mut rows = data();
    let query = row(0, 1, 0, 4);
    let mut reverse = row(0, 1, 4, 0);
    reverse.mhz += 100.0;
    rows.push(reverse.clone());
    let holdout = [query.id];
    let first = fit_synthetic(&rows, &masses(), &priors(), &holdout).unwrap();
    assert!(!first.rows_used.contains(&reverse.id));
    let second_prior = ISOTOPES
        .into_iter()
        .zip(RADII)
        .map(|(a, r)| (a, (1.3 * r + 2.0 + 100.0 / f64::from(a), 1.3 * 0.015)))
        .collect();
    let second = fit_synthetic(&rows, &masses(), &second_prior, &holdout).unwrap();
    let (value, sigma) = first.shift_mhz("Ca", "ground", "p", 40, 48).unwrap();
    let (other, other_sigma) = second.shift_mhz("Ca", "ground", "p", 40, 48).unwrap();
    assert!((value - shift(0, 1, 0, 4)).abs() < SIGMA);
    assert!((value - other).abs() < 1e-7);
    assert!((sigma - other_sigma).abs() < 1e-7);
}

#[test]
fn test_disconnected_level_has_no_ground_relative_constants() {
    let mut rows = data();
    let mut disconnected = row(0, 1, 0, 1);
    disconnected.id = "disconnected".into();
    disconnected.lower = "isolated lower".into();
    disconnected.upper = "isolated upper".into();
    rows.push(disconnected);
    let fit = fit_synthetic(&rows, &masses(), &priors(), &[]).unwrap();
    assert!(!fit.levels["Ca"].contains_key("isolated upper"));
    let err = fit.shift_mhz("Ca", "ground", "isolated upper", 40, 42).unwrap_err();
    assert!(err.contains("connected to ground"));
}

#[test]
fn test_one_pair_reconstructs_measurements_without_predicting_new_groups() {
    let rows = [row(0, 1, 0, 1), row(1, 2, 0, 1)];
    let fit = fit_synthetic(&rows, &masses(), &priors(), &[]).unwrap();
    assert_eq!(fit.dof, 0);
    assert!(fit.information_only);
    assert!(fit.levels["Ca"]["p"].sigma_f_mhz_per_fm2.is_none());
    assert!(fit.chi2 < 1e-15);
    let (value, sigma) = fit.shift_mhz("Ca", "ground", "p", 40, 42).unwrap();
    assert!((value - rows[0].mhz).abs() < 1e-9);
    assert!((sigma - SIGMA).abs() < 1e-9);
    assert!(fit.shift_mhz("Ca", "ground", "d", 40, 42).is_err());
    let left = fit_synthetic(&rows, &masses(), &priors(), &[rows[1].id.clone()]).unwrap();
    assert!(left.shift_mhz("Ca", "p", "d", 40, 42).is_err());
}

#[test]
fn test_free_radius_requires_an_identifying_measurement() {
    let mut priors = priors();
    priors.remove(&48);
    let rows = data();
    let fit = fit_synthetic(&rows, &masses(), &priors, &[row(0, 1, 0, 4).id]).unwrap();
    assert!(
        (fit.shift_mhz("Ca", "ground", "p", 40, 48).unwrap().0 - shift(0, 1, 0, 4)).abs() < SIGMA
    );
    let all_48: Vec<_> =
        rows.iter().filter(|row| row.iso_b == 48).map(|row| row.id.clone()).collect();
    let err = fit_synthetic(&rows, &masses(), &priors, &all_48).unwrap_err();
    assert!(err.contains("48"), "{err}");
}

#[test]
fn test_left_out_pair_with_only_one_independent_pair_remaining_is_undetermined() {
    let rows = [row(0, 1, 0, 1), row(0, 1, 0, 2)];
    let fit = fit_synthetic(&rows, &masses(), &priors(), &[rows[1].id.clone()]).unwrap();
    assert!(fit.shift_mhz("Ca", "ground", "p", 40, 43).is_err());
}

#[test]
fn test_propagated_sigma_has_monte_carlo_coverage() {
    let query = row(0, 1, 0, 4);
    let holdout = [query.id];
    let template = data();
    let masses = masses();
    let prior = priors();
    let mut seed = 73_u64;
    let mut uniform = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 11) as f64 + 0.5) / (1_u64 << 53) as f64
    };
    let mut gaussian =
        || (-2.0 * uniform().ln()).sqrt() * (std::f64::consts::TAU * uniform()).cos();
    let mut covered = 0;
    for _ in 0..200 {
        let mut rows = template.clone();
        for row in &mut rows {
            row.mhz += row.sigma_mhz * gaussian();
        }
        let mut noisy_prior = prior.clone();
        for (mean, sigma) in noisy_prior.values_mut() {
            *mean += *sigma * gaussian();
        }
        let fit = fit_synthetic(&rows, &masses, &noisy_prior, &holdout).unwrap();
        let (value, sigma) = fit.shift_mhz("Ca", "ground", "p", 40, 48).unwrap();
        covered += usize::from((value - shift(0, 1, 0, 4)).abs() <= sigma);
    }
    assert!((116..=156).contains(&covered), "{covered}/200");
}

#[test]
fn test_precise_shifts_preserve_weak_prior_directions() {
    let mut rows = data();
    for row in &mut rows {
        row.sigma_mhz = SIGMA * 1e-9;
    }
    let prior: BTreeMap<_, _> = priors().into_iter().map(|(a, (r, s))| (a, (r, 4.0 * s))).collect();
    let query = row(0, 1, 0, 4);
    let fit = fit_synthetic(&rows, &masses(), &prior, &[query.id]).unwrap();
    let (value, sigma) = fit.shift_mhz("Ca", "ground", "p", 40, 48).unwrap();
    assert!((value - query.mhz).abs() < 1e-8);
    assert!(sigma < 1e-8);
    assert!(fit.sigma_lambda[&40] > 0.0);
}

#[test]
fn test_isotope_fit_disconnected_same_component_succeeds_and_is_gauge_invariant() {
    let iso_levels =
        [("iso_a", 12_000.0, 50.0), ("iso_b", -43_000.0, 290.0), ("iso_c", -18_000.0, -140.0)];
    let iso_shift = |lower: usize, upper: usize, a: usize, b: usize| {
        let (_, kl, fl) = iso_levels[lower];
        let (_, ku, fu) = iso_levels[upper];
        (ku - kl) * (f64::from(ISOTOPES[b]).recip() - f64::from(ISOTOPES[a]).recip())
            + (fu - fl) * (RADII[b] - RADII[a])
    };
    let iso_row = |id_prefix: &str, lower: usize, upper: usize, a: usize, b: usize| ShiftRow {
        id: format!("{id_prefix}-{lower}-{upper}-{a}-{b}"),
        species: "Ca".into(),
        lower: iso_levels[lower].0.into(),
        upper: iso_levels[upper].0.into(),
        iso_a: ISOTOPES[a],
        iso_b: ISOTOPES[b],
        mhz: iso_shift(lower, upper, a, b),
        sigma_mhz: SIGMA,
    };

    let mut rows = data();
    for b in 1..5 {
        rows.push(iso_row("iso", 0, 1, 0, b));
        rows.push(iso_row("iso", 1, 2, 0, b));
    }
    // Hold out (iso_b, iso_c, 40, 48): neither endpoint is the component anchor "iso_a".
    let holdout = [iso_row("iso", 1, 2, 0, 4).id];
    let first = fit_synthetic(&rows, &masses(), &priors(), &holdout).unwrap();
    assert_eq!(first.model.component["Ca"]["ground"], 0);
    assert_eq!(first.model.component["Ca"]["iso_a"], 1);
    assert_eq!(first.model.component["Ca"]["iso_b"], 1);
    assert_eq!(first.model.component["Ca"]["iso_c"], 1);

    // Non-anchor-to-non-anchor held-out prediction matches truth and has positive sigma.
    let (bc_val, bc_sigma) = first.shift_mhz("Ca", "iso_b", "iso_c", 40, 48).unwrap();
    assert!((bc_val - iso_shift(1, 2, 0, 4)).abs() < SIGMA);
    assert!(bc_sigma > 0.0);

    // Anchor-to-upper unmeasured triangle closure matches truth.
    let (ac_val, ac_sigma) = first.shift_mhz("Ca", "iso_a", "iso_c", 40, 48).unwrap();
    assert!((ac_val - iso_shift(0, 2, 0, 4)).abs() < SIGMA);
    assert!(ac_sigma > 0.0);

    // Gauge invariance under affine mass/radius prior transformation.
    let second_prior = ISOTOPES
        .into_iter()
        .zip(RADII)
        .map(|(a, r)| (a, (1.3 * r + 2.0 + 100.0 / f64::from(a), 1.3 * 0.015)))
        .collect();
    let second = fit_synthetic(&rows, &masses(), &second_prior, &holdout).unwrap();
    let (bc_other, bc_other_sigma) = second.shift_mhz("Ca", "iso_b", "iso_c", 40, 48).unwrap();
    let (ac_other, ac_other_sigma) = second.shift_mhz("Ca", "iso_a", "iso_c", 40, 48).unwrap();
    assert!((bc_val - bc_other).abs() < 1e-7);
    assert!((bc_sigma - bc_other_sigma).abs() < 1e-7);
    assert!((ac_val - ac_other).abs() < 1e-7);
    assert!((ac_sigma - ac_other_sigma).abs() < 1e-7);

    // Gauge invariance under changing the component anchor ("iso_a" -> "zzz_a").
    let mut renamed = rows;
    for r in &mut renamed {
        if r.lower == "iso_a" {
            r.lower = "zzz_a".into();
        }
        if r.upper == "iso_a" {
            r.upper = "zzz_a".into();
        }
    }
    let third = fit_synthetic(&renamed, &masses(), &priors(), &holdout).unwrap();
    assert!(third.model.electronic["Ca"]["iso_b"].is_none());
    let (bc_ren, bc_ren_sigma) = third.shift_mhz("Ca", "iso_b", "iso_c", 40, 48).unwrap();
    let (ac_ren, ac_ren_sigma) = third.shift_mhz("Ca", "zzz_a", "iso_c", 40, 48).unwrap();
    assert!((bc_val - bc_ren).abs() < 1e-7);
    assert!((bc_sigma - bc_ren_sigma).abs() < 1e-7);
    assert!((ac_val - ac_ren).abs() < 1e-7);
    assert!((ac_sigma - ac_ren_sigma).abs() < 1e-7);
}

#[test]
fn test_isotope_fit_cross_component_still_errors_as_disconnected() {
    let mut rows = data();
    for (comp, (lower, upper)) in
        [("iso_1a", "iso_1b"), ("iso_2a", "iso_2b")].into_iter().enumerate()
    {
        for b in 1..5 {
            let mut r = row(0, 1, 0, b);
            r.id = format!("disc-{comp}-{b}");
            r.lower = lower.into();
            r.upper = upper.into();
            rows.push(r);
        }
    }
    let fit = fit_synthetic(&rows, &masses(), &priors(), &[]).unwrap();
    assert_eq!(fit.model.component["Ca"]["ground"], 0);
    assert_eq!(fit.model.component["Ca"]["iso_1a"], 1);
    assert_eq!(fit.model.component["Ca"]["iso_1b"], 1);
    assert_eq!(fit.model.component["Ca"]["iso_2a"], 2);
    assert_eq!(fit.model.component["Ca"]["iso_2b"], 2);

    for (lower, upper) in [
        ("ground", "iso_1a"),
        ("iso_1a", "ground"),
        ("iso_1a", "iso_2a"),
        ("unknown", "iso_1a"),
        ("iso_1a", "unknown"),
    ] {
        let err = fit.shift_mhz("Ca", lower, upper, 40, 42).unwrap_err();
        assert!(err.contains("connected to ground"), "{lower}->{upper}: {err}");
    }
}

#[test]
fn test_isotope_fit_levels_map_remains_ground_connected_only() {
    let mut rows = data();
    for b in 1..5 {
        let mut r = row(0, 1, 0, b);
        r.id = format!("disc-{b}");
        r.lower = "iso_a".into();
        r.upper = "iso_b".into();
        rows.push(r);
    }
    let fit = fit_synthetic(&rows, &masses(), &priors(), &[]).unwrap();
    let ground_keys: Vec<_> = fit.levels["Ca"].keys().map(String::as_str).collect();
    assert_eq!(ground_keys, vec!["d", "ground", "p"]);
    assert_eq!(fit.disconnected_levels["Ca"], vec!["iso_a", "iso_b"]);
    assert_eq!(fit.model.component["Ca"]["ground"], 0);
    assert_eq!(fit.model.component["Ca"]["p"], 0);
    assert_eq!(fit.model.component["Ca"]["d"], 0);
    assert_eq!(fit.model.component["Ca"]["iso_a"], 1);
    assert_eq!(fit.model.component["Ca"]["iso_b"], 1);
    assert!(fit.shift_mhz("Ca", "iso_a", "iso_b", 40, 48).is_ok());
}

#[test]
fn test_isotope_fit_rank2_nonlinear_king_plot_selects_and_recovers_truth() {
    // 6 isotopes (>= 5 so rank-2 cannot saturate R^N) and 3 transitions with a strong
    // quadratic nuclear field-shift component G_2 * eta_A.
    let isos: [u32; 6] = [168, 170, 171, 172, 174, 176];
    let r2: [f64; 6] = [27.77, 27.93, 27.99, 28.08, 28.20, 28.32];
    let eta_true: [f64; 6] = [0.40, -0.35, 0.70, -0.25, -0.45, 0.25];
    let levels: [(&str, f64, f64, f64); 4] = [
        ("g", 0.0, 0.0, 0.0),
        ("a", -90_000.0, -400.0, 12.0),
        ("b", -60_000.0, -900.0, -25.0),
        ("c", -120_000.0, -1200.0, 40.0),
    ];
    let nl_shift = |u: usize, ia: usize, ib: usize| {
        let (_, k, f, g2) = levels[u];
        k * (f64::from(isos[ib]).recip() - f64::from(isos[ia]).recip())
            + f * (r2[ib] - r2[ia])
            + g2 * (eta_true[ib] - eta_true[ia])
    };
    let mut rows = Vec::new();
    for u in 1..4 {
        for ib in 1..isos.len() {
            rows.push(ShiftRow {
                id: format!("nl-{u}-{ib}"),
                species: "X".into(),
                lower: "g".into(),
                upper: levels[u].0.into(),
                iso_a: isos[0],
                iso_b: isos[ib],
                mhz: nl_shift(u, 0, ib),
                sigma_mhz: 0.01,
            });
        }
    }
    let m: BTreeMap<u32, f64> = isos.into_iter().map(|a| (a, f64::from(a))).collect();
    let p: BTreeMap<u32, (f64, f64)> = isos.into_iter().zip(r2.map(|r| (r, 0.05))).collect();
    // Hold out one observation and verify rank-2 recovers it well within sigma.
    let holdout = ["nl-3-5".to_owned()];
    let fit = fit_synthetic(&rows, &m, &p, &holdout).unwrap();
    assert!(fit.nonlinear, "expected rank-2 nonlinear model to be selected (chi2={})", fit.chi2);
    assert!(fit.chi2 < 1e-6, "unexpected residual chi2={}", fit.chi2);
    assert!(!fit.eta.is_empty());
    let (pred, sigma) = fit.shift_mhz("X", "g", "c", isos[0], isos[5]).unwrap();
    let truth = nl_shift(3, 0, 5);
    assert!((pred - truth).abs() < 0.05, "pred={pred} truth={truth}");
    assert!(sigma > 0.0 && sigma.is_finite());
    // Linear-only synthetic data must stay linear (nonlinear == false).
    let lin_fit = fit_synthetic(&data(), &masses(), &priors(), &[]).unwrap();
    assert!(!lin_fit.nonlinear);
    assert!(lin_fit.eta.is_empty());
    assert!(lin_fit.levels["Ca"]["p"].g2_mhz.is_none());
}

#[test]
fn test_isotope_fit_rank2_does_not_saturate_four_isotopes() {
    // Only 4 isotopes: {1, 1/m, lambda, eta} would saturate R^4, so rank-2 must stay off
    // even when chi2 >> dof (e.g. a single outlier on one isotope).
    let isos: [u32; 4] = [84, 86, 87, 88];
    let r2: [f64; 4] = [17.97, 17.90, 17.85, 17.84];
    let levels =
        [("g", 0.0, 0.0), ("a", -400.0, -900.0), ("b", -650.0, -700.0), ("c", -800.0, 200.0)];
    let mut rows = Vec::new();
    for (u, &(name, k, f)) in levels.iter().enumerate().skip(1) {
        for (ib, &b) in isos.iter().enumerate().take(3) {
            let mut mhz =
                k * (f64::from(b).recip() - f64::from(88_u32).recip()) + f * (r2[ib] - r2[3]);
            if u == 3 && b == 87 {
                mhz += 20.0; // outlier on 87
            }
            rows.push(ShiftRow {
                id: format!("s-{u}-{b}"),
                species: "Z".into(),
                lower: "g".into(),
                upper: name.into(),
                iso_a: 88,
                iso_b: b,
                mhz,
                sigma_mhz: 0.5,
            });
        }
    }
    let m: BTreeMap<u32, f64> = isos.into_iter().map(|a| (a, f64::from(a))).collect();
    let p: BTreeMap<u32, (f64, f64)> = isos.into_iter().zip(r2.map(|r| (r, 0.02))).collect();
    let fit = fit_synthetic(&rows, &m, &p, &[]).unwrap();
    assert!(!fit.nonlinear, "4-isotope fit must not activate rank-2");
}

#[test]
fn test_isotope_fit_parse_isolated_core_label() {
    assert_eq!(parse_isolated_core_label("Sr+ core 5s1/2 nl"), Some(("Sr+", "5S1/2".into())));
    assert_eq!(parse_isolated_core_label("Sr+ core 5p1/2 nl"), Some(("Sr+", "5P1/2".into())));
    assert_eq!(parse_isolated_core_label("Ba+ core 6s1/2 nl"), Some(("Ba+", "6S1/2".into())));
    assert_eq!(parse_isolated_core_label("5_1S0"), None);
    assert_eq!(parse_isolated_core_label("Sr core 5s1/2 nl"), None);
    assert_eq!(parse_isolated_core_label("Sr+ core 5s1/2"), None);
}

fn fit_synthetic(
    rows: &[ShiftRow],
    masses: &BTreeMap<u32, f64>,
    priors: &BTreeMap<u32, (f64, f64)>,
    holdout: &[String],
) -> Result<IsotopeFit, String> {
    fit_with_inputs(rows, masses, priors, holdout, &BTreeMap::new())
}
