use super::*;
use crate::angular::{angular_ck_fj, clebsch_gordan as cg};
use crate::constants::G_S;
use crate::load_atom;

const ISOTOPES: [(&str, f64); 3] = [("171Yb", 0.5), ("173Yb", 2.5), ("87Sr", 4.5)];
const NUCLEAR_SPINS: [f64; 4] = [0.0, 0.5, 2.5, 4.5];

#[derive(Clone, Copy, Debug)]
struct Fj {
    l: usize,
    f: f64,
    fc: f64,
    jr: f64,
}

#[derive(Clone, Copy, PartialEq)]
struct ProductState {
    ml: i32,
    ms: f64,
    mc: f64,
    mi: f64,
}

impl Fj {
    fn uncoupled(self, i: f64, m: f64) -> Vec<(ProductState, f64)> {
        let mut state = Vec::new();
        for ml in -(self.l as i32)..=self.l as i32 {
            for ms in [-0.5, 0.5] {
                let mjr = f64::from(ml) + ms;
                let ryd = cg(self.l as f64, f64::from(ml), 0.5, ms, self.jr, mjr);
                for mc in [-0.5, 0.5] {
                    let mi = m - mjr - mc;
                    if mi.abs() > i {
                        continue;
                    }
                    let mfc = mc + mi;
                    let core = cg(0.5, mc, i, mi, self.fc, mfc);
                    let total = cg(self.fc, mfc, self.jr, mjr, self.f, m);
                    state.push((ProductState { ml, ms, mc, mi }, ryd * core * total));
                }
            }
        }
        state
    }
}

fn allowed_f_values(i: f64, l: usize) -> impl Iterator<Item = f64> {
    // Test each F of the required parity against the LS triangle rules.
    let parity = (2.0 * i).round() as i32 % 2;
    (parity..=(2.0 * (i + (l + 1) as f64)) as i32).step_by(2).map(|f2| f64::from(f2) / 2.0).filter(
        move |&f| {
            [0, 1].into_iter().any(|s| {
                (l.abs_diff(s)..=l + s).any(|j| (j as f64 - i).abs() <= f && f <= j as f64 + i)
            })
        },
    )
}

fn channels(i: f64, l: usize) -> impl Iterator<Item = Fj> {
    allowed_f_values(i, l).flat_map(move |f| {
        u_ls_to_fj_matrix(l, i, f).0.into_iter().map(move |(fc, jr)| Fj { l, f, fc, jr })
    })
}

fn project(i: f64, a: Fj, b: Fj, m: f64, op: impl Fn(ProductState, ProductState) -> f64) -> f64 {
    let ket = b.uncoupled(i, m);
    a.uncoupled(i, m)
        .into_iter()
        .map(|(p, ca)| ket.iter().map(|&(q, cb)| ca * cb * op(p, q)).sum::<f64>())
        .sum()
}

fn same_spectator_projections(p: ProductState, q: ProductState) -> bool {
    p.ms == q.ms && p.mc == q.mc && p.mi == q.mi && p.ml == q.ml
}

fn check_element(errors: &mut Vec<String>, i: f64, a: Fj, b: Fj, actual: f64, expected: f64) {
    if !actual.is_finite() || (actual - expected).abs() > 2.0e-10 {
        errors
            .push(format!("I={i} {a:?} <- {b:?}: actual {actual:+.10}, expected {expected:+.10}"));
    }
}

fn assert_matrix(errors: Vec<String>) {
    assert!(
        errors.is_empty(),
        "{} differing elements, first examples:\n{}",
        errors.len(),
        errors.iter().take(8).map(String::as_str).collect::<Vec<_>>().join("\n")
    );
}

fn project_ls(channel: Fj, i: f64, s: usize, j: f64) -> f64 {
    channel
        .uncoupled(i, channel.f)
        .iter()
        .map(|&(p, coeff)| {
            let m_s = p.mc + p.ms;
            let m_l = f64::from(p.ml);
            let m_j = m_s + m_l;
            coeff
                * cg(0.5, p.mc, 0.5, p.ms, s as f64, m_s)
                * cg(s as f64, m_s, channel.l as f64, m_l, j, m_j)
                * cg(j, m_j, i, p.mi, channel.f, channel.f)
        })
        .sum()
}

#[test]
fn test_ls_to_fj_frame_transform_matches_product_basis() {
    let mut errors = Vec::new();
    for i in NUCLEAR_SPINS {
        for l in 0..=5 {
            for f in allowed_f_values(i, l) {
                let (fj, ls, frame) = u_ls_to_fj_matrix(l, i, f);
                for (row, &(fc, jr)) in fj.iter().enumerate() {
                    let channel = Fj { l, f, fc, jr };
                    for (col, &(s, j)) in ls.iter().enumerate() {
                        let expected = project_ls(channel, i, s, j);
                        check_element(
                            &mut errors,
                            i,
                            channel,
                            channel,
                            frame[(row, col)],
                            expected,
                        );
                    }
                }
            }
        }
    }
    assert_matrix(errors);
}

#[test]
fn test_jj_to_fj_frame_transform_matches_product_basis() {
    let mut errors = Vec::new();
    for i in NUCLEAR_SPINS {
        for l in 0..=5 {
            for f in allowed_f_values(i, l) {
                let (fj, jj, frame) = u_jj_to_fj_matrix(l, i, f);
                for (row, &(fc, jr)) in fj.iter().enumerate() {
                    let channel = Fj { l, f, fc, jr };
                    let product = channel.uncoupled(i, f);
                    for (col, &(j_r, j)) in jj.iter().enumerate() {
                        let expected = product
                            .iter()
                            .map(|&(p, coeff)| {
                                let ml = f64::from(p.ml);
                                let mjr = ml + p.ms;
                                let mj = p.mc + mjr;
                                coeff
                                    * cg(l as f64, ml, 0.5, p.ms, j_r, mjr)
                                    * cg(0.5, p.mc, j_r, mjr, j, mj)
                                    * cg(j, mj, i, p.mi, f, f)
                            })
                            .sum();
                        check_element(
                            &mut errors,
                            i,
                            channel,
                            channel,
                            frame[(row, col)],
                            expected,
                        );
                    }
                }
            }
        }
    }
    assert_matrix(errors);
}

#[test]
fn test_imported_yb171_ls_frames_match_product_basis() {
    let atom = HyperfineMqdtAtom::new(load_atom("171Yb").unwrap()).unwrap();
    let mut errors = Vec::new();
    for (l, f, ls) in [
        (1, 0.5, &[(0, 0, 1.0), (1, 1, 1.0), (6, 1, 0.0)][..]),
        (1, 1.5, &[(0, 0, 1.0), (1, 1, 1.0), (6, 1, 2.0)]),
        (1, 2.5, &[(7, 1, 2.0)]),
        (2, 1.5, &[(0, 0, 2.0), (1, 1, 2.0), (5, 1, 1.0)]),
        (2, 2.5, &[(0, 0, 2.0), (1, 1, 2.0), (5, 1, 3.0)]),
        (3, 1.5, &[(10, 1, 2.0)]),
        (3, 2.5, &[(0, 0, 3.0), (1, 1, 3.0), (11, 1, 2.0)]),
        (3, 3.5, &[(0, 0, 3.0), (1, 1, 3.0), (7, 1, 4.0)]),
    ] {
        let model = atom.build_model(l, f).unwrap();
        for ch in model.open_channels.iter().filter(|ch| ch.lr == l) {
            let fj = Fj { l, f, fc: ch.fc, jr: ch.jr };
            for &(col, s, j) in ls {
                let expected = project_ls(fj, 0.5, s, j);
                check_element(&mut errors, 0.5, fj, fj, model.u_base[(ch.idx, col)], expected);
            }
        }
    }
    assert_matrix(errors);
}

#[test]
fn test_imported_yb174_ls_frames_match_product_basis() {
    let atom = load_atom("174Yb").unwrap();
    let mut errors = Vec::new();
    for l in 1..=3 {
        let f = l as f64;
        let model = build_yb174_fano_model(atom.r_mu_cm.value, l, 0, f).unwrap();
        for ch in &model.open_channels {
            let fj = Fj { l, f, fc: ch.fc, jr: ch.jr };
            for s in [0, 1] {
                let expected = project_ls(fj, 0.0, s, f);
                check_element(&mut errors, 0.0, fj, fj, model.u_base[(ch.idx, s)], expected);
            }
        }
    }
    assert_matrix(errors);
}

fn magnetic_z(p: ProductState, q: ProductState) -> f64 {
    if p == q {
        f64::from(p.ml) + G_S * (p.ms + p.mc)
    } else {
        0.0
    }
}

#[test]
fn test_fj_lande_g_matrix_matches_product_basis() {
    let mut errors = Vec::new();
    for i in NUCLEAR_SPINS {
        for l in 0..=5 {
            for a in channels(i, l).filter(|ch| ch.f > 0.0) {
                for b in channels(i, l).filter(|b| a.f == b.f) {
                    let expected = project(i, a, b, a.f, magnetic_z) / a.f;
                    let actual = g_f_matrix_elem_fj(i, 0.5, l, a.fc, a.jr, b.fc, b.jr, a.f);
                    check_element(&mut errors, i, a, b, actual, expected);
                }
            }
        }
    }
    assert_matrix(errors);
}

#[test]
fn test_fj_reduced_magnetic_moment_matches_product_basis() {
    let mut errors = Vec::new();
    for i in NUCLEAR_SPINS {
        for l in 0..=5 {
            for a in channels(i, l) {
                for b in channels(i, l) {
                    let m = a.f.min(b.f);
                    let expected = project(i, a, b, m, magnetic_z);
                    let phase = if ((a.f - m) as i32).rem_euclid(2) == 0 { 1.0 } else { -1.0 };
                    let actual = phase
                        * wigner3j(a.f, 1.0, b.f, -m, 0.0, m)
                        * mu_red_fj(i, 0.5, l, a.fc, a.jr, a.f, b.fc, b.jr, b.f);
                    check_element(&mut errors, i, a, b, actual, expected);
                }
            }
        }
    }
    assert_matrix(errors);
}

// <l_a m_l|cos(theta)|l_b m_l> from the normalized spherical-harmonic recurrence.
fn cos_theta(la: usize, lb: usize, ml: i32) -> f64 {
    if la.abs_diff(lb) != 1 {
        return 0.0;
    }
    let l = la.max(lb) as f64;
    ((l * l - f64::from(ml).powi(2)).max(0.0) / (4.0 * l * l - 1.0)).sqrt()
}

#[test]
fn test_fj_e1_and_stark_angular_elements_match_product_basis() {
    let mut errors = Vec::new();
    for i in NUCLEAR_SPINS {
        for l in 0..5 {
            for a in channels(i, l) {
                for b in channels(i, l + 1) {
                    let m = a.f.min(b.f);
                    let expected = project(i, a, b, m, |p, q| {
                        if same_spectator_projections(p, q) {
                            cos_theta(a.l, b.l, p.ml)
                        } else {
                            0.0
                        }
                    });
                    let actual =
                        angular_ck_fj(a.fc, a.l, a.jr, a.f, m, b.fc, b.l, b.jr, b.f, m, 1, 0);
                    check_element(&mut errors, i, a, b, actual, expected);
                }
            }
        }
    }
    assert_matrix(errors);
}

#[test]
fn test_fj_quadrupole_and_diamagnetic_angular_elements_match_product_basis() {
    let mut errors = Vec::new();
    for i in NUCLEAR_SPINS {
        for l in 0..=5 {
            for a in channels(i, l) {
                for lb in [l, l + 2].into_iter().filter(|&lb| lb <= 5) {
                    for b in channels(i, lb) {
                        let m = a.f.min(b.f);
                        let cos2 = project(i, a, b, m, |p, q| {
                            if !same_spectator_projections(p, q) {
                                return 0.0;
                            }
                            (l.saturating_sub(1)..=l + 1)
                                .map(|lm| cos_theta(l, lm, p.ml) * cos_theta(lm, lb, p.ml))
                                .sum()
                        });
                        let identity = if l == lb && a.fc == b.fc && a.jr == b.jr && a.f == b.f {
                            1.0
                        } else {
                            0.0
                        };
                        let c2 = angular_ck_fj(a.fc, l, a.jr, a.f, m, b.fc, lb, b.jr, b.f, m, 2, 0);
                        check_element(&mut errors, i, a, b, c2, (3.0 * cos2 - identity) / 2.0);
                        let sin2 =
                            angular_sin2_theta_fj(a.fc, l, a.jr, a.f, m, b.fc, lb, b.jr, b.f, m);
                        check_element(&mut errors, i, a, b, sin2, identity - cos2);
                    }
                }
            }
        }
    }
    assert_matrix(errors);
}

#[test]
fn test_fj_core_hyperfine_thresholds_match_product_basis() {
    let mut errors = Vec::new();
    for (species, i) in ISOTOPES {
        let atom = HyperfineMqdtAtom::new(load_atom(species).unwrap()).unwrap();
        let cog = (i * atom.i_fc_minus_cm + (i + 1.0) * atom.i_fc_plus_cm) / (2.0 * i + 1.0);
        for l in 0..=5 {
            for f in allowed_f_values(i, l) {
                let model = atom.build_model(l, f).unwrap();
                for a in &model.open_channels {
                    for b in &model.open_channels {
                        if a.lr != b.lr {
                            continue;
                        }
                        let bra = Fj { l: a.lr, f, fc: a.fc, jr: a.jr };
                        let ket = Fj { l: b.lr, f, fc: b.fc, jr: b.jr };
                        // I · s_c = I_z s_cz + (I_+ s_c- + I_- s_c+)/2.
                        let expected = project(i, bra, ket, f, |p, q| {
                            if p.ml != q.ml || p.ms != q.ms {
                                return 0.0;
                            }
                            if p == q {
                                return q.mi * q.mc;
                            }
                            let step = q.mc - p.mc;
                            if step.abs() == 1.0 && p.mi - q.mi == step {
                                return 0.5 * (i * (i + 1.0) - q.mi * p.mi).sqrt();
                            }
                            0.0
                        });
                        let actual =
                            if a.idx == b.idx { model.thresholds_cm[a.idx] - cog } else { 0.0 };
                        check_element(
                            &mut errors,
                            i,
                            bra,
                            ket,
                            actual,
                            expected * atom.a_core_ghz / CM_TO_GHZ,
                        );
                    }
                }
            }
        }
    }
    assert_matrix(errors);
}

#[test]
fn test_allowed_f_spans_the_ls_coupling_ranges() {
    let mut mismatches = Vec::new();
    for (species, i) in ISOTOPES {
        let atom = HyperfineMqdtAtom::new(load_atom(species).unwrap()).unwrap();
        for l in 0..=4 {
            let expected: Vec<_> = allowed_f_values(i, l).collect();
            let actual = atom.allowed_f_for_l(l);
            if actual != expected {
                mismatches
                    .push(format!("{species} l={l}: actual {actual:?}, expected {expected:?}"));
            }
        }
    }
    assert!(mismatches.is_empty(), "{}", mismatches.join("\n"));
}

#[test]
fn test_stark_basis_includes_both_dipole_allowed_p_manifolds() {
    let atom = HyperfineMqdtAtom::new(load_atom("171Yb").unwrap()).unwrap();
    let mut levels = atom.series_nu(0, 0.5, 39.65, 39.75).unwrap();
    assert_eq!(levels.len(), 1);
    let target = levels.pop().unwrap();
    let dnu = 3.0;
    let candidates = atom
        .collect_dipole_coupled_levels(&target, target.nu - dnu, target.nu + dnu, 5, 0.5, Some(0.5))
        .unwrap();
    let mut p_f: Vec<_> =
        candidates.iter().filter(|(level, _)| level.l == 1).map(|(level, _)| level.f).collect();
    p_f.sort_unstable_by(f64::total_cmp);
    p_f.dedup();
    assert_eq!(p_f, vec![0.5, 1.5]);
}

#[test]
fn test_unique_max_weight_bijection_resolves_collisions_and_rejects_ties() {
    // Mirrors strongly mixed 87Sr 5s60d F=11/2 where roots 1 and 2 both peak on column 3 (3D3),
    // yet the unique maximum-weight 1-to-1 bijection assigns root 1 -> 3D3 and root 2 -> 3D1.
    let mixed = vec![
        vec![0.003, 0.335, 0.618, 0.044],
        vec![0.056, 0.342, 0.062, 0.539],
        vec![0.014, 0.312, 0.319, 0.355],
        vec![0.927, 0.011, 0.002, 0.060],
    ];
    assert_eq!(unique_max_weight_bijection(&mixed), Some(vec![2, 3, 1, 0]));

    // An exact tie between two permutations must return None rather than breaking arbitrarily.
    let tied = vec![vec![0.5, 0.5], vec![0.5, 0.5]];
    assert_eq!(unique_max_weight_bijection(&tied), None);
}

#[test]
fn test_sr87_5snd_spin_orbit_rotation_preserves_exact_hyperfine_spectrum() {
    // Rotating the close-coupling frame by theta_SL = +0.14 rad (Ding 2018 Eq. 7 in (S+L)J order)
    // must keep V_HF = U_eff^T diag(E_Fc - E_cog) U_eff orthogonal and satisfying the exact
    // minimal polynomial (V - I/2 * a)(V + (I+1)/2 * a) = 0 to machine precision.
    let atom = HyperfineMqdtAtom::new(load_atom("87Sr").unwrap()).unwrap();
    let model = atom.build_model(2, 5.5).unwrap();
    assert_eq!(model.rotations.len(), 1);
    let u = model.eval_u(atom.i_fc_hi_cm - 50.0);
    let n = u.nrows();
    assert_eq!(n, 4);
    let i_nuc = 4.5_f64;
    let cog =
        (i_nuc * atom.i_fc_minus_cm + (i_nuc + 1.0) * atom.i_fc_plus_cm) / (2.0 * i_nuc + 1.0);
    let a_cm = atom.a_core_ghz / CM_TO_GHZ;
    let e_fc: Vec<f64> = model.thresholds_cm.iter().map(|&t| (t - cog) / a_cm).collect();
    let e_fc_exact: Vec<f64> = model
        .open_channels
        .iter()
        .map(|ch| if ch.fc > i_nuc { 0.5 * i_nuc } else { -0.5 * (i_nuc + 1.0) })
        .collect();
    for (&got, &exact) in e_fc.iter().zip(&e_fc_exact) {
        assert!((got - exact).abs() < 1.0e-9, "threshold mismatch: got {got}, exact {exact}");
    }

    let mut v = vec![vec![0.0; n]; n];
    for a in 0..n {
        for b in 0..n {
            for r in 0..n {
                v[a][b] += u[(r, a)] * e_fc_exact[r] * u[(r, b)];
            }
        }
    }
    // Check (V - 2.25 I)(V + 2.75 I) = V^2 + 0.5 V - 6.1875 I == 0.
    for a in 0..n {
        for b in 0..n {
            let v2: f64 = (0..n).map(|k| v[a][k] * v[k][b]).sum();
            let res = v2 + 0.5 * v[a][b] - if a == b { 6.1875 } else { 0.0 };
            assert!(res.abs() < 1.0e-13, "minimal polynomial residual ({a},{b}) = {res:.3e}");
        }
    }
}

#[test]
fn test_sr87_5snd_asymptotic_domain_is_monotonic_and_guards_perturber() {
    let mut data = load_atom("87Sr").unwrap();
    let atom = HyperfineMqdtAtom::new(data.clone()).unwrap();
    let model = atom.build_model(2, 4.5).unwrap();
    assert_eq!(model.mu_polys.len(), 4);

    // Above SR87_5SND_MIN_NU (= 22), all four Ding (2018) Table III 5snd channels are
    // strictly monotonic with d(nu + mu)/dnu close to 1 (no spurious O(nu^-4) roots).
    let dnu = 0.05;
    let n_steps = ((60.0 - SR87_5SND_MIN_NU) / dnu) as usize;
    for (ch, poly) in model.mu_polys.iter().enumerate() {
        for k in 0..n_steps {
            let nu0 = SR87_5SND_MIN_NU + (k as f64) * dnu;
            let nu1 = nu0 + dnu;
            let mu0 = eval_poly(poly, 1.0 / (nu0 * nu0));
            let mu1 = eval_poly(poly, 1.0 / (nu1 * nu1));
            let slope = ((nu1 + mu1) - (nu0 + mu0)) / dnu;
            assert!(
                slope > 0.95 && slope < 1.05,
                "ch {ch} non-asymptotic d(nu+mu)/dnu = {slope:.4} near nu={nu0:.2}"
            );
        }
    }

    // Requests inside the 4d6s perturber region (nu < 22) must return a clear domain error,
    // including when AtomData carries no divalent mqdt table.
    let err = atom.series_nu(2, 7.5, 8.0, 9.0).unwrap_err().to_string();
    assert!(err.contains("4d6s perturber"), "unexpected error: {err}");
    data.mqdt = None;
    let bare = HyperfineMqdtAtom::new(data).unwrap();
    let bare_err = bare.series_nu(2, 7.5, 8.0, 9.0).unwrap_err().to_string();
    assert!(bare_err.contains("4d6s perturber"), "unexpected bare error: {bare_err}");
}

#[test]
fn test_mixed_pf_targets_reach_every_dipole_manifold_once() {
    let atom = HyperfineMqdtAtom::new(load_atom("171Yb").unwrap()).unwrap();
    let (lo, hi, f) = (39.1, 40.1, 1.5);
    let mixed = atom.series_odd_parity_nu(f, lo, hi).unwrap();
    let minority = |lv: &HyperfineMqdtLevel| -> f64 {
        lv.open_channels
            .iter()
            .filter(|ch| ch.lr != lv.l)
            .map(|ch| lv.channel_amps[ch.idx].powi(2))
            .sum()
    };
    // Independent sum over all even-parity series reachable from either component.
    let mut finals = Vec::new();
    for l in [0, 2, 4] {
        for fp in atom.allowed_f_for_l(l) {
            if (fp - f).abs() <= 1.0 {
                finals.extend(atom.series_nu(l, fp, lo, hi).unwrap());
            }
        }
    }
    for l in [1, 3] {
        let target = mixed
            .iter()
            .filter(|lv| lv.l == l)
            .max_by(|a, b| minority(a).total_cmp(&minority(b)))
            .unwrap();
        let key = |lv: &HyperfineMqdtLevel| (lv.l, lv.f.to_bits(), lv.nu.to_bits());
        let mut expected: BTreeMap<_, _> = finals
            .iter()
            .filter_map(|lv| {
                let d = atom.reduced_e1_fj(target, lv);
                (d.abs() > 1e-8).then(|| (key(lv), d * d))
            })
            .collect();
        for lp in [0, 2, 4] {
            assert!(expected.keys().any(|k| k.0 == lp), "missing test channel l={lp}");
        }
        let actual = atom.collect_dipole_coupled_levels(target, lo, hi, 5, 1e-8, None).unwrap();
        assert_eq!(actual.len(), expected.len(), "dominant l={l}");
        for (lv, d) in actual {
            assert_eq!(expected.remove(&key(&lv)), Some(d * d));
        }
    }
}

#[test]
fn test_s_lifetime_counts_f_dominant_roots_in_the_odd_block() {
    let atom = HyperfineMqdtAtom::new(load_atom("171Yb").unwrap()).unwrap();
    let target = atom.find_level(0, 0.5, Some(29.524), 29).unwrap();
    let mut total = 0.0;
    let mut f_rate = 0.0;
    for f in [0.5, 1.5] {
        for lv in atom.series_odd_parity_nu(f, 2.2, target.nu + 12.0).unwrap() {
            if lv.energy_au() < target.energy_au() {
                let rate = atom.einstein_a_e1_fj(&target, &lv);
                total += rate;
                if lv.l == 3 {
                    f_rate += rate;
                }
            }
        }
    }
    let result = atom.compute_lifetime(&target, 0.0).unwrap();
    assert!(f_rate > 1e-10 * total);
    assert!((result.rate_radiative_s_inv / total - 1.0).abs() < 1e-12);
}

fn assert_orthogonal_and_unit_det(label: &str, u: &Mat<f64>) {
    let n = u.nrows();
    assert_eq!(n, u.ncols(), "{label}: matrix must be square");
    for i in 0..n {
        for j in 0..n {
            let dot: f64 = (0..n).map(|k| u[(k, i)] * u[(k, j)]).sum();
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!(
                (dot - expected).abs() < 1.0e-13,
                "{label}: (U^T U)[{i},{j}] = {dot:.15}, expected {expected}"
            );
        }
    }
    let mut a = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            a[i][j] = u[(i, j)];
        }
    }
    let mut det = 1.0_f64;
    for col in 0..n {
        let mut pivot = col;
        for row in col + 1..n {
            if a[row][col].abs() > a[pivot][col].abs() {
                pivot = row;
            }
        }
        if pivot != col {
            a.swap(pivot, col);
            det = -det;
        }
        det *= a[col][col];
        let pv = a[col][col];
        for row in col + 1..n {
            let factor = a[row][col] / pv;
            for k in col..n {
                a[row][k] -= factor * a[col][k];
            }
        }
    }
    assert!((det.abs() - 1.0).abs() < 1.0e-13, "{label}: |det(U)| = {:.15}", det.abs());
}

#[test]
fn test_yb_s_and_p_updated_table_params_and_orthogonality() {
    let yb174 = load_atom("174Yb").unwrap();
    let s0 = build_yb174_fano_model(yb174.r_mu_cm.value, 0, 0, 0.0).unwrap();
    assert_orthogonal_and_unit_det("174Yb 1S0", &s0.u_base);
    assert_eq!(s0.mu_polys[0], vec![0.355101645, 0.277673956]);
    assert_eq!(s0.mu_polys[5], vec![0.155797119]);
    assert_eq!(s0.rotations[5], (0, 5, vec![0.142498543]));
    assert!((s0.u_base[(2, 2)] - (2.0_f64 / 3.0).sqrt()).abs() < 1.0e-15);
    assert!((s0.u_base[(2, 4)] + (1.0_f64 / 3.0).sqrt()).abs() < 1.0e-15);

    let p1 = build_yb174_fano_model(yb174.r_mu_cm.value, 1, 0, 1.0).unwrap();
    assert_orthogonal_and_unit_det("174Yb 1,3P1", &p1.u_base);
    assert_eq!(p1.mu_polys[0], vec![0.922709076, 2.60055203]);
    assert_eq!(p1.mu_polys[1], vec![0.982084772, -5.45063476]);
    assert_eq!(p1.rotations[0], (0, 1, vec![-0.08410871, 120.37555, -9314.23]));
    assert_eq!(p1.rotations[8], (1, 5, vec![0.04993818]));

    let yb171 = HyperfineMqdtAtom::new(load_atom("171Yb").unwrap()).unwrap();
    let s171 = yb171.build_model(0, 0.5).unwrap();
    assert_orthogonal_and_unit_det("171Yb S F=1/2", &s171.u_base);
    assert!((s171.u_base[(2, 2)] + (2.0_f64 / 3.0).sqrt()).abs() < 1.0e-15);
    assert!((s171.u_base[(2, 4)] - (1.0_f64 / 3.0).sqrt()).abs() < 1.0e-15);
    assert_eq!(s171.mu_polys[0], vec![0.357519763, 0.298712849]);
    assert_eq!(s171.mu_polys[1], vec![0.203907536]);
    assert_eq!(s171.mu_polys[6][0], 0.438426851);

    let yb173 = HyperfineMqdtAtom::new(load_atom("173Yb").unwrap()).unwrap();
    let s173 = yb173.build_model(0, 2.5).unwrap();
    assert!(s173.mu_polys.contains(&vec![0.355101645, 0.277673956]));
    let p173 = yb173.build_model(1, 2.5).unwrap();
    assert!(p173.mu_polys.contains(&vec![0.922709076, 2.60055203]));
    assert!(p173.mu_polys.contains(&vec![0.982084772, -5.45063476]));
}

#[test]
fn test_sr87_5s98s_3s1_hyperfine_splitting() {
    let atom = HyperfineMqdtAtom::new(load_atom("87Sr").unwrap()).unwrap();
    // Referred to the upper Fc=4 threshold (5.002 GHz above Fc=5), 5s98s 3S1 sits near nu=94.0.
    let f11 = atom.series_nu(0, 5.5, 93.8, 94.2).unwrap();
    let f9 = atom.series_nu(0, 4.5, 93.8, 94.2).unwrap();
    assert_eq!(f11.len(), 1);
    assert_eq!(f9.len(), 1);
    let splitting_mhz = (f9[0].energy_cm - f11[0].energy_cm) * CM_TO_GHZ * 1.0e3;
    // Ding et al., PRA 98, 042505 (2018): 5s98s 3S1 F=11/2 - F=9/2 = 463.02(7) MHz (3σ = 0.21 MHz).
    assert!(
        (splitting_mhz - 463.02).abs() < 0.21,
        "87Sr 5s98s 3S1 F=9/2 - F=11/2 splitting = {splitting_mhz:.3} MHz, expected 463.02 +- 0.21 MHz"
    );
}

#[test]
fn test_yb171_odd_parity_pf_level_resolution_and_uniqueness() {
    let atom = HyperfineMqdtAtom::new(load_atom("171Yb").unwrap()).unwrap();
    // Kuroda et al. (2025), Table S33, first F=3/2 odd-parity g-factor row.
    let spec = StateSpec::parse("33.0043773_ODD_F3/2").unwrap();
    let lv = atom.level_resolved(&spec).unwrap();
    assert!((lv.nu - 33.0043773).abs() < 1.0e-2, "nu={}", lv.nu);
    assert!((lv.f - 1.5).abs() < 1.0e-9);
    assert!(lv.l == 1 || lv.l == 3, "unexpected dominant l={}", lv.l);
    assert!(lv.lande_gf.is_finite());

    // The midpoint of a close pair is ambiguous even though both roots are nearby.
    let pair = atom.series_odd_parity_nu(1.5, 41.92, 41.94).unwrap();
    assert!(pair.len() >= 2);
    let midpoint = (pair[0].nu + pair[1].nu) / 2.0;
    let err = atom.find_odd_parity_level(1.5, midpoint).unwrap_err();
    assert!(err.to_string().contains("ambiguous"), "{err}");

    // Reject an isolated miss as well.
    let far = atom.find_odd_parity_level(1.5, 49.5000);
    assert!(far.is_err(), "expected far odd-parity target to fail uniqueness guard");
}
