use super::*;
use crate::angular::{clebsch_gordan, wigner3j};
use crate::dcb::all_order::{CoulombSpace, LccsdConfig};
use crate::dcb::cc::dea::{bare_2p_ci_eigenstates_with, DeaPair};
use crate::dcb::dirac_fock::{DcbConfig, DiracFockAtom};
use crate::dcb::ip_ccsd::Recoupling;
use colmat::Mat;
use std::sync::OnceLock;

struct Helium {
    cs: CoulombSpace,
    even0: (Vec<DeaPair>, Mat<f64>),
    odd1: (Vec<DeaPair>, Mat<f64>),
}

fn enumerate_pairs(cs: &CoulombSpace, j_tot: usize, parity: usize) -> Vec<DeaPair> {
    let jf = j_tot as f64;
    let mut pairs = Vec::new();
    for (ia, &a) in cs.virt_indices.iter().enumerate() {
        for &b in &cs.virt_indices[ia..] {
            let (oa, ob) = (&cs.orbs[a], &cs.orbs[b]);
            if (oa.l + ob.l) % 2 != parity || !triangle(oa.j, ob.j, jf) {
                continue;
            }
            if a == b && !j_tot.is_multiple_of(2) {
                continue;
            }
            pairs.push(DeaPair { a, b });
        }
    }
    pairs
}

fn helium() -> &'static Helium {
    static HE: OnceLock<Helium> = OnceLock::new();
    HE.get_or_init(|| {
        let mut cfg = DcbConfig::standard(2, Some(4), 2);
        cfg.r_max = 16.0;
        cfg.n_spans = 10;
        cfg.order_k = 8;
        cfg.n_gauss = 9;
        cfg.l_max = 2;
        let df = DiracFockAtom::solve(cfg);
        assert!(df.core_orbitals.is_empty());
        let cs = CoulombSpace::build(
            &df,
            &LccsdConfig {
                l_max: 2,
                k_max: 4,
                n_virt_per_kappa: 2,
                core_min_energy_au: None,
                kernel_rank_tol: 1e-12,
                ..Default::default()
            },
        );
        let racah = Recoupling::new(&cs);
        let p0 = enumerate_pairs(&cs, 0, 0);
        let (_, v0) = bare_2p_ci_eigenstates_with(&cs, &racah, &p0, 0);
        let p1 = enumerate_pairs(&cs, 1, 1);
        let (_, v1) = bare_2p_ci_eigenstates_with(&cs, &racah, &p1, 1);
        Helium { cs, even0: (p0, v0), odd1: (p1, v1) }
    })
}

#[test]
fn test_dominant_csf_fixes_arbitrary_column_sign() {
    let Helium { cs, even0, .. } = helium();
    let pairs = &even0.0[..2];
    for sign in [1.0, -1.0] {
        let mut right = vec![sign * 0.6, -sign * 0.8];
        let mut left = vec![sign * 0.6, -sign * 0.8];
        let (_, w) = super::fix_dea_root_phase(cs, pairs, &mut right, &mut left);
        assert!((w - 0.64).abs() < 1e-14);
        assert!((right[0] + 0.6).abs() < 1e-14);
        assert!((right[1] - 0.8).abs() < 1e-14);
        assert!((left[0] + 0.6).abs() < 1e-14);
        assert!((left[1] - 0.8).abs() < 1e-14);
    }
}

#[test]
fn test_identification_rejects_ambiguous_and_duplicate_roots() {
    use super::LowNState;
    let roots: Vec<_> = [100.0, 130.0]
        .into_iter()
        .enumerate()
        .map(|(root, e_ci_cm)| LowNState {
            label: None,
            j: 1,
            parity: 0,
            root,
            e_ci_cm,
            e_ref_cm: None,
            dominant_l: (0, 0),
            dominant_weight: 1.0,
            g_j: Some(1.5),
        })
        .collect();
    let levels = [("6_3S1".to_owned(), 112.0)].into();
    let err = super::identify(&mut roots.clone(), &levels, 800.0).unwrap_err();
    assert!(err.contains("ambiguous"), "{err}");
    let levels = [("6_3S1".to_owned(), 100.0), ("7_3S1".to_owned(), 102.0)].into();
    let err = super::identify(&mut roots.clone(), &levels, 800.0).unwrap_err();
    assert!(err.contains("7_3S1") && err.contains("6_3S1"), "{err}");

    // `needs_higher_root` must keep solving until no higher root can be closer or trigger
    // `identify`'s ambiguity check (e.g. ref=10_000, solved=[9_500] could still have a closer or
    // ambiguous root up to 10_800; once 10_100 is solved, ambiguity extends up to 10_200).
    assert!(super::needs_higher_root(&[9_500.0], &[10_000.0], 800.0));
    assert!(super::needs_higher_root(&[9_500.0, 10_100.0], &[10_000.0], 800.0));
    assert!(!super::needs_higher_root(&[9_500.0, 10_100.0, 10_250.0], &[10_000.0], 800.0));
    // Exact match (distance 0) still checks for an exact degeneracy until last_cm > ref.
    assert!(super::needs_higher_root(&[0.0], &[0.0], 800.0));
    assert!(!super::needs_higher_root(&[0.0, 30_000.0], &[0.0], 800.0));

    // Catalog sectors requesting more states than `n_roots_per_sector` must be rejected loudly
    // rather than silently overriding the configured root cap.
    let too_many: std::collections::BTreeMap<String, f64> =
        [("5_3P1".to_owned(), 14_504.0), ("5_1P1".to_owned(), 21_698.0)].into();
    let err = super::requested_sectors(Some(&too_many), 1).err().unwrap();
    assert!(err.contains("exceeding n_roots_per_sector=1"), "{err}");
}

type Expansion = Vec<([usize; 2], f64)>;

fn expand_csf(cs: &CoulombSpace, starts: &[usize], pair: DeaPair, j: usize, m: f64) -> Expansion {
    let (a, b) = (pair.a, pair.b);
    let (ja, jb) = (cs.orbs[a].j, cs.orbs[b].j);
    let eta = if a == b { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
    let mut dets = std::collections::BTreeMap::new();
    for step in 0..=(2.0 * ja) as usize {
        let ma = step as f64 - ja;
        let mb = m - ma;
        if mb.abs() > jb {
            continue;
        }
        let p = starts[a] + step;
        let q = starts[b] + (mb + jb) as usize;
        let cg = clebsch_gordan(ja, ma, jb, mb, j as f64, m);
        if p < q {
            *dets.entry([p, q]).or_default() += eta * cg;
        } else if q < p {
            *dets.entry([q, p]).or_default() -= eta * cg;
        }
    }
    let norm: f64 = dets.values().map(|x: &f64| x * x).sum();
    assert!((norm - 1.0).abs() < 1e-12);
    dets.into_iter().collect()
}

fn we_q0(jf: f64, ji: f64, m: f64) -> f64 {
    (-1.0_f64).powi((jf - m) as i32) * wigner3j(jf, 1.0, ji, -m, 0.0, m)
}

fn determinant_dipole(bra: &Expansion, ket: &Expansion, d0: &Mat<f64>) -> f64 {
    let mut total = 0.0;
    for &([a, b], cf) in bra {
        for &([c, d], ci) in ket {
            let mut element = 0.0;
            if b == d {
                element += d0[(a, c)];
            }
            if a == c {
                element += d0[(b, d)];
            }
            if b == c {
                element -= d0[(a, d)];
            }
            if a == d {
                element -= d0[(b, c)];
            }
            total += cf * ci * element;
        }
    }
    total
}

#[test]
fn test_matches_m_scheme_oracle_for_all_sector_pairs() {
    let Helium { cs, .. } = helium();
    let n = cs.orbs.len();
    let mut starts = Vec::new();
    let mut spin = Vec::new();
    for (a, o) in cs.orbs.iter().enumerate() {
        starts.push(spin.len());
        spin.extend((0..=(2.0 * o.j) as usize).map(|t| (a, t as f64 - o.j)));
    }
    let d0 = Mat::from_fn(spin.len(), spin.len(), |p, q| {
        let ((a, ma), (b, mb)) = (spin[p], spin[q]);
        if ma == mb {
            we_q0(cs.orbs[a].j, cs.orbs[b].j, ma) * cs.z_e1[a * n + b]
        } else {
            0.0
        }
    });
    let mut checked = 0;
    let mut max_error = 0.0_f64;
    for (je, jo) in [(1, 0), (1, 1), (1, 2), (2, 1), (2, 2)] {
        let m = je.min(jo) as f64;
        let even: Vec<_> = enumerate_pairs(cs, je, 0)
            .into_iter()
            .map(|pair| (pair, expand_csf(cs, &starts, pair, je, m)))
            .collect();
        let odd: Vec<_> = enumerate_pairs(cs, jo, 1)
            .into_iter()
            .map(|pair| (pair, expand_csf(cs, &starts, pair, jo, m)))
            .collect();
        let we = we_q0(je as f64, jo as f64, m);
        let we_rev = we_q0(jo as f64, je as f64, m);
        assert!(we != 0.0 && we_rev != 0.0);
        let mut nonzero = 0;
        for &(pe, ref bra) in &even {
            for &(po, ref ket) in &odd {
                let component = if [po.a, po.b].contains(&pe.a) || [po.a, po.b].contains(&pe.b) {
                    determinant_dipole(bra, ket, &d0)
                } else {
                    0.0
                };
                let se = Bare2pState { pairs: &[pe], j: je, coeffs: &[1.0] };
                let so = Bare2pState { pairs: &[po], j: jo, coeffs: &[1.0] };
                let forward = reduced_2p_operator(cs, se, so, 1, &cs.z_e1);
                let reverse = reduced_2p_operator(cs, so, se, 1, &cs.z_e1);
                let err = (forward - component / we).abs();
                let rev_err = (reverse - component / we_rev).abs();
                assert!(
                    err < 1e-11 && rev_err < 1e-11,
                    "J={je}+ ({},{}) <-> J={jo}- ({},{}): errors {err:e}, {rev_err:e}",
                    pe.a,
                    pe.b,
                    po.a,
                    po.b
                );
                max_error = max_error.max(err).max(rev_err);
                checked += 2;
                if component.abs() > 1e-11 {
                    nonzero += 1;
                }
            }
        }
        assert!(nonzero > 0, "no connected CSFs for {je}+ <-> {jo}-");
    }
    eprintln!("He m-scheme, {checked} signed CSF elements: max error {max_error:.3e}");
}

#[test]
fn test_hermitian_conjugate_relation_holds() {
    let Helium { cs, even0, odd1 } = helium();
    let mut max_error = 0.0_f64;
    let mut largest = 0.0_f64;
    for i in 0..3 {
        let vi: Vec<f64> = (0..even0.0.len()).map(|r| even0.1[(r, i)]).collect();
        for f in 0..5 {
            let vf: Vec<f64> = (0..odd1.0.len()).map(|r| odd1.1[(r, f)]).collect();
            let forward = reduced_2p_operator(
                cs,
                Bare2pState { pairs: &odd1.0, j: 1, coeffs: &vf },
                Bare2pState { pairs: &even0.0, j: 0, coeffs: &vi },
                1,
                &cs.z_e1,
            );
            let reverse = reduced_2p_operator(
                cs,
                Bare2pState { pairs: &even0.0, j: 0, coeffs: &vi },
                Bare2pState { pairs: &odd1.0, j: 1, coeffs: &vf },
                1,
                &cs.z_e1,
            );
            let err = (forward + reverse).abs(); // (-1)^(1 - 0)
            assert!(err < 1e-12, "roots {f} <-> {i}: {forward}, {reverse}");
            largest = largest.max(forward.abs());
            max_error = max_error.max(err);
        }
    }
    assert!(largest > 1e-12);
    eprintln!("He Hermitian conjugation, 15 root pairs: max error {max_error:.3e}");
}

#[test]
fn test_forbidden_pairs_vanish() {
    let Helium { cs, even0, odd1 } = helium();
    let p_o0 = enumerate_pairs(cs, 0, 1);
    let p_o2 = enumerate_pairs(cs, 2, 1);
    let v0: Vec<f64> = (0..even0.0.len()).map(|r| even0.1[(r, 0)]).collect();
    let poison = vec![f64::NAN; cs.orbs.len() * cs.orbs.len()];
    // Triangle selection alone fixes J=0 <-> J=2 and J=0 <-> J=0 zeros without touching `reduced`.
    assert_eq!(
        reduced_2p_operator(
            cs,
            Bare2pState { pairs: &p_o2[..1], j: 2, coeffs: &[1.0] },
            Bare2pState { pairs: &even0.0, j: 0, coeffs: &v0 },
            1,
            &poison,
        ),
        0.0
    );
    assert_eq!(
        reduced_2p_operator(
            cs,
            Bare2pState { pairs: &p_o0[..1], j: 0, coeffs: &[1.0] },
            Bare2pState { pairs: &even0.0, j: 0, coeffs: &v0 },
            1,
            &poison,
        ),
        0.0
    );
    // Equal parity vanishes under odd-parity E1 operator.
    let v1a: Vec<f64> = (0..odd1.0.len()).map(|r| odd1.1[(r, 0)]).collect();
    let v1b: Vec<f64> = (0..odd1.0.len()).map(|r| odd1.1[(r, 1)]).collect();
    assert_eq!(
        reduced_2p_operator(
            cs,
            Bare2pState { pairs: &odd1.0, j: 1, coeffs: &v1a },
            Bare2pState { pairs: &odd1.0, j: 1, coeffs: &v1b },
            1,
            &cs.z_e1,
        ),
        0.0
    );
}

#[test]
fn test_dominant_2p_phase_breaks_exact_ties_by_first_configuration() {
    let Helium { cs, even0, .. } = helium();
    assert!(even0.0.len() >= 2);
    let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;

    let (idx_pos, w_pos) = dominant_2p_index_and_weight(&[inv_sqrt2, -inv_sqrt2]);
    assert_eq!(idx_pos, 0);
    assert!((w_pos - 0.5).abs() < 1e-14);

    // Positive first entry must stay unflipped even when an equal-weight later entry is negative.
    let mut right_keep = vec![0.0; even0.0.len()];
    let mut left_keep = vec![0.0; even0.0.len()];
    right_keep[0] = inv_sqrt2;
    right_keep[1] = -inv_sqrt2;
    left_keep[0] = inv_sqrt2;
    left_keep[1] = -inv_sqrt2;
    fix_dea_root_phase(cs, &even0.0, &mut right_keep, &mut left_keep);
    assert!(right_keep[0] > 0.0 && right_keep[1] < 0.0);
    assert!(left_keep[0] > 0.0 && left_keep[1] < 0.0);

    // Negative first entry must flip both right and left vectors so configuration #0 is positive.
    let mut right_flip = vec![0.0; even0.0.len()];
    let mut left_flip = vec![0.0; even0.0.len()];
    right_flip[0] = -inv_sqrt2;
    right_flip[1] = inv_sqrt2;
    left_flip[0] = -inv_sqrt2;
    left_flip[1] = inv_sqrt2;
    fix_dea_root_phase(cs, &even0.0, &mut right_flip, &mut left_flip);
    assert!(right_flip[0] > 0.0 && right_flip[1] < 0.0);
    assert!(left_flip[0] > 0.0 && left_flip[1] < 0.0);
}

#[test]
fn test_low_n_e1_table_preserves_legacy_method_provenance() {
    let legacy_sr_json = r#"{
        "z": 38,
        "mass_number": 88,
        "config": {
            "r_max": 26.0,
            "n_spans": 36,
            "l_max": 6,
            "n_orb_per_kappa": 12,
            "n_roots_per_sector": 6,
            "dress_rpa": true,
            "rpa_at_transition": false,
            "brueckner_z_norm": true,
            "id_tolerance_cm": 800.0,
            "estimate_spread": false
        },
        "states": [
            {
                "label": "5_1S0",
                "j": 0,
                "parity": 0,
                "root": 0,
                "e_ci_cm": 0.0,
                "e_ref_cm": 0.0,
                "dominant_l": [0, 0],
                "dominant_weight": 0.95
            }
        ],
        "amplitudes": [],
        "basis_spread_rel": null
    }"#;
    let legacy: LowNE1Table = serde_json::from_str(legacy_sr_json).unwrap();
    assert_eq!(legacy.method(), crate::Method::DcbCi);
    assert_eq!(legacy.states[0].g_j, None);

    // Legacy CLI output (`fugu dcb --divalent-e1`) carried `"method": ["dcb_ci"]` and `"rates"`
    // without `"solver_method"`; it must still deserialize cleanly as `DcbCi`.
    let mut legacy_cli: serde_json::Value = serde_json::from_str(legacy_sr_json).unwrap();
    legacy_cli["method"] = serde_json::json!(["dcb_ci"]);
    legacy_cli["rates"] = serde_json::json!([]);
    let from_legacy_cli: LowNE1Table = serde_json::from_value(legacy_cli).unwrap();
    assert_eq!(from_legacy_cli.method(), crate::Method::DcbCi);

    // Current CLI output flattens `LowNE1Table` (`"solver_method"`) and attaches `"method": [...]`.
    let mut dea = legacy.clone();
    dea.method = crate::Method::DeaEomCcsd;
    let mut dea_cli = serde_json::to_value(&dea).unwrap();
    assert_eq!(dea_cli["solver_method"], serde_json::json!("dea_eom_ccsd"));
    dea_cli["method"] = serde_json::json!(["dea_eom_ccsd"]);
    dea_cli["rates"] = serde_json::json!([]);
    let roundtrip: LowNE1Table = serde_json::from_value(dea_cli).unwrap();
    assert_eq!(roundtrip.method(), crate::Method::DeaEomCcsd);
}
