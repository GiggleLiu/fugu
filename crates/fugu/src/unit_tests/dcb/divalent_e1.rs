use super::*;
use crate::angular::{clebsch_gordan, wigner3j};
use crate::dcb::ci_mbpt::{
    build_two_elec_dipole_vec_4c, CiSectorSolution, CiValenceOrbital, DivalentCiConfig,
    DivalentCiSpace,
};
use crate::dcb::dirac_fock::{DcbConfig, DiracFockAtom};
use crate::dcb::rpa4c::Rpa4cSolution;
use crate::dcb::sigma_inf::{SigmaInfConfig, SigmaInfEngine};
use colmat::Mat;
use std::sync::OnceLock;

struct Helium {
    ci: DivalentCiSpace,
    d1: Mat<f64>,
    even0: CiSectorSolution,
    odd1: CiSectorSolution,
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
        let eng = SigmaInfEngine::build(
            &df,
            SigmaInfConfig {
                l_max: 2,
                n_virt_per_kappa: 2,
                n_omega: 4,
                include_screening: false,
                include_hole_particle: false,
                include_exchange_screening: false,
                extrapolate_l_max: false,
                ..Default::default()
            },
        );
        let ci = DivalentCiSpace::build(
            &df,
            &eng,
            None,
            DivalentCiConfig {
                l_ci: 2,
                n_orb_per_kappa: 2,
                include_sigma1: false,
                include_sigma2: false,
                include_l_extrap_sigma1: false,
                ..Default::default()
            },
        );
        let spinors = ci.brueckner_spinors(&df);
        let bare = Rpa4cSolution::solve(&df, 1, 0.0);
        assert!(df.core_orbitals.is_empty() && bare.channels.is_empty());
        let d1 = Mat::from_fn(spinors.len(), spinors.len(), |a, b| {
            bare.reduced_matrix_element(&df, &spinors[a], &spinors[b])
        });
        let even0 = ci.solve_sector(0, 0);
        let odd1 = ci.solve_sector(1, 1);
        Helium { ci, d1, even0, odd1 }
    })
}

#[test]
fn test_dominant_csf_fixes_arbitrary_column_sign() {
    for sign in [1.0, -1.0] {
        let mut sector = CiSectorSolution {
            j_tot: 0,
            parity: 0,
            csfs: vec![(0, 0), (1, 1)],
            energies_au: vec![0.0],
            eigvecs: Mat::from_fn(2, 1, |i, _| sign * [0.6, -0.8][i]),
        };
        let (a, b, w) = super::fix_root_phase(&mut sector, 0);
        assert_eq!((a, b), (1, 1));
        assert_eq!(w, 0.8_f64.powi(2));
        assert_eq!(sector.eigvecs[(0, 0)], -0.6);
        assert_eq!(sector.eigvecs[(1, 0)], 0.8);
    }
}

#[test]
fn test_identification_rejects_ambiguous_and_duplicate_roots() {
    use super::LowNState;
    // Synthetic sector energies isolate the distance and collision rules.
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
        })
        .collect();
    let levels = [("6_3S1".to_owned(), 112.0)].into();
    let err = super::identify(&mut roots.clone(), &levels, 800.0).unwrap_err();
    assert!(err.contains("ambiguous"), "{err}");
    let levels = [("6_3S1".to_owned(), 100.0), ("7_3S1".to_owned(), 102.0)].into();
    let err = super::identify(&mut roots.clone(), &levels, 800.0).unwrap_err();
    assert!(err.contains("7_3S1") && err.contains("6_3S1"), "{err}");
}

#[test]
fn test_matches_existing_j0_to_j1_routine() {
    let Helium { ci, d1, even0, odd1 } = helium();
    let mut max_error = 0.0_f64;
    for i in 0..3 {
        let dipoles = build_two_elec_dipole_vec_4c(
            &ci.orbs,
            &odd1.csfs,
            &even0.csfs,
            &even0.eigvecs.col(i).to_owned(),
            d1,
        );
        for f in 0..5 {
            let reference = crate::linalg::dot(odd1.eigvecs.col(f), dipoles.as_ref());
            let actual = reduced_e1_between(&ci.orbs, odd1, f, even0, i, d1);
            let err = (actual - reference).abs();
            assert!(err < 1e-12, "roots {f} <- {i}: {actual} vs {reference}");
            max_error = max_error.max(err);
        }
    }
    eprintln!("He 0+ -> 1-, 15 signed root amplitudes: max error {max_error:.3e}");
}

fn pure_csf(j_tot: usize, parity: usize, pair: (usize, usize)) -> CiSectorSolution {
    CiSectorSolution {
        j_tot,
        parity,
        csfs: vec![pair],
        eigvecs: Mat::identity(1, 1),
        energies_au: vec![0.0],
    }
}

// A normalized determinant has its spin-orbitals in ascending order.
type Expansion = Vec<([usize; 2], f64)>;

fn expand_csf(
    orbs: &[CiValenceOrbital],
    starts: &[usize],
    (a, b): (usize, usize),
    j: usize,
    m: f64,
) -> Expansion {
    let (ja, jb) = (orbs[a].j, orbs[b].j);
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
        // a†(p) a†(q) |vac>: inserting p after q in canonical order gives a minus sign.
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
            // Slater-Condon one-body rule: removing different slots in the
            // two ordered determinants contributes a relative minus sign.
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
    let Helium { ci, d1, .. } = helium();
    let mut starts = Vec::new();
    let mut spin = Vec::new();
    for (a, o) in ci.orbs.iter().enumerate() {
        starts.push(spin.len());
        spin.extend((0..=(2.0 * o.j) as usize).map(|t| (a, t as f64 - o.j)));
    }
    let d0 = Mat::from_fn(spin.len(), spin.len(), |p, q| {
        let ((a, ma), (b, mb)) = (spin[p], spin[q]);
        if ma == mb {
            we_q0(ci.orbs[a].j, ci.orbs[b].j, ma) * d1[(a, b)]
        } else {
            0.0
        }
    });
    let mut checked = 0;
    let mut max_error = 0.0_f64;
    for (je, jo) in [(1, 0), (1, 1), (1, 2), (2, 1), (2, 2)] {
        let m = je.min(jo) as f64;
        let states = |j, parity| {
            ci.enumerate_csfs(j, parity)
                .into_iter()
                .map(|pair| (pure_csf(j, parity, pair), expand_csf(&ci.orbs, &starts, pair, j, m)))
                .collect::<Vec<_>>()
        };
        let even = states(je, 0);
        let odd = states(jo, 1);
        let we = we_q0(je as f64, jo as f64, m);
        let we_rev = we_q0(jo as f64, je as f64, m);
        assert!(we != 0.0 && we_rev != 0.0);
        let mut nonzero = 0;
        for (se, bra) in &even {
            let (a, b) = se.csfs[0];
            for (so, ket) in &odd {
                let (c, d) = so.csfs[0];
                // Disjoint radial pairs have no common spin-orbital spectator.
                let component = if [c, d].contains(&a) || [c, d].contains(&b) {
                    determinant_dipole(bra, ket, &d0)
                } else {
                    0.0
                };
                let forward = reduced_e1_between(&ci.orbs, se, 0, so, 0, d1);
                let reverse = reduced_e1_between(&ci.orbs, so, 0, se, 0, d1);
                // d_0 is real and Hermitian, so the same component reduces
                // with a different total-J coefficient in the reverse direction.
                let err = (forward - component / we).abs();
                let rev_err = (reverse - component / we_rev).abs();
                assert!(
                    err < 1e-11 && rev_err < 1e-11,
                    "J={je}+ ({a},{b}) <-> J={jo}- ({c},{d}): errors {err:e}, {rev_err:e}"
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
    let Helium { ci, d1, even0, odd1 } = helium();
    let mut max_error = 0.0_f64;
    let mut largest = 0.0_f64;
    for i in 0..3 {
        for f in 0..5 {
            let forward = reduced_e1_between(&ci.orbs, odd1, f, even0, i, d1);
            let reverse = reduced_e1_between(&ci.orbs, even0, i, odd1, f, d1);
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
    let Helium { ci, d1, even0, odd1 } = helium();
    let odd = |j| pure_csf(j, 1, ci.enumerate_csfs(j, 1)[0]);
    let forbidden = |op: &Mat<f64>| {
        [
            reduced_e1_between(&ci.orbs, odd1, 0, odd1, 1, op), // equal parity only
            reduced_e1_between(&ci.orbs, &odd(2), 0, even0, 0, op), // |Jf - Ji| > 1 only
            reduced_e1_between(&ci.orbs, &odd(0), 0, even0, 0, op), // 0 <-> 0 only
        ]
    };
    assert_eq!(forbidden(d1), [0.0; 3]);
    // Angular selection alone fixes all three zeros, even if no usable
    // radial integrals are available. A leaked contraction propagates NaN.
    let poison = Mat::from_fn(d1.nrows(), d1.ncols(), |_, _| f64::NAN);
    assert_eq!(forbidden(&poison), [0.0; 3]);
}
