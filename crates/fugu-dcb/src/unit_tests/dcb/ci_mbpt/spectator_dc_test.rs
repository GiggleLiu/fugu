//! Static Schur counterterm with multiple pair parents and mixed Q-space propagators.

use super::*;
use crate::dcb::{dirac_fock::DcbConfig, sigma_inf::SigmaInfConfig};

/// Magnetic overlap of the ordered CI state with [a†_b ã_v]₁₀ acting on (v²)₀.
fn valence_ph_overlap(v: &CiValenceOrbital, b: &CiValenceOrbital, v_first: bool) -> f64 {
    let jm = (2.0 * v.j.min(b.j)) as i32;
    let mut overlap = 0.0;
    for m2 in (-jm..=jm).step_by(2) {
        let m = f64::from(m2) * 0.5;
        let pair = 2.0_f64.sqrt() * clebsch_gordan(v.j, m, v.j, -m, 0.0, 0.0);
        let excitation = phase_f(v.j - m) * clebsch_gordan(b.j, m, v.j, -m, 1.0, 0.0);
        let bra = if v_first {
            -clebsch_gordan(v.j, -m, b.j, m, 1.0, 0.0)
        } else {
            clebsch_gordan(b.j, m, v.j, -m, 1.0, 0.0)
        };
        overlap += bra * excitation * pair;
    }
    overlap
}

fn resolvent(h: &Mat<f64>, b: &Mat<f64>, np: usize, e0: f64, sign: f64) -> Mat<f64> {
    let nq = h.nrows() - np;
    let qq = Mat::from_fn(nq, nq, |i, j| {
        h[(np + i, np + j)] + sign * b[(np + i, np + j)] - if i == j { e0 } else { 0.0 }
    });
    let (e, u) = crate::linalg::symmetric_eigen(&qq);
    assert!(e.iter().all(|&x| x.abs() > 1.0e-6));
    Mat::from_fn(nq, nq, |i, j| (0..nq).map(|k| u[(i, k)] * u[(j, k)] / e[k]).sum())
}

#[test]
fn test_mg24_correlated_pair_static_schur_counterterm() {
    let mut grid = DcbConfig::coulomb_only(12, Some(24), 2);
    grid.r_max = 22.0;
    grid.n_spans = 24;
    grid.order_k = 7;
    grid.n_gauss = 8;
    grid.l_max = 2;
    let df = DiracFockAtom::solve(grid);
    let eng = SigmaInfEngine::build(
        &df,
        SigmaInfConfig {
            l_max: 2,
            n_virt_per_kappa: 5,
            n_omega: 6,
            extrapolate_l_max: false,
            ..SigmaInfConfig::default()
        },
    );
    let ci = DivalentCiSpace::build(
        &df,
        &eng,
        None,
        DivalentCiConfig {
            l_ci: 1,
            n_orb_per_kappa: 2,
            include_sigma1: true,
            include_sigma2: false,
            include_l_extrap_sigma1: false,
            ..DivalentCiConfig::default()
        },
    );
    let ws = OpenCoreWorkspace::build(&df, &eng, &ci, &[(2, 0), (2, 1)], None).unwrap();
    let e0 = ci.solve_sector(0, 0).energies_au[0];
    let parents = [-1, 1, -2].map(|kap| ci.target_orbital(kap).unwrap().id);
    let (rows, q, h, b) = assemble_sector_1o_open_core_ab(&eng, &ci, &ws, &parents, None);
    let (_, _, h_dc, b_dc) = assemble_sector_1o_open_core_ab(&eng, &ci, &ws, &parents, Some(e0));
    let np = rows.len();
    for i in 0..h.nrows() {
        for j in 0..h.ncols() {
            assert_eq!(b[(i, j)], b_dc[(i, j)]);
            if i >= np || j >= np {
                assert_eq!(h[(i, j)], h_dc[(i, j)]);
            }
        }
    }
    let plus = resolvent(&h, &b, np, e0, 1.0);
    let minus = resolvent(&h, &b, np, e0, -1.0);
    let direct = Mat::from_fn(np, q.len(), |i, k| {
        let v = q[k].spec_pair_orb_id;
        let (a, b) = rows[i];
        let active = if a == v {
            b
        } else if b == v {
            a
        } else {
            return 0.0;
        };
        let c = ws.ocf.core_loc_by_cs[&q[k].core_cs_idx];
        let dot = OpenCoreCoulombFactors::dot_opt(
            ws.ocf.b_vv(1, active, v),
            ws.ocf.b_vc(1, q[k].p_ci_idx, c),
        );
        (2.0 / 3.0) * valence_ph_overlap(&ci.orbs[v], &ci.orbs[active], a == v) * dot
    });
    let mut max_err = 0.0_f64;
    let mut mixed_parent_response = 0.0_f64;
    let mut offdiag_scalar = 0.0_f64;
    for (i, &(ai, bi)) in rows.iter().enumerate() {
        for (j, &(aj, bj)) in rows.iter().enumerate() {
            let mut expected = 0.0;
            let mut mixed = 0.0;
            let mut scalar = 0.0;
            for (k, qk) in q.iter().enumerate() {
                let hk = h[(i, np + k)];
                let bk = b[(i, np + k)];
                for (l, ql) in q.iter().enumerate() {
                    let hl = h[(j, np + l)];
                    let bl = b[(j, np + l)];
                    let dd = direct[(i, k)] * plus[(k, l)] * direct[(j, l)];
                    expected += (hk + bk) * plus[(k, l)] * (hl + bl)
                        + (hk - bk) * minus[(k, l)] * (hl - bl)
                        - dd;
                    if qk.spec_pair_orb_id != ql.spec_pair_orb_id {
                        mixed += dd;
                    } else {
                        let v = qk.spec_pair_orb_id;
                        let act_i = if ai == v { bi } else { ai };
                        let act_j = if aj == v { bj } else { aj };
                        if ci.orbs[act_i].kappa == ci.orbs[act_j].kappa {
                            scalar += 3.0 / (2.0 * ci.orbs[act_i].j + 1.0) * dd;
                        }
                    }
                }
            }
            let err = ((h_dc[(i, j)] - h[(i, j)]) - 0.5 * (expected + scalar)).abs();
            max_err = max_err.max(err);
            if i == j && parents.contains(&ai) && parents.contains(&bi) {
                mixed_parent_response = mixed_parent_response.max(mixed.abs());
            } else if i != j {
                offdiag_scalar = offdiag_scalar.max(scalar.abs());
            }
        }
    }
    eprintln!("[24Mg static Schur] max error={max_err:.2e} Ha, mixed-parent direct={mixed_parent_response:.2e}, off-diagonal scalar={offdiag_scalar:.2e}");
    assert!(max_err < 1.0e-11);
    assert!(mixed_parent_response > 1.0e-10);
    assert!(offdiag_scalar > 1.0e-10);
}
