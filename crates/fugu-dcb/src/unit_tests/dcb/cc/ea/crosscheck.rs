//! Migration check of radial matrices against the preceding coupled-tree implementation.
use super::*;
use super::{
    coupled::Overlaps,
    field_products::{projected, sd, FieldProducts},
    ham_products::{EaHProduct, EaHRows},
    products::{Expansion, HExterior},
};
use crate::dcb::{
    all_order::{solve_ccsd_core, CoulombSpace, LccsdConfig},
    cc::sector_2p2h::Sector,
    dirac_fock::{DcbConfig, DiracFockAtom},
};
use std::sync::Arc;

fn dense(n: usize, seed: f64) -> Vec<f64> {
    (0..n)
        .map(|i| {
            let t = (i + 1) as f64 * seed;
            (t.sin() + (1.7 * t).cos()) / (n as f64).sqrt()
        })
        .collect()
}

fn part(v: &[f64], ns: usize, order: usize) -> Vec<f64> {
    v.iter().enumerate().map(|(i, &v)| if (i >= ns) == (order == 1) { v } else { 0. }).collect()
}

fn compare(label: &str, got: &[f64], want: &[f64], largest: &mut f64) -> f64 {
    assert_eq!(got.len(), want.len(), "{label}");
    let scale = want.iter().copied().map(f64::abs).fold(0., f64::max);
    let error = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0., f64::max);
    assert!(
        error <= 2e-12 * (1. + scale),
        "{label}: error={error:.4e} maximum reference={scale:.4e}"
    );
    *largest = largest.max(error);
    scale
}

#[test]
fn test_outer_core_na_dense_exterior_products() {
    let mut cfg = DcbConfig::coulomb_only(11, Some(23), 1);
    cfg.n_spans = 20;
    cfg.r_max = 30.;
    cfg.l_max = 1;
    let df = DiracFockAtom::solve(cfg);
    assert!(df.scf_converged);
    let model = LccsdConfig {
        breit_mode: Default::default(),
        l_max: 1,
        n_virt_per_kappa: 1,
        k_max: 2,
        kernel_rank_tol: 1e-13,
        max_iters: 160,
        tol: 1e-11,
        mixing: 0.55,
        core_min_energy_au: Some(-8.0),
        ..Default::default()
    };
    let cs = CoulombSpace::build(&df, &model);
    let cc = solve_ccsd_core(&cs, &model);
    let g = EaHamiltonian::new(&cs, &cc, -1).unwrap();
    let (even, odd) = (Sector::build(g.hbar.clone(), 0, 0), Sector::build(g.hbar.clone(), 1, 1));
    let h = HExterior::new(&g.hbar);
    let hrows = Arc::new(EaHRows::new(&g.hbar));
    let left = dense(g.dimension(), 0.83);
    let right = dense(g.dimension(), 2.37);
    let x = dense(odd.basis.diagonal.len(), 0.613);
    let y = dense(odd.basis.diagonal.len(), 1.157);
    let ey = Expansion::core(&odd, &y);
    let l = Expansion::ea(&g, &left);
    let ht = l.h_tail(&g.hbar);
    let mut angles = Overlaps::default();
    let mut largest = [0.; 6];
    let mut min_signal = f64::MAX;
    compare(
        "SD X1Y1",
        &sd(&even, &odd, &x, &y),
        &Expansion::core(&odd, &x).product(&ey, 0, 4..=4).sd(&even),
        &mut largest[0],
    );
    // Each right-hand rank is used separately, isolating the 4p3h
    // gradient and H drive from the 3p2h contributions.
    for kr in 0..2 {
        let rv = part(&right, g.singles.len(), kr);
        let r = Expansion::ea(&g, &rv);
        compare(
            "H gradient",
            &EaHProduct::with_rows(&g, &even, &g, &rv, hrows.clone()).gradient(&left),
            &ht.gradient(&even, &r),
            &mut largest[1],
        );
        for kw in [1, -2] {
            let w = g.with_symmetry(kw).unwrap();
            let jw = 2 * kw.abs() - 1;
            let bases = Expansion::basis_ea(&w);
            let left_tails = bases.iter().map(|b| h.apply(b)).collect::<Vec<_>>();
            let dt = l.d_tail(&g.hbar, jw, &cs.z_e1);
            let field = FieldProducts::new(&g, &left, &w, &odd, &rv);
            let drive = EaHProduct::with_rows(&w, &odd, &g, &rv, hrows.clone()).into_drive();
            let reverse = EaHProduct::with_rows(&g, &odd, &w, &[], hrows.clone()).into_ket(&left);
            for kx in 0..2 {
                let xv = part(&x, odd.basis.singles.len(), kx);
                let ex = Expansion::core(&odd, &xv);
                let p = ex.product(&r, jw, 3..=3);
                let q = ex.product(&r, jw, 5..=7);
                let pcols = bases.iter().map(|b| b.contract(&p, &mut angles)).collect::<Vec<_>>();
                compare("P_EA X R", &projected(&w, &odd, &xv, &g, &rv), &pcols, &mut largest[0]);
                let hcols =
                    left_tails.iter().map(|b| b.contract(&q, &mut angles)).collect::<Vec<_>>();
                let hs = compare("H Q(X R)", &drive.apply(&xv), &hcols, &mut largest[2]);
                let hrev = bases
                    .iter()
                    .map(|e| ht.contract(&ex.product(e, 1, 5..=7), &mut angles))
                    .collect::<Vec<_>>();
                compare("H Q(X u)", &reverse.apply(&xv), &hrev, &mut largest[3]);
                let ds = compare(
                    "exterior D",
                    &[field.dipole(&xv)],
                    &[dt.contract(&q, &mut angles)],
                    &mut largest[4],
                );
                let ms = compare(
                    "H Y Q(X R)",
                    &[field.mixed(&xv, &y)],
                    &[ht.contract(&ey.product(&q, 1, 7..=7), &mut angles)],
                    &mut largest[5],
                );
                if kr + kx == 1 {
                    min_signal = min_signal.min(ds).min(ms);
                }
                if kr + kx > 0 {
                    min_signal = min_signal.min(hs);
                }
            }
        }
    }
    assert!(min_signal > 1e-12, "weak branch signal {min_signal}");
    eprintln!("Outer-core Na dense products: max errors [projection, gradient, H drive, H ket, D, H mixed] = {:?}; min nonzero D/H/mixed branch = {min_signal:.3e}",largest.map(|e|format!("{e:.3e}")));
}

#[test]
fn test_outer_core_na_rank_two_quadruples_gradient() {
    let mut cfg = DcbConfig::coulomb_only(11, Some(23), 1);
    cfg.n_spans = 20;
    cfg.r_max = 30.;
    cfg.l_max = 1;
    let df = DiracFockAtom::solve(cfg);
    let model = LccsdConfig {
        l_max: 1,
        n_virt_per_kappa: 1,
        k_max: 2,
        core_min_energy_au: Some(-2.5),
        ..Default::default()
    };
    let cs = CoulombSpace::build(&df, &model);
    let cc = solve_ccsd_core(&cs, &model);
    let valence = EaHamiltonian::new(&cs, &cc, -2).unwrap();
    let rank_two = Sector::build(valence.hbar.clone(), 2, 0);
    let left = part(&dense(valence.dimension(), 0.83), valence.singles.len(), 1);
    let right = part(&dense(valence.dimension(), 2.37), valence.singles.len(), 1);
    let gradient = EaHProduct::new(&valence, &rank_two, &valence, &right).gradient(&left);
    let tail = Expansion::ea(&valence, &left).h_tail(&valence.hbar);
    let expected = tail.gradient(&rank_two, &Expansion::ea(&valence, &right));
    let error = gradient.iter().zip(&expected).map(|(g, e)| (g - e).abs()).fold(0., f64::max);
    eprintln!("4p3h rank 2 gradient error={error:.3e}");
    assert!(expected.iter().any(|g| g.abs() > 1e-8));
    assert!(error < 1e-13);
}
