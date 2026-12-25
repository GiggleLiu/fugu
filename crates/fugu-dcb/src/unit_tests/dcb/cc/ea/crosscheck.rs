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

#[test]
fn test_replace_matches_panels_all_orientations() {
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
    let bra = EaHamiltonian::new(&cs, &cc, -1).unwrap();
    let hrows = Arc::new(EaHRows::new(&bra.hbar));
    for (k, par, ket_kap) in [(0, 0, -1), (1, 0, -1), (1, 1, 1), (1, 1, -2), (2, 0, -2), (2, 1, -2)]
    {
        let ket = EaHamiltonian::new(&cs, &cc, ket_kap).unwrap();
        let sec = Sector::build(bra.hbar.clone(), k, par);
        let prod = EaHProduct::with_rows(&bra, &sec, &ket, &[], hrows.clone());
        let left = dense(bra.dimension(), 0.71);
        let right = dense(ket.dimension(), 1.93);
        let field = dense(sec.basis.diagonal.len(), 0.57);
        let ones_l = vec![1.0; bra.dimension()];
        let ones_f = vec![1.0; sec.basis.diagonal.len()];
        let prod_fixed = EaHProduct::with_rows(&bra, &sec, &ket, &right, hrows.clone());
        for is_vh in [false, true] {
            for field_order in [0usize, 1] {
                let kind = if is_vh { "vh" } else { "vp" };
                // LEFT (fixed right)
                let got_l = prod_fixed.vector_replace_only(&ones_l, &field, 0, is_vh, field_order);
                let want_l =
                    prod_fixed.vector_panels_replace_only(&ones_l, &field, 0, is_vh, field_order);
                let sl = compare_max(&got_l, &want_l);
                // FIELD (fixed right)
                let got_f = prod_fixed.vector_replace_only(&left, &ones_f, 1, is_vh, field_order);
                let want_f =
                    prod_fixed.vector_panels_replace_only(&left, &ones_f, 1, is_vh, field_order);
                let sf = compare_max(&got_f, &want_f);
                // RIGHT (free right)
                let got_r = prod.vector_replace_only(&left, &field, 2, is_vh, field_order);
                let want_r = prod.vector_panels_replace_only(&left, &field, 2, is_vh, field_order);
                let sr = compare_max(&got_r, &want_r);
                eprintln!(
                    "k={k} par={par} {kind} f={field_order}: L=({:.2e}/{:.2e}) F=({:.2e}/{:.2e}) R=({:.2e}/{:.2e})",
                    sl.0, sl.1, sf.0, sf.1, sr.0, sr.1
                );
            }
        }
    }
    let mut bad = 0usize;
    for (k, par, ket_kap) in [(0, 0, -1), (1, 0, -1), (1, 1, 1), (1, 1, -2), (2, 0, -2), (2, 1, -2)]
    {
        let ket = EaHamiltonian::new(&cs, &cc, ket_kap).unwrap();
        let sec = Sector::build(bra.hbar.clone(), k, par);
        let prod = EaHProduct::with_rows(&bra, &sec, &ket, &[], hrows.clone());
        let left = dense(bra.dimension(), 0.71);
        let right = dense(ket.dimension(), 1.93);
        let field = dense(sec.basis.diagonal.len(), 0.57);
        let ones_l = vec![1.0; bra.dimension()];
        let ones_f = vec![1.0; sec.basis.diagonal.len()];
        let prod_fixed = EaHProduct::with_rows(&bra, &sec, &ket, &right, hrows.clone());
        for is_vh in [false, true] {
            for field_order in [0usize, 1] {
                for (name, got, want) in [
                    (
                        "LEFT",
                        prod_fixed.vector_replace_only(&ones_l, &field, 0, is_vh, field_order),
                        prod_fixed.vector_panels_replace_only(
                            &ones_l,
                            &field,
                            0,
                            is_vh,
                            field_order,
                        ),
                    ),
                    (
                        "FIELD",
                        prod_fixed.vector_replace_only(&left, &ones_f, 1, is_vh, field_order),
                        prod_fixed.vector_panels_replace_only(
                            &left,
                            &ones_f,
                            1,
                            is_vh,
                            field_order,
                        ),
                    ),
                    (
                        "RIGHT",
                        prod.vector_replace_only(&left, &field, 2, is_vh, field_order),
                        prod.vector_panels_replace_only(&left, &field, 2, is_vh, field_order),
                    ),
                ] {
                    let (e, s) = compare_max(&got, &want);
                    if e > 2e-12 * (1.0 + s) {
                        bad += 1;
                        eprintln!(
                            "FAIL k={k} par={par} {} f={field_order} {name}: err={e:.3e} scale={s:.3e}",
                            if is_vh { "vh" } else { "vp" }
                        );
                    }
                }
            }
        }
    }
    assert_eq!(bad, 0, "{bad} replace/panels checks failed");
}

fn compare_max(got: &[f64], want: &[f64]) -> (f64, f64) {
    let scale = want.iter().copied().map(f64::abs).fold(0., f64::max);
    let err = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0., f64::max);
    (err, scale)
}
