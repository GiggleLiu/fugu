//! Nonstationary amplitudes probe the exchange contractions with order-one
//! coefficients, independently of the small size of the physical CC correction.

use super::*;
use crate::dcb::all_order::{solve_ccsd_core, CoulombSpace, LccsdConfig};
use crate::dcb::dirac_fock::{DcbConfig, DiracFockAtom};
use crate::dcb::slater_oracle::{apply, dot, exponential, Oracle, State, Term};

#[test]
fn test_mixed_curvature_matches_unprojected_exterior_products() {
    let mut cfg = DcbConfig::coulomb_only(12, Some(24), 0);
    cfg.l_max = 1;
    cfg.n_spans = 20;
    cfg.r_max = 30.;
    let df = DiracFockAtom::solve(cfg);
    let orbital = |l| df.core_orbitals.iter().find(|o| o.n == 2 && o.l == l).unwrap().energy_au;
    let config = LccsdConfig {
        breit_mode: Default::default(),
        l_max: 1,
        n_virt_per_kappa: 1,
        k_max: 2,
        kernel_rank_tol: 1e-13,
        max_iters: 250,
        tol: 1e-14,
        mixing: 0.6,
        core_min_energy_au: Some(0.5 * (orbital(0) + orbital(1))),
        ..Default::default()
    };
    let cs = CoulombSpace::build(&df, &config);
    let cc = solve_ccsd_core(&cs, &config);
    let o = Oracle::new(&cs, &cc);
    let even = EeSector::new(&cs, &cc, 0, 0).unwrap();
    let odd = even.with_symmetry(1, 1).unwrap();
    let e = determinants(&cs, &o, 0, 0, 2);
    let f = determinants(&cs, &o, 0, 1, 2);
    let rotate_e = angular_matrix(&o, &even, &e);
    let rotate_f = angular_matrix(&o, &odd, &f);
    let direction = |n: usize, s: f64| {
        let v: Vec<_> = (0..n).map(|i| ((i + 1) as f64 * s).cos()).collect();
        let norm = inner(&v, &v).sqrt();
        v.into_iter().map(|a| a / norm).collect::<Vec<_>>()
    };
    let l = direction(even.dimension(), 0.733);
    let x = direction(odd.dimension(), 1.213);
    let y = direction(odd.dimension(), 2.047);
    let terms = |coupled: &[f64]| {
        let v = mul_vec(&rotate_f, coupled);
        f.iter()
            .zip(v)
            .map(|(&d, c)| {
                let holes: Vec<_> = o.core.iter().copied().filter(|&i| d & (1 << i) == 0).collect();
                let particles: Vec<_> =
                    o.virtuals.iter().copied().filter(|&i| d & (1 << i) != 0).collect();
                let op = match (holes.as_slice(), particles.as_slice()) {
                    ([i], [a]) => Term::One(*a, *i),
                    ([i, j], [a, b]) => Term::Two(*a, *b, *i, *j),
                    _ => unreachable!(),
                };
                (op, op.apply(o.reference).unwrap().1 * c)
            })
            .collect::<Vec<_>>()
    };
    use super::super::curvature as cc_curvature;
    // The fused imaginary response must include both diagonal products
    // without introducing either cross term, including for sparse vectors.
    for (u, v) in [(&x[..], &y[..]), (&x[..], &vec![0.; y.len()][..])] {
        let square = |a| cc_curvature::correction(&even.inner, &odd.inner, &l, a, a).unwrap();
        let fused = cc_curvature::correction_with_cache(
            &even.inner,
            &odd.inner,
            &l,
            [u, v],
            cc_curvature::Product::SumOfSquares,
            None,
        )
        .unwrap();
        close(fused, square(u) + square(v), 1e-12, "fused curvature");
    }
    let xy = apply(&terms(&x), &apply(&terms(&y), &State::from([(o.reference, 1.)])));
    let lbra = mul_vec(&rotate_e, &l);
    for rank in [3, 4] {
        let ket: State = xy
            .iter()
            .filter(|(d, _)| (o.reference & !**d).count_ones() == rank)
            .map(|(&d, &v)| (d, v))
            .collect();
        let dressed = exponential(&o.cluster, &ket, o.reference, 4);
        let want = e
            .iter()
            .zip(&lbra)
            .map(|(&det, w)| w * dot(&o.dressed_bra(det), &dressed))
            .sum::<f64>();
        let mut d = x.clone();
        let mut q = y.clone();
        d[..odd.inner.basis.singles.len()].fill(0.);
        q[..odd.inner.basis.singles.len()].fill(0.);
        let calc = |x: &[f64], y: &[f64]| {
            super::super::curvature::correction(&even.inner, &odd.inner, &l, x, y).unwrap()
        };
        let quad = calc(&d, &q);
        let got = if rank == 4 { quad } else { calc(&x, &y) - quad };
        assert!((got - want).abs() < 1e-12, "rank {rank} radial {got:e}, determinant {want:e}");
    }
}
