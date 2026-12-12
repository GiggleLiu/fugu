use super::rel_err;
use fugu::numerov::radial_e2_rydberg;
use fugu::{exact_hydrogen_e2_fedvr, load_atom, AlkaliAtom};

#[test]
fn test_hydrogenic_rydberg_quadrupole_analytic_integral() {
    // Exact hydrogenic same-n quadrupole integral:
    //   <n, l=0 | r^2 | n, l=2> = (5/2) * n^2 * sqrt((n^2 - 1) * (n^2 - 4))
    for n in [20usize, 50usize] {
        let nf = n as f64;
        let exact = 2.5 * nf * nf * ((nf * nf - 1.0) * (nf * nf - 4.0)).sqrt();
        let num = radial_e2_rydberg(nf, 0, nf, 2, 0.0).abs();
        let err = (num - exact).abs() / exact;
        assert!(
            err < 1.0e-4,
            "hydrogenic <{n}s|r^2|{n}d> Numerov={num:.6} vs exact={exact:.6} (rel_err={err:.2e})"
        );
    }
}

#[test]
fn test_hydrogen_quadrupole_and_forbidden_transitions() {
    let h = AlkaliAtom::new(load_atom("1H").unwrap()).unwrap();
    // 2. Exact cutoff-free FE-DVR hydrogenic E2 <1s|r^2|3d> = 81*sqrt(30)/256 to < 1e-6
    let (rad_1s3d, red_1s3d) = exact_hydrogen_e2_fedvr(1, 0, 0.5, 3, 2, 2.5);
    let exact_1s3d = 81.0 * 30.0_f64.sqrt() / 256.0;
    assert!(
        rel_err(rad_1s3d.abs(), exact_1s3d) < 1.0e-6,
        "FE-DVR 1H <1s|r^2|3d>={:.9} vs exact={:.9}",
        rad_1s3d.abs(),
        exact_1s3d
    );
    assert!(red_1s3d.abs() > 0.0);
    // Selection-rule negative controls
    assert_eq!(exact_hydrogen_e2_fedvr(1, 0, 0.5, 2, 1, 1.5).1, 0.0); // parity forbidden
    assert_eq!(h.reduced_e2(1, 0, 0.5, 2, 0, 0.5), 0.0); // J=1/2 -> J=1/2 forbidden
}
