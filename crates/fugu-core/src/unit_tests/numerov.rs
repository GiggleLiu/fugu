use super::*;
#[test]
fn test_hydrogen_1s_threshold_bound_free_dipole_matches_exact_stobbe() {
    // Exact analytical hydrogen 1s -> E=0, p radial dipole squared: 2^8 / e^4 = 4.68879969...
    let exact = 256.0 / std::f64::consts::E.powi(4);
    let got = bound_free_radial_dipole_sq(1.0, 0, 0.0, 1.0e-5, 1.0, 1.0e-5, 1, 0.0);
    let rel = (got - exact).abs() / exact;
    assert!(
        rel < 1.5e-3,
        "H 1s->ep threshold dipole^2 mismatch: got={got:.6}, exact={exact:.6}, rel={rel:.4e}"
    );
}

#[test]
fn test_chawla_o6_numerov_matches_exact_hydrogen_e1_to_n150() {
    // Exact 250-digit analytical Gordon formula targets up to n=150 (including cancelled 150D->120F).
    let cases: [(f64, usize, f64, usize, f64); 9] = [
        (1.0, 0, 2.0, 1, 1.290_266_201_959_863_4),
        (5.0, 0, 6.0, 1, 12.213_854_774_553_93),
        (20.0, 1, 22.0, 2, 56.734_451_574_967_444),
        (50.0, 0, 50.0, 1, 3_749.249_924_984_996),
        (50.0, 1, 52.0, 2, 309.140_921_639_063_9),
        (100.0, 0, 101.0, 1, 3_328.267_986_793_752_2),
        (100.0, 2, 100.0, 3, 14_993.248_480_566_177),
        (150.0, 0, 150.0, 1, 33_749.249_991_666_48),
        (150.0, 2, 120.0, 3, 22.782_406_939_009_984),
    ];
    let mut cache = RydbergRadialCache::new(0.0, 1.0);
    for &(n1, l1, n2, l2, exact) in &cases {
        let direct = radial_e1_rydberg_znet(n1, l1, n2, l2, 0.0, 1.0).abs();
        let cached = cache.radial_rk(n1, l1, n2, l2, 1).abs();
        let rel = (direct - exact).abs() / exact;
        assert!(
            rel < 5.0e-11,
            "H ({n1},{l1})->({n2},{l2}) E1 rel_err={rel:.3e} (got={direct:.12}, exact={exact:.12})"
        );
        assert!(
            (direct - cached).abs() / exact < 1.0e-14,
            "RydbergRadialCache mismatch on ({n1},{l1})->({n2},{l2}): direct={direct:.12}, cached={cached:.12}"
        );
    }
}

#[test]
fn test_bound_free_radial_dipole_signed_matches_squared_and_phase_flip() {
    let signed = bound_free_radial_dipole(1.0, 0, 0.0, 1.0e-5, 1.0, 0.125, 1, 0.25);
    let sq = bound_free_radial_dipole_sq(1.0, 0, 0.0, 1.0e-5, 1.0, 0.125, 1, 0.25);
    assert_eq!((signed * signed).to_bits(), sq.to_bits());
    assert!(signed.abs() > 0.1);

    // Shifting continuum phase by +pi negates sin(phi_coul + pi * delta_p) identically.
    let flipped = bound_free_radial_dipole(1.0, 0, 0.0, 1.0e-5, 1.0, 0.125, 1, 1.25);
    assert!(
        (flipped + signed).abs() <= 1.0e-12 * signed.abs(),
        "expected pi phase shift to negate dipole: signed={signed:.12}, flipped={flipped:.12}"
    );
}
