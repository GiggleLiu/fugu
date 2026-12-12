use super::rel_err;
use fugu::{load_atom, AlkaliAtom, TweezerBeam};

#[test]
fn test_ponderomotive_tweezer_finite_waist_response() {
    let rb = AlkaliAtom::new(load_atom("87Rb").unwrap()).unwrap();

    // 1. Large-waist limit w0 = 1000 um converges to Patenotte point-dipole polarizability within 0.01%
    let tw_inf = rb.ponderomotive_polarizability(
        70,
        0,
        0.5,
        0.5,
        1064.0,
        1000.0,
        TweezerBeam::Gaussian,
        None,
    );
    assert!(
        rel_err(tw_inf.alpha_eff_center_au, tw_inf.point_dipole_alpha_au) < 1.0e-4,
        "w0=1000um alpha={:.4} vs point-dipole {:.4}",
        tw_inf.alpha_eff_center_au,
        tw_inf.point_dipole_alpha_au
    );
    assert!((tw_inf.eta_pond_center - 1.0).abs() < 1.0e-4);

    // 2. Monotonic decrease in |alpha_eff| as Gaussian waist shrinks 5.0 -> 2.0 -> 1.0 -> 0.8 um
    let mut prev = tw_inf.alpha_eff_center_au.abs();
    for w0 in [5.0_f64, 2.0, 1.0, 0.8] {
        let tw = rb.ponderomotive_polarizability(
            70,
            0,
            0.5,
            0.5,
            1064.0,
            w0,
            TweezerBeam::Gaussian,
            Some(5.0),
        );
        let cur = tw.alpha_eff_center_au.abs();
        assert!(cur < prev, "expected monotonic decrease at w0={w0}: {cur} >= {prev}");
        prev = cur;
    }

    // 3. Tight 0.8 um Gaussian tweezer shows > 15% reduction (repulsive) vs LG01 bottle beam (attractive)
    let tw_g = rb.ponderomotive_polarizability(
        70,
        0,
        0.5,
        0.5,
        1064.0,
        0.8,
        TweezerBeam::Gaussian,
        Some(5.0),
    );
    let tw_b = rb.ponderomotive_polarizability(
        70,
        0,
        0.5,
        0.5,
        1064.0,
        0.8,
        TweezerBeam::Bottle,
        Some(5.0),
    );
    let reduction = 1.0 - tw_g.alpha_eff_center_au.abs() / tw_g.point_dipole_alpha_au.abs();
    assert!(
        reduction > 0.15,
        "expected > 15% ponderomotive reduction, got {:.1}%",
        100.0 * reduction
    );
    assert_eq!(tw_g.trap_character, "repulsive");
    assert!(tw_g.trap_depth_mhz.unwrap() < 0.0);
    assert_eq!(tw_b.trap_character, "attractive");
    assert!(tw_b.trap_depth_mhz.unwrap() > 0.5);
}
