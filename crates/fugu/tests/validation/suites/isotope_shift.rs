//! Basis-limited helium check for the opt-in recoil operator (issue #18).
use fugu::dcb::all_order::{CoulombSpace, LccsdConfig};
use fugu::dcb::dirac_fock::{DcbConfig, DiracFockAtom};
use fugu::dcb::sms::{NonrelSmsOperator, TwoElectronSmsCi};

#[test]
fn test_helium_specific_mass_shift_finite_field() {
    // The nonrelativistic reference is a check on the sign and scale. The
    // finite DKB basis and relativistic orbitals limit the attainable accuracy.
    const REFERENCE: f64 = 0.159069;
    let mut cfg = DcbConfig::coulomb_only(2, Some(4), 2);
    cfg.r_max = 10.0;
    cfg.n_spans = 18;
    cfg.order_k = 7;
    cfg.n_gauss = 9;
    cfg.l_max = 3;
    let df = DiracFockAtom::solve(cfg);
    let cs = CoulombSpace::build(
        &df,
        &LccsdConfig {
            l_max: 3,
            n_virt_per_kappa: 10,
            k_max: 6,
            kernel_rank_tol: 1.0e-13,
            ..LccsdConfig::default()
        },
    );
    let sms = NonrelSmsOperator::from_coulomb_space(&df, &cs, 1.0).unwrap();
    let ci = TwoElectronSmsCi::new(&cs, sms);
    let (pairs, _, vectors) = ci.solve_sector(0, 0, 0.0);
    let (_, recoil) = ci.sms_matrix(0, 0, 1.0);
    let mut expectation = 0.0;
    for i in 0..pairs.len() {
        for j in 0..pairs.len() {
            expectation += vectors[(i, 0)] * recoil[(i, j)] * vectors[(j, 0)];
        }
    }
    let step = 1.0e-4;
    let ground = |lambda| ci.solve_sector(0, 0, lambda).1[0];
    let slope = (ground(step) - ground(-step)) / (2.0 * step);
    eprintln!("He 1s² K_SMS in a.u.  finite field {slope:.9}, expectation {expectation:.9}, reference {REFERENCE}");
    assert!((slope - expectation).abs() < 1.0e-7);
    assert!((slope / REFERENCE - 1.0).abs() < 0.02);
}
