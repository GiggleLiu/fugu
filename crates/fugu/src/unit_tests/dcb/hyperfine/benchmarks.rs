use super::*;

use crate::dcb::dirac_fock::{DcbConfig, DiracFockAtom};
use crate::dcb::sigma_inf::{SigmaInfConfig, SigmaInfEngine};

#[test]
fn test_lithium_2s_core_response_and_signed_isotope_scaling() {
    // Cheap end-to-end check with the 1s^2 core. Removing the M1 exchange
    // response, the second external Brueckner leg, or the nuclear sign must
    // change these results. Both isotope inputs use the same electronic atom.
    let mut cfg = DcbConfig::coulomb_only(3, Some(7), 1);
    cfg.r_max = 35.0;
    cfg.n_spans = 28;
    cfg.order_k = 7;
    cfg.n_gauss = 9;
    cfg.l_max = 2;
    let df = DiracFockAtom::solve(cfg);
    assert!(df.scf_converged);
    let eng = SigmaInfEngine::build(
        &df,
        SigmaInfConfig {
            l_max: 2,
            n_virt_per_kappa: 14,
            n_omega: 12,
            n_brueckner_orbs: 12,
            extrapolate_l_max: false,
            ..SigmaInfConfig::default()
        },
    );
    let run = |spin, moment| {
        compute_hfs_a_4c(
            &df,
            &eng,
            -1,
            0,
            spin,
            moment,
            UniformBall::from_nuclear_model(&df.cfg.nuclear),
        )
        .unwrap()
    };
    let li = run(1.5, 3.256427);
    let reversed = run(1.5, -3.256427);
    assert!(li.rpa_converged, "Li 2s RPA residual {}", li.rpa_residual);
    assert!(li.a_rpa_mhz > li.a_df_mhz);
    assert!(li.bohr_weisskopf_rel_shift < 0.0);
    assert!(li.z_v.is_finite() && li.z_v > 0.0);
    for (positive, negative) in [
        (li.a_df_mhz, reversed.a_df_mhz),
        (li.a_rpa_mhz, reversed.a_rpa_mhz),
        (li.a_brueckner_bare_mhz, reversed.a_brueckner_bare_mhz),
        (li.a_brueckner_rpa_mhz, reversed.a_brueckner_rpa_mhz),
        (li.a_brueckner_rpa_znorm_mhz, reversed.a_brueckner_rpa_znorm_mhz),
    ] {
        assert!((positive + negative).abs() < 1e-8);
    }
    // 40Ca+ and 88Sr+ have I = mu = 0. Their M1 hyperfine splitting vanishes.
    let spinless = run(0.0, 0.0);
    assert_eq!(spinless.a_df_mhz, 0.0);
    assert_eq!(spinless.a_brueckner_rpa_znorm_mhz, 0.0);
    assert_eq!(spinless.bohr_weisskopf_rel_shift, 0.0);
}

#[test]
fn test_lithium_composite_hyperfine_uses_the_fno_tail_once() {
    use super::compute_hfs_a_4c_ccsd;
    use crate::dcb::all_order::LccsdConfig;

    let mut cfg = DcbConfig::standard(3, Some(7), 1);
    cfg.r_max = 35.0;
    cfg.n_spans = 18;
    cfg.order_k = 8;
    cfg.n_gauss = 9;
    cfg.l_max = 2;
    let df = DiracFockAtom::solve(cfg);
    let full = SigmaInfEngine::build(
        &df,
        SigmaInfConfig {
            l_max: 2,
            n_virt_per_kappa: 11,
            n_brueckner_orbs: 8,
            n_omega: 12,
            extrapolate_l_max: false,
            ..Default::default()
        },
    );
    let cc = LccsdConfig { l_max: 1, n_virt_per_kappa: 4, k_max: 2, ..Default::default() };
    let values = compute_hfs_a_4c_ccsd(
        &df,
        &full,
        &[(-1, 0)],
        &cc,
        1.5,
        3.256427,
        UniformBall::from_nuclear_model(&df.cfg.nuclear),
    )
    .unwrap();
    let a = &values[0];
    let tail = a.full.a_brueckner_rpa_znorm_mhz - a.active.a_brueckner_rpa_znorm_mhz;
    assert_eq!(a.core_shells, 1);
    // A triples correction applied only to the reported energy cannot change
    // the bare-to-valence-single M1 block.
    assert!((a.sdpt.tensor.blocks[0][3] - a.lccsd.tensor.blocks[0][3]).abs() > 1e-12);
    assert!(tail.abs() > 0.01);
    for method in [&a.lccsd, &a.sdpt, &a.ccsd] {
        assert!((method.cbs_mhz - method.fno_mhz - tail).abs() < 1e-10);
    }
    eprintln!(
        "Li compact CCSD: FNO={:.6} tail={tail:+.6} CBS={:.6} MHz",
        a.ccsd.fno_mhz, a.ccsd.cbs_mhz
    );
}
