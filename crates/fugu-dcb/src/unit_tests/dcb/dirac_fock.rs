use super::*;

#[test]
fn test_neutral_helium_closed_shell_reference() {
    assert_eq!(validate_closed_core(2, 0).unwrap(), [(1, 0, 0.5, -1)]);
    assert!(validate_closed_core(3, 0).is_err());
}

#[test]
fn test_closed_neutral_subshells_and_ionic_contract() {
    for (z, ns, occupied) in [
        (4, 2, None),
        (12, 3, None),
        (20, 4, None),
        (30, 4, Some((3, 2))),
        (38, 5, None),
        (48, 5, Some((4, 2))),
        (56, 6, None),
        (70, 6, Some((4, 3))),
        (80, 6, Some((5, 2))),
        (88, 7, None),
    ] {
        let shells = validate_closed_core(z, 0).unwrap();
        let electrons: u32 = shells.iter().map(|&(_, _, _, k)| 2 * k.unsigned_abs()).sum();
        assert_eq!(electrons, z);
        assert!(shells.contains(&(ns, 0, 0.5, -1)), "missing {ns}s at Z={z}");
        if let Some((n, l)) = occupied {
            assert_eq!(shells.iter().filter(|s| (s.0, s.1) == (n, l)).count(), 2);
        }
        assert!(validate_closed_core(z + 1, 1).is_err(), "ionic count {z}");
    }
    for z in [2, 10, 18, 28, 36, 46, 54, 68, 78, 86] {
        assert!(validate_closed_core(z, 0).is_ok(), "Z={z}");
    }
    assert!(validate_closed_core(0, 0).is_err());
    assert!(validate_closed_core(11, 0).is_err());
    assert!(validate_closed_core(12, 1).is_err());
    assert!(validate_closed_core(12, 2).is_ok());
}

#[test]
fn test_closed_core_68_yb2_plus_validation() {
    let shells = validate_closed_core(70, 2).expect("Yb2+ 68-electron [Xe]4f14 core must be valid");
    let n_elec: usize = shells.iter().map(|&(_, _, j, _)| (2.0 * j + 1.0).round() as usize).sum();
    assert_eq!(n_elec, 68, "Yb2+ core electron count must be 68");
    assert!(shells.iter().any(|&(n, l, _, kap)| n == 4 && l == 3 && kap == 3));
    assert!(shells.iter().any(|&(n, l, _, kap)| n == 4 && l == 3 && kap == -4));
    assert!(validate_closed_core(70, 1).is_err(), "69-electron open core must be rejected");
}

#[test]
fn test_semi_separable_coulomb_and_breit_match_dense_kernels_to_1e_12() {
    use crate::dcb::breit::build_closed_shell_breit_exchange_kernels;

    let mut cfg = DcbConfig::standard(11, Some(23), 1);
    cfg.l_max = 2;
    cfg.n_spans = 24;
    cfg.order_k = 8;
    cfg.n_gauss = 9;
    cfg.r_max = 30.0;
    let df = DiracFockAtom::solve(cfg);

    for &kap in &[-1, 1, -2, 2] {
        let bas = &df.bases[&kap];
        let k_fast = build_coulomb_exchange_4c_fast(&df.grid, bas, &df.core_orbitals, &df.coul_ss);
        let k_dense = build_coulomb_exchange_4c_kernels(bas, &df.core_orbitals, &df.g_w);
        let diff_c = (&k_fast - &k_dense).norm_max();
        let scale_c = k_dense.norm_max().max(1.0);
        assert!(
            diff_c / scale_c < 1.0e-12,
            "Coulomb exchange fast vs dense mismatch for kap={kap}: diff={diff_c:.3e}, rel={:.3e}",
            diff_c / scale_c
        );

        let b_fast = build_closed_shell_breit_exchange_fast(
            &df.grid,
            bas,
            &df.core_orbitals,
            &df.coul_ss,
            &df.breit_ss,
            BreitMode::FullStaticBreit,
        );
        let b_dense = build_closed_shell_breit_exchange_kernels(
            bas,
            &df.core_orbitals,
            &df.g_w,
            &df.b_w,
            BreitMode::FullStaticBreit,
        );
        let diff_b = (&b_fast - &b_dense).norm_max();
        let scale_b = b_dense.norm_max().max(1.0);
        assert!(
            diff_b / scale_b < 1.0e-12,
            "Breit exchange fast vs dense mismatch for kap={kap}: diff={diff_b:.3e}, rel={:.3e}",
            diff_b / scale_b
        );
    }
}

#[test]
fn test_dcb_config_uses_evaluated_isotope_mass_when_embedded_data_enabled() {
    let mass = DcbConfig::standard(3, Some(7), 1).nuclear_mass_amu;
    #[cfg(feature = "embedded-data")]
    assert!(crate::nuclear_data::NuclearData::get(3, 7).is_some());
    if let Some(rec) = crate::nuclear_data::NuclearData::get(3, 7) {
        assert!((mass - rec.mass_u.value).abs() < 1.0e-12);
        assert!(
            (mass - 7.016_003_434).abs() < 1.0e-5,
            "expected evaluated 7Li atomic mass (~7.016003 u), got {mass}"
        );
    } else {
        assert_eq!(mass, 7.0);
    }
}
