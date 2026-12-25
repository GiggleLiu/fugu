use super::*;

#[test]
fn test_ea_electric_is_sync() {
    fn assert_sync<T: Sync>() {}
    assert_sync::<EaElectric<'_, '_>>();
}

#[test]
fn test_longitudinal_agrees_with_clebsch_gordan() {
    for k in [0, 2, 4] {
        for j in 0..=11 {
            let m = 0.5 * f64::from(j % 2);
            for out in (j % 2..=15).step_by(2) {
                let actual = longitudinal(k, j, out);
                let [kf, jf, outf] = [k, j, out].map(|v| 0.5 * f64::from(v));
                let expected = crate::angular::clebsch_gordan(kf, 0., jf, m, outf, m);
                assert!(
                    (actual - expected).abs() < 2e-14,
                    "k={k}, j={j}, out={out}: got {actual}, want {expected}"
                );
            }
        }
    }
}

#[test]
fn test_ea_multiroot_matches_ccsd_root_and_is_scale_invariant() {
    use crate::dcb::all_order::{solve_ccsd_core, solve_ccsd_valence, CoulombSpace, LccsdConfig};
    use crate::dcb::cc::triples::CoreTriples;
    use crate::dcb::dirac_fock::{DcbConfig, DiracFockAtom};
    use crate::dcb::hyperfine::{reduced_m1_matrix, NuclearMagnetizationModel};

    for (z, a) in [(3u32, 7u32), (11u32, 23u32)] {
        let mut dcb = DcbConfig::coulomb_only(z, Some(a), 1);
        dcb.l_max = 1;
        dcb.n_spans = 10;
        dcb.r_max = 22.0;
        dcb.order_k = 5;
        dcb.n_gauss = 7;
        let df = DiracFockAtom::solve(dcb);
        assert!(df.scf_converged);
        let lcc = LccsdConfig {
            l_max: 1,
            k_max: 2,
            n_virt_per_kappa: 3,
            core_min_energy_au: if z == 11 { Some(-5.0) } else { None },
            tol: 1e-11,
            max_iters: 120,
            ..Default::default()
        };
        let cs = CoulombSpace::build(&df, &lcc);
        let cc = solve_ccsd_core(&cs, &lcc);
        assert!(cc.is_converged());
        let v_idx = cs.lowest_valence_idx(-1).unwrap();
        let val = solve_ccsd_valence(&cs, &cc, v_idx, &lcc);
        let sector = EaHamiltonian::new(&cs, &cc, -1).unwrap();
        let r_ref = sector.root(&val).unwrap();
        let solved = sector.solve(1, 1e-10).unwrap();
        let r_dav = &solved[0];
        assert!(
            (r_dav.energy - r_ref.energy).abs() < 1e-10,
            "Z={z}: davidson energy {} vs root {}",
            r_dav.energy,
            r_ref.energy
        );
        assert!((solver::dot(&r_dav.left, &r_dav.right) - 1.0).abs() < 1e-11);
        assert!(sector.singles_weight(r_dav) > 0.8);

        let scalar = Sector::build(sector.hbar.clone(), 0, 0);
        let sec1 = Sector::build(sector.hbar.clone(), 1, 0);
        let rows = Arc::new(EaHRows::new(&sector.hbar));
        let m1 = reduced_m1_matrix(&df, &cs, NuclearMagnetizationModel::Point);
        let resp_ref =
            EaMomentResponse::new(&sector, &r_ref, &sec1, &scalar, rows.clone()).unwrap();
        let resp_dav = EaMomentResponse::new(&sector, r_dav, &sec1, &scalar, rows.clone()).unwrap();
        let (f_ref, x_ref) = resp_ref.evaluate(&m1).unwrap();
        let (f_dav, x_dav) = resp_dav.evaluate(&m1).unwrap();
        assert!(
            (f_ref - f_dav).abs() < 1e-9,
            "Z={z} fixed M1 scale invariance: {f_ref} vs {f_dav}"
        );
        assert!(
            (x_ref - x_dav).abs() < 1e-9,
            "Z={z} relaxed M1 scale invariance: {x_ref} vs {x_dav}"
        );

        let pol_ref = EaElectric::new(&sector, &r_ref).unwrap().polarizability(0.0).unwrap().total;
        let pol_dav = EaElectric::new(&sector, r_dav).unwrap().polarizability(0.0).unwrap().total;
        assert!(
            (pol_ref - pol_dav).abs() < 1e-8 * pol_ref.abs().max(1.0),
            "Z={z} alpha0 scale invariance: {pol_ref} vs {pol_dav}"
        );

        let core = CoreTriples::new(sector.hbar.clone()).unwrap();
        let t_ref = sector.triples_with_core(&r_ref, &core).unwrap();
        let t_dav = sector.triples_with_core(r_dav, &core).unwrap();
        assert!(
            (t_ref.total - t_dav.total).abs() < 1e-9,
            "Z={z} triples energy scale invariance: {} vs {}",
            t_ref.total,
            t_dav.total
        );
        let rel_ref =
            sector.triples_relaxation_with_core_and_relax(&r_ref, &core, &scalar, &rows).unwrap();
        let rel_dav =
            sector.triples_relaxation_with_core_and_relax(r_dav, &core, &scalar, &rows).unwrap();
        assert!(
            (rel_ref.norm_3 - rel_dav.norm_3).abs() < 1e-9,
            "Z={z} triples norm_3 scale invariance: {} vs {}",
            rel_ref.norm_3,
            rel_dav.norm_3
        );
    }
}

#[test]
fn test_yb_plus_ea_multiroot_resolves_2f7_2_hole_state() {
    use crate::dcb::all_order::{solve_ccsd_core, CoulombSpace, LccsdConfig};
    use crate::dcb::cc::driver::core_cutoff;
    use crate::dcb::dirac_fock::{DcbConfig, DiracFockAtom};

    let mut dcb = DcbConfig::coulomb_only(70, Some(171), 2);
    dcb.l_max = 3;
    dcb.n_spans = 24;
    dcb.r_max = 40.0;
    dcb.order_k = 8;
    dcb.n_gauss = 10;
    let df = DiracFockAtom::solve(dcb);
    assert!(df.scf_converged);
    let cutoff = core_cutoff(&df.core_orbitals, -2.5);
    let lcc = LccsdConfig {
        l_max: 3,
        k_max: 6,
        n_virt_per_kappa: 2,
        core_min_energy_au: cutoff,
        tol: 1e-9,
        max_iters: 120,
        ..Default::default()
    };
    let cs = CoulombSpace::build(&df, &lcc);
    let cc = solve_ccsd_core(&cs, &lcc);
    assert!(cc.is_converged());
    let sector = EaHamiltonian::new(&cs, &cc, -4).unwrap();
    let roots = sector.solve(1, 1e-8).unwrap();
    let r = &roots[0];
    let sw = sector.singles_weight(r);
    let label = sector.dominant_label(r);
    assert!(r.energy < 0.0, "expected bound Yb+ 2F7/2, got {} Ha", r.energy);
    assert!(sw < 0.2, "expected 2p1h-dominated 4f13 6s2 2F7/2, got singles_weight={sw}");
    assert_eq!(label, "4f13_6s2_2F7/2");
    assert!(r.residual < 1e-7 && r.right_residual < 1e-7);
}

#[test]
fn test_ea_core_field_response_matches_adjoint_response() {
    use crate::dcb::all_order::{solve_ccsd_core, solve_ccsd_valence, CoulombSpace, LccsdConfig};
    use crate::dcb::dirac_fock::{DcbConfig, DiracFockAtom};
    use crate::dcb::hyperfine::{
        reduced_e2_hfs_matrix, reduced_m1_matrix, NuclearMagnetizationModel, NuclearQuadrupoleModel,
    };

    let mut dcb = DcbConfig::coulomb_only(11, Some(23), 1);
    dcb.l_max = 1;
    dcb.n_spans = 10;
    dcb.r_max = 22.0;
    dcb.order_k = 5;
    dcb.n_gauss = 7;
    let df = DiracFockAtom::solve(dcb);
    assert!(df.scf_converged);
    let lcc = LccsdConfig {
        l_max: 1,
        k_max: 2,
        n_virt_per_kappa: 3,
        core_min_energy_au: Some(-5.0),
        tol: 1e-11,
        max_iters: 120,
        ..Default::default()
    };
    let cs = CoulombSpace::build(&df, &lcc);
    let cc = solve_ccsd_core(&cs, &lcc);
    assert!(cc.is_converged());

    let base = EaHamiltonian::new(&cs, &cc, -1).unwrap();
    let scalar = Sector::build(base.hbar.clone(), 0, 0);
    let sec1 = Sector::build(base.hbar.clone(), 1, 0);
    let sec2 = Sector::build(base.hbar.clone(), 2, 0);
    let rows = Arc::new(EaHRows::new(&base.hbar));
    let m1 = reduced_m1_matrix(&df, &cs, NuclearMagnetizationModel::Point);
    let e2 = reduced_e2_hfs_matrix(&df, &cs, NuclearQuadrupoleModel::Point);

    let f1 = EaCoreFieldResponse::new(&scalar, &sec1, &m1).unwrap();
    let f2 = EaCoreFieldResponse::new(&scalar, &sec2, &e2).unwrap();

    for kap in [-1, 1, -2] {
        let sector = base.with_symmetry(kap).unwrap();
        let v_idx = cs.lowest_valence_idx(kap).unwrap();
        let val = solve_ccsd_valence(&cs, &cc, v_idx, &lcc);
        let root = sector.root(&val).unwrap();

        let g1 = ea_moment_gradient(&sector, &root, &sec1, rows.clone(), None);
        let (bf, br) = f1.evaluate_with_gradient(&sector, &root, &scalar, &m1, &g1, None).unwrap();
        let r1 = EaMomentResponse::new(&sector, &root, &sec1, &scalar, rows.clone()).unwrap();
        let (af, ar) = r1.evaluate(&m1).unwrap();
        assert!(
            (bf - af).abs() < 1e-13 && (br - ar).abs() < 1e-12 * ar.abs().max(1.0),
            "kap={kap} rank-1 mismatch: fwd=({bf},{br}) adj=({af},{ar})"
        );

        if kap == -2 {
            let g2 = ea_moment_gradient(&sector, &root, &sec2, rows.clone(), None);
            let (bf2, br2) =
                f2.evaluate_with_gradient(&sector, &root, &scalar, &e2, &g2, None).unwrap();
            let (df2, dr2) = f2
                .evaluate_with_drive(&sector, &root, &sec2, &scalar, rows.clone(), &e2, None)
                .unwrap();
            let r2 = EaMomentResponse::new(&sector, &root, &sec2, &scalar, rows.clone()).unwrap();
            let (af2, ar2) = r2.evaluate(&e2).unwrap();
            assert!(
                (bf2 - af2).abs() < 1e-13 && (br2 - ar2).abs() < 1e-12 * ar2.abs().max(1.0),
                "kap={kap} rank-2 mismatch: fwd=({bf2},{br2}) adj=({af2},{ar2})"
            );
            assert!(
                (df2 - bf2).abs() < 1e-13 && (dr2 - br2).abs() < 1e-12 * br2.abs().max(1.0),
                "kap={kap} rank-2 drive vs gradient mismatch: drive=({df2},{dr2}) grad=({bf2},{br2})"
            );
        }
    }
}
