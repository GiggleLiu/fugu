//! Off-diagonal radial Fock and ladder contractions with more than one
//! spinor of each type in the same Dirac symmetry.
use super::*;

#[test]
fn test_sodium_attachment_with_two_s_holes_and_two_radial_s_particles() {
    let mut radial = DcbConfig::coulomb_only(11, Some(23), 1);
    radial.n_spans = 20;
    radial.r_max = 30.;
    radial.l_max = 1;
    let df = DiracFockAtom::solve(radial);
    assert!(df.scf_converged);
    // The compact virtual space keeps the full eleven-electron determinant
    // oracle cheap, while the two occupied s shells mix through F_ij.
    let cfg = LccsdConfig {
        breit_mode: Default::default(),
        l_max: 0,
        n_virt_per_kappa: 2,
        k_max: 2,
        kernel_rank_tol: 1e-13,
        max_iters: 160,
        tol: 1e-14,
        mixing: 0.55,
        core_min_energy_au: None,
        ..Default::default()
    };
    let cs = CoulombSpace::build(&df, &cfg);
    let cc = solve_ccsd_core(&cs, &cfg);
    assert!(cc.is_converged());
    let s = EaHamiltonian::new(&cs, &cc, -1).unwrap();
    assert_eq!(s.singles.len(), 2);
    assert_eq!(cs.core_by_kap[&-1].len(), 2);
    let o = Oracle::new(&cs, &cc);
    let dets = electron_determinants(&cs, &o, 11, 1, Some(0), 1);
    let p = Projection::from_determinants(&o, dets);
    let c = coupled_columns(&o, &p.dets, &s);
    let mut h = projected(&c, &p.h, &c);
    let n = s.dimension();
    for i in 0..n {
        h[(i, i)] -= cc.e_corr_core_au;
    }
    let mut error = 0.0_f64;
    for q in 0..n {
        let mut unit = vec![0.; n];
        unit[q] = 1.;
        let right = s.apply(&unit);
        let left = s.apply_transpose(&unit);
        for p in 0..n {
            error = error.max((right[p] - h[(p, q)]).abs()).max((left[p] - h[(q, p)]).abs());
        }
    }
    eprintln!("Na full core, two radial s virtuals: EA dimension {n}, max B and B^T difference {error:.3e} Ha");
    close(error, 0., 1e-12, "sodium two-radial-spinor EA Hamiltonian");
}
