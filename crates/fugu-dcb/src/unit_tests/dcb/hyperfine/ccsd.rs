use super::*;
use crate::dcb::all_order::LccsdConfig;
use crate::dcb::dirac_fock::DcbConfig;
use crate::dcb::hyperfine::{reduced_m1, UniformBall};

#[test]
fn test_active_m1_matrix_preserves_parity_and_exchange_for_each_magnetization() {
    let mut cfg = DcbConfig::coulomb_only(37, Some(87), 37);
    cfg.l_max = 2;
    cfg.n_spans = 20;
    cfg.r_max = 2.0;
    let df = DiracFockAtom::solve(cfg);
    let cs = CoulombSpace::build(
        &df,
        &LccsdConfig { n_virt_per_kappa: 2, l_max: 2, k_max: 4, ..Default::default() },
    );
    let n = cs.orbs.len();
    let at = |k| cs.virt_by_kap[&k][0];
    let mut diagonal_s = Vec::new();
    for model in [
        NuclearMagnetizationModel::Point,
        UniformBall::from_nuclear_model(&df.cfg.nuclear),
        NuclearMagnetizationModel::FermiChargeLike,
    ] {
        let z = reduced_m1_matrix(&df, &cs, model);
        // The p fine-structure pair must exercise the minus exchange phase.
        assert!(z[at(1) * n + at(-2)].abs() > 1e-8);
        diagonal_s.push(z[at(-1) * n + at(-1)]);
        for a in &cs.orbs {
            for b in &cs.orbs {
                let entry = z[a.idx * n + b.idx];
                let direct = reduced_m1(
                    &df,
                    df.orbital(a.n, a.l, a.j).unwrap(),
                    df.orbital(b.n, b.l, b.j).unwrap(),
                    model,
                );
                let tol = 2e-12 * (1.0 + direct.abs());
                assert!((entry - direct).abs() < tol);
                let phase = if (a.kappa.abs() - b.kappa.abs()) % 2 == 0 { 1.0 } else { -1.0 };
                assert!((entry - phase * z[b.idx * n + a.idx]).abs() < tol);
                if !(a.l + b.l).is_multiple_of(2) || (a.j - b.j).abs() > 1.0 {
                    assert_eq!(entry, 0.0);
                }
            }
        }
    }
    assert_ne!(diagonal_s[0], diagonal_s[1]);
    assert_ne!(diagonal_s[1], diagonal_s[2]);
}
