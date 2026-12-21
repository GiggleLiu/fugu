use super::*;
use crate::dcb::all_order::{solve_ccsd_core, LccsdConfig};
use crate::dcb::dirac_fock::{DcbConfig, DiracFockAtom};

#[test]
fn test_factorized_virtual_ladder_matches_the_dressed_pair_matrix_and_transpose() {
    // Two radial virtuals per kappa exercise the directional T1 transform;
    // s and p shells supply both parities, equal pairs and exchange terms.
    let mut df_cfg = DcbConfig::coulomb_only(10, Some(20), 0);
    df_cfg.n_spans = 20;
    df_cfg.l_max = 1;
    df_cfg.r_max = 30.0;
    let df = DiracFockAtom::solve(df_cfg);
    let cfg =
        LccsdConfig { k_max: 2, l_max: 1, n_virt_per_kappa: 2, max_iters: 4, ..Default::default() };
    let cs = CoulombSpace::build(&df, &cfg);
    let cc = solve_ccsd_core(&cs, &cfg);
    let ladders = Ladders::new(&cs, &cc);
    ladders.prepare_virtual_matrices();
    let matrices = ladders.virtual_matrices.get().unwrap();
    let mut asymmetry = 0.0_f64;
    let mut max_error = 0.0_f64;
    for (ch, p) in ladders.channels.iter().enumerate() {
        let pairs = &p.particles;
        let n = pairs.ids.len();
        let expected = &matrices[ch];
        for transpose in [false, true] {
            let x = Mat::from_fn(n, n, |i, j| f64::from(i == j));
            let mut y = Mat::zeros(n, n);
            if !p.holes.ids.is_empty() {
                if transpose {
                    matmul_tr_a_add(&mut y, 1.0, &p.oovv, &matmul_tr_a(&p.t, &x));
                } else {
                    matmul_add(&mut y, 1.0, &p.t, &matmul(&p.oovv, &x));
                }
            }
            for start in (0..n).step_by(3) {
                ladders.virtual_ladder(p, &x, &mut y, start, 3.min(n - start), transpose);
            }
            let mut y_fast = Mat::zeros(n, n);
            ladders.particle_action(ch, &x, &mut y_fast, transpose);
            for u in 0..n {
                for v in 0..n {
                    asymmetry = asymmetry.max((expected[(u, v)] - expected[(v, u)]).abs());
                    let want = if transpose { expected[(v, u)] } else { expected[(u, v)] };
                    max_error =
                        max_error.max((y[(u, v)] - want).abs()).max((y_fast[(u, v)] - want).abs());
                }
            }
        }
    }
    eprintln!("Ne dressed PP pair-matrix error {max_error:.3e}, asymmetry {asymmetry:.3e}");
    assert!(asymmetry > 1e-9, "fixture must distinguish left and right actions");
    assert!(max_error < 1e-12, "factorized PP matrix error {max_error:e}");
}
