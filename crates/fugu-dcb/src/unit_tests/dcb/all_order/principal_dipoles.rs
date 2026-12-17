use super::*;
use crate::dcb::dirac_fock::DcbConfig;

#[test]
fn test_scaling_singles_matches_explicit_wavefunctions() {
    let mut df_cfg = DcbConfig::coulomb_only(3, Some(7), 1);
    df_cfg.l_max = 1;
    df_cfg.n_spans = 12;
    df_cfg.r_max = 18.0;
    let df = DiracFockAtom::solve(df_cfg);
    let cfg = LccsdConfig { l_max: 1, k_max: 2, n_virt_per_kappa: 2, ..Default::default() };
    let cs = CoulombSpace::build(&df, &cfg);
    let core = solve_lccsd_core(&cs, &cfg);
    let [mut s, mut p] =
        [-1, 1].map(|k| solve_lccsd_valence(&cs, &core, cs.lowest_valence_idx(k).unwrap(), &cfg));
    assert!(s.s1.iter().any(|x| x.abs() > 1e-8));
    assert!(p.s1.iter().any(|x| x.abs() > 1e-8));
    let raw = lccsd_reduced_e1(&cs, &core, &p, &s);
    let [sw, sv] = [0.86, 1.12];
    let scaled = scale_line(&raw, &p, &s, sw, sv).unwrap();
    for (state, scale) in [(&mut p, sw), (&mut s, sv)] {
        for x in &mut state.s1 {
            state.norm_n_v -= *x * *x;
            *x *= scale;
            state.norm_n_v += *x * *x;
        }
    }
    let expected = lccsd_reduced_e1(&cs, &core, &p, &s).d_sd_au;
    assert!((scaled - expected).abs() < 1e-12, "{scaled} vs {expected}");
}
