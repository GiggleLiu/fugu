use super::*;
use crate::dcb::fno::{build_fno_coulomb_space, FnoConfig};
use crate::DcbConfig;

#[test]
fn test_brueckner_orbital_uses_rotated_virtual_spinors() {
    let mut cfg = DcbConfig::standard(11, Some(23), 1);
    cfg.l_max = 1;
    cfg.n_spans = 22;
    let df = DiracFockAtom::solve(cfg);
    let fno = FnoConfig {
        n_virt_full_per_kappa: 8,
        ..FnoConfig::for_valence_states(&[(-1, 0)], 1, 4, None)
    };
    let cs = build_fno_coulomb_space(&df, &fno).cs_fno;
    let eng =
        SigmaInfEngine::build_from_cs(&df, cs, SigmaInfConfig { l_max: 1, ..Default::default() });
    let ids = &eng.cs.virt_by_kap[&-1];
    let state = eng.solve_brueckner_state(&df, -1, 0).unwrap();
    let matched = eng.solve_brueckner_state_to_target(&df, -1, 0, state.e_brueckner_au).unwrap().0;
    for sp in [&state.spinor, &matched] {
        let overlaps: Vec<_> = ids
            .iter()
            .map(|&id| {
                let orb = &eng.cs.orbs[id];
                df.grid
                    .w
                    .iter()
                    .enumerate()
                    .map(|(q, w)| w * (orb.p[q] * sp.p[q] + orb.q[q] * sp.q[q]))
                    .sum::<f64>()
            })
            .collect();
        let retained = overlaps.iter().map(|c| c * c).sum::<f64>();
        assert!((retained - 1.).abs() < 1e-10, "projection onto FNO space = {retained}");
        if std::ptr::eq(sp, &state.spinor) {
            for (a, b) in overlaps.iter().zip(&state.orb_coeffs) {
                assert!((a - b).abs() < 1e-10);
            }
        }
    }
}
