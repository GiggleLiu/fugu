use super::*;
use crate::angular::clebsch_gordan;

#[test]
fn test_spectator_recoupling_matches_projection() {
    for (a, s, i, p, h, k) in [
        (0.5, 0.5, 0.5, 0, 0, 0),
        (1.5, 0.5, 0.5, 1, 0, 1),
        (0.5, 1.5, 1.5, 2, 1, 2),
        (1.5, 1.5, 2.5, 3, 2, 2),
    ] {
        let weight =
            |j: f64, l: f64, m: f64| phase(l - m) * clebsch_gordan(j, m, l, -m, k as f64, 0.);
        let mut projected = 0.;
        let half_range = |j: f64| (-(2. * j) as i32..=(2. * j) as i32).step_by(2);
        for twice_m in half_range(f64::min(a, i)) {
            let m = f64::from(twice_m) * 0.5;
            for twice_u in half_range(s) {
                let u = f64::from(twice_u) * 0.5;
                let total = m + u;
                projected += weight(p as f64, h as f64, total)
                    * clebsch_gordan(a, m, s, u, p as f64, total)
                    * clebsch_gordan(i, m, s, u, h as f64, total)
                    * weight(a, i, m);
            }
        }
        assert!((lift(a, i, s, p as f64, h as f64, k as f64) - projected).abs() < 1e-13);
    }
}

#[test]
fn test_factorized_particle_and_hole_traces_match_antisymmetrized_multipoles() {
    use crate::dcb::all_order::{outer_core_energy_cutoff, solve_ccsd_core, LccsdConfig};
    use crate::dcb::cc::hbar::RadialHBar;
    use crate::dcb::dirac_fock::{DcbConfig, DiracFockAtom};

    let mut atom = DcbConfig::coulomb_only(11, Some(23), 1);
    atom.n_spans = 20;
    atom.r_max = 30.;
    atom.l_max = 1;
    let df = DiracFockAtom::solve(atom);
    let cfg = LccsdConfig {
        breit_mode: Default::default(),
        l_max: 1,
        n_virt_per_kappa: 2,
        k_max: 2,
        kernel_rank_tol: 1e-13,
        max_iters: 160,
        tol: 2e-14,
        mixing: 0.55,
        core_min_energy_au: outer_core_energy_cutoff(&df, 2),
        ..Default::default()
    };
    let cs = CoulombSpace::build(&df, &cfg);
    let core = solve_ccsd_core(&cs, &cfg);
    let hbar = RadialHBar::new(&cs, &core);
    for (k, parity) in [(0, 0), (1, 1), (2, 0), (1, 0)] {
        let basis = Basis::new(&cs, k, parity);
        // Compare the low-rank direct and exchange products to the core
        // solver's independent scalar 6j sum before using T2 in the trace.
        let direct_pairs: Vec<_> = basis.singles.iter().map(|s| Pair(s.a, s.i)).collect();
        for &particle in &[true, false] {
            let ids = if particle { &cs.virt_indices } else { &cs.core_indices };
            let outs: Vec<_> = ids
                .iter()
                .flat_map(|&a| ids.iter().map(move |&e| Pair(a, e)))
                .filter(|&Pair(a, e)| {
                    let (oa, oe) = (&cs.orbs[a], &cs.orbs[e]);
                    (oa.l + oe.l) % 2 == usize::from(parity)
                        && (oa.j - oe.j).abs() <= k as f64
                        && k as f64 <= oa.j + oe.j
                })
                .collect();
            let factors = hbar.mixed.ph_matrix(k, &outs, &direct_pairs);
            for (r, &Pair(a, e)) in outs.iter().enumerate() {
                for (s, &Pair(b, i)) in direct_pairs.iter().enumerate() {
                    let expected = phase(cs.orbs[i].j - cs.orbs[b].j + k as f64)
                        / (2 * k + 1) as f64
                        * core.hbar.t1_coul.x_tilde_k(&cs, k, a, i, e, b);
                    assert!((factors[(r, s)] - expected).abs() < 1e-12);
                }
            }
        }
    }
}
