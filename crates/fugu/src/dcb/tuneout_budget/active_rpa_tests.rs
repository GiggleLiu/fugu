use crate::dcb::all_order::{outer_core_energy_cutoff, CoulombSpace, LccsdConfig};
use crate::dcb::fno::{build_fno_coulomb_space, FnoConfig};
use crate::dcb::rpa4c::Rpa4cSolution;
use crate::{DcbConfig, DiracFockAtom};

fn reference(z: u32, a: u32) -> DiracFockAtom {
    let mut cfg = DcbConfig::coulomb_only(z, Some(a), 1);
    cfg.l_max = 2;
    cfg.n_spans = 20;
    cfg.r_max = 35.;
    DiracFockAtom::solve(cfg)
}

#[test]
fn full_space_static_rpa_matches_the_independent_df_solver() {
    for (z, a) in [(3, 7), (11, 23)] {
        let df = reference(z, a);
        let cfg = LccsdConfig {
            l_max: df.cfg.l_max,
            n_virt_per_kappa: usize::MAX,
            ..LccsdConfig::default()
        };
        let full = CoulombSpace::build(&df, &cfg);
        let active = Rpa4cSolution::solve_active_e1(&df, &full, 0., false).unwrap();
        let oracle = Rpa4cSolution::solve(&df, 1, 0.);
        assert!(active.converged && oracle.converged);
        let s = df.lowest_valence(0, 0.5).unwrap();
        let d_err = [0.5, 1.5].map(|j| {
            let p = df.lowest_valence(1, j).unwrap();
            active.reduced_matrix_element(&df, p, s) - oracle.reduced_matrix_element(&df, p, s)
        });
        let alpha_err = active.alpha_core_au - oracle.alpha_core_au;
        eprintln!("Z={z} static full-space RPA differences D={d_err:?} alpha={alpha_err:e}");
        assert!(d_err.iter().all(|d| d.abs() < 1e-11) && alpha_err.abs() < 1e-11);
    }
}

#[test]
fn projected_rpa_uses_rotated_fno_virtuals_and_original_core_indices() {
    let mut df = reference(11, 23);
    let cfg = FnoConfig {
        n_virt_full_per_kappa: 10,
        compute_fno_mp2_diagnostics: false,
        ..FnoConfig::for_valence_states(
            &[(-1, 0), (1, 0), (-2, 0)],
            2,
            4,
            outer_core_energy_cutoff(&df, 2),
        )
    };
    let cs = build_fno_coulomb_space(&df, &cfg).cs_fno;
    let s = df.lowest_valence(0, 0.5).unwrap().clone();
    let p = df.lowest_valence(1, 1.5).unwrap().clone();
    let active = Rpa4cSolution::solve_active_e1(&df, &cs, 0., false).unwrap();
    let d = active.reduced_matrix_element(&df, &p, &s);

    // Materialize the same semicanonical propagator for the independent DF solver.
    let cutoff = cfg.core_min_energy_au.unwrap();
    assert!(df.core_orbitals.iter().any(|c| c.energy_au < cutoff));
    df.core_orbitals.retain(|c| c.energy_au >= cutoff);
    for (&kap, spec) in &mut df.spectrum {
        let ids = &cs.virt_by_kap[&kap];
        let n_occ = df.n_core_by_kappa.get(&kap).copied().unwrap_or(0);
        spec.drain(..n_occ);
        spec.truncate(ids.len());
        for (virtual_, &id) in spec.iter_mut().zip(ids) {
            let orbital = &cs.orbs[id];
            virtual_.p.clone_from(&orbital.p);
            virtual_.q.clone_from(&orbital.q);
            virtual_.energy_au = orbital.energy_au;
        }
    }
    df.n_core_by_kappa.clear();
    let oracle = Rpa4cSolution::solve(&df, 1, 0.);
    let d_ref = oracle.reduced_matrix_element(&df, &p, &s);
    assert!(active.converged && oracle.converged);
    assert!((d - d_ref).abs() < 1e-11, "projected D2 {d} vs {d_ref}");
    assert!((active.alpha_core_au - oracle.alpha_core_au).abs() < 1e-11);
}
