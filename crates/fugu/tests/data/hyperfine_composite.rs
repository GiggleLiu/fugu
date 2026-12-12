#[path = "hyperfine_isotopes.rs"]
pub mod hyperfine_isotopes;

use fugu::dcb::hyperfine::UniformBall;
use fugu::dcb::sigma_inf::{SigmaInfConfig, SigmaInfEngine};
use fugu::{DcbConfig, DiracFockAtom};
use hyperfine_isotopes::Isotope;

pub fn composite_full_atom(atom: &Isotope) -> (DiracFockAtom, SigmaInfEngine) {
    let mut cfg = DcbConfig::standard(atom.z, Some(atom.mass), atom.net_core_charge);
    cfg.r_max = 45.0;
    cfg.n_spans = 36;
    cfg.order_k = 8;
    cfg.n_gauss = 10;
    cfg.l_max = 5;
    let df = DiracFockAtom::solve(cfg);
    let all_virtuals = df
        .spectrum
        .iter()
        .map(|(k, orbitals)| orbitals.len() - df.n_core_by_kappa.get(k).copied().unwrap_or(0))
        .max()
        .unwrap();
    let full = SigmaInfEngine::build(
        &df,
        SigmaInfConfig {
            l_max: 5,
            // Both the self-energy sums and the Dyson external legs span
            // every positive-energy DF virtual in these partial waves.
            n_virt_per_kappa: all_virtuals,
            n_brueckner_orbs: all_virtuals,
            n_omega: 16,
            core_min_energy_au: None,
            extrapolate_l_max: false,
            ..Default::default()
        },
    );
    (df, full)
}

pub fn run_composite(
    atom: &Isotope,
    df: &DiracFockAtom,
    full: &SigmaInfEngine,
    space: &str,
    states: &[(i32, usize)],
    cfg: &fugu::dcb::all_order::LccsdConfig,
) -> anyhow::Result<()> {
    use fugu::dcb::hyperfine::compute_hfs_a_4c_ccsd;
    let results = compute_hfs_a_4c_ccsd(
        df,
        full,
        states,
        cfg,
        atom.spin,
        atom.moment_nm,
        UniformBall::from_nuclear_model(&df.cfg.nuclear),
    )?;
    for level in &results {
        let &(label, _, experiment) =
            atom.levels.iter().find(|&&(_, k, _)| k == level.kappa).unwrap();
        let f = &level.full;
        let a = &level.active;
        eprintln!("HFS {space} {} {label} cores={} virtuals={} cut={:.5} exp={experiment:.5} DF={:.6} full={:.6} active={:.6} full_RPA={:.6} active_RPA={:.6} LCCSD={:.6} SDpT={:.6} CCSD={:.6}",
            atom.species, level.core_shells, level.virtual_shells, cfg.core_min_energy_au.unwrap_or(f64::NEG_INFINITY),
            f.a_df_mhz, f.a_brueckner_rpa_znorm_mhz, a.a_brueckner_rpa_znorm_mhz,
            f.a_rpa_mhz, a.a_rpa_mhz, level.lccsd.cbs_mhz, level.sdpt.cbs_mhz, level.ccsd.cbs_mhz);
        for (method, r) in [("LCCSD", &level.lccsd), ("SDpT", &level.sdpt), ("CCSD", &level.ccsd)] {
            eprintln!("HFSmethod {space} {} {label} {method} fno={:.6} cbs={:.6} err={:+.5} sr={:+.6} Nfac={:.9} core_res={:.3e} val_res={:.3e}", atom.species, r.fno_mhz, r.cbs_mhz,
                100.0*(r.cbs_mhz/experiment - 1.0), r.sr.total_mhz(), r.tensor.norm_factor, r.core_residual, r.valence_residual);
        }
        for (order, sr) in [("V2", &level.sr_second_order), ("CCSD", &level.ccsd.sr)] {
            eprintln!("HFSsr {space} {} {label} {order} S2p={:+.6} S2h={:+.6} T2p={:+.6} T2h={:+.6} sum={:+.6}", atom.species,
                sr.s2_particle_mhz, sr.s2_hole_mhz, sr.t2_particle_mhz, sr.t2_hole_mhz, sr.total_mhz());
        }
    }
    Ok(())
}
