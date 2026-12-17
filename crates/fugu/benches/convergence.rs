use anyhow::Result;
use fugu::dcb::dirac_fock::DcbConfig;
use fugu::dcb::ip_ccsd::CbsIpHoleConfig;
use fugu::dcb::sigma_inf::{SigmaInfConfig, SigmaInfEngine};
use fugu::DiracFockAtom;

fn yb174_ip_ccsd_convergence() {
    use fugu::constants::HA_TO_CM;
    let mut grid = DcbConfig::standard(70, Some(174), 2);
    grid.r_max = 26.0;
    grid.n_spans = 36;
    grid.order_k = 8;
    grid.n_gauss = 9;
    grid.l_max = 6;
    let df = DiracFockAtom::solve(grid);
    let eng = SigmaInfEngine::build(
        &df,
        SigmaInfConfig {
            l_max: 6,
            n_virt_per_kappa: 30,
            n_omega: 14,
            core_min_energy_au: Some(-80.0),
            kernel_rank_tol: 1e-10,
            n_brueckner_orbs: 16,
            ..Default::default()
        },
    );
    let holes: Vec<_> = eng
        .cs
        .core_indices
        .iter()
        .copied()
        .filter(|&c| eng.cs.orbs[c].n == 4 && eng.cs.orbs[c].l == 3)
        .collect();
    assert_eq!(holes.len(), 2);
    for (l_ip, n_virt_ip, max_outer_shells) in
        [(3, 4, 5), (3, 6, 5), (4, 4, 5), (3, 4, 7), (4, 12, 5), (4, 12, 7), (5, 12, 5), (5, 16, 5)]
    {
        let cfg = CbsIpHoleConfig {
            l_ip,
            n_virt_ip,
            max_outer_shells,
            use_fno: true,
            ..Default::default()
        };
        let states =
            fugu::dcb::ip_ccsd::solve_cbs_ip_ccsd_core_holes(&df, &eng, &holes, &cfg).unwrap();
        for (id, s) in &states {
            eprintln!(
                "Yb 4f kappa={} l={l_ip} n={n_virt_ip} core={max_outer_shells} omega_au={:.10} sigma_small_au={:.10} sigma_full_au={:.10} cbs_au={:.10} shift_from_sigma_cm={:.3} target_weight={:.8} cc_residual={:.3e} ip_residual={:.3e}",
                eng.cs.orbs[*id].kappa,
                s.omega_ip_au,
                s.e_sigma_ip_au,
                s.e_sigma_full_au,
                s.e_hole_cbs_au,
                (s.e_hole_cbs_au - s.e_sigma_full_au) * HA_TO_CM,
                s.target_weight,
                s.cc_residual,
                s.ip_residual_au,
            );
        }
    }
}

fn main() -> Result<()> {
    match std::env::args().skip(1).find(|arg| arg != "--bench").as_deref() {
        None | Some("yb174_ip_ccsd_convergence") => yb174_ip_ccsd_convergence(),
        Some(point) => anyhow::bail!("unknown convergence point {point}"),
    }
    Ok(())
}
