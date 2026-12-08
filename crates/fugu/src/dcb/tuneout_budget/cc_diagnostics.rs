use crate::dcb::all_order::{outer_core_energy_cutoff, principal_ccsd_vertex, LccsdConfig};
use crate::{DcbConfig, DiracFockAtom};

#[test]
#[ignore = "heavy l_cc=4 n_virt=18 CCSD vertex diagnostic for K, Rb and Cs"]
fn principal_ccsd_vertex_heavy_diagnostics() {
    principal_vertex_diagnostics(4, 18);
}

#[test]
#[ignore = "smaller virtual-space sensitivity for the K, Rb and Cs diagnostics"]
fn principal_ccsd_vertex_small_diagnostics() {
    principal_vertex_diagnostics(2, 6);
}

fn principal_vertex_diagnostics(l_max: usize, n_virt_per_kappa: usize) {
    for (z, mass, frozen_pm) in [(19, 39, -0.628770), (37, 87, -0.392613), (55, 133, -3.540041)] {
        let mut dc = DcbConfig::standard(z, Some(mass), 1);
        dc.l_max = 4;
        dc.n_spans = 38;
        dc.r_max = 45.;
        let df = DiracFockAtom::solve(dc);
        let cfg = LccsdConfig {
            l_max,
            n_virt_per_kappa,
            k_max: 2 * l_max,
            kernel_rank_tol: 1e-10,
            core_min_energy_au: outer_core_energy_cutoff(&df, 3),
            tol: 1e-6,
            max_iters: 60,
            mixing: 0.6,
        };
        eprintln!(
            "starting CCSD Z={z} l_cc={l_max} nvirt={n_virt_per_kappa} core cutoff {:?}",
            cfg.core_min_energy_au
        );
        let result = principal_ccsd_vertex(&df, &cfg).unwrap();
        eprintln!(
            "CCSD Z={z} convergence {:?} linked_norms {:?} singles_norms {:?}",
            result.convergence, result.linked_norms, result.singles_norms
        );
        for line in &result.lines {
            eprintln!("CCSD Z={z} bare={} common={} sr={} n={} norm_ratio_minus_one={} unresolved={} full={} blocks={:?}",line.z_df,line.common,line.z_sr,line.z_n,line.differential_norm,line.unresolved,line.full.d_sd_au,line.full.blocks);
            assert!(
                (line.common + line.z_sr + line.z_n + line.unresolved - line.full.d_sd_au).abs()
                    < 1e-11
            );
        }
        super::tests::cc_rows(
            z,
            &df,
            &result,
            (l_max == 4 && n_virt_per_kappa == 18).then_some(frozen_pm),
        );
    }
}
