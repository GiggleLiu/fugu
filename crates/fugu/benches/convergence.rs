use anyhow::Result;
use fugu::dcb::dirac_fock::DcbConfig;
use fugu::dcb::ip_ccsd::CbsIpHoleConfig;
use fugu::dcb::rpa4c::Rpa4cWorkspace;
use fugu::dcb::sigma_inf::{SigmaInfConfig, SigmaInfEngine};
use fugu::dcb::tuneout_budget::TuneOutRow;
use fugu::{load_atom, DiracFockAtom};
#[path = "../tests/data/hyperfine_composite.rs"]
mod hyperfine_composite;
#[path = "../tests/data/tuneout_cbs_sweep.rs"]
mod tuneout_cbs_sweep;
// The diagnostics use a subset of the shared spectroscopy inputs.
#[allow(dead_code)]
#[path = "../tests/data/tuneout_support.rs"]
mod tuneout_support;
use hyperfine_composite::hyperfine_isotopes::ISOTOPES;
use hyperfine_composite::{composite_full_atom, run_composite};
use tuneout_cbs_sweep::run_grid;
use tuneout_support::tuneout_measurements::measurements;
use tuneout_support::{build_model, ground_options, print_row};

use fugu::dcb::all_order::{PrincipalCcMethod, PrincipalCcsdVertex};
use fugu::dcb::tuneout_budget::TuneOutOptions;
use tuneout_support::{model_from_df, resolved_options};

use fugu::dcb::all_order::{outer_core_energy_cutoff, principal_ccsd_vertex, LccsdConfig};

const METHODS: &[PrincipalCcMethod] = &[
    PrincipalCcMethod::Lccsd,
    PrincipalCcMethod::Sdpt,
    PrincipalCcMethod::Ccsd,
    PrincipalCcMethod::CcsdTriplesS1,
];

fn principal_ccsd_vertex_heavy_diagnostics() {
    principal_vertex_diagnostics(4, 18);
}

fn principal_ccsd_vertex_small_diagnostics() {
    principal_vertex_diagnostics(2, 6);
}

fn principal_vertex_diagnostics(l_max: usize, n_virt_per_kappa: usize) {
    for (z, mass) in [(19, 39), (37, 87), (55, 133)] {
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
        cc_rows(z, &df, &result);
    }
}
fn cc_rows(z: u32, df: &DiracFockAtom, cc: &PrincipalCcsdVertex) {
    let m = measurements()
        .into_iter()
        .find(|m| load_atom(m.species).unwrap().z.value as u32 == z)
        .unwrap();
    let model = model_from_df(&m, df, false, 3);
    let ws = Rpa4cWorkspace::new(df, 1);
    let base = ground_options(&m, m.f);
    let full = base.clone().with_ccsd_vertex(cc);
    let static_rpa = ws.solve_real(0., None);
    assert!(static_rpa.converged);
    let static_d = [&model.br_p1_spec[0], &model.br_p3_spec[0]]
        .map(|p| static_rpa.reduced_matrix_element(df, p, &model.br_s));
    let substitute = TuneOutOptions {
        vertex_au: std::array::from_fn(|k| cc.lines[k].full.d_sd_au - static_d[k]),
        ..base.clone()
    };
    let rows = [
        ("cc-static-replacement", substitute),
        ("cc-base", base.clone()),
        ("cc-SR", TuneOutOptions { norm_delta: [0.; 2], ..full.clone() }),
        ("cc-N", TuneOutOptions { vertex_au: [0.; 2], ..full.clone() }),
        ("cc-SR+N", full.clone()),
        (
            "cc-full-N-diagnostic",
            TuneOutOptions {
                norm_delta: cc.lines.each_ref().map(|d| d.full.norm_factor - 1.),
                ..base.clone()
            },
        ),
        (
            "cc-resolved",
            TuneOutOptions { excited_hfs: resolved_options(&m, m.f).excited_hfs, ..full.clone() },
        ),
    ];
    for (label, opts) in rows {
        print_row(m.species, label, &model.tune_out_budget(df, &ws, &opts).unwrap());
    }
    let ws = Rpa4cWorkspace::new_with_gaunt(df, 1);
    let combined_lines = model.principal_line_vertices(df, &ws, &full).unwrap();
    eprintln!("LINES {} cc-gaunt {combined_lines:?}", m.species);
    for (label, opts) in [
        ("cc-gaunt", full.clone()),
        (
            "cc-gaunt-resolved",
            TuneOutOptions { excited_hfs: resolved_options(&m, m.f).excited_hfs, ..full },
        ),
    ] {
        let row = model.tune_out_budget(df, &ws, &opts).unwrap();
        print_row(m.species, label, &row);
    }
}

fn assert_resolved(row: &TuneOutRow, d_cm: [f64; 2]) {
    assert!((1e7 / d_cm[1]..1e7 / d_cm[0]).contains(&row.wavelength_nm));
    assert!(row.alpha_scalar_au().abs() < 2e-8);
    assert!(row.strength_ratio.is_finite() && row.strength_ratio > 0.);
}

fn basis_qed_and_residue() {
    for measurement in measurements() {
        let species = measurement.species;
        let options = ground_options(&measurement, measurement.f);
        let (df, model) = build_model(&measurement, 38, true);
        let workspace = Rpa4cWorkspace::new(&df, 1);
        let baseline = model.tune_out_budget(&df, &workspace, &options).unwrap();
        assert_resolved(&baseline, measurement.d_cm);
        print_row(species, "38 spans, QED on", &baseline);

        for (spans, qed, label) in [
            (32, true, "32 spans, QED on"),
            (44, true, "44 spans, QED on"),
            (38, false, "38 spans, QED off"),
        ] {
            let (trial_df, trial_model) = build_model(&measurement, spans, qed);
            let trial_workspace = Rpa4cWorkspace::new(&trial_df, 1);
            let row = trial_model.tune_out_budget(&trial_df, &trial_workspace, &options).unwrap();
            assert_resolved(&row, measurement.d_cm);
            print_row(species, label, &row);
            let delta_pm = (row.wavelength_nm - baseline.wavelength_nm) * 1e3;
            let delta_ratio = row.strength_ratio - baseline.strength_ratio;
            let delta_epsilon = row.epsilon - baseline.epsilon;
            println!(
                "{species} {label}: delta_lambda_pm={delta_pm:+.9} delta_R={delta_ratio:+.9e} delta_epsilon={delta_epsilon:+.9e}"
            );
            assert!(delta_pm.abs() < 1e3, "{species} {label}: {delta_pm} pm");
            assert!(delta_ratio.abs() < 0.05, "{species} {label}: {delta_ratio}");
        }

        let engine = SigmaInfEngine::build(
            &df,
            SigmaInfConfig { l_max: 3, n_brueckner_orbs: 14, ..SigmaInfConfig::default() },
        );
        let orbitals = [
            (&model.br_s, model.lambda_s),
            (&model.br_p1_spec[0], model.lambda_p1),
            (&model.br_p3_spec[0], model.lambda_p3),
        ];
        let mut estimates = [([0.; 3], baseline.wavelength_nm); 2];
        for (index, step) in [1e-4, 5e-5].into_iter().enumerate() {
            let residue = orbitals.map(|(orbital, scale)| {
                engine.brueckner_residue(&df, orbital, scale, step).unwrap()
            });
            assert!(residue.iter().all(|z| z.is_finite() && *z > 0.));
            let [z_s, z_p1, z_p3] = residue;
            let amplitude_factor = [z_p1, z_p3].map(|z_p| (z_s * z_p).sqrt());
            let mut derivative_options = options.clone();
            derivative_options.norm_delta = amplitude_factor.map(|factor| factor - 1.);
            let row = model.tune_out_budget(&df, &workspace, &derivative_options).unwrap();
            assert_resolved(&row, measurement.d_cm);
            print_row(species, "derivative-only normalization", &row);
            println!(
                "{species} derivative step={step:.1e} Ha: Z={residue:.10?} M_factors={amplitude_factor:.10?} S={:?} ratio_factor={:.10} delta_lambda_pm={:+.9}",
                row.even_au.map(|matrix_element| matrix_element.powi(2)),
                z_p3 / z_p1,
                (row.wavelength_nm - baseline.wavelength_nm) * 1e3
            );
            estimates[index] = (residue, row.wavelength_nm);
        }

        let [(coarse_residue, coarse_root), (fine_residue, fine_root)] = estimates;
        for (coarse, fine) in coarse_residue.into_iter().zip(fine_residue) {
            assert!((coarse / fine - 1.).abs() < 2e-6, "{species}: residue differs by step size");
        }
        assert!(
            (coarse_root - fine_root).abs() < 1e-5,
            "{species}: derivative-only root differs by step size"
        );
    }
}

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
    // Vary one cutoff at a time.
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
            eprintln!("Yb 4f kappa={} l={l_ip} n={n_virt_ip} core={max_outer_shells} omega_au={:.10} sigma_small_au={:.10} sigma_full_au={:.10} cbs_au={:.10} shift_from_sigma_cm={:.3} target_weight={:.8} cc_residual={:.3e} ip_residual={:.3e}",
                eng.cs.orbs[*id].kappa, s.omega_ip_au, s.e_sigma_ip_au, s.e_sigma_full_au,
                s.e_hole_cbs_au, (s.e_hole_cbs_au-s.e_sigma_full_au)*HA_TO_CM,
                s.target_weight, s.cc_residual, s.ip_residual_au);
        }
    }
}

fn gaunt_heavy_timing() {
    for (z, mass) in [(37, 87), (55, 133)] {
        let df = DiracFockAtom::solve(DcbConfig::standard(z, Some(mass), 1));
        for with_gaunt in [false, true] {
            let start = std::time::Instant::now();
            let ws = if with_gaunt {
                Rpa4cWorkspace::new_with_gaunt(&df, 1)
            } else {
                Rpa4cWorkspace::new(&df, 1)
            };
            let setup = start.elapsed();
            let sol = ws.solve_real(0.058, None);
            let solve = start.elapsed() - setup;
            let val = |k| &df.spectrum[&k][df.n_core_by_kappa.get(&k).copied().unwrap_or(0)];
            let d = sol.reduced_matrix_element(&df, val(1), val(-1));
            eprintln!("residual_gaunt={with_gaunt} Z={z}: setup={setup:?}, response={solve:?}, vertex={:?}, iterations={}, residual={:.3e}, D={d:.8}",start.elapsed()-setup-solve,sol.iterations,sol.final_residual);
            assert!(sol.converged && d.is_finite());
        }
    }
}

fn cbs_hyperfine_core_shell_convergence() {
    use fugu::dcb::all_order::{outer_core_energy_cutoff, LccsdConfig};
    for atom in ISOTOPES.iter().filter(|a| a.z == 11 || a.z == 37) {
        let (df, full) = composite_full_atom(atom);
        let states: Vec<_> = atom.levels.iter().map(|&(_, k, _)| (k, 0)).collect();
        // Sodium has only four occupied relativistic subshells; include a
        // three-subshell case to remove its 1s shell explicitly.
        let mut cuts = vec![
            ("five", outer_core_energy_cutoff(&df, 5)),
            ("eight", outer_core_energy_cutoff(&df, 8)),
            ("minus60", Some(-60.0)),
            ("all", None),
        ];
        if atom.z == 11 {
            cuts = vec![("three", outer_core_energy_cutoff(&df, 3)), ("all", None)];
        }
        for (name, cut) in cuts {
            let cfg = LccsdConfig {
                l_max: 3,
                k_max: 6,
                n_virt_per_kappa: 8,
                core_min_energy_au: cut,
                max_iters: 80,
                tol: 1e-7,
                ..Default::default()
            };
            run_composite(atom, &df, &full, name, &states, &cfg).unwrap();
        }
    }
}

fn cbs_basis_convergence() -> Result<()> {
    run_grid(
        &[(4, 14, true), (4, 18, false), (5, 12, true), (5, 14, true), (5, 16, true)],
        METHODS,
        38,
    )?;
    Ok(())
}

fn cbs_bspline_convergence() -> Result<()> {
    run_grid(&[(4, 12, true)], METHODS, 44)?;
    Ok(())
}

fn main() -> Result<()> {
    match std::env::args().skip(1).find(|arg| arg != "--bench").as_deref() {
        None | Some("gaunt_heavy_timing") => gaunt_heavy_timing(),
        Some("principal_ccsd_vertex_heavy_diagnostics") => {
            principal_ccsd_vertex_heavy_diagnostics()
        }
        Some("principal_ccsd_vertex_small_diagnostics") => {
            principal_ccsd_vertex_small_diagnostics()
        }
        Some("basis_qed_and_residue") => basis_qed_and_residue(),
        Some("yb174_ip_ccsd_convergence") => yb174_ip_ccsd_convergence(),
        Some("cbs_basis_convergence") => return cbs_basis_convergence(),
        Some("cbs_bspline_convergence") => return cbs_bspline_convergence(),
        Some("cbs_hyperfine_core_shell_convergence") => cbs_hyperfine_core_shell_convergence(),
        Some(point) => anyhow::bail!("unknown convergence point {point}"),
    }
    Ok(())
}
