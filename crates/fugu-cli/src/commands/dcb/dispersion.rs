//! Bounded, cold CCSD response diagnostic. Enforces checked library workspace
//! preflight, cooperative cancellation, and a process wall-clock boundary.
use std::sync::mpsc;
use std::time::{Duration, Instant};

use anyhow::Result;
use fugu::dcb::cc::{
    cc_dispersion_from_curves, check_cc_dispersion_budget, compute_cc_imag_curves_bounded,
    CancelToken, ResourceBudget,
};
use fugu::{CcConfig, Method};

const MIB: u64 = 1024 * 1024;

pub(super) fn run(json: bool, cfg: CcConfig, timeout_ms: u64, memory_mib: u64) -> Result<()> {
    let start = Instant::now();
    let timeout = Duration::from_millis(timeout_ms);
    let budget = ResourceBudget {
        memory_limit_bytes: memory_mib.saturating_mul(MIB),
        wall_timeout_ms: Some(timeout_ms),
    };
    let estimate = check_cc_dispersion_budget(&cfg, budget)?;
    let cancel = CancelToken::new();
    let worker_cancel = cancel.clone();
    let (tx, rx) = mpsc::sync_channel(1);
    let input = cfg.clone();
    // No disk writes or output from the worker. Cooperative cancellation plus
    // returning an error from main stops work cleanly without partial cache files.
    std::thread::Builder::new().name("cc-dispersion".into()).spawn(move || {
        let result = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .map_err(anyhow::Error::from)
            .and_then(|pool| {
                pool.install(|| {
                    compute_cc_imag_curves_bounded(&input, None, budget, Some(&worker_cancel))
                })
            })
            .and_then(|(curves, usage)| Ok((cc_dispersion_from_curves(&curves, &curves)?, usage)));
        let _ = tx.send(result);
    })?;
    let deadline_error =
        || anyhow::anyhow!("CCSD C6 time budget exceeded ({timeout_ms} ms including setup)");
    let (result, usage) =
        rx.recv_timeout(timeout.saturating_sub(start.elapsed())).map_err(|e| match e {
            mpsc::RecvTimeoutError::Timeout => {
                cancel.cancel();
                deadline_error()
            }
            mpsc::RecvTimeoutError::Disconnected => {
                anyhow::anyhow!("CCSD C6 worker stopped without a result")
            }
        })??;
    let elapsed = start.elapsed();
    if elapsed > timeout {
        return Err(deadline_error());
    }
    let note = "Experimental CCSD response. Method uncertainty unavailable. Quadrature spread measures integration sensitivity only.";
    if json {
        let mut out = crate::with_methods(
            result,
            &[Method::Ccsd, Method::CcsdResponse, Method::CasimirPolder],
        )?;
        let recoil_mass_amu = (cfg.recoil != fugu::RecoilMode::None).then(|| {
            fugu::DcbConfig::standard(cfg.z, cfg.mass_number, cfg.ion_charge).nuclear_mass_amu
        });
        out["basis"] = serde_json::json!({
            "z": cfg.z, "mass_number": cfg.mass_number, "ion_charge": cfg.ion_charge,
            "l_max": cfg.l_max, "n_virt": cfg.n_fno, "n_spans": cfg.n_spans,
            "r_max": cfg.r_max.unwrap_or(30.), "core_min_ha": cfg.core_min_energy_au,
            "breit": cfg.breit, "recoil": cfg.recoil, "recoil_mass_amu": recoil_mass_amu,
            "qed": cfg.qed,
        });
        out["resources"] = serde_json::json!({
            "setup_time_s": usage.setup_time_s,
            "solve_time_s": usage.solve_time_s,
            "wall_time_s": elapsed.as_secs_f64(),
            "timeout_ms": timeout_ms,
            "estimated_workspace_bytes": estimate.total_bytes,
            "limiting_dimension": estimate.limiting_dimension,
            "workspace_limit_mib": memory_mib,
            "peak_rss_bytes": usage.peak_rss_bytes,
            "workers": usage.workers,
            "cache": usage.cache_status,
            "atom_solves": 1,
            "frequency_nodes": result.n_quad_coarse + result.n_quad,
            "observables": usage.observables,
        });
        out["validity"] =
            "Field-free homonuclear closed-shell ground states in a finite basis".into();
        out["model_discrepancy_status"] = "model_discrepancy_unquantified".into();
        out["uncertainty_status"] = "unavailable".into();
        out["uncertainty_note"] = note.into();
        println!("{}", serde_json::to_string_pretty(&out)?);
    } else {
        println!(
            "Homonuclear ground-state C6 (Z={}, charge={}) = {:.9} E_h a0^6",
            cfg.z, cfg.ion_charge, result.c6_au
        );
        println!("Static CCSD polarizability = {:.9} a0^3", result.atom1.ground_alpha0_ccsd_au);
        println!("Quadrature spread = {:.3e} E_h a0^6", result.quadrature_spread_au);
        println!(
            "Cold solve {:.3} s (setup {:.3} s, solve {:.3} s), estimated workspace {} MiB (limiting: {})",
            elapsed.as_secs_f64(),
            usage.setup_time_s,
            usage.solve_time_s,
            estimate.total_bytes.div_ceil(MIB),
            estimate.limiting_dimension,
        );
        println!("{note}");
    }
    Ok(())
}
