//! Bounded, cold CCSD response diagnostic. Keep the deadline at the CLI
//! process boundary so abandoning a calculation cannot leave library tasks.
use std::sync::mpsc;
use std::time::{Duration, Instant};

use anyhow::{ensure, Context, Result};
use fugu::dcb::cc::{cc_dispersion_from_curves, compute_cc_imag_curves};
use fugu::{validate_closed_core, CcConfig, DcbConfig, Method};

const MIB: u64 = 1024 * 1024;

// Estimate dense storage before building the radial grid. Count every
// occupied shell before the energy cutoff and ignore parity reductions.
// Saturating arithmetic makes impossible dimensions fail the budget check.
fn workspace(cfg: &CcConfig, limit: u64) -> Result<u64> {
    let electrons = cfg.z.checked_sub(cfg.ion_charge).context("ion charge exceeds Z")?;
    ensure!(
        electrons > 0 && electrons.is_multiple_of(2),
        "CCSD dispersion requires a closed-shell reference"
    );
    let occupied = validate_closed_core(cfg.z, cfg.ion_charge).map_err(anyhow::Error::msg)?;
    ensure!(
        cfg.l_max >= 1 && cfg.n_fno >= 1 && cfg.n_spans >= 4,
        "CCSD dispersion needs l-max >= 1, n-virt >= 1 and n-spans >= 4"
    );
    let occupied_l = occupied.iter().map(|o| o.1).max().unwrap_or(0);
    let l = cfg.l_max.max(occupied_l) as u64;
    let channels = l.saturating_mul(2).saturating_add(1);
    let order = DcbConfig::standard(cfg.z, cfg.mass_number, cfg.ion_charge).order_k as u64;
    let points =
        (cfg.n_spans as u64).saturating_mul(order.max(l.saturating_add(3)).saturating_add(2));
    let holes = occupied.len() as u64;
    let retained = cfg.n_fno as u64;
    // cc_reference builds at least 24 virtuals per channel before FNO reduction.
    let orbitals =
        holes.saturating_add(channels.saturating_mul(retained.saturating_add(1).max(24)));
    let product = |dims: &[u64]| dims.iter().copied().fold(8u64, u64::saturating_mul);
    let radial = product(&[channels, points, points]);
    let factors = product(&[channels, orbitals, orbitals, points]);
    // Each hole has j <= occupied_l + 1/2. Their pair rank ranges from
    // at least zero to at most 2*occupied_l + 1, independent of virtuals.
    let hole_ranks = 2 * occupied_l as u64 + 2;
    // For each hole-pair rank at most three particle ranks couple to J=1.
    // Count both real components at every node and the shifted Krylov basis.
    let pairs = |n: u64| n.saturating_mul(n.saturating_add(1)) / 2;
    let particles = channels.saturating_mul(retained);
    let singles = holes.saturating_mul(particles);
    let doubles =
        pairs(holes).saturating_mul(pairs(particles)).saturating_mul(hole_ranks).saturating_mul(3);
    let response = product(&[singles.saturating_add(doubles), 2 * (16 + 24) + 256]);
    let total = radial.saturating_add(factors).saturating_add(response);
    ensure!(
        total <= limit * MIB,
        "CCSD C6 workspace estimate {} MiB exceeds {limit} MiB budget ({} grid points, {channels} channels, {holes} occupied orbitals, {particles} retained virtuals). Reduce --l-max, --n-virt or --n-spans",
        total.div_ceil(MIB), points
    );
    Ok(total)
}

// Linux reports the process high-water mark in KiB. Other systems may
// have no such counter, in which case the JSON field stays null.
fn peak_rss_bytes() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let peak = status.lines().find_map(|line| line.strip_prefix("VmHWM:"))?;
    peak.split_whitespace().next()?.parse::<u64>().ok()?.checked_mul(1024)
}

pub(super) fn run(json: bool, cfg: CcConfig, timeout_ms: u64, memory_mib: u64) -> Result<()> {
    let start = Instant::now();
    let timeout = Duration::from_millis(timeout_ms);
    let estimate = workspace(&cfg, memory_mib)?;
    let (tx, rx) = mpsc::sync_channel(1);
    let input = cfg.clone();
    // No disk writes or output from the worker. Returning an error from
    // main terminates the worker even during a long native solver call.
    std::thread::Builder::new().name("cc-dispersion".into()).spawn(move || {
        let result = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .map_err(anyhow::Error::from)
            .and_then(|pool| pool.install(|| compute_cc_imag_curves(&input, None)))
            .and_then(|curves| cc_dispersion_from_curves(&curves, &curves));
        let _ = tx.send(result);
    })?;
    let deadline_error =
        || anyhow::anyhow!("CCSD C6 time budget exceeded ({timeout_ms} ms including setup)");
    let result =
        rx.recv_timeout(timeout.saturating_sub(start.elapsed())).map_err(|e| match e {
            mpsc::RecvTimeoutError::Timeout => deadline_error(),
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
        out["basis"] = serde_json::json!({
            "z": cfg.z, "mass_number": cfg.mass_number, "ion_charge": cfg.ion_charge,
            "l_max": cfg.l_max, "n_virt": cfg.n_fno, "n_spans": cfg.n_spans,
            "r_max": cfg.r_max.unwrap_or(30.), "core_min_ha": cfg.core_min_energy_au,
            "breit": cfg.breit, "qed": cfg.qed,
        });
        out["resources"] = serde_json::json!({
            "wall_time_s": elapsed.as_secs_f64(), "timeout_ms": timeout_ms,
            "estimated_workspace_bytes": estimate, "workspace_limit_mib": memory_mib,
            "peak_rss_bytes": peak_rss_bytes(), "workers": 1, "cache": "disabled",
            "atom_solves": 1, "frequency_nodes": result.n_quad_coarse + result.n_quad,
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
            "Cold solve {:.3} s, estimated workspace {} MiB",
            elapsed.as_secs_f64(),
            estimate.div_ceil(MIB)
        );
        println!("{note}");
    }
    Ok(())
}
