use std::path::PathBuf;

use anyhow::{bail, ensure, Result};

use fugu::pulse::{
    evaluate_cz_gate_fidelity, simulate_alkali_pulse, simulate_divalent_pulse, solve_pulse,
    AtomicPulseSpec, EvolutionMode, PulseEnvelope, PulseProblem, PulseSequence,
};
use fugu::{AlkaliAtom, DivalentAtom};

use crate::{load_species, Cli, Commands};

fn parse_envelope(raw: &str) -> Result<PulseEnvelope> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "square" => Ok(PulseEnvelope::Square),
        "gaussian" | "gauss" => Ok(PulseEnvelope::Gaussian { sigma_frac: None }),
        "blackman" => Ok(PulseEnvelope::Blackman),
        "sin2" | "sin_squared" => Ok(PulseEnvelope::Sin2),
        other => bail!(
            "unsupported pulse envelope '{other}' (expected square, gaussian, blackman, or sin2; use --pulse-json for piecewise envelopes)"
        ),
    }
}

fn parse_mode(raw: &str) -> Result<EvolutionMode> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok(EvolutionMode::Auto),
        "schrodinger" => Ok(EvolutionMode::Schrodinger),
        "lindblad" => Ok(EvolutionMode::Lindblad),
        other => bail!("unsupported mode '{other}' (expected auto, schrodinger, or lindblad)"),
    }
}

fn parse_sequence(raw: &str, wait_us: Option<f64>, phase2_rad: f64) -> Result<PulseSequence> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "single" => Ok(PulseSequence::Single),
        "ramsey" => Ok(PulseSequence::Ramsey { wait_us: wait_us.unwrap_or(0.5), phase2_rad }),
        "cz" => Ok(PulseSequence::Cz),
        other => bail!("unsupported sequence '{other}' (expected single, ramsey, or cz)"),
    }
}

fn print_pulse_result_table(header: &str, res: &fugu::pulse::PulseResult) {
    println!("{header}");
    println!("  mode:             {}", res.mode_used);
    println!("  atoms / dim:      {} / {}", res.n_atoms, res.hilbert_dim);
    println!(
        "  samples:          {} (t_final = {:.6} us)",
        res.times_us.len(),
        res.times_us.last().copied().unwrap_or(0.0)
    );
    if let Some(fid) = res.target_fidelity {
        println!("  target fidelity:  {fid:.6}");
    }
    println!("  final leakage:    {:.6e}", res.final_leakage);
    println!("  final purity:     {:.6}", res.final_purity);
    println!("  max trace error:  {:.3e}", res.max_trace_error);
    println!("  final populations:");
    for (lbl, &pop) in res.basis_labels.iter().zip(&res.final_populations) {
        println!("    |{lbl}>: {pop:.6}");
    }
    if let Some(ref two) = res.two_atom {
        if let Some(w) = two.bell_w_fidelity {
            println!("  Bell |W> fid:     {w:.6}");
        }
        if let Some(c) = two.concurrence {
            println!("  concurrence:      {c:.6}");
        }
        if let Some(d) = two.double_excitation_max {
            println!("  max P(double):    {d:.6e}");
        }
        if let Some(ref cz) = two.cz_gate {
            println!(
                "  CZ avg fidelity:  {:.6} (Bell {:.6}, φ_ctrl = {:.5} rad, leak = {:.3e})",
                cz.avg_gate_fidelity, cz.bell_fidelity, cz.controlled_phase_rad, cz.rydberg_leakage
            );
        }
    }
}

pub(crate) fn run(cli: &Cli, cache: Option<PathBuf>) -> Result<()> {
    let Commands::Pulse {
        species,
        lower,
        upper,
        atoms,
        r,
        v_rr,
        omega,
        intensity,
        detuning,
        chirp,
        phase,
        phase2,
        envelope,
        duration,
        sequence,
        wait,
        decay,
        temp,
        dephasing,
        gamma_decay,
        samples,
        mode,
        pulse_json,
    } = &cli.command
    else {
        unreachable!()
    };

    if let Some(path) = pulse_json {
        let raw = std::fs::read_to_string(path)?;
        let problem: PulseProblem = serde_json::from_str(&raw)?;
        let mut res = solve_pulse(&problem)?;
        if sequence.eq_ignore_ascii_case("cz") {
            let cz = evaluate_cz_gate_fidelity(&problem)?;
            if let Some(ref mut two) = res.two_atom {
                two.cz_gate = Some(cz);
            }
        }
        if cli.json {
            println!("{}", serde_json::to_string_pretty(&res)?);
        } else {
            print_pulse_result_table(&format!("Pulse dynamics ({})", path.display()), &res);
        }
        return Ok(());
    }

    let sp_name = species
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("missing <SPECIES> (or supply --pulse-json <PATH>)"))?;
    let lo_name = lower
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("missing <LOWER> state (or supply --pulse-json <PATH>)"))?;
    let hi_name = upper
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("missing <UPPER> state (or supply --pulse-json <PATH>)"))?;
    ensure!(matches!(*atoms, 1 | 2), "--atoms must be 1 or 2 (got {atoms})");

    let spec = AtomicPulseSpec {
        lower: lo_name.to_string(),
        upper: hi_name.to_string(),
        n_atoms: *atoms,
        r_um: *r,
        v_rr_mhz: *v_rr,
        omega_mhz: *omega,
        intensity_w_cm2: *intensity,
        detuning_mhz: *detuning,
        chirp_mhz_per_us: *chirp,
        phase_rad: *phase,
        envelope: parse_envelope(envelope)?,
        duration_us: *duration,
        sequence: parse_sequence(sequence, *wait, *phase2)?,
        include_decay: *decay,
        temp_k: *temp,
        gamma_decay_us_inv: *gamma_decay,
        dephasing_us_inv: *dephasing,
        samples: *samples,
        mode: parse_mode(mode)?,
        theta_deg: 0.0,
        b_field_gauss: 0.0,
        e_field_v_cm: 0.0,
    };

    let data = load_species(cli, Some(sp_name))?;
    let outcome = if data.is_one_valence() {
        let atom = AlkaliAtom::new_with_cache(data, cache.as_deref())?;
        simulate_alkali_pulse(&atom, &spec)?
    } else {
        let atom = DivalentAtom::new(data)?.with_cache_dir(cache);
        simulate_divalent_pulse(&atom, &spec)?
    };

    if cli.json {
        println!("{}", serde_json::to_string_pretty(&outcome)?);
    } else {
        let header = format!(
            "Pulse dynamics: {} {} <-> {} (λ = {:.4} nm, Ω/2π = {:.4} MHz, Δ/2π = {:.4} MHz{}{})",
            outcome.species,
            outcome.lower,
            outcome.upper,
            outcome.transition_wavelength_nm,
            outcome.omega_mhz,
            outcome.detuning_mhz,
            outcome.r_um.map(|rv| format!(", R = {rv:.3} um")).unwrap_or_default(),
            outcome.v_rr_mhz.map(|v| format!(", V_rr/h = {v:.3} MHz")).unwrap_or_default(),
        );
        print_pulse_result_table(&header, &outcome.result);
    }
    Ok(())
}
