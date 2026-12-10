//! Transition properties and fitted centroid isotope shifts.

use anyhow::{bail, ensure, Result};
use clap::Args as ClapArgs;
use serde::Serialize;

use fugu::constants::{omega_au_to_wavelength_nm, CM_TO_GHZ, HA_TO_GHZ};
use fugu::isotope_fit::IsotopeShiftData;
use fugu::uncertainty::{
    alkali_level_unc, divalent_level_unc, divalent_single_photon_drive_unc, hyperfine_level_unc,
    single_photon_drive_unc, TransitionUncertainty,
};
use fugu::{
    compute_single_photon_drive, AlkaliAtom, AtomData, DivalentAtom, HyperfineMqdtAtom,
    SinglePhotonDriveResult, StateSpec,
};

use crate::{load_species, Cli};

#[derive(ClapArgs, Debug)]
pub(super) struct Args {
    /// Isotope name (or state1 when --ab-initio-z is set)
    species: String,
    /// Initial state label (or state2 when --ab-initio-z is set)
    state1: String,
    /// Final state label (e.g. 5P3/2, 4D5/2, 70P3/2, 15_1D2)
    state2: Option<String>,
    /// Multipole order: e1 (electric dipole) or e2 (electric quadrupole)
    #[arg(long, default_value = "e1")]
    multipole: String,
    /// Optional oscillating electric field amplitude in V/m for a single-photon Rabi rate
    #[arg(long)]
    e_field_v_m: Option<f64>,
    /// Report the isotope shift relative to this mass number instead of the catalog reference
    #[arg(long)]
    isotope_reference: Option<u32>,
    /// Evaluate the shift fit alone, including fitted labels outside the electronic model
    #[arg(long)]
    isotope_shift_only: bool,
}

#[derive(Serialize)]
#[serde(untagged)]
enum Shift {
    Available {
        isotope_shift_mhz: f64,
        isotope_shift_reference: String,
        isotope_shift_sigma_mhz: f64,
        isotope_shift_rows: Vec<String>,
        isotope_shift_degrees_of_freedom: usize,
        isotope_shift_sigma_scale: f64,
        #[serde(skip_serializing_if = "Option::is_none")]
        isotope_shift_sigma_scale_basis: Option<&'static str>,
        isotope_shift_information_only: bool,
    },
    Unavailable {
        isotope_shift_reason: String,
    },
}

impl Shift {
    fn print(&self) {
        match self {
            Self::Available {
                isotope_shift_mhz,
                isotope_shift_sigma_mhz,
                isotope_shift_reference,
                isotope_shift_sigma_scale,
                isotope_shift_information_only,
                ..
            } => {
                println!("  isotope shift    {isotope_shift_mhz:+.6} ± {isotope_shift_sigma_mhz:.6} MHz relative to {isotope_shift_reference}");
                if *isotope_shift_sigma_scale > 1.0 {
                    println!("  shift uncertainty multiplied by the species Birge ratio {isotope_shift_sigma_scale:.6}");
                }
                if *isotope_shift_information_only {
                    println!(
                        "  one isotope pair in the fit, so it can only reconstruct retained groups"
                    );
                }
            }
            Self::Unavailable { isotope_shift_reason } => {
                println!("  isotope shift    {isotope_shift_reason}")
            }
        }
    }
}

#[derive(Serialize)]
struct IsotopeOutput<'a> {
    species: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    isotope_model: Option<&'a str>,
    #[serde(flatten)]
    shift: Shift,
}

#[derive(Serialize)]
struct Output<'a> {
    #[serde(flatten)]
    isotope: IsotopeOutput<'a>,
    state1: &'a str,
    state2: &'a str,
    multipole: &'a str,
    frequency_ghz: f64,
    wavelength_nm: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    unshifted_frequency_ghz: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    frequency_reference: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reduced_e1_ea0: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reduced_e2_ea02: Option<f64>,
    max_m_coupling_au: f64,
    einstein_a_s_inv: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    e_field_v_m: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    intensity_mw_cm2: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    omega_rabi_mhz: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pi_pulse_us: Option<f64>,
    uncertainty: TransitionUncertainty,
}

struct Correction {
    atom: AtomData,
    mhz: f64,
    sigma_mhz: f64,
}

fn prediction(
    data: &AtomData,
    dataset: &IsotopeShiftData,
    labels: (&str, &str),
    comparison: Option<u32>,
    holdout: &[String],
) -> Result<(Shift, Option<Correction>), String> {
    let requested = data
        .nuclear_record()
        .ok_or_else(|| format!("no evaluated nuclear data for {}", data.species))?;
    let reference = dataset.reference_atom().map_err(|err| err.to_string())?;
    let base = reference.nuclear_record().expect("catalog reference has nuclear data").a;
    let fit = dataset.fit(holdout)?;
    let (lower, upper) = labels;
    let a = comparison.unwrap_or(base);
    let scale = dataset.prediction_sigma_scale();
    let compared = fit.shift_mhz(&dataset.species, lower, upper, a, requested.a);
    let absolute = if base == requested.a || lower == upper {
        None
    } else if a == base {
        compared.as_ref().ok().copied()
    } else {
        fit.shift_mhz(&dataset.species, lower, upper, base, requested.a).ok()
    };
    let correction =
        absolute.map(|(mhz, sigma)| Correction { atom: reference, mhz, sigma_mhz: sigma * scale });
    let shift = match compared {
        Ok((shift, sigma)) => Shift::Available {
            isotope_shift_mhz: shift,
            isotope_shift_reference: format!("{a}{}", dataset.species),
            isotope_shift_sigma_mhz: sigma * scale,
            isotope_shift_rows: fit.rows_used,
            isotope_shift_degrees_of_freedom: fit.dof,
            isotope_shift_sigma_scale: scale,
            isotope_shift_sigma_scale_basis: (scale > 1.0).then_some("species Birge ratio"),
            isotope_shift_information_only: fit.information_only,
        },
        Err(reason) => Shift::Unavailable { isotope_shift_reason: reason },
    };
    Ok((shift, correction))
}

pub(super) fn run(cli: &Cli, args: &Args) -> Result<()> {
    let (requested, label1, label2) = match args.state2.as_deref() {
        Some(state2) => (Some(args.species.as_str()), args.state1.as_str(), state2),
        None if cli.ab_initio_z.is_some() => (None, args.species.as_str(), args.state1.as_str()),
        None => bail!("missing <STATE2> argument for species '{}'", args.species),
    };
    let dataset = requested
        .filter(|_| cli.atom_file.is_none() && cli.ab_initio_z.is_none())
        .and_then(IsotopeShiftData::for_species);
    let (data, isotope_model) = match load_species(cli, requested) {
        Ok(data) => (data, None),
        Err(err) => {
            let Some((dataset, isotope)) = dataset.zip(requested) else { return Err(err) };
            let (data, model) = dataset.derive_atom(isotope)?;
            (data, Some(model))
        }
    };

    let is_hyperfine = [label1, label2].iter().any(|label| label.contains("_F"));
    if is_hyperfine {
        crate::refuse_f(
            "transition",
            isotope_model.is_none()
                && !args.isotope_shift_only
                && args.isotope_reference.is_none()
                && args.e_field_v_m.is_none(),
            &[label1, label2],
        )?;
        return resolved_frequency(cli, data, label1, label2);
    }

    let parsed = if args.isotope_shift_only {
        None
    } else {
        Some((StateSpec::parse(label1)?, StateSpec::parse(label2)?))
    };
    let normal_label =
        |raw: &str| StateSpec::parse(raw).map_or_else(|_| raw.to_owned(), |s| s.display_label());
    let first = normal_label(label1);
    let second = normal_label(label2);
    let result = dataset
        .ok_or_else(|| "no isotope-shift fit for this electronic model".to_owned())
        .and_then(|dataset| {
            prediction(&data, dataset, (&first, &second), args.isotope_reference, &cli.holdout)
        });
    let (shift, correction) = match result {
        Ok(result) => result,
        Err(reason) => (Shift::Unavailable { isotope_shift_reason: reason }, None),
    };
    let out =
        IsotopeOutput { species: &data.species, isotope_model: isotope_model.as_deref(), shift };
    let Some((s1, s2)) = parsed else {
        if let Shift::Unavailable { isotope_shift_reason } = &out.shift {
            bail!("{isotope_shift_reason}");
        }
        if cli.json {
            println!("{}", serde_json::to_string_pretty(&out)?);
        } else {
            out.shift.print();
        }
        return Ok(());
    };

    let is_e2 = args.multipole.eq_ignore_ascii_case("e2");
    ensure!(
        is_e2 || args.multipole.eq_ignore_ascii_case("e1"),
        "unsupported --multipole '{}'; expected 'e1' or 'e2'",
        args.multipole
    );
    let electronic = correction.as_ref().map_or_else(|| data.clone(), |c| c.atom.clone());
    let is_one_valence = electronic.is_one_valence();
    let (mut drive, mut uncertainty, orientation) = if is_one_valence {
        let atom = AlkaliAtom::new_with_cache(electronic, crate::cache_dir_for(cli).as_deref())?;
        let lower = (s1.n, s1.l, s1.j);
        let upper = (s2.n, s2.l, s2.j);
        let drive =
            compute_single_photon_drive(&atom, lower, upper, &args.multipole, args.e_field_v_m);
        let uncertainty = single_photon_drive_unc(&atom, lower, upper, &drive);
        let orientation = correction.as_ref().map(|_| {
            (atom.energy_au(s2.n, s2.l, s2.j) - atom.energy_au(s1.n, s1.l, s1.j)).signum()
        });
        (drive, uncertainty, orientation)
    } else {
        let atom = DivalentAtom::new(electronic)?;
        let lower = atom.level(s1.n, s1.l, s1.s.round() as usize, s1.j)?;
        let upper = atom.level(s2.n, s2.l, s2.s.round() as usize, s2.j)?;
        let drive =
            atom.compute_single_photon_drive(&lower, &upper, &args.multipole, args.e_field_v_m);
        let uncertainty = divalent_single_photon_drive_unc(&atom.data, &lower, &upper, &drive);
        let orientation =
            correction.as_ref().map(|_| (upper.energy_au() - lower.energy_au()).signum());
        (drive, uncertainty, orientation)
    };
    let unshifted = correction.as_ref().map(|_| drive.frequency_ghz);
    if let Some((correction, orientation)) = correction.as_ref().zip(orientation) {
        let frequency = (orientation * drive.frequency_ghz + correction.mhz / 1000.0).abs();
        apply_frequency(
            &mut drive,
            &mut uncertainty,
            frequency,
            correction.sigma_mhz / 1000.0,
            is_e2,
        );
    }

    let states = if is_one_valence { (&first, &second) } else { (&drive.state1, &drive.state2) };
    let out = Output {
        isotope: out,
        state1: states.0,
        state2: states.1,
        multipole: &drive.multipole,
        frequency_ghz: drive.frequency_ghz,
        wavelength_nm: drive.wavelength_nm,
        unshifted_frequency_ghz: unshifted,
        frequency_reference: correction.as_ref().map(|c| c.atom.species.as_str()),
        reduced_e1_ea0: (!is_e2).then_some(drive.reduced_me_au),
        reduced_e2_ea02: is_e2.then_some(drive.reduced_me_au),
        max_m_coupling_au: drive.max_m_coupling_au,
        einstein_a_s_inv: drive.einstein_a_s_inv,
        e_field_v_m: drive.e_field_v_m,
        intensity_mw_cm2: drive.intensity_mw_cm2,
        omega_rabi_mhz: drive.omega_rabi_mhz,
        pi_pulse_us: drive.pi_pulse_us,
        uncertainty,
    };
    if cli.json {
        println!("{}", serde_json::to_string_pretty(&out)?);
    } else {
        print_output(&out, is_one_valence, is_e2);
    }
    Ok(())
}

fn resolved_frequency(cli: &Cli, data: AtomData, label1: &str, label2: &str) -> Result<()> {
    let s1 = StateSpec::parse_for_atom(label1, &data)?;
    let s2 = StateSpec::parse_for_atom(label2, &data)?;
    let (frequency, sigma) = if data.is_one_valence() {
        let atom = AlkaliAtom::new_with_cache(data.clone(), crate::cache_dir_for(cli).as_deref())?;
        let lv1 = atom.level_resolved(&s1, false)?;
        let lv2 = atom.level_resolved(&s2, false)?;
        let u1 = alkali_level_unc(&atom.data, &lv1);
        let u2 = alkali_level_unc(&atom.data, &lv2);
        (
            (lv1.binding_energy_ghz - lv2.binding_energy_ghz).abs(),
            u1.binding_energy_ghz_unc.hypot(u2.binding_energy_ghz_unc),
        )
    } else {
        let hf = HyperfineMqdtAtom::new(data.clone())?;
        let level = |state: &StateSpec| -> Result<(f64, f64)> {
            if state.f.is_some() {
                let lv = hf.level_resolved(state)?;
                Ok((lv.energy_cm, hyperfine_level_unc(&lv).binding_energy_ghz_unc))
            } else {
                let atom = DivalentAtom::new(data.clone())?;
                let lv = atom.level(state.n, state.l, state.s.round() as usize, state.j)?;
                Ok((lv.energy_cm, divalent_level_unc(&atom.data, &lv).binding_energy_ghz_unc))
            }
        };
        let (energy1, sigma1) = level(&s1)?;
        let (energy2, sigma2) = level(&s2)?;
        ((energy2 - energy1).abs() * CM_TO_GHZ, sigma1.hypot(sigma2))
    };
    let wavelength = (frequency > 0.0).then(|| omega_au_to_wavelength_nm(frequency / HA_TO_GHZ));
    if cli.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "species": data.species,
                "state1": s1.display_label(),
                "state2": s2.display_label(),
                "frequency_ghz": frequency,
                "wavelength_nm": wavelength,
                "uncertainty": {
                    "frequency_ghz_unc": sigma,
                    "wavelength_nm_unc": wavelength.map(|nm| nm * sigma / frequency),
                },
            }))?
        );
    } else {
        println!(
            "Hyperfine transition {}  {} ↔ {}",
            data.species,
            s1.display_label(),
            s2.display_label()
        );
        println!("  frequency        {frequency:.9} ± {sigma:.9} GHz");
        if let Some(wavelength) = wavelength {
            println!("  wavelength       {wavelength:.9} nm");
        }
    }
    Ok(())
}

fn apply_frequency(
    drive: &mut SinglePhotonDriveResult,
    uncertainty: &mut TransitionUncertainty,
    frequency: f64,
    sigma_ghz: f64,
    is_e2: bool,
) {
    let ratio = frequency / drive.frequency_ghz;
    drive.frequency_ghz = frequency;
    drive.wavelength_nm = omega_au_to_wavelength_nm(frequency / HA_TO_GHZ);
    drive.einstein_a_s_inv *= ratio.powi(if is_e2 { 5 } else { 3 });
    uncertainty.frequency_ghz_unc = uncertainty.frequency_ghz_unc.hypot(sigma_ghz);
    uncertainty.wavelength_nm_unc = drive.wavelength_nm * uncertainty.frequency_ghz_unc / frequency;
    if is_e2 {
        drive.omega_rabi_mhz = drive.omega_rabi_mhz.map(|rabi| rabi * ratio);
        drive.pi_pulse_us = drive.pi_pulse_us.map(|pulse| pulse / ratio);
        uncertainty.omega_rabi_mhz_unc = uncertainty.omega_rabi_mhz_unc.map(|sigma| sigma * ratio);
    }
}

fn print_output(out: &Output<'_>, one_valence: bool, is_e2: bool) {
    let kind = if one_valence { "Transition" } else { "Divalent transition" };
    println!(
        "{kind} {}  {} ↔ {}  ({})",
        out.isotope.species, out.state1, out.state2, out.multipole
    );
    println!("──────────────────────────────────────────────────────────────────────");
    println!(
        "  frequency        {:.6} ± {:.6} GHz",
        out.frequency_ghz, out.uncertainty.frequency_ghz_unc
    );
    println!(
        "  wavelength       {:.6} ± {:.6} nm",
        out.wavelength_nm, out.uncertainty.wavelength_nm_unc
    );
    if let Some((frequency, reference)) = out.unshifted_frequency_ghz.zip(out.frequency_reference) {
        println!("  before shift     {frequency:.6} GHz ({reference})");
    }
    if let Some(model) = out.isotope.isotope_model {
        println!("  isotope model    {model}");
    }
    out.isotope.shift.print();
    if is_e2 {
        println!(
            "  reduced ⟨‖Q‖⟩    {:.6} ± {:.6} e a₀²",
            out.reduced_e2_ea02.unwrap_or(0.0),
            out.uncertainty.reduced_e2_ea02_unc.unwrap_or(0.0)
        );
    } else {
        println!(
            "  reduced ⟨‖d‖⟩    {:.6} ± {:.6} e a₀",
            out.reduced_e1_ea0.unwrap_or(0.0),
            out.uncertainty.reduced_e1_ea0_unc.unwrap_or(0.0)
        );
    }
    println!(
        "  max |m⟩ coupling {:.6} {}   (Einstein A = {:.3e} s⁻¹)",
        out.max_m_coupling_au,
        if is_e2 { "e a₀²" } else { "e a₀" },
        out.einstein_a_s_inv
    );
    if let (Some(ef), Some(int), Some(rabi), Some(tpi)) =
        (out.e_field_v_m, out.intensity_mw_cm2, out.omega_rabi_mhz, out.pi_pulse_us)
    {
        println!("  drive field E₀   {:.4} V/m   (I = {:.4e} mW/cm²)", ef, int);
        println!(
            "  Rabi Ω/2π        {:.6} ± {:.6} MHz   (π-pulse = {:.4} μs)",
            rabi,
            out.uncertainty.omega_rabi_mhz_unc.unwrap_or(0.0),
            tpi
        );
    }
    println!("  est. 1σ          {}", out.uncertainty.basis);
    if !one_valence {
        if let Some(caveat) = &out.uncertainty.caveat {
            println!("  caveat           {caveat}");
        }
    }
}
