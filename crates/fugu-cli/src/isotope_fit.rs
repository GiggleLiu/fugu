//! Read build inputs and expose held-out isotope shift predictions as JSON.

use std::{collections::BTreeMap, fs::File, io::BufReader, path::Path};

use anyhow::{anyhow, ensure, Context, Result};
use fugu::isotope_fit::{fit_isotope_shifts_with_grounds, IsotopeFit, ShiftRow};
use fugu::nuclear_data::NuclearData;
use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
struct FitInput {
    z: u32,
    ground: Option<String>,
    #[serde(default)]
    grounds: BTreeMap<String, String>,
    rows: Vec<ShiftRow>,
}

#[derive(Serialize)]
struct Prediction {
    id: String,
    mhz: Option<f64>,
    sigma_mhz: Option<f64>,
    reason: Option<String>,
}

#[derive(Serialize)]
struct Output {
    method: [fugu::Method; 1],
    fit: IsotopeFit,
    predictions: Vec<Prediction>,
    masses_u: BTreeMap<u32, f64>,
    r2_prior_fm2: BTreeMap<u32, (f64, f64)>,
}

pub(super) fn run(rows_path: &Path, holdout: &[String]) -> Result<()> {
    fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T> {
        let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        serde_json::from_reader(BufReader::new(file))
            .with_context(|| format!("read JSON from {}", path.display()))
    }

    let mut input: FitInput = read_json(rows_path)?;
    let nuclear = NuclearData;
    let z = input.z;
    // Older single-species inputs omit the species on every row.
    if input.rows.iter().all(|row| row.species.is_empty()) {
        let species = nuclear
            .isotopes(z)
            .next()
            .map(|row| row.isotope.trim_start_matches(|c: char| c.is_ascii_digit()))
            .ok_or_else(|| anyhow!("no nuclear species for Z={z}"))?;
        for row in &mut input.rows {
            row.species = species.to_owned();
        }
    }
    if let (Some(ground), Some(first)) = (input.ground, input.rows.first()) {
        ensure!(
            input.grounds.is_empty() && input.rows.iter().all(|row| row.species == first.species),
            "use a grounds map to specify ground levels for multiple species"
        );
        input.grounds.insert(first.species.clone(), ground);
    }
    let fit = fit_isotope_shifts_with_grounds(&input.rows, &nuclear, z, holdout, &input.grounds)
        .map_err(|message| anyhow!("{message}"))?;
    let masses = nuclear.isotopes(z).map(|r| (r.a, r.mass_u.value)).collect();
    let prior =
        nuclear.isotopes(z).filter_map(|r| Some((r.a, r.squared_radius_prior()?))).collect();

    let predictions = input
        .rows
        .iter()
        .filter(|row| !fit.rows_used.contains(&row.id))
        .map(|row| {
            let (mhz, sigma_mhz, reason) =
                match fit.shift_mhz(&row.species, &row.lower, &row.upper, row.iso_a, row.iso_b) {
                    Ok((value, sigma)) => (Some(value), Some(sigma), None),
                    Err(reason) => (None, None, Some(reason)),
                };
            Prediction { id: row.id.clone(), mhz, sigma_mhz, reason }
        })
        .collect();
    let output = Output {
        method: [fugu::Method::IsotopeFit],
        fit,
        predictions,
        masses_u: masses,
        r2_prior_fm2: prior,
    };
    println!("{}", serde_json::to_string_pretty(&output)?);
    Ok(())
}
