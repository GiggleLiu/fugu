//! Evaluated nuclear properties and their provenance for the isotopes in the data set.

use std::sync::OnceLock;

use serde::{de, Deserialize, Deserializer};

#[derive(Debug, Clone, Deserialize)]
pub struct NuclearValue {
    #[serde(deserialize_with = "number")]
    pub value: f64,
    #[serde(default, deserialize_with = "optional_number")]
    pub sigma: Option<f64>,
    pub printed: String,
    pub source: String,
    pub locator: String,
}

#[derive(Debug, Deserialize)]
struct Spin {
    #[serde(flatten)]
    measurement: NuclearValue,
    parity: String,
}

#[derive(Debug, Deserialize)]
struct TableRow {
    isotope: String,
    #[serde(rename = "Z")]
    z: u32,
    #[serde(rename = "A")]
    a: u32,
    mass_u: NuclearValue,
    spin: Spin,
    #[serde(rename = "mu_N")]
    mu_n: Option<NuclearValue>,
    #[serde(rename = "Q_barn")]
    q_barn: Option<NuclearValue>,
    r_rms_fm: Option<NuclearValue>,
    abundance_percent: Option<NuclearValue>,
}

#[derive(Debug)]
pub struct NuclearRecord {
    pub isotope: String,
    pub z: u32,
    pub a: u32,
    pub mass_u: NuclearValue,
    pub spin: NuclearValue,
    pub parity: String,
    pub mu_n: Option<NuclearValue>,
    pub q_barn: Option<NuclearValue>,
    pub r_rms_fm: Option<NuclearValue>,
    pub abundance_percent: Option<NuclearValue>,
}

impl NuclearRecord {
    pub fn squared_radius_prior(&self) -> Option<(f64, f64)> {
        let radius = self.r_rms_fm.as_ref()?;
        let r = radius.value;
        Some((r * r, 2.0 * r * radius.sigma?))
    }
}

pub struct NuclearData;

impl NuclearData {
    pub fn isotopes(&self, z: u32) -> impl Iterator<Item = &'static NuclearRecord> {
        Self::records().iter().filter(move |row| row.z == z)
    }

    pub fn get(z: u32, a: u32) -> Option<&'static NuclearRecord> {
        Self::records().iter().find(|row| row.z == z && row.a == a)
    }

    pub(crate) fn for_species(species: &str) -> Option<(&'static NuclearRecord, u32)> {
        let species = species.trim();
        let (isotope, charge) = species.strip_suffix('+').map_or((species, 0), |base| (base, 1));
        let record =
            Self::records().iter().find(|row| row.isotope.eq_ignore_ascii_case(isotope))?;
        Some((record, charge))
    }

    fn records() -> &'static [NuclearRecord] {
        static TABLE: OnceLock<Vec<NuclearRecord>> = OnceLock::new();
        TABLE.get_or_init(|| {
            #[cfg(feature = "embedded-data")]
            let raw = include_str!("../../../atoms/nuclear.json");
            #[cfg(not(feature = "embedded-data"))]
            let raw = "[]";

            serde_json::from_str::<Vec<TableRow>>(raw)
                .expect("invalid embedded nuclear data")
                .into_iter()
                .map(NuclearRecord::from)
                .collect()
        })
    }
}

impl From<TableRow> for NuclearRecord {
    fn from(row: TableRow) -> Self {
        let mut abundance_percent = row.abundance_percent;
        if let Some(abundance) = abundance_percent.as_mut().filter(|a| a.sigma.is_none()) {
            // NUBASE gives the uncertainty in units of the last digit of
            // the printed percentage.
            abundance.sigma = abundance
                .printed
                .strip_prefix("IS=")
                .and_then(|text| text.split_once(' '))
                .and_then(|(value, sigma)| {
                    let decimals = value.split_once('.').map_or(0, |(_, fraction)| fraction.len());
                    sigma
                        .trim()
                        .parse::<f64>()
                        .ok()
                        .map(|sigma| sigma / 10_f64.powi(decimals as i32))
                });
        }
        Self {
            isotope: row.isotope,
            z: row.z,
            a: row.a,
            mass_u: row.mass_u,
            spin: row.spin.measurement,
            parity: row.spin.parity,
            mu_n: row.mu_n,
            q_barn: row.q_barn,
            r_rms_fm: row.r_rms_fm,
            abundance_percent,
        }
    }
}

fn parse_number<E: de::Error>(text: &str) -> Result<f64, E> {
    let parse = |s: &str| s.parse::<f64>().map_err(de::Error::custom);
    let value = match text.split_once('/') {
        Some((numerator, denominator)) => parse(numerator)? / parse(denominator)?,
        None => parse(text)?,
    };
    if value.is_finite() {
        Ok(value)
    } else {
        Err(E::custom(format!("non-finite nuclear quantity {text:?}")))
    }
}

fn number<'de, D: Deserializer<'de>>(de: D) -> Result<f64, D::Error> {
    let raw = String::deserialize(de)?;
    parse_number(&raw)
}

fn optional_number<'de, D: Deserializer<'de>>(de: D) -> Result<Option<f64>, D::Error> {
    Option::<String>::deserialize(de)?.as_deref().map(parse_number).transpose()
}

#[cfg(all(test, feature = "embedded-data"))]
#[path = "unit_tests/nuclear_data.rs"]
mod tests;
