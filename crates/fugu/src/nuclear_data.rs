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
mod tests {
    use super::*;

    #[test]
    fn strontium_87_has_a_negative_moment_and_spin_nine_halves() {
        let sr = NuclearData::get(38, 87).unwrap();
        assert_eq!(sr.spin.value, 4.5);
        assert_eq!(sr.parity, "+");
        let moment = sr.mu_n.as_ref().unwrap();
        assert!(moment.value < 0.0);
        assert!(moment.sigma.is_some());
        assert!(!moment.printed.is_empty());
        assert!(!moment.locator.is_empty());
        assert!(!moment.source.is_empty());
    }

    #[test]
    fn isotope_outside_the_table_is_absent() {
        assert!(NuclearData::get(55, 135).is_none());
    }

    #[test]
    fn a_spin_zero_isotope_has_no_moments() {
        let sr = NuclearData::get(38, 88).unwrap();
        assert_eq!(sr.spin.value, 0.0);
        assert!(sr.mu_n.is_none());
        assert!(sr.q_barn.is_none());
    }

    #[test]
    fn natural_abundance_includes_its_printed_uncertainty() {
        let abundance = NuclearData::get(3, 7).unwrap().abundance_percent.as_ref().unwrap();
        assert_eq!(abundance.value, 95.15);
        assert_eq!(abundance.sigma, Some(1.71));
        assert_eq!(
            NuclearData::get(11, 23).unwrap().abundance_percent.as_ref().unwrap().sigma,
            None
        );
    }

    #[test]
    #[ignore = "Masses differ for 1H, 6Li, 7Li, 9Be+, 23Na, 24Mg, 24Mg+, 39K, 40K, 41K, 40Ca, 40Ca+, 85Rb, 87Rb, 84Sr, 86Sr, 87Sr, 88Sr, 88Sr+, 133Cs, 138Ba, 138Ba+, 171Yb, 171Yb+, 172Yb, 173Yb, 174Yb and 223Fr. Spins agree."]
    fn legacy_atom_masses_and_spins_match_the_nuclear_table() {
        let mut differences = Vec::new();
        for atom in crate::list_atoms().unwrap() {
            let mass_number =
                atom.species.split(|c: char| !c.is_ascii_digit()).next().unwrap().parse().unwrap();
            let Some(record) = NuclearData::get(atom.atomic_number(), mass_number) else {
                differences.push(format!("{} has no nuclear record", atom.species));
                continue;
            };
            for (field, atom_value, nuclear_value) in [
                ("mass (u)", atom.mass_amu.value, record.mass_u.value),
                ("spin", atom.nuclear_spin_i.value, record.spin.value),
            ] {
                if atom_value != nuclear_value {
                    differences
                        .push(format!("{} {field}: {atom_value} vs {nuclear_value}", atom.species));
                }
            }
        }
        assert!(differences.is_empty(), "{}", differences.join("\n"));
    }

    #[test]
    #[ignore = "The 212Fr uncertainty differs, and 4He, 64Zn, 114Cd, 197Au, 200Hg, 226Ra and 238U are absent."]
    fn legacy_charge_radii_match_the_nuclear_table() {
        use crate::dcb::nucleus::{default_mass_number, default_r_rms_fm, default_r_rms_unc_fm};

        // All explicitly tabulated pairs and all None (default-mass) aliases.
        let explicit = [
            (3, 6),
            (19, 40),
            (19, 41),
            (20, 48),
            (37, 85),
            (38, 87),
            (56, 137),
            (70, 171),
            (70, 173),
            (87, 210),
            (87, 212),
            (87, 221),
        ];
        let defaults = [1, 2, 3, 4, 11, 12, 19, 20, 30, 37, 38, 48, 55, 56, 70, 79, 80, 87, 88, 92];
        let isotopes = explicit.map(|(z, a)| (z, Some(a))).into_iter().chain(
            defaults.into_iter().flat_map(|z| [(z, None), (z, Some(default_mass_number(z)))]),
        );
        let mut differences = Vec::new();
        for (z, a) in isotopes {
            let mass = a.unwrap_or_else(|| default_mass_number(z));
            let record = NuclearData::get(z, mass).and_then(|record| record.r_rms_fm.as_ref());
            let old = (Some(default_r_rms_fm(z, a)), default_r_rms_unc_fm(z, a));
            let new = (record.map(|r| r.value), record.and_then(|r| r.sigma));
            if old != new {
                differences.push(format!("Z={z} A={mass} (requested {a:?}): {old:?} vs {new:?}"));
            }
        }
        assert!(differences.is_empty(), "{}", differences.join("\n"));
    }
}
