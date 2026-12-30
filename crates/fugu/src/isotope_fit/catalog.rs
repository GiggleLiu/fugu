//! Embedded, independently fitted isotope-shift data for each electronic species.

use std::{collections::BTreeSet, sync::OnceLock};

use anyhow::{anyhow, Result};
use serde::Deserialize;

use super::{fit_isotope_shifts_with_grounds, parse_isolated_core_label, IsotopeFit, ShiftRow};
use crate::{atoms::Quantity, list_atoms, nuclear_data::NuclearData, AtomData};

#[derive(Deserialize)]
pub struct IsotopeShiftData {
    #[serde(rename = "element")]
    pub species: String,
    z: u32,
    grounds: std::collections::BTreeMap<String, String>,
    rows: Vec<ShiftRow>,
    fit_quality: FitQuality,
}

#[derive(Deserialize)]
struct FitQuality {
    prediction_sigma_scale: f64,
}

#[cfg(feature = "embedded-data")]
macro_rules! datasets {
    ($($name:literal),*) => {
        &[$(include_str!(concat!("../../../../atoms/isotope_shifts/", $name, ".json"))),*]
    };
}

#[cfg(feature = "embedded-data")]
const DATA: &[&str] = datasets!(
    "Ba", "Ba+", "Be+", "Ca", "Ca+", "Fr", "H", "K", "Li", "Mg", "Mg+", "Rb", "Sr", "Sr+", "Yb",
    "Yb+"
);
#[cfg(not(feature = "embedded-data"))]
const DATA: &[&str] = &[];

impl IsotopeShiftData {
    pub fn for_species(isotope: &str) -> Option<&'static Self> {
        static DATASETS: OnceLock<Vec<IsotopeShiftData>> = OnceLock::new();
        let species = isotope.trim().trim_start_matches(|c: char| c.is_ascii_digit());
        DATASETS
            .get_or_init(|| {
                DATA.iter()
                    .map(|raw| {
                        serde_json::from_str(raw).expect("invalid embedded isotope-shift data")
                    })
                    .collect()
            })
            .iter()
            .find(|data| data.species.eq_ignore_ascii_case(species))
    }

    /// Prefer the catalog isotope participating in the most independent measurement
    /// groups, breaking ties by mass number. This choice is fixed across holdouts.
    pub fn reference_atom(&self) -> Result<AtomData> {
        let groups: BTreeSet<_> = self.rows.iter().map(ShiftRow::group).collect();
        list_atoms()?
            .into_iter()
            .filter_map(|atom| {
                let nucleus = atom.nuclear_record()?;
                let species = atom.species.trim_start_matches(|c: char| c.is_ascii_digit());
                if species != self.species || nucleus.z != self.z {
                    return None;
                }
                let a = nucleus.a;
                let count = groups
                    .iter()
                    .filter(|(_, _, _, left, right)| *left == a || *right == a)
                    .count();
                Some(((count, a), atom))
            })
            .max_by_key(|(priority, _)| *priority)
            .map(|(_, atom)| atom)
            .ok_or_else(|| anyhow!("no catalog electronic reference for {}", self.species))
    }

    pub fn fit(&self, holdout: &[String]) -> Result<IsotopeFit, String> {
        let (rows, grounds) = self.joint_rows_and_grounds();
        fit_isotope_shifts_with_grounds(&rows, &NuclearData, self.z, holdout, &grounds)
    }

    fn sibling_ions(&self) -> BTreeSet<&str> {
        let mut sibling_names = BTreeSet::new();
        for row in &self.rows {
            if let Some(((ion_l, _), (ion_u, _))) =
                parse_isolated_core_label(&row.lower).zip(parse_isolated_core_label(&row.upper))
            {
                if ion_l == ion_u {
                    if let Some(sibling) = Self::for_species(ion_l).filter(|s| s.z == self.z) {
                        sibling_names.insert(sibling.species.as_str());
                    }
                }
            }
        }
        sibling_names
    }

    fn joint_rows_and_grounds(
        &self,
    ) -> (Vec<ShiftRow>, std::collections::BTreeMap<String, String>) {
        let sibling_names = self.sibling_ions();
        let mut rows: Vec<ShiftRow> = self.rows.clone();
        let mut grounds = self.grounds.clone();
        for name in sibling_names {
            if let Some(sibling) = Self::for_species(name) {
                rows.extend(sibling.rows.iter().cloned());
                for (species, ground) in &sibling.grounds {
                    grounds.entry(species.clone()).or_insert_with(|| ground.clone());
                }
            }
        }
        (rows, grounds)
    }

    pub fn prediction_sigma_scale(&self) -> f64 {
        if self.sibling_ions().is_empty() {
            self.fit_quality.prediction_sigma_scale
        } else {
            self.fit(&[])
                .map_or(self.fit_quality.prediction_sigma_scale, |f| f.prediction_sigma_scale())
        }
    }

    /// Use the reference electronic model and the evaluated mass and spin for
    /// a transition isotope absent from the catalog.
    pub fn derive_atom(&self, isotope: &str) -> Result<(AtomData, String)> {
        let (nucleus, charge) = NuclearData::for_species(isotope)
            .filter(|(record, _)| record.z == self.z)
            .ok_or_else(|| anyhow!("no evaluated nuclear data for {isotope}"))?;
        let mut atom = self.reference_atom()?;
        anyhow::ensure!(atom.z_net == charge + 1, "no catalog electronic model for {isotope}");
        let model = format!("derived from {}", atom.species);
        let suffix = if charge == 0 { "" } else { "+" };
        atom.species = format!("{}{suffix}", nucleus.isotope);
        let quantity = |datum: &crate::nuclear_data::NuclearValue, unit: &str| Quantity {
            value: datum.value,
            unit: unit.to_owned(),
            source: datum.source.clone(),
            uncertainty: datum.sigma,
        };
        atom.mass_amu = quantity(&nucleus.mass_u, "u");
        atom.nuclear_spin_i = quantity(&nucleus.spin, "dimensionless");
        atom.r_mu_cm.value = if atom.atomic_number() == atom.z_net {
            crate::constants::bare_nucleus_rydberg_cm(nucleus.mass_u.value, atom.atomic_number())
        } else {
            crate::constants::reduced_rydberg_cm(nucleus.mass_u.value, atom.z_net as usize)
        };
        atom.r_mu_cm.source = "Reduced mass from the evaluated nuclear table".into();
        atom.ground_hfs_ghz = None;
        atom.core_hfs_ghz = None;
        Ok((atom, model))
    }
}
