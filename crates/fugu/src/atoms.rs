//! Provenance-backed atomic data catalog embedded from `atoms/*.json`.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

/// A physical quantity annotated with its unit, source citation, and optional uncertainty.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Quantity {
    pub value: f64,
    pub unit: String,
    pub source: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uncertainty: Option<f64>,
}

/// Published Ritz quantum-defect series and low-`n` calibration anchors for an alkali atom.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantumDefectTable {
    pub source: String,
    pub series: BTreeMap<String, Vec<f64>>,
    #[serde(default)]
    pub low_n_anchors: BTreeMap<String, (f64, String)>,
}

/// Single-series Lu-Fano MQDT reaction-matrix parameters.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MqdtSingleSeriesData {
    pub l: usize,
    pub s: usize,
    pub j: f64,
    pub closed_thresholds_cm: Vec<f64>,
    pub k_open: [f64; 2],
    pub k_oc: Vec<f64>,
    pub k_cc_diag: Vec<[f64; 2]>,
    pub k_cc_off: f64,
    pub anchors: Vec<[f64; 2]>,
}

/// Coupled `1D2`/`3D2` (`J = 2`) Lu-Fano MQDT reaction-matrix parameters.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MqdtCoupledD2Data {
    pub mode: String,
    pub closed_thresholds_cm: Vec<f64>,
    #[serde(default)]
    pub x22: Vec<f64>,
    #[serde(default)]
    pub x11: Vec<f64>,
    pub anchors_1d2: Vec<[f64; 2]>,
    pub anchors_3d2: Vec<[f64; 2]>,
}

/// Complete MQDT database block for a divalent species.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MqdtTable {
    pub source: String,
    pub energy_scale: String,
    pub single_series: BTreeMap<String, MqdtSingleSeriesData>,
    pub coupled_d2: Option<MqdtCoupledD2Data>,
    /// Low-lying NIST valence states below the Rydberg MQDT ladder (e.g. `5_1S0`, `5_3P1`, `5_1P1`)
    /// in `cm^-1` for radiative decay and two-photon excitation ladders.
    #[serde(default)]
    pub low_n_levels_cm: BTreeMap<String, f64>,
}

/// Complete provenance-backed atomic record for one isotope.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AtomData {
    pub species: String,
    #[serde(rename = "class")]
    pub atom_class: String,
    #[serde(rename = "Z")]
    pub z: Quantity,
    pub core: String,
    pub mass_amu: Quantity,
    #[serde(rename = "nuclear_spin_I")]
    pub nuclear_spin_i: Quantity,
    #[serde(rename = "Ip_cm")]
    pub ip_cm: Quantity,
    #[serde(rename = "R_mu_cm")]
    pub r_mu_cm: Quantity,
    pub alpha_d_core_au: Quantity,
    pub alpha_q_core_au: Quantity,
    #[serde(rename = "ground_hfs_GHz", default)]
    pub ground_hfs_ghz: Option<Quantity>,
    #[serde(rename = "core_hfs_GHz", default)]
    pub core_hfs_ghz: Option<Quantity>,
    #[serde(default)]
    pub excited_core_thresholds_cm: BTreeMap<String, f64>,
    #[serde(default)]
    pub quantum_defects: Option<QuantumDefectTable>,
    #[serde(default)]
    pub mqdt: Option<MqdtTable>,
}

impl AtomData {
    /// Atomic number as integer.
    pub fn atomic_number(&self) -> u32 {
        self.z.value.round() as u32
    }

    /// Reduced-mass Hartree energy in cm^-1 (`2 * R_mu`).
    pub fn hartree_mu_cm(&self) -> f64 {
        2.0 * self.r_mu_cm.value
    }

    /// True if this isotope belongs to Group 1 (alkali metal).
    pub fn is_alkali(&self) -> bool {
        self.atom_class == "alkali"
    }

    /// True if this isotope belongs to Group 2 / lanthanide divalent class.
    pub fn is_divalent(&self) -> bool {
        self.atom_class == "divalent"
    }

    /// Lowest valence principal quantum number for angular momentum `l`.
    pub fn n_base(&self, l: usize) -> usize {
        l + 1 + crate::constants::core_shells_by_l(self.atomic_number(), l)
    }
}

const EMBEDDED_ATOMS: &[(&str, &str)] = &[
    ("6Li", include_str!("../../../atoms/6Li.json")),
    ("7Li", include_str!("../../../atoms/7Li.json")),
    ("23Na", include_str!("../../../atoms/23Na.json")),
    ("39K", include_str!("../../../atoms/39K.json")),
    ("41K", include_str!("../../../atoms/41K.json")),
    ("85Rb", include_str!("../../../atoms/85Rb.json")),
    ("87Rb", include_str!("../../../atoms/87Rb.json")),
    ("133Cs", include_str!("../../../atoms/133Cs.json")),
    ("223Fr", include_str!("../../../atoms/223Fr.json")),
    ("88Sr", include_str!("../../../atoms/88Sr.json")),
    ("87Sr", include_str!("../../../atoms/87Sr.json")),
    ("174Yb", include_str!("../../../atoms/174Yb.json")),
    ("171Yb", include_str!("../../../atoms/171Yb.json")),
];

/// Return the list of all built-in isotope records in canonical order.
pub fn list_atoms() -> Result<Vec<AtomData>> {
    let mut out = Vec::with_capacity(EMBEDDED_ATOMS.len());
    for &(name, raw) in EMBEDDED_ATOMS {
        let rec: AtomData =
            serde_json::from_str(raw).with_context(|| format!("failed parsing embedded {name}"))?;
        out.push(rec);
    }
    Ok(out)
}

/// Load a built-in isotope by species name (case-insensitive match, e.g. `87Rb` or `87rb`).
pub fn load_atom(species: &str) -> Result<AtomData> {
    let q = species.trim();
    for &(name, raw) in EMBEDDED_ATOMS {
        if name.eq_ignore_ascii_case(q) {
            return serde_json::from_str(raw)
                .with_context(|| format!("failed parsing embedded {name}"));
        }
    }
    let avail: Vec<&str> = EMBEDDED_ATOMS.iter().map(|&(k, _)| k).collect();
    bail!("unknown species '{species}'; available built-in isotopes: {}", avail.join(", "))
}

/// Load an isotope record from a user-supplied JSON file on disk.
pub fn load_atom_file(path: &Path) -> Result<AtomData> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("cannot read atom file {}", path.display()))?;
    serde_json::from_str(&raw).with_context(|| format!("invalid atom JSON in {}", path.display()))
}
