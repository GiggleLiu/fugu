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

/// Evaluation convention for a Ritz quantum-defect series
/// `delta(n) = d0 + d2 / denom^2 + d4 / denom^4`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RitzConvention {
    /// Self-consistent fixed-point iteration with `denom = n - delta(n)`.
    #[default]
    IterativeNStar,
    /// Explicit denominator `denom = n - d0` (e.g. Mack et al., PRA 83, 052515 (2011), Eq. 2;
    /// Li et al., PRA 67, 052502 (2003)).
    FixedNMinusDelta0,
}

/// Published Ritz quantum-defect series and low-`n` calibration anchors for an alkali atom.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantumDefectTable {
    pub source: String,
    #[serde(default)]
    pub convention: RitzConvention,
    /// Minimum principal quantum number `n_min` per `(l, j)` series below which the Ritz fit is
    /// outside its fitted domain.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub n_min_by_series: BTreeMap<String, usize>,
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

fn default_z_net() -> u32 {
    1
}

/// Complete provenance-backed atomic record for one isotope or ion.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AtomData {
    pub species: String,
    #[serde(rename = "class")]
    pub atom_class: String,
    #[serde(rename = "Z")]
    pub z: Quantity,
    /// Asymptotic Coulomb core charge seen by the valence electron (`1` for neutral atoms, `2` for singly charged ions).
    #[serde(default = "default_z_net")]
    pub z_net: u32,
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
    /// Synthesize a zero-catalog ab initio one-valence atomic or singly charged ionic record
    /// from `(z, mass_amu, charge)` (`charge = 0` for neutral, `1` for singly charged `Z_net = 2`).
    pub fn ab_initio(z: u32, mass_amu: f64, charge: u32) -> Result<Self> {
        if z == 0 || z > 118 {
            bail!("atomic number Z={z} out of range 1..=118");
        }
        if mass_amu <= 0.5 || !mass_amu.is_finite() {
            bail!("nuclear mass {mass_amu} amu must be > 0.5");
        }
        if charge > 1 {
            bail!("unsupported ionic charge +{charge} (supported: 0 for neutral, 1 for singly charged ion)");
        }
        let z_net = charge + 1;
        if z < z_net {
            bail!("Z={z} cannot support asymptotic core charge Z_net={z_net}");
        }
        let n_core = (z - z_net) as usize;
        let r_mu = crate::constants::reduced_rydberg_cm(mass_amu, z_net as usize);
        let core_label = match n_core {
            0 => "bare nucleus".to_string(),
            2 => "[He]".to_string(),
            10 => "[Ne]".to_string(),
            18 => "[Ar]".to_string(),
            36 => "[Kr]".to_string(),
            54 => "[Xe]".to_string(),
            68 => "[Xe]4f14".to_string(),
            86 => "[Rn]".to_string(),
            k => format!("{k}e-core"),
        };
        let suffix = if charge == 1 { "+" } else { "" };
        Ok(Self {
            species: format!("Z{z}{suffix}(ab-initio)"),
            atom_class: if charge == 1 { "ion".to_string() } else { "alkali".to_string() },
            z: Quantity {
                value: z as f64,
                unit: "1".to_string(),
                source: "user --ab-initio-z".to_string(),
                uncertainty: None,
            },
            z_net,
            core: core_label,
            mass_amu: Quantity {
                value: mass_amu,
                unit: "u".to_string(),
                source: "user --mass".to_string(),
                uncertainty: None,
            },
            nuclear_spin_i: Quantity {
                value: 0.0,
                unit: "1".to_string(),
                source: "ab-initio default".to_string(),
                uncertainty: None,
            },
            ip_cm: Quantity {
                value: (z_net as f64).powi(2) * r_mu,
                unit: "cm^-1".to_string(),
                source: "ab-initio ZORA DFCP placeholder".to_string(),
                uncertainty: None,
            },
            r_mu_cm: Quantity {
                value: r_mu,
                unit: "cm^-1".to_string(),
                source: "CODATA 2018 R_inf / (1 + m_e / m_core)".to_string(),
                uncertainty: None,
            },
            alpha_d_core_au: Quantity {
                value: 0.0,
                unit: "a0^3".to_string(),
                source: "ab-initio relativistic j-subshell RPA".to_string(),
                uncertainty: None,
            },
            alpha_q_core_au: Quantity {
                value: 0.0,
                unit: "a0^5".to_string(),
                source: "ab-initio default".to_string(),
                uncertainty: None,
            },
            ground_hfs_ghz: None,
            core_hfs_ghz: None,
            excited_core_thresholds_cm: BTreeMap::new(),
            quantum_defects: None,
            mqdt: None,
        })
    }

    /// Synthesize a pure first-principles 4-component DCB+QED+Dirac-Bloch QDT (and optional
    /// focal nonlinear `CBS-EA-CCSD(T)`) one-valence atomic or singly charged ionic record from
    /// `(z, mass_number, mass_amu, charge, use_ccsdpt)` with zero empirical defect tables.
    ///
    /// Populates `ip_cm`, 4c RPA `alpha_d_core_au` / `alpha_q_core_au`, penetrating low-$n$
    /// binding energies, and full Rydberg Ritz series (`S1/2..G9/2`) directly from the 4c
    /// relativistic engine so downstream `AlkaliAtom` calculations (`level`, `lifetime`, `pol`,
    /// `tuneout`, `stark`, `zeeman`, `pair`, `forster`) work cleanly on any closed-core atom
    /// or singly charged ion (`Z = 3..88`).
    pub fn ab_initio_dcb(
        z: u32,
        mass_number: Option<u32>,
        mass_amu: f64,
        charge: u32,
        use_ccsdpt: bool,
    ) -> Result<Self> {
        let mut atom = Self::ab_initio(z, mass_amu, charge)?;
        let z_net = atom.z_net;
        if z == z_net {
            // Bare-nucleus hydrogenic atom/ion (`1H`, `He+`): exact analytic Dirac-Coulomb
            return Ok(atom);
        }
        crate::dcb::dirac_fock::validate_closed_core(z, z_net).map_err(|e| anyhow::anyhow!(e))?;

        let kappas = [-1i32, 1, -2, 2, -3, 3, -4, 4, -5];
        let cbs = if use_ccsdpt {
            Some(crate::dcb::ritz_qdt::BlochQdtCbsConfig::default())
        } else {
            None
        };
        let tab = crate::dcb::ritz_qdt::compute_ab_initio_ritz_table_bloch_qdt(
            z,
            mass_number,
            z_net,
            &kappas,
            cbs,
        );
        let rmu_scale = atom.r_mu_cm.value / crate::constants::R_INF_CM;
        let ha_mu_cm = crate::constants::HA_TO_CM * rmu_scale;
        let tag = if use_ccsdpt {
            "4c DKB DCB+QED+Bloch-QDT+CBS-EA-CCSD(T) (zero empirical data)"
        } else {
            "4c DKB DCB+QED+Bloch-QDT+Sigma^(inf) (zero empirical data)"
        };

        let suffix = if charge == 1 { "+" } else { "" };
        atom.species =
            format!("Z{z}{suffix}(4c-dcb{})", if use_ccsdpt { "-ccsdpt" } else { "-bloch-qdt" });
        atom.alpha_d_core_au = Quantity {
            value: tab.alpha_d_core_au,
            unit: "a0^3".to_string(),
            source: "4c DKB TDHF-RPA".to_string(),
            uncertainty: None,
        };
        atom.alpha_q_core_au = Quantity {
            value: tab.alpha_q_core_au,
            unit: "a0^5".to_string(),
            source: "4c DKB TDHF-RPA".to_string(),
            uncertainty: None,
        };

        let mut series = BTreeMap::new();
        for (lbl, ser) in &tab.series {
            series.insert(lbl.clone(), ser.ritz.to_vec());
        }
        let mut low_n_anchors = BTreeMap::new();
        for (ch_lbl, &(n0, e_au)) in &tab.ground_energies_au {
            let eb_cm = -e_au * ha_mu_cm;
            if eb_cm > 0.0 && eb_cm.is_finite() {
                low_n_anchors.insert(format!("{n0}{ch_lbl}"), (eb_cm, tag.to_string()));
                if ch_lbl == "S1/2" {
                    atom.ip_cm = Quantity {
                        value: eb_cm,
                        unit: "cm^-1".to_string(),
                        source: tag.to_string(),
                        uncertainty: None,
                    };
                }
            }
        }
        atom.quantum_defects = Some(QuantumDefectTable {
            source: tag.to_string(),
            convention: RitzConvention::IterativeNStar,
            n_min_by_series: BTreeMap::new(),
            series,
            low_n_anchors,
        });
        Ok(atom)
    }

    /// Atomic number as integer.
    pub fn atomic_number(&self) -> u32 {
        self.z.value.round() as u32
    }

    /// Asymptotic Coulomb core charge `Z_net` as `f64` (`1.0` neutral, `2.0` singly charged ion).
    pub fn z_net_f(&self) -> f64 {
        self.z_net.max(1) as f64
    }

    /// Reduced-mass Hartree energy in cm^-1 (`2 * R_mu`).
    pub fn hartree_mu_cm(&self) -> f64 {
        2.0 * self.r_mu_cm.value
    }

    /// True if this isotope belongs to Group 1 (neutral hydrogen / alkali metal).
    pub fn is_alkali(&self) -> bool {
        self.atom_class == "alkali"
    }

    /// True if this species is a singly charged alkali-like ion (`Z_net = 2`).
    pub fn is_ion(&self) -> bool {
        self.atom_class == "ion"
    }

    /// True if this species has one active valence electron (`alkali` or singly charged `ion`).
    pub fn is_one_valence(&self) -> bool {
        self.atom_class == "alkali" || self.atom_class == "ion"
    }

    /// True if this isotope belongs to Group 2 / lanthanide divalent class.
    pub fn is_divalent(&self) -> bool {
        self.atom_class == "divalent"
    }

    /// Lowest valence principal quantum number for angular momentum `l`.
    pub fn n_base(&self, l: usize) -> usize {
        l + 1 + crate::constants::core_shells_by_l_znet(self.atomic_number(), self.z_net.max(1), l)
    }
}

/// True when the built-in `atoms/*.json` catalog and embedded literature reference tables
/// were compiled into this binary (`feature = "embedded-data"`).
pub const HAS_EMBEDDED_DATA: bool = cfg!(feature = "embedded-data");

#[cfg(feature = "embedded-data")]
const EMBEDDED_ATOMS: &[(&str, &str)] = &[
    ("1H", include_str!("../../../atoms/1H.json")),
    ("6Li", include_str!("../../../atoms/6Li.json")),
    ("7Li", include_str!("../../../atoms/7Li.json")),
    ("23Na", include_str!("../../../atoms/23Na.json")),
    ("39K", include_str!("../../../atoms/39K.json")),
    ("40K", include_str!("../../../atoms/40K.json")),
    ("41K", include_str!("../../../atoms/41K.json")),
    ("85Rb", include_str!("../../../atoms/85Rb.json")),
    ("87Rb", include_str!("../../../atoms/87Rb.json")),
    ("133Cs", include_str!("../../../atoms/133Cs.json")),
    ("223Fr", include_str!("../../../atoms/223Fr.json")),
    ("24Mg", include_str!("../../../atoms/24Mg.json")),
    ("40Ca", include_str!("../../../atoms/40Ca.json")),
    ("84Sr", include_str!("../../../atoms/84Sr.json")),
    ("86Sr", include_str!("../../../atoms/86Sr.json")),
    ("87Sr", include_str!("../../../atoms/87Sr.json")),
    ("88Sr", include_str!("../../../atoms/88Sr.json")),
    ("138Ba", include_str!("../../../atoms/138Ba.json")),
    ("171Yb", include_str!("../../../atoms/171Yb.json")),
    ("172Yb", include_str!("../../../atoms/172Yb.json")),
    ("173Yb", include_str!("../../../atoms/173Yb.json")),
    ("174Yb", include_str!("../../../atoms/174Yb.json")),
    ("9Be+", include_str!("../../../atoms/9Be+.json")),
    ("24Mg+", include_str!("../../../atoms/24Mg+.json")),
    ("40Ca+", include_str!("../../../atoms/40Ca+.json")),
    ("88Sr+", include_str!("../../../atoms/88Sr+.json")),
    ("138Ba+", include_str!("../../../atoms/138Ba+.json")),
    ("171Yb+", include_str!("../../../atoms/171Yb+.json")),
];

#[cfg(not(feature = "embedded-data"))]
const EMBEDDED_ATOMS: &[(&str, &str)] = &[];

/// Return the list of all built-in isotope records in canonical order.
/// Returns an empty list in data-free builds (`--no-default-features`).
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
    if !HAS_EMBEDDED_DATA {
        bail!(
            "embedded atom catalog is disabled in this data-free build (feature `embedded-data` off); cannot load built-in species '{species}'. Provide --atom-file <path>, --ab-initio-z <Z>, or `fugu solve --problem <json>`"
        );
    }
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
