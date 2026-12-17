//! Explicit input and provenance contract separating fundamental constants and declared
//! nuclear inputs from empirical electronic data and published literature amplitudes.

use serde::{Deserialize, Serialize};

/// Honest epistemic status of an uncertainty estimate (Phase 6.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelDiscrepancyStatus {
    /// Calibrated against independent experimental holdout residuals.
    Calibrated,
    /// Propagated analytically from declared spectroscopic/nuclear input uncertainties only.
    DerivedInputOnly,
    /// Combines numerical/truncation sensitivity and input uncertainty propagation.
    NumericalPlusInput,
    /// Omitted physics (e.g. core-hole sectors, higher-order triples, uncalibrated QED) is not
    /// yet quantitatively calibrated; reported sigma covers numerical/input sensitivity only.
    ModelDiscrepancyUnquantified,
}

/// Input policy class under which an atomic observable was computed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InputMode {
    /// Spectrum-free mode: only fundamental constants and declared nuclear inputs
    /// (`Z`, `A`, charge, nuclear radius, and nuclear moments if hyperfine is requested).
    SpectrumFree,
    /// Spectroscopy-assisted mode: measured energies or quantum defects entered the solve,
    /// while amplitudes, polarizabilities, lifetimes, and pair potentials are computed.
    MeasuredAssisted,
    /// Published-reference reproduction (e.g. tabulated CI+all-order dipole sums or low-`n`
    /// literature E1 amplitudes). Explicitly tagged so it never masquerades as ab initio.
    PublishedReference,
}

/// Source of electronic data consumed by a calculation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ElectronicDataSource {
    /// Zero empirical electronic inputs (four-component DCB, ZORA ab initio, or CI+RPA).
    PureAbInitio,
    /// Supplied externally via `--atom-file` or `fugu solve --problem`.
    SuppliedExternal,
    /// Built-in `atoms/*.json` embedded catalog (requires `embedded-data` feature).
    EmbeddedCatalog,
    /// Hardcoded published dipole / polarizability table (gated behind `embedded-data`).
    PublishedDipoleTable,
}

/// Structured provenance metadata attached to computed observables.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CalculationProvenance {
    pub input_mode: InputMode,
    pub electronic_data: ElectronicDataSource,
    pub uses_measured_energies: bool,
    pub uses_empirical_amplitudes: bool,
    pub nuclear_inputs: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notes: Option<String>,
}

impl CalculationProvenance {
    /// Provenance for a strictly spectrum-free ab initio computation from `(Z, A, q)`.
    pub fn pure_ab_initio(nuclear_inputs: impl Into<String>, notes: Option<String>) -> Self {
        Self {
            input_mode: InputMode::SpectrumFree,
            electronic_data: ElectronicDataSource::PureAbInitio,
            uses_measured_energies: false,
            uses_empirical_amplitudes: false,
            nuclear_inputs: nuclear_inputs.into(),
            notes,
        }
    }

    /// Provenance for a spectroscopy-assisted computation where measured energies or defects
    /// entered while matrix elements / responses are computed.
    pub fn measured_assisted(
        electronic_data: ElectronicDataSource,
        nuclear_inputs: impl Into<String>,
        notes: Option<String>,
    ) -> Self {
        Self {
            input_mode: InputMode::MeasuredAssisted,
            electronic_data,
            uses_measured_energies: true,
            uses_empirical_amplitudes: false,
            nuclear_inputs: nuclear_inputs.into(),
            notes,
        }
    }

    /// Provenance for a published-reference dipole/polarizability lookup or sum.
    pub fn published_reference(
        nuclear_inputs: impl Into<String>,
        citation: impl Into<String>,
    ) -> Self {
        Self {
            input_mode: InputMode::PublishedReference,
            electronic_data: ElectronicDataSource::PublishedDipoleTable,
            uses_measured_energies: true,
            uses_empirical_amplitudes: true,
            nuclear_inputs: nuclear_inputs.into(),
            notes: Some(citation.into()),
        }
    }
}
