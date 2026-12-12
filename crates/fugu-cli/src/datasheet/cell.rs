//! One data-sheet cell: fugu's own value, method tag, optional cited reference.

use serde::{Deserialize, Serialize};

/// How a value was obtained.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Method {
    /// No measured input used.
    AbInitio,
    /// Uses measured energies, quantum defects, MQDT fits or calibrated scaling.
    SemiEmpirical,
}

/// Classify a solver method string. `None` for input echoes, which are never primary cells.
pub fn classify_method(method: &str) -> Option<Method> {
    if method == "calibrated_anchor" {
        None
    } else if method.starts_with("ab_initio") {
        Some(Method::AbInitio)
    } else {
        Some(Method::SemiEmpirical)
    }
}

/// A cited literature value.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Reference {
    pub value: f64,
    pub unc: Option<f64>,
    pub citation: String,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Cell {
    pub key: String,
    pub value: f64,
    pub unc: Option<f64>,
    pub unit: String,
    pub method: Method,
    pub cmd: String,
    pub json_path: String,
    pub reference: Option<Reference>,
    /// True when the reference is strictly more precise than fugu's own sigma.
    pub bracket: bool,
}

impl Cell {
    /// Attach a reference; `bracket` iff both sigmas exist and the reference sigma is smaller.
    pub fn with_reference(mut self, r: Option<Reference>) -> Cell {
        self.bracket = match (&r, self.unc) {
            (Some(Reference { unc: Some(ru), .. }), Some(fu)) => *ru < fu,
            _ => false,
        };
        self.reference = r;
        self
    }
}

#[cfg(test)]
#[path = "../unit_tests/datasheet/cell.rs"]
mod tests;
