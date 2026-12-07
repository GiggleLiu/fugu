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
mod tests {
    use super::*;

    fn cell(value: f64, unc: Option<f64>) -> Cell {
        Cell {
            key: "levels.5P3/2.binding_energy_cm".into(),
            value,
            unc,
            unit: "cm-1".into(),
            method: Method::SemiEmpirical,
            cmd: "fugu levels 87Rb".into(),
            json_path: "x".into(),
            reference: None,
            bracket: false,
        }
    }

    fn r(value: f64, unc: Option<f64>, citation: &str) -> Reference {
        Reference { value, unc, citation: citation.into() }
    }

    #[test]
    fn classify_input_echo_is_none() {
        assert_eq!(classify_method("calibrated_anchor"), None);
    }

    #[test]
    fn classify_ab_initio() {
        assert_eq!(classify_method("ab_initio_brueckner_fedvr"), Some(Method::AbInitio));
    }

    #[test]
    fn classify_ritz_is_semi() {
        assert_eq!(classify_method("calibrated_ritz_rmu"), Some(Method::SemiEmpirical));
    }

    #[test]
    fn method_serializes_snake_case() {
        assert_eq!(serde_json::to_string(&Method::SemiEmpirical).unwrap(), "\"semi_empirical\"");
    }

    #[test]
    fn bracket_when_ref_more_accurate() {
        let c =
            cell(817.22, Some(0.4)).with_reference(Some(r(813.428, Some(0.0005), "Ludlow 2006")));
        assert!(c.bracket);
    }

    #[test]
    fn no_bracket_when_ref_less_accurate() {
        let c = cell(817.22, Some(0.4)).with_reference(Some(r(813.428, Some(1.0), "X")));
        assert!(!c.bracket);
    }

    #[test]
    fn no_bracket_without_fugu_sigma() {
        let c = cell(817.22, None).with_reference(Some(r(813.428, Some(0.0005), "X")));
        assert!(!c.bracket && c.reference.is_some());
    }

    #[test]
    fn no_bracket_without_ref_sigma() {
        let c = cell(817.22, Some(0.4)).with_reference(Some(r(813.428, None, "X")));
        assert!(!c.bracket && c.reference.is_some());
    }
}
