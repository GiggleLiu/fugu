//! Zero-catalog EA benchmarks share the measured-row and expression machinery
//! with the CLI scorecards. Only nuclear inputs enter the solver command.
use fugu::nuclear_data::NuclearData;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::ground_truth::{ScorePlan, OPEN_FAILURE_RATCHET_FACTOR};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Targets {
    pub isotope: String,
    pub observables: BTreeMap<String, Vec<String>>,
}

pub fn command(isotope: &str, polarizability: bool, l_max: usize, n_virt: usize) -> String {
    let (n, charge) = NuclearData::for_species(isotope).expect("unknown isotope");
    let mut cmd = format!(
        "dcb --cc --z {} --mass-number {} --ion-charge {charge} --l-max {l_max} --n-virt {n_virt} --n-spans 24 --core-min-ha=-5",
        n.z, n.a
    );
    if let Some(mu) = &n.mu_n {
        write!(cmd, " --nuclear-spin={} --nuclear-mu={}", n.spin.value, mu.value).unwrap();
        if let Some(q) = &n.q_barn {
            write!(cmd, " --nuclear-q={}", q.value).unwrap();
        }
    }
    if !polarizability {
        cmd.push_str(" --no-pol");
    }
    cmd
}

impl Targets {
    pub fn plan(
        &self,
        reference: &Value,
        quantities: &BTreeSet<&str>,
        l_max: usize,
        n_virt: usize,
    ) -> Result<ScorePlan, String> {
        // Keep the same solver command under row filtering, including its cache key.
        let pol = self.observables.keys().any(|expr| expr.contains("ground_alpha0_ccsd_au"));
        let cmd = command(&self.isotope, pol, l_max, n_virt);
        let mut mappings = Vec::new();
        let mut seen = BTreeSet::new();
        for (expr, ids) in &self.observables {
            for id in ids {
                if !seen.insert(id) {
                    return Err(format!("duplicate ab initio reference: {id}"));
                }
                mappings.push(json!({
                    "id": id, "row": id, "class": "ab_initio", "basis": cmd, "judge": true,
                    "cmds": {"a": cmd}, "expr": expr,
                }));
            }
        }
        ScorePlan::select(
            reference,
            &json!({"mappings":mappings,"skip":{},"not_available":{}}),
            quantities,
        )
    }
}

pub fn regression(before: f64, after: f64, reference: f64, sigma: Option<f64>) -> bool {
    let Some(sigma) = sigma else { return false };
    let old = (before - reference).abs();
    let new = (after - reference).abs();
    if old <= 3.0 * sigma {
        new > 3.0 * sigma
    } else {
        new > OPEN_FAILURE_RATCHET_FACTOR * old
    }
}
