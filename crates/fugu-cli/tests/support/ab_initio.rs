//! Zero-catalog pure ab initio benchmarks share the measured-row and expression machinery
//! with the CLI scorecards. Only nuclear inputs enter the solver commands.
use fugu::nuclear_data::NuclearData;
use fugu::Method;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::ground_truth::{ScorePlan, OPEN_FAILURE_RATCHET_FACTOR};

pub const DEFAULT_EA_L_MAX: usize = 3;
pub const DEFAULT_EA_N_VIRT: usize = 5;
pub const DEFAULT_DEA_L_MAX: usize = 4;
pub const DEFAULT_DEA_N_VIRT: usize = 4;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SolverKind {
    #[default]
    Ea,
    Dea,
    Hydrogen,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HydrogenEntry {
    pub id: String,
    pub cmds: BTreeMap<String, String>,
    pub expr: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Targets {
    pub isotope: String,
    #[serde(default)]
    pub solver: SolverKind,
    #[serde(default)]
    pub observables: BTreeMap<String, Vec<String>>,
    #[serde(default)]
    pub hydrogen: Vec<HydrogenEntry>,
}

/// Strict allowlist of pure ab initio methods (zero measured energies, quantum defects,
/// MQDT fits, King fits, model potentials, or stored literature values).
pub fn is_pure_ab_initio_method(method: Method) -> bool {
    matches!(
        method,
        Method::HydrogenAnalytic
            | Method::BoundStateQed
            | Method::DiracFock
            | Method::DiracFockRpa
            | Method::Ccsd
            | Method::Ccsdt
            | Method::CcsdResponse
            | Method::CcsdPerturbativeTriples
            | Method::EaEomCcsd
            | Method::EaEomCcsdt
            | Method::EaCcsdResponse
            | Method::EaCcsdtResponse
            | Method::EaEomCcsdTriples
            | Method::EeEomCcsd
            | Method::EeEomCcsdTriples
            | Method::DeaEomCcsd
            | Method::CbsExtrapolation
            | Method::DiracBlochQdt
            | Method::NormalMassShift
            | Method::SpecificMassShift
            | Method::AngularAlgebra
    )
}

pub fn command_for(
    solver: SolverKind,
    isotope: &str,
    polarizability: bool,
    l_max: usize,
    n_virt: usize,
) -> String {
    let (n, charge) = NuclearData::for_species(isotope).expect("unknown isotope");
    let core_min_ha = match solver {
        SolverKind::Ea => -50,
        SolverKind::Dea => -5,
        SolverKind::Hydrogen => {
            panic!("hydrogen uses explicit per-observable zero-catalog commands");
        }
    };
    let mut cmd = format!(
        "dcb --cc --z {} --mass-number {} --ion-charge {charge} --l-max {l_max} --n-virt {n_virt} --n-spans 24 --core-min-ha={core_min_ha}",
        n.z, n.a
    );
    match solver {
        SolverKind::Ea => {
            if l_max >= 3 {
                cmd.push_str(
                    " --cbs --triples --triples-core-nl 2 --triples-virt-per-kappa 2 --triples-virt-l-max 2",
                );
            }
        }
        SolverKind::Dea => {
            cmd.push_str(" --dea");
            if l_max >= 3 {
                cmd.push_str(" --cbs");
            }
        }
        SolverKind::Hydrogen => unreachable!(),
    }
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
        let mut mappings = Vec::new();
        let mut seen = BTreeSet::new();
        match self.solver {
            SolverKind::Ea | SolverKind::Dea => {
                if !self.hydrogen.is_empty() {
                    return Err(format!(
                        "{}: hydrogen entries are only valid for solver=hydrogen",
                        self.isotope
                    ));
                }
                // Keep the same solver command under row filtering, including its cache key.
                let pol = self.observables.keys().any(|expr| {
                    expr.contains("ground_alpha0_ccsd_au")
                        || expr.contains("alpha0_au")
                        || expr.contains("clock_magic_wavelength_nm")
                });
                let cmd = command_for(self.solver, &self.isotope, pol, l_max, n_virt);
                for (expr, ids) in &self.observables {
                    let mapped_expr =
                        if matches!(self.solver, SolverKind::Ea | SolverKind::Dea) && l_max < 3 {
                            expr.replace(".cbs_energy_cm", ".energy_cm")
                        } else {
                            expr.clone()
                        };
                    for id in ids {
                        if !seen.insert(id.as_str()) {
                            return Err(format!("duplicate ab initio reference: {id}"));
                        }
                        mappings.push(json!({
                            "id": id, "row": id, "class": "ab_initio", "basis": cmd, "judge": true,
                            "cmds": {"a": cmd}, "expr": mapped_expr,
                        }));
                    }
                }
            }
            SolverKind::Hydrogen => {
                if !self.observables.is_empty() {
                    return Err(format!(
                        "{}: solver=hydrogen uses 'hydrogen' entries, not 'observables'",
                        self.isotope
                    ));
                }
                for entry in &self.hydrogen {
                    if !seen.insert(entry.id.as_str()) {
                        return Err(format!("duplicate ab initio reference: {}", entry.id));
                    }
                    if entry.cmds.is_empty() {
                        return Err(format!("{}: empty command list", entry.id));
                    }
                    let basis = entry
                        .cmds
                        .values()
                        .next()
                        .map(|c| c.as_str())
                        .unwrap_or("hydrogen_analytic");
                    mappings.push(json!({
                        "id": entry.id, "row": entry.id, "class": "ab_initio",
                        "basis": basis, "judge": true,
                        "cmds": entry.cmds, "expr": entry.expr,
                    }));
                }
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
