//! Integration checks for the public fugu API.

#[path = "suites/angular.rs"]
mod angular;
#[path = "suites/atom_data.rs"]
mod atom_data;
#[path = "suites/benchmark_manifest.rs"]
mod benchmark_manifest;
#[path = "suites/ccsdpt.rs"]
mod ccsdpt;
#[path = "suites/clock_provenance.rs"]
mod clock_provenance;
#[path = "suites/dirac_fock.rs"]
mod dirac_fock;
#[path = "suites/divalent_e1_dispatch.rs"]
mod divalent_e1_dispatch;
#[path = "suites/divalent_low_n_e1.rs"]
mod divalent_low_n_e1;
#[path = "suites/divalent_physics.rs"]
mod divalent_physics;
#[path = "suites/fields.rs"]
mod fields;
#[path = "suites/hyperfine_lifetimes.rs"]
mod hyperfine_lifetimes;
#[path = "suites/mqdt.rs"]
mod mqdt;
#[path = "suites/nuclear_sensitivity.rs"]
mod nuclear_sensitivity;
#[path = "suites/pair_interactions_3d.rs"]
mod pair_interactions_3d;
#[path = "suites/polarizability.rs"]
mod polarizability;
#[path = "suites/public_api.rs"]
mod public_api;
#[path = "suites/quadrupole.rs"]
mod quadrupole;
#[path = "suites/radial.rs"]
mod radial;
#[path = "suites/ritz.rs"]
mod ritz;
#[path = "suites/seaton.rs"]
mod seaton;
#[path = "suites/uncertainty.rs"]
mod uncertainty;

fn rel_err(measured: f64, reference: f64) -> f64 {
    (measured - reference).abs() / reference.abs()
}
