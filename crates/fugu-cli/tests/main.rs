#[path = "support/command.rs"]
pub mod command;
#[path = "ground_truth/mod.rs"]
pub mod ground_truth;

#[path = "suites/ab_initio.rs"]
mod ab_initio;
#[path = "suites/catalog.rs"]
mod catalog;
#[path = "suites/commands.rs"]
mod commands;
#[path = "suites/dcb.rs"]
mod dcb;
#[path = "suites/fields.rs"]
mod fields;
#[path = "suites/hyperfine.rs"]
mod hyperfine;
#[path = "suites/isotope_shift.rs"]
mod isotope_shift;
#[path = "suites/lab.rs"]
mod lab;
#[path = "suites/lifetime.rs"]
mod lifetime;
#[path = "suites/methods.rs"]
mod methods;
#[path = "suites/mqdt.rs"]
mod mqdt;
#[path = "suites/pair.rs"]
mod pair;
#[path = "suites/pulse.rs"]
mod pulse;
#[path = "suites/ground_truth.rs"]
mod scoring;
#[path = "suites/solve.rs"]
mod solve;
#[path = "suites/spectra.rs"]
mod spectra;
