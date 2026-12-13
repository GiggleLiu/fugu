//! Literature and dataset comparisons.

#[path = "suites/alkali_observables.rs"]
mod alkali_observables;
#[path = "suites/bloch_quantum_defects.rs"]
mod bloch_quantum_defects;
#[path = "suites/ccsdpt.rs"]
mod ccsdpt;
#[path = "suites/divalent_clock.rs"]
mod divalent_clock;
#[path = "suites/divalent_e1_dispatch.rs"]
mod divalent_e1_dispatch;
#[path = "suites/divalent_low_n_e1.rs"]
mod divalent_low_n_e1;
#[path = "suites/divalent_rydberg.rs"]
mod divalent_rydberg;
#[path = "suites/divalent_spectra.rs"]
mod divalent_spectra;
#[path = "suites/energy_matched_response.rs"]
mod energy_matched_response;
#[path = "suites/high_l_spectra.rs"]
mod high_l_spectra;
#[path = "suites/ion_lifetimes.rs"]
mod ion_lifetimes;
#[path = "suites/ion_observables.rs"]
mod ion_observables;
#[path = "suites/isotope_shift.rs"]
mod isotope_shift;
#[path = "suites/library_accuracy.rs"]
mod library_accuracy;
#[path = "suites/nuclear_sensitivity.rs"]
mod nuclear_sensitivity;
#[path = "suites/pair_interactions.rs"]
mod pair_interactions;
#[path = "suites/ritz.rs"]
mod ritz;
#[path = "suites/rydberg_spectra.rs"]
mod rydberg_spectra;
#[path = "suites/short_range_pairs.rs"]
mod short_range_pairs;
#[path = "suites/tweezer.rs"]
mod tweezer;

fn rel_err(measured: f64, reference: f64) -> f64 {
    (measured - reference).abs() / reference.abs()
}
