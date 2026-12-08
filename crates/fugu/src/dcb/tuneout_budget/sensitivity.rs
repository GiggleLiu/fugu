use super::measurements::measurements;
use super::tests::{build_model, ground_options, print_row};
use super::{Rpa4cWorkspace, SigmaInfEngine, TuneOutRow};
use crate::dcb::sigma_inf::SigmaInfConfig;

fn assert_resolved(row: &TuneOutRow, d_cm: [f64; 2]) {
    assert!((1e7 / d_cm[1]..1e7 / d_cm[0]).contains(&row.wavelength_nm));
    assert!(row.alpha_scalar_au().abs() < 2e-8);
    assert!(row.strength_ratio.is_finite() && row.strength_ratio > 0.);
}

#[test]
#[ignore = "heavy 3-species basis, QED, and Dyson-residue sensitivity sweep"]
fn basis_qed_and_residue() {
    for measurement in measurements() {
        let species = measurement.species;
        let options = ground_options(&measurement, measurement.f);
        let (df, model) = build_model(&measurement, 38, true);
        let workspace = Rpa4cWorkspace::new(&df, 1);
        let baseline = model.tune_out_budget(&df, &workspace, &options).unwrap();
        assert_resolved(&baseline, measurement.d_cm);
        print_row(species, "38 spans, QED on", &baseline);

        for (spans, qed, label) in [
            (32, true, "32 spans, QED on"),
            (44, true, "44 spans, QED on"),
            (38, false, "38 spans, QED off"),
        ] {
            let (trial_df, trial_model) = build_model(&measurement, spans, qed);
            let trial_workspace = Rpa4cWorkspace::new(&trial_df, 1);
            let row = trial_model.tune_out_budget(&trial_df, &trial_workspace, &options).unwrap();
            assert_resolved(&row, measurement.d_cm);
            print_row(species, label, &row);
            let delta_pm = (row.wavelength_nm - baseline.wavelength_nm) * 1e3;
            let delta_ratio = row.strength_ratio - baseline.strength_ratio;
            let delta_epsilon = row.epsilon - baseline.epsilon;
            println!(
                "{species} {label}: delta_lambda_pm={delta_pm:+.9} delta_R={delta_ratio:+.9e} delta_epsilon={delta_epsilon:+.9e}"
            );
            assert!(delta_pm.abs() < 1e3, "{species} {label}: {delta_pm} pm");
            assert!(delta_ratio.abs() < 0.05, "{species} {label}: {delta_ratio}");
        }

        let engine = SigmaInfEngine::build(
            &df,
            SigmaInfConfig { l_max: 3, n_brueckner_orbs: 14, ..SigmaInfConfig::default() },
        );
        let orbitals = [
            (&model.br_s, model.lambda_s),
            (&model.br_p1_spec[0], model.lambda_p1),
            (&model.br_p3_spec[0], model.lambda_p3),
        ];
        let mut estimates = [([0.; 3], baseline.wavelength_nm); 2];
        for (index, step) in [1e-4, 5e-5].into_iter().enumerate() {
            let residue = orbitals.map(|(orbital, scale)| {
                engine.brueckner_residue(&df, orbital, scale, step).unwrap()
            });
            assert!(residue.iter().all(|z| z.is_finite() && *z > 0.));
            let [z_s, z_p1, z_p3] = residue;
            let amplitude_factor = [z_p1, z_p3].map(|z_p| (z_s * z_p).sqrt());
            let mut derivative_options = options.clone();
            derivative_options.norm_delta = amplitude_factor.map(|factor| factor - 1.);
            let row = model.tune_out_budget(&df, &workspace, &derivative_options).unwrap();
            assert_resolved(&row, measurement.d_cm);
            print_row(species, "derivative-only normalization", &row);
            println!(
                "{species} derivative step={step:.1e} Ha: Z={residue:.10?} M_factors={amplitude_factor:.10?} S={:?} ratio_factor={:.10} delta_lambda_pm={:+.9}",
                row.even_au.map(|matrix_element| matrix_element.powi(2)),
                z_p3 / z_p1,
                (row.wavelength_nm - baseline.wavelength_nm) * 1e3
            );
            estimates[index] = (residue, row.wavelength_nm);
        }

        let [(coarse_residue, coarse_root), (fine_residue, fine_root)] = estimates;
        for (coarse, fine) in coarse_residue.into_iter().zip(fine_residue) {
            assert!((coarse / fine - 1.).abs() < 2e-6, "{species}: residue differs by step size");
        }
        assert!(
            (coarse_root - fine_root).abs() < 1e-5,
            "{species}: derivative-only root differs by step size"
        );
    }
}
