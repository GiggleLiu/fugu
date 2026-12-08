//! Reproduce the quantitative comparison against independent tune-out measurements.
use super::*;
use crate::constants::{wavelength_nm_to_omega_au, HA_TO_CM};
use crate::dcb::all_order::{outer_core_energy_cutoff, visit_principal_cc_dipoles};
use crate::dcb::tuneout_budget::{
    dynamic_cc_tests,
    measurements::{measurements, Measurement},
    tests::resolved_options,
};
use crate::{load_atom, DcbConfig};

fn print_row(m: &Measurement, basis: &str, method: &str, row: &TuneOutRow) {
    assert!(row.alpha_scalar_au().abs() < 2e-8);
    eprintln!(
        "CBS_ROW {} {basis} {method} {:.10} {:.10} {:.10} {:.10} {:.10} {:+.7} {:.9} {:.9} {:.9}",
        m.species,
        row.even_au[0],
        row.even_au[1],
        row.strength_ratio,
        row.epsilon,
        row.wavelength_nm,
        (row.wavelength_nm - m.wavelength_nm) * 1000.,
        row.alpha_core_au,
        row.odd_au[0],
        row.odd_au[1]
    );
}

const METHODS: &[PrincipalCcMethod] = &[
    PrincipalCcMethod::Lccsd,
    PrincipalCcMethod::Sdpt,
    PrincipalCcMethod::Ccsd,
    PrincipalCcMethod::CcsdTriplesS1,
];

fn run_grid(
    grid: &[(usize, usize, bool)],
    methods: &[PrincipalCcMethod],
    dynamic: bool,
    spans: usize,
) -> Result<Vec<f64>> {
    use PrincipalCcMethod::{Ccsd, Sdpt};
    let mut failures = Vec::new();
    let mut sdpt_residuals_pm = Vec::new();
    for m in measurements() {
        let data = load_atom(m.species)?;
        let mut dc =
            DcbConfig::standard(data.z.value as u32, Some(data.mass_amu.value.round() as u32), 1);
        dc.n_spans = spans;
        dc.r_max = 45.;
        let df = DiracFockAtom::solve(dc);
        let e_s = -m.ionization_cm / HA_TO_CM;
        let [e_p1_au, e_p3_au] = m.d_cm.map(|w| e_s + w / HA_TO_CM);
        let input = EnergyMatched4cInput {
            e_s_au: e_s,
            e_p1_au,
            e_p3_au,
            source_label: "measured removal energy and D centroids".into(),
        };
        let sigma = SigmaInfConfig { l_max: 5, n_brueckner_orbs: 35, ..Default::default() };
        let r = CbsDipoleReference::new(&df, input, sigma, true)?;
        let opts = TuneOutOptions {
            next_p_gaps_au: Some(m.next_p_cm.map(|g| g / HA_TO_CM)),
            ..resolved_options(&m, m.f)
        };
        let base = r.model.tune_out_budget(&df, &r.workspace, &opts)?;
        print_row(&m, "full", "BrMatched", &base);
        let raw = r.model.tune_out_with_principal(&df, &r.workspace, &opts, |rpa, poles| {
            for (pole, [even, odd]) in
                poles.iter_mut().zip(vertices(&df, rpa, r.unscaled.each_ref()))
            {
                pole.even_au = even;
                pole.odd_au = odd;
            }
        })?;
        print_row(&m, "full", "BrUnscaled", &raw);
        let w = wavelength_nm_to_omega_au(base.wavelength_nm);
        for &(l, n, fno) in grid {
            let name = format!("{}-L{l}-n{n}-s{spans}", if fno { "FNO" } else { "Can" });
            eprintln!("CBS_START {} {name}", m.species);
            let cfg = LccsdConfig {
                l_max: l,
                k_max: 2 * l,
                n_virt_per_kappa: n,
                core_min_energy_au: outer_core_energy_cutoff(&df, 5),
                tol: 1e-7,
                mixing: 0.6,
                max_iters: 80,
                kernel_rank_tol: 1e-10,
            };
            let start = std::time::Instant::now();
            let active = r.active_space(
                if fno { VirtualBasis::Fno { candidates: 34 } } else { VirtualBasis::Canonical },
                &cfg,
            );
            let mut active = match active {
                Ok(active) => active,
                Err(error) => {
                    let message = format!("{} {name}: {error}", m.species);
                    eprintln!("CBS_FAILED {message}");
                    failures.push(message);
                    continue;
                }
            };
            eprintln!(
                "CBS_ACTIVE {} {name} core={} unscaled={:?} matched={:?}",
                m.species,
                active.engine.cs.core_indices.len(),
                active.static_d[0],
                active.static_d[1]
            );
            let mut dyn_shift = None;
            visit_principal_cc_dipoles(
                &active.engine.cs,
                &cfg,
                r.targets(),
                methods,
                |method, result| {
                    let wavefunction = match result {
                        Ok(row) => row,
                        Err(error) => {
                            let message = format!("{} {name} {method:?}: {error}", m.species);
                            eprintln!("CBS_FAILED {message}");
                            failures.push(message);
                            return;
                        }
                    };
                    eprintln!("CBS_CC {} {name} {method:?} static={:?} scaled={:?} s1_norm2={:?} scales={:?} energies={:?} convergence={:?}",
                    m.species,wavefunction.dipoles_au,wavefunction.scaled_dipoles_au,wavefunction.singles_norms,wavefunction.singles_scale,
                    wavefunction.correlation_energies_au,wavefunction.convergence);
                    let d = CbsPrincipalDipoles {
                        reference: &r,
                        active_static: active.static_d,
                        wavefunction,
                    };
                    for (br, b) in [
                        (BruecknerPrescription::Unscaled, "U"),
                        (BruecknerPrescription::EnergyMatched, "M"),
                    ] {
                        for (singles, s) in [
                            (ValenceSingles::AbInitio, "raw"),
                            (ValenceSingles::EnergyScaled, "sc"),
                        ] {
                            let label = format!("{method:?}-{b}-{s}");
                            match d.tune_out(&opts, br, singles) {
                                Ok(row) => {
                                    print_row(&m, &name, &label, &row);
                                    if method == Sdpt
                                        && br == BruecknerPrescription::EnergyMatched
                                        && matches!(singles, ValenceSingles::AbInitio)
                                    {
                                        sdpt_residuals_pm
                                            .push((row.wavelength_nm - m.wavelength_nm) * 1000.);
                                    }
                                }
                                Err(error) => {
                                    let message = format!("{} {name} {label}: {error}", m.species);
                                    eprintln!("CBS_FAILED {message}");
                                    failures.push(message);
                                }
                            }
                        }
                    }
                    if dynamic && method == Ccsd {
                        dyn_shift = Some(d.static_correction(
                            BruecknerPrescription::EnergyMatched,
                            ValenceSingles::AbInitio,
                        ));
                    }
                },
            )?;
            if let Some(shift) = dyn_shift {
                let optical = Rpa4cSolution::solve_active_e1(&df, &active.engine.cs, w, true)?;
                let u = dynamic_cc_tests::dynamic_ccsd_increment(
                    &df,
                    &mut active.engine.cs,
                    &cfg,
                    &active.rpa,
                    &optical,
                    active.matched.each_ref(),
                )?;
                eprintln!(
                    "CBS_DYNAMIC {} {name} w={w} cc_even={:?} cc_odd={:?} br_even={:?} br_odd={:?}",
                    m.species, u.cc_even, u.cc_odd, u.br_even, u.br_odd
                );
                let row =
                    r.model.tune_out_with_principal(&df, &r.workspace, &opts, |_, poles| {
                        for (i, pole) in poles.iter_mut().enumerate() {
                            pole.even_au += shift[i] + u.even_au[i];
                            pole.odd_au += u.odd_au[i];
                        }
                    })?;
                print_row(&m, &name, "Ccsd-M-dynamic", &row);
            }
            eprintln!("CBS_DONE {} {name} {:.2}s", m.species, start.elapsed().as_secs_f64());
        }
    }
    ensure!(failures.is_empty(), "incomplete comparisons: {}", failures.join(", "));
    Ok(sdpt_residuals_pm)
}

#[test]
#[ignore = "complete 3-species CBS dipoles with five active core subshells and triples"]
fn cbs_three_species() -> Result<()> {
    let residuals = run_grid(&[(4, 12, true)], METHODS, true, 38)?;
    // Uniform matched-Br SDpT, in measurement order K, Rb, Cs.
    // The third value records the observed miss of the 1 pm target.
    let expected = [-0.843663, -0.113447, -1.069106];
    assert_eq!(residuals.len(), expected.len());
    for (actual, frozen) in residuals.into_iter().zip(expected) {
        assert!((actual - frozen).abs() < 0.003, "SDpT regression: {actual} vs {frozen} pm");
    }
    Ok(())
}

#[test]
#[ignore = "radial and partial-wave convergence of the 3-species CBS dipoles"]
fn cbs_basis_convergence() -> Result<()> {
    run_grid(
        &[(4, 14, true), (4, 18, false), (5, 12, true), (5, 14, true), (5, 16, true)],
        METHODS,
        false,
        38,
    )?;
    Ok(())
}

#[test]
#[ignore = "DKB grid sensitivity of the 3-species CBS dipoles"]
fn cbs_bspline_convergence() -> Result<()> {
    run_grid(&[(4, 12, true)], METHODS, false, 44)?;
    Ok(())
}

/// Accuracy guard on all three independent wavelength references with one prescription.
#[test]
#[ignore = "three-species 44-span SDpT with 16 FNOs per partial wave"]
fn cbs_sdpt_resolved_targets() -> Result<()> {
    let residuals = run_grid(&[(5, 16, true)], &[PrincipalCcMethod::Sdpt], false, 44)?;
    let limits_pm = [1., 0.2, 1.];
    assert_eq!(residuals.len(), limits_pm.len());
    for ((m, residual), limit) in measurements().into_iter().zip(residuals).zip(limits_pm) {
        assert!(
            residual.abs() <= limit,
            "{} residual {residual:+.6} pm exceeds {limit} pm",
            m.species
        );
    }
    Ok(())
}
