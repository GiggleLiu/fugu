use super::tuneout_support::tuneout_measurements::measurements;
use super::tuneout_support::{print_row, resolved_options};
use anyhow::Result;
use fugu::constants::HA_TO_CM;
use fugu::dcb::all_order::{outer_core_energy_cutoff, LccsdConfig, PrincipalCcMethod};
use fugu::dcb::sigma_inf::{EnergyMatched4cInput, SigmaInfConfig};
use fugu::dcb::tuneout_budget::cbs_ccsd_dipole::{
    BruecknerPrescription, CbsDipoleReference, ValenceSingles, VirtualBasis,
};
use fugu::dcb::tuneout_budget::TuneOutOptions;
use fugu::{load_atom, DcbConfig, DiracFockAtom};

pub fn run_grid(
    grid: &[(usize, usize, bool)],
    methods: &[PrincipalCcMethod],
    spans: usize,
) -> Result<Vec<f64>> {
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
        let reference = CbsDipoleReference::new(&df, input, sigma, true)?;
        let opts = TuneOutOptions {
            next_p_gaps_au: Some(m.next_p_cm.map(|g| g / HA_TO_CM)),
            ..resolved_options(&m, m.f)
        };
        for &(l, n, fno) in grid {
            let name = format!("{}-L{l}-n{n}-s{spans}", if fno { "FNO" } else { "Can" });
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
            let basis =
                if fno { VirtualBasis::Fno { candidates: 34 } } else { VirtualBasis::Canonical };
            let start = std::time::Instant::now();
            for (&method, d) in methods.iter().zip(reference.solve(basis, &cfg, methods)?) {
                for (br, b) in [
                    (BruecknerPrescription::Unscaled, "U"),
                    (BruecknerPrescription::EnergyMatched, "M"),
                ] {
                    for (singles, s) in
                        [(ValenceSingles::AbInitio, "raw"), (ValenceSingles::EnergyScaled, "sc")]
                    {
                        let label = format!("{method:?}-{b}-{s}");
                        let row = d.tune_out(&opts, br, singles)?;
                        print_row(m.species, &format!("{name} {label}"), &row);
                        if method == PrincipalCcMethod::Sdpt
                            && br == BruecknerPrescription::EnergyMatched
                            && matches!(singles, ValenceSingles::AbInitio)
                        {
                            sdpt_residuals_pm.push((row.wavelength_nm - m.wavelength_nm) * 1000.);
                        }
                    }
                }
            }
            eprintln!("CBS_DONE {} {name} {:.2}s", m.species, start.elapsed().as_secs_f64());
        }
    }
    Ok(sdpt_residuals_pm)
}
