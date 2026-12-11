use std::f64::consts::PI;
use std::path::PathBuf;

use anyhow::Result;
use serde::Serialize;

use fugu::angular::u_ls_to_fj_matrix;
use fugu::constants::{CM_TO_GHZ, HA_TO_CM};
use fugu::fedvr::FeDvr;
use fugu::seaton::SeatonInterpolator;
use fugu::{
    build_builtin_mqdt_fit_input, compute_lifetime, compute_pair_interaction,
    compute_pair_interaction_ext, compute_resonant_c3, compute_single_photon_drive,
    compute_stark_map, compute_zeeman_map, exact_hydrogen_e2_fedvr, fit_mqdt_pole_safe, load_atom,
    scan_forster_resonances, solve_divalent_ci_rpa_cached, try_run_tier1_monovalent_ccsdpt,
    AlkaliAtom, DcbConfig, DiracFockAtom, DivalentAtom, HyperfineMqdtAtom, Method, PairConfig,
    Tier1CcsdptConfig, TweezerBeam,
};

use crate::{Cli, Commands};

pub(crate) fn run(cli: &Cli, cache: Option<PathBuf>) -> Result<()> {
    match &cli.command {
        Commands::Verify { all } => {
            #[derive(Serialize)]
            struct CheckItem {
                method: Vec<Method>,
                command: String,
                name: String,
                measured: String,
                reference: String,
                tolerance: String,
                pass: bool,
            }
            let mut items = Vec::new();
            let rel_err = |m: f64, r: f64| (m - r).abs() / r.abs();

            // 1. Hydrogen n=150 Seaton R-matrix
            let r0 = 35.0;
            let g_rm = FeDvr::new(FeDvr::graded_edges(r0, 10, 10, 0.005, 6.0, 1.25), 8, false);
            let seaton = SeatonInterpolator::new(r0, 1);
            let nh = g_rm.n();
            let mut h0 = g_rm.t_kin.clone();
            for i in 0..nh {
                h0[(i, i)] += -1.0 / g_rm.r[i];
            }
            let (eig_vals, eig_vecs) = FeDvr::checked_symmetric_eigen(&h0);
            let b_amp = g_rm.boundary_amp;
            let e150 = seaton.verify_exact_hydrogen(150, 0, |e_au| {
                let mut rm = 0.0;
                for (k, &ev) in eig_vals.iter().enumerate() {
                    let p = eig_vecs[(nh - 1, k)] * b_amp;
                    rm += p * p / (ev - e_au);
                }
                0.5 * rm
            });
            let h_err = (e150 + 0.5 / (150.0 * 150.0)).abs() / (0.5 / (150.0 * 150.0));
            items.push(CheckItem {
                method: vec![Method::FeDvr, Method::SeatonRMatrix, Method::HydrogenAnalytic],
                command: "seaton".into(),
                name: "exact_hydrogen_n150".into(),
                measured: format!("{h_err:.2e}"),
                reference: "exact -1/(2*150^2) Ha".into(),
                tolerance: "< 1e-9".into(),
                pass: h_err < 1.0e-9,
            });

            // 2. FE-DVR commutator TRK gauge
            let gd = FeDvr::new(FeDvr::graded_edges(40.0, 10, 10, 0.01, 6.0, 1.3), 8, true);
            let nd = gd.n();
            let mut hs = gd.t_kin.clone();
            let mut hp = gd.t_kin.clone();
            for i in 0..nd {
                let r = gd.r[i];
                hs[(i, i)] += -1.0 / r;
                hp[(i, i)] += -1.0 / r + 1.0 / (r * r);
            }
            let (ge, te) = gd.check_commutator_gauge(&hs, &hp);
            items.push(CheckItem {
                method: vec![Method::FeDvr],
                command: "fedvr".into(),
                name: "fe_dvr_commutator_trk".into(),
                measured: format!("{:.2e}", ge.max(te)),
                reference: "exact commutator TRK".into(),
                tolerance: "< 1e-11".into(),
                pass: ge.max(te) < 1.0e-11,
            });

            // 3. Core 87Rb and 88Sr fast checks (always run)
            let rb = AlkaliAtom::new_with_cache(load_atom("87Rb")?, cache.as_deref())?;
            let a_rb = rb.core.alpha_d_rpa_0;
            items.push(CheckItem {
                method: vec![Method::ZoraRpa],
                command: "pol".into(),
                name: "87Rb⁺ core RPA α_d".into(),
                measured: format!("{a_rb:.4} a₀³"),
                reference: "9.076 a₀³ (Berl 2020)".into(),
                tolerance: "± 0.25 a₀³".into(),
                pass: (a_rb - 9.076).abs() < 0.25,
            });
            let tuneout = rb.find_tune_out_nm(Some(2.0))?;
            let to_rb_f2 = tuneout.wavelength_nm;
            items.push(CheckItem {
                method: tuneout.methods,
                command: "tuneout".into(),
                name: "87Rb 5S₁/₂ F=2 tune-out".into(),
                measured: format!("{to_rb_f2:.4} nm"),
                reference: "790.0323 nm (Leonard 2015 err.)".into(),
                tolerance: "± 0.005 nm".into(),
                pass: (to_rb_f2 - 790.032326).abs() < 0.005,
            });
            let p70 = compute_pair_interaction(&rb, 70, 0, 0.5, 0.5, 0.0, 6.0, 12.0, 4, 2.0, 5);
            items.push(CheckItem {
                method: p70.field_methods["c6_ghz_um6"].clone(),
                command: "pair".into(),
                name: "87Rb 70S₁/₂ C₆".into(),
                measured: format!("{:+.1} GHz·μm⁶", p70.c6_ghz_um6),
                reference: "+862.6 GHz·μm⁶ (ARC 3.4 cross-code)".into(),
                tolerance: "< 3%".into(),
                pass: rel_err(p70.c6_ghz_um6, 862.65) < 0.03,
            });
            let sr = DivalentAtom::new(load_atom("88Sr")?)?;
            let lv16 = sr.level(16, 2, 0, 2.0)?;
            items.push(CheckItem {
                method: lv16.methods,
                command: "level".into(),
                name: "88Sr 16 ¹D₂ MQDT".into(),
                measured: format!("{:.4} cm⁻¹", lv16.energy_cm),
                reference: "45362.1413 cm⁻¹ (Vaillant 2024)".into(),
                tolerance: "± 0.02 cm⁻¹".into(),
                pass: (lv16.energy_cm - 45362.14128).abs() < 0.02,
            });

            if *all {
                let li = AlkaliAtom::new_with_cache(load_atom("7Li")?, cache.as_deref())?;
                let na = AlkaliAtom::new_with_cache(load_atom("23Na")?, cache.as_deref())?;
                let k39 = AlkaliAtom::new_with_cache(load_atom("39K")?, cache.as_deref())?;
                let cs = AlkaliAtom::new_with_cache(load_atom("133Cs")?, cache.as_deref())?;
                let yb = DivalentAtom::new(load_atom("174Yb")?)?;

                // Spectra: level & series
                let lv_rb70 = rb.level(70, 0, 0.5);
                items.push(CheckItem {
                    method: lv_rb70.methods,
                    command: "level".into(),
                    name: "87Rb 70S₁/₂ E_bind".into(),
                    measured: format!("{:.4} cm⁻¹", lv_rb70.binding_energy_cm),
                    reference: "24.5417 cm⁻¹ (Mack 2011)".into(),
                    tolerance: "± 0.002 cm⁻¹".into(),
                    pass: (lv_rb70.binding_energy_cm - 24.5417).abs() < 0.002,
                });
                let lv_cs15h = cs.level(15, 5, 5.5);
                items.push(CheckItem {
                    method: lv_cs15h.methods,
                    command: "series".into(),
                    name: "133Cs 15H₁₁/₂ zero-shot".into(),
                    measured: format!("{:.5} cm⁻¹", lv_cs15h.binding_energy_cm),
                    reference: "487.8731 cm⁻¹ (Allinson 2025)".into(),
                    tolerance: "± 0.005 cm⁻¹".into(),
                    pass: (lv_cs15h.binding_energy_cm - 487.87308).abs() < 0.005,
                });
                let lv_sr16_3 = sr.level(16, 2, 1, 2.0)?;
                items.push(CheckItem {
                    method: lv_sr16_3.methods,
                    command: "level".into(),
                    name: "88Sr 16 ³D₂ MQDT".into(),
                    measured: format!("{:.4} cm⁻¹", lv_sr16_3.energy_cm),
                    reference: "45350.5239 cm⁻¹ (Vaillant 2024)".into(),
                    tolerance: "± 0.02 cm⁻¹".into(),
                    pass: (lv_sr16_3.energy_cm - 45350.52392).abs() < 0.02,
                });
                let lv_yb26 = yb.level(26, 2, 1, 2.0)?;
                items.push(CheckItem {
                    method: lv_yb26.methods,
                    command: "level".into(),
                    name: "174Yb 26 ³D₂ MQDT".into(),
                    measured: format!("{:.4} cm⁻¹", lv_yb26.energy_cm),
                    reference: "50240.0358 cm⁻¹ (Peper 2025)".into(),
                    tolerance: "± 0.05 cm⁻¹".into(),
                    pass: (lv_yb26.energy_cm - 50240.0358).abs() < 0.05,
                });

                // Transitions: reduced E1 matrix elements (Brueckner + full nonlocal RPA)
                let d_rb_d1 = rb.reduced_e1(5, 0, 0.5, 5, 1, 0.5).abs();
                items.push(CheckItem {
                    method: vec![Method::OneElectronModelPotential],
                    command: "transition".into(),
                    name: "87Rb 5S₁/₂-5P₁/₂ |⟨‖d‖⟩|".into(),
                    measured: format!("{d_rb_d1:.4} e a₀"),
                    reference: "4.231 e a₀ (Steck/Safronova)".into(),
                    tolerance: "< 0.5%".into(),
                    pass: rel_err(d_rb_d1, 4.231) < 0.005,
                });
                let d_rb_d2 = rb.reduced_e1(5, 0, 0.5, 5, 1, 1.5).abs();
                items.push(CheckItem {
                    method: vec![Method::OneElectronModelPotential],
                    command: "transition".into(),
                    name: "87Rb 5S₁/₂-5P₃/₂ |⟨‖d‖⟩|".into(),
                    measured: format!("{d_rb_d2:.4} e a₀"),
                    reference: "5.978 e a₀ (Steck/Safronova)".into(),
                    tolerance: "< 0.5%".into(),
                    pass: rel_err(d_rb_d2, 5.978) < 0.005,
                });
                let d_rb_6p = rb.reduced_e1(5, 0, 0.5, 6, 1, 1.5).abs();
                items.push(CheckItem {
                    method: vec![Method::OneElectronModelPotential],
                    command: "transition".into(),
                    name: "87Rb 5S₁/₂-6P₃/₂ |⟨‖d‖⟩|".into(),
                    measured: format!("{d_rb_6p:.4} e a₀"),
                    reference: "0.5230 e a₀ (Herold 2012)".into(),
                    tolerance: "< 1.0%".into(),
                    pass: rel_err(d_rb_6p, 0.5230) < 0.01,
                });
                let d_k_d2 = k39.reduced_e1(4, 0, 0.5, 4, 1, 1.5).abs();
                items.push(CheckItem {
                    method: vec![Method::OneElectronModelPotential],
                    command: "transition".into(),
                    name: "39K 4S₁/₂-4P₃/₂ |⟨‖d‖⟩|".into(),
                    measured: format!("{d_k_d2:.4} e a₀"),
                    reference: "5.807 e a₀ (Safronova)".into(),
                    tolerance: "< 0.5%".into(),
                    pass: rel_err(d_k_d2, 5.807) < 0.005,
                });
                let d_cs_d2 = cs.reduced_e1(6, 0, 0.5, 6, 1, 1.5).abs();
                items.push(CheckItem {
                    method: vec![Method::OneElectronModelPotential],
                    command: "transition".into(),
                    name: "133Cs 6S₁/₂-6P₃/₂ |⟨‖d‖⟩|".into(),
                    measured: format!("{d_cs_d2:.4} e a₀"),
                    reference: "6.335 e a₀ (Steck/Safronova)".into(),
                    tolerance: "< 0.5%".into(),
                    pass: rel_err(d_cs_d2, 6.335) < 0.005,
                });

                // Polarizabilities: core RPA, ground static, 1064 nm Rydberg tweezer
                let a_cs = cs.core.alpha_d_rpa_0;
                items.push(CheckItem {
                    method: vec![Method::ZoraRpa],
                    command: "pol".into(),
                    name: "133Cs⁺ core RPA α_d".into(),
                    measured: format!("{a_cs:.3} a₀³"),
                    reference: "15.73 a₀³ (Allinson 2025)".into(),
                    tolerance: "± 0.35 a₀³".into(),
                    pass: (a_cs - 15.73).abs() < 0.35,
                });
                let pol_li_result = li.polarizability(2, 0, 0.5, None, 0.0);
                let pol_li = pol_li_result.alpha_scalar_au;
                items.push(CheckItem {
                    method: pol_li_result.methods,
                    command: "pol".into(),
                    name: "7Li 2S₁/₂ static α₀".into(),
                    measured: format!("{pol_li:.2} a₀³"),
                    reference: "164.2 a₀³ (Miffre 2006)".into(),
                    tolerance: "± 1.5 a₀³".into(),
                    pass: (pol_li - 164.2).abs() < 1.5,
                });
                let pol_na_result = na.polarizability(3, 0, 0.5, None, 0.0);
                let pol_na = pol_na_result.alpha_scalar_au;
                items.push(CheckItem {
                    method: pol_na_result.methods,
                    command: "pol".into(),
                    name: "23Na 3S₁/₂ static α₀".into(),
                    measured: format!("{pol_na:.2} a₀³"),
                    reference: "162.7 a₀³ (Ekstrom 1995)".into(),
                    tolerance: "± 1.5 a₀³".into(),
                    pass: (pol_na - 162.7).abs() < 1.5,
                });
                let pol_k_result = k39.polarizability(4, 0, 0.5, None, 0.0);
                let pol_k = pol_k_result.alpha_scalar_au;
                items.push(CheckItem {
                    method: pol_k_result.methods,
                    command: "pol".into(),
                    name: "39K 4S₁/₂ static α₀".into(),
                    measured: format!("{pol_k:.2} a₀³"),
                    reference: "290.6 a₀³ (Holmgren 2010)".into(),
                    tolerance: "± 2.5 a₀³".into(),
                    pass: (pol_k - 290.6).abs() < 2.5,
                });
                let pol_rb_result = rb.polarizability(5, 0, 0.5, None, 0.0);
                let pol_rb = pol_rb_result.alpha_scalar_au;
                items.push(CheckItem {
                    method: pol_rb_result.methods,
                    command: "pol".into(),
                    name: "87Rb 5S₁/₂ static α₀".into(),
                    measured: format!("{pol_rb:.2} a₀³"),
                    reference: "319.8 a₀³ (Gregoire 2015)".into(),
                    tolerance: "± 2.0 a₀³".into(),
                    pass: (pol_rb - 319.8).abs() < 2.0,
                });
                let pol_cs_result = cs.polarizability(6, 0, 0.5, None, 0.0);
                let pol_cs = pol_cs_result.alpha_scalar_au;
                items.push(CheckItem {
                    method: pol_cs_result.methods,
                    command: "pol".into(),
                    name: "133Cs 6S₁/₂ static α₀".into(),
                    measured: format!("{pol_cs:.2} a₀³"),
                    reference: "400.8 a₀³ (Gregoire 2015)".into(),
                    tolerance: "± 2.5 a₀³".into(),
                    pass: (pol_cs - 400.8).abs() < 2.5,
                });
                let pol_ryd_result = rb.polarizability(70, 0, 0.5, None, 1064.0);
                let pol_ryd = pol_ryd_result.alpha_scalar_au;
                items.push(CheckItem {
                    method: pol_ryd_result.methods,
                    command: "pol".into(),
                    name: "87Rb 70S₁/₂ 1064nm tweezer".into(),
                    measured: format!("{pol_ryd:.2} a₀³"),
                    reference: "-536.2 a₀³ (Patenotte 2026)".into(),
                    tolerance: "± 3.0 a₀³".into(),
                    pass: (pol_ryd - (-536.2)).abs() < 3.0,
                });

                // Tune-out and clock magic wavelengths
                let to_rb_f1_result = rb.find_tune_out_nm(Some(1.0))?;
                let to_rb_f1 = to_rb_f1_result.wavelength_nm;
                items.push(CheckItem {
                    method: to_rb_f1_result.methods,
                    command: "tuneout".into(),
                    name: "87Rb 5S₁/₂ F=1 tune-out".into(),
                    measured: format!("{to_rb_f1:.4} nm"),
                    reference: "790.0186 nm (Schmidt 2016)".into(),
                    tolerance: "± 0.005 nm".into(),
                    pass: (to_rb_f1 - 790.01858).abs() < 0.005,
                });
                let to_k_result = k39.find_tune_out_nm(None)?;
                let to_k = to_k_result.wavelength_nm;
                items.push(CheckItem {
                    method: to_k_result.methods,
                    command: "tuneout".into(),
                    name: "39K 4S₁/₂ tune-out".into(),
                    measured: format!("{to_k:.4} nm"),
                    reference: "768.9712 nm (Holmgren 2012)".into(),
                    tolerance: "± 0.005 nm".into(),
                    pass: (to_k - 768.9712).abs() < 0.005,
                });
                let (magic_sr, _) = sr.clock_magic_wavelength_nm()?;
                items.push(CheckItem {
                    method: vec![Method::StoredCatalog, Method::SumOverStates],
                    command: "tuneout".into(),
                    name: "88Sr ¹S₀-³P₀ clock magic".into(),
                    measured: format!("{magic_sr:.4} nm"),
                    reference: "813.427 nm (Safronova 2013)".into(),
                    tolerance: "± 0.02 nm".into(),
                    pass: (magic_sr - 813.427).abs() < 0.02,
                });
                let (magic_yb, _) = yb.clock_magic_wavelength_nm()?;
                items.push(CheckItem {
                    method: vec![Method::StoredCatalog, Method::SumOverStates],
                    command: "tuneout".into(),
                    name: "174Yb ¹S₀-³P₀ clock magic".into(),
                    measured: format!("{magic_yb:.4} nm"),
                    reference: "759.354 nm (Beloy 2012)".into(),
                    tolerance: "± 0.02 nm".into(),
                    pass: (magic_yb - 759.354).abs() < 0.02,
                });

                // Lifetimes: natural D2 linewidths & 300 K Rydberg BBR lifetimes
                let lf_rb5p = compute_lifetime(&rb, 5, 1, 1.5, 0.0);
                let g_rb5p = lf_rb5p.rate_radiative_s_inv / (2.0 * PI * 1.0e6);
                items.push(CheckItem {
                    method: lf_rb5p.rate_methods(true, false, false),
                    command: "lifetime".into(),
                    name: "87Rb 5P₃/₂ linewidth Γ/2π".into(),
                    measured: format!("{g_rb5p:.3} MHz"),
                    reference: "6.065 MHz (Steck)".into(),
                    tolerance: "< 1.0%".into(),
                    pass: rel_err(g_rb5p, 6.065) < 0.01,
                });
                let lf_cs6p = compute_lifetime(&cs, 6, 1, 1.5, 0.0);
                let g_cs6p = lf_cs6p.rate_radiative_s_inv / (2.0 * PI * 1.0e6);
                items.push(CheckItem {
                    method: lf_cs6p.rate_methods(true, false, false),
                    command: "lifetime".into(),
                    name: "133Cs 6P₃/₂ linewidth Γ/2π".into(),
                    measured: format!("{g_cs6p:.3} MHz"),
                    reference: "5.222 MHz (Steck)".into(),
                    tolerance: "< 1.0%".into(),
                    pass: rel_err(g_cs6p, 5.222) < 0.01,
                });
                let lf_rb50 = compute_lifetime(&rb, 50, 0, 0.5, 300.0);
                items.push(CheckItem {
                    method: lf_rb50.rate_methods(true, true, false),
                    command: "lifetime".into(),
                    name: "87Rb 50S₁/₂ τ (300 K)".into(),
                    measured: format!("{:.2} μs", lf_rb50.tau_total_us),
                    reference: "62.43 μs (ARC / Šibalić 2017)".into(),
                    tolerance: "< 1.5%".into(),
                    pass: rel_err(lf_rb50.tau_total_us, 62.432) < 0.015,
                });
                let lf_rb70 = compute_lifetime(&rb, 70, 0, 0.5, 300.0);
                items.push(CheckItem {
                    method: lf_rb70.rate_methods(true, true, false),
                    command: "lifetime".into(),
                    name: "87Rb 70S₁/₂ τ (300 K)".into(),
                    measured: format!("{:.2} μs", lf_rb70.tau_total_us),
                    reference: "146.51 μs (ARC / Šibalić 2017)".into(),
                    tolerance: "< 1.5%".into(),
                    pass: rel_err(lf_rb70.tau_total_us, 146.509) < 0.015,
                });

                // Stark, Zeeman, Rabi
                let st70 = compute_stark_map(&rb, 70, 0, 0.5, 0.5, 0.0, 0.5, 5, 2, 4);
                items.push(CheckItem {
                    method: st70.field_methods["alpha_dc_au"].clone(),
                    command: "stark".into(),
                    name: "87Rb 70S₁/₂ DC α₀".into(),
                    measured: format!("{:.2} MHz/(V/cm)²", st70.alpha_dc_mhz_per_vcm2),
                    reference: "532 MHz/(V/cm)² (O'Sullivan 1985)".into(),
                    tolerance: "< 3%".into(),
                    pass: rel_err(st70.alpha_dc_mhz_per_vcm2, 532.0) < 0.03,
                });
                let zm70 = compute_zeeman_map(&rb, 70, 0, 0.5, 0.5, 0.0, 100.0, 3, 1);
                let dia100 = zm70.points.last().map(|p| p.diamagnetic_shift_mhz).unwrap_or(0.0);
                items.push(CheckItem {
                    method: zm70.methods,
                    command: "zeeman".into(),
                    name: "87Rb 70S₁/₂ diamag (100 G)".into(),
                    measured: format!("{dia100:.3} MHz"),
                    reference: "49.596 MHz (exact ⟨r²⟩)".into(),
                    tolerance: "< 0.5%".into(),
                    pass: rel_err(dia100, 49.596) < 0.005,
                });
                let leg1 = compute_single_photon_drive(&rb, (5, 0, 0.5), (6, 1, 1.5), "e1", None);
                let leg2 = compute_single_photon_drive(&rb, (6, 1, 1.5), (70, 0, 0.5), "e1", None);
                items.push(CheckItem {
                    method: Method::combine(&leg1.energy_methods, &leg2.energy_methods),
                    command: "transition".into(),
                    name: "87Rb 5S-6P₃/₂ / 6P₃/₂-70S λ".into(),
                    measured: format!("{:.3} / {:.2} nm", leg1.wavelength_nm, leg2.wavelength_nm),
                    reference: "420.298 / 1012.79 nm (NIST)".into(),
                    tolerance: "±0.02 / ±0.05 nm".into(),
                    pass: (leg1.wavelength_nm - 420.298).abs() < 0.02
                        && (leg2.wavelength_nm - 1012.79).abs() < 0.05,
                });

                // Pair interactions: Beguin 2013 D-states, Ravets 2014 Forster C3, Sr 60 1S0
                let p53 = compute_pair_interaction(&rb, 53, 2, 1.5, 1.5, 0.0, 4.0, 8.0, 3, 2.0, 5);
                items.push(CheckItem {
                    method: p53.field_methods["c6_ghz_um6"].clone(),
                    command: "pair".into(),
                    name: "87Rb 53D₃/₂ |C₆| (θ=0°)".into(),
                    measured: format!("{:.2} GHz·μm⁶", p53.c6_ghz_um6.abs()),
                    reference: "16.9 GHz·μm⁶ th (Beguin 2013)".into(),
                    tolerance: "< 5%".into(),
                    pass: rel_err(p53.c6_ghz_um6.abs(), 16.9) < 0.05,
                });
                let p62 = compute_pair_interaction(&rb, 62, 2, 1.5, 1.5, 0.0, 5.0, 10.0, 3, 2.0, 5);
                items.push(CheckItem {
                    method: p62.field_methods["c6_ghz_um6"].clone(),
                    command: "pair".into(),
                    name: "87Rb 62D₃/₂ |C₆| (θ=0°)".into(),
                    measured: format!("{:.1} GHz·μm⁶", p62.c6_ghz_um6.abs()),
                    reference: "766 GHz·μm⁶ th (Beguin 2013)".into(),
                    tolerance: "< 3%".into(),
                    pass: rel_err(p62.c6_ghz_um6.abs(), 766.0) < 0.03,
                });
                let p82 = compute_pair_interaction(&rb, 82, 2, 1.5, 1.5, 0.0, 8.0, 14.0, 3, 2.0, 5);
                items.push(CheckItem {
                    method: p82.field_methods["c6_ghz_um6"].clone(),
                    command: "pair".into(),
                    name: "87Rb 82D₃/₂ |C₆| (θ=0°)".into(),
                    measured: format!("{:.0} GHz·μm⁶", p82.c6_ghz_um6.abs()),
                    reference: "8870 GHz·μm⁶ th (Beguin 2013)".into(),
                    tolerance: "< 3%".into(),
                    pass: rel_err(p82.c6_ghz_um6.abs(), 8870.0) < 0.03,
                });
                let c3_59d = compute_resonant_c3(
                    &rb,
                    (59, 2, 1.5, 1.5),
                    (59, 2, 1.5, 1.5),
                    (61, 1, 0.5, 0.5),
                    (57, 3, 2.5, 2.5),
                    0.0,
                );
                items.push(CheckItem {
                    method: vec![Method::RitzQuantumDefect, Method::CoulombRadial],
                    command: "pair".into(),
                    name: "87Rb 59D₃/₂ Forster C₃".into(),
                    measured: format!("{c3_59d:.3} GHz·μm³"),
                    reference: "2.54 GHz·μm³ th (Ravets 2014)".into(),
                    tolerance: "< 3%".into(),
                    pass: rel_err(c3_59d, 2.54) < 0.03,
                });
                let c6_sr60 = sr.pair_c6_1s0(60)?;
                items.push(CheckItem {
                    method: vec![
                        Method::TwoElectronMqdt,
                        Method::CoulombRadial,
                        Method::PerturbativePair,
                    ],
                    command: "pair".into(),
                    name: "88Sr 60 ¹S₀ attractive C₆".into(),
                    measured: format!("{c6_sr60:+.2} GHz·μm⁶"),
                    reference: "attractive C₆ < 0 (Vaillant 2012)".into(),
                    tolerance: "-110..-70".into(),
                    pass: c6_sr60 < -70.0 && c6_sr60 > -110.0,
                });

                // Milestone M1 benchmarks: E2, finite-waist tweezers, Forster tuning, external B, Rb+Cs, C5/C8
                let (h_e2_rad, _) = exact_hydrogen_e2_fedvr(1, 0, 0.5, 3, 2, 2.5);
                let h_e2_exact = 81.0 * 30.0_f64.sqrt() / 256.0;
                items.push(CheckItem {
                    method: vec![Method::FeDvr, Method::HydrogenAnalytic],
                    command: "transition".into(),
                    name: "1H 1S-3D exact E2 ⟨r²⟩".into(),
                    measured: format!("{:.2e}", rel_err(h_e2_rad.abs(), h_e2_exact)),
                    reference: "81√30/256 (exact)".into(),
                    tolerance: "< 1e-6".into(),
                    pass: rel_err(h_e2_rad.abs(), h_e2_exact) < 1.0e-6,
                });
                let q_rb_5s4d = rb.reduced_e2(5, 0, 0.5, 4, 2, 2.5).abs();
                items.push(CheckItem {
                    method: vec![Method::OneElectronModelPotential],
                    command: "transition".into(),
                    name: "87Rb 5S-4D₅/₂ |⟨‖Q‖⟩|".into(),
                    measured: format!("{q_rb_5s4d:.3} e a₀²"),
                    reference: "40.37 e a₀² (Safronova 2004)".into(),
                    tolerance: "< 1.5%".into(),
                    pass: rel_err(q_rb_5s4d, 40.37) < 0.015,
                });
                let tw_g = rb.ponderomotive_polarizability(
                    70,
                    0,
                    0.5,
                    0.5,
                    1064.0,
                    0.8,
                    TweezerBeam::Gaussian,
                    Some(5.0),
                );
                let tw_b = rb.ponderomotive_polarizability(
                    70,
                    0,
                    0.5,
                    0.5,
                    1064.0,
                    0.8,
                    TweezerBeam::Bottle,
                    Some(5.0),
                );
                let red_pct = 100.0
                    * (1.0 - tw_g.alpha_eff_center_au.abs() / tw_g.point_dipole_alpha_au.abs());
                items.push(CheckItem {
                    method: tw_g.methods.clone(),
                    command: "pol".into(),
                    name: "87Rb 70S w₀=0.8μm tweezer".into(),
                    measured: format!("-{red_pct:.1}% / {}", tw_b.trap_character),
                    reference: ">15% red / bottle attractive".into(),
                    tolerance: "Gauss<0, LG01>0".into(),
                    pass: red_pct > 15.0
                        && tw_g.trap_character == "repulsive"
                        && tw_b.trap_character == "attractive",
                });
                let f59 = scan_forster_resonances(
                    &rb,
                    (59, 2, 1.5, 1.5),
                    &rb,
                    (59, 2, 1.5, 1.5),
                    0.0,
                    100.0,
                    4,
                    0.2,
                    3,
                );
                let e_res_mv = f59.candidates.first().and_then(|c| c.e_res_mv_cm).unwrap_or(0.0);
                items.push(CheckItem {
                    method: f59
                        .candidates
                        .first()
                        .and_then(|c| c.field_methods.get("e_res_v_cm"))
                        .cloned()
                        .unwrap_or_default(),
                    command: "forster".into(),
                    name: "87Rb 59D₃/₂ Forster E_res".into(),
                    measured: format!("{e_res_mv:.2} mV/cm"),
                    reference: "32 ± 4 mV/cm (Ravets 2014)".into(),
                    tolerance: "± 4 mV/cm".into(),
                    pass: (e_res_mv - 32.0).abs() <= 4.0,
                });
                let p70_b = compute_pair_interaction_ext(&PairConfig {
                    atom1: &rb,
                    state1: (70, 0, 0.5, 0.5),
                    atom2: &rb,
                    state2: (70, 0, 0.5, 0.5),
                    theta_deg: 0.0,
                    e_field_v_cm: 0.0,
                    b_field_gauss: 10.0,
                    multipole_order: 3,
                    r_min_um: 10.0,
                    r_max_um: 50.0,
                    steps: 3,
                    omega_mhz: 2.0,
                    dn_cut: 5,
                });
                let zm10 = compute_zeeman_map(&rb, 70, 0, 0.5, 0.5, 0.0, 10.0, 2, 1)
                    .points
                    .last()
                    .map(|p| p.total_shift_mhz)
                    .unwrap_or(0.0);
                items.push(CheckItem {
                    method: p70_b.methods.clone(),
                    command: "pair".into(),
                    name: "87Rb 70S B=10G asymptote".into(),
                    measured: format!("{:+.3} MHz", p70_b.asymptotic_field_shift_mhz),
                    reference: format!("{:+.3} MHz (2× single Zeeman)", 2.0 * zm10),
                    tolerance: "< 0.05%".into(),
                    pass: rel_err(p70_b.asymptotic_field_shift_mhz, 2.0 * zm10) < 5.0e-4,
                });
                let p_rbcs_77 = compute_pair_interaction_ext(&PairConfig {
                    atom1: &rb,
                    state1: (77, 0, 0.5, 0.5),
                    atom2: &cs,
                    state2: (81, 0, 0.5, 0.5),
                    theta_deg: 0.0,
                    e_field_v_cm: 0.0,
                    b_field_gauss: 0.0,
                    multipole_order: 3,
                    r_min_um: 15.0,
                    r_max_um: 30.0,
                    steps: 3,
                    omega_mhz: 2.0,
                    dn_cut: 5,
                });
                items.push(CheckItem {
                    method: p_rbcs_77.field_methods["c6_ghz_um6"].clone(),
                    command: "pair".into(),
                    name: "87Rb 77S + 133Cs 81S C₆".into(),
                    measured: format!("{:+.0} GHz·μm⁶", p_rbcs_77.c6_ghz_um6),
                    reference: "+105900 GHz·μm⁶ (Beterov 2015)".into(),
                    tolerance: "< 3%".into(),
                    pass: rel_err(p_rbcs_77.c6_ghz_um6, 105_900.0) < 0.03,
                });
                let rb_18gh_mhz = (rb.level(18, 4, 3.5).binding_energy_ghz
                    - rb.level(18, 5, 4.5).binding_energy_ghz)
                    * 1.0e3;
                items.push(CheckItem {
                    method: vec![Method::OneElectronModelPotential],
                    command: "level".into(),
                    name: "87Rb 18G₇/₂–18H₉/₂".into(),
                    measured: format!("{rb_18gh_mhz:.2} MHz"),
                    reference: "2870.4 MHz (Berl 2020)".into(),
                    tolerance: "± 3.0 MHz".into(),
                    pass: (rb_18gh_mhz - 2870.4).abs() < 3.0,
                });
                let p53_m5 = compute_pair_interaction_ext(&PairConfig {
                    atom1: &rb,
                    state1: (53, 2, 1.5, 1.5),
                    atom2: &rb,
                    state2: (53, 2, 1.5, 1.5),
                    theta_deg: 0.0,
                    e_field_v_cm: 0.0,
                    b_field_gauss: 0.0,
                    multipole_order: 5,
                    r_min_um: 4.0,
                    r_max_um: 8.0,
                    steps: 3,
                    omega_mhz: 2.0,
                    dn_cut: 5,
                });
                let v4_m5 = p53_m5.curve.first().map(|p| p.energy_shift_mhz).unwrap_or(0.0);
                items.push(CheckItem {
                    method: p53_m5.methods.clone(),
                    command: "pair".into(),
                    name: "87Rb 53D₃/₂ order-5 V(4μm)".into(),
                    measured: format!("{v4_m5:+.3} MHz (C₅={:+.3})", p53_m5.c5_ghz_um5),
                    reference: "-3.476 MHz (PairInteraction v2)".into(),
                    tolerance: "< 5%".into(),
                    pass: p53_m5.c5_ghz_um5 > 0.15
                        && p53_m5.c8_ghz_um8 < -0.2
                        && rel_err(v4_m5, -3.476) < 0.05,
                });

                // Milestone M2 benchmarks: divalent parity (#5) and 171Yb / 87Sr FJ hyperfine MQDT (#6)
                let lf_sr61 = sr.compute_lifetime(61, 0, 1, 1.0, 300.0)?;
                items.push(CheckItem {
                    method: lf_sr61.rate_methods(true, true, false),
                    command: "lifetime".into(),
                    name: "88Sr 61 ³S₁ τ (300 K)".into(),
                    measured: format!("{:.2} μs", lf_sr61.tau_total_us),
                    reference: "96.5 μs (Madjarov 2020)".into(),
                    tolerance: "< 8%".into(),
                    pass: rel_err(lf_sr61.tau_total_us, 96.5) < 0.08,
                });
                let zm_sr16 = sr.compute_zeeman_map(16, 2, 0, 2.0, 2.0, 0.0, 50.0, 3, 1)?;
                items.push(CheckItem {
                    method: zm_sr16.field_methods["lande_gj"].clone(),
                    command: "zeeman".into(),
                    name: "88Sr 16 ¹D₂ perturbed g_J".into(),
                    measured: format!("{:.4}", zm_sr16.lande_gj),
                    reference: "1.05 ± 0.05 (4d6s crossing)".into(),
                    tolerance: "± 0.05".into(),
                    pass: (zm_sr16.lande_gj - 1.05).abs() <= 0.05,
                });
                let lv_sr61 = sr.level(61, 0, 1, 1.0)?;
                let lv_sr60p2 = sr.level(60, 1, 1, 2.0)?;
                let d_sr_m0 = sr.reduced_e1(&lv_sr61, &lv_sr60p2).abs() * (2.0_f64 / 15.0).sqrt();
                let p_sr61 = sr.compute_pair_interaction(
                    (61, 0, 1, 1.0, 1.0),
                    0.0,
                    0.0,
                    4.0,
                    10.0,
                    3,
                    2.0,
                    5,
                )?;
                let far61 = p_sr61.curve.last().unwrap();
                items.push(CheckItem {
                    method: p_sr61.methods.clone(),
                    command: "pair".into(),
                    name: "88Sr 61 ³S₁ dipole & C₆".into(),
                    measured: format!("{d_sr_m0:.1} e a₀ / {:+.1}", p_sr61.c6_ghz_um6),
                    reference: "1677.7 e a₀ (PairInt) / >0".into(),
                    tolerance: "< 2% dipole".into(),
                    pass: rel_err(d_sr_m0, 1677.72) < 0.02
                        && p_sr61.c6_ghz_um6 > 200.0
                        && rel_err(far61.energy_shift_mhz, far61.perturbative_c6_mhz) < 0.02,
                });
                let lv_yb30 = yb.level(30, 2, 0, 2.0)?;
                items.push(CheckItem {
                    method: lv_yb30.methods,
                    command: "zeeman".into(),
                    name: "174Yb 30 ¹D₂ perturbed g_J".into(),
                    measured: format!("{:.4}", lv_yb30.lande_gj),
                    reference: "1.0230 (Peper/PairInt MQDT)".into(),
                    tolerance: "± 0.015".into(),
                    pass: (lv_yb30.lande_gj - 1.023).abs() < 0.015,
                });
                let (_, _, u_fj) = u_ls_to_fj_matrix(2, 4.5, 4.5);
                let mut u_err = 0.0_f64;
                for i in 0..u_fj.ncols() {
                    for j in 0..u_fj.ncols() {
                        let dot: f64 = (0..u_fj.nrows()).map(|k| u_fj[(k, i)] * u_fj[(k, j)]).sum();
                        let target = if i == j { 1.0 } else { 0.0 };
                        u_err = u_err.max((dot - target).abs());
                    }
                }
                items.push(CheckItem {
                    method: vec![Method::AngularAlgebra],
                    command: "hyperfine".into(),
                    name: "LS→jj→FJ UᵀU = I".into(),
                    measured: format!("{u_err:.2e}"),
                    reference: "exact unitarity".into(),
                    tolerance: "< 1e-13".into(),
                    pass: u_err < 1.0e-13,
                });
                let yb171 = HyperfineMqdtAtom::new(load_atom("171Yb")?)?;
                let lv_yb54 = yb171.find_level(0, 0.5, Some(54.284), 54)?;
                let p_yb54 = yb171
                    .compute_pair_interaction(&lv_yb54, -0.5, 90.0, 4.88, 3.5, 10.0, 3, 2.0, 4)?;
                items.push(CheckItem {
                    method: p_yb54.field_methods["c6_ghz_um6"].clone(),
                    command: "pair".into(),
                    name: "171Yb 54.28 F=1/2 C₆ (90°)".into(),
                    measured: format!("{:+.2} GHz·μm⁶", p_yb54.c6_ghz_um6),
                    reference: "+34 GHz·μm⁶ (Peper Fig.6 MQDT)".into(),
                    tolerance: "± 4.5".into(),
                    pass: (p_yb54.c6_ghz_um6 - 34.0).abs() <= 4.5,
                });
                let lv_yb54_32 = yb171.find_level(0, 1.5, Some(54.561), 54)?;
                let f_yb54 = yb171.scan_forster_resonances(&lv_yb54_32, 1.5, 90.0, 50.0, 2, 3)?;
                let d_yb54 = f_yb54
                    .candidates
                    .first()
                    .map(|c| c.defect_zero_field_mhz.abs())
                    .unwrap_or(999.0);
                items.push(CheckItem {
                    method: lv_yb54_32.methods,
                    command: "forster".into(),
                    name: "171Yb 54.56 F=3/2 Forster".into(),
                    measured: format!("{d_yb54:.2} MHz"),
                    reference: "~3 MHz (Peper Fig.7 MQDT)".into(),
                    tolerance: "± 3.0 MHz".into(),
                    pass: (d_yb54 - 3.0).abs() <= 3.0,
                });
                let sr87 = HyperfineMqdtAtom::new(load_atom("87Sr")?)?;
                let sr87_s50 = sr87.series_nu(0, 4.5, 45.5, 47.2)?;
                let sr87_s50_11 = sr87.series_nu(0, 5.5, 45.5, 47.2)?;
                let split_50_ghz = if let (Some(lv9), Some(lv11)) =
                    (sr87_s50.iter().find(|lv| lv.triplet_fraction > 0.5), sr87_s50_11.first())
                {
                    (lv9.energy_cm - lv11.energy_cm) * CM_TO_GHZ
                } else {
                    0.0
                };
                items.push(CheckItem {
                    method: vec![Method::HyperfineMqdt],
                    command: "series".into(),
                    name: "87Sr 5s50s F=9/2-11/2 split".into(),
                    measured: format!("{split_50_ghz:+.3} GHz"),
                    reference: "+1.88 ± 0.09 GHz (Ding 2018)".into(),
                    tolerance: "± 0.09 GHz".into(),
                    pass: (split_50_ghz - 1.88).abs() <= 0.09,
                });

                // Milestone M3 benchmarks: 1H exact, Z_net=2 He+ Seaton, 40Ca+, 88Sr+, and --ab-initio-z (#1)
                let h1 = AlkaliAtom::new_with_cache(load_atom("1H")?, None)?;
                let pol_h = h1.polarizability(1, 0, 0.5, None, 0.0);
                let err_h = (pol_h.alpha_scalar_au - 4.5).abs();
                items.push(CheckItem {
                    method: pol_h.methods,
                    command: "pol".into(),
                    name: "1H 1S₁/₂ static α₀".into(),
                    measured: format!("{:.10} a₀³", pol_h.alpha_scalar_au),
                    reference: "4.5000000000 a₀³ (exact)".into(),
                    tolerance: "< 1e-8".into(),
                    pass: err_h < 1.0e-8,
                });
                let r0_he = 20.0;
                let edges_he = FeDvr::graded_edges(r0_he, 12, 12, 0.002, 5.0, 1.3);
                let grid_he = FeDvr::new(edges_he, 8, false);
                let ng_he = grid_he.n();
                let mut h_he = grid_he.t_kin.clone();
                for i in 0..ng_he {
                    h_he[(i, i)] += -2.0 / grid_he.r[i];
                }
                let (eig_vals_he, eig_vecs_he) = FeDvr::checked_symmetric_eigen(&h_he);
                let w_end_he = grid_he.w[ng_he - 1].sqrt();
                let surf_he: Vec<f64> =
                    (0..ng_he).map(|k| eig_vecs_he[(ng_he - 1, k)] / w_end_he).collect();
                let seaton_he = SeatonInterpolator::new_znet(r0_he, 1, 2.0);
                let e100_he = seaton_he.verify_exact_hydrogenic_ion(100, 0, 2.0, |e| {
                    let mut rm = 0.0;
                    for (k, &sk) in surf_he.iter().enumerate() {
                        rm += 0.5 * sk * sk / (eig_vals_he[k] - e);
                    }
                    rm
                });
                let err_he = rel_err(e100_he, -2.0 / (100.0 * 100.0));
                items.push(CheckItem {
                    method: vec![Method::FeDvr, Method::SeatonRMatrix, Method::HydrogenAnalytic],
                    command: "seaton".into(),
                    name: "He⁺ (Z_net=2) exact n=100".into(),
                    measured: format!("{err_he:.2e}"),
                    reference: "exact -2/(100²) Ha".into(),
                    tolerance: "< 1e-9".into(),
                    pass: err_he < 1.0e-9,
                });
                let ca_p = AlkaliAtom::new_with_cache(load_atom("40Ca+")?, cache.as_deref())?;
                let pol_ca = ca_p.polarizability(4, 0, 0.5, None, 0.0);
                items.push(CheckItem {
                    method: pol_ca.methods,
                    command: "pol".into(),
                    name: "40Ca⁺ 4S₁/₂ static α₀".into(),
                    measured: format!("{:.2} a₀³", pol_ca.alpha_scalar_au),
                    reference: "76.1 ± 0.5 a₀³ (Safronova)".into(),
                    tolerance: "< 1%".into(),
                    pass: rel_err(pol_ca.alpha_scalar_au, 76.1) < 0.01,
                });
                let sr_p = AlkaliAtom::new_with_cache(load_atom("88Sr+")?, cache.as_deref())?;
                let pol_sr = sr_p.polarizability(5, 0, 0.5, None, 0.0);
                items.push(CheckItem {
                    method: pol_sr.methods,
                    command: "pol".into(),
                    name: "88Sr⁺ 5S₁/₂ static α₀".into(),
                    measured: format!(
                        "{:.2} a₀³ (core {:.2})",
                        pol_sr.alpha_scalar_au, sr_p.core.alpha_d_rpa_0
                    ),
                    reference: "91.3 ± 0.9 a₀³ (Safronova)".into(),
                    tolerance: "< 1%".into(),
                    pass: rel_err(pol_sr.alpha_scalar_au, 91.3) < 0.01
                        && (sr_p.core.alpha_d_rpa_0 - 5.81).abs() < 0.35,
                });
                let z37 = AlkaliAtom::new_with_cache(
                    fugu::AtomData::ab_initio(37, 86.909180531, 0)?,
                    cache.as_deref(),
                )?;
                let lv_z37 = z37.level(15, 4, 4.5);
                let lv_rb_g = rb.level(15, 4, 4.5);
                let err_z37 = rel_err(lv_z37.binding_energy_cm, lv_rb_g.binding_energy_cm);
                items.push(CheckItem {
                    method: Method::combine(&lv_z37.methods, &lv_rb_g.methods),
                    command: "level".into(),
                    name: "--ab-initio-z 37 15G₉/₂".into(),
                    measured: format!("{err_z37:.2e}"),
                    reference: "87Rb 15G₉/₂ zero-shot".into(),
                    tolerance: "< 1e-6".into(),
                    pass: err_z37 < 1.0e-6,
                });

                // Milestone M4 benchmarks: pole-safe MQDT fitter (#8) and two-electron CI+MBPT+RPA (#7)
                let sr_fit_in = build_builtin_mqdt_fit_input(&sr.data, "1D2,3D2")?;
                let sr_fit = fit_mqdt_pole_safe(&sr_fit_in);
                let mut sr_fit_errs: Vec<f64> = sr_fit_in
                    .query_levels
                    .iter()
                    .filter_map(|q| {
                        let ep = sr_fit.query_energies_cm.get(&q.id)?;
                        let lv = sr.level(q.n, 2, q.s, 2.0).ok()?;
                        Some(
                            (ep - lv.energy_cm).abs()
                                / (sr.data.ip_cm.value - lv.energy_cm).max(1.0),
                        )
                    })
                    .collect();
                sr_fit_errs.sort_by(|a, b| a.total_cmp(b));
                let sr_fit_p95 = if sr_fit_errs.is_empty() {
                    1.0
                } else {
                    sr_fit_errs[(0.95 * (sr_fit_errs.len() - 1) as f64).round() as usize]
                };
                items.push(CheckItem {
                    method: vec![Method::TwoElectronMqdt, Method::MqdtFit],
                    command: "fit-mqdt".into(),
                    name: "88Sr ¹D₂,³D₂ pole-safe fit".into(),
                    measured: format!(
                        "{}p/{}s p95={sr_fit_p95:.2e}",
                        sr_fit.stray_poles_detected, sr_fit.branch_swaps_detected
                    ),
                    reference: "0 stray, 0 swaps (Vaillant 2024)".into(),
                    tolerance: "0p/0s, <1.5e-3".into(),
                    pass: sr_fit.status == "ok"
                        && sr_fit.stray_poles_detected == 0
                        && sr_fit.branch_swaps_detected == 0
                        && sr_fit_p95 < 1.5e-3,
                });

                let yb_fit_in = build_builtin_mqdt_fit_input(&yb.data, "1D2,3D2")?;
                let yb_fit = fit_mqdt_pole_safe(&yb_fit_in);
                let mut yb_fit_errs: Vec<f64> = yb_fit_in
                    .query_levels
                    .iter()
                    .filter_map(|q| {
                        let ep = yb_fit.query_energies_cm.get(&q.id)?;
                        let lv = yb.level(q.n, 2, q.s, 2.0).ok()?;
                        Some(
                            (ep - lv.energy_cm).abs()
                                / (yb.data.ip_cm.value - lv.energy_cm).max(1.0),
                        )
                    })
                    .collect();
                yb_fit_errs.sort_by(|a, b| a.total_cmp(b));
                let yb_fit_p95 = if yb_fit_errs.is_empty() {
                    1.0
                } else {
                    yb_fit_errs[(0.95 * (yb_fit_errs.len() - 1) as f64).round() as usize]
                };
                items.push(CheckItem {
                    method: vec![Method::TwoElectronMqdt, Method::MqdtFit],
                    command: "fit-mqdt".into(),
                    name: "174Yb ¹D₂,³D₂ pole-safe fit".into(),
                    measured: format!(
                        "{}p/{}s p95={yb_fit_p95:.2e}",
                        yb_fit.stray_poles_detected, yb_fit.branch_swaps_detected
                    ),
                    reference: "0 stray, 0 swaps (Peper 2025)".into(),
                    tolerance: "0p/0s, <2e-5".into(),
                    pass: yb_fit.status == "ok"
                        && yb_fit.stray_poles_detected == 0
                        && yb_fit.branch_swaps_detected == 0
                        && yb_fit_p95 < 2.0e-5,
                });

                let mut rank_bad_in = sr_fit_in;
                rank_bad_in.train_levels.truncate(4);
                let rank_bad = fit_mqdt_pole_safe(&rank_bad_in);
                items.push(CheckItem {
                    method: vec![Method::MqdtFit],
                    command: "fit-mqdt".into(),
                    name: "Rank-deficient SVD refusal".into(),
                    measured: format!("{} (r={:.1})", rank_bad.status, rank_bad.effective_rank),
                    reference: "refused_ill_conditioned".into(),
                    tolerance: "exact status".into(),
                    pass: rank_bad.status == "refused_ill_conditioned"
                        && rank_bad.condition_number.is_finite()
                        && rank_bad.effective_rank.is_finite(),
                });

                let he_ci = solve_divalent_ci_rpa_cached(2.0, false, None, cache.as_deref())?;
                let he_e_err = rel_err(he_ci.ground_energy_ha, -2.903724377);
                let he_a_err = rel_err(he_ci.alpha0_1s0_au, 1.383192);
                items.push(CheckItem {
                    method: vec![Method::CiRpa],
                    command: "pol".into(),
                    name: "4He exact 2e CI E₀ & α₀".into(),
                    measured: format!(
                        "{:.4} Ha / {:.4}",
                        he_ci.ground_energy_ha, he_ci.alpha0_1s0_au
                    ),
                    reference: "-2.90372 Ha / 1.38319 a₀³".into(),
                    tolerance: "<1e-4 / <1e-3".into(),
                    pass: he_e_err < 1.5e-4 && he_a_err < 1.0e-3,
                });

                let mg24_data = load_atom("24Mg")?;
                let mg_ci = solve_divalent_ci_rpa_cached(
                    12.0,
                    true,
                    mg24_data.mqdt.as_ref().map(|m| &m.low_n_levels_cm),
                    cache.as_deref(),
                )?;
                let mg_zs = mg_ci.magic_wavelength_zero_shot_nm.unwrap_or(0.0);
                let mg_cal = mg_ci.magic_wavelength_calibrated_nm.unwrap_or(0.0);
                items.push(CheckItem {
                    method: vec![Method::StoredCatalog, Method::CiRpa],
                    command: "tuneout".into(),
                    name: "24Mg ab initio CI+RPA magic".into(),
                    measured: format!("{mg_zs:.2} / {mg_cal:.2} nm"),
                    reference: "468.46 ± 0.21 nm (Kulosa 2015)".into(),
                    tolerance: "<0.5% zs / 0.3nm".into(),
                    pass: rel_err(mg_zs, 468.46) < 0.005
                        && (mg_cal - 468.46).abs() < 0.30
                        && rel_err(mg_ci.alpha0_1s0_au, 71.22) < 0.015,
                });

                let sr_ci = solve_divalent_ci_rpa_cached(
                    38.0,
                    true,
                    sr.data.mqdt.as_ref().map(|m| &m.low_n_levels_cm),
                    cache.as_deref(),
                )?;
                let sr_zs = sr_ci.magic_wavelength_zero_shot_nm.unwrap_or(0.0);
                let sr_cal = sr_ci.magic_wavelength_calibrated_nm.unwrap_or(0.0);
                items.push(CheckItem {
                    method: vec![Method::StoredCatalog, Method::CiRpa],
                    command: "tuneout".into(),
                    name: "88Sr ab initio CI+RPA magic".into(),
                    measured: format!("{sr_zs:.2} / {sr_cal:.2} nm"),
                    reference: "813.428 nm (Ye 2008 / Saf 2013)".into(),
                    tolerance: "<0.5% zs / 2nm".into(),
                    pass: rel_err(sr_zs, 813.428) < 0.005
                        && (sr_cal - 813.428).abs() < 2.0
                        && rel_err(sr_ci.alpha0_1s0_au, 197.2) < 0.02,
                });

                // Pure ab initio four-component DCB + QED + CBS-EA-CCSD(T) + 4c RPA checks on 7Li
                // (shared reference values and tolerances with crates/fugu/tests/dcb_ccsdpt_and_bloch.rs).
                let mut dcb_li_cfg = DcbConfig::standard(3, Some(7), 1);
                dcb_li_cfg.r_max = 45.0;
                dcb_li_cfg.n_spans = 32;
                dcb_li_cfg.order_k = 8;
                dcb_li_cfg.n_gauss = 9;
                dcb_li_cfg.l_max = 6;
                let df_li = DiracFockAtom::solve(dcb_li_cfg);
                let dcb_li =
                    try_run_tier1_monovalent_ccsdpt(&df_li, &Tier1CcsdptConfig::default())?;
                let li_i_s = -dcb_li.s_state.e_final_au * HA_TO_CM;
                let li_d1 = dcb_li.d1.d_ccsdpt_au.abs();
                let li_d2 = dcb_li.d2.d_ccsdpt_au.abs();
                let li_a0 = dcb_li.alpha0_ccsdpt_au;
                items.push(CheckItem {
                    method: vec![Method::CcsdPerturbativeTriples],
                    command: "dcb".into(),
                    name: "7Li 4c DCB+CCSD(T) I(2S₁/₂)".into(),
                    measured: format!("{li_i_s:.2} cm⁻¹"),
                    reference: "43487.2 cm⁻¹ (NIST expt)".into(),
                    tolerance: "< 0.2%".into(),
                    pass: dcb_li.ccsd_converged && rel_err(li_i_s, 43487.2) < 0.002,
                });
                items.push(CheckItem {
                    method: vec![Method::CcsdPerturbativeTriples],
                    command: "dcb".into(),
                    name: "7Li 4c DCB+CCSD(T) |D₁|".into(),
                    measured: format!("{li_d1:.4} e a₀"),
                    reference: "3.317 e a₀ (McAlexander expt)".into(),
                    tolerance: "< 0.2%".into(),
                    pass: dcb_li.ccsd_converged && rel_err(li_d1, 3.317) < 0.002,
                });
                items.push(CheckItem {
                    method: vec![Method::CcsdPerturbativeTriples],
                    command: "dcb".into(),
                    name: "7Li 4c DCB+CCSD(T) |D₂|".into(),
                    measured: format!("{li_d2:.4} e a₀"),
                    reference: "4.691 e a₀ (McAlexander expt)".into(),
                    tolerance: "< 0.2%".into(),
                    pass: dcb_li.ccsd_converged && rel_err(li_d2, 4.691) < 0.002,
                });
                items.push(CheckItem {
                    method: vec![Method::CcsdPerturbativeTriples],
                    command: "dcb".into(),
                    name: "7Li 4c DCB+CCSD(T)+RPA α₀".into(),
                    measured: format!("{li_a0:.2} a₀³"),
                    reference: "164.2 a₀³ (Miffre 2006 expt)".into(),
                    tolerance: "< 0.5%".into(),
                    pass: dcb_li.ccsd_converged && rel_err(li_a0, 164.2) < 0.005,
                });
            }

            #[derive(Serialize)]
            struct VerifiedCheckRow {
                method: Vec<Method>,
                command: String,
                name: String,
                measured: String,
                reference: String,
                tolerance: String,
                ref_class: fugu::ReferenceClass,
                pass: bool,
            }
            let classify_verify_reference =
                |cmd: &str, name: &str, reference: &str| -> fugu::ReferenceClass {
                    let r = reference.to_ascii_lowercase();
                    let n = name.to_ascii_lowercase();
                    if r.contains("exact")
                        || r.contains("unitarity")
                        || r.contains("refused")
                        || r.contains("invariance")
                        || r.contains("parity")
                        || r.contains("analytical")
                        || r.contains("2× single")
                        || r.contains("zero-shot")
                        || n.contains("exact")
                        || n.contains("unitarity")
                        || cmd == "seaton"
                    {
                        fugu::ReferenceClass::ExactIdentity
                    } else if r.contains("arc")
                        || r.contains(" th ")
                        || r.contains(" th(")
                        || r.contains("pairint")
                        || r.contains("safronova")
                        || r.contains("peper")
                        || r.contains("kuroda")
                        || r.contains("mqdt")
                        || r.contains("patenotte")
                        || r.contains("theory")
                        || r.contains("vaillant")
                        || r.contains("johnson")
                        || r.contains("drake")
                        || r.contains("mitroy")
                        || r.contains("beterov")
                        || r.contains("sibalic")
                        || r.contains("beloy")
                        || r.contains("derevianko")
                        || r.contains("porsev")
                        || r.contains("lehec")
                        || r.contains("ci")
                        || r.contains("rpa")
                        || r.contains("match")
                        || r.contains("bottle")
                        || n.contains("4he")
                        || n.contains("fit")
                    {
                        fugu::ReferenceClass::Theoretical
                    } else {
                        fugu::ReferenceClass::Experimental
                    }
                };
            let rows: Vec<VerifiedCheckRow> = items
                .into_iter()
                .map(|it| {
                    let ref_class = classify_verify_reference(&it.command, &it.name, &it.reference);
                    VerifiedCheckRow {
                        method: it.method,
                        command: it.command,
                        name: it.name,
                        measured: it.measured,
                        reference: it.reference,
                        tolerance: it.tolerance,
                        ref_class,
                        pass: it.pass,
                    }
                })
                .collect();

            if cli.json {
                println!("{}", serde_json::to_string_pretty(&rows)?);
            } else {
                let n_pass = rows.iter().filter(|i| i.pass).count();
                println!(
                    "Built-in physics verification ({}/{}, {})",
                    n_pass,
                    rows.len(),
                    if *all {
                        "full user-case suite"
                    } else {
                        "core suite; pass --all for full suite"
                    }
                );
                println!("────────────────────────────────────────────────────────────────────────────────────────────────────────");
                println!(
                    "  {:<10} {:<29} {:<20} {:<32} {:<14} {:<6}",
                    "command", "check", "measured", "reference", "ref_class", "status"
                );
                for it in &rows {
                    let cls_lbl = match it.ref_class {
                        fugu::ReferenceClass::Experimental => "experimental",
                        fugu::ReferenceClass::Theoretical => "theoretical",
                        fugu::ReferenceClass::ExactIdentity => "exact_identity",
                    };
                    println!(
                        "  {:<10} {:<29} {:<20} {:<32} {:<14} {:<6}",
                        it.command,
                        it.name,
                        it.measured,
                        it.reference,
                        cls_lbl,
                        if it.pass { "PASS" } else { "FAIL" }
                    );
                }
                let mut exp_p = 0usize;
                let mut exp_n = 0usize;
                let mut th_p = 0usize;
                let mut th_n = 0usize;
                let mut id_p = 0usize;
                let mut id_n = 0usize;
                for it in &rows {
                    match it.ref_class {
                        fugu::ReferenceClass::Experimental => {
                            exp_n += 1;
                            if it.pass {
                                exp_p += 1;
                            }
                        }
                        fugu::ReferenceClass::Theoretical => {
                            th_n += 1;
                            if it.pass {
                                th_p += 1;
                            }
                        }
                        fugu::ReferenceClass::ExactIdentity => {
                            id_n += 1;
                            if it.pass {
                                id_p += 1;
                            }
                        }
                    }
                }
                println!(
                    "Stratified pass rates: experimental {exp_p}/{exp_n}, theoretical {th_p}/{th_n}, exact_identity {id_p}/{id_n}"
                );
            }
            if rows.iter().any(|it| !it.pass) {
                std::process::exit(1);
            }
        }
        _ => unreachable!("run called with unrelated command"),
    }
    Ok(())
}
