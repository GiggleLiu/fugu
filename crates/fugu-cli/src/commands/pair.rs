use std::path::PathBuf;

use anyhow::{bail, ensure, Result};
use serde::Serialize;

use fugu::constants::C6_AU_TO_GHZ_UM6;
use fugu::dcb::cc::{cc_dispersion_from_curves, compute_cc_imag_curves, CcDispersion};
use fugu::uncertainty::{alkali_pair_unc, divalent_pair_ext_unc, forster_scan_unc};
use fugu::{
    compute_pair_interaction_ext, load_atom, require_rydberg_pair_state, scan_forster_resonances,
    validate_closed_core, AlkaliAtom, AtomData, CcConfig, DivalentAtom, DivalentPairConfig,
    HyperfineMqdtAtom, HyperfinePairConfig, Method, PairConfig, StateSpec,
};

use crate::{parse_field_state, refuse_f, resolve_species_and_state, Cli, Commands};

fn closed_shell_ground_config(data: &AtomData, state: &StateSpec) -> Option<CcConfig> {
    if state.l != 0 || state.s != 0.0 || state.j != 0.0 || state.nu_target.is_some() {
        return None;
    }
    let z = data.atomic_number();
    let charge = data.z_net.saturating_sub(1);
    let electrons = z.checked_sub(charge)?;
    if electrons == 0 || electrons % 2 != 0 {
        return None;
    }
    let occupied = validate_closed_core(z, charge).ok()?;
    let n = occupied.iter().map(|&(n, _, _, _)| n).max()?;
    (state.n == n).then(|| {
        CcConfig::for_ground_dispersion(z, Some(data.mass_amu.value.round() as u32), charge)
    })
}

#[derive(Serialize)]
struct DispersionPoint {
    r_um: f64,
    energy_shift_mhz: f64,
    perturbative_c6_mhz: f64,
    perturbative_total_mhz: f64,
}

pub(crate) fn run(cli: &Cli, cache: Option<PathBuf>) -> Result<()> {
    match &cli.command {
        Commands::Pair {
            species,
            state,
            species2,
            state2,
            r_min,
            r_max,
            steps,
            theta,
            phi,
            mj,
            mj2,
            e_field,
            e_vec,
            b_field,
            b_vec,
            multipole_order,
            omega_mhz,
            dn,
            forster,
            max_defect_mhz,
        } => {
            if *forster {
                let (data1, state_str) = resolve_species_and_state(cli, species, state.as_deref())?;
                let sp1 = parse_field_state("pair", &state_str, &data1)?;
                refuse_f("pair --forster", false, &[state2.as_deref().unwrap_or_default()])?;
                require_rydberg_pair_state(&data1, &sp1)?;
                let res = if data1.is_one_valence() {
                    let sp2 = if let Some(ref s2_str) = state2 {
                        StateSpec::parse(s2_str)?
                    } else {
                        sp1.clone()
                    };
                    let mj1_v = mj.unwrap_or(sp1.j);
                    let mj2_v = mj2.unwrap_or_else(|| {
                        if species2.is_none() && state2.is_none() {
                            mj1_v
                        } else {
                            sp2.j
                        }
                    });
                    let atom1 = AlkaliAtom::new_with_cache(data1, cache.as_deref())?;
                    let atom2_owned = if let Some(ref sp2_name) = species2 {
                        if sp2_name != &atom1.data.species {
                            let d2 = load_atom(sp2_name)?;
                            if !d2.is_one_valence() {
                                bail!(
                                    "heteronuclear Forster scan requires an alkali or ion --species2"
                                );
                            }
                            Some(AlkaliAtom::new_with_cache(d2, cache.as_deref())?)
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    let atom2 = atom2_owned.as_ref().unwrap_or(&atom1);
                    require_rydberg_pair_state(&atom2.data, &sp2)?;
                    scan_forster_resonances(
                        &atom1,
                        (sp1.n, sp1.l, sp1.j, mj1_v),
                        atom2,
                        (sp2.n, sp2.l, sp2.j, mj2_v),
                        *theta,
                        *max_defect_mhz,
                        *dn,
                        2.0,
                        15,
                    )
                } else if sp1.f.is_some() && data1.nuclear_spin_i.value > 0.0 {
                    let hf = HyperfineMqdtAtom::new(data1)?;
                    let lv = hf.level_resolved(&sp1)?;
                    let mf_v = mj.unwrap_or(lv.f);
                    hf.scan_forster_resonances(&lv, mf_v, *theta, *max_defect_mhz, *dn, 15)?
                } else {
                    let atom = DivalentAtom::new(data1)?;
                    let mj_v = mj.unwrap_or(sp1.j);
                    atom.scan_forster_resonances(
                        (sp1.n, sp1.l, sp1.s.round() as usize, sp1.j, mj_v),
                        *theta,
                        *max_defect_mhz,
                        *dn,
                        15,
                    )?
                };
                let unc = forster_scan_unc(&res);
                if cli.json {
                    #[derive(Serialize)]
                    struct ForsterWrap {
                        #[serde(flatten)]
                        result: fugu::ForsterScanResult,
                        uncertainty: fugu::uncertainty::ForsterScanUncertainty,
                    }
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&ForsterWrap {
                            result: res,
                            uncertainty: unc,
                        })?
                    );
                } else {
                    println!(
                        "Forster resonance scan |{} {}, {} {}⟩  (|Δ| ≤ {:.0} MHz, θ = {:.1}°)",
                        res.species1,
                        res.state1,
                        res.species2,
                        res.state2,
                        res.max_defect_mhz,
                        res.theta_deg
                    );
                    for c in &res.candidates {
                        println!(
                            "  {:<10} {:<10}  Δ = {:>+9.2} MHz  C₃ = {:>9.4} GHz·μm³  C₆ = {:>+10.2} GHz·μm⁶",
                            c.state_a, c.state_b, c.defect_zero_field_mhz, c.c3_ghz_um3, c.c6_contrib_ghz_um6
                        );
                    }
                }
                return Ok(());
            }
            let parse_vec3 = |raw: &Option<String>,
                              z_fallback: f64,
                              name: &str|
             -> Result<[f64; 3]> {
                if let Some(s) = raw {
                    let parts: Vec<&str> = s.split(',').collect();
                    if parts.len() != 3 {
                        bail!("{name} must have three comma-separated numbers `x,y,z`, got `{s}`");
                    }
                    let x: f64 = parts[0].trim().parse()?;
                    let y: f64 = parts[1].trim().parse()?;
                    let z: f64 = parts[2].trim().parse()?;
                    Ok([x, y, z])
                } else {
                    Ok([0.0, 0.0, z_fallback])
                }
            };
            let e_v3 = parse_vec3(e_vec, *e_field, "--e-vec")?;
            let b_v3 = parse_vec3(b_vec, *b_field, "--b-vec")?;
            let geom_3d = fugu::FieldGeometry3D {
                e_vec_v_cm: e_v3,
                b_vec_gauss: b_v3,
                theta_deg: *theta,
                phi_deg: *phi,
                quantization_axis: None,
            };
            // Under collinear fields (E || z, B || z), SO(2) cylindrical symmetry makes the pair
            // spectrum strictly invariant under arbitrary phi, so dispatching to the collinear
            // order-5 solver preserves exact azimuthal invariance (including at theta = 0, 180 deg).
            let is_non_collinear = !geom_3d.is_collinear_fields();

            let (data1, state_str) = resolve_species_and_state(cli, species, state.as_deref())?;
            let sp1 = parse_field_state("pair", &state_str, &data1)?;
            let data2 = if let Some(ref sp2_name) = species2 {
                if sp2_name != &data1.species {
                    load_atom(sp2_name)?
                } else {
                    data1.clone()
                }
            } else {
                data1.clone()
            };
            let sp2_parsed = if let Some(ref s2_str) = state2 {
                parse_field_state("pair", s2_str, &data2)?
            } else {
                parse_field_state("pair", &state_str, &data2)?
            };
            let field_free = geom_3d.e_mag_v_cm() < 1.0e-12
                && geom_3d.b_mag_gauss() < 1.0e-12
                && e_field.abs() < 1.0e-12
                && b_field.abs() < 1.0e-12;
            if field_free {
                if let (Some(a), Some(b)) = (
                    closed_shell_ground_config(&data1, &sp1),
                    closed_shell_ground_config(&data2, &sp2_parsed),
                ) {
                    let curves_a = compute_cc_imag_curves(&a, cache.as_deref())?;
                    let result = if (a.z, a.mass_number, a.ion_charge)
                        == (b.z, b.mass_number, b.ion_charge)
                    {
                        cc_dispersion_from_curves(&curves_a, &curves_a)?
                    } else {
                        let curves_b = compute_cc_imag_curves(&b, cache.as_deref())?;
                        cc_dispersion_from_curves(&curves_a, &curves_b)?
                    };
                    let c6_ghz_um6 = -result.c6_au * C6_AU_TO_GHZ_UM6;
                    if cli.json {
                        #[derive(Serialize)]
                        struct GroundPair<'a> {
                            #[serde(flatten)]
                            dispersion: CcDispersion,
                            species: &'a str,
                            state: &'a str,
                            species2: &'a str,
                            state2: &'a str,
                            c6_ghz_um6: f64,
                            blockade_radius_um: f64,
                            curve: Vec<DispersionPoint>,
                            // The quadrature spread is only the integration error. CCSD omits
                            // triples (Sr 5s5p 1P1 comes out ~4 % high), and no tested error
                            // model bounds that, so the method uncertainty is not available.
                            uncertainty_note: &'static str,
                        }
                        let n = (*steps).max(2);
                        let curve = (0..n)
                            .map(|i| {
                                let r_um = r_min + (r_max - r_min) * (i as f64 / (n - 1) as f64);
                                let shift = c6_ghz_um6 * 1e3 / r_um.powi(6);
                                DispersionPoint {
                                    r_um,
                                    energy_shift_mhz: shift,
                                    perturbative_c6_mhz: shift,
                                    perturbative_total_mhz: shift,
                                }
                            })
                            .collect();
                        let mut report = crate::with_methods(
                            GroundPair {
                                dispersion: result,
                                species: &data1.species,
                                state: &state_str,
                                species2: &data2.species,
                                state2: state2.as_deref().unwrap_or(&state_str),
                                c6_ghz_um6,
                                blockade_radius_um: (c6_ghz_um6.abs()
                                    / (omega_mhz * 1e-3).max(1e-12))
                                .powf(1.0 / 6.0),
                                curve,
                                uncertainty_note: fugu::uncertainty::E1_UNCERTAINTY_UNAVAILABLE,
                            },
                            &[Method::Ccsd, Method::CcsdResponse, Method::CasimirPolder],
                        )?;
                        for atom in ["atom1", "atom2"] {
                            report[atom]["field_methods"] = serde_json::json!({
                                "ground_alpha0_eom_au": [Method::EeEomCcsd],
                                "ground_alpha0_ccsd_au": [Method::CcsdResponse],
                            });
                        }
                        println!("{}", serde_json::to_string_pretty(&report)?);
                    } else {
                        println!(
                            "{} {} + {} {} ground-state CCSD dispersion",
                            data1.species,
                            state_str,
                            data2.species,
                            state2.as_deref().unwrap_or(&state_str)
                        );
                        println!("  C₆  {:.8} E_h·a₀⁶", result.c6_au);
                        println!(
                            "  quadrature spread  {:.3e} E_h·a₀⁶ ({} / {} / {} nodes)",
                            result.quadrature_spread_au,
                            result.n_quad / 2,
                            result.n_quad,
                            result.n_quad * 2
                        );
                    }
                    return Ok(());
                }
            }
            let is_isotropic_ground_ss = data1.is_one_valence()
                && data2.is_one_valence()
                && sp1.l == 0
                && sp1.n == data1.ground_valence_n()
                && sp2_parsed.l == 0
                && sp2_parsed.n == data2.ground_valence_n()
                && field_free;
            let is_hetero_species = data1.species != data2.species;
            let use_pair_3d = !is_isotropic_ground_ss
                && (is_non_collinear
                    || (is_hetero_species && (!data1.is_one_valence() || !data2.is_one_valence())));

            refuse_f(
                "pair",
                use_pair_3d || sp1.f.is_some(),
                &[state2.as_deref().unwrap_or_default()],
            )?;
            if !is_isotropic_ground_ss {
                require_rydberg_pair_state(&data1, &sp1)?;
                require_rydberg_pair_state(&data2, &sp2_parsed)?;
            }
            if use_pair_3d {
                let sp2 = sp2_parsed;
                let order = (*multipole_order).clamp(3, 5);
                let need_d2 = order >= 4 || geom_3d.b_mag_gauss() > 1.0e-12;
                let build_manifold = |data: &fugu::AtomData,
                                      sp: &StateSpec,
                                      m_opt: Option<f64>|
                 -> Result<(fugu::SingleAtomManifold, bool)> {
                    if data.is_one_valence() {
                        let atom = AlkaliAtom::new_with_cache(data.clone(), cache.as_deref())?;
                        let mv = m_opt.unwrap_or(sp.j);
                        let l_max = (sp.l + 2).max(3);
                        Ok((
                            fugu::SingleAtomManifold::from_alkali(
                                &atom,
                                (sp.n, sp.l, sp.j, mv),
                                (*dn).max(3),
                                l_max,
                                need_d2,
                            )?,
                            false,
                        ))
                    } else if sp.f.is_some() && data.nuclear_spin_i.value > 0.0 {
                        let hf = HyperfineMqdtAtom::new(data.clone())?;
                        let lv = hf.level_resolved(sp)?;
                        let mv = m_opt.unwrap_or(-lv.f);
                        let l_max = (lv.l + 2).max(3);
                        Ok((
                            fugu::SingleAtomManifold::from_hyperfine(
                                &hf,
                                &lv,
                                mv,
                                (*dn).max(3),
                                l_max,
                                need_d2,
                            )?,
                            true,
                        ))
                    } else {
                        let atom = DivalentAtom::new(data.clone())?;
                        let mv = m_opt.unwrap_or(sp.j);
                        let l_max = (sp.l + 2).max(3);
                        Ok((
                            fugu::SingleAtomManifold::from_divalent(
                                &atom,
                                (sp.n, sp.l, sp.s.round() as usize, sp.j, mv),
                                (*dn).max(3),
                                l_max,
                                need_d2,
                            )?,
                            false,
                        ))
                    }
                };
                let (m1, is_fj1) = build_manifold(&data1, &sp1, *mj)?;
                let m2_default =
                    if species2.is_none() && state2.is_none() { Some(m1.m_target) } else { *mj2 };
                let (m2, is_fj2) = build_manifold(&data2, &sp2, m2_default)?;
                let cfg3d =
                    fugu::Pair3DConfig::new(geom_3d, order, *r_min, *r_max, *steps, *omega_mhz);
                let res = fugu::compute_pair_3d(&m1, &m2, &cfg3d)?;
                let unc = if data1.is_one_valence() && data2.is_one_valence() {
                    alkali_pair_unc(sp1.l.max(sp2.l), &res)
                } else {
                    divalent_pair_ext_unc(&res, is_fj1 || is_fj2)
                };
                if cli.json {
                    #[derive(Serialize)]
                    struct PairWrap {
                        #[serde(flatten)]
                        result: fugu::PairInteractionResult,
                        uncertainty: fugu::uncertainty::PairUncertainty,
                    }
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&PairWrap { result: res, uncertainty: unc })?
                    );
                } else {
                    println!(
                        "3D/Heteronuclear Pair |{} {} (m={:+.1}), {} {} (m={:+.1})⟩  (θ = {:.1}°, φ = {:.1}°, order = R^-{}, basis = {})",
                        res.species,
                        res.state,
                        res.mj,
                        res.species2,
                        res.state2,
                        res.mj2,
                        res.theta_deg,
                        res.phi_deg.unwrap_or(0.0),
                        res.multipole_order,
                        res.basis_size
                    );
                    println!(
                        "──────────────────────────────────────────────────────────────────────"
                    );
                    if let (Some(ev), Some(bv)) = (res.e_vec_v_cm, res.b_vec_gauss) {
                        println!(
                            "  fields (3D)      E = ({:.4}, {:.4}, {:.4}) V/cm,  B = ({:.2}, {:.2}, {:.2}) G",
                            ev[0], ev[1], ev[2], bv[0], bv[1], bv[2]
                        );
                    }
                    if res.multipole_order >= 5 {
                        println!(
                            "  first-order C₅   {:+.4} ± {:.4} GHz·μm⁵",
                            res.c5_ghz_um5,
                            unc.c5_ghz_um5_unc.unwrap_or(0.0)
                        );
                    }
                    if let Some(c6_au) = res.c6_au {
                        println!(
                            "  ground-state C₆  {:.6} ± {:.6} E_h·a₀⁶   ({:.2}%)",
                            c6_au,
                            c6_au * unc.c6_rel_unc,
                            100.0 * unc.c6_rel_unc
                        );
                    }
                    println!(
                        "  asymptotic C₆    {:+.3} ± {:.3} GHz·μm⁶   ({:.1}%)",
                        res.c6_ghz_um6,
                        unc.c6_ghz_um6_unc,
                        100.0 * unc.c6_rel_unc
                    );
                    if res.multipole_order >= 4 {
                        println!(
                            "  dipole-quad C₈   {:+.3} ± {:.3} GHz·μm⁸",
                            res.c8_ghz_um8,
                            unc.c8_ghz_um8_unc.unwrap_or(0.0)
                        );
                    }
                    println!(
                        "  blockade R_b     {:.3} ± {:.3} μm  (at Ω/2π = {:.2} MHz)",
                        res.blockade_radius_um, unc.blockade_radius_um_unc, res.omega_mhz
                    );
                    println!("  Le Roy R_LR      {:.3} μm", res.le_roy_radius_um);
                    for pt in &res.curve {
                        let pv = if res.multipole_order >= 4 {
                            pt.perturbative_total_mhz
                        } else {
                            pt.perturbative_c6_mhz
                        };
                        println!(
                            "  R = {:>6.3} μm | V = {:>+11.3} MHz (pert {:>+11.3}) | ov = {:.4} | {}",
                            pt.r_um, pt.energy_shift_mhz, pv, pt.target_overlap_sq, pt.dominant_admixture
                        );
                    }
                }
            } else if data1.is_one_valence() {
                let sp2 = if let Some(ref s2_str) = state2 {
                    StateSpec::parse(s2_str)?
                } else {
                    sp1.clone()
                };
                let mj1_v = mj.unwrap_or(sp1.j);
                let mj2_v = mj2.unwrap_or_else(|| {
                    if species2.is_none() && state2.is_none() {
                        mj1_v
                    } else {
                        sp2.j
                    }
                });
                let atom1 = AlkaliAtom::new_with_cache(data1, cache.as_deref())?;
                let atom2_owned = if let Some(ref sp2_name) = species2 {
                    if sp2_name != &atom1.data.species {
                        let d2 = load_atom(sp2_name)?;
                        if !d2.is_one_valence() {
                            bail!("heteronuclear one-valence pair requires an alkali or ion --species2");
                        }
                        Some(AlkaliAtom::new_with_cache(d2, cache.as_deref())?)
                    } else {
                        None
                    }
                } else {
                    None
                };
                let atom2 = atom2_owned.as_ref().unwrap_or(&atom1);
                let res = compute_pair_interaction_ext(&PairConfig {
                    atom1: &atom1,
                    state1: (sp1.n, sp1.l, sp1.j, mj1_v),
                    atom2,
                    state2: (sp2.n, sp2.l, sp2.j, mj2_v),
                    theta_deg: *theta,
                    e_field_v_cm: *e_field,
                    b_field_gauss: *b_field,
                    multipole_order: *multipole_order,
                    r_min_um: *r_min,
                    r_max_um: *r_max,
                    steps: *steps,
                    omega_mhz: *omega_mhz,
                    dn_cut: *dn,
                });
                let unc = alkali_pair_unc(sp1.l.max(sp2.l), &res);
                if cli.json {
                    #[derive(Serialize)]
                    struct PairWrap {
                        #[serde(flatten)]
                        result: fugu::PairInteractionResult,
                        uncertainty: fugu::uncertainty::PairUncertainty,
                    }
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&PairWrap { result: res, uncertainty: unc })?
                    );
                } else {
                    let is_hetero = res.species != res.species2 || res.state != res.state2;
                    if is_hetero {
                        println!(
                            "Pair interaction |{} {}, {} {}⟩  (θ = {:.1}°, order = {}, basis = {})",
                            res.species,
                            res.state,
                            res.species2,
                            res.state2,
                            res.theta_deg,
                            res.multipole_order,
                            res.basis_size
                        );
                    } else {
                        println!(
                            "Pair interaction {} |{}, {}⟩  (m_j = {:.1}, θ = {:.1}°, basis = {})",
                            res.species,
                            res.state,
                            res.state,
                            res.mj,
                            res.theta_deg,
                            res.basis_size
                        );
                    }
                    println!(
                        "──────────────────────────────────────────────────────────────────────"
                    );
                    if is_hetero {
                        println!(
                            "  states           {} {} (m={:.1}) + {} {} (m={:.1})",
                            res.species, res.state, res.mj, res.species2, res.state2, res.mj2
                        );
                    } else {
                        println!("  state            {}", res.state);
                    }
                    if res.e_field_v_cm.abs() > 0.0 || res.b_field_gauss.abs() > 0.0 {
                        println!(
                            "  external fields  E = {:.4} V/cm,  B = {:.2} G   (asymp shift {:+.3} MHz)",
                            res.e_field_v_cm, res.b_field_gauss, res.asymptotic_field_shift_mhz
                        );
                    }
                    if res.multipole_order >= 5 {
                        println!(
                            "  first-order C₅   {:+.4} ± {:.4} GHz·μm⁵",
                            res.c5_ghz_um5,
                            unc.c5_ghz_um5_unc.unwrap_or(0.0)
                        );
                    }
                    if let Some(c6_au) = res.c6_au {
                        println!(
                            "  ground-state C₆  {:.6} ± {:.6} E_h·a₀⁶   ({:.2}%)",
                            c6_au,
                            c6_au * unc.c6_rel_unc,
                            100.0 * unc.c6_rel_unc
                        );
                    }
                    println!(
                        "  asymptotic C₆    {:+.3} ± {:.3} GHz·μm⁶   ({:.1}%)",
                        res.c6_ghz_um6,
                        unc.c6_ghz_um6_unc,
                        100.0 * unc.c6_rel_unc
                    );
                    if res.multipole_order >= 4 {
                        println!(
                            "  dipole-quad C₈   {:+.3} ± {:.3} GHz·μm⁸",
                            res.c8_ghz_um8,
                            unc.c8_ghz_um8_unc.unwrap_or(0.0)
                        );
                    }
                    println!(
                        "  blockade R_b     {:.3} ± {:.3} μm  (at Ω/2π = {:.2} MHz)",
                        res.blockade_radius_um, unc.blockade_radius_um_unc, res.omega_mhz
                    );
                    println!("  Le Roy R_LR      {:.3} μm", res.le_roy_radius_um);
                    println!("  est. 1σ          {}", unc.basis);
                    if let Some(ref c) = unc.caveat {
                        println!("  caveat           {c}");
                    }
                    println!("\nDominant Forster channels");
                    println!(
                        "  {:<10} {:<10} {:>11}  {:>10}  {:>13}",
                        "state A", "state B", "Δ [MHz]", "C₃ [GHz·μm³]", "C₆ [GHz·μm⁶]"
                    );
                    for ch in res.top_forster_channels.iter().take(5) {
                        println!(
                            "  {:<10} {:<10} {:>11.2}  {:>10.4}  {:>+13.3}",
                            ch.state_a,
                            ch.state_b,
                            ch.defect_mhz,
                            ch.c3_ghz_um3,
                            ch.c6_contrib_ghz_um6
                        );
                    }
                    println!("\nNon-perturbative pair potential V(R, θ)");
                    let pert_hdr =
                        if res.multipole_order >= 4 { "V_pert [MHz]" } else { "C₆/R⁶ [MHz]" };
                    println!(
                        "  {:>7}  {:>12}  {:>12}  {:>8}  {:<26}",
                        "R [μm]", "V_exact [MHz]", pert_hdr, "overlap", "top admixture"
                    );
                    for pt in &res.curve {
                        let pv = if res.multipole_order >= 4 {
                            pt.perturbative_total_mhz
                        } else {
                            pt.perturbative_c6_mhz
                        };
                        println!(
                            "  {:>7.3}  {:>+12.3}  {:>+12.3}  {:>8.4}  {:<26}",
                            pt.r_um,
                            pt.energy_shift_mhz,
                            pv,
                            pt.target_overlap_sq,
                            pt.dominant_admixture
                        );
                    }
                }
            } else {
                let sp2 = sp2_parsed;
                let is_fj = sp1.f.is_some() && data1.nuclear_spin_i.value > 0.0;
                let res = if is_fj {
                    let hf = HyperfineMqdtAtom::new(data1)?;
                    let lv1 = hf.level_resolved(&sp1)?;
                    let lv2 = if state2.is_some() {
                        ensure!(sp2.f.is_some(), "second hyperfine state must specify _F<val>");
                        hf.level_resolved(&sp2)?
                    } else {
                        lv1.clone()
                    };
                    let mf1_v = mj.unwrap_or(-lv1.f);
                    let mf2_v =
                        mj2.unwrap_or_else(|| if state2.is_none() { mf1_v } else { -lv2.f });
                    let mut cfg = HyperfinePairConfig::homonuclear(
                        &lv1, mf1_v, *theta, *b_field, *r_min, *r_max, *steps, *omega_mhz,
                    );
                    cfg.target_b = &lv2;
                    cfg.mf_b = mf2_v;
                    cfg.e_field_v_cm = *e_field;
                    cfg.multipole_order = *multipole_order;
                    cfg.dn = (*dn).max(3);
                    hf.compute_pair_interaction_ext(&cfg)?
                } else {
                    let atom = DivalentAtom::new(data1)?;
                    let mj1_v = mj.unwrap_or(sp1.j);
                    let mj2_v = mj2.unwrap_or_else(|| if state2.is_none() { mj1_v } else { sp2.j });
                    let s1_pair = (sp1.n, sp1.l, sp1.s.round() as usize, sp1.j, mj1_v);
                    let s2_pair = (sp2.n, sp2.l, sp2.s.round() as usize, sp2.j, mj2_v);
                    let mut cfg = DivalentPairConfig::homonuclear(
                        s1_pair, *theta, *b_field, *r_min, *r_max, *steps, *omega_mhz,
                    );
                    cfg.state_b = s2_pair;
                    cfg.e_field_v_cm = *e_field;
                    cfg.multipole_order = *multipole_order;
                    cfg.dn = (*dn).max(3);
                    atom.compute_pair_interaction_ext(&cfg)?
                };
                let unc = divalent_pair_ext_unc(&res, is_fj);
                if cli.json {
                    #[derive(Serialize)]
                    struct PairWrap {
                        #[serde(flatten)]
                        result: fugu::PairInteractionResult,
                        uncertainty: fugu::uncertainty::PairUncertainty,
                    }
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&PairWrap { result: res, uncertainty: unc })?
                    );
                } else {
                    let kind_lbl = if is_fj { "Hyperfine FJ pair" } else { "Divalent MQDT pair" };
                    println!(
                        "{kind_lbl} {} |{} (m={:+.1}), {} (m={:+.1})⟩  (θ = {:.1}°, order = R^-{}, basis = {})",
                        res.species,
                        res.state,
                        res.mj,
                        res.state2,
                        res.mj2,
                        res.theta_deg,
                        res.multipole_order,
                        res.basis_size
                    );
                    println!(
                        "──────────────────────────────────────────────────────────────────────"
                    );
                    if res.e_field_v_cm.abs() > 0.0 || res.b_field_gauss.abs() > 0.0 {
                        println!(
                            "  external fields  E = {:.4} V/cm,  B = {:.2} G   (asymp shift {:+.3} MHz)",
                            res.e_field_v_cm, res.b_field_gauss, res.asymptotic_field_shift_mhz
                        );
                    }
                    if res.multipole_order >= 5 {
                        println!(
                            "  first-order C₅   {:+.4} ± {:.4} GHz·μm⁵",
                            res.c5_ghz_um5,
                            unc.c5_ghz_um5_unc.unwrap_or(0.0)
                        );
                    }
                    if let Some(c6_au) = res.c6_au {
                        println!(
                            "  ground-state C₆  {:.6} ± {:.6} E_h·a₀⁶   ({:.2}%)",
                            c6_au,
                            c6_au * unc.c6_rel_unc,
                            100.0 * unc.c6_rel_unc
                        );
                    }
                    println!(
                        "  asymptotic C₆    {:+.3} ± {:.3} GHz·μm⁶   ({:.1}%)",
                        res.c6_ghz_um6,
                        unc.c6_ghz_um6_unc,
                        100.0 * unc.c6_rel_unc
                    );
                    if res.multipole_order >= 4 {
                        println!(
                            "  dipole-quad C₈   {:+.3} ± {:.3} GHz·μm⁸",
                            res.c8_ghz_um8,
                            unc.c8_ghz_um8_unc.unwrap_or(0.0)
                        );
                    }
                    println!(
                        "  blockade R_b     {:.3} ± {:.3} μm  (at Ω/2π = {:.2} MHz)",
                        res.blockade_radius_um, unc.blockade_radius_um_unc, res.omega_mhz
                    );
                    println!("  Le Roy R_LR      {:.3} μm", res.le_roy_radius_um);
                    println!("  est. 1σ          {}", unc.basis);
                    if let Some(ref c) = unc.caveat {
                        println!("  caveat           {c}");
                    }
                    println!("\nDominant Forster channels");
                    println!(
                        "  {:<14} {:<14} {:>11}  {:>12}  {:>13}",
                        "state A", "state B", "Δ [MHz]", "C₃ [GHz·μm³]", "C₆ [GHz·μm⁶]"
                    );
                    for ch in res.top_forster_channels.iter().take(5) {
                        println!(
                            "  {:<14} {:<14} {:>11.2}  {:>12.4}  {:>+13.3}",
                            ch.state_a,
                            ch.state_b,
                            ch.defect_mhz,
                            ch.c3_ghz_um3,
                            ch.c6_contrib_ghz_um6
                        );
                    }
                    println!("\nNon-perturbative pair potential V(R, θ)");
                    let pert_hdr =
                        if res.multipole_order >= 4 { "V_pert [MHz]" } else { "C₆/R⁶ [MHz]" };
                    println!(
                        "  {:>7}  {:>12}  {:>12}  {:>8}  {:>10}  {:<28}",
                        "R [μm]",
                        "V_exact [MHz]",
                        pert_hdr,
                        "overlap",
                        "intr [MHz]",
                        "top admixture"
                    );
                    for pt in &res.curve {
                        let pv = if res.multipole_order >= 4 {
                            pt.perturbative_total_mhz
                        } else {
                            pt.perturbative_c6_mhz
                        };
                        let intr = pt
                            .nearest_intruder_mhz
                            .map(|v| format!("{v:+.1}"))
                            .unwrap_or_else(|| "-".to_string());
                        let lr_tag = if pt.beyond_le_roy { " [<=R_LR]" } else { "" };
                        println!(
                            "  {:>7.3}  {:>+12.3}  {:>+12.3}  {:>8.4}  {:>10}  {}{}",
                            pt.r_um,
                            pt.energy_shift_mhz,
                            pv,
                            pt.target_overlap_sq,
                            intr,
                            pt.dominant_admixture,
                            lr_tag
                        );
                    }
                }
            }
        }
        Commands::Forster {
            species,
            state,
            species2,
            state2,
            mj,
            mj2,
            theta,
            max_defect_mhz,
            dn,
            max_e_field,
            top,
        } => {
            let (data1, state_str) = resolve_species_and_state(cli, species, state.as_deref())?;
            let sp1 = parse_field_state("forster", &state_str, &data1)?;
            refuse_f("forster", false, &[state2.as_deref().unwrap_or_default()])?;
            require_rydberg_pair_state(&data1, &sp1)?;
            let res = if data1.is_one_valence() {
                let sp2 = if let Some(ref s2_str) = state2 {
                    StateSpec::parse(s2_str)?
                } else {
                    sp1.clone()
                };
                let mj1_v = mj.unwrap_or(sp1.j);
                let mj2_v = mj2.unwrap_or_else(|| {
                    if species2.is_none() && state2.is_none() {
                        mj1_v
                    } else {
                        sp2.j
                    }
                });
                let atom1 = AlkaliAtom::new_with_cache(data1, cache.as_deref())?;
                let atom2_owned = if let Some(ref sp2_name) = species2 {
                    if sp2_name != &atom1.data.species {
                        let d2 = load_atom(sp2_name)?;
                        if !d2.is_one_valence() {
                            bail!(
                                "heteronuclear Forster scan requires an alkali or ion --species2"
                            );
                        }
                        Some(AlkaliAtom::new_with_cache(d2, cache.as_deref())?)
                    } else {
                        None
                    }
                } else {
                    None
                };
                let atom2 = atom2_owned.as_ref().unwrap_or(&atom1);
                require_rydberg_pair_state(&atom2.data, &sp2)?;
                scan_forster_resonances(
                    &atom1,
                    (sp1.n, sp1.l, sp1.j, mj1_v),
                    atom2,
                    (sp2.n, sp2.l, sp2.j, mj2_v),
                    *theta,
                    *max_defect_mhz,
                    *dn,
                    *max_e_field,
                    *top,
                )
            } else if sp1.f.is_some() && data1.nuclear_spin_i.value > 0.0 {
                let hf = HyperfineMqdtAtom::new(data1)?;
                let lv = hf.level_resolved(&sp1)?;
                let mf_v = mj.unwrap_or(lv.f);
                hf.scan_forster_resonances(&lv, mf_v, *theta, *max_defect_mhz, *dn, *top)?
            } else {
                let atom = DivalentAtom::new(data1)?;
                let mj_v = mj.unwrap_or(sp1.j);
                atom.scan_forster_resonances(
                    (sp1.n, sp1.l, sp1.s.round() as usize, sp1.j, mj_v),
                    *theta,
                    *max_defect_mhz,
                    *dn,
                    *top,
                )?
            };
            let unc = forster_scan_unc(&res);
            if cli.json {
                #[derive(Serialize)]
                struct ForsterWrap {
                    #[serde(flatten)]
                    result: fugu::ForsterScanResult,
                    uncertainty: fugu::uncertainty::ForsterScanUncertainty,
                }
                println!(
                    "{}",
                    serde_json::to_string_pretty(&ForsterWrap { result: res, uncertainty: unc })?
                );
            } else {
                println!(
                    "Forster resonance scan |{} {}, {} {}⟩  (|Δ| ≤ {:.0} MHz, θ = {:.1}°)",
                    res.species1,
                    res.state1,
                    res.species2,
                    res.state2,
                    res.max_defect_mhz,
                    res.theta_deg
                );
                println!(
                    "──────────────────────────────────────────────────────────────────────────────"
                );
                println!(
                    "  {:<10} {:<10} {:>11}  {:>12}  {:>12}  {:>13}",
                    "state A",
                    "state B",
                    "Δ [MHz]",
                    "C₃ [GHz·μm³]",
                    "C₆ [GHz·μm⁶]",
                    "E_res [mV/cm]"
                );
                for c in &res.candidates {
                    let e_str = match c.e_res_mv_cm {
                        Some(v) => format!("{:.2}", v),
                        None => "-".to_string(),
                    };
                    println!(
                        "  {:<10} {:<10} {:>+11.2}  {:>12.4}  {:>+12.2}  {:>13}",
                        c.state_a,
                        c.state_b,
                        c.defect_zero_field_mhz,
                        c.c3_ghz_um3,
                        c.c6_contrib_ghz_um6,
                        e_str
                    );
                }
                println!("  est. 1σ: {}", unc.basis);
            }
        }
        _ => unreachable!("run called with unrelated command"),
    }
    Ok(())
}
