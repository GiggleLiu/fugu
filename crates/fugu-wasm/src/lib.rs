//! Zero-dependency WebAssembly JSON-RPC engine for live in-browser `fugu` calculations.
//!
//! Exposes a minimal linear-memory C ABI (`fugu_alloc`, `fugu_dealloc`, `fugu_eval`,
//! `fugu_result_ptr`) consumable directly via `WebAssembly.instantiateStreaming` with no
//! `wasm-bindgen` or bundler required. Converged `AlkaliAtom` and `DivalentAtom` models are
//! cached in WASM memory per species so interactive parameter sweeps execute in milliseconds.

use std::cell::RefCell;
use std::collections::HashMap;

use anyhow::{bail, Result};
use serde::Deserialize;
use serde_json::{json, Value};

use fugu::constants::{C_SI, EPS0_SI, HA_TO_J, H_SI, KB_AU_PER_K, POL_AU_TO_SI};
use fugu::uncertainty::{
    alkali_level_unc, alkali_pair_unc, divalent_level_unc, divalent_lifetime_unc,
    divalent_pair_ext_unc, divalent_single_photon_drive_unc, lifetime_unc, polarizability_unc,
    single_photon_drive_unc,
};
use fugu::{
    compute_breit_rabi, compute_lifetime, compute_pair_interaction_ext,
    compute_single_photon_drive, list_atoms, load_atom, low_n_e1_supported,
    pulse::{
        evaluate_cz_gate_fidelity, simulate_alkali_pulse, simulate_divalent_pulse, solve_pulse,
        AtomicPulseSpec, EvolutionMode, PulseEnvelope, PulseProblem, PulseSequence,
        WASM_MAX_HILBERT_DIM,
    },
    AlkaliAtom, DivalentAtom, DivalentPairConfig, PairConfig, StateSpec,
};

thread_local! {
    static LAST_OUTPUT: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    static ALKALI_CACHE: RefCell<HashMap<String, AlkaliAtom>> = RefCell::new(HashMap::new());
    static DIVALENT_CACHE: RefCell<HashMap<String, DivalentAtom>> = RefCell::new(HashMap::new());
}

fn with_alkali<T>(species: &str, f: impl FnOnce(&AlkaliAtom) -> Result<T>) -> Result<T> {
    let key = species.trim().to_string();
    ALKALI_CACHE.with(|cache| {
        let mut map = cache.borrow_mut();
        if !map.contains_key(&key) {
            let data = load_atom(&key)?;
            if !data.is_one_valence() {
                bail!("species {} is divalent, not one-valence", data.species);
            }
            let atom = AlkaliAtom::new_with_cache(data, None)?;
            map.insert(key.clone(), atom);
        }
        f(&map[&key])
    })
}

fn with_divalent<T>(species: &str, f: impl FnOnce(&DivalentAtom) -> Result<T>) -> Result<T> {
    let key = species.trim().to_string();
    DIVALENT_CACHE.with(|cache| {
        let mut map = cache.borrow_mut();
        if !map.contains_key(&key) {
            let data = load_atom(&key)?;
            if data.is_one_valence() {
                bail!("species {} is one-valence, not divalent", data.species);
            }
            let atom = DivalentAtom::new(data)?;
            map.insert(key.clone(), atom);
        }
        f(&map[&key])
    })
}

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
#[allow(clippy::large_enum_variant)]
enum Request {
    ListAtoms,
    LoadCore {
        species: String,
        core_json: String,
    },
    Pol {
        species: String,
        #[serde(default)]
        wavelength_nm: Option<f64>,
        #[serde(default)]
        frequency_thz: Option<f64>,
        #[serde(default)]
        state: Option<String>,
        #[serde(default)]
        intensity_w_cm2: Option<f64>,
        #[serde(default)]
        power_mw: Option<f64>,
        #[serde(default)]
        waist_um: Option<f64>,
    },
    Transition {
        species: String,
        state1: String,
        state2: String,
        #[serde(default)]
        multipole: Option<String>,
        #[serde(default)]
        intensity_w_cm2: Option<f64>,
        #[serde(default)]
        e_field_v_m: Option<f64>,
    },
    BreitRabi {
        species: String,
        b_min: f64,
        b_max: f64,
        steps: usize,
    },
    RydbergState {
        species: String,
        n: usize,
        #[serde(default)]
        l: usize,
        #[serde(default)]
        s: usize,
        #[serde(default = "default_j")]
        j: f64,
        #[serde(default = "default_temp_k")]
        temp_k: f64,
    },
    Pair {
        species: String,
        n: usize,
        #[serde(default)]
        l: usize,
        #[serde(default)]
        s: usize,
        #[serde(default = "default_j")]
        j: f64,
        #[serde(default)]
        species2: Option<String>,
        #[serde(default)]
        n2: Option<usize>,
        #[serde(default)]
        l2: Option<usize>,
        #[serde(default)]
        s2: Option<usize>,
        #[serde(default)]
        j2: Option<f64>,
        #[serde(default)]
        theta_deg: f64,
        #[serde(default)]
        phi_deg: f64,
        #[serde(default)]
        e_field_v_cm: f64,
        #[serde(default)]
        b_field_gauss: f64,
        #[serde(default)]
        e_vec_v_cm: Option<[f64; 3]>,
        #[serde(default)]
        b_vec_gauss: Option<[f64; 3]>,
        #[serde(default = "default_multipole_order")]
        multipole_order: usize,
        #[serde(default = "default_r_min")]
        r_min: f64,
        #[serde(default = "default_r_max")]
        r_max: f64,
        #[serde(default = "default_steps")]
        steps: usize,
        #[serde(default = "default_omega_mhz")]
        omega_mhz: f64,
    },
    Pulse {
        #[serde(default)]
        species: Option<String>,
        #[serde(default)]
        lower: Option<String>,
        #[serde(default)]
        upper: Option<String>,
        #[serde(default = "default_one_usize")]
        n_atoms: usize,
        #[serde(default)]
        r_um: Option<f64>,
        #[serde(default)]
        v_rr_mhz: Option<f64>,
        #[serde(default)]
        omega_mhz: Option<f64>,
        #[serde(default)]
        intensity_w_cm2: Option<f64>,
        #[serde(default)]
        detuning_mhz: f64,
        #[serde(default)]
        chirp_mhz_per_us: f64,
        #[serde(default)]
        phase_rad: f64,
        #[serde(default)]
        phase2_rad: f64,
        #[serde(default)]
        envelope: PulseEnvelope,
        #[serde(default = "default_pulse_duration_us")]
        duration_us: f64,
        #[serde(default)]
        sequence: Option<String>,
        #[serde(default)]
        wait_us: Option<f64>,
        #[serde(default)]
        include_decay: bool,
        #[serde(default = "default_temp_k")]
        temp_k: f64,
        #[serde(default)]
        gamma_decay_us_inv: Option<f64>,
        #[serde(default)]
        dephasing_us_inv: f64,
        #[serde(default = "default_pulse_samples")]
        samples: usize,
        #[serde(default)]
        mode: EvolutionMode,
        #[serde(default)]
        theta_deg: f64,
        #[serde(default)]
        b_field_gauss: f64,
        #[serde(default)]
        e_field_v_cm: f64,
        #[serde(default)]
        custom: Option<PulseProblem>,
    },
}

fn default_one_usize() -> usize {
    1
}
fn default_pulse_duration_us() -> f64 {
    1.0
}
fn default_pulse_samples() -> usize {
    101
}

fn default_j() -> f64 {
    0.5
}
fn default_multipole_order() -> usize {
    3
}
fn default_temp_k() -> f64 {
    300.0
}
fn default_r_min() -> f64 {
    3.5
}
fn default_r_max() -> f64 {
    11.5
}
fn default_steps() -> usize {
    11
}
fn default_omega_mhz() -> f64 {
    2.0
}

fn validate_state_spec(
    raw: &str,
    sp: &StateSpec,
    data: &fugu::AtomData,
    allow_hyperfine: bool,
) -> Result<()> {
    if !allow_hyperfine && sp.f.is_some() {
        bail!(
            "hyperfine state '{raw}' is not supported in browser WASM transitions; use a fine-structure label or native `fugu transition`"
        );
    }
    if sp.n == 0 || sp.n <= sp.l {
        bail!(
            "invalid electronic state '{raw}': principal quantum number n={} must satisfy n > l={}",
            sp.n,
            sp.l
        );
    }
    if data.is_one_valence() {
        if (sp.s - 0.5).abs() > 1.0e-6 {
            bail!(
                "invalid one-valence state '{raw}' for {}: expected doublet notation such as 5S1/2 or 5P3/2",
                data.species
            );
        }
        let n_min = data.n_base(sp.l);
        if sp.n < n_min {
            bail!(
                "invalid state '{raw}' for {}: minimum n for l={} is {n_min}",
                data.species,
                sp.l
            );
        }
        let j_lo = (sp.l as f64 - 0.5).abs();
        let j_hi = sp.l as f64 + 0.5;
        if (sp.j - j_lo).abs() > 1.0e-6 && (sp.j - j_hi).abs() > 1.0e-6 {
            bail!("invalid total angular momentum J={} for l={} in '{raw}'", sp.j, sp.l);
        }
    } else {
        let s_int = sp.s.round();
        if (sp.s - s_int).abs() > 1.0e-6 || !(s_int == 0.0 || s_int == 1.0) {
            bail!(
                "invalid divalent state '{raw}' for {}: expected singlet/triplet notation such as 5_1S0 or 50_3S1",
                data.species
            );
        }
        let s_u = s_int as usize;
        let j_int = sp.j.round();
        if (sp.j - j_int).abs() > 1.0e-6
            || j_int < sp.l.abs_diff(s_u) as f64
            || j_int > (sp.l + s_u) as f64
        {
            bail!("invalid total angular momentum J={} for l={}, S={} in '{raw}'", sp.j, sp.l, s_u);
        }
    }
    Ok(())
}

fn dispatch(req: Request) -> Result<Value> {
    match req {
        Request::ListAtoms => {
            let atoms = list_atoms()?;
            let rows: Vec<Value> = atoms
                .into_iter()
                .map(|a| {
                    json!({
                        "species": a.species,
                        "class": a.atom_class,
                        "atomic_number": a.atomic_number(),
                        "z_net": a.z_net,
                        "nuclear_spin_i": a.nuclear_spin_i.value,
                    })
                })
                .collect();
            Ok(json!({ "ok": true, "species": rows }))
        }
        Request::LoadCore { species, core_json } => {
            let key = species.trim().to_string();
            let data = load_atom(&key)?;
            let atom = AlkaliAtom::from_core_json(data, &core_json)?;
            ALKALI_CACHE.with(|cache| {
                cache.borrow_mut().insert(key.clone(), atom);
            });
            Ok(json!({ "ok": true, "species": key, "cached": true }))
        }
        Request::Pol {
            species,
            wavelength_nm,
            frequency_thz,
            state,
            intensity_w_cm2,
            power_mw,
            waist_um,
        } => {
            let wl = match (wavelength_nm, frequency_thz) {
                (Some(w), None) => {
                    if !w.is_finite() || w < 0.0 {
                        bail!("wavelength_nm must be finite and >= 0");
                    }
                    w
                }
                (None, Some(f_thz)) => {
                    if !f_thz.is_finite() || f_thz <= 0.0 {
                        bail!("frequency_thz must be finite and > 0");
                    }
                    (C_SI * 1.0e-3) / f_thz
                }
                (Some(_), Some(_)) => {
                    bail!("specify either wavelength_nm or frequency_thz, not both");
                }
                (None, None) => {
                    bail!("specify either wavelength_nm (0 for DC) or frequency_thz");
                }
            };

            let intensity_w_m2 = match (intensity_w_cm2, power_mw, waist_um) {
                (Some(_), Some(_), _) | (Some(_), _, Some(_)) => {
                    bail!("specify either intensity_w_cm2 or (power_mw, waist_um), not both");
                }
                (Some(i_w_cm2), None, None) => {
                    if !i_w_cm2.is_finite() || i_w_cm2 < 0.0 {
                        bail!("intensity_w_cm2 must be finite and >= 0");
                    }
                    Some(i_w_cm2 * 1.0e4)
                }
                (None, Some(p_mw), Some(w_um)) => {
                    if !p_mw.is_finite() || p_mw < 0.0 || !w_um.is_finite() || w_um <= 0.0 {
                        bail!("power_mw must be >= 0 and waist_um must be > 0");
                    }
                    let w_m = w_um * 1.0e-6;
                    Some(2.0 * (p_mw * 1.0e-3) / (std::f64::consts::PI * w_m * w_m))
                }
                (None, Some(_), None) | (None, None, Some(_)) => {
                    bail!("power_mw and waist_um must both be specified together");
                }
                (None, None, None) => None,
            };

            let light_shift_fields = |alpha_au: f64| -> (Option<f64>, Option<f64>) {
                let Some(i_w_m2) = intensity_w_m2 else {
                    return (None, None);
                };
                let alpha_si = alpha_au * POL_AU_TO_SI;
                let u_j = -0.5 * alpha_si * i_w_m2 / (C_SI * EPS0_SI);
                let kb_si = KB_AU_PER_K * HA_TO_J;
                (Some((u_j / H_SI) * 1.0e-6), Some((-u_j / kb_si) * 1.0e6))
            };

            let data = load_atom(&species)?;
            if data.is_one_valence() {
                with_alkali(&species, |atom| {
                    let (n, l, j, f_opt) = if let Some(ref raw) = state {
                        let sp = StateSpec::parse_for_atom(raw, &atom.data)?;
                        validate_state_spec(raw, &sp, &atom.data, true)?;
                        (sp.n, sp.l, sp.j, sp.f)
                    } else {
                        (atom.data.n_base(0), 0, 0.5, None)
                    };
                    let res = atom.polarizability(n, l, j, f_opt, wl);
                    res.check_finite()?;
                    let unc = polarizability_unc(n, &res);
                    let (shift_mhz, depth_uk) = light_shift_fields(res.alpha_scalar_au);
                    let mut out = json!({
                        "ok": true,
                        "kind": "alkali",
                        "selected_state": res.state,
                        "selected_alpha_au": res.alpha_scalar_au,
                        "result": res,
                        "uncertainty": unc,
                    });
                    if let (Some(sm), Some(du)) = (shift_mhz, depth_uk) {
                        out["light_shift_mhz"] = json!(sm);
                        out["trap_depth_uk"] = json!(du);
                    }
                    Ok(out)
                })
            } else {
                with_divalent(&species, |atom| {
                    let n0 = atom.ground_n();
                    let (a1, a3) = atom.dynamic_polarizability_clock_au(wl).map_err(|_| {
                        anyhow::anyhow!(
                            "Browser WASM polarizability for {} requires native CI+RPA: run `fugu pol {} {n0}_1S0 --wavelength {:.3}` (see the Datasheet for precomputed values).",
                            atom.data.species,
                            atom.data.species,
                            wl
                        )
                    })?;
                    let (sel_state, sel_alpha) = if let Some(ref raw) = state {
                        let sp = StateSpec::parse_for_atom(raw, &atom.data)?;
                        validate_state_spec(raw, &sp, &atom.data, false)?;
                        let s_int = sp.s.round() as usize;
                        if sp.n == n0 && sp.l == 0 && s_int == 0 && sp.j.abs() < 1.0e-6 {
                            (format!("{n0}_1S0"), a1)
                        } else if sp.n == n0 && sp.l == 1 && s_int == 1 && sp.j.abs() < 1.0e-6 {
                            (format!("{n0}_3P0"), a3)
                        } else {
                            bail!(
                                "Divalent polarizability for {} supports clock states {n0}_1S0 and {n0}_3P0 (in both browser WASM and native CI+RPA); requested state '{raw}' is not supported.",
                                atom.data.species
                            );
                        }
                    } else {
                        (format!("{n0}_1S0"), a1)
                    };
                    let (shift_mhz, depth_uk) = light_shift_fields(sel_alpha);
                    let mut out = json!({
                        "ok": true,
                        "kind": "divalent",
                        "selected_state": sel_state,
                        "selected_alpha_au": sel_alpha,
                        "result": {
                            "species": atom.data.species,
                            "wavelength_nm": wl,
                            "alpha_scalar_au": a1,
                            "alpha_3p0_au": a3,
                        },
                        "uncertainty": Value::Null,
                        "uncertainty_status": "unavailable",
                        "uncertainty_note": "Published clock polarizability tables omit propagated per-wavelength uncertainties; use ab initio CI+RPA or CC response for sensitivity bounds.",
                    });
                    if let (Some(sm), Some(du)) = (shift_mhz, depth_uk) {
                        out["light_shift_mhz"] = json!(sm);
                        out["trap_depth_uk"] = json!(du);
                    }
                    Ok(out)
                })
            }
        }
        Request::Transition {
            species,
            state1,
            state2,
            multipole,
            intensity_w_cm2,
            e_field_v_m,
        } => {
            let e_field = match (intensity_w_cm2, e_field_v_m) {
                (Some(_), Some(_)) => {
                    bail!("specify either intensity_w_cm2 or e_field_v_m, not both");
                }
                (Some(i_w_cm2), None) => {
                    if !i_w_cm2.is_finite() || i_w_cm2 < 0.0 {
                        bail!("intensity_w_cm2 must be finite and >= 0");
                    }
                    (i_w_cm2 > 0.0).then(|| (2.0 * i_w_cm2 * 1.0e4 / (C_SI * EPS0_SI)).sqrt())
                }
                (None, Some(ef)) => {
                    if !ef.is_finite() || ef < 0.0 {
                        bail!("e_field_v_m must be finite and >= 0");
                    }
                    (ef > 0.0).then_some(ef)
                }
                (None, None) => None,
            };

            let data = load_atom(&species)?;
            let sp1 = StateSpec::parse_for_atom(&state1, &data)?;
            let sp2 = StateSpec::parse_for_atom(&state2, &data)?;
            validate_state_spec(&state1, &sp1, &data, false)?;
            validate_state_spec(&state2, &sp2, &data, false)?;
            if sp1.n == sp2.n
                && sp1.l == sp2.l
                && (sp1.s - sp2.s).abs() < 1.0e-6
                && (sp1.j - sp2.j).abs() < 1.0e-6
            {
                bail!("state1 and state2 must be distinct electronic states");
            }

            let dl = sp1.l.abs_diff(sp2.l);
            let dj = (sp1.j - sp2.j).abs();
            let e1_ok = dl == 1 && dj <= 1.0 + 1.0e-9 && !(sp1.j == 0.0 && sp2.j == 0.0);
            let e2_ok =
                matches!(dl, 0 | 2) && dj <= 2.0 + 1.0e-9 && (sp1.j + sp2.j) >= 2.0 - 1.0e-9;
            let mp = match multipole.as_deref() {
                Some(raw) if raw.eq_ignore_ascii_case("e1") => {
                    if !e1_ok {
                        bail!(
                            "E1 transition forbidden between {state1} and {state2} (|Δl| = {dl}, |ΔJ| = {dj})"
                        );
                    }
                    "e1"
                }
                Some(raw) if raw.eq_ignore_ascii_case("e2") => {
                    if !e2_ok {
                        bail!(
                            "E2 transition forbidden between {state1} and {state2} (|Δl| = {dl}, |ΔJ| = {dj})"
                        );
                    }
                    "e2"
                }
                Some(raw) => bail!("unsupported multipole '{raw}'; expected 'e1' or 'e2'"),
                None => {
                    if e1_ok {
                        "e1"
                    } else if e2_ok {
                        "e2"
                    } else {
                        bail!(
                            "no allowed E1 or E2 transition between {state1} and {state2} (|Δl| = {dl}, |ΔJ| = {dj})"
                        );
                    }
                }
            };

            if data.is_one_valence() {
                with_alkali(&species, |atom| {
                    let s1 = (sp1.n, sp1.l, sp1.j);
                    let s2 = (sp2.n, sp2.l, sp2.j);
                    let res = compute_single_photon_drive(atom, s1, s2, mp, e_field);
                    let unc = single_photon_drive_unc(atom, s1, s2, &res);
                    let linewidth_mhz = res.einstein_a_s_inv / (2.0 * std::f64::consts::PI * 1.0e6);
                    Ok(json!({
                        "ok": true,
                        "kind": "alkali",
                        "linewidth_mhz": linewidth_mhz,
                        "result": res,
                        "uncertainty": unc,
                    }))
                })
            } else {
                with_divalent(&species, |atom| {
                    let lv1 = atom.level(sp1.n, sp1.l, sp1.s.round() as usize, sp1.j)?;
                    let lv2 = atom.level(sp2.n, sp2.l, sp2.s.round() as usize, sp2.j)?;
                    if mp == "e1" && low_n_e1_supported(atom.data.atomic_number()) {
                        let low_levels = atom.data.mqdt.as_ref().map(|m| &m.low_n_levels_cm);
                        let (a, b) = (lv1.display_label(), lv2.display_label());
                        if low_levels.is_some_and(|m| m.contains_key(&a) && m.contains_key(&b)) {
                            bail!(
                                "Low-lying divalent DEA-EOM-CCSD E1 transitions for {} require native CLI: run `fugu transition {} {} {}` (fixed low-lying lines are also shown on the Element Card and Datasheet).",
                                atom.data.species,
                                atom.data.species,
                                state1,
                                state2
                            );
                        }
                    }
                    let res = atom.compute_single_photon_drive(&lv1, &lv2, mp, e_field);
                    let unc = divalent_single_photon_drive_unc(&atom.data, &lv1, &lv2, &res);
                    let linewidth_mhz = res.einstein_a_s_inv / (2.0 * std::f64::consts::PI * 1.0e6);
                    Ok(json!({
                        "ok": true,
                        "kind": "divalent",
                        "linewidth_mhz": linewidth_mhz,
                        "result": res,
                        "uncertainty": unc,
                    }))
                })
            }
        }
        Request::BreitRabi { species, b_min, b_max, steps } => with_alkali(&species, |atom| {
            let res = compute_breit_rabi(atom, b_min, b_max, steps.clamp(2, 101))?;
            let hfs_unc = atom.data.ground_hfs_ghz.as_ref().and_then(|hfs| {
                let sigma = hfs.uncertainty?;
                (hfs.value > 0.0 && sigma.is_finite() && sigma >= 0.0).then(|| {
                    json!({
                        "clock_shift_rel_unc": sigma / hfs.value,
                        "basis": format!("propagated catalog ground HFS uncertainty ({})", hfs.source),
                    })
                })
            });
            let status = if hfs_unc.is_some() { "propagated_input" } else { "unavailable" };
            Ok(json!({
                "ok": true,
                "result": res,
                "uncertainty": hfs_unc,
                "uncertainty_status": status,
            }))
        }),
        Request::RydbergState { species, n, l, s, j, temp_k } => {
            if !temp_k.is_finite() || temp_k < 0.0 {
                bail!("temp_k must be finite and >= 0");
            }
            let data = load_atom(&species)?;
            if data.is_one_valence() {
                with_alkali(&species, |atom| {
                    let n_min = atom.data.n_base(l);
                    if n <= l || n < n_min {
                        bail!(
                            "invalid state (n={n}, l={l}) for {}: require n > l and n >= {n_min}",
                            atom.data.species
                        );
                    }
                    let lv = atom.level(n, l, j);
                    let lf = compute_lifetime(atom, n, l, j, temp_k);
                    let lv_u = alkali_level_unc(&atom.data, &lv);
                    let lf_u = lifetime_unc(atom, n, l, &lf);
                    Ok(json!({
                        "ok": true,
                        "kind": "alkali",
                        "level": lv,
                        "level_uncertainty": lv_u,
                        "lifetime": lf,
                        "lifetime_uncertainty": lf_u,
                    }))
                })
            } else {
                with_divalent(&species, |atom| {
                    let s_div = s.min(1);
                    let j_div = if l == 0 && s_div == 0 { 0.0 } else { j.round() };
                    let lv = atom.level(n, l, s_div, j_div)?;
                    if low_n_e1_supported(atom.data.atomic_number()) {
                        let lbl = lv.display_label();
                        if atom
                            .data
                            .mqdt
                            .as_ref()
                            .is_some_and(|m| m.low_n_levels_cm.contains_key(&lbl))
                        {
                            bail!(
                                "Low-lying divalent DEA-EOM-CCSD lifetime for {} {lbl} requires native CLI: run `fugu lifetime {} {lbl} --temp {temp_k}` (low-lying lifetimes are shown on the Element Card).",
                                atom.data.species,
                                atom.data.species
                            );
                        }
                    }
                    let max_closed =
                        lv.closed_channel_fractions.iter().copied().fold(0.0_f64, f64::max);
                    if max_closed > 1.0e-5
                        && fugu::constants::closed_channel_e1_supported(atom.data.atomic_number())
                    {
                        let lbl = lv.display_label();
                        bail!(
                            "Perturbed divalent Rydberg lifetime for {} {lbl} requires closed-channel 4c-CI perturber E1 decay (max closed admixture {:.2e}); run native CLI: `fugu lifetime {} {lbl} --temp {temp_k}`.",
                            atom.data.species,
                            max_closed,
                            atom.data.species
                        );
                    }
                    let lf = atom.compute_lifetime(n, l, s_div, j_div, temp_k)?;
                    let lv_u = divalent_level_unc(&atom.data, &lv);
                    let lf_u = divalent_lifetime_unc(&lf);
                    Ok(json!({
                        "ok": true,
                        "kind": "divalent",
                        "level": lv,
                        "level_uncertainty": lv_u,
                        "lifetime": lf,
                        "lifetime_uncertainty": lf_u,
                    }))
                })
            }
        }
        Request::Pair {
            species,
            n,
            l,
            s,
            j,
            species2,
            n2,
            l2,
            s2,
            j2,
            theta_deg,
            phi_deg,
            e_field_v_cm,
            b_field_gauss,
            e_vec_v_cm,
            b_vec_gauss,
            multipole_order,
            r_min,
            r_max,
            steps,
            omega_mhz,
        } => {
            let data = load_atom(&species)?;
            let n_steps = steps.clamp(2, 25);
            let order = multipole_order.clamp(3, 5);
            let e_v3 = e_vec_v_cm.unwrap_or([0.0, 0.0, e_field_v_cm]);
            let b_v3 = b_vec_gauss.unwrap_or([0.0, 0.0, b_field_gauss]);
            let geom = fugu::FieldGeometry3D {
                e_vec_v_cm: e_v3,
                b_vec_gauss: b_v3,
                theta_deg,
                phi_deg,
                quantization_axis: None,
            };
            let sp2_name = species2.as_deref().unwrap_or(&species);
            let is_hetero =
                sp2_name != species || n2.is_some() || l2.is_some() || s2.is_some() || j2.is_some();
            let is_non_collinear = !geom.is_collinear_fields();
            if is_hetero || is_non_collinear {
                let data2 = load_atom(sp2_name)?;
                let need_d2 = order >= 4 || geom.b_mag_gauss() > 1.0e-12;
                let build_m = |sp_name: &str,
                               d: &fugu::AtomData,
                               nv: usize,
                               lv: usize,
                               sv: usize,
                               jv: f64|
                 -> Result<fugu::SingleAtomManifold> {
                    if d.is_one_valence() {
                        with_alkali(sp_name, |atom| {
                            fugu::SingleAtomManifold::from_alkali(
                                atom,
                                (nv, lv, jv, jv),
                                3,
                                (lv + 2).max(3),
                                need_d2,
                            )
                        })
                    } else {
                        with_divalent(sp_name, |atom| {
                            let jd = if lv == 0 && sv == 0 { 0.0 } else { jv.round() };
                            fugu::SingleAtomManifold::from_divalent(
                                atom,
                                (nv, lv, sv.min(1), jd, jd),
                                3,
                                (lv + 2).max(3),
                                need_d2,
                            )
                        })
                    }
                };
                let m1 = build_m(&species, &data, n, l, s, j)?;
                let m2 = build_m(
                    sp2_name,
                    &data2,
                    n2.unwrap_or(n),
                    l2.unwrap_or(l),
                    s2.unwrap_or(s),
                    j2.unwrap_or(j),
                )?;
                let mut cfg =
                    fugu::Pair3DConfig::new(geom, order, r_min, r_max, n_steps, omega_mhz);
                cfg.max_basis = 140;
                let res = fugu::compute_pair_3d(&m1, &m2, &cfg)?;
                let unc = if data.is_one_valence() && data2.is_one_valence() {
                    alkali_pair_unc(l.max(l2.unwrap_or(l)), &res)
                } else {
                    divalent_pair_ext_unc(&res, false)
                };
                return Ok(json!({
                    "ok": true,
                    "kind": if is_hetero { "heteronuclear_3d" } else { "pair_3d" },
                    "result": res,
                    "uncertainty": unc,
                }));
            }
            if data.is_one_valence() {
                with_alkali(&species, |atom| {
                    let res = compute_pair_interaction_ext(&PairConfig {
                        atom1: atom,
                        state1: (n, l, j, j),
                        atom2: atom,
                        state2: (n, l, j, j),
                        theta_deg,
                        e_field_v_cm,
                        b_field_gauss,
                        multipole_order: order,
                        r_min_um: r_min,
                        r_max_um: r_max,
                        steps: n_steps,
                        omega_mhz,
                        dn_cut: 4,
                    });
                    let unc = alkali_pair_unc(l, &res);
                    Ok(json!({
                        "ok": true,
                        "kind": "alkali",
                        "result": res,
                        "uncertainty": unc,
                    }))
                })
            } else {
                with_divalent(&species, |atom| {
                    let j_div = if l == 0 && s == 0 { 0.0 } else { j.round() };
                    let mut cfg = DivalentPairConfig::homonuclear(
                        (n, l, s.min(1), j_div, j_div),
                        theta_deg,
                        b_field_gauss,
                        r_min,
                        r_max,
                        n_steps,
                        omega_mhz,
                    );
                    cfg.e_field_v_cm = e_field_v_cm;
                    cfg.multipole_order = order;
                    cfg.max_basis = 160; // Keep interactive browser solves snappy in single-threaded WASM
                    let res = atom.compute_pair_interaction_ext(&cfg)?;
                    let unc = divalent_pair_ext_unc(&res, false);
                    Ok(json!({
                        "ok": true,
                        "kind": "divalent",
                        "result": res,
                        "uncertainty": unc,
                    }))
                })
            }
        }
        Request::Pulse {
            species,
            lower,
            upper,
            n_atoms,
            r_um,
            v_rr_mhz,
            omega_mhz,
            intensity_w_cm2,
            detuning_mhz,
            chirp_mhz_per_us,
            phase_rad,
            phase2_rad,
            envelope,
            duration_us,
            sequence,
            wait_us,
            include_decay,
            temp_k,
            gamma_decay_us_inv,
            dephasing_us_inv,
            samples,
            mode,
            theta_deg,
            b_field_gauss,
            e_field_v_cm,
            custom,
        } => {
            if let Some(problem) = custom {
                if !(2..=401).contains(&problem.samples) {
                    bail!(
                        "browser WASM pulse samples must be in 2..=401 (got {})",
                        problem.samples
                    );
                }
                if problem.drives.len() > 16 {
                    bail!(
                        "browser WASM pulse supports at most 16 drives (got {})",
                        problem.drives.len()
                    );
                }
                let d = problem.levels.len();
                let dim = if problem.n_atoms == 2 { d.saturating_mul(d) } else { d };
                if dim > WASM_MAX_HILBERT_DIM {
                    bail!(
                        "browser WASM pulse Hilbert dimension {dim} exceeds browser limit {WASM_MAX_HILBERT_DIM}; use native `fugu pulse --pulse-json`"
                    );
                }
                let mut res = solve_pulse(&problem)?;
                if sequence.as_deref().is_some_and(|s| s.eq_ignore_ascii_case("cz")) {
                    let cz = evaluate_cz_gate_fidelity(&problem)?;
                    if let Some(ref mut two) = res.two_atom {
                        two.cz_gate = Some(cz);
                    }
                }
                return Ok(json!({ "ok": true, "kind": "custom", "result": res }));
            }

            if !(2..=401).contains(&samples) {
                bail!("browser WASM pulse samples must be in 2..=401 (got {samples})");
            }
            if !matches!(n_atoms, 1 | 2) {
                bail!("n_atoms must be 1 or 2 (got {n_atoms})");
            }
            let seq = match sequence.as_deref().unwrap_or("single").to_ascii_lowercase().as_str() {
                "single" => PulseSequence::Single,
                "ramsey" => PulseSequence::Ramsey { wait_us: wait_us.unwrap_or(0.5), phase2_rad },
                "cz" => PulseSequence::Cz,
                other => {
                    bail!("unsupported pulse sequence '{other}' (expected single, ramsey, or cz)")
                }
            };
            let sp_name = species
                .as_deref()
                .ok_or_else(|| anyhow::anyhow!("pulse op requires species (or custom problem)"))?;
            let lo_name =
                lower.as_deref().ok_or_else(|| anyhow::anyhow!("pulse op requires lower state"))?;
            let hi_name =
                upper.as_deref().ok_or_else(|| anyhow::anyhow!("pulse op requires upper state"))?;

            let spec = AtomicPulseSpec {
                lower: lo_name.to_string(),
                upper: hi_name.to_string(),
                n_atoms,
                r_um,
                v_rr_mhz,
                omega_mhz,
                intensity_w_cm2,
                detuning_mhz,
                chirp_mhz_per_us,
                phase_rad,
                envelope,
                duration_us,
                sequence: seq,
                include_decay,
                temp_k,
                gamma_decay_us_inv,
                dephasing_us_inv,
                samples,
                mode,
                theta_deg,
                b_field_gauss,
                e_field_v_cm,
            };

            let data = load_atom(sp_name)?;
            if data.is_one_valence() {
                with_alkali(sp_name, |atom| {
                    let out = simulate_alkali_pulse(atom, &spec)?;
                    Ok(json!({
                        "ok": true,
                        "kind": "alkali",
                        "outcome": out,
                        "result": out.result,
                    }))
                })
            } else {
                with_divalent(sp_name, |atom| {
                    if low_n_e1_supported(atom.data.atomic_number()) {
                        let sp1 = StateSpec::parse_for_atom(lo_name, &atom.data)?;
                        let sp2 = StateSpec::parse_for_atom(hi_name, &atom.data)?;
                        let lv1 = atom.level(sp1.n, sp1.l, sp1.s.round() as usize, sp1.j)?;
                        let lv2 = atom.level(sp2.n, sp2.l, sp2.s.round() as usize, sp2.j)?;
                        let lbl1 = lv1.display_label();
                        let lbl2 = lv2.display_label();
                        let low_levels = atom.data.mqdt.as_ref().map(|m| &m.low_n_levels_cm);
                        if intensity_w_cm2.is_some()
                            && sp1.l.abs_diff(sp2.l) == 1
                            && low_levels
                                .is_some_and(|m| m.contains_key(&lbl1) && m.contains_key(&lbl2))
                        {
                            bail!(
                                "Low-lying divalent DEA-EOM-CCSD E1 drive for {} {lbl1} <-> {lbl2} requires native CLI: run `fugu pulse {} {lbl1} {lbl2} --intensity ...` (or supply explicit omega_mhz).",
                                atom.data.species,
                                atom.data.species
                            );
                        }
                        if include_decay
                            && gamma_decay_us_inv.is_none()
                            && low_levels.is_some_and(|m| m.contains_key(&lbl2))
                        {
                            bail!(
                                "Low-lying divalent decay for {} {lbl2} requires native CLI: run `fugu pulse {} {lo_name} {lbl2} --decay` (or supply explicit gamma_decay_us_inv).",
                                atom.data.species,
                                atom.data.species
                            );
                        }
                    }
                    let out = simulate_divalent_pulse(atom, &spec)?;
                    Ok(json!({
                        "ok": true,
                        "kind": "divalent",
                        "outcome": out,
                        "result": out.result,
                    }))
                })
            }
        }
    }
}

/// Evaluate a JSON request string and return a JSON response string.
pub fn eval_json(input: &str) -> String {
    let res = match serde_json::from_str::<Request>(input) {
        Ok(req) => dispatch(req),
        Err(e) => Err(anyhow::anyhow!("invalid request JSON: {e}")),
    };
    match res {
        Ok(val) => serde_json::to_string(&val)
            .unwrap_or_else(|e| format!("{{\"ok\":false,\"error\":\"{e}\"}}")),
        Err(e) => serde_json::to_string(&json!({ "ok": false, "error": e.to_string() }))
            .unwrap_or_else(|_| "{\"ok\":false,\"error\":\"serialization failure\"}".to_string()),
    }
}

/// Allocate `len` bytes in WASM linear memory for writing a UTF-8 JSON request.
#[no_mangle]
pub extern "C" fn fugu_alloc(len: usize) -> *mut u8 {
    let boxed: Box<[u8]> = vec![0u8; len].into_boxed_slice();
    Box::into_raw(boxed) as *mut u8
}

/// Free a buffer previously allocated by [`fugu_alloc`].
///
/// # Safety
/// `ptr` must have been returned by `fugu_alloc(len)` and not freed previously.
#[no_mangle]
pub unsafe extern "C" fn fugu_dealloc(ptr: *mut u8, len: usize) {
    if !ptr.is_null() {
        let slice_ptr = std::ptr::slice_from_raw_parts_mut(ptr, len);
        drop(Box::from_raw(slice_ptr));
    }
}

/// Evaluate a UTF-8 JSON request stored at `(ptr, len)`.
/// Returns the byte length of the UTF-8 JSON response, readable via [`fugu_result_ptr`].
///
/// # Safety
/// `(ptr, len)` must point to a valid byte buffer of length `len`.
#[no_mangle]
pub unsafe extern "C" fn fugu_eval(ptr: *const u8, len: usize) -> usize {
    let slice =
        if ptr.is_null() || len == 0 { &[][..] } else { std::slice::from_raw_parts(ptr, len) };
    let out = match std::str::from_utf8(slice) {
        Ok(s) => eval_json(s),
        Err(e) => serde_json::to_string(&json!({ "ok": false, "error": format!("utf8: {e}") }))
            .unwrap_or_default(),
    };
    LAST_OUTPUT.with(|cell| {
        let mut buf = cell.borrow_mut();
        buf.clear();
        buf.extend_from_slice(out.as_bytes());
        buf.len()
    })
}

/// Return pointer to the UTF-8 JSON response produced by the most recent [`fugu_eval`] call.
#[no_mangle]
pub extern "C" fn fugu_result_ptr() -> *const u8 {
    LAST_OUTPUT.with(|cell| cell.borrow().as_ptr())
}

#[cfg(test)]
#[path = "unit_tests/lib.rs"]
mod tests;
