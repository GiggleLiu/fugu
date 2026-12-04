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

use fugu::uncertainty::{
    alkali_e1_rel_unc, alkali_level_unc, alkali_pair_unc, divalent_level_unc,
    divalent_lifetime_unc, divalent_pair_ext_unc, divalent_rabi_unc, lifetime_unc,
    polarizability_unc, rabi_unc,
};
use fugu::{
    compute_breit_rabi, compute_hyperfine_tweezer_coherence, compute_lifetime,
    compute_pair_interaction_ext, compute_raman_gate, compute_two_photon_rabi, list_atoms,
    load_atom, AlkaliAtom, DivalentAtom, DivalentPairConfig, PairConfig,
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
#[serde(tag = "op", rename_all = "snake_case")]
#[allow(clippy::large_enum_variant)]
enum Request {
    ListAtoms,
    LoadCore {
        species: String,
        core_json: String,
    },
    Pol {
        species: String,
        wavelength_nm: f64,
    },
    Coherence {
        species: String,
        wavelength_nm: f64,
        trap_depth_mk: f64,
        #[serde(default)]
        temp_uk: Option<f64>,
        #[serde(default)]
        b_field_g: Option<f64>,
        #[serde(default)]
        delta_b_mg: Option<f64>,
        #[serde(default)]
        delta_lambda_pm: Option<f64>,
    },
    BreitRabi {
        species: String,
        b_min: f64,
        b_max: f64,
        steps: usize,
    },
    RamanGate {
        species: String,
        detuning_ghz: f64,
        power_mw: f64,
        waist_um: f64,
    },
    RydbergState {
        species: String,
        n: usize,
        #[serde(default)]
        l: usize,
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
        #[serde(default)]
        surface_z_um: Option<f64>,
        #[serde(default)]
        surface_material: Option<String>,
    },
    TwoPhoton {
        species: String,
        n: usize,
        #[serde(default = "default_detuning_mhz")]
        detuning_mhz: f64,
        #[serde(default = "default_p1")]
        p1_mw: f64,
        #[serde(default = "default_waist")]
        w1_um: f64,
        #[serde(default = "default_p2")]
        p2_mw: f64,
        #[serde(default = "default_waist")]
        w2_um: f64,
    },
    Molecule {
        species: String,
        n: usize,
        #[serde(default)]
        l: usize,
        #[serde(default)]
        s: usize,
        #[serde(default = "default_j")]
        j: f64,
        #[serde(default)]
        perturber: Option<String>,
        #[serde(default)]
        a_s0_au: Option<f64>,
        #[serde(default = "default_true")]
        include_p_wave: bool,
        #[serde(default = "default_mol_steps")]
        steps: usize,
        #[serde(default = "default_true")]
        use_greens_function: bool,
    },
    Surface {
        species: String,
        #[serde(default = "default_surface_material")]
        material: String,
        #[serde(default)]
        is_3p0: bool,
        #[serde(default = "default_z_min")]
        z_min_um: f64,
        #[serde(default = "default_z_max")]
        z_max_um: f64,
        #[serde(default = "default_surface_steps")]
        steps: usize,
    },
}

fn default_surface_material() -> String {
    "silica".to_string()
}
fn default_z_min() -> f64 {
    0.05
}
fn default_z_max() -> f64 {
    10.0
}
fn default_surface_steps() -> usize {
    25
}

fn default_true() -> bool {
    true
}
fn default_mol_steps() -> usize {
    120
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
fn default_detuning_mhz() -> f64 {
    500.0
}
fn default_p1() -> f64 {
    5.0
}
fn default_p2() -> f64 {
    50.0
}
fn default_waist() -> f64 {
    20.0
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
        Request::Pol { species, wavelength_nm } => {
            let data = load_atom(&species)?;
            if data.is_one_valence() {
                with_alkali(&species, |atom| {
                    let n_s = atom.data.n_base(0);
                    let res = atom.polarizability(n_s, 0, 0.5, None, wavelength_nm);
                    let unc = polarizability_unc(n_s, &res);
                    Ok(json!({
                        "ok": true,
                        "kind": "alkali",
                        "result": res,
                        "uncertainty": unc,
                    }))
                })
            } else {
                with_divalent(&species, |atom| {
                    let (a1, a3) = atom.dynamic_polarizability_clock_au(wavelength_nm)?;
                    Ok(json!({
                        "ok": true,
                        "kind": "divalent",
                        "result": {
                            "species": atom.data.species,
                            "wavelength_nm": wavelength_nm,
                            "alpha_scalar_au": a1,
                            "alpha_3p0_au": a3,
                        },
                        "uncertainty": {
                            "alpha_scalar_au_unc": a1.abs() * 0.015,
                            "rel_unc": 0.015,
                            "basis": "Safronova 2013 / Beloy 2012 tabulated CI+all-order dipole sums (1.5%)",
                        },
                    }))
                })
            }
        }
        Request::Coherence {
            species,
            wavelength_nm,
            trap_depth_mk,
            temp_uk,
            b_field_g,
            delta_b_mg,
            delta_lambda_pm,
        } => {
            let data = load_atom(&species)?;
            if data.is_one_valence() {
                with_alkali(&species, |atom| {
                    let n_s = atom.data.n_base(0);
                    let n_p = atom.data.n_base(1);
                    let (d_rel, d_basis) = alkali_e1_rel_unc(atom, n_s, 0, n_p, 1);
                    let res = compute_hyperfine_tweezer_coherence(
                        atom,
                        wavelength_nm,
                        trap_depth_mk,
                        temp_uk,
                        b_field_g,
                        delta_b_mg,
                    )?;
                    Ok(json!({
                        "ok": true,
                        "kind": "alkali",
                        "result": res,
                        "uncertainty": {
                            "t1_raman_rel_unc": 4.0 * d_rel,
                            "eta_rel_unc": 0.015,
                            "beta_zeeman_rel_unc": 0.001,
                            "basis": format!("Kramers-Heisenberg 4x E1 propagation from {d_basis} + 1.5% diff-shift balance + exact Breit-Rabi (0.1%)"),
                        },
                    }))
                })
            } else {
                with_divalent(&species, |atom| {
                    let res = atom.compute_clock_tweezer_coherence(
                        wavelength_nm,
                        trap_depth_mk,
                        delta_lambda_pm.or(Some(1.0)),
                        b_field_g,
                    )?;
                    Ok(json!({
                        "ok": true,
                        "kind": "divalent",
                        "result": res,
                        "uncertainty": {
                            "magic_slope_rel_unc": 0.04,
                            "t1_raman_rel_unc": 0.08,
                            "zeeman_rel_unc": 0.01,
                            "basis": "Safronova 2013 / Beloy 2012 dipole sums (4% magic slope, 8% 3P0 Raman T1) + Boyd 2007 Zeeman (1%)",
                        },
                    }))
                })
            }
        }
        Request::BreitRabi { species, b_min, b_max, steps } => with_alkali(&species, |atom| {
            let res = compute_breit_rabi(atom, b_min, b_max, steps.clamp(2, 101))?;
            Ok(json!({
                "ok": true,
                "result": res,
                "uncertainty": {
                    "clock_shift_rel_unc": 0.001,
                    "basis": "exact analytic Breit-Rabi formula (< 0.1%)",
                },
            }))
        }),
        Request::RamanGate { species, detuning_ghz, power_mw, waist_um } => {
            with_alkali(&species, |atom| {
                let n_s = atom.data.n_base(0);
                let n_p = atom.data.n_base(1);
                let (d_rel, d_basis) = alkali_e1_rel_unc(atom, n_s, 0, n_p, 1);
                let res = compute_raman_gate(atom, detuning_ghz, power_mw, waist_um)?;
                Ok(json!({
                    "ok": true,
                    "result": res,
                    "uncertainty": {
                        "omega_rabi_rel_unc": 2.0 * d_rel,
                        "scatter_rel_unc": 4.0 * d_rel,
                        "basis": format!("2x E1 propagation on Omega_R and 4x E1 propagation on Raman scatter from {d_basis}"),
                    },
                }))
            })
        }
        Request::RydbergState { species, n, l, j, temp_k } => {
            let data = load_atom(&species)?;
            if data.is_one_valence() {
                with_alkali(&species, |atom| {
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
                    let lv = atom.level(n, 0, 0, 0.0)?;
                    let lf = atom.compute_lifetime(n, 0, 1, 1.0, temp_k)?;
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
            surface_z_um,
            surface_material,
        } => {
            let data = load_atom(&species)?;
            let n_steps = steps.clamp(2, 25);
            let order = multipole_order.clamp(3, 5);
            let e_v3 = e_vec_v_cm.unwrap_or([0.0, 0.0, e_field_v_cm]);
            let b_v3 = b_vec_gauss.unwrap_or([0.0, 0.0, b_field_gauss]);
            let surf_geom = if let Some(z_um) = surface_z_um {
                let mat =
                    fugu::SurfaceMaterial::parse(surface_material.as_deref().unwrap_or("pec"))?;
                Some(fugu::PlanarSurfaceGeometry::horizontal(z_um, mat.beta_static()))
            } else {
                None
            };
            let geom = fugu::FieldGeometry3D {
                e_vec_v_cm: e_v3,
                b_vec_gauss: b_v3,
                theta_deg,
                phi_deg,
                quantization_axis: None,
                surface: surf_geom,
            };
            let sp2_name = species2.as_deref().unwrap_or(&species);
            let is_hetero = sp2_name != species || n2.is_some() || l2.is_some();
            let is_non_collinear =
                !geom.is_collinear_fields() || phi_deg.abs() > 1.0e-12 || surf_geom.is_some();
            if is_hetero || is_non_collinear {
                let data2 = load_atom(sp2_name)?;
                let need_d2 = order >= 4 || geom.b_mag_gauss() > 1.0e-12 || surf_geom.is_some();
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
        Request::TwoPhoton { species, n, detuning_mhz, p1_mw, w1_um, p2_mw, w2_um } => {
            let data = load_atom(&species)?;
            if data.is_one_valence() {
                with_alkali(&species, |atom| {
                    let n_s = atom.data.n_base(0);
                    let n_p_inter = atom.data.n_base(1) + 1;
                    let res = compute_two_photon_rabi(
                        atom,
                        (n_s, 0, 0.5),
                        (n_p_inter, 1, 1.5),
                        (n, 0, 0.5),
                        detuning_mhz,
                        p1_mw,
                        w1_um,
                        p2_mw,
                        w2_um,
                    );
                    let unc = rabi_unc(atom, (n_s, 0), (n_p_inter, 1), (n, 0), &res);
                    Ok(json!({
                        "ok": true,
                        "kind": "alkali",
                        "result": res,
                        "uncertainty": unc,
                    }))
                })
            } else {
                with_divalent(&species, |atom| {
                    let ng = atom.ground_n();
                    let res = atom.compute_two_photon_rabi(
                        (ng, 0, 0, 0.0),
                        (ng, 1, 1, 1.0),
                        (n, 0, 1, 1.0),
                        detuning_mhz,
                        p1_mw,
                        w1_um,
                        p2_mw,
                        w2_um,
                    )?;
                    let unc = divalent_rabi_unc(&res);
                    Ok(json!({
                        "ok": true,
                        "kind": "divalent",
                        "result": res,
                        "uncertainty": unc,
                    }))
                })
            }
        }
        Request::Molecule {
            species,
            n,
            l,
            s,
            j,
            perturber,
            a_s0_au,
            include_p_wave,
            steps,
            use_greens_function,
        } => {
            let data = load_atom(&species)?;
            let pert_name = perturber.as_deref().unwrap_or(&data.species);
            let pert_data = load_atom(pert_name)?;
            let mut scatt = fugu::ScatteringParams::for_species(pert_name)?;
            if let Some(a0) = a_s0_au {
                scatt.a_s0_au = a0;
            }
            let mut cfg = fugu::MoleculeConfig::new(scatt);
            cfg.include_p_wave = include_p_wave;
            cfg.steps = steps.clamp(40, 240);
            cfg.use_greens_function = use_greens_function;
            let res = if data.is_one_valence() {
                with_alkali(&species, |atom| {
                    fugu::compute_alkali_rydberg_molecule(
                        atom,
                        (n, l, j),
                        pert_data.mass_amu.value,
                        &cfg,
                    )
                })?
            } else {
                with_divalent(&species, |atom| {
                    let jd = if l == 0 && s == 0 { 0.0 } else { j.round() };
                    fugu::compute_divalent_rydberg_molecule(
                        atom,
                        (n, l, s.min(1), jd),
                        pert_data.mass_amu.value,
                        &cfg,
                    )
                })?
            };
            Ok(json!({
                "ok": true,
                "kind": "molecule",
                "result": res,
            }))
        }
        Request::Surface { species, material, is_3p0, z_min_um, z_max_um, steps } => {
            let data = load_atom(&species)?;
            let mat = fugu::SurfaceMaterial::parse(&material)?;
            let res = if data.is_one_valence() {
                with_alkali(&species, |atom| {
                    fugu::compute_alkali_ground_surface_cp(atom, mat, z_min_um, z_max_um, steps)
                })?
            } else {
                with_divalent(&species, |atom| {
                    fugu::compute_divalent_clock_surface_cp(
                        atom, is_3p0, mat, z_min_um, z_max_um, steps,
                    )
                })?
            };
            Ok(json!({
                "ok": true,
                "kind": "surface",
                "result": res,
            }))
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
mod tests {
    use super::*;

    #[test]
    fn wasm_rpc_handles_alkali_and_divalent_live_queries() {
        let pol: Value = serde_json::from_str(&eval_json(
            r#"{"op":"pol","species":"87Rb","wavelength_nm":1064.0}"#,
        ))
        .unwrap();
        assert_eq!(pol["ok"], true);
        assert!(pol["result"]["alpha_scalar_au"].as_f64().unwrap() > 600.0);
        assert!(pol["uncertainty"]["alpha_scalar_au_unc"].as_f64().unwrap() > 0.0);

        let coh_rb: Value = serde_json::from_str(&eval_json(
            r#"{"op":"coherence","species":"87Rb","wavelength_nm":1064.0,"trap_depth_mk":1.0,"temp_uk":20.0,"b_field_g":3.0,"delta_b_mg":1.0}"#,
        ))
        .unwrap();
        assert_eq!(coh_rb["ok"], true);
        assert!(coh_rb["result"]["t1_raman_hyperfine_s"].as_f64().unwrap() > 100.0);

        let coh_sr: Value = serde_json::from_str(&eval_json(
            r#"{"op":"coherence","species":"87Sr","wavelength_nm":813.423,"trap_depth_mk":1.0,"b_field_g":1.0}"#,
        ))
        .unwrap();
        assert_eq!(coh_sr["ok"], true);
        assert!(coh_sr["result"]["t1_clock_3p0_raman_s"].as_f64().unwrap() > 0.001);

        let pair: Value = serde_json::from_str(&eval_json(
            r#"{"op":"pair","species":"87Rb","n":70,"l":0,"j":0.5,"r_min":4.0,"r_max":10.0,"steps":5,"omega_mhz":2.0}"#,
        ))
        .unwrap();
        assert_eq!(pair["ok"], true);
        assert!(pair["result"]["c6_ghz_um6"].as_f64().unwrap() > 800.0);

        let het: Value = serde_json::from_str(&eval_json(
            r#"{"op":"pair","species":"88Sr","n":60,"l":0,"s":0,"j":0.0,"species2":"174Yb","n2":60,"l2":0,"s2":0,"j2":0.0,"r_min":3.5,"r_max":8.0,"steps":4}"#,
        ))
        .unwrap();
        assert_eq!(het["ok"], true);
        assert_eq!(het["result"]["species2"], "174Yb");
        assert!(het["result"]["c6_ghz_um6"].as_f64().unwrap().abs() > 1.0);

        let mol: Value = serde_json::from_str(&eval_json(
            r#"{"op":"molecule","species":"88Sr","n":30,"l":0,"s":1,"j":1.0,"steps":80}"#,
        ))
        .unwrap();
        assert_eq!(mol["ok"], true);
        assert!(mol["result"]["trilobite_max_dipole_debye"].as_f64().unwrap() > 400.0);

        let surf: Value = serde_json::from_str(&eval_json(
            r#"{"op":"surface","species":"87Rb","material":"silica","z_min_um":0.05,"z_max_um":5.0,"steps":10}"#,
        ))
        .unwrap();
        assert_eq!(surf["ok"], true);
        assert!(surf["result"]["c3_khz_um3"].as_f64().unwrap() > 0.7);
    }
}
