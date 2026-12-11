//! Two-atom Rydberg interaction engine: asymptotic van der Waals `C6`, first-order quadrupole `C5`,
//! dipole-quadrupole `C8`, resonant dipole-dipole `C3`, blockade radius `R_b`, dominant Forster
//! resonances with electric-field tuning `E_res`, heteronuclear pairs, external `(E, B)` fields,
//! and non-perturbative pair potential curves `V(R, theta)`.

use std::collections::{BTreeMap, HashMap};
use std::f64::consts::PI;

use crate::Method;
use colmat::{Mat, Scale};
use serde::{Deserialize, Serialize};

use crate::alkali::{compute_ground_c6_au, AlkaliAtom};
use crate::angular::{angular_ck_me, angular_e1_me, angular_e2_me, multipole_angular_weight};
use crate::constants::{
    l_letter, A0_UM, C3_AU_TO_GHZ_UM3, C5_AU_TO_GHZ_UM5, C6_AU_TO_GHZ_UM6, C8_AU_TO_GHZ_UM8,
    HA_TO_MHZ,
};
use crate::fields::single_atom_dressed_energy_au;
use crate::numerov::{radial_e1_rydberg_znet, RydbergRadialCache};

/// Dominant pair-coupling Forster channel contributing to `C6`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ForsterChannel {
    pub state_a: String,
    pub state_b: String,
    pub defect_mhz: f64,
    pub c3_ghz_um3: f64,
    pub c6_contrib_ghz_um6: f64,
}

/// One candidate channel returned by the `fugu forster` resonance scanner.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ForsterCandidate {
    #[serde(default, rename = "method")]
    pub methods: Vec<Method>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub field_methods: BTreeMap<String, Vec<Method>>,
    pub state_a: String,
    pub state_b: String,
    pub m_a: f64,
    pub m_b: f64,
    pub defect_zero_field_mhz: f64,
    pub c3_ghz_um3: f64,
    pub c6_contrib_ghz_um6: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub e_res_v_cm: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub e_res_mv_cm: Option<f64>,
}

/// Complete Forster resonance scan result for a homonuclear or heteronuclear pair.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ForsterScanResult {
    pub species1: String,
    pub state1: String,
    pub mj1: f64,
    pub species2: String,
    pub state2: String,
    pub mj2: f64,
    pub theta_deg: f64,
    pub max_defect_mhz: f64,
    pub candidates: Vec<ForsterCandidate>,
}

fn default_open_fraction() -> f64 {
    1.0
}

/// One dressed pair eigenstate at a given interatomic separation `R` for short-range
/// "spaghetti" spectra and blockade-violation diagnostics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DressedPairState {
    pub energy_shift_mhz: f64,
    pub target_overlap_sq: f64,
    /// Expectation value of the product open-channel probability `P_open(A) * P_open(B)`.
    /// Values `< 1.0` quantify short-range closed-channel perturber leakage.
    #[serde(default = "default_open_fraction")]
    pub open_channel_fraction: f64,
    pub dominant_basis_label: String,
}

/// Collection of near-resonant dressed pair eigenstates at a single separation `R`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairSpectrumPoint {
    pub r_um: f64,
    pub states: Vec<DressedPairState>,
}

/// One distance point on a non-perturbative pair potential curve `V(R, theta)`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairCurvePoint {
    #[serde(default, rename = "method")]
    pub methods: Vec<Method>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub field_methods: BTreeMap<String, Vec<Method>>,
    pub r_um: f64,
    pub energy_shift_mhz: f64,
    pub perturbative_c6_mhz: f64,
    #[serde(default)]
    pub perturbative_total_mhz: f64,
    pub target_overlap_sq: f64,
    pub dominant_admixture: String,
    /// Product open-channel probability `P_open(A) * P_open(B)` of the tracked pair eigenstate.
    #[serde(default = "default_open_fraction")]
    pub open_channel_fraction: f64,
    /// Energy shift (`MHz`, signed) of the non-target dressed pair eigenstate closest to zero detuning.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nearest_intruder_mhz: Option<f64>,
    /// True when `r_um <= le_roy_radius_um` (wavefunction overlap invalidates pure multipole expansion).
    #[serde(default)]
    pub beyond_le_roy: bool,
}

/// Complete two-atom interaction calculation for a homonuclear or heteronuclear pair.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairInteractionResult {
    #[serde(default, rename = "method")]
    pub methods: Vec<Method>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub field_methods: BTreeMap<String, Vec<Method>>,
    pub species: String,
    pub state: String,
    pub mj: f64,
    #[serde(default)]
    pub species2: String,
    #[serde(default)]
    pub state2: String,
    #[serde(default)]
    pub mj2: f64,
    pub theta_deg: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phi_deg: Option<f64>,
    #[serde(default)]
    pub e_field_v_cm: f64,
    #[serde(default)]
    pub b_field_gauss: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub e_vec_v_cm: Option<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub b_vec_gauss: Option<[f64; 3]>,
    #[serde(default)]
    pub multipole_order: usize,
    #[serde(default)]
    pub single_atom_shift_a_mhz: f64,
    #[serde(default)]
    pub single_atom_shift_b_mhz: f64,
    #[serde(default)]
    pub asymptotic_field_shift_mhz: f64,
    #[serde(default)]
    pub c5_ghz_um5: f64,
    pub c6_ghz_um6: f64,
    /// Positive ground-state Casimir-Polder dispersion `C6` in atomic units (`E_h * a_0^6`)
    /// when both atoms are in their ground `S` state at zero field.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub c6_au: Option<f64>,
    #[serde(default)]
    pub c8_ghz_um8: f64,
    /// Forster-channel cancellation indicator `kappa = sum_k |C_{6,k}| / |C_6|`.
    /// Values near `1` indicate clean single-sign dispersion (`70S`); values `>> 1`
    /// (e.g., `53D3/2`) flag severe opposite-sign channel cancellation that amplifies
    /// quantum-defect, radial-integral, cutoff, and stray-field sensitivities.
    #[serde(default)]
    pub forster_cancellation_factor: f64,
    pub blockade_radius_um: f64,
    /// Le Roy radius `R_LR = 2 * (sqrt(<r_A^2>) + sqrt(<r_B^2>))` in `um`.
    /// Multipole expansion breaks down for `R <= R_LR`.
    #[serde(default)]
    pub le_roy_radius_um: f64,
    pub omega_mhz: f64,
    pub basis_size: usize,
    pub top_forster_channels: Vec<ForsterChannel>,
    pub curve: Vec<PairCurvePoint>,
    /// Nearby dressed pair eigenstates vs `R` ("Rydberg spaghetti" / blockade-violation map).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub spaghetti_spectrum: Vec<PairSpectrumPoint>,
    /// Diagnostic warnings for short-range breakdown (Le Roy overlap, blockade intruders, perturber leakage).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub short_range_warnings: Vec<String>,
    /// Second-order discarded-space (`Q = candidates \ P`) basis-truncation estimate on `|C6|` (`GHz * um^6`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub truncation_est_c6_ghz_um6: Option<f64>,
    /// Relative second-order discarded-space basis-truncation estimate `|delta C6_Q| / |C6|`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub truncation_est_rel: Option<f64>,
}

pub(crate) fn pair_field_methods(perturbative: &[Method]) -> BTreeMap<String, Vec<Method>> {
    [
        "c5_ghz_um5",
        "c6_au",
        "c6_ghz_um6",
        "c8_ghz_um8",
        "blockade_radius_um",
        "forster_cancellation_factor",
        "truncation_est_c6_ghz_um6",
        "truncation_est_rel",
    ]
    .into_iter()
    .map(|field| (field.into(), perturbative.to_vec()))
    .collect()
}

pub(crate) fn pair_curve_field_methods(perturbative: &[Method]) -> BTreeMap<String, Vec<Method>> {
    ["perturbative_c6_mhz", "perturbative_total_mhz"]
        .into_iter()
        .map(|field| (field.into(), perturbative.to_vec()))
        .collect()
}

pub(crate) fn forster_field_methods(energy: Vec<Method>) -> BTreeMap<String, Vec<Method>> {
    let field = Method::combine(&energy, &[Method::CoulombRadial, Method::FieldDiagonalisation]);
    [
        ("defect_zero_field_mhz".into(), energy),
        ("e_res_v_cm".into(), field.clone()),
        ("e_res_mv_cm".into(), field),
    ]
    .into()
}

/// Configuration for a generalized two-atom alkali interaction calculation.
pub struct PairConfig<'a> {
    pub atom1: &'a AlkaliAtom,
    pub state1: (usize, usize, f64, f64),
    pub atom2: &'a AlkaliAtom,
    pub state2: (usize, usize, f64, f64),
    pub theta_deg: f64,
    pub e_field_v_cm: f64,
    pub b_field_gauss: f64,
    pub multipole_order: usize,
    pub r_min_um: f64,
    pub r_max_um: f64,
    pub steps: usize,
    pub omega_mhz: f64,
    pub dn_cut: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct SingleStateKey {
    n: usize,
    l: usize,
    j2: i32,
    m2: i32,
}

impl SingleStateKey {
    fn new(n: usize, l: usize, j: f64, m: f64) -> Self {
        Self { n, l, j2: (2.0 * j).round() as i32, m2: (2.0 * m).round() as i32 }
    }
    fn j(self) -> f64 {
        0.5 * self.j2 as f64
    }
    fn m(self) -> f64 {
        0.5 * self.m2 as f64
    }
    fn label(self) -> String {
        format!("{}{}{}/2", self.n, l_letter(self.l), self.j2)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct PairBasisKey {
    a: SingleStateKey,
    b: SingleStateKey,
}

#[derive(Debug, Clone)]
struct PairBasisState {
    key: PairBasisKey,
    nu1: f64,
    nu2: f64,
    defect_au: f64,
}

impl PairBasisState {
    fn label(&self) -> String {
        format!("{} + {}", self.key.a.label(), self.key.b.label())
    }
}

fn fmt_state(n: usize, l: usize, j: f64) -> String {
    format!("{}{}{}/2", n, l_letter(l), (2.0 * j).round() as i32)
}

/// Evaluate cached single-atom dressed energy `E(E_z, B_z)` in Hartree atomic units.
fn dressed_energy_cached(
    cache: &mut HashMap<SingleStateKey, f64>,
    atom: &AlkaliAtom,
    key: SingleStateKey,
    e_field_v_cm: f64,
    b_field_gauss: f64,
) -> f64 {
    if let Some(&val) = cache.get(&key) {
        return val;
    }
    let e = if e_field_v_cm.abs() < 1.0e-12 && b_field_gauss.abs() < 1.0e-12 {
        atom.energy_au(key.n, key.l, key.j())
    } else {
        let dn = if e_field_v_cm.abs() >= 1.0e-12 { 2 } else { 1 };
        let l_max = (key.l + 2).max(5);
        single_atom_dressed_energy_au(
            atom,
            key.n,
            key.l,
            key.j(),
            key.m(),
            e_field_v_cm,
            b_field_gauss,
            dn,
            l_max,
        )
    };
    cache.insert(key, e);
    e
}

/// Collect dipole-coupled single-atom states `(n, l, j, nu, rad_e1)` reachable from `(n0, l0, j0)`.
fn collect_e1_candidates(
    atom: &AlkaliAtom,
    n0: usize,
    l0: usize,
    j0: f64,
    nu0: f64,
    dn_cut: usize,
    rad_cache: &mut RydbergRadialCache,
) -> Vec<(usize, usize, f64, f64, f64)> {
    let n_lo = n0.saturating_sub(dn_cut).max(atom.data.n_base(0));
    let n_hi = n0 + dn_cut;
    let mut cands = Vec::new();
    for dl in [-1i32, 1i32] {
        let lp_i = l0 as i32 + dl;
        if lp_i < 0 {
            continue;
        }
        let lp = lp_i as usize;
        let js: Vec<f64> = if lp == 0 { vec![0.5] } else { vec![lp as f64 - 0.5, lp as f64 + 0.5] };
        for jp in js {
            if (jp - j0).abs() > 1.0 + 1.0e-9 {
                continue;
            }
            for np in n_lo.max(atom.data.n_base(lp))..=n_hi {
                let nup = atom.level(np, lp, jp).nu;
                let rad = rad_cache.radial_rk(nu0, l0, nup, lp, 1);
                if rad.abs() > 1.0e-2 {
                    cands.push((np, lp, jp, nup, rad));
                }
            }
        }
    }
    cands
}

/// Collect quadrupole-coupled single-atom states `(n, l, j, nu, rad_e2)` reachable from `(n0, l0, j0)`.
fn collect_e2_candidates(
    atom: &AlkaliAtom,
    n0: usize,
    l0: usize,
    j0: f64,
    nu0: f64,
    dn_cut: usize,
    rad_cache: &mut RydbergRadialCache,
) -> Vec<(usize, usize, f64, f64, f64)> {
    let n_lo = n0.saturating_sub(dn_cut).max(atom.data.n_base(0));
    let n_hi = n0 + dn_cut;
    let mut cands = Vec::new();
    for dl in [-2i32, 0i32, 2i32] {
        let lp_i = l0 as i32 + dl;
        if lp_i < 0 {
            continue;
        }
        let lp = lp_i as usize;
        if l0 + lp < 2 {
            continue; // S -> S quadrupole forbidden
        }
        let js: Vec<f64> = if lp == 0 { vec![0.5] } else { vec![lp as f64 - 0.5, lp as f64 + 0.5] };
        for jp in js {
            if (jp - j0).abs() > 2.0 + 1.0e-9 || (jp + j0) < 2.0 - 1.0e-9 {
                continue;
            }
            for np in n_lo.max(atom.data.n_base(lp))..=n_hi {
                let nup = atom.level(np, lp, jp).nu;
                let rad = rad_cache.radial_rk(nu0, l0, nup, lp, 2);
                if rad.abs() > 1.0 {
                    cands.push((np, lp, jp, nup, rad));
                }
            }
        }
    }
    cands
}

/// Collect octupole-coupled single-atom states `(n, l, j, nu, rad_e3)` reachable from `(n0, l0, j0)`.
fn collect_e3_candidates(
    atom: &AlkaliAtom,
    n0: usize,
    l0: usize,
    j0: f64,
    nu0: f64,
    dn_cut: usize,
    rad_cache: &mut RydbergRadialCache,
) -> Vec<(usize, usize, f64, f64, f64)> {
    let n_lo = n0.saturating_sub(dn_cut).max(atom.data.n_base(0));
    let n_hi = n0 + dn_cut;
    let mut cands = Vec::new();
    for dl in [-3i32, -1i32, 1i32, 3i32] {
        let lp_i = l0 as i32 + dl;
        if lp_i < 0 {
            continue;
        }
        let lp = lp_i as usize;
        if l0 + lp < 3 {
            continue;
        }
        let js: Vec<f64> = if lp == 0 { vec![0.5] } else { vec![lp as f64 - 0.5, lp as f64 + 0.5] };
        for jp in js {
            if (jp - j0).abs() > 3.0 + 1.0e-9 || (jp + j0) < 3.0 - 1.0e-9 {
                continue;
            }
            for np in n_lo.max(atom.data.n_base(lp))..=n_hi {
                let nup = atom.level(np, lp, jp).nu;
                let rad = rad_cache.radial_rk(nu0, l0, nup, lp, 3);
                if rad.abs() > 1.0e2 {
                    cands.push((np, lp, jp, nup, rad));
                }
            }
        }
    }
    cands
}

/// Evaluate exact multipole matrix element `<s1a, s1b | V_{k1, k2}(R=1, theta) | s2a, s2b>` in a.u.
#[allow(clippy::too_many_arguments)]
fn pair_multipole_me(
    s1: &PairBasisState,
    s2: &PairBasisState,
    k1: usize,
    k2: usize,
    theta_rad: f64,
    rad_cache1: &mut RydbergRadialCache,
    rad_cache2: &mut RydbergRadialCache,
) -> f64 {
    let q1 = (s1.key.a.m2 - s2.key.a.m2) / 2;
    let q2 = (s1.key.b.m2 - s2.key.b.m2) / 2;
    if q1.abs() > k1 as i32 || q2.abs() > k2 as i32 {
        return 0.0;
    }
    let w_ang = multipole_angular_weight(k1, k2, q1, q2, theta_rad);
    if w_ang.abs() < 1.0e-12 {
        return 0.0;
    }
    let a1 = angular_ck_me(
        s1.key.a.l,
        s1.key.a.j(),
        s1.key.a.m(),
        s2.key.a.l,
        s2.key.a.j(),
        s2.key.a.m(),
        k1,
        q1,
    );
    if a1.abs() < 1.0e-12 {
        return 0.0;
    }
    let a2 = angular_ck_me(
        s1.key.b.l,
        s1.key.b.j(),
        s1.key.b.m(),
        s2.key.b.l,
        s2.key.b.j(),
        s2.key.b.m(),
        k2,
        q2,
    );
    if a2.abs() < 1.0e-12 {
        return 0.0;
    }

    let r1 = rad_cache1.radial_rk(s1.nu1, s1.key.a.l, s2.nu1, s2.key.a.l, k1);
    let r2 = rad_cache2.radial_rk(s1.nu2, s1.key.b.l, s2.nu2, s2.key.b.l, k2);
    w_ang * a1 * r1 * a2 * r2
}

/// Compute generalized two-atom interaction supporting external `(E, B)` fields, heteronuclear
/// pairs (`atom1 != atom2` or `state1 != state2`), and multipole orders `3` (`R^-3`), `4`
/// (`R^-3 + R^-4` -> `C8`), and `5` (`R^-3 + R^-4 + R^-5` -> `C5 + C6 + C8`).
pub fn compute_pair_interaction_ext(cfg: &PairConfig<'_>) -> PairInteractionResult {
    let (n0a, l0a, j0a, mj0a) = cfg.state1;
    let (n0b, l0b, j0b, mj0b) = cfg.state2;
    let order = cfg.multipole_order.clamp(3, 5);
    let theta_rad = cfg.theta_deg * PI / 180.0;
    let ad1 = cfg.atom1.data.alpha_d_core_au.value;
    let ad2 = cfg.atom2.data.alpha_d_core_au.value;
    let z_net1 = cfg.atom1.data.z_net_f();
    let z_net2 = cfg.atom2.data.z_net_f();

    let lv0a = cfg.atom1.level(n0a, l0a, j0a);
    let lv0b = cfg.atom2.level(n0b, l0b, j0b);
    let (e0a_zero, e0b_zero) = (lv0a.energy_au, lv0b.energy_au);
    let (nu0a, nu0b) = (lv0a.nu, lv0b.nu);

    // Ground-state S+S dispersion: use exact continuum-complete FE-DVR + imaginary-frequency RPA
    // Casimir-Polder quadrature instead of bound-only Rydberg Numerov summation.
    let is_ground_s1 = n0a == cfg.atom1.data.n_base(0) && l0a == 0;
    let is_ground_s2 = n0b == cfg.atom2.data.n_base(0) && l0b == 0;
    if is_ground_s1
        && is_ground_s2
        && cfg.e_field_v_cm.abs() < 1.0e-12
        && cfg.b_field_gauss.abs() < 1.0e-12
    {
        let c6_disp_au = compute_ground_c6_au(cfg.atom1, cfg.atom2);
        let c6_ghz_um6 = -c6_disp_au * C6_AU_TO_GHZ_UM6;
        let omega_ghz = (cfg.omega_mhz * 1.0e-3).max(1.0e-12);
        let blockade_radius_um = (c6_ghz_um6.abs() / omega_ghz).powf(1.0 / 6.0);
        let r2_a = 0.5 * nu0a * nu0a * (5.0 * nu0a * nu0a + 1.0) / (z_net1 * z_net1);
        let r2_b = 0.5 * nu0b * nu0b * (5.0 * nu0b * nu0b + 1.0) / (z_net2 * z_net2);
        let le_roy_radius_um = 2.0 * (r2_a.sqrt() + r2_b.sqrt()) * A0_UM;
        let n_steps = cfg.steps.max(2);
        let mut curve = Vec::with_capacity(n_steps);
        for i in 0..n_steps {
            let frac = i as f64 / (n_steps - 1) as f64;
            let r_um = cfg.r_min_um + frac * (cfg.r_max_um - cfg.r_min_um);
            let e_mhz = c6_ghz_um6 * 1000.0 / r_um.powi(6);
            curve.push(PairCurvePoint {
                methods: vec![Method::CasimirPolder],
                field_methods: Default::default(),
                r_um,
                energy_shift_mhz: e_mhz,
                perturbative_c6_mhz: e_mhz,
                perturbative_total_mhz: e_mhz,
                target_overlap_sq: 1.0,
                dominant_admixture: "continuum Casimir-Polder".to_string(),
                open_channel_fraction: 1.0,
                nearest_intruder_mhz: None,
                beyond_le_roy: r_um <= le_roy_radius_um,
            });
        }
        let mut short_range_warnings = Vec::new();
        if cfg.r_min_um <= le_roy_radius_um {
            short_range_warnings.push(format!(
                "r_min ({:.3} um) <= Le Roy radius R_LR ({:.3} um): electronic overlap invalidates multipole expansion",
                cfg.r_min_um, le_roy_radius_um
            ));
        }
        return PairInteractionResult {
            methods: vec![Method::CasimirPolder],
            field_methods: pair_field_methods(&[Method::CasimirPolder]),
            species: cfg.atom1.data.species.clone(),
            state: fmt_state(n0a, l0a, j0a),
            mj: mj0a,
            species2: cfg.atom2.data.species.clone(),
            state2: fmt_state(n0b, l0b, j0b),
            mj2: mj0b,
            theta_deg: cfg.theta_deg,
            phi_deg: None,
            e_field_v_cm: 0.0,
            b_field_gauss: 0.0,
            e_vec_v_cm: None,
            b_vec_gauss: None,
            multipole_order: order,
            single_atom_shift_a_mhz: 0.0,
            single_atom_shift_b_mhz: 0.0,
            asymptotic_field_shift_mhz: 0.0,
            c5_ghz_um5: 0.0,
            c6_ghz_um6,
            c6_au: Some(c6_disp_au),
            c8_ghz_um8: 0.0,
            forster_cancellation_factor: 1.0,
            blockade_radius_um,
            le_roy_radius_um,
            omega_mhz: cfg.omega_mhz,
            basis_size: cfg.atom1.grid.r.len(),
            top_forster_channels: Vec::new(),
            curve,
            spaghetti_spectrum: Vec::new(),
            short_range_warnings,
            truncation_est_c6_ghz_um6: None,
            truncation_est_rel: None,
        };
    }

    let key0a = SingleStateKey::new(n0a, l0a, j0a, mj0a);
    let key0b = SingleStateKey::new(n0b, l0b, j0b, mj0b);
    let mut e_cache1: HashMap<SingleStateKey, f64> = HashMap::new();
    let mut e_cache2: HashMap<SingleStateKey, f64> = HashMap::new();

    let e0a =
        dressed_energy_cached(&mut e_cache1, cfg.atom1, key0a, cfg.e_field_v_cm, cfg.b_field_gauss);
    let e0b =
        dressed_energy_cached(&mut e_cache2, cfg.atom2, key0b, cfg.e_field_v_cm, cfg.b_field_gauss);
    let shift_a_mhz = (e0a - e0a_zero) * HA_TO_MHZ;
    let shift_b_mhz = (e0b - e0b_zero) * HA_TO_MHZ;
    let asymp_shift_mhz = shift_a_mhz + shift_b_mhz;

    let mut rad_cache_a = RydbergRadialCache::new(ad1, z_net1);
    let mut rad_cache_b = RydbergRadialCache::new(ad2, z_net2);

    let cands1_e1 =
        collect_e1_candidates(cfg.atom1, n0a, l0a, j0a, nu0a, cfg.dn_cut, &mut rad_cache_a);
    let cands2_e1 =
        collect_e1_candidates(cfg.atom2, n0b, l0b, j0b, nu0b, cfg.dn_cut, &mut rad_cache_b);

    let mut c6_methods = Method::combine(&lv0a.methods, &lv0b.methods);
    // 1. Dipole-dipole C6 and top Forster channels
    let mut c6_au = 0.0;
    let mut c6_abs_sum_au = 0.0;
    let mut channel_scores: Vec<(f64, ForsterChannel)> = Vec::new();
    let mut dd_candidates: BTreeMap<PairBasisKey, (f64, PairBasisState, f64)> = BTreeMap::new();

    for &(n1, l1, j1, nu1, r1) in &cands1_e1 {
        for &(n2, l2, j2, nu2, r2) in &cands2_e1 {
            let mut ch_v2 = 0.0;
            let mut ch_c6_au = 0.0;
            let lv1 = cfg.atom1.level(n1, l1, j1);
            let lv2 = cfg.atom2.level(n2, l2, j2);
            let mut rep_defect_au = (lv1.energy_au + lv2.energy_au) - (e0a_zero + e0b_zero);
            let mut best_v2_m = 0.0;

            for q1 in -1i32..=1 {
                let m1 = mj0a + q1 as f64;
                if m1.abs() > j1 + 1.0e-9 {
                    continue;
                }
                let a1 = angular_e1_me(l1, j1, m1, l0a, j0a, mj0a, q1);
                if a1.abs() < 1.0e-12 {
                    continue;
                }
                for q2 in -1i32..=1 {
                    let m2 = mj0b + q2 as f64;
                    if m2.abs() > j2 + 1.0e-9 {
                        continue;
                    }
                    let w_ang = multipole_angular_weight(1, 1, q1, q2, theta_rad);
                    if w_ang.abs() < 1.0e-12 {
                        continue;
                    }
                    let a2 = angular_e1_me(l2, j2, m2, l0b, j0b, mj0b, q2);
                    if a2.abs() < 1.0e-12 {
                        continue;
                    }
                    let v_dd = w_ang * a1 * r1 * a2 * r2;
                    let v2 = v_dd * v_dd;
                    if v2 < 1.0e-20 {
                        continue;
                    }
                    let k1_s = SingleStateKey::new(n1, l1, j1, m1);
                    let k2_s = SingleStateKey::new(n2, l2, j2, m2);
                    let e1 = dressed_energy_cached(
                        &mut e_cache1,
                        cfg.atom1,
                        k1_s,
                        cfg.e_field_v_cm,
                        cfg.b_field_gauss,
                    );
                    let e2 = dressed_energy_cached(
                        &mut e_cache2,
                        cfg.atom2,
                        k2_s,
                        cfg.e_field_v_cm,
                        cfg.b_field_gauss,
                    );
                    let defect_au = (e1 + e2) - (e0a + e0b);
                    ch_v2 += v2;
                    if defect_au.abs() >= 1.0e-11 {
                        ch_c6_au += -v2 / defect_au;
                    }
                    if v2 > best_v2_m {
                        best_v2_m = v2;
                        rep_defect_au = defect_au;
                    }

                    let pk = PairBasisKey { a: k1_s, b: k2_s };
                    if pk.a == key0a && pk.b == key0b {
                        continue;
                    }
                    let weight = v2 / defect_au.abs().max(1.0e-10);
                    dd_candidates.entry(pk).or_insert((
                        weight,
                        PairBasisState { key: pk, nu1, nu2, defect_au },
                        v_dd,
                    ));
                }
            }

            if ch_v2 > 1.0e-20 {
                Method::extend(&mut c6_methods, lv1.methods);
                Method::extend(&mut c6_methods, lv2.methods);
                c6_au += ch_c6_au;
                c6_abs_sum_au += ch_c6_au.abs();
                channel_scores.push((
                    ch_c6_au.abs(),
                    ForsterChannel {
                        state_a: fmt_state(n1, l1, j1),
                        state_b: fmt_state(n2, l2, j2),
                        defect_mhz: rep_defect_au * HA_TO_MHZ,
                        c3_ghz_um3: ch_v2.sqrt() * C3_AU_TO_GHZ_UM3,
                        c6_contrib_ghz_um6: ch_c6_au * C6_AU_TO_GHZ_UM6,
                    },
                ));
            }
        }
    }

    if cfg.e_field_v_cm.abs() >= 1.0e-12 || cfg.b_field_gauss.abs() >= 1.0e-12 {
        Method::extend(&mut c6_methods, [Method::FieldDiagonalisation]);
    }
    Method::extend(&mut c6_methods, [Method::CoulombRadial, Method::PerturbativePair]);
    let mut diagonalisation_methods = c6_methods.clone();
    Method::extend(&mut diagonalisation_methods, [Method::PairDiagonalisation]);

    // 2. Higher multipoles: dipole-quadrupole C8 (order >= 4), plus quadrupole-quadrupole (2,2)
    //    and dipole-octupole (1,3)/(3,1) at R^-5 (order >= 5).
    let mut c5_au = 0.0;
    let mut c8_au = 0.0;
    let mut dq_candidates: BTreeMap<PairBasisKey, (f64, PairBasisState, f64)> = BTreeMap::new();
    let mut r5_candidates: BTreeMap<PairBasisKey, (f64, PairBasisState)> = BTreeMap::new();
    let mut do_amp_by_key: BTreeMap<PairBasisKey, f64> = BTreeMap::new();
    let mut near_candidates: BTreeMap<PairBasisKey, (f64, PairBasisState)> = BTreeMap::new();

    if order >= 4 {
        let cands1_e2 = collect_e2_candidates(
            cfg.atom1,
            n0a,
            l0a,
            j0a,
            nu0a,
            cfg.dn_cut.min(4),
            &mut rad_cache_a,
        );
        let cands2_e2 = collect_e2_candidates(
            cfg.atom2,
            n0b,
            l0b,
            j0b,
            nu0b,
            cfg.dn_cut.min(4),
            &mut rad_cache_b,
        );

        // First-order diagonal quadrupole-quadrupole C5 for j >= 1
        if order >= 5 {
            let a2_a = angular_e2_me(l0a, j0a, mj0a, l0a, j0a, mj0a, 0);
            let a2_b = angular_e2_me(l0b, j0b, mj0b, l0b, j0b, mj0b, 0);
            if a2_a.abs() > 1.0e-12 && a2_b.abs() > 1.0e-12 {
                let r2_a = rad_cache_a.radial_rk(nu0a, l0a, nu0a, l0a, 2);
                let r2_b = rad_cache_b.radial_rk(nu0b, l0b, nu0b, l0b, 2);
                let w22 = multipole_angular_weight(2, 2, 0, 0, theta_rad);
                c5_au = w22 * a2_a * r2_a * a2_b * r2_b;
            }
        }

        // Helper to accumulate dipole-quadrupole (1,2)/(2,1) couplings into C8 + `dq_candidates`,
        // and R^-5 couplings (2,2)/(1,3)/(3,1) into `r5_candidates` + signed dipole-octupole
        // amplitude map `do_amp_by_key` for the exact R^-8 (1,1)*(1,3+3,1) interference term.
        let mut add_mp = |k1: usize,
                          k2: usize,
                          accum_c8: bool,
                          list1: &[(usize, usize, f64, f64, f64)],
                          list2: &[(usize, usize, f64, f64, f64)]| {
            let q1_lim = k1 as i32;
            let q2_lim = k2 as i32;
            let is_do = (k1 == 1 && k2 == 3) || (k1 == 3 && k2 == 1);
            for &(n1, l1, j1, nu1, r1) in list1 {
                for &(n2, l2, j2, nu2, r2) in list2 {
                    for q1 in -q1_lim..=q1_lim {
                        let m1 = mj0a + q1 as f64;
                        if m1.abs() > j1 + 1.0e-9 {
                            continue;
                        }
                        let a1 = angular_ck_me(l1, j1, m1, l0a, j0a, mj0a, k1, q1);
                        if a1.abs() < 1.0e-12 {
                            continue;
                        }
                        for q2 in -q2_lim..=q2_lim {
                            let m2 = mj0b + q2 as f64;
                            if m2.abs() > j2 + 1.0e-9 {
                                continue;
                            }
                            let w_ang = multipole_angular_weight(k1, k2, q1, q2, theta_rad);
                            if w_ang.abs() < 1.0e-12 {
                                continue;
                            }
                            let a2 = angular_ck_me(l2, j2, m2, l0b, j0b, mj0b, k2, q2);
                            if a2.abs() < 1.0e-12 {
                                continue;
                            }
                            let v_mp = w_ang * a1 * r1 * a2 * r2;
                            let v2 = v_mp * v_mp;
                            if v2 < 1.0e-16 {
                                continue;
                            }
                            let k1_s = SingleStateKey::new(n1, l1, j1, m1);
                            let k2_s = SingleStateKey::new(n2, l2, j2, m2);
                            let pk = PairBasisKey { a: k1_s, b: k2_s };
                            if pk.a == key0a && pk.b == key0b {
                                continue;
                            }
                            let e1 = dressed_energy_cached(
                                &mut e_cache1,
                                cfg.atom1,
                                k1_s,
                                cfg.e_field_v_cm,
                                cfg.b_field_gauss,
                            );
                            let e2 = dressed_energy_cached(
                                &mut e_cache2,
                                cfg.atom2,
                                k2_s,
                                cfg.e_field_v_cm,
                                cfg.b_field_gauss,
                            );
                            let defect_au = (e1 + e2) - (e0a + e0b);
                            let weight = v2 / defect_au.abs().max(1.0e-10);
                            if accum_c8 {
                                let c8_term =
                                    if defect_au.abs() >= 1.0e-12 { -v2 / defect_au } else { 0.0 };
                                c8_au += c8_term;
                                dq_candidates
                                    .entry(pk)
                                    .and_modify(|e| {
                                        e.0 += weight;
                                        e.2 += c8_term;
                                    })
                                    .or_insert((
                                        weight,
                                        PairBasisState { key: pk, nu1, nu2, defect_au },
                                        c8_term,
                                    ));
                            } else {
                                if is_do {
                                    *do_amp_by_key.entry(pk).or_insert(0.0) += v_mp;
                                }
                                r5_candidates
                                    .entry(pk)
                                    .and_modify(|e| {
                                        e.0 += weight;
                                    })
                                    .or_insert((
                                        weight,
                                        PairBasisState { key: pk, nu1, nu2, defect_au },
                                    ));
                            }
                        }
                    }
                }
            }
        };

        add_mp(1, 2, true, &cands1_e1, &cands2_e2);
        add_mp(2, 1, true, &cands1_e2, &cands2_e1);
        if order >= 5 {
            add_mp(2, 2, false, &cands1_e2, &cands2_e2);
            let cands1_e3 = collect_e3_candidates(
                cfg.atom1,
                n0a,
                l0a,
                j0a,
                nu0a,
                cfg.dn_cut.min(4),
                &mut rad_cache_a,
            );
            let cands2_e3 = collect_e3_candidates(
                cfg.atom2,
                n0b,
                l0b,
                j0b,
                nu0b,
                cfg.dn_cut.min(4),
                &mut rad_cache_b,
            );
            add_mp(1, 3, false, &cands1_e1, &cands2_e3);
            add_mp(3, 1, false, &cands1_e3, &cands2_e1);
            // Include the exact R^-8 dipole-dipole / dipole-octupole cross-term
            // C8^(dd-do) = -sum_{m != 0} 2 * V_{1,1}(0,m) * (V_{1,3}(0,m) + V_{3,1}(0,m)) / dE_m.
            for (pk, &v_do) in &do_amp_by_key {
                if let Some((_, ps, v_dd)) = dd_candidates.get(pk) {
                    if ps.defect_au.abs() >= 1.0e-11 {
                        c8_au += -2.0 * v_dd * v_do / ps.defect_au;
                    }
                }
            }

            // Add a balanced near-resonant single-atom product manifold (including fine-structure
            // partners like 53D5/2 + 53D3/2 AND their own dipole-coupled F7/2/P3/2/G channels)
            // in its own dedicated pool so R^-4 dq weights never evict 2-step dd/qq partners.
            let conserve_m = theta_rad.sin().abs() < 1.0e-9;
            let m_tot2 = key0a.m2 + key0b.m2;
            let collect_near =
                |atom: &AlkaliAtom, n0: usize, l0: usize| -> Vec<(SingleStateKey, f64)> {
                    let n_lo = n0.saturating_sub(3).max(atom.data.n_base(0));
                    let n_hi = n0 + 3;
                    let l_hi = (l0 + 2).min(5);
                    let mut out = Vec::new();
                    for l in 0..=l_hi {
                        let js: Vec<f64> =
                            if l == 0 { vec![0.5] } else { vec![l as f64 - 0.5, l as f64 + 0.5] };
                        for j in js {
                            let j2 = (2.0 * j).round() as i32;
                            for n in n_lo.max(atom.data.n_base(l))..=n_hi {
                                let nu = atom.level(n, l, j).nu;
                                let mut m2 = -j2;
                                while m2 <= j2 {
                                    out.push((SingleStateKey { n, l, j2, m2 }, nu));
                                    m2 += 2;
                                }
                            }
                        }
                    }
                    out
                };
            let s1_near = collect_near(cfg.atom1, n0a, l0a);
            let s2_near = collect_near(cfg.atom2, n0b, l0b);
            // Cutoff 8 GHz captures all near-resonant D/P/F/S/G manifolds symmetrically
            let de_max_au = 8_000.0 / HA_TO_MHZ;
            for &(ka, nua) in &s1_near {
                let ea = dressed_energy_cached(
                    &mut e_cache1,
                    cfg.atom1,
                    ka,
                    cfg.e_field_v_cm,
                    cfg.b_field_gauss,
                );
                for &(kb, nub) in &s2_near {
                    if conserve_m && ka.m2 + kb.m2 != m_tot2 {
                        continue;
                    }
                    let pk = PairBasisKey { a: ka, b: kb };
                    if pk.a == key0a && pk.b == key0b {
                        continue;
                    }
                    let eb = dressed_energy_cached(
                        &mut e_cache2,
                        cfg.atom2,
                        kb,
                        cfg.e_field_v_cm,
                        cfg.b_field_gauss,
                    );
                    let defect_au = (ea + eb) - (e0a + e0b);
                    if defect_au.abs() <= de_max_au {
                        let w = 1.0 / defect_au.abs().max(1.0e-10);
                        near_candidates.entry(pk).or_insert((
                            w,
                            PairBasisState { key: pk, nu1: nua, nu2: nub, defect_au },
                        ));
                    }
                }
            }
        }
    }

    let c5_ghz_um5 = c5_au * C5_AU_TO_GHZ_UM5;
    let c6_ghz_um6 = c6_au * C6_AU_TO_GHZ_UM6;
    let c8_ghz_um8 = c8_au * C8_AU_TO_GHZ_UM8;
    let forster_cancellation_factor = if c6_au.abs() > 1.0e-12 && c6_abs_sum_au > 0.0 {
        c6_abs_sum_au / c6_au.abs()
    } else {
        1.0
    };
    let blockade_radius_um = if cfg.omega_mhz > 0.0 && c6_ghz_um6.abs() > 0.0 {
        (c6_ghz_um6.abs() * 1.0e3 / cfg.omega_mhz).powf(1.0 / 6.0)
    } else {
        0.0
    };

    channel_scores.sort_by(|a, b| b.0.total_cmp(&a.0));
    let top_forster_channels: Vec<ForsterChannel> =
        channel_scores.into_iter().take(8).map(|(_, c)| c).collect();

    // 3. Finalize the explicit P-space basis FIRST (target + top dipole states + separate
    //    dipole-quadrupole, R^-5 (qq + do), and near-resonant 2-step partner pools),
    //    then downfold strictly Q = candidates \ P via exact 2nd-order Schrieffer-Wolff.
    //    For homonuclear identical-state pairs at zero electric field, exploit exact
    //    molecular inversion-exchange parity P_ex = I_elec * P_12 (eigenvalue +1 on |a0, a0>),
    //    which strictly commutes with V_{1,1}, V_{1,2}+V_{2,1}, and V_{2,2}+V_{1,3}+V_{3,1}
    //    at all angles theta and halves the matrix dimension with zero approximation.
    let use_inv_ex_sym = cfg.atom1.data.species == cfg.atom2.data.species
        && key0a == key0b
        && cfg.e_field_v_cm.abs() < 1.0e-12;
    let canon_state = |ps: &PairBasisState| -> PairBasisState {
        if use_inv_ex_sym && ps.key.a > ps.key.b {
            PairBasisState {
                key: PairBasisKey { a: ps.key.b, b: ps.key.a },
                nu1: ps.nu2,
                nu2: ps.nu1,
                defect_au: ps.defect_au,
            }
        } else {
            ps.clone()
        }
    };
    let canon_key = |pk: PairBasisKey| -> PairBasisKey {
        if use_inv_ex_sym && pk.a > pk.b {
            PairBasisKey { a: pk.b, b: pk.a }
        } else {
            pk
        }
    };

    let mut dd_vec: Vec<(f64, PairBasisState, f64)> = dd_candidates.into_values().collect();
    dd_vec.sort_by(|a, b| b.0.total_cmp(&a.0));

    let target_state = PairBasisState {
        key: PairBasisKey { a: key0a, b: key0b },
        nu1: nu0a,
        nu2: nu0b,
        defect_au: 0.0,
    };

    let mut basis: Vec<PairBasisState> = Vec::with_capacity(1 + dd_vec.len().min(140) + 320);
    let mut in_basis: BTreeMap<PairBasisKey, usize> = BTreeMap::new();
    in_basis.insert(target_state.key, 0);
    basis.push(target_state);

    let dd_cap = if order >= 5 { 140 } else { 120 };
    let mut added_dd = 0usize;
    for (_, ps, _) in &dd_vec {
        if added_dd >= dd_cap {
            break;
        }
        let cps = canon_state(ps);
        if let std::collections::btree_map::Entry::Vacant(e) = in_basis.entry(cps.key) {
            e.insert(basis.len());
            basis.push(cps);
            added_dd += 1;
        }
    }

    let mut dq_vec: Vec<(f64, PairBasisState, f64)> = Vec::new();
    if order >= 4 {
        dq_vec = dq_candidates.into_values().collect();
        dq_vec.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut added = 0usize;
        let dq_cap = if order >= 5 { 100 } else { 60 };
        for (_, ps, _) in &dq_vec {
            if added >= dq_cap {
                break;
            }
            let cps = canon_state(ps);
            if let std::collections::btree_map::Entry::Vacant(e) = in_basis.entry(cps.key) {
                e.insert(basis.len());
                basis.push(cps);
                added += 1;
            }
        }
    }
    if order >= 5 {
        let mut r5_vec: Vec<(f64, PairBasisState)> = r5_candidates.into_values().collect();
        r5_vec.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut added_r5 = 0usize;
        for (_, ps) in &r5_vec {
            if added_r5 >= 100 {
                break;
            }
            let cps = canon_state(ps);
            if let std::collections::btree_map::Entry::Vacant(e) = in_basis.entry(cps.key) {
                e.insert(basis.len());
                basis.push(cps);
                added_r5 += 1;
            }
        }
        let mut near_vec: Vec<(f64, PairBasisState)> = near_candidates.into_values().collect();
        near_vec.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut added_near = 0usize;
        for (_, ps) in &near_vec {
            if added_near >= 220 {
                break;
            }
            let cps = canon_state(ps);
            if let std::collections::btree_map::Entry::Vacant(e) = in_basis.entry(cps.key) {
                e.insert(basis.len());
                basis.push(cps);
                added_near += 1;
            }
        }
    }

    // Now compute exact disjoint Q-space second-order Schrieffer-Wolff remainders strictly over
    // candidate states NOT admitted into the final P-space `in_basis` (modulo P_ex symmetry).
    let mut c6_sw_rem_au = 0.0;
    let mut c8_sw_rem_au = 0.0;
    for (_, ps, v_dd) in &dd_vec {
        if !in_basis.contains_key(&canon_key(ps.key)) && ps.defect_au.abs() >= 1.0e-11 {
            c6_sw_rem_au += -(v_dd * v_dd) / ps.defect_au;
            if order >= 5 {
                if let Some(&v_do) = do_amp_by_key.get(&ps.key) {
                    c8_sw_rem_au += -2.0 * v_dd * v_do / ps.defect_au;
                }
            }
        }
    }
    for (_, ps, c8_term) in &dq_vec {
        if !in_basis.contains_key(&canon_key(ps.key)) {
            c8_sw_rem_au += *c8_term;
        }
    }

    let dim = basis.len();
    let mut m_dd = Mat::<f64>::zeros(dim, dim);
    let mut m_dq = Mat::<f64>::zeros(dim, dim);
    let mut m_qq = Mat::<f64>::zeros(dim, dim);

    let swapped_state = |s: &PairBasisState| -> PairBasisState {
        PairBasisState {
            key: PairBasisKey { a: s.key.b, b: s.key.a },
            nu1: s.nu2,
            nu2: s.nu1,
            defect_au: s.defect_au,
        }
    };
    let eval_sym_op = |si: &PairBasisState,
                       sj: &PairBasisState,
                       is_diag: bool,
                       op: &mut dyn FnMut(&PairBasisState, &PairBasisState) -> f64|
     -> f64 {
        if !use_inv_ex_sym {
            return op(si, sj);
        }
        let sym_i = si.key.a == si.key.b;
        let sym_j = sj.key.a == sj.key.b;
        let sgn_j = if (sj.key.a.l + sj.key.b.l).is_multiple_of(2) { 1.0 } else { -1.0 };
        if is_diag {
            if sym_i {
                op(si, si)
            } else {
                let si_sw = swapped_state(si);
                op(si, si) + sgn_j * op(si, &si_sw)
            }
        } else if sym_i && sym_j {
            op(si, sj)
        } else if sym_i || sym_j {
            std::f64::consts::SQRT_2 * op(si, sj)
        } else {
            let sj_sw = swapped_state(sj);
            op(si, sj) + sgn_j * op(si, &sj_sw)
        }
    };

    for i in 0..dim {
        // Diagonal couplings: exchange-split V_dd / V_dq on |a, b; +> and first-order R^-5 V_qq
        if use_inv_ex_sym && basis[i].key.a != basis[i].key.b {
            let v_dd_d = eval_sym_op(&basis[i], &basis[i], true, &mut |a, b| {
                pair_multipole_me(a, b, 1, 1, theta_rad, &mut rad_cache_a, &mut rad_cache_b)
            });
            if v_dd_d.abs() > 1.0e-14 {
                m_dd[(i, i)] = v_dd_d;
            }
            if order >= 4 {
                let v_dq_d = eval_sym_op(&basis[i], &basis[i], true, &mut |a, b| {
                    pair_multipole_me(a, b, 1, 2, theta_rad, &mut rad_cache_a, &mut rad_cache_b)
                        + pair_multipole_me(
                            a,
                            b,
                            2,
                            1,
                            theta_rad,
                            &mut rad_cache_a,
                            &mut rad_cache_b,
                        )
                });
                if v_dq_d.abs() > 1.0e-14 {
                    m_dq[(i, i)] = v_dq_d;
                }
            }
        }
        if order >= 5 {
            let v_r5_d = eval_sym_op(&basis[i], &basis[i], true, &mut |a, b| {
                pair_multipole_me(a, b, 2, 2, theta_rad, &mut rad_cache_a, &mut rad_cache_b)
                    + pair_multipole_me(a, b, 1, 3, theta_rad, &mut rad_cache_a, &mut rad_cache_b)
                    + pair_multipole_me(a, b, 3, 1, theta_rad, &mut rad_cache_a, &mut rad_cache_b)
            });
            m_qq[(i, i)] = v_r5_d;
        }
        for j in (i + 1)..dim {
            let v_dd = eval_sym_op(&basis[i], &basis[j], false, &mut |a, b| {
                pair_multipole_me(a, b, 1, 1, theta_rad, &mut rad_cache_a, &mut rad_cache_b)
            });
            if v_dd.abs() > 1.0e-14 {
                m_dd[(i, j)] = v_dd;
                m_dd[(j, i)] = v_dd;
            }
            if order >= 4 {
                let v_dq = eval_sym_op(&basis[i], &basis[j], false, &mut |a, b| {
                    pair_multipole_me(a, b, 1, 2, theta_rad, &mut rad_cache_a, &mut rad_cache_b)
                        + pair_multipole_me(
                            a,
                            b,
                            2,
                            1,
                            theta_rad,
                            &mut rad_cache_a,
                            &mut rad_cache_b,
                        )
                });
                if v_dq.abs() > 1.0e-14 {
                    m_dq[(i, j)] = v_dq;
                    m_dq[(j, i)] = v_dq;
                }
            }
            if order >= 5 {
                let v_r5 = eval_sym_op(&basis[i], &basis[j], false, &mut |a, b| {
                    pair_multipole_me(a, b, 2, 2, theta_rad, &mut rad_cache_a, &mut rad_cache_b)
                        + pair_multipole_me(
                            a,
                            b,
                            1,
                            3,
                            theta_rad,
                            &mut rad_cache_a,
                            &mut rad_cache_b,
                        )
                        + pair_multipole_me(
                            a,
                            b,
                            3,
                            1,
                            theta_rad,
                            &mut rad_cache_a,
                            &mut rad_cache_b,
                        )
                });
                if v_r5.abs() > 1.0e-14 {
                    m_qq[(i, j)] = v_r5;
                    m_qq[(j, i)] = v_r5;
                }
            }
        }
    }

    // Exact Le Roy radius R_LR = 2 * (sqrt(<r_A^2>) + sqrt(<r_B^2>)) in micrometers.
    let r2_a = rad_cache_a.radial_rk(nu0a, l0a, nu0a, l0a, 2).max(0.0);
    let r2_b = rad_cache_b.radial_rk(nu0b, l0b, nu0b, l0b, 2).max(0.0);
    let le_roy_radius_um = 2.0 * (r2_a.sqrt() + r2_b.sqrt()) * A0_UM;

    // 4. Evaluate non-perturbative pair potential curve V(R, theta) across r_min_um..=r_max_um
    let n_pts = cfg.steps.max(2);
    let mut curve = Vec::with_capacity(n_pts);
    let mut spaghetti_spectrum = Vec::with_capacity(n_pts);
    for s in 0..n_pts {
        let t = (s as f64) / ((n_pts - 1) as f64);
        let r_um = cfg.r_min_um + t * (cfg.r_max_um - cfg.r_min_um);
        let r_au = r_um / A0_UM;
        let inv_r3 = 1.0 / (r_au * r_au * r_au);

        let mut h = Scale(inv_r3) * &m_dd;
        if order >= 4 {
            let inv_r4 = inv_r3 / r_au;
            h += Scale(inv_r4) * &m_dq;
        }
        if order >= 5 {
            let inv_r5 = inv_r3 / (r_au * r_au);
            h += Scale(inv_r5) * &m_qq;
        }
        for (idx, ps) in basis.iter().enumerate().skip(1) {
            h[(idx, idx)] += ps.defect_au;
        }
        // Second-order Schrieffer-Wolff downfolding of omitted dipole/multipole channels
        let inv_r6 = inv_r3 * inv_r3;
        h[(0, 0)] += c6_sw_rem_au * inv_r6;
        if order >= 4 {
            let inv_r8 = inv_r6 / (r_au * r_au);
            h[(0, 0)] += c8_sw_rem_au * inv_r8;
        }

        let (eig_vals, eig_vecs) = crate::linalg::symmetric_eigen(&h);
        let mut best_col = 0usize;
        let mut best_ov = -1.0f64;
        for c in 0..dim {
            let ov = eig_vecs[(0, c)].powi(2);
            if ov > best_ov {
                best_ov = ov;
                best_col = c;
            }
        }
        let e_shift_mhz = eig_vals[best_col] * HA_TO_MHZ;
        let pert_c6_mhz = (c6_ghz_um6 * 1.0e3) / r_um.powi(6);
        let pert_tot_mhz = pert_c6_mhz
            + if order >= 5 { (c5_ghz_um5 * 1.0e3) / r_um.powi(5) } else { 0.0 }
            + if order >= 4 { (c8_ghz_um8 * 1.0e3) / r_um.powi(8) } else { 0.0 };

        let mut max_adm = 0.0f64;
        let mut adm_lbl = "none".to_string();
        for (idx, ps) in basis.iter().enumerate().skip(1) {
            let w = eig_vecs[(idx, best_col)].powi(2);
            if w > max_adm {
                max_adm = w;
                adm_lbl = format!("{} ({:.1}%)", ps.label(), 100.0 * w);
            }
        }

        let mut nearest_intruder: Option<f64> = None;
        let mut spec_states: Vec<DressedPairState> = Vec::new();
        for c in 0..dim {
            let e_mhz = eig_vals[c] * HA_TO_MHZ;
            let ov = eig_vecs[(0, c)].powi(2);
            if c != best_col && nearest_intruder.is_none_or(|cur| e_mhz.abs() < cur.abs()) {
                nearest_intruder = Some(e_mhz);
            }
            if c == best_col || ov >= 1.0e-3 || e_mhz.abs() <= 500.0 {
                let mut dom_idx = 0usize;
                let mut dom_w = -1.0f64;
                for i in 0..dim {
                    let w = eig_vecs[(i, c)].powi(2);
                    if w > dom_w {
                        dom_w = w;
                        dom_idx = i;
                    }
                }
                spec_states.push(DressedPairState {
                    energy_shift_mhz: e_mhz,
                    target_overlap_sq: ov,
                    open_channel_fraction: 1.0,
                    dominant_basis_label: basis[dom_idx].label(),
                });
            }
        }
        spec_states.sort_by(|a, b| a.energy_shift_mhz.abs().total_cmp(&b.energy_shift_mhz.abs()));
        spec_states.truncate(24);
        spaghetti_spectrum.push(PairSpectrumPoint { r_um, states: spec_states });

        curve.push(PairCurvePoint {
            methods: diagonalisation_methods.clone(),
            field_methods: pair_curve_field_methods(&c6_methods),
            r_um,
            energy_shift_mhz: e_shift_mhz,
            perturbative_c6_mhz: pert_c6_mhz,
            perturbative_total_mhz: pert_tot_mhz,
            target_overlap_sq: best_ov,
            dominant_admixture: adm_lbl,
            open_channel_fraction: 1.0,
            nearest_intruder_mhz: nearest_intruder,
            beyond_le_roy: r_um <= le_roy_radius_um,
        });
    }

    let mut short_range_warnings = Vec::new();
    if cfg.r_min_um <= le_roy_radius_um {
        short_range_warnings.push(format!(
            "r_min ({:.3} um) <= Le Roy radius R_LR ({:.3} um): electronic overlap invalidates multipole expansion",
            cfg.r_min_um, le_roy_radius_um
        ));
    }

    PairInteractionResult {
        methods: diagonalisation_methods,
        field_methods: pair_field_methods(&c6_methods),
        species: cfg.atom1.data.species.clone(),
        state: fmt_state(n0a, l0a, j0a),
        mj: mj0a,
        species2: cfg.atom2.data.species.clone(),
        state2: fmt_state(n0b, l0b, j0b),
        mj2: mj0b,
        theta_deg: cfg.theta_deg,
        phi_deg: None,
        e_field_v_cm: cfg.e_field_v_cm,
        b_field_gauss: cfg.b_field_gauss,
        e_vec_v_cm: None,
        b_vec_gauss: None,
        multipole_order: order,
        single_atom_shift_a_mhz: shift_a_mhz,
        single_atom_shift_b_mhz: shift_b_mhz,
        asymptotic_field_shift_mhz: asymp_shift_mhz,
        c5_ghz_um5,
        c6_ghz_um6,
        c6_au: None,
        c8_ghz_um8,
        forster_cancellation_factor,
        blockade_radius_um,
        le_roy_radius_um,
        omega_mhz: cfg.omega_mhz,
        basis_size: dim,
        top_forster_channels,
        curve,
        spaghetti_spectrum,
        short_range_warnings,
        truncation_est_c6_ghz_um6: Some(c6_sw_rem_au.abs() * C6_AU_TO_GHZ_UM6),
        truncation_est_rel: Some(if c6_au.abs() > 1.0e-12 {
            c6_sw_rem_au.abs() / c6_au.abs()
        } else {
            0.0
        }),
    }
}

/// Compute asymptotic `C6`, dominant Forster resonances, blockade radius, and non-perturbative
/// pair potential curve `V(R, theta)` for two identical alkali atoms in `(n0, l0, j0, mj0)` at zero field.
#[allow(clippy::too_many_arguments)]
pub fn compute_pair_interaction(
    atom: &AlkaliAtom,
    n0: usize,
    l0: usize,
    j0: f64,
    mj0: f64,
    theta_deg: f64,
    r_min_um: f64,
    r_max_um: f64,
    steps: usize,
    omega_mhz: f64,
    dn_cut: usize,
) -> PairInteractionResult {
    compute_pair_interaction_ext(&PairConfig {
        atom1: atom,
        state1: (n0, l0, j0, mj0),
        atom2: atom,
        state2: (n0, l0, j0, mj0),
        theta_deg,
        e_field_v_cm: 0.0,
        b_field_gauss: 0.0,
        multipole_order: 3,
        r_min_um,
        r_max_um,
        steps,
        omega_mhz,
        dn_cut,
    })
}

/// Scan all dipole-coupled Forster channels within `max_defect_mhz` and solve non-perturbatively
/// for the electric tuning field `E_res` that brings the top channels into exact resonance `Delta(E) = 0`.
#[allow(clippy::too_many_arguments)]
pub fn scan_forster_resonances(
    atom1: &AlkaliAtom,
    state1: (usize, usize, f64, f64),
    atom2: &AlkaliAtom,
    state2: (usize, usize, f64, f64),
    theta_deg: f64,
    max_defect_mhz: f64,
    dn_cut: usize,
    max_e_field_v_cm: f64,
    top_k: usize,
) -> ForsterScanResult {
    let (n0a, l0a, j0a, mj0a) = state1;
    let (n0b, l0b, j0b, mj0b) = state2;
    let theta_rad = theta_deg * PI / 180.0;

    let lv0a = atom1.level(n0a, l0a, j0a);
    let lv0b = atom2.level(n0b, l0b, j0b);
    let (e0a, e0b) = (lv0a.energy_au, lv0b.energy_au);
    let (nu0a, nu0b) = (lv0a.nu, lv0b.nu);
    let target_methods = Method::combine(&lv0a.methods, &lv0b.methods);

    let mut rad_cache1 =
        RydbergRadialCache::new(atom1.data.alpha_d_core_au.value, atom1.data.z_net_f());
    let mut rad_cache2 =
        RydbergRadialCache::new(atom2.data.alpha_d_core_au.value, atom2.data.z_net_f());
    let cands1 = collect_e1_candidates(atom1, n0a, l0a, j0a, nu0a, dn_cut, &mut rad_cache1);
    let cands2 = collect_e1_candidates(atom2, n0b, l0b, j0b, nu0b, dn_cut, &mut rad_cache2);

    let same_pair = atom1.data.species == atom2.data.species
        && n0a == n0b
        && l0a == l0b
        && (j0a - j0b).abs() < 1e-6
        && (mj0a - mj0b).abs() < 1e-6;

    struct RawChan {
        n1: usize,
        l1: usize,
        j1: f64,
        m1: f64,
        n2: usize,
        l2: usize,
        j2: f64,
        m2: f64,
        defect_mhz: f64,
        c3_ghz_um3: f64,
        c6_ghz_um6: f64,
    }

    let mut seen_pair_labels: BTreeMap<(String, String), RawChan> = BTreeMap::new();

    for &(n1, l1, j1, _nu1, r1) in &cands1 {
        let e1 = atom1.energy_au(n1, l1, j1);
        for &(n2, l2, j2, _nu2, r2) in &cands2 {
            let e2 = atom2.energy_au(n2, l2, j2);
            let defect_au = (e1 + e2) - (e0a + e0b);
            let defect_mhz = defect_au * HA_TO_MHZ;
            if defect_mhz.abs() > max_defect_mhz || defect_au.abs() < 1.0e-12 {
                continue;
            }

            let mut ch_v2 = 0.0;
            let mut best_v2 = 0.0;
            let mut best_m1 = mj0a;
            let mut best_m2 = mj0b;
            for q1 in -1i32..=1 {
                let m1 = mj0a + q1 as f64;
                if m1.abs() > j1 + 1.0e-9 {
                    continue;
                }
                let a1 = angular_e1_me(l1, j1, m1, l0a, j0a, mj0a, q1);
                if a1.abs() < 1.0e-12 {
                    continue;
                }
                for q2 in -1i32..=1 {
                    let m2 = mj0b + q2 as f64;
                    if m2.abs() > j2 + 1.0e-9 {
                        continue;
                    }
                    let w_ang = multipole_angular_weight(1, 1, q1, q2, theta_rad);
                    if w_ang.abs() < 1.0e-12 {
                        continue;
                    }
                    let a2 = angular_e1_me(l2, j2, m2, l0b, j0b, mj0b, q2);
                    if a2.abs() < 1.0e-12 {
                        continue;
                    }
                    let v = w_ang * a1 * r1 * a2 * r2;
                    let v2 = v * v;
                    ch_v2 += v2;
                    if v2 > best_v2 {
                        best_v2 = v2;
                        best_m1 = m1;
                        best_m2 = m2;
                    }
                }
            }

            let c3 = ch_v2.sqrt() * C3_AU_TO_GHZ_UM3;
            if c3 < 1.0e-3 {
                continue;
            }
            let c6 = (-ch_v2 / defect_au) * C6_AU_TO_GHZ_UM6;

            let la = fmt_state(n1, l1, j1);
            let lb = fmt_state(n2, l2, j2);
            let canon_key = if same_pair && la > lb {
                (lb.clone(), la.clone())
            } else {
                (la.clone(), lb.clone())
            };
            if same_pair && seen_pair_labels.contains_key(&canon_key) {
                continue;
            }
            seen_pair_labels.insert(
                canon_key,
                RawChan {
                    n1,
                    l1,
                    j1,
                    m1: best_m1,
                    n2,
                    l2,
                    j2,
                    m2: best_m2,
                    defect_mhz,
                    c3_ghz_um3: c3,
                    c6_ghz_um6: c6,
                },
            );
        }
    }

    let mut raw: Vec<RawChan> = seen_pair_labels.into_values().collect();
    // Rank by smallest |Delta_0| first (tie-broken by strongest C3)
    raw.sort_by(|a, b| {
        a.defect_mhz
            .abs()
            .total_cmp(&b.defect_mhz.abs())
            .then_with(|| b.c3_ghz_um3.total_cmp(&a.c3_ghz_um3))
    });
    raw.truncate(top_k.max(1));

    // Non-perturbative electric-field tuning root finder for top candidates
    let grid_e: Vec<f64> = {
        let mut g = vec![0.0];
        let mut e = 0.005;
        while e <= max_e_field_v_cm {
            g.push(e);
            e = if e < 0.05 {
                e + 0.005
            } else if e < 0.25 {
                e + 0.025
            } else if e < 1.0 {
                e + 0.1
            } else {
                e + 0.5
            };
        }
        if *g.last().unwrap() < max_e_field_v_cm {
            g.push(max_e_field_v_cm);
        }
        g
    };

    let mut candidates = Vec::with_capacity(raw.len());
    for (idx, rc) in raw.into_iter().enumerate() {
        let e_res = if idx < 8 && max_e_field_v_cm > 0.0 {
            let eval_defect = |ef: f64| -> f64 {
                let ea = single_atom_dressed_energy_au(
                    atom1,
                    n0a,
                    l0a,
                    j0a,
                    mj0a,
                    ef,
                    0.0,
                    2,
                    (l0a + 2).max(5),
                );
                let eb = single_atom_dressed_energy_au(
                    atom2,
                    n0b,
                    l0b,
                    j0b,
                    mj0b,
                    ef,
                    0.0,
                    2,
                    (l0b + 2).max(5),
                );
                let e1 = single_atom_dressed_energy_au(
                    atom1,
                    rc.n1,
                    rc.l1,
                    rc.j1,
                    rc.m1,
                    ef,
                    0.0,
                    2,
                    (rc.l1 + 2).max(5),
                );
                let e2 = single_atom_dressed_energy_au(
                    atom2,
                    rc.n2,
                    rc.l2,
                    rc.j2,
                    rc.m2,
                    ef,
                    0.0,
                    2,
                    (rc.l2 + 2).max(5),
                );
                ((e1 + e2) - (ea + eb)) * HA_TO_MHZ
            };

            let d0 = rc.defect_mhz;
            let mut prev_e = 0.0;
            let mut prev_d = d0;
            let mut root = None;
            for &ef in grid_e.iter().skip(1) {
                let d_cur = eval_defect(ef);
                if prev_d * d_cur <= 0.0 {
                    let mut lo = prev_e;
                    let mut hi = ef;
                    let mut f_lo = prev_d;
                    for _ in 0..24 {
                        let mid = 0.5 * (lo + hi);
                        let f_mid = eval_defect(mid);
                        if f_mid.abs() < 1.0e-4 || (hi - lo) < 1.0e-6 {
                            lo = mid;
                            hi = mid;
                            break;
                        }
                        if f_lo * f_mid <= 0.0 {
                            hi = mid;
                        } else {
                            lo = mid;
                            f_lo = f_mid;
                        }
                    }
                    root = Some(0.5 * (lo + hi));
                    break;
                }
                prev_e = ef;
                prev_d = d_cur;
            }
            root
        } else {
            None
        };

        let mut energies = target_methods.clone();
        Method::extend(&mut energies, atom1.level(rc.n1, rc.l1, rc.j1).methods);
        Method::extend(&mut energies, atom2.level(rc.n2, rc.l2, rc.j2).methods);
        candidates.push(ForsterCandidate {
            methods: Method::combine(&energies, &[Method::CoulombRadial, Method::PerturbativePair]),
            field_methods: forster_field_methods(energies),
            state_a: fmt_state(rc.n1, rc.l1, rc.j1),
            state_b: fmt_state(rc.n2, rc.l2, rc.j2),
            m_a: rc.m1,
            m_b: rc.m2,
            defect_zero_field_mhz: rc.defect_mhz,
            c3_ghz_um3: rc.c3_ghz_um3,
            c6_contrib_ghz_um6: rc.c6_ghz_um6,
            e_res_v_cm: e_res,
            e_res_mv_cm: e_res.map(|v| v * 1.0e3),
        });
    }

    ForsterScanResult {
        species1: atom1.data.species.clone(),
        state1: fmt_state(n0a, l0a, j0a),
        mj1: mj0a,
        species2: atom2.data.species.clone(),
        state2: fmt_state(n0b, l0b, j0b),
        mj2: mj0b,
        theta_deg,
        max_defect_mhz,
        candidates,
    }
}

/// Compute resonant dipole-dipole coupling `C3` in `GHz * um^3` between
/// `|s0a, s0b>` and `|s1, s2>` at polar angle `theta_deg`.
#[allow(clippy::too_many_arguments)]
pub fn compute_resonant_c3(
    atom: &AlkaliAtom,
    s0a: (usize, usize, f64, f64),
    s0b: (usize, usize, f64, f64),
    s1: (usize, usize, f64, f64),
    s2: (usize, usize, f64, f64),
    theta_deg: f64,
) -> f64 {
    let ad = atom.data.alpha_d_core_au.value;
    let z_net = atom.data.z_net_f();
    let nu0a = atom.level(s0a.0, s0a.1, s0a.2).nu;
    let nu0b = atom.level(s0b.0, s0b.1, s0b.2).nu;
    let nu1 = atom.level(s1.0, s1.1, s1.2).nu;
    let nu2 = atom.level(s2.0, s2.1, s2.2).nu;
    let r1 = radial_e1_rydberg_znet(nu0a, s0a.1, nu1, s1.1, ad, z_net);
    let r2 = radial_e1_rydberg_znet(nu0b, s0b.1, nu2, s2.1, ad, z_net);

    let q1 = (s1.3 - s0a.3).round() as i32;
    let q2 = (s2.3 - s0b.3).round() as i32;
    let a1 = angular_e1_me(s1.1, s1.2, s1.3, s0a.1, s0a.2, s0a.3, q1);
    let a2 = angular_e1_me(s2.1, s2.2, s2.3, s0b.1, s0b.2, s0b.3, q2);
    let w = multipole_angular_weight(1, 1, q1, q2, theta_deg * PI / 180.0);
    (w * a1 * r1 * a2 * r2).abs() * C3_AU_TO_GHZ_UM3
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atoms::load_atom;

    #[test]
    fn pair_inversion_exchange_symmetry_octupole_and_forster_cancellation() {
        let rb = AlkaliAtom::new(load_atom("87Rb").unwrap()).unwrap();
        let ad = rb.data.alpha_d_core_au.value;
        let z_net = rb.data.z_net_f();
        let (n0, l0, j0, m0) = (53usize, 2usize, 1.5f64, 1.5f64);
        let key0 = SingleStateKey::new(n0, l0, j0, m0);
        let e0 = rb.energy_au(n0, l0, j0);
        let nu0 = rb.level(n0, l0, j0).nu;

        // 1. Verify exact P_ex = I_elec * P_12 symmetry reduction against full unsymmetrized
        //    order-5 Hamiltonian (V_11 + V_12 + V_21 + V_22 + V_13 + V_31) at theta = 0 and 37 deg.
        let mut rad_a = RydbergRadialCache::new(ad, z_net);
        let mut rad_b = RydbergRadialCache::new(ad, z_net);
        let mut singles: Vec<(SingleStateKey, f64, f64)> = Vec::new();
        for l in 1..=3 {
            for j in [l as f64 - 0.5, l as f64 + 0.5] {
                let j2 = (2.0 * j).round() as i32;
                for n in [51, 52, 53, 54, 55] {
                    let lv = rb.level(n, l, j);
                    let e = rb.energy_au(n, l, j);
                    let mut m2 = -j2;
                    while m2 <= j2 {
                        singles.push((SingleStateKey { n, l, j2, m2 }, lv.nu, e));
                        m2 += 2;
                    }
                }
            }
        }
        let de_max = 1_500.0 / HA_TO_MHZ;
        let de_odd_max = 25_000.0 / HA_TO_MHZ;
        let mut full_basis = vec![PairBasisState {
            key: PairBasisKey { a: key0, b: key0 },
            nu1: nu0,
            nu2: nu0,
            defect_au: 0.0,
        }];
        let mut sym_basis = full_basis.clone();
        let mut n_odd_pairs = 0usize;
        for &(ka, nua, ea) in &singles {
            for &(kb, nub, eb) in &singles {
                if ka > kb || ka.m2 + kb.m2 != 6 || (ka == key0 && kb == key0) {
                    continue;
                }
                let def = (ea + eb) - 2.0 * e0;
                let is_odd_parity = !(ka.l + kb.l).is_multiple_of(2);
                // Explicitly include symmetric partner pairs (ka,kb) & (kb,ka) with odd l_A + l_B
                // so V_{1,2}+V_{2,1} is nonzero and the (-1)^{l_A+l_B} inversion-exchange sign is tested.
                let keep = if is_odd_parity {
                    def.abs() <= de_odd_max && (ka.n == 53 || kb.n == 53) && n_odd_pairs < 16
                } else {
                    def.abs() <= de_max
                };
                if keep {
                    let ps = PairBasisState {
                        key: PairBasisKey { a: ka, b: kb },
                        nu1: nua,
                        nu2: nub,
                        defect_au: def,
                    };
                    full_basis.push(ps.clone());
                    sym_basis.push(ps);
                    if ka != kb {
                        full_basis.push(PairBasisState {
                            key: PairBasisKey { a: kb, b: ka },
                            nu1: nub,
                            nu2: nua,
                            defect_au: def,
                        });
                    }
                    if is_odd_parity {
                        n_odd_pairs += 1;
                    }
                }
            }
        }
        assert!(
            n_odd_pairs >= 8,
            "expected odd l_A+l_B pairs to test V_12+V_21, got {n_odd_pairs}"
        );
        let r_au = 4.0 / A0_UM;
        let inv_r3 = 1.0 / r_au.powi(3);
        let inv_r4 = inv_r3 / r_au;
        let inv_r5 = inv_r4 / r_au;

        // Verify V_{1,2} + V_{2,1} is genuinely nonzero between target (53D, 53D) and odd-parity states
        let max_v12_odd = full_basis
            .iter()
            .skip(1)
            .filter(|s| !(s.key.a.l + s.key.b.l).is_multiple_of(2))
            .map(|s| {
                (pair_multipole_me(&full_basis[0], s, 1, 2, 0.0, &mut rad_a, &mut rad_b)
                    + pair_multipole_me(&full_basis[0], s, 2, 1, 0.0, &mut rad_a, &mut rad_b))
                .abs()
                    * inv_r4
                    * HA_TO_MHZ
            })
            .fold(0.0_f64, f64::max);
        assert!(
            max_v12_odd > 0.1,
            "expected nonzero dipole-quadrupole coupling (>0.1 MHz) on odd-parity pairs, got {max_v12_odd}"
        );

        for &theta_deg in &[0.0_f64, 37.0_f64] {
            let th = theta_deg * PI / 180.0;
            let mut eval_full_v = |s1: &PairBasisState, s2: &PairBasisState| -> f64 {
                let v11 = pair_multipole_me(s1, s2, 1, 1, th, &mut rad_a, &mut rad_b);
                let v12 = pair_multipole_me(s1, s2, 1, 2, th, &mut rad_a, &mut rad_b);
                let v21 = pair_multipole_me(s1, s2, 2, 1, th, &mut rad_a, &mut rad_b);
                let v22 = pair_multipole_me(s1, s2, 2, 2, th, &mut rad_a, &mut rad_b);
                let v13 = pair_multipole_me(s1, s2, 1, 3, th, &mut rad_a, &mut rad_b);
                let v31 = pair_multipole_me(s1, s2, 3, 1, th, &mut rad_a, &mut rad_b);
                v11 * inv_r3 + (v12 + v21) * inv_r4 + (v22 + v13 + v31) * inv_r5
            };

            let nf = full_basis.len();
            let mut hf = Mat::<f64>::zeros(nf, nf);
            for i in 0..nf {
                hf[(i, i)] = full_basis[i].defect_au + eval_full_v(&full_basis[i], &full_basis[i]);
                for j in (i + 1)..nf {
                    let v = eval_full_v(&full_basis[i], &full_basis[j]);
                    hf[(i, j)] = v;
                    hf[(j, i)] = v;
                }
            }
            let (evf, vecf) = crate::linalg::symmetric_eigen(&hf);
            let bf = (0..nf)
                .max_by(|&a, &b| vecf[(0, a)].powi(2).total_cmp(&vecf[(0, b)].powi(2)))
                .unwrap();

            let ns = sym_basis.len();
            let mut hs = Mat::<f64>::zeros(ns, ns);
            for i in 0..ns {
                let si = &sym_basis[i];
                let sym_i = si.key.a == si.key.b;
                let sgn_i = if (si.key.a.l + si.key.b.l).is_multiple_of(2) { 1.0 } else { -1.0 };
                let vd = if sym_i {
                    eval_full_v(si, si)
                } else {
                    let sw = PairBasisState {
                        key: PairBasisKey { a: si.key.b, b: si.key.a },
                        nu1: si.nu2,
                        nu2: si.nu1,
                        defect_au: si.defect_au,
                    };
                    eval_full_v(si, si) + sgn_i * eval_full_v(si, &sw)
                };
                hs[(i, i)] = si.defect_au + vd;
                for j in (i + 1)..ns {
                    let sj = &sym_basis[j];
                    let sym_j = sj.key.a == sj.key.b;
                    let sgn_j =
                        if (sj.key.a.l + sj.key.b.l).is_multiple_of(2) { 1.0 } else { -1.0 };
                    let v = if sym_i && sym_j {
                        eval_full_v(si, sj)
                    } else if sym_i || sym_j {
                        std::f64::consts::SQRT_2 * eval_full_v(si, sj)
                    } else {
                        let sw = PairBasisState {
                            key: PairBasisKey { a: sj.key.b, b: sj.key.a },
                            nu1: sj.nu2,
                            nu2: sj.nu1,
                            defect_au: sj.defect_au,
                        };
                        eval_full_v(si, sj) + sgn_j * eval_full_v(si, &sw)
                    };
                    hs[(i, j)] = v;
                    hs[(j, i)] = v;
                }
            }
            let (evs, vecs) = crate::linalg::symmetric_eigen(&hs);
            let bs = (0..ns)
                .max_by(|&a, &b| vecs[(0, a)].powi(2).total_cmp(&vecs[(0, b)].powi(2)))
                .unwrap();
            let diff_mhz = (evf[bf] - evs[bs]).abs() * HA_TO_MHZ;
            assert!(
                diff_mhz < 1.0e-10,
                "P_ex symmetry mismatch at theta={theta_deg}: full={:.12} sym={:.12} diff={diff_mhz:.2e} MHz",
                evf[bf] * HA_TO_MHZ,
                evs[bs] * HA_TO_MHZ
            );
        }

        // 2. Forster cancellation factor distinguishes uncancelled 70S from cancelled 53D3/2
        let p70 = compute_pair_interaction(&rb, 70, 0, 0.5, 0.5, 0.0, 6.0, 10.0, 2, 2.0, 5);
        let p53 = compute_pair_interaction(&rb, 53, 2, 1.5, 1.5, 0.0, 4.0, 8.0, 2, 2.0, 5);
        assert!(
            p70.forster_cancellation_factor < 1.5,
            "70S cancellation factor should be ~1: {:.2}",
            p70.forster_cancellation_factor
        );
        assert!(
            p53.forster_cancellation_factor > 5.0,
            "53D3/2 cancellation factor should flag strong cancellation: {:.2}",
            p53.forster_cancellation_factor
        );
    }
}
