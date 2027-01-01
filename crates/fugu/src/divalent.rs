//! Divalent Lu-Fano multichannel quantum defect theory (MQDT) for `88Sr`, `87Sr`,
//! `174Yb`, and `171Yb`, including full channel-weighted E1/E2 dipoles, radiative and
//! blackbody lifetimes, perturbed Lande `g_J` Zeeman/diamagnetic maps, DC Stark maps,
//! non-perturbative pair curves `V(R, theta, E, B)`, Forster resonance scanning,
//! and clock magic wavelengths.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;
use std::path::PathBuf;
#[cfg(feature = "dcb")]
use std::sync::{Arc, OnceLock};

use crate::Method;
use anyhow::{bail, Result};
use colmat::{Col, Mat, Scale};
use serde::{Deserialize, Serialize};

use crate::angular::{
    angular_sin2_theta_lsj, ck_lsj, lande_gj_ls, mu_z_matrix_elem_lsj, multipole_angular_weight,
    u_ls_to_jj, wigner3j,
};
use crate::atoms::{AtomData, MqdtCoupledD2Data, MqdtSingleSeriesData};
use crate::constants::{closed_channel_e1_supported, low_n_e1_supported};
use crate::constants::{
    l_letter, omega_au_to_wavelength_nm, A0_M, B_AU_GAUSS, C3_AU_TO_GHZ_UM3, C6_AU_TO_GHZ_UM6,
    CM_TO_GHZ, C_AU, C_SI, EPS0_SI, E_AU_V_PER_CM, E_CHARGE_SI, HA_TO_CM, HA_TO_GHZ, HA_TO_MHZ,
    H_SI, KB_AU_PER_K, MU_B_MHZ_PER_G, POL_AU_TO_MHZ_PER_VCM2, TIME_AU_S,
};
#[cfg(feature = "dcb")]
use crate::dcb::closed_channel_e1::{
    solve_closed_channel_e1_cached, ClosedChannelE1Config, ClosedChannelE1Table, ClosedChannelKey,
};
#[cfg(feature = "dcb")]
use crate::dcb::divalent_e1::{solve_low_n_e1_cached, LowNE1Config, LowNE1Table};
use crate::fields::{
    CoolingResult, CoolingTransition, DecayChannel, LifetimeResult, SinglePhotonDriveResult,
    StarkPoint, StarkResult, ZeemanPoint, ZeemanResult,
};
use crate::hyperfine_mqdt::{
    build_yb174_fano_model, core_polarization_quantum_defect, hydrogenic_fs_mu_shift,
};
use crate::numerov::{radial_e1_rydberg, radial_e2_rydberg, RydbergRadialCache};
use crate::pair::{ForsterCandidate, ForsterScanResult, PairInteractionResult};

pub mod decay;
pub use decay::{
    coherent_reduced_e1, compute_multichannel_bbr_pi_rate, compute_multichannel_lifetime,
    BoundDecayTarget, ChannelAmplitude, ChannelDipole, ChannelKind, ContinuumCoupling,
    ContinuumFinalChannel, DivalentChannel, DivalentChannelState, DivalentContinuumSpec,
    SuppliedDivalentDecayInput, CHANNEL_NORM_TOL,
};

mod fields_pair;
mod mqdt_solver;
/// Einstein-A prefactor for an E1 frequency and a reduced dipole in atomic units (rate in s^-1).
pub(crate) use crate::constants::e1_rate_prefactor;
pub use fields_pair::DivalentPairConfig;
use mqdt_solver::*;

use crate::numerics::wrap_half;

fn brentq(f: impl FnMut(f64) -> f64, a: f64, b: f64, tol: f64) -> f64 {
    crate::numerics::bisect(f, a, b, tol, 1.0e-14, 80)
}

/// One resolved divalent energy level with open-channel fraction `|Z_o|^2`,
/// `LS`-projected singlet/triplet amplitudes, closed-channel admixtures, and perturbed Lande `g_J`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DivalentLevel {
    #[serde(default, rename = "method")]
    pub methods: Vec<Method>,
    pub n: usize,
    pub l: usize,
    pub s: usize,
    pub j: f64,
    pub energy_cm: f64,
    pub binding_energy_cm: f64,
    pub nu: f64,
    pub quantum_defect: f64,
    pub open_channel_fraction: f64,
    pub closed_channel_fractions: Vec<f64>,
    /// Signed normalized closed-channel amplitudes `Z_c` (with `Z_c^2 == closed_channel_fractions[c]`)
    /// preserving exact Seaton / Vaillant relative phases between coupled closed channels.
    #[serde(default, skip_serializing)]
    pub closed_channel_amps: Vec<f64>,
    /// Open-channel singlet (`S = 0`) amplitude in the `LS` close-coupling basis.
    #[serde(default)]
    pub ls_singlet_amp: f64,
    /// Open-channel triplet (`S = 1`) amplitude in the `LS` close-coupling basis.
    #[serde(default)]
    pub ls_triplet_amp: f64,
    /// Channel-weighted MQDT Lande `g_J` factor (captures singlet-triplet & perturber mixing).
    #[serde(default)]
    pub lande_gj: f64,
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub field_methods: std::collections::BTreeMap<String, Vec<Method>>,
}

impl DivalentLevel {
    /// Energy in standard Hartree atomic units (`-E_bind / (2 R_inf)`).
    pub fn energy_au(&self) -> f64 {
        -self.binding_energy_cm / HA_TO_CM
    }

    /// Format state label such as `60_1S0` or `16_1D2`.
    pub fn display_label(&self) -> String {
        format!("{}_{}{}{}", self.n, 2 * self.s + 1, l_letter(self.l), self.j.round() as i32)
    }
}

/// Source of a divalent reduced electric-dipole matrix element.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum E1Source {
    DeaEomCcsd,
    Ci,
    StoredLiterature,
    Coulomb,
    CoulombLowLevel,
}

impl E1Source {
    /// Computation or stored source that supplied the amplitude.
    pub const fn method(self) -> Method {
        match self {
            Self::DeaEomCcsd => Method::DeaEomCcsd,
            Self::Ci => Method::DcbCi,
            Self::StoredLiterature => Method::StoredCatalog,
            Self::Coulomb | Self::CoulombLowLevel => Method::CoulombRadial,
        }
    }

    /// Name used in command output.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::DeaEomCcsd => "dea_eom_ccsd",
            Self::Ci => "ci",
            Self::StoredLiterature => "stored_literature",
            Self::Coulomb => "coulomb",
            Self::CoulombLowLevel => "coulomb_low_level",
        }
    }
}

/// Resolved ladder and MQDT evaluator for a divalent species.
#[derive(Debug, Clone)]
pub struct DivalentAtom {
    pub data: AtomData,
    /// Whether embedded literature tables (tabulated clock dipole sums, low-`n` E1 reference
    /// substitutions, and built-in Peper 2025 Yb Fano parameters) may be used. Always `false`
    /// in data-free builds (`--no-default-features`) or when constructed via [`Self::new_data_free`].
    pub allow_embedded_tables: bool,
    cache_dir: Option<PathBuf>,
    #[cfg(feature = "dcb")]
    low_n_e1: Arc<OnceLock<Result<LowNE1Table, String>>>,
    #[cfg(feature = "dcb")]
    low_n_e1_phases: Arc<OnceLock<BTreeMap<String, f64>>>,
    #[cfg(feature = "dcb")]
    closed_channel_e1: Arc<OnceLock<Result<ClosedChannelE1Table, String>>>,
    single_ladders: BTreeMap<(usize, usize, i32), BTreeMap<usize, DivalentLevel>>,
    yb_single_channel_ritz: BTreeMap<(usize, usize, i32), (f64, Vec<f64>)>,
    yb_fano_overridden_single: BTreeSet<(usize, usize, i32)>,
    yb_d2_from_fano: bool,
    s0_fano_model: Option<crate::hyperfine_mqdt::FanoMqdtSpec>,
    s0_singlet: BTreeMap<usize, DivalentLevel>,
    d2_singlet: BTreeMap<usize, DivalentLevel>,
    d2_triplet: BTreeMap<usize, DivalentLevel>,
    p1_singlet: BTreeMap<usize, DivalentLevel>,
    p1_triplet: BTreeMap<usize, DivalentLevel>,
    f3_singlet: BTreeMap<usize, DivalentLevel>,
    f3_triplet: BTreeMap<usize, DivalentLevel>,
    g4_plus: BTreeMap<usize, DivalentLevel>,
    g4_minus: BTreeMap<usize, DivalentLevel>,
}

/// Build a `1S0` `DivalentLevel` from a solved 6-channel Fano MQDT root.
fn fano_s0_level_from_root(
    ip_cm: f64,
    e_ref_cm: f64,
    n: usize,
    a_s0: f64,
    lv: &crate::hyperfine_mqdt::HyperfineMqdtLevel,
) -> DivalentLevel {
    let eb_cm = e_ref_cm - lv.energy_cm;
    let closed: Vec<f64> = lv.channel_amps.iter().skip(1).map(|a| a * a).collect();
    DivalentLevel {
        methods: vec![Method::TwoElectronMqdt],
        n,
        l: 0,
        s: 0,
        j: 0.0,
        energy_cm: ip_cm - eb_cm,
        binding_energy_cm: eb_cm,
        nu: lv.nu,
        quantum_defect: (n as f64) - lv.nu,
        open_channel_fraction: a_s0 * a_s0,
        closed_channel_fractions: closed,
        closed_channel_amps: lv.channel_amps.iter().skip(1).copied().collect(),
        ls_singlet_amp: a_s0,
        ls_triplet_amp: 0.0,
        lande_gj: 0.0,
        field_methods: Default::default(),
    }
}

/// Minimum principal quantum number `n` of a physical valence orbital with angular momentum `l`
/// outside the closed-shell core of a divalent atom whose ground shell is `ground_n`.
fn n_min_valence(ground_n: usize, l: usize) -> usize {
    match l {
        0 => ground_n,
        1 => ground_n.max(2),
        2 => ground_n.saturating_sub(1).max(3),
        _ => l + 1,
    }
}

/// Solve the single-channel Rydberg-Ritz equation
/// `g(nu) = nu + mu_int + sum_{k=0}^{m-1} c_k / nu^{2k} - n = 0`
/// on the physical branch `g'(nu) > 0`.
///
/// Rejects sub-valence filled core shells (`n - mu_int <= l`). When a high-order asymptotic term
/// eliminates the root at very low `n` (e.g. `d4 / nu^4` at `n = 4`), truncates cleanly to the
/// highest convergent order instead of diverging to an unphysical pole.
fn solve_single_channel_rydberg_ritz(
    n: usize,
    l: usize,
    mu_int: f64,
    mu_poly: &[f64],
) -> Option<(f64, f64)> {
    let nf = n as f64;
    if nf - mu_int <= (l as f64) + 1.0e-9 {
        return None;
    }
    let mu0 = mu_poly.first().copied().unwrap_or(0.0);
    let nu0 = (nf - mu_int - mu0).max((l as f64) + 0.1);
    let eval_g = |nu: f64, m: usize| -> f64 {
        let eps = 1.0 / (nu * nu);
        let mut mu_frac = 0.0;
        let mut p = 1.0;
        for &c in &mu_poly[..m] {
            mu_frac += c * p;
            p *= eps;
        }
        nu + mu_int + mu_frac - nf
    };
    let eval_dg = |nu: f64, m: usize| -> f64 {
        let eps = 1.0 / (nu * nu);
        let mut dmu = 0.0;
        let mut p = eps / nu;
        for (k, &c) in mu_poly[..m].iter().enumerate().skip(1) {
            dmu -= (2 * k) as f64 * c * p;
            p *= eps;
        }
        1.0 + dmu
    };
    let m_max = mu_poly.len().max(1);
    let lo = (nu0 - 0.75).max((l as f64) + 0.1).max(1.2);
    let hi = nu0 + 0.75;
    for m in (1..=m_max).rev() {
        let m_eff = m.min(mu_poly.len());
        let n_scan = 80usize;
        let mut best_root: Option<f64> = None;
        let mut a = lo;
        let mut fa = eval_g(a, m_eff);
        for step in 1..=n_scan {
            let b = lo + (hi - lo) * (step as f64) / (n_scan as f64);
            let fb = eval_g(b, m_eff);
            if fa * fb <= 0.0 {
                let r = brentq(|x| eval_g(x, m_eff), a, b, 1.0e-13);
                if eval_dg(r, m_eff) > 0.0
                    && best_root.is_none_or(|prev| (r - nu0).abs() < (prev - nu0).abs())
                {
                    best_root = Some(r);
                }
            }
            a = b;
            fa = fb;
        }
        if let Some(nu) = best_root {
            return Some((nu, nf - nu));
        }
    }
    Some((nu0, nf - nu0))
}

impl DivalentAtom {
    /// Construct and solve all perturbed MQDT ladders from the species' `atoms/*.json` record.
    pub fn new(data: AtomData) -> Result<Self> {
        Ok(Self::new_with_embedded_policy(data, crate::atoms::HAS_EMBEDDED_DATA)?
            .with_cache_dir(crate::core_df::default_cache_dir()))
    }

    /// Construct a divalent solver strictly forbidding embedded literature dipole tables,
    /// tabulated clock polarizability sums, and hardcoded species-specific MQDT models.
    pub fn new_data_free(data: AtomData) -> Result<Self> {
        Self::new_with_embedded_policy(data, false)
    }

    /// Set the disk cache directory for the low-n CI table.
    pub fn with_cache_dir(mut self, dir: Option<PathBuf>) -> Self {
        if self.cache_dir != dir {
            self.cache_dir = dir;
            #[cfg(feature = "dcb")]
            {
                self.low_n_e1 = Arc::default();
                self.low_n_e1_phases = Arc::default();
                self.closed_channel_e1 = Arc::default();
            }
        }
        self
    }

    fn new_with_embedded_policy(data: AtomData, allow_embedded_tables: bool) -> Result<Self> {
        let allow_embedded_tables = allow_embedded_tables && crate::atoms::HAS_EMBEDDED_DATA;
        let mqdt = data
            .mqdt
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("species {} has no MQDT table", data.species))?;
        let ip = data.ip_cm.value;
        let rmu = data.r_mu_cm.value;
        let ground_n = data.ground_valence_n();
        let use_eip = mqdt.energy_scale == "e_ip";

        let mut single_ladders = BTreeMap::new();
        for ser in mqdt.single_series.values() {
            let lad = solve_single_series(ip, rmu, ground_n, use_eip, ser);
            single_ladders.insert((ser.l, ser.s, ser.j.round() as i32), lad);
        }

        let (mut d2_singlet, mut d2_triplet) = if let Some(ref cd) = mqdt.coupled_d2 {
            solve_coupled_d2(ip, rmu, ground_n, cd)
        } else {
            (BTreeMap::new(), BTreeMap::new())
        };

        // For Yb (Z = 70), unify all even-isotope S, P, D, F, and G series on the published
        // Peper 2025 (Tables S1-S6, App. D) and Kuroda 2025 (Tables S1-S8) Fano MQDT models.
        let mut s0_fano_model: Option<crate::hyperfine_mqdt::FanoMqdtSpec> = None;
        let mut yb_single_channel_ritz: BTreeMap<(usize, usize, i32), (f64, Vec<f64>)> =
            BTreeMap::new();
        let mut yb_fano_overridden_single: BTreeSet<(usize, usize, i32)> = BTreeSet::new();
        let mut yb_d2_from_fano = false;
        let mut s0_singlet = BTreeMap::new();
        let mut p1_singlet = BTreeMap::new();
        let mut p1_triplet = BTreeMap::new();
        let mut f3_singlet = BTreeMap::new();
        let mut f3_triplet = BTreeMap::new();
        let mut g4_plus = BTreeMap::new();
        let mut g4_minus = BTreeMap::new();
        if allow_embedded_tables && data.atomic_number() == 70 {
            if let Some(s0_model) = build_yb174_fano_model(rmu, 0, 0, 0.0) {
                let s0_roots = s0_model.solve_range(&data.species, 11.4, 86.0, 0.005);
                for lv in s0_roots {
                    let a_s0 = project_fano_alpha(&s0_model, &lv.channel_amps, 0);
                    let zo2 = a_s0 * a_s0;
                    if zo2 < 0.35 {
                        continue;
                    }
                    let n_est = (lv.nu + 4.275).round() as usize;
                    if n_est < 16 {
                        continue;
                    }
                    let dl = fano_s0_level_from_root(ip, s0_model.e_ref_cm, n_est, a_s0, &lv);
                    // If a perturber falls in the same integer-n bin, keep the root with larger open fraction.
                    let replace = s0_singlet
                        .get(&n_est)
                        .is_none_or(|prev: &DivalentLevel| zo2 > prev.open_channel_fraction);
                    if replace {
                        s0_singlet.insert(n_est, dl);
                    }
                }
                s0_fano_model = Some(s0_model);
            }
            // Single-channel published Peper/Kuroda models for 3S1, 3D1, and 3D3.
            for (l, s, j, mu_int, n_min) in [
                (0usize, 1usize, 1.0_f64, 4.0_f64, 26usize),
                (2usize, 1usize, 1.0_f64, 2.0_f64, 28usize),
                (2usize, 1usize, 3.0_f64, 2.0_f64, 28usize),
            ] {
                if let Some(model) = build_yb174_fano_model(rmu, l, s, j) {
                    let key = (l, s, j.round() as i32);
                    yb_single_channel_ritz.insert(key, (mu_int, model.mu_polys[0].clone()));
                    let ladder = single_ladders.entry(key).or_default();
                    let gj = lande_gj_ls(l, s as f64, j);
                    for n in n_min..=120 {
                        let Some((nu, mu)) =
                            solve_single_channel_rydberg_ritz(n, l, mu_int, &model.mu_polys[0])
                        else {
                            continue;
                        };
                        let eb = rmu / (nu * nu);
                        ladder.insert(
                            n,
                            DivalentLevel {
                                methods: vec![Method::TwoElectronMqdt],
                                n,
                                l,
                                s,
                                j,
                                energy_cm: ip - eb,
                                binding_energy_cm: eb,
                                nu,
                                quantum_defect: mu,
                                open_channel_fraction: 1.0,
                                closed_channel_fractions: vec![],
                                closed_channel_amps: vec![],
                                ls_singlet_amp: 0.0,
                                ls_triplet_amp: 1.0,
                                lande_gj: gj,
                                field_methods: [("lande_gj".into(), vec![Method::AngularAlgebra])]
                                    .into(),
                            },
                        );
                    }
                }
            }
            // Multichannel Fano models for 6snp 3P0 (Kuroda Table S3) and 3P2 (Kuroda Table S5).
            for (j_val, ji) in [(0.0_f64, 0i32), (2.0_f64, 2i32)] {
                if let Some(model) = build_yb174_fano_model(rmu, 1, 1, j_val) {
                    let roots = model.solve_range(&data.species, 11.5, 86.0, 0.005);
                    let candidates: Vec<(f64, f64, crate::hyperfine_mqdt::HyperfineMqdtLevel)> =
                        roots
                            .into_iter()
                            .filter_map(|lv| {
                                let a_s1 = project_fano_alpha(&model, &lv.channel_amps, 0);
                                let zo2 = a_s1 * a_s1;
                                (zo2 >= 0.35).then_some((a_s1, zo2, lv))
                            })
                            .collect();
                    let anchors = single_ladders
                        .get(&(1, 1, ji))
                        .map(|lad| entry_anchors_from_ladder(lad, &candidates, |c| c.2.nu, 5))
                        .unwrap_or_default();
                    let tracked = track_series_roots(candidates, |c| c.2.nu, &anchors);
                    if let Some(&max_n) = tracked.labeled.keys().next_back() {
                        let key = (1, 1, ji);
                        yb_fano_overridden_single.insert(key);
                        let ladder = single_ladders.entry(key).or_default();
                        ladder.retain(|&n, _| n < 16 || n <= max_n);
                        for (n, (a_s1, zo2, lv)) in tracked.labeled {
                            if n < 16 {
                                continue;
                            }
                            let eb = model.e_ref_cm - lv.energy_cm;
                            let closed: Vec<f64> =
                                lv.channel_amps.iter().skip(1).map(|a| a * a).collect();
                            let gj = if ji == 0 {
                                0.0
                            } else {
                                zo2 * lande_gj_ls(1, 1.0, j_val) + (1.0 - zo2).max(0.0) * 1.25
                            };
                            ladder.insert(
                                n,
                                DivalentLevel {
                                    methods: vec![Method::TwoElectronMqdt],
                                    n,
                                    l: 1,
                                    s: 1,
                                    j: j_val,
                                    energy_cm: ip - eb,
                                    binding_energy_cm: eb,
                                    nu: lv.nu,
                                    quantum_defect: (n as f64) - lv.nu,
                                    open_channel_fraction: zo2,
                                    closed_channel_fractions: closed,
                                    closed_channel_amps: lv
                                        .channel_amps
                                        .iter()
                                        .skip(1)
                                        .copied()
                                        .collect(),
                                    ls_singlet_amp: 0.0,
                                    ls_triplet_amp: a_s1,
                                    lande_gj: gj,
                                    field_methods: Default::default(),
                                },
                            );
                        }
                    }
                }
            }
            if let Some(p1_model) = build_yb174_fano_model(rmu, 1, 0, 1.0) {
                // Include a half-spacing below the nominal entrance. The first
                // root can lie just below an integer in effective n.
                let p1_roots = p1_model.solve_range(&data.species, 11.5, 78.0, 0.005);
                let mut s0_candidates = Vec::new();
                let mut s1_candidates = Vec::new();
                for lv in p1_roots {
                    let a_s0 = project_fano_alpha(&p1_model, &lv.channel_amps, 0);
                    let a_s1 = project_fano_alpha(&p1_model, &lv.channel_amps, 1);
                    let zo2 = a_s0 * a_s0 + a_s1 * a_s1;
                    if zo2 < 0.35 {
                        continue;
                    }
                    let cand = P1RootCandidate { a_s0, a_s1, zo2, lv };
                    if a_s0.abs() >= a_s1.abs() {
                        s0_candidates.push(cand);
                    } else {
                        s1_candidates.push(cand);
                    }
                }
                for (s, candidates, target) in [
                    (0usize, s0_candidates, &mut p1_singlet),
                    (1usize, s1_candidates, &mut p1_triplet),
                ] {
                    let anchors = single_ladders
                        .get(&(1, s, 1))
                        .map(|lad| entry_anchors_from_ladder(lad, &candidates, |c| c.lv.nu, 5))
                        .unwrap_or_default();
                    let tracked = track_series_roots(candidates, |c| c.lv.nu, &anchors);
                    for (n, cand) in tracked.labeled {
                        if n < 16 {
                            continue;
                        }
                        target.insert(n, fano_p1_level_from_candidate(ip, n, s, cand));
                    }
                }
            }
            if let Some(d2_model) = build_yb174_fano_model(rmu, 2, 0, 2.0) {
                yb_d2_from_fano = true;
                // Peper 2025 Table S2 / Kuroda 2025 Table S6 channel g-factors
                let g_ch = [1.0, lande_gj_ls(2, 1.0, 2.0), 1.1846, 0.9390, 1.2376];
                let d2_roots = d2_model.solve_range(&data.species, 12.0, 78.0, 0.004);
                let mut by_n: BTreeMap<
                    usize,
                    Vec<(f64, f64, f64, crate::hyperfine_mqdt::HyperfineMqdtLevel)>,
                > = BTreeMap::new();
                for lv in d2_roots {
                    let a_s0 = project_fano_alpha(&d2_model, &lv.channel_amps, 0);
                    let a_s1 = project_fano_alpha(&d2_model, &lv.channel_amps, 1);
                    let zo2 = a_s0 * a_s0 + a_s1 * a_s1;
                    if zo2 < 0.35 {
                        continue;
                    }
                    let n_est = (lv.nu + 2.735).round() as usize;
                    if n_est < 20 {
                        continue;
                    }
                    by_n.entry(n_est).or_default().push((a_s0, a_s1, zo2, lv));
                }
                for (n_est, mut group) in by_n {
                    // In 174Yb 6snd J=2, mu(3D2) = 2.752 > mu(1D2) = 2.730 so for every doublet
                    // (including the 50/50 mixed n=26 pair near the 5d perturber), 3D2 lies below 1D2.
                    group.sort_by(|a, b| a.3.energy_cm.total_cmp(&b.3.energy_cm));
                    let has_pair = group.len() >= 2;
                    for (idx, (a_s0, a_s1, zo2, lv)) in group.into_iter().take(2).enumerate() {
                        let is_singlet = if has_pair { idx == 1 } else { a_s0.abs() >= a_s1.abs() };
                        let mut g_j = a_s0 * a_s0 * g_ch[0] + a_s1 * a_s1 * g_ch[1];
                        for (k, &gk) in g_ch.iter().enumerate().skip(2) {
                            let ak = lv.channel_amps[k];
                            g_j += ak * ak * gk;
                        }
                        let dl = DivalentLevel {
                            methods: vec![Method::TwoElectronMqdt],
                            n: n_est,
                            l: 2,
                            s: if is_singlet { 0 } else { 1 },
                            j: 2.0,
                            energy_cm: lv.energy_cm,
                            binding_energy_cm: ip - lv.energy_cm,
                            nu: lv.nu,
                            quantum_defect: (n_est as f64) - lv.nu,
                            open_channel_fraction: zo2,
                            closed_channel_fractions: vec![(1.0 - zo2).max(0.0)],
                            closed_channel_amps: vec![],
                            ls_singlet_amp: a_s0,
                            ls_triplet_amp: a_s1,
                            lande_gj: g_j,
                            field_methods: Default::default(),
                        };
                        if is_singlet {
                            d2_singlet.insert(n_est, dl);
                        } else {
                            d2_triplet.insert(n_est, dl);
                        }
                    }
                }
            }
            // Kuroda 2025 Table S7: coupled 174Yb 6snf 1F3 / 3F3 (7 channels; filled 4f^14 core => int mu = 1)
            if let Some(f3_model) = build_yb174_fano_model(rmu, 3, 0, 3.0) {
                let f3_roots = f3_model.solve_range(&data.species, 20.0, 78.0, 0.005);
                for lv in f3_roots {
                    let a_s0 = project_fano_alpha(&f3_model, &lv.channel_amps, 0);
                    let a_s1 = project_fano_alpha(&f3_model, &lv.channel_amps, 1);
                    let zo2 = a_s0 * a_s0 + a_s1 * a_s1;
                    if zo2 < 0.35 {
                        continue;
                    }
                    let is_singlet = a_s0.abs() >= a_s1.abs();
                    // Filled 4f^14 core shifts f-series defect by +1: mu(1F3) ~ 1.276, mu(3F3) ~ 1.072.
                    let mu_approx = if is_singlet { 1.276 } else { 1.072 };
                    let n_est = (lv.nu + mu_approx).round() as usize;
                    if n_est < 22 {
                        continue;
                    }
                    let g_j = a_s0 * a_s0 * lande_gj_ls(3, 0.0, 3.0)
                        + a_s1 * a_s1 * lande_gj_ls(3, 1.0, 3.0)
                        + (1.0 - zo2).max(0.0) * 1.05;
                    let dl = DivalentLevel {
                        methods: vec![Method::TwoElectronMqdt],
                        n: n_est,
                        l: 3,
                        s: if is_singlet { 0 } else { 1 },
                        j: 3.0,
                        energy_cm: lv.energy_cm,
                        binding_energy_cm: ip - lv.energy_cm,
                        nu: lv.nu,
                        quantum_defect: (n_est as f64) - lv.nu,
                        open_channel_fraction: zo2,
                        closed_channel_fractions: vec![(1.0 - zo2).max(0.0)],
                        closed_channel_amps: vec![],
                        ls_singlet_amp: a_s0,
                        ls_triplet_amp: a_s1,
                        lande_gj: g_j,
                        field_methods: Default::default(),
                    };
                    if is_singlet {
                        f3_singlet.entry(n_est).or_insert(dl);
                    } else {
                        f3_triplet.entry(n_est).or_insert(dl);
                    }
                }
            }
            // Kuroda 2025 Table S8: jj-coupled 174Yb 6sng +G4 (s=0) / -G4 (s=1)
            if let Some(g4_model) = build_yb174_fano_model(rmu, 4, 0, 4.0) {
                let g4_roots = g4_model.solve_range(&data.species, 20.0, 78.0, 0.005);
                let c_00 = u_ls_to_jj(0.0, 0.5, 0.5, 4.0, 0.5, 4.5, 4.0, 0.0, 4.0);
                let c_01 = u_ls_to_jj(0.0, 0.5, 0.5, 4.0, 0.5, 4.5, 4.0, 1.0, 4.0);
                let c_10 = u_ls_to_jj(0.0, 0.5, 0.5, 4.0, 0.5, 3.5, 4.0, 0.0, 4.0);
                let c_11 = u_ls_to_jj(0.0, 0.5, 0.5, 4.0, 0.5, 3.5, 4.0, 1.0, 4.0);
                for lv in g4_roots {
                    let a_92 = lv.channel_amps[0]; // (6s1/2)(ng9/2) -> +G4
                    let a_72 = lv.channel_amps[1]; // (6s1/2)(ng7/2) -> -G4
                    let zo2 = a_92 * a_92 + a_72 * a_72;
                    let n_est = (lv.nu + 0.026).round() as usize;
                    if n_est < 20 {
                        continue;
                    }
                    // Project jj amplitudes onto exact LS singlet/triplet amplitudes so reduced_e1/e2
                    // and diamagnetic couplings match exact Racah jj recoupling.
                    let a_s0 = c_00 * a_92 + c_10 * a_72;
                    let a_s1 = c_01 * a_92 + c_11 * a_72;
                    let is_plus = a_92.abs() >= a_72.abs();
                    let dl = DivalentLevel {
                        methods: vec![Method::TwoElectronMqdt],
                        n: n_est,
                        l: 4,
                        s: if is_plus { 0 } else { 1 },
                        j: 4.0,
                        energy_cm: lv.energy_cm,
                        binding_energy_cm: ip - lv.energy_cm,
                        nu: lv.nu,
                        quantum_defect: (n_est as f64) - lv.nu,
                        open_channel_fraction: zo2,
                        closed_channel_fractions: vec![],
                        closed_channel_amps: vec![],
                        ls_singlet_amp: a_s0,
                        ls_triplet_amp: a_s1,
                        lande_gj: lv.lande_gf,
                        field_methods: Default::default(),
                    };
                    if is_plus {
                        g4_plus.entry(n_est).or_insert(dl);
                    } else {
                        g4_minus.entry(n_est).or_insert(dl);
                    }
                }
            }
        }

        Ok(Self {
            data,
            allow_embedded_tables,
            cache_dir: None,
            #[cfg(feature = "dcb")]
            low_n_e1: Arc::default(),
            #[cfg(feature = "dcb")]
            low_n_e1_phases: Arc::default(),
            #[cfg(feature = "dcb")]
            closed_channel_e1: Arc::default(),
            single_ladders,
            yb_single_channel_ritz,
            yb_fano_overridden_single,
            yb_d2_from_fano,
            s0_fano_model,
            s0_singlet,
            d2_singlet,
            d2_triplet,
            p1_singlet,
            p1_triplet,
            f3_singlet,
            f3_triplet,
            g4_plus,
            g4_minus,
        })
    }

    /// Asymptotic high-`n` continuation beyond a precomputed MQDT ladder (`n > last.n`),
    /// preserving the last resolved quantum defect and normalized open-channel LS amplitudes.
    fn asymptotic_continuation(&self, last: &DivalentLevel, n: usize) -> DivalentLevel {
        let mu = last.quantum_defect;
        let nu = ((n as f64) - mu).max(1.2);
        let eb = self.data.r_mu_cm.value / (nu * nu);
        let norm = last.ls_singlet_amp.hypot(last.ls_triplet_amp);
        let (a_s0, a_s1) = if norm > 1.0e-12 {
            (last.ls_singlet_amp / norm, last.ls_triplet_amp / norm)
        } else if last.s == 0 {
            (1.0, 0.0)
        } else {
            (0.0, 1.0)
        };
        let lande_gj = a_s0 * a_s0 * lande_gj_ls(last.l, 0.0, last.j)
            + a_s1 * a_s1 * lande_gj_ls(last.l, 1.0, last.j);
        DivalentLevel {
            methods: vec![Method::TwoElectronMqdt],
            n,
            l: last.l,
            s: last.s,
            j: last.j,
            energy_cm: self.data.ip_cm.value - eb,
            binding_energy_cm: eb,
            nu,
            quantum_defect: mu,
            open_channel_fraction: 1.0,
            closed_channel_fractions: vec![],
            closed_channel_amps: vec![],
            ls_singlet_amp: a_s0,
            ls_triplet_amp: a_s1,
            lande_gj,
            field_methods: [("lande_gj".into(), vec![Method::AngularAlgebra])].into(),
        }
    }

    fn lookup_or_continue(
        &self,
        map: &BTreeMap<usize, DivalentLevel>,
        n: usize,
    ) -> Option<DivalentLevel> {
        if let Some(lv) = map.get(&n) {
            return Some(lv.clone());
        }
        let last = map.values().last()?;
        (n > last.n).then(|| self.asymptotic_continuation(last, n))
    }

    /// Predict a divalent bound level `(n, l, s, j)` with exact channel-mixing amplitudes and Lande `g_J`.
    pub fn level(&self, n: usize, l: usize, s: usize, j: f64) -> Result<DivalentLevel> {
        // Check cached 6-channel Fano 1S0 model first (falling back to local window solve above n=86).
        if l == 0 && s == 0 && j.abs() < 1.0e-6 {
            if let Some(lv) = self.s0_singlet.get(&n) {
                return Ok(lv.clone());
            }
            if n >= 16 {
                if let Some(s0_model) = self.s0_fano_model.as_ref() {
                    let nu_est = (n as f64) - 4.275;
                    let roots = s0_model.solve_range(
                        &self.data.species,
                        (nu_est - 0.45).max(11.4),
                        nu_est + 0.45,
                        0.005,
                    );
                    if let Some((_, a_s0, lv)) = roots
                        .into_iter()
                        .map(|lv| {
                            let a_s0 = project_fano_alpha(s0_model, &lv.channel_amps, 0);
                            (a_s0 * a_s0, a_s0, lv)
                        })
                        .filter(|(zo2, _, lv)| {
                            *zo2 >= 0.35 && (lv.nu + 4.275).round() as usize == n
                        })
                        .max_by(|a, b| a.0.total_cmp(&b.0))
                    {
                        return Ok(fano_s0_level_from_root(
                            self.data.ip_cm.value,
                            s0_model.e_ref_cm,
                            n,
                            a_s0,
                            &lv,
                        ));
                    }
                    if let Some(last) = self.s0_singlet.values().last() {
                        if n > last.n {
                            return Ok(self.asymptotic_continuation(last, n));
                        }
                    }
                }
            }
        }
        // Check coupled 1D2 / 3D2 first
        if l == 2 && (j - 2.0).abs() < 1.0e-6 {
            let map = if s == 0 { &self.d2_singlet } else { &self.d2_triplet };
            if let Some(lv) = map.get(&n) {
                return Ok(lv.clone());
            }
            if let Some(last) = map.values().last() {
                if n > last.n {
                    if !self.yb_d2_from_fano {
                        if let Some(cd) =
                            self.data.mqdt.as_ref().and_then(|m| m.coupled_d2.as_ref())
                        {
                            if let Some(lv) = solve_coupled_d2_high_n(
                                self.data.ip_cm.value,
                                self.data.r_mu_cm.value,
                                cd,
                                n,
                                s,
                                last,
                            ) {
                                return Ok(lv);
                            }
                        }
                    }
                    return Ok(self.asymptotic_continuation(last, n));
                }
            }
        }
        // Check coupled 1P1 / 3P1 (Peper 2025 Table S3 for Yb)
        if l == 1 && (j - 1.0).abs() < 1.0e-6 {
            let map = if s == 0 { &self.p1_singlet } else { &self.p1_triplet };
            if let Some(lv) = self.lookup_or_continue(map, n) {
                return Ok(lv);
            }
        }
        // Check coupled 1F3 / 3F3 (Kuroda 2025 Table S7 for Yb)
        if l == 3 && (j - 3.0).abs() < 1.0e-6 {
            let map = if s == 0 { &self.f3_singlet } else { &self.f3_triplet };
            if let Some(lv) = self.lookup_or_continue(map, n) {
                return Ok(lv);
            }
        }
        // Check jj-coupled +-G4 (Kuroda 2025 Table S8 for Yb; s=0 -> +G4, s=1 -> -G4)
        if l == 4 && (j - 4.0).abs() < 1.0e-6 {
            let map = if s == 0 { &self.g4_plus } else { &self.g4_minus };
            if let Some(lv) = self.lookup_or_continue(map, n) {
                return Ok(lv);
            }
        }
        // Check NIST low-lying valence anchors (e.g. 5_1S0, 5_3P1, 5_1P1, 6_1S0, 6_3P1)
        if let Some(ref mqdt) = self.data.mqdt {
            let lbl = format!("{}_{}{}{}", n, 2 * s + 1, l_letter(l), j.round() as i32);
            if let Some(&e_cm) = mqdt.low_n_levels_cm.get(&lbl) {
                let eb = (self.data.ip_cm.value - e_cm).max(1.0);
                let nu = (self.data.r_mu_cm.value / eb).sqrt();
                let (a_s0, a_s1) = if s == 0 { (1.0, 0.0) } else { (0.0, 1.0) };
                return Ok(DivalentLevel {
                    methods: vec![Method::StoredCatalog],
                    n,
                    l,
                    s,
                    j,
                    energy_cm: e_cm,
                    binding_energy_cm: eb,
                    nu,
                    quantum_defect: (n as f64) - nu,
                    open_channel_fraction: 1.0,
                    closed_channel_fractions: vec![],
                    closed_channel_amps: vec![],
                    ls_singlet_amp: a_s0,
                    ls_triplet_amp: a_s1,
                    lande_gj: lande_gj_ls(l, s as f64, j),
                    field_methods: [("lande_gj".into(), vec![Method::AngularAlgebra])].into(),
                });
            }
        }
        let key = (l, s, j.round() as i32);
        if let Some(map) = self.single_ladders.get(&key) {
            if let Some(lv) = map.get(&n) {
                return Ok(lv.clone());
            }
            if let Some(last) = map.values().last() {
                if n > last.n {
                    if let Some((mu_int, poly)) = self.yb_single_channel_ritz.get(&key) {
                        if let Some((nu, mu)) =
                            solve_single_channel_rydberg_ritz(n, l, *mu_int, poly)
                        {
                            let eb = self.data.r_mu_cm.value / (nu * nu);
                            let (a_s0, a_s1) = if s == 0 { (1.0, 0.0) } else { (0.0, 1.0) };
                            return Ok(DivalentLevel {
                                methods: vec![Method::TwoElectronMqdt],
                                n,
                                l,
                                s,
                                j,
                                energy_cm: self.data.ip_cm.value - eb,
                                binding_energy_cm: eb,
                                nu,
                                quantum_defect: mu,
                                open_channel_fraction: 1.0,
                                closed_channel_fractions: vec![],
                                closed_channel_amps: vec![],
                                ls_singlet_amp: a_s0,
                                ls_triplet_amp: a_s1,
                                lande_gj: lande_gj_ls(l, s as f64, j),
                                field_methods: [("lande_gj".into(), vec![Method::AngularAlgebra])]
                                    .into(),
                            });
                        }
                    } else if !self.yb_fano_overridden_single.contains(&key) {
                        if let Some(mqdt) = self.data.mqdt.as_ref() {
                            let skey = format!("{}{}{}", 2 * s + 1, l_letter(l), j.round() as i32);
                            if let Some(ser) = mqdt.single_series.get(&skey) {
                                let use_eip = mqdt.energy_scale == "e_ip";
                                if let Some(lv) = solve_single_series_high_n(
                                    self.data.ip_cm.value,
                                    self.data.r_mu_cm.value,
                                    use_eip,
                                    ser,
                                    n,
                                    last,
                                ) {
                                    return Ok(lv);
                                }
                            }
                        }
                    }
                    return Ok(self.asymptotic_continuation(last, n));
                }
            }
        }
        // High-L spectroscopic models & core-polarization fallback for l >= 3
        if l >= 3 && n > l {
            let ji = j.round() as usize;
            let series_key = format!("{}{}{}", 2 * s + 1, l_letter(l), ji);
            let rr_spec = self.data.mqdt.as_ref().and_then(|m| m.high_l_ritz.get(&series_key));
            let (nu, mu) = if let Some(spec) = rr_spec {
                let Some(pair) = solve_single_channel_rydberg_ritz(n, l, spec.mu_int, &spec.poly)
                else {
                    bail!("no MQDT channel for {} (n={n}, l={l}, s={s}, j={j})", self.data.species);
                };
                pair
            } else {
                // Non-penetrating Bockasten / Freeman-Kleppner core polarization + hydrogenic FS
                let ad = self.data.alpha_d_core_au.value;
                let aq = self.data.alpha_q_core_au.value;
                let jr_eff = if ji == l.saturating_sub(1) {
                    l as f64 - 0.5
                } else if ji == l + 1 || s == 0 {
                    l as f64 + 0.5
                } else {
                    l as f64 - 0.5
                };
                let mu_pol =
                    core_polarization_quantum_defect(n, l, ad, aq) + hydrogenic_fs_mu_shift(jr_eff);
                (((n as f64) - mu_pol).max(1.2), mu_pol)
            };
            let eb = self.data.r_mu_cm.value / (nu * nu);
            let (a_s0, a_s1) = if s == 0 { (1.0, 0.0) } else { (0.0, 1.0) };
            return Ok(DivalentLevel {
                methods: vec![if rr_spec.is_some() {
                    Method::RitzQuantumDefect
                } else {
                    Method::OneElectronModelPotential
                }],
                n,
                l,
                s,
                j,
                energy_cm: self.data.ip_cm.value - eb,
                binding_energy_cm: eb,
                nu,
                quantum_defect: mu,
                open_channel_fraction: 1.0,
                closed_channel_fractions: vec![],
                closed_channel_amps: vec![],
                ls_singlet_amp: a_s0,
                ls_triplet_amp: a_s1,
                lande_gj: lande_gj_ls(l, s as f64, j),
                field_methods: [("lande_gj".into(), vec![Method::AngularAlgebra])].into(),
            });
        }
        bail!("no MQDT channel for {} (n={n}, l={l}, s={s}, j={j})", self.data.species)
    }

    /// Predict each level in `n_min..=n_max`, preserving every requested `n` and any per-level error.
    pub fn series_results(
        &self,
        l: usize,
        s: usize,
        j: f64,
        n_min: usize,
        n_max: usize,
    ) -> Vec<(usize, Result<DivalentLevel>)> {
        (n_min..=n_max).map(|n| (n, self.level(n, l, s, j))).collect()
    }

    /// Predict a series from `n_min..=n_max`, returning only resolved levels and skipping any `n`
    /// where [`Self::level`] fails. Use [`Self::series_results`] to inspect per-`n` failures.
    pub fn series(
        &self,
        l: usize,
        s: usize,
        j: f64,
        n_min: usize,
        n_max: usize,
    ) -> Vec<DivalentLevel> {
        self.series_results(l, s, j, n_min, n_max)
            .into_iter()
            .filter_map(|(_, lv)| lv.ok())
            .collect()
    }

    /// Reduced E1 dipole matrix element `<lv1 || d || lv2>` in `e a0`.
    ///
    /// Correlated DEA/CI tables supply the signed amplitudes for tabulated pairs. A single gauge
    /// sign `s_u in {+1, -1}` is determined per state by aligning the spin-allowed transition graph
    /// with the channel-weighted MQDT Coulomb convention and bridging disconnected singlet/triplet
    /// components via canonical first-order spin-orbit mixing in the same `LS` gauge. Applying
    /// `s_u s_v d_uv` uniformly preserves Hermitian reciprocity and closed-loop invariance for both
    /// pure-DEA and mixed DEA+MQDT transition loops under arbitrary eigenstate rephasing.
    pub fn reduced_e1(&self, lv1: &DivalentLevel, lv2: &DivalentLevel) -> f64 {
        self.reduced_e1_with_source(lv1, lv2).0
    }

    #[cfg(feature = "dcb")]
    fn low_n_e1_state_phases(&self) -> &BTreeMap<String, f64> {
        self.low_n_e1_phases.get_or_init(|| {
            let Ok(table) = self.low_n_e1_table() else {
                return BTreeMap::new();
            };
            let n = table.states.len();
            let resolved: Vec<Option<(String, DivalentLevel)>> = table
                .states
                .iter()
                .map(|st| {
                    let label = st.label.as_ref()?;
                    let sp = crate::StateSpec::parse(label).ok()?;
                    let lv = self.level(sp.n, sp.l, sp.s.round() as usize, sp.j).ok()?;
                    Some((label.clone(), lv))
                })
                .collect();
            let mut adj: Vec<Vec<(usize, f64, f64)>> = vec![Vec::new(); n];
            let mut bridge_adj: Vec<Vec<(usize, f64, f64)>> = vec![Vec::new(); n];
            let mut opposing_bridge_adj: Vec<Vec<(usize, f64, f64)>> = vec![Vec::new(); n];
            let so_partner = |lv: &DivalentLevel| -> Option<(DivalentLevel, f64)> {
                if lv.l < 1 || (lv.j - lv.l as f64).abs() >= 1e-6 {
                    return None;
                }
                let l = lv.l as f64;
                let nu = if lv.nu.is_finite() && lv.nu > 1.0 { lv.nu } else { 1.0 };
                // Spin-orbit coupling `<^1L_L | H_SO | ^3L_L> = +(sqrt(L(L+1))/2) zeta(n, L)` in
                // cm^-1: prefer the Landé interval rule `(E(^3L_{L+1}) - E(^3L_{L-1})) / (L + 1/2)`
                // when the triplet multiplet is resolved (capturing `p`-vs-`d` core penetration),
                // falling back to hydrogenic `1 / (nu^3 L(L+1/2)(L+1))` scaling in partial catalogs.
                let zeta_cm = match (
                    self.level(lv.n, lv.l, 1, l + 1.0),
                    self.level(lv.n, lv.l, 1, l - 1.0),
                ) {
                    (Ok(hi), Ok(lo))
                        if (hi.energy_cm - lo.energy_cm).is_finite()
                            && hi.energy_cm > lo.energy_cm =>
                    {
                        (hi.energy_cm - lo.energy_cm) / (l + 0.5)
                    }
                    _ => 1000.0 / (nu.powi(3) * l * (l + 0.5) * (l + 1.0)),
                };
                let v_so = 0.5 * (l * (l + 1.0)).sqrt() * zeta_cm;
                let other_s = 1 - lv.s;
                if let Ok(partner) = self.level(lv.n, lv.l, other_s, lv.j) {
                    let de = lv.energy_cm - partner.energy_cm;
                    if de != 0.0 && de.is_finite() {
                        return Some((partner, v_so / de));
                    }
                }
                // Partial catalogs may omit the opposite-spin partner level (e.g. `{5_1S0, 5_3P1}`
                // or `{5_1P1, 4_3D2}`). Synthesize the same-shell pure-LS partner at `lv.nu` with
                // standard Hund's-rule singlet-above-triplet ordering (`E(S=0) > E(S=1)`) and a
                // consistent `10^4 / nu^3 cm^-1` exchange-splitting scale so every E1-allowed
                // intercombination edge bridges into the same global LS/MQDT gauge.
                let mut synth = lv.clone();
                synth.s = other_s;
                synth.ls_singlet_amp = if other_s == 0 { 1.0 } else { 0.0 };
                synth.ls_triplet_amp = if other_s == 1 { 1.0 } else { 0.0 };
                let de_synth = (if lv.s == 1 { -1.0 } else { 1.0 }) * 10_000.0 / nu.powi(3);
                Some((synth, v_so / de_synth))
            };
            for &(i, k, d_dea) in &table.amplitudes {
                if d_dea == 0.0 {
                    continue;
                }
                let (Some((_, lvi)), Some((_, lvk))) = (&resolved[i], &resolved[k]) else {
                    continue;
                };
                let coul = self.coulomb_e1(lvi, lvk);
                if coul != 0.0 {
                    let rel = if (coul < 0.0) == (d_dea < 0.0) { 1.0 } else { -1.0 };
                    let w = d_dea.abs();
                    adj[i].push((k, rel, w));
                    adj[k].push((i, rel, w));
                } else {
                    // Canonical first-order spin-orbit bridge between disconnected singlet and
                    // triplet components: in the LS frame used by `coulomb_e1` and the Fano MQDT
                    // models, `<^1L_L | H_SO | ^3L_L> = +(sqrt(L(L+1))/2) zeta > 0`, so mixing of
                    // `|n, L, S, J=L>` with its opposite-spin partner `|n, L, 1-S, J=L>` carries
                    // weight `v_so(L, nu) / (E(S) - E(1-S))`. Single-channel and agreeing-sign
                    // bridges take priority; opposing-sign edges serve as a deterministic fallback
                    // when no unambiguous bridge connects two components in a partial catalog.
                    let term_i = so_partner(lvi).and_then(|(pi, mix_w)| {
                        let c = self.coulomb_e1(&pi, lvk);
                        (c != 0.0).then_some(mix_w * c)
                    });
                    let term_k = so_partner(lvk).and_then(|(pk, mix_w)| {
                        let c = self.coulomb_e1(lvi, &pk);
                        (c != 0.0).then_some(mix_w * c)
                    });
                    let (target, opposing) = match (term_i, term_k) {
                        (Some(t), None) | (None, Some(t)) => (Some(t), false),
                        (Some(ti), Some(tk)) if (ti < 0.0) == (tk < 0.0) => (Some(ti + tk), false),
                        (Some(ti), Some(tk)) => {
                            let sum = ti + tk;
                            let resolved_t = if sum != 0.0 {
                                sum
                            } else if lvi.l <= lvk.l {
                                ti
                            } else {
                                tk
                            };
                            (Some(resolved_t), true)
                        }
                        (None, None) => (None, false),
                    };
                    if let Some(target_e1) = target {
                        let rel = if (target_e1 < 0.0) == (d_dea < 0.0) { 1.0 } else { -1.0 };
                        let w = d_dea.abs();
                        let dst = if opposing { &mut opposing_bridge_adj } else { &mut bridge_adj };
                        dst[i].push((k, rel, w));
                        dst[k].push((i, rel, w));
                    }
                }
            }
            for nbrs in &mut adj {
                nbrs.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
            }
            let mut signs = vec![0.0_f64; n];
            let mut queue = std::collections::VecDeque::new();
            let flood_spin_allowed =
                |signs: &mut [f64], queue: &mut std::collections::VecDeque<usize>| {
                    while let Some(u) = queue.pop_front() {
                        for &(v, rel, _) in &adj[u] {
                            if signs[v] == 0.0 {
                                signs[v] = signs[u] * rel;
                                queue.push_back(v);
                            }
                        }
                    }
                };
            let next_bridge = |edges: &[Vec<(usize, f64, f64)>], signs: &[f64]| {
                (0..n)
                    .filter(|&u| signs[u] != 0.0)
                    .flat_map(|u| {
                        edges[u]
                            .iter()
                            .filter(|&&(v, _, _)| signs[v] == 0.0)
                            .map(move |&(v, rel, w)| (u, v, rel, w))
                    })
                    .max_by(|a, b| {
                        a.3.total_cmp(&b.3).then_with(|| b.0.cmp(&a.0)).then_with(|| b.1.cmp(&a.1))
                    })
            };
            for start in 0..n {
                if signs[start] != 0.0 || resolved[start].is_none() {
                    continue;
                }
                signs[start] = 1.0;
                queue.push_back(start);
                flood_spin_allowed(&mut signs, &mut queue);
                while let Some((u, v, rel, _)) = next_bridge(&bridge_adj, &signs)
                    .or_else(|| next_bridge(&opposing_bridge_adj, &signs))
                {
                    signs[v] = signs[u] * rel;
                    queue.push_back(v);
                    flood_spin_allowed(&mut signs, &mut queue);
                }
            }
            let mut phases = BTreeMap::new();
            for (idx, item) in resolved.into_iter().enumerate() {
                if let Some((label, _)) = item {
                    phases.insert(label, if signs[idx] < 0.0 { -1.0 } else { 1.0 });
                }
            }
            phases
        })
    }

    fn resolve_e1_dispatch(
        &self,
        lv1: &DivalentLevel,
        lv2: &DivalentLevel,
        coulomb: impl FnOnce(&DivalentLevel, &DivalentLevel) -> f64,
    ) -> (f64, E1Source) {
        let (source, amplitude) = self.e1_dispatch(lv1, lv2);
        let d = match (source, amplitude) {
            #[cfg(feature = "dcb")]
            (E1Source::DeaEomCcsd | E1Source::Ci, Some(d)) => {
                let phases = self.low_n_e1_state_phases();
                let s1 = phases.get(&lv1.display_label()).copied().unwrap_or(1.0);
                let s2 = phases.get(&lv2.display_label()).copied().unwrap_or(1.0);
                s1 * s2 * d
            }
            (_, Some(d)) => d,
            (_, None) => coulomb(lv1, lv2),
        };
        (d, source)
    }

    fn reduced_e1_with_source(&self, lv1: &DivalentLevel, lv2: &DivalentLevel) -> (f64, E1Source) {
        self.resolve_e1_dispatch(lv1, lv2, |a, b| self.coulomb_e1(a, b))
    }

    fn reduced_e1_with_source_cached(
        &self,
        lv1: &DivalentLevel,
        lv2: &DivalentLevel,
        rad_cache: &mut RydbergRadialCache,
    ) -> (f64, E1Source) {
        self.resolve_e1_dispatch(lv1, lv2, |a, b| self.coulomb_e1_cached(a, b, rad_cache))
    }

    /// Report the source selected for the same pair by [`Self::reduced_e1`].
    pub fn e1_source(&self, lv1: &DivalentLevel, lv2: &DivalentLevel) -> E1Source {
        self.e1_dispatch(lv1, lv2).0
    }

    /// Reason the low-`n` `DEA-EOM-CCSD` table was unavailable, if already requested.
    pub fn e1_table_error(&self) -> Option<&str> {
        #[cfg(feature = "dcb")]
        {
            self.low_n_e1.get()?.as_ref().err().map(String::as_str)
        }
        #[cfg(not(feature = "dcb"))]
        {
            None
        }
    }

    #[cfg(feature = "dcb")]
    fn low_n_e1_table(&self) -> &Result<LowNE1Table, String> {
        let levels =
            &self.data.mqdt.as_ref().expect("divalent atom requires MQDT data").low_n_levels_cm;
        self.low_n_e1.get_or_init(|| {
            solve_low_n_e1_cached(
                self.data.atomic_number(),
                self.data.mass_amu.value.round() as u32,
                Some(levels),
                &LowNE1Config::default(),
                self.cache_dir.as_deref(),
            )
        })
    }

    pub fn has_low_n_catalog_level(&self, lv: &DivalentLevel) -> bool {
        low_n_e1_supported(self.data.atomic_number())
            && self
                .data
                .mqdt
                .as_ref()
                .is_some_and(|mqdt| mqdt.low_n_levels_cm.contains_key(&lv.display_label()))
    }

    /// Populate the correlated four-component `DEA-EOM-CCSD` Landé `g_J` factor for a low-lying
    /// valence level with `J > 0` when supported (capturing intermediate-coupling and core-excited
    /// perturber mixing such as `174Yb 6s6p 1P1 / 4f^{13} 5d 6s^2`). Leaves `J = 0`, Rydberg
    /// levels, and unsupported species untouched; surfaces solver or state-identification failures
    /// as `Err` rather than silently retaining an LS-coupling fallback.
    pub fn resolve_correlated_gj(&self, lv: &mut DivalentLevel) -> Result<()> {
        if lv.j <= 0.0 || !self.has_low_n_catalog_level(lv) {
            return Ok(());
        }
        #[cfg(feature = "dcb")]
        {
            let label = lv.display_label();
            let table = self.low_n_e1_table().as_ref().map_err(|err| {
                anyhow::anyhow!(
                    "correlated Lande g_J for {} {label} unavailable: {err}",
                    self.data.species
                )
            })?;
            let gj = table.lande_gj(&label).ok_or_else(|| {
                anyhow::anyhow!(
                    "correlated Lande g_J for {} {label} missing from {} table",
                    self.data.species,
                    table.method().display_name()
                )
            })?;
            lv.lande_gj = gj;
            lv.field_methods.insert("lande_gj".into(), vec![table.method()]);
            Ok(())
        }
        #[cfg(not(feature = "dcb"))]
        {
            anyhow::bail!(
                "correlated Lande g_J for {} {} requires the `dcb` feature",
                self.data.species,
                lv.display_label()
            )
        }
    }

    /// Conditionally resolve correlated Landé `g_J` on native builds (skipped on `wasm32` to keep
    /// interactive browser sweeps free of heavy four-component core solves).
    pub(crate) fn resolve_correlated_gj_native(
        &self,
        enabled: bool,
        lv: &mut DivalentLevel,
    ) -> Result<()> {
        #[cfg(all(feature = "dcb", not(target_arch = "wasm32")))]
        if enabled {
            self.resolve_correlated_gj(lv)?;
        }
        #[cfg(not(all(feature = "dcb", not(target_arch = "wasm32"))))]
        let _ = (enabled, lv);
        Ok(())
    }

    fn e1_dispatch(&self, lv1: &DivalentLevel, lv2: &DivalentLevel) -> (E1Source, Option<f64>) {
        if lv1.l.abs_diff(lv2.l) != 1
            || (lv1.j - lv2.j).abs() > 1.0 + 1.0e-9
            || (lv1.j == 0.0 && lv2.j == 0.0)
        {
            return (E1Source::Coulomb, Some(0.0));
        }
        let levels =
            &self.data.mqdt.as_ref().expect("divalent atom requires MQDT data").low_n_levels_cm;
        let (a, b) = (lv1.display_label(), lv2.display_label());
        let (low_a, low_b) = (levels.contains_key(&a), levels.contains_key(&b));
        #[cfg(feature = "dcb")]
        if low_a && low_b {
            if let Ok(table) = self.low_n_e1_table() {
                if let Some(d) = table.amplitude(&a, &b) {
                    let source = match table.method() {
                        Method::DcbCi => E1Source::Ci,
                        _ => E1Source::DeaEomCcsd,
                    };
                    return (source, Some(d));
                }
            }
        }
        if let Some(d_known) = self.low_lying_resonance_e1(lv1, lv2) {
            return (E1Source::StoredLiterature, Some(d_known));
        }
        (if low_a || low_b { E1Source::CoulombLowLevel } else { E1Source::Coulomb }, None)
    }

    fn is_closed_ground_s2(&self, lv: &DivalentLevel) -> bool {
        lv.n == self.ground_n() && lv.l == 0 && lv.s == 0 && lv.j.abs() < 1.0e-6
    }

    /// Exact fermionic equivalent-electron factor for one-body multipole transitions between the
    /// closed-shell ground state `|n_g s^2 ^1S_0>` and a singly-excited state `|n_g s nl ^1L_J>`.
    fn equiv_electron_factor(&self, lv1: &DivalentLevel, lv2: &DivalentLevel) -> f64 {
        if self.is_closed_ground_s2(lv1) ^ self.is_closed_ground_s2(lv2) {
            std::f64::consts::SQRT_2
        } else {
            1.0
        }
    }

    fn coulomb_e1_angular(&self, lv1: &DivalentLevel, lv2: &DivalentLevel) -> f64 {
        let ang_s0 =
            lv1.ls_singlet_amp * lv2.ls_singlet_amp * ck_lsj(lv1.l, 0.0, lv1.j, lv2.l, lv2.j, 1);
        let ang_s1 =
            lv1.ls_triplet_amp * lv2.ls_triplet_amp * ck_lsj(lv1.l, 1.0, lv1.j, lv2.l, lv2.j, 1);
        ang_s0 + ang_s1
    }

    fn coulomb_e1(&self, lv1: &DivalentLevel, lv2: &DivalentLevel) -> f64 {
        let ang_tot = self.coulomb_e1_angular(lv1, lv2);
        if ang_tot.abs() < 1.0e-12 {
            return 0.0;
        }
        let rad = radial_e1_rydberg(lv1.nu, lv1.l, lv2.nu, lv2.l, 0.0);
        self.equiv_electron_factor(lv1, lv2) * ang_tot * rad
    }

    fn coulomb_e1_cached(
        &self,
        lv1: &DivalentLevel,
        lv2: &DivalentLevel,
        rad_cache: &mut RydbergRadialCache,
    ) -> f64 {
        let ang_tot = self.coulomb_e1_angular(lv1, lv2);
        if ang_tot.abs() < 1.0e-12 {
            return 0.0;
        }
        let rad = rad_cache.radial_rk(lv1.nu, lv1.l, lv2.nu, lv2.l, 1);
        self.equiv_electron_factor(lv1, lv2) * ang_tot * rad
    }

    /// Channel-weighted MQDT reduced E2 quadrupole matrix element `<lv1 || Q || lv2>` in `e a0^2`,
    /// dispatching to the correlated `DEA-EOM-CCSD`/CI table for tabulated low-`n` catalog pairs.
    pub fn reduced_e2(&self, lv1: &DivalentLevel, lv2: &DivalentLevel) -> f64 {
        self.reduced_e2_with_method(lv1, lv2).0
    }

    /// Reduced E2 quadrupole matrix element `<lv1 || Q || lv2>` in `e a0^2` paired with its method.
    pub fn reduced_e2_with_method(
        &self,
        lv1: &DivalentLevel,
        lv2: &DivalentLevel,
    ) -> (f64, Method) {
        #[cfg(feature = "dcb")]
        if self.has_low_n_catalog_level(lv1) && self.has_low_n_catalog_level(lv2) {
            if let Ok(table) = self.low_n_e1_table() {
                let (l1, l2) = (lv1.display_label(), lv2.display_label());
                if let Some(q) = table.e2_amplitude(&l1, &l2) {
                    let phases = self.low_n_e1_state_phases();
                    let s1 = phases.get(&l1).copied().unwrap_or(1.0);
                    let s2 = phases.get(&l2).copied().unwrap_or(1.0);
                    return (s1 * s2 * q, table.method());
                }
            }
        }
        let dl = lv1.l.abs_diff(lv2.l);
        if (dl != 0 && dl != 2)
            || (lv1.l == 0 && lv2.l == 0)
            || (lv1.j - lv2.j).abs() > 2.0 + 1.0e-9
        {
            return (0.0, Method::CoulombRadial);
        }
        let ang_s0 =
            lv1.ls_singlet_amp * lv2.ls_singlet_amp * ck_lsj(lv1.l, 0.0, lv1.j, lv2.l, lv2.j, 2);
        let ang_s1 =
            lv1.ls_triplet_amp * lv2.ls_triplet_amp * ck_lsj(lv1.l, 1.0, lv1.j, lv2.l, lv2.j, 2);
        let ang_tot = ang_s0 + ang_s1;
        if ang_tot.abs() < 1.0e-12 {
            return (0.0, Method::CoulombRadial);
        }
        let rad = radial_e2_rydberg(lv1.nu, lv1.l, lv2.nu, lv2.l, 0.0);
        (self.equiv_electron_factor(lv1, lv2) * ang_tot * rad, Method::CoulombRadial)
    }

    fn low_lying_resonance_e1(&self, lv1: &DivalentLevel, lv2: &DivalentLevel) -> Option<f64> {
        if !self.allow_embedded_tables {
            return None;
        }
        #[cfg(not(feature = "embedded-data"))]
        {
            let _ = (lv1, lv2);
            None
        }
        #[cfg(feature = "embedded-data")]
        {
            let (a, b) = if lv1.energy_cm <= lv2.energy_cm { (lv1, lv2) } else { (lv2, lv1) };
            let key = format!("{}-{}", a.display_label(), b.display_label());
            self.data.mqdt.as_ref().and_then(|m| m.low_n_e1_au.get(&key).copied())
        }
    }

    /// Explicit provenance for the selected E1 amplitude.
    pub fn provenance_for_e1(
        &self,
        lv1: &DivalentLevel,
        lv2: &DivalentLevel,
    ) -> crate::provenance::CalculationProvenance {
        let nuc = format!(
            "Z={}, mass={:.6} u, I={:.1}",
            self.data.atomic_number(),
            self.data.mass_amu.value,
            self.data.nuclear_spin_i.value
        );
        let source = self.e1_source(lv1, lv2);
        if source == E1Source::StoredLiterature {
            crate::provenance::CalculationProvenance::published_reference(
                nuc,
                "embedded low-n resonance E1 reference table (Porsev/Safronova/Beloy)",
            )
        } else {
            let src = if self.allow_embedded_tables {
                crate::provenance::ElectronicDataSource::EmbeddedCatalog
            } else {
                crate::provenance::ElectronicDataSource::SuppliedExternal
            };
            let method = match source {
                E1Source::DeaEomCcsd => "four-component relativistic DEA-EOM-CCSD(2p+3p1h) on the X^{2+} CCSD core with (4p2h) IP hole self-energy and MP2 CBS remainder",
                E1Source::Ci => "four-component relativistic two-electron CI in a Dirac-Fock B-spline basis (coreless limit)",
                E1Source::CoulombLowLevel => "one-electron Coulomb integral used for a low-lying level, outside its tested range",
                _ => "channel-weighted MQDT + Simpson Numerov E1 integral",
            };
            crate::provenance::CalculationProvenance::measured_assisted(
                src,
                nuc,
                Some(method.to_string()),
            )
        }
    }

    /// Ground valence principal quantum number (`3` for Mg, `4` for Ca, `5` for Sr, `6` for Ba/Yb).
    pub fn ground_n(&self) -> usize {
        self.data.ground_valence_n()
    }

    /// Compute broad (`1S0 -> 1P1`) and narrow-line intercombination (`1S0 -> 3P1`) MOT
    /// cooling parameters (`lambda`, `Gamma/2pi`, `I_sat`, `v_rec`, `T_D`, `T_r`, `a_max`).
    pub fn compute_cooling_properties(&self) -> Result<CoolingResult> {
        const AMU_KG: f64 = 1.660_539_066_60e-27;
        const KB_SI: f64 = 1.380_649e-23;
        let ng = self.ground_n();
        let lvg = self.level(ng, 0, 0, 0.0)?;
        let mass_kg = self.data.mass_amu.value * AMU_KG;
        let hbar_si = H_SI / (2.0 * PI);

        let mut transitions = Vec::with_capacity(2);
        for (label, s_up, upper_tag) in [
            ("Broad (1P1)", 0usize, format!("{ng}_1P1")),
            ("Narrow (3P1)", 1usize, format!("{ng}_3P1")),
        ] {
            let Ok(lve) = self.level(ng, 1, s_up, 1.0) else {
                continue;
            };
            let omega_au = (lve.energy_au() - lvg.energy_au()).abs();
            if omega_au <= 0.0 {
                continue;
            }
            let wavelength_vac_nm = omega_au_to_wavelength_nm(omega_au);
            let lambda_m = wavelength_vac_nm * 1.0e-9;
            let frequency_thz = (C_SI / lambda_m) * 1.0e-12;
            let (d_red, source) = self.reduced_e1_with_source(&lvg, &lve);
            let d_red = d_red.abs();
            if d_red <= 0.0 {
                continue;
            }
            let gamma_au = (4.0 * omega_au.powi(3) / (3.0 * C_AU.powi(3))) * d_red * d_red / 3.0;
            let gamma_s_inv = gamma_au / TIME_AU_S;
            let gamma_mhz = gamma_s_inv / (2.0 * PI) * 1.0e-6;
            let lifetime_ns = 1.0e9 / gamma_s_inv;
            let i_sat_mw_cm2 = (PI * H_SI * C_SI * gamma_s_inv / (3.0 * lambda_m.powi(3))) * 0.1;
            let v_recoil_m_s = H_SI / (mass_kg * lambda_m);
            let v_recoil_mm_s = v_recoil_m_s * 1.0e3;
            let t_doppler_uk = (hbar_si * gamma_s_inv / (2.0 * KB_SI)) * 1.0e6;
            let t_recoil_uk = (mass_kg * v_recoil_m_s * v_recoil_m_s / KB_SI) * 1.0e6;
            let a_max_km_s2 = (v_recoil_m_s * gamma_s_inv / 2.0) * 1.0e-3;

            let energy = Method::combine(&lvg.methods, &lve.methods);
            let matrix = crate::fields::radial_methods(&energy, source.method());
            transitions.push(CoolingTransition {
                methods: Method::combine(&energy, &matrix),
                field_methods: crate::fields::cooling_field_methods(&energy, matrix),
                label: label.to_string(),
                lower_state: format!("{ng}_1S0"),
                upper_state: upper_tag,
                wavelength_vac_nm,
                frequency_thz,
                reduced_e1_ea0: d_red,
                gamma_mhz,
                lifetime_ns,
                i_sat_mw_cm2,
                v_recoil_mm_s,
                t_doppler_uk,
                t_recoil_uk,
                a_max_km_s2,
            });
        }
        if transitions.is_empty() {
            bail!("no cooling transitions available for divalent species {}", self.data.species);
        }
        let i_nuc = self.data.nuclear_spin_i.value;
        let cycling_transition = format!("{ng}_1S0 -> {ng}_1P1 (broad) + {ng}_3P1 (narrow MOT)");
        Ok(CoolingResult {
            methods: vec![Method::StoredCatalog],
            species: self.data.species.clone(),
            mass_amu: self.data.mass_amu.value,
            nuclear_spin_i: i_nuc,
            hfs_ghz: 0.0,
            cycling_transition,
            transitions,
        })
    }

    /// Single-photon `E1` or `E2` transition properties and optional Rabi frequency for a divalent pair of states.
    pub fn compute_single_photon_drive(
        &self,
        lv1: &DivalentLevel,
        lv2: &DivalentLevel,
        multipole: &str,
        e_field_v_m: Option<f64>,
    ) -> SinglePhotonDriveResult {
        let energy_methods = Method::combine(&lv1.methods, &lv2.methods);
        let e1 = lv1.energy_au();
        let e2 = lv2.energy_au();
        let omega_au = (e2 - e1).abs();
        let freq_ghz = omega_au * HA_TO_GHZ;
        let wl_nm = omega_au_to_wavelength_nm(omega_au);
        let j_upper = if e2 >= e1 { lv2.j } else { lv1.j };

        let is_e2 = multipole.eq_ignore_ascii_case("e2");
        let k_rank = if is_e2 { 2usize } else { 1usize };

        let (reduced_me_au, reduced_me_unit, einstein_a_s_inv, matrix_method) = if is_e2 {
            let (q, matrix_method) = self.reduced_e2_with_method(lv1, lv2);
            let a = (omega_au.powi(5) / (15.0 * C_AU.powi(5) * (2.0 * j_upper + 1.0) * TIME_AU_S))
                * q
                * q;
            (q, "e a0^2".to_string(), a, matrix_method)
        } else {
            let (d, source) = self.reduced_e1_with_source(lv1, lv2);
            let a = (4.0 / (3.0 * C_AU.powi(3) * (2.0 * j_upper + 1.0) * TIME_AU_S))
                * omega_au.powi(3)
                * d
                * d;
            (d, "e a0".to_string(), a, source.method())
        };

        let j1_i = lv1.j.round() as i32;
        let j2_i = lv2.j.round() as i32;
        let mut max_3j = 0.0_f64;
        for m1 in -j1_i..=j1_i {
            for m2 in -j2_i..=j2_i {
                let q = m1 - m2;
                if q.abs() <= k_rank as i32 {
                    let w =
                        wigner3j(lv1.j, k_rank as f64, lv2.j, -(m1 as f64), q as f64, m2 as f64)
                            .abs();
                    if w > max_3j {
                        max_3j = w;
                    }
                }
            }
        }
        let max_m_coupling_au = max_3j * reduced_me_au.abs();

        let (intensity_mw_cm2, omega_rabi_mhz, pi_pulse_us) = if let Some(ef) = e_field_v_m {
            let ef_abs = ef.abs();
            let intensity = 0.5 * C_SI * EPS0_SI * ef_abs * ef_abs * 0.1;
            let rabi_mhz = if is_e2 {
                let k_si = if wl_nm.is_finite() && wl_nm > 0.0 {
                    2.0 * PI / (wl_nm * 1.0e-9)
                } else {
                    0.0
                };
                (k_si * ef_abs * E_CHARGE_SI * A0_M * A0_M * max_m_coupling_au
                    / (2.0 * 6.0_f64.sqrt() * H_SI))
                    * 1.0e-6
            } else {
                (max_m_coupling_au * E_CHARGE_SI * A0_M * ef_abs / H_SI) * 1.0e-6
            };
            let t_pi = if rabi_mhz > 0.0 { 0.5 / rabi_mhz } else { f64::INFINITY };
            (Some(intensity), Some(rabi_mhz), Some(t_pi))
        } else {
            (None, None, None)
        };

        let matrix_methods = crate::fields::radial_methods(&energy_methods, matrix_method);
        SinglePhotonDriveResult {
            energy_methods,
            matrix_methods,
            species: self.data.species.clone(),
            state1: lv1.display_label(),
            state2: lv2.display_label(),
            multipole: if is_e2 { "E2".to_string() } else { "E1".to_string() },
            frequency_ghz: freq_ghz,
            wavelength_nm: wl_nm,
            reduced_me_au,
            reduced_me_unit,
            max_m_coupling_au,
            einstein_a_s_inv,
            e_field_v_m,
            intensity_mw_cm2,
            omega_rabi_mhz,
            pi_pulse_us,
        }
    }
}

impl DivalentAtom {
    /// Dynamic scalar polarizabilities `(alpha_1S0, alpha_3P0)` in `a0^3` at `wavelength_nm`
    /// (`0.0` for DC static) using published Safronova 2013 (`Sr`) and Beloy 2012 (`Yb`)
    /// CI+all-order dipole sums. Disabled in data-free builds (`--no-default-features`) or
    /// when constructed via [`Self::new_data_free`].
    pub fn dynamic_polarizability_clock_au(&self, wavelength_nm: f64) -> Result<(f64, f64)> {
        if !self.allow_embedded_tables {
            bail!(
                "published clock polarizability tables are disabled in data-free mode for {}; use ab_initio_ci_rpa (--ab-initio-ci) or 4c --divalent-clock instead",
                self.data.species
            );
        }
        #[cfg(not(feature = "embedded-data"))]
        {
            let _ = wavelength_nm;
            bail!(
                "published clock polarizability tables are not compiled into this data-free build; use --ab-initio-ci or --divalent-clock"
            );
        }
        #[cfg(feature = "embedded-data")]
        {
            let tbl = self
                .data
                .mqdt
                .as_ref()
                .and_then(|m| m.clock_polarizability.as_ref())
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "clock polarizability table not available in catalog for {}; pass --ab-initio-ci for first-principles two-electron CI+RPA",
                        self.data.species
                    )
                })?;
            // Atomic-unit polarizability (e^2 a0^2 / E_h) and tabulated atomic-unit transition
            // energies use the CODATA Hartree E_h = 2 R_inf h c = HA_TO_CM, not reduced-mass 2 R_mu.
            let h_cm = HA_TO_CM;
            let w_cm = if wavelength_nm <= 0.0 { 0.0 } else { 1.0e7 / wavelength_nm };
            let w = w_cm / h_cm;

            let s0_tail_ratio = if let Some(pole_cm) = tbl.s0_tail_pole_cm {
                w_cm / pole_cm
            } else if let Some(pole_au) = tbl.s0_tail_pole_au {
                w / pole_au
            } else {
                0.0
            };
            let mut a_1s0 = tbl.s0_core_au + tbl.s0_tail_au / (1.0 - s0_tail_ratio.powi(2));
            for &[dw_cm, d] in &tbl.s0_lines_cm_d {
                let wt = dw_cm / h_cm;
                a_1s0 += (2.0 / 3.0) * d * d * wt / (wt * wt - w * w);
            }
            for &[wi, a0] in &tbl.s0_lines_au_a0 {
                a_1s0 += a0 * wi * wi / (wi * wi - w * w);
            }

            let mut a_3p0 =
                tbl.p0_core_au + tbl.p0_tail_au / (1.0 - (w_cm / tbl.p0_tail_pole_cm).powi(2));
            for &[e_upper_cm, d] in &tbl.p0_lines_upper_cm_d {
                let wt = (e_upper_cm - tbl.e_3p0_cm) / h_cm;
                a_3p0 += (2.0 / 3.0) * d * d * wt / (wt * wt - w * w);
            }
            Ok((a_1s0, a_3p0))
        }
    }

    /// Compute clock magic wavelength in nm for `1S0 - 3P0` using catalogued published
    /// CI+all-order dipole sums (transparently labeled `InputMode::PublishedReference`;
    /// disabled in data-free builds).
    pub fn clock_magic_wavelength_nm(&self) -> Result<(f64, &str)> {
        if !self.allow_embedded_tables {
            bail!(
                "published clock magic tables are disabled in data-free mode for {}; pass --ab-initio-ci or run `fugu dcb --divalent-clock`",
                self.data.species
            );
        }
        let tbl = self
            .data
            .mqdt
            .as_ref()
            .and_then(|m| m.clock_polarizability.as_ref())
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "clock magic polarizability table not available for {}; pass --ab-initio-ci for first-principles two-electron CI+RPA across Mg, Ca, Sr, Ba, Yb, or any Z",
                    self.data.species
                )
            })?;
        let w_magic = brentq(
            |w_cm| {
                let (a1, a3) = self.dynamic_polarizability_clock_au(1.0e7 / w_cm).unwrap();
                a1 - a3
            },
            tbl.magic_bracket_cm[0],
            tbl.magic_bracket_cm[1],
            1.0e-10,
        );
        Ok((1.0e7 / w_magic, tbl.source.as_str()))
    }

    /// Explicit provenance record for the tabulated clock-magic reproduction path.
    pub fn provenance_for_clock_magic_reference(
        &self,
        citation: &str,
    ) -> crate::provenance::CalculationProvenance {
        crate::provenance::CalculationProvenance::published_reference(
            format!("Z={}, mass={:.6} u", self.data.atomic_number(), self.data.mass_amu.value),
            citation,
        )
    }

    /// Run the first-principles two-electron valence `CI + MBPT(GW) + TDHF-RPA` solver (#7)
    /// for this divalent species, optionally passing published NIST low-`n` excitation energies
    /// (zero dipole tables) for energy-calibrated clock magic wavelength evaluation.
    pub fn ab_initio_ci_rpa(
        &self,
        compute_magic: bool,
        use_nist_energies: bool,
        cache_dir: Option<&std::path::Path>,
    ) -> Result<crate::ci_rpa::CiRpaResult> {
        let lvls = if use_nist_energies {
            self.data.mqdt.as_ref().map(|m| &m.low_n_levels_cm)
        } else {
            None
        };
        crate::ci_rpa::solve_divalent_ci_rpa_cached(
            self.data.z.value,
            compute_magic,
            lvls,
            cache_dir,
        )
    }

    /// Frequency difference in GHz between two divalent levels.
    pub fn transition_ghz(&self, lv1: &DivalentLevel, lv2: &DivalentLevel) -> f64 {
        (lv2.energy_cm - lv1.energy_cm).abs() * CM_TO_GHZ
    }

    /// Add first-principles ab initio radiative and BBR decay contributions from closed-channel
    /// perturber admixtures present in `lv0`.
    #[cfg(not(feature = "dcb"))]
    fn add_closed_channel_decay(
        &self,
        lv0: &DivalentLevel,
        _temperature_k: f64,
        _rate_rad: &mut f64,
        _rate_bbr: &mut f64,
        _channels: &mut Vec<DecayChannel>,
    ) -> Result<()> {
        let max_closed = lv0.closed_channel_fractions.iter().copied().fold(0.0_f64, f64::max);
        if max_closed > 1.0e-5
            && closed_channel_e1_supported(self.data.atomic_number())
            && self.data.mqdt.is_some()
        {
            bail!(
                "lifetime for {} {} requires closed-channel perturber E1 decay (max closed admixture {:.2e}), which requires the `dcb` feature",
                self.data.species,
                lv0.display_label(),
                max_closed
            );
        }
        Ok(())
    }

    #[cfg(feature = "dcb")]
    fn add_closed_channel_decay(
        &self,
        lv0: &DivalentLevel,
        temperature_k: f64,
        rate_rad: &mut f64,
        rate_bbr: &mut f64,
        channels: &mut Vec<DecayChannel>,
    ) -> Result<()> {
        if lv0.closed_channel_fractions.iter().all(|&f| f <= 1.0e-5) {
            return Ok(());
        }
        if !closed_channel_e1_supported(self.data.atomic_number()) {
            return Ok(());
        }
        let Some(mqdt) = self.data.mqdt.as_ref() else {
            return Ok(());
        };
        let table = self.closed_channel_e1.get_or_init(|| {
            solve_closed_channel_e1_cached(
                self.data.atomic_number(),
                self.data.mass_amu.value.round() as u32,
                self.data.ip_cm.value,
                &self.data.excited_core_thresholds_cm,
                &ClosedChannelE1Config::default(),
                self.cache_dir.as_deref(),
            )
        });
        let Ok(table) = table.as_ref() else {
            return Ok(());
        };

        let ex = &self.data.excited_core_thresholds_cm;
        let pref_a = e1_rate_prefactor(lv0.j);
        let energy_methods = Method::combine(&lv0.methods, &[Method::DcbCi]);
        let mut push_rate = |f_idx: usize, d_sq: f64| {
            if d_sq <= 1.0e-14 {
                return;
            }
            let f = &table.finals[f_idx];
            let de_cm = lv0.energy_cm - f.e_cm;
            let omega = de_cm.abs() / HA_TO_CM;
            if omega < 1.0e-10 {
                return;
            }
            let a_rate = pref_a * omega.powi(3) * d_sq;
            let par = if f.parity == 0 { "e" } else { "o" };
            let lbl = format!("ci_J{}{}_r{}", f.j, par, f.root);
            if de_cm > 0.0 {
                *rate_rad += a_rate;
                channels.push(DecayChannel {
                    energy_methods: energy_methods.clone(),
                    matrix_method: Some(Method::DcbCi),
                    e1_source: Some(E1Source::Ci),
                    final_state: lbl.clone(),
                    frequency_ghz: omega * HA_TO_GHZ,
                    rate_s_inv: a_rate,
                    kind: "spontaneous".to_string(),
                });
            }
            if temperature_k > 0.0 {
                let x = omega / (KB_AU_PER_K * temperature_k);
                if x < 50.0 {
                    let bbr_r = a_rate / x.exp_m1();
                    *rate_bbr += bbr_r;
                    if bbr_r > 0.0 {
                        channels.push(DecayChannel {
                            energy_methods: energy_methods.clone(),
                            matrix_method: Some(Method::DcbCi),
                            e1_source: Some(E1Source::Ci),
                            final_state: lbl,
                            frequency_ghz: omega * HA_TO_GHZ,
                            rate_s_inv: bbr_r,
                            kind: if de_cm < 0.0 {
                                "bbr_absorb".to_string()
                            } else {
                                "bbr_stim_emit".to_string()
                            },
                        });
                    }
                }
            }
        };

        let j_i = lv0.j.round() as usize;
        let parity = lv0.l % 2;

        // Case 1: Six-channel coupled D2 (`J=2`, even): channels 0 & 1 form a fine-structure
        // `(d_{5/2} ns, d_{3/2} ns)` doublet combined coherently with exact signed MQDT amplitudes;
        // remaining uncoupled closed channels (`p np 1D2`, `d^2 3P2`) are added gauge-invariantly.
        if lv0.l == 2 && j_i == 2 {
            if let Some(cd) = mqdt.coupled_d2.as_ref() {
                if cd.mode == "six_channel"
                    && cd.closed_thresholds_cm.len() == lv0.closed_channel_fractions.len()
                    && lv0.closed_channel_amps.len() == lv0.closed_channel_fractions.len()
                {
                    let mut start_single = 0usize;
                    if cd.closed_thresholds_cm.len() >= 2
                        && classify_threshold_core(cd.closed_thresholds_cm[0], ex)
                            == Some((2, Some(-3)))
                        && classify_threshold_core(cd.closed_thresholds_cm[1], ex)
                            == Some((2, Some(2)))
                    {
                        if let Some(ch) = table.channel(&ClosedChannelKey::CoupledDsDoubletJ2) {
                            let (z0, z1) = (lv0.closed_channel_amps[0], lv0.closed_channel_amps[1]);
                            for &(f_idx, d0, d1) in &ch.coupled_dipoles {
                                let d_eff = z0 * d0 + z1 * d1;
                                push_rate(f_idx, d_eff * d_eff);
                            }
                        }
                        start_single = 2;
                    }
                    for c in start_single..cd.closed_thresholds_cm.len() {
                        let w_c = lv0.closed_channel_fractions[c];
                        if w_c <= 1.0e-8 {
                            continue;
                        }
                        let key = match classify_threshold_core(cd.closed_thresholds_cm[c], ex) {
                            Some((1, _)) => Some(ClosedChannelKey::SingleLs {
                                j: 2,
                                parity: 0,
                                core_l: 1,
                                outer_l: 1,
                                l_tot: 2,
                                s_tot: 0,
                            }),
                            Some((2, _)) => Some(ClosedChannelKey::SingleLs {
                                j: 2,
                                parity: 0,
                                core_l: 2,
                                outer_l: 2,
                                l_tot: 1,
                                s_tot: 1,
                            }),
                            _ => None,
                        };
                        if let Some(ch) = key.as_ref().and_then(|k| table.channel(k)) {
                            for &(f_idx, d) in &ch.dipoles {
                                push_rate(f_idx, w_c * d * d);
                            }
                        }
                    }
                    return Ok(());
                }
            }
        }

        // Case 2: Single-series MQDT perturbers matched uniformly by threshold core shell and
        // `(J, parity, L, S)` symmetry.
        let ser = mqdt
            .single_series
            .values()
            .find(|s| s.l == lv0.l && s.s == lv0.s && (s.j - lv0.j).abs() < 1.0e-6);
        let Some(ser) = ser else {
            return Ok(());
        };
        if ser.closed_thresholds_cm.len() != lv0.closed_channel_fractions.len() {
            return Ok(());
        }
        for (c, &th_cm) in ser.closed_thresholds_cm.iter().enumerate() {
            let w_c = lv0.closed_channel_fractions[c];
            if w_c <= 1.0e-8 {
                continue;
            }
            let Some((core_l, _)) = classify_threshold_core(th_cm, ex) else {
                continue;
            };
            let (outer_l, l_tot) = match (core_l, parity) {
                (2, 1) => (1, lv0.l),
                (2, 0) if j_i == 0 => (2, 0),
                (2, 0) if c == 0 => (0, lv0.l),
                (2, 0) => (2, 3),
                (1, 0) => (1, lv0.l),
                (1, 1) => (0, lv0.l),
                _ => continue,
            };
            let key =
                ClosedChannelKey::SingleLs { j: j_i, parity, core_l, outer_l, l_tot, s_tot: lv0.s };
            if let Some(ch) = table.channel(&key) {
                for &(f_idx, d) in &ch.dipoles {
                    push_rate(f_idx, w_c * d * d);
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "unit_tests/divalent.rs"]
mod tests;
