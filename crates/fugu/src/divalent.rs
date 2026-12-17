//! Divalent Lu-Fano multichannel quantum defect theory (MQDT) for `88Sr`, `87Sr`,
//! `174Yb`, and `171Yb`, including full channel-weighted E1/E2 dipoles, radiative and
//! blackbody lifetimes, perturbed Lande `g_J` Zeeman/diamagnetic maps, DC Stark maps,
//! non-perturbative pair curves `V(R, theta, E, B)`, Forster resonance scanning,
//! and clock magic wavelengths.

use std::collections::BTreeMap;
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
use crate::numerov::{radial_e1_rydberg, radial_e2_rydberg};
use crate::pair::{ForsterCandidate, ForsterScanResult, PairInteractionResult};

pub mod decay;
pub use decay::{
    coherent_reduced_e1, compute_multichannel_bbr_pi_rate, compute_multichannel_lifetime,
    BoundDecayTarget, ChannelAmplitude, ChannelDipole, ChannelKind, ContinuumCoupling,
    ContinuumFinalChannel, DivalentChannel, DivalentChannelState, DivalentContinuumSpec,
    SuppliedDivalentDecayInput, CHANNEL_NORM_TOL,
};

/// Einstein-A prefactor for an E1 frequency and a reduced dipole in atomic units (rate in s^-1).
pub(crate) use crate::constants::e1_rate_prefactor;

fn wrap_half(x: f64) -> f64 {
    (x + 0.5).rem_euclid(1.0) - 0.5
}

fn brentq(mut f: impl FnMut(f64) -> f64, mut a: f64, mut b: f64, tol: f64) -> f64 {
    let mut fa = f(a);
    let mut fb = f(b);
    if fa * fb > 0.0 {
        return 0.5 * (a + b);
    }
    for _ in 0..80 {
        let m = 0.5 * (a + b);
        let fm = f(m);
        if fm.abs() < 1.0e-14 || (b - a).abs() < tol {
            return m;
        }
        if fa * fm <= 0.0 {
            b = m;
            fb = fm;
        } else {
            a = m;
            fa = fm;
        }
        let _ = fb;
    }
    0.5 * (a + b)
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
                    let ladder = single_ladders.entry((l, s, j.round() as i32)).or_default();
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
                        let ladder = single_ladders.entry((1, 1, ji)).or_default();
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
                }
            }
        }
        // Check coupled 1D2 / 3D2 first
        if l == 2 && (j - 2.0).abs() < 1.0e-6 {
            let map = if s == 0 { &self.d2_singlet } else { &self.d2_triplet };
            if let Some(lv) = self.lookup_or_continue(map, n) {
                return Ok(lv);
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
            if let Some(lv) = self.lookup_or_continue(map, n) {
                return Ok(lv);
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

    fn reduced_e1_with_source(&self, lv1: &DivalentLevel, lv2: &DivalentLevel) -> (f64, E1Source) {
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
            (_, None) => self.coulomb_e1(lv1, lv2),
        };
        (d, source)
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

    pub(crate) fn has_low_n_catalog_level(&self, lv: &DivalentLevel) -> bool {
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

    fn coulomb_e1(&self, lv1: &DivalentLevel, lv2: &DivalentLevel) -> f64 {
        let ang_s0 =
            lv1.ls_singlet_amp * lv2.ls_singlet_amp * ck_lsj(lv1.l, 0.0, lv1.j, lv2.l, lv2.j, 1);
        let ang_s1 =
            lv1.ls_triplet_amp * lv2.ls_triplet_amp * ck_lsj(lv1.l, 1.0, lv1.j, lv2.l, lv2.j, 1);
        let ang_tot = ang_s0 + ang_s1;
        if ang_tot.abs() < 1.0e-12 {
            return 0.0;
        }
        let rad = radial_e1_rydberg(lv1.nu, lv1.l, lv2.nu, lv2.l, 0.0);
        self.equiv_electron_factor(lv1, lv2) * ang_tot * rad
    }

    /// Channel-weighted MQDT reduced E2 quadrupole matrix element `<lv1 || Q || lv2>` in `e a0^2`.
    pub fn reduced_e2(&self, lv1: &DivalentLevel, lv2: &DivalentLevel) -> f64 {
        let dl = lv1.l.abs_diff(lv2.l);
        if (dl != 0 && dl != 2)
            || (lv1.l == 0 && lv2.l == 0)
            || (lv1.j - lv2.j).abs() > 2.0 + 1.0e-9
        {
            return 0.0;
        }
        let ang_s0 =
            lv1.ls_singlet_amp * lv2.ls_singlet_amp * ck_lsj(lv1.l, 0.0, lv1.j, lv2.l, lv2.j, 2);
        let ang_s1 =
            lv1.ls_triplet_amp * lv2.ls_triplet_amp * ck_lsj(lv1.l, 1.0, lv1.j, lv2.l, lv2.j, 2);
        let ang_tot = ang_s0 + ang_s1;
        if ang_tot.abs() < 1.0e-12 {
            return 0.0;
        }
        let rad = radial_e2_rydberg(lv1.nu, lv1.l, lv2.nu, lv2.l, 0.0);
        self.equiv_electron_factor(lv1, lv2) * ang_tot * rad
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
            let q = self.reduced_e2(lv1, lv2);
            let a = (omega_au.powi(5) / (15.0 * C_AU.powi(5) * (2.0 * j_upper + 1.0) * TIME_AU_S))
                * q
                * q;
            (q, "e a0^2".to_string(), a, Method::CoulombRadial)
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

    /// Compute channel-weighted radiative (`T = 0`) and blackbody-radiation (`T > 0`) lifetime
    /// for a divalent Rydberg or excited state `(n0, l0, s0, j0)`.
    pub fn compute_lifetime(
        &self,
        n0: usize,
        l0: usize,
        s0: usize,
        j0: f64,
        temperature_k: f64,
    ) -> Result<LifetimeResult> {
        let lv0 = self.level(n0, l0, s0, j0)?;
        let e0 = lv0.energy_au();
        let pref_a = e1_rate_prefactor(j0);

        let n_base_min = self.ground_n().saturating_sub(1);
        // Include measured levels below the Rydberg search window.
        let low_levels = self.data.mqdt.as_ref().map(|mqdt| &mqdt.low_n_levels_cm);
        let n_max = n0 + 18;
        let mut rate_rad = 0.0;
        let mut rate_bbr = 0.0;
        let mut channels: Vec<DecayChannel> = Vec::new();

        for dl in [-1i32, 1i32] {
            let lp_i = l0 as i32 + dl;
            if lp_i < 0 {
                continue;
            }
            let lp = lp_i as usize;
            for sp in [0usize, 1usize] {
                let j_lo = lp.abs_diff(sp);
                let j_hi = lp + sp;
                for jp_i in j_lo..=j_hi {
                    let jp = jp_i as f64;
                    if (jp - j0).abs() > 1.0 + 1.0e-9 {
                        continue;
                    }
                    if j0 == 0.0 && jp == 0.0 {
                        continue;
                    }
                    let low_candidates = (1..n_base_min).filter(|n| {
                        low_levels.is_some_and(|levels| {
                            levels.contains_key(&format!(
                                "{n}_{}{}{jp_i}",
                                2 * sp + 1,
                                l_letter(lp)
                            ))
                        })
                    });
                    for np in low_candidates.chain(n_base_min..=n_max) {
                        let Ok(lvp) = self.level(np, lp, sp, jp) else {
                            continue;
                        };
                        let ep = lvp.energy_au();
                        let omega = (e0 - ep).abs();
                        if omega < 1.0e-10 {
                            continue;
                        }
                        let (d_red, source) = self.reduced_e1_with_source(&lv0, &lvp);
                        if d_red.abs() < 1.0e-8 {
                            continue;
                        }
                        let a_rate = pref_a * omega.powi(3) * d_red * d_red;
                        let lbl = lvp.display_label();
                        if ep < e0 {
                            rate_rad += a_rate;
                            if a_rate > 0.0 {
                                channels.push(DecayChannel {
                                    energy_methods: Method::combine(&lv0.methods, &lvp.methods),
                                    matrix_method: Some(source.method()),
                                    e1_source: Some(source),
                                    final_state: lbl.clone(),
                                    frequency_ghz: omega * HA_TO_GHZ,
                                    rate_s_inv: a_rate,
                                    kind: "spontaneous".to_string(),
                                });
                            }
                        }
                        if temperature_k > 0.0 {
                            let x = omega / (KB_AU_PER_K * temperature_k);
                            if x < 50.0 {
                                let n_bar = 1.0 / (x.exp() - 1.0);
                                let bbr_r = a_rate * n_bar;
                                rate_bbr += bbr_r;
                                if bbr_r > 0.0 {
                                    channels.push(DecayChannel {
                                        energy_methods: Method::combine(&lv0.methods, &lvp.methods),
                                        matrix_method: Some(source.method()),
                                        e1_source: Some(source),
                                        final_state: lbl,
                                        frequency_ghz: omega * HA_TO_GHZ,
                                        rate_s_inv: bbr_r,
                                        kind: if ep > e0 {
                                            "bbr_absorb".to_string()
                                        } else {
                                            "bbr_stim_emit".to_string()
                                        },
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }

        self.add_closed_channel_decay(
            &lv0,
            temperature_k,
            &mut rate_rad,
            &mut rate_bbr,
            &mut channels,
        )?;

        let is_ground = n0 == self.ground_n() && l0 == 0 && s0 == 0 && j0 == 0.0;
        crate::fields::require_modeled_decay(rate_rad, is_ground)?;
        channels.sort_by(|a, b| b.rate_s_inv.total_cmp(&a.rate_s_inv));

        let rate_tot = rate_rad + rate_bbr;
        let tau_rad_us = if rate_rad > 0.0 { 1.0e6 / rate_rad } else { f64::INFINITY };
        let tau_bbr_us = if rate_bbr > 0.0 { 1.0e6 / rate_bbr } else { f64::INFINITY };
        let tau_tot_us = if rate_tot > 0.0 { 1.0e6 / rate_tot } else { f64::INFINITY };

        Ok(LifetimeResult {
            pi_methods: Vec::new(),
            initial_energy_methods: lv0.methods.clone(),
            species: self.data.species.clone(),
            state: lv0.display_label(),
            temperature_k,
            tau_radiative_us: tau_rad_us,
            tau_bbr_us,
            tau_total_us: tau_tot_us,
            rate_radiative_s_inv: rate_rad,
            rate_bbr_s_inv: rate_bbr,
            rate_bbr_pi_s_inv: (temperature_k == 0.0).then_some(0.0),
            tau_total_with_pi_us: (temperature_k == 0.0).then_some(tau_tot_us),
            top_channels: channels,
        })
    }

    /// Compute non-perturbative DC Stark map and weak-field polarizability for a divalent state
    /// using channel-weighted MQDT E1 dipoles across both singlet and triplet manifolds.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_stark_map(
        &self,
        n0: usize,
        l0: usize,
        s0: usize,
        j0: f64,
        mj: f64,
        e_min_v_cm: f64,
        e_max_v_cm: f64,
        steps: usize,
        dn: usize,
        l_max: usize,
    ) -> Result<StarkResult> {
        let lv0 = self.level(n0, l0, s0, j0)?;
        let n_lo = n0.saturating_sub(dn).max(6);
        let n_hi = n0 + dn;
        let mut basis: Vec<DivalentLevel> = Vec::new();
        let mut target_idx = 0usize;

        for n in n_lo..=n_hi {
            for l in 0..=l_max.min(n.saturating_sub(1)) {
                for s in [0usize, 1usize] {
                    let j_lo = l.abs_diff(s);
                    let j_hi = l + s;
                    for ji in j_lo..=j_hi {
                        let j = ji as f64;
                        if mj.abs() > j + 1.0e-9 {
                            continue;
                        }
                        if let Ok(lv) = self.level(n, l, s, j) {
                            if n == n0 && l == l0 && s == s0 && (j - j0).abs() < 1.0e-6 {
                                target_idx = basis.len();
                            }
                            basis.push(lv);
                        }
                    }
                }
            }
        }
        if basis.is_empty() {
            bail!("empty divalent Stark basis for {}", lv0.display_label());
        }

        let dim = basis.len();
        let e0 = basis[target_idx].energy_au();
        let mut dipole_methods = vec![None; dim];
        let mut all_dipole_methods = Vec::new();
        let mut z_mat = Mat::<f64>::zeros(dim, dim);
        for i in 0..dim {
            for k in (i + 1)..dim {
                if basis[i].l.abs_diff(basis[k].l) == 1
                    && (basis[i].j - basis[k].j).abs() <= 1.0 + 1.0e-9
                {
                    let (d_red, source) = self.reduced_e1_with_source(&basis[i], &basis[k]);
                    if d_red.abs() > 1.0e-10 {
                        let exp_p = (basis[i].j - mj).round() as i32;
                        let sgn = if exp_p.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
                        let val = sgn * wigner3j(basis[i].j, 1.0, basis[k].j, -mj, 0.0, mj) * d_red;
                        if val != 0.0 {
                            Method::extend(&mut all_dipole_methods, [source.method()]);
                            if i == target_idx {
                                dipole_methods[k] = Some(source.method());
                            } else if k == target_idx {
                                dipole_methods[i] = Some(source.method());
                            }
                        }
                        z_mat[(i, k)] = val;
                        z_mat[(k, i)] = val;
                    }
                }
            }
        }

        let mut alpha_methods = basis[target_idx].methods.clone();
        let mut alpha_dipoles = Vec::new();
        let mut alpha_au = 0.0;
        for (k, dipole_method) in dipole_methods.into_iter().enumerate() {
            if k == target_idx {
                continue;
            }
            let d = z_mat[(target_idx, k)];
            let de = basis[k].energy_au() - e0;
            if de.abs() > 1.0e-12 {
                if d != 0.0 {
                    Method::extend(&mut alpha_methods, basis[k].methods.iter().copied());
                    Method::extend(&mut alpha_dipoles, dipole_method);
                }
                alpha_au += 2.0 * d * d / de;
            }
        }
        let alpha_mhz_vcm2 = alpha_au * POL_AU_TO_MHZ_PER_VCM2;

        let n_pts = steps.max(2);
        let mut points = Vec::with_capacity(n_pts);
        for s_idx in 0..n_pts {
            let t = (s_idx as f64) / ((n_pts - 1) as f64);
            let ef_v_cm = e_min_v_cm + t * (e_max_v_cm - e_min_v_cm);
            let ef_au = ef_v_cm / E_AU_V_PER_CM;
            let mut h = Scale(ef_au) * &z_mat;
            for (i, lv) in basis.iter().enumerate() {
                h[(i, i)] += lv.energy_au() - e0;
            }
            let (eig_vals, eig_vecs) = crate::linalg::symmetric_eigen(&h);
            let mut best_col = 0usize;
            let mut best_ov = -1.0_f64;
            for c in 0..dim {
                let ov = eig_vecs[(target_idx, c)].powi(2);
                if ov > best_ov {
                    best_ov = ov;
                    best_col = c;
                }
            }
            let v = eig_vecs.col(best_col);
            let zv = &z_mat * v;
            let dip_ea0 = -crate::linalg::dot(v, zv.as_ref());
            points.push(StarkPoint {
                e_field_v_cm: ef_v_cm,
                energy_shift_mhz: eig_vals[best_col] * HA_TO_MHZ,
                overlap_sq: best_ov,
                induced_dipole_ea0: dip_ea0,
            });
        }

        let mut methods = basis[target_idx].methods.clone();
        for level in &basis {
            Method::extend(&mut methods, level.methods.iter().copied());
        }
        Method::extend(&mut methods, all_dipole_methods);
        Method::extend(&mut methods, [Method::FieldDiagonalisation]);
        Method::extend(&mut alpha_methods, alpha_dipoles);
        Method::extend(&mut alpha_methods, [Method::StarkPerturbation]);
        Ok(StarkResult {
            methods,
            field_methods: [
                ("alpha_dc_mhz_per_vcm2".into(), alpha_methods.clone()),
                ("alpha_dc_au".into(), alpha_methods),
            ]
            .into(),
            species: self.data.species.clone(),
            state: lv0.display_label(),
            mj,
            basis_size: dim,
            alpha_dc_mhz_per_vcm2: alpha_mhz_vcm2,
            alpha_dc_au: alpha_au,
            points,
        })
    }

    /// Compute non-perturbative magnetic-field Zeeman + diamagnetic map for a divalent state
    /// using the perturbed MQDT Lande `g_J` and channel-weighted diamagnetic `r^2 sin^2(theta)` coupling.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_zeeman_map(
        &self,
        n0: usize,
        l0: usize,
        s0: usize,
        j0: f64,
        mj: f64,
        b_min_g: f64,
        b_max_g: f64,
        steps: usize,
        dn: usize,
    ) -> Result<ZeemanResult> {
        let mut lv0 = self.level(n0, l0, s0, j0)?;
        if mj.abs() > j0 + 1.0e-9 {
            bail!(
                "invalid magnetic sublevel mj={mj} for {} (|mj| must be <= j={j0})",
                lv0.display_label()
            );
        }
        let resolve_target_gj = self.has_low_n_catalog_level(&lv0);
        let resolve_basis_gj = mj.abs() > 1.0e-12;
        self.resolve_correlated_gj_native(resolve_target_gj, &mut lv0)?;
        let n_floor = self.ground_n().saturating_sub(1).max(1).min(n0);
        let n_lo = n0.saturating_sub(dn).max(n_floor);
        let n_hi = n0 + dn;
        let l_max = (l0 + 4).min(6);
        let mut basis: Vec<DivalentLevel> = Vec::new();
        let mut target_idx: Option<usize> = None;

        for n in n_lo..=n_hi {
            for l in 0..=l_max.min(n.saturating_sub(1)) {
                if (l as i32 - l0 as i32).rem_euclid(2) != 0 {
                    continue;
                }
                for s in [0usize, 1usize] {
                    let j_lo = l.abs_diff(s);
                    let j_hi = l + s;
                    for ji in j_lo..=j_hi {
                        let j = ji as f64;
                        if mj.abs() > j + 1.0e-9 {
                            continue;
                        }
                        if n == n0 && l == l0 && s == s0 && (j - j0).abs() < 1.0e-6 {
                            target_idx = Some(basis.len());
                            basis.push(lv0.clone());
                        } else if let Ok(mut lv) = self.level(n, l, s, j) {
                            self.resolve_correlated_gj_native(resolve_basis_gj, &mut lv)?;
                            basis.push(lv);
                        }
                    }
                }
            }
        }
        let target_idx = match target_idx {
            Some(idx) => idx,
            None => {
                let idx = basis.len();
                basis.push(lv0.clone());
                idx
            }
        };

        let dim = basis.len();
        let e0 = basis[target_idx].energy_au();
        let mut dia_mat = Mat::<f64>::zeros(dim, dim);
        let mut r2_exp = 0.0;

        for i in 0..dim {
            let l1 = basis[i].l;
            let j1 = basis[i].j;
            for k in i..dim {
                let l2 = basis[k].l;
                let j2 = basis[k].j;
                if l1.abs_diff(l2) == 0 || l1.abs_diff(l2) == 2 {
                    let ang = basis[i].ls_singlet_amp
                        * basis[k].ls_singlet_amp
                        * angular_sin2_theta_lsj(l1, 0.0, j1, mj, l2, j2, mj)
                        + basis[i].ls_triplet_amp
                            * basis[k].ls_triplet_amp
                            * angular_sin2_theta_lsj(l1, 1.0, j1, mj, l2, j2, mj);
                    if ang.abs() > 1.0e-12 {
                        let r2 = radial_e2_rydberg(basis[i].nu, l1, basis[k].nu, l2, 0.0);
                        if i == target_idx && k == target_idx {
                            r2_exp = basis[i].open_channel_fraction * r2;
                        }
                        let val = 0.125 * ang * r2;
                        dia_mat[(i, k)] = val;
                        dia_mat[(k, i)] = val;
                    }
                }
            }
        }

        let gj0 = lv0.lande_gj;
        let n_pts = steps.max(2);
        let mut points = Vec::with_capacity(n_pts);
        for s_idx in 0..n_pts {
            let t = (s_idx as f64) / ((n_pts - 1) as f64);
            let b_g = b_min_g + t * (b_max_g - b_min_g);
            let b_au = b_g / B_AU_GAUSS;
            let mut h = Scale(b_au * b_au) * &dia_mat;
            for (i, lv) in basis.iter().enumerate() {
                let lin_au = 0.5 * lv.lande_gj * mj * b_au;
                h[(i, i)] += (lv.energy_au() - e0) + lin_au;
            }
            let (eig_vals, eig_vecs) = crate::linalg::symmetric_eigen(&h);
            let mut best_col = 0usize;
            let mut best_ov = -1.0_f64;
            for c in 0..dim {
                let ov = eig_vecs[(target_idx, c)].powi(2);
                if ov > best_ov {
                    best_ov = ov;
                    best_col = c;
                }
            }
            let tot_mhz = eig_vals[best_col] * HA_TO_MHZ;
            let lin_mhz = MU_B_MHZ_PER_G * gj0 * mj * b_g;
            points.push(ZeemanPoint {
                b_field_gauss: b_g,
                linear_shift_mhz: lin_mhz,
                diamagnetic_shift_mhz: tot_mhz - lin_mhz,
                total_shift_mhz: tot_mhz,
                overlap_sq: best_ov,
            });
        }

        let mut methods = lv0.methods.clone();
        for level in &basis {
            Method::extend(&mut methods, level.methods.iter().copied());
            if let Some(gj_methods) = level.field_methods.get("lande_gj") {
                Method::extend(
                    &mut methods,
                    gj_methods
                        .iter()
                        .copied()
                        .filter(|m| matches!(m, Method::DeaEomCcsd | Method::DcbCi)),
                );
            }
        }
        Method::extend(&mut methods, [Method::CoulombRadial, Method::FieldDiagonalisation]);
        Ok(ZeemanResult {
            methods,
            species: self.data.species.clone(),
            state: lv0.display_label(),
            mj,
            lande_gj: gj0,
            field_methods: [(
                "lande_gj".into(),
                lv0.field_methods.get("lande_gj").unwrap_or(&lv0.methods).clone(),
            )]
            .into(),
            r2_expectation_a02: r2_exp,
            basis_size: dim,
            points,
        })
    }

    /// Compute full dense multi-multipole (`R^-3 + R^-4 + R^-5`) divalent pair interaction curve
    /// `V(R, theta, E, B)` for a homonuclear or hetero-state pair `|state_a; state_b>`.
    ///
    /// Performs exact single-atom `(E, B)` prediagonalization (Zeeman + Paschen-Back + diamagnetic
    /// `B^2` + DC Stark) per `m_J`, `nu`-windowed `S..l_max` (`F, G, H`) level collection,
    /// exact pre-truncation asymptotic `C5, C6, C8`, 3-tier short-range pair basis construction,
    /// and full dense pair-to-pair diagonalization across the `R` grid.
    pub fn compute_pair_interaction_ext(
        &self,
        cfg: &DivalentPairConfig,
    ) -> Result<PairInteractionResult> {
        let order = cfg.multipole_order.clamp(3, 5);
        let (na, la, sa, ja, mja) = cfg.state_a;
        let (nb, lb, sb, jb, mjb) = cfg.state_b;
        let mut lva0 = self.level(na, la, sa, ja)?;
        let mut lvb0 = self.level(nb, lb, sb, jb)?;
        let resolve_low_n_gj = cfg.b_field_gauss.abs() >= 1.0e-12;
        self.resolve_correlated_gj_native(resolve_low_n_gj, &mut lva0)?;
        self.resolve_correlated_gj_native(resolve_low_n_gj, &mut lvb0)?;

        let same_target = na == nb
            && la == lb
            && sa == sb
            && (ja - jb).abs() < 1.0e-9
            && (mja - mjb).abs() < 1.0e-9;

        let dnu = (cfg.dn.max(3) as f64) + 0.6;
        let nu_lo = (lva0.nu.min(lvb0.nu) - dnu).max(6.0);
        let nu_hi = lva0.nu.max(lvb0.nu) + dnu;
        let l_max = cfg.l_max.max(la.max(lb) + 1);
        let max_basis = cfg.max_basis.clamp(40, 1200);
        let b_au = cfg.b_field_gauss / B_AU_GAUSS;
        let e_au = cfg.e_field_v_cm / E_AU_V_PER_CM;

        // 1. Collect bare single-atom levels by effective quantum number nu in [nu_lo, nu_hi]
        // (avoids missing F/G/H states whose integer quantum defect differs by 3-5 from S/P/D!).
        let n_scan_lo = (nu_lo.floor() as usize).saturating_sub(1).max(6);
        let n_scan_hi = (nu_hi.ceil() as usize) + 6;
        let mut bare_levels: Vec<DivalentLevel> = Vec::new();
        let mut bare_a_idx: Option<usize> = None;
        let mut bare_b_idx: Option<usize> = None;

        for l in 0..=l_max {
            for s in [0usize, 1usize] {
                let j_lo = l.abs_diff(s);
                let j_hi = l + s;
                for ji in j_lo..=j_hi {
                    let j = ji as f64;
                    for n in n_scan_lo..=n_scan_hi {
                        if n <= l {
                            continue;
                        }
                        if let Ok(mut lv) = self.level(n, l, s, j) {
                            let is_a = n == na && l == la && s == sa && (j - ja).abs() < 1.0e-6;
                            let is_b = n == nb && l == lb && s == sb && (j - jb).abs() < 1.0e-6;
                            if is_a || is_b || (lv.nu >= nu_lo && lv.nu <= nu_hi) {
                                self.resolve_correlated_gj_native(resolve_low_n_gj, &mut lv)?;
                                let idx = bare_levels.len();
                                if is_a {
                                    bare_a_idx = Some(idx);
                                }
                                if is_b {
                                    bare_b_idx = Some(idx);
                                }
                                bare_levels.push(lv);
                            }
                        }
                    }
                }
            }
        }
        let bare_a_idx = bare_a_idx.unwrap_or_else(|| {
            let idx = bare_levels.len();
            bare_levels.push(lva0.clone());
            idx
        });
        let bare_b_idx = bare_b_idx.unwrap_or_else(|| {
            if same_target {
                bare_a_idx
            } else {
                let idx = bare_levels.len();
                bare_levels.push(lvb0.clone());
                idx
            }
        });
        let n_bare = bare_levels.len();

        // Single-orbital Numerov wavefunction cache: integrates each unique (nu, l) ONCE
        let mut rad_cache = crate::numerov::RydbergRadialCache::new(0.0, 1.0);
        let mut rad_get = |nu1: f64, l1: usize, nu2: f64, l2: usize, kind: u8| -> f64 {
            rad_cache.radial_rk(nu1, l1, nu2, l2, kind as usize)
        };

        // Precompute bare reduced E1 (and E2 if order >= 4) matrices
        let mut d1_red = vec![0.0_f64; n_bare * n_bare];
        let mut d2_red = if order >= 4 { vec![0.0_f64; n_bare * n_bare] } else { Vec::new() };
        for u in 0..n_bare {
            let lu = &bare_levels[u];
            if order >= 4 && lu.l > 0 && lu.j >= 1.0 - 1.0e-9 {
                let ang =
                    lu.ls_singlet_amp * lu.ls_singlet_amp * ck_lsj(lu.l, 0.0, lu.j, lu.l, lu.j, 2)
                        + lu.ls_triplet_amp
                            * lu.ls_triplet_amp
                            * ck_lsj(lu.l, 1.0, lu.j, lu.l, lu.j, 2);
                if ang.abs() > 1.0e-12 {
                    let rad = rad_get(lu.nu, lu.l, lu.nu, lu.l, 2);
                    d2_red[u * n_bare + u] = ang * rad;
                }
            }
            for v in (u + 1)..n_bare {
                let lv = &bare_levels[v];
                let dl = lu.l.abs_diff(lv.l);
                let dj = (lu.j - lv.j).abs();
                if dl == 1 && dj <= 1.0 + 1.0e-9 {
                    let ang = lu.ls_singlet_amp
                        * lv.ls_singlet_amp
                        * ck_lsj(lu.l, 0.0, lu.j, lv.l, lv.j, 1)
                        + lu.ls_triplet_amp
                            * lv.ls_triplet_amp
                            * ck_lsj(lu.l, 1.0, lu.j, lv.l, lv.j, 1);
                    if ang.abs() > 1.0e-12 {
                        let rad = rad_get(lu.nu, lu.l, lv.nu, lv.l, 1);
                        let val = self.equiv_electron_factor(lu, lv) * ang * rad;
                        if val.abs() > 1.0e-9 {
                            let sgn_uv = if ((lu.j - lv.j).round() as i32).rem_euclid(2) == 0 {
                                1.0
                            } else {
                                -1.0
                            };
                            d1_red[u * n_bare + v] = val;
                            d1_red[v * n_bare + u] = sgn_uv * val;
                        }
                    }
                } else if order >= 4
                    && (dl == 0 || dl == 2)
                    && (lu.l + lv.l >= 2)
                    && dj <= 2.0 + 1.0e-9
                    && (lu.j + lv.j) >= 2.0 - 1.0e-9
                {
                    let ang = lu.ls_singlet_amp
                        * lv.ls_singlet_amp
                        * ck_lsj(lu.l, 0.0, lu.j, lv.l, lv.j, 2)
                        + lu.ls_triplet_amp
                            * lv.ls_triplet_amp
                            * ck_lsj(lu.l, 1.0, lu.j, lv.l, lv.j, 2);
                    if ang.abs() > 1.0e-12 {
                        let rad = rad_get(lu.nu, lu.l, lv.nu, lv.l, 2);
                        let val = self.equiv_electron_factor(lu, lv) * ang * rad;
                        if val.abs() > 1.0e-7 {
                            let sgn_uv = if ((lu.j - lv.j).round() as i32).rem_euclid(2) == 0 {
                                1.0
                            } else {
                                -1.0
                            };
                            d2_red[u * n_bare + v] = val;
                            d2_red[v * n_bare + u] = sgn_uv * val;
                        }
                    }
                }
            }
        }

        // 2. Single-atom (E, B) prediagonalization and unified collinear pair solve
        let max_ji = bare_levels.iter().map(|lv| lv.j.round() as i32).max().unwrap_or(1);
        let mja_i = mja.round() as i32;
        let mjb_i = mjb.round() as i32;
        let m_reach = if order >= 4 { 3 } else { 2 };
        let mut active_m2: Vec<i32> = (-max_ji..=max_ji)
            .filter(|&m| (m - mja_i).abs() <= m_reach || (m - mjb_i).abs() <= m_reach)
            .map(|m| 2 * m)
            .collect();
        for m2_req in [2 * mja_i, 2 * mjb_i] {
            if !active_m2.contains(&m2_req) {
                active_m2.push(m2_req);
            }
        }
        active_m2.sort_unstable();

        let has_b = cfg.b_field_gauss.abs() >= 1.0e-12;
        let has_e = cfg.e_field_v_cm.abs() >= 1.0e-12;
        let bare_methods: Vec<Vec<Method>> = bare_levels
            .iter()
            .map(|lv| {
                let mut m = lv.methods.clone();
                if has_b {
                    if let Some(gj_methods) = lv.field_methods.get("lande_gj") {
                        Method::extend(
                            &mut m,
                            gj_methods
                                .iter()
                                .copied()
                                .filter(|m| matches!(m, Method::DeaEomCcsd | Method::DcbCi)),
                        );
                    }
                }
                m
            })
            .collect();
        let col_bare: Vec<crate::pair_collinear::CollinearBareLevel> = bare_levels
            .iter()
            .zip(&bare_methods)
            .map(|(lv, methods)| crate::pair_collinear::CollinearBareLevel {
                energy_au: lv.energy_au(),
                energy_methods: methods,
                l: lv.l,
                j_or_f: lv.j,
                j2: (2.0 * lv.j).round() as i32,
                open_channel_fraction: lv.open_channel_fraction,
                label: lv.display_label(),
            })
            .collect();

        let dressed_space = crate::pair_collinear::prediagonalize_m2_blocks(
            &col_bare,
            &active_m2,
            bare_a_idx,
            bare_b_idx,
            2 * mja_i,
            2 * mjb_i,
            has_b || has_e,
            |m2_val, mf, blk, e_ref_au, h1| {
                let mi = m2_val / 2;
                let nb = blk.len();
                for p in 0..nb {
                    let u = blk[p];
                    let lu = &bare_levels[u];
                    let mut diag = lu.energy_au() - e_ref_au;
                    if has_b {
                        diag += 0.5 * lu.lande_gj * mf * b_au;
                        let ang_s2 = lu.ls_singlet_amp
                            * lu.ls_singlet_amp
                            * angular_sin2_theta_lsj(lu.l, 0.0, lu.j, mf, lu.l, lu.j, mf)
                            + lu.ls_triplet_amp
                                * lu.ls_triplet_amp
                                * angular_sin2_theta_lsj(lu.l, 1.0, lu.j, mf, lu.l, lu.j, mf);
                        let r2 = rad_get(lu.nu, lu.l, lu.nu, lu.l, 2);
                        diag += 0.125 * b_au * b_au * ang_s2 * r2;
                    }
                    h1[(p, p)] = diag;
                    for q in (p + 1)..nb {
                        let v = blk[q];
                        let lv = &bare_levels[v];
                        let mut off = 0.0;
                        let dl = lu.l.abs_diff(lv.l);
                        let dj = (lu.j - lv.j).abs();
                        if has_e && dl == 1 && dj <= 1.0 + 1.0e-9 {
                            let d_uv = d1_red[u * n_bare + v];
                            if d_uv.abs() > 1.0e-9 {
                                let sgn = if ((lu.j.round() as i32) - mi).rem_euclid(2) == 0 {
                                    1.0
                                } else {
                                    -1.0
                                };
                                off += e_au * sgn * wigner3j(lu.j, 1.0, lv.j, -mf, 0.0, mf) * d_uv;
                            }
                        }
                        if has_b {
                            if dl == 0 && dj <= 1.0 + 1.0e-9 && (lu.nu - lv.nu).abs() <= 3.0 {
                                let muz_ang = lu.ls_singlet_amp
                                    * lv.ls_singlet_amp
                                    * mu_z_matrix_elem_lsj(lu.l, 0.0, lu.j, lv.j, mf)
                                    + lu.ls_triplet_amp
                                        * lv.ls_triplet_amp
                                        * mu_z_matrix_elem_lsj(lu.l, 1.0, lu.j, lv.j, mf);
                                if muz_ang.abs() > 1.0e-12 {
                                    let ov = rad_get(lu.nu, lu.l, lv.nu, lv.l, 0);
                                    off += 0.5 * b_au * muz_ang * ov;
                                }
                            }
                            if (dl == 0 || dl == 2)
                                && dj <= 2.0 + 1.0e-9
                                && (lu.nu - lv.nu).abs() <= 3.5
                            {
                                let ang_s2 = lu.ls_singlet_amp
                                    * lv.ls_singlet_amp
                                    * angular_sin2_theta_lsj(lu.l, 0.0, lu.j, mf, lv.l, lv.j, mf)
                                    + lu.ls_triplet_amp
                                        * lv.ls_triplet_amp
                                        * angular_sin2_theta_lsj(
                                            lu.l, 1.0, lu.j, mf, lv.l, lv.j, mf,
                                        );
                                if ang_s2.abs() > 1.0e-12 {
                                    let r2 = rad_get(lu.nu, lu.l, lv.nu, lv.l, 2);
                                    off += 0.125 * b_au * b_au * ang_s2 * r2;
                                }
                            }
                        }
                        if off.abs() > 1.0e-16 {
                            h1[(p, q)] = off;
                            h1[(q, p)] = off;
                        }
                    }
                }
            },
        );

        let r2_a_a02 = rad_get(lva0.nu, lva0.l, lva0.nu, lva0.l, 2).max(0.0);
        let r2_b_a02 = rad_get(lvb0.nu, lvb0.l, lvb0.nu, lvb0.l, 2).max(0.0);
        Ok(crate::pair_collinear::solve_collinear_pair(
            &crate::pair_collinear::CollinearPairInput {
                species: &self.data.species,
                bare_levels: &col_bare,
                bare_a_idx,
                bare_b_idx,
                target_a_label: lva0.display_label(),
                target_b_label: lvb0.display_label(),
                m_a: mja,
                m_b: mjb,
                m_half_int: false,
                same_target,
                has_fields: has_b || has_e,
                d1_red: &d1_red,
                d2_red: &d2_red,
                dressed_space: &dressed_space,
                r2_a_a02,
                r2_b_a02,
                theta_deg: cfg.theta_deg,
                e_field_v_cm: cfg.e_field_v_cm,
                b_field_gauss: cfg.b_field_gauss,
                multipole_order: order,
                max_basis,
                pair_window_ghz: cfg.pair_window_ghz,
                tier_b_frac: 0.25,
                r_min_um: cfg.r_min_um,
                r_max_um: cfg.r_max_um,
                steps: cfg.steps,
                omega_mhz: cfg.omega_mhz,
            },
        ))
    }

    /// Compute channel-weighted non-perturbative dense divalent pair interaction `V(R, theta, B)`
    /// and asymptotic `C6` across singlet and triplet dipole-coupled channels.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_pair_interaction(
        &self,
        state: (usize, usize, usize, f64, f64),
        theta_deg: f64,
        b_field_gauss: f64,
        r_min_um: f64,
        r_max_um: f64,
        steps: usize,
        omega_mhz: f64,
        dn: usize,
    ) -> Result<PairInteractionResult> {
        let mut cfg = DivalentPairConfig::homonuclear(
            state,
            theta_deg,
            b_field_gauss,
            r_min_um,
            r_max_um,
            steps,
            omega_mhz,
        );
        cfg.dn = dn.max(3);
        self.compute_pair_interaction_ext(&cfg)
    }

    /// Scan near-resonant zero-field Forster pair channels for a homonuclear even divalent state.
    pub fn scan_forster_resonances(
        &self,
        state: (usize, usize, usize, f64, f64),
        theta_deg: f64,
        max_defect_mhz: f64,
        dn: usize,
        top: usize,
    ) -> Result<ForsterScanResult> {
        let (n0, l0, s0, j0, mj0) = state;
        let lv0 = self.level(n0, l0, s0, j0)?;
        let e0_au = lv0.energy_au();
        let theta_rad = theta_deg.to_radians();
        let n_lo = n0.saturating_sub(dn).max(6);
        let n_hi = n0 + dn;

        let mut single_cands: Vec<(DivalentLevel, f64)> = Vec::new();
        for dl in [-1i32, 1i32] {
            let lp_i = l0 as i32 + dl;
            if lp_i < 0 {
                continue;
            }
            let lp = lp_i as usize;
            for sp in [0usize, 1usize] {
                let j_lo = lp.abs_diff(sp);
                let j_hi = lp + sp;
                for jp_i in j_lo..=j_hi {
                    let jp = jp_i as f64;
                    if (jp - j0).abs() > 1.0 + 1.0e-9 || (j0 == 0.0 && jp == 0.0) {
                        continue;
                    }
                    for np in n_lo..=n_hi {
                        if let Ok(lvp) = self.level(np, lp, sp, jp) {
                            let d_red = self.reduced_e1(&lv0, &lvp);
                            if d_red.abs() > 1.0 {
                                single_cands.push((lvp, d_red));
                            }
                        }
                    }
                }
            }
        }

        let p0 = (j0 - mj0).round() as i32;
        let sgn0 = if p0.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
        let mut candidates = Vec::new();
        for (i, (la, da)) in single_cands.iter().enumerate() {
            let ja_i = la.j.round() as i32;
            for (j, (lb, db)) in single_cands.iter().enumerate().skip(i) {
                let defect_au = (la.energy_au() + lb.energy_au()) - 2.0 * e0_au;
                let defect_mhz = defect_au * HA_TO_MHZ;
                if defect_mhz.abs() > max_defect_mhz {
                    continue;
                }
                let jb_i = lb.j.round() as i32;
                let mut v2 = 0.0;
                let mut best_ma = 0.0;
                let mut best_mb = 0.0;
                let mut best_v = 0.0;
                for ma_i in -ja_i..=ja_i {
                    let ma = ma_i as f64;
                    let q1 = (mj0 - ma).round() as i32;
                    if q1.abs() > 1 {
                        continue;
                    }
                    let a1 = sgn0 * wigner3j(j0, 1.0, la.j, -mj0, q1 as f64, ma) * da;
                    for mb_i in -jb_i..=jb_i {
                        let mb = mb_i as f64;
                        let q2 = (mj0 - mb).round() as i32;
                        if q2.abs() > 1 {
                            continue;
                        }
                        let b1 = sgn0 * wigner3j(j0, 1.0, lb.j, -mj0, q2 as f64, mb) * db;
                        let w = multipole_angular_weight(1, 1, q1, q2, theta_rad);
                        let v = (w * a1 * b1).abs();
                        if v > best_v {
                            best_v = v;
                            best_ma = ma;
                            best_mb = mb;
                        }
                        v2 += v * v;
                    }
                }
                if v2 < 1.0e-8 {
                    continue;
                }
                let mult = if i == j { 1.0 } else { 2.0 };
                let energies =
                    Method::combine(&Method::combine(&lv0.methods, &la.methods), &lb.methods);
                candidates.push(ForsterCandidate {
                    methods: Method::combine(
                        &energies,
                        &[Method::CoulombRadial, Method::PerturbativePair],
                    ),
                    field_methods: crate::pair::forster_field_methods(energies),
                    state_a: la.display_label(),
                    state_b: lb.display_label(),
                    m_a: best_ma,
                    m_b: best_mb,
                    defect_zero_field_mhz: defect_mhz,
                    c3_ghz_um3: v2.sqrt() * C3_AU_TO_GHZ_UM3,
                    c6_contrib_ghz_um6: if defect_au.abs() > 1.0e-12 {
                        -mult * (v2 / defect_au) * C6_AU_TO_GHZ_UM6
                    } else {
                        0.0
                    },
                    e_res_v_cm: None,
                    e_res_mv_cm: None,
                });
            }
        }
        candidates.sort_by(|a, b| {
            let sa = a.c3_ghz_um3 / a.defect_zero_field_mhz.abs().max(0.5);
            let sb = b.c3_ghz_um3 / b.defect_zero_field_mhz.abs().max(0.5);
            sb.total_cmp(&sa)
        });
        candidates.truncate(top.max(1));

        let lbl = lv0.display_label();
        Ok(ForsterScanResult {
            species1: self.data.species.clone(),
            state1: lbl.clone(),
            mj1: mj0,
            species2: self.data.species.clone(),
            state2: lbl,
            mj2: mj0,
            theta_deg,
            max_defect_mhz,
            candidates,
        })
    }

    /// Compute asymptotic van der Waals `C6` in `GHz * um^6` for `n 1S0 + n 1S0` divalent pairs
    /// using channel-weighted MQDT dipoles and energy defects.
    pub fn pair_c6_1s0(&self, n: usize) -> Result<f64> {
        let res =
            self.compute_pair_interaction((n, 0, 0, 0.0, 0.0), 0.0, 0.0, 5.0, 12.0, 2, 2.0, 5)?;
        Ok(res.c6_ghz_um6)
    }
}

/// Configuration for the dense multi-multipole divalent short-range pair solver
/// (`DivalentAtom::compute_pair_interaction_ext`).
#[derive(Debug, Clone)]
pub struct DivalentPairConfig {
    /// Target state of atom A: `(n, l, s, j, m_j)`.
    pub state_a: (usize, usize, usize, f64, f64),
    /// Target state of atom B: `(n, l, s, j, m_j)`.
    pub state_b: (usize, usize, usize, f64, f64),
    pub theta_deg: f64,
    pub e_field_v_cm: f64,
    pub b_field_gauss: f64,
    /// Multipole expansion order: `3` (`R^-3`), `4` (`+R^-4`), or `5` (`+R^-5`).
    pub multipole_order: usize,
    pub r_min_um: f64,
    pub r_max_um: f64,
    pub steps: usize,
    pub omega_mhz: f64,
    pub dn: usize,
    /// Maximum orbital angular momentum included in the single-atom pool (includes `F`/`G` by default).
    pub l_max: usize,
    /// Maximum pair basis dimension (default `280`).
    pub max_basis: usize,
    /// Energy window in GHz around zero pair detuning for Tier B near-resonant intruders.
    pub pair_window_ghz: f64,
}

impl DivalentPairConfig {
    #[allow(clippy::too_many_arguments)]
    pub fn homonuclear(
        state: (usize, usize, usize, f64, f64),
        theta_deg: f64,
        b_field_gauss: f64,
        r_min_um: f64,
        r_max_um: f64,
        steps: usize,
        omega_mhz: f64,
    ) -> Self {
        Self {
            state_a: state,
            state_b: state,
            theta_deg,
            e_field_v_cm: 0.0,
            b_field_gauss,
            multipole_order: 3,
            r_min_um,
            r_max_um,
            steps,
            omega_mhz,
            dn: 4,
            l_max: (state.1 + 3).max(3),
            max_basis: 280,
            pair_window_ghz: 2.0,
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

/// Classify an MQDT closed-channel threshold energy `th_cm` against the species' ionic thresholds,
/// returning `(core_l, resolved_kappa)` (`Some(kappa)` when fine-structure-resolved, `None` for a
/// fine-structure average).
#[cfg(feature = "dcb")]
fn classify_threshold_core(th_cm: f64, ex: &BTreeMap<String, f64>) -> Option<(usize, Option<i32>)> {
    let mut d3 = None;
    let mut d5 = None;
    let mut p1 = None;
    let mut p3 = None;
    for (k, &v) in ex {
        if k.ends_with("d_3/2") {
            d3 = Some(v);
        } else if k.ends_with("d_5/2") {
            d5 = Some(v);
        } else if k.ends_with("p_1/2") {
            p1 = Some(v);
        } else if k.ends_with("p_3/2") {
            p3 = Some(v);
        }
    }
    if let (Some(v3), Some(v5)) = (d3, d5) {
        let split = (v5 - v3).abs();
        let tol_fs = (0.25 * split).max(20.0);
        if (th_cm - v5).abs() <= tol_fs {
            return Some((2, Some(-3)));
        }
        if (th_cm - v3).abs() <= tol_fs {
            return Some((2, Some(2)));
        }
        let d_avg = 0.5 * (v3 + v5);
        if (th_cm - d_avg).abs() <= split + 400.0 {
            return Some((2, None));
        }
    }
    if let (Some(v1), Some(v3)) = (p1, p3) {
        let split = (v3 - v1).abs();
        let p_avg = 0.5 * (v1 + v3);
        if (th_cm - p_avg).abs() <= split + 500.0 {
            return Some((1, None));
        }
    }
    None
}

// Require the same quarter-spacing margin when matching an anchor and
// when propagating one step. Larger excursions can change the winding
// number over two adjacent steps. Start a new segment and require an
// independent anchor there instead of counting the intervening perturber.
const SERIES_STEP_TOL: f64 = 0.25;

#[derive(Debug)]
struct TrackedSeries<T> {
    labeled: BTreeMap<usize, T>,
    #[cfg_attr(not(test), allow(dead_code))]
    collisions: BTreeMap<usize, Vec<T>>,
    #[cfg_attr(not(test), allow(dead_code))]
    unlabeled: Vec<T>,
}

struct P1RootCandidate {
    a_s0: f64,
    a_s1: f64,
    zo2: f64,
    lv: crate::hyperfine_mqdt::HyperfineMqdtLevel,
}

fn fano_p1_level_from_candidate(
    ip_cm: f64,
    n: usize,
    s: usize,
    cand: P1RootCandidate,
) -> DivalentLevel {
    let g_j = cand.a_s0 * cand.a_s0 * lande_gj_ls(1, 0.0, 1.0)
        + cand.a_s1 * cand.a_s1 * lande_gj_ls(1, 1.0, 1.0)
        + (1.0 - cand.zo2) * 1.25;
    DivalentLevel {
        methods: vec![Method::TwoElectronMqdt],
        n,
        l: 1,
        s,
        j: 1.0,
        energy_cm: cand.lv.energy_cm,
        binding_energy_cm: ip_cm - cand.lv.energy_cm,
        nu: cand.lv.nu,
        quantum_defect: (n as f64) - cand.lv.nu,
        open_channel_fraction: cand.zo2,
        closed_channel_fractions: vec![(1.0 - cand.zo2).max(0.0)],
        closed_channel_amps: vec![],
        ls_singlet_amp: cand.a_s0,
        ls_triplet_amp: cand.a_s1,
        lande_gj: g_j,
        field_methods: Default::default(),
    }
}

/// Extract up to `max_anchors` lowest-`n` levels from an existing anchored single-series ladder
/// that overlap the low-`nu` entry of `roots`.
fn entry_anchors_from_ladder<T>(
    ladder: &BTreeMap<usize, DivalentLevel>,
    roots: &[T],
    nu_of: impl Fn(&T) -> f64,
    max_anchors: usize,
) -> Vec<(usize, f64)> {
    let Some(min_nu) =
        roots.iter().map(nu_of).filter(|nu| nu.is_finite()).min_by(|a, b| a.total_cmp(b))
    else {
        return Vec::new();
    };
    ladder
        .iter()
        .filter(|(_, lv)| lv.nu.is_finite() && lv.nu >= min_nu - SERIES_STEP_TOL)
        .take(max_anchors)
        .map(|(&n, lv)| (n, lv.nu))
        .collect()
}

/// Label a single Rydberg series by continuous `Delta nu` tracking anchored to genuine `(n, nu)`
/// references. Handles reordered input, smooth quantum-defect drift across rounding boundaries,
/// and missing roots; separates colliding labels and leaves unanchored or ambiguous segments
/// unlabeled rather than guessing or silently overwriting.
fn track_series_roots<T>(
    roots: Vec<T>,
    nu_of: impl Fn(&T) -> f64,
    anchors: &[(usize, f64)],
) -> TrackedSeries<T> {
    let mut out = TrackedSeries {
        labeled: BTreeMap::new(),
        collisions: BTreeMap::new(),
        unlabeled: Vec::new(),
    };
    let mut finite: Vec<(f64, T)> = Vec::with_capacity(roots.len());
    for item in roots {
        let nu = nu_of(&item);
        if nu.is_finite() {
            finite.push((nu, item));
        } else {
            out.unlabeled.push(item);
        }
    }
    finite.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut segments: Vec<Vec<(f64, isize, T)>> = Vec::new();
    let mut group_start_nu = 0.0;
    for (nu, item) in finite {
        let step = segments.last().and_then(|seg| seg.last()).map(|&(prev_nu, prev_rel, _)| {
            let dnu = nu - prev_nu;
            let dn_f = dnu.round();
            let resid = (dnu - dn_f).abs();
            let dn = dn_f as isize;
            let ok =
                resid <= SERIES_STEP_TOL && (dn != 0 || (nu - group_start_nu) <= SERIES_STEP_TOL);
            (ok, dn, prev_rel + dn)
        });
        match step {
            Some((true, dn, rel_n)) => {
                if dn != 0 {
                    group_start_nu = nu;
                }
                segments.last_mut().unwrap().push((nu, rel_n, item));
            }
            _ => {
                group_start_nu = nu;
                segments.push(vec![(nu, 0, item)]);
            }
        }
    }

    for seg in segments {
        let mut shift: Option<isize> = None;
        let mut ambiguous = false;
        for &(anchor_n, anchor_nu) in anchors {
            if !anchor_nu.is_finite() {
                continue;
            }
            let Some(&(best_nu, best_rel, _)) = seg
                .iter()
                .min_by(|a, b| (a.0 - anchor_nu).abs().total_cmp(&(b.0 - anchor_nu).abs()))
            else {
                continue;
            };
            if (best_nu - anchor_nu).abs() > SERIES_STEP_TOL {
                continue;
            }
            let cand = anchor_n as isize - best_rel;
            match shift {
                None => shift = Some(cand),
                Some(prev) if prev == cand => {}
                Some(_) => {
                    ambiguous = true;
                    break;
                }
            }
        }

        let Some(base_n) = shift.filter(|_| !ambiguous) else {
            out.unlabeled.extend(seg.into_iter().map(|(_, _, item)| item));
            continue;
        };

        for (_, rel_n, item) in seg {
            let n_signed = base_n + rel_n;
            if n_signed <= 0 {
                out.unlabeled.push(item);
                continue;
            }
            let n = n_signed as usize;
            if let Some(group) = out.collisions.get_mut(&n) {
                group.push(item);
            } else if let Some(prev) = out.labeled.remove(&n) {
                out.collisions.insert(n, vec![prev, item]);
            } else {
                out.labeled.insert(n, item);
            }
        }
    }

    out
}

fn project_fano_alpha(
    model: &crate::hyperfine_mqdt::FanoMqdtSpec,
    amps: &[f64],
    alpha_idx: usize,
) -> f64 {
    let mut acc = 0.0;
    for (i, &ai) in amps.iter().enumerate() {
        acc += model.u_base[(i, alpha_idx)] * ai;
    }
    acc
}

fn eval_single_keff(
    ip: f64,
    rmu: f64,
    use_eip: bool,
    ser: &MqdtSingleSeriesData,
    e_cm: f64,
    nu_o: f64,
) -> (f64, f64, Vec<f64>, Vec<f64>) {
    let esc = if use_eip { (ip - e_cm) / ip } else { -(ip - e_cm) / rmu };
    let m_c = ser.closed_thresholds_cm.len();
    let k00 = ser.k_open[0] + ser.k_open[1] * esc;
    if m_c == 0 {
        return (k00, 1.0, vec![], vec![]);
    }
    let mut a_cc = Mat::<f64>::zeros(m_c, m_c);
    let mut ncs = vec![0.0; m_c];
    let mut ts = vec![0.0; m_c];
    for c in 0..m_c {
        let nc = (rmu / (ser.closed_thresholds_cm[c] - e_cm).max(1.0)).sqrt();
        let tc = (PI * nc).tan();
        ncs[c] = nc;
        ts[c] = tc;
        a_cc[(c, c)] = ser.k_cc_diag[c][0] + ser.k_cc_diag[c][1] * esc + tc;
    }
    if m_c == 2 {
        a_cc[(0, 1)] = ser.k_cc_off;
        a_cc[(1, 0)] = ser.k_cc_off;
    }
    let koc = crate::linalg::col_from_slice(&ser.k_oc);
    let b = crate::linalg::lu_solve_vec(&a_cc, &koc).unwrap_or_else(|| Col::zeros(m_c));
    let keff = k00 - crate::linalg::dot(koc.as_ref(), b.as_ref());
    let mut c_weights = vec![0.0; m_c];
    let mut c_signed = vec![0.0; m_c];
    let mut sum_c = 0.0;
    let cos_o = (PI * nu_o).cos();
    let inv_sec_o = 1.0 / (1.0 + keff * keff).sqrt();
    let s_o = if cos_o >= 0.0 { 1.0 } else { -1.0 };
    for c in 0..m_c {
        let sec_c = (1.0 + ts[c] * ts[c]).sqrt();
        let cos_c = (PI * ncs[c]).cos();
        let s_c = if cos_c >= 0.0 { 1.0 } else { -1.0 };
        let mag = (ncs[c] / nu_o).powf(1.5) * sec_c * inv_sec_o;
        let amp = -s_o * s_c * mag * b[c];
        let w = amp * amp;
        c_weights[c] = w;
        c_signed[c] = amp;
        sum_c += w;
    }
    let zo2 = 1.0 / (1.0 + sum_c);
    let a_open = zo2.sqrt();
    let zc2: Vec<f64> = c_weights.into_iter().map(|w| w * zo2).collect();
    let zc_amps: Vec<f64> = c_signed.into_iter().map(|a| a * a_open).collect();
    (keff, zo2, zc2, zc_amps)
}

/// Resolved root tuple carrying `(nu, e_cm, zo2, zc2, zc_amps, a_singlet, a_triplet, lande_gj)`.
type ResolvedRoot = (f64, f64, f64, Vec<f64>, Vec<f64>, f64, f64, f64);

#[allow(clippy::too_many_arguments)]
fn label_roots_from_anchors(
    roots: &[ResolvedRoot],
    anchors: &[[f64; 2]],
    ip: f64,
    ground_n: usize,
    l: usize,
    s: usize,
    j: f64,
) -> BTreeMap<usize, DivalentLevel> {
    let mut out = BTreeMap::new();
    if roots.is_empty() || anchors.is_empty() {
        return out;
    }
    let mut anchor_idx = Vec::new();
    for &[nf, e_ref] in anchors {
        let n = nf.round() as usize;
        if let Some((idx, _)) = roots
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| (a.1 - e_ref).abs().total_cmp(&(b.1 - e_ref).abs()))
        {
            anchor_idx.push((n, idx));
        }
    }
    anchor_idx.sort_by_key(|&(n, _)| n);

    let open_indices: Vec<usize> =
        roots.iter().enumerate().filter(|(_, r)| r.2 >= 0.35).map(|(i, _)| i).collect();
    let mut pos_map = BTreeMap::new();
    for (pos, &ri) in open_indices.iter().enumerate() {
        pos_map.insert(ri, pos);
    }

    let mut offsets: Vec<i32> = Vec::new();
    for &(n, ri) in &anchor_idx {
        if let Some(&pos) = pos_map.get(&ri) {
            offsets.push(n as i32 - pos as i32);
        }
    }
    offsets.sort();
    let base_offset = if offsets.is_empty() {
        anchor_idx[0].0 as i32 - anchor_idx[0].1 as i32
    } else {
        offsets[offsets.len() / 2]
    };
    let n_floor = n_min_valence(ground_n, l) as i32;

    for (pos, &ri) in open_indices.iter().enumerate() {
        let n_i = pos as i32 + base_offset;
        if n_i < n_floor {
            continue;
        }
        let n = n_i as usize;
        let (nu, e_cm, zo2, ref zc2, ref zc_amps, a_s0, a_s1, gj) = roots[ri];
        out.insert(
            n,
            DivalentLevel {
                methods: vec![Method::TwoElectronMqdt],
                n,
                l,
                s,
                j,
                energy_cm: e_cm,
                binding_energy_cm: ip - e_cm,
                nu,
                quantum_defect: (n as f64) - nu,
                open_channel_fraction: zo2,
                closed_channel_fractions: zc2.clone(),
                closed_channel_amps: zc_amps.clone(),
                ls_singlet_amp: a_s0,
                ls_triplet_amp: a_s1,
                lande_gj: gj,
                field_methods: Default::default(),
            },
        );
    }

    for &(n, ri) in &anchor_idx {
        let (nu, e_cm, zo2, ref zc2, ref zc_amps, a_s0, a_s1, gj) = roots[ri];
        out.insert(
            n,
            DivalentLevel {
                methods: vec![Method::TwoElectronMqdt],
                n,
                l,
                s,
                j,
                energy_cm: e_cm,
                binding_energy_cm: ip - e_cm,
                nu,
                quantum_defect: (n as f64) - nu,
                open_channel_fraction: zo2,
                closed_channel_fractions: zc2.clone(),
                closed_channel_amps: zc_amps.clone(),
                ls_singlet_amp: a_s0,
                ls_triplet_amp: a_s1,
                lande_gj: gj,
                field_methods: Default::default(),
            },
        );
    }
    out
}

fn solve_single_series(
    ip: f64,
    rmu: f64,
    ground_n: usize,
    use_eip: bool,
    ser: &MqdtSingleSeriesData,
) -> BTreeMap<usize, DivalentLevel> {
    let nu_min = 1.8f64;
    let nu_max = 80.0f64;
    let step = 0.015f64;
    let n_grid = ((nu_max - nu_min) / step).ceil() as usize;
    let mut nus = Vec::with_capacity(n_grid + 1);
    let mut mu_raw = Vec::with_capacity(n_grid + 1);

    for i in 0..=n_grid {
        let nu = nu_min + step * (i as f64);
        let e_cm = ip - rmu / (nu * nu);
        let (keff, _, _, _) = eval_single_keff(ip, rmu, use_eip, ser, e_cm, nu);
        nus.push(nu);
        mu_raw.push(keff.atan() / PI);
    }

    let mut mu_u = vec![0.0; mu_raw.len()];
    mu_u[0] = mu_raw[0];
    for i in 1..mu_raw.len() {
        mu_u[i] = mu_u[i - 1] + wrap_half(mu_raw[i] - mu_u[i - 1]);
    }

    let gj_pure = lande_gj_ls(ser.l, ser.s as f64, ser.j);
    let mut roots: Vec<ResolvedRoot> = Vec::new();
    for i in 0..n_grid {
        let f0 = (PI * (nus[i] + mu_u[i])).sin();
        let f1 = (PI * (nus[i + 1] + mu_u[i + 1])).sin();
        if f0 * f1 <= 0.0 {
            let f_ex = |nu_v: f64| -> f64 {
                let ev = ip - rmu / (nu_v * nu_v);
                let (ke, _, _, _) = eval_single_keff(ip, rmu, use_eip, ser, ev, nu_v);
                (PI * (nu_v + ke.atan() / PI)).sin()
            };
            let nu_r = brentq(f_ex, nus[i], nus[i + 1], 1.0e-12);
            if f_ex(nu_r).abs() > 1.0e-4 {
                continue;
            }
            if roots.last().is_some_and(|r| (nu_r - r.0).abs() < 1.0e-4) {
                continue;
            }
            let e_r = ip - rmu / (nu_r * nu_r);
            let (_, zo2, zc2, zc_amps) = eval_single_keff(ip, rmu, use_eip, ser, e_r, nu_r);
            let a_open = zo2.max(0.0).sqrt();
            let (a_s0, a_s1) = if ser.s == 0 { (a_open, 0.0) } else { (0.0, a_open) };
            // For J = 0 (e.g. 1S0, 3P0), Lande g_J is strictly 0.0 identically.
            let gj = if ser.j <= 0.0 { 0.0 } else { gj_pure };
            roots.push((nu_r, e_r, zo2, zc2, zc_amps, a_s0, a_s1, gj));
        }
    }

    label_roots_from_anchors(&roots, &ser.anchors, ip, ground_n, ser.l, ser.s, ser.j)
}

type CoupledKResult = ([[f64; 2]; 2], Vec<[f64; 2]>, Vec<f64>, Vec<f64>);

fn eval_k_coupled_d2(ip: f64, rmu: f64, cd: &MqdtCoupledD2Data, e_cm: f64) -> CoupledKResult {
    if cd.mode == "six_channel" {
        let x = &cd.x22;
        let e = (ip - e_cm) / ip;
        let k_oo = [[x[0] + x[1] * e, x[4]], [x[4], x[2] + x[3] * e]];
        let k_oc = [[x[5], x[7], x[9], x[18]], [x[6], x[8], x[10], *x.get(21).unwrap_or(&0.0)]];
        let mut ncs = vec![0.0; 4];
        let mut ts = vec![0.0; 4];
        for c in 0..4 {
            ncs[c] = (rmu / (cd.closed_thresholds_cm[c] - e_cm).max(1.0)).sqrt();
            ts[c] = (PI * ncs[c]).tan();
        }
        let mut a_cc = Mat::<f64>::zeros(4, 4);
        a_cc[(0, 0)] = x[11] + x[12] * e + ts[0];
        a_cc[(1, 1)] = x[13] + x[14] * e + ts[1];
        a_cc[(0, 1)] = x[15];
        a_cc[(1, 0)] = x[15];
        a_cc[(2, 2)] = x[16] + x[17] * e + ts[2];
        a_cc[(3, 3)] = x[19] + x[20] * e + ts[3];

        let mut rhs = Mat::<f64>::zeros(4, 2);
        for c in 0..4 {
            rhs[(c, 0)] = k_oc[0][c];
            rhs[(c, 1)] = k_oc[1][c];
        }
        let b = crate::linalg::lu_solve_mat(&a_cc, &rhs).unwrap_or_else(|| Mat::zeros(4, 2));
        let mut keff = k_oo;
        let mut b_rows = Vec::with_capacity(4);
        for c in 0..4 {
            b_rows.push([b[(c, 0)], b[(c, 1)]]);
            for a in 0..2 {
                for b2 in 0..2 {
                    keff[a][b2] -= k_oc[a][c] * b[(c, b2)];
                }
            }
        }
        (keff, b_rows, ncs, ts)
    } else {
        let x = &cd.x11;
        let eps = -(ip - e_cm) / rmu;
        let mut k = [[x[0] + x[1] * eps, x[4]], [x[4], x[2] + x[3] * eps]];
        let mut ncs = Vec::with_capacity(2);
        let mut ts = Vec::with_capacity(2);
        let mut b_rows = Vec::with_capacity(2);
        for c in 0..2 {
            let ga = x[5 + 3 * c];
            let gb = x[6 + 3 * c];
            let kc = x[7 + 3 * c];
            let nc = (rmu / (cd.closed_thresholds_cm[c] - e_cm).max(1.0)).sqrt();
            let tc = (PI * nc).tan();
            let den = {
                let d = tc + kc;
                if d.abs() < 1.0e-12 {
                    1.0e-12
                } else {
                    d
                }
            };
            k[0][0] -= (ga * ga) / den;
            k[0][1] -= (ga * gb) / den;
            k[1][0] -= (ga * gb) / den;
            k[1][1] -= (gb * gb) / den;
            ncs.push(nc);
            ts.push(tc);
            b_rows.push([ga / den, gb / den]);
        }
        (k, b_rows, ncs, ts)
    }
}

fn eigh_2x2(m: [[f64; 2]; 2]) -> ([f64; 2], [[f64; 2]; 2]) {
    let tr = m[0][0] + m[1][1];
    let df = m[0][0] - m[1][1];
    let rd = (df * df + 4.0 * m[0][1] * m[0][1]).sqrt();
    let l0 = 0.5 * (tr - rd);
    let l1 = 0.5 * (tr + rd);
    let (v0, v1) = if m[0][1].abs() > 1.0e-14 {
        let a = l0 - m[1][1];
        let b = m[0][1];
        let nrm = a.hypot(b);
        let v0 = [a / nrm, b / nrm];
        (v0, [-v0[1], v0[0]])
    } else if m[0][0] <= m[1][1] {
        ([1.0, 0.0], [0.0, 1.0])
    } else {
        ([0.0, 1.0], [1.0, 0.0])
    };
    ([l0, l1], [v0, v1])
}

/// Evaluate exact normalized channel amplitudes `(zo2, zc2, zc_amps, a_1d2, a_3d2, lande_gj)` at a
/// bound root `nu_r` of the coupled `D2` MQDT system.
fn coupled_d2_channel_state(
    ip: f64,
    rmu: f64,
    cd: &MqdtCoupledD2Data,
    nu_r: f64,
) -> (f64, Vec<f64>, Vec<f64>, f64, f64, f64) {
    let e_r = ip - rmu / (nu_r * nu_r);
    let (keff, b_rows, ncs, ts) = eval_k_coupled_d2(ip, rmu, cd, e_r);
    let tan_nu = (PI * nu_r).tan();
    let m_mat = [[keff[0][0] + tan_nu, keff[0][1]], [keff[1][0], keff[1][1] + tan_nu]];
    let (w_m, v_m) = eigh_2x2(m_mat);
    let c_o = if w_m[0].abs() <= w_m[1].abs() { v_m[0] } else { v_m[1] };

    // Exact Seaton / Vaillant-2024 Eq. (117) signed closed-channel amplitudes:
    //   Z_o = (-1)^{l_o+1} nu_o^{3/2} c_o / cos(pi nu_o),
    //   Z_c = (-1)^{l_c+1} nu_c^{3/2} (-b_c . c_o) / cos(pi nu_c).
    // Multiplying all channels by s_o = (-1)^{l_o+1} sgn(cos(pi nu_o)) preserves `a_o = c_o * inv_norm`
    // bit-for-bit while keeping exact relative signs across all open and closed channels.
    let cos_o = (PI * nu_r).cos();
    let s_o = if cos_o >= 0.0 { -1.0 } else { 1.0 }; // l_o = 2 => (-1)^{l_o+1} = -1
    let l_c_six = [0usize, 0, 1, 2];
    let mut c_c = Vec::with_capacity(b_rows.len());
    let mut sum_c2 = 0.0;
    for c in 0..b_rows.len() {
        let bc = b_rows[c][0] * c_o[0] + b_rows[c][1] * c_o[1];
        let l_c = if cd.mode == "six_channel" { l_c_six[c.min(3)] } else { 0 };
        let ph_c = if (l_c + 1).is_multiple_of(2) { 1.0 } else { -1.0 };
        let cos_c = (PI * ncs[c]).cos();
        let inv_cos_c =
            (1.0 + ts[c] * ts[c]).sqrt().copysign(if cos_c == 0.0 { 1.0 } else { cos_c });
        let amp = s_o * ph_c * (ncs[c] / nu_r).powf(1.5) * cos_o.abs() * inv_cos_c * (-bc);
        sum_c2 += amp * amp;
        c_c.push(amp);
    }
    let inv_norm = 1.0 / (1.0 + sum_c2).sqrt();
    let a_o = [c_o[0] * inv_norm, c_o[1] * inv_norm];
    let zc_amps: Vec<f64> = c_c.iter().map(|&v| v * inv_norm).collect();
    let zc2: Vec<f64> = zc_amps.iter().map(|&v| v * v).collect();
    let zo2 = a_o[0] * a_o[0] + a_o[1] * a_o[1];

    let g_1d2 = lande_gj_ls(2, 0.0, 2.0); // 1.0
    let g_3d2 = lande_gj_ls(2, 1.0, 2.0); // 1.167053

    if cd.mode == "six_channel" {
        // Vaillant 2024 Table I open channels are jj-coupled: [5s1/2 nd5/2, 5s1/2 nd3/2].
        // Recouple to LS [1D2, 3D2] via exact U_jj_ls^T:
        let s35 = (3.0_f64 / 5.0).sqrt();
        let s25 = (2.0_f64 / 5.0).sqrt();
        let a_1d2 = s35 * a_o[0] + s25 * a_o[1];
        let a_3d2 = -s25 * a_o[0] + s35 * a_o[1];
        // Closed channel g-factors: [4d5/2 ns1/2 (1.06682), 4d3/2 ns1/2 (1.10023), 5pnp 1D2 (1.0), 4dnd 3P2 (1.50116)]
        let g_closed = [1.06682, 1.10023, 1.0, 1.50116];
        let mut gj = a_1d2 * a_1d2 * g_1d2 + a_3d2 * a_3d2 * g_3d2;
        for (c, &zc) in zc2.iter().enumerate() {
            gj += zc * g_closed[c.min(3)];
        }
        (zo2, zc2, zc_amps, a_1d2, a_3d2, gj)
    } else {
        // Two-perturber LS open basis: [1D2, 3D2]
        let a_1d2 = a_o[0];
        let a_3d2 = a_o[1];
        let gj = a_1d2 * a_1d2 * g_1d2 + a_3d2 * a_3d2 * g_3d2 + (1.0 - zo2) * 1.10;
        (zo2, zc2, zc_amps, a_1d2, a_3d2, gj)
    }
}

fn solve_coupled_d2(
    ip: f64,
    rmu: f64,
    ground_n: usize,
    cd: &MqdtCoupledD2Data,
) -> (BTreeMap<usize, DivalentLevel>, BTreeMap<usize, DivalentLevel>) {
    let nu_min: f64 = if cd.mode == "six_channel" { 2.8 } else { 8.5 };
    let nu_max = 80.0f64;
    let step = 0.02f64;
    let n_grid = ((nu_max - nu_min) / step).ceil() as usize;

    let mut nu_grid = Vec::with_capacity(n_grid + 1);
    let mut mu_a = vec![0.0; n_grid + 1];
    let mut mu_b = vec![0.0; n_grid + 1];
    let mut prev_v: Option<[[f64; 2]; 2]> = None;

    for i in 0..=n_grid {
        let nu = nu_min + step * (i as f64);
        let e_cm = ip - rmu / (nu * nu);
        let (k, _, _, _) = eval_k_coupled_d2(ip, rmu, cd, e_cm);
        let (mut w, mut v) = eigh_2x2(k);
        if let Some(pv) = prev_v {
            let same = (v[0][0] * pv[0][0] + v[0][1] * pv[0][1]).abs()
                + (v[1][0] * pv[1][0] + v[1][1] * pv[1][1]).abs();
            let swap = (v[1][0] * pv[0][0] + v[1][1] * pv[0][1]).abs()
                + (v[0][0] * pv[1][0] + v[0][1] * pv[1][1]).abs();
            if swap > same {
                w.swap(0, 1);
                v.swap(0, 1);
            }
            for col in 0..2 {
                if v[col][0] * pv[col][0] + v[col][1] * pv[col][1] < 0.0 {
                    v[col][0] = -v[col][0];
                    v[col][1] = -v[col][1];
                }
            }
        }
        prev_v = Some(v);
        nu_grid.push(nu);
        mu_a[i] = w[0].atan() / PI;
        mu_b[i] = w[1].atan() / PI;
    }

    let unwrap = |arr: &[f64]| -> Vec<f64> {
        let mut u = vec![0.0; arr.len()];
        u[0] = arr[0];
        for i in 1..arr.len() {
            u[i] = u[i - 1] + wrap_half(arr[i] - u[i - 1]);
        }
        u
    };
    let u_a = unwrap(&mu_a);
    let u_b = unwrap(&mu_b);

    let extract_roots = |u_arr: &[f64]| -> Vec<ResolvedRoot> {
        let mut rts: Vec<ResolvedRoot> = Vec::new();
        for i in 0..n_grid {
            let f0 = (PI * (nu_grid[i] + u_arr[i])).sin();
            let f1 = (PI * (nu_grid[i + 1] + u_arr[i + 1])).sin();
            if f0 * f1 <= 0.0 {
                let t = f0.abs() / (f0.abs() + f1.abs()).max(1.0e-30);
                let u_ref = u_arr[i] + t * (u_arr[i + 1] - u_arr[i]);
                let f_ex = |nu_v: f64| -> f64 {
                    let ev = ip - rmu / (nu_v * nu_v);
                    let (kv, _, _, _) = eval_k_coupled_d2(ip, rmu, cd, ev);
                    let (wv, _) = eigh_2x2(kv);
                    let m0 = wv[0].atan() / PI;
                    let m1 = wv[1].atan() / PI;
                    let mp = if wrap_half(m0 - u_ref).abs() <= wrap_half(m1 - u_ref).abs() {
                        m0
                    } else {
                        m1
                    };
                    (PI * (nu_v + mp)).sin()
                };
                let nu_r = brentq(f_ex, nu_grid[i], nu_grid[i + 1], 1.0e-12);
                if f_ex(nu_r).abs() > 1.0e-4 {
                    continue;
                }
                if rts.last().is_some_and(|r| (nu_r - r.0).abs() < 1.0e-4) {
                    continue;
                }
                let e_r = ip - rmu / (nu_r * nu_r);
                let (zo_r, zc_r, zc_amps_r, a_1d, a_3d, gj) =
                    coupled_d2_channel_state(ip, rmu, cd, nu_r);
                rts.push((nu_r, e_r, zo_r, zc_r, zc_amps_r, a_1d, a_3d, gj));
            }
        }
        rts
    };

    let r_a = extract_roots(&u_a);
    let r_b = extract_roots(&u_b);

    let mut anc_a = Vec::new();
    let mut anc_b = Vec::new();
    for &anc in cd.anchors_1d2.iter().chain(cd.anchors_3d2.iter()) {
        let da = r_a.iter().map(|r| (r.1 - anc[1]).abs()).fold(f64::INFINITY, f64::min);
        let db = r_b.iter().map(|r| (r.1 - anc[1]).abs()).fold(f64::INFINITY, f64::min);
        if da <= db {
            anc_a.push(anc);
        } else {
            anc_b.push(anc);
        }
    }
    let lad_a = label_roots_from_anchors(&r_a, &anc_a, ip, ground_n, 2, 0, 2.0);
    let lad_b = label_roots_from_anchors(&r_b, &anc_b, ip, ground_n, 2, 1, 2.0);

    let e1_tr: BTreeMap<usize, f64> =
        cd.anchors_1d2.iter().map(|a| (a[0].round() as usize, a[1])).collect();
    let e3_tr: BTreeMap<usize, f64> =
        cd.anchors_3d2.iter().map(|a| (a[0].round() as usize, a[1])).collect();
    let common_ns: Vec<usize> = e1_tr.keys().filter(|k| e3_tr.contains_key(k)).copied().collect();
    let ord_lt: BTreeMap<usize, bool> =
        common_ns.iter().map(|&n| (n, e1_tr[&n] < e3_tr[&n])).collect();
    let gap_arr: Vec<f64> =
        u_a.iter().zip(u_b.iter()).map(|(&a, &b)| wrap_half(a - b).abs()).collect();

    let is_1d2_lower = |n: usize, nu_mid: f64| -> bool {
        if common_ns.is_empty() {
            return true;
        }
        if n <= common_ns[0] {
            return ord_lt[&common_ns[0]];
        }
        if n >= *common_ns.last().unwrap() {
            return ord_lt[common_ns.last().unwrap()];
        }
        if let Some(&v) = ord_lt.get(&n) {
            return v;
        }
        let lo_n = *common_ns.iter().rfind(|&&k| k < n).unwrap();
        let hi_n = *common_ns.iter().find(|&&k| k > n).unwrap();
        if ord_lt[&lo_n] == ord_lt[&hi_n] {
            return ord_lt[&lo_n];
        }
        let nu_lo = (rmu / (ip - 0.5 * (e1_tr[&lo_n] + e3_tr[&lo_n])).max(1.0)).sqrt();
        let nu_hi = (rmu / (ip - 0.5 * (e1_tr[&hi_n] + e3_tr[&hi_n])).max(1.0)).sqrt();
        let (a_lo, a_hi) = (nu_lo.min(nu_hi), nu_lo.max(nu_hi));
        let mut best_g = f64::INFINITY;
        let mut nu_cr = 0.5 * (a_lo + a_hi);
        for (i, &nv) in nu_grid.iter().enumerate() {
            if nv >= a_lo && nv <= a_hi && gap_arr[i] < best_g {
                best_g = gap_arr[i];
                nu_cr = nv;
            }
        }
        if nu_mid > nu_cr {
            ord_lt[&hi_n]
        } else {
            ord_lt[&lo_n]
        }
    };

    let mut m1 = BTreeMap::new();
    let mut m3 = BTreeMap::new();
    let mut all_ns: Vec<usize> = lad_a.keys().chain(lad_b.keys()).copied().collect();
    all_ns.sort();
    all_ns.dedup();
    for n in all_ns {
        match (lad_a.get(&n), lad_b.get(&n)) {
            (Some(a), Some(b)) => {
                let (lo, hi) = if a.energy_cm <= b.energy_cm { (a, b) } else { (b, a) };
                let nu_mid = (rmu / (ip - 0.5 * (lo.energy_cm + hi.energy_cm)).max(1.0e-6)).sqrt();
                let (mut lv1, mut lv3) = if is_1d2_lower(n, nu_mid) {
                    (lo.clone(), hi.clone())
                } else {
                    (hi.clone(), lo.clone())
                };
                lv1.s = 0;
                lv3.s = 1;
                m1.insert(n, lv1);
                m3.insert(n, lv3);
            }
            (Some(a), None) => {
                let mut lv1 = a.clone();
                lv1.s = 0;
                m1.insert(n, lv1);
            }
            (None, Some(b)) => {
                let mut lv3 = b.clone();
                lv3.s = 1;
                m3.insert(n, lv3);
            }
            (None, None) => {}
        }
    }
    (m1, m3)
}

#[cfg(test)]
#[path = "unit_tests/divalent.rs"]
mod tests;
