//! Divalent Lu-Fano multichannel quantum defect theory (MQDT) for `88Sr`, `87Sr`,
//! `174Yb`, and `171Yb`, including full channel-weighted E1/E2 dipoles, radiative and
//! blackbody lifetimes, perturbed Lande `g_J` Zeeman/diamagnetic maps, DC Stark maps,
//! two-photon excitation Rabi budgets, non-perturbative pair curves `V(R, theta, E, B)`,
//! Forster resonance scanning, and clock magic wavelengths.

use std::collections::{BTreeMap, HashMap};
use std::f64::consts::PI;

use anyhow::{bail, Result};
use colmat::{Col, Mat, Scale};
use serde::{Deserialize, Serialize};

use crate::angular::{
    angular_sin2_theta_lsj, ck_lsj, lande_gj_ls, mu_z_matrix_elem_lsj, multipole_angular_weight,
    u_ls_to_jj, wigner3j,
};
use crate::atoms::{AtomData, MqdtCoupledD2Data, MqdtSingleSeriesData};
use crate::constants::{
    l_letter, omega_au_to_wavelength_nm, A0_M, A0_UM, B_AU_GAUSS, C3_AU_TO_GHZ_UM3,
    C5_AU_TO_GHZ_UM5, C6_AU_TO_GHZ_UM6, C8_AU_TO_GHZ_UM8, CM_TO_GHZ, C_AU, C_SI, EPS0_SI,
    E_AU_V_PER_CM, E_CHARGE_SI, HA_TO_CM, HA_TO_GHZ, HA_TO_MHZ, H_SI, KB_AU_PER_K, MU_B_MHZ_PER_G,
    POL_AU_TO_MHZ_PER_VCM2, TIME_AU_S,
};
use crate::fields::{
    CoolingResult, CoolingTransition, DecayChannel, LifetimeResult, SinglePhotonDriveResult,
    StarkPoint, StarkResult, TwoPhotonResult, ZeemanPoint, ZeemanResult,
};
use crate::hyperfine_mqdt::{
    build_yb174_fano_model, core_polarization_quantum_defect, hydrogenic_fs_mu_shift,
};
use crate::numerov::{radial_e1_rydberg, radial_e2_rydberg};
use crate::pair::{
    DressedPairState, ForsterCandidate, ForsterChannel, ForsterScanResult, PairCurvePoint,
    PairInteractionResult, PairSpectrumPoint,
};
use crate::par::*;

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
    /// Open-channel singlet (`S = 0`) amplitude in the `LS` close-coupling basis.
    #[serde(default)]
    pub ls_singlet_amp: f64,
    /// Open-channel triplet (`S = 1`) amplitude in the `LS` close-coupling basis.
    #[serde(default)]
    pub ls_triplet_amp: f64,
    /// Channel-weighted MQDT Lande `g_J` factor (captures singlet-triplet & perturber mixing).
    #[serde(default)]
    pub lande_gj: f64,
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

/// Resolved ladder and MQDT evaluator for a divalent species.
#[derive(Debug, Clone)]
pub struct DivalentAtom {
    pub data: AtomData,
    single_ladders: BTreeMap<(usize, usize, i32), BTreeMap<usize, DivalentLevel>>,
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

/// Solve single-channel Rydberg-Ritz equation `nu = n - (mu_int + mu0 + mu2/nu^2 + mu4/nu^4)`
/// via fixed-point iteration (exact to `< 1e-13`).
fn solve_single_channel_rydberg_ritz(n: usize, mu_int: f64, mu_poly: &[f64]) -> (f64, f64) {
    let nf = n as f64;
    let mu0 = mu_poly.first().copied().unwrap_or(0.0);
    let mut nu = (nf - mu_int - mu0).max(1.2);
    for _ in 0..8 {
        let eps = 1.0 / (nu * nu);
        let mut mu_frac = 0.0;
        let mut p = 1.0;
        for &c in mu_poly {
            mu_frac += c * p;
            p *= eps;
        }
        let nu_new = (nf - mu_int - mu_frac).max(1.2);
        if (nu_new - nu).abs() < 1.0e-13 {
            nu = nu_new;
            break;
        }
        nu = nu_new;
    }
    (nu, nf - nu)
}

impl DivalentAtom {
    /// Construct and solve all perturbed MQDT ladders from the species' `atoms/*.json` record.
    pub fn new(data: AtomData) -> Result<Self> {
        let mqdt = data
            .mqdt
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("species {} has no MQDT table", data.species))?;
        let ip = data.ip_cm.value;
        let rmu = data.r_mu_cm.value;
        let use_eip = mqdt.energy_scale == "e_ip";

        let mut single_ladders = BTreeMap::new();
        for ser in mqdt.single_series.values() {
            let lad = solve_single_series(ip, rmu, use_eip, ser);
            single_ladders.insert((ser.l, ser.s, ser.j.round() as i32), lad);
        }

        let (mut d2_singlet, mut d2_triplet) = if let Some(ref cd) = mqdt.coupled_d2 {
            solve_coupled_d2(ip, rmu, cd)
        } else {
            (BTreeMap::new(), BTreeMap::new())
        };

        // For Yb (Z = 70), enrich 6sns 1S0 (Peper 2025 Table S1 6-channel model) and coupled
        // 1P1/3P1, 1D2/3D2, 1F3/3F3, and jj-coupled +-G4 with Peper 2025 (Tables S1-S3) and
        // Kuroda 2025 (Tables S6-S8) Fano MQDT channel vectors.
        let mut s0_singlet = BTreeMap::new();
        let mut p1_singlet = BTreeMap::new();
        let mut p1_triplet = BTreeMap::new();
        let mut f3_singlet = BTreeMap::new();
        let mut f3_triplet = BTreeMap::new();
        let mut g4_plus = BTreeMap::new();
        let mut g4_minus = BTreeMap::new();
        if data.atomic_number() == 70 {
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
                    let eb_cm = s0_model.e_ref_cm - lv.energy_cm;
                    let closed: Vec<f64> = lv.channel_amps.iter().skip(1).map(|a| a * a).collect();
                    let dl = DivalentLevel {
                        n: n_est,
                        l: 0,
                        s: 0,
                        j: 0.0,
                        energy_cm: ip - eb_cm,
                        binding_energy_cm: eb_cm,
                        nu: lv.nu,
                        quantum_defect: (n_est as f64) - lv.nu,
                        open_channel_fraction: zo2,
                        closed_channel_fractions: closed,
                        ls_singlet_amp: a_s0,
                        ls_triplet_amp: 0.0,
                        lande_gj: 0.0,
                    };
                    // If a perturber falls in the same integer-n bin, keep the root with larger open fraction.
                    let replace = s0_singlet
                        .get(&n_est)
                        .is_none_or(|prev: &DivalentLevel| zo2 > prev.open_channel_fraction);
                    if replace {
                        s0_singlet.insert(n_est, dl);
                    }
                }
            }
            if let Some(p1_model) = build_yb174_fano_model(rmu, 1, 0, 1.0) {
                let p1_roots = p1_model.solve_range(&data.species, 12.0, 78.0, 0.005);
                let mut by_n: BTreeMap<
                    usize,
                    Vec<(f64, f64, f64, crate::hyperfine_mqdt::HyperfineMqdtLevel)>,
                > = BTreeMap::new();
                for lv in p1_roots {
                    let a_s0 = project_fano_alpha(&p1_model, &lv.channel_amps, 0);
                    let a_s1 = project_fano_alpha(&p1_model, &lv.channel_amps, 1);
                    let zo2 = a_s0 * a_s0 + a_s1 * a_s1;
                    if zo2 < 0.35 {
                        continue;
                    }
                    let n_est = (lv.nu + 3.952).round() as usize;
                    if n_est < 16 {
                        continue;
                    }
                    by_n.entry(n_est).or_default().push((a_s0, a_s1, zo2, lv));
                }
                for (n_est, mut group) in by_n {
                    group.sort_by(|a, b| {
                        let ma = a.0 * a.0 - a.1 * a.1;
                        let mb = b.0 * b.0 - b.1 * b.1;
                        mb.total_cmp(&ma)
                    });
                    for (idx, (a_s0, a_s1, zo2, lv)) in group.into_iter().enumerate() {
                        let is_singlet = if idx == 0 { a_s0.abs() >= a_s1.abs() } else { false };
                        let g_j = a_s0 * a_s0 * lande_gj_ls(1, 0.0, 1.0)
                            + a_s1 * a_s1 * lande_gj_ls(1, 1.0, 1.0)
                            + (1.0 - zo2) * 1.25;
                        let dl = DivalentLevel {
                            n: n_est,
                            l: 1,
                            s: if is_singlet { 0 } else { 1 },
                            j: 1.0,
                            energy_cm: lv.energy_cm,
                            binding_energy_cm: ip - lv.energy_cm,
                            nu: lv.nu,
                            quantum_defect: (n_est as f64) - lv.nu,
                            open_channel_fraction: zo2,
                            closed_channel_fractions: vec![(1.0 - zo2).max(0.0)],
                            ls_singlet_amp: a_s0,
                            ls_triplet_amp: a_s1,
                            lande_gj: g_j,
                        };
                        if is_singlet {
                            p1_singlet.entry(n_est).or_insert(dl);
                        } else {
                            p1_triplet.entry(n_est).or_insert(dl);
                        }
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
                            ls_singlet_amp: a_s0,
                            ls_triplet_amp: a_s1,
                            lande_gj: g_j,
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
                        ls_singlet_amp: a_s0,
                        ls_triplet_amp: a_s1,
                        lande_gj: g_j,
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
                        ls_singlet_amp: a_s0,
                        ls_triplet_amp: a_s1,
                        lande_gj: lv.lande_gf,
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
            single_ladders,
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

    /// Predict a divalent bound level `(n, l, s, j)` with exact channel-mixing amplitudes and Lande `g_J`.
    pub fn level(&self, n: usize, l: usize, s: usize, j: f64) -> Result<DivalentLevel> {
        // Check 6-channel 174Yb 6sns 1S0 (Peper 2025 Table S1) first
        if l == 0 && s == 0 && j.abs() < 1.0e-6 {
            if let Some(lv) = self.s0_singlet.get(&n) {
                return Ok(lv.clone());
            }
            if self.data.atomic_number() == 70 && n >= 16 {
                if let Some(s0_model) = build_yb174_fano_model(self.data.r_mu_cm.value, 0, 0, 0.0) {
                    let nu_est = (n as f64) - 4.275;
                    let roots = s0_model.solve_range(
                        &self.data.species,
                        (nu_est - 0.45).max(11.4),
                        nu_est + 0.45,
                        0.005,
                    );
                    if let Some((zo2, a_s0, lv)) = roots
                        .into_iter()
                        .map(|lv| {
                            let a_s0 = project_fano_alpha(&s0_model, &lv.channel_amps, 0);
                            (a_s0 * a_s0, a_s0, lv)
                        })
                        .filter(|(zo2, _, lv)| {
                            *zo2 >= 0.35 && (lv.nu + 4.275).round() as usize == n
                        })
                        .max_by(|a, b| a.0.total_cmp(&b.0))
                    {
                        let eb_cm = s0_model.e_ref_cm - lv.energy_cm;
                        let closed: Vec<f64> =
                            lv.channel_amps.iter().skip(1).map(|a| a * a).collect();
                        return Ok(DivalentLevel {
                            n,
                            l: 0,
                            s: 0,
                            j: 0.0,
                            energy_cm: self.data.ip_cm.value - eb_cm,
                            binding_energy_cm: eb_cm,
                            nu: lv.nu,
                            quantum_defect: (n as f64) - lv.nu,
                            open_channel_fraction: zo2,
                            closed_channel_fractions: closed,
                            ls_singlet_amp: a_s0,
                            ls_triplet_amp: 0.0,
                            lande_gj: 0.0,
                        });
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
        }
        // Check coupled 1P1 / 3P1 (Peper 2025 Table S3 for Yb)
        if l == 1 && (j - 1.0).abs() < 1.0e-6 {
            let map = if s == 0 { &self.p1_singlet } else { &self.p1_triplet };
            if let Some(lv) = map.get(&n) {
                return Ok(lv.clone());
            }
        }
        // Check coupled 1F3 / 3F3 (Kuroda 2025 Table S7 for Yb)
        if l == 3 && (j - 3.0).abs() < 1.0e-6 {
            let map = if s == 0 { &self.f3_singlet } else { &self.f3_triplet };
            if let Some(lv) = map.get(&n) {
                return Ok(lv.clone());
            }
        }
        // Check jj-coupled +-G4 (Kuroda 2025 Table S8 for Yb; s=0 -> +G4, s=1 -> -G4)
        if l == 4 && (j - 4.0).abs() < 1.0e-6 {
            let map = if s == 0 { &self.g4_plus } else { &self.g4_minus };
            if let Some(lv) = map.get(&n) {
                return Ok(lv.clone());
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
                    ls_singlet_amp: a_s0,
                    ls_triplet_amp: a_s1,
                    lande_gj: lande_gj_ls(l, s as f64, j),
                });
            }
        }
        let key = (l, s, j.round() as i32);
        if let Some(map) = self.single_ladders.get(&key) {
            if let Some(lv) = map.get(&n) {
                return Ok(lv.clone());
            }
            // Asymptotic high-n continuation beyond precomputed ladder
            if let Some(last) = map.values().last() {
                if n > last.n {
                    let mu = last.quantum_defect;
                    let nu = ((n as f64) - mu).max(1.2);
                    let eb = self.data.r_mu_cm.value / (nu * nu);
                    let (a_s0, a_s1) = if s == 0 { (1.0, 0.0) } else { (0.0, 1.0) };
                    return Ok(DivalentLevel {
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
                        ls_singlet_amp: a_s0,
                        ls_triplet_amp: a_s1,
                        lande_gj: lande_gj_ls(l, s as f64, j),
                    });
                }
            }
        }
        // High-L spectroscopic models & core-polarization fallback for l >= 3
        if l >= 3 && n > l {
            let z = self.data.atomic_number();
            let ji = j.round() as usize;
            // Exact Kuroda 2025 Table S1 single-channel models for 174Yb (3F2, 3F4, 3G3, 3G5)
            // and ARC 3.0 / Sansonetti-Nave Rydberg-Ritz defects for Sr (3F2, 3F3, 3F4).
            let rr_spec: Option<(f64, &[f64])> = match (z, l, s, ji) {
                (70, 3, 1, 2) => Some((1.0, &[0.0718252326, -1.00091963, -106.291066])),
                (70, 3, 0, 3) => Some((1.0, &[0.276158949, -12.7258012])),
                (70, 3, 1, 3) => Some((1.0, &[0.0715123712, -0.768462937])),
                (70, 3, 1, 4) => Some((1.0, &[0.0839027969, -2.91009023])),
                (70, 4, 1, 3) => Some((0.0, &[0.0260964574, -0.14139526])),
                (70, 4, 0, 4) => Some((0.0, &[0.0262659964, -0.148808463])),
                (70, 4, 1, 4) => Some((0.0, &[0.0254568575, -0.134219071])),
                (70, 4, 1, 5) => Some((0.0, &[0.02529201, -0.11588052])),
                (38, 3, 1, 2) => Some((0.0, &[0.120, -2.2, 100.0])),
                (38, 3, 1, 3) => Some((0.0, &[0.119, -2.0, 100.0])),
                (38, 3, 1, 4) => Some((0.0, &[0.120, -2.4, 120.0])),
                _ => None,
            };
            let (nu, mu) = if let Some((mu_int, poly)) = rr_spec {
                solve_single_channel_rydberg_ritz(n, mu_int, poly)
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
                ls_singlet_amp: a_s0,
                ls_triplet_amp: a_s1,
                lande_gj: lande_gj_ls(l, s as f64, j),
            });
        }
        bail!("no MQDT channel for {} (n={n}, l={l}, s={s}, j={j})", self.data.species)
    }

    /// Predict a full series from `n_min..=n_max`.
    pub fn series(
        &self,
        l: usize,
        s: usize,
        j: f64,
        n_min: usize,
        n_max: usize,
    ) -> Vec<DivalentLevel> {
        (n_min..=n_max).filter_map(|n| self.level(n, l, s, j).ok()).collect()
    }

    /// Channel-weighted MQDT reduced E1 dipole matrix element `<lv1 || d || lv2>` in `e a0`.
    ///
    /// Sums singlet (`S = 0`) and triplet (`S = 1`) open-channel contributions weighted by the
    /// exact MQDT channel amplitudes `ls_singlet_amp` and `ls_triplet_amp`, so spin-orbit mixed
    /// states (such as `88Sr 1D2/3D2` across the `4d6s` crossing and `174Yb 1P1/3P1`) carry
    /// physical intercombination transition amplitudes and reduce smoothly to single-channel
    /// Coulomb dipoles when closed-channel admixture is zeroed.
    pub fn reduced_e1(&self, lv1: &DivalentLevel, lv2: &DivalentLevel) -> f64 {
        if lv1.l.abs_diff(lv2.l) != 1 || (lv1.j - lv2.j).abs() > 1.0 + 1.0e-9 {
            return 0.0;
        }
        // Published benchmarked low-lying ground-to-resonance E1 reduced matrix elements
        // (Safronova 2013 for Sr, Beloy 2012 / Safronova 2012 for Yb) when ground state is involved.
        if let Some(d_known) = self.low_lying_resonance_e1(lv1, lv2) {
            return d_known;
        }
        let ang_s0 =
            lv1.ls_singlet_amp * lv2.ls_singlet_amp * ck_lsj(lv1.l, 0.0, lv1.j, lv2.l, lv2.j, 1);
        let ang_s1 =
            lv1.ls_triplet_amp * lv2.ls_triplet_amp * ck_lsj(lv1.l, 1.0, lv1.j, lv2.l, lv2.j, 1);
        let ang_tot = ang_s0 + ang_s1;
        if ang_tot.abs() < 1.0e-12 {
            return 0.0;
        }
        let rad = radial_e1_rydberg(lv1.nu, lv1.l, lv2.nu, lv2.l, 0.0);
        ang_tot * rad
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
        ang_tot * rad
    }

    fn low_lying_resonance_e1(&self, lv1: &DivalentLevel, lv2: &DivalentLevel) -> Option<f64> {
        let (a, b) = if lv1.energy_cm <= lv2.energy_cm { (lv1, lv2) } else { (lv2, lv1) };
        let z = self.data.atomic_number();
        match (z, a.n, a.l, a.s, a.j.round() as i32, b.n, b.l, b.s, b.j.round() as i32) {
            // 24Mg: Porsev et al., PRA 64, 012508 (2001) & NIST ASD (285 nm 1P1, 457 nm 3P1)
            (12, 3, 0, 0, 0, 3, 1, 0, 1) => Some(4.12),
            (12, 3, 0, 0, 0, 3, 1, 1, 1) => Some(0.00561),
            // 40Ca: Safronova / NIST ASD (423 nm 1P1, 657 nm 3P1)
            (20, 4, 0, 0, 0, 4, 1, 0, 1) => Some(4.94),
            (20, 4, 0, 0, 0, 4, 1, 1, 1) => Some(0.0315),
            // 88Sr / 87Sr: Safronova et al., PRA 87, 012509 (2013)
            (38, 5, 0, 0, 0, 5, 1, 0, 1) => Some(5.248),
            (38, 5, 0, 0, 0, 5, 1, 1, 1) => Some(0.158),
            // 138Ba: NIST ASD / Safronova (554 nm 1P1, 791 nm 3P1)
            (56, 6, 0, 0, 0, 6, 1, 0, 1) => Some(5.47),
            (56, 6, 0, 0, 0, 6, 1, 1, 1) => Some(0.517),
            // 174Yb / 171Yb: Beloy (2012) / Porsev et al.
            (70, 6, 0, 0, 0, 6, 1, 0, 1) => Some(4.148),
            (70, 6, 0, 0, 0, 6, 1, 1, 1) => Some(0.544),
            _ => None,
        }
    }

    /// Ground valence principal quantum number (`3` for Mg, `4` for Ca, `5` for Sr, `6` for Ba/Yb).
    pub fn ground_n(&self) -> usize {
        match self.data.atomic_number() {
            12 => 3,
            20 => 4,
            38 => 5,
            56 | 70 => 6,
            _ => self.data.n_base(0),
        }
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
            let d_red = self.reduced_e1(&lvg, &lve).abs();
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

            transitions.push(CoolingTransition {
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
        let e1 = lv1.energy_au();
        let e2 = lv2.energy_au();
        let omega_au = (e2 - e1).abs();
        let freq_ghz = omega_au * HA_TO_GHZ;
        let wl_nm = omega_au_to_wavelength_nm(omega_au);
        let j_upper = if e2 >= e1 { lv2.j } else { lv1.j };

        let is_e2 = multipole.eq_ignore_ascii_case("e2");
        let k_rank = if is_e2 { 2usize } else { 1usize };

        let (reduced_me_au, reduced_me_unit, einstein_a_s_inv) = if is_e2 {
            let q = self.reduced_e2(lv1, lv2);
            let a = (omega_au.powi(5) / (15.0 * C_AU.powi(5) * (2.0 * j_upper + 1.0) * TIME_AU_S))
                * q
                * q;
            (q, "e a0^2".to_string(), a)
        } else {
            let d = self.reduced_e1(lv1, lv2);
            let a = (4.0 / (3.0 * C_AU.powi(3) * (2.0 * j_upper + 1.0) * TIME_AU_S))
                * omega_au.powi(3)
                * d
                * d;
            (d, "e a0".to_string(), a)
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

        SinglePhotonDriveResult {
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
        let pref_a = 4.0 / (3.0 * C_AU.powi(3) * (2.0 * j0 + 1.0) * TIME_AU_S);

        let n_base_min = if self.data.atomic_number() == 70 { 5usize } else { 4usize };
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
                    for np in n_base_min..=n_max {
                        let Ok(lvp) = self.level(np, lp, sp, jp) else {
                            continue;
                        };
                        let ep = lvp.energy_au();
                        let omega = (e0 - ep).abs();
                        if omega < 1.0e-10 {
                            continue;
                        }
                        let d_red = self.reduced_e1(&lv0, &lvp);
                        if d_red.abs() < 1.0e-8 {
                            continue;
                        }
                        let a_rate = pref_a * omega.powi(3) * d_red * d_red;
                        let lbl = lvp.display_label();
                        if ep < e0 {
                            rate_rad += a_rate;
                            if a_rate > 10.0 {
                                channels.push(DecayChannel {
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
                                if bbr_r > 10.0 {
                                    channels.push(DecayChannel {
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

        channels.sort_by(|a, b| b.rate_s_inv.total_cmp(&a.rate_s_inv));
        channels.truncate(10);

        let rate_tot = rate_rad + rate_bbr;
        let tau_rad_us = if rate_rad > 0.0 { 1.0e6 / rate_rad } else { f64::INFINITY };
        let tau_bbr_us = if rate_bbr > 0.0 { 1.0e6 / rate_bbr } else { f64::INFINITY };
        let tau_tot_us = if rate_tot > 0.0 { 1.0e6 / rate_tot } else { f64::INFINITY };

        Ok(LifetimeResult {
            species: self.data.species.clone(),
            state: lv0.display_label(),
            temperature_k,
            tau_radiative_us: tau_rad_us,
            tau_bbr_us,
            tau_total_us: tau_tot_us,
            rate_radiative_s_inv: rate_rad,
            rate_bbr_s_inv: rate_bbr,
            rate_bbr_pi_s_inv: 0.0,
            tau_total_with_pi_us: tau_tot_us,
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
        let mut z_mat = Mat::<f64>::zeros(dim, dim);
        for i in 0..dim {
            for k in (i + 1)..dim {
                if basis[i].l.abs_diff(basis[k].l) == 1
                    && (basis[i].j - basis[k].j).abs() <= 1.0 + 1.0e-9
                {
                    let d_red = self.reduced_e1(&basis[i], &basis[k]);
                    if d_red.abs() > 1.0e-10 {
                        let exp_p = (basis[i].j - mj).round() as i32;
                        let sgn = if exp_p.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
                        let val = sgn * wigner3j(basis[i].j, 1.0, basis[k].j, -mj, 0.0, mj) * d_red;
                        z_mat[(i, k)] = val;
                        z_mat[(k, i)] = val;
                    }
                }
            }
        }

        let mut alpha_au = 0.0;
        for k in 0..dim {
            if k == target_idx {
                continue;
            }
            let d = z_mat[(target_idx, k)];
            let de = basis[k].energy_au() - e0;
            if de.abs() > 1.0e-12 {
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

        Ok(StarkResult {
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
        let lv0 = self.level(n0, l0, s0, j0)?;
        let n_lo = n0.saturating_sub(dn).max(6);
        let n_hi = n0 + dn;
        let l_max = (l0 + 4).min(6);
        let mut basis: Vec<DivalentLevel> = Vec::new();
        let mut target_idx = 0usize;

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

        Ok(ZeemanResult {
            species: self.data.species.clone(),
            state: lv0.display_label(),
            mj,
            lande_gj: gj0,
            r2_expectation_a02: r2_exp,
            basis_size: dim,
            points,
        })
    }

    /// Compute two-photon Rydberg excitation Rabi budget for a divalent ladder
    /// (e.g. `88Sr 5_1S0 -> 5_3P1 -> 61_3S1` or `5_1S0 -> 5_1P1 -> 60_1S0`).
    #[allow(clippy::too_many_arguments)]
    pub fn compute_two_photon_rabi(
        &self,
        g_state: (usize, usize, usize, f64),
        e_state: (usize, usize, usize, f64),
        r_state: (usize, usize, usize, f64),
        detuning_mhz: f64,
        p1_mw: f64,
        w1_um: f64,
        p2_mw: f64,
        w2_um: f64,
    ) -> Result<TwoPhotonResult> {
        let lvg = self.level(g_state.0, g_state.1, g_state.2, g_state.3)?;
        let lve = self.level(e_state.0, e_state.1, e_state.2, e_state.3)?;
        let lvr = self.level(r_state.0, r_state.1, r_state.2, r_state.3)?;

        let w1_nm = omega_au_to_wavelength_nm((lve.energy_au() - lvg.energy_au()).abs());
        let w2_nm = omega_au_to_wavelength_nm((lvr.energy_au() - lve.energy_au()).abs());

        let d1_red = self.reduced_e1(&lvg, &lve).abs();
        let d2_red = self.reduced_e1(&lve, &lvr).abs();

        let cg1 = (1.0 / (2.0 * lvg.j + 1.0)).sqrt()
            * (2.0 * lvg.j + 1.0).min(2.0 * lve.j + 1.0).sqrt()
            / 3.0_f64.sqrt();
        let cg2 = (1.0 / (2.0 * lve.j + 1.0)).sqrt()
            * (2.0 * lve.j + 1.0).min(2.0 * lvr.j + 1.0).sqrt()
            / 3.0_f64.sqrt();

        let peak_e = |p_mw: f64, w_um: f64| -> f64 {
            let p_w = p_mw * 1.0e-3;
            let w_m = w_um * 1.0e-6;
            let intensity = 2.0 * p_w / (PI * w_m * w_m);
            (2.0 * intensity / (C_SI * EPS0_SI)).sqrt()
        };
        let omega1_mhz = (d1_red * cg1 * E_CHARGE_SI * A0_M * peak_e(p1_mw, w1_um) / H_SI) * 1.0e-6;
        let omega2_mhz = (d2_red * cg2 * E_CHARGE_SI * A0_M * peak_e(p2_mw, w2_um) / H_SI) * 1.0e-6;
        let delta = detuning_mhz.abs().max(1.0e-6);
        let omega_eff_mhz = omega1_mhz * omega2_mhz / (2.0 * delta);
        let pi_pulse_us = if omega_eff_mhz > 0.0 { 0.5 / omega_eff_mhz } else { f64::INFINITY };

        // Intermediate state radiative linewidth Gamma / (2 pi) in MHz
        let lf_e = self.compute_lifetime(e_state.0, e_state.1, e_state.2, e_state.3, 0.0)?;
        let inter_gamma_mhz = lf_e.rate_radiative_s_inv / (2.0 * PI * 1.0e6);
        let scatter_rate_mhz = inter_gamma_mhz
            * (omega1_mhz * omega1_mhz + omega2_mhz * omega2_mhz)
            / (4.0 * delta * delta);
        let scatter_prob_per_pi = 2.0 * PI * scatter_rate_mhz * pi_pulse_us;

        let sgn = if detuning_mhz >= 0.0 { 1.0 } else { -1.0 };
        Ok(TwoPhotonResult {
            species: self.data.species.clone(),
            ground_state: lvg.display_label(),
            intermediate_state: lve.display_label(),
            rydberg_state: lvr.display_label(),
            wavelength1_nm: w1_nm,
            wavelength2_nm: w2_nm,
            d1_reduced_ea0: d1_red,
            d2_reduced_ea0: d2_red,
            omega1_mhz,
            omega2_mhz,
            detuning_mhz,
            omega_eff_mhz,
            pi_pulse_us,
            inter_gamma_mhz,
            scatter_prob_per_pi,
            light_shift_ground_mhz: sgn * omega1_mhz * omega1_mhz / (4.0 * delta),
            light_shift_rydberg_mhz: -sgn * omega2_mhz * omega2_mhz / (4.0 * delta),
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
        let lva0 = self.level(na, la, sa, ja)?;
        let lvb0 = self.level(nb, lb, sb, jb)?;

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
        let theta_rad = cfg.theta_deg.to_radians();
        let conserve_mtot = theta_rad.sin().abs() < 1.0e-12;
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
                        if let Ok(lv) = self.level(n, l, s, j) {
                            let is_a = n == na && l == la && s == sa && (j - ja).abs() < 1.0e-6;
                            let is_b = n == nb && l == lb && s == sb && (j - jb).abs() < 1.0e-6;
                            if is_a || is_b || (lv.nu >= nu_lo && lv.nu <= nu_hi) {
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
                        let val = ang * rad;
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
                        let val = ang * rad;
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

        // 2. Single-atom (E, B) prediagonalization per integer m_J block
        #[derive(Clone)]
        struct DressedSingle {
            energy_au: f64,
            m_j: f64,
            m_i: i32,
            dom_bare: usize,
            open_frac: f64,
            blk_idx: usize,
            local_idx: usize,
        }
        struct DressedBlock {
            m_i: i32,
            m_j: f64,
            blk: Vec<usize>,
            evecs: Mat<f64>,
        }

        let max_ji = bare_levels.iter().map(|lv| lv.j.round() as i32).max().unwrap_or(1);
        let mja_i = mja.round() as i32;
        let mjb_i = mjb.round() as i32;
        let m_reach = if order >= 4 { 3 } else { 2 };
        let mut active_m: Vec<i32> = (-max_ji..=max_ji)
            .filter(|&m| (m - mja_i).abs() <= m_reach || (m - mjb_i).abs() <= m_reach)
            .collect();
        if !active_m.contains(&mja_i) {
            active_m.push(mja_i);
        }
        if !active_m.contains(&mjb_i) {
            active_m.push(mjb_i);
        }
        active_m.sort_unstable();

        let has_b = cfg.b_field_gauss.abs() >= 1.0e-12;
        let has_e = cfg.e_field_v_cm.abs() >= 1.0e-12;
        let e_ref_au = bare_levels[bare_a_idx].energy_au();
        let mut dressed: Vec<DressedSingle> = Vec::new();
        let mut blocks: Vec<DressedBlock> = Vec::new();
        let mut target_a_dressed = 0usize;
        let mut target_b_dressed = 0usize;
        let mut best_a_ov = -1.0_f64;
        let mut best_b_ov = -1.0_f64;

        for &mi in &active_m {
            let mf = mi as f64;
            let blk: Vec<usize> =
                (0..n_bare).filter(|&u| bare_levels[u].j >= mf.abs() - 1.0e-9).collect();
            let nb = blk.len();
            if nb == 0 {
                continue;
            }
            let blk_idx = blocks.len();
            if !has_b && !has_e {
                for (local_idx, &u) in blk.iter().enumerate() {
                    let idx = dressed.len();
                    let lv = &bare_levels[u];
                    if u == bare_a_idx && mi == mja_i {
                        target_a_dressed = idx;
                        best_a_ov = 1.0;
                    }
                    if u == bare_b_idx && mi == mjb_i {
                        target_b_dressed = idx;
                        best_b_ov = 1.0;
                    }
                    dressed.push(DressedSingle {
                        energy_au: lv.energy_au(),
                        m_j: mf,
                        m_i: mi,
                        dom_bare: u,
                        open_frac: lv.open_channel_fraction,
                        blk_idx,
                        local_idx,
                    });
                }
                blocks.push(DressedBlock { m_i: mi, m_j: mf, blk, evecs: Mat::zeros(0, 0) });
                continue;
            }

            let mut h1 = Mat::<f64>::zeros(nb, nb);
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
                                    * angular_sin2_theta_lsj(lu.l, 1.0, lu.j, mf, lv.l, lv.j, mf);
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

            let (evals, evecs) = crate::linalg::symmetric_eigen(&h1);
            for col in 0..nb {
                let mut dom_u = blk[0];
                let mut dom_w = -1.0_f64;
                let mut open_f = 0.0_f64;
                let mut ov_a = 0.0_f64;
                let mut ov_b = 0.0_f64;
                for (p, &u) in blk.iter().enumerate() {
                    let c = evecs[(p, col)];
                    let w = c * c;
                    if w > dom_w {
                        dom_w = w;
                        dom_u = u;
                    }
                    if u == bare_a_idx {
                        ov_a = w;
                    }
                    if u == bare_b_idx {
                        ov_b = w;
                    }
                    open_f += w * bare_levels[u].open_channel_fraction;
                }
                let idx = dressed.len();
                if mi == mja_i && ov_a > best_a_ov {
                    best_a_ov = ov_a;
                    target_a_dressed = idx;
                }
                if mi == mjb_i && ov_b > best_b_ov {
                    best_b_ov = ov_b;
                    target_b_dressed = idx;
                }
                dressed.push(DressedSingle {
                    energy_au: e_ref_au + evals[col],
                    m_j: mf,
                    m_i: mi,
                    dom_bare: dom_u,
                    open_frac: open_f,
                    blk_idx,
                    local_idx: col,
                });
            }
            blocks.push(DressedBlock { m_i: mi, m_j: mf, blk, evecs });
        }

        let n_dressed = dressed.len();
        let e0_a = dressed[target_a_dressed].energy_au;
        let e0_b = dressed[target_b_dressed].energy_au;
        let e_pair_0 = e0_a + e0_b;
        let m_tot_0 = dressed[target_a_dressed].m_i + dressed[target_b_dressed].m_i;

        // Precompute dressed spherical tensor blocks C_i^T * D_bare^(k) * C_j via colmat GEMM
        let n_blocks = blocks.len();
        let build_dressed_tk_blocks = |k: usize, d_table: &[f64]| -> Vec<Vec<Option<Mat<f64>>>> {
            if !(has_b || has_e) || d_table.is_empty() {
                return Vec::new();
            }
            let kf = k as f64;
            let mut tbl: Vec<Vec<Option<Mat<f64>>>> =
                (0..n_blocks).map(|_| (0..n_blocks).map(|_| None).collect()).collect();
            for bi in 0..n_blocks {
                let nb_i = blocks[bi].blk.len();
                let mi = blocks[bi].m_i;
                let mj_i = blocks[bi].m_j;
                for bj in bi..n_blocks {
                    let q = mi - blocks[bj].m_i;
                    if q.abs() > k as i32 {
                        continue;
                    }
                    let nb_j = blocks[bj].blk.len();
                    let mj_j = blocks[bj].m_j;
                    let qf = q as f64;
                    let mut d_bare = Mat::<f64>::zeros(nb_i, nb_j);
                    let mut any_nz = false;
                    for (p, &u) in blocks[bi].blk.iter().enumerate() {
                        let ju = bare_levels[u].j;
                        let sgn =
                            if ((ju.round() as i32) - mi).rem_euclid(2) == 0 { 1.0 } else { -1.0 };
                        let row = u * n_bare;
                        for (r, &v) in blocks[bj].blk.iter().enumerate() {
                            let red = d_table[row + v];
                            if red.abs() < 1.0e-12 {
                                continue;
                            }
                            let jv = bare_levels[v].j;
                            let w3 = wigner3j(ju, kf, jv, -mj_i, qf, mj_j);
                            if w3.abs() > 1.0e-14 {
                                d_bare[(p, r)] = sgn * w3 * red;
                                any_nz = true;
                            }
                        }
                    }
                    if any_nz {
                        let tmp = crate::linalg::matmul(&d_bare, &blocks[bj].evecs);
                        let dressed_mat = crate::linalg::matmul_tr_a(&blocks[bi].evecs, &tmp);
                        tbl[bi][bj] = Some(dressed_mat);
                    }
                }
            }
            tbl
        };

        let t1_blocks = build_dressed_tk_blocks(1, &d1_red);
        let t2_blocks = if order >= 4 { build_dressed_tk_blocks(2, &d2_red) } else { Vec::new() };

        // Evaluate dressed single-atom spherical tensor <alpha | r^k C^(k)_q | beta> in O(1)
        let eval_tk = |alpha: usize, beta: usize, k: usize| -> (i32, f64) {
            let da = &dressed[alpha];
            let db = &dressed[beta];
            let q = da.m_i - db.m_i;
            if q.abs() > k as i32 {
                return (q, 0.0);
            }
            if has_b || has_e {
                let tbl = if k == 1 { &t1_blocks } else { &t2_blocks };
                if tbl.is_empty() {
                    return (q, 0.0);
                }
                let val = if da.blk_idx <= db.blk_idx {
                    tbl[da.blk_idx][db.blk_idx]
                        .as_ref()
                        .map_or(0.0, |m| m[(da.local_idx, db.local_idx)])
                } else {
                    let sgn = if q.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
                    tbl[db.blk_idx][da.blk_idx]
                        .as_ref()
                        .map_or(0.0, |m| sgn * m[(db.local_idx, da.local_idx)])
                };
                return (q, val);
            }
            let d_table = if k == 1 { &d1_red } else { &d2_red };
            if d_table.is_empty() {
                return (q, 0.0);
            }
            let u = da.dom_bare;
            let v = db.dom_bare;
            let red = d_table[u * n_bare + v];
            if red.abs() < 1.0e-12 {
                return (q, 0.0);
            }
            let ju = bare_levels[u].j;
            let jv = bare_levels[v].j;
            let sgn = if ((ju.round() as i32) - da.m_i).rem_euclid(2) == 0 { 1.0 } else { -1.0 };
            let w3 = wigner3j(ju, k as f64, jv, -da.m_j, q as f64, db.m_j);
            (q, sgn * w3 * red)
        };

        // 3. Exact pre-truncation asymptotic C5, C6, C8, top Forster channels, and Tier A candidates
        let mut t1_from_a: Vec<(usize, i32, f64)> = Vec::new();
        let mut t1_from_b: Vec<(usize, i32, f64)> = Vec::new();
        let mut t2_from_a: Vec<(usize, i32, f64)> = Vec::new();
        let mut t2_from_b: Vec<(usize, i32, f64)> = Vec::new();

        for g in 0..n_dressed {
            let (q1a, v1a) = eval_tk(target_a_dressed, g, 1);
            if v1a.abs() > 1.0e-6 {
                t1_from_a.push((g, q1a, v1a));
            }
            if !same_target {
                let (q1b, v1b) = eval_tk(target_b_dressed, g, 1);
                if v1b.abs() > 1.0e-6 {
                    t1_from_b.push((g, q1b, v1b));
                }
            }
            if order >= 4 {
                let (q2a, v2a) = eval_tk(target_a_dressed, g, 2);
                if v2a.abs() > 1.0e-5 {
                    t2_from_a.push((g, q2a, v2a));
                }
                if !same_target {
                    let (q2b, v2b) = eval_tk(target_b_dressed, g, 2);
                    if v2b.abs() > 1.0e-5 {
                        t2_from_b.push((g, q2b, v2b));
                    }
                }
            }
        }
        if same_target {
            t1_from_b = t1_from_a.clone();
            t2_from_b = t2_from_a.clone();
        }

        let mut c5_au = 0.0_f64;
        if order >= 5 {
            let (_, q2a0) = eval_tk(target_a_dressed, target_a_dressed, 2);
            let (_, q2b0) = eval_tk(target_b_dressed, target_b_dressed, 2);
            if q2a0.abs() > 1.0e-12 && q2b0.abs() > 1.0e-12 {
                c5_au = multipole_angular_weight(2, 2, 0, 0, theta_rad) * q2a0 * q2b0;
            }
        }

        let mut c6_au = 0.0_f64;
        let mut c8_au = 0.0_f64;
        let mut tier_a_dd: Vec<(f64, usize, usize)> = Vec::new();
        let mut tier_a_mp: Vec<(f64, usize, usize)> = Vec::new();
        let mut forster_acc: BTreeMap<(usize, usize), (f64, f64)> = BTreeMap::new();

        for &(ga, q1, v1) in &t1_from_a {
            let ea = dressed[ga].energy_au;
            let ba = dressed[ga].dom_bare;
            for &(gb, q2, v2) in &t1_from_b {
                if conserve_mtot && (dressed[ga].m_i + dressed[gb].m_i) != m_tot_0 {
                    continue;
                }
                let w = multipole_angular_weight(1, 1, q1, q2, theta_rad);
                if w.abs() < 1.0e-12 {
                    continue;
                }
                let v_dd = w * v1 * v2;
                let v2_val = v_dd * v_dd;
                if v2_val < 1.0e-16 {
                    continue;
                }
                let de = (ea + dressed[gb].energy_au) - e_pair_0;
                if de.abs() > 1.0e-12 {
                    c6_au -= v2_val / de;
                }
                let bb = dressed[gb].dom_bare;
                let fk = if ba <= bb { (ba, bb) } else { (bb, ba) };
                let entry = forster_acc.entry(fk).or_insert((0.0, 0.0));
                entry.0 += v2_val;
                if de.abs() > 1.0e-12 {
                    entry.1 -= v2_val / de;
                }
                if (ga, gb) != (target_a_dressed, target_b_dressed) {
                    let score = v2_val / de.abs().max(1.0e-8);
                    tier_a_dd.push((score, ga, gb));
                }
            }
        }

        if order >= 4 {
            let mut accum_dq =
                |k1: usize, k2: usize, l1: &[(usize, i32, f64)], l2: &[(usize, i32, f64)]| {
                    for &(ga, q1, v1) in l1 {
                        let ea = dressed[ga].energy_au;
                        for &(gb, q2, v2) in l2 {
                            if conserve_mtot && (dressed[ga].m_i + dressed[gb].m_i) != m_tot_0 {
                                continue;
                            }
                            if (ga, gb) == (target_a_dressed, target_b_dressed) {
                                continue;
                            }
                            let w = multipole_angular_weight(k1, k2, q1, q2, theta_rad);
                            if w.abs() < 1.0e-12 {
                                continue;
                            }
                            let v_dq = w * v1 * v2;
                            let v2_val = v_dq * v_dq;
                            if v2_val < 1.0e-16 {
                                continue;
                            }
                            let de = (ea + dressed[gb].energy_au) - e_pair_0;
                            if de.abs() > 1.0e-12 {
                                c8_au -= v2_val / de;
                            }
                            let score = v2_val / de.abs().max(1.0e-8);
                            tier_a_mp.push((score, ga, gb));
                        }
                    }
                };
            accum_dq(1, 2, &t1_from_a, &t2_from_b);
            accum_dq(2, 1, &t2_from_a, &t1_from_b);
            if order >= 5 {
                for &(ga, q1, v1) in &t2_from_a {
                    let ea = dressed[ga].energy_au;
                    for &(gb, q2, v2) in &t2_from_b {
                        if conserve_mtot && (dressed[ga].m_i + dressed[gb].m_i) != m_tot_0 {
                            continue;
                        }
                        if (ga, gb) == (target_a_dressed, target_b_dressed) {
                            continue;
                        }
                        let w = multipole_angular_weight(2, 2, q1, q2, theta_rad);
                        if w.abs() < 1.0e-12 {
                            continue;
                        }
                        let v_qq = w * v1 * v2;
                        let v2_val = v_qq * v_qq;
                        if v2_val < 1.0e-16 {
                            continue;
                        }
                        let de = (ea + dressed[gb].energy_au) - e_pair_0;
                        let score = v2_val / de.abs().max(1.0e-8);
                        tier_a_mp.push((score, ga, gb));
                    }
                }
            }
        }

        let mut top_forster: Vec<ForsterChannel> = forster_acc
            .into_iter()
            .filter(|(_, (v2, _))| *v2 > 1.0e-8)
            .map(|((ba, bb), (v2, c6_part))| {
                let de0_mhz = (bare_levels[ba].energy_au() + bare_levels[bb].energy_au()
                    - bare_levels[bare_a_idx].energy_au()
                    - bare_levels[bare_b_idx].energy_au())
                    * HA_TO_MHZ;
                let c3_eff = if ba == bb { v2.sqrt() } else { (0.5 * v2).sqrt() };
                ForsterChannel {
                    state_a: bare_levels[ba].display_label(),
                    state_b: bare_levels[bb].display_label(),
                    defect_mhz: de0_mhz,
                    c3_ghz_um3: c3_eff * C3_AU_TO_GHZ_UM3,
                    c6_contrib_ghz_um6: c6_part * C6_AU_TO_GHZ_UM6,
                }
            })
            .collect();
        top_forster
            .sort_by(|a, b| b.c6_contrib_ghz_um6.abs().total_cmp(&a.c6_contrib_ghz_um6.abs()));
        top_forster.truncate(10);

        // 4. Build 3-tier physics-guided pair basis
        let use_sym = same_target && order == 3;
        let canonical_pair = |a: usize, b: usize| -> (usize, usize) {
            if use_sym && a > b {
                (b, a)
            } else {
                (a, b)
            }
        };

        let mut basis_pairs: Vec<(usize, usize)> = Vec::with_capacity(max_basis);
        let mut in_basis: HashMap<(usize, usize), usize> = HashMap::with_capacity(max_basis * 2);
        let insert_pair = |pairs: &mut Vec<(usize, usize)>,
                           seen: &mut HashMap<(usize, usize), usize>,
                           a: usize,
                           b: usize,
                           cap: usize| {
            let p = canonical_pair(a, b);
            if seen.contains_key(&p) || pairs.len() >= cap {
                return false;
            }
            if !use_sym && same_target && a != b {
                if pairs.len() + 2 > cap {
                    return false;
                }
                seen.insert((a, b), pairs.len());
                pairs.push((a, b));
                seen.insert((b, a), pairs.len());
                pairs.push((b, a));
                true
            } else {
                seen.insert(p, pairs.len());
                pairs.push(p);
                true
            }
        };

        let p0 = canonical_pair(target_a_dressed, target_b_dressed);
        in_basis.insert(p0, 0);
        basis_pairs.push(p0);

        let cap_a_dd = ((max_basis as f64) * 0.45).round() as usize;
        let cap_a_mp = if order >= 4 { ((max_basis as f64) * 0.14).round() as usize } else { 0 };
        tier_a_dd.sort_by(|x, y| y.0.total_cmp(&x.0));
        for &(_, ga, gb) in &tier_a_dd {
            if basis_pairs.len() > cap_a_dd {
                break;
            }
            insert_pair(&mut basis_pairs, &mut in_basis, ga, gb, 1 + cap_a_dd);
        }
        if order >= 4 {
            tier_a_mp.sort_by(|x, y| y.0.total_cmp(&x.0));
            let lim = basis_pairs.len() + cap_a_mp;
            for &(_, ga, gb) in &tier_a_mp {
                if basis_pairs.len() >= lim {
                    break;
                }
                insert_pair(&mut basis_pairs, &mut in_basis, ga, gb, lim);
            }
        }

        // Tier B: near-degenerate intruder pair states within |Delta E| <= pair_window_ghz
        let win_au = (cfg.pair_window_ghz.max(0.2) * 1.0e3) / HA_TO_MHZ;
        let mut sorted_dressed: Vec<usize> = (0..n_dressed).collect();
        sorted_dressed.sort_by(|&i, &j| dressed[i].energy_au.total_cmp(&dressed[j].energy_au));

        let mut tier_b_cands: Vec<(f64, usize, usize)> = Vec::new();
        for &ga in &sorted_dressed {
            let ea = dressed[ga].energy_au;
            let lo_e = e_pair_0 - ea - win_au;
            let hi_e = e_pair_0 - ea + win_au;
            let start = sorted_dressed.partition_point(|&idx| dressed[idx].energy_au < lo_e);
            for &gb in &sorted_dressed[start..] {
                let eb = dressed[gb].energy_au;
                if eb > hi_e {
                    break;
                }
                if use_sym && ga > gb {
                    continue;
                }
                if conserve_mtot && (dressed[ga].m_i + dressed[gb].m_i) != m_tot_0 {
                    continue;
                }
                let p = canonical_pair(ga, gb);
                if in_basis.contains_key(&p) {
                    continue;
                }
                let de_abs = ((ea + eb) - e_pair_0).abs();
                let l_a = bare_levels[dressed[ga].dom_bare].l;
                let l_b = bare_levels[dressed[gb].dom_bare].l;
                let same_pair_par = (l_a + l_b + la + lb).is_multiple_of(2);
                let par_boost = if same_pair_par { 2.0 } else { 1.0 };
                let score = par_boost / (de_abs * HA_TO_MHZ + 25.0);
                tier_b_cands.push((score, ga, gb));
            }
        }
        tier_b_cands.sort_by(|x, y| y.0.total_cmp(&x.0));
        let cap_b_end =
            (basis_pairs.len() + ((max_basis as f64) * 0.25).round() as usize).min(max_basis);
        let mut tier_b_added: Vec<(usize, usize)> = Vec::new();
        for &(_, ga, gb) in &tier_b_cands {
            if basis_pairs.len() >= cap_b_end {
                break;
            }
            if insert_pair(&mut basis_pairs, &mut in_basis, ga, gb, cap_b_end) {
                tier_b_added.push((ga, gb));
            }
        }

        // Tier C: strongest 1-hop V_dd partners of Tier B states (2-hop pushers)
        if basis_pairs.len() < max_basis && !tier_b_added.is_empty() {
            let mut t1_cache: HashMap<usize, Vec<(usize, i32, f64)>> = HashMap::new();
            let mut get_t1_top = |s_idx: usize| -> Vec<(usize, i32, f64)> {
                if let Some(v) = t1_cache.get(&s_idx) {
                    return v.clone();
                }
                let mut row: Vec<(usize, i32, f64)> = Vec::new();
                for g in 0..n_dressed {
                    let (q, val) = eval_tk(s_idx, g, 1);
                    if val.abs() > 1.0e-3 {
                        row.push((g, q, val));
                    }
                }
                row.sort_by(|x, y| y.2.abs().total_cmp(&x.2.abs()));
                row.truncate(14);
                t1_cache.insert(s_idx, row.clone());
                row
            };

            let mut tier_c_cands: Vec<(f64, usize, usize)> = Vec::new();
            for &(ba, bb) in tier_b_added.iter().take(40) {
                let e_b_pair = dressed[ba].energy_au + dressed[bb].energy_au;
                let na_l = get_t1_top(ba);
                let nb_l = get_t1_top(bb);
                for &(ga, q1, v1) in &na_l {
                    let ea = dressed[ga].energy_au;
                    for &(gb, q2, v2) in &nb_l {
                        if conserve_mtot && (dressed[ga].m_i + dressed[gb].m_i) != m_tot_0 {
                            continue;
                        }
                        let p = canonical_pair(ga, gb);
                        if in_basis.contains_key(&p) {
                            continue;
                        }
                        let w = multipole_angular_weight(1, 1, q1, q2, theta_rad);
                        if w.abs() < 1.0e-12 {
                            continue;
                        }
                        let v_dd = w * v1 * v2;
                        let de = (ea + dressed[gb].energy_au) - e_b_pair;
                        let score = (v_dd * v_dd) / de.abs().max(1.0e-7);
                        if score > 1.0e-4 {
                            tier_c_cands.push((score, ga, gb));
                        }
                    }
                }
            }
            tier_c_cands.sort_by(|x, y| y.0.total_cmp(&x.0));
            for &(_, ga, gb) in &tier_c_cands {
                if basis_pairs.len() >= max_basis {
                    break;
                }
                insert_pair(&mut basis_pairs, &mut in_basis, ga, gb, max_basis);
            }
        }

        // 5. Assemble FULL dense M_dd, M_dq (order >= 4), M_qq (order >= 5)
        let dim = basis_pairs.len();
        let mut active_single_map: HashMap<usize, usize> = HashMap::new();
        let mut active_singles: Vec<usize> = Vec::new();
        for &(a, b) in &basis_pairs {
            for s in [a, b] {
                if let std::collections::hash_map::Entry::Vacant(e) = active_single_map.entry(s) {
                    e.insert(active_singles.len());
                    active_singles.push(s);
                }
            }
        }
        let n_act = active_singles.len();
        let mut t1_act = vec![0.0_f64; n_act * n_act];
        let mut t2_act = if order >= 4 { vec![0.0_f64; n_act * n_act] } else { Vec::new() };
        let act_mi: Vec<i32> = active_singles.iter().map(|&s| dressed[s].m_i).collect();

        for i in 0..n_act {
            let si = active_singles[i];
            if order >= 4 {
                let (_, v2) = eval_tk(si, si, 2);
                t2_act[i * n_act + i] = v2;
            }
            for j in (i + 1)..n_act {
                let sj = active_singles[j];
                let (q1, v1) = eval_tk(si, sj, 1);
                if v1.abs() > 1.0e-12 {
                    t1_act[i * n_act + j] = v1;
                    let sgn = if q1.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
                    t1_act[j * n_act + i] = sgn * v1;
                }
                if order >= 4 {
                    let (q2, v2) = eval_tk(si, sj, 2);
                    if v2.abs() > 1.0e-12 {
                        t2_act[i * n_act + j] = v2;
                        let sgn = if q2.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
                        t2_act[j * n_act + i] = sgn * v2;
                    }
                }
            }
        }

        let compact_pairs: Vec<(usize, usize)> = basis_pairs
            .iter()
            .map(|&(a, b)| (active_single_map[&a], active_single_map[&b]))
            .collect();
        let pair_defects: Vec<f64> = basis_pairs
            .iter()
            .map(|&(a, b)| (dressed[a].energy_au + dressed[b].energy_au) - e_pair_0)
            .collect();
        let pair_open_fracs: Vec<f64> =
            basis_pairs.iter().map(|&(a, b)| dressed[a].open_frac * dressed[b].open_frac).collect();
        let pair_labels: Vec<String> = basis_pairs
            .iter()
            .map(|&(a, b)| {
                let la_lv = &bare_levels[dressed[a].dom_bare];
                let lb_lv = &bare_levels[dressed[b].dom_bare];
                format!(
                    "{}(m={:+}) + {}(m={:+})",
                    la_lv.display_label(),
                    dressed[a].m_i,
                    lb_lv.display_label(),
                    dressed[b].m_i
                )
            })
            .collect();

        let eval_v_pair = |a: usize, b: usize, c: usize, d: usize, k1: usize, k2: usize| -> f64 {
            let q1 = act_mi[a] - act_mi[c];
            let q2 = act_mi[b] - act_mi[d];
            if q1.abs() > k1 as i32 || q2.abs() > k2 as i32 {
                return 0.0;
            }
            let m1 = if k1 == 1 { t1_act[a * n_act + c] } else { t2_act[a * n_act + c] };
            if m1.abs() < 1.0e-12 {
                return 0.0;
            }
            let m2 = if k2 == 1 { t1_act[b * n_act + d] } else { t2_act[b * n_act + d] };
            if m2.abs() < 1.0e-12 {
                return 0.0;
            }
            multipole_angular_weight(k1, k2, q1, q2, theta_rad) * m1 * m2
        };

        let mut m_dd = Mat::<f64>::zeros(dim, dim);
        let mut m_dq =
            if order >= 4 { Mat::<f64>::zeros(dim, dim) } else { Mat::<f64>::zeros(0, 0) };
        let mut m_qq =
            if order >= 5 { Mat::<f64>::zeros(dim, dim) } else { Mat::<f64>::zeros(0, 0) };
        let sqrt2 = 2.0_f64.sqrt();

        for i in 0..dim {
            let (a, b) = compact_pairs[i];
            if order >= 5 {
                m_qq[(i, i)] = eval_v_pair(a, b, a, b, 2, 2);
            }
            for j in (i + 1)..dim {
                let (c, d) = compact_pairs[j];
                let v_dd = if use_sym {
                    match (a == b, c == d) {
                        (true, true) => eval_v_pair(a, a, c, c, 1, 1),
                        (true, false) => sqrt2 * eval_v_pair(a, a, c, d, 1, 1),
                        (false, true) => sqrt2 * eval_v_pair(a, b, c, c, 1, 1),
                        (false, false) => {
                            eval_v_pair(a, b, c, d, 1, 1) + eval_v_pair(a, b, d, c, 1, 1)
                        }
                    }
                } else {
                    eval_v_pair(a, b, c, d, 1, 1)
                };
                if v_dd.abs() > 1.0e-14 {
                    m_dd[(i, j)] = v_dd;
                    m_dd[(j, i)] = v_dd;
                }
                if order >= 4 {
                    let v_dq = eval_v_pair(a, b, c, d, 1, 2) + eval_v_pair(a, b, c, d, 2, 1);
                    if v_dq.abs() > 1.0e-14 {
                        m_dq[(i, j)] = v_dq;
                        m_dq[(j, i)] = v_dq;
                    }
                }
                if order >= 5 {
                    let v_qq = eval_v_pair(a, b, c, d, 2, 2);
                    if v_qq.abs() > 1.0e-14 {
                        m_qq[(i, j)] = v_qq;
                        m_qq[(j, i)] = v_qq;
                    }
                }
            }
        }

        // 6. Parallel R-grid diagonalization via crate::par::* and colmat
        let c5_ghz_um5 = c5_au * C5_AU_TO_GHZ_UM5;
        let c6_ghz_um6 = c6_au * C6_AU_TO_GHZ_UM6;
        let c8_ghz_um8 = c8_au * C8_AU_TO_GHZ_UM8;
        let omega_ghz = (cfg.omega_mhz * 1.0e-3).max(1.0e-9);
        let r_b = (c6_ghz_um6.abs() / omega_ghz).powf(1.0 / 6.0);
        let r2_a = rad_get(lva0.nu, lva0.l, lva0.nu, lva0.l, 2).max(0.0);
        let r2_b = rad_get(lvb0.nu, lvb0.l, lvb0.nu, lvb0.l, 2).max(0.0);
        let le_roy_radius_um = 2.0 * (r2_a.sqrt() + r2_b.sqrt()) * A0_UM;

        let n_pts = cfg.steps.max(2);
        let r_grid: Vec<f64> = (0..n_pts)
            .map(|s_idx| {
                let t = (s_idx as f64) / ((n_pts - 1) as f64);
                cfg.r_min_um + t * (cfg.r_max_um - cfg.r_min_um)
            })
            .collect();

        let grid_results: Vec<(PairCurvePoint, PairSpectrumPoint)> = r_grid
            .into_par_iter()
            .map(|r_um| {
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
                for (idx, &def) in pair_defects.iter().enumerate() {
                    h[(idx, idx)] += def;
                }

                let (eig_vals, eig_vecs) = crate::linalg::symmetric_eigen(&h);
                let mut best_col = 0usize;
                let mut best_ov = -1.0_f64;
                for c in 0..dim {
                    let ov = eig_vecs[(0, c)].powi(2);
                    if ov > best_ov {
                        best_ov = ov;
                        best_col = c;
                    }
                }

                let mut top_adm = String::from("none");
                let mut top_adm_w = 0.0_f64;
                let mut open_frac_best = 0.0_f64;
                for idx in 0..dim {
                    let w = eig_vecs[(idx, best_col)].powi(2);
                    open_frac_best += w * pair_open_fracs[idx];
                    if idx > 0 && w > top_adm_w {
                        top_adm_w = w;
                        top_adm = format!("{} ({:.1}%)", pair_labels[idx], 100.0 * w);
                    }
                }

                let shift_mhz = eig_vals[best_col] * HA_TO_MHZ;
                let pert_c6_mhz = (c6_ghz_um6 * 1.0e3) / r_um.powi(6);
                let pert_tot_mhz = pert_c6_mhz
                    + if order >= 5 { (c5_ghz_um5 * 1.0e3) / r_um.powi(5) } else { 0.0 }
                    + if order >= 4 { (c8_ghz_um8 * 1.0e3) / r_um.powi(8) } else { 0.0 };

                let mut nearest_intruder: Option<f64> = None;
                let mut spec_states: Vec<DressedPairState> = Vec::new();
                for c in 0..dim {
                    let e_mhz = eig_vals[c] * HA_TO_MHZ;
                    let ov = eig_vecs[(0, c)].powi(2);
                    if c != best_col && nearest_intruder.is_none_or(|cur| e_mhz.abs() < cur.abs()) {
                        nearest_intruder = Some(e_mhz);
                    }
                    if c == best_col || ov >= 1.0e-3 || e_mhz.abs() <= 600.0 {
                        let mut dom_idx = 0usize;
                        let mut dom_w = -1.0_f64;
                        let mut open_c = 0.0_f64;
                        for idx in 0..dim {
                            let w = eig_vecs[(idx, c)].powi(2);
                            open_c += w * pair_open_fracs[idx];
                            if w > dom_w {
                                dom_w = w;
                                dom_idx = idx;
                            }
                        }
                        spec_states.push(DressedPairState {
                            energy_shift_mhz: e_mhz,
                            target_overlap_sq: ov,
                            open_channel_fraction: open_c,
                            dominant_basis_label: pair_labels[dom_idx].clone(),
                        });
                    }
                }
                spec_states
                    .sort_by(|a, b| a.energy_shift_mhz.abs().total_cmp(&b.energy_shift_mhz.abs()));
                spec_states.truncate(24);

                let pt = PairCurvePoint {
                    r_um,
                    energy_shift_mhz: shift_mhz,
                    perturbative_c6_mhz: pert_c6_mhz,
                    perturbative_total_mhz: pert_tot_mhz,
                    target_overlap_sq: best_ov,
                    dominant_admixture: top_adm,
                    open_channel_fraction: open_frac_best,
                    nearest_intruder_mhz: nearest_intruder,
                    beyond_le_roy: r_um <= le_roy_radius_um,
                };
                let sp = PairSpectrumPoint { r_um, states: spec_states };
                (pt, sp)
            })
            .collect();

        let mut curve = Vec::with_capacity(n_pts);
        let mut spaghetti_spectrum = Vec::with_capacity(n_pts);
        for (pt, sp) in grid_results {
            curve.push(pt);
            spaghetti_spectrum.push(sp);
        }

        // 7. Short-range validity and blockade-violation diagnostics
        let mut short_range_warnings = Vec::new();
        if cfg.r_min_um <= le_roy_radius_um {
            short_range_warnings.push(format!(
                "r_min ({:.3} um) <= Le Roy radius ({:.3} um): electron clouds overlap; multipole expansion breaks down.",
                cfg.r_min_um, le_roy_radius_um
            ));
        }
        let target_open0 = pair_open_fracs[0];
        let intruder_thresh_mhz = (2.0 * cfg.omega_mhz).max(10.0);
        if let Some(pt) = curve
            .iter()
            .filter(|p| !p.beyond_le_roy)
            .filter_map(|p| p.nearest_intruder_mhz.map(|e| (e.abs(), p)))
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .filter(|(abs_e, _)| *abs_e <= intruder_thresh_mhz)
            .map(|(_, p)| p)
        {
            short_range_warnings.push(format!(
                "Blockade-violating intruder state at {:.2} MHz detuning near R = {:.3} um.",
                pt.nearest_intruder_mhz.unwrap_or(0.0),
                pt.r_um
            ));
        }
        if let Some(pt) = curve
            .iter()
            .filter(|p| !p.beyond_le_roy)
            .min_by(|a, b| a.open_channel_fraction.total_cmp(&b.open_channel_fraction))
            .filter(|p| p.open_channel_fraction < 0.90 * target_open0)
        {
            short_range_warnings.push(format!(
                "Closed-channel / perturber admixture reaches {:.1}% at R = {:.3} um.",
                100.0 * (1.0 - pt.open_channel_fraction),
                pt.r_um
            ));
        }
        if let Some(pt) = curve
            .iter()
            .filter(|p| !p.beyond_le_roy)
            .min_by(|a, b| a.target_overlap_sq.total_cmp(&b.target_overlap_sq))
            .filter(|p| p.target_overlap_sq < 0.50)
        {
            short_range_warnings.push(format!(
                "Strong pair-state mixing (Rydberg spaghetti): target overlap drops to {:.1}% at R = {:.3} um.",
                100.0 * pt.target_overlap_sq,
                pt.r_um
            ));
        }

        let shift_a_mhz = (e0_a - bare_levels[bare_a_idx].energy_au()) * HA_TO_MHZ;
        let shift_b_mhz = (e0_b - bare_levels[bare_b_idx].energy_au()) * HA_TO_MHZ;
        Ok(PairInteractionResult {
            species: self.data.species.clone(),
            state: lva0.display_label(),
            mj: mja,
            species2: self.data.species.clone(),
            state2: lvb0.display_label(),
            mj2: mjb,
            theta_deg: cfg.theta_deg,
            phi_deg: None,
            e_field_v_cm: cfg.e_field_v_cm,
            b_field_gauss: cfg.b_field_gauss,
            e_vec_v_cm: None,
            b_vec_gauss: None,
            multipole_order: order,
            single_atom_shift_a_mhz: shift_a_mhz,
            single_atom_shift_b_mhz: shift_b_mhz,
            asymptotic_field_shift_mhz: shift_a_mhz + shift_b_mhz,
            c5_ghz_um5,
            c6_ghz_um6,
            c6_au: None,
            c8_ghz_um8,
            forster_cancellation_factor: {
                let abs_sum: f64 = top_forster.iter().map(|c| c.c6_contrib_ghz_um6.abs()).sum();
                if c6_ghz_um6.abs() > 1.0e-12 && abs_sum > 0.0 {
                    (abs_sum / c6_ghz_um6.abs()).max(1.0)
                } else {
                    1.0
                }
            },
            blockade_radius_um: r_b,
            le_roy_radius_um,
            omega_mhz: cfg.omega_mhz,
            basis_size: dim,
            top_forster_channels: top_forster,
            curve,
            spaghetti_spectrum,
            short_range_warnings,
        })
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
                candidates.push(ForsterCandidate {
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

/// Optical-clock (`1S0 - 3P0`) and nuclear-spin (`1S0`) optical-tweezer coherence budget
/// for divalent alkaline-earth / Yb isotopes (`88Sr`, `87Sr`, `171Yb`, `174Yb`, etc.).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DivalentCoherenceResult {
    pub species: String,
    pub ground_state: String,
    pub clock_state: String,
    pub nuclear_spin_i: f64,
    pub wavelength_nm: f64,
    pub trap_depth_mk: f64,
    pub alpha_1s0_au: f64,
    pub alpha_3p0_au: f64,
    pub magic_wavelength_nm: f64,
    /// Dimensionless differential clock light-shift ratio `(alpha_3P0 - alpha_1S0) / alpha_1S0`.
    pub eta_clock_diff_shift: f64,
    /// Differential clock AC Stark shift `-(alpha_3P0 - alpha_1S0)/alpha_1S0 * U_0 / h` (`Hz`).
    pub diff_clock_shift_hz: f64,
    /// Sensitivity of the clock differential light shift to laser wavelength around `lambda_magic`
    /// (`Hz / (mK * pm)`).
    pub magic_slope_hz_per_mk_pm: f64,
    /// Elastic Rayleigh scattering rate in `1S0` (`s^-1`) at trap center.
    pub gamma_rayleigh_1s0_s_inv: f64,
    /// Elastic Rayleigh scattering rate in `3P0` (`s^-1`) at trap center.
    pub gamma_rayleigh_3p0_s_inv: f64,
    /// Inelastic Kramers-Heisenberg Raman scattering rate out of `3P0` into `3P1/3P2` (`s^-1`).
    pub gamma_raman_3p0_s_inv: f64,
    /// Tweezer Raman-limited `3P0` optical-clock lifetime `1 / gamma_raman_3p0` (`s`).
    pub t1_clock_3p0_raman_s: f64,
    /// Ground-state `1S0` nuclear Zeeman sensitivity `g_I * mu_N / h` (`Hz / G`; `0` for `I = 0`).
    pub nuclear_zeeman_hz_per_g: f64,
    /// Differential linear clock Zeeman sensitivity `delta_g * mu_N / h` (`Hz / G`; `0` for `I = 0`).
    pub clock_linear_zeeman_hz_per_g: f64,
    /// Quadratic clock Zeeman sensitivity `beta_clock` (`Hz / G^2`), where `Delta nu = beta_clock * B^2`.
    pub clock_quad_zeeman_hz_per_g2: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub delta_lambda_pm: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub clock_shift_for_delta_lambda_hz: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub b_field_gauss: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub clock_quad_shift_hz: Option<f64>,
    pub method: String,
}

impl DivalentAtom {
    /// Dynamic scalar polarizabilities `(alpha_1S0, alpha_3P0)` in `a0^3` at `wavelength_nm`
    /// (`0.0` for DC static) using published Safronova 2013 (`Sr`) and Beloy 2012 (`Yb`)
    /// CI+all-order dipole sums.
    pub fn dynamic_polarizability_clock_au(&self, wavelength_nm: f64) -> Result<(f64, f64)> {
        let h_cm = self.data.hartree_mu_cm();
        let w_cm = if wavelength_nm <= 0.0 { 0.0 } else { 1.0e7 / wavelength_nm };
        let w = w_cm / h_cm;
        if self.data.atomic_number() == 38 {
            let e_3p0 = 14317.507;
            let mut a_1s0 = 5.29 + 4.60 / (1.0 - (w_cm / 46500.0).powi(2));
            for (dw, d) in
                [(21698.452, 5.248), (14504.334, 0.158), (34098.404, 0.281), (41172.054, 0.517)]
            {
                let wt = dw / h_cm;
                a_1s0 += (2.0 / 3.0) * d * d * wt / (wt * wt - w * w);
            }
            let mut a_3p0 = 5.55 + 29.1 / (1.0 - (w_cm / 32120.0).powi(2));
            for (dw, d) in [
                (18159.040 - e_3p0, 2.675),
                (29038.773 - e_3p0, 1.962),
                (35006.908 - e_3p0, 2.450),
                (35400.105 - e_3p0, 2.605),
                (37424.713 - e_3p0, 0.516),
                (39685.830 - e_3p0, 1.161),
            ] {
                let wt = dw / h_cm;
                a_3p0 += (2.0 / 3.0) * d * d * wt / (wt * wt - w * w);
            }
            Ok((a_1s0, a_3p0))
        } else if self.data.atomic_number() == 70 {
            let e_3p0 = 17288.439;
            let mut a_1s0 = 6.0 + 9.4 / (1.0 - (w / 0.20).powi(2));
            for (wi, a0) in [(0.081978, 2.4), (0.114219, 100.4), (0.131482, 21.1), (0.1735, 1.6)] {
                a_1s0 += a0 * wi * wi / (wi * wi - w * w);
            }
            let mut a_3p0 = 6.2 + 28.060 / (1.0 - (w_cm / 33500.0).powi(2));
            for (dw, d) in [
                (24489.102 - e_3p0, 2.83),
                (32694.692 - e_3p0, 1.96),
                (39808.720 - e_3p0, 2.25),
                (43805.420 - e_3p0, 2.06),
                (41615.040 - e_3p0, 0.50),
            ] {
                let wt = dw / h_cm;
                a_3p0 += (2.0 / 3.0) * d * d * wt / (wt * wt - w * w);
            }
            Ok((a_1s0, a_3p0))
        } else {
            bail!(
                "clock polarizability tables are only available for Sr (Z=38) and Yb (Z=70); got {}",
                self.data.species
            )
        }
    }

    /// Compute clock magic wavelength in nm for `1S0 - 3P0` (`Sr` / `Yb`) using published
    /// Safronova 2013 / Beloy 2012 CI+all-order dipole sums (transparently noted as tabulated CI).
    pub fn clock_magic_wavelength_nm(&self) -> Result<(f64, &'static str)> {
        if self.data.atomic_number() == 38 {
            let w_magic = brentq(
                |w_cm| {
                    let (a1, a3) = self.dynamic_polarizability_clock_au(1.0e7 / w_cm).unwrap();
                    a1 - a3
                },
                10000.0,
                14500.0,
                1.0e-10,
            );
            Ok((
                1.0e7 / w_magic,
                "Safronova et al., PRA 87, 012509 (2013) tabulated CI+all-order dipole sums",
            ))
        } else if self.data.atomic_number() == 70 {
            let w_magic = brentq(
                |w_cm| {
                    let (a1, a3) = self.dynamic_polarizability_clock_au(1.0e7 / w_cm).unwrap();
                    a1 - a3
                },
                10500.0,
                15000.0,
                1.0e-10,
            );
            Ok((
                1.0e7 / w_magic,
                "Beloy (2012) & Safronova et al. (2012) tabulated CI+all-order dipole sums",
            ))
        } else {
            bail!(
                "clock magic polarizability tables are only available for Sr (Z=38) and Yb (Z=70); pass --ab-initio-ci for first-principles two-electron CI+RPA across Mg, Ca, Sr, Ba, Yb, or any Z"
            )
        }
    }

    /// Compute optical-clock (`1S0-3P0`) and nuclear-spin (`1S0`) tweezer coherence budget
    /// for `Sr` and `Yb`: differential clock light shift, magic-wavelength sensitivity
    /// `d(Delta nu)/d(lambda)`, Rayleigh and inelastic `3P0` Kramers-Heisenberg Raman scattering
    /// (`T1`), and nuclear / quadratic clock Zeeman shifts.
    pub fn compute_clock_tweezer_coherence(
        &self,
        wavelength_nm: f64,
        trap_depth_mk: f64,
        delta_lambda_pm: Option<f64>,
        b_field_gauss: Option<f64>,
    ) -> Result<DivalentCoherenceResult> {
        if wavelength_nm <= 0.0 || !wavelength_nm.is_finite() {
            bail!("wavelength_nm must be positive (got {wavelength_nm})");
        }
        if trap_depth_mk < 0.0 || !trap_depth_mk.is_finite() {
            bail!("trap_depth_mk must be non-negative (got {trap_depth_mk})");
        }
        let z = self.data.atomic_number();
        let (magic_wl, method) = self.clock_magic_wavelength_nm()?;
        let (a_1s0, a_3p0) = self.dynamic_polarizability_clock_au(wavelength_nm)?;
        if a_1s0 <= 0.0 {
            bail!(
                "{} 1S0 polarizability at {:.2} nm is non-attractive ({:.2} a0^3); red-detuned optical trap required",
                self.data.species,
                wavelength_nm,
                a_1s0
            );
        }

        // U_0 [mK] -> atomic units and Hz (1 mK * k_B / h = 20.836619 MHz)
        let u0_au = (trap_depth_mk * 1.0e-3) * KB_AU_PER_K;
        let u0_hz = u0_au * HA_TO_GHZ * 1.0e9;
        let eta_clock = (a_3p0 - a_1s0) / a_1s0;
        let diff_clock_shift_hz = -eta_clock * u0_hz;

        // Magic-wavelength sensitivity d(Delta nu)/d(lambda) in Hz / (mK * pm) via central difference
        let h_nm = 5.0e-4; // 0.5 pm
        let (a1_p, a3_p) = self.dynamic_polarizability_clock_au(magic_wl + h_nm)?;
        let (a1_m, a3_m) = self.dynamic_polarizability_clock_au(magic_wl - h_nm)?;
        let eta_p = (a3_p - a1_p) / a1_p;
        let eta_m = (a3_m - a1_m) / a1_m;
        let u_1mk_hz = 1.0e-3 * KB_AU_PER_K * HA_TO_GHZ * 1.0e9;
        let magic_slope_hz_per_mk_pm = (-(eta_p - eta_m) * u_1mk_hz) / (2.0 * h_nm * 1.0e3);

        // Peak electric field squared in a.u. for linear polarization: U_0 = (1/4) alpha_1S0 E_0^2
        let e0_sq_au = 4.0 * u0_au / a_1s0;
        let h_cm = self.data.hartree_mu_cm();
        let w_au = (1.0e7 / wavelength_nm) / h_cm;

        // Kramers-Heisenberg elastic Rayleigh scattering: Gamma = (4 w^3 / 3 c^3) * (E_0^2 / 4) * alpha^2
        let ray_pref = (4.0 * w_au.powi(3) / (3.0 * C_AU.powi(3))) * (0.25 * e0_sq_au) / TIME_AU_S;
        let gamma_rayleigh_1s0_s_inv = ray_pref * a_1s0 * a_1s0;
        let gamma_rayleigh_3p0_s_inv = ray_pref * a_3p0 * a_3p0;

        // Inelastic Kramers-Heisenberg Raman scattering out of 3P0 into 3P1 (J_f=1) and 3P2 (J_f=2)
        // via dominant 3S1 and 3D1 intermediate states (Dorscher et al., PRResearch 2018):
        // LS Wigner-Eckart dipole ratios relative to <3P0||d||k>:
        //   k = 3S1: <3P1||d||3S1>/<3P0||d||3S1> = sqrt(3), <3P2||d||3S1>/<3P0||d||3S1> = sqrt(5)
        //   k = 3D1: <3P1||d||3D1>/<3P0||d||3D1> = sqrt(3)/2, <3P2||d||3D1>/<3P0||d||3D1> = 1/(2*sqrt(5))
        type TermSlice = &'static [(f64, f64)];
        let (e_3p0, e_3p1, e_3p2, s1_terms, d1_terms): (f64, f64, f64, TermSlice, TermSlice) =
            if z == 38 {
                (
                    14317.507,
                    14504.334,
                    14898.545,
                    &[(29038.773, 1.962), (37424.713, 0.516)],
                    &[(18159.040, 2.675), (35006.908, 2.450), (39685.830, 1.161)],
                )
            } else {
                (
                    17288.439,
                    17992.007,
                    19710.388,
                    &[(32694.692, 1.96), (41615.040, 0.50)],
                    &[(24489.102, 2.83), (39808.720, 2.25)],
                )
            };

        let mut gamma_raman_3p0_s_inv = 0.0;
        for (jf, ef_cm, r_s1, r_d1) in [
            (1usize, e_3p1, 3.0_f64.sqrt(), 3.0_f64.sqrt() / 2.0),
            (2usize, e_3p2, 5.0_f64.sqrt(), 1.0 / (2.0 * 5.0_f64.sqrt())),
        ] {
            let w_f0 = (ef_cm - e_3p0) / h_cm;
            let w_sc = w_au - w_f0;
            if w_sc <= 0.0 {
                continue;
            }
            let sgn = if jf == 1 { -1.0 } else { 1.0 };
            let mut amp = 0.0;
            for &(ek_cm, d_k0) in s1_terms {
                let w_k0 = (ek_cm - e_3p0) / h_cm;
                let w_kf = (ek_cm - ef_cm) / h_cm;
                let d_kf = r_s1 * d_k0;
                amp += d_kf * d_k0 * (1.0 / (w_k0 - w_au) + sgn / (w_kf + w_au));
            }
            for &(ek_cm, d_k0) in d1_terms {
                let w_k0 = (ek_cm - e_3p0) / h_cm;
                let w_kf = (ek_cm - ef_cm) / h_cm;
                let d_kf = r_d1 * d_k0;
                amp += d_kf * d_k0 * (1.0 / (w_k0 - w_au) + sgn / (w_kf + w_au));
            }
            // Sum over final m_f and scattered polarizations for linearly polarized trap:
            // Factor (1/9) for J_i=0 -> J'=1 -> J_f (two-photon tensor reduction) * (2/3) polarization average -> 2/27 for J_f=1, 4/45 for J_f=2
            let ang_weight = if jf == 1 { 2.0 / 27.0 } else { 4.0 / 45.0 };
            let pref = (4.0 * w_sc.powi(3) / (3.0 * C_AU.powi(3))) * (0.25 * e0_sq_au) / TIME_AU_S;
            gamma_raman_3p0_s_inv += pref * ang_weight * amp * amp;
        }
        let t1_clock_3p0_raman_s =
            if gamma_raman_3p0_s_inv > 0.0 { 1.0 / gamma_raman_3p0_s_inv } else { f64::INFINITY };

        // Published nuclear / clock Zeeman sensitivities (Boyd 2007, Lemke 2009, Ludlow 2015)
        let i_nuc = self.data.nuclear_spin_i.value;
        let (nuclear_zeeman_hz_per_g, clock_linear_zeeman_hz_per_g, clock_quad_zeeman_hz_per_g2) =
            match (z, i_nuc > 0.0) {
                (38, true) => (-184.4, -108.4, -0.233),
                (38, false) => (0.0, 0.0, -0.233),
                (70, true) if (i_nuc - 2.5).abs() < 1.0e-6 => (-207.4, 113.0, -0.062),
                (70, true) => (751.5, -210.0, -0.062),
                (70, false) => (0.0, 0.0, -0.062),
                _ => (0.0, 0.0, 0.0),
            };

        let clock_shift_for_delta_lambda_hz =
            delta_lambda_pm.map(|dl| magic_slope_hz_per_mk_pm * trap_depth_mk * dl);
        let clock_quad_shift_hz = b_field_gauss.map(|b| clock_quad_zeeman_hz_per_g2 * b * b);

        let ng = self.ground_n();
        Ok(DivalentCoherenceResult {
            species: self.data.species.clone(),
            ground_state: format!("{ng}_1S0"),
            clock_state: format!("{ng}_3P0"),
            nuclear_spin_i: i_nuc,
            wavelength_nm,
            trap_depth_mk,
            alpha_1s0_au: a_1s0,
            alpha_3p0_au: a_3p0,
            magic_wavelength_nm: magic_wl,
            eta_clock_diff_shift: eta_clock,
            diff_clock_shift_hz,
            magic_slope_hz_per_mk_pm,
            gamma_rayleigh_1s0_s_inv,
            gamma_rayleigh_3p0_s_inv,
            gamma_raman_3p0_s_inv,
            t1_clock_3p0_raman_s,
            nuclear_zeeman_hz_per_g,
            clock_linear_zeeman_hz_per_g,
            clock_quad_zeeman_hz_per_g2,
            delta_lambda_pm,
            clock_shift_for_delta_lambda_hz,
            b_field_gauss,
            clock_quad_shift_hz,
            method: method.to_string(),
        })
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
) -> (f64, f64, Vec<f64>) {
    let esc = if use_eip { (ip - e_cm) / ip } else { -(ip - e_cm) / rmu };
    let m_c = ser.closed_thresholds_cm.len();
    let k00 = ser.k_open[0] + ser.k_open[1] * esc;
    if m_c == 0 {
        return (k00, 1.0, vec![]);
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
    let mut sum_c = 0.0;
    for c in 0..m_c {
        let w = (ncs[c] / nu_o).powi(3) * (1.0 + ts[c] * ts[c]) * b[c] * b[c] / (1.0 + keff * keff);
        c_weights[c] = w;
        sum_c += w;
    }
    let zo2 = 1.0 / (1.0 + sum_c);
    let zc2: Vec<f64> = c_weights.into_iter().map(|w| w * zo2).collect();
    (keff, zo2, zc2)
}

/// Resolved root tuple carrying `(nu, e_cm, zo2, zc2, a_singlet, a_triplet, lande_gj)`.
type ResolvedRoot = (f64, f64, f64, Vec<f64>, f64, f64, f64);

fn label_roots_from_anchors(
    roots: &[ResolvedRoot],
    anchors: &[[f64; 2]],
    ip: f64,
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

    for (pos, &ri) in open_indices.iter().enumerate() {
        let n_i = pos as i32 + base_offset;
        if n_i <= l as i32 {
            continue;
        }
        let n = n_i as usize;
        let (nu, e_cm, zo2, ref zc2, a_s0, a_s1, gj) = roots[ri];
        out.insert(
            n,
            DivalentLevel {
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
                ls_singlet_amp: a_s0,
                ls_triplet_amp: a_s1,
                lande_gj: gj,
            },
        );
    }

    for &(n, ri) in &anchor_idx {
        let (nu, e_cm, zo2, ref zc2, a_s0, a_s1, gj) = roots[ri];
        out.insert(
            n,
            DivalentLevel {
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
                ls_singlet_amp: a_s0,
                ls_triplet_amp: a_s1,
                lande_gj: gj,
            },
        );
    }
    out
}

fn solve_single_series(
    ip: f64,
    rmu: f64,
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
        let (keff, _, _) = eval_single_keff(ip, rmu, use_eip, ser, e_cm, nu);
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
                let (ke, _, _) = eval_single_keff(ip, rmu, use_eip, ser, ev, nu_v);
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
            let (_, zo2, zc2) = eval_single_keff(ip, rmu, use_eip, ser, e_r, nu_r);
            let a_open = zo2.max(0.0).sqrt();
            let (a_s0, a_s1) = if ser.s == 0 { (a_open, 0.0) } else { (0.0, a_open) };
            // For J = 0 (e.g. 1S0, 3P0), Lande g_J is strictly 0.0 identically.
            let gj = if ser.j <= 0.0 { 0.0 } else { gj_pure };
            roots.push((nu_r, e_r, zo2, zc2, a_s0, a_s1, gj));
        }
    }

    label_roots_from_anchors(&roots, &ser.anchors, ip, ser.l, ser.s, ser.j)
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

/// Evaluate exact normalized channel amplitudes `(zo2, zc2, a_1d2, a_3d2, lande_gj)` at a bound
/// root `nu_r` of the coupled `D2` MQDT system.
fn coupled_d2_channel_state(
    ip: f64,
    rmu: f64,
    cd: &MqdtCoupledD2Data,
    nu_r: f64,
) -> (f64, Vec<f64>, f64, f64, f64) {
    let e_r = ip - rmu / (nu_r * nu_r);
    let (keff, b_rows, ncs, ts) = eval_k_coupled_d2(ip, rmu, cd, e_r);
    let tan_nu = (PI * nu_r).tan();
    let m_mat = [[keff[0][0] + tan_nu, keff[0][1]], [keff[1][0], keff[1][1] + tan_nu]];
    let (w_m, v_m) = eigh_2x2(m_mat);
    let c_o = if w_m[0].abs() <= w_m[1].abs() { v_m[0] } else { v_m[1] };

    let cos_o = (PI * nu_r).cos().abs();
    let mut c_c = Vec::with_capacity(b_rows.len());
    let mut sum_c2 = 0.0;
    for c in 0..b_rows.len() {
        let bc = b_rows[c][0] * c_o[0] + b_rows[c][1] * c_o[1];
        let amp = (ncs[c] / nu_r).powf(1.5) * (1.0 + ts[c] * ts[c]).sqrt() * cos_o * bc;
        sum_c2 += amp * amp;
        c_c.push(amp);
    }
    let inv_norm = 1.0 / (1.0 + sum_c2).sqrt();
    let a_o = [c_o[0] * inv_norm, c_o[1] * inv_norm];
    let zc2: Vec<f64> = c_c.iter().map(|&v| (v * inv_norm).powi(2)).collect();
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
        (zo2, zc2, a_1d2, a_3d2, gj)
    } else {
        // Two-perturber LS open basis: [1D2, 3D2]
        let a_1d2 = a_o[0];
        let a_3d2 = a_o[1];
        let gj = a_1d2 * a_1d2 * g_1d2 + a_3d2 * a_3d2 * g_3d2 + (1.0 - zo2) * 1.10;
        (zo2, zc2, a_1d2, a_3d2, gj)
    }
}

fn solve_coupled_d2(
    ip: f64,
    rmu: f64,
    cd: &MqdtCoupledD2Data,
) -> (BTreeMap<usize, DivalentLevel>, BTreeMap<usize, DivalentLevel>) {
    let nu_min: f64 = if cd.mode == "six_channel" { 3.5 } else { 8.5 };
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
                let (zo_r, zc_r, a_1d, a_3d, gj) = coupled_d2_channel_state(ip, rmu, cd, nu_r);
                rts.push((nu_r, e_r, zo_r, zc_r, a_1d, a_3d, gj));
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
    let lad_a = label_roots_from_anchors(&r_a, &anc_a, ip, 2, 0, 2.0);
    let lad_b = label_roots_from_anchors(&r_b, &anc_b, ip, 2, 1, 2.0);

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
mod divalent_cooling_coherence_tests {
    use super::*;
    use crate::atoms::load_atom;

    #[test]
    fn divalent_cooling_matches_broad_and_narrow_mot_benchmarks() {
        let sr = DivalentAtom::new(load_atom("88Sr").unwrap()).unwrap();
        let cool_sr = sr.compute_cooling_properties().unwrap();
        assert_eq!(cool_sr.transitions.len(), 2);
        // 88Sr 461 nm broad MOT (Gamma ~ 30.2 MHz) and 689 nm narrow MOT (Gamma ~ 7.4-8.2 kHz)
        assert!((cool_sr.transitions[0].wavelength_vac_nm - 460.862).abs() < 0.05);
        assert!((cool_sr.transitions[0].gamma_mhz - 30.24).abs() < 0.5);
        assert!((cool_sr.transitions[1].wavelength_vac_nm - 689.449).abs() < 0.05);
        assert!(
            cool_sr.transitions[1].gamma_mhz > 0.006 && cool_sr.transitions[1].gamma_mhz < 0.010
        );

        let yb = DivalentAtom::new(load_atom("171Yb").unwrap()).unwrap();
        let cool_yb = yb.compute_cooling_properties().unwrap();
        assert!((cool_yb.transitions[0].wavelength_vac_nm - 398.911).abs() < 0.05);
        assert!((cool_yb.transitions[0].gamma_mhz - 29.13).abs() < 0.5);
        assert!((cool_yb.transitions[1].wavelength_vac_nm - 555.802).abs() < 0.05);
        assert!((cool_yb.transitions[1].gamma_mhz - 0.185).abs() < 0.015);

        for sp in ["24Mg", "40Ca", "138Ba"] {
            let atom = DivalentAtom::new(load_atom(sp).unwrap()).unwrap();
            let c = atom.compute_cooling_properties().unwrap();
            assert_eq!(c.transitions.len(), 2, "missing cooling lines for {sp}");
            assert!(c.transitions[0].gamma_mhz > 10.0, "{sp} broad MOT Gamma too small");
            assert!(c.transitions[1].gamma_mhz < 0.2, "{sp} narrow MOT Gamma too large");
        }
    }

    #[test]
    fn divalent_clock_tweezer_coherence_matches_sr_and_yb_benchmarks() {
        let sr87 = DivalentAtom::new(load_atom("87Sr").unwrap()).unwrap();
        let (magic_sr, _) = sr87.clock_magic_wavelength_nm().unwrap();
        let coh_magic =
            sr87.compute_clock_tweezer_coherence(magic_sr, 1.0, Some(1.0), Some(1.0)).unwrap();
        // At magic wavelength differential shift vanishes
        assert!(coh_magic.eta_clock_diff_shift.abs() < 1.0e-6);
        assert!(coh_magic.diff_clock_shift_hz.abs() < 1.0);
        // Magic slope for Sr around 813.4 nm: ~100 Hz / (mK * pm)
        assert!(
            coh_magic.magic_slope_hz_per_mk_pm.abs() > 40.0
                && coh_magic.magic_slope_hz_per_mk_pm.abs() < 200.0,
            "Sr magic slope = {}",
            coh_magic.magic_slope_hz_per_mk_pm
        );
        // Raman-limited 3P0 lifetime at 1 mK (~6000 E_r) is O(1-50 ms)
        assert!(
            coh_magic.t1_clock_3p0_raman_s > 0.001 && coh_magic.t1_clock_3p0_raman_s < 0.5,
            "Sr T1_3P0(1 mK) = {} s",
            coh_magic.t1_clock_3p0_raman_s
        );
        assert!((coh_magic.nuclear_zeeman_hz_per_g - (-184.4)).abs() < 1.0);
        assert!((coh_magic.clock_quad_zeeman_hz_per_g2 - (-0.233)).abs() < 0.01);

        let yb171 = DivalentAtom::new(load_atom("171Yb").unwrap()).unwrap();
        let (magic_yb, _) = yb171.clock_magic_wavelength_nm().unwrap();
        let coh_yb =
            yb171.compute_clock_tweezer_coherence(magic_yb, 1.0, Some(1.0), Some(1.0)).unwrap();
        assert!(coh_yb.eta_clock_diff_shift.abs() < 1.0e-6);
        assert!((coh_yb.nuclear_zeeman_hz_per_g - 751.5).abs() < 1.0);
        assert!(coh_yb.t1_clock_3p0_raman_s > 0.001 && coh_yb.t1_clock_3p0_raman_s < 1.0);
    }
}
