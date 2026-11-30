//! Rydberg atom array external-field and experimental calculators:
//! DC Stark maps, Zeeman + diamagnetic maps, radiative + BBR lifetimes,
//! two-photon excitation Rabi frequencies, and vapor dielectric constants.

use nalgebra::DMatrix;
use serde::{Deserialize, Serialize};

use crate::alkali::AlkaliAtom;
use crate::angular::{angular_e1_me, angular_sin2_theta_me, ck_j, lande_gj, wigner3j};
use crate::constants::{
    l_letter, omega_au_to_wavelength_nm, A0_M, B_AU_GAUSS, C_AU, C_SI, EPS0_SI, E_AU_V_PER_CM,
    E_CHARGE_SI, HA_TO_GHZ, HA_TO_HZ, HA_TO_MHZ, H_SI, KB_AU_PER_K, MU_B_MHZ_PER_G,
    POL_AU_TO_MHZ_PER_VCM2, POL_AU_TO_SI, TIME_AU_S,
};
use crate::numerov::{bound_free_radial_dipole_sq, radial_e1_rydberg_znet, radial_e2_rydberg_znet};

/// Single point on a non-perturbative DC Stark map.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StarkPoint {
    pub e_field_v_cm: f64,
    pub energy_shift_mhz: f64,
    pub overlap_sq: f64,
    pub induced_dipole_ea0: f64,
}

/// Complete DC Stark calculation result for a Rydberg state.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StarkResult {
    pub species: String,
    pub state: String,
    pub mj: f64,
    pub basis_size: usize,
    pub alpha_dc_mhz_per_vcm2: f64,
    pub alpha_dc_au: f64,
    pub points: Vec<StarkPoint>,
}

/// Single point on a magnetic-field (linear Zeeman + diamagnetic) scan.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ZeemanPoint {
    pub b_field_gauss: f64,
    pub linear_shift_mhz: f64,
    pub diamagnetic_shift_mhz: f64,
    pub total_shift_mhz: f64,
    pub overlap_sq: f64,
}

/// Complete magnetic-field scan including exact linear Zeeman and diamagnetic `r^2 sin^2(theta)` coupling.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ZeemanResult {
    pub species: String,
    pub state: String,
    pub mj: f64,
    pub lande_gj: f64,
    pub r2_expectation_a02: f64,
    pub basis_size: usize,
    pub points: Vec<ZeemanPoint>,
}

/// One dominant radiative or blackbody-radiation transition channel.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecayChannel {
    pub final_state: String,
    pub frequency_ghz: f64,
    pub rate_s_inv: f64,
    pub kind: String,
}

/// Radiative and finite-temperature blackbody-radiation lifetime budget.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LifetimeResult {
    pub species: String,
    pub state: String,
    pub temperature_k: f64,
    pub tau_radiative_us: f64,
    pub tau_bbr_us: f64,
    pub tau_total_us: f64,
    pub rate_radiative_s_inv: f64,
    pub rate_bbr_s_inv: f64,
    /// Direct blackbody-radiation bound-free photoionization rate `Gamma_PI` (`s^-1`)
    /// integrated over the energy-normalized quantum-defect-shifted continuum.
    #[serde(default)]
    pub rate_bbr_pi_s_inv: f64,
    /// Total lifetime (`us`) including spontaneous decay, BBR bound-bound transitions,
    /// and direct BBR bound-free photoionization: `1e6 / (rate_radiative + rate_bbr + rate_bbr_pi)`.
    #[serde(default)]
    pub tau_total_with_pi_us: f64,
    pub top_channels: Vec<DecayChannel>,
}

/// Two-photon Rydberg excitation budget for a tweezer experiment.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TwoPhotonResult {
    pub species: String,
    pub ground_state: String,
    pub intermediate_state: String,
    pub rydberg_state: String,
    pub wavelength1_nm: f64,
    pub wavelength2_nm: f64,
    pub d1_reduced_ea0: f64,
    pub d2_reduced_ea0: f64,
    pub omega1_mhz: f64,
    pub omega2_mhz: f64,
    pub detuning_mhz: f64,
    pub omega_eff_mhz: f64,
    pub pi_pulse_us: f64,
    pub inter_gamma_mhz: f64,
    pub scatter_prob_per_pi: f64,
    pub light_shift_ground_mhz: f64,
    pub light_shift_rydberg_mhz: f64,
}

/// Vapor dielectric constant and refractive index from Clausius-Mossotti.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DielectricEstimate {
    pub number_density_m3: f64,
    pub epsilon_r: f64,
    pub n_minus_1: f64,
}

/// Single-photon E1 (optical or microwave) or E2 transition and drive calculation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SinglePhotonDriveResult {
    pub species: String,
    pub state1: String,
    pub state2: String,
    pub multipole: String,
    pub frequency_ghz: f64,
    pub wavelength_nm: f64,
    pub reduced_me_au: f64,
    pub reduced_me_unit: String,
    pub max_m_coupling_au: f64,
    pub einstein_a_s_inv: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub e_field_v_m: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub intensity_mw_cm2: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub omega_rabi_mhz: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pi_pulse_us: Option<f64>,
}

/// Compute real relative permittivity `epsilon_r` and `n - 1` of a dilute atomic gas
/// at density `number_density_m3` (m^-3) from dynamic polarizability `alpha_au`.
pub fn clausius_mossotti(alpha_au: f64, number_density_m3: f64) -> DielectricEstimate {
    let alpha_si = alpha_au * POL_AU_TO_SI;
    let x = number_density_m3 * alpha_si / (3.0 * EPS0_SI);
    let eps_r = (1.0 + 2.0 * x) / (1.0 - x);
    let n_minus_1 = eps_r.max(0.0).sqrt() - 1.0;
    DielectricEstimate { number_density_m3, epsilon_r: eps_r, n_minus_1 }
}

/// Non-perturbative DC Stark map for an alkali Rydberg state `(n0, l0, j0, mj)` across
/// electric fields `e_min..=e_max` (V/cm).
#[allow(clippy::too_many_arguments)]
pub fn compute_stark_map(
    atom: &AlkaliAtom,
    n0: usize,
    l0: usize,
    j0: f64,
    mj: f64,
    e_min_v_cm: f64,
    e_max_v_cm: f64,
    steps: usize,
    dn: usize,
    l_max: usize,
) -> StarkResult {
    let n_lo = n0.saturating_sub(dn).max(atom.data.n_base(0));
    let n_hi = n0 + dn;
    let mut basis: Vec<(usize, usize, f64, f64, f64)> = Vec::new(); // (n, l, j, e_au, nu)
    let mut target_idx = 0usize;

    let z_net = atom.data.z_net_f();
    for n in n_lo..=n_hi {
        for l in 0..=l_max.min(n - 1) {
            let js: Vec<f64> =
                if l == 0 { vec![0.5] } else { vec![l as f64 - 0.5, l as f64 + 0.5] };
            for j in js {
                if mj.abs() <= j + 1.0e-9 && n >= atom.data.n_base(l) {
                    let e_au = atom.energy_au(n, l, j);
                    let nu = z_net / (-2.0 * e_au).max(1.0e-12).sqrt();
                    if n == n0 && l == l0 && (j - j0).abs() < 1.0e-6 {
                        target_idx = basis.len();
                    }
                    basis.push((n, l, j, e_au, nu));
                }
            }
        }
    }

    let dim = basis.len();
    let e0 = basis[target_idx].3;
    let ad = atom.data.alpha_d_core_au.value;
    let mut z_mat = DMatrix::<f64>::zeros(dim, dim);

    for i in 0..dim {
        let (_, l1, j1, _, nu1) = basis[i];
        for k in (i + 1)..dim {
            let (_, l2, j2, _, nu2) = basis[k];
            if l1.abs_diff(l2) == 1 && (j1 - j2).abs() <= 1.0 + 1.0e-9 {
                let ang = angular_e1_me(l1, j1, mj, l2, j2, mj, 0);
                if ang.abs() > 1.0e-12 {
                    let rad = radial_e1_rydberg_znet(nu1, l1, nu2, l2, ad, z_net);
                    let val = ang * rad;
                    z_mat[(i, k)] = val;
                    z_mat[(k, i)] = val;
                }
            }
        }
    }

    // Perturbative weak-field DC polarizability from the same Stark matrix
    let mut alpha_au = 0.0;
    for k in 0..dim {
        if k == target_idx {
            continue;
        }
        let d = z_mat[(target_idx, k)];
        if d.abs() > 1.0e-12 {
            let de = basis[k].3 - e0;
            if de.abs() > 1.0e-12 {
                alpha_au += 2.0 * d * d / de;
            }
        }
    }
    let alpha_mhz_vcm2 = alpha_au * POL_AU_TO_MHZ_PER_VCM2;

    let n_pts = steps.max(2);
    let mut points = Vec::with_capacity(n_pts);
    for s in 0..n_pts {
        let t = (s as f64) / ((n_pts - 1) as f64);
        let ef_v_cm = e_min_v_cm + t * (e_max_v_cm - e_min_v_cm);
        let ef_au = ef_v_cm / E_AU_V_PER_CM;

        let mut h = &z_mat * ef_au;
        for (i, &(_, _, _, e_au, _)) in basis.iter().enumerate() {
            h[(i, i)] += e_au - e0;
        }
        let eig = h.symmetric_eigen();
        // Follow state with maximum overlap with the bare target state
        let mut best_col = 0usize;
        let mut best_ov = -1.0f64;
        for c in 0..dim {
            let ov = eig.eigenvectors[(target_idx, c)].powi(2);
            if ov > best_ov {
                best_ov = ov;
                best_col = c;
            }
        }
        let shift_au = eig.eigenvalues[best_col];
        let v = eig.eigenvectors.column(best_col);
        let dip_ea0 = -v.dot(&(&z_mat * v));
        points.push(StarkPoint {
            e_field_v_cm: ef_v_cm,
            energy_shift_mhz: shift_au * HA_TO_MHZ,
            overlap_sq: best_ov,
            induced_dipole_ea0: dip_ea0,
        });
    }

    let j2 = (2.0 * j0).round() as i32;
    StarkResult {
        species: atom.data.species.clone(),
        state: format!("{}{}{}/2", n0, l_letter(l0), j2),
        mj,
        basis_size: dim,
        alpha_dc_mhz_per_vcm2: alpha_mhz_vcm2,
        alpha_dc_au: alpha_au,
        points,
    }
}

/// Non-perturbative magnetic-field map including exact linear Zeeman and diamagnetic
/// `(1/8) B^2 r^2 sin^2(theta)` coupling across `Delta l = 0, +-2`.
#[allow(clippy::too_many_arguments)]
pub fn compute_zeeman_map(
    atom: &AlkaliAtom,
    n0: usize,
    l0: usize,
    j0: f64,
    mj: f64,
    b_min_g: f64,
    b_max_g: f64,
    steps: usize,
    dn: usize,
) -> ZeemanResult {
    let n_lo = n0.saturating_sub(dn).max(atom.data.n_base(0));
    let n_hi = n0 + dn;
    let l_max = (l0 + 4).min(8);
    let mut basis: Vec<(usize, usize, f64, f64, f64)> = Vec::new();
    let mut target_idx = 0usize;

    let z_net = atom.data.z_net_f();
    for n in n_lo..=n_hi {
        for l in 0..=l_max.min(n - 1) {
            if (l as i32 - l0 as i32).rem_euclid(2) != 0 {
                continue; // Same parity only for Zeeman + diamagnetic
            }
            let js: Vec<f64> =
                if l == 0 { vec![0.5] } else { vec![l as f64 - 0.5, l as f64 + 0.5] };
            for j in js {
                if mj.abs() <= j + 1.0e-9 && n >= atom.data.n_base(l) {
                    let e_au = atom.energy_au(n, l, j);
                    let nu = z_net / (-2.0 * e_au).max(1.0e-12).sqrt();
                    if n == n0 && l == l0 && (j - j0).abs() < 1.0e-6 {
                        target_idx = basis.len();
                    }
                    basis.push((n, l, j, e_au, nu));
                }
            }
        }
    }

    let dim = basis.len();
    let e0 = basis[target_idx].3;
    let ad = atom.data.alpha_d_core_au.value;
    let mut dia_mat = DMatrix::<f64>::zeros(dim, dim);
    let mut r2_exp = 0.0;

    for i in 0..dim {
        let (_, l1, j1, _, nu1) = basis[i];
        for k in i..dim {
            let (_, l2, j2, _, nu2) = basis[k];
            if l1.abs_diff(l2) == 0 || l1.abs_diff(l2) == 2 {
                let ang = angular_sin2_theta_me(l1, j1, mj, l2, j2, mj);
                if ang.abs() > 1.0e-12 {
                    let r2 = radial_e2_rydberg_znet(nu1, l1, nu2, l2, ad, z_net);
                    if i == target_idx && k == target_idx {
                        r2_exp = r2;
                    }
                    let val = 0.125 * ang * r2;
                    dia_mat[(i, k)] = val;
                    dia_mat[(k, i)] = val;
                }
            }
        }
    }

    let gj0 = lande_gj(l0, j0);
    let n_pts = steps.max(2);
    let mut points = Vec::with_capacity(n_pts);

    for s in 0..n_pts {
        let t = (s as f64) / ((n_pts - 1) as f64);
        let b_g = b_min_g + t * (b_max_g - b_min_g);
        let b_au = b_g / B_AU_GAUSS;

        let mut h = &dia_mat * (b_au * b_au);
        for (i, &(_, l, j, e_au, _)) in basis.iter().enumerate() {
            let lin_au = 0.5 * lande_gj(l, j) * mj * b_au;
            h[(i, i)] += (e_au - e0) + lin_au;
        }
        let eig = h.symmetric_eigen();
        let mut best_col = 0usize;
        let mut best_ov = -1.0f64;
        for c in 0..dim {
            let ov = eig.eigenvectors[(target_idx, c)].powi(2);
            if ov > best_ov {
                best_ov = ov;
                best_col = c;
            }
        }
        let tot_mhz = eig.eigenvalues[best_col] * HA_TO_MHZ;
        let lin_mhz = MU_B_MHZ_PER_G * gj0 * mj * b_g;
        points.push(ZeemanPoint {
            b_field_gauss: b_g,
            linear_shift_mhz: lin_mhz,
            diamagnetic_shift_mhz: tot_mhz - lin_mhz,
            total_shift_mhz: tot_mhz,
            overlap_sq: best_ov,
        });
    }

    let j2 = (2.0 * j0).round() as i32;
    ZeemanResult {
        species: atom.data.species.clone(),
        state: format!("{}{}{}/2", n0, l_letter(l0), j2),
        mj,
        lande_gj: gj0,
        r2_expectation_a02: r2_exp,
        basis_size: dim,
        points,
    }
}

/// Direct blackbody-radiation bound-free photoionization rate `Gamma_PI` (`s^-1`) at temperature `temperature_k`,
/// evaluated by 32-point Gauss-Legendre continuum quadrature over exact Milne-WKB energy-normalized,
/// quantum-defect-shifted (`pi * delta_{l'j'}`) continuum wavefunctions:
///
/// `Gamma_PI = 4 alpha^3 / (3 (2 j0 + 1) t_au) * sum_{l'j'} int_0^inf ((I + E)^3 |<E l' j' || D || i>|^2 / expm1((I + E)/(k_B T))) dE`.
pub fn compute_bbr_photoionization_rate(
    atom: &AlkaliAtom,
    n0: usize,
    l0: usize,
    j0: f64,
    temperature_k: f64,
) -> f64 {
    if temperature_k <= 0.0 {
        return 0.0;
    }
    let lv0 = atom.level(n0, l0, j0);
    let ion_au = -lv0.energy_au;
    let kbt = KB_AU_PER_K * temperature_k;
    if ion_au <= 0.0 || ion_au / kbt > 45.0 {
        return 0.0;
    }

    const GL16_X: [f64; 16] = [
        -0.989_400_934_991_649_9,
        -0.944_575_023_073_232_6,
        -0.865_631_202_387_831_8,
        -0.755_404_408_355_003,
        -0.617_876_244_402_643_8,
        -0.458_016_777_657_227_4,
        -0.281_603_550_779_258_9,
        -0.095_012_509_837_637_44,
        0.095_012_509_837_637_44,
        0.281_603_550_779_258_9,
        0.458_016_777_657_227_4,
        0.617_876_244_402_643_8,
        0.755_404_408_355_003,
        0.865_631_202_387_831_8,
        0.944_575_023_073_232_6,
        0.989_400_934_991_649_9,
    ];
    const GL16_W: [f64; 16] = [
        0.027_152_459_411_754_095,
        0.062_253_523_938_647_89,
        0.095_158_511_682_492_78,
        0.124_628_971_255_533_87,
        0.149_595_988_816_576_73,
        0.169_156_519_395_002_54,
        0.182_603_415_044_923_59,
        0.189_450_610_455_068_5,
        0.189_450_610_455_068_5,
        0.182_603_415_044_923_59,
        0.169_156_519_395_002_54,
        0.149_595_988_816_576_73,
        0.124_628_971_255_533_87,
        0.095_158_511_682_492_78,
        0.062_253_523_938_647_89,
        0.027_152_459_411_754_095,
    ];

    let alpha_d = atom.core.alpha_d_rpa_0;
    let z_net = atom.data.z_net_f();
    let r_in = if atom.core.orbitals.is_empty() { 1.0e-4 } else { 0.5 };
    let pref = 4.0 / (3.0 * C_AU.powi(3) * (2.0 * j0 + 1.0) * TIME_AU_S);

    let panels = [(0.0f64, 3.0f64), (3.0f64, 20.0f64)];
    let mut gamma_pi = 0.0;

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
            let c1 = ck_j(l0, j0, lp, jp, 1);
            let c1_sq = c1 * c1;
            if c1_sq < 1.0e-14 {
                continue;
            }
            let ser_key = format!("{}{}/2", l_letter(lp), (2.0 * jp).round() as i32);
            let delta_p = atom
                .data
                .quantum_defects
                .as_ref()
                .and_then(|qd| qd.series.get(&ser_key))
                .and_then(|c| c.first().copied())
                .unwrap_or(0.0);

            for &(u_lo, u_hi) in &panels {
                let half = 0.5 * (u_hi - u_lo);
                let mid = 0.5 * (u_hi + u_lo);
                for (&xi, &wi) in GL16_X.iter().zip(GL16_W.iter()) {
                    let u = mid + half * xi;
                    let e_cont = u * kbt;
                    let omega = ion_au + e_cont;
                    let x = omega / kbt;
                    if x > 50.0 {
                        continue;
                    }
                    let n_bar = 1.0 / x.exp_m1();
                    let rad_sq = bound_free_radial_dipole_sq(
                        lv0.nu, l0, alpha_d, r_in, z_net, e_cont, lp, delta_p,
                    );
                    gamma_pi += pref * c1_sq * omega.powi(3) * n_bar * rad_sq * (half * wi * kbt);
                }
            }
        }
    }
    gamma_pi
}

/// Compute radiative (`T = 0`) and finite-temperature blackbody-radiation (`T > 0`) lifetime
/// for an alkali Rydberg state `(n0, l0, j0)`.
pub fn compute_lifetime(
    atom: &AlkaliAtom,
    n0: usize,
    l0: usize,
    j0: f64,
    temperature_k: f64,
) -> LifetimeResult {
    let e0 = atom.energy_au(n0, l0, j0);
    let pref_a = 4.0 / (3.0 * C_AU.powi(3) * (2.0 * j0 + 1.0) * TIME_AU_S);

    let mut rate_rad = 0.0;
    let mut rate_bbr = 0.0;
    let mut channels: Vec<DecayChannel> = Vec::new();

    for dl in [-1i32, 1i32] {
        let lp_i = l0 as i32 + dl;
        if lp_i < 0 {
            continue;
        }
        let lp = lp_i as usize;
        let n_min = atom.data.n_base(lp);
        let n_max = n0 + 18;
        let js: Vec<f64> = if lp == 0 { vec![0.5] } else { vec![lp as f64 - 0.5, lp as f64 + 0.5] };
        for jp in js {
            if (jp - j0).abs() > 1.0 + 1.0e-9 {
                continue;
            }
            if ck_j(l0, j0, lp, jp, 1).abs() < 1.0e-12 {
                continue;
            }
            for np in n_min..=n_max {
                let ep = atom.energy_au(np, lp, jp);
                let omega = (e0 - ep).abs();
                if omega < 1.0e-10 {
                    continue;
                }
                let d_red = atom.reduced_e1(n0, l0, j0, np, lp, jp);
                let a_rate = pref_a * omega.powi(3) * d_red * d_red;

                let lbl = format!("{}{}{}/2", np, l_letter(lp), (2.0 * jp).round() as i32);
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

    channels.sort_by(|a, b| b.rate_s_inv.total_cmp(&a.rate_s_inv));
    channels.truncate(10);

    let rate_bbr_pi = compute_bbr_photoionization_rate(atom, n0, l0, j0, temperature_k);
    let rate_tot = rate_rad + rate_bbr;
    let rate_tot_with_pi = rate_tot + rate_bbr_pi;
    let tau_rad_us = if rate_rad > 0.0 { 1.0e6 / rate_rad } else { f64::INFINITY };
    let tau_bbr_us = if rate_bbr > 0.0 { 1.0e6 / rate_bbr } else { f64::INFINITY };
    let tau_tot_us = if rate_tot > 0.0 { 1.0e6 / rate_tot } else { f64::INFINITY };
    let tau_tot_pi_us =
        if rate_tot_with_pi > 0.0 { 1.0e6 / rate_tot_with_pi } else { f64::INFINITY };

    let j2 = (2.0 * j0).round() as i32;
    LifetimeResult {
        species: atom.data.species.clone(),
        state: format!("{}{}{}/2", n0, l_letter(l0), j2),
        temperature_k,
        tau_radiative_us: tau_rad_us,
        tau_bbr_us,
        tau_total_us: tau_tot_us,
        rate_radiative_s_inv: rate_rad,
        rate_bbr_s_inv: rate_bbr,
        rate_bbr_pi_s_inv: rate_bbr_pi,
        tau_total_with_pi_us: tau_tot_pi_us,
        top_channels: channels,
    }
}

/// Compute two-photon Rydberg excitation Rabi frequency, intermediate-state scattering,
/// and AC light shifts for Gaussian beams `(p1_mw, w1_um)` and `(p2_mw, w2_um)` at
/// intermediate detuning `detuning_mhz`.
#[allow(clippy::too_many_arguments)]
pub fn compute_two_photon_rabi(
    atom: &AlkaliAtom,
    g_state: (usize, usize, f64),
    e_state: (usize, usize, f64),
    r_state: (usize, usize, f64),
    detuning_mhz: f64,
    p1_mw: f64,
    w1_um: f64,
    p2_mw: f64,
    w2_um: f64,
) -> TwoPhotonResult {
    let (ng, lg, jg) = g_state;
    let (ne, le, je) = e_state;
    let (nr, lr, jr) = r_state;

    let eg = atom.energy_au(ng, lg, jg);
    let ee = atom.energy_au(ne, le, je);
    let er = atom.energy_au(nr, lr, jr);

    let w1_nm = crate::constants::omega_au_to_wavelength_nm((ee - eg).abs());
    let w2_nm = crate::constants::omega_au_to_wavelength_nm((er - ee).abs());

    // Reduced E1 matrix elements: use exact RPA-screened FE-DVR for low->low and Numerov for low->Rydberg
    let d1_red = atom.reduced_e1(ng, lg, jg, ne, le, je).abs();
    let d2_red = atom.reduced_e1(ne, le, je, nr, lr, jr).abs();

    // Stretched-state pi/sigma Clebsch-Gordan projection (representative maximum coupling)
    let cg1 = (1.0 / (2.0 * jg + 1.0)).sqrt() * (2.0 * jg + 1.0).min(2.0 * je + 1.0).sqrt()
        / (3.0f64).sqrt();
    let cg2 = (1.0 / (2.0 * je + 1.0)).sqrt() * (2.0 * je + 1.0).min(2.0 * jr + 1.0).sqrt()
        / (3.0f64).sqrt();
    let d1_eff_si = d1_red * cg1 * E_CHARGE_SI * crate::constants::A0_M;
    let d2_eff_si = d2_red * cg2 * E_CHARGE_SI * crate::constants::A0_M;

    // Peak Gaussian beam intensity I = 2 P / (pi w^2), E_0 = sqrt(2 I / (c eps0))
    let peak_e = |p_mw: f64, w_um: f64| -> f64 {
        let p_w = p_mw * 1.0e-3;
        let w_m = w_um * 1.0e-6;
        let intensity = 2.0 * p_w / (std::f64::consts::PI * w_m * w_m);
        (2.0 * intensity / (crate::constants::C_SI * EPS0_SI)).sqrt()
    };

    let e1_si = peak_e(p1_mw, w1_um);
    let e2_si = peak_e(p2_mw, w2_um);

    // Rabi frequency Omega / (2 pi) in MHz = (d * E_0) / h * 1e-6
    let omega1_mhz = (d1_eff_si * e1_si / H_SI) * 1.0e-6;
    let omega2_mhz = (d2_eff_si * e2_si / H_SI) * 1.0e-6;
    let delta = detuning_mhz.abs().max(1.0e-6);
    let omega_eff_mhz = omega1_mhz * omega2_mhz / (2.0 * delta);
    let pi_pulse_us = if omega_eff_mhz > 0.0 { 0.5 / omega_eff_mhz } else { f64::INFINITY };

    // Intermediate state linewidth Gamma / (2 pi) in MHz from radiative decay
    let lf_inter = compute_lifetime(atom, ne, le, je, 0.0);
    let inter_gamma_mhz = lf_inter.rate_radiative_s_inv / (2.0 * std::f64::consts::PI * 1.0e6);
    let scatter_rate_mhz = inter_gamma_mhz * (omega1_mhz * omega1_mhz + omega2_mhz * omega2_mhz)
        / (4.0 * delta * delta);
    let scatter_prob_per_pi = 2.0 * std::f64::consts::PI * scatter_rate_mhz * pi_pulse_us;

    let sgn = if detuning_mhz >= 0.0 { 1.0 } else { -1.0 };
    let light_shift_ground_mhz = sgn * omega1_mhz * omega1_mhz / (4.0 * delta);
    let light_shift_rydberg_mhz = -sgn * omega2_mhz * omega2_mhz / (4.0 * delta);

    let fmt_s =
        |n: usize, l: usize, j: f64| format!("{}{}{}/2", n, l_letter(l), (2.0 * j).round() as i32);
    let _ = HA_TO_HZ;
    TwoPhotonResult {
        species: atom.data.species.clone(),
        ground_state: fmt_s(ng, lg, jg),
        intermediate_state: fmt_s(ne, le, je),
        rydberg_state: fmt_s(nr, lr, jr),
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
        light_shift_ground_mhz,
        light_shift_rydberg_mhz,
    }
}

/// Compute single-photon `E1` (optical or microwave) or `E2` transition properties and optional
/// single-photon Rabi frequency `Omega / (2 pi)` for an oscillating electric field `e_field_v_m` (V/m).
pub fn compute_single_photon_drive(
    atom: &AlkaliAtom,
    s1: (usize, usize, f64),
    s2: (usize, usize, f64),
    multipole: &str,
    e_field_v_m: Option<f64>,
) -> SinglePhotonDriveResult {
    let (n1, l1, j1) = s1;
    let (n2, l2, j2) = s2;
    let e1 = atom.energy_au(n1, l1, j1);
    let e2 = atom.energy_au(n2, l2, j2);
    let omega_au = (e2 - e1).abs();
    let freq_ghz = omega_au * HA_TO_GHZ;
    let wl_nm = omega_au_to_wavelength_nm(omega_au);
    let j_upper = if e2 >= e1 { j2 } else { j1 };

    let is_e2 = multipole.eq_ignore_ascii_case("e2");
    let k_rank = if is_e2 { 2usize } else { 1usize };

    let (reduced_me_au, reduced_me_unit, einstein_a_s_inv) = if is_e2 {
        let q = atom.reduced_e2(n1, l1, j1, n2, l2, j2);
        let a = atom.einstein_a_e2(n1, l1, j1, n2, l2, j2);
        (q, "e a0^2".to_string(), a)
    } else {
        let d = atom.reduced_e1(n1, l1, j1, n2, l2, j2);
        let pref_a = 4.0 / (3.0 * C_AU.powi(3) * (2.0 * j_upper + 1.0) * TIME_AU_S);
        let a = pref_a * omega_au.powi(3) * d * d;
        (d, "e a0".to_string(), a)
    };

    // Maximum Zeeman-resolved coupling |<j1 m1 | T^(k)_q | j2 m2>| across allowed (m1, m2, q).
    let j1_2 = (2.0 * j1).round() as i32;
    let j2_2 = (2.0 * j2).round() as i32;
    let mut max_3j = 0.0_f64;
    let mut m1_2 = -j1_2;
    while m1_2 <= j1_2 {
        let m1 = 0.5 * m1_2 as f64;
        let mut m2_2 = -j2_2;
        while m2_2 <= j2_2 {
            let m2 = 0.5 * m2_2 as f64;
            let q = ((m1_2 - m2_2) / 2) as f64;
            if q.abs() <= k_rank as f64 + 1e-9 {
                let w = wigner3j(j1, k_rank as f64, j2, -m1, q, m2).abs();
                if w > max_3j {
                    max_3j = w;
                }
            }
            m2_2 += 2;
        }
        m1_2 += 2;
    }
    let max_m_coupling_au = max_3j * reduced_me_au.abs();

    let (intensity_mw_cm2, omega_rabi_mhz, pi_pulse_us) = if let Some(ef) = e_field_v_m {
        let ef_abs = ef.abs();
        let intensity = 0.5 * C_SI * EPS0_SI * ef_abs * ef_abs * 0.1; // W/m^2 -> mW/cm^2
        let rabi_mhz = if is_e2 {
            // Plane-wave E2 coupling: Omega / (2 pi) = (k * E0 * e * a0^2 * |Q_eff|) / (2 * sqrt(6) * h)
            let k_si = if wl_nm.is_finite() && wl_nm > 0.0 {
                2.0 * std::f64::consts::PI / (wl_nm * 1.0e-9)
            } else {
                0.0
            };
            (k_si * ef_abs * E_CHARGE_SI * A0_M * A0_M * max_m_coupling_au
                / (2.0 * 6.0_f64.sqrt() * H_SI))
                * 1.0e-6
        } else {
            // Single-photon E1 Rabi frequency: Omega / (2 pi) = (d_eff * E0) / h
            (max_m_coupling_au * E_CHARGE_SI * A0_M * ef_abs / H_SI) * 1.0e-6
        };
        let t_pi = if rabi_mhz > 0.0 { 0.5 / rabi_mhz } else { f64::INFINITY };
        (Some(intensity), Some(rabi_mhz), Some(t_pi))
    } else {
        (None, None, None)
    };

    let fmt_s =
        |n: usize, l: usize, j: f64| format!("{}{}{}/2", n, l_letter(l), (2.0 * j).round() as i32);
    SinglePhotonDriveResult {
        species: atom.data.species.clone(),
        state1: fmt_s(n1, l1, j1),
        state2: fmt_s(n2, l2, j2),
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

/// Compute the exact single-atom dressed eigenenergy `E(E_z, B_z)` in atomic units for state
/// `(n0, l0, j0, mj)` in collinear electric (`e_field_v_cm`) and magnetic (`b_field_gauss`) fields.
#[allow(clippy::too_many_arguments)]
pub fn single_atom_dressed_energy_au(
    atom: &AlkaliAtom,
    n0: usize,
    l0: usize,
    j0: f64,
    mj: f64,
    e_field_v_cm: f64,
    b_field_gauss: f64,
    dn: usize,
    l_max: usize,
) -> f64 {
    let e0 = atom.energy_au(n0, l0, j0);
    if e_field_v_cm.abs() < 1.0e-12 && b_field_gauss.abs() < 1.0e-12 {
        return e0;
    }

    let ef_au = e_field_v_cm / E_AU_V_PER_CM;
    let bf_au = b_field_gauss / B_AU_GAUSS;
    let ad = atom.data.alpha_d_core_au.value;
    let n_lo = n0.saturating_sub(dn).max(atom.data.n_base(0));
    let n_hi = n0 + dn;
    let l_hi = l_max.max(l0 + 2);
    let need_opposite_parity = ef_au.abs() >= 1.0e-15;

    let z_net = atom.data.z_net_f();
    let mut basis: Vec<(usize, usize, f64, f64, f64)> = Vec::new();
    let mut target_idx = 0usize;
    for n in n_lo..=n_hi {
        for l in 0..=l_hi.min(n - 1) {
            if !need_opposite_parity && (l as i32 - l0 as i32).rem_euclid(2) != 0 {
                continue;
            }
            let js: Vec<f64> =
                if l == 0 { vec![0.5] } else { vec![l as f64 - 0.5, l as f64 + 0.5] };
            for j in js {
                if mj.abs() <= j + 1.0e-9 && n >= atom.data.n_base(l) {
                    let e_au = atom.energy_au(n, l, j);
                    let nu = z_net / (-2.0 * e_au).max(1.0e-12).sqrt();
                    if n == n0 && l == l0 && (j - j0).abs() < 1.0e-6 {
                        target_idx = basis.len();
                    }
                    basis.push((n, l, j, e_au, nu));
                }
            }
        }
    }

    let dim = basis.len();
    let mut h = DMatrix::<f64>::zeros(dim, dim);
    for (i, &(_, l1, j1, e_au, nu1)) in basis.iter().enumerate() {
        let lin_au = 0.5 * lande_gj(l1, j1) * mj * bf_au;
        h[(i, i)] = (e_au - e0) + lin_au;
        if bf_au.abs() >= 1.0e-15 {
            let ang_d = angular_sin2_theta_me(l1, j1, mj, l1, j1, mj);
            if ang_d.abs() > 1.0e-12 {
                let r2 = radial_e2_rydberg_znet(nu1, l1, nu1, l1, ad, z_net);
                h[(i, i)] += 0.125 * bf_au * bf_au * ang_d * r2;
            }
        }
        for (k, &(_, l2, j2, _, nu2)) in basis.iter().enumerate().skip(i + 1) {
            let mut val = 0.0;
            if ef_au.abs() >= 1.0e-15 && l1.abs_diff(l2) == 1 && (j1 - j2).abs() <= 1.0 + 1.0e-9 {
                let ang = angular_e1_me(l1, j1, mj, l2, j2, mj, 0);
                if ang.abs() > 1.0e-12 {
                    val += ef_au * ang * radial_e1_rydberg_znet(nu1, l1, nu2, l2, ad, z_net);
                }
            }
            if bf_au.abs() >= 1.0e-15 && (l1.abs_diff(l2) == 0 || l1.abs_diff(l2) == 2) {
                let ang = angular_sin2_theta_me(l1, j1, mj, l2, j2, mj);
                if ang.abs() > 1.0e-12 {
                    val += 0.125
                        * bf_au
                        * bf_au
                        * ang
                        * radial_e2_rydberg_znet(nu1, l1, nu2, l2, ad, z_net);
                }
            }
            if val != 0.0 {
                h[(i, k)] = val;
                h[(k, i)] = val;
            }
        }
    }

    let eig = h.symmetric_eigen();
    let mut best_col = 0usize;
    let mut best_ov = -1.0f64;
    for c in 0..dim {
        let ov = eig.eigenvectors[(target_idx, c)].powi(2);
        if ov > best_ov {
            best_ov = ov;
            best_col = c;
        }
    }
    e0 + eig.eigenvalues[best_col]
}
