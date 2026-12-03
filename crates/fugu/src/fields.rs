//! Rydberg atom array external-field and experimental calculators:
//! DC Stark maps, Zeeman + diamagnetic maps, radiative + BBR lifetimes,
//! two-photon excitation Rabi frequencies, and vapor dielectric constants.

use colmat::{Mat, Scale};
use serde::{Deserialize, Serialize};

use crate::alkali::AlkaliAtom;
use crate::angular::{angular_e1_me, angular_sin2_theta_me, ck_j, lande_gj, wigner3j, wigner6j};
use crate::constants::{
    l_letter, omega_au_to_wavelength_nm, wavelength_nm_to_omega_au, A0_M, B_AU_GAUSS, C_AU, C_SI,
    EPS0_SI, E_AU_V_PER_CM, E_CHARGE_SI, G_S, HA_TO_GHZ, HA_TO_HZ, HA_TO_MHZ, H_SI, KB_AU_PER_K,
    MU_B_MHZ_PER_G, POL_AU_TO_MHZ_PER_VCM2, POL_AU_TO_SI, TIME_AU_S,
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

/// Atomic-physics coherence budget for an alkali hyperfine clock qubit
/// `|F_lo = I - 1/2, m_F = 0> <-> |F_up = I + 1/2, m_F = 0>` held in a linearly polarized
/// optical tweezer: Kramers-Heisenberg Rayleigh and Raman photon scattering rates,
/// continuum-complete differential hyperfine light shift `eta`, Breit-Rabi quadratic
/// Zeeman clock sensitivity `beta_Z`, and derived `T1`, thermal `T2*`, and magnetic `T2*`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TweezerCoherenceResult {
    pub species: String,
    pub ground_state: String,
    pub nuclear_spin_i: f64,
    pub hfs_ghz: f64,
    pub wavelength_nm: f64,
    pub trap_depth_mk: f64,
    pub alpha_scalar_au: f64,
    /// Dimensionless differential hyperfine light-shift ratio
    /// `eta = (alpha_{F_up}(omega) - alpha_{F_lo}(omega)) / alpha_0(omega)`.
    pub eta_diff_light_shift: f64,
    /// Differential AC Stark shift `eta * U_0 / h` (`Hz`) at trap center.
    pub diff_light_shift_hz: f64,
    /// Elastic Rayleigh photon scattering rate (`s^-1`) at trap center.
    pub gamma_rayleigh_s_inv: f64,
    /// Total inelastic Raman (spin-flip) photon scattering rate (`s^-1`) at trap center.
    pub gamma_raman_total_s_inv: f64,
    /// Hyperfine-changing (`Delta F != 0`) Raman scattering rate (`s^-1`) out of `|F_up, 0>`.
    pub gamma_raman_hyperfine_s_inv: f64,
    /// Exact Wigner-Eckart branching fraction `P(Delta F != 0)` for a `Delta m_J = +-1` Raman flip out of `|F_up, 0>`.
    pub raman_hyperfine_branching: f64,
    /// Tweezer Raman-limited spin-flip time `1 / gamma_raman_total` (`s`).
    pub t1_raman_total_s: f64,
    /// Tweezer hyperfine-changing `T1 = 1 / gamma_raman_hyperfine` (`s`).
    pub t1_raman_hyperfine_s: f64,
    /// Exact Breit-Rabi quadratic Zeeman clock sensitivity `beta_Z` (`Hz / G^2`),
    /// where `Delta nu_clock(B) = beta_Z * B^2`.
    pub beta_zeeman_hz_per_g2: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub atom_temp_uk: Option<f64>,
    /// Thermal differential-light-shift dephasing time `T2* = 0.97 * hbar / (|eta| * k_B * T_atom)` (`ms`)
    /// (Kuhr et al., PRA 72, 023406 (2005), Eq. 12).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub t2_star_thermal_ms: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub b_field_gauss: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub delta_b_mg: Option<f64>,
    /// Magnetic-field-noise dephasing time `T2* = 1 / (2 pi * 2 * beta_Z * B * delta_B)` (`ms`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub t2_star_zeeman_ms: Option<f64>,
}

/// Laser-cooling parameters for one optical transition (e.g. alkali D2 or D1).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoolingTransition {
    pub label: String,
    pub lower_state: String,
    pub upper_state: String,
    pub wavelength_vac_nm: f64,
    pub frequency_thz: f64,
    pub reduced_e1_ea0: f64,
    pub gamma_mhz: f64,
    pub lifetime_ns: f64,
    pub i_sat_mw_cm2: f64,
    pub v_recoil_mm_s: f64,
    pub t_doppler_uk: f64,
    pub t_recoil_uk: f64,
    pub a_max_km_s2: f64,
}

/// Complete laser-cooling and MOT summary for an alkali isotope.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoolingResult {
    pub species: String,
    pub mass_amu: f64,
    pub nuclear_spin_i: f64,
    pub hfs_ghz: f64,
    pub cycling_transition: String,
    pub transitions: Vec<CoolingTransition>,
}

/// Single magnetic-field point on an exact Breit-Rabi hyperfine Zeeman diagram.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BreitRabiLevel {
    pub f: f64,
    pub mf: f64,
    pub energy_ghz: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BreitRabiPoint {
    pub b_field_gauss: f64,
    pub clock_shift_khz: f64,
    pub clock_df_db_hz_per_g: f64,
    pub levels: Vec<BreitRabiLevel>,
}

/// Exact Breit-Rabi hyperfine Zeeman scan for an alkali `nS1/2` ground manifold.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BreitRabiResult {
    pub species: String,
    pub ground_state: String,
    pub nuclear_spin_i: f64,
    pub hfs_ghz: f64,
    pub points: Vec<BreitRabiPoint>,
}

/// Two-photon ground-state Raman single-qubit gate budget (Ozeri et al., PRA 75, 042329 (2007)).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RamanGateResult {
    pub species: String,
    pub ground_state: String,
    pub wavelength_nm: f64,
    pub detuning_from_d1_ghz: f64,
    pub power_per_beam_mw: f64,
    pub waist_um: f64,
    pub omega_rabi_khz: f64,
    pub pi_pulse_us: f64,
    pub gamma_raman_s_inv: f64,
    pub gamma_rayleigh_s_inv: f64,
    pub scatter_error_per_pi: f64,
    pub raman_error_per_pi: f64,
    pub diff_light_shift_khz: f64,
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
    let mut z_mat = Mat::<f64>::zeros(dim, dim);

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

        let mut h = Scale(ef_au) * &z_mat;
        for (i, &(_, _, _, e_au, _)) in basis.iter().enumerate() {
            h[(i, i)] += e_au - e0;
        }
        let (eig_vals, eig_vecs) = crate::linalg::symmetric_eigen(&h);
        // Follow state with maximum overlap with the bare target state
        let mut best_col = 0usize;
        let mut best_ov = -1.0f64;
        for c in 0..dim {
            let ov = eig_vecs[(target_idx, c)].powi(2);
            if ov > best_ov {
                best_ov = ov;
                best_col = c;
            }
        }
        let shift_au = eig_vals[best_col];
        let v = eig_vecs.col(best_col);
        let zv = &z_mat * v;
        let dip_ea0 = -crate::linalg::dot(v, zv.as_ref());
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
    let mut dia_mat = Mat::<f64>::zeros(dim, dim);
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

        let mut h = Scale(b_au * b_au) * &dia_mat;
        for (i, &(_, l, j, e_au, _)) in basis.iter().enumerate() {
            let lin_au = 0.5 * lande_gj(l, j) * mj * b_au;
            h[(i, i)] += (e_au - e0) + lin_au;
        }
        let (eig_vals, eig_vecs) = crate::linalg::symmetric_eigen(&h);
        let mut best_col = 0usize;
        let mut best_ov = -1.0f64;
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
    let mut h = Mat::<f64>::zeros(dim, dim);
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

    let (eig_vals, eig_vecs) = crate::linalg::symmetric_eigen(&h);
    let mut best_col = 0usize;
    let mut best_ov = -1.0f64;
    for c in 0..dim {
        let ov = eig_vecs[(target_idx, c)].powi(2);
        if ov > best_ov {
            best_ov = ov;
            best_col = c;
        }
    }
    e0 + eig_vals[best_col]
}

/// Exact Wigner-Eckart branching fraction for a `Delta m_J = +-1` Raman spin-flip
/// out of `|F_init, m_F = 0>` into the opposite hyperfine manifold `F_final != F_init`.
fn raman_hyperfine_branching_clock(i_nuc: f64, f_init: f64) -> f64 {
    let j = 0.5_f64;
    let f_lo = (i_nuc - 0.5).max(0.0);
    let f_up = i_nuc + 0.5;
    let mut sum_all = 0.0;
    let mut sum_df = 0.0;
    for &f_fin in &[f_lo, f_up] {
        let phase_and_6j = wigner6j(j, f_fin, i_nuc, f_init, j, 1.0);
        let red_sq = (2.0 * f_fin + 1.0) * (2.0 * f_init + 1.0) * phase_and_6j * phase_and_6j;
        for &q in &[-1.0_f64, 1.0_f64] {
            let mf_fin = q;
            if mf_fin.abs() <= f_fin + 1.0e-9 {
                let tj = wigner3j(f_fin, 1.0, f_init, -mf_fin, q, 0.0);
                let w = red_sq * tj * tj;
                sum_all += w;
                if (f_fin - f_init).abs() > 0.5 {
                    sum_df += w;
                }
            }
        }
    }
    if sum_all > 0.0 {
        sum_df / sum_all
    } else {
        0.0
    }
}

/// Compute optical-tweezer coherence primitives for an alkali hyperfine clock qubit:
/// Kramers-Heisenberg Rayleigh and Raman photon scattering rates, continuum-complete
/// differential hyperfine light shift `eta`, Breit-Rabi quadratic Zeeman sensitivity
/// `beta_Z`, and derived `T1`, thermal `T2*`, and magnetic `T2*`.
pub fn compute_hyperfine_tweezer_coherence(
    atom: &AlkaliAtom,
    wavelength_nm: f64,
    trap_depth_mk: f64,
    atom_temp_uk: Option<f64>,
    b_field_gauss: Option<f64>,
    delta_b_mg: Option<f64>,
) -> anyhow::Result<TweezerCoherenceResult> {
    if wavelength_nm <= 0.0 || !wavelength_nm.is_finite() {
        anyhow::bail!("wavelength_nm must be positive and finite (got {wavelength_nm})");
    }
    if trap_depth_mk < 0.0 || !trap_depth_mk.is_finite() {
        anyhow::bail!("trap_depth_mk must be non-negative and finite (got {trap_depth_mk})");
    }
    let i_nuc = atom.data.nuclear_spin_i.value;
    let hfs_ghz = atom.data.ground_hfs_ghz.as_ref().map(|v| v.value).unwrap_or(0.0);
    if i_nuc <= 0.0 || hfs_ghz <= 0.0 {
        anyhow::bail!(
            "species {} has no ground-state hyperfine clock transition (I={}, hfs={} GHz)",
            atom.data.species,
            i_nuc,
            hfs_ghz
        );
    }

    let n_s = atom.data.n_base(0);
    let n_p = atom.data.n_base(1);
    let omega_au = wavelength_nm_to_omega_au(wavelength_nm);

    // Continuum-complete dynamic scalar polarizability for F_lo and F_up clock states
    let f_lo = i_nuc - 0.5;
    let f_up = i_nuc + 0.5;
    let (alpha_0, _) = atom.ground_dynamic_pol_au(omega_au, 0.0);
    if alpha_0.abs() < 1.0e-12 {
        anyhow::bail!(
            "ground-state polarizability vanishes near tune-out wavelength {wavelength_nm} nm"
        );
    }
    let de_lo = atom.ground_hfs_shift_au(Some(f_lo));
    let de_up = atom.ground_hfs_shift_au(Some(f_up));
    let (alpha_lo, _) = atom.ground_dynamic_pol_au(omega_au, de_lo);
    let (alpha_up, _) = atom.ground_dynamic_pol_au(omega_au, de_up);
    let eta = (alpha_up - alpha_lo) / alpha_0;

    // Trap depth U_0 in Hartree and Hz
    let u0_au = (trap_depth_mk * 1.0e-3) * KB_AU_PER_K;
    let u0_hz = u0_au * HA_TO_HZ;
    let diff_light_shift_hz = eta * u0_hz;

    // Exact Kramers-Heisenberg Rayleigh and Raman scattering rates at trap center
    let e_s = atom.energy_au(n_s, 0, 0.5);
    let w_d1 = atom.energy_au(n_p, 1, 0.5) - e_s;
    let w_d2 = atom.energy_au(n_p, 1, 1.5) - e_s;
    let d1 = atom.reduced_e1(n_s, 0, 0.5, n_p, 1, 0.5);
    let d2 = atom.reduced_e1(n_s, 0, 0.5, n_p, 1, 1.5);

    // Antisymmetric vector Raman amplitude (includes exact counter-rotating term with '-' sign)
    let a_ram = (2.0_f64.sqrt() / 12.0)
        * d2
        * d2
        * (1.0 / (w_d2 - omega_au) - 1.0 / (w_d2 + omega_au))
        - (2.0_f64.sqrt() / 6.0) * d1 * d1 * (1.0 / (w_d1 - omega_au) - 1.0 / (w_d1 + omega_au));

    let prefactor_s_inv =
        (4.0 * omega_au.powi(3) / (3.0 * C_AU.powi(3))) * (u0_au / alpha_0.abs()) / TIME_AU_S;
    let gamma_rayleigh_s_inv = prefactor_s_inv * alpha_0 * alpha_0;
    let gamma_raman_total_s_inv = prefactor_s_inv * a_ram * a_ram;
    let branching = raman_hyperfine_branching_clock(i_nuc, f_up);
    let gamma_raman_hyperfine_s_inv = gamma_raman_total_s_inv * branching;

    let t1_raman_total_s =
        if gamma_raman_total_s_inv > 0.0 { 1.0 / gamma_raman_total_s_inv } else { f64::INFINITY };
    let t1_raman_hyperfine_s = if gamma_raman_hyperfine_s_inv > 0.0 {
        1.0 / gamma_raman_hyperfine_s_inv
    } else {
        f64::INFINITY
    };

    // Exact Breit-Rabi quadratic Zeeman sensitivity beta_Z (Hz / G^2)
    // Delta nu(B) = [(g_J * mu_B / h)^2 / (2 * hfs)] * B^2
    let hfs_hz = hfs_ghz * 1.0e9;
    let mu_b_hz_per_g = MU_B_MHZ_PER_G * 1.0e6;
    let beta_zeeman_hz_per_g2 = (G_S * mu_b_hz_per_g).powi(2) / (2.0 * hfs_hz);

    // Optional thermal differential-light-shift dephasing T2* (Kuhr et al., PRA 72, 023406 (2005), Eq. 12)
    let t2_star_thermal_ms = atom_temp_uk.and_then(|t_uk| {
        if t_uk > 0.0 && eta.abs() > 0.0 {
            let kt_hz = (t_uk * 1.0e-6) * KB_AU_PER_K * HA_TO_HZ;
            let t2_s = 0.97 / (2.0 * std::f64::consts::PI * eta.abs() * kt_hz);
            Some(t2_s * 1.0e3)
        } else {
            None
        }
    });

    // Optional quadratic Zeeman magnetic-noise dephasing T2* = 1 / (2 pi * 2 * beta_Z * B * dB)
    let t2_star_zeeman_ms = match (b_field_gauss, delta_b_mg) {
        (Some(b_g), Some(db_mg)) if b_g > 0.0 && db_mg > 0.0 => {
            let dnu_hz = 2.0 * beta_zeeman_hz_per_g2 * b_g * (db_mg * 1.0e-3);
            Some(1.0e3 / (2.0 * std::f64::consts::PI * dnu_hz))
        }
        _ => None,
    };

    Ok(TweezerCoherenceResult {
        species: atom.data.species.clone(),
        ground_state: format!("{}S1/2", n_s),
        nuclear_spin_i: i_nuc,
        hfs_ghz,
        wavelength_nm,
        trap_depth_mk,
        alpha_scalar_au: alpha_0,
        eta_diff_light_shift: eta,
        diff_light_shift_hz,
        gamma_rayleigh_s_inv,
        gamma_raman_total_s_inv,
        gamma_raman_hyperfine_s_inv,
        raman_hyperfine_branching: branching,
        t1_raman_total_s,
        t1_raman_hyperfine_s,
        beta_zeeman_hz_per_g2,
        atom_temp_uk,
        t2_star_thermal_ms,
        b_field_gauss,
        delta_b_mg,
        t2_star_zeeman_ms,
    })
}

/// Compute laser-cooling and MOT parameters (`lambda`, `Gamma/2pi`, `I_sat`, `v_rec`,
/// `T_D`, `T_r`, `a_max`) for an alkali atom's `D2` (`nS1/2 -> nP3/2`) and `D1` (`nS1/2 -> nP1/2`) lines.
pub fn compute_cooling_properties(atom: &AlkaliAtom) -> CoolingResult {
    const AMU_KG: f64 = 1.660_539_066_60e-27;
    const KB_SI: f64 = 1.380_649e-23;
    let n_s = atom.data.n_base(0);
    let n_p = atom.data.n_base(1);
    let e_s = atom.energy_au(n_s, 0, 0.5);
    let mass_kg = atom.data.mass_amu.value * AMU_KG;
    let hbar_si = H_SI / (2.0 * std::f64::consts::PI);

    let mut transitions = Vec::with_capacity(2);
    for (label, jp, upper_tag) in
        [("D2", 1.5_f64, format!("{}P3/2", n_p)), ("D1", 0.5_f64, format!("{}P1/2", n_p))]
    {
        let e_p = atom.energy_au(n_p, 1, jp);
        let omega_au = (e_p - e_s).abs();
        let wavelength_vac_nm = omega_au_to_wavelength_nm(omega_au);
        let lambda_m = wavelength_vac_nm * 1.0e-9;
        let frequency_thz = (C_SI / lambda_m) * 1.0e-12;
        let d_red = atom.reduced_e1(n_s, 0, 0.5, n_p, 1, jp).abs();

        // Exact Einstein A = (4 omega^3 / (3 c^3)) * |<J'||d||J>|^2 / (2 J' + 1)
        let gamma_au =
            (4.0 * omega_au.powi(3) / (3.0 * C_AU.powi(3))) * d_red * d_red / (2.0 * jp + 1.0);
        let gamma_s_inv = gamma_au / TIME_AU_S;
        let gamma_mhz = gamma_s_inv / (2.0 * std::f64::consts::PI) * 1.0e-6;
        let lifetime_ns = 1.0e9 / gamma_s_inv;

        // I_sat = pi * h * c * Gamma / (3 * lambda^3) in W/m^2 -> mW/cm^2 (* 0.1)
        let i_sat_w_m2 =
            std::f64::consts::PI * H_SI * C_SI * gamma_s_inv / (3.0 * lambda_m.powi(3));
        let i_sat_mw_cm2 = i_sat_w_m2 * 0.1;

        let v_recoil_m_s = H_SI / (mass_kg * lambda_m);
        let v_recoil_mm_s = v_recoil_m_s * 1.0e3;
        let t_doppler_uk = (hbar_si * gamma_s_inv / (2.0 * KB_SI)) * 1.0e6;
        let t_recoil_uk = (mass_kg * v_recoil_m_s * v_recoil_m_s / KB_SI) * 1.0e6;
        let a_max_km_s2 = (v_recoil_m_s * gamma_s_inv / 2.0) * 1.0e-3;

        transitions.push(CoolingTransition {
            label: label.to_string(),
            lower_state: format!("{}S1/2", n_s),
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

    let i_nuc = atom.data.nuclear_spin_i.value;
    let hfs_ghz = atom.data.ground_hfs_ghz.as_ref().map(|v| v.value).unwrap_or(0.0);
    let cycling_transition = if i_nuc > 0.0 {
        format!("{}S1/2 (F={:.0}) -> {}P3/2 (F'={:.0})", n_s, i_nuc + 0.5, n_p, i_nuc + 1.5)
    } else {
        format!("{}S1/2 -> {}P3/2", n_s, n_p)
    };

    CoolingResult {
        species: atom.data.species.clone(),
        mass_amu: atom.data.mass_amu.value,
        nuclear_spin_i: i_nuc,
        hfs_ghz,
        cycling_transition,
        transitions,
    }
}

/// Exact Breit-Rabi hyperfine Zeeman spectrum for an alkali `nS1/2` ground manifold
/// from `b_min_g` to `b_max_g` (Gauss).
pub fn compute_breit_rabi(
    atom: &AlkaliAtom,
    b_min_g: f64,
    b_max_g: f64,
    steps: usize,
) -> anyhow::Result<BreitRabiResult> {
    if steps == 0 {
        anyhow::bail!("steps must be >= 1");
    }
    let i_nuc = atom.data.nuclear_spin_i.value;
    let hfs_ghz = atom.data.ground_hfs_ghz.as_ref().map(|v| v.value).unwrap_or(0.0);
    if i_nuc <= 0.0 || hfs_ghz <= 0.0 {
        anyhow::bail!("species {} has no ground-state hyperfine manifold", atom.data.species);
    }

    let n_s = atom.data.n_base(0);
    let two_i_p1 = 2.0 * i_nuc + 1.0;
    let mu_b_ghz_per_g = MU_B_MHZ_PER_G * 1.0e-3;
    let f_lo = i_nuc - 0.5;
    let f_up = i_nuc + 0.5;
    let m_max = (f_up.round()) as i32;

    let mut points = Vec::with_capacity(steps);
    for k in 0..steps {
        let b = if steps == 1 {
            b_min_g
        } else {
            b_min_g + (b_max_g - b_min_g) * (k as f64) / ((steps - 1) as f64)
        };
        let x = G_S * mu_b_ghz_per_g * b / hfs_ghz;
        let dx_db = G_S * mu_b_ghz_per_g / hfs_ghz;

        let mut levels = Vec::new();
        for &f in &[f_lo, f_up] {
            let sign = if (f - f_up).abs() < 1.0e-6 { 1.0 } else { -1.0 };
            let m_lim = f.round() as i32;
            for m_int in -m_lim..=m_lim {
                let mf = m_int as f64;
                let e_ghz = if m_int.abs() == m_max && sign > 0.0 {
                    -hfs_ghz / (2.0 * two_i_p1) + 0.5 * hfs_ghz * (1.0 + (2.0 * mf / two_i_p1) * x)
                } else {
                    let rad = (1.0 + (4.0 * mf / two_i_p1) * x + x * x).sqrt();
                    -hfs_ghz / (2.0 * two_i_p1) + 0.5 * sign * hfs_ghz * rad
                };
                levels.push(BreitRabiLevel { f, mf, energy_ghz: e_ghz });
            }
        }

        // Exact clock transition (m_F = 0): nu_clock(B) = hfs * sqrt(1 + x^2)
        let clock_ghz = hfs_ghz * (1.0 + x * x).sqrt();
        let clock_shift_khz = (clock_ghz - hfs_ghz) * 1.0e6;
        let clock_df_db_hz_per_g = hfs_ghz * 1.0e9 * x * dx_db / (1.0 + x * x).sqrt();

        points.push(BreitRabiPoint {
            b_field_gauss: b,
            clock_shift_khz,
            clock_df_db_hz_per_g,
            levels,
        });
    }

    Ok(BreitRabiResult {
        species: atom.data.species.clone(),
        ground_state: format!("{}S1/2", n_s),
        nuclear_spin_i: i_nuc,
        hfs_ghz,
        points,
    })
}

/// Compute a two-photon ground-state Raman single-qubit gate budget on the alkali clock transition
/// `|F_lo, 0> <-> |F_up, 0>` with two equal beams of power `power_per_beam_mw` and `1/e^2` waist `waist_um`,
/// detuned by `detuning_from_d1_ghz` (negative = red of D1, positive = blue of D1).
pub fn compute_raman_gate(
    atom: &AlkaliAtom,
    detuning_from_d1_ghz: f64,
    power_per_beam_mw: f64,
    waist_um: f64,
) -> anyhow::Result<RamanGateResult> {
    if power_per_beam_mw <= 0.0 || waist_um <= 0.0 {
        anyhow::bail!("power_per_beam_mw and waist_um must be positive");
    }
    let i_nuc = atom.data.nuclear_spin_i.value;
    let hfs_ghz = atom.data.ground_hfs_ghz.as_ref().map(|v| v.value).unwrap_or(0.0);
    if i_nuc <= 0.0 || hfs_ghz <= 0.0 {
        anyhow::bail!(
            "species {} has no ground-state hyperfine clock transition",
            atom.data.species
        );
    }

    let n_s = atom.data.n_base(0);
    let n_p = atom.data.n_base(1);
    let e_s = atom.energy_au(n_s, 0, 0.5);
    let w_d1 = atom.energy_au(n_p, 1, 0.5) - e_s;
    let w_d2 = atom.energy_au(n_p, 1, 1.5) - e_s;
    let omega_au = w_d1 + detuning_from_d1_ghz / HA_TO_GHZ;
    if omega_au <= 0.0 {
        anyhow::bail!("detuning {detuning_from_d1_ghz} GHz yields non-positive optical frequency");
    }
    let wavelength_nm = omega_au_to_wavelength_nm(omega_au);

    // Peak intensity per beam: I = 2 P / (pi w0^2) in W/m^2, total intensity 2*I for two beams
    let p_w = power_per_beam_mw * 1.0e-3;
    let w0_m = waist_um * 1.0e-6;
    let intensity_one_w_m2 = 2.0 * p_w / (std::f64::consts::PI * w0_m * w0_m);
    let e0_one_v_m = (2.0 * intensity_one_w_m2 / (EPS0_SI * C_SI)).sqrt();
    let e0_one_au = e0_one_v_m / (E_AU_V_PER_CM * 100.0);

    let d1 = atom.reduced_e1(n_s, 0, 0.5, n_p, 1, 0.5);
    let d2 = atom.reduced_e1(n_s, 0, 0.5, n_p, 1, 1.5);

    // Two-photon Raman Rabi frequency (pi + sigma orthogonal beams, Ozeri PRA 75, 042329):
    // Omega_R = (E_1 E_2 / 4) * |A_Ram(omega)| * sqrt(P_clock_branch)
    // where A_Ram = (sqrt(2)/12) d2^2 (1/(w_D2-w) - 1/(w_D2+w)) - (sqrt(2)/6) d1^2 (1/(w_D1-w) - 1/(w_D1+w))
    let a_ram = (2.0_f64.sqrt() / 12.0)
        * d2
        * d2
        * (1.0 / (w_d2 - omega_au) - 1.0 / (w_d2 + omega_au))
        - (2.0_f64.sqrt() / 6.0) * d1 * d1 * (1.0 / (w_d1 - omega_au) - 1.0 / (w_d1 + omega_au));

    // Exact clock-state transition matrix element factor: for |F_lo,0> <-> |F_up,0> via J_z (sigma+ / sigma- pair):
    // <F_up, 0 | J_z | F_lo, 0> = 1/2 for every nuclear spin I!
    // Hence Omega_R (in a.u., angular) = (E_0^2 / 4) * |a_ram| / sqrt(2)
    let omega_r_au = (0.25 * e0_one_au * e0_one_au) * a_ram.abs() / 2.0_f64.sqrt();
    let omega_r_rad_s = omega_r_au / TIME_AU_S;
    let omega_rabi_khz = omega_r_rad_s / (2.0 * std::f64::consts::PI) * 1.0e-3;
    let pi_pulse_s = std::f64::consts::PI / omega_r_rad_s;
    let pi_pulse_us = pi_pulse_s * 1.0e6;

    // Total scattering from both beams (total E^2 = 2 * E_0^2)
    let (alpha_0, _) = atom.ground_dynamic_pol_au(omega_au, 0.0);
    let pref_s_inv =
        (4.0 * omega_au.powi(3) / (3.0 * C_AU.powi(3))) * (0.5 * e0_one_au * e0_one_au) / TIME_AU_S;
    let gamma_rayleigh_s_inv = pref_s_inv * alpha_0 * alpha_0;
    let gamma_raman_s_inv = pref_s_inv * a_ram * a_ram;
    let scatter_error_per_pi = (gamma_rayleigh_s_inv + gamma_raman_s_inv) * pi_pulse_s;
    let raman_error_per_pi = gamma_raman_s_inv * pi_pulse_s;

    // Differential AC Stark shift across the two clock states from both beams
    let de_lo = atom.ground_hfs_shift_au(Some(i_nuc - 0.5));
    let de_up = atom.ground_hfs_shift_au(Some(i_nuc + 0.5));
    let (alpha_lo, _) = atom.ground_dynamic_pol_au(omega_au, de_lo);
    let (alpha_up, _) = atom.ground_dynamic_pol_au(omega_au, de_up);
    let diff_light_shift_hz = -0.5 * (alpha_up - alpha_lo) * e0_one_au * e0_one_au * HA_TO_HZ;
    let diff_light_shift_khz = diff_light_shift_hz * 1.0e-3;

    Ok(RamanGateResult {
        species: atom.data.species.clone(),
        ground_state: format!("{}S1/2", n_s),
        wavelength_nm,
        detuning_from_d1_ghz,
        power_per_beam_mw,
        waist_um,
        omega_rabi_khz,
        pi_pulse_us,
        gamma_raman_s_inv,
        gamma_rayleigh_s_inv,
        scatter_error_per_pi,
        raman_error_per_pi,
        diff_light_shift_khz,
    })
}

#[cfg(test)]
mod coherence_tests {
    use super::*;
    use crate::atoms::load_atom;

    #[test]
    fn rb87_cooling_breit_rabi_and_raman_gate_match_steck() {
        let rb = AlkaliAtom::new(load_atom("87Rb").unwrap()).unwrap();

        // 1. Cooling parameters vs Steck 87Rb D2 benchmarks
        let cool = compute_cooling_properties(&rb);
        let d2 = &cool.transitions[0];
        assert_eq!(d2.label, "D2");
        assert!((d2.wavelength_vac_nm - 780.241).abs() < 0.05);
        assert!((d2.gamma_mhz - 6.065).abs() < 0.15, "Gamma = {} MHz", d2.gamma_mhz);
        assert!((d2.lifetime_ns - 26.24).abs() < 0.7, "tau = {} ns", d2.lifetime_ns);
        assert!((d2.i_sat_mw_cm2 - 1.669).abs() < 0.05, "I_sat = {}", d2.i_sat_mw_cm2);
        assert!((d2.t_doppler_uk - 145.5).abs() < 4.0, "T_D = {} uK", d2.t_doppler_uk);
        assert!((d2.v_recoil_mm_s - 5.885).abs() < 0.02, "v_rec = {}", d2.v_recoil_mm_s);

        // 2. Breit-Rabi at B = 0 and B = 10 G matches exact quadratic Zeeman 575.15 Hz/G^2
        let br = compute_breit_rabi(&rb, 0.0, 10.0, 3).unwrap();
        assert_eq!(br.points[0].levels.len(), 8); // (2*1.5 + 1)*2 = 8 states
        assert!(br.points[0].clock_shift_khz.abs() < 1e-12);
        // At 10 G, Delta nu ~ 57.5 kHz
        assert!((br.points[2].clock_shift_khz - 57.5).abs() < 0.5);

        // 3. Two-photon Raman gate at -50 GHz from D1 gives MHz-scale Rabi and <1e-3 Raman error
        let rg = compute_raman_gate(&rb, -50.0, 5.0, 20.0).unwrap();
        assert!(rg.omega_rabi_khz > 100.0);
        assert!(rg.raman_error_per_pi > 0.0 && rg.raman_error_per_pi < 1.0e-3);
    }

    #[test]
    fn rb87_and_cs133_tweezer_coherence_matches_benchmarks() {
        let rb = AlkaliAtom::new(load_atom("87Rb").unwrap()).unwrap();
        let res_852 =
            compute_hyperfine_tweezer_coherence(&rb, 852.0, 1.0, Some(20.0), Some(3.0), Some(1.0))
                .unwrap();
        let res_1064 =
            compute_hyperfine_tweezer_coherence(&rb, 1064.0, 1.0, Some(20.0), Some(3.0), Some(1.0))
                .unwrap();

        // Exact NIST Breit-Rabi quadratic Zeeman for 87Rb clock: 575.15 Hz/G^2
        assert!(
            (res_1064.beta_zeeman_hz_per_g2 - 575.15).abs() < 1.0,
            "87Rb beta_Z = {} Hz/G^2",
            res_1064.beta_zeeman_hz_per_g2
        );
        // Far detuning (1064 vs 852 nm) strongly suppresses Raman scattering relative to Rayleigh
        let r852 = res_852.gamma_raman_total_s_inv / res_852.gamma_rayleigh_s_inv;
        let r1064 = res_1064.gamma_raman_total_s_inv / res_1064.gamma_rayleigh_s_inv;
        assert!(
            r1064 < 0.15 * r852,
            "expected strong Raman suppression at 1064 nm: {r1064} vs {r852}"
        );
        // Differential light shift ratio eta is smaller at 1064 nm than 852 nm -> longer thermal T2*
        assert!(res_1064.eta_diff_light_shift.abs() < res_852.eta_diff_light_shift.abs());
        assert!(res_1064.t2_star_thermal_ms.unwrap() > res_852.t2_star_thermal_ms.unwrap());
        // Physical ranges: 87Rb at 1 mK, 1064 nm has T1_raman > 100 s and T2*_thermal ~ few ms at 20 uK
        assert!(res_1064.t1_raman_hyperfine_s > 100.0);
        assert!(
            res_1064.t2_star_thermal_ms.unwrap() > 1.0
                && res_1064.t2_star_thermal_ms.unwrap() < 20.0
        );

        // Negative control: zero trap depth gives identically zero scattering and infinite T1
        let zero = compute_hyperfine_tweezer_coherence(&rb, 1064.0, 0.0, None, None, None).unwrap();
        assert_eq!(zero.gamma_rayleigh_s_inv, 0.0);
        assert_eq!(zero.gamma_raman_total_s_inv, 0.0);
        assert!(zero.t1_raman_total_s.is_infinite());

        // 133Cs Breit-Rabi benchmark: 427.45 Hz/G^2
        let cs = AlkaliAtom::new(load_atom("133Cs").unwrap()).unwrap();
        let res_cs =
            compute_hyperfine_tweezer_coherence(&cs, 1064.0, 1.0, Some(20.0), None, None).unwrap();
        assert!(
            (res_cs.beta_zeeman_hz_per_g2 - 427.45).abs() < 1.0,
            "133Cs beta_Z = {} Hz/G^2",
            res_cs.beta_zeeman_hz_per_g2
        );
    }
}
