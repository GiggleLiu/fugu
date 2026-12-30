//! Rydberg atom array external-field and transition calculators:
//! DC Stark maps, Zeeman + diamagnetic maps, radiative + BBR lifetimes,
//! single-photon drives, cooling properties, Breit-Rabi diagrams, and vapor dielectric constants.

use colmat::{Mat, Scale};
use serde::{Deserialize, Serialize};

use crate::angular::{angular_e1_me, angular_sin2_theta_me, ck_j, lande_gj, wigner3j};
use crate::constants::{
    l_letter, omega_au_to_wavelength_nm, A0_M, B_AU_GAUSS, C_AU, C_SI, EPS0_SI, E_AU_V_PER_CM,
    E_CHARGE_SI, G_S, HA_TO_GHZ, HA_TO_MHZ, H_SI, KB_AU_PER_K, MU_B_MHZ_PER_G,
    POL_AU_TO_MHZ_PER_VCM2, POL_AU_TO_SI, TIME_AU_S,
};
use crate::numerov::{bound_free_radial_dipole_sq, radial_e1_rydberg_znet, radial_e2_rydberg_znet};
use crate::{alkali::AlkaliAtom, Method};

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
    #[serde(default, rename = "method")]
    pub methods: Vec<Method>,
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub field_methods: std::collections::BTreeMap<String, Vec<Method>>,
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
    #[serde(default, rename = "method")]
    pub methods: Vec<Method>,
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub field_methods: std::collections::BTreeMap<String, Vec<Method>>,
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
    #[serde(skip)]
    pub energy_methods: Vec<Method>,
    #[serde(skip)]
    pub matrix_method: Option<Method>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub e1_source: Option<crate::divalent::E1Source>,
    pub final_state: String,
    pub frequency_ghz: f64,
    pub rate_s_inv: f64,
    pub kind: String,
}

/// Radiative and finite-temperature blackbody-radiation lifetime budget.
///
/// By convention, `tau_total_us = 1e6 / (rate_radiative_s_inv + rate_bbr_s_inv)` reports the
/// bound-bound lifetime (spontaneous E1/E2/M1 + BBR bound-bound transitions), while
/// `tau_total_with_pi_us = 1e6 / (rate_radiative_s_inv + rate_bbr_s_inv + rate_bbr_pi_s_inv)`
/// additionally includes direct bound-free BBR photoionization (`rate_bbr_pi_s_inv`).
/// Both PI fields are `None` (JSON null) when that channel is unmodeled at finite
/// temperature. At zero kelvin there are no thermal photons, so its rate is zero.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LifetimeResult {
    #[serde(skip)]
    pub initial_energy_methods: Vec<Method>,
    #[serde(skip)]
    pub pi_methods: Vec<Method>,
    pub species: String,
    pub state: String,
    pub temperature_k: f64,
    pub tau_radiative_us: f64,
    pub tau_bbr_us: f64,
    /// Bound-bound total lifetime (`us`): `1e6 / (rate_radiative_s_inv + rate_bbr_s_inv)`.
    /// Does not include bound-free BBR photoionization (see `tau_total_with_pi_us`).
    pub tau_total_us: f64,
    pub rate_radiative_s_inv: f64,
    pub rate_bbr_s_inv: f64,
    /// Direct blackbody-radiation bound-free photoionization rate `Gamma_PI` (`s^-1`)
    /// integrated over the energy-normalized quantum-defect-shifted continuum.
    #[serde(default)]
    pub rate_bbr_pi_s_inv: Option<f64>,
    /// Total lifetime (`us`) including spontaneous decay, BBR bound-bound transitions,
    /// and direct BBR bound-free photoionization: `1e6 / (rate_radiative + rate_bbr + rate_bbr_pi)`.
    #[serde(default)]
    pub tau_total_with_pi_us: Option<f64>,
    /// All modeled bound-bound decay and excitation channels, sorted by decreasing rate.
    pub top_channels: Vec<DecayChannel>,
}

impl LifetimeResult {
    /// Collect the dependencies for the selected rate budget, with all energies first.
    /// An unavailable budget has no method attribution.
    pub fn rate_methods(
        &self,
        radiative: bool,
        blackbody: bool,
        photoionization: bool,
    ) -> Vec<Method> {
        if photoionization && self.rate_bbr_pi_s_inv.is_none() {
            return Vec::new();
        }
        let mut methods = self.initial_energy_methods.clone();
        let mut matrix_methods = Vec::new();
        for channel in &self.top_channels {
            let spontaneous = channel.kind.starts_with("spontaneous");
            if (spontaneous && radiative) || (!spontaneous && blackbody) {
                Method::extend(&mut methods, channel.energy_methods.iter().copied());
                Method::extend(&mut matrix_methods, channel.matrix_method);
            }
        }
        if photoionization && self.rate_bbr_pi_s_inv.is_some_and(|rate| rate > 0.0) {
            Method::extend(&mut matrix_methods, self.pi_methods.iter().copied());
        }
        Method::extend(&mut methods, matrix_methods);
        methods
    }
}

/// Reject a zero radiative rate when there should be a decay budget for the requested state.
pub fn require_modeled_decay(rate_radiative_s_inv: f64, is_ground: bool) -> anyhow::Result<()> {
    anyhow::ensure!(
        is_ground || rate_radiative_s_inv != 0.0,
        "no decay channel in the model for this state"
    );
    Ok(())
}

/// Vapor dielectric constant and refractive index from Clausius-Mossotti.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DielectricEstimate {
    pub number_density_m3: f64,
    pub epsilon_r: f64,
    pub n_minus_1: f64,
}

/// Laser-cooling parameters for one optical transition (e.g. alkali D2 or D1).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoolingTransition {
    #[serde(default, rename = "method")]
    pub methods: Vec<Method>,
    #[serde(default)]
    pub field_methods: std::collections::BTreeMap<String, Vec<Method>>,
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
    #[serde(default, rename = "method")]
    pub methods: Vec<Method>,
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
    #[serde(default, rename = "method")]
    pub methods: Vec<Method>,
    pub species: String,
    pub ground_state: String,
    pub nuclear_spin_i: f64,
    pub hfs_ghz: f64,
    pub points: Vec<BreitRabiPoint>,
}

/// Single-photon E1 (optical or microwave) or E2 transition and drive calculation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SinglePhotonDriveResult {
    #[serde(skip)]
    pub energy_methods: Vec<Method>,
    #[serde(skip)]
    pub matrix_methods: Vec<Method>,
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
    let delta_eps = 3.0 * x / (1.0 - x);
    let eps_r = 1.0 + delta_eps;
    // Use `delta_eps / (sqrt(eps_r) + 1)` to avoid catastrophic cancellation at dilute densities.
    let n_minus_1 = if eps_r >= 0.0 { delta_eps / (eps_r.sqrt() + 1.0) } else { -1.0 };
    DielectricEstimate { number_density_m3, epsilon_r: eps_r, n_minus_1 }
}

/// Propagate absolute scalar polarizability uncertainty `alpha_au_unc` (`a0^3`) onto the
/// Clausius-Mossotti refractive index `n = sqrt((1 + 2x)/(1 - x))` via its exact analytic
/// local derivative `|dn / d(alpha_au)| * alpha_au_unc`, avoiding dilute-density cancellation.
pub fn clausius_mossotti_dn_unc(alpha_au: f64, alpha_au_unc: f64, number_density_m3: f64) -> f64 {
    let dx_dalpha = number_density_m3 * POL_AU_TO_SI / (3.0 * EPS0_SI);
    let x = alpha_au * dx_dalpha;
    let eps_r = (1.0 + 2.0 * x) / (1.0 - x);
    if !eps_r.is_finite() || eps_r <= 0.0 {
        return f64::NAN;
    }
    let dn_dalpha = (1.5 / (eps_r.sqrt() * (1.0 - x) * (1.0 - x))) * dx_dalpha;
    dn_dalpha.abs() * alpha_au_unc.abs()
}

/// Compute safe `(n_lo, n_hi, l_cap)` bounds for an alkali field basis around `n0 ± dn`.
///
/// Always guarantees `n_lo >= 1` (preventing `n - 1` underflow when `n0 == 0`) and caps the
/// `n_base(l)` pre-scan at `l_hi.min(n_hi.saturating_sub(1))`, the largest accessible orbital
/// angular momentum in the basis window.
fn field_basis_bounds(
    atom: &AlkaliAtom,
    n0: usize,
    dn: usize,
    l_hi: usize,
) -> (usize, usize, usize) {
    let n_hi = n0.saturating_add(dn);
    let l_cap = l_hi.min(n_hi.saturating_sub(1));
    let n_min_basis = (0..=l_cap).map(|l| atom.data.n_base(l)).min().unwrap_or(1).max(1);
    let n_lo = n0.saturating_sub(dn).max(n_min_basis).min(n0).max(1);
    (n_lo, n_hi, l_cap)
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
    let (n_lo, n_hi, l_cap) = field_basis_bounds(atom, n0, dn, l_max);
    let mut basis: Vec<(usize, usize, f64, f64, f64)> = Vec::new(); // (n, l, j, e_au, nu)
    let mut target_idx: Option<usize> = None;
    let mut energy_methods = Vec::new();
    let mut level_methods = Vec::new();

    let z_net = atom.data.z_net_f();
    for n in n_lo..=n_hi {
        for l in 0..=l_cap.min(n - 1) {
            let js: Vec<f64> =
                if l == 0 { vec![0.5] } else { vec![l as f64 - 0.5, l as f64 + 0.5] };
            for j in js {
                let valid_mj = mj.is_finite()
                    && mj.abs() <= j + 1.0e-9
                    && ((j - mj) - (j - mj).round()).abs() < 1.0e-6;
                if valid_mj && n >= atom.data.n_base(l) {
                    let level = atom.level(n, l, j);
                    let e_au = level.energy_au;
                    Method::extend(&mut energy_methods, level.methods.iter().copied());
                    level_methods.push(level.methods);
                    let nu = z_net / (-2.0 * e_au).max(1.0e-12).sqrt();
                    if n == n0 && l == l0 && (j - j0).abs() < 1.0e-6 {
                        target_idx = Some(basis.len());
                    }
                    basis.push((n, l, j, e_au, nu));
                }
            }
        }
    }

    let j2 = (2.0 * j0).round() as i32;
    let Some(target_idx) = target_idx else {
        let n_pts = steps.max(2);
        let points = (0..n_pts)
            .map(|s| {
                let t = (s as f64) / ((n_pts - 1) as f64);
                StarkPoint {
                    e_field_v_cm: e_min_v_cm + t * (e_max_v_cm - e_min_v_cm),
                    energy_shift_mhz: 0.0,
                    overlap_sq: 0.0,
                    induced_dipole_ea0: 0.0,
                }
            })
            .collect();
        return StarkResult {
            methods: vec![Method::CoulombRadial, Method::FieldDiagonalisation],
            field_methods: Default::default(),
            species: atom.data.species.clone(),
            state: format!("{}{}{}/2", n0, l_letter(l0), j2),
            mj,
            basis_size: 0,
            alpha_dc_mhz_per_vcm2: 0.0,
            alpha_dc_au: 0.0,
            points,
        };
    };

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
    let mut alpha_methods = level_methods[target_idx].clone();
    let mut alpha_au = 0.0;
    for (k, level_methods) in level_methods.iter().enumerate() {
        if k == target_idx {
            continue;
        }
        let d = z_mat[(target_idx, k)];
        if d.abs() > 1.0e-12 {
            let de = basis[k].3 - e0;
            if de.abs() > 1.0e-12 {
                Method::extend(&mut alpha_methods, level_methods.iter().copied());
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
    Method::extend(&mut alpha_methods, [Method::CoulombRadial, Method::StarkPerturbation]);
    StarkResult {
        methods: Method::combine(
            &energy_methods,
            &[Method::CoulombRadial, Method::FieldDiagonalisation],
        ),
        field_methods: [
            ("alpha_dc_mhz_per_vcm2".into(), alpha_methods.clone()),
            ("alpha_dc_au".into(), alpha_methods),
        ]
        .into(),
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
    let (n_lo, n_hi, l_cap) =
        field_basis_bounds(atom, n0, dn, l0.saturating_add(4).min(8).max(l0.saturating_add(2)));
    let mut basis: Vec<(usize, usize, f64, f64, f64)> = Vec::new();
    let mut target_idx: Option<usize> = None;
    let mut energy_methods = Vec::new();

    let z_net = atom.data.z_net_f();
    for n in n_lo..=n_hi {
        for l in 0..=l_cap.min(n - 1) {
            if (l as i32 - l0 as i32).rem_euclid(2) != 0 {
                continue; // Same parity only for Zeeman + diamagnetic
            }
            let js: Vec<f64> =
                if l == 0 { vec![0.5] } else { vec![l as f64 - 0.5, l as f64 + 0.5] };
            for j in js {
                let valid_mj = mj.is_finite()
                    && mj.abs() <= j + 1.0e-9
                    && ((j - mj) - (j - mj).round()).abs() < 1.0e-6;
                if valid_mj && n >= atom.data.n_base(l) {
                    let level = atom.level(n, l, j);
                    let e_au = level.energy_au;
                    Method::extend(&mut energy_methods, level.methods);
                    let nu = z_net / (-2.0 * e_au).max(1.0e-12).sqrt();
                    if n == n0 && l == l0 && (j - j0).abs() < 1.0e-6 {
                        target_idx = Some(basis.len());
                    }
                    basis.push((n, l, j, e_au, nu));
                }
            }
        }
    }

    let j2 = (2.0 * j0).round() as i32;
    let Some(target_idx) = target_idx else {
        let gj0 = lande_gj(l0, j0);
        let n_pts = steps.max(2);
        let points = (0..n_pts)
            .map(|s| {
                let t = (s as f64) / ((n_pts - 1) as f64);
                ZeemanPoint {
                    b_field_gauss: b_min_g + t * (b_max_g - b_min_g),
                    linear_shift_mhz: 0.0,
                    diamagnetic_shift_mhz: 0.0,
                    total_shift_mhz: 0.0,
                    overlap_sq: 0.0,
                }
            })
            .collect();
        return ZeemanResult {
            methods: vec![Method::CoulombRadial, Method::FieldDiagonalisation],
            field_methods: [("lande_gj".into(), vec![Method::AngularAlgebra])].into(),
            species: atom.data.species.clone(),
            state: format!("{}{}{}/2", n0, l_letter(l0), j2),
            mj,
            lande_gj: gj0,
            r2_expectation_a02: 0.0,
            basis_size: 0,
            points,
        };
    };

    // Populate every eligible low-n basis state consistently from one EA table so the Zeeman
    // Hamiltonian never depends on which eigenstate is tracked.
    #[cfg(all(feature = "dcb", not(target_arch = "wasm32")))]
    let ea_gj_table = if basis.iter().any(|&(n, l, j, _, _)| {
        j > 0.0 && crate::dcb::ea_properties::is_low_n_ea_state(&atom.data, n, l)
    }) {
        match crate::dcb::ea_properties::ea_gj_table_cached(&atom.data, atom.cache_dir()) {
            Ok(table) => Some(table),
            Err(err) => {
                eprintln!(
                    "warning: EA-EOM-CCSD Lande g_J table unavailable for {} ({err}); using angular algebra",
                    atom.data.species
                );
                None
            }
        }
    } else {
        None
    };

    let mut basis_gj: Vec<(f64, Vec<Method>)> = Vec::with_capacity(basis.len());
    for &(_n, l, j, _, _) in &basis {
        #[cfg(all(feature = "dcb", not(target_arch = "wasm32")))]
        let resolved = if crate::dcb::ea_properties::is_low_n_ea_state(&atom.data, _n, l) {
            ea_gj_table.as_ref().and_then(|t| crate::dcb::ea_properties::lookup_ea_gj(t, l, j))
        } else {
            None
        };
        #[cfg(not(all(feature = "dcb", not(target_arch = "wasm32"))))]
        let resolved: Option<(f64, Vec<Method>)> = None;
        basis_gj.push(resolved.unwrap_or_else(|| (lande_gj(l, j), vec![Method::AngularAlgebra])));
    }
    let (gj0, gj_methods) = basis_gj[target_idx].clone();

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

    let n_pts = steps.max(2);
    let mut points = Vec::with_capacity(n_pts);

    for s in 0..n_pts {
        let t = (s as f64) / ((n_pts - 1) as f64);
        let b_g = b_min_g + t * (b_max_g - b_min_g);
        let b_au = b_g / B_AU_GAUSS;

        let mut h = Scale(b_au * b_au) * &dia_mat;
        for (i, &(_, _, _, e_au, _)) in basis.iter().enumerate() {
            let gj = basis_gj[i].0;
            let lin_au = 0.5 * gj * mj * b_au;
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

    let mut methods =
        Method::combine(&energy_methods, &[Method::CoulombRadial, Method::FieldDiagonalisation]);
    if gj_methods.iter().any(|m| matches!(m, Method::EaEomCcsd | Method::EaCcsdResponse)) {
        Method::extend(&mut methods, gj_methods.iter().copied());
    }
    ZeemanResult {
        methods,
        field_methods: [("lande_gj".into(), gj_methods)].into(),
        species: atom.data.species.clone(),
        state: format!("{}{}{}/2", n0, l_letter(l0), j2),
        mj,
        lande_gj: gj0,
        r2_expectation_a02: r2_exp,
        basis_size: dim,
        points,
    }
}

/// 16-point Gauss-Legendre abscissas on `[-1, 1]` shared by continuum quadrature routines.
pub(crate) const GL16_X: [f64; 16] = [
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

/// 16-point Gauss-Legendre weights on `[-1, 1]` shared by continuum quadrature routines.
pub(crate) const GL16_W: [f64; 16] = [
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
    let lv0 = atom.level(n0, l0, j0);
    let e0 = lv0.energy_au;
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
                let lvp = atom.level(np, lp, jp);
                let ep = lvp.energy_au;
                let omega = (e0 - ep).abs();
                if omega < 1.0e-10 {
                    continue;
                }
                let (d_red, method) = atom.reduced_e1_with_method(n0, l0, j0, np, lp, jp);
                let a_rate = pref_a * omega.powi(3) * d_red * d_red;

                let lbl = format!("{}{}{}/2", np, l_letter(lp), (2.0 * jp).round() as i32);
                if ep < e0 {
                    rate_rad += a_rate;
                    if a_rate > 0.0 {
                        channels.push(DecayChannel {
                            energy_methods: Method::combine(&lv0.methods, &lvp.methods),
                            matrix_method: Some(method),
                            e1_source: None,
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
                                matrix_method: Some(method),
                                e1_source: None,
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

    // Include spontaneous E2 quadrupole and same-(n,l) fine-structure M1 decay channels when
    // E1 decay is forbidden or weak (e.g. metastable 40Ca+ 3D, 88Sr+ 4D, 138Ba+ 5D ion clock states).
    if rate_rad < 100.0 && l0 >= 1 {
        for dl in [-2i32, 0i32, 2i32] {
            let lp_i = l0 as i32 + dl;
            if lp_i < 0 {
                continue;
            }
            let lp = lp_i as usize;
            if l0 + lp < 2 {
                continue;
            }
            let n_min_e2 = atom.data.n_base(lp);
            let n_max_e2 = n0 + 2;
            let js: Vec<f64> =
                if lp == 0 { vec![0.5] } else { vec![lp as f64 - 0.5, lp as f64 + 0.5] };
            for jp in js {
                if (jp - j0).abs() > 2.0 + 1.0e-9 || (jp + j0) < 2.0 - 1.0e-9 {
                    continue;
                }
                if ck_j(l0, j0, lp, jp, 2).abs() < 1.0e-12 {
                    continue;
                }
                for np in n_min_e2..=n_max_e2 {
                    if np == n0 && lp == l0 && (jp - j0).abs() < 1.0e-9 {
                        continue;
                    }
                    let lvp = atom.level(np, lp, jp);
                    let ep = lvp.energy_au;
                    if ep >= e0 - 1.0e-10 {
                        continue;
                    }
                    let a_e2 = atom.einstein_a_e2(n0, l0, j0, np, lp, jp);
                    let (_, method) = atom.reduced_e2_with_method(n0, l0, j0, np, lp, jp);
                    if a_e2 > 0.0 && a_e2.is_finite() {
                        rate_rad += a_e2;
                        let lbl = format!("{}{}{}/2", np, l_letter(lp), (2.0 * jp).round() as i32);
                        channels.push(DecayChannel {
                            energy_methods: Method::combine(&lv0.methods, &lvp.methods),
                            matrix_method: Some(method),
                            e1_source: None,
                            final_state: lbl,
                            frequency_ghz: (e0 - ep) * HA_TO_GHZ,
                            rate_s_inv: a_e2,
                            kind: "spontaneous_e2".to_string(),
                        });
                    }
                }
            }
        }
        // Fine-structure M1 decay (n0, l0, j0 = l0 + 1/2) -> (n0, l0, jp = l0 - 1/2):
        // A_M1 = omega^3 / (3 * c^5 * (2*j0 + 1) * TIME_AU_S) * (g_s - 1)^2 * l*(l+1)/(2l+1)
        if l0 >= 1 && (j0 - (l0 as f64 + 0.5)).abs() < 1.0e-6 {
            let jp = l0 as f64 - 0.5;
            let lvp = atom.level(n0, l0, jp);
            let ep = lvp.energy_au;
            if ep < e0 - 1.0e-10 {
                let omega = e0 - ep;
                let gs_minus_1 = crate::constants::G_S - 1.0;
                let lf = l0 as f64;
                let s_m1 = gs_minus_1 * gs_minus_1 * lf * (lf + 1.0) / (2.0 * lf + 1.0);
                let a_m1 =
                    omega.powi(3) * s_m1 / (3.0 * C_AU.powi(5) * (2.0 * j0 + 1.0) * TIME_AU_S);
                if a_m1 > 0.0 && a_m1.is_finite() {
                    let method = Method::AngularAlgebra;
                    rate_rad += a_m1;
                    let lbl = format!("{}{}{}/2", n0, l_letter(l0), (2.0 * jp).round() as i32);
                    channels.push(DecayChannel {
                        energy_methods: Method::combine(&lv0.methods, &lvp.methods),
                        matrix_method: Some(method),
                        e1_source: None,
                        final_state: lbl,
                        frequency_ghz: omega * HA_TO_GHZ,
                        rate_s_inv: a_m1,
                        kind: "spontaneous_m1".to_string(),
                    });
                }
            }
        }
    }

    channels.sort_by(|a, b| b.rate_s_inv.total_cmp(&a.rate_s_inv));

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
        pi_methods: vec![Method::BoundFreeNumerov],
        initial_energy_methods: lv0.methods,
        species: atom.data.species.clone(),
        state: format!("{}{}{}/2", n0, l_letter(l0), j2),
        temperature_k,
        tau_radiative_us: tau_rad_us,
        tau_bbr_us,
        tau_total_us: tau_tot_us,
        rate_radiative_s_inv: rate_rad,
        rate_bbr_s_inv: rate_bbr,
        rate_bbr_pi_s_inv: Some(rate_bbr_pi),
        tau_total_with_pi_us: Some(tau_tot_pi_us),
        top_channels: channels,
    }
}

/// Radial integrals using effective quantum numbers also depend on the level energies.
pub(crate) fn radial_methods(energies: &[Method], radial: Method) -> Vec<Method> {
    if matches!(radial, Method::CoulombRadial | Method::MatchedRadial) {
        Method::combine(energies, &[radial])
    } else {
        vec![radial]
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
    let lv1 = atom.level(n1, l1, j1);
    let lv2 = atom.level(n2, l2, j2);
    let energy_methods = Method::combine(&lv1.methods, &lv2.methods);
    drive_at_energies(
        atom,
        s1,
        s2,
        multipole,
        e_field_v_m,
        (lv1.energy_au, lv2.energy_au),
        energy_methods,
    )
}

/// Electronic spectroscopy of one-electron atoms and ions. The point-Dirac
/// energies include reduced mass. Radial matrix elements retain the original
/// nonrelativistic basis, as do continuum and response calculations.
pub fn point_dirac_drive(
    atom: &AlkaliAtom,
    lower: &crate::StateSpec,
    upper: &crate::StateSpec,
    multipole: &str,
    e_field_v_m: Option<f64>,
) -> anyhow::Result<SinglePhotonDriveResult> {
    hydrogen_drive(
        atom,
        lower,
        upper,
        multipole,
        e_field_v_m,
        crate::alkali::HydrogenSpectrum::PointDirac,
    )
}

/// Drive with a common one-electron electronic model for both endpoints.
pub fn hydrogen_drive(
    atom: &AlkaliAtom,
    lower: &crate::StateSpec,
    upper: &crate::StateSpec,
    multipole: &str,
    e_field_v_m: Option<f64>,
    spectrum: crate::alkali::HydrogenSpectrum,
) -> anyhow::Result<SinglePhotonDriveResult> {
    let energy = |state| {
        spectrum.binding_cm(&atom.data, state).map(|binding| -binding / crate::constants::HA_TO_CM)
    };
    Ok(drive_at_energies(
        atom,
        (lower.n, lower.l, lower.j),
        (upper.n, upper.l, upper.j),
        multipole,
        e_field_v_m,
        (energy(lower)?, energy(upper)?),
        spectrum.methods(),
    ))
}

fn drive_at_energies(
    atom: &AlkaliAtom,
    (n1, l1, j1): (usize, usize, f64),
    (n2, l2, j2): (usize, usize, f64),
    multipole: &str,
    e_field_v_m: Option<f64>,
    (e1, e2): (f64, f64),
    energy_methods: Vec<Method>,
) -> SinglePhotonDriveResult {
    let omega_au = (e2 - e1).abs();
    let freq_ghz = omega_au * HA_TO_GHZ;
    let wl_nm = omega_au_to_wavelength_nm(omega_au);
    let j_upper = if e2 >= e1 { j2 } else { j1 };

    let is_e2 = multipole.eq_ignore_ascii_case("e2");
    let k_rank = if is_e2 { 2usize } else { 1usize };

    let (reduced_me_au, reduced_me_unit, einstein_a_s_inv, matrix_method) = if is_e2 {
        let (q, method) = atom.reduced_e2_with_method(n1, l1, j1, n2, l2, j2);
        let a = crate::alkali::e2_rate(omega_au, j_upper, q);
        (q, "e a0^2".to_string(), a, method)
    } else {
        let (d, method) = atom.reduced_e1_with_method(n1, l1, j1, n2, l2, j2);
        let pref_a = 4.0 / (3.0 * C_AU.powi(3) * (2.0 * j_upper + 1.0) * TIME_AU_S);
        let a = pref_a * omega_au.powi(3) * d * d;
        (d, "e a0".to_string(), a, method)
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
    let matrix_methods = radial_methods(&energy_methods, matrix_method);
    SinglePhotonDriveResult {
        energy_methods,
        matrix_methods,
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

/// Precomputed zero-magnetic-field single-atom Stark Hamiltonian `(H_0, D_z)` for fast
/// repeated electric-field sweeps (e.g., Förster resonance root-finding) without rebuilding
/// Numerov radial dipole matrix elements at every field step.
#[derive(Debug, Clone)]
pub struct SingleAtomStarkModel {
    e0: f64,
    target_idx: Option<usize>,
    diag_e0: Vec<f64>,
    dipole_couplings: Vec<(usize, usize, f64)>,
}

impl SingleAtomStarkModel {
    /// Construct the single-atom Stark basis and unit-field dipole matrix for `(n0, l0, j0, mj)`.
    pub fn new(
        atom: &AlkaliAtom,
        n0: usize,
        l0: usize,
        j0: f64,
        mj: f64,
        dn: usize,
        l_max: usize,
    ) -> Self {
        let e0 = atom.energy_au(n0, l0, j0);
        let ad = atom.data.alpha_d_core_au.value;
        let (n_lo, n_hi, l_cap) = field_basis_bounds(atom, n0, dn, l_max);
        let z_net = atom.data.z_net_f();

        let mut basis: Vec<(usize, usize, f64, f64, f64)> = Vec::new();
        let mut target_idx: Option<usize> = None;
        for n in n_lo..=n_hi {
            for l in 0..=l_cap.min(n - 1) {
                let js: &[f64] = if l == 0 { &[0.5] } else { &[l as f64 - 0.5, l as f64 + 0.5] };
                for &j in js {
                    let valid_mj = mj.is_finite()
                        && mj.abs() <= j + 1.0e-9
                        && ((j - mj) - (j - mj).round()).abs() < 1.0e-6;
                    if valid_mj && n >= atom.data.n_base(l) {
                        let e_au = atom.energy_au(n, l, j);
                        let nu = z_net / (-2.0 * e_au).max(1.0e-12).sqrt();
                        if n == n0 && l == l0 && (j - j0).abs() < 1.0e-6 {
                            target_idx = Some(basis.len());
                        }
                        basis.push((n, l, j, e_au, nu));
                    }
                }
            }
        }

        let diag_e0: Vec<f64> = basis.iter().map(|&(_, _, _, e_au, _)| e_au - e0).collect();
        let mut dipole_couplings = Vec::new();
        if target_idx.is_some() {
            for (i, &(_, l1, j1, _, nu1)) in basis.iter().enumerate() {
                for (k, &(_, l2, j2, _, nu2)) in basis.iter().enumerate().skip(i + 1) {
                    if l1.abs_diff(l2) == 1 && (j1 - j2).abs() <= 1.0 + 1.0e-9 {
                        let ang = angular_e1_me(l1, j1, mj, l2, j2, mj, 0);
                        if ang.abs() > 1.0e-12 {
                            let d = ang * radial_e1_rydberg_znet(nu1, l1, nu2, l2, ad, z_net);
                            if d != 0.0 {
                                dipole_couplings.push((i, k, d));
                            }
                        }
                    }
                }
            }
        }

        Self { e0, target_idx, diag_e0, dipole_couplings }
    }

    /// Return whether the requested `(n0, l0, j0, mj)` state is present in the valence Stark basis.
    pub fn has_target(&self) -> bool {
        self.target_idx.is_some()
    }

    /// Evaluate the exact dressed eigenenergy `E(E_z)` in atomic units.
    pub fn energy_au(&self, e_field_v_cm: f64) -> f64 {
        let Some(target_idx) = self.target_idx else {
            return self.e0;
        };
        if e_field_v_cm.abs() < 1.0e-12 {
            return self.e0;
        }
        let ef_au = e_field_v_cm / E_AU_V_PER_CM;
        let dim = self.diag_e0.len();
        let mut h = Mat::<f64>::zeros(dim, dim);
        for (i, &diag) in self.diag_e0.iter().enumerate() {
            h[(i, i)] = diag;
        }
        if ef_au.abs() >= 1.0e-15 {
            for &(i, k, d) in &self.dipole_couplings {
                let val = ef_au * d;
                h[(i, k)] = val;
                h[(k, i)] = val;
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
        self.e0 + eig_vals[best_col]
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
    if b_field_gauss.abs() < 1.0e-12 {
        return SingleAtomStarkModel::new(atom, n0, l0, j0, mj, dn, l_max).energy_au(e_field_v_cm);
    }

    let ef_au = e_field_v_cm / E_AU_V_PER_CM;
    let bf_au = b_field_gauss / B_AU_GAUSS;
    let ad = atom.data.alpha_d_core_au.value;
    let (n_lo, n_hi, l_cap) = field_basis_bounds(atom, n0, dn, l_max);
    let need_opposite_parity = ef_au.abs() >= 1.0e-15;

    let z_net = atom.data.z_net_f();
    let mut basis: Vec<(usize, usize, f64, f64, f64)> = Vec::new();
    let mut target_idx: Option<usize> = None;
    for n in n_lo..=n_hi {
        for l in 0..=l_cap.min(n - 1) {
            if !need_opposite_parity && (l as i32 - l0 as i32).rem_euclid(2) != 0 {
                continue;
            }
            let js: Vec<f64> =
                if l == 0 { vec![0.5] } else { vec![l as f64 - 0.5, l as f64 + 0.5] };
            for j in js {
                let valid_mj = mj.is_finite()
                    && mj.abs() <= j + 1.0e-9
                    && ((j - mj) - (j - mj).round()).abs() < 1.0e-6;
                if valid_mj && n >= atom.data.n_base(l) {
                    let e_au = atom.energy_au(n, l, j);
                    let nu = z_net / (-2.0 * e_au).max(1.0e-12).sqrt();
                    if n == n0 && l == l0 && (j - j0).abs() < 1.0e-6 {
                        target_idx = Some(basis.len());
                    }
                    basis.push((n, l, j, e_au, nu));
                }
            }
        }
    }
    let Some(target_idx) = target_idx else {
        return e0;
    };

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

pub(crate) fn cooling_field_methods(
    energy: &[Method],
    matrix: Vec<Method>,
) -> std::collections::BTreeMap<String, Vec<Method>> {
    let recoil = Method::combine(energy, &[Method::StoredCatalog]);
    [
        ("frequency_thz".into(), energy.to_vec()),
        ("wavelength_vac_nm".into(), energy.to_vec()),
        ("reduced_e1_ea0".into(), matrix),
        ("v_recoil_mm_s".into(), recoil.clone()),
        ("t_recoil_uk".into(), recoil),
    ]
    .into()
}

/// Compute laser-cooling and MOT parameters (`lambda`, `Gamma/2pi`, `I_sat`, `v_rec`,
/// `T_D`, `T_r`, `a_max`) for an alkali atom's `D2` (`nS1/2 -> nP3/2`) and `D1` (`nS1/2 -> nP1/2`) lines.
pub fn compute_cooling_properties(atom: &AlkaliAtom) -> CoolingResult {
    const AMU_KG: f64 = 1.660_539_066_60e-27;
    const KB_SI: f64 = 1.380_649e-23;
    let n_s = atom.data.n_base(0);
    let n_p = atom.data.n_base(1);
    let ground = atom.level(n_s, 0, 0.5);
    let e_s = ground.energy_au;
    let mass_kg = atom.data.mass_amu.value * AMU_KG;
    let hbar_si = H_SI / (2.0 * std::f64::consts::PI);

    let mut transitions = Vec::with_capacity(2);
    for (label, jp, upper_tag) in
        [("D2", 1.5_f64, format!("{}P3/2", n_p)), ("D1", 0.5_f64, format!("{}P1/2", n_p))]
    {
        let excited = atom.level(n_p, 1, jp);
        let e_p = excited.energy_au;
        let omega_au = (e_p - e_s).abs();
        let wavelength_vac_nm = omega_au_to_wavelength_nm(omega_au);
        let lambda_m = wavelength_vac_nm * 1.0e-9;
        let frequency_thz = (C_SI / lambda_m) * 1.0e-12;
        let (d_red, method) = atom.reduced_e1_with_method(n_s, 0, 0.5, n_p, 1, jp);
        let d_red = d_red.abs();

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

        let energy = Method::combine(&ground.methods, &excited.methods);
        let matrix = radial_methods(&energy, method);
        transitions.push(CoolingTransition {
            methods: Method::combine(&energy, &matrix),
            field_methods: cooling_field_methods(&energy, matrix),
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
        methods: vec![Method::StoredCatalog],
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
        methods: vec![Method::StoredCatalog, Method::BreitRabi],
        species: atom.data.species.clone(),
        ground_state: format!("{}S1/2", n_s),
        nuclear_spin_i: i_nuc,
        hfs_ghz,
        points,
    })
}

#[cfg(test)]
#[path = "unit_tests/fields.rs"]
mod tests;
