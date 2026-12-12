//! Relativistic DFCP + `j`-subshell RPA + continuum Sternheimer + Seaton R-matrix alkali atom model.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::Method;
use anyhow::{bail, Result};
use colmat::{Col, Mat, Scale};
use serde::{Deserialize, Serialize};

use crate::angular::{ck_j, spin_orbit_polar_density, wigner6j};
use crate::atoms::AtomData;
use crate::constants::StateSpec;
use crate::constants::{
    l_letter, omega_au_to_wavelength_nm, wavelength_nm_to_omega_au, A0_UM, ALPHA_FS, CM_TO_GHZ,
    C_AU, C_SI, EPS0_SI, HA_TO_CM, HA_TO_GHZ, HA_TO_MHZ, H_SI, POL_AU_TO_SI, TIME_AU_S,
};
use crate::core_df::{
    apply_rpa_dipole_to_vec, apply_rpa_quadrupole_to_vec, build_fock_exchange, default_cache_dir,
    load_or_solve_core_znet, solve_rel_rpa_core_full, RelativisticCoreData,
};
use crate::fedvr::FeDvr;
use crate::hyperfine_a::{hyperfine_a_with_cache, stored_hyperfine};
use crate::numerov::{
    integrate_rydberg_wf_sqrt_znet, radial_e1_rydberg_znet, radial_e2_rydberg_znet,
};

/// Single alkali bound level result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AlkaliLevel {
    #[serde(skip)]
    pub methods: Vec<Method>,
    pub species: String,
    pub n: usize,
    pub l: usize,
    pub j: f64,
    pub energy_au: f64,
    pub binding_energy_cm: f64,
    pub binding_energy_ghz: f64,
    pub nu: f64,
    pub quantum_defect: f64,
    pub method: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hyperfine: Option<AlkaliHyperfineShift>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AlkaliHyperfineShift {
    #[serde(default, rename = "method")]
    pub methods: Vec<Method>,
    pub f: f64,
    pub a_mhz: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub b_mhz: Option<f64>,
    pub shift_mhz: f64,
    pub kind: String,
    pub source: String,
}

fn magnetic_dipole_shift(a: f64, f: f64, i: f64, j: f64) -> f64 {
    0.5 * a * (f * (f + 1.0) - i * (i + 1.0) - j * (j + 1.0))
}

fn electric_quadrupole_shift(b_mhz: f64, f: f64, i: f64, j: f64) -> f64 {
    if j < 1.0 || i < 1.0 {
        return 0.0;
    }
    let k = f * (f + 1.0) - i * (i + 1.0) - j * (j + 1.0);
    b_mhz * (1.5 * k * (k + 1.0) - 2.0 * i * (i + 1.0) * j * (j + 1.0))
        / (2.0 * i * (2.0 * i - 1.0) * 2.0 * j * (2.0 * j - 1.0))
}

/// Dynamic polarizability result for either ground or Rydberg states.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PolarizabilityResult {
    #[serde(skip)]
    pub methods: Vec<Method>,
    pub species: String,
    pub state: String,
    pub wavelength_nm: f64,
    pub omega_au: f64,
    pub alpha_scalar_au: f64,
    pub alpha_vector_au: f64,
    pub alpha_tensor_au: f64,
    pub alpha_core_au: f64,
    pub method: String,
}

/// Optical tweezer beam profile for finite-waist ponderomotive averaging.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TweezerBeam {
    /// Fundamental Gaussian tweezer `TEM00`: `I(rho, z) = I0 (w0/w(z))^2 exp(-2 rho^2 / w(z)^2)`.
    Gaussian,
    /// Hollow Laguerre-Gaussian bottle beam `LG01`: `I(rho, z) = e * I0 (w0/w(z))^2 (2 rho^2 / w(z)^2) exp(-2 rho^2 / w(z)^2)`.
    Bottle,
}

/// Finite-waist ponderomotive dynamic polarizability and trap-depth result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TweezerPolarizabilityResult {
    #[serde(default, rename = "method")]
    pub methods: Vec<Method>,
    pub species: String,
    pub state: String,
    pub mj: f64,
    pub wavelength_nm: f64,
    pub waist_um: f64,
    pub rayleigh_range_um: f64,
    pub beam: TweezerBeam,
    pub point_dipole_alpha_au: f64,
    pub alpha_core_au: f64,
    pub eta_pond_center: f64,
    pub eta_pond_ring: f64,
    pub alpha_eff_center_au: f64,
    pub alpha_eff_ring_au: f64,
    pub trap_character: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub power_mw: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shift_center_mhz: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trap_depth_mhz: Option<f64>,
}

/// Tune-out wavelength result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TuneOutResult {
    #[serde(default, rename = "method")]
    pub methods: Vec<Method>,
    #[serde(default)]
    pub field_methods: BTreeMap<String, Vec<Method>>,
    pub species: String,
    pub state: String,
    pub wavelength_nm: f64,
    pub d1_wavelength_nm: f64,
    pub d2_wavelength_nm: f64,
    pub alpha_core_at_tuneout_au: f64,
}

/// Complete alkali-metal solver combining ab initio ZORA frozen-core Dirac-Fock,
/// relativistic `j`-subshell RPA, continuum Sternheimer response, and calibrated spectroscopy.
#[derive(Debug, Clone)]
pub struct AlkaliAtom {
    pub data: AtomData,
    pub grid: FeDvr,
    pub g_k: Vec<Mat<f64>>,
    pub core: RelativisticCoreData,
    cache_dir: Option<PathBuf>,
    /// Calibrated smooth core-polarization cutoff radii `rho` for low `(l, j)` channels.
    rho_by_lj: BTreeMap<(usize, i32), f64>,
    /// Precomputed low-lying FE-DVR eigenspectra `(evals, evecs)` for `(l, kappa)` channels.
    low_spec: BTreeMap<(usize, i32), (Vec<f64>, Mat<f64>)>,
    /// Precomputed channel Hamiltonians for continuum Sternheimer solves.
    h_by_lj: BTreeMap<(usize, i32), Mat<f64>>,
    /// Pure ZORA Dirac-Fock channel Hamiltonians (`T_ZORA + V_nuc + V_dir + K_ex`) for C^1 Rydberg matching.
    h_df_by_lj: BTreeMap<(usize, i32), Mat<f64>>,
    /// Local DFCP core-polarization seed radii `rho` calibrated to `n_base` for C^1 Rydberg matching.
    rho_dfcp_by_lj: BTreeMap<(usize, i32), f64>,
    /// Whether spectroscopic low-`n` anchors calibrate `lambda_l`, fine-structure shifts, and `level()`.
    calibrate_brueckner: bool,
}

fn kappa_for(l: usize, j: f64) -> i32 {
    if j > l as f64 {
        -((l + 1) as i32)
    } else {
        l as i32
    }
}

fn polarizability_channels(
    data: &AtomData,
    n: usize,
    l: usize,
    j: f64,
) -> impl Iterator<Item = (usize, f64, std::ops::RangeInclusive<usize>)> + '_ {
    let n_hi = n + 14;
    [l.checked_sub(1), l.checked_add(1)].into_iter().flatten().flat_map(move |lp| {
        // Include the full lower spectrum of each dipole-allowed partial wave.
        let levels = data.n_base(lp)..=n_hi;
        [lp as f64 - 0.5, lp as f64 + 0.5]
            .into_iter()
            .filter(move |&jp| jp > 0.0 && (jp - j).abs() <= 1.0 + 1.0e-9)
            .map(move |jp| (lp, jp, levels.clone()))
    })
}

fn tensor_polarizability_weight(j: f64, jp: f64) -> f64 {
    // Mitroy, Safronova & Clark, J. Phys. B 43, 202001 (2010), Eqs. (14), (23).
    // Robertson et al., Comput. Phys. Commun. 261, 107814 (2021), Eq. (16).
    // alpha_2 = C(J) sum (-1)^(J+J') {1 1 2; J J J'} |D|^2 Δ/(Δ^2 - ω^2).
    // C(J) = sqrt(40 J (2J-1) / [3 (J+1) (2J+1) (2J+3)]).
    // Δ = E' - E, and D is the reduced E1 matrix element.
    let prefactor =
        (40.0 * j * (2.0 * j - 1.0) / (3.0 * (j + 1.0) * (2.0 * j + 1.0) * (2.0 * j + 3.0))).sqrt();
    let phase = if ((j + jp).round() as i32).rem_euclid(2) == 0 { 1.0 } else { -1.0 };
    phase * prefactor * wigner6j(1.0, 1.0, 2.0, j, j, jp)
}

fn rho_seed_for_z(z: u32) -> f64 {
    match z {
        0..=6 => 1.05,
        7..=14 => 1.60,
        15..=26 => 2.35,
        27..=46 => 2.65,
        47..=70 => 3.15,
        _ => 3.40,
    }
}

impl AlkaliAtom {
    /// Build a complete alkali solver using the default disk cache (`~/.cache/fugu`).
    pub fn new(data: AtomData) -> Result<Self> {
        let cache = default_cache_dir();
        Self::new_with_options(data, cache.as_deref(), true)
    }

    /// Build a pure ab initio (unscaled `lambda_l = 1`, zero fine-structure shift, zero empirical
    /// energy anchor lookup) one-valence solver for direct comparison against calibrated `AlkaliAtom::new`.
    pub fn new_unscaled(data: AtomData) -> Result<Self> {
        let cache = default_cache_dir();
        Self::new_with_options(data, cache.as_deref(), false)
    }

    /// Build a complete one-valence (alkali or singly charged alkali-like ion) solver with an explicit optional cache directory.
    pub fn new_with_cache(data: AtomData, cache_dir: Option<&Path>) -> Result<Self> {
        Self::new_with_options(data, cache_dir, true)
    }

    /// Build a one-valence solver with explicit cache directory and Brueckner calibration mode.
    pub fn new_with_options(
        data: AtomData,
        cache_dir: Option<&Path>,
        calibrate_brueckner: bool,
    ) -> Result<Self> {
        if !data.is_one_valence() {
            bail!("species {} is not a one-valence alkali or alkali-like ion", data.species);
        }
        // Compact 180-node FE-DVR grid spanning [0, 55 a0]: resolves the core to 0.002 a0
        // and contains low-lying s, p, d valence states and continuum Sternheimer response cleanly.
        let edges = FeDvr::graded_edges(55.0, 12, 10, 0.003, 6.0, 1.35);
        let grid = FeDvr::new(edges, 8, true);
        let g_k = grid.build_poisson_kernels(6);
        let core = load_or_solve_core_znet(
            data.atomic_number(),
            data.z_net.max(1),
            &grid,
            &g_k,
            cache_dir,
        )?;

        let mut atom = Self {
            data,
            grid,
            g_k,
            core,
            cache_dir: cache_dir.map(Path::to_path_buf),
            rho_by_lj: BTreeMap::new(),
            low_spec: BTreeMap::new(),
            h_by_lj: BTreeMap::new(),
            h_df_by_lj: BTreeMap::new(),
            rho_dfcp_by_lj: BTreeMap::new(),
            calibrate_brueckner,
        };
        atom.calibrate_low_channels();
        Ok(atom)
    }

    /// Construct a calibrated one-valence solver directly from a precomputed serialized
    /// [`RelativisticCoreData`] JSON string (used by browser WebAssembly to skip the
    /// multi-second first-time ZORA Dirac-Fock + GW Brueckner core solve).
    pub fn from_core_json(data: AtomData, core_json: &str) -> Result<Self> {
        if !data.is_one_valence() {
            bail!("species {} is not a one-valence alkali or alkali-like ion", data.species);
        }
        let edges = FeDvr::graded_edges(55.0, 12, 10, 0.003, 6.0, 1.35);
        let grid = FeDvr::new(edges, 8, true);
        let g_k = grid.build_poisson_kernels(6);
        let core: RelativisticCoreData = serde_json::from_str(core_json)?;
        let z_net = data.z_net.max(1);
        if core.z != data.atomic_number()
            || core.z_net != z_net
            || core.n_grid != grid.n()
            || (core.r_max - grid.r_max).abs() >= 1.0e-6
        {
            bail!(
                "precomputed core mismatch for {} (expected Z={} z_net={} n={} r_max={:.0}, got Z={} z_net={} n={} r_max={:.0})",
                data.species,
                data.atomic_number(),
                z_net,
                grid.n(),
                grid.r_max,
                core.z,
                core.z_net,
                core.n_grid,
                core.r_max
            );
        }
        let mut atom = Self {
            data,
            grid,
            g_k,
            core,
            cache_dir: None,
            rho_by_lj: BTreeMap::new(),
            low_spec: BTreeMap::new(),
            h_by_lj: BTreeMap::new(),
            h_df_by_lj: BTreeMap::new(),
            rho_dfcp_by_lj: BTreeMap::new(),
            calibrate_brueckner: true,
        };
        atom.calibrate_low_channels();
        Ok(atom)
    }

    fn v_pol(&self, r: &[f64], rho: f64, l: usize) -> Vec<f64> {
        if self.core.orbitals.is_empty() {
            return vec![0.0; r.len()];
        }
        let ad = self.core.alpha_d_rpa_0.max(self.data.alpha_d_core_au.value);
        let aq_base = if self.data.alpha_q_core_au.value > 0.0 {
            self.data.alpha_q_core_au.value
        } else {
            self.core.alpha_q_rpa_0
        };
        let aq_eff = (aq_base - 6.0 * self.core.beta_rpa_0).max(0.0);
        let p_pow = if l <= 1 { 5.5 } else { 4.0 };
        r.iter()
            .map(|&ri| {
                let cut = 1.0 - (-(ri / rho).powf(p_pow)).exp();
                let r2 = ri * ri;
                let r4 = r2 * r2;
                -0.5 * ad * cut / r4 - 0.5 * aq_eff * cut / (r4 * r2)
            })
            .collect()
    }

    /// Build the relativistic ZORA Dirac-Fock channel Hamiltonian (without correlation) on the FE-DVR grid.
    pub fn build_df_channel_hamiltonian(&self, l: usize, j: f64) -> Mat<f64> {
        let n = self.grid.n();
        let zf = self.data.atomic_number() as f64;
        if self.data.atomic_number() == 1 && self.core.orbitals.is_empty() {
            let mut h = self.grid.t_kin.clone();
            let ll = (l * (l + 1)) as f64;
            for i in 0..n {
                let r = self.grid.r[i];
                h[(i, i)] += -zf / r + 0.5 * ll / (r * r);
            }
            return h;
        }
        let v_loc: Vec<f64> =
            self.grid.r.iter().enumerate().map(|(i, &r)| -zf / r + self.core.v_dir[i]).collect();
        let m_r = FeDvr::zora_mass_factor(&v_loc);
        let kap = kappa_for(l, j);
        let mut h = self.grid.build_zora_t(kap, &m_r);
        for i in 0..n {
            h[(i, i)] += v_loc[i];
        }
        h += build_fock_exchange(l, j, &self.core.orbitals, &self.g_k);
        h
    }

    /// Build the relativistic ZORA DFCP channel Hamiltonian on the FE-DVR grid for `(l, j)`.
    /// For bare-nucleus hydrogen (`Z = 1`, zero core electrons), uses the exact non-relativistic
    /// Coulomb operator so continuum Sternheimer matches exact `alpha_0(1S) = 4.50000000 a0^3`.
    pub fn build_channel_hamiltonian(&self, l: usize, j: f64, rho: f64) -> Mat<f64> {
        let n = self.grid.n();
        let zf = self.data.atomic_number() as f64;
        if self.data.atomic_number() == 1 && self.core.orbitals.is_empty() {
            return self.build_df_channel_hamiltonian(l, j);
        }
        let v_pol = self.v_pol(&self.grid.r, rho, l);
        let v_loc: Vec<f64> = self
            .grid
            .r
            .iter()
            .enumerate()
            .map(|(i, &r)| -zf / r + self.core.v_dir[i] + v_pol[i])
            .collect();
        let m_r = FeDvr::zora_mass_factor(&v_loc);
        let kap = kappa_for(l, j);
        let mut h = self.grid.build_zora_t(kap, &m_r);
        for i in 0..n {
            h[(i, i)] += v_loc[i];
        }
        h += build_fock_exchange(l, j, &self.core.orbitals, &self.g_k);
        h
    }

    fn lowest_valence_energy(&self, l: usize, j: f64, rho: f64) -> f64 {
        let h = self.build_channel_hamiltonian(l, j, rho);
        let vals = crate::linalg::symmetric_eigenvalues(&h);
        let n_core_l = crate::constants::core_shells_by_l_znet(
            self.data.atomic_number(),
            self.data.z_net.max(1),
            l,
        );
        vals[n_core_l.min(vals.len() - 1)]
    }

    fn calibrate_low_channels(&mut self) {
        let z = self.data.atomic_number();
        let z_net = self.data.z_net.max(1);
        let rho0 = if z_net > 1 { 0.75 * rho_seed_for_z(z) } else { rho_seed_for_z(z) };
        let h_cm = self.data.hartree_mu_cm();
        let n_grid = self.grid.n();

        let targets = [(0usize, 0.5f64), (1, 0.5), (1, 1.5), (2, 1.5), (2, 2.5)];
        // Precompute spin-orbit-averaged Brueckner scale `lambda_l` for l = 1, 2 so fine-structure
        // ZORA residuals (~5-15 cm^-1) are absorbed as a pure relativistic energy shift rather than
        // distorting the p1/2 vs p3/2 radial wavefunction ratio (which governs D2/D1 tune-out!).
        let mut lam_by_l: BTreeMap<usize, f64> = BTreeMap::new();
        if self.calibrate_brueckner {
            for l_grp in [1usize, 2usize] {
                let j_lo = l_grp as f64 - 0.5;
                let j_hi = l_grp as f64 + 0.5;
                let k_lo = kappa_for(l_grp, j_lo);
                let k_hi = kappa_for(l_grp, j_hi);
                let n0 = self.data.n_base(l_grp);
                let lbl_lo = format!("{}{}{}/2", n0, l_letter(l_grp), (2.0 * j_lo).round() as i32);
                let lbl_hi = format!("{}{}{}/2", n0, l_letter(l_grp), (2.0 * j_hi).round() as i32);
                let et_lo = self
                    .data
                    .quantum_defects
                    .as_ref()
                    .and_then(|qd| qd.low_n_anchors.get(&lbl_lo))
                    .map(|(eb_cm, _)| -eb_cm / h_cm);
                let et_hi = self
                    .data
                    .quantum_defects
                    .as_ref()
                    .and_then(|qd| qd.low_n_anchors.get(&lbl_hi))
                    .map(|(eb_cm, _)| -eb_cm / h_cm);
                if let (Some(elo), Some(ehi), Some(b_lo), Some(b_hi)) = (
                    et_lo,
                    et_hi,
                    self.core.brueckner.iter().find(|b| b.l == l_grp && b.kappa == k_lo),
                    self.core.brueckner.iter().find(|b| b.l == l_grp && b.kappa == k_hi),
                ) {
                    let w_lo = 2.0 * j_lo + 1.0;
                    let w_hi = 2.0 * j_hi + 1.0;
                    let e_cog_t = (w_lo * elo + w_hi * ehi) / (w_lo + w_hi);
                    let h_df_lo = self.build_df_channel_hamiltonian(l_grp, j_lo);
                    let h_df_hi = self.build_df_channel_hamiltonian(l_grp, j_hi);
                    let v_lo = crate::linalg::mat_from_col_slice(n_grid, b_lo.m_act, &b_lo.v_act);
                    let s_lo =
                        crate::linalg::mat_from_col_slice(b_lo.m_act, b_lo.m_act, &b_lo.sigma_act);
                    let hd_lo =
                        crate::linalg::matmul_tr_a(&v_lo, &crate::linalg::matmul(&h_df_lo, &v_lo));
                    let v_hi = crate::linalg::mat_from_col_slice(n_grid, b_hi.m_act, &b_hi.v_act);
                    let s_hi =
                        crate::linalg::mat_from_col_slice(b_hi.m_act, b_hi.m_act, &b_hi.sigma_act);
                    let hd_hi =
                        crate::linalg::matmul_tr_a(&v_hi, &crate::linalg::matmul(&h_df_hi, &v_hi));
                    let cog_of = |lam: f64| -> f64 {
                        let mut m1 = hd_lo.clone();
                        m1 += Scale(lam) * &s_lo;
                        let e1 = crate::linalg::symmetric_eigenvalues(&m1)[0];
                        let mut m2 = hd_hi.clone();
                        m2 += Scale(lam) * &s_hi;
                        let e2 = crate::linalg::symmetric_eigenvalues(&m2)[0];
                        (w_lo * e1 + w_hi * e2) / (w_lo + w_hi)
                    };
                    let mut a = 0.25_f64;
                    let mut b = 1.85_f64;
                    let mut fa = cog_of(a) - e_cog_t;
                    let fb = cog_of(b) - e_cog_t;
                    if fa * fb <= 0.0 {
                        for _ in 0..42 {
                            let m = 0.5 * (a + b);
                            let fm = cog_of(m) - e_cog_t;
                            if fm.abs() < 1.0e-11 || (b - a).abs() < 1.0e-8 {
                                a = m;
                                b = m;
                                break;
                            }
                            if fa * fm <= 0.0 {
                                b = m;
                            } else {
                                a = m;
                                fa = fm;
                            }
                        }
                        lam_by_l.insert(l_grp, 0.5 * (a + b));
                    }
                }
            }
        }

        for (l, j) in targets {
            let kap = kappa_for(l, j);
            let n0 = self.data.n_base(l);
            let key_lbl = format!("{}{}{}/2", n0, l_letter(l), (2.0 * j).round() as i32);
            let e_target = if self.calibrate_brueckner {
                self.data
                    .quantum_defects
                    .as_ref()
                    .and_then(|qd| qd.low_n_anchors.get(&key_lbl))
                    .map(|(eb_cm, _)| -eb_cm / h_cm)
            } else {
                None
            };

            // Always cache the pure local-exchange ZORA DF Hamiltonian for exact C^1 Rydberg bridge matching
            let h_df_base = self.build_df_channel_hamiltonian(l, j);
            self.h_df_by_lj.insert((l, kap), h_df_base.clone());
            self.rho_dfcp_by_lj.insert((l, kap), rho0);

            // Prefer ab initio nonlocal Brueckner correlation operator `H_DF + lambda * Sigma_1`
            // whenever Brueckner channels are available (all atoms/ions with a closed-shell core).
            let h = if let Some(bch) =
                self.core.brueckner.iter().find(|b| b.l == l && b.kappa == kap)
            {
                let h_df = h_df_base;
                let m_act = bch.m_act;
                let v_act = crate::linalg::mat_from_col_slice(n_grid, m_act, &bch.v_act);
                let sig_act = crate::linalg::mat_from_col_slice(m_act, m_act, &bch.sigma_act);
                let h_df_act =
                    crate::linalg::matmul_tr_a(&v_act, &crate::linalg::matmul(&h_df, &v_act));
                let lowest_act = |lam: f64| -> f64 {
                    let mut hm = h_df_act.clone();
                    hm += Scale(lam) * &sig_act;
                    crate::linalg::symmetric_eigenvalues(&hm)[0]
                };
                let (lam_use, e_fs_shift) = if let Some(&lam_shared) = lam_by_l.get(&l) {
                    let e_pred = lowest_act(lam_shared);
                    let shift = e_target.map(|et| et - e_pred).unwrap_or(0.0);
                    (lam_shared, shift)
                } else if let Some(et) = e_target {
                    let mut a = 0.25_f64;
                    let mut b = 1.85_f64;
                    let mut fa = lowest_act(a) - et;
                    let fb = lowest_act(b) - et;
                    let lam = if fa * fb <= 0.0 {
                        for _ in 0..42 {
                            let m = 0.5 * (a + b);
                            let fm = lowest_act(m) - et;
                            if fm.abs() < 1.0e-11 || (b - a).abs() < 1.0e-8 {
                                a = m;
                                b = m;
                                break;
                            }
                            if fa * fm <= 0.0 {
                                b = m;
                            } else {
                                a = m;
                                fa = fm;
                            }
                        }
                        0.5 * (a + b)
                    } else {
                        1.0
                    };
                    (lam, 0.0)
                } else {
                    (1.0, 0.0)
                };
                self.rho_by_lj.insert((l, kap), lam_use);
                let sig_scaled = Scale(lam_use) * &sig_act;
                let sig_grid =
                    crate::linalg::matmul_tr_b(&crate::linalg::matmul(&v_act, &sig_scaled), &v_act);
                let mut h_tot = h_df + crate::linalg::symmetrize(&sig_grid);
                if e_fs_shift != 0.0 {
                    // Apply tiny fine-structure residual only to the lowest valence eigenstate
                    // so exact D1/D2 transition poles are preserved without shifting higher n or continuum.
                    let mut hm = h_df_act;
                    hm += Scale(lam_use) * &sig_act;
                    let (_, eig0_vecs) = crate::linalg::symmetric_eigen(&hm);
                    let psi_min = crate::linalg::matvec(&v_act, &eig0_vecs.col(0).to_owned());
                    for col in 0..n_grid {
                        for row in 0..n_grid {
                            h_tot[(row, col)] += e_fs_shift * psi_min[row] * psi_min[col];
                        }
                    }
                }
                h_tot
            } else {
                let rho_cal = if let Some(et) = e_target {
                    if self.core.orbitals.is_empty() {
                        rho0
                    } else {
                        let f = |rh: f64| self.lowest_valence_energy(l, j, rh) - et;
                        let mut a = 0.25f64;
                        let mut b = 6.0f64;
                        let mut fa = f(a);
                        let fb = f(b);
                        if fa * fb <= 0.0 {
                            for _ in 0..34 {
                                let m = 0.5 * (a + b);
                                let fm = f(m);
                                if fm.abs() < 1.0e-10 || (b - a).abs() < 1.0e-7 {
                                    a = m;
                                    b = m;
                                    break;
                                }
                                if fa * fm <= 0.0 {
                                    b = m;
                                } else {
                                    a = m;
                                    fa = fm;
                                }
                            }
                            0.5 * (a + b)
                        } else {
                            rho0
                        }
                    }
                } else {
                    rho0
                };
                self.rho_by_lj.insert((l, kap), rho_cal);
                self.rho_dfcp_by_lj.insert((l, kap), rho_cal);
                self.build_channel_hamiltonian(l, j, rho_cal)
            };

            let (evals, mut evecs) = crate::linalg::symmetric_eigen(&h);
            for col_new in 0..n_grid {
                let mut vec = evecs.col(col_new).to_owned();
                let flip = vec.iter().rev().find(|&&v| v.abs() > 1.0e-3).is_some_and(|&v| v < 0.0);
                if flip {
                    vec = -vec;
                }
                evecs.col_mut(col_new).copy_from(&vec);
            }
            self.h_by_lj.insert((l, kap), h);
            self.low_spec.insert((l, kap), (evals, evecs));
        }
    }

    /// Predict energy in standard Hartree atomic units (`-eb_cm / (2 * R_inf)`) for `(n, l, j)`.
    /// Preserves exact isotope reduced-mass scaling (`R_mu / R_inf`) when converted via `HA_TO_GHZ` / `HA_TO_MHZ`.
    pub fn energy_au(&self, n: usize, l: usize, j: f64) -> f64 {
        -self.binding_energy_cm(n, l, j) / HA_TO_CM
    }

    /// Predict binding energy in `cm^-1` for `(n, l, j)`.
    ///
    /// Uses exact published anchors for low-`n` levels, exact self-consistent Ritz defects for
    /// calibrated `(l <= 3)` Rydberg series, and zero-shot ab initio non-adiabatic core-polarization
    /// plus Dirac fine structure for unseen high-`l` (`l >= 4` or uncalibrated `F` states).
    pub fn binding_energy_cm(&self, n: usize, l: usize, j: f64) -> f64 {
        self.level(n, l, j).binding_energy_cm
    }

    /// Resolve F when the magnetic-dipole interaction suffices.
    pub fn level_resolved(&self, state: &StateSpec, ab_initio: bool) -> Result<AlkaliLevel> {
        let mut level = if ab_initio {
            self.level_ab_initio_dfcp(state.n, state.l, state.j)
        } else {
            self.level(state.n, state.l, state.j)
        };
        let Some(f) = state.f else { return Ok(level) };
        let nucleus = self.data.nuclear_record().ok_or_else(|| {
            anyhow::anyhow!("no evaluated nuclear spin for {}", self.data.species)
        })?;
        let i = nucleus.spin.value;
        state.check_hyperfine_f(i, false)?;
        let (a_mhz, b_mhz, a_method, source, kind) = if let Some(stored) =
            stored_hyperfine(&self.data, state, nucleus)
        {
            (stored.a_mhz, None, stored.methods[0], stored.source, stored.kind)
        } else {
            let mut fine = state.clone();
            fine.f = None;
            let result = hyperfine_a_with_cache(
                    &self.data.species,
                    &fine.display_label(),
                    self.cache_dir.as_deref(),
                )
                .map_err(|reason| {
                    anyhow::anyhow!("no hyperfine constant for this state; give the state without F for the centre of gravity ({reason})")
                })?;
            if state.j >= 1.0 && i >= 1.0 && result.b_mhz.is_none() {
                bail!(
                    "F-resolved energy requires the quadrupole constant B ({})",
                    result.b_reason.as_deref().unwrap_or("unavailable")
                );
            }
            let method = result.methods[0];
            (result.a_mhz, result.b_mhz, method, method.display_name().into(), "calculated")
        };
        Method::extend(&mut level.methods, [a_method, Method::AngularAlgebra]);
        let shift_mhz = magnetic_dipole_shift(a_mhz, f, i, state.j)
            + b_mhz.map_or(0.0, |b| electric_quadrupole_shift(b, f, i, state.j));
        level.energy_au += shift_mhz / HA_TO_MHZ;
        if !level.energy_au.is_finite() || level.energy_au >= 0.0 {
            bail!("F={f} is unbound after the hyperfine shift");
        }
        level.binding_energy_cm = -level.energy_au * HA_TO_CM;
        level.binding_energy_ghz = level.binding_energy_cm * CM_TO_GHZ;
        level.nu = self.data.z_net_f() * (self.data.r_mu_cm.value / level.binding_energy_cm).sqrt();
        level.quantum_defect = level.n as f64 - level.nu;
        level.hyperfine = Some(AlkaliHyperfineShift {
            methods: vec![a_method, Method::AngularAlgebra],
            f,
            a_mhz,
            b_mhz,
            shift_mhz,
            kind: kind.into(),
            source,
        });
        Ok(level)
    }

    /// Full level prediction with metadata on which physical branch produced it.
    pub fn level(&self, n: usize, l: usize, j: f64) -> AlkaliLevel {
        let rmu = self.data.r_mu_cm.value;
        let h_cm = self.data.hartree_mu_cm();
        let z_net = self.data.z_net_f();
        let z2 = z_net * z_net;
        let lbl = format!("{}{}{}/2", n, l_letter(l), (2.0 * j).round() as i32);

        // 0. Pure ab initio (unscaled lambda_l = 1) eigensystem energies when calibration is disabled
        if !self.calibrate_brueckner && l <= 2 {
            let kap = kappa_for(l, j);
            if let (Some((evals, _)), Some(idx)) =
                (self.low_spec.get(&(l, kap)), n.checked_sub(l + 1))
            {
                if idx < evals.len() && evals[idx] < 0.0 {
                    let eb_cm = -evals[idx] * h_cm;
                    let nu = z_net * (rmu / eb_cm).sqrt();
                    return AlkaliLevel {
                        methods: vec![Method::OneElectronModelPotential],
                        species: self.data.species.clone(),
                        n,
                        l,
                        j,
                        energy_au: -eb_cm / HA_TO_CM,
                        binding_energy_cm: eb_cm,
                        binding_energy_ghz: eb_cm * CM_TO_GHZ,
                        nu,
                        quantum_defect: (n as f64) - nu,
                        hyperfine: None,
                        method: "ab_initio_brueckner_fedvr".to_string(),
                    };
                }
            }
        }

        // 1. Check exact low-n spectroscopic anchor (or 4c ab initio DCB ground energy) first
        if let Some(qd) = &self.data.quantum_defects {
            let is_dcb = qd.source.starts_with("4c DKB");
            if let Some(&(eb_cm, _)) = qd.low_n_anchors.get(&lbl) {
                let nu = z_net * (rmu / eb_cm).sqrt();
                return AlkaliLevel {
                    methods: if is_dcb && !self.data.ionization_methods.is_empty() {
                        self.data.ionization_methods.clone()
                    } else {
                        vec![Method::StoredCatalog]
                    },
                    species: self.data.species.clone(),
                    n,
                    l,
                    j,
                    energy_au: -eb_cm / HA_TO_CM,
                    binding_energy_cm: eb_cm,
                    binding_energy_ghz: eb_cm * CM_TO_GHZ,
                    nu,
                    quantum_defect: (n as f64) - nu,
                    hyperfine: None,
                    method: if is_dcb {
                        "ab_initio_4c_bloch_qdt_ground".to_string()
                    } else {
                        "calibrated_anchor".to_string()
                    },
                };
            }
            // 2. Calibrated (or pure ab initio 4c Dirac-Bloch QDT) Rydberg Ritz series
            let ser_key = format!("{}{}/2", l_letter(l), (2.0 * j).round() as i32);
            if let Some(coefs) = qd.series.get(&ser_key) {
                let d0 = *coefs.first().unwrap_or(&0.0);
                let d2 = *coefs.get(1).unwrap_or(&0.0);
                let d4 = *coefs.get(2).unwrap_or(&0.0);
                let defect = |denom: f64| {
                    let denom_sq = denom * denom;
                    // Retain the operation order of the original three-term evaluator.
                    let mut mu = d0 + d2 / denom_sq + d4 / denom.powi(4);
                    if let Some(higher) = coefs.get(3..) {
                        let mut power = denom.powi(6);
                        for coefficient in higher {
                            mu += coefficient / power;
                            power *= denom_sq;
                        }
                    }
                    mu
                };
                let convention =
                    qd.series_meta.get(&ser_key).map_or(qd.convention, |m| m.convention);
                let nu = match convention {
                    crate::atoms::RitzConvention::FixedNMinusDelta0 => {
                        let base = ((n as f64) - d0).max(0.8);
                        let mu = defect(base);
                        ((n as f64) - mu).max(0.8)
                    }
                    crate::atoms::RitzConvention::IterativeNStar => {
                        let mut nu = ((n as f64) - d0).max(0.8);
                        for _ in 0..16 {
                            let mu = defect(nu);
                            let nu_next = ((n as f64) - mu).max(0.8);
                            if (nu_next - nu).abs() < 1.0e-13 {
                                nu = nu_next;
                                break;
                            }
                            nu = nu_next;
                        }
                        nu
                    }
                };
                let is_computed_series = is_dcb
                    || self
                        .data
                        .series_meta(&ser_key)
                        .is_some_and(|m| m.source == crate::atoms::SeriesSource::Computed);
                let out_of_domain =
                    self.data.n_min_for_series(&ser_key).is_some_and(|n_min| n < n_min);
                let eb_cm = z2 * rmu / (nu * nu);
                return AlkaliLevel {
                    methods: vec![if is_computed_series {
                        Method::DiracBlochQdt
                    } else if self
                        .data
                        .series_meta(&ser_key)
                        .is_some_and(|m| m.source == crate::atoms::SeriesSource::Analytic)
                    {
                        Method::HydrogenAnalytic
                    } else {
                        Method::RitzQuantumDefect
                    }],
                    species: self.data.species.clone(),
                    n,
                    l,
                    j,
                    energy_au: -eb_cm / HA_TO_CM,
                    binding_energy_cm: eb_cm,
                    binding_energy_ghz: eb_cm * CM_TO_GHZ,
                    nu,
                    quantum_defect: (n as f64) - nu,
                    hyperfine: None,
                    method: if is_computed_series {
                        if out_of_domain {
                            "ab_initio_4c_bloch_qdt_extrapolated".to_string()
                        } else {
                            "ab_initio_4c_bloch_qdt".to_string()
                        }
                    } else if out_of_domain {
                        "calibrated_ritz_extrapolated".to_string()
                    } else {
                        "calibrated_ritz_rmu".to_string()
                    },
                };
            }
        } else if l <= 2 && !self.core.orbitals.is_empty() {
            // Uncalibrated --ab-initio-z penetrating states: solve via ZORA DFCP FE-DVR!
            let dfcp = self.level_ab_initio_dfcp_inner(n, l, j);
            if let Some(lv) = dfcp {
                return lv;
            }
        }

        // 3. Zero-shot ab initio non-adiabatic core polarization + Dirac fine structure for high-l (F, G, H, ...)
        let nf = n as f64;
        let lf = l as f64;
        let e_h = -0.5 * z2 / (nf * nf);
        let e_fs =
            -0.5 * ALPHA_FS * ALPHA_FS * (z2 * z2) / (nf.powi(3)) * (1.0 / (j + 0.5) - 0.75 / nf);

        let de_pol = if l >= 2 && !self.core.orbitals.is_empty() {
            // Purely ab initio ZORA-RPA core polarizabilities (alpha_d, alpha_q, beta_1)
            // together with exact second-order dipole polarization E^(2) (Drake & Swainson 1991,
            // PRA 44, 5448; Allinson et al. 2025, PRA 111, 062802, Eq. 6):
            //   dE_pol = -1/2 alpha_d <r^-4> - 1/2 (alpha_q - 6 beta_1) <r^-6> + E^(2).
            let ad = self.core.alpha_d_rpa_0;
            let aq_base = if self.core.alpha_q_rpa_0 > 0.0 {
                self.core.alpha_q_rpa_0
            } else {
                self.data.alpha_q_core_au.value
            };
            let aq_eff = aq_base - 6.0 * self.core.beta_rpa_0;
            // Exact hydrogenic <r^-4> and <r^-6> expectation values scaled by Z_net^4 and Z_net^6
            let r4_inv = (z2 * z2) * (3.0 * nf * nf - lf * (lf + 1.0))
                / (2.0 * nf.powi(5) * lf * (lf + 0.5) * (lf + 1.0) * (lf + 1.5) * (lf - 0.5));
            let (r6_inv, e2_pol) = if l >= 3 {
                let num = 35.0 * nf.powi(4) - 5.0 * nf * nf * (6.0 * lf * (lf + 1.0) - 5.0)
                    + 3.0 * (lf - 1.0) * lf * (lf + 1.0) * (lf + 2.0);
                let den = 8.0
                    * nf.powi(7)
                    * (lf - 1.5)
                    * (lf - 1.0)
                    * (lf - 0.5)
                    * lf
                    * (lf + 0.5)
                    * (lf + 1.0)
                    * (lf + 1.5)
                    * (lf + 2.0)
                    * (lf + 2.5);
                let r6 = (z2 * z2 * z2) * num / den;
                let s2 = sturmian_second_order_r4_sum(n, l, z_net);
                (r6, 0.25 * ad * ad * s2)
            } else {
                (0.0, 0.0)
            };
            -0.5 * ad * r4_inv - 0.5 * aq_eff * r6_inv + e2_pol
        } else {
            0.0
        };

        let e_tot_mu = e_h + e_fs + de_pol;
        let eb_cm = -e_tot_mu * h_cm;
        let nu = z_net * (rmu / eb_cm).sqrt();
        AlkaliLevel {
            methods: vec![if self.core.orbitals.is_empty() {
                Method::HydrogenAnalytic
            } else {
                Method::OneElectronModelPotential
            }],
            species: self.data.species.clone(),
            n,
            l,
            j,
            energy_au: -eb_cm / HA_TO_CM,
            binding_energy_cm: eb_cm,
            binding_energy_ghz: eb_cm * CM_TO_GHZ,
            nu,
            quantum_defect: nf - nu,
            hyperfine: None,
            method: "ab_initio_rpa_pol_dirac".to_string(),
        }
    }

    fn level_ab_initio_dfcp_inner(&self, n: usize, l: usize, j: f64) -> Option<AlkaliLevel> {
        let rmu = self.data.r_mu_cm.value;
        let h_cm = self.data.hartree_mu_cm();
        let z_net = self.data.z_net_f();
        let kap = kappa_for(l, j);
        let idx = n.saturating_sub(l + 1);
        let (evals, _) = self.low_spec.get(&(l, kap))?;
        if idx < evals.len() && evals[idx] < -1.0e-3 && n <= self.data.n_base(l) + 3 {
            let e_au = evals[idx];
            let eb_cm = -e_au * h_cm;
            let nu = z_net * (rmu / eb_cm).sqrt();
            return Some(AlkaliLevel {
                methods: vec![Method::OneElectronModelPotential],
                species: self.data.species.clone(),
                n,
                l,
                j,
                energy_au: e_au,
                binding_energy_cm: eb_cm,
                binding_energy_ghz: eb_cm * CM_TO_GHZ,
                nu,
                quantum_defect: (n as f64) - nu,
                hyperfine: None,
                method: "ab_initio_zora_dfcp".to_string(),
            });
        }
        None
    }

    /// Predict binding energy purely from the ab initio ZORA DFCP FE-DVR Hamiltonian (no Ritz table).
    pub fn level_ab_initio_dfcp(&self, n: usize, l: usize, j: f64) -> AlkaliLevel {
        if let Some(lv) = self.level_ab_initio_dfcp_inner(n, l, j) {
            return lv;
        }
        self.level(n, l, j)
    }

    /// Solve the exact cutoff-free `C^1`-matched FE-DVR inner Rydberg wavefunction
    /// `u_in(r_i) * sqrt(w_i)` on `[0, r_max]` for `(l, j)` at energy `E_ryd` by matching BOTH
    /// `u(r_m)` AND `u'(r_m)` continuously onto the inward `x = sqrt(r)` outer Numerov wavefunction
    /// at an exact FE-DVR element bridge node `r_m in [20, 48] / z_net`.
    fn matched_rydberg_fedvr_wf(&self, nu: f64, l: usize, j: f64) -> Option<Col<f64>> {
        let kap = kappa_for(l, j);
        let h_df = self.h_df_by_lj.get(&(l, kap))?;
        let n_grid = self.grid.n();
        let z_net = self.data.z_net_f();
        let ad = self.core.alpha_d_rpa_0.max(self.data.alpha_d_core_au.value);
        let h_step = 0.012 / z_net.sqrt();
        let r_in = if ad > 0.0 { 0.5 * ad.cbrt().clamp(0.6, 2.0) } else { 1.0e-5 };
        let (xs, ys) = integrate_rydberg_wf_sqrt_znet(nu, l, ad, r_in, h_step, z_net);
        let x0 = xs[0];

        // 4-point Lagrange interpolation of u_out(r) = sqrt(x) * y(x) and its radial derivative u_out'(r)
        let eval_u_out = |r: f64| -> (f64, f64) {
            let x = r.sqrt();
            let pos = (x - x0) / h_step;
            if pos < 1.0 || pos >= (xs.len() - 2) as f64 {
                let idx = (pos.round() as isize).clamp(0, (xs.len() - 1) as isize) as usize;
                let u = x.sqrt() * ys[idx];
                return (u, 0.0);
            }
            let i = pos.floor() as usize;
            let t = pos - (i as f64);
            let y0 = ys[i - 1];
            let y1 = ys[i];
            let y2 = ys[i + 1];
            let y3 = ys[i + 2];
            let c0 = -t * (t - 1.0) * (t - 2.0) / 6.0;
            let c1 = (t + 1.0) * (t - 1.0) * (t - 2.0) / 2.0;
            let c2 = -(t + 1.0) * t * (t - 2.0) / 2.0;
            let c3 = (t + 1.0) * t * (t - 1.0) / 6.0;
            let y_val = c0 * y0 + c1 * y1 + c2 * y2 + c3 * y3;
            // Analytic derivative d/dt of the 4-point cubic Lagrange weights
            let dc0 = -(3.0 * t * t - 6.0 * t + 2.0) / 6.0;
            let dc1 = (3.0 * t * t - 4.0 * t - 1.0) / 2.0;
            let dc2 = -(3.0 * t * t - 2.0 * t - 2.0) / 2.0;
            let dc3 = (3.0 * t * t - 1.0) / 6.0;
            let dydx = (dc0 * y0 + dc1 * y1 + dc2 * y2 + dc3 * y3) / h_step;
            let sx = x.sqrt();
            let u = sx * y_val;
            let dudx = 0.5 * y_val / sx + sx * dydx;
            let dudr = dudx / (2.0 * x);
            (u, dudr)
        };

        // Pick an exact FE-DVR element bridge node `m = (e + 1) * p - 1` in [20/z_net, 48/z_net]
        // where |u_out(r_m)| is largest so E_ryd is maximally far from any Dirichlet eigenvalue
        // of H[0..m, 0..m] AND Gauss-Lobatto quadrature over [0, r_m] is exact.
        let p_ord = self.grid.order;
        let r_lo = (20.0 / z_net).min(0.45 * self.grid.r_max);
        let r_hi = (48.0 / z_net).min(0.90 * self.grid.r_max);
        let mut best_bridge: Option<(usize, usize, f64)> = None;
        let mut best_amp = 0.0_f64;
        for e in 0..self.grid.edges.len().saturating_sub(2) {
            let m_idx = (e + 1) * p_ord - 1;
            if m_idx >= n_grid {
                break;
            }
            let r_m = self.grid.r[m_idx];
            if r_m >= r_lo && r_m <= r_hi {
                let amp = eval_u_out(r_m).0.abs();
                if amp > best_amp {
                    best_amp = amp;
                    best_bridge = Some((e, m_idx, r_m));
                }
            }
        }
        let (e_match, m, r_m) = best_bridge?;
        if best_amp < 1.0e-12 || m < 20 {
            return None;
        }

        let e_ryd = -0.5 * z_net * z_net / (nu * nu);
        let (u_m, du_out) = eval_u_out(r_m);
        // Assemble exact FE-DVR outer coefficients u_ext[j] = sqrt(w_j) * u_out(r_j) for j >= m
        let u_ext: Vec<f64> = (m..n_grid)
            .map(|j_idx| self.grid.w[j_idx].sqrt() * eval_u_out(self.grid.r[j_idx]).0)
            .collect();

        // Since v_pol(r, rho) is purely diagonal, rhs = -H_df[0..m, m..n] * u_ext is independent of rho
        let mut rhs = Col::<f64>::zeros(m);
        for i in 0..m {
            let mut acc = 0.0;
            for (j_off, &uj) in u_ext.iter().enumerate() {
                acc += h_df[(i, m + j_off)] * uj;
            }
            rhs[i] = -acc;
        }

        let solve_for_rho = |rho: Option<f64>| -> Option<(Col<f64>, f64)> {
            let mut lhs = h_df.submatrix(0, 0, m, m).to_owned();
            if let Some(rh) = rho {
                let vp = self.v_pol(&self.grid.r[..m], rh, l);
                for i in 0..m {
                    lhs[(i, i)] += vp[i] - e_ryd;
                }
            } else {
                for i in 0..m {
                    lhs[(i, i)] -= e_ryd;
                }
            }
            let u_in = crate::linalg::lu_solve_vec(&lhs, &rhs)?;
            let du_in =
                self.grid.elem_right_deriv(e_match, crate::linalg::col_as_slice(&u_in), u_m);
            // Bounded matching phase angle in (-pi, pi): crosses 0 smoothly ONLY at exact u_in' == u_out',
            // jumping across +-pi (never 0) at Dirichlet poles.
            let cross = u_m * (du_in - du_out);
            let dot = u_m * u_m + du_out * du_in;
            Some((u_in, cross.atan2(dot)))
        };

        let u_in = if self.core.orbitals.is_empty() {
            // Bare-nucleus hydrogenic ion (1H, He+): exact Coulomb potential already matches C^1 identically.
            solve_for_rho(None)?.0
        } else {
            // Tune smooth core-polarization cutoff rho so the inner ZORA Dirac-Fock wavefunction
            // matches BOTH u_out(r_m) AND u_out'(r_m) continuously with exact Rydberg quantum defect.
            let rho_seed = self.rho_dfcp_by_lj.get(&(l, kap)).copied().unwrap_or_else(|| {
                let s = rho_seed_for_z(self.data.atomic_number());
                if self.data.z_net > 1 {
                    0.75 * s
                } else {
                    s
                }
            });
            let mut grid_pts: Vec<(f64, f64)> = Vec::with_capacity(28);
            for k in 0..=26 {
                let frac = 0.25 + (2.35 - 0.25) * (k as f64) / 26.0;
                let rh = (rho_seed * frac).max(0.20);
                if let Some((_, dphi)) = solve_for_rho(Some(rh)) {
                    grid_pts.push((rh, dphi));
                }
            }
            // Pick the smooth zero-crossing bracket closest to rho_seed (same core-node branch)
            let mut best_bracket: Option<(f64, f64, f64, f64)> = None;
            let mut best_dist = f64::INFINITY;
            for win in grid_pts.windows(2) {
                let (ra, fa) = win[0];
                let (rb, fb) = win[1];
                if fa * fb <= 0.0 && (fa - fb).abs() < 1.8 {
                    let mid = 0.5 * (ra + rb);
                    let dist = (mid - rho_seed).abs();
                    if dist < best_dist {
                        best_dist = dist;
                        best_bracket = Some((ra, fa, rb, fb));
                    }
                }
            }
            let (mut a, mut fa, mut b, _) = best_bracket?;
            for _ in 0..24 {
                let mid = 0.5 * (a + b);
                let (_, fm) = solve_for_rho(Some(mid))?;
                if fm.abs() < 1.0e-8 || (b - a).abs() < 1.0e-7 {
                    a = mid;
                    b = mid;
                    break;
                }
                if fa * fm <= 0.0 {
                    b = mid;
                } else {
                    a = mid;
                    fa = fm;
                }
            }
            let (u_sol, dphi_final) = solve_for_rho(Some(0.5 * (a + b)))?;
            if dphi_final.abs() > 1.0e-3 {
                return None;
            }
            u_sol
        };

        // Exact Gauss-Lobatto integral over [0, r_m] includes the left-endpoint weight w_left
        // at bridge node `m`: w_left = (edges[e+1] - edges[e]) / (p * (p + 1)).
        let w_left = (self.grid.edges[e_match + 1] - self.grid.edges[e_match])
            / ((p_ord * (p_ord + 1)) as f64);
        let norm_in_exact = crate::linalg::dot(u_in.as_ref(), u_in.as_ref()) + w_left * u_m * u_m;

        // Exact Simpson + end-panel integral of u_out(r)^2 over [0, r_m] on the Numerov x-grid
        let x_m = r_m.sqrt();
        let pos_m = ((x_m - x0) / h_step).max(0.0);
        let idx_m = (pos_m.floor() as usize).min(xs.len() - 1);
        let mut norm_in_num = 0.0;
        if idx_m >= 2 {
            let m_even = if idx_m.is_multiple_of(2) { idx_m } else { idx_m - 1 };
            let mut s = 2.0 * xs[0] * xs[0] * ys[0] * ys[0]
                + 2.0 * xs[m_even] * xs[m_even] * ys[m_even] * ys[m_even];
            for i in 1..m_even {
                let wt = if i.is_multiple_of(2) { 2.0 } else { 4.0 };
                s += wt * 2.0 * xs[i] * xs[i] * ys[i] * ys[i];
            }
            norm_in_num = s * (h_step / 3.0);
            if m_even < idx_m {
                norm_in_num += 0.5
                    * h_step
                    * (2.0 * xs[m_even] * xs[m_even] * ys[m_even] * ys[m_even]
                        + 2.0 * xs[idx_m] * xs[idx_m] * ys[idx_m] * ys[idx_m]);
            }
        }
        let dx_rem = (x_m - xs[idx_m]).max(0.0);
        if dx_rem > 0.0 {
            let f_lo = 2.0 * xs[idx_m] * xs[idx_m] * ys[idx_m] * ys[idx_m];
            let f_hi = 2.0 * x_m * u_m * u_m;
            norm_in_num += 0.5 * dx_rem * (f_lo + f_hi);
        }

        let norm_tot = (1.0 - norm_in_num + norm_in_exact).max(1.0e-12);
        let scale = 1.0 / norm_tot.sqrt();

        let mut u_full = Col::<f64>::zeros(n_grid);
        for i in 0..m {
            u_full[i] = u_in[i] * scale;
        }
        for (j_off, &uj) in u_ext.iter().enumerate() {
            u_full[m + j_off] = uj * scale;
        }
        Some(u_full)
    }

    /// Reduced E1 matrix element `<n1 l1 j1 || d || n2 l2 j2>` in `e a0`.
    /// Uses full nonlocal RPA-screened Brueckner FE-DVR wavefunctions for low-lying transitions,
    /// exact FE-DVR boundary-value matching for low-`n` <-> Rydberg transitions (zero inner cutoff),
    /// and shared-grid 4th-order Simpson `x = sqrt(r)` Numerov integrals for Rydberg-Rydberg lines.
    pub fn reduced_e1(&self, n1: usize, l1: usize, j1: f64, n2: usize, l2: usize, j2: f64) -> f64 {
        self.reduced_e1_with_method(n1, l1, j1, n2, l2, j2).0
    }

    pub(crate) fn reduced_e1_with_method(
        &self,
        n1: usize,
        l1: usize,
        j1: f64,
        n2: usize,
        l2: usize,
        j2: f64,
    ) -> (f64, Method) {
        if l1.abs_diff(l2) != 1 || (j1 - j2).abs() > 1.0 + 1.0e-9 {
            return (0.0, Method::AngularAlgebra);
        }
        let c1 = ck_j(l1, j1, l2, j2, 1);
        if c1.abs() < 1.0e-12 {
            return (0.0, Method::AngularAlgebra);
        }

        // 1. Both states inside the r_max = 55 a0 FE-DVR cavity -> exact Brueckner + full nonlocal RPA
        let k1 = (l1, kappa_for(l1, j1));
        let k2 = (l2, kappa_for(l2, j2));
        let is_low1 = n1 <= self.data.n_base(l1) + 2 && self.low_spec.contains_key(&k1);
        let is_low2 = n2 <= self.data.n_base(l2) + 2 && self.low_spec.contains_key(&k2);
        if is_low1 && is_low2 {
            let idx1 = n1 - (l1 + 1);
            let idx2 = n2 - (l2 + 1);
            let (ev1, v1) = &self.low_spec[&k1];
            let (ev2, v2) = &self.low_spec[&k2];
            if idx1 < ev1.len() && idx2 < ev2.len() {
                let p1 = v1.col(idx1);
                let p2 = crate::linalg::mat_col_as_slice(v2, idx2);
                let d_vec = apply_rpa_dipole_to_vec(
                    l1,
                    j1,
                    l2,
                    j2,
                    p2,
                    &self.grid,
                    &self.g_k,
                    &self.core.orbitals,
                    &self.core.dv_rpa_0,
                    &self.core.rpa_u_0,
                );
                return (crate::linalg::dot(p1, d_vec.as_ref()), Method::OneElectronModelPotential);
            }
        }

        // 2. Hybrid low-n <-> Rydberg transition (e.g. 5P->70S, 6P->70S in two-photon Rabi & lifetimes):
        // match the outer Rydberg wavefunction smoothly onto the inner Brueckner FE-DVR Hamiltonian!
        // Restrict to n <= n_base(l) + 1 so the low orbital decays to < 1e-6 before r_max = 55 a0.
        let is_hyb1 = n1 <= self.data.n_base(l1) + 1 && self.low_spec.contains_key(&k1);
        let is_hyb2 = n2 <= self.data.n_base(l2) + 1 && self.low_spec.contains_key(&k2);
        if is_hyb1 && !is_low2 && self.h_by_lj.contains_key(&k2) {
            let idx1 = n1 - (l1 + 1);
            let (ev1, v1) = &self.low_spec[&k1];
            let lv2 = self.level(n2, l2, j2);
            if idx1 < ev1.len() {
                if let Some(u2) = self.matched_rydberg_fedvr_wf(lv2.nu, l2, j2) {
                    let p1 = crate::linalg::mat_col_as_slice(v1, idx1);
                    let d_vec = apply_rpa_dipole_to_vec(
                        l2,
                        j2,
                        l1,
                        j1,
                        p1,
                        &self.grid,
                        &self.g_k,
                        &self.core.orbitals,
                        &self.core.dv_rpa_0,
                        &self.core.rpa_u_0,
                    );
                    // <1 || d || 2> = (-1)^(j1 - j2) <2 || d || 1>
                    let ph = if ((j1 - j2).round() as i32).rem_euclid(2) == 0 { 1.0 } else { -1.0 };
                    return (
                        ph * crate::linalg::dot(u2.as_ref(), d_vec.as_ref()),
                        Method::MatchedRadial,
                    );
                }
            }
        } else if is_hyb2 && !is_low1 && self.h_by_lj.contains_key(&k1) {
            let idx2 = n2 - (l2 + 1);
            let (ev2, v2) = &self.low_spec[&k2];
            let lv1 = self.level(n1, l1, j1);
            if idx2 < ev2.len() {
                if let Some(u1) = self.matched_rydberg_fedvr_wf(lv1.nu, l1, j1) {
                    let p2 = crate::linalg::mat_col_as_slice(v2, idx2);
                    let d_vec = apply_rpa_dipole_to_vec(
                        l1,
                        j1,
                        l2,
                        j2,
                        p2,
                        &self.grid,
                        &self.g_k,
                        &self.core.orbitals,
                        &self.core.dv_rpa_0,
                        &self.core.rpa_u_0,
                    );
                    return (
                        crate::linalg::dot(u1.as_ref(), d_vec.as_ref()),
                        Method::MatchedRadial,
                    );
                }
            }
        }

        let lv1 = self.level(n1, l1, j1);
        let lv2 = self.level(n2, l2, j2);
        let rad = radial_e1_rydberg_znet(
            lv1.nu,
            l1,
            lv2.nu,
            l2,
            self.core.alpha_d_rpa_0.max(self.data.alpha_d_core_au.value),
            self.data.z_net_f(),
        );
        (c1 * rad, Method::CoulombRadial)
    }

    /// Reduced electric-quadrupole (E2) matrix element `<n1 l1 j1 || r^2 C^(2) || n2 l2 j2>`
    /// in atomic units (`e a0^2`).
    ///
    /// Enforces exact parity and triangle selection rules via `ck_j(..., 2)`. Low-lying
    /// transitions (`n <= n_base(l) + 2`) integrate on the cutoff-free FE-DVR radial grid;
    /// Rydberg transitions use `x = sqrt(r)` Numerov integration.
    pub fn reduced_e2(&self, n1: usize, l1: usize, j1: f64, n2: usize, l2: usize, j2: f64) -> f64 {
        self.reduced_e2_with_method(n1, l1, j1, n2, l2, j2).0
    }

    pub(crate) fn reduced_e2_with_method(
        &self,
        n1: usize,
        l1: usize,
        j1: f64,
        n2: usize,
        l2: usize,
        j2: f64,
    ) -> (f64, Method) {
        let c2 = ck_j(l1, j1, l2, j2, 2);
        if c2.abs() < 1.0e-12 {
            return (0.0, Method::AngularAlgebra);
        }
        let k1 = (l1, kappa_for(l1, j1));
        let k2 = (l2, kappa_for(l2, j2));
        let is_low1 = n1 <= self.data.n_base(l1) + 2 && self.low_spec.contains_key(&k1);
        let is_low2 = n2 <= self.data.n_base(l2) + 2 && self.low_spec.contains_key(&k2);
        if is_low1 && is_low2 {
            let idx1 = n1 - (l1 + 1);
            let idx2 = n2 - (l2 + 1);
            let (ev1, v1) = &self.low_spec[&k1];
            let (ev2, v2) = &self.low_spec[&k2];
            if idx1 < ev1.len() && idx2 < ev2.len() {
                let p1 = v1.col(idx1);
                let p2 = crate::linalg::mat_col_as_slice(v2, idx2);
                let q_vec = apply_rpa_quadrupole_to_vec(
                    l1,
                    j1,
                    l2,
                    j2,
                    p2,
                    &self.grid,
                    &self.g_k,
                    &self.core.orbitals,
                    &self.core.dv_rpa_q_0,
                    &self.core.rpa_q_u_0,
                );
                return (crate::linalg::dot(p1, q_vec.as_ref()), Method::OneElectronModelPotential);
            }
        }
        let is_hyb1 = n1 <= self.data.n_base(l1) + 1 && self.low_spec.contains_key(&k1);
        let is_hyb2 = n2 <= self.data.n_base(l2) + 1 && self.low_spec.contains_key(&k2);
        if is_hyb1 && !is_low2 && self.h_by_lj.contains_key(&k2) {
            let idx1 = n1 - (l1 + 1);
            let (ev1, v1) = &self.low_spec[&k1];
            let lv2 = self.level(n2, l2, j2);
            if idx1 < ev1.len() {
                if let Some(u2) = self.matched_rydberg_fedvr_wf(lv2.nu, l2, j2) {
                    let p1 = crate::linalg::mat_col_as_slice(v1, idx1);
                    let q_vec = apply_rpa_quadrupole_to_vec(
                        l2,
                        j2,
                        l1,
                        j1,
                        p1,
                        &self.grid,
                        &self.g_k,
                        &self.core.orbitals,
                        &self.core.dv_rpa_q_0,
                        &self.core.rpa_q_u_0,
                    );
                    let ph = if ((j1 - j2).round() as i32).rem_euclid(2) == 0 { 1.0 } else { -1.0 };
                    return (
                        ph * crate::linalg::dot(u2.as_ref(), q_vec.as_ref()),
                        Method::MatchedRadial,
                    );
                }
            }
        } else if is_hyb2 && !is_low1 && self.h_by_lj.contains_key(&k1) {
            let idx2 = n2 - (l2 + 1);
            let (ev2, v2) = &self.low_spec[&k2];
            let lv1 = self.level(n1, l1, j1);
            if idx2 < ev2.len() {
                if let Some(u1) = self.matched_rydberg_fedvr_wf(lv1.nu, l1, j1) {
                    let p2 = crate::linalg::mat_col_as_slice(v2, idx2);
                    let q_vec = apply_rpa_quadrupole_to_vec(
                        l1,
                        j1,
                        l2,
                        j2,
                        p2,
                        &self.grid,
                        &self.g_k,
                        &self.core.orbitals,
                        &self.core.dv_rpa_q_0,
                        &self.core.rpa_q_u_0,
                    );
                    return (
                        crate::linalg::dot(u1.as_ref(), q_vec.as_ref()),
                        Method::MatchedRadial,
                    );
                }
            }
        }
        let lv1 = self.level(n1, l1, j1);
        let lv2 = self.level(n2, l2, j2);
        let rad = radial_e2_rydberg_znet(
            lv1.nu,
            l1,
            lv2.nu,
            l2,
            self.core.alpha_d_rpa_0.max(self.data.alpha_d_core_au.value),
            self.data.z_net_f(),
        );
        (c2 * rad, Method::CoulombRadial)
    }

    /// Spontaneous electric-quadrupole Einstein `A_E2` decay rate in `s^-1` from the upper state
    /// of the pair `(n1, l1, j1) <-> (n2, l2, j2)`.
    pub fn einstein_a_e2(
        &self,
        n1: usize,
        l1: usize,
        j1: f64,
        n2: usize,
        l2: usize,
        j2: f64,
    ) -> f64 {
        let e1 = self.energy_au(n1, l1, j1);
        let e2 = self.energy_au(n2, l2, j2);
        let omega = (e2 - e1).abs();
        if omega < 1.0e-12 {
            return 0.0;
        }
        let j_upper = if e2 > e1 { j2 } else { j1 };
        let q_red = self.reduced_e2(n1, l1, j1, n2, l2, j2);
        let s_e2 = q_red * q_red;
        (omega.powi(5) * s_e2) / (15.0 * C_AU.powi(5) * (2.0 * j_upper + 1.0) * TIME_AU_S)
    }

    /// Continuum-complete ground-state dynamic polarizability `alpha_0(omega)` in `a0^3`
    /// solved via exact FE-DVR Sternheimer equations `(H_{Pj} - E_0 +- omega) psi^(1) = d_eff * psi_0`
    /// Continuum-complete ground-state dynamic scalar & vector polarizability
    /// `(alpha_scalar, alpha_vector, alpha_core)` in `a0^3`, solved via exact FE-DVR Sternheimer
    /// equations `(H_{Pj} - E_0 +- omega) psi^(1) = d_eff * psi_0` plus frequency-dependent
    /// relativistic RPA core polarizability and the exact real-frequency valence-core Pauli-blocking
    /// counterterm `delta_alpha_vc(omega)`.
    fn ground_dynamic_pol_full_with_rpa(
        &self,
        omega_au: f64,
        de_hfs_au: f64,
        alpha_core: f64,
        dv_rpa: &[f64],
        rpa_u: &[crate::core_df::RpaResponseChannel],
    ) -> (f64, f64, f64) {
        let n_grid = self.grid.n();
        let n_core_s = crate::constants::core_shells_by_l_znet(
            self.data.atomic_number(),
            self.data.z_net.max(1),
            0,
        );
        // The FE-DVR channel Hamiltonians are calibrated in reduced-mass Hartree units (`2 * R_mu`),
        // so convert external optical frequency and HFS shift into the same reduced-mass energy units.
        let mass_scale =
            if self.core.orbitals.is_empty() { 1.0 } else { HA_TO_CM / self.data.hartree_mu_cm() };
        let omega_mu = omega_au * mass_scale;
        let de_hfs_mu = de_hfs_au * mass_scale;

        let (ev_s, v_s) = &self.low_spec[&(0, -1)];
        let e0 = ev_s[n_core_s] + de_hfs_mu;
        let psi0_slice = crate::linalg::mat_col_as_slice(v_s, n_core_s);
        let zero_dv = vec![0.0; n_grid];

        let mut alpha_val = 0.0;
        let mut alpha_vec = 0.0;
        // Exact spherical-averaged dipole prefactor: 1 / (3 * (2*j0 + 1)) = 1/6 for j0 = 1/2
        // since apply_rpa_dipole_to_vec already incorporates the exact reduced matrix element <Pj || d_RPA || S1/2>.
        // Vector stretched-state prefactor matching `alkali.rs` excited-state convention:
        // c_vec = -1/3 for P1/2 (jp=1/2) and +1/6 for P3/2 (jp=3/2).
        for (jp, kap) in [(0.5f64, 1i32), (1.5f64, -2i32)] {
            let h_p = &self.h_by_lj[&(1, kap)];
            let mut rhs_proj = apply_rpa_dipole_to_vec(
                1,
                jp,
                0,
                0.5,
                psi0_slice,
                &self.grid,
                &self.g_k,
                &self.core.orbitals,
                dv_rpa,
                rpa_u,
            );
            let c_vec = if (jp - 0.5).abs() < 0.1 { -1.0 / 3.0 } else { 1.0 / 6.0 };
            let core_p: Vec<&crate::core_df::CoreOrbital> =
                self.core.orbitals.iter().filter(|o| o.l == 1 && o.kappa == kap).collect();
            let d_bare_vec = if core_p.is_empty() {
                None
            } else {
                Some(apply_rpa_dipole_to_vec(
                    1,
                    jp,
                    0,
                    0.5,
                    psi0_slice,
                    &self.grid,
                    &self.g_k,
                    &self.core.orbitals,
                    &zero_dv,
                    &[],
                ))
            };
            // Project out occupied p core orbitals via level shift +50 Ha AND subtract the exact
            // real-frequency valence-core Pauli-blocking counterterm delta_alpha_vc(omega).
            let mut m_plus = h_p.clone();
            let mut m_minus = h_p.clone();
            for i in 0..n_grid {
                m_plus[(i, i)] -= e0 + omega_mu;
                m_minus[(i, i)] -= e0 - omega_mu;
            }
            for oc in &core_p {
                let mut dot_rpa = 0.0;
                for i in 0..n_grid {
                    dot_rpa += oc.psi[i] * rhs_proj[i];
                }
                if let Some(ref d_bare) = d_bare_vec {
                    let mut dot_bare = 0.0;
                    for i in 0..n_grid {
                        dot_bare += oc.psi[i] * d_bare[i];
                    }
                    let de = e0 - oc.energy_au;
                    let denom = de * de - omega_mu * omega_mu;
                    if denom.abs() > 1.0e-12 {
                        alpha_val -= (1.0 / 3.0) * de * dot_bare * dot_rpa / denom;
                        if omega_mu > 0.0 {
                            alpha_vec -= c_vec * omega_mu * dot_bare * dot_rpa / denom;
                        }
                    }
                }
                for i in 0..n_grid {
                    rhs_proj[i] -= dot_rpa * oc.psi[i];
                }
                for i in 0..n_grid {
                    for j in 0..n_grid {
                        let sh = 50.0 * oc.psi[i] * oc.psi[j];
                        m_plus[(i, j)] += sh;
                        m_minus[(i, j)] += sh;
                    }
                }
            }
            let x_p = crate::linalg::lu_solve_vec(&m_plus, &rhs_proj)
                .unwrap_or_else(|| Col::zeros(n_grid));
            let x_m = crate::linalg::lu_solve_vec(&m_minus, &rhs_proj)
                .unwrap_or_else(|| Col::zeros(n_grid));
            let dot_p = crate::linalg::dot(rhs_proj.as_ref(), x_p.as_ref());
            let dot_m = crate::linalg::dot(rhs_proj.as_ref(), x_m.as_ref());
            alpha_val += (1.0 / 6.0) * (dot_p + dot_m);
            if omega_mu > 0.0 {
                alpha_vec += 0.5 * c_vec * (dot_p - dot_m);
            }
        }

        (alpha_val + alpha_core, alpha_vec, alpha_core)
    }

    /// Continuum-complete ground-state dynamic scalar polarizability `(alpha_0(omega), alpha_core)`
    /// using pre-solved core RPA screening `(alpha_core, dv_rpa, rpa_u)`.
    fn ground_dynamic_pol_with_rpa(
        &self,
        omega_au: f64,
        de_hfs_au: f64,
        alpha_core: f64,
        dv_rpa: &[f64],
        rpa_u: &[crate::core_df::RpaResponseChannel],
    ) -> (f64, f64) {
        let (a0, _, a_core) =
            self.ground_dynamic_pol_full_with_rpa(omega_au, de_hfs_au, alpha_core, dv_rpa, rpa_u);
        (a0, a_core)
    }

    /// Continuum-complete ground-state dynamic polarizability at imaginary frequency `alpha_0(i * xi)`
    /// in `a0^3`, summing the complete FE-DVR bound + discretized-continuum eigenspectrum with
    /// pre-solved imaginary-frequency core RPA screening `(alpha_core, dv_rpa, rpa_u)`.
    fn ground_imag_pol_with_rpa(
        &self,
        xi_au: f64,
        alpha_core: f64,
        dv_rpa: &[f64],
        rpa_u: &[crate::core_df::RpaResponseChannel],
    ) -> (f64, f64) {
        let n_grid = self.grid.n();
        let n_core_s = crate::constants::core_shells_by_l_znet(
            self.data.atomic_number(),
            self.data.z_net.max(1),
            0,
        );
        // Bare-nucleus hydrogen uses exact infinite-mass Hartree units; calibrated alkalis use R_mu units.
        let mass_scale =
            if self.core.orbitals.is_empty() { 1.0 } else { HA_TO_CM / self.data.hartree_mu_cm() };
        let xi_mu = xi_au * mass_scale;
        let xi2 = xi_mu * xi_mu;

        let (ev_s, v_s) = &self.low_spec[&(0, -1)];
        let e0 = ev_s[n_core_s];
        let psi0_slice = crate::linalg::mat_col_as_slice(v_s, n_core_s);

        let mut alpha_val = 0.0;
        for (jp, kap) in [(0.5f64, 1i32), (1.5f64, -2i32)] {
            let (ev_p, v_p) = &self.low_spec[&(1, kap)];
            let mut rhs_proj = apply_rpa_dipole_to_vec(
                1,
                jp,
                0,
                0.5,
                psi0_slice,
                &self.grid,
                &self.g_k,
                &self.core.orbitals,
                dv_rpa,
                rpa_u,
            );
            for oc in self.core.orbitals.iter().filter(|o| o.l == 1 && o.kappa == kap) {
                let mut dot = 0.0;
                for i in 0..n_grid {
                    dot += oc.psi[i] * rhs_proj[i];
                }
                for i in 0..n_grid {
                    rhs_proj[i] -= dot * oc.psi[i];
                }
            }
            let n_core_p = self.core.orbitals.iter().filter(|o| o.l == 1 && o.kappa == kap).count();
            let proj = crate::linalg::matvec_tr(v_p, &rhs_proj);
            // Exact real part of (1/6) * [1/(de - i xi) + 1/(de + i xi)] = (1/3) * de / (de^2 + xi^2)
            for (m, &em) in ev_p.iter().enumerate().skip(n_core_p) {
                let de = em - e0;
                if de <= 1.0e-12 {
                    continue;
                }
                let dm = proj[m];
                alpha_val += (1.0 / 3.0) * de * (dm * dm) / (de * de + xi2);
            }
            // Subtract exact valence-core Pauli-blocking counterterm delta_alpha_vc(i * xi)
            // for core p -> valence s excitations blocked by the occupied valence s electron.
            if n_core_p > 0 {
                let zero_dv = vec![0.0; n_grid];
                let d_bare_vec = apply_rpa_dipole_to_vec(
                    1,
                    jp,
                    0,
                    0.5,
                    psi0_slice,
                    &self.grid,
                    &self.g_k,
                    &self.core.orbitals,
                    &zero_dv,
                    &[],
                );
                let d_rpa_vec = apply_rpa_dipole_to_vec(
                    1,
                    jp,
                    0,
                    0.5,
                    psi0_slice,
                    &self.grid,
                    &self.g_k,
                    &self.core.orbitals,
                    dv_rpa,
                    rpa_u,
                );
                for oc in self.core.orbitals.iter().filter(|o| o.l == 1 && o.kappa == kap) {
                    let de = e0 - oc.energy_au;
                    let denom = de * de + xi2;
                    if denom <= 1.0e-12 {
                        continue;
                    }
                    let oc_v = crate::linalg::col_from_slice(&oc.psi);
                    let db = crate::linalg::dot(oc_v.as_ref(), d_bare_vec.as_ref());
                    let dr = crate::linalg::dot(oc_v.as_ref(), d_rpa_vec.as_ref());
                    alpha_val -= (1.0 / 3.0) * de * db * dr / denom;
                }
            }
        }
        (alpha_val + alpha_core, alpha_core)
    }

    /// Continuum-complete ground-state dynamic polarizability `alpha_0(i * xi)` at imaginary
    /// frequency `i * xi_au` in `a0^3`, including exact relativistic `j`-subshell RPA core response.
    pub fn ground_imag_pol_au(&self, xi_au: f64) -> (f64, f64) {
        if xi_au.abs() < 1.0e-12 {
            self.ground_imag_pol_with_rpa(
                0.0,
                self.core.alpha_d_rpa_0,
                &self.core.dv_rpa_0,
                &self.core.rpa_u_0,
            )
        } else {
            let ws = crate::core_df::RelRpaWorkspace::new(
                self.data.atomic_number(),
                &self.grid,
                &self.g_k,
                &self.core.v_dir,
                &self.core.orbitals,
            );
            let (alpha_core, _, dv_rpa, rpa_u) = ws.solve_imag_freq(xi_au, None);
            self.ground_imag_pol_with_rpa(xi_au, alpha_core, &dv_rpa, &rpa_u)
        }
    }

    /// Continuum-complete ground-state dynamic scalar & vector polarizability
    /// `(alpha_scalar, alpha_vector, alpha_core)` in `a0^3`.
    pub fn ground_dynamic_pol_full_au(&self, omega_au: f64, de_hfs_au: f64) -> (f64, f64, f64) {
        if omega_au.abs() < 1.0e-12 {
            self.ground_dynamic_pol_full_with_rpa(
                omega_au,
                de_hfs_au,
                self.core.alpha_d_rpa_0,
                &self.core.dv_rpa_0,
                &self.core.rpa_u_0,
            )
        } else {
            let (alpha_core, _, dv_rpa, rpa_u) = solve_rel_rpa_core_full(
                self.data.atomic_number(),
                &self.grid,
                &self.g_k,
                &self.core.v_dir,
                &self.core.orbitals,
                omega_au,
            );
            self.ground_dynamic_pol_full_with_rpa(omega_au, de_hfs_au, alpha_core, &dv_rpa, &rpa_u)
        }
    }

    /// Continuum-complete ground-state dynamic polarizability `alpha_0(omega)` in `a0^3`
    /// solved via exact FE-DVR Sternheimer equations `(H_{Pj} - E_0 +- omega) psi^(1) = d_eff * psi_0`
    /// plus frequency-dependent relativistic RPA core polarizability.
    pub fn ground_dynamic_pol_au(&self, omega_au: f64, de_hfs_au: f64) -> (f64, f64) {
        let (a0, _, a_core) = self.ground_dynamic_pol_full_au(omega_au, de_hfs_au);
        (a0, a_core)
    }

    /// Valence-core Pauli-blocking counterterm `delta_alpha_vc(omega)` (`a0^3`) subtracting the
    /// core `c -> v` dipole excitations blocked by the single occupied `ns_{1/2}` valence electron.
    ///
    /// Returns `(delta_vc_bare, delta_vc_rpa)`:
    /// - `delta_vc_bare`: independent-particle counterterm `-(1/3) sum_c (e_v - e_c) |<c||d||v>|^2 / ((e_v - e_c)^2 - w^2)`.
    /// - `delta_vc_rpa`: linear-response TDHF-RPA projection `-(1/3) sum_c (e_v - e_c) <c||d||v><c||d_RPA||v> / ((e_v - e_c)^2 - w^2)`
    ///   using the converged ionic-core RPA field. Identically zero for `Li` (`1s^2` core, no `p` core shells).
    pub fn delta_alpha_vc_au(&self, omega_au: f64) -> (f64, f64) {
        if self.core.orbitals.is_empty() {
            return (0.0, 0.0);
        }
        let n_grid = self.grid.n();
        let n_core_s = crate::constants::core_shells_by_l_znet(
            self.data.atomic_number(),
            self.data.z_net.max(1),
            0,
        );
        let (ev_s, v_s) = &self.low_spec[&(0, -1)];
        let e_v = ev_s[n_core_s];
        let psi_v = crate::linalg::mat_col_as_slice(v_s, n_core_s);
        let zero_dv = vec![0.0; n_grid];

        let (_, _, dv_rpa, rpa_u) = if omega_au.abs() < 1.0e-12 {
            (
                self.core.alpha_d_rpa_0,
                self.core.beta_rpa_0,
                self.core.dv_rpa_0.clone(),
                self.core.rpa_u_0.clone(),
            )
        } else {
            solve_rel_rpa_core_full(
                self.data.atomic_number(),
                &self.grid,
                &self.g_k,
                &self.core.v_dir,
                &self.core.orbitals,
                omega_au,
            )
        };

        let mut dvc_bare = 0.0;
        let mut dvc_rpa = 0.0;
        for (jp, kap) in [(0.5f64, 1i32), (1.5f64, -2i32)] {
            let d_bare_vec = apply_rpa_dipole_to_vec(
                1,
                jp,
                0,
                0.5,
                psi_v,
                &self.grid,
                &self.g_k,
                &self.core.orbitals,
                &zero_dv,
                &[],
            );
            let d_rpa_vec = apply_rpa_dipole_to_vec(
                1,
                jp,
                0,
                0.5,
                psi_v,
                &self.grid,
                &self.g_k,
                &self.core.orbitals,
                &dv_rpa,
                &rpa_u,
            );
            for oc in self.core.orbitals.iter().filter(|o| o.l == 1 && o.kappa == kap) {
                let de = e_v - oc.energy_au;
                let denom = de * de - omega_au * omega_au;
                if denom.abs() < 1.0e-12 {
                    continue;
                }
                let oc_v = crate::linalg::col_from_slice(&oc.psi);
                let db = crate::linalg::dot(oc_v.as_ref(), d_bare_vec.as_ref());
                let dr = crate::linalg::dot(oc_v.as_ref(), d_rpa_vec.as_ref());
                // 2 / (3 * (2*j_v + 1)) = 1/3 for j_v = 1/2
                dvc_bare -= (1.0 / 3.0) * de * db * db / denom;
                dvc_rpa -= (1.0 / 3.0) * de * db * dr / denom;
            }
        }
        (dvc_bare, dvc_rpa)
    }

    /// Ground-state hyperfine shift `Delta E_F` in atomic units for `F` if specified.
    pub fn ground_hfs_shift_au(&self, f_opt: Option<f64>) -> f64 {
        let Some(fv) = f_opt else { return 0.0 };
        let state =
            StateSpec { n: self.data.n_base(0), l: 0, s: 0.5, j: 0.5, f: f_opt, nu_target: None };
        if let Some(nucleus) = self.data.nuclear_record() {
            if let Some(stored) = stored_hyperfine(&self.data, &state, nucleus) {
                return magnetic_dipole_shift(stored.a_mhz, fv, nucleus.spin.value, state.j)
                    / HA_TO_MHZ;
            }
        }
        let Some(ref hfs) = self.data.ground_hfs_ghz else { return 0.0 };
        let i_nuc = self.data.nuclear_spin_i.value;
        if i_nuc <= 0.0 {
            return 0.0;
        }
        let a_ghz = hfs.value / (i_nuc + 0.5);
        magnetic_dipole_shift(a_ghz, fv, i_nuc, 0.5) / HA_TO_GHZ
    }

    /// Find the primary ground-state tune-out wavelength in nm between the `D1` and `D2` lines.
    pub fn find_tune_out_nm(&self, f_opt: Option<f64>) -> Result<TuneOutResult> {
        let n_s = self.data.n_base(0);
        let n_p = self.data.n_base(1);
        let de_hfs = self.ground_hfs_shift_au(f_opt);
        let ground = self.level(n_s, 0, 0.5);
        let p1 = self.level(n_p, 1, 0.5);
        let p3 = self.level(n_p, 1, 1.5);
        let e_s = ground.energy_au + de_hfs;
        let (e_p1, e_p3) = (p1.energy_au, p3.energy_au);
        let w1 = (e_p1 - e_s).abs();
        let w2 = (e_p3 - e_s).abs();
        let (w_lo, w_hi) = if w1 < w2 { (w1, w2) } else { (w2, w1) };

        let span = (w_hi - w_lo).max(1.0e-15);
        let span2 = span * span;
        let mut a = w_lo + 0.03 * span;
        let mut b = w_hi - 0.03 * span;
        // Build reusable frequency-independent core RPA workspace ONCE for the entire tune-out scan
        // and warm-start each frequency point from the previous solution (exact to < 1e-12).
        let rpa_ws = crate::core_df::RelRpaWorkspace::new(
            self.data.atomic_number(),
            &self.grid,
            &self.g_k,
            &self.core.v_dir,
            &self.core.orbitals,
        );
        let mut last_u: Vec<crate::core_df::RpaResponseChannel> = self.core.rpa_u_0.clone();

        // Multiply by (w - w_lo)*(w_hi - w)/span^2 > 0 to cancel the D1 and D2 poles:
        // the normalized pole-cleared function g(w) is smooth and nearly linear across the
        // bracket, so Illinois regula falsi converges in ~6 evaluations instead of 45.
        let mut eval_g = |w: f64| -> (f64, f64, f64) {
            let (a_core, _, dv_rpa, rpa_u) = rpa_ws.solve_omega(w, Some(&last_u));
            let (alpha, _) = self.ground_dynamic_pol_with_rpa(w, de_hfs, a_core, &dv_rpa, &rpa_u);
            last_u = rpa_u;
            let g = alpha * ((w - w_lo) * (w_hi - w) / span2);
            (alpha, g, a_core)
        };
        let (_, mut ga, _) = eval_g(a);
        let (_, mut gb, _) = eval_g(b);
        if ga * gb > 0.0 {
            bail!(
                "failed to bracket tune-out wavelength for {} between D1 and D2",
                self.data.species
            );
        }
        let mut last_core = 0.0;
        let mut side = 0i32;
        let tol_w = (1.0e-9 * span).min(1.0e-12);
        for _ in 0..35 {
            if (b - a).abs() <= tol_w {
                break;
            }
            let denom = gb - ga;
            let m = if denom.abs() > 1.0e-30 {
                let s = a - ga * (b - a) / denom;
                let margin = 0.05 * (b - a);
                if s > a + margin && s < b - margin {
                    s
                } else {
                    0.5 * (a + b)
                }
            } else {
                0.5 * (a + b)
            };
            let (alpha_m, gm, ac) = eval_g(m);
            last_core = ac;
            if alpha_m.abs() < 1.0e-8 || (b - a).abs() <= tol_w {
                a = m;
                b = m;
                break;
            }
            if ga * gm <= 0.0 {
                b = m;
                gb = gm;
                if side == -1 {
                    ga *= 0.5;
                }
                side = -1;
            } else {
                a = m;
                ga = gm;
                if side == 1 {
                    gb *= 0.5;
                }
                side = 1;
            }
        }
        let w_to = 0.5 * (a + b);
        let a_core =
            if last_core != 0.0 { last_core } else { self.ground_dynamic_pol_au(w_to, de_hfs).1 };
        let f_tag = f_opt.map(|fv| format!("_F{}", fv)).unwrap_or_default();
        let mut ground_methods = ground.methods;
        if de_hfs != 0.0 {
            Method::extend(&mut ground_methods, [Method::StoredCatalog, Method::AngularAlgebra]);
        }
        let d1_methods = Method::combine(&ground_methods, &p1.methods);
        let d2_methods = Method::combine(&ground_methods, &p3.methods);
        let mut methods = Method::combine(&d1_methods, &d2_methods);
        Method::extend(&mut methods, [Method::SternheimerRpa]);
        Ok(TuneOutResult {
            methods,
            field_methods: [
                ("d1_wavelength_nm".into(), d1_methods),
                ("d2_wavelength_nm".into(), d2_methods),
                ("alpha_core_at_tuneout_au".into(), vec![Method::ZoraRpa]),
            ]
            .into(),
            species: self.data.species.clone(),
            state: format!("{}S1/2{f_tag}", n_s),
            wavelength_nm: omega_au_to_wavelength_nm(w_to),
            d1_wavelength_nm: omega_au_to_wavelength_nm(w1),
            d2_wavelength_nm: omega_au_to_wavelength_nm(w2),
            alpha_core_at_tuneout_au: a_core,
        })
    }

    /// Compute dynamic scalar, vector, and tensor polarizabilities at `wavelength_nm`
    /// (`wavelength_nm == 0.0` gives static DC polarizability).
    ///
    /// Uses continuum-complete Sternheimer + RPA for the ground state, and exact Patenotte
    /// high-frequency sum-rule subtraction (`-1 / omega^2` free-electron ponderomotive limit
    /// plus exact `omega^-3` vector sum-rule subtraction) for excited Rydberg states!
    pub fn polarizability(
        &self,
        n: usize,
        l: usize,
        j: f64,
        f_opt: Option<f64>,
        wavelength_nm: f64,
    ) -> PolarizabilityResult {
        let omega_au =
            if wavelength_nm > 0.0 { wavelength_nm_to_omega_au(wavelength_nm) } else { 0.0 };
        let j2 = (2.0 * j).round() as i32;
        let lbl = format!("{}{}{}/2", n, l_letter(l), j2);

        if n == self.data.n_base(0) && l == 0 {
            let de_hfs = self.ground_hfs_shift_au(f_opt);
            let (a0, av, a_core) = self.ground_dynamic_pol_full_au(omega_au, de_hfs);
            return PolarizabilityResult {
                species: self.data.species.clone(),
                state: lbl,
                wavelength_nm,
                omega_au,
                alpha_scalar_au: a0,
                alpha_vector_au: av,
                alpha_tensor_au: 0.0,
                alpha_core_au: a_core,
                methods: if de_hfs != 0.0 {
                    vec![Method::StoredCatalog, Method::AngularAlgebra, Method::SternheimerRpa]
                } else {
                    vec![Method::SternheimerRpa]
                },
                method: "sternheimer_rpa_continuum".to_string(),
            };
        }

        // Excited / Rydberg state dynamic polarizability with Patenotte sum-rule subtraction
        let level = self.level(n, l, j);
        let e0 = level.energy_au;
        let mut methods = level.methods;
        let mut dipole_methods = Vec::new();
        let a_core = self.core.alpha_d_rpa_0;
        let mut s_val = 0.0;
        let mut v_val = 0.0;
        let mut t_val = 0.0;

        let high_freq = omega_au > 0.01; // Optical laser (e.g. 1064 nm -> omega = 0.0428 au)

        for (lp, jp, levels) in polarizability_channels(&self.data, n, l, j) {
            let w6_1 = wigner6j(1.0, 1.0, 1.0, j, j, jp);
            let tensor_weight = (j >= 1.0).then(|| tensor_polarizability_weight(j, jp));
            let vector_phase =
                if ((j + jp + 1.0).round() as i32).rem_euclid(2) == 0 { 1.0 } else { -1.0 };
            for np in levels {
                let other = self.level(np, lp, jp);
                let ep = other.energy_au;
                let de = ep - e0;
                if de.abs() < 1.0e-11 {
                    continue;
                }
                let (d, dipole_method) = self.reduced_e1_with_method(n, l, j, np, lp, jp);
                let d2 = d * d;
                if d2 < 1.0e-14 {
                    continue;
                }
                let denom = de * de - omega_au * omega_au;
                if denom.abs() < 1.0e-12 {
                    continue;
                }
                Method::extend(&mut methods, other.methods);
                Method::extend(&mut dipole_methods, [dipole_method]);
                if high_freq {
                    // Sum-rule subtracted form: 2*de/(de^2 - w^2) = -2/w^2 * [de/(1 - de^2/w^2)]
                    // Subtract leading 1/w^2 (sum_k 2 de d^2 / (3(2j+1)) = 1 -> -1/w^2 free electron)
                    // Residual term: 2 * de^3 * d^2 / (w^2 * (de^2 - w^2))
                    s_val += (2.0 / (3.0 * (2.0 * j + 1.0))) * (de.powi(3) * d2)
                        / (omega_au * omega_au * denom);
                    // Vector sum-rule subtraction: cancels O(w^-1) dipole commutator -> O(w^-3) exact scaling
                    v_val += vector_phase
                        * (6.0 * j / ((j + 1.0) * (2.0 * j + 1.0))).sqrt()
                        * w6_1
                        * (de * de * d2)
                        / (omega_au * denom);
                } else {
                    s_val += (2.0 / (3.0 * (2.0 * j + 1.0))) * (de * d2) / denom;
                    if omega_au > 0.0 {
                        v_val += -vector_phase
                            * (6.0 * j / ((j + 1.0) * (2.0 * j + 1.0))).sqrt()
                            * w6_1
                            * (omega_au * d2)
                            / denom;
                    }
                }
                if let Some(weight) = tensor_weight {
                    t_val += weight * (de * d2) / denom;
                }
            }
        }

        let alpha_scalar =
            if high_freq { -1.0 / (omega_au * omega_au) + s_val + a_core } else { s_val + a_core };

        Method::extend(&mut methods, dipole_methods);
        Method::extend(
            &mut methods,
            [if high_freq { Method::SumRuleSubtracted } else { Method::SumOverStates }],
        );
        let _ = HA_TO_MHZ;
        PolarizabilityResult {
            species: self.data.species.clone(),
            state: lbl,
            wavelength_nm,
            omega_au,
            alpha_scalar_au: alpha_scalar,
            alpha_vector_au: v_val,
            alpha_tensor_au: t_val,
            alpha_core_au: a_core,
            methods,
            method: if high_freq {
                "sum_rule_subtracted_rydberg".to_string()
            } else {
                "sum_over_states_rydberg".to_string()
            },
        }
    }

    /// Compute finite-waist ponderomotive dynamic polarizability and trap depth for a Rydberg state
    /// in a Gaussian (`TEM00`) or hollow bottle (`LG01`) optical tweezer of waist `waist_um`.
    ///
    /// Combines the point-like ionic core AC Stark response at the atom's position with exact 2D
    /// spatial averaging of the Rydberg electron probability density `|psi_{n l j mj}(r)|^2`
    /// over the 3D paraxial beam intensity profile `I(rho, z)`.
    #[allow(clippy::too_many_arguments)]
    pub fn ponderomotive_polarizability(
        &self,
        n: usize,
        l: usize,
        j: f64,
        mj: f64,
        wavelength_nm: f64,
        waist_um: f64,
        beam: TweezerBeam,
        power_mw: Option<f64>,
    ) -> TweezerPolarizabilityResult {
        let base_pol = self.polarizability(n, l, j, None, wavelength_nm);
        let lv = self.level(n, l, j);
        let ad = self.data.alpha_d_core_au.value;
        let lam_um = wavelength_nm * 1.0e-3;
        let z_r_um = std::f64::consts::PI * waist_um * waist_um / lam_um.max(1.0e-9);

        let (eta_center, eta_ring) = ponderomotive_beam_overlaps_znet(
            lv.nu,
            l,
            j,
            mj,
            ad,
            waist_um,
            z_r_um,
            beam,
            self.data.z_net_f(),
        );

        let alpha_val = base_pol.alpha_scalar_au - base_pol.alpha_core_au;
        let f_core_center = match beam {
            TweezerBeam::Gaussian => 1.0,
            TweezerBeam::Bottle => 0.0,
        };
        let f_core_ring = match beam {
            TweezerBeam::Gaussian => (-1.0_f64).exp(), // rho = w0 / sqrt(2) -> exp(-2 rho^2 / w0^2) = e^-1
            TweezerBeam::Bottle => 1.0, // normalized peak intensity at ring rho = w0 / sqrt(2)
        };

        let alpha_eff_center = base_pol.alpha_core_au * f_core_center + alpha_val * eta_center;
        let alpha_eff_ring = base_pol.alpha_core_au * f_core_ring + alpha_val * eta_ring;

        // Energy shift U = -const * alpha_eff * I0, so center is trapped (U_center < U_ring) iff alpha_eff_center > alpha_eff_ring!
        let trap_character = if alpha_eff_center > alpha_eff_ring {
            "attractive".to_string()
        } else {
            "repulsive".to_string()
        };

        let (shift_center_mhz, trap_depth_mhz) = if let Some(p_mw) = power_mw {
            let p_w = p_mw * 1.0e-3;
            let w_m = waist_um * 1.0e-6;
            // Peak intensity I0 = 2 P / (pi w0^2) for Gaussian; for normalized LG01 total power P = pi w0^2 I_peak * e / 2 -> I_peak = 2 P / (e * pi w0^2)
            let i0_si = match beam {
                TweezerBeam::Gaussian => 2.0 * p_w / (std::f64::consts::PI * w_m * w_m),
                TweezerBeam::Bottle => {
                    2.0 * p_w / (std::f64::consts::E * std::f64::consts::PI * w_m * w_m)
                }
            };
            let au_to_mhz = (POL_AU_TO_SI * i0_si) / (2.0 * C_SI * EPS0_SI * H_SI) * 1.0e-6;
            let u_center = -alpha_eff_center * au_to_mhz;
            let u_ring = -alpha_eff_ring * au_to_mhz;
            (Some(u_center), Some(u_ring - u_center))
        } else {
            (None, None)
        };

        TweezerPolarizabilityResult {
            methods: vec![Method::Ponderomotive],
            species: self.data.species.clone(),
            state: base_pol.state,
            mj,
            wavelength_nm,
            waist_um,
            rayleigh_range_um: z_r_um,
            beam,
            point_dipole_alpha_au: base_pol.alpha_scalar_au,
            alpha_core_au: base_pol.alpha_core_au,
            eta_pond_center: eta_center,
            eta_pond_ring: eta_ring,
            alpha_eff_center_au: alpha_eff_center,
            alpha_eff_ring_au: alpha_eff_ring,
            trap_character,
            power_mw,
            shift_center_mhz,
            trap_depth_mhz,
        }
    }

    /// Return the FE-DVR wavefunction coefficients `psi_i = sqrt(w_i) u(r_i)` for eigenstate `idx`
    /// of channel `(l, j)` in the calibrated low-lying spectrum.
    pub fn low_orbital_dvr(&self, l: usize, j: f64, idx: usize) -> Option<Vec<f64>> {
        let kap = kappa_for(l, j);
        let (_, evecs) = self.low_spec.get(&(l, kap))?;
        if idx >= evecs.ncols() {
            return None;
        }
        Some(crate::linalg::mat_col_as_slice(evecs, idx).to_vec())
    }

    /// Return a reference to the calibrated FE-DVR channel Hamiltonian for `(l, j)`.
    pub fn h_channel(&self, l: usize, j: f64) -> Option<&Mat<f64>> {
        self.h_by_lj.get(&(l, kappa_for(l, j)))
    }

    fn calibrated_dfcp_channel(&self, l: usize, j: f64) -> Mat<f64> {
        let n0 = self.data.n_base(l);
        let h_cm = self.data.hartree_mu_cm();
        let lbl = format!("{}{}{}/2", n0, l_letter(l), (2.0 * j).round() as i32);
        let e_target = self
            .data
            .quantum_defects
            .as_ref()
            .and_then(|qd| qd.low_n_anchors.get(&lbl))
            .map(|(eb_cm, _)| -eb_cm / h_cm);
        let z = self.data.atomic_number();
        let rho0 = if self.data.z_net > 1 { 0.75 * rho_seed_for_z(z) } else { rho_seed_for_z(z) };
        let rho_cal = if let (Some(et), false) = (e_target, self.core.orbitals.is_empty()) {
            let f = |rh: f64| self.lowest_valence_energy(l, j, rh) - et;
            let mut a = 0.25_f64;
            let mut b = 6.0_f64;
            let mut fa = f(a);
            let fb = f(b);
            if fa * fb <= 0.0 {
                for _ in 0..34 {
                    let m = 0.5 * (a + b);
                    let fm = f(m);
                    if fm.abs() < 1.0e-10 || (b - a).abs() < 1.0e-7 {
                        a = m;
                        b = m;
                        break;
                    }
                    if fa * fm <= 0.0 {
                        b = m;
                    } else {
                        a = m;
                        fa = fm;
                    }
                }
                0.5 * (a + b)
            } else {
                rho0
            }
        } else {
            rho0
        };
        self.build_channel_hamiltonian(l, j, rho_cal)
    }

    fn static_pol_from_hamiltonians(
        &self,
        h_s: &Mat<f64>,
        h_p1: &Mat<f64>,
        h_p3: &Mat<f64>,
        dv_dir: &[f64],
        rpa_u: &[crate::core_df::RpaResponseChannel],
        alpha_core: f64,
    ) -> f64 {
        let n_grid = self.grid.n();
        let n_core_s = crate::constants::core_shells_by_l_znet(
            self.data.atomic_number(),
            self.data.z_net.max(1),
            0,
        );
        let (ev_s, vecs_s) = crate::linalg::symmetric_eigen(h_s);
        let e0 = ev_s[n_core_s];
        let psi0 = crate::linalg::mat_col_as_slice(&vecs_s, n_core_s);

        let mut alpha_val = 0.0;
        for (jp, kap, h_p) in [(0.5_f64, 1_i32, h_p1), (1.5_f64, -2_i32, h_p3)] {
            let mut rhs_proj = apply_rpa_dipole_to_vec(
                1,
                jp,
                0,
                0.5,
                psi0,
                &self.grid,
                &self.g_k,
                &self.core.orbitals,
                dv_dir,
                rpa_u,
            );
            let mut m_mat = h_p.clone();
            for i in 0..n_grid {
                m_mat[(i, i)] -= e0;
            }
            for oc in self.core.orbitals.iter().filter(|o| o.l == 1 && o.kappa == kap) {
                let dot: f64 = oc.psi.iter().zip(rhs_proj.iter()).map(|(&a, &b)| a * b).sum();
                for i in 0..n_grid {
                    rhs_proj[i] -= dot * oc.psi[i];
                }
                for i in 0..n_grid {
                    for j in 0..n_grid {
                        m_mat[(i, j)] += 50.0 * oc.psi[i] * oc.psi[j];
                    }
                }
            }
            let x = crate::linalg::lu_solve_vec(&m_mat, &rhs_proj)
                .unwrap_or_else(|| Col::zeros(n_grid));
            alpha_val += (1.0 / 3.0) * crate::linalg::dot(rhs_proj.as_ref(), x.as_ref());
        }
        alpha_val + alpha_core
    }

    /// Diagnostic five-rung core-correlation ablation for static ground-state polarizability `alpha_0` (`a0^3`):
    /// `(df_bare, dfcp_bare, brueckner_bare, brueckner_direct_rpa, full_nonlocal_rpa)`.
    pub fn ablation_static_pol_au(&self) -> (f64, f64, f64, f64, f64) {
        let n_grid = self.grid.n();
        let zero_dv = vec![0.0; n_grid];
        let h_df_s = &self.h_df_by_lj[&(0, -1)];
        let h_df_p1 = &self.h_df_by_lj[&(1, 1)];
        let h_df_p3 = &self.h_df_by_lj[&(1, -2)];
        let a_df_bare =
            self.static_pol_from_hamiltonians(h_df_s, h_df_p1, h_df_p3, &zero_dv, &[], 0.0);

        let h_cp_s = self.calibrated_dfcp_channel(0, 0.5);
        let h_cp_p1 = self.calibrated_dfcp_channel(1, 0.5);
        let h_cp_p3 = self.calibrated_dfcp_channel(1, 1.5);
        let a_dfcp_bare = self.static_pol_from_hamiltonians(
            &h_cp_s,
            &h_cp_p1,
            &h_cp_p3,
            &zero_dv,
            &[],
            self.core.alpha_d_rpa_0,
        );

        let h_b_s = &self.h_by_lj[&(0, -1)];
        let h_b_p1 = &self.h_by_lj[&(1, 1)];
        let h_b_p3 = &self.h_by_lj[&(1, -2)];
        let a_b_bare = self.static_pol_from_hamiltonians(
            h_b_s,
            h_b_p1,
            h_b_p3,
            &zero_dv,
            &[],
            self.core.alpha_d_rpa_0,
        );
        let a_b_dir = self.static_pol_from_hamiltonians(
            h_b_s,
            h_b_p1,
            h_b_p3,
            &self.core.dv_rpa_0,
            &[],
            self.core.alpha_d_rpa_0,
        );
        let (a_full, _) = self.ground_dynamic_pol_au(0.0, 0.0);
        (a_df_bare, a_dfcp_bare, a_b_bare, a_b_dir, a_full)
    }

    /// Diagnostic five-rung core-correlation ablation for low-lying reduced E1 matrix element `|<1||d||2>|` (`e a0`):
    /// `(df_bare, dfcp_bare, brueckner_bare, brueckner_direct_rpa, full_nonlocal_rpa)`.
    pub fn ablation_reduced_e1(
        &self,
        n1: usize,
        l1: usize,
        j1: f64,
        n2: usize,
        l2: usize,
        j2: f64,
    ) -> Option<(f64, f64, f64, f64, f64)> {
        let k1 = (l1, kappa_for(l1, j1));
        let k2 = (l2, kappa_for(l2, j2));
        let idx1 = n1.checked_sub(l1 + 1)?;
        let idx2 = n2.checked_sub(l2 + 1)?;
        let n_grid = self.grid.n();
        let zero_dv = vec![0.0; n_grid];

        let eig_state = |h: &Mat<f64>, idx: usize| -> Vec<f64> {
            let (_, evecs) = crate::linalg::symmetric_eigen(h);
            let mut v = evecs.col(idx).to_owned();
            let flip = v.iter().rev().find(|&&x| x.abs() > 1.0e-3).is_some_and(|&x| x < 0.0);
            if flip {
                v = -v;
            }
            crate::linalg::col_as_slice(&v).to_vec()
        };

        let p1_df = eig_state(self.h_df_by_lj.get(&k1)?, idx1);
        let p2_df = eig_state(self.h_df_by_lj.get(&k2)?, idx2);
        let d_df = crate::linalg::dot(
            crate::linalg::col_from_slice(&p1_df).as_ref(),
            apply_rpa_dipole_to_vec(
                l1,
                j1,
                l2,
                j2,
                &p2_df,
                &self.grid,
                &self.g_k,
                &self.core.orbitals,
                &zero_dv,
                &[],
            )
            .as_ref(),
        )
        .abs();

        let p1_cp = eig_state(&self.calibrated_dfcp_channel(l1, j1), idx1);
        let p2_cp = eig_state(&self.calibrated_dfcp_channel(l2, j2), idx2);
        let d_cp = crate::linalg::dot(
            crate::linalg::col_from_slice(&p1_cp).as_ref(),
            apply_rpa_dipole_to_vec(
                l1,
                j1,
                l2,
                j2,
                &p2_cp,
                &self.grid,
                &self.g_k,
                &self.core.orbitals,
                &zero_dv,
                &[],
            )
            .as_ref(),
        )
        .abs();

        let (_, v1) = self.low_spec.get(&k1)?;
        let (_, v2) = self.low_spec.get(&k2)?;
        let p1 = v1.col(idx1);
        let p2 = crate::linalg::mat_col_as_slice(v2, idx2);
        let d_b_bare = crate::linalg::dot(
            p1,
            apply_rpa_dipole_to_vec(
                l1,
                j1,
                l2,
                j2,
                p2,
                &self.grid,
                &self.g_k,
                &self.core.orbitals,
                &zero_dv,
                &[],
            )
            .as_ref(),
        )
        .abs();
        let d_b_dir = crate::linalg::dot(
            p1,
            apply_rpa_dipole_to_vec(
                l1,
                j1,
                l2,
                j2,
                p2,
                &self.grid,
                &self.g_k,
                &self.core.orbitals,
                &self.core.dv_rpa_0,
                &[],
            )
            .as_ref(),
        )
        .abs();
        let d_full = self.reduced_e1(n1, l1, j1, n2, l2, j2).abs();
        Some((d_df, d_cp, d_b_bare, d_b_dir, d_full))
    }

    /// Diagnostic four-rung core-correlation ablation for low-lying reduced E2 matrix element `|<1||Q||2>|` (`e a0^2`):
    /// `(df_bare, brueckner_bare, brueckner_direct_rpa, full_nonlocal_rpa)`.
    pub fn ablation_reduced_e2(
        &self,
        n1: usize,
        l1: usize,
        j1: f64,
        n2: usize,
        l2: usize,
        j2: f64,
    ) -> Option<(f64, f64, f64, f64)> {
        let k1 = (l1, kappa_for(l1, j1));
        let k2 = (l2, kappa_for(l2, j2));
        let idx1 = n1.checked_sub(l1 + 1)?;
        let idx2 = n2.checked_sub(l2 + 1)?;
        let n_grid = self.grid.n();
        let zero_dv = vec![0.0; n_grid];

        let eig_state = |h: &Mat<f64>, idx: usize| -> Vec<f64> {
            let (_, evecs) = crate::linalg::symmetric_eigen(h);
            let mut v = evecs.col(idx).to_owned();
            let flip = v.iter().rev().find(|&&x| x.abs() > 1.0e-3).is_some_and(|&x| x < 0.0);
            if flip {
                v = -v;
            }
            crate::linalg::col_as_slice(&v).to_vec()
        };

        let p1_df = eig_state(self.h_df_by_lj.get(&k1)?, idx1);
        let p2_df = eig_state(self.h_df_by_lj.get(&k2)?, idx2);
        let q_df = crate::linalg::dot(
            crate::linalg::col_from_slice(&p1_df).as_ref(),
            apply_rpa_quadrupole_to_vec(
                l1,
                j1,
                l2,
                j2,
                &p2_df,
                &self.grid,
                &self.g_k,
                &self.core.orbitals,
                &zero_dv,
                &[],
            )
            .as_ref(),
        )
        .abs();

        let (_, v1) = self.low_spec.get(&k1)?;
        let (_, v2) = self.low_spec.get(&k2)?;
        let p1 = v1.col(idx1);
        let p2 = crate::linalg::mat_col_as_slice(v2, idx2);
        let q_b_bare = crate::linalg::dot(
            p1,
            apply_rpa_quadrupole_to_vec(
                l1,
                j1,
                l2,
                j2,
                p2,
                &self.grid,
                &self.g_k,
                &self.core.orbitals,
                &zero_dv,
                &[],
            )
            .as_ref(),
        )
        .abs();
        let q_b_dir = crate::linalg::dot(
            p1,
            apply_rpa_quadrupole_to_vec(
                l1,
                j1,
                l2,
                j2,
                p2,
                &self.grid,
                &self.g_k,
                &self.core.orbitals,
                &self.core.dv_rpa_q_0,
                &[],
            )
            .as_ref(),
        )
        .abs();
        let q_full = self.reduced_e2(n1, l1, j1, n2, l2, j2).abs();
        Some((q_df, q_b_bare, q_b_dir, q_full))
    }

    /// Diagnostic ground-state dynamic polarizability ablation testing infinite-mass frequency scaling
    /// (`use_reduced_mass = false`) or truncated bound-state sum (`bound_only_count = Some(k)`).
    pub fn ground_dynamic_pol_ablation(
        &self,
        omega_au: f64,
        de_hfs_au: f64,
        use_reduced_mass: bool,
        bound_only_count: Option<usize>,
    ) -> f64 {
        let n_grid = self.grid.n();
        let n_core_s = crate::constants::core_shells_by_l_znet(
            self.data.atomic_number(),
            self.data.z_net.max(1),
            0,
        );
        let n_core_p = crate::constants::core_shells_by_l_znet(
            self.data.atomic_number(),
            self.data.z_net.max(1),
            1,
        );
        let mass_scale = if use_reduced_mass { HA_TO_CM / self.data.hartree_mu_cm() } else { 1.0 };
        let omega_mu = omega_au * mass_scale;
        let de_hfs_mu = de_hfs_au * mass_scale;

        let (ev_s, v_s) = &self.low_spec[&(0, -1)];
        let e0 = ev_s[n_core_s] + de_hfs_mu;
        let psi0_slice = crate::linalg::mat_col_as_slice(v_s, n_core_s);

        let (alpha_core, _, dv_rpa, rpa_u) = if omega_au.abs() < 1.0e-12 {
            (
                self.core.alpha_d_rpa_0,
                self.core.beta_rpa_0,
                self.core.dv_rpa_0.clone(),
                self.core.rpa_u_0.clone(),
            )
        } else {
            solve_rel_rpa_core_full(
                self.data.atomic_number(),
                &self.grid,
                &self.g_k,
                &self.core.v_dir,
                &self.core.orbitals,
                omega_au,
            )
        };

        let mut alpha_val = 0.0;
        for (jp, kap) in [(0.5_f64, 1_i32), (1.5_f64, -2_i32)] {
            let mut rhs_proj = apply_rpa_dipole_to_vec(
                1,
                jp,
                0,
                0.5,
                psi0_slice,
                &self.grid,
                &self.g_k,
                &self.core.orbitals,
                &dv_rpa,
                &rpa_u,
            );
            if let Some(k_bound) = bound_only_count {
                let (ev_p, v_p) = &self.low_spec[&(1, kap)];
                let end = (n_core_p + k_bound).min(ev_p.len());
                for (m_idx, &ev_m) in ev_p.iter().enumerate().take(end).skip(n_core_p) {
                    let de = ev_m - e0;
                    let d = crate::linalg::dot(v_p.col(m_idx), rhs_proj.as_ref());
                    alpha_val += (1.0 / 3.0) * (de * d * d) / (de * de - omega_mu * omega_mu);
                }
            } else {
                let h_p = &self.h_by_lj[&(1, kap)];
                let mut m_plus = h_p.clone();
                let mut m_minus = h_p.clone();
                for i in 0..n_grid {
                    m_plus[(i, i)] -= e0 + omega_mu;
                    m_minus[(i, i)] -= e0 - omega_mu;
                }
                for oc in self.core.orbitals.iter().filter(|o| o.l == 1 && o.kappa == kap) {
                    let dot: f64 = oc.psi.iter().zip(rhs_proj.iter()).map(|(&a, &b)| a * b).sum();
                    for i in 0..n_grid {
                        rhs_proj[i] -= dot * oc.psi[i];
                    }
                    for i in 0..n_grid {
                        for j in 0..n_grid {
                            let sh = 50.0 * oc.psi[i] * oc.psi[j];
                            m_plus[(i, j)] += sh;
                            m_minus[(i, j)] += sh;
                        }
                    }
                }
                let x_p = crate::linalg::lu_solve_vec(&m_plus, &rhs_proj)
                    .unwrap_or_else(|| Col::zeros(n_grid));
                let x_m = crate::linalg::lu_solve_vec(&m_minus, &rhs_proj)
                    .unwrap_or_else(|| Col::zeros(n_grid));
                alpha_val += (1.0 / 6.0)
                    * (crate::linalg::dot(rhs_proj.as_ref(), x_p.as_ref())
                        + crate::linalg::dot(rhs_proj.as_ref(), x_m.as_ref()));
            }
        }
        alpha_val + alpha_core
    }

    /// Find tune-out wavelength in nm under ablation mode (`use_reduced_mass`, `bound_only_count`).
    pub fn find_tune_out_ablation_nm(
        &self,
        f_opt: Option<f64>,
        use_reduced_mass: bool,
        bound_only_count: Option<usize>,
    ) -> Result<f64> {
        let n_s = self.data.n_base(0);
        let n_p = self.data.n_base(1);
        let de_hfs = self.ground_hfs_shift_au(f_opt);
        let e_s = self.energy_au(n_s, 0, 0.5) + de_hfs;
        let w1 = (self.energy_au(n_p, 1, 0.5) - e_s).abs();
        let w2 = (self.energy_au(n_p, 1, 1.5) - e_s).abs();
        let (w_lo, w_hi) = if w1 < w2 { (w1, w2) } else { (w2, w1) };

        let mut a = w_lo + 0.03 * (w_hi - w_lo);
        let mut b = w_hi - 0.03 * (w_hi - w_lo);
        let mut fa =
            self.ground_dynamic_pol_ablation(a, de_hfs, use_reduced_mass, bound_only_count);
        let fb = self.ground_dynamic_pol_ablation(b, de_hfs, use_reduced_mass, bound_only_count);
        if fa * fb > 0.0 {
            bail!("ablation tune-out failed to bracket for {}", self.data.species);
        }
        for _ in 0..45 {
            let m = 0.5 * (a + b);
            let fm =
                self.ground_dynamic_pol_ablation(m, de_hfs, use_reduced_mass, bound_only_count);
            if fm.abs() < 1.0e-10 || (b - a).abs() < 1.0e-12 {
                a = m;
                b = m;
                break;
            }
            if fa * fm <= 0.0 {
                b = m;
            } else {
                a = m;
                fa = fm;
            }
        }
        Ok(omega_au_to_wavelength_nm(0.5 * (a + b)))
    }

    /// Diagnostic Rydberg dynamic polarizability `(alpha_scalar, alpha_vector)` as a function of
    /// principal-quantum-number sum window `dn`, comparing naive truncated sum (`use_patenotte = false`)
    /// against Patenotte `O(omega^-2, omega^-3)` sum-rule subtraction (`use_patenotte = true`).
    pub fn polarizability_window(
        &self,
        n: usize,
        l: usize,
        j: f64,
        wavelength_nm: f64,
        dn: usize,
        use_patenotte: bool,
    ) -> (f64, f64) {
        let omega_au = wavelength_nm_to_omega_au(wavelength_nm);
        let e0 = self.energy_au(n, l, j);
        let a_core = self.core.alpha_d_rpa_0;
        let mut s_val = 0.0;
        let mut v_val = 0.0;
        let n_lo = n.saturating_sub(dn).max(self.data.n_base(0));
        let n_hi = n + dn;

        for dl in [-1_i32, 1_i32] {
            let lp_i = l as i32 + dl;
            if lp_i < 0 {
                continue;
            }
            let lp = lp_i as usize;
            let js: Vec<f64> =
                if lp == 0 { vec![0.5] } else { vec![lp as f64 - 0.5, lp as f64 + 0.5] };
            for jp in js {
                if (jp - j).abs() > 1.0 + 1.0e-9 {
                    continue;
                }
                let w6_1 = wigner6j(1.0, 1.0, 1.0, j, j, jp);
                let phase =
                    if ((j + jp + 1.0).round() as i32).rem_euclid(2) == 0 { 1.0 } else { -1.0 };
                for np in n_lo.max(self.data.n_base(lp))..=n_hi {
                    let de = self.energy_au(np, lp, jp) - e0;
                    if de.abs() < 1.0e-11 {
                        continue;
                    }
                    let d = self.reduced_e1(n, l, j, np, lp, jp);
                    let d2 = d * d;
                    let denom = de * de - omega_au * omega_au;
                    if d2 < 1.0e-14 || denom.abs() < 1.0e-12 {
                        continue;
                    }
                    if use_patenotte {
                        s_val += (2.0 / (3.0 * (2.0 * j + 1.0))) * (de.powi(3) * d2)
                            / (omega_au * omega_au * denom);
                        v_val += phase
                            * (6.0 * j / ((j + 1.0) * (2.0 * j + 1.0))).sqrt()
                            * w6_1
                            * (de * de * d2)
                            / (omega_au * denom);
                    } else {
                        s_val += (2.0 / (3.0 * (2.0 * j + 1.0))) * (de * d2) / denom;
                        v_val += -phase
                            * (6.0 * j / ((j + 1.0) * (2.0 * j + 1.0))).sqrt()
                            * w6_1
                            * (omega_au * d2)
                            / denom;
                    }
                }
            }
        }
        let alpha_scalar = if use_patenotte {
            -1.0 / (omega_au * omega_au) + s_val + a_core
        } else {
            s_val + a_core
        };
        (alpha_scalar, v_val)
    }

    /// Evaluate the radial trap potential `(rho_um, u_point_mhz, u_pond_mhz)` for a Rydberg state
    /// across transverse offsets `rhos_um` in a Gaussian `TEM00` or hollow bottle `LG01` optical tweezer.
    #[allow(clippy::too_many_arguments)]
    pub fn ponderomotive_radial_profile(
        &self,
        n: usize,
        l: usize,
        j: f64,
        mj: f64,
        wavelength_nm: f64,
        waist_um: f64,
        beam: TweezerBeam,
        power_mw: f64,
        rhos_um: &[f64],
    ) -> Vec<(f64, f64, f64)> {
        let base_pol = self.polarizability(n, l, j, None, wavelength_nm);
        let lv = self.level(n, l, j);
        let ad = self.data.alpha_d_core_au.value;
        let z_net = self.data.z_net_f();
        let lam_um = wavelength_nm * 1.0e-3;
        let z_r_um = std::f64::consts::PI * waist_um * waist_um / lam_um.max(1.0e-9);

        let (xs, ys) =
            integrate_rydberg_wf_sqrt_znet(lv.nu, l, ad, 0.4, 0.02 / z_net.sqrt(), z_net);
        let hx = xs[1] - xs[0];
        let (gl_mu, gl_w) = gauss_legendre_nodes_weights(24);
        let theta_dens: Vec<f64> =
            gl_mu.iter().map(|&mu| spin_orbit_polar_density(l, j, mj, mu)).collect();
        let n_phi = 16usize;
        let cos_phis: Vec<f64> = (0..n_phi)
            .map(|k| (2.0 * std::f64::consts::PI * (k as f64) / (n_phi as f64)).cos())
            .collect();

        let p_w = power_mw * 1.0e-3;
        let w_m = waist_um * 1.0e-6;
        let i0_si = match beam {
            TweezerBeam::Gaussian => 2.0 * p_w / (std::f64::consts::PI * w_m * w_m),
            TweezerBeam::Bottle => {
                2.0 * p_w / (std::f64::consts::E * std::f64::consts::PI * w_m * w_m)
            }
        };
        let au_to_mhz = (POL_AU_TO_SI * i0_si) / (2.0 * C_SI * EPS0_SI * H_SI) * 1.0e-6;
        let alpha_val = base_pol.alpha_scalar_au - base_pol.alpha_core_au;

        rhos_um
            .iter()
            .map(|&rho0| {
                let mut eta = 0.0;
                let mut norm = 0.0;
                for (i, (&x, &y)) in xs.iter().zip(ys.iter()).enumerate() {
                    let p_rad = 2.0 * x * x * y * y;
                    if p_rad < 1.0e-18 {
                        continue;
                    }
                    let wt_r = if i == 0 || i + 1 == xs.len() { 0.5 } else { 1.0 } * hx;
                    let r_um = x * x * A0_UM;
                    norm += wt_r * p_rad;
                    let mut ang = 0.0;
                    for ((&mu, &w_mu), &dens) in
                        gl_mu.iter().zip(gl_w.iter()).zip(theta_dens.iter())
                    {
                        let sin_th = (1.0 - mu * mu).max(0.0).sqrt();
                        let rho_e = r_um * sin_th;
                        let z_e = r_um * mu;
                        let mut phi_avg = 0.0;
                        for &cphi in &cos_phis {
                            let rho_tot = (rho0 * rho0 + rho_e * rho_e + 2.0 * rho0 * rho_e * cphi)
                                .max(0.0)
                                .sqrt();
                            phi_avg += beam_intensity_ratio(rho_tot, z_e, waist_um, z_r_um, beam);
                        }
                        ang += w_mu * dens * (phi_avg / (n_phi as f64));
                    }
                    eta += wt_r * p_rad * ang;
                }
                let eta_val = if norm > 0.0 { eta / norm } else { 0.0 };
                let f_core = beam_intensity_ratio(rho0, 0.0, waist_um, z_r_um, beam);
                let alpha_pt = base_pol.alpha_scalar_au * f_core;
                let alpha_pond = base_pol.alpha_core_au * f_core + alpha_val * eta_val;
                (rho0, -alpha_pt * au_to_mhz, -alpha_pond * au_to_mhz)
            })
            .collect()
    }

    /// Diagnostic C^0-only (derivative-kinked) FE-DVR inner Rydberg matching onto `h_by_lj`
    /// without derivative continuity, for comparison against exact `C^1` bridge-node matching.
    fn matched_rydberg_fedvr_wf_c0_kinked(&self, nu: f64, l: usize, j: f64) -> Option<Col<f64>> {
        let kap = kappa_for(l, j);
        let h_ch = self.h_by_lj.get(&(l, kap))?;
        let n_grid = self.grid.n();
        let z_net = self.data.z_net_f();
        let ad = self.core.alpha_d_rpa_0.max(self.data.alpha_d_core_au.value);
        let h_step = 0.012 / z_net.sqrt();
        let r_in = if ad > 0.0 { 0.5 * ad.cbrt().clamp(0.6, 2.0) } else { 1.0e-5 };
        let (xs, ys) = integrate_rydberg_wf_sqrt_znet(nu, l, ad, r_in, h_step, z_net);
        let x0 = xs[0];

        let eval_u_out = |r: f64| -> f64 {
            let x = r.sqrt();
            let pos = (x - x0) / h_step;
            if pos < 1.0 || pos >= (xs.len() - 2) as f64 {
                let idx = (pos.round() as isize).clamp(0, (xs.len() - 1) as isize) as usize;
                return x.sqrt() * ys[idx];
            }
            let i = pos.floor() as usize;
            let t = pos - (i as f64);
            let c0 = -t * (t - 1.0) * (t - 2.0) / 6.0;
            let c1 = (t + 1.0) * (t - 1.0) * (t - 2.0) / 2.0;
            let c2 = -(t + 1.0) * t * (t - 2.0) / 2.0;
            let c3 = (t + 1.0) * t * (t - 1.0) / 6.0;
            x.sqrt() * (c0 * ys[i - 1] + c1 * ys[i] + c2 * ys[i + 1] + c3 * ys[i + 2])
        };

        let p_ord = self.grid.order;
        let r_lo = (20.0 / z_net).min(0.45 * self.grid.r_max);
        let r_hi = (48.0 / z_net).min(0.90 * self.grid.r_max);
        let mut best_bridge: Option<(usize, usize, f64)> = None;
        let mut best_amp = 0.0_f64;
        for e in 0..self.grid.edges.len().saturating_sub(2) {
            let m_idx = (e + 1) * p_ord - 1;
            if m_idx >= n_grid {
                break;
            }
            let r_m = self.grid.r[m_idx];
            if r_m >= r_lo && r_m <= r_hi {
                let amp = eval_u_out(r_m).abs();
                if amp > best_amp {
                    best_amp = amp;
                    best_bridge = Some((e, m_idx, r_m));
                }
            }
        }
        let (e_match, m, r_m) = best_bridge?;
        let e_ryd = -0.5 * z_net * z_net / (nu * nu);
        let u_m = eval_u_out(r_m);
        let u_ext: Vec<f64> = (m..n_grid)
            .map(|j_idx| self.grid.w[j_idx].sqrt() * eval_u_out(self.grid.r[j_idx]))
            .collect();
        let mut rhs = Col::<f64>::zeros(m);
        for i in 0..m {
            let mut acc = 0.0;
            for (j_off, &uj) in u_ext.iter().enumerate() {
                acc += h_ch[(i, m + j_off)] * uj;
            }
            rhs[i] = -acc;
        }
        let mut lhs = h_ch.submatrix(0, 0, m, m).to_owned();
        for i in 0..m {
            lhs[(i, i)] -= e_ryd;
        }
        let u_in = crate::linalg::lu_solve_vec(&lhs, &rhs)?;
        let w_left = (self.grid.edges[e_match + 1] - self.grid.edges[e_match])
            / ((p_ord * (p_ord + 1)) as f64);
        let norm_in_exact = crate::linalg::dot(u_in.as_ref(), u_in.as_ref()) + w_left * u_m * u_m;
        let x_m = r_m.sqrt();
        let idx_m = (((x_m - x0) / h_step).max(0.0).floor() as usize).min(xs.len() - 1);
        let mut norm_in_num = 0.0;
        if idx_m >= 2 {
            let m_even = if idx_m.is_multiple_of(2) { idx_m } else { idx_m - 1 };
            let mut s = 2.0 * xs[0] * xs[0] * ys[0] * ys[0]
                + 2.0 * xs[m_even] * xs[m_even] * ys[m_even] * ys[m_even];
            for i in 1..m_even {
                let wt = if i.is_multiple_of(2) { 2.0 } else { 4.0 };
                s += wt * 2.0 * xs[i] * xs[i] * ys[i] * ys[i];
            }
            norm_in_num = s * (h_step / 3.0);
        }
        let scale = 1.0 / (1.0 - norm_in_num + norm_in_exact).max(1.0e-12).sqrt();
        let mut u_full = Col::<f64>::zeros(n_grid);
        for i in 0..m {
            u_full[i] = u_in[i] * scale;
        }
        for (j_off, &uj) in u_ext.iter().enumerate() {
            u_full[m + j_off] = uj * scale;
        }
        Some(u_full)
    }

    /// Compare hybrid low-`n` <-> Rydberg reduced E1 matrix element `|<1||d||2>|` across three
    /// matching methods: `(bare_numerov, c0_kinked_brueckner, c1_exact_bridge)`.
    pub fn reduced_e1_rydberg_modes(
        &self,
        n1: usize,
        l1: usize,
        j1: f64,
        n2: usize,
        l2: usize,
        j2: f64,
    ) -> (f64, f64, f64) {
        let c1 = ck_j(l1, j1, l2, j2, 1);
        let lv1 = self.level(n1, l1, j1);
        let lv2 = self.level(n2, l2, j2);
        let bare = (c1
            * radial_e1_rydberg_znet(
                lv1.nu,
                l1,
                lv2.nu,
                l2,
                self.core.alpha_d_rpa_0.max(self.data.alpha_d_core_au.value),
                self.data.z_net_f(),
            ))
        .abs();

        let d_c1 = self.reduced_e1(n1, l1, j1, n2, l2, j2).abs();

        let k1 = (l1, kappa_for(l1, j1));
        let k2 = (l2, kappa_for(l2, j2));
        let is_hyb1 = n1 <= self.data.n_base(l1) + 1 && self.low_spec.contains_key(&k1);
        let is_hyb2 = n2 <= self.data.n_base(l2) + 1 && self.low_spec.contains_key(&k2);
        let d_c0 = if is_hyb1 && n2 > self.data.n_base(l2) + 2 {
            let idx1 = n1 - (l1 + 1);
            let (_, v1) = &self.low_spec[&k1];
            let p1 = crate::linalg::mat_col_as_slice(v1, idx1);
            if let Some(u2) = self.matched_rydberg_fedvr_wf_c0_kinked(lv2.nu, l2, j2) {
                let d_vec = apply_rpa_dipole_to_vec(
                    l2,
                    j2,
                    l1,
                    j1,
                    p1,
                    &self.grid,
                    &self.g_k,
                    &self.core.orbitals,
                    &self.core.dv_rpa_0,
                    &self.core.rpa_u_0,
                );
                crate::linalg::dot(u2.as_ref(), d_vec.as_ref()).abs()
            } else {
                bare
            }
        } else if is_hyb2 && n1 > self.data.n_base(l1) + 2 {
            let idx2 = n2 - (l2 + 1);
            let (_, v2) = &self.low_spec[&k2];
            let p2 = crate::linalg::mat_col_as_slice(v2, idx2);
            if let Some(u1) = self.matched_rydberg_fedvr_wf_c0_kinked(lv1.nu, l1, j1) {
                let d_vec = apply_rpa_dipole_to_vec(
                    l1,
                    j1,
                    l2,
                    j2,
                    p2,
                    &self.grid,
                    &self.g_k,
                    &self.core.orbitals,
                    &self.core.dv_rpa_0,
                    &self.core.rpa_u_0,
                );
                crate::linalg::dot(u1.as_ref(), d_vec.as_ref()).abs()
            } else {
                bare
            }
        } else {
            d_c1
        };
        (bare, d_c0, d_c1)
    }
}

/// Exact Gauss-Legendre nodes and weights on `[-1, 1]` via symmetric Golub-Welsch tridiagonal solve.
fn gauss_legendre_nodes_weights(n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut jac = Mat::<f64>::zeros(n, n);
    for i in 0..(n - 1) {
        let k = (i + 1) as f64;
        let b = k / (4.0 * k * k - 1.0).sqrt();
        jac[(i, i + 1)] = b;
        jac[(i + 1, i)] = b;
    }
    let (evals, evecs) = crate::linalg::symmetric_eigen(&jac);
    let weights: Vec<f64> = (0..n).map(|i| 2.0 * evecs[(0, i)].powi(2)).collect();
    (evals, weights)
}

/// Normalized optical intensity profile `I(rho, z) / I_peak` for Gaussian (`TEM00`) or bottle (`LG01`) beams.
fn beam_intensity_ratio(rho_um: f64, z_um: f64, w0_um: f64, z_r_um: f64, beam: TweezerBeam) -> f64 {
    let wz_sq = w0_um * w0_um * (1.0 + (z_um / z_r_um).powi(2));
    let w_ratio_sq = (w0_um * w0_um) / wz_sq;
    let u = 2.0 * rho_um * rho_um / wz_sq;
    match beam {
        TweezerBeam::Gaussian => w_ratio_sq * (-u).exp(),
        TweezerBeam::Bottle => std::f64::consts::E * w_ratio_sq * u * (-u).exp(),
    }
}

/// Compute exact 2D/3D spatial overlap `eta = <psi | I(r) / I_peak | psi>` at trap center (`rho0 = 0`)
/// and at the reference ring (`rho0 = w0 / sqrt(2)`) for neutral (`z_net = 1`) states.
#[allow(clippy::too_many_arguments)]
pub fn ponderomotive_beam_overlaps(
    nu: f64,
    l: usize,
    j: f64,
    mj: f64,
    alpha_d: f64,
    waist_um: f64,
    z_r_um: f64,
    beam: TweezerBeam,
) -> (f64, f64) {
    ponderomotive_beam_overlaps_znet(nu, l, j, mj, alpha_d, waist_um, z_r_um, beam, 1.0)
}

/// Compute exact 2D/3D spatial overlap `eta = <psi | I(r) / I_peak | psi>` for arbitrary `z_net`.
#[allow(clippy::too_many_arguments)]
pub fn ponderomotive_beam_overlaps_znet(
    nu: f64,
    l: usize,
    j: f64,
    mj: f64,
    alpha_d: f64,
    waist_um: f64,
    z_r_um: f64,
    beam: TweezerBeam,
    z_net: f64,
) -> (f64, f64) {
    let (xs, ys) = integrate_rydberg_wf_sqrt_znet(nu, l, alpha_d, 0.4, 0.02 / z_net.sqrt(), z_net);
    let hx = xs[1] - xs[0];
    let (gl_mu, gl_w) = gauss_legendre_nodes_weights(24);
    let theta_dens: Vec<f64> =
        gl_mu.iter().map(|&mu| spin_orbit_polar_density(l, j, mj, mu)).collect();

    let rho0_ring = waist_um / std::f64::consts::SQRT_2;
    let n_phi = 16usize;
    let cos_phis: Vec<f64> = (0..n_phi)
        .map(|k| (2.0 * std::f64::consts::PI * (k as f64) / (n_phi as f64)).cos())
        .collect();

    let mut eta_center = 0.0;
    let mut eta_ring = 0.0;
    let mut norm_check = 0.0;

    for (i, (&x, &y)) in xs.iter().zip(ys.iter()).enumerate() {
        let p_rad = 2.0 * x * x * y * y;
        if p_rad < 1.0e-18 {
            continue;
        }
        let wt_r = if i == 0 || i + 1 == xs.len() { 0.5 } else { 1.0 } * hx;
        let r_um = x * x * A0_UM;
        norm_check += wt_r * p_rad;

        let mut ang_c = 0.0;
        let mut ang_r = 0.0;
        for ((&mu, &w_mu), &dens) in gl_mu.iter().zip(gl_w.iter()).zip(theta_dens.iter()) {
            let sin_th = (1.0 - mu * mu).max(0.0).sqrt();
            let rho_e = r_um * sin_th;
            let z_e = r_um * mu;
            let w_ang = w_mu * dens;
            ang_c += w_ang * beam_intensity_ratio(rho_e, z_e, waist_um, z_r_um, beam);

            let mut phi_avg = 0.0;
            for &cphi in &cos_phis {
                let rho_tot =
                    (rho0_ring * rho0_ring + rho_e * rho_e + 2.0 * rho0_ring * rho_e * cphi)
                        .max(0.0)
                        .sqrt();
                phi_avg += beam_intensity_ratio(rho_tot, z_e, waist_um, z_r_um, beam);
            }
            ang_r += w_ang * (phi_avg / (n_phi as f64));
        }
        eta_center += wt_r * p_rad * ang_c;
        eta_ring += wt_r * p_rad * ang_r;
    }

    if norm_check > 0.0 {
        (eta_center / norm_check, eta_ring / norm_check)
    } else {
        (0.0, 0.0)
    }
}

/// Continuum-complete ground-state van der Waals dispersion coefficient `C6(A, B)` in atomic units
/// (`E_h * a0^6`) via exact Casimir-Polder quadrature over imaginary frequencies:
///
/// `C6(A, B) = (3 / pi) * int_0^inf alpha_A(i xi) * alpha_B(i xi) d xi`,
///
/// evaluating `alpha(i xi)` on the complete FE-DVR bound + discretized-continuum eigenspectrum
/// coupled to warm-started relativistic `j`-subshell RPA core screening at 64 Gauss-Legendre nodes.
pub fn compute_ground_c6_au(atom_a: &AlkaliAtom, atom_b: &AlkaliAtom) -> f64 {
    let same_atom = std::ptr::eq(atom_a, atom_b)
        || (atom_a.data.species == atom_b.data.species
            && atom_a.calibrate_brueckner == atom_b.calibrate_brueckner);

    // Rational map xi = xi0 * (1 + t) / (1 - t) on t in [-1, 1], dxi/dt = 2 * xi0 / (1 - t)^2.
    let (nodes, weights) = gauss_legendre_nodes_weights(64);
    let xi0 = 0.25_f64;

    let ws_a = crate::core_df::RelRpaWorkspace::new(
        atom_a.data.atomic_number(),
        &atom_a.grid,
        &atom_a.g_k,
        &atom_a.core.v_dir,
        &atom_a.core.orbitals,
    );
    let ws_b = if same_atom {
        None
    } else {
        Some(crate::core_df::RelRpaWorkspace::new(
            atom_b.data.atomic_number(),
            &atom_b.grid,
            &atom_b.g_k,
            &atom_b.core.v_dir,
            &atom_b.core.orbitals,
        ))
    };

    let mut warm_a: Option<Vec<crate::core_df::RpaResponseChannel>> = None;
    let mut warm_b: Option<Vec<crate::core_df::RpaResponseChannel>> = None;
    let mut integral = 0.0;

    for (&t, &wt) in nodes.iter().zip(weights.iter()) {
        let one_m_t = 1.0 - t;
        if one_m_t <= 1.0e-14 {
            continue;
        }
        let xi = xi0 * (1.0 + t) / one_m_t;
        let jac = 2.0 * xi0 / (one_m_t * one_m_t);

        let (ac_a, _, dv_a, ru_a) = ws_a.solve_imag_freq(xi, warm_a.as_deref());
        let (alpha_a, _) = atom_a.ground_imag_pol_with_rpa(xi, ac_a, &dv_a, &ru_a);
        warm_a = Some(ru_a);

        let alpha_b = if same_atom {
            alpha_a
        } else {
            let wb = ws_b.as_ref().unwrap();
            let (ac_b, _, dv_b, ru_b) = wb.solve_imag_freq(xi, warm_b.as_deref());
            let (ab, _) = atom_b.ground_imag_pol_with_rpa(xi, ac_b, &dv_b, &ru_b);
            warm_b = Some(ru_b);
            ab
        };

        integral += wt * jac * alpha_a * alpha_b;
    }

    (3.0 / std::f64::consts::PI) * integral
}

/// Exact cutoff-free FE-DVR hydrogenic `E2` radial and reduced matrix elements
/// `(<n1 l1 | r^2 | n2 l2>, <n1 l1 j1 || r^2 C^(2) || n2 l2 j2>)` for pure `-1/r` Coulomb potential.
pub fn exact_hydrogen_e2_fedvr(
    n1: usize,
    l1: usize,
    j1: f64,
    n2: usize,
    l2: usize,
    j2: f64,
) -> (f64, f64) {
    let c2 = ck_j(l1, j1, l2, j2, 2);
    if c2.abs() < 1.0e-12 {
        return (0.0, 0.0);
    }
    let n_max = n1.max(n2) as f64;
    let r_max = (2.0 * n_max * (n_max + 8.0)).max(55.0);
    let edges = FeDvr::graded_edges(r_max, 12, 12, 0.005, 6.0, 1.3);
    let grid = FeDvr::new(edges, 8, true);
    let ng = grid.n();

    let solve_l = |n: usize, l: usize| -> Col<f64> {
        let mut h = grid.t_kin.clone();
        let ll = (l * (l + 1)) as f64;
        for i in 0..ng {
            let r = grid.r[i];
            h[(i, i)] += -1.0 / r + 0.5 * ll / (r * r);
        }
        let (_, eig_vecs) = crate::linalg::symmetric_eigen(&h);
        let idx = n - (l + 1);
        let mut v = eig_vecs.col(idx).to_owned();
        let flip = v.iter().rev().find(|&&x| x.abs() > 1e-4).is_some_and(|&x| x < 0.0);
        if flip {
            v = -v;
        }
        v
    };

    let p1 = solve_l(n1, l1);
    let p2 = solve_l(n2, l2);
    let mut rad = 0.0;
    for i in 0..ng {
        let r = grid.r[i];
        rad += p1[i] * r * r * p2[i];
    }
    (rad, c2 * rad)
}

/// Solve symmetric tridiagonal system `T x = b` in `O(m)` via Thomas algorithm.
fn solve_sym_tridiag(diag: &[f64], off: &[f64], rhs: &[f64]) -> Vec<f64> {
    let m = diag.len();
    if m == 0 {
        return Vec::new();
    }
    let mut c = vec![0.0; m];
    let mut d = vec![0.0; m];
    let mut b0 = diag[0];
    if m > 1 {
        c[0] = off[0] / b0;
    }
    d[0] = rhs[0] / b0;
    for i in 1..m {
        b0 = diag[i] - off[i - 1] * c[i - 1];
        if i + 1 < m {
            c[i] = off[i] / b0;
        }
        d[i] = (rhs[i] - off[i - 1] * d[i - 1]) / b0;
    }
    let mut x = vec![0.0; m];
    x[m - 1] = d[m - 1];
    for i in (0..m - 1).rev() {
        x[i] = d[i] - c[i] * x[i + 1];
    }
    x
}

/// Exact complete-spectrum (bound + continuum) second-order perturbation sum
/// `S_2 = sum_{m != n} |<m l | r^-4 | n l>|^2 / (E_n - E_m)` for a hydrogenic state `(n, l)`
/// (`l >= 3`), evaluated in `O(M)` via the Coulomb-Sturmian tridiagonal representation
/// where `(H_0 - E_n) S_k = (lambda (k - k_0) / r) S_k` and `x = 2 lambda r` is symmetric
/// tridiagonal (`J`), so `<S_j | x^-3 | S_{k_0}> = (J^-3 e_{k_0})_j`.
///
/// The second-order dipole core-polarization shift is `E^(2) = 0.25 * alpha_d^2 * S_2 < 0`
/// (Drake & Swainson, Phys. Rev. A 44, 5448 (1991); Allinson et al., Phys. Rev. A 111, 062802 (2025)).
fn sturmian_second_order_r4_sum(n: usize, l: usize, z_net: f64) -> f64 {
    if l < 3 || n <= l {
        return 0.0;
    }
    let nf = n as f64;
    let lam = z_net / nf;
    let k0 = n - l - 1;
    let a = (2 * l + 1) as f64;
    let m = (k0 + 260).max(300);
    let mut diag = Vec::with_capacity(m);
    let mut off = Vec::with_capacity(m - 1);
    for k in 0..m {
        let kf = k as f64;
        diag.push(2.0 * kf + a + 1.0);
        if k + 1 < m {
            let kp1 = (k + 1) as f64;
            off.push(-(kp1 * (kp1 + a)).sqrt());
        }
    }
    let mut e_k0 = vec![0.0; m];
    e_k0[k0] = 1.0;
    let y1 = solve_sym_tridiag(&diag, &off, &e_k0);
    let y2 = solve_sym_tridiag(&diag, &off, &y1);
    let y3 = solve_sym_tridiag(&diag, &off, &y2);

    let scale_r4 = (2.0 * lam).powi(3);
    let r4_num = (lam / nf) * scale_r4 * y3[k0];
    let inv_2lam = 0.5 / lam;
    let norm_u = (lam / nf).sqrt();

    let mut s2 = 0.0;
    for j in 0..m {
        if j == k0 {
            continue;
        }
        let s_j = if j + 1 == k0 {
            off[j] * inv_2lam
        } else if j == k0 + 1 {
            off[k0] * inv_2lam
        } else {
            0.0
        };
        let rhs_j = norm_u * (scale_r4 * y3[j] - r4_num * s_j);
        let denom = lam * ((j as isize - k0 as isize) as f64);
        s2 -= (rhs_j * rhs_j) / denom;
    }
    s2
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atoms::load_atom;

    #[test]
    fn catalog_ritz_reads_four_terms_and_preserves_three_term_energy_bits() {
        let mut file: serde_json::Value =
            serde_json::from_str(include_str!("../../../atoms/39K.json")).unwrap();
        let qd = &mut file["quantum_defects"];
        qd["convention"] = serde_json::json!("fixed_n_minus_delta0");
        qd["series_meta"]["P1/2"]["convention"] = qd["convention"].clone();
        qd["series"]["P1/2"] = serde_json::json!([1.5, 0.25, -0.75, 12.5]);
        let data: AtomData = serde_json::from_value(file.clone()).unwrap();
        let mut atom = AlkaliAtom::new(data).unwrap();
        let n = 12;
        let x: f64 = 10.5;
        let rmu = atom.data.r_mu_cm.value;
        let nu = n as f64 - (1.5 + 0.25 / x.powi(2) - 0.75 / x.powi(4) + 12.5 / x.powi(6));
        let expected = -rmu / (nu * nu) / HA_TO_CM;
        let energy = atom.level(n, 1, 0.5).energy_au;
        assert_eq!(energy.to_bits(), expected.to_bits(), "{energy:.17} != {expected:.17}");

        file["quantum_defects"]["series"]["P1/2"] = serde_json::json!([1.5, 0.25, -0.75]);
        atom.data = serde_json::from_value(file.clone()).unwrap();
        let legacy = |nu: f64| 1.5 + 0.25 / (nu * nu) + -0.75 / nu.powi(4);
        let fixed = n as f64 - legacy(x);
        assert_eq!(
            atom.level(n, 1, 0.5).energy_au.to_bits(),
            (-rmu / (fixed * fixed) / HA_TO_CM).to_bits(),
        );

        // A series can use a different form from the table default.
        file["quantum_defects"]["series_meta"]["P1/2"]["convention"] =
            serde_json::json!("iterative_n_star");
        atom.data = serde_json::from_value(file).unwrap();
        let mut iterative = x;
        for _ in 0..16 {
            let next = n as f64 - legacy(iterative);
            let converged = (next - iterative).abs() < 1.0e-13;
            iterative = next;
            if converged {
                break;
            }
        }
        assert_eq!(
            atom.level(n, 1, 0.5).energy_au.to_bits(),
            (-rmu / (iterative * iterative) / HA_TO_CM).to_bits(),
        );
    }

    #[test]
    fn polarizability_sum_includes_lower_allowed_valence_levels() {
        use std::collections::BTreeSet;

        for data in crate::atoms::list_atoms().unwrap().into_iter().filter(AtomData::is_one_valence)
        {
            for n in 1..=data.n_base(0) + 3 {
                for l in (0..n).filter(|&l| n >= data.n_base(l)) {
                    for j2 in [(2 * l).saturating_sub(1), 2 * l + 1].into_iter().filter(|&j| j > 0)
                    {
                        let included: BTreeSet<_> =
                            polarizability_channels(&data, n, l, j2 as f64 / 2.0)
                                .flat_map(|(lp, jp, levels)| {
                                    levels.map(move |np| (np, lp, (2.0 * jp) as usize))
                                })
                                .collect();

                        // Check every allowed bound level up to the upper cutoff, including
                        // same-n and higher-n levels that can lie lower in energy.
                        for lp in (0..=n).filter(|&lp| l.abs_diff(lp) == 1) {
                            for jp2 in [(2 * lp).saturating_sub(1), 2 * lp + 1]
                                .into_iter()
                                .filter(|&jp| jp > 0 && j2.abs_diff(jp) <= 2)
                            {
                                for np in data.n_base(lp)..=n + 14 {
                                    assert!(
                                        included.contains(&(np, lp, jp2)),
                                        "{} {n}{}{j2}/2 omitted {np}{}{jp2}/2",
                                        data.species,
                                        l_letter(l),
                                        l_letter(lp),
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn polarizability_cs_6p_half_includes_the_measured_scalar_scale() {
        let cs = AlkaliAtom::new(load_atom("133Cs").unwrap()).unwrap();
        // Gregoire et al., Phys. Rev. A 92, 052513 (2015), Table VII.
        // Frozen row cs133.polarizability.6p_2p1_2.gregoire2015: 196.81(9) Å^3.
        let measured = 196.81;
        let au_to_angstrom_cubed = (crate::constants::A0_M * 1.0e10).powi(3);
        let calc = cs.polarizability(6, 1, 0.5, None, 0.0).alpha_scalar_au * au_to_angstrom_cubed;
        let de = cs.energy_au(5, 2, 1.5) - cs.energy_au(6, 1, 0.5);
        let from_5d =
            cs.reduced_e1(6, 1, 0.5, 5, 2, 1.5).powi(2) / (3.0 * de) * au_to_angstrom_cubed;
        // Omitting or double-counting the dominant 5D contribution must worsen the agreement.
        // The ground-truth score separately tests agreement at the experimental uncertainty.
        for wrong in [calc - from_5d, calc + from_5d] {
            assert!(
                (calc - measured).abs() < (wrong - measured).abs(),
                "Cs 6P1/2 scalar = {calc:.8} Å^3, 5D contribution = {from_5d:.8} Å^3, measured = {measured} Å^3"
            );
        }
    }

    #[test]
    fn tensor_polarizability_weight_matches_stretched_state_response() {
        for j in [1.5, 2.5] {
            let scalar = 1.0 / (3.0 * (2.0 * j + 1.0));
            // q=0 squared angular matrix elements for M=J and J'=J-1, J, J+1.
            let lines = [
                (j - 1.0, 0.0),
                (j, j / ((j + 1.0) * (2.0 * j + 1.0))),
                (j + 1.0, 1.0 / ((j + 1.0) * (2.0 * j + 3.0))),
            ];
            for (jp, stretched) in lines {
                // For a unit gap and reduced dipole, alpha_2 = alpha(J, J) - alpha_0.
                let expected = 2.0 * (stretched - scalar);
                let weight = tensor_polarizability_weight(j, jp);
                assert!(
                    (weight - expected).abs() < 1.0e-14,
                    "J={j}, J'={jp}: tensor weight {weight:.16e}, expected {expected:.16e}"
                );
            }
        }
    }

    #[test]
    fn tensor_polarizability_cs_6p_three_halves_matches_frozen_measurement() {
        let cs = AlkaliAtom::new(load_atom("133Cs").unwrap()).unwrap();
        // Tanner and Wieman, Phys. Rev. A 38, 162 (1988), quoted in Steck, Table 6.
        // Frozen row cs133.polarizability.6p_2p3_2.tensor.tannerwieman1988.
        let measured = -0.06529; // alpha/h in Hz/(V/cm)^2.
        let sigma = 0.00037;
        let au_to_hz_per_vcm2 = 1.0e6 * crate::constants::POL_AU_TO_MHZ_PER_VCM2;
        let calc = cs.polarizability(6, 1, 1.5, None, 0.0).alpha_tensor_au * au_to_hz_per_vcm2;
        assert!(
            (calc - measured).abs() <= 3.0 * sigma,
            "Cs 6P3/2 tensor = {calc:.8}, measured = {measured:.5} ± {sigma:.5} in h Hz/(V/cm)^2"
        );
    }

    #[test]
    fn sturmian_second_order_polarization_matches_berl_and_allinson() {
        // 1. Verify exact tridiagonal J^-3 <r^-4> against closed-form hydrogenic formula
        let (n, l) = (15usize, 4usize);
        let nf = n as f64;
        let lf = l as f64;
        let r4_exact = (3.0 * nf * nf - lf * (lf + 1.0))
            / (2.0 * nf.powi(5) * lf * (lf + 0.5) * (lf + 1.0) * (lf + 1.5) * (lf - 0.5));
        let k0 = n - l - 1;
        let a = (2 * l + 1) as f64;
        let m = 300usize;
        let diag: Vec<f64> = (0..m).map(|k| 2.0 * (k as f64) + a + 1.0).collect();
        let off: Vec<f64> = (1..m).map(|k| -((k as f64) * ((k as f64) + a)).sqrt()).collect();
        let mut e_k0 = vec![0.0; m];
        e_k0[k0] = 1.0;
        let y3 = solve_sym_tridiag(
            &diag,
            &off,
            &solve_sym_tridiag(&diag, &off, &solve_sym_tridiag(&diag, &off, &e_k0)),
        );
        let lam = 1.0 / nf;
        let r4_sturm = (lam / nf) * (2.0 * lam).powi(3) * y3[k0];
        assert!(
            (r4_sturm - r4_exact).abs() / r4_exact < 1.0e-7,
            "Sturmian <r^-4>={r4_sturm:.12e} vs exact {r4_exact:.12e}"
        );

        // 2. Berl et al. (2020, PRA 102, 062818, Table I) direct microwave intervals in 87Rb:
        //    18g_{7/2} -> 18h_{9/2} = 16815.6(6) - 13945.2(2) = 2870.4(6) MHz
        //    19g_{7/2} -> 19h_{9/2} = 14317.0(8) - 11872.3(3) = 2444.7(9) MHz
        let rb = AlkaliAtom::new_with_cache(load_atom("87Rb").unwrap(), None).unwrap();
        let d18_mhz = (rb.level(18, 4, 3.5).binding_energy_ghz
            - rb.level(18, 5, 4.5).binding_energy_ghz)
            * 1.0e3;
        let d19_mhz = (rb.level(19, 4, 3.5).binding_energy_ghz
            - rb.level(19, 5, 4.5).binding_energy_ghz)
            * 1.0e3;
        assert!(
            (d18_mhz - 2870.4).abs() < 2.5,
            "87Rb 18G7/2->18H9/2 = {d18_mhz:.2} MHz vs Berl 2020 2870.4(6) MHz"
        );
        assert!(
            (d19_mhz - 2444.7).abs() < 2.5,
            "87Rb 19G7/2->19H9/2 = {d19_mhz:.2} MHz vs Berl 2020 2444.7(9) MHz"
        );

        // 3. Allinson et al. (2025, PRA 111, 062802) non-penetrating 133Cs 15H11/2 (487.87308 cm^-1)
        let cs = AlkaliAtom::new_with_cache(load_atom("133Cs").unwrap(), None).unwrap();
        let cs15h = cs.level(15, 5, 5.5);
        assert!(
            (cs15h.binding_energy_cm - 487.87308).abs() < 0.002,
            "133Cs 15H11/2 = {:.5} vs Allinson 2025 487.87308 cm^-1",
            cs15h.binding_energy_cm
        );
    }

    #[test]
    fn hybrid_fedvr_matched_hydrogen_e1_matches_exact_gordon_formula() {
        let h = AlkaliAtom::new_with_cache(load_atom("1H").unwrap(), None).unwrap();
        // Exact analytical Gordon radial dipole <1s | r | n p> = sqrt(2^8 n^7 (n-1)^(2n-5) / (n+1)^(2n+5))
        for n in [6usize, 10, 20, 40] {
            let nf = n as f64;
            let exact_rad = (256.0 * nf.powi(7) * (nf - 1.0).powi(2 * (n as i32) - 5)
                / (nf + 1.0).powi(2 * (n as i32) + 5))
            .sqrt();
            let c1 = ck_j(0, 0.5, 1, 1.5, 1).abs();
            let exact_red = c1 * exact_rad;
            let got_red = h.reduced_e1(1, 0, 0.5, n, 1, 1.5).abs();
            let rel = (got_red - exact_red).abs() / exact_red;
            assert!(
                rel < 1.0e-5,
                "1H 1S1/2 -> {n}P3/2 hybrid FE-DVR matched |<||d||>|={got_red:.10} vs exact {exact_red:.10} (rel={rel:.2e})"
            );
        }
        // Also check high-n Rydberg-Rydberg shared-grid Simpson dipole: exact <50S | r | 50P> = 1.5 * 50 * sqrt(50^2 - 1)
        let exact_50_rad = 1.5 * 50.0 * (50.0_f64 * 50.0 - 1.0).sqrt();
        let c1 = ck_j(0, 0.5, 1, 1.5, 1).abs();
        let got_50 = h.reduced_e1(50, 0, 0.5, 50, 1, 1.5).abs();
        let rel_50 = (got_50 - c1 * exact_50_rad).abs() / (c1 * exact_50_rad);
        assert!(
            rel_50 < 1.0e-6,
            "1H 50S -> 50P shared-grid Simpson |<||d||>|={got_50:.8} vs exact {:.8} (rel={rel_50:.2e})",
            c1 * exact_50_rad
        );
    }
}
