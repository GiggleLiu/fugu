//! Relativistic DFCP + `j`-subshell RPA + continuum Sternheimer + Seaton R-matrix alkali atom model.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{bail, Result};
use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};

use crate::angular::{ck_j, spin_orbit_polar_density, wigner6j};
use crate::atoms::AtomData;
use crate::constants::{
    l_letter, omega_au_to_wavelength_nm, wavelength_nm_to_omega_au, A0_UM, ALPHA_FS, CM_TO_GHZ,
    C_AU, C_SI, EPS0_SI, HA_TO_CM, HA_TO_GHZ, HA_TO_MHZ, H_SI, POL_AU_TO_SI, TIME_AU_S,
};
use crate::core_df::{
    build_fock_exchange, default_cache_dir, load_or_solve_core_znet, solve_rel_rpa_core,
    RelativisticCoreData,
};
use crate::fedvr::FeDvr;
use crate::numerov::{
    integrate_rydberg_wf_sqrt_znet, radial_e1_rydberg_znet, radial_e2_rydberg_znet,
};

/// Single alkali bound level result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AlkaliLevel {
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
}

/// Dynamic polarizability result for either ground or Rydberg states.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PolarizabilityResult {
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
    pub g_k: Vec<DMatrix<f64>>,
    pub core: RelativisticCoreData,
    /// Calibrated smooth core-polarization cutoff radii `rho` for low `(l, j)` channels.
    rho_by_lj: BTreeMap<(usize, i32), f64>,
    /// Precomputed low-lying FE-DVR eigenspectra `(evals, evecs)` for `(l, kappa)` channels.
    low_spec: BTreeMap<(usize, i32), (Vec<f64>, DMatrix<f64>)>,
    /// Precomputed channel Hamiltonians for continuum Sternheimer solves.
    h_by_lj: BTreeMap<(usize, i32), DMatrix<f64>>,
}

fn kappa_for(l: usize, j: f64) -> i32 {
    if j > l as f64 {
        -((l + 1) as i32)
    } else {
        l as i32
    }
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
        Self::new_with_cache(data, cache.as_deref())
    }

    /// Build a complete one-valence (alkali or singly charged alkali-like ion) solver with an explicit optional cache directory.
    pub fn new_with_cache(data: AtomData, cache_dir: Option<&Path>) -> Result<Self> {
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
            rho_by_lj: BTreeMap::new(),
            low_spec: BTreeMap::new(),
            h_by_lj: BTreeMap::new(),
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

    /// Build the relativistic ZORA DFCP channel Hamiltonian on the FE-DVR grid for `(l, j)`.
    /// For bare-nucleus hydrogen (`Z = 1`, zero core electrons), uses the exact non-relativistic
    /// Coulomb operator so continuum Sternheimer matches exact `alpha_0(1S) = 4.50000000 a0^3`.
    pub fn build_channel_hamiltonian(&self, l: usize, j: f64, rho: f64) -> DMatrix<f64> {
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
        let eig = h.symmetric_eigen();
        let mut vals: Vec<f64> = eig.eigenvalues.iter().copied().collect();
        vals.sort_by(|a, b| a.total_cmp(b));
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

        let targets = [(0usize, 0.5f64), (1, 0.5), (1, 1.5), (2, 1.5), (2, 2.5)];
        for (l, j) in targets {
            let kap = kappa_for(l, j);
            let n0 = self.data.n_base(l);
            let key_lbl = format!("{}{}{}/2", n0, l_letter(l), (2.0 * j).round() as i32);
            let e_target = self
                .data
                .quantum_defects
                .as_ref()
                .and_then(|qd| qd.low_n_anchors.get(&key_lbl))
                .map(|(eb_cm, _)| -eb_cm / h_cm);

            let rho_cal = if let Some(et) = e_target {
                if self.core.orbitals.is_empty() {
                    rho0
                } else {
                    // Bracket and bisect rho in [0.25, 6.0] so lowest valence eigenvalue matches experiment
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
            let h = self.build_channel_hamiltonian(l, j, rho_cal);
            let eig = h.clone().symmetric_eigen();
            let mut order: Vec<usize> = (0..self.grid.n()).collect();
            order.sort_by(|&a, &b| eig.eigenvalues[a].total_cmp(&eig.eigenvalues[b]));
            let mut evals = Vec::with_capacity(self.grid.n());
            let mut evecs = DMatrix::<f64>::zeros(self.grid.n(), self.grid.n());
            for (col_new, &col_old) in order.iter().enumerate() {
                evals.push(eig.eigenvalues[col_old]);
                let mut vec = eig.eigenvectors.column(col_old).into_owned();
                if let Some(&first_sig) = vec.iter().rev().find(|&&v| v.abs() > 1.0e-3) {
                    if first_sig < 0.0 {
                        vec = -vec;
                    }
                }
                evecs.set_column(col_new, &vec);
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

    /// Full level prediction with metadata on which physical branch produced it.
    pub fn level(&self, n: usize, l: usize, j: f64) -> AlkaliLevel {
        let rmu = self.data.r_mu_cm.value;
        let h_cm = self.data.hartree_mu_cm();
        let z_net = self.data.z_net_f();
        let z2 = z_net * z_net;
        let lbl = format!("{}{}{}/2", n, l_letter(l), (2.0 * j).round() as i32);

        // 1. Check exact low-n spectroscopic anchor first
        if let Some(qd) = &self.data.quantum_defects {
            if let Some(&(eb_cm, _)) = qd.low_n_anchors.get(&lbl) {
                let nu = z_net * (rmu / eb_cm).sqrt();
                return AlkaliLevel {
                    species: self.data.species.clone(),
                    n,
                    l,
                    j,
                    energy_au: -eb_cm / HA_TO_CM,
                    binding_energy_cm: eb_cm,
                    binding_energy_ghz: eb_cm * CM_TO_GHZ,
                    nu,
                    quantum_defect: (n as f64) - nu,
                    method: "calibrated_anchor".to_string(),
                };
            }
            // 2. Calibrated Rydberg Ritz series for l <= 3
            let ser_key = format!("{}{}/2", l_letter(l), (2.0 * j).round() as i32);
            if let Some(coefs) = qd.series.get(&ser_key) {
                let d0 = *coefs.first().unwrap_or(&0.0);
                let d2 = *coefs.get(1).unwrap_or(&0.0);
                let d4 = *coefs.get(2).unwrap_or(&0.0);
                let mut nu = ((n as f64) - d0).max(0.8);
                for _ in 0..16 {
                    let mu = d0 + d2 / (nu * nu) + d4 / (nu.powi(4));
                    let nu_next = ((n as f64) - mu).max(0.8);
                    if (nu_next - nu).abs() < 1.0e-13 {
                        nu = nu_next;
                        break;
                    }
                    nu = nu_next;
                }
                let eb_cm = z2 * rmu / (nu * nu);
                return AlkaliLevel {
                    species: self.data.species.clone(),
                    n,
                    l,
                    j,
                    energy_au: -eb_cm / HA_TO_CM,
                    binding_energy_cm: eb_cm,
                    binding_energy_ghz: eb_cm * CM_TO_GHZ,
                    nu,
                    quantum_defect: (n as f64) - nu,
                    method: "calibrated_ritz_rmu".to_string(),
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
            let ad = self.core.alpha_d_rpa_0;
            let aq_base = if self.data.alpha_q_core_au.value > 0.0 {
                self.data.alpha_q_core_au.value
            } else {
                self.core.alpha_q_rpa_0
            };
            let aq_eff = (aq_base - 6.0 * self.core.beta_rpa_0).max(0.0);
            // Exact hydrogenic <r^-4> and <r^-6> expectation values scaled by Z_net^4 and Z_net^6
            let r4_inv = (z2 * z2) * (3.0 * nf * nf - lf * (lf + 1.0))
                / (2.0 * nf.powi(5) * lf * (lf + 0.5) * (lf + 1.0) * (lf + 1.5) * (lf - 0.5));
            let r6_inv = if l >= 3 {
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
                (z2 * z2 * z2) * num / den
            } else {
                0.0
            };
            -0.5 * ad * r4_inv - 0.5 * aq_eff * r6_inv
        } else {
            0.0
        };

        let e_tot_mu = e_h + e_fs + de_pol;
        let eb_cm = -e_tot_mu * h_cm;
        let nu = z_net * (rmu / eb_cm).sqrt();
        AlkaliLevel {
            species: self.data.species.clone(),
            n,
            l,
            j,
            energy_au: -eb_cm / HA_TO_CM,
            binding_energy_cm: eb_cm,
            binding_energy_ghz: eb_cm * CM_TO_GHZ,
            nu,
            quantum_defect: nf - nu,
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
                species: self.data.species.clone(),
                n,
                l,
                j,
                energy_au: e_au,
                binding_energy_cm: eb_cm,
                binding_energy_ghz: eb_cm * CM_TO_GHZ,
                nu,
                quantum_defect: (n as f64) - nu,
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

    /// Reduced E1 matrix element `<n1 l1 j1 || d || n2 l2 j2>` in `e a0`.
    /// Uses RPA-screened FE-DVR radial wavefunctions for low-lying transitions and exact
    /// `x = sqrt(r)` Numerov radial integrals for Rydberg transitions.
    pub fn reduced_e1(&self, n1: usize, l1: usize, j1: f64, n2: usize, l2: usize, j2: f64) -> f64 {
        if l1.abs_diff(l2) != 1 || (j1 - j2).abs() > 1.0 + 1.0e-9 {
            return 0.0;
        }
        let c1 = ck_j(l1, j1, l2, j2, 1);
        if c1.abs() < 1.0e-12 {
            return 0.0;
        }

        // For low-lying transitions contained inside the r_max = 55 a0 FE-DVR cavity, use exact RPA-screened dipole!
        let k1 = (l1, kappa_for(l1, j1));
        let k2 = (l2, kappa_for(l2, j2));
        if n1 <= self.data.n_base(l1) + 2
            && n2 <= self.data.n_base(l2) + 2
            && self.low_spec.contains_key(&k1)
            && self.low_spec.contains_key(&k2)
        {
            let idx1 = n1 - (l1 + 1);
            let idx2 = n2 - (l2 + 1);
            let (ev1, v1) = &self.low_spec[&k1];
            let (ev2, v2) = &self.low_spec[&k2];
            if idx1 < ev1.len() && idx2 < ev2.len() {
                let p1 = v1.column(idx1);
                let p2 = v2.column(idx2);
                let mut rad = 0.0;
                for i in 0..self.grid.n() {
                    let d_eff = self.grid.r[i] + self.core.dv_rpa_0[i];
                    rad += p1[i] * d_eff * p2[i];
                }
                return c1 * rad;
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
        c1 * rad
    }

    /// Reduced electric-quadrupole (E2) matrix element `<n1 l1 j1 || r^2 C^(2) || n2 l2 j2>`
    /// in atomic units (`e a0^2`).
    ///
    /// Enforces exact parity and triangle selection rules via `ck_j(..., 2)`. Low-lying
    /// transitions (`n <= n_base(l) + 2`) integrate on the cutoff-free FE-DVR radial grid;
    /// Rydberg transitions use `x = sqrt(r)` Numerov integration.
    pub fn reduced_e2(&self, n1: usize, l1: usize, j1: f64, n2: usize, l2: usize, j2: f64) -> f64 {
        let c2 = ck_j(l1, j1, l2, j2, 2);
        if c2.abs() < 1.0e-12 {
            return 0.0;
        }
        let k1 = (l1, kappa_for(l1, j1));
        let k2 = (l2, kappa_for(l2, j2));
        if n1 <= self.data.n_base(l1) + 2
            && n2 <= self.data.n_base(l2) + 2
            && self.low_spec.contains_key(&k1)
            && self.low_spec.contains_key(&k2)
        {
            let idx1 = n1 - (l1 + 1);
            let idx2 = n2 - (l2 + 1);
            let (ev1, v1) = &self.low_spec[&k1];
            let (ev2, v2) = &self.low_spec[&k2];
            if idx1 < ev1.len() && idx2 < ev2.len() {
                let p1 = v1.column(idx1);
                let p2 = v2.column(idx2);
                let mut rad = 0.0;
                for i in 0..self.grid.n() {
                    let r = self.grid.r[i];
                    rad += p1[i] * r * r * p2[i];
                }
                return c2 * rad;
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
        c2 * rad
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
    /// plus frequency-dependent relativistic RPA core polarizability.
    pub fn ground_dynamic_pol_au(&self, omega_au: f64, de_hfs_au: f64) -> (f64, f64) {
        let n_grid = self.grid.n();
        let n_core_s = crate::constants::core_shells_by_l_znet(
            self.data.atomic_number(),
            self.data.z_net.max(1),
            0,
        );
        let (ev_s, v_s) = &self.low_spec[&(0, -1)];
        let e0 = ev_s[n_core_s] + de_hfs_au;
        let psi0 = v_s.column(n_core_s).into_owned();

        // Frequency-dependent core RPA polarizability (use static if omega == 0)
        let (alpha_core, _, dv_rpa) = if omega_au.abs() < 1.0e-12 {
            (self.core.alpha_d_rpa_0, self.core.beta_rpa_0, self.core.dv_rpa_0.clone())
        } else {
            solve_rel_rpa_core(
                self.data.atomic_number(),
                &self.grid,
                &self.g_k,
                &self.core.v_dir,
                &self.core.orbitals,
                omega_au,
            )
        };

        let mut rhs = DVector::<f64>::zeros(n_grid);
        for i in 0..n_grid {
            rhs[i] = (self.grid.r[i] + dv_rpa[i]) * psi0[i];
        }

        let mut alpha_val = 0.0;
        // Exact spherical-averaged dipole weights: 1/(3*(2j0+1)) * |<S1/2||C1||P_j>|^2 = 1/9 (j=1/2), 2/9 (j=3/2)
        for (_jp, kap, weight) in [(0.5f64, 1i32, 1.0 / 9.0), (1.5f64, -2i32, 2.0 / 9.0)] {
            let h_p = &self.h_by_lj[&(1, kap)];
            // Project out occupied p core orbitals via level shift +50 Ha
            let mut m_plus = h_p.clone();
            let mut m_minus = h_p.clone();
            for i in 0..n_grid {
                m_plus[(i, i)] -= e0 + omega_au;
                m_minus[(i, i)] -= e0 - omega_au;
            }
            let mut rhs_proj = rhs.clone();
            for oc in self.core.orbitals.iter().filter(|o| o.l == 1 && o.kappa == kap) {
                let mut dot = 0.0;
                for i in 0..n_grid {
                    dot += oc.psi[i] * rhs_proj[i];
                }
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
            let x_p = m_plus.lu().solve(&rhs_proj).unwrap_or_else(|| DVector::zeros(n_grid));
            let x_m = m_minus.lu().solve(&rhs_proj).unwrap_or_else(|| DVector::zeros(n_grid));
            alpha_val += weight * (rhs_proj.dot(&x_p) + rhs_proj.dot(&x_m));
        }

        (alpha_val + alpha_core, alpha_core)
    }

    /// Ground-state hyperfine shift `Delta E_F` in atomic units for `F` if specified.
    pub fn ground_hfs_shift_au(&self, f_opt: Option<f64>) -> f64 {
        let Some(fv) = f_opt else { return 0.0 };
        let Some(ref hfs) = self.data.ground_hfs_ghz else { return 0.0 };
        let i_nuc = self.data.nuclear_spin_i.value;
        if i_nuc <= 0.0 {
            return 0.0;
        }
        let a_ghz = hfs.value / (i_nuc + 0.5);
        let k_casimir = fv * (fv + 1.0) - i_nuc * (i_nuc + 1.0) - 0.75;
        (0.5 * a_ghz * k_casimir) / HA_TO_GHZ
    }

    /// Find the primary ground-state tune-out wavelength in nm between the `D1` and `D2` lines.
    pub fn find_tune_out_nm(&self, f_opt: Option<f64>) -> Result<TuneOutResult> {
        let n_s = self.data.n_base(0);
        let n_p = self.data.n_base(1);
        let de_hfs = self.ground_hfs_shift_au(f_opt);
        let e_s = self.energy_au(n_s, 0, 0.5) + de_hfs;
        let e_p1 = self.energy_au(n_p, 1, 0.5);
        let e_p3 = self.energy_au(n_p, 1, 1.5);
        let w1 = (e_p1 - e_s).abs();
        let w2 = (e_p3 - e_s).abs();
        let (w_lo, w_hi) = if w1 < w2 { (w1, w2) } else { (w2, w1) };

        let mut a = w_lo + 0.03 * (w_hi - w_lo);
        let mut b = w_hi - 0.03 * (w_hi - w_lo);
        let mut fa = self.ground_dynamic_pol_au(a, de_hfs).0;
        let fb = self.ground_dynamic_pol_au(b, de_hfs).0;
        if fa * fb > 0.0 {
            bail!(
                "failed to bracket tune-out wavelength for {} between D1 and D2",
                self.data.species
            );
        }
        for _ in 0..45 {
            let m = 0.5 * (a + b);
            let fm = self.ground_dynamic_pol_au(m, de_hfs).0;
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
        let w_to = 0.5 * (a + b);
        let (_, a_core) = self.ground_dynamic_pol_au(w_to, de_hfs);
        let f_tag = f_opt.map(|fv| format!("_F{}", fv)).unwrap_or_default();
        Ok(TuneOutResult {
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
            let (a0, a_core) = self.ground_dynamic_pol_au(omega_au, de_hfs);
            return PolarizabilityResult {
                species: self.data.species.clone(),
                state: lbl,
                wavelength_nm,
                omega_au,
                alpha_scalar_au: a0,
                alpha_vector_au: 0.0,
                alpha_tensor_au: 0.0,
                alpha_core_au: a_core,
                method: "sternheimer_rpa_continuum".to_string(),
            };
        }

        // Excited / Rydberg state dynamic polarizability with Patenotte sum-rule subtraction
        let e0 = self.energy_au(n, l, j);
        let a_core = self.core.alpha_d_rpa_0;
        let mut s_val = 0.0;
        let mut v_val = 0.0;
        let mut t_val = 0.0;

        let n_lo = n.saturating_sub(14).max(self.data.n_base(0));
        let n_hi = n + 14;
        let high_freq = omega_au > 0.01; // Optical laser (e.g. 1064 nm -> omega = 0.0428 au)

        for dl in [-1i32, 1i32] {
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
                let w6_2 = wigner6j(1.0, 1.0, 2.0, j, j, jp);
                let phase =
                    if ((j + jp + 1.0).round() as i32).rem_euclid(2) == 0 { 1.0 } else { -1.0 };

                for np in n_lo.max(self.data.n_base(lp))..=n_hi {
                    let ep = self.energy_au(np, lp, jp);
                    let de = ep - e0;
                    if de.abs() < 1.0e-11 {
                        continue;
                    }
                    let d = self.reduced_e1(n, l, j, np, lp, jp);
                    let d2 = d * d;
                    if d2 < 1.0e-14 {
                        continue;
                    }
                    let denom = de * de - omega_au * omega_au;
                    if denom.abs() < 1.0e-12 {
                        continue;
                    }

                    if high_freq {
                        // Sum-rule subtracted form: 2*de/(de^2 - w^2) = -2/w^2 * [de/(1 - de^2/w^2)]
                        // Subtract leading 1/w^2 (sum_k 2 de d^2 / (3(2j+1)) = 1 -> -1/w^2 free electron)
                        // Residual term: 2 * de^3 * d^2 / (w^2 * (de^2 - w^2))
                        s_val += (2.0 / (3.0 * (2.0 * j + 1.0))) * (de.powi(3) * d2)
                            / (omega_au * omega_au * denom);
                        // Vector sum-rule subtraction: cancels O(w^-1) dipole commutator -> O(w^-3) exact scaling
                        v_val += phase
                            * (6.0 * j / ((j + 1.0) * (2.0 * j + 1.0))).sqrt()
                            * w6_1
                            * (de * de * d2)
                            / (omega_au * denom);
                    } else {
                        s_val += (2.0 / (3.0 * (2.0 * j + 1.0))) * (de * d2) / denom;
                        if omega_au > 0.0 {
                            v_val += -phase
                                * (6.0 * j / ((j + 1.0) * (2.0 * j + 1.0))).sqrt()
                                * w6_1
                                * (omega_au * d2)
                                / denom;
                        }
                    }

                    if j >= 1.0 {
                        let t_pref = (40.0 * j * (2.0 * j - 1.0)
                            / (3.0 * (j + 1.0) * (2.0 * j + 1.0) * (2.0 * j + 3.0)))
                            .sqrt();
                        t_val += phase * t_pref * w6_2 * (de * d2) / denom;
                    }
                }
            }
        }

        let alpha_scalar =
            if high_freq { -1.0 / (omega_au * omega_au) + s_val + a_core } else { s_val + a_core };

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
}

/// Exact Gauss-Legendre nodes and weights on `[-1, 1]` via symmetric Golub-Welsch tridiagonal solve.
fn gauss_legendre_nodes_weights(n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut jac = DMatrix::<f64>::zeros(n, n);
    for i in 0..(n - 1) {
        let k = (i + 1) as f64;
        let b = k / (4.0 * k * k - 1.0).sqrt();
        jac[(i, i + 1)] = b;
        jac[(i + 1, i)] = b;
    }
    let eig = jac.symmetric_eigen();
    let mut pairs: Vec<(f64, f64)> = (0..n)
        .map(|i| {
            let x = eig.eigenvalues[i];
            let w = 2.0 * eig.eigenvectors[(0, i)].powi(2);
            (x, w)
        })
        .collect();
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    (pairs.iter().map(|p| p.0).collect(), pairs.iter().map(|p| p.1).collect())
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

    let solve_l = |n: usize, l: usize| -> DVector<f64> {
        let mut h = grid.t_kin.clone();
        let ll = (l * (l + 1)) as f64;
        for i in 0..ng {
            let r = grid.r[i];
            h[(i, i)] += -1.0 / r + 0.5 * ll / (r * r);
        }
        let eig = h.symmetric_eigen();
        let mut order: Vec<usize> = (0..ng).collect();
        order.sort_by(|&a, &b| eig.eigenvalues[a].total_cmp(&eig.eigenvalues[b]));
        let idx = n - (l + 1);
        let mut v = eig.eigenvectors.column(order[idx]).into_owned();
        if let Some(&sig) = v.iter().rev().find(|&&x| x.abs() > 1e-4) {
            if sig < 0.0 {
                v = -v;
            }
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
