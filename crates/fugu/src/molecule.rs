//! Sub-Le-Roy (`R <= R_LR`) ultra-long-range Rydberg molecule and trilobite/butterfly
//! potential energy curve (PEC) solver based on the Fermi-Omont `s`-wave + `p`-wave contact
//! pseudopotential (Fermi 1934; Omont 1977; Greene, Dickinson & Sadeghpour 2000; Bendkowsky
//! et al., *Nature* 458, 1005 (2009); DeSalvo et al., *PRA* 92, 031403(R) (2015); Eiles 2019).
//!
//! When a ground-state neutral perturber atom sits inside the Rydberg electron orbit
//! (`R <= R_LR`), the long-range multipole expansion breaks down and electron-perturber
//! scattering creates oscillatory Born-Oppenheimer molecular wells supporting bound
//! vibrational states (`MHz` scale for low-`L` `nS` dimers, `GHz` scale with kilodebye
//! permanent electric dipoles for hydrogenic high-`L` trilobite states).

use anyhow::{bail, Result};
use colmat::Mat;
use serde::{Deserialize, Serialize};

use crate::alkali::AlkaliAtom;
use crate::constants::{l_letter, A0_UM, HA_TO_GHZ, HA_TO_MHZ, M_E_AMU};
use crate::divalent::DivalentAtom;
use crate::hyperfine_mqdt::core_polarization_quantum_defect;
use crate::linalg::symmetric_eigen;
use crate::numerov::RydbergRadialCache;
use crate::par::*;

/// Conversion factor from atomic units (`e a0`) to Debye (`1 e a0 = 2.541746473 D`).
pub const EA0_TO_DEBYE: f64 = 2.541_746_473;
/// Hartree energy in electronvolts (`27.211386245988 eV`).
const HA_TO_EV: f64 = 27.211_386_245_988;

/// Low-energy electron-neutral scattering parameters for the Fermi-Omont pseudopotential.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScatteringParams {
    pub species: String,
    /// Zero-energy `s`-wave scattering length `a_s(0)` in `a0` (negative = attractive well).
    pub a_s0_au: f64,
    /// Ground-state static dipole polarizability `alpha_0` of the perturber atom in `a0^3`.
    pub alpha_pert_au: f64,
    /// Background `p`-wave scattering volume `a_p_bg^3` in `a0^3`.
    pub a_p_bg_au3: f64,
    /// Optional low-energy `p`-wave shape-resonance energy `E_r` in `eV` (produces butterfly dive).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub p_res_energy_ev: Option<f64>,
    /// Width `Gamma_r` of the `p`-wave shape resonance in `eV`.
    pub p_res_width_ev: f64,
    /// Literature provenance citation for the scattering parameters.
    pub source: String,
}

impl ScatteringParams {
    /// Return published low-energy `e^- + atom` scattering parameters for a supported ground-state
    /// perturber species (`87Rb`, `85Rb`, `133Cs`, `88Sr`, `87Sr`, `174Yb`, `171Yb`, `173Yb`,
    /// `39K`, `23Na`).
    pub fn for_species(species: &str) -> Result<Self> {
        let s = species.trim();
        let params = match s {
            "87Rb" | "85Rb" | "Rb" => Self {
                species: s.to_string(),
                // Triplet s-wave scattering length + 3P shape resonance (Bahrim, Thumm & Fabrikant
                // 2001 JPB 34, L195; Bendkowsky et al. Nature 458, 1005 (2009); Engel et al. PRA 99, 022510 (2019))
                a_s0_au: -16.05,
                alpha_pert_au: 319.7,
                a_p_bg_au3: 0.0,
                p_res_energy_ev: Some(0.028),
                p_res_width_ev: 0.007,
                source: "Bahrim-Thumm-Fabrikant (2001) / Bendkowsky et al. (2009) / Engel et al. (2019) e-Rb triplet".to_string(),
            },
            "133Cs" | "Cs" => Self {
                species: s.to_string(),
                // Triplet s-wave + low-lying 3P shape resonance (Bahrim et al. 2001; Booth et al.
                // Science 348, 99 (2015); Sassmannshausen et al. PRL 114, 153201 (2015))
                a_s0_au: -21.7,
                alpha_pert_au: 401.0,
                a_p_bg_au3: 0.0,
                p_res_energy_ev: Some(0.008),
                p_res_width_ev: 0.0025,
                source: "Bahrim-Thumm-Fabrikant (2001) / Booth et al. (2015) / Sassmannshausen et al. (2015) e-Cs triplet".to_string(),
            },
            "88Sr" | "87Sr" | "86Sr" | "84Sr" | "Sr" => Self {
                species: s.to_string(),
                // Spinless closed-shell 1S0 perturber (DeSalvo et al. PRA 92, 031403(R) (2015);
                // Whalen et al. PRA 100, 011402(R) (2019))
                a_s0_au: -13.2,
                alpha_pert_au: 197.2,
                a_p_bg_au3: 590.0,
                p_res_energy_ev: None,
                p_res_width_ev: 0.0,
                source: "DeSalvo et al., PRA 92, 031403(R) (2015) / Whalen et al. (2019) e-Sr 1S0".to_string(),
            },
            "174Yb" | "172Yb" | "171Yb" | "173Yb" | "Yb" => Self {
                species: s.to_string(),
                // Closed-shell 1S0 perturber with low-energy p-wave shape resonance
                a_s0_au: -10.5,
                alpha_pert_au: 139.3,
                a_p_bg_au3: 0.0,
                p_res_energy_ev: Some(0.045),
                p_res_width_ev: 0.015,
                source: "Low-energy e-Yb 1S0 s-wave + p-wave shape-resonance model (alpha0 = 139.3 a0^3)".to_string(),
            },
            "39K" | "40K" | "41K" | "K" => Self {
                species: s.to_string(),
                a_s0_au: -15.0,
                alpha_pert_au: 290.6,
                a_p_bg_au3: 0.0,
                p_res_energy_ev: Some(0.020),
                p_res_width_ev: 0.006,
                source: "Bahrim-Thumm-Fabrikant (2001) e-K triplet".to_string(),
            },
            "23Na" | "Na" => Self {
                species: s.to_string(),
                a_s0_au: -5.9,
                alpha_pert_au: 162.7,
                a_p_bg_au3: 0.0,
                p_res_energy_ev: Some(0.080),
                p_res_width_ev: 0.030,
                source: "Bahrim-Thumm-Fabrikant (2001) e-Na triplet".to_string(),
            },
            _ => bail!(
                "no built-in e-atom scattering parameters for `{s}` (supported: 87Rb, 85Rb, 133Cs, 88Sr, 87Sr, 174Yb, 171Yb, 173Yb, 39K, 23Na; pass --a-s0 to override)"
            ),
        };
        Ok(params)
    }

    /// Semiclassical energy-dependent `s`-wave scattering length
    /// `a_s(k) = a_s(0) + (pi / 3) * alpha_0 * k` (O'Malley-Spruch-Rosenberg 1961).
    #[inline]
    pub fn a_s_of_k(&self, k: f64) -> f64 {
        self.a_s0_au + (std::f64::consts::PI / 3.0) * self.alpha_pert_au * k
    }

    /// Energy-dependent `p`-wave scattering volume `a_p(k)^3 = -tan(delta_1(k)) / k^3`
    /// respecting the exact Wigner threshold law `Gamma_1(k) = Gamma_r * (k / k_r)^3`.
    #[inline]
    pub fn a_p3_of_k(&self, k: f64) -> f64 {
        let mut vol = self.a_p_bg_au3;
        if let Some(er_ev) = self.p_res_energy_ev {
            if er_ev > 1.0e-6 && self.p_res_width_ev > 0.0 {
                let er_au = er_ev / HA_TO_EV;
                let gr_au = self.p_res_width_ev / HA_TO_EV;
                let kr = (2.0 * er_au).sqrt();
                let e_au = 0.5 * k * k;
                let denom = er_au - e_au;
                // Smooth pole regularization only within 0.08 * Gamma_r of exact shape-resonance pole
                let reg = 0.08 * gr_au;
                let denom_reg = if denom.abs() < reg {
                    if denom >= 0.0 {
                        reg
                    } else {
                        -reg
                    }
                } else {
                    denom
                };
                vol -= (0.5 * gr_au) / (kr * kr * kr * denom_reg);
            }
        }
        vol
    }
}

/// Configuration for a sub-Le-Roy Fermi-Omont Rydberg molecule calculation.
#[derive(Debug, Clone)]
pub struct MoleculeConfig {
    /// Scattering parameters for the ground-state perturber atom.
    pub scattering: ScatteringParams,
    /// Include the Omont `p`-wave gradient term (`true` by default).
    pub include_p_wave: bool,
    /// Include the ion-core / ground-atom `-alpha_0 / (2 R^4)` polarization tail (`true` by default).
    pub include_core_pol: bool,
    /// Minimum internuclear distance in `a0` (`None` auto-selects `~ 0.35 * nu^2`).
    pub r_min_a0: Option<f64>,
    /// Maximum internuclear distance in `a0` (`None` auto-selects `~ 2.45 * nu^2`).
    pub r_max_a0: Option<f64>,
    /// Number of uniform internuclear grid points (default `180`).
    pub steps: usize,
    /// Principal quantum number window `+-dn` around `nu0` for low-`L` states (default `2`).
    pub dn: usize,
    /// Maximum number of bound vibrational states to report (default `8`).
    pub max_vib_states: usize,
}

impl MoleculeConfig {
    pub fn new(scattering: ScatteringParams) -> Self {
        Self {
            scattering,
            include_p_wave: true,
            include_core_pol: true,
            r_min_a0: None,
            r_max_a0: None,
            steps: 180,
            dn: 1,
            max_vib_states: 8,
        }
    }
}

/// One point along the sub-Le-Roy Fermi-Omont Born-Oppenheimer molecular potential energy curves.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MoleculePecPoint {
    pub r_a0: f64,
    pub r_um: f64,
    /// Semiclassical Rydberg electron momentum `k(R)` in `a0^-1`.
    pub k_au: f64,
    /// Effective `s`-wave scattering length `a_s(k)` in `a0`.
    pub a_s_au: f64,
    /// Born-Oppenheimer potential `V_target(R)` relative to the target asymptote in `MHz`.
    pub target_pec_mhz: f64,
    /// First-order perturbation estimate `(a_s(k)/2) (2l+1) R_nl(R)^2 - alpha_0/(2 R^4)` in `MHz`.
    pub first_order_mhz: f64,
    /// Target bare-state overlap squared `|<target | Psi(R)>|^2`.
    pub target_overlap_sq: f64,
    /// Permanent electric dipole moment `|D(R)|` of the tracked target PEC in Debye.
    pub target_dipole_debye: f64,
    /// Deepest hydrogenic trilobite PEC `V_trilobite(R)` relative to the nearest `n_h` manifold in `GHz`.
    pub trilobite_pec_ghz: f64,
    /// Permanent electric dipole moment `|D_tril(R)|` of the deepest trilobite branch in Debye.
    pub trilobite_dipole_debye: f64,
}

/// One bound nuclear vibrational level supported by the target Rydberg-molecule PEC.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VibrationalBoundState {
    pub v: usize,
    /// Binding energy `E_v < 0` relative to the dissociation asymptote in `MHz`.
    pub binding_energy_mhz: f64,
    /// Mean internuclear bond length `<R>_v` in `a0`.
    pub mean_r_a0: f64,
    /// Mean internuclear bond length `<R>_v` in `um`.
    pub mean_r_um: f64,
    /// Root-mean-square radial width `sqrt(<R^2> - <R>^2)` in `a0`.
    pub rms_width_a0: f64,
}

/// Complete sub-Le-Roy Fermi-Omont Rydberg-molecule calculation result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RydbergMoleculeResult {
    pub rydberg_species: String,
    pub perturber_species: String,
    pub state: String,
    pub nu_eff: f64,
    /// Reduced molecular mass `mu_mol` in electron masses (`m_e`).
    pub reduced_mass_au: f64,
    /// Classical outer turning point `2 * nu^2` in `a0` (and `um`).
    pub outer_turning_point_a0: f64,
    pub outer_turning_point_um: f64,
    /// Le Roy radius `R_LR = 2 * sqrt(<r^2>)` (Rydberg-ground overlap scale) in `um`.
    pub le_roy_radius_um: f64,
    pub basis_size: usize,
    pub scattering: ScatteringParams,
    pub include_p_wave: bool,
    /// Deepest well minimum of the tracked target molecular PEC in `MHz` (and its position `r_min_well_a0`).
    pub target_well_depth_mhz: f64,
    pub target_well_r_a0: f64,
    /// Deepest well minimum of the hydrogenic trilobite PEC in `GHz` (and peak permanent dipole in Debye).
    pub trilobite_well_depth_ghz: f64,
    pub trilobite_max_dipole_debye: f64,
    /// Bound nuclear vibrational states supported by the target PEC (sorted deepest first: `v = 0, 1, ...`).
    pub vibrational_states: Vec<VibrationalBoundState>,
    /// Born-Oppenheimer potential energy curves `V(R)` across `R <= R_LR`.
    pub curve: Vec<MoleculePecPoint>,
}

struct MolBasisState {
    n: usize,
    l: usize,
    nu: f64,
    energy_au: f64,
    is_hydrogenic_manifold: bool,
}

/// Core Fermi-Omont diagonalizer shared by alkali and divalent Rydberg molecules.
#[allow(clippy::too_many_arguments)]
fn solve_fermi_omont_core(
    rydberg_species: String,
    perturber_species: String,
    state_label: String,
    nu0: f64,
    mass_ryd_amu: f64,
    mass_pert_amu: f64,
    alpha_d_core: f64,
    basis: Vec<MolBasisState>,
    target_idx: usize,
    e_manifold_ref: f64,
    cfg: &MoleculeConfig,
) -> Result<RydbergMoleculeResult> {
    let dim = basis.len();
    if dim == 0 || target_idx >= dim {
        bail!("empty molecular basis for {rydberg_species} {state_label}");
    }
    let e_target = basis[target_idx].energy_au;
    let mu_mol_au = ((mass_ryd_amu * mass_pert_amu) / (mass_ryd_amu + mass_pert_amu)) / M_E_AMU;

    // Auto-select sub-Le-Roy radial range covering the outer oscillatory lobes and turning point
    let r_tp = 2.0 * nu0 * nu0;
    let r_p_res = if cfg.include_p_wave {
        cfg.scattering
            .p_res_energy_ev
            .filter(|&er| er > 1.0e-6)
            .map(|er| 1.0 / (er / HA_TO_EV + 0.5 / (nu0 * nu0)))
            .unwrap_or(0.0)
    } else {
        0.0
    };
    let r_min_auto = (0.45 * nu0 * nu0).max(1.22 * r_p_res).max(120.0);
    let r_min = cfg.r_min_a0.unwrap_or(r_min_auto);
    let r_max = cfg.r_max_a0.unwrap_or((2.45 * nu0 * nu0).max(r_min + 200.0));
    if r_max <= r_min {
        bail!("r_max_a0 ({r_max}) must exceed r_min_a0 ({r_min})");
    }
    let n_pts = cfg.steps.clamp(25, 600);
    let r_grid: Vec<f64> =
        (0..n_pts).map(|i| r_min + (r_max - r_min) * (i as f64) / ((n_pts - 1) as f64)).collect();

    // Precompute single-orbital wavefunctions, Le Roy radius, and axial dipole matrix Z_{ab}
    let mut rad_cache = RydbergRadialCache::new(alpha_d_core, 1.0);
    let r2_target = rad_cache
        .radial_rk(
            basis[target_idx].nu,
            basis[target_idx].l,
            basis[target_idx].nu,
            basis[target_idx].l,
            2,
        )
        .max(0.0);
    let le_roy_radius_um = 2.0 * r2_target.sqrt() * A0_UM;

    // Precompute R_nl(R) and R'_nl(R) on the entire R-grid (serial cache lookup -> parallel diag!)
    let mut phi_grid = vec![vec![0.0_f64; dim]; n_pts];
    let mut dphi_grid = vec![vec![0.0_f64; dim]; n_pts];
    for (a, st) in basis.iter().enumerate() {
        let ang_pref = ((2 * st.l + 1) as f64).sqrt();
        for (ir, &r_a0) in r_grid.iter().enumerate() {
            let (rv, drv) = rad_cache.eval_radial_and_deriv(st.nu, st.l, r_a0);
            phi_grid[ir][a] = ang_pref * rv;
            dphi_grid[ir][a] = ang_pref * drv;
        }
    }

    // Axial electric dipole matrix <n_a l_a 0 | z | n_b l_b 0> = <l_a 0 | cos(theta) | l_b 0> <r>
    // Exact Clebsch-Gordan for m = 0: <l, 0 | cos(theta) | l+1, 0> = (l + 1) / sqrt((2l+1)(2l+3))
    let mut z_mat = Mat::<f64>::zeros(dim, dim);
    for a in 0..dim {
        for b in (a + 1)..dim {
            if basis[a].l.abs_diff(basis[b].l) == 1 && (basis[a].nu - basis[b].nu).abs() <= 2.5 {
                let l_lo = basis[a].l.min(basis[b].l) as f64;
                let ang = (l_lo + 1.0) / ((2.0 * l_lo + 1.0) * (2.0 * l_lo + 3.0)).sqrt();
                let rad = rad_cache.radial_rk(basis[a].nu, basis[a].l, basis[b].nu, basis[b].l, 1);
                let val = ang * rad;
                z_mat[(a, b)] = val;
                z_mat[(b, a)] = val;
            }
        }
    }

    // Parallel Born-Oppenheimer diagonalization across R-grid
    let e_rel: Vec<f64> = basis.iter().map(|st| st.energy_au - e_target).collect();
    let e_man_rel = e_manifold_ref - e_target;
    let is_hyd: Vec<bool> = basis.iter().map(|st| st.is_hydrogenic_manifold).collect();
    let scatt = cfg.scattering.clone();
    let inc_p = cfg.include_p_wave;
    let inc_pol = cfg.include_core_pol;

    let curve: Vec<MoleculePecPoint> = (0..n_pts)
        .into_par_iter()
        .map(|ir| {
            let r_a0 = r_grid[ir];
            let k_au = (2.0 / r_a0 - 1.0 / (nu0 * nu0)).max(0.0).sqrt();
            let a_s = scatt.a_s_of_k(k_au);
            let a_p3 = if inc_p { scatt.a_p3_of_k(k_au) } else { 0.0 };
            let v_pol = if inc_pol {
                -0.5 * scatt.alpha_pert_au / (r_a0 * r_a0 * r_a0 * r_a0)
            } else {
                0.0
            };

            let phi = &phi_grid[ir];
            let dphi = &dphi_grid[ir];

            let mut h = Mat::<f64>::zeros(dim, dim);
            let half_as = 0.5 * a_s;
            let coeff_p = 1.5 * a_p3;
            for a in 0..dim {
                let pa = phi[a];
                let dpa = dphi[a];
                h[(a, a)] = e_rel[a] + v_pol + half_as * pa * pa + coeff_p * dpa * dpa;
                for b in (a + 1)..dim {
                    let v = half_as * pa * phi[b] + coeff_p * dpa * dphi[b];
                    if v.abs() > 1.0e-18 {
                        h[(a, b)] = v;
                        h[(b, a)] = v;
                    }
                }
            }

            let (evals, evecs) = symmetric_eigen(&h);

            // Track target low-L state by maximum overlap with target_idx
            let mut best_col = 0usize;
            let mut best_ov = -1.0_f64;
            for c in 0..dim {
                let ov = evecs[(target_idx, c)].powi(2);
                if ov > best_ov {
                    best_ov = ov;
                    best_col = c;
                }
            }

            // Compute permanent electric dipole <Psi | -z | Psi> in Debye
            let dipole_debye = |col: usize| -> f64 {
                let v = evecs.col(col);
                let zv = &z_mat * v;
                crate::linalg::dot(v, zv.as_ref()).abs() * EA0_TO_DEBYE
            };

            let target_pec_mhz = evals[best_col] * HA_TO_MHZ;
            let target_dipole_debye = dipole_debye(best_col);
            let first_order_mhz =
                (v_pol + half_as * phi[target_idx].powi(2) + coeff_p * dphi[target_idx].powi(2))
                    * HA_TO_MHZ;

            // Identify deepest trilobite branch (dominant weight > 0.45 in hydrogenic high-L manifold)
            let mut tril_col: Option<usize> = None;
            let mut tril_e = f64::INFINITY;
            for c in 0..dim {
                let hyd_w: f64 =
                    (0..dim).filter(|&a| is_hyd[a]).map(|a| evecs[(a, c)].powi(2)).sum();
                if hyd_w > 0.45 && evals[c] < tril_e {
                    tril_e = evals[c];
                    tril_col = Some(c);
                }
            }
            let (trilobite_pec_ghz, trilobite_dipole_debye) = if let Some(tc) = tril_col {
                ((tril_e - e_man_rel) * HA_TO_GHZ, dipole_debye(tc))
            } else {
                (0.0, 0.0)
            };

            MoleculePecPoint {
                r_a0,
                r_um: r_a0 * A0_UM,
                k_au,
                a_s_au: a_s,
                target_pec_mhz,
                first_order_mhz,
                target_overlap_sq: best_ov,
                target_dipole_debye,
                trilobite_pec_ghz,
                trilobite_dipole_debye,
            }
        })
        .collect();

    // Find deepest target well (within physical outer-lobe region where target_overlap_sq > 0.25)
    let (target_well_depth_mhz, target_well_r_a0) = curve
        .iter()
        .filter(|pt| pt.target_overlap_sq > 0.25)
        .min_by(|a, b| a.target_pec_mhz.total_cmp(&b.target_pec_mhz))
        .map(|pt| (pt.target_pec_mhz, pt.r_a0))
        .unwrap_or((0.0, r_tp));

    let trilobite_well_depth_ghz =
        curve.iter().map(|pt| pt.trilobite_pec_ghz).fold(0.0_f64, f64::min);
    let trilobite_max_dipole_debye =
        curve.iter().map(|pt| pt.trilobite_dipole_debye).fold(0.0_f64, f64::max);

    // Solve 1D nuclear radial Schrodinger equation for vibrational bound states on target PEC
    // Only keep grid segment starting past any inner butterfly divergence (overlap >= 0.40)
    let vib_start = curve
        .iter()
        .rposition(|pt| pt.target_overlap_sq < 0.40)
        .map(|i| (i + 1).min(n_pts.saturating_sub(10)))
        .unwrap_or(0);
    let mut vibrational_states = Vec::new();
    let nv = n_pts - vib_start;
    if nv >= 12 {
        let dr = r_grid[1] - r_grid[0];
        let kin_pref = 1.0 / (2.0 * mu_mol_au * dr * dr);
        let mut h_vib = Mat::<f64>::zeros(nv, nv);
        for i in 0..nv {
            let v_au = curve[vib_start + i].target_pec_mhz / HA_TO_MHZ;
            h_vib[(i, i)] = 2.0 * kin_pref + v_au;
            if i + 1 < nv {
                h_vib[(i, i + 1)] = -kin_pref;
                h_vib[(i + 1, i)] = -kin_pref;
            }
        }
        let (ev_vib, vec_vib) = symmetric_eigen(&h_vib);
        let max_v = cfg.max_vib_states.max(1);
        for (col, &e_au) in ev_vib.iter().enumerate() {
            let e_mhz = e_au * HA_TO_MHZ;
            if e_mhz >= -0.05 {
                break;
            }
            // Reject box-edge artifacts with significant boundary density at the inner cutoff
            let edge_w = vec_vib[(0, col)].powi(2) + vec_vib[(nv - 1, col)].powi(2);
            if edge_w > 0.05 {
                continue;
            }
            let mut mean_r = 0.0;
            let mut mean_r2 = 0.0;
            for i in 0..nv {
                let w = vec_vib[(i, col)].powi(2);
                let rv = curve[vib_start + i].r_a0;
                mean_r += w * rv;
                mean_r2 += w * rv * rv;
            }
            let rms = (mean_r2 - mean_r * mean_r).max(0.0).sqrt();
            vibrational_states.push(VibrationalBoundState {
                v: vibrational_states.len(),
                binding_energy_mhz: e_mhz,
                mean_r_a0: mean_r,
                mean_r_um: mean_r * A0_UM,
                rms_width_a0: rms,
            });
            if vibrational_states.len() >= max_v {
                break;
            }
        }
    }

    Ok(RydbergMoleculeResult {
        rydberg_species,
        perturber_species,
        state: state_label,
        nu_eff: nu0,
        reduced_mass_au: mu_mol_au,
        outer_turning_point_a0: r_tp,
        outer_turning_point_um: r_tp * A0_UM,
        le_roy_radius_um,
        basis_size: dim,
        scattering: cfg.scattering.clone(),
        include_p_wave: cfg.include_p_wave,
        target_well_depth_mhz,
        target_well_r_a0,
        trilobite_well_depth_ghz,
        trilobite_max_dipole_debye,
        vibrational_states,
        curve,
    })
}

/// Compute sub-Le-Roy Fermi-Omont Born-Oppenheimer molecular PECs and vibrational bound states
/// for an alkali Rydberg atom `(n0, l0, j0)` bound to a ground-state perturber atom.
pub fn compute_alkali_rydberg_molecule(
    atom: &AlkaliAtom,
    state: (usize, usize, f64),
    mass_pert_amu: f64,
    cfg: &MoleculeConfig,
) -> Result<RydbergMoleculeResult> {
    let (n0, l0, j0) = state;
    let e0 = atom.energy_au(n0, l0, j0);
    let nu0 = 1.0 / (-2.0 * e0).max(1.0e-12).sqrt();
    let ad_core = atom.data.alpha_d_core_au.value;
    let aq_core = atom.data.alpha_q_core_au.value;

    let mut basis: Vec<MolBasisState> = Vec::new();
    let mut target_idx = 0usize;

    // 1. Low-L penetrating states (l = 0..=3) in the single adjacent Rydberg shell around nu0
    //    (standard Fey 2015 / Bendkowsky 2009 finite-basis renormalization for bare Fermi delta).
    let dn = cfg.dn.clamp(1, 3);
    let nu_lo = (nu0 - (dn as f64) - 0.15).max(6.0);
    let nu_hi = nu0 + (dn as f64) + 0.15;
    for l in 0..=3usize {
        let j = if l == 0 {
            0.5
        } else if l == l0 {
            j0
        } else {
            l as f64 + 0.5
        };
        let n_lo = (nu_lo.floor() as usize).saturating_sub(2).max(atom.data.n_base(l));
        let n_hi = (nu_hi.ceil() as usize) + 6;
        for n in n_lo..=n_hi {
            let e = atom.energy_au(n, l, j);
            let nu = 1.0 / (-2.0 * e).max(1.0e-12).sqrt();
            if (nu >= nu_lo && nu <= nu_hi) || (n == n0 && l == l0) {
                if n == n0 && l == l0 {
                    target_idx = basis.len();
                }
                basis.push(MolBasisState { n, l, nu, energy_au: e, is_hydrogenic_manifold: false });
            }
        }
    }

    // 2. Single nearest quasi-degenerate hydrogenic high-L trilobite manifold (l = 4..n_h - 1)
    let n_hyd_center = nu0.round() as usize;
    let e_manifold_ref = -0.5 / ((n_hyd_center as f64) * (n_hyd_center as f64));
    for l in 4..n_hyd_center {
        let mu_pol = core_polarization_quantum_defect(n_hyd_center, l, ad_core, aq_core);
        let nu = (n_hyd_center as f64) - mu_pol;
        let e = -0.5 / (nu * nu);
        basis.push(MolBasisState {
            n: n_hyd_center,
            l,
            nu,
            energy_au: e,
            is_hydrogenic_manifold: true,
        });
    }

    let label = format!("{}{}{}/2", n0, l_letter(l0), (2.0 * j0).round() as i32);
    solve_fermi_omont_core(
        atom.data.species.clone(),
        cfg.scattering.species.clone(),
        label,
        nu0,
        atom.data.mass_amu.value,
        mass_pert_amu,
        ad_core,
        basis,
        target_idx,
        e_manifold_ref,
        cfg,
    )
}

/// Compute sub-Le-Roy Fermi-Omont Born-Oppenheimer molecular PECs and vibrational bound states
/// for an even-isotope divalent Rydberg atom `(n0, l0, s0, j0)` bound to a ground-state perturber.
pub fn compute_divalent_rydberg_molecule(
    atom: &DivalentAtom,
    state: (usize, usize, usize, f64),
    mass_pert_amu: f64,
    cfg: &MoleculeConfig,
) -> Result<RydbergMoleculeResult> {
    let (n0, l0, s0, j0) = state;
    let lv0 = atom.level(n0, l0, s0, j0)?;
    let nu0 = lv0.nu;
    let ad_core = atom.data.alpha_d_core_au.value;
    let aq_core = atom.data.alpha_q_core_au.value;

    let mut basis: Vec<MolBasisState> = Vec::new();
    let mut target_idx = 0usize;

    // 1. Low-L divalent MQDT states (l = 0..=3, matching spin s0) in the single adjacent Rydberg shell
    let dn = cfg.dn.clamp(1, 3);
    let nu_lo = (nu0 - (dn as f64) - 0.15).max(6.0);
    let nu_hi = nu0 + (dn as f64) + 0.15;
    for l in 0..=3usize {
        let j = if l == l0 { j0 } else { (l + s0) as f64 };
        let n_lo = (nu_lo.floor() as usize).saturating_sub(2).max(6);
        let n_hi = (nu_hi.ceil() as usize) + 6;
        for n in n_lo..=n_hi {
            if let Ok(lv) = atom.level(n, l, s0, j) {
                if (lv.nu >= nu_lo && lv.nu <= nu_hi) || (n == n0 && l == l0) {
                    if n == n0 && l == l0 {
                        target_idx = basis.len();
                    }
                    basis.push(MolBasisState {
                        n,
                        l,
                        nu: lv.nu,
                        energy_au: lv.energy_au(),
                        is_hydrogenic_manifold: false,
                    });
                }
            }
        }
    }
    if !basis.iter().any(|st| st.n == n0 && st.l == l0) {
        target_idx = basis.len();
        basis.push(MolBasisState {
            n: n0,
            l: l0,
            nu: lv0.nu,
            energy_au: lv0.energy_au(),
            is_hydrogenic_manifold: false,
        });
    }

    // 2. Single nearest quasi-degenerate hydrogenic high-L trilobite manifold (l = 4..n_h - 1)
    let n_hyd_center = nu0.round() as usize;
    let e_manifold_ref = -0.5 / ((n_hyd_center as f64) * (n_hyd_center as f64));
    for l in 4..n_hyd_center {
        let mu_pol = core_polarization_quantum_defect(n_hyd_center, l, ad_core, aq_core);
        let nu = (n_hyd_center as f64) - mu_pol;
        let e = -0.5 / (nu * nu);
        basis.push(MolBasisState {
            n: n_hyd_center,
            l,
            nu,
            energy_au: e,
            is_hydrogenic_manifold: true,
        });
    }

    solve_fermi_omont_core(
        atom.data.species.clone(),
        cfg.scattering.species.clone(),
        lv0.display_label(),
        nu0,
        atom.data.mass_amu.value,
        mass_pert_amu,
        0.0, // Pure Coulomb outer radial matching matches divalent MQDT radial convention
        basis,
        target_idx,
        e_manifold_ref,
        cfg,
    )
}
