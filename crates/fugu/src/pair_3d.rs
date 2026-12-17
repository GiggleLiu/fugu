//! Unified 3D non-collinear `(E, B, R)` single-atom and heteronuclear/homonuclear dense
//! multi-multipole pair solver across single-valence alkalis (`AlkaliAtom`), even divalent
//! atoms (`DivalentAtom`), and nuclear-spin hyperfine divalent isotopes (`HyperfineMqdtAtom`:
//! `171Yb`, `173Yb`, `87Sr`).
//!
//! Features:
//! - Arbitrary non-collinear 3D electric field `E = (E_x, E_y, E_z)` (`V/cm`), magnetic field
//!   `B = (B_x, B_y, B_z)` (`Gauss`), and interatomic axis `R_hat(theta, phi)` (`deg`).
//! - Exact complex Hermitian single-atom Stark (`+r . E`), paramagnetic Zeeman (`(1/2) mu . B`),
//!   and diamagnetic (`(1/8) |B x r|^2`) diagonalization in the full `(u, m)` basis.
//! - Species-agnostic heteronuclear & mixed-species dense pair diagonalization (`88Sr + 174Yb`,
//!   `87Rb + 88Sr`, `87Rb + 171Yb`, `171Yb + 87Sr`, `171Yb + 173Yb`, etc.) through multipole
//!   order 5 (`R^-3 + R^-4 + R^-5`) with exact `C5, C6, C8`, Le Roy radius `R_LR`, and
//!   Rydberg spaghetti diagnostics.

use std::collections::{BTreeMap, HashMap};
use std::f64::consts::PI;

use crate::Method;
use anyhow::{bail, Result};
use colmat::{c64, Mat};
use serde::{Deserialize, Serialize};

use crate::alkali::AlkaliAtom;
use crate::angular::{
    ck_fj, ck_j, ck_lsj, mu_red_fj, mu_red_lsj, multipole_angular_weight, wigner3j,
};
use crate::constants::{
    l_letter, A0_UM, B_AU_GAUSS, C3_AU_TO_GHZ_UM3, C5_AU_TO_GHZ_UM5, C6_AU_TO_GHZ_UM6,
    C8_AU_TO_GHZ_UM8, E_AU_V_PER_CM, HA_TO_MHZ,
};
use crate::divalent::{DivalentAtom, DivalentLevel};
use crate::hyperfine_mqdt::{HyperfineMqdtAtom, HyperfineMqdtLevel};
use crate::linalg::{hermitian_eigen, matmul_adj_a_c64, matmul_c64, symmetric_eigen};
use crate::numerov::RydbergRadialCache;
use crate::pair::{
    DressedPairState, ForsterChannel, PairCurvePoint, PairInteractionResult, PairSpectrumPoint,
};
use crate::par::*;

/// Full 3D external-field and interatomic-axis geometry in the lab frame.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct FieldGeometry3D {
    /// Electric field vector `(E_x, E_y, E_z)` in `V/cm`.
    pub e_vec_v_cm: [f64; 3],
    /// Magnetic field vector `(B_x, B_y, B_z)` in `Gauss`.
    pub b_vec_gauss: [f64; 3],
    /// Polar angle `theta` (degrees) of interatomic axis `R_hat` from lab `+z`.
    pub theta_deg: f64,
    /// Azimuthal angle `phi` (degrees) of interatomic axis `R_hat` in lab `xy`-plane.
    pub phi_deg: f64,
    /// Optional quantization axis `q_hat` along which `m_target` is defined
    /// (`None` defaults to lab `+z`; set to `B_hat` for field-aligned tracking under 3D rotations).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quantization_axis: Option<[f64; 3]>,
}

impl FieldGeometry3D {
    /// Standard collinear `(0, 0, E_z)` and `(0, 0, B_z)` geometry with interatomic angle `theta_deg`.
    pub fn collinear(e_z_v_cm: f64, b_z_gauss: f64, theta_deg: f64) -> Self {
        Self {
            e_vec_v_cm: [0.0, 0.0, e_z_v_cm],
            b_vec_gauss: [0.0, 0.0, b_z_gauss],
            theta_deg,
            phi_deg: 0.0,
            quantization_axis: None,
        }
    }

    /// True if `E`, `B`, and `quantization_axis` all align with lab `+z`.
    pub fn is_collinear_fields(&self) -> bool {
        let e_t = self.e_vec_v_cm[0].hypot(self.e_vec_v_cm[1]);
        let b_t = self.b_vec_gauss[0].hypot(self.b_vec_gauss[1]);
        let q_z = match self.quantization_axis {
            None => true,
            Some(q) => q[0].hypot(q[1]) < 1.0e-12 && q[2] > 0.0,
        };
        e_t < 1.0e-12 && b_t < 1.0e-12 && q_z
    }

    /// Magnitude `|E|` in `V/cm`.
    pub fn e_mag_v_cm(&self) -> f64 {
        (self.e_vec_v_cm[0].powi(2) + self.e_vec_v_cm[1].powi(2) + self.e_vec_v_cm[2].powi(2))
            .sqrt()
    }

    /// Magnitude `|B|` in `Gauss`.
    pub fn b_mag_gauss(&self) -> f64 {
        (self.b_vec_gauss[0].powi(2) + self.b_vec_gauss[1].powi(2) + self.b_vec_gauss[2].powi(2))
            .sqrt()
    }

    /// Unit interatomic direction vector `R_hat = (sin theta cos phi, sin theta sin phi, cos theta)`.
    pub fn r_hat(&self) -> [f64; 3] {
        let th = self.theta_deg.to_radians();
        let ph = self.phi_deg.to_radians();
        [th.sin() * ph.cos(), th.sin() * ph.sin(), th.cos()]
    }

    /// Apply a `3x3` orthogonal rotation matrix `rot` simultaneously to `E`, `B`, `R_hat`, and `quantization_axis`.
    pub fn rotate(&self, rot: &[[f64; 3]; 3]) -> Self {
        let apply = |v: [f64; 3]| -> [f64; 3] {
            [
                rot[0][0] * v[0] + rot[0][1] * v[1] + rot[0][2] * v[2],
                rot[1][0] * v[0] + rot[1][1] * v[1] + rot[1][2] * v[2],
                rot[2][0] * v[0] + rot[2][1] * v[1] + rot[2][2] * v[2],
            ]
        };
        let r_rot = apply(self.r_hat());
        let r_norm = (r_rot[0].powi(2) + r_rot[1].powi(2) + r_rot[2].powi(2)).sqrt().max(1.0e-15);
        let th_deg = (r_rot[2] / r_norm).clamp(-1.0, 1.0).acos().to_degrees();
        let ph_deg = r_rot[1].atan2(r_rot[0]).to_degrees();
        let q_rot = self.quantization_axis.map(apply);
        Self {
            e_vec_v_cm: apply(self.e_vec_v_cm),
            b_vec_gauss: apply(self.b_vec_gauss),
            theta_deg: th_deg,
            phi_deg: ph_deg,
            quantization_axis: q_rot,
        }
    }
}

/// One bare single-atom eigenstate in a species-agnostic manifold.
#[derive(Debug, Clone)]
pub struct BareAtomLevel {
    pub label: String,
    pub energy_au: f64,
    /// Total angular momentum `J` (alkali / even divalent) or `F` (odd hyperfine divalent).
    pub ang_mom: f64,
    /// Dominant orbital angular momentum `l` (for parity selection rules).
    pub l: usize,
    pub nu: f64,
    pub open_frac: f64,
    pub r2_exp_a02: f64,
}

/// Species-agnostic bare single-atom Rydberg manifold with precomputed reduced spherical tensors.
#[derive(Debug, Clone)]
pub struct SingleAtomManifold {
    pub energy_methods: Vec<Method>,
    /// Correlated magnetic-moment methods (e.g. `DeaEomCcsd`/`DcbCi` Landé `g_J`) used only when
    /// a nonzero magnetic field activates the paramagnetic coupling `mu_red`.
    pub magnetic_methods: Vec<Method>,
    /// Whether `mu_red` was prepared with magnetic moments (including correlated low-`n` Landé
    /// `g_J` factors for divalent species). Zero-`B` manifolds built with
    /// `from_divalent_with_magnetic(..., false)` leave `magnetic_ready = false` and are rejected
    /// by magnetic-field calculations.
    pub magnetic_ready: bool,
    pub species: String,
    pub target_bare: usize,
    pub m_target: f64,
    pub bare: Vec<BareAtomLevel>,
    /// Reduced E1 tensor `<u || r C^(1) || v>` (`n_bare x n_bare`, row-major).
    pub d1_red: Vec<f64>,
    /// Reduced E2 tensor `<u || r^2 C^(2) || v>` (`n_bare x n_bare`, row-major).
    pub d2_red: Vec<f64>,
    /// Reduced E3 octupole tensor `<u || r^3 C^(3) || v>` (`n_bare x n_bare`, row-major) for order-5 `(1,3)+(3,1)`.
    pub d3_red: Vec<f64>,
    /// Reduced paramagnetic moment `<u || mu^(1) || v>` (`n_bare x n_bare`, row-major).
    pub mu_red: Vec<f64>,
    /// Isotropic scalar radial `<u | r^2 | v>_iso` (`n_bare x n_bare`, row-major) for diamagnetic term.
    pub r2_iso: Vec<f64>,
}

impl SingleAtomManifold {
    /// Build a species-agnostic manifold around an alkali or singly charged ion state `(n0, l0, j0, mj0)`.
    pub fn from_alkali(
        atom: &AlkaliAtom,
        state: (usize, usize, f64, f64),
        dn: usize,
        l_max: usize,
        need_d2: bool,
    ) -> Result<Self> {
        let (n0, l0, j0, mj0) = state;
        if mj0.abs() > j0 + 1.0e-9 {
            bail!("|m_j| ({mj0}) exceeds J ({j0}) for {}", atom.data.species);
        }
        let ad = atom.data.alpha_d_core_au.value;
        let z_net = atom.data.z_net_f();
        let l_cap = if need_d2 { l_max.max(l0 + 3) } else { l_max.max(l0 + 2) };
        let n_lo = n0.saturating_sub(dn).max(4);
        let n_hi = n0 + dn;

        let mut bare_keys: Vec<(usize, usize, f64)> = Vec::new();
        for l in 0..=l_cap {
            let n_min_l = n_lo.max(atom.data.n_base(l));
            let j_list: Vec<f64> =
                if l == 0 { vec![0.5] } else { vec![l as f64 - 0.5, l as f64 + 0.5] };
            for n in n_min_l..=n_hi {
                for &j in &j_list {
                    bare_keys.push((n, l, j));
                }
            }
        }
        if !bare_keys.iter().any(|&(n, l, j)| n == n0 && l == l0 && (j - j0).abs() < 1.0e-6) {
            bare_keys.push((n0, l0, j0));
        }

        let mut rad_cache = RydbergRadialCache::new(ad, z_net);
        let mut bare = Vec::with_capacity(bare_keys.len());
        let mut target_bare = 0usize;
        let mut energy_methods = Vec::new();
        for (idx, &(n, l, j)) in bare_keys.iter().enumerate() {
            let level = atom.level(n, l, j);
            let (e_au, nu) = (level.energy_au, level.nu);
            Method::extend(&mut energy_methods, level.methods);
            let r2 = rad_cache.radial_rk(nu, l, nu, l, 2).max(0.0);
            if n == n0 && l == l0 && (j - j0).abs() < 1.0e-6 {
                target_bare = idx;
            }
            bare.push(BareAtomLevel {
                label: format!("{}{}{}/2", n, l_letter(l), (2.0 * j).round() as i32),
                energy_au: e_au,
                ang_mom: j,
                l,
                nu,
                open_frac: 1.0,
                r2_exp_a02: r2,
            });
        }

        let n_bare = bare.len();
        let mut d1_red = vec![0.0_f64; n_bare * n_bare];
        let mut d2_red = vec![0.0_f64; n_bare * n_bare];
        let mut d3_red = vec![0.0_f64; n_bare * n_bare];
        let mut mu_red = vec![0.0_f64; n_bare * n_bare];
        let mut r2_iso = vec![0.0_f64; n_bare * n_bare];

        for u in 0..n_bare {
            let lu = &bare[u];
            r2_iso[u * n_bare + u] = lu.r2_exp_a02;
            mu_red[u * n_bare + u] = mu_red_lsj(lu.l, 0.5, lu.ang_mom, lu.ang_mom);
            if lu.ang_mom >= 1.0 - 1.0e-9 && lu.l >= 1 {
                let ang2 = ck_j(lu.l, lu.ang_mom, lu.l, lu.ang_mom, 2);
                if ang2.abs() > 1.0e-12 {
                    d2_red[u * n_bare + u] = ang2 * lu.r2_exp_a02;
                }
            }
            for v in (u + 1)..n_bare {
                let lv = &bare[v];
                let dl = lu.l.abs_diff(lv.l);
                let dj = (lu.ang_mom - lv.ang_mom).abs();
                let sgn_uv = if ((lu.ang_mom - lv.ang_mom).round() as i32).rem_euclid(2) == 0 {
                    1.0
                } else {
                    -1.0
                };
                if dl == 1 && dj <= 1.0 + 1.0e-9 {
                    let ang = ck_j(lu.l, lu.ang_mom, lv.l, lv.ang_mom, 1);
                    if ang.abs() > 1.0e-12 {
                        let rad = rad_cache.radial_rk(lu.nu, lu.l, lv.nu, lv.l, 1);
                        let val = ang * rad;
                        d1_red[u * n_bare + v] = val;
                        d1_red[v * n_bare + u] = sgn_uv * val;
                    }
                }
                if need_d2
                    && (dl == 1 || dl == 3)
                    && dj <= 3.0 + 1.0e-9
                    && (lu.ang_mom + lv.ang_mom) >= 3.0 - 1.0e-9
                    && (lu.l + lv.l) >= 3
                    && (lu.nu - lv.nu).abs() <= 4.5
                {
                    let ang3 = ck_j(lu.l, lu.ang_mom, lv.l, lv.ang_mom, 3);
                    if ang3.abs() > 1.0e-12 {
                        let r3 = rad_cache.radial_rk(lu.nu, lu.l, lv.nu, lv.l, 3);
                        let val = ang3 * r3;
                        d3_red[u * n_bare + v] = val;
                        d3_red[v * n_bare + u] = sgn_uv * val;
                    }
                }
                if dl == 0 || dl == 2 {
                    let dnu_uv = (lu.nu - lv.nu).abs();
                    if dl == 0 && dj <= 1.0 + 1.0e-9 && dnu_uv <= 3.5 {
                        let m_ang = mu_red_lsj(lu.l, 0.5, lu.ang_mom, lv.ang_mom);
                        if m_ang.abs() > 1.0e-12 {
                            let ov = rad_cache.radial_rk(lu.nu, lu.l, lv.nu, lv.l, 0);
                            let val = m_ang * ov;
                            mu_red[u * n_bare + v] = val;
                            mu_red[v * n_bare + u] = sgn_uv * val;
                        }
                    }
                    if dl == 0 && dj < 1.0e-9 && dnu_uv <= 3.5 {
                        let r2 = rad_cache.radial_rk(lu.nu, lu.l, lv.nu, lv.l, 2);
                        r2_iso[u * n_bare + v] = r2;
                        r2_iso[v * n_bare + u] = r2;
                    }
                    if (need_d2 || dnu_uv <= 3.5)
                        && dj <= 2.0 + 1.0e-9
                        && (lu.ang_mom + lv.ang_mom) >= 2.0 - 1.0e-9
                        && (lu.l + lv.l) >= 2
                    {
                        let ang2 = ck_j(lu.l, lu.ang_mom, lv.l, lv.ang_mom, 2);
                        if ang2.abs() > 1.0e-12 {
                            let r2 = rad_cache.radial_rk(lu.nu, lu.l, lv.nu, lv.l, 2);
                            let val = ang2 * r2;
                            d2_red[u * n_bare + v] = val;
                            d2_red[v * n_bare + u] = sgn_uv * val;
                        }
                    }
                }
            }
        }

        Ok(Self {
            energy_methods,
            magnetic_methods: Vec::new(),
            magnetic_ready: true,
            species: atom.data.species.clone(),
            target_bare,
            m_target: mj0,
            bare,
            d1_red,
            d2_red,
            d3_red,
            mu_red,
            r2_iso,
        })
    }

    /// Build a species-agnostic manifold around an even-isotope divalent MQDT state `(n0, l0, s0, j0, mj0)`.
    pub fn from_divalent(
        atom: &DivalentAtom,
        state: (usize, usize, usize, f64, f64),
        dn: usize,
        l_max: usize,
        need_d2: bool,
    ) -> Result<Self> {
        Self::from_divalent_with_magnetic(atom, state, dn, l_max, need_d2, true)
    }

    /// Build a species-agnostic manifold around an even-isotope divalent MQDT state, resolving
    /// correlated low-`n` Landé `g_J` factors only when `need_magnetic` is true (skipping
    /// unnecessary four-component core solves at zero magnetic field).
    ///
    /// When `need_magnetic` is `false`, `mu_red` is left zeroed and `magnetic_ready` is `false`;
    /// passing such a manifold to a nonzero-`B` `compute_pair_3d` call returns an error.
    pub fn from_divalent_with_magnetic(
        atom: &DivalentAtom,
        state: (usize, usize, usize, f64, f64),
        dn: usize,
        l_max: usize,
        need_d2: bool,
        need_magnetic: bool,
    ) -> Result<Self> {
        let (n0, l0, s0, j0, mj0) = state;
        if mj0.abs() > j0 + 1.0e-9 {
            bail!("|m_J| ({mj0}) exceeds J ({j0}) for {}", atom.data.species);
        }
        let mut lv0 = atom.level(n0, l0, s0, j0)?;
        atom.resolve_correlated_gj_native(need_magnetic, &mut lv0)?;
        let dnu = (dn.max(2) as f64) + 0.6;
        let nu_lo = (lv0.nu - dnu).max(8.0);
        let nu_hi = lv0.nu + dnu;
        let l_cap = if need_d2 { l_max.max(l0 + 3) } else { l_max.max(l0 + 2) };
        let n_lo = n0.saturating_sub(dn + 2).max(6);
        let n_hi = n0 + dn + 3;

        let mut raw_levels: Vec<DivalentLevel> = Vec::new();
        for l in 0..=l_cap {
            for s in [0usize, 1usize] {
                let j_lo = l.abs_diff(s);
                let j_hi = l + s;
                for ji in j_lo..=j_hi {
                    let j = ji as f64;
                    for n in n_lo..=n_hi {
                        if let Ok(mut lv) = atom.level(n, l, s, j) {
                            if lv.nu >= nu_lo && lv.nu <= nu_hi {
                                atom.resolve_correlated_gj_native(need_magnetic, &mut lv)?;
                                raw_levels.push(lv);
                            }
                        }
                    }
                }
            }
        }
        let target_bare =
            if let Some((idx, _)) = raw_levels.iter().enumerate().find(|(_, lv)| {
                lv.n == n0 && lv.l == l0 && lv.s == s0 && (lv.j - j0).abs() < 1.0e-6
            }) {
                idx
            } else {
                raw_levels.push(lv0.clone());
                raw_levels.len() - 1
            };

        let mut rad_cache = RydbergRadialCache::new(0.0, 1.0);
        let n_bare = raw_levels.len();
        let mut bare = Vec::with_capacity(n_bare);
        for lv in &raw_levels {
            let r2 = rad_cache.radial_rk(lv.nu, lv.l, lv.nu, lv.l, 2).max(0.0);
            bare.push(BareAtomLevel {
                label: lv.display_label(),
                energy_au: lv.energy_au(),
                ang_mom: lv.j,
                l: lv.l,
                nu: lv.nu,
                open_frac: lv.open_channel_fraction,
                r2_exp_a02: r2,
            });
        }

        let mut d1_red = vec![0.0_f64; n_bare * n_bare];
        let mut d2_red = vec![0.0_f64; n_bare * n_bare];
        let mut d3_red = vec![0.0_f64; n_bare * n_bare];
        let mut mu_red = vec![0.0_f64; n_bare * n_bare];
        let mut r2_iso = vec![0.0_f64; n_bare * n_bare];

        for u in 0..n_bare {
            let lu = &raw_levels[u];
            let r2_u = bare[u].r2_exp_a02;
            r2_iso[u * n_bare + u] = r2_u;
            if need_magnetic {
                mu_red[u * n_bare + u] =
                    lu.lande_gj * (lu.j * (lu.j + 1.0) * (2.0 * lu.j + 1.0)).sqrt();
            }
            if lu.j >= 1.0 - 1.0e-9 && lu.l >= 1 {
                let ang2 =
                    lu.ls_singlet_amp * lu.ls_singlet_amp * ck_lsj(lu.l, 0.0, lu.j, lu.l, lu.j, 2)
                        + lu.ls_triplet_amp
                            * lu.ls_triplet_amp
                            * ck_lsj(lu.l, 1.0, lu.j, lu.l, lu.j, 2);
                if ang2.abs() > 1.0e-12 {
                    d2_red[u * n_bare + u] = ang2 * r2_u;
                }
            }
            for v in (u + 1)..n_bare {
                let lv = &raw_levels[v];
                let dl = lu.l.abs_diff(lv.l);
                let dj = (lu.j - lv.j).abs();
                let sgn_uv =
                    if ((lu.j - lv.j).round() as i32).rem_euclid(2) == 0 { 1.0 } else { -1.0 };
                if dl == 1 && dj <= 1.0 + 1.0e-9 {
                    let ang = lu.ls_singlet_amp
                        * lv.ls_singlet_amp
                        * ck_lsj(lu.l, 0.0, lu.j, lv.l, lv.j, 1)
                        + lu.ls_triplet_amp
                            * lv.ls_triplet_amp
                            * ck_lsj(lu.l, 1.0, lu.j, lv.l, lv.j, 1);
                    if ang.abs() > 1.0e-12 {
                        let rad = rad_cache.radial_rk(lu.nu, lu.l, lv.nu, lv.l, 1);
                        let val = ang * rad;
                        d1_red[u * n_bare + v] = val;
                        d1_red[v * n_bare + u] = sgn_uv * val;
                    }
                }
                if need_d2
                    && (dl == 1 || dl == 3)
                    && dj <= 3.0 + 1.0e-9
                    && (lu.j + lv.j) >= 3.0 - 1.0e-9
                    && (lu.l + lv.l) >= 3
                    && (lu.nu - lv.nu).abs() <= 4.5
                {
                    let ang3 = lu.ls_singlet_amp
                        * lv.ls_singlet_amp
                        * ck_lsj(lu.l, 0.0, lu.j, lv.l, lv.j, 3)
                        + lu.ls_triplet_amp
                            * lv.ls_triplet_amp
                            * ck_lsj(lu.l, 1.0, lu.j, lv.l, lv.j, 3);
                    if ang3.abs() > 1.0e-12 {
                        let r3 = rad_cache.radial_rk(lu.nu, lu.l, lv.nu, lv.l, 3);
                        let val = ang3 * r3;
                        d3_red[u * n_bare + v] = val;
                        d3_red[v * n_bare + u] = sgn_uv * val;
                    }
                }
                if dl == 0 || dl == 2 {
                    let dnu_uv = (lu.nu - lv.nu).abs();
                    if need_magnetic && dl == 0 && dj <= 1.0 + 1.0e-9 && dnu_uv <= 3.5 {
                        let m_ang = lu.ls_singlet_amp
                            * lv.ls_singlet_amp
                            * mu_red_lsj(lu.l, 0.0, lu.j, lv.j)
                            + lu.ls_triplet_amp
                                * lv.ls_triplet_amp
                                * mu_red_lsj(lu.l, 1.0, lu.j, lv.j);
                        if m_ang.abs() > 1.0e-12 {
                            let ov = rad_cache.radial_rk(lu.nu, lu.l, lv.nu, lv.l, 0);
                            let val = m_ang * ov;
                            mu_red[u * n_bare + v] = val;
                            mu_red[v * n_bare + u] = sgn_uv * val;
                        }
                    }
                    if dl == 0 && dj < 1.0e-9 && dnu_uv <= 3.5 {
                        let spin_ov = lu.ls_singlet_amp * lv.ls_singlet_amp
                            + lu.ls_triplet_amp * lv.ls_triplet_amp;
                        if spin_ov.abs() > 1.0e-12 {
                            let r2 = rad_cache.radial_rk(lu.nu, lu.l, lv.nu, lv.l, 2);
                            let val = spin_ov * r2;
                            r2_iso[u * n_bare + v] = val;
                            r2_iso[v * n_bare + u] = val;
                        }
                    }
                    if (need_d2 || dnu_uv <= 3.5)
                        && dj <= 2.0 + 1.0e-9
                        && (lu.j + lv.j) >= 2.0 - 1.0e-9
                        && (lu.l + lv.l) >= 2
                    {
                        let ang2 = lu.ls_singlet_amp
                            * lv.ls_singlet_amp
                            * ck_lsj(lu.l, 0.0, lu.j, lv.l, lv.j, 2)
                            + lu.ls_triplet_amp
                                * lv.ls_triplet_amp
                                * ck_lsj(lu.l, 1.0, lu.j, lv.l, lv.j, 2);
                        if ang2.abs() > 1.0e-12 {
                            let r2 = rad_cache.radial_rk(lu.nu, lu.l, lv.nu, lv.l, 2);
                            let val = ang2 * r2;
                            d2_red[u * n_bare + v] = val;
                            d2_red[v * n_bare + u] = sgn_uv * val;
                        }
                    }
                }
            }
        }

        let mut energy_methods = lv0.methods.clone();
        let mut magnetic_methods = Vec::new();
        for level in &raw_levels {
            Method::extend(&mut energy_methods, level.methods.iter().copied());
            if let Some(gj_methods) = level.field_methods.get("lande_gj") {
                Method::extend(
                    &mut magnetic_methods,
                    gj_methods
                        .iter()
                        .copied()
                        .filter(|m| matches!(m, Method::DeaEomCcsd | Method::DcbCi)),
                );
            }
        }
        Ok(Self {
            energy_methods,
            magnetic_methods,
            magnetic_ready: need_magnetic,
            species: atom.data.species.clone(),
            target_bare,
            m_target: mj0,
            bare,
            d1_red,
            d2_red,
            d3_red,
            mu_red,
            r2_iso,
        })
    }

    /// Build a species-agnostic manifold around a nuclear-spin `FJ` hyperfine MQDT state
    /// (`171Yb`, `173Yb`, `87Sr`).
    pub fn from_hyperfine(
        atom: &HyperfineMqdtAtom,
        target: &HyperfineMqdtLevel,
        mf: f64,
        dn: usize,
        l_max: usize,
        need_d2: bool,
    ) -> Result<Self> {
        if mf.abs() > target.f + 1.0e-9 {
            bail!("|m_F| ({mf}) exceeds F ({}) for {}", target.f, atom.data.species);
        }
        let dnu = (dn.max(2) as f64) + 0.6;
        let nu_lo = (target.nu - dnu).max(10.0);
        let nu_hi = target.nu + dnu;
        let l_cap = l_max.max(target.l + 1);
        let i_nuc = atom.data.nuclear_spin_i.value;
        let is_yb171 = atom.is_yb171();
        let f_reach = if is_yb171 {
            10.0
        } else if need_d2 {
            3.0
        } else {
            2.0
        };

        let mut raw_levels: Vec<HyperfineMqdtLevel> = Vec::new();
        let mut visited_yb_odd_f2: Vec<i32> = Vec::new();
        for l in 0..=l_cap {
            for f in atom.allowed_f_for_l(l) {
                if (f - target.f).abs() > f_reach + 1.0e-9 {
                    continue;
                }
                atom.check_series_domain(l, nu_lo)?;
                let f2 = (2.0 * f).round() as i32;
                let lvs = if is_yb171 && (l == 1 || l == 3) && (f2 == 3 || f2 == 5) {
                    if visited_yb_odd_f2.contains(&f2) {
                        continue;
                    }
                    visited_yb_odd_f2.push(f2);
                    atom.series_odd_parity_nu(f, nu_lo, nu_hi).unwrap_or_default()
                } else {
                    atom.series_nu(l, f, nu_lo, nu_hi).unwrap_or_default()
                };
                raw_levels.extend(lvs);
            }
        }
        let target_bare = if let Some((idx, _)) = raw_levels
            .iter()
            .enumerate()
            .filter(|(_, lv)| (lv.f - target.f).abs() < 1.0e-9 && lv.l == target.l)
            .min_by(|(_, a), (_, b)| (a.nu - target.nu).abs().total_cmp(&(b.nu - target.nu).abs()))
            .filter(|(_, lv)| (lv.nu - target.nu).abs() < 1.0e-3)
        {
            idx
        } else {
            raw_levels.push(target.clone());
            raw_levels.len() - 1
        };

        let mut rad_cache = RydbergRadialCache::new(0.0, 1.0);
        let n_bare = raw_levels.len();
        let mut bare = Vec::with_capacity(n_bare);
        let mut d1_red = vec![0.0_f64; n_bare * n_bare];
        let mut d2_red = vec![0.0_f64; n_bare * n_bare];
        let mut d3_red = vec![0.0_f64; n_bare * n_bare];
        let mut mu_red = vec![0.0_f64; n_bare * n_bare];
        let mut r2_iso = vec![0.0_f64; n_bare * n_bare];

        for (u, lu) in raw_levels.iter().enumerate() {
            let mut iso_u = 0.0;
            let mut w_open = 0.0;
            let mut r2_exp = 0.0;
            for ch1 in &lu.open_channels {
                let a1 = lu.channel_amps[ch1.idx];
                if a1.abs() < 1.0e-10 {
                    continue;
                }
                let r2_diag = rad_cache
                    .radial_rk(lu.channel_nus[ch1.idx], ch1.lr, lu.channel_nus[ch1.idx], ch1.lr, 2)
                    .max(0.0);
                r2_exp += a1 * a1 * r2_diag;
                w_open += a1 * a1;
                for ch2 in &lu.open_channels {
                    if (ch1.fc - ch2.fc).abs() > 1.0e-9
                        || ch1.lr != ch2.lr
                        || (ch1.jr - ch2.jr).abs() > 1.0e-9
                    {
                        continue;
                    }
                    let a2 = lu.channel_amps[ch2.idx];
                    if a2.abs() < 1.0e-10 {
                        continue;
                    }
                    let r2 = rad_cache.radial_rk(
                        lu.channel_nus[ch1.idx],
                        ch1.lr,
                        lu.channel_nus[ch2.idx],
                        ch2.lr,
                        2,
                    );
                    iso_u += a1 * a2 * r2;
                }
            }
            if w_open > 1.0e-6 {
                r2_exp /= w_open;
            }
            r2_iso[u * n_bare + u] = iso_u;
            mu_red[u * n_bare + u] =
                lu.lande_gf * (lu.f * (lu.f + 1.0) * (2.0 * lu.f + 1.0)).sqrt();
            if lu.f >= 1.0 - 1.0e-9 {
                let mut tot2 = 0.0;
                for ch1 in &lu.open_channels {
                    let a1 = lu.channel_amps[ch1.idx];
                    if a1.abs() < 1.0e-10 {
                        continue;
                    }
                    for ch2 in &lu.open_channels {
                        let dl = ch1.lr.abs_diff(ch2.lr);
                        if (ch1.fc - ch2.fc).abs() > 1.0e-9
                            || (dl != 0 && dl != 2)
                            || (ch1.lr + ch2.lr < 2)
                        {
                            continue;
                        }
                        let a2 = lu.channel_amps[ch2.idx];
                        if a2.abs() < 1.0e-10 {
                            continue;
                        }
                        let ang =
                            ck_fj(ch1.fc, ch1.lr, ch1.jr, lu.f, ch2.fc, ch2.lr, ch2.jr, lu.f, 2);
                        if ang.abs() < 1.0e-12 {
                            continue;
                        }
                        let r2 = rad_cache.radial_rk(
                            lu.channel_nus[ch1.idx],
                            ch1.lr,
                            lu.channel_nus[ch2.idx],
                            ch2.lr,
                            2,
                        );
                        tot2 += a1 * a2 * ang * r2;
                    }
                }
                d2_red[u * n_bare + u] = tot2;
            }
            bare.push(BareAtomLevel {
                label: lu.display_label(),
                energy_au: lu.energy_au(),
                ang_mom: lu.f,
                l: lu.l,
                nu: lu.nu,
                open_frac: lu.open_channel_fraction,
                r2_exp_a02: r2_exp,
            });
        }

        for u in 0..n_bare {
            let lu = &raw_levels[u];
            for v in (u + 1)..n_bare {
                let lv = &raw_levels[v];
                let df = (lu.f - lv.f).abs();
                let odd_parity = !(lu.l + lv.l).is_multiple_of(2);
                let sgn_uv =
                    if ((lu.f - lv.f).round() as i32).rem_euclid(2) == 0 { 1.0 } else { -1.0 };
                if odd_parity && df <= 1.0 + 1.0e-9 {
                    let mut tot1 = 0.0;
                    for ch1 in &lu.open_channels {
                        let a1 = lu.channel_amps[ch1.idx];
                        if a1.abs() < 1.0e-10 {
                            continue;
                        }
                        for ch2 in &lv.open_channels {
                            if (ch1.fc - ch2.fc).abs() > 1.0e-9 || ch1.lr.abs_diff(ch2.lr) != 1 {
                                continue;
                            }
                            let a2 = lv.channel_amps[ch2.idx];
                            if a2.abs() < 1.0e-10 {
                                continue;
                            }
                            let ang = ck_fj(
                                ch1.fc, ch1.lr, ch1.jr, lu.f, ch2.fc, ch2.lr, ch2.jr, lv.f, 1,
                            );
                            if ang.abs() < 1.0e-12 {
                                continue;
                            }
                            let rad = rad_cache.radial_rk(
                                lu.channel_nus[ch1.idx],
                                ch1.lr,
                                lv.channel_nus[ch2.idx],
                                ch2.lr,
                                1,
                            );
                            tot1 += a1 * a2 * ang * rad;
                        }
                    }
                    if tot1.abs() > 1.0e-9 {
                        d1_red[u * n_bare + v] = tot1;
                        d1_red[v * n_bare + u] = sgn_uv * tot1;
                    }
                }
                if odd_parity
                    && need_d2
                    && df <= 3.0 + 1.0e-9
                    && (lu.f + lv.f) >= 3.0 - 1.0e-9
                    && (lu.nu - lv.nu).abs() <= 4.5
                {
                    let mut tot3 = 0.0;
                    for ch1 in &lu.open_channels {
                        let a1 = lu.channel_amps[ch1.idx];
                        if a1.abs() < 1.0e-10 {
                            continue;
                        }
                        for ch2 in &lv.open_channels {
                            let dl = ch1.lr.abs_diff(ch2.lr);
                            if (ch1.fc - ch2.fc).abs() > 1.0e-9
                                || (dl != 1 && dl != 3)
                                || (ch1.lr + ch2.lr < 3)
                            {
                                continue;
                            }
                            let a2 = lv.channel_amps[ch2.idx];
                            if a2.abs() < 1.0e-10 {
                                continue;
                            }
                            let ang = ck_fj(
                                ch1.fc, ch1.lr, ch1.jr, lu.f, ch2.fc, ch2.lr, ch2.jr, lv.f, 3,
                            );
                            if ang.abs() < 1.0e-12 {
                                continue;
                            }
                            let rad = rad_cache.radial_rk(
                                lu.channel_nus[ch1.idx],
                                ch1.lr,
                                lv.channel_nus[ch2.idx],
                                ch2.lr,
                                3,
                            );
                            tot3 += a1 * a2 * ang * rad;
                        }
                    }
                    if tot3.abs() > 1.0e-9 {
                        d3_red[u * n_bare + v] = tot3;
                        d3_red[v * n_bare + u] = sgn_uv * tot3;
                    }
                }
                if !odd_parity {
                    let dnu_uv = (lu.nu - lv.nu).abs();
                    if df <= 1.0 + 1.0e-9 && dnu_uv <= 3.0 {
                        let mut m_uv = 0.0;
                        for ch1 in &lu.open_channels {
                            let a1 = lu.channel_amps[ch1.idx];
                            if a1.abs() < 1.0e-10 {
                                continue;
                            }
                            for ch2 in &lv.open_channels {
                                if ch1.lr != ch2.lr {
                                    continue;
                                }
                                let a2 = lv.channel_amps[ch2.idx];
                                if a2.abs() < 1.0e-10 {
                                    continue;
                                }
                                let g_red = mu_red_fj(
                                    i_nuc, 0.5, ch1.lr, ch1.fc, ch1.jr, lu.f, ch2.fc, ch2.jr, lv.f,
                                );
                                if g_red.abs() > 1.0e-12 {
                                    let ov = rad_cache.radial_rk(
                                        lu.channel_nus[ch1.idx],
                                        ch1.lr,
                                        lv.channel_nus[ch2.idx],
                                        ch2.lr,
                                        0,
                                    );
                                    m_uv += a1 * a2 * g_red * ov;
                                }
                            }
                        }
                        if m_uv.abs() > 1.0e-12 {
                            mu_red[u * n_bare + v] = m_uv;
                            mu_red[v * n_bare + u] = sgn_uv * m_uv;
                        }
                    }
                    if df < 1.0e-9 && dnu_uv <= 3.5 {
                        let mut iso = 0.0;
                        for ch1 in &lu.open_channels {
                            let a1 = lu.channel_amps[ch1.idx];
                            if a1.abs() < 1.0e-10 {
                                continue;
                            }
                            for ch2 in &lv.open_channels {
                                if (ch1.fc - ch2.fc).abs() > 1.0e-9
                                    || ch1.lr != ch2.lr
                                    || (ch1.jr - ch2.jr).abs() > 1.0e-9
                                {
                                    continue;
                                }
                                let a2 = lv.channel_amps[ch2.idx];
                                if a2.abs() < 1.0e-10 {
                                    continue;
                                }
                                let r2 = rad_cache.radial_rk(
                                    lu.channel_nus[ch1.idx],
                                    ch1.lr,
                                    lv.channel_nus[ch2.idx],
                                    ch2.lr,
                                    2,
                                );
                                iso += a1 * a2 * r2;
                            }
                        }
                        if iso.abs() > 1.0e-12 {
                            r2_iso[u * n_bare + v] = iso;
                            r2_iso[v * n_bare + u] = iso;
                        }
                    }
                    if (need_d2 || dnu_uv <= 3.5)
                        && df <= 2.0 + 1.0e-9
                        && (lu.f + lv.f) >= 2.0 - 1.0e-9
                    {
                        let mut tot2 = 0.0;
                        for ch1 in &lu.open_channels {
                            let a1 = lu.channel_amps[ch1.idx];
                            if a1.abs() < 1.0e-10 {
                                continue;
                            }
                            for ch2 in &lv.open_channels {
                                let dl = ch1.lr.abs_diff(ch2.lr);
                                if (ch1.fc - ch2.fc).abs() > 1.0e-9
                                    || (dl != 0 && dl != 2)
                                    || (ch1.lr + ch2.lr < 2)
                                {
                                    continue;
                                }
                                let a2 = lv.channel_amps[ch2.idx];
                                if a2.abs() < 1.0e-10 {
                                    continue;
                                }
                                let ang = ck_fj(
                                    ch1.fc, ch1.lr, ch1.jr, lu.f, ch2.fc, ch2.lr, ch2.jr, lv.f, 2,
                                );
                                if ang.abs() < 1.0e-12 {
                                    continue;
                                }
                                let r2 = rad_cache.radial_rk(
                                    lu.channel_nus[ch1.idx],
                                    ch1.lr,
                                    lv.channel_nus[ch2.idx],
                                    ch2.lr,
                                    2,
                                );
                                tot2 += a1 * a2 * ang * r2;
                            }
                        }
                        if tot2.abs() > 1.0e-7 {
                            d2_red[u * n_bare + v] = tot2;
                            d2_red[v * n_bare + u] = sgn_uv * tot2;
                        }
                    }
                }
            }
        }

        Ok(Self {
            energy_methods: target.methods.clone(),
            magnetic_methods: Vec::new(),
            magnetic_ready: true,
            species: atom.data.species.clone(),
            target_bare,
            m_target: mf,
            bare,
            d1_red,
            d2_red,
            d3_red,
            mu_red,
            r2_iso,
        })
    }
}

/// Spherical components `V_q^*` for `q in [-1, 0, +1]` such that `T . V = sum_q V_q^* T^(1)_q`.
#[inline]
fn rank1_conj_components(v: [f64; 3]) -> [c64; 3] {
    let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
    // V_{-1} = +(vx - i vy)/sqrt(2) => V_{-1}^* = +(vx + i vy)/sqrt(2)
    // V_0    = vz                   => V_0^*    = vz
    // V_{+1} = -(vx + i vy)/sqrt(2) => V_{+1}^* = -(vx - i vy)/sqrt(2)
    [
        c64::new(v[0] * inv_sqrt2, v[1] * inv_sqrt2),
        c64::new(v[2], 0.0),
        c64::new(-v[0] * inv_sqrt2, v[1] * inv_sqrt2),
    ]
}

/// Racah spherical harmonics `C^(2)_q(b_hat)^*` for `q in [-2, -1, 0, +1, +2]`
/// so `P_2(b_hat . r_hat) = sum_q C^(2)_q(b_hat)^* C^(2)_q(r_hat)`.
#[inline]
fn rank2_conj_harmonics(b_hat: [f64; 3]) -> [c64; 5] {
    let (bx, by, bz) = (b_hat[0], b_hat[1], b_hat[2]);
    let bp = c64::new(bx, by);
    let bm = c64::new(bx, -by);
    let s32 = (1.5_f64).sqrt();
    let s38 = (0.375_f64).sqrt();
    // C^(2)_{-2} = sqrt(3/8) (bx - i by)^2 => conj = sqrt(3/8) (bx + i by)^2
    // C^(2)_{-1} = +sqrt(3/2) bz (bx - i by) => conj = +sqrt(3/2) bz (bx + i by)
    // C^(2)_0    = 0.5 (3 bz^2 - 1)
    // C^(2)_{+1} = -sqrt(3/2) bz (bx + i by) => conj = -sqrt(3/2) bz (bx - i by)
    // C^(2)_{+2} = sqrt(3/8) (bx + i by)^2 => conj = sqrt(3/8) (bx - i by)^2
    [
        c64::new(s38, 0.0) * (bp * bp),
        c64::new(s32 * bz, 0.0) * bp,
        c64::new(0.5 * (3.0 * bz * bz - 1.0), 0.0),
        c64::new(-s32 * bz, 0.0) * bm,
        c64::new(s38, 0.0) * (bm * bm),
    ]
}

/// Construct the exact rotated angular-momentum eigenket `|j, m_q>` along unit vector `q_hat`
/// in the lab `|j, m_z>` basis (`m_z = -j, -j+1, ..., +j`).
fn rotated_spin_eigenket(j: f64, m_q: f64, q_hat: [f64; 3]) -> Vec<c64> {
    let j2 = (2.0 * j).round() as i32;
    let dim = (j2 + 1) as usize;
    let m_idx_target = ((j + m_q).round() as usize).min(dim - 1);
    let norm = (q_hat[0].powi(2) + q_hat[1].powi(2) + q_hat[2].powi(2)).sqrt();
    if norm < 1.0e-12 || (q_hat[0].hypot(q_hat[1]) / norm < 1.0e-12 && q_hat[2] > 0.0) {
        let mut v = vec![c64::new(0.0, 0.0); dim];
        v[m_idx_target] = c64::new(1.0, 0.0);
        return v;
    }
    let (qx, qy, qz) = (q_hat[0] / norm, q_hat[1] / norm, q_hat[2] / norm);
    // J . q_hat = q_z J_z + 0.5 (q_x - i q_y) J_+ + 0.5 (q_x + i q_y) J_-
    let mut mat = Mat::<c64>::zeros(dim, dim);
    let qm = c64::new(0.5 * qx, -0.5 * qy);
    let qp = c64::new(0.5 * qx, 0.5 * qy);
    for a in 0..dim {
        let m = -j + a as f64;
        mat[(a, a)] = c64::new(qz * m, 0.0);
        if a + 1 < dim {
            let jp = (j * (j + 1.0) - m * (m + 1.0)).max(0.0).sqrt();
            // <m+1 | J_+ | m> = jp
            mat[(a + 1, a)] = qm * c64::new(jp, 0.0);
            mat[(a, a + 1)] = qp * c64::new(jp, 0.0);
        }
    }
    let (evals, evecs) = hermitian_eigen(&mat);
    let best_col = evals
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| (*a - m_q).abs().total_cmp(&(*b - m_q).abs()))
        .map(|(idx, _)| idx)
        .unwrap_or(m_idx_target);
    (0..dim).map(|a| evecs[(a, best_col)]).collect()
}

/// One dressed single-atom state in an arbitrary 3D `(E, B)` field.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DressedSingle3DState {
    pub energy_shift_mhz: f64,
    pub target_overlap_sq: f64,
    pub dominant_bare_label: String,
    pub open_channel_fraction: f64,
}

/// Complete single-atom 3D non-collinear `(E, B)` diagonalization result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SingleAtom3DResult {
    pub species: String,
    pub state: String,
    pub m_target: f64,
    pub e_vec_v_cm: [f64; 3],
    pub b_vec_gauss: [f64; 3],
    pub basis_size: usize,
    pub energy_shift_mhz: f64,
    pub target_overlap_sq: f64,
    /// Induced electric dipole `<psi | -r | psi>` `(d_x, d_y, d_z)` in `e a0`.
    pub induced_dipole_ea0: [f64; 3],
    /// Expectation value of magnetic moment `<psi | mu | psi>` `(mu_x, mu_y, mu_z)` in `mu_B`.
    pub magnetic_moment_mub: [f64; 3],
    pub nearby_levels: Vec<DressedSingle3DState>,
}

/// Internal dressed single-atom basis with precomputed dressed spherical tensors `T^(1)_q, T^(2)_q`.
struct DressedManifold3D {
    energies_au: Vec<f64>,
    dom_bare: Vec<usize>,
    open_fracs: Vec<f64>,
    labels: Vec<String>,
    target_dressed: usize,
    target_overlap_sq: f64,
    /// `t1[q + 1]` for `q in -1..=1` (`n_dressed x n_dressed` complex matrix `<a | r C^(1)_q | b>`).
    t1: [Mat<c64>; 3],
    /// `t2[q + 2]` for `q in -2..=2` (`n_dressed x n_dressed`, empty when `order < 4`).
    t2: Vec<Mat<c64>>,
    /// `t3[q + 3]` for `q in -3..=3` (`n_dressed x n_dressed`, empty when `order < 5`).
    t3: Vec<Mat<c64>>,
    /// Eigenvectors in the `(u, m)` basis (used for single-atom dipole/magnetic moment expectations).
    evecs: Mat<c64>,
    /// `(u, m2)` index map for the single-atom `(u, m)` basis.
    um_basis: Vec<(usize, i32)>,
}

/// Build the bare spherical tensor matrix `<p | T^(k)_q | r>` in the `(u, m)` basis.
fn build_bare_tk_um(
    manifold: &SingleAtomManifold,
    um_basis: &[(usize, i32)],
    d_table: &[f64],
    k: usize,
    q: i32,
) -> Mat<c64> {
    let n_sm = um_basis.len();
    let n_bare = manifold.bare.len();
    let mut mat = Mat::<c64>::zeros(n_sm, n_sm);
    if d_table.is_empty() || q.abs() > k as i32 {
        return mat;
    }
    let kf = k as f64;
    let qf = q as f64;
    let q2 = 2 * q;
    for (p, &(u, m1_2)) in um_basis.iter().enumerate() {
        let ju = manifold.bare[u].ang_mom;
        let m1 = 0.5 * m1_2 as f64;
        let sgn = if ((ju - m1).round() as i32).rem_euclid(2) == 0 { 1.0 } else { -1.0 };
        let row = u * n_bare;
        for (r, &(v, m2_2)) in um_basis.iter().enumerate() {
            if m1_2 - m2_2 != q2 {
                continue;
            }
            let red = d_table[row + v];
            if red.abs() < 1.0e-12 {
                continue;
            }
            let jv = manifold.bare[v].ang_mom;
            let m2 = 0.5 * m2_2 as f64;
            let w3 = wigner3j(ju, kf, jv, -m1, qf, m2);
            if w3.abs() > 1.0e-14 {
                mat[(p, r)] = c64::new(sgn * w3 * red, 0.0);
            }
        }
    }
    mat
}

/// Diagonalize one atom in an arbitrary 3D non-collinear `(E, B)` field and transform its
/// spherical multipole tensors into the dressed eigenbasis.
fn dress_single_atom_3d(
    manifold: &SingleAtomManifold,
    geom: &FieldGeometry3D,
    need_t2: bool,
    need_t3: bool,
) -> DressedManifold3D {
    let n_bare = manifold.bare.len();
    let e_ref_au = manifold.bare[manifold.target_bare].energy_au;
    let e_au_vec = [
        geom.e_vec_v_cm[0] / E_AU_V_PER_CM,
        geom.e_vec_v_cm[1] / E_AU_V_PER_CM,
        geom.e_vec_v_cm[2] / E_AU_V_PER_CM,
    ];
    let b_au_vec = [
        geom.b_vec_gauss[0] / B_AU_GAUSS,
        geom.b_vec_gauss[1] / B_AU_GAUSS,
        geom.b_vec_gauss[2] / B_AU_GAUSS,
    ];
    let e_mag = (e_au_vec[0].powi(2) + e_au_vec[1].powi(2) + e_au_vec[2].powi(2)).sqrt();
    let b_mag = (b_au_vec[0].powi(2) + b_au_vec[1].powi(2) + b_au_vec[2].powi(2)).sqrt();
    let has_e = e_mag > 1.0e-15;
    let has_b = b_mag > 1.0e-15;
    let is_collinear = geom.is_collinear_fields();

    // Build `(u, m2)` single-atom basis.
    // Keep ALL m projections of every bare level when non-collinear (exact SO(3) invariance!);
    // for collinear fields with very large spin (87Sr, 173Yb), keep |m - m_target| <= m_reach.
    let m_target2 = (2.0 * manifold.m_target).round() as i32;
    let max_j2 =
        manifold.bare.iter().map(|lv| (2.0 * lv.ang_mom).round() as i32).max().unwrap_or(1);
    let m_reach2 = if !is_collinear || max_j2 <= 9 {
        max_j2 * 2 + 4
    } else if need_t2 {
        6
    } else {
        4
    };

    let mut um_basis: Vec<(usize, i32)> = Vec::new();
    for (u, lv) in manifold.bare.iter().enumerate() {
        let j2 = (2.0 * lv.ang_mom).round() as i32;
        let mut m2 = -j2;
        while m2 <= j2 {
            if (m2 - m_target2).abs() <= m_reach2 || u == manifold.target_bare {
                um_basis.push((u, m2));
            }
            m2 += 2;
        }
    }
    let n_sm = um_basis.len();

    // Target rotated spin eigenket in the target_bare multiplet
    let target_j = manifold.bare[manifold.target_bare].ang_mom;
    let q_hat = geom.quantization_axis.unwrap_or([0.0, 0.0, 1.0]);
    let spin_ket = rotated_spin_eigenket(target_j, manifold.m_target, q_hat);
    let target_j2 = (2.0 * target_j).round() as i32;
    let mut target_um_weights: Vec<(usize, c64)> = Vec::new();
    for (p, &(u, m2)) in um_basis.iter().enumerate() {
        if u == manifold.target_bare {
            let slot = ((m2 + target_j2) / 2) as usize;
            if slot < spin_ket.len() && (spin_ket[slot].re.hypot(spin_ket[slot].im)) > 1.0e-14 {
                target_um_weights.push((p, spin_ket[slot]));
            }
        }
    }

    let (energies_au, evecs): (Vec<f64>, Mat<c64>) = if !has_e && !has_b {
        let mut e_out = Vec::with_capacity(n_sm);
        let mut u_eye = Mat::<c64>::zeros(n_sm, n_sm);
        for (p, &(u, _)) in um_basis.iter().enumerate() {
            e_out.push(manifold.bare[u].energy_au);
            u_eye[(p, p)] = c64::new(1.0, 0.0);
        }
        (e_out, u_eye)
    } else if is_collinear {
        // Fast exact m-block real symmetric diagonalization for collinear (0,0,Ez) and (0,0,Bz)
        let mut by_m2: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
        for (p, &(_, m2)) in um_basis.iter().enumerate() {
            by_m2.entry(m2).or_default().push(p);
        }
        let mut e_out = vec![0.0; n_sm];
        let mut u_full = Mat::<c64>::zeros(n_sm, n_sm);
        let ez = e_au_vec[2];
        let bz = b_au_vec[2];
        let mut col_cursor = 0usize;
        for (m2, indices) in by_m2 {
            let nb = indices.len();
            let mf = 0.5 * m2 as f64;
            let mut h = Mat::<f64>::zeros(nb, nb);
            for a in 0..nb {
                let u = um_basis[indices[a]].0;
                let lu = &manifold.bare[u];
                let sgn_u =
                    if ((lu.ang_mom - mf).round() as i32).rem_euclid(2) == 0 { 1.0 } else { -1.0 };
                let mut diag = lu.energy_au - e_ref_au;
                if has_b {
                    let c2_uu = if manifold.d2_red[u * n_bare + u].abs() > 1.0e-12 {
                        sgn_u
                            * wigner3j(lu.ang_mom, 2.0, lu.ang_mom, -mf, 0.0, mf)
                            * manifold.d2_red[u * n_bare + u]
                    } else {
                        0.0
                    };
                    let m_uu = manifold.mu_red[u * n_bare + u];
                    if m_uu.abs() > 1.0e-12 {
                        diag += 0.5
                            * bz
                            * sgn_u
                            * wigner3j(lu.ang_mom, 1.0, lu.ang_mom, -mf, 0.0, mf)
                            * m_uu;
                    }
                    diag +=
                        0.125 * bz * bz * (2.0 / 3.0) * (manifold.r2_iso[u * n_bare + u] - c2_uu);
                }
                h[(a, a)] = diag;
                let row = u * n_bare;
                for b in (a + 1)..nb {
                    let v = um_basis[indices[b]].0;
                    let lv = &manifold.bare[v];
                    let mut off = 0.0;
                    if has_e && manifold.d1_red[row + v].abs() > 1.0e-12 {
                        off += ez
                            * sgn_u
                            * wigner3j(lu.ang_mom, 1.0, lv.ang_mom, -mf, 0.0, mf)
                            * manifold.d1_red[row + v];
                    }
                    if has_b {
                        let m_uv = manifold.mu_red[row + v];
                        if m_uv.abs() > 1.0e-12 {
                            off += 0.5
                                * bz
                                * sgn_u
                                * wigner3j(lu.ang_mom, 1.0, lv.ang_mom, -mf, 0.0, mf)
                                * m_uv;
                        }
                        let iso = manifold.r2_iso[row + v];
                        let d2 = manifold.d2_red[row + v];
                        if iso.abs() > 1.0e-12 || d2.abs() > 1.0e-12 {
                            let c2 = if d2.abs() > 1.0e-12 {
                                sgn_u * wigner3j(lu.ang_mom, 2.0, lv.ang_mom, -mf, 0.0, mf) * d2
                            } else {
                                0.0
                            };
                            off += 0.125 * bz * bz * (2.0 / 3.0) * (iso - c2);
                        }
                    }
                    if off.abs() > 1.0e-16 {
                        h[(a, b)] = off;
                        h[(b, a)] = off;
                    }
                }
            }
            let (ev, uc) = symmetric_eigen(&h);
            for k in 0..nb {
                e_out[col_cursor + k] = e_ref_au + ev[k];
                for a in 0..nb {
                    u_full[(indices[a], col_cursor + k)] = c64::new(uc[(a, k)], 0.0);
                }
            }
            col_cursor += nb;
        }
        (e_out, u_full)
    } else {
        // Full 3D non-collinear complex Hermitian single-atom Hamiltonian:
        // H = H0 + r.E + (1/2) mu.B + (1/8) |B x r|^2
        let mut h = Mat::<c64>::zeros(n_sm, n_sm);
        let e_q = rank1_conj_components(e_au_vec);
        let b_q = rank1_conj_components(b_au_vec);
        let b_hat = if has_b {
            [b_au_vec[0] / b_mag, b_au_vec[1] / b_mag, b_au_vec[2] / b_mag]
        } else {
            [0.0, 0.0, 1.0]
        };
        let c2_b = rank2_conj_harmonics(b_hat);
        let dia_pref = 0.125 * b_mag * b_mag * (2.0 / 3.0);

        for p in 0..n_sm {
            let (u, m1_2) = um_basis[p];
            let lu = &manifold.bare[u];
            let m1 = 0.5 * m1_2 as f64;
            let sgn_u =
                if ((lu.ang_mom - m1).round() as i32).rem_euclid(2) == 0 { 1.0 } else { -1.0 };
            let row = u * n_bare;

            // Diagonal + upper triangle (then mirror conjugate to lower triangle)
            for r in p..n_sm {
                let (v, m2_2) = um_basis[r];
                let lv = &manifold.bare[v];
                let m2 = 0.5 * m2_2 as f64;
                let dq2 = m1_2 - m2_2;
                let mut val = if p == r {
                    c64::new(lu.energy_au - e_ref_au, 0.0)
                } else {
                    c64::new(0.0, 0.0)
                };

                if dq2.abs() <= 2 && dq2 % 2 == 0 {
                    let q = dq2 / 2;
                    let qi = (q + 1) as usize;
                    if has_e {
                        let d_uv = manifold.d1_red[row + v];
                        if d_uv.abs() > 1.0e-12 {
                            let w3 = wigner3j(lu.ang_mom, 1.0, lv.ang_mom, -m1, q as f64, m2);
                            if w3.abs() > 1.0e-14 {
                                val += e_q[qi] * c64::new(sgn_u * w3 * d_uv, 0.0);
                            }
                        }
                    }
                    if has_b {
                        let m_uv = manifold.mu_red[row + v];
                        if m_uv.abs() > 1.0e-12 {
                            let w3 = wigner3j(lu.ang_mom, 1.0, lv.ang_mom, -m1, q as f64, m2);
                            if w3.abs() > 1.0e-14 {
                                val += b_q[qi] * c64::new(0.5 * sgn_u * w3 * m_uv, 0.0);
                            }
                        }
                    }
                }
                if has_b && dq2.abs() <= 4 && dq2 % 2 == 0 {
                    let q = dq2 / 2;
                    if q == 0 {
                        let iso = manifold.r2_iso[row + v];
                        if iso.abs() > 1.0e-12 {
                            val += c64::new(dia_pref * iso, 0.0);
                        }
                    }
                    let d2_uv = manifold.d2_red[row + v];
                    if d2_uv.abs() > 1.0e-12 {
                        let w3 = wigner3j(lu.ang_mom, 2.0, lv.ang_mom, -m1, q as f64, m2);
                        if w3.abs() > 1.0e-14 {
                            let qi = (q + 2) as usize;
                            let sw = sgn_u * w3 * d2_uv;
                            val -= c2_b[qi] * c64::new(dia_pref * sw, 0.0);
                        }
                    }
                }
                if val.re.abs() > 1.0e-16 || val.im.abs() > 1.0e-16 {
                    h[(p, r)] = val;
                    if p != r {
                        h[(r, p)] = c64::new(val.re, -val.im);
                    }
                }
            }
        }
        let (ev, uc) = hermitian_eigen(&h);
        let e_out: Vec<f64> = ev.into_iter().map(|x| e_ref_au + x).collect();
        (e_out, uc)
    };

    // Identify target dressed state and dominant labels
    let mut dom_bare = vec![0usize; n_sm];
    let mut open_fracs = vec![0.0_f64; n_sm];
    let mut labels = Vec::with_capacity(n_sm);
    let mut target_dressed = 0usize;
    let mut target_overlap_sq = -1.0_f64;

    for col in 0..n_sm {
        let mut best_u = um_basis[0].0;
        let mut best_m2 = um_basis[0].1;
        let mut best_w = -1.0_f64;
        let mut open_f = 0.0_f64;
        for (p, &(u, m2)) in um_basis.iter().enumerate() {
            let z = evecs[(p, col)];
            let w = z.re * z.re + z.im * z.im;
            if w > best_w {
                best_w = w;
                best_u = u;
                best_m2 = m2;
            }
            open_f += w * manifold.bare[u].open_frac;
        }
        dom_bare[col] = best_u;
        open_fracs[col] = open_f;
        labels.push(format!("{}(m={:+.1})", manifold.bare[best_u].label, 0.5 * best_m2 as f64));

        // Exact overlap |<target_ket | psi_col>|^2
        let mut amp = c64::new(0.0, 0.0);
        for &(p, kw) in &target_um_weights {
            let z = evecs[(p, col)];
            // conj(kw) * z
            amp += c64::new(kw.re * z.re + kw.im * z.im, kw.re * z.im - kw.im * z.re);
        }
        let ov = amp.re * amp.re + amp.im * amp.im;
        if ov > target_overlap_sq {
            target_overlap_sq = ov;
            target_dressed = col;
        }
    }

    // Transform bare spherical tensors D^(k)_q into dressed basis: T^(k)_q = U^\dagger D^(k)_q U
    // Exploit exact adjoint symmetry T^(k)_{-q} = (-1)^q (T^(k)_q)^\dagger to halve GEMM count!
    let transform_tk = |d_table: &[f64], k: usize, q: i32| -> Mat<c64> {
        let d_bare = build_bare_tk_um(manifold, &um_basis, d_table, k, q);
        if !has_e && !has_b {
            return d_bare;
        }
        let tmp = matmul_c64(&d_bare, &evecs);
        matmul_adj_a_c64(&evecs, &tmp)
    };
    let signed_adjoint = |m: &Mat<c64>, sgn: f64| -> Mat<c64> {
        let n = m.nrows();
        let mut out = Mat::<c64>::zeros(n, n);
        for c in 0..n {
            for r in 0..n {
                let z = m[(r, c)];
                out[(c, r)] = c64::new(sgn * z.re, -sgn * z.im);
            }
        }
        out
    };

    let t1_0 = transform_tk(&manifold.d1_red, 1, 0);
    let t1_p1 = transform_tk(&manifold.d1_red, 1, 1);
    let t1_m1 = signed_adjoint(&t1_p1, -1.0);
    let t1 = [t1_m1, t1_0, t1_p1];

    let t2 = if need_t2 {
        let t2_0 = transform_tk(&manifold.d2_red, 2, 0);
        let t2_p1 = transform_tk(&manifold.d2_red, 2, 1);
        let t2_m1 = signed_adjoint(&t2_p1, -1.0);
        let t2_p2 = transform_tk(&manifold.d2_red, 2, 2);
        let t2_m2 = signed_adjoint(&t2_p2, 1.0);
        vec![t2_m2, t2_m1, t2_0, t2_p1, t2_p2]
    } else {
        Vec::new()
    };

    let t3 = if need_t3 {
        let t3_0 = transform_tk(&manifold.d3_red, 3, 0);
        let t3_p1 = transform_tk(&manifold.d3_red, 3, 1);
        let t3_m1 = signed_adjoint(&t3_p1, -1.0);
        let t3_p2 = transform_tk(&manifold.d3_red, 3, 2);
        let t3_m2 = signed_adjoint(&t3_p2, 1.0);
        let t3_p3 = transform_tk(&manifold.d3_red, 3, 3);
        let t3_m3 = signed_adjoint(&t3_p3, -1.0);
        vec![t3_m3, t3_m2, t3_m1, t3_0, t3_p1, t3_p2, t3_p3]
    } else {
        Vec::new()
    };

    DressedManifold3D {
        energies_au,
        dom_bare,
        open_fracs,
        labels,
        target_dressed,
        target_overlap_sq,
        t1,
        t2,
        t3,
        evecs,
        um_basis,
    }
}

/// Solve a single atom in arbitrary 3D non-collinear `(E, B)` fields, returning energy shift,
/// target overlap, induced 3D electric dipole `(d_x, d_y, d_z)` in `e a0`, magnetic moment
/// `(mu_x, mu_y, mu_z)` in `mu_B`, and nearby dressed eigenstates.
pub fn solve_single_atom_3d(
    manifold: &SingleAtomManifold,
    e_vec_v_cm: [f64; 3],
    b_vec_gauss: [f64; 3],
    quantization_axis: Option<[f64; 3]>,
) -> SingleAtom3DResult {
    assert!(
        manifold.magnetic_ready,
        "solve_single_atom_3d requires a manifold prepared with magnetic moments (use `from_divalent` or `from_divalent_with_magnetic(..., true)`)"
    );
    let geom = FieldGeometry3D {
        e_vec_v_cm,
        b_vec_gauss,
        theta_deg: 0.0,
        phi_deg: 0.0,
        quantization_axis,
    };
    let dr = dress_single_atom_3d(manifold, &geom, false, false);
    let e0 = manifold.bare[manifold.target_bare].energy_au;
    let idx = dr.target_dressed;
    let shift_mhz = (dr.energies_au[idx] - e0) * HA_TO_MHZ;

    // Induced electric dipole d = -<r>:
    // r_x = (T_{-1} - T_{+1})/sqrt(2), r_y = i(T_{-1} + T_{+1})/sqrt(2), r_z = T_0
    let tm1 = dr.t1[0][(idx, idx)];
    let t0 = dr.t1[1][(idx, idx)];
    let tp1 = dr.t1[2][(idx, idx)];
    let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;
    let rx = (tm1.re - tp1.re) * inv_s2;
    let ry = -(tm1.im + tp1.im) * inv_s2; // Re[i*(tm1 + tp1)] = -(tm1.im + tp1.im)
    let rz = t0.re;
    let induced_dipole_ea0 = [-rx, -ry, -rz];

    // Magnetic moment expectation value <psi | mu | psi> in mu_B
    let eval_mu_q = |q: i32| -> c64 {
        let m_mat = build_bare_tk_um(manifold, &dr.um_basis, &manifold.mu_red, 1, q);
        let n_sm = dr.um_basis.len();
        let mut acc = c64::new(0.0, 0.0);
        for p in 0..n_sm {
            let up = dr.evecs[(p, idx)];
            if up.re.abs() < 1.0e-15 && up.im.abs() < 1.0e-15 {
                continue;
            }
            let mut row_s = c64::new(0.0, 0.0);
            for r in 0..n_sm {
                let mv = m_mat[(p, r)];
                if mv.re != 0.0 || mv.im != 0.0 {
                    row_s += mv * dr.evecs[(r, idx)];
                }
            }
            // conj(up) * row_s
            acc +=
                c64::new(up.re * row_s.re + up.im * row_s.im, up.re * row_s.im - up.im * row_s.re);
        }
        acc
    };
    let mm1 = eval_mu_q(-1);
    let m0 = eval_mu_q(0);
    let mp1 = eval_mu_q(1);
    let magnetic_moment_mub = [(mm1.re - mp1.re) * inv_s2, -(mm1.im + mp1.im) * inv_s2, m0.re];

    let mut nearby: Vec<DressedSingle3DState> = (0..dr.energies_au.len())
        .map(|c| DressedSingle3DState {
            energy_shift_mhz: (dr.energies_au[c] - e0) * HA_TO_MHZ,
            target_overlap_sq: if c == idx { dr.target_overlap_sq } else { 0.0 },
            dominant_bare_label: dr.labels[c].clone(),
            open_channel_fraction: dr.open_fracs[c],
        })
        .collect();
    nearby.sort_by(|a, b| {
        (a.energy_shift_mhz - shift_mhz).abs().total_cmp(&(b.energy_shift_mhz - shift_mhz).abs())
    });
    nearby.truncate(16);

    SingleAtom3DResult {
        species: manifold.species.clone(),
        state: manifold.bare[manifold.target_bare].label.clone(),
        m_target: manifold.m_target,
        e_vec_v_cm,
        b_vec_gauss,
        basis_size: dr.energies_au.len(),
        energy_shift_mhz: shift_mhz,
        target_overlap_sq: dr.target_overlap_sq,
        induced_dipole_ea0,
        magnetic_moment_mub,
        nearby_levels: nearby,
    }
}

/// Configuration for the unified 3D non-collinear / heteronuclear dense multi-multipole pair solver.
#[derive(Debug, Clone)]
pub struct Pair3DConfig {
    pub geometry: FieldGeometry3D,
    /// Multipole order: `3` (`R^-3`), `4` (`+R^-4`), or `5` (`+R^-5`).
    pub multipole_order: usize,
    pub r_min_um: f64,
    pub r_max_um: f64,
    pub steps: usize,
    pub omega_mhz: f64,
    /// Maximum dense pair basis dimension (default `240`).
    pub max_basis: usize,
    /// Energy window in GHz around zero pair detuning for Tier B near-resonant intruders.
    pub pair_window_ghz: f64,
}

impl Pair3DConfig {
    pub fn new(
        geometry: FieldGeometry3D,
        multipole_order: usize,
        r_min_um: f64,
        r_max_um: f64,
        steps: usize,
        omega_mhz: f64,
    ) -> Self {
        Self {
            geometry,
            multipole_order: multipole_order.clamp(3, 5),
            r_min_um,
            r_max_um,
            steps: steps.max(2),
            omega_mhz,
            max_basis: 240,
            pair_window_ghz: 2.0,
        }
    }
}

/// Complex multipole angular weight `W_{k1,k2}(q1, q2; theta, phi) = exp(-i (q1 + q2) phi) * C(theta)`.
#[inline]
fn multipole_weight_3d(
    k1: usize,
    k2: usize,
    q1: i32,
    q2: i32,
    theta_rad: f64,
    phi_rad: f64,
) -> c64 {
    let w_re = multipole_angular_weight(k1, k2, q1, q2, theta_rad);
    if w_re.abs() < 1.0e-14 {
        return c64::new(0.0, 0.0);
    }
    let phase = -((q1 + q2) as f64) * phi_rad;
    let (s, c) = phase.sin_cos();
    c64::new(w_re * c, w_re * s)
}

/// Compute unified 3D non-collinear and/or heteronuclear dense multi-multipole pair interaction
/// between ANY two `SingleAtomManifold`s (alkali, even divalent, or hyperfine odd divalent).
pub fn compute_pair_3d(
    manifold_a: &SingleAtomManifold,
    manifold_b: &SingleAtomManifold,
    cfg: &Pair3DConfig,
) -> Result<PairInteractionResult> {
    if cfg.geometry.b_mag_gauss() / B_AU_GAUSS > 1.0e-15
        && (!manifold_a.magnetic_ready || !manifold_b.magnetic_ready)
    {
        bail!(
            "magnetic pair calculation requires manifolds prepared with magnetic moments \
             (use `from_divalent` or `from_divalent_with_magnetic(..., true)`)"
        );
    }
    let order = cfg.multipole_order.clamp(3, 5);
    let need_t2 = order >= 4;
    let need_t3 = order >= 5;
    let max_basis = cfg.max_basis.clamp(40, 800);
    let theta_rad = cfg.geometry.theta_deg * PI / 180.0;
    let phi_rad = cfg.geometry.phi_deg * PI / 180.0;

    // 1. Dress both single atoms in full 3D (E, B)
    let dr_a = dress_single_atom_3d(manifold_a, &cfg.geometry, need_t2, need_t3);
    let same_manifold = std::ptr::eq(manifold_a, manifold_b);
    let dr_b_owned = if same_manifold {
        None
    } else {
        Some(dress_single_atom_3d(manifold_b, &cfg.geometry, need_t2, need_t3))
    };
    let dr_b = dr_b_owned.as_ref().unwrap_or(&dr_a);

    let ta = dr_a.target_dressed;
    let tb = dr_b.target_dressed;
    let e0_a = dr_a.energies_au[ta];
    let e0_b = dr_b.energies_au[tb];
    let e_pair_0 = e0_a + e0_b;
    let na = dr_a.energies_au.len();
    let nb = dr_b.energies_au.len();

    // Precompute complex angular weight tables
    let mut w11 = [[c64::new(0.0, 0.0); 3]; 3];
    for q1 in -1i32..=1 {
        for q2 in -1i32..=1 {
            w11[(q1 + 1) as usize][(q2 + 1) as usize] =
                multipole_weight_3d(1, 1, q1, q2, theta_rad, phi_rad);
        }
    }
    let mut w12 = [[c64::new(0.0, 0.0); 5]; 3];
    let mut w21 = [[c64::new(0.0, 0.0); 3]; 5];
    let mut w22 = [[c64::new(0.0, 0.0); 5]; 5];
    let mut w13 = [[c64::new(0.0, 0.0); 7]; 3];
    let mut w31 = [[c64::new(0.0, 0.0); 3]; 7];
    if order >= 4 {
        for q1 in -1i32..=1 {
            for q2 in -2i32..=2 {
                w12[(q1 + 1) as usize][(q2 + 2) as usize] =
                    multipole_weight_3d(1, 2, q1, q2, theta_rad, phi_rad);
            }
        }
        for q1 in -2i32..=2 {
            for q2 in -1i32..=1 {
                w21[(q1 + 2) as usize][(q2 + 1) as usize] =
                    multipole_weight_3d(2, 1, q1, q2, theta_rad, phi_rad);
            }
        }
    }
    if order >= 5 {
        for q1 in -2i32..=2 {
            for q2 in -2i32..=2 {
                w22[(q1 + 2) as usize][(q2 + 2) as usize] =
                    multipole_weight_3d(2, 2, q1, q2, theta_rad, phi_rad);
            }
        }
        for q1 in -1i32..=1 {
            for q2 in -3i32..=3 {
                w13[(q1 + 1) as usize][(q2 + 3) as usize] =
                    multipole_weight_3d(1, 3, q1, q2, theta_rad, phi_rad);
            }
        }
        for q1 in -3i32..=3 {
            for q2 in -1i32..=1 {
                w31[(q1 + 3) as usize][(q2 + 1) as usize] =
                    multipole_weight_3d(3, 1, q1, q2, theta_rad, phi_rad);
            }
        }
    }

    // Helper: evaluate complex pair multipole matrix element <ga, gb | V_{k1,k2} | gc, gd>
    let eval_v11 = |ga: usize, gb: usize, gc: usize, gd: usize| -> c64 {
        let mut acc = c64::new(0.0, 0.0);
        for (q1i, w_row) in w11.iter().enumerate() {
            let m1 = dr_a.t1[q1i][(ga, gc)];
            if m1.re.abs() < 1.0e-13 && m1.im.abs() < 1.0e-13 {
                continue;
            }
            for (q2i, &w) in w_row.iter().enumerate() {
                if w.re == 0.0 && w.im == 0.0 {
                    continue;
                }
                let m2 = dr_b.t1[q2i][(gb, gd)];
                if m2.re.abs() < 1.0e-13 && m2.im.abs() < 1.0e-13 {
                    continue;
                }
                acc += w * m1 * m2;
            }
        }
        acc
    };
    let eval_v12_plus_21 = |ga: usize, gb: usize, gc: usize, gd: usize| -> c64 {
        let mut acc = c64::new(0.0, 0.0);
        for (q1i, w_row) in w12.iter().enumerate() {
            let m1 = dr_a.t1[q1i][(ga, gc)];
            if m1.re.abs() < 1.0e-13 && m1.im.abs() < 1.0e-13 {
                continue;
            }
            for (q2i, &w) in w_row.iter().enumerate() {
                if w.re == 0.0 && w.im == 0.0 {
                    continue;
                }
                let m2 = dr_b.t2[q2i][(gb, gd)];
                if m2.re.abs() < 1.0e-13 && m2.im.abs() < 1.0e-13 {
                    continue;
                }
                acc += w * m1 * m2;
            }
        }
        for (q1i, w_row) in w21.iter().enumerate() {
            let m1 = dr_a.t2[q1i][(ga, gc)];
            if m1.re.abs() < 1.0e-13 && m1.im.abs() < 1.0e-13 {
                continue;
            }
            for (q2i, &w) in w_row.iter().enumerate() {
                if w.re == 0.0 && w.im == 0.0 {
                    continue;
                }
                let m2 = dr_b.t1[q2i][(gb, gd)];
                if m2.re.abs() < 1.0e-13 && m2.im.abs() < 1.0e-13 {
                    continue;
                }
                acc += w * m1 * m2;
            }
        }
        acc
    };
    let eval_v22 = |ga: usize, gb: usize, gc: usize, gd: usize| -> c64 {
        let mut acc = c64::new(0.0, 0.0);
        for (q1i, w_row) in w22.iter().enumerate() {
            let m1 = dr_a.t2[q1i][(ga, gc)];
            if m1.re.abs() < 1.0e-13 && m1.im.abs() < 1.0e-13 {
                continue;
            }
            for (q2i, &w) in w_row.iter().enumerate() {
                if w.re == 0.0 && w.im == 0.0 {
                    continue;
                }
                let m2 = dr_b.t2[q2i][(gb, gd)];
                if m2.re.abs() < 1.0e-13 && m2.im.abs() < 1.0e-13 {
                    continue;
                }
                acc += w * m1 * m2;
            }
        }
        acc
    };
    let eval_v13_plus_31 = |ga: usize, gb: usize, gc: usize, gd: usize| -> c64 {
        if !need_t3 {
            return c64::new(0.0, 0.0);
        }
        let mut acc = c64::new(0.0, 0.0);
        for (q1i, w_row) in w13.iter().enumerate() {
            let m1 = dr_a.t1[q1i][(ga, gc)];
            if m1.re.abs() < 1.0e-13 && m1.im.abs() < 1.0e-13 {
                continue;
            }
            for (q2i, &w) in w_row.iter().enumerate() {
                if w.re == 0.0 && w.im == 0.0 {
                    continue;
                }
                let m2 = dr_b.t3[q2i][(gb, gd)];
                if m2.re.abs() < 1.0e-13 && m2.im.abs() < 1.0e-13 {
                    continue;
                }
                acc += w * m1 * m2;
            }
        }
        for (q1i, w_row) in w31.iter().enumerate() {
            let m1 = dr_a.t3[q1i][(ga, gc)];
            if m1.re.abs() < 1.0e-13 && m1.im.abs() < 1.0e-13 {
                continue;
            }
            for (q2i, &w) in w_row.iter().enumerate() {
                if w.re == 0.0 && w.im == 0.0 {
                    continue;
                }
                let m2 = dr_b.t1[q2i][(gb, gd)];
                if m2.re.abs() < 1.0e-13 && m2.im.abs() < 1.0e-13 {
                    continue;
                }
                acc += w * m1 * m2;
            }
        }
        acc
    };

    // 2. Pre-truncation asymptotic C5, C6, C8, top Forster channels, and Tier A candidates
    let active_a_t1: Vec<usize> = (0..na)
        .filter(|&ga| {
            (0..3).any(|q| dr_a.t1[q][(ta, ga)].re.hypot(dr_a.t1[q][(ta, ga)].im) > 1.0e-6)
        })
        .collect();
    let active_b_t1: Vec<usize> = (0..nb)
        .filter(|&gb| {
            (0..3).any(|q| dr_b.t1[q][(tb, gb)].re.hypot(dr_b.t1[q][(tb, gb)].im) > 1.0e-6)
        })
        .collect();
    let active_a_t2: Vec<usize> = if need_t2 {
        (0..na)
            .filter(|&ga| {
                (0..5).any(|q| dr_a.t2[q][(ta, ga)].re.hypot(dr_a.t2[q][(ta, ga)].im) > 1.0e-5)
            })
            .collect()
    } else {
        Vec::new()
    };
    let active_b_t2: Vec<usize> = if need_t2 {
        (0..nb)
            .filter(|&gb| {
                (0..5).any(|q| dr_b.t2[q][(tb, gb)].re.hypot(dr_b.t2[q][(tb, gb)].im) > 1.0e-5)
            })
            .collect()
    } else {
        Vec::new()
    };
    let active_a_t3: Vec<usize> = if need_t3 {
        (0..na)
            .filter(|&ga| {
                (0..7).any(|q| dr_a.t3[q][(ta, ga)].re.hypot(dr_a.t3[q][(ta, ga)].im) > 1.0e-4)
            })
            .collect()
    } else {
        Vec::new()
    };
    let active_b_t3: Vec<usize> = if need_t3 {
        (0..nb)
            .filter(|&gb| {
                (0..7).any(|q| dr_b.t3[q][(tb, gb)].re.hypot(dr_b.t3[q][(tb, gb)].im) > 1.0e-4)
            })
            .collect()
    } else {
        Vec::new()
    };

    let c5_au = if order >= 5 { eval_v22(ta, tb, ta, tb).re } else { 0.0 };
    let mut c6_au = 0.0_f64;
    let mut c8_au = 0.0_f64;
    let mut tier_a_dd: Vec<(f64, usize, usize, f64)> = Vec::new();
    let mut tier_a_mp: Vec<(f64, usize, usize)> = Vec::new();
    let mut forster_acc: BTreeMap<(usize, usize), (f64, f64)> = BTreeMap::new();

    for &ga in &active_a_t1 {
        let ea = dr_a.energies_au[ga];
        let ba = dr_a.dom_bare[ga];
        for &gb in &active_b_t1 {
            let v_dd = eval_v11(ta, tb, ga, gb);
            let v2 = v_dd.re * v_dd.re + v_dd.im * v_dd.im;
            if v2 < 1.0e-16 {
                continue;
            }
            let de = (ea + dr_b.energies_au[gb]) - e_pair_0;
            let c6_term = if de.abs() > 1.0e-12 { -v2 / de } else { 0.0 };
            c6_au += c6_term;
            if need_t3 && de.abs() > 1.0e-12 {
                let v_do = eval_v13_plus_31(ta, tb, ga, gb);
                let cross = v_dd.re * v_do.re + v_dd.im * v_do.im;
                c8_au -= 2.0 * cross / de;
            }
            let bb = dr_b.dom_bare[gb];
            let entry = forster_acc.entry((ba, bb)).or_insert((0.0, 0.0));
            entry.0 += v2;
            entry.1 += c6_term;
            if (ga, gb) != (ta, tb) {
                let score = v2 / de.abs().max(1.0e-8);
                tier_a_dd.push((score, ga, gb, c6_term));
            }
        }
    }

    if order >= 4 {
        let mut seen_dq: HashMap<(usize, usize), ()> = HashMap::new();
        let mut scan_dq = |la: &[usize], lb: &[usize]| {
            for &ga in la {
                let ea = dr_a.energies_au[ga];
                for &gb in lb {
                    if (ga, gb) == (ta, tb) || seen_dq.contains_key(&(ga, gb)) {
                        continue;
                    }
                    seen_dq.insert((ga, gb), ());
                    let v_dq = eval_v12_plus_21(ta, tb, ga, gb);
                    let v2 = v_dq.re * v_dq.re + v_dq.im * v_dq.im;
                    if v2 < 1.0e-16 {
                        continue;
                    }
                    let de = (ea + dr_b.energies_au[gb]) - e_pair_0;
                    if de.abs() > 1.0e-12 {
                        c8_au -= v2 / de;
                    }
                    tier_a_mp.push((v2 / de.abs().max(1.0e-8), ga, gb));
                }
            }
        };
        scan_dq(&active_a_t1, &active_b_t2);
        scan_dq(&active_a_t2, &active_b_t1);
        if order >= 5 {
            for &ga in &active_a_t2 {
                let ea = dr_a.energies_au[ga];
                for &gb in &active_b_t2 {
                    if (ga, gb) == (ta, tb) {
                        continue;
                    }
                    let v_qq = eval_v22(ta, tb, ga, gb);
                    let v2 = v_qq.re * v_qq.re + v_qq.im * v_qq.im;
                    if v2 < 1.0e-16 {
                        continue;
                    }
                    let de = (ea + dr_b.energies_au[gb]) - e_pair_0;
                    tier_a_mp.push((v2 / de.abs().max(1.0e-8), ga, gb));
                }
            }
            let mut seen_do: HashMap<(usize, usize), ()> = HashMap::new();
            let mut scan_do = |la: &[usize], lb: &[usize]| {
                for &ga in la {
                    let ea = dr_a.energies_au[ga];
                    for &gb in lb {
                        if (ga, gb) == (ta, tb) || seen_do.contains_key(&(ga, gb)) {
                            continue;
                        }
                        seen_do.insert((ga, gb), ());
                        let v_do = eval_v13_plus_31(ta, tb, ga, gb);
                        let v2 = v_do.re * v_do.re + v_do.im * v_do.im;
                        if v2 < 1.0e-16 {
                            continue;
                        }
                        let de = (ea + dr_b.energies_au[gb]) - e_pair_0;
                        tier_a_mp.push((v2 / de.abs().max(1.0e-8), ga, gb));
                    }
                }
            };
            scan_do(&active_a_t1, &active_b_t3);
            scan_do(&active_a_t3, &active_b_t1);
        }
    }

    let mut top_forster: Vec<ForsterChannel> = forster_acc
        .into_iter()
        .filter(|(_, (v2, _))| *v2 > 1.0e-8)
        .map(|((ba, bb), (v2, c6_part))| {
            let de0_mhz = (manifold_a.bare[ba].energy_au + manifold_b.bare[bb].energy_au
                - manifold_a.bare[manifold_a.target_bare].energy_au
                - manifold_b.bare[manifold_b.target_bare].energy_au)
                * HA_TO_MHZ;
            ForsterChannel {
                state_a: manifold_a.bare[ba].label.clone(),
                state_b: manifold_b.bare[bb].label.clone(),
                defect_mhz: de0_mhz,
                c3_ghz_um3: v2.sqrt() * C3_AU_TO_GHZ_UM3,
                c6_contrib_ghz_um6: c6_part * C6_AU_TO_GHZ_UM6,
            }
        })
        .collect();
    top_forster.sort_by(|a, b| b.c6_contrib_ghz_um6.abs().total_cmp(&a.c6_contrib_ghz_um6.abs()));
    top_forster.truncate(10);

    // 3. Build 3-tier physics-guided pair basis (Tier A 1-hop + Tier B intruders + Tier C 2-hop)
    let mut basis_pairs: Vec<(usize, usize)> = Vec::with_capacity(max_basis);
    let mut in_basis: HashMap<(usize, usize), usize> = HashMap::with_capacity(max_basis * 2);
    let insert_pair_unbounded = |pairs: &mut Vec<(usize, usize)>,
                                 seen: &mut HashMap<(usize, usize), usize>,
                                 a: usize,
                                 b: usize| {
        if seen.contains_key(&(a, b)) {
            return false;
        }
        seen.insert((a, b), pairs.len());
        pairs.push((a, b));
        true
    };
    let scores_tied =
        |s1: f64, s2: f64| -> bool { (s1 - s2).abs() <= 1.0e-11 * s1.abs().max(s2.abs()).max(1.0) };

    // Index 0 is ALWAYS target pair (ta, tb)
    in_basis.insert((ta, tb), 0);
    basis_pairs.push((ta, tb));

    // Preserve complete degenerate score clusters across every tier cap so truncation is invariant
    // under exact (A, B) <-> (B, A) species swap and SO(3) frame rotations.
    let cap_a_dd = ((max_basis as f64) * 0.50).round() as usize;
    let cap_a_mp = if order >= 4 { ((max_basis as f64) * 0.14).round() as usize } else { 0 };
    tier_a_dd.sort_by(|x, y| y.0.total_cmp(&x.0));
    let mut last_score_a_dd: Option<f64> = None;
    for &(sc, ga, gb, _) in &tier_a_dd {
        if basis_pairs.len() > cap_a_dd && !last_score_a_dd.is_some_and(|ls| scores_tied(sc, ls)) {
            break;
        }
        if insert_pair_unbounded(&mut basis_pairs, &mut in_basis, ga, gb) {
            last_score_a_dd = Some(sc);
        }
    }
    if order >= 4 {
        tier_a_mp.sort_by(|x, y| y.0.total_cmp(&x.0));
        let lim = basis_pairs.len() + cap_a_mp;
        let mut last_score_a_mp: Option<f64> = None;
        for &(sc, ga, gb) in &tier_a_mp {
            if basis_pairs.len() >= lim && !last_score_a_mp.is_some_and(|ls| scores_tied(sc, ls)) {
                break;
            }
            if insert_pair_unbounded(&mut basis_pairs, &mut in_basis, ga, gb) {
                last_score_a_mp = Some(sc);
            }
        }
    }

    // Tier B: near-degenerate intruders within pair_window_ghz
    let win_au = (cfg.pair_window_ghz.max(0.2) * 1.0e3) / HA_TO_MHZ;
    let mut sorted_b: Vec<usize> = (0..nb).collect();
    sorted_b.sort_by(|&i, &j| dr_b.energies_au[i].total_cmp(&dr_b.energies_au[j]));

    let mut tier_b_cands: Vec<(f64, usize, usize)> = Vec::new();
    let la0 = manifold_a.bare[manifold_a.target_bare].l;
    let lb0 = manifold_b.bare[manifold_b.target_bare].l;
    for ga in 0..na {
        let ea = dr_a.energies_au[ga];
        let lo_e = e_pair_0 - ea - win_au;
        let hi_e = e_pair_0 - ea + win_au;
        let start = sorted_b.partition_point(|&idx| dr_b.energies_au[idx] < lo_e);
        for &gb in &sorted_b[start..] {
            let eb = dr_b.energies_au[gb];
            if eb > hi_e {
                break;
            }
            if in_basis.contains_key(&(ga, gb)) {
                continue;
            }
            let de_abs = ((ea + eb) - e_pair_0).abs();
            let la = manifold_a.bare[dr_a.dom_bare[ga]].l;
            let lb = manifold_b.bare[dr_b.dom_bare[gb]].l;
            let par_boost = if (la + lb + la0 + lb0).is_multiple_of(2) { 2.0 } else { 1.0 };
            tier_b_cands.push((par_boost / (de_abs * HA_TO_MHZ + 25.0), ga, gb));
        }
    }
    tier_b_cands.sort_by(|x, y| y.0.total_cmp(&x.0));
    let cap_b_end =
        (basis_pairs.len() + ((max_basis as f64) * 0.22).round() as usize).min(max_basis);
    let mut tier_b_added: Vec<(f64, usize, usize)> = Vec::new();
    let mut last_score_b: Option<f64> = None;
    for &(sc, ga, gb) in &tier_b_cands {
        if basis_pairs.len() >= cap_b_end && !last_score_b.is_some_and(|ls| scores_tied(sc, ls)) {
            break;
        }
        if insert_pair_unbounded(&mut basis_pairs, &mut in_basis, ga, gb) {
            tier_b_added.push((sc, ga, gb));
            last_score_b = Some(sc);
        }
    }

    // Tier C: strongest 1-hop V_dd partners of Tier B intruders
    if basis_pairs.len() < max_basis && !tier_b_added.is_empty() {
        let top_t1_partners = |dr: &DressedManifold3D, s_idx: usize| -> Vec<usize> {
            let n_d = dr.energies_au.len();
            let mut row: Vec<(f64, usize)> = (0..n_d)
                .filter_map(|g| {
                    let norm2: f64 = (0..3)
                        .map(|q| {
                            let z = dr.t1[q][(s_idx, g)];
                            z.re * z.re + z.im * z.im
                        })
                        .sum();
                    (norm2 > 1.0e-6).then_some((norm2, g))
                })
                .collect();
            row.sort_by(|x, y| y.0.total_cmp(&x.0));
            let lim = 10usize.min(row.len());
            let mut keep = lim;
            if lim > 0 {
                let bound = row[lim - 1].0;
                while keep < row.len() && scores_tied(row[keep].0, bound) {
                    keep += 1;
                }
            }
            row.truncate(keep);
            row.into_iter().map(|(_, g)| g).collect()
        };
        let mut cache_a: HashMap<usize, Vec<usize>> = HashMap::new();
        let mut cache_b: HashMap<usize, Vec<usize>> = HashMap::new();
        let mut tier_c_cands: Vec<(f64, usize, usize)> = Vec::new();
        let b_seed_lim = 28usize.min(tier_b_added.len());
        let mut b_seed_count = b_seed_lim;
        if b_seed_lim > 0 {
            let bound = tier_b_added[b_seed_lim - 1].0;
            while b_seed_count < tier_b_added.len()
                && scores_tied(tier_b_added[b_seed_count].0, bound)
            {
                b_seed_count += 1;
            }
        }
        for &(_, ba, bb) in tier_b_added.iter().take(b_seed_count) {
            let e_b = dr_a.energies_au[ba] + dr_b.energies_au[bb];
            let pa = cache_a.entry(ba).or_insert_with(|| top_t1_partners(&dr_a, ba)).clone();
            let pb = cache_b.entry(bb).or_insert_with(|| top_t1_partners(dr_b, bb)).clone();
            for &ga in &pa {
                let ea = dr_a.energies_au[ga];
                for &gb in &pb {
                    if in_basis.contains_key(&(ga, gb)) {
                        continue;
                    }
                    let v = eval_v11(ba, bb, ga, gb);
                    let v2 = v.re * v.re + v.im * v.im;
                    if v2 < 1.0e-12 {
                        continue;
                    }
                    let de = (ea + dr_b.energies_au[gb]) - e_b;
                    tier_c_cands.push((v2 / de.abs().max(1.0e-7), ga, gb));
                }
            }
        }
        tier_c_cands.sort_by(|x, y| y.0.total_cmp(&x.0));
        let mut last_score_c: Option<f64> = None;
        for &(sc, ga, gb) in &tier_c_cands {
            if basis_pairs.len() >= max_basis && !last_score_c.is_some_and(|ls| scores_tied(sc, ls))
            {
                break;
            }
            if insert_pair_unbounded(&mut basis_pairs, &mut in_basis, ga, gb) {
                last_score_c = Some(sc);
            }
        }
    }

    // Discarded-space (Q = candidates \ P) second-order C6 truncation estimate
    let c6_q_rem_au: f64 = tier_a_dd
        .iter()
        .filter(|&&(_, ga, gb, _)| !in_basis.contains_key(&(ga, gb)))
        .map(|&(_, _, _, c6_part)| c6_part)
        .sum();

    // 4. Assemble FULL dense complex Hermitian M_dd, M_dq (order >= 4), M_r5 = M_qq + M_do (order >= 5)
    let dim = basis_pairs.len();
    let pair_defects: Vec<f64> = basis_pairs
        .iter()
        .map(|&(a, b)| (dr_a.energies_au[a] + dr_b.energies_au[b]) - e_pair_0)
        .collect();
    let pair_open_fracs: Vec<f64> =
        basis_pairs.iter().map(|&(a, b)| dr_a.open_fracs[a] * dr_b.open_fracs[b]).collect();
    let pair_labels: Vec<String> = basis_pairs
        .iter()
        .map(|&(a, b)| format!("{} + {}", dr_a.labels[a], dr_b.labels[b]))
        .collect();

    let mut m_dd = Mat::<c64>::zeros(dim, dim);
    let mut m_dq = if order >= 4 { Mat::<c64>::zeros(dim, dim) } else { Mat::<c64>::zeros(0, 0) };
    let mut m_qq = if order >= 5 { Mat::<c64>::zeros(dim, dim) } else { Mat::<c64>::zeros(0, 0) };

    for i in 0..dim {
        let (a, b) = basis_pairs[i];
        let v_dd_ii = eval_v11(a, b, a, b);
        if v_dd_ii.re.abs() > 1.0e-14 {
            m_dd[(i, i)] = c64::new(v_dd_ii.re, 0.0);
        }
        if order >= 4 {
            let v_dq_ii = eval_v12_plus_21(a, b, a, b);
            if v_dq_ii.re.abs() > 1.0e-14 {
                m_dq[(i, i)] = c64::new(v_dq_ii.re, 0.0);
            }
        }
        if order >= 5 {
            let v_r5_ii = eval_v22(a, b, a, b) + eval_v13_plus_31(a, b, a, b);
            if v_r5_ii.re.abs() > 1.0e-14 {
                m_qq[(i, i)] = c64::new(v_r5_ii.re, 0.0);
            }
        }
        for j in (i + 1)..dim {
            let (c, d) = basis_pairs[j];
            let v_dd = eval_v11(a, b, c, d);
            if v_dd.re.abs() > 1.0e-14 || v_dd.im.abs() > 1.0e-14 {
                m_dd[(i, j)] = v_dd;
                m_dd[(j, i)] = c64::new(v_dd.re, -v_dd.im);
            }
            if order >= 4 {
                let v_dq = eval_v12_plus_21(a, b, c, d);
                if v_dq.re.abs() > 1.0e-14 || v_dq.im.abs() > 1.0e-14 {
                    m_dq[(i, j)] = v_dq;
                    m_dq[(j, i)] = c64::new(v_dq.re, -v_dq.im);
                }
            }
            if order >= 5 {
                let v_r5 = eval_v22(a, b, c, d) + eval_v13_plus_31(a, b, c, d);
                if v_r5.re.abs() > 1.0e-14 || v_r5.im.abs() > 1.0e-14 {
                    m_qq[(i, j)] = v_r5;
                    m_qq[(j, i)] = c64::new(v_r5.re, -v_r5.im);
                }
            }
        }
    }

    // 5. Parallel R-grid Hermitian diagonalization
    let c5_ghz_um5 = c5_au * C5_AU_TO_GHZ_UM5;
    let c6_ghz_um6 = c6_au * C6_AU_TO_GHZ_UM6;
    let c8_ghz_um8 = c8_au * C8_AU_TO_GHZ_UM8;
    let omega_ghz = (cfg.omega_mhz * 1.0e-3).max(1.0e-9);
    let mut c6_methods = Method::combine(&manifold_a.energy_methods, &manifold_b.energy_methods);
    if cfg.geometry.b_mag_gauss() > 1.0e-15 {
        Method::extend(&mut c6_methods, manifold_a.magnetic_methods.iter().copied());
        Method::extend(&mut c6_methods, manifold_b.magnetic_methods.iter().copied());
    }
    if cfg.geometry.e_mag_v_cm() > 1.0e-15 || cfg.geometry.b_mag_gauss() > 1.0e-15 {
        Method::extend(&mut c6_methods, [Method::FieldDiagonalisation]);
    }
    Method::extend(&mut c6_methods, [Method::CoulombRadial, Method::PerturbativePair]);
    let diagonalisation_methods = Method::combine(&c6_methods, &[Method::PairDiagonalisation]);
    let r_b = (c6_ghz_um6.abs() / omega_ghz).powf(1.0 / 6.0);
    let r2_a = manifold_a.bare[manifold_a.target_bare].r2_exp_a02.max(0.0);
    let r2_b = manifold_b.bare[manifold_b.target_bare].r2_exp_a02.max(0.0);
    let le_roy_radius_um = 2.0 * (r2_a.sqrt() + r2_b.sqrt()) * A0_UM;

    let n_pts = cfg.steps.max(2);
    let r_grid: Vec<f64> = (0..n_pts)
        .map(|s| {
            let t = (s as f64) / ((n_pts - 1) as f64);
            cfg.r_min_um + t * (cfg.r_max_um - cfg.r_min_um)
        })
        .collect();

    let grid_results: Vec<(PairCurvePoint, PairSpectrumPoint)> = r_grid
        .into_par_iter()
        .map(|r_um| {
            let r_au = r_um / A0_UM;
            let inv_r3 = 1.0 / (r_au * r_au * r_au);
            let inv_r4 = inv_r3 / r_au;
            let inv_r5 = inv_r4 / r_au;

            let mut h = Mat::<c64>::zeros(dim, dim);
            for col in 0..dim {
                for row in 0..dim {
                    let mut z = m_dd[(row, col)] * c64::new(inv_r3, 0.0);
                    if order >= 4 {
                        z += m_dq[(row, col)] * c64::new(inv_r4, 0.0);
                    }
                    if order >= 5 {
                        z += m_qq[(row, col)] * c64::new(inv_r5, 0.0);
                    }
                    if row == col {
                        z += c64::new(pair_defects[row], 0.0);
                    }
                    h[(row, col)] = z;
                }
            }

            let (eig_vals, eig_vecs) = hermitian_eigen(&h);
            let mut best_col = 0usize;
            let mut best_ov = -1.0_f64;
            for c in 0..dim {
                let z = eig_vecs[(0, c)];
                let ov = z.re * z.re + z.im * z.im;
                if ov > best_ov {
                    best_ov = ov;
                    best_col = c;
                }
            }

            let mut top_adm = String::from("none");
            let mut top_adm_w = 0.0_f64;
            let mut open_frac_best = 0.0_f64;
            for idx in 0..dim {
                let z = eig_vecs[(idx, best_col)];
                let w = z.re * z.re + z.im * z.im;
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
                let z0 = eig_vecs[(0, c)];
                let ov = z0.re * z0.re + z0.im * z0.im;
                if c != best_col && nearest_intruder.is_none_or(|cur| e_mhz.abs() < cur.abs()) {
                    nearest_intruder = Some(e_mhz);
                }
                if c == best_col || ov >= 1.0e-3 || e_mhz.abs() <= 600.0 {
                    let mut dom_idx = 0usize;
                    let mut dom_w = -1.0_f64;
                    let mut open_c = 0.0_f64;
                    for idx in 0..dim {
                        let z = eig_vecs[(idx, c)];
                        let w = z.re * z.re + z.im * z.im;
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
                methods: diagonalisation_methods.clone(),
                field_methods: crate::pair::pair_curve_field_methods(&c6_methods),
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
            (pt, PairSpectrumPoint { r_um, states: spec_states })
        })
        .collect();

    let mut curve = Vec::with_capacity(n_pts);
    let mut spaghetti_spectrum = Vec::with_capacity(n_pts);
    for (pt, sp) in grid_results {
        curve.push(pt);
        spaghetti_spectrum.push(sp);
    }

    // 6. Short-range diagnostics
    let short_range_warnings = crate::pair_collinear::collect_short_range_warnings(
        &curve,
        cfg.r_min_um,
        le_roy_radius_um,
        cfg.omega_mhz,
        pair_open_fracs[0],
    );

    let shift_a_mhz = (e0_a - manifold_a.bare[manifold_a.target_bare].energy_au) * HA_TO_MHZ;
    let shift_b_mhz = (e0_b - manifold_b.bare[manifold_b.target_bare].energy_au) * HA_TO_MHZ;
    let non_collinear = !cfg.geometry.is_collinear_fields() || cfg.geometry.phi_deg.abs() > 1.0e-12;

    Ok(PairInteractionResult {
        methods: diagonalisation_methods,
        field_methods: crate::pair::pair_field_methods(&c6_methods),
        species: manifold_a.species.clone(),
        state: manifold_a.bare[manifold_a.target_bare].label.clone(),
        mj: manifold_a.m_target,
        species2: manifold_b.species.clone(),
        state2: manifold_b.bare[manifold_b.target_bare].label.clone(),
        mj2: manifold_b.m_target,
        theta_deg: cfg.geometry.theta_deg,
        phi_deg: if non_collinear { Some(cfg.geometry.phi_deg) } else { None },
        e_field_v_cm: cfg.geometry.e_mag_v_cm(),
        b_field_gauss: cfg.geometry.b_mag_gauss(),
        e_vec_v_cm: if non_collinear { Some(cfg.geometry.e_vec_v_cm) } else { None },
        b_vec_gauss: if non_collinear { Some(cfg.geometry.b_vec_gauss) } else { None },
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
        truncation_est_c6_ghz_um6: Some(c6_q_rem_au.abs() * C6_AU_TO_GHZ_UM6),
        truncation_est_rel: Some(if c6_au.abs() > 1.0e-12 {
            c6_q_rem_au.abs() / c6_au.abs()
        } else {
            0.0
        }),
    })
}
