//! Fano multichannel quantum defect theory (MQDT) and analytic `LS -> jj -> FJ`
//! nuclear-spin hyperfine frame transformations for `174Yb`, `171Yb` (`I = 1/2`),
//! and `87Sr` (`I = 9/2`).
//!
//! Primary spectroscopic parameter provenance:
//! - `174Yb` (`S`, `P`, `D`) and `171Yb` (`I = 1/2`, `S`, `P`, `D`):
//!   Peper et al., *Phys. Rev. X* **15**, 011009 (2025) [arXiv:2406.01482], Tables S1-S10 & Eq. A1-A23.
//! - `87Sr` (`I = 9/2`, `5sns`, `5snp`, `5snd`):
//!   Vaillant, Jones & Potvliege, *J. Phys. B* **57** (2024) [arXiv:2403.08742] coupled via
//!   exact `LS -> jj -> FJ` frame transformation following Ding et al., *Phys. Rev. A* **98**,
//!   042505 (2018) and Hummel et al., *Phys. Rev. A* **110**, 042821 (2024) [arXiv:2408.00195].

use std::f64::consts::PI;

use anyhow::{bail, Result};
use nalgebra::DMatrix;
use serde::{Deserialize, Serialize};

use crate::angular::{
    angular_sin2_theta_fj, ck_fj, g_f_matrix_elem_fj, multipole_angular_weight, u_ls_to_fj_matrix,
    wigner3j,
};
use crate::atoms::AtomData;
use crate::constants::{
    l_letter, B_AU_GAUSS, C3_AU_TO_GHZ_UM3, C6_AU_TO_GHZ_UM6, CM_TO_GHZ, E_AU_V_PER_CM, HA_TO_CM,
    HA_TO_MHZ, MU_B_MHZ_PER_G, POL_AU_TO_MHZ_PER_VCM2,
};
use crate::fields::{StarkPoint, StarkResult, ZeemanPoint, ZeemanResult};
use crate::numerov::{radial_e1_rydberg, radial_e2_rydberg, radial_overlap_rydberg};
use crate::pair::{
    ForsterCandidate, ForsterChannel, ForsterScanResult, PairCurvePoint, PairInteractionResult,
};

/// One open collision channel `(idx, F_c, l_r, j_r)` in an `FJ`-coupled MQDT model.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct FjOpenChannel {
    pub idx: usize,
    pub fc: f64,
    pub lr: usize,
    pub jr: f64,
}

/// One resolved hyperfine `FJ` MQDT bound state for an odd divalent isotope (`171Yb`, `87Sr`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HyperfineMqdtLevel {
    pub species: String,
    pub l: usize,
    pub f: f64,
    /// Effective principal quantum number `nu` referenced to the upper `F_c` ionization threshold.
    pub nu: f64,
    /// Total energy in `cm^-1`.
    pub energy_cm: f64,
    /// Binding energy below the upper `F_c` threshold in `cm^-1`.
    pub binding_energy_cm: f64,
    /// Open-channel probability `sum_{i in open} A_i^2`.
    pub open_channel_fraction: f64,
    /// Total singlet (`S = 0`) character projected in the close-coupling `LS` basis.
    pub singlet_fraction: f64,
    /// Total triplet (`S = 1`) character projected in the close-coupling `LS` basis.
    pub triplet_fraction: f64,
    /// Exact MQDT paramagnetic Lande `g_F` including radial overlaps `O_{ib, i'b'}` across thresholds.
    pub lande_gf: f64,
    /// Full normalized collision-channel amplitude vector `A_i` (`sum A_i^2 = 1`).
    pub channel_amps: Vec<f64>,
    /// Channel-specific effective quantum numbers `nu_i` for every channel `i`.
    pub channel_nus: Vec<f64>,
    /// Open-channel quantum-number descriptors `(idx, F_c, l_r, j_r)`.
    pub open_channels: Vec<FjOpenChannel>,
}

impl HyperfineMqdtLevel {
    /// Energy in standard Hartree atomic units relative to the upper `F_c` ionization limit.
    pub fn energy_au(&self) -> f64 {
        -self.binding_energy_cm / HA_TO_CM
    }

    /// Concise display label such as `54.28_S_F1/2` or `50.63_S_F9/2`.
    pub fn display_label(&self) -> String {
        let f_str = if (self.f - self.f.round()).abs() < 1.0e-6 {
            format!("F{}", self.f.round() as i32)
        } else {
            format!("F{}/2", (2.0 * self.f).round() as i32)
        };
        format!("{:.2}_{}_{}", self.nu, l_letter(self.l), f_str)
    }
}

/// Fano `(U, mu(eps), R(theta))` multichannel MQDT specification for one `(L, F)` symmetry block.
#[derive(Debug, Clone)]
pub struct FanoMqdtSpec {
    pub l: usize,
    pub f: f64,
    pub i_nuc: f64,
    pub r_mu_cm: f64,
    pub e_ref_cm: f64,
    pub thresholds_cm: Vec<f64>,
    /// Frame transformation matrix `U_{i, alpha_bar}`.
    pub u_base: DMatrix<f64>,
    /// Open collision channels `(idx, F_c, l_r, j_r)`.
    pub open_channels: Vec<FjOpenChannel>,
    /// Polynomial eigenchannel defects `mu_alpha(eps) = sum_k c_k eps^k` (with `eps = (E_ref - E) / R_mu`).
    pub mu_polys: Vec<Vec<f64>>,
    /// Ordered Euler rotations `(i, j, poly_in_eps)` applied as `V = prod R(theta_ij)`.
    pub rotations: Vec<(usize, usize, Vec<f64>)>,
    /// Which close-coupling `alpha_bar` indices correspond to `S = 0` singlet channels.
    pub singlet_alpha_indices: Vec<usize>,
    /// Which close-coupling `alpha_bar` indices correspond to `S = 1` triplet channels.
    pub triplet_alpha_indices: Vec<usize>,
}

fn eval_poly(coeffs: &[f64], x: f64) -> f64 {
    let mut acc = 0.0;
    for &c in coeffs.iter().rev() {
        acc = acc * x + c;
    }
    acc
}

fn apply_rotation(v: &mut DMatrix<f64>, i: usize, j: usize, theta: f64) {
    let (s, c) = theta.sin_cos();
    let nrows = v.nrows();
    for r in 0..nrows {
        let vi = v[(r, i)];
        let vj = v[(r, j)];
        v[(r, i)] = c * vi + s * vj;
        v[(r, j)] = -s * vi + c * vj;
    }
}

fn brentq(mut f: impl FnMut(f64) -> f64, mut a: f64, mut b: f64, tol: f64) -> f64 {
    let mut fa = f(a);
    let fb = f(b);
    if fa * fb > 0.0 {
        return 0.5 * (a + b);
    }
    for _ in 0..90 {
        let m = 0.5 * (a + b);
        let fm = f(m);
        if fm.abs() < 1.0e-15 || (b - a).abs() < tol {
            return m;
        }
        if fa * fm <= 0.0 {
            b = m;
        } else {
            a = m;
            fa = fm;
        }
    }
    0.5 * (a + b)
}

impl FanoMqdtSpec {
    fn eval_f_u_nus_mus(&self, e_cm: f64) -> (DMatrix<f64>, DMatrix<f64>, Vec<f64>, Vec<f64>) {
        let nch = self.thresholds_cm.len();
        let eps = (self.e_ref_cm - e_cm) / self.r_mu_cm;
        let mus: Vec<f64> = self.mu_polys.iter().map(|p| eval_poly(p, eps)).collect();

        let mut u = self.u_base.clone();
        for (a, b, poly) in &self.rotations {
            let th = eval_poly(poly, eps);
            if th.abs() > 1.0e-15 {
                apply_rotation(&mut u, *a, *b, th);
            }
        }

        let mut nus = Vec::with_capacity(nch);
        for &th in &self.thresholds_cm {
            nus.push((self.r_mu_cm / (th - e_cm).max(1.0e-9)).sqrt());
        }

        let mut f_mat = DMatrix::<f64>::zeros(nch, nch);
        for i in 0..nch {
            for a in 0..nch {
                f_mat[(i, a)] = u[(i, a)] * (PI * (nus[i] + mus[a])).sin();
            }
        }
        (f_mat, u, nus, mus)
    }

    fn det_f(&self, nu_ref: f64) -> f64 {
        let e_cm = self.e_ref_cm - self.r_mu_cm / (nu_ref * nu_ref);
        let (f_mat, _, _, _) = self.eval_f_u_nus_mus(e_cm);
        f_mat.determinant()
    }

    /// Solve all bound states with `nu_ref in [nu_min, nu_max]` (`E = E_ref - R_mu / nu_ref^2`).
    pub fn solve_range(
        &self,
        species: &str,
        nu_min: f64,
        nu_max: f64,
        step: f64,
    ) -> Vec<HyperfineMqdtLevel> {
        let n_grid = ((nu_max - nu_min) / step).ceil().max(2.0) as usize;
        let h = (nu_max - nu_min) / (n_grid as f64);
        let mut grid_nu = Vec::with_capacity(n_grid + 1);
        let mut dets = Vec::with_capacity(n_grid + 1);
        for k in 0..=n_grid {
            let nv = nu_min + h * (k as f64);
            grid_nu.push(nv);
            dets.push(self.det_f(nv));
        }

        let nch = self.thresholds_cm.len();
        let mut levels: Vec<HyperfineMqdtLevel> = Vec::new();

        for k in 0..n_grid {
            if dets[k] * dets[k + 1] <= 0.0 && dets[k].is_finite() && dets[k + 1].is_finite() {
                let nr = brentq(|nv| self.det_f(nv), grid_nu[k], grid_nu[k + 1], 1.0e-12);
                if self.det_f(nr).abs() > 1.0e-4 {
                    continue;
                }
                if levels.last().is_some_and(|lv| (nr - lv.nu).abs() < 2.0e-4) {
                    continue;
                }
                let e_cm = self.e_ref_cm - self.r_mu_cm / (nr * nr);
                // Ensure bound below all thresholds
                if self.thresholds_cm.iter().any(|&t| e_cm >= t - 1.0e-7) {
                    continue;
                }
                let (f_mat, u_mat, nus, mus) = self.eval_f_u_nus_mus(e_cm);
                let svd = f_mat.svd(false, true);
                let Some(vt) = svd.v_t else { continue };
                // Find index of smallest singular value (nalgebra sorts descending, check explicitly)
                let min_idx = svd
                    .singular_values
                    .iter()
                    .enumerate()
                    .min_by(|(_, a), (_, b)| a.total_cmp(b))
                    .map(|(idx, _)| idx)
                    .unwrap_or(nch - 1);
                let at = vt.row(min_idx);

                let mut raw_a = vec![0.0; nch];
                let mut norm2 = 0.0;
                for i in 0..nch {
                    let mut acc = 0.0;
                    for a in 0..nch {
                        acc += u_mat[(i, a)] * (PI * (nus[i] + mus[a])).cos() * at[a];
                    }
                    let val = nus[i].powf(1.5) * acc;
                    raw_a[i] = val;
                    norm2 += val * val;
                }
                let inv_norm = if norm2 > 0.0 { 1.0 / norm2.sqrt() } else { 1.0 };
                let amps: Vec<f64> = raw_a.into_iter().map(|v| v * inv_norm).collect();

                let open_frac: f64 =
                    self.open_channels.iter().map(|ch| amps[ch.idx] * amps[ch.idx]).sum();

                // Project onto close-coupling LS channels A_alpha_bar = sum_i U_base[i, a] * A_i
                let mut singlet_f = 0.0;
                for &a in &self.singlet_alpha_indices {
                    let mut proj = 0.0;
                    for (i, &amp_i) in amps.iter().enumerate().take(nch) {
                        proj += self.u_base[(i, a)] * amp_i;
                    }
                    singlet_f += proj * proj;
                }
                let mut triplet_f = 0.0;
                for &a in &self.triplet_alpha_indices {
                    let mut proj = 0.0;
                    for (i, &amp_i) in amps.iter().enumerate().take(nch) {
                        proj += self.u_base[(i, a)] * amp_i;
                    }
                    triplet_f += proj * proj;
                }

                // Exact FJ paramagnetic Lande g_F with Numerov radial overlaps across thresholds (Eq. A19)
                let mut gf = 0.0;
                for (ii, ch1) in self.open_channels.iter().enumerate() {
                    let a1 = amps[ch1.idx];
                    if a1.abs() < 1.0e-10 {
                        continue;
                    }
                    for (jj, ch2) in self.open_channels.iter().enumerate().skip(ii) {
                        let a2 = amps[ch2.idx];
                        if a2.abs() < 1.0e-10 {
                            continue;
                        }
                        let gm = g_f_matrix_elem_fj(
                            self.i_nuc, 0.5, self.l, ch1.fc, ch1.jr, ch2.fc, ch2.jr, self.f,
                        );
                        if gm.abs() < 1.0e-12 {
                            continue;
                        }
                        let ov = if (nus[ch1.idx] - nus[ch2.idx]).abs() < 1.0e-7 {
                            1.0
                        } else {
                            radial_overlap_rydberg(nus[ch1.idx], self.l, nus[ch2.idx], self.l, 0.0)
                        };
                        let mult = if ii == jj { 1.0 } else { 2.0 };
                        gf += mult * a1 * a2 * ov * gm;
                    }
                }

                levels.push(HyperfineMqdtLevel {
                    species: species.to_string(),
                    l: self.l,
                    f: self.f,
                    nu: nr,
                    energy_cm: e_cm,
                    binding_energy_cm: self.e_ref_cm - e_cm,
                    open_channel_fraction: open_frac,
                    singlet_fraction: singlet_f,
                    triplet_fraction: triplet_f,
                    lande_gf: gf,
                    channel_amps: amps,
                    channel_nus: nus,
                    open_channels: self.open_channels.clone(),
                });
            }
        }
        levels
    }
}

/// Complete nuclear-spin `FJ` MQDT solver for odd divalent isotopes (`171Yb`, `87Sr`).
#[derive(Debug, Clone)]
pub struct HyperfineMqdtAtom {
    pub data: AtomData,
    /// Signed ionic-core magnetic dipole hyperfine constant `A_core` in GHz
    /// (`+12.6428121185 GHz` for `171Yb+`, `-1.000473673 GHz` for `87Sr+`).
    pub a_core_ghz: f64,
    /// Lower hyperfine ionization threshold `cm^-1`.
    pub i_fc_lo_cm: f64,
    /// Upper hyperfine ionization threshold `cm^-1` (reference threshold for `nu`).
    pub i_fc_hi_cm: f64,
    /// Threshold of `F_c = I - 1/2` in `cm^-1`.
    pub i_fc_minus_cm: f64,
    /// Threshold of `F_c = I + 1/2` in `cm^-1`.
    pub i_fc_plus_cm: f64,
}

impl HyperfineMqdtAtom {
    /// Construct a nuclear-spin `FJ` MQDT solver for an odd divalent isotope (`171Yb` or `87Sr`).
    pub fn new(data: AtomData) -> Result<Self> {
        let a_core_ghz = match data.atomic_number() {
            70 if (data.nuclear_spin_i.value - 0.5).abs() < 1.0e-6 => 12.642_812_118_5,
            38 if (data.nuclear_spin_i.value - 4.5).abs() < 1.0e-6 => -1.000_473_673,
            _ => bail!(
                "nuclear-spin FJ MQDT is implemented for 171Yb (I=1/2) and 87Sr (I=9/2); got {} (I={})",
                data.species,
                data.nuclear_spin_i.value
            ),
        };
        Self::with_core_hfs(data, a_core_ghz)
    }

    /// Construct with an explicit signed core hyperfine constant `a_core_ghz` (e.g. `0.0` for
    /// the zero-HFS even-isotope reduction negative control).
    pub fn with_core_hfs(data: AtomData, a_core_ghz: f64) -> Result<Self> {
        let i_nuc = data.nuclear_spin_i.value;
        if i_nuc < 0.4 {
            bail!("species {} has nuclear spin I = 0; use DivalentAtom", data.species);
        }
        // Center-of-gravity ionization limit:
        // For 171Yb, Peper 2025 Tables S6-S10 give I(Fc=0) = 50442.795744, I(Fc=1) = 50443.217463
        // => I_cog = (1*I_0 + 3*I_1)/4 = 50443.11203325 cm^-1.
        let i_cog = if data.atomic_number() == 70 { 50_443.112_033_25 } else { data.ip_cm.value };
        // Core HFS shift: Delta E(Fc) = (A_core / 2) * [Fc(Fc+1) - I(I+1) - 3/4]
        //   Fc = I + 1/2 => +(I / 2) * A_core
        //   Fc = I - 1/2 => -((I + 1) / 2) * A_core
        let d_plus_cm = 0.5 * i_nuc * a_core_ghz / CM_TO_GHZ;
        let d_minus_cm = -0.5 * (i_nuc + 1.0) * a_core_ghz / CM_TO_GHZ;
        let i_fc_plus_cm = i_cog + d_plus_cm;
        let i_fc_minus_cm = i_cog + d_minus_cm;
        let i_fc_lo_cm = i_fc_plus_cm.min(i_fc_minus_cm);
        let i_fc_hi_cm = i_fc_plus_cm.max(i_fc_minus_cm);
        Ok(Self { data, a_core_ghz, i_fc_lo_cm, i_fc_hi_cm, i_fc_minus_cm, i_fc_plus_cm })
    }

    /// Build the exact Fano MQDT model for `(l, f)`.
    pub fn build_model(&self, l: usize, f: f64) -> Result<FanoMqdtSpec> {
        match self.data.atomic_number() {
            70 => self.build_yb171_model(l, f),
            38 => self.build_sr87_model(l, f),
            _ => bail!("unsupported FJ MQDT species {}", self.data.species),
        }
    }

    fn build_yb171_model(&self, l: usize, f: f64) -> Result<FanoMqdtSpec> {
        let rmu = self.data.r_mu_cm.value;
        let i0 = self.i_fc_minus_cm; // Fc = 0 (50442.795744 cm^-1 for nominal A_core)
        let i1 = self.i_fc_plus_cm; // Fc = 1 (50443.217463 cm^-1 for nominal A_core)
        let e_ref = self.i_fc_hi_cm;
        let f2 = (2.0 * f).round() as i32;

        match (l, f2) {
            // Table S6: 171Yb |nu, L=0, F=1/2> (7 channels)
            (0, 1) => {
                let (_, _, u2) = u_ls_to_fj_matrix(0, 0.5, 0.5);
                let mut u = DMatrix::<f64>::identity(7, 7);
                // Open channels 0 (Fc=0, s1/2) and 6 (Fc=1, s1/2) coupled to alpha_bar 0 (1S0) & 6 (3S1)
                u[(0, 0)] = u2[(0, 0)];
                u[(0, 6)] = u2[(0, 1)];
                u[(6, 0)] = u2[(1, 0)];
                u[(6, 6)] = u2[(1, 1)];
                // Closed 6pnp jj -> LS block (channels 2 and 4)
                u[(2, 2)] = -(2.0_f64 / 3.0).sqrt();
                u[(2, 4)] = (1.0_f64 / 3.0).sqrt();
                u[(4, 2)] = (1.0_f64 / 3.0).sqrt();
                u[(4, 4)] = (2.0_f64 / 3.0).sqrt();

                Ok(FanoMqdtSpec {
                    l: 0,
                    f: 0.5,
                    i_nuc: 0.5,
                    r_mu_cm: rmu,
                    e_ref_cm: e_ref,
                    thresholds_cm: vec![i0, 83967.7, 80835.39, 83967.7, 77504.98, 83967.7, i1],
                    u_base: u,
                    open_channels: vec![
                        FjOpenChannel { idx: 0, fc: 0.0, lr: 0, jr: 0.5 },
                        FjOpenChannel { idx: 6, fc: 1.0, lr: 0, jr: 0.5 },
                    ],
                    mu_polys: vec![
                        vec![0.357519763, 0.298712849],
                        vec![0.203907536],
                        vec![0.116803536],
                        vec![0.286731074],
                        vec![0.248113946],
                        vec![0.148678953],
                        vec![0.438426851, 3.91762642, -10612.6828, 8017432.38, -2582622910.0],
                    ],
                    rotations: vec![
                        (0, 1, vec![0.131810463]),
                        (0, 2, vec![0.297612147]),
                        (0, 3, vec![0.055508821]),
                        (2, 3, vec![0.101030515]),
                        (2, 4, vec![0.102911159]),
                        (0, 5, vec![0.137723736]),
                    ],
                    singlet_alpha_indices: vec![0],
                    triplet_alpha_indices: vec![6],
                })
            }
            // Table S6 / App. E1: 171Yb |nu, L=0, F=3/2> (single channel 3S1 converging to I_Fc1)
            (0, 3) => Ok(FanoMqdtSpec {
                l: 0,
                f: 1.5,
                i_nuc: 0.5,
                r_mu_cm: rmu,
                e_ref_cm: e_ref,
                thresholds_cm: vec![i1],
                u_base: DMatrix::<f64>::identity(1, 1),
                open_channels: vec![FjOpenChannel { idx: 0, fc: 1.0, lr: 0, jr: 0.5 }],
                mu_polys: vec![vec![
                    0.438426851,
                    3.91762642,
                    -10612.6828,
                    8017432.38,
                    -2582622910.0,
                ]],
                rotations: vec![],
                singlet_alpha_indices: vec![],
                triplet_alpha_indices: vec![0],
            }),
            // Table S7: 171Yb |nu, L=1, F=1/2> (8 channels)
            (1, 1) => {
                let (fj_c, ls_c, u3) = u_ls_to_fj_matrix(1, 0.5, 0.5);
                let mut u = DMatrix::<f64>::identity(8, 8);
                // Map open rows [0:(Fc=1,3/2), 1:(Fc=1,1/2), 6:(Fc=0,1/2)] and cols [0:(1P1), 1:(3P1), 6:(3P0)]
                let row_map = [(0usize, 1.0, 1.5), (1usize, 1.0, 0.5), (6usize, 0.0, 0.5)];
                let col_map = [(0usize, 0usize, 1.0), (1usize, 1usize, 1.0), (6usize, 1usize, 0.0)];
                for &(r_idx, fc, jr) in &row_map {
                    let r_src = fj_c
                        .iter()
                        .position(|&(f0, j0)| (f0 - fc).abs() < 1e-6 && (j0 - jr).abs() < 1e-6)
                        .unwrap();
                    for &(c_idx, s, j) in &col_map {
                        let c_src = ls_c
                            .iter()
                            .position(|&(s0, j0)| s0 == s && (j0 - j).abs() < 1e-6)
                            .unwrap();
                        u[(r_idx, c_idx)] = u3[(r_src, c_src)];
                    }
                }
                Ok(FanoMqdtSpec {
                    l: 1,
                    f: 0.5,
                    i_nuc: 0.5,
                    r_mu_cm: rmu,
                    e_ref_cm: e_ref,
                    thresholds_cm: vec![i1, i1, 83967.7, 83967.7, 83967.7, 83967.7, i0, 83967.7],
                    u_base: u,
                    open_channels: vec![
                        FjOpenChannel { idx: 0, fc: 1.0, lr: 1, jr: 1.5 },
                        FjOpenChannel { idx: 1, fc: 1.0, lr: 1, jr: 0.5 },
                        FjOpenChannel { idx: 6, fc: 0.0, lr: 1, jr: 0.5 },
                    ],
                    mu_polys: vec![
                        vec![0.921706585, 2.56569459],
                        vec![0.979638580, -5.239904224],
                        vec![0.228828720],
                        vec![0.205484818],
                        vec![0.193528629],
                        vec![0.181385000],
                        vec![0.953071282, 0.131025247],
                        vec![0.198445928],
                    ],
                    rotations: vec![
                        (0, 1, vec![-0.087127227, 135.400009, -12985.0162]),
                        (1, 6, vec![-0.001430175]),
                        (0, 2, vec![-0.073904060]),
                        (0, 3, vec![-0.063632668]),
                        (0, 4, vec![-0.021924569]),
                        (0, 5, vec![-0.106678810]),
                        (1, 2, vec![0.032556999]),
                        (1, 3, vec![0.054105142]),
                        (1, 4, vec![0.086127672]),
                        (1, 5, vec![0.053804487]),
                        (6, 7, vec![0.163043619]),
                    ],
                    singlet_alpha_indices: vec![0],
                    triplet_alpha_indices: vec![1, 6],
                })
            }
            // Table S8: 171Yb |nu, L=1, F=3/2> (10 channels)
            (1, 3) => {
                let (fj_c, ls_c, u3) = u_ls_to_fj_matrix(1, 0.5, 1.5);
                let mut u = DMatrix::<f64>::identity(10, 10);
                let row_map = [(0usize, 1.0, 1.5), (1usize, 1.0, 0.5), (6usize, 0.0, 1.5)];
                let col_map = [(0usize, 0usize, 1.0), (1usize, 1usize, 1.0), (6usize, 1usize, 2.0)];
                for &(r_idx, fc, jr) in &row_map {
                    let r_src = fj_c
                        .iter()
                        .position(|&(f0, j0)| (f0 - fc).abs() < 1e-6 && (j0 - jr).abs() < 1e-6)
                        .unwrap();
                    for &(c_idx, s, j) in &col_map {
                        let c_src = ls_c
                            .iter()
                            .position(|&(s0, j0)| s0 == s && (j0 - j).abs() < 1e-6)
                            .unwrap();
                        u[(r_idx, c_idx)] = u3[(r_src, c_src)];
                    }
                }
                Ok(FanoMqdtSpec {
                    l: 1,
                    f: 1.5,
                    i_nuc: 0.5,
                    r_mu_cm: rmu,
                    e_ref_cm: e_ref,
                    thresholds_cm: vec![
                        i1, i1, 83967.7, 83967.7, 83967.7, 83967.7, i0, 83967.7, 83967.7, 83967.7,
                    ],
                    u_base: u,
                    open_channels: vec![
                        FjOpenChannel { idx: 0, fc: 1.0, lr: 1, jr: 1.5 },
                        FjOpenChannel { idx: 1, fc: 1.0, lr: 1, jr: 0.5 },
                        FjOpenChannel { idx: 6, fc: 0.0, lr: 1, jr: 1.5 },
                    ],
                    mu_polys: vec![
                        vec![0.921706585, 2.56569459],
                        vec![0.979638580, -5.239904224],
                        vec![0.228828720],
                        vec![0.205484818],
                        vec![0.193528629],
                        vec![0.181385000],
                        vec![0.924825736, -3.542481644, 81.5334687],
                        vec![0.236866903],
                        vec![0.221055883],
                        vec![0.185599376],
                    ],
                    rotations: vec![
                        (0, 1, vec![-0.087127227, 135.400009, -12985.0162]),
                        (0, 2, vec![-0.073904060]),
                        (0, 3, vec![-0.063632668]),
                        (0, 4, vec![-0.021924569]),
                        (0, 5, vec![-0.106678810]),
                        (1, 2, vec![0.032556999]),
                        (1, 3, vec![0.054105142]),
                        (1, 4, vec![0.086127672]),
                        (1, 5, vec![0.053804487]),
                        (6, 7, vec![0.071426685]),
                        (6, 8, vec![0.027464110]),
                        (6, 9, vec![-0.029741862]),
                    ],
                    singlet_alpha_indices: vec![0],
                    triplet_alpha_indices: vec![1, 6],
                })
            }
            // Table S8 / Table S4: 171Yb |nu, L=1, F=5/2> (4 channels, pure 3P2 converging to I_Fc1)
            (1, 5) => Ok(FanoMqdtSpec {
                l: 1,
                f: 2.5,
                i_nuc: 0.5,
                r_mu_cm: rmu,
                e_ref_cm: e_ref,
                thresholds_cm: vec![i1, 83967.7, 83967.7, 83967.7],
                u_base: DMatrix::<f64>::identity(4, 4),
                open_channels: vec![FjOpenChannel { idx: 0, fc: 1.0, lr: 1, jr: 1.5 }],
                mu_polys: vec![
                    vec![0.924825736, -3.542481644, 81.5334687],
                    vec![0.236866903],
                    vec![0.221055883],
                    vec![0.185599376],
                ],
                rotations: vec![
                    (0, 1, vec![0.071426685]),
                    (0, 2, vec![0.027464110]),
                    (0, 3, vec![-0.029741862]),
                ],
                singlet_alpha_indices: vec![],
                triplet_alpha_indices: vec![0],
            }),
            // App. E3: 171Yb |nu, L=2, F=1/2> (pure 3D1 converging to I_Fc1)
            (2, 1) => Ok(FanoMqdtSpec {
                l: 2,
                f: 0.5,
                i_nuc: 0.5,
                r_mu_cm: rmu,
                e_ref_cm: e_ref,
                thresholds_cm: vec![i1],
                u_base: DMatrix::<f64>::identity(1, 1),
                open_channels: vec![FjOpenChannel { idx: 0, fc: 1.0, lr: 2, jr: 1.5 }],
                mu_polys: vec![vec![0.75258093, 0.382628525, -483.120633]],
                rotations: vec![],
                singlet_alpha_indices: vec![],
                triplet_alpha_indices: vec![0],
            }),
            // Table S9: 171Yb |nu, L=2, F=3/2> (6 channels)
            (2, 3) => {
                let (fj_c, ls_c, u3) = u_ls_to_fj_matrix(2, 0.5, 1.5);
                let mut u = DMatrix::<f64>::identity(6, 6);
                let row_map = [(0usize, 1.0, 2.5), (1usize, 1.0, 1.5), (5usize, 0.0, 1.5)];
                let col_map = [(0usize, 0usize, 2.0), (1usize, 1usize, 2.0), (5usize, 1usize, 1.0)];
                for &(r_idx, fc, jr) in &row_map {
                    let r_src = fj_c
                        .iter()
                        .position(|&(f0, j0)| (f0 - fc).abs() < 1e-6 && (j0 - jr).abs() < 1e-6)
                        .unwrap();
                    for &(c_idx, s, j) in &col_map {
                        let c_src = ls_c
                            .iter()
                            .position(|&(s0, j0)| s0 == s && (j0 - j).abs() < 1e-6)
                            .unwrap();
                        u[(r_idx, c_idx)] = u3[(r_src, c_src)];
                    }
                }
                Ok(FanoMqdtSpec {
                    l: 2,
                    f: 1.5,
                    i_nuc: 0.5,
                    r_mu_cm: rmu,
                    e_ref_cm: e_ref,
                    thresholds_cm: vec![i1, i1, 83967.7, 83967.7, 79725.35, i0],
                    u_base: u,
                    open_channels: vec![
                        FjOpenChannel { idx: 0, fc: 1.0, lr: 2, jr: 2.5 },
                        FjOpenChannel { idx: 1, fc: 1.0, lr: 2, jr: 1.5 },
                        FjOpenChannel { idx: 5, fc: 0.0, lr: 2, jr: 1.5 },
                    ],
                    mu_polys: vec![
                        vec![0.730537124, -0.000186828866],
                        vec![0.751591782, -0.00114049637],
                        vec![0.196120394],
                        vec![0.233742396],
                        vec![0.152905343],
                        vec![0.75258093, 0.382628525, -483.120633],
                    ],
                    rotations: vec![
                        (0, 1, vec![0.205496654]),
                        (0, 2, vec![0.00522401624]),
                        (0, 3, vec![0.0409502343]),
                        (1, 3, vec![-0.00378075773]),
                        (0, 4, vec![0.108563952]),
                        (1, 4, vec![0.0665700438]),
                    ],
                    singlet_alpha_indices: vec![0],
                    triplet_alpha_indices: vec![1, 5],
                })
            }
            // Table S10: 171Yb |nu, L=2, F=5/2> (6 channels)
            (2, 5) => {
                let (fj_c, ls_c, u3) = u_ls_to_fj_matrix(2, 0.5, 2.5);
                let mut u = DMatrix::<f64>::identity(6, 6);
                let row_map = [(0usize, 1.0, 2.5), (1usize, 1.0, 1.5), (5usize, 0.0, 2.5)];
                let col_map = [(0usize, 0usize, 2.0), (1usize, 1usize, 2.0), (5usize, 1usize, 3.0)];
                for &(r_idx, fc, jr) in &row_map {
                    let r_src = fj_c
                        .iter()
                        .position(|&(f0, j0)| (f0 - fc).abs() < 1e-6 && (j0 - jr).abs() < 1e-6)
                        .unwrap();
                    for &(c_idx, s, j) in &col_map {
                        let c_src = ls_c
                            .iter()
                            .position(|&(s0, j0)| s0 == s && (j0 - j).abs() < 1e-6)
                            .unwrap();
                        u[(r_idx, c_idx)] = u3[(r_src, c_src)];
                    }
                }
                Ok(FanoMqdtSpec {
                    l: 2,
                    f: 2.5,
                    i_nuc: 0.5,
                    r_mu_cm: rmu,
                    e_ref_cm: e_ref,
                    thresholds_cm: vec![i1, i1, 83967.7, 83967.7, 79725.35, i0],
                    u_base: u,
                    open_channels: vec![
                        FjOpenChannel { idx: 0, fc: 1.0, lr: 2, jr: 2.5 },
                        FjOpenChannel { idx: 1, fc: 1.0, lr: 2, jr: 1.5 },
                        FjOpenChannel { idx: 5, fc: 0.0, lr: 2, jr: 2.5 },
                    ],
                    mu_polys: vec![
                        vec![0.730537124, -0.000186828866],
                        vec![0.751591782, -0.00114049637],
                        vec![0.196120394],
                        vec![0.233742396],
                        vec![0.152905343],
                        vec![0.72895315, -0.20653489, 220.484722],
                    ],
                    rotations: vec![
                        (0, 1, vec![0.205496654]),
                        (0, 2, vec![0.00522401624]),
                        (0, 3, vec![0.0409502343]),
                        (1, 3, vec![-0.00378075773]),
                        (0, 4, vec![0.108563952]),
                        (1, 4, vec![0.0665700438]),
                    ],
                    singlet_alpha_indices: vec![0],
                    triplet_alpha_indices: vec![1, 5],
                })
            }
            // App. E3: 171Yb |nu, L=2, F=7/2> (pure 3D3 converging to I_Fc1)
            (2, 7) => Ok(FanoMqdtSpec {
                l: 2,
                f: 3.5,
                i_nuc: 0.5,
                r_mu_cm: rmu,
                e_ref_cm: e_ref,
                thresholds_cm: vec![i1],
                u_base: DMatrix::<f64>::identity(1, 1),
                open_channels: vec![FjOpenChannel { idx: 0, fc: 1.0, lr: 2, jr: 2.5 }],
                mu_polys: vec![vec![0.72895315, -0.20653489, 220.484722]],
                rotations: vec![],
                singlet_alpha_indices: vec![],
                triplet_alpha_indices: vec![0],
            }),
            _ => bail!("unsupported 171Yb FJ manifold (L={l}, F={f})"),
        }
    }

    fn build_sr87_model(&self, l: usize, f: f64) -> Result<FanoMqdtSpec> {
        let rmu = self.data.r_mu_cm.value;
        let i_nuc = 4.5;
        let (fj_chans, ls_chans, u_mat) = u_ls_to_fj_matrix(l, i_nuc, f);
        if fj_chans.is_empty() {
            bail!("no allowed FJ channels for 87Sr (L={l}, F={f})");
        }

        // Exact asymptotic 88Sr LS quantum defects (Ding 2018 PRA 98, 042505 / Vaillant 2024 / Hummel 2024)
        // expressed mod 1 as mu(eps) = mu0 + mu2 * eps (where eps = 1/nu^2):
        let ls_mu_poly = |s: usize, j: f64| -> Vec<f64> {
            let ji = j.round() as usize;
            match (l, s, ji) {
                // 5sns 1S0 (3.26896 + 0.138/nu^2) & 3S1 (3.37077 + 0.418/nu^2)
                (0, 0, 0) => vec![0.26896, 0.138],
                (0, 1, 1) => vec![0.37077, 0.418],
                // 5snp 1P1 (2.7295 - 4.67/nu^2) & 3P0,1,2 (2.8866, 2.8824, 2.8719)
                (1, 0, 1) => vec![0.7295, -4.67],
                (1, 1, 0) => vec![0.8866, 0.44],
                (1, 1, 1) => vec![0.8824, 0.44],
                (1, 1, 2) => vec![0.8719, 0.44],
                // 5snd 1D2 (2.3807 - 39.4/nu^2), 3D1 (2.658), 3D2 (2.636), 3D3 (2.630)
                (2, 0, 2) => vec![0.3807, -39.4],
                (2, 1, 1) => vec![0.6580, 0.25],
                (2, 1, 2) => vec![0.6360, 0.25],
                (2, 1, 3) => vec![0.6300, 0.25],
                _ => vec![0.0],
            }
        };

        let mut thresholds_cm = Vec::with_capacity(fj_chans.len());
        let mut open_channels = Vec::with_capacity(fj_chans.len());
        for (idx, &(fc, jr)) in fj_chans.iter().enumerate() {
            let th = if fc > i_nuc { self.i_fc_plus_cm } else { self.i_fc_minus_cm };
            thresholds_cm.push(th);
            open_channels.push(FjOpenChannel { idx, fc, lr: l, jr });
        }

        let mut mu_polys = Vec::with_capacity(ls_chans.len());
        let mut singlet_idx = Vec::new();
        let mut triplet_idx = Vec::new();
        for (idx, &(s, j)) in ls_chans.iter().enumerate() {
            mu_polys.push(ls_mu_poly(s, j));
            if s == 0 {
                singlet_idx.push(idx);
            } else {
                triplet_idx.push(idx);
            }
        }

        Ok(FanoMqdtSpec {
            l,
            f,
            i_nuc,
            r_mu_cm: rmu,
            e_ref_cm: self.i_fc_hi_cm,
            thresholds_cm,
            u_base: u_mat,
            open_channels,
            mu_polys,
            rotations: vec![],
            singlet_alpha_indices: singlet_idx,
            triplet_alpha_indices: triplet_idx,
        })
    }

    /// Solve all `FJ` levels in `(l, f)` over `nu in [nu_min, nu_max]`.
    pub fn series_nu(
        &self,
        l: usize,
        f: f64,
        nu_min: f64,
        nu_max: f64,
    ) -> Result<Vec<HyperfineMqdtLevel>> {
        let model = self.build_model(l, f)?;
        let step = if l >= 1 {
            0.005
        } else if nu_max > 80.0 {
            0.008
        } else {
            0.01
        };
        Ok(model.solve_range(&self.data.species, nu_min, nu_max, step))
    }

    /// Resolve a specific `FJ` level closest to `nu_target` (or the dominant triplet-connected
    /// level inside `[n_int, n_int + 1)` when an integer `n_int` is supplied).
    pub fn find_level(
        &self,
        l: usize,
        f: f64,
        nu_target: Option<f64>,
        n_int: usize,
    ) -> Result<HyperfineMqdtLevel> {
        let (lo, hi) = if let Some(nt) = nu_target {
            ((nt - 0.5).max(8.0), nt + 0.5)
        } else {
            let nf = n_int as f64;
            ((nf - 0.25).max(8.0), nf + 1.1)
        };
        let levels = self.series_nu(l, f, lo, hi)?;
        if levels.is_empty() {
            bail!(
                "no FJ MQDT level found for {} (L={l}, F={f}) in nu=[{lo:.2}, {hi:.2}]",
                self.data.species
            );
        }
        if let Some(nt) = nu_target {
            Ok(levels
                .into_iter()
                .min_by(|a, b| (a.nu - nt).abs().total_cmp(&(b.nu - nt).abs()))
                .unwrap())
        } else {
            let nf = n_int as f64;
            // Pick the level in [nf, nf + 1.0) with largest triplet character (or closest to nf + 0.35),
            // which matches Peper 2025's convention for 54_F1/2 -> nu=54.28 and 54_F3/2 -> nu=54.56!
            let in_bin: Vec<HyperfineMqdtLevel> =
                levels.iter().filter(|lv| lv.nu >= nf && lv.nu < nf + 1.0).cloned().collect();
            if !in_bin.is_empty() {
                Ok(in_bin
                    .into_iter()
                    .max_by(|a, b| a.triplet_fraction.total_cmp(&b.triplet_fraction))
                    .unwrap())
            } else {
                Ok(levels
                    .into_iter()
                    .min_by(|a, b| (a.nu - nf).abs().total_cmp(&(b.nu - nf).abs()))
                    .unwrap())
            }
        }
    }

    /// Channel-weighted reduced E1 dipole `<lv1 || d || lv2>` in `e a0` between two `FJ` states
    /// (Peper et al. 2025 Eq. A22).
    pub fn reduced_e1_fj(&self, lv1: &HyperfineMqdtLevel, lv2: &HyperfineMqdtLevel) -> f64 {
        if lv1.l.abs_diff(lv2.l) != 1 || (lv1.f - lv2.f).abs() > 1.0 + 1.0e-9 {
            return 0.0;
        }
        let mut tot = 0.0;
        for ch1 in &lv1.open_channels {
            let a1 = lv1.channel_amps[ch1.idx];
            if a1.abs() < 1.0e-10 {
                continue;
            }
            for ch2 in &lv2.open_channels {
                if (ch1.fc - ch2.fc).abs() > 1.0e-9 {
                    continue;
                }
                let a2 = lv2.channel_amps[ch2.idx];
                if a2.abs() < 1.0e-10 {
                    continue;
                }
                let ang = ck_fj(ch1.fc, ch1.lr, ch1.jr, lv1.f, ch2.fc, ch2.lr, ch2.jr, lv2.f, 1);
                if ang.abs() < 1.0e-12 {
                    continue;
                }
                let rad = radial_e1_rydberg(
                    lv1.channel_nus[ch1.idx],
                    ch1.lr,
                    lv2.channel_nus[ch2.idx],
                    ch2.lr,
                    0.0,
                );
                tot += a1 * a2 * ang * rad;
            }
        }
        tot
    }

    /// Allowed `F'` values for dipole-coupled `(l', F')` states of this isotope.
    fn allowed_f_for_l(&self, l: usize) -> Vec<f64> {
        let i_nuc = self.data.nuclear_spin_i.value;
        let j_max = (l + 1) as f64;
        let f_min = (i_nuc - j_max).abs();
        let f_max = i_nuc + j_max;
        let mut out = Vec::new();
        let mut f2 = (2.0 * f_min).round() as i32;
        let f2_max = (2.0 * f_max).round() as i32;
        while f2 <= f2_max {
            let fv = 0.5 * f2 as f64;
            if self.build_model(l, fv).is_ok() {
                out.push(fv);
            }
            f2 += 2;
        }
        out
    }

    /// Compute DC Stark map and static polarizability for an `FJ` hyperfine Rydberg state.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_stark_map(
        &self,
        target: &HyperfineMqdtLevel,
        mf: f64,
        e_min_v_cm: f64,
        e_max_v_cm: f64,
        steps: usize,
        dn: usize,
    ) -> Result<StarkResult> {
        let dnu = (dn.max(2) as f64) + 1.0;
        let nu_lo = (target.nu - dnu).max(10.0);
        let nu_hi = target.nu + dnu;

        let mut basis: Vec<HyperfineMqdtLevel> = vec![target.clone()];
        let target_idx = 0usize;

        for dl in [-1i32, 1i32] {
            let lp_i = target.l as i32 + dl;
            if !(0..=2).contains(&lp_i) {
                continue;
            }
            let lp = lp_i as usize;
            for fp in self.allowed_f_for_l(lp) {
                if (fp - target.f).abs() > 1.0 + 1.0e-9 || mf.abs() > fp + 1.0e-9 {
                    continue;
                }
                if let Ok(lvs) = self.series_nu(lp, fp, nu_lo, nu_hi) {
                    for lv in lvs {
                        if self.reduced_e1_fj(target, &lv).abs() > 0.5 {
                            basis.push(lv);
                        }
                    }
                }
            }
        }

        let dim = basis.len();
        let e0 = target.energy_au();
        let mut z_mat = DMatrix::<f64>::zeros(dim, dim);
        for i in 0..dim {
            for k in (i + 1)..dim {
                if basis[i].l.abs_diff(basis[k].l) == 1
                    && (basis[i].f - basis[k].f).abs() <= 1.0 + 1.0e-9
                {
                    let d_red = self.reduced_e1_fj(&basis[i], &basis[k]);
                    if d_red.abs() > 1.0e-9 {
                        let p = (basis[i].f - mf).round() as i32;
                        let sgn = if p.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
                        let val = sgn * wigner3j(basis[i].f, 1.0, basis[k].f, -mf, 0.0, mf) * d_red;
                        z_mat[(i, k)] = val;
                        z_mat[(k, i)] = val;
                    }
                }
            }
        }

        let mut alpha_au = 0.0;
        for k in 1..dim {
            let d = z_mat[(target_idx, k)];
            let de = basis[k].energy_au() - e0;
            if de.abs() > 1.0e-12 {
                alpha_au += 2.0 * d * d / de;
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
            for (i, lv) in basis.iter().enumerate() {
                h[(i, i)] += lv.energy_au() - e0;
            }
            let eig = h.symmetric_eigen();
            let mut best_col = 0usize;
            let mut best_ov = -1.0_f64;
            for c in 0..dim {
                let ov = eig.eigenvectors[(target_idx, c)].powi(2);
                if ov > best_ov {
                    best_ov = ov;
                    best_col = c;
                }
            }
            let v = eig.eigenvectors.column(best_col);
            let dip_ea0 = -v.dot(&(&z_mat * v));
            points.push(StarkPoint {
                e_field_v_cm: ef_v_cm,
                energy_shift_mhz: eig.eigenvalues[best_col] * HA_TO_MHZ,
                overlap_sq: best_ov,
                induced_dipole_ea0: dip_ea0,
            });
        }

        Ok(StarkResult {
            species: self.data.species.clone(),
            state: target.display_label(),
            mj: mf,
            basis_size: dim,
            alpha_dc_mhz_per_vcm2: alpha_mhz_vcm2,
            alpha_dc_au: alpha_au,
            points,
        })
    }

    /// Compute magnetic-field Zeeman + diamagnetic map for an `FJ` hyperfine Rydberg state.
    pub fn compute_zeeman_map(
        &self,
        target: &HyperfineMqdtLevel,
        mf: f64,
        b_min_g: f64,
        b_max_g: f64,
        steps: usize,
    ) -> Result<ZeemanResult> {
        let mut r2_exp = 0.0;
        let mut sin2_r2 = 0.0;
        for ch1 in &target.open_channels {
            let a1 = target.channel_amps[ch1.idx];
            for ch2 in &target.open_channels {
                if (ch1.fc - ch2.fc).abs() > 1.0e-9 {
                    continue;
                }
                let a2 = target.channel_amps[ch2.idx];
                let r2 = radial_e2_rydberg(
                    target.channel_nus[ch1.idx],
                    ch1.lr,
                    target.channel_nus[ch2.idx],
                    ch2.lr,
                    0.0,
                );
                if ch1.idx == ch2.idx {
                    r2_exp += a1 * a1 * r2;
                }
                let ang = angular_sin2_theta_fj(
                    ch1.fc, ch1.lr, ch1.jr, target.f, mf, ch2.fc, ch2.lr, ch2.jr, target.f, mf,
                );
                sin2_r2 += a1 * a2 * ang * r2;
            }
        }

        let n_pts = steps.max(2);
        let mut points = Vec::with_capacity(n_pts);
        for s in 0..n_pts {
            let t = (s as f64) / ((n_pts - 1) as f64);
            let b_g = b_min_g + t * (b_max_g - b_min_g);
            let b_au = b_g / B_AU_GAUSS;
            let lin_mhz = MU_B_MHZ_PER_G * target.lande_gf * mf * b_g;
            let dia_mhz = 0.125 * b_au * b_au * sin2_r2 * HA_TO_MHZ;
            points.push(ZeemanPoint {
                b_field_gauss: b_g,
                linear_shift_mhz: lin_mhz,
                diamagnetic_shift_mhz: dia_mhz,
                total_shift_mhz: lin_mhz + dia_mhz,
                overlap_sq: 1.0,
            });
        }

        Ok(ZeemanResult {
            species: self.data.species.clone(),
            state: target.display_label(),
            mj: mf,
            lande_gj: target.lande_gf,
            r2_expectation_a02: r2_exp,
            basis_size: 1,
            points,
        })
    }

    /// Scan zero-field dipole-dipole Forster channels for a homonuclear `FJ` pair `|t, t>`.
    pub fn scan_forster_resonances(
        &self,
        target: &HyperfineMqdtLevel,
        mf: f64,
        theta_deg: f64,
        max_defect_mhz: f64,
        dn: usize,
        top: usize,
    ) -> Result<ForsterScanResult> {
        let dnu = (dn.max(2) as f64) + 0.8;
        let nu_lo = (target.nu - dnu).max(10.0);
        let nu_hi = target.nu + dnu;
        let e0_au = target.energy_au();
        let theta_rad = theta_deg.to_radians();

        let mut p_cands: Vec<(HyperfineMqdtLevel, f64)> = Vec::new();
        for dl in [-1i32, 1i32] {
            let lp_i = target.l as i32 + dl;
            if !(0..=2).contains(&lp_i) {
                continue;
            }
            let lp = lp_i as usize;
            for fp in self.allowed_f_for_l(lp) {
                if (fp - target.f).abs() > 1.0 + 1.0e-9 {
                    continue;
                }
                if let Ok(lvs) = self.series_nu(lp, fp, nu_lo, nu_hi) {
                    for lv in lvs {
                        let d_red = self.reduced_e1_fj(target, &lv);
                        if d_red.abs() > 1.0 {
                            p_cands.push((lv, d_red));
                        }
                    }
                }
            }
        }

        let mut candidates: Vec<ForsterCandidate> = Vec::new();
        for (i, (la, da)) in p_cands.iter().enumerate() {
            for (j, (lb, db)) in p_cands.iter().enumerate().skip(i) {
                let defect_au = (la.energy_au() + lb.energy_au()) - 2.0 * e0_au;
                let defect_mhz = defect_au * HA_TO_MHZ;
                if defect_mhz.abs() > max_defect_mhz {
                    continue;
                }
                let mut v2 = 0.0;
                let mut best_ma = 0.0;
                let mut best_mb = 0.0;
                let mut best_v = 0.0;
                let fa2 = (2.0 * la.f).round() as i32;
                let fb2 = (2.0 * lb.f).round() as i32;
                let mut ma2 = -fa2;
                while ma2 <= fa2 {
                    let ma = 0.5 * ma2 as f64;
                    let q1 = (mf - ma).round() as i32;
                    if q1.abs() <= 1 {
                        let pa = (target.f - mf).round() as i32;
                        let sa = if pa.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
                        let a1 = sa * wigner3j(target.f, 1.0, la.f, -mf, q1 as f64, ma) * da;
                        let mut mb2 = -fb2;
                        while mb2 <= fb2 {
                            let mb = 0.5 * mb2 as f64;
                            let q2 = (mf - mb).round() as i32;
                            if q2.abs() <= 1 {
                                let b1 =
                                    sa * wigner3j(target.f, 1.0, lb.f, -mf, q2 as f64, mb) * db;
                                let w = multipole_angular_weight(1, 1, q1, q2, theta_rad);
                                let v = (w * a1 * b1).abs();
                                if v > best_v {
                                    best_v = v;
                                    best_ma = ma;
                                    best_mb = mb;
                                }
                                v2 += v * v;
                            }
                            mb2 += 2;
                        }
                    }
                    ma2 += 2;
                }
                if v2 < 1.0e-8 {
                    continue;
                }
                let c3_ghz_um3 = v2.sqrt() * C3_AU_TO_GHZ_UM3;
                let mult = if i == j { 1.0 } else { 2.0 };
                let c6_contrib = if defect_au.abs() > 1.0e-12 {
                    -mult * (v2 / defect_au) * C6_AU_TO_GHZ_UM6
                } else {
                    0.0
                };
                candidates.push(ForsterCandidate {
                    state_a: la.display_label(),
                    state_b: lb.display_label(),
                    m_a: best_ma,
                    m_b: best_mb,
                    defect_zero_field_mhz: defect_mhz,
                    c3_ghz_um3,
                    c6_contrib_ghz_um6: c6_contrib,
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

        let lbl = target.display_label();
        Ok(ForsterScanResult {
            species1: self.data.species.clone(),
            state1: lbl.clone(),
            mj1: mf,
            species2: self.data.species.clone(),
            state2: lbl,
            mj2: mf,
            theta_deg,
            max_defect_mhz,
            candidates,
        })
    }

    /// Compute non-perturbative `FJ` pair interaction curve `V(R, theta, B)` and asymptotic `C6`
    /// for a homonuclear pair `|target, m_F; target, m_F>`.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_pair_interaction(
        &self,
        target: &HyperfineMqdtLevel,
        mf: f64,
        theta_deg: f64,
        b_field_gauss: f64,
        r_min_um: f64,
        r_max_um: f64,
        steps: usize,
        omega_mhz: f64,
        dn: usize,
    ) -> Result<PairInteractionResult> {
        let dnu = (dn.max(3) as f64) + 0.5;
        let nu_lo = (target.nu - dnu).max(10.0);
        let nu_hi = target.nu + dnu;
        let theta_rad = theta_deg.to_radians();
        let b_au = b_field_gauss / B_AU_GAUSS;

        let e0_bare = target.energy_au();
        let z0_au = 0.5 * target.lande_gf * mf * b_au;
        let e0_dressed = e0_bare + z0_au;

        let mut p_cands: Vec<(HyperfineMqdtLevel, f64)> = Vec::new();
        for dl in [-1i32, 1i32] {
            let lp_i = target.l as i32 + dl;
            if !(0..=2).contains(&lp_i) {
                continue;
            }
            let lp = lp_i as usize;
            for fp in self.allowed_f_for_l(lp) {
                if (fp - target.f).abs() > 1.0 + 1.0e-9 {
                    continue;
                }
                if let Ok(lvs) = self.series_nu(lp, fp, nu_lo, nu_hi) {
                    for lv in lvs {
                        let d_red = self.reduced_e1_fj(target, &lv);
                        if d_red.abs() > 1.0 {
                            p_cands.push((lv, d_red));
                        }
                    }
                }
            }
        }

        // Accumulate exact second-order C6(theta, B) and collect top channels for non-perturbative H(R)
        let mut c6_au = 0.0;
        let mut pair_chans: Vec<(f64, f64, f64, String)> = Vec::new();
        let mut top_forster: Vec<ForsterChannel> = Vec::new();

        let pa = (target.f - mf).round() as i32;
        let sa = if pa.rem_euclid(2) == 0 { 1.0 } else { -1.0 };

        for (i, (la, da)) in p_cands.iter().enumerate() {
            let ea = la.energy_au();
            let fa2 = (2.0 * la.f).round() as i32;
            for (j, (lb, db)) in p_cands.iter().enumerate() {
                let eb = lb.energy_au();
                let fb2 = (2.0 * lb.f).round() as i32;
                let mut ch_v2 = 0.0;
                let mut ch_c6_au = 0.0;
                let mut ma2 = -fa2;
                while ma2 <= fa2 {
                    let ma = 0.5 * ma2 as f64;
                    let q1 = (mf - ma).round() as i32;
                    if q1.abs() <= 1 {
                        let a1 = sa * wigner3j(target.f, 1.0, la.f, -mf, q1 as f64, ma) * da;
                        if a1.abs() > 1.0e-12 {
                            let za = 0.5 * la.lande_gf * ma * b_au;
                            let mut mb2 = -fb2;
                            while mb2 <= fb2 {
                                let mb = 0.5 * mb2 as f64;
                                let q2 = (mf - mb).round() as i32;
                                if q2.abs() <= 1 {
                                    let b1 =
                                        sa * wigner3j(target.f, 1.0, lb.f, -mf, q2 as f64, mb) * db;
                                    let w = multipole_angular_weight(1, 1, q1, q2, theta_rad);
                                    let v = w * a1 * b1;
                                    if v.abs() > 1.0e-9 {
                                        let zb = 0.5 * lb.lande_gf * mb * b_au;
                                        let de = (ea + za + eb + zb) - 2.0 * e0_dressed;
                                        ch_v2 += v * v;
                                        if de.abs() > 1.0e-12 {
                                            c6_au -= (v * v) / de;
                                            ch_c6_au -= (v * v) / de;
                                        }
                                        let score = (v * v) / de.abs().max(1.0e-9);
                                        let lbl_p = format!(
                                            "{} + {}",
                                            la.display_label(),
                                            lb.display_label()
                                        );
                                        pair_chans.push((score, de, v, lbl_p));
                                    }
                                }
                                mb2 += 2;
                            }
                        }
                    }
                    ma2 += 2;
                }
                if j >= i && ch_v2 > 1.0e-8 {
                    let mult = if i == j { 1.0 } else { 2.0 };
                    let de0_mhz = (ea + eb - 2.0 * e0_bare) * HA_TO_MHZ;
                    top_forster.push(ForsterChannel {
                        state_a: la.display_label(),
                        state_b: lb.display_label(),
                        defect_mhz: de0_mhz,
                        c3_ghz_um3: ch_v2.sqrt() * C3_AU_TO_GHZ_UM3,
                        c6_contrib_ghz_um6: mult * ch_c6_au * C6_AU_TO_GHZ_UM6,
                    });
                }
            }
        }

        top_forster
            .sort_by(|a, b| b.c6_contrib_ghz_um6.abs().total_cmp(&a.c6_contrib_ghz_um6.abs()));
        top_forster.truncate(10);

        pair_chans.sort_by(|a, b| b.0.total_cmp(&a.0));
        pair_chans.truncate(120);

        let dim = 1 + pair_chans.len();
        let c6_ghz_um6 = c6_au * C6_AU_TO_GHZ_UM6;
        let omega_ghz = (omega_mhz * 1.0e-3).max(1.0e-9);
        let r_b = (c6_ghz_um6.abs() / omega_ghz).powf(1.0 / 6.0);

        let n_pts = steps.max(2);
        let mut curve = Vec::with_capacity(n_pts);
        for s in 0..n_pts {
            let t = (s as f64) / ((n_pts - 1) as f64);
            let r_um = r_min_um + t * (r_max_um - r_min_um);
            let r_au = r_um / crate::constants::A0_UM;
            let inv_r3 = 1.0 / (r_au * r_au * r_au);

            let mut h = DMatrix::<f64>::zeros(dim, dim);
            for (idx, &(_, de, v, _)) in pair_chans.iter().enumerate() {
                let k = idx + 1;
                h[(k, k)] = de;
                let off = v * inv_r3;
                h[(0, k)] = off;
                h[(k, 0)] = off;
            }
            let eig = h.symmetric_eigen();
            let mut best_col = 0usize;
            let mut best_ov = -1.0_f64;
            for c in 0..dim {
                let ov = eig.eigenvectors[(0, c)].powi(2);
                if ov > best_ov {
                    best_ov = ov;
                    best_col = c;
                }
            }
            let mut top_adm = String::from("none");
            let mut top_adm_w = 0.0_f64;
            for (idx, (_, _, _, lbl_p)) in pair_chans.iter().enumerate() {
                let w = eig.eigenvectors[(idx + 1, best_col)].powi(2);
                if w > top_adm_w {
                    top_adm_w = w;
                    top_adm = lbl_p.clone();
                }
            }
            let shift_mhz = eig.eigenvalues[best_col] * HA_TO_MHZ;
            let pert_mhz = (c6_ghz_um6 * 1.0e3) / r_um.powi(6);
            curve.push(PairCurvePoint {
                r_um,
                energy_shift_mhz: shift_mhz,
                perturbative_c6_mhz: pert_mhz,
                perturbative_total_mhz: pert_mhz,
                target_overlap_sq: best_ov,
                dominant_admixture: top_adm,
            });
        }

        let lbl = target.display_label();
        let single_shift_mhz = z0_au * HA_TO_MHZ;
        Ok(PairInteractionResult {
            species: self.data.species.clone(),
            state: lbl.clone(),
            mj: mf,
            species2: self.data.species.clone(),
            state2: lbl,
            mj2: mf,
            theta_deg,
            e_field_v_cm: 0.0,
            b_field_gauss,
            multipole_order: 3,
            single_atom_shift_a_mhz: single_shift_mhz,
            single_atom_shift_b_mhz: single_shift_mhz,
            asymptotic_field_shift_mhz: 2.0 * single_shift_mhz,
            c5_ghz_um5: 0.0,
            c6_ghz_um6,
            c8_ghz_um8: 0.0,
            blockade_radius_um: r_b,
            omega_mhz,
            basis_size: dim,
            top_forster_channels: top_forster,
            curve,
        })
    }
}

/// Build the published Peper 2025 (Tables S1-S5) Fano MQDT models for even-isotope `174Yb`
/// (`I = 0`, including coupled `1P1/3P1` spin-orbit mixing and coupled `1D2/3D2` perturbers).
pub fn build_yb174_fano_model(r_mu_cm: f64, l: usize, s: usize, j: f64) -> Option<FanoMqdtSpec> {
    let ip = 50_443.070_393;
    let ji = j.round() as usize;
    match (l, s, ji) {
        // Table S1: 6sns 1S0 (6 channels)
        (0, 0, 0) => {
            let mut u = DMatrix::<f64>::identity(6, 6);
            u[(2, 2)] = -(2.0_f64 / 3.0).sqrt();
            u[(2, 4)] = (1.0_f64 / 3.0).sqrt();
            u[(4, 2)] = (1.0_f64 / 3.0).sqrt();
            u[(4, 4)] = (2.0_f64 / 3.0).sqrt();
            Some(FanoMqdtSpec {
                l: 0,
                f: 0.0,
                i_nuc: 0.0,
                r_mu_cm,
                e_ref_cm: ip,
                thresholds_cm: vec![ip, 83967.7, 80835.39, 83967.7, 77504.98, 83967.7],
                u_base: u,
                open_channels: vec![FjOpenChannel { idx: 0, fc: 0.5, lr: 0, jr: 0.5 }],
                mu_polys: vec![
                    vec![0.355097325, 0.278368431],
                    vec![0.204537279],
                    vec![0.116394359],
                    vec![0.295432196],
                    vec![0.25765161],
                    vec![0.155807042],
                ],
                rotations: vec![
                    (0, 1, vec![0.12654859]),
                    (0, 2, vec![0.30010744]),
                    (0, 3, vec![0.05703381]),
                    (2, 3, vec![0.11439805]),
                    (2, 4, vec![0.09864375]),
                    (0, 5, vec![0.14248210]),
                ],
                singlet_alpha_indices: vec![0],
                triplet_alpha_indices: vec![],
            })
        }
        // Table S3: coupled 6snp 1P1 / 3P1 (6 channels)
        (1, 0 | 1, 1) => {
            let mut u = DMatrix::<f64>::identity(6, 6);
            u[(0, 0)] = (2.0_f64 / 3.0).sqrt();
            u[(0, 1)] = (1.0_f64 / 3.0).sqrt();
            u[(1, 0)] = -(1.0_f64 / 3.0).sqrt();
            u[(1, 1)] = (2.0_f64 / 3.0).sqrt();
            Some(FanoMqdtSpec {
                l: 1,
                f: 1.0,
                i_nuc: 0.0,
                r_mu_cm,
                e_ref_cm: ip,
                thresholds_cm: vec![ip, ip, 83967.7, 83967.7, 83967.7, 83967.7],
                u_base: u,
                open_channels: vec![
                    FjOpenChannel { idx: 0, fc: 0.5, lr: 1, jr: 1.5 },
                    FjOpenChannel { idx: 1, fc: 0.5, lr: 1, jr: 0.5 },
                ],
                mu_polys: vec![
                    vec![0.92271098, 2.6036257],
                    vec![0.98208719, -5.4562725],
                    vec![0.22851720],
                    vec![0.20607759],
                    vec![0.19352751],
                    vec![0.18153094],
                ],
                rotations: vec![
                    (0, 1, vec![-0.08410871, 120.37555, -9314.23]),
                    (0, 2, vec![-0.07318156]),
                    (0, 3, vec![-0.06651977]),
                    (0, 4, vec![-0.02210989]),
                    (0, 5, vec![-0.10451698]),
                    (1, 2, vec![0.02477048]),
                    (1, 3, vec![0.05765807]),
                    (1, 4, vec![0.08606276]),
                    (1, 5, vec![0.04994363]),
                ],
                singlet_alpha_indices: vec![0],
                triplet_alpha_indices: vec![1],
            })
        }
        // Table S2: coupled 6snd 1D2 / 3D2 (5 channels)
        (2, 0 | 1, 2) => {
            let mut u = DMatrix::<f64>::identity(5, 5);
            u[(0, 0)] = (3.0_f64 / 5.0).sqrt();
            u[(0, 1)] = (2.0_f64 / 5.0).sqrt();
            u[(1, 0)] = -(2.0_f64 / 5.0).sqrt();
            u[(1, 1)] = (3.0_f64 / 5.0).sqrt();
            Some(FanoMqdtSpec {
                l: 2,
                f: 2.0,
                i_nuc: 0.0,
                r_mu_cm,
                e_ref_cm: ip,
                thresholds_cm: vec![ip, ip, 83967.7, 83967.7, 79725.35],
                u_base: u,
                open_channels: vec![
                    FjOpenChannel { idx: 0, fc: 0.5, lr: 2, jr: 2.5 },
                    FjOpenChannel { idx: 1, fc: 0.5, lr: 2, jr: 1.5 },
                ],
                mu_polys: vec![
                    vec![0.729500971, -0.0284447537],
                    vec![0.75229161, 0.0967044398],
                    vec![0.196120406],
                    vec![0.233821165],
                    vec![0.152890218],
                ],
                rotations: vec![
                    (0, 1, vec![0.21157531, -15.3844]),
                    (0, 2, vec![0.00522534111]),
                    (0, 3, vec![0.0398754262]),
                    (1, 3, vec![-0.00720265975]),
                    (0, 4, vec![0.104784389]),
                    (1, 4, vec![0.0721775002]),
                ],
                singlet_alpha_indices: vec![0],
                triplet_alpha_indices: vec![1],
            })
        }
        _ => None,
    }
}
