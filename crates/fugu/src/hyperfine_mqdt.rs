//! Fano multichannel quantum defect theory (MQDT) and analytic `LS -> jj -> FJ` / `jj -> FJ`
//! nuclear-spin hyperfine frame transformations for `174Yb`, `171Yb` (`I = 1/2`),
//! and `87Sr` (`I = 9/2`), covering `S, P, D, F, G` series, `p-f` (`Delta l = 2`) core-quadrupole
//! mixing, and non-penetrating core-polarization high-`L` (`H, I, K, ...`) states.
//!
//! Primary spectroscopic parameter provenance:
//! - `174Yb` (`S`, `P`, `D`, `F`, `G`) and `171Yb` (`I = 1/2`, `S`, `P`, `D`, `F`, `G`, `p-f` mixing):
//!   Peper et al., *Phys. Rev. X* **15**, 011009 (2025) [arXiv:2406.01482], Tables S1-S10;
//!   Kuroda et al., [arXiv:2507.11487] (2025), Tables S1, S6-S18 (with verified typesetting
//!   corrections on Tab. S8 transposition, Tab. S11 `U_{2,2} = 2/sqrt(7)`, Tab. S14 Ch. 11 `Fc = 1`,
//!   and Tab. S17 `-G4` `mu_0 = 0.02547095` matching Tab. S18).
//! - `87Sr` (`I = 9/2`, `5sns`, `5snp`, `5snd`, `5snf`, `5sng+`):
//!   Vaillant, Jones & Potvliege, *J. Phys. B* **57** (2024) [arXiv:2403.08742], ARC 3.0 `5snf`
//!   triplet defects, and Freeman-Kleppner / Bockasten core-polarization `jj -> FJ` for `L >= 4`,
//!   following Ding et al., *Phys. Rev. A* **98**, 042505 (2018) and Hummel et al.,
//!   *Phys. Rev. A* **110**, 042821 (2024) [arXiv:2408.00195].

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::f64::consts::PI;

use crate::Method;
use anyhow::{bail, ensure, Context, Result};
use colmat::{Mat, Par, Scale};
use serde::{Deserialize, Serialize};

use crate::angular::{
    angular_sin2_theta_fj, ck_fj, coupling_exchange_phase, g_f_matrix_elem_fj, mu_red_fj,
    multipole_angular_weight, u_jj_to_fj_matrix, u_ls_to_fj_matrix, u_ls_to_jj, wigner3j,
};
use crate::atoms::AtomData;
use crate::constants::{
    l_letter, StateSpec, A0_UM, ALPHA_FS, B_AU_GAUSS, C3_AU_TO_GHZ_UM3, C5_AU_TO_GHZ_UM5,
    C6_AU_TO_GHZ_UM6, C8_AU_TO_GHZ_UM8, CM_TO_GHZ, C_AU, E_AU_V_PER_CM, HA_TO_CM, HA_TO_GHZ,
    HA_TO_MHZ, MU_B_MHZ_PER_G, POL_AU_TO_MHZ_PER_VCM2, TIME_AU_S,
};
use crate::fields::{StarkPoint, StarkResult, ZeemanPoint, ZeemanResult};
use crate::numerov::{radial_e1_rydberg, radial_e2_rydberg, RydbergRadialCache};
use crate::pair::{
    DressedPairState, ForsterCandidate, ForsterChannel, ForsterScanResult, PairCurvePoint,
    PairInteractionResult, PairSpectrumPoint,
};
use crate::par::*;

/// Exact hydrogenic radial inverse-power expectation values `<r^-4>_{n,l}` and `<r^-6>_{n,l}`
/// (Bockasten 1974 / Freeman-Kleppner 1976) for adiabatic core polarization of non-penetrating
/// high-`L` Rydberg states.
///
/// Returns `[mu_0, mu_2]` in the Rydberg-Ritz / MQDT expansion `mu(eps) = mu_0 + mu_2 * eps`
/// with `eps = 1 / nu^2`, where `Delta E_pol = -0.5 * alpha_d * <r^-4> - 0.5 * alpha_q * <r^-6>`
/// gives `mu_pol(n, l) = -n^3 * Delta E_pol`.
pub fn core_polarization_mu_poly(l: usize, alpha_d: f64, alpha_q: f64) -> Vec<f64> {
    if l < 2 || (alpha_d.abs() < 1.0e-15 && alpha_q.abs() < 1.0e-15) {
        return vec![0.0];
    }
    let lf = l as f64;
    let ll = lf * (lf + 1.0);
    let d4 = (lf - 0.5) * lf * (lf + 0.5) * (lf + 1.0) * (lf + 1.5);
    let mut mu0 = (3.0 * alpha_d) / (4.0 * d4);
    let mut mu2 = -(ll * alpha_d) / (4.0 * d4);

    if l >= 3 && alpha_q.abs() > 1.0e-15 {
        let d6 = (lf - 1.5) * (lf - 1.0) * d4 * (lf + 2.0) * (lf + 2.5);
        mu0 += (35.0 * alpha_q) / (16.0 * d6);
        mu2 += -(5.0 * (6.0 * ll - 5.0) * alpha_q) / (16.0 * d6);
    }
    vec![mu0, mu2]
}

/// Evaluate adiabatic core-polarization quantum defect `mu_pol(n, l)` for a non-penetrating
/// high-`L` Rydberg state (`l >= 2`, exact Bockasten `<r^-4>` and `<r^-6>`).
pub fn core_polarization_quantum_defect(n: usize, l: usize, alpha_d: f64, alpha_q: f64) -> f64 {
    if l < 2 || n <= l {
        return 0.0;
    }
    let nf = n as f64;
    let lf = l as f64;
    let ll = lf * (lf + 1.0);
    let d4 = (lf - 0.5) * lf * (lf + 0.5) * (lf + 1.0) * (lf + 1.5);
    let r_m4 = (3.0 * nf * nf - ll) / (2.0 * nf.powi(5) * d4);
    let mut de_pol_pos = 0.5 * alpha_d * r_m4;
    if l >= 3 && alpha_q.abs() > 1.0e-15 {
        let d6 = (lf - 1.5) * (lf - 1.0) * d4 * (lf + 2.0) * (lf + 2.5);
        let num6 = 35.0 * nf.powi(4) - 5.0 * nf * nf * (6.0 * ll - 5.0)
            + 3.0 * (lf - 1.0) * lf * (lf + 1.0) * (lf + 2.0);
        let r_m6 = num6 / (8.0 * nf.powi(7) * d6);
        de_pol_pos += 0.5 * alpha_q * r_m6;
    }
    (nf.powi(3) * de_pol_pos).max(0.0)
}

/// Leading hydrogenic fine-structure quantum-defect shift `Delta mu_fs(j_r) = alpha^2 / (2 (j_r + 1/2))`
/// for non-penetrating high-`L` Rydberg orbitals.
pub fn hydrogenic_fs_mu_shift(jr: f64) -> f64 {
    0.5 * ALPHA_FS * ALPHA_FS / (jr + 0.5).max(0.5)
}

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
    #[serde(default, rename = "method")]
    pub methods: Vec<Method>,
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

    /// Channel-weighted `<r^2>` expectation value in `a0^2` over open Rydberg channels.
    pub fn r2_expectation_a02(&self) -> f64 {
        let mut r2_exp = 0.0;
        let mut w_open = 0.0;
        for ch in &self.open_channels {
            let w = self.channel_amps[ch.idx] * self.channel_amps[ch.idx];
            if w > 1.0e-12 {
                let r2 = radial_e2_rydberg(
                    self.channel_nus[ch.idx],
                    ch.lr,
                    self.channel_nus[ch.idx],
                    ch.lr,
                    0.0,
                );
                r2_exp += w * r2;
                w_open += w;
            }
        }
        if w_open > 1.0e-6 {
            r2_exp / w_open
        } else {
            r2_exp
        }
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

/// Project the open-channel amplitudes onto LSJ states of orbital momentum L.
fn ls_weights(
    l: usize,
    f: f64,
    i: f64,
    channels: &[FjOpenChannel],
    amps: &[f64],
) -> Vec<((usize, f64), f64)> {
    let (fj, ls, u) = u_ls_to_fj_matrix(l, i, f);
    ls.into_iter()
        .enumerate()
        .map(|(column, term)| {
            let mut projection = 0.0;
            for channel in channels.iter().filter(|channel| channel.lr == l) {
                if let Some(row) = fj.iter().position(|&(fc, jr)| {
                    (fc - channel.fc).abs() < 1e-6 && (jr - channel.jr).abs() < 1e-6
                }) {
                    projection += u[(row, column)] * amps[channel.idx];
                }
            }
            (term, projection * projection)
        })
        .collect()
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
    pub u_base: Mat<f64>,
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

fn apply_rotation(v: &mut Mat<f64>, i: usize, j: usize, theta: f64) {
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
    if (fa > 0.0 && fb > 0.0) || (fa < 0.0 && fb < 0.0) {
        return 0.5 * (a + b);
    }
    for _ in 0..90 {
        let m = 0.5 * (a + b);
        let fm = f(m);
        if fm == 0.0 || (b - a).abs() < tol {
            return m;
        }
        if (fa <= 0.0 && fm >= 0.0) || (fa >= 0.0 && fm <= 0.0) {
            b = m;
        } else {
            a = m;
            fa = fm;
        }
    }
    0.5 * (a + b)
}

impl FanoMqdtSpec {
    /// Import the open rows of a printed spin-first frame into the engine's orbital-first basis.
    /// Each row carries its own `l_r`, including when the model mixes different orbitals.
    fn rephase_spin_first_open_channels(mut self) -> Self {
        for ch in &self.open_channels {
            let phase = coupling_exchange_phase(0.5, ch.lr as f64, ch.jr);
            for col in 0..self.u_base.ncols() {
                self.u_base[(ch.idx, col)] *= phase;
            }
        }
        self
    }

    fn eval_f_u_nus_mus(&self, e_cm: f64) -> (Mat<f64>, Mat<f64>, Vec<f64>, Vec<f64>) {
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

        let mut f_mat = Mat::<f64>::zeros(nch, nch);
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
        f_mat.determinant(Par::Seq)
    }

    /// Construct a single resolved `HyperfineMqdtLevel` at a verified root `nr` (`det F(nr) = 0`).
    fn build_level_at_root(
        &self,
        species: &str,
        nr: f64,
        rad_cache: &mut RydbergRadialCache,
    ) -> Option<HyperfineMqdtLevel> {
        let nch = self.thresholds_cm.len();
        let e_cm = self.e_ref_cm - self.r_mu_cm / (nr * nr);
        // Ensure bound below all thresholds
        if self.thresholds_cm.iter().any(|&t| e_cm >= t - 1.0e-7) {
            return None;
        }
        let (f_mat, u_mat, nus, mus) = self.eval_f_u_nus_mus(e_cm);
        let (sv, _, v_svd) = crate::linalg::thin_svd(&f_mat)?;
        let min_idx = sv
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(idx, _)| idx)
            .unwrap_or(nch - 1);
        let at = v_svd.col(min_idx);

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

        let open_frac: f64 = self.open_channels.iter().map(|ch| amps[ch.idx] * amps[ch.idx]).sum();

        // Determine dominant orbital angular momentum `l` across open channels
        // (essential for mixed-l models such as 171Yb p-f F=3/2 and F=5/2).
        let mut l_weights: BTreeMap<usize, f64> = BTreeMap::new();
        for ch in &self.open_channels {
            *l_weights.entry(ch.lr).or_insert(0.0) += amps[ch.idx] * amps[ch.idx];
        }
        let dom_l = l_weights
            .iter()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(&l_val, _)| l_val)
            .unwrap_or(self.l);

        // Project onto close-coupling LS channels A_alpha_bar = sum_i U_base[i, a] * A_i,
        // or via exact LS -> FJ matrix when the model uses jj-coupled close channels (e.g. L >= 4).
        let (singlet_f, triplet_f) =
            if self.singlet_alpha_indices.is_empty() && self.triplet_alpha_indices.is_empty() {
                let mut sf = 0.0;
                let mut tf = 0.0;
                for &lr_val in l_weights.keys() {
                    for ((spin, _), weight) in
                        ls_weights(lr_val, self.f, self.i_nuc, &self.open_channels, &amps)
                    {
                        if spin == 0 {
                            sf += weight;
                        } else {
                            tf += weight;
                        }
                    }
                }
                (sf, tf)
            } else {
                let mut sf = 0.0;
                for &a in &self.singlet_alpha_indices {
                    let mut proj = 0.0;
                    for (i, &amp_i) in amps.iter().enumerate().take(nch) {
                        proj += self.u_base[(i, a)] * amp_i;
                    }
                    sf += proj * proj;
                }
                let mut tf = 0.0;
                for &a in &self.triplet_alpha_indices {
                    let mut proj = 0.0;
                    for (i, &amp_i) in amps.iter().enumerate().take(nch) {
                        proj += self.u_base[(i, a)] * amp_i;
                    }
                    tf += proj * proj;
                }
                (sf, tf)
            };

        // Exact FJ paramagnetic Lande g_F with Numerov radial overlaps across thresholds (Eq. A19).
        // Magnetic dipole operator mu = g_s J_c + l_r + g_s s_r is strictly diagonal in l_r.
        let mut gf = 0.0;
        for (ii, ch1) in self.open_channels.iter().enumerate() {
            let a1 = amps[ch1.idx];
            if a1.abs() < 1.0e-10 {
                continue;
            }
            for (jj, ch2) in self.open_channels.iter().enumerate().skip(ii) {
                if ch1.lr != ch2.lr {
                    continue;
                }
                let a2 = amps[ch2.idx];
                if a2.abs() < 1.0e-10 {
                    continue;
                }
                let gm = g_f_matrix_elem_fj(
                    self.i_nuc, 0.5, ch1.lr, ch1.fc, ch1.jr, ch2.fc, ch2.jr, self.f,
                );
                if gm.abs() < 1.0e-12 {
                    continue;
                }
                let ov = if (nus[ch1.idx] - nus[ch2.idx]).abs() < 1.0e-7 {
                    1.0
                } else {
                    rad_cache.radial_rk(nus[ch1.idx], ch1.lr, nus[ch2.idx], ch2.lr, 0)
                };
                let mult = if ii == jj { 1.0 } else { 2.0 };
                gf += mult * a1 * a2 * ov * gm;
            }
        }

        Some(HyperfineMqdtLevel {
            methods: vec![Method::HyperfineMqdt],
            species: species.to_string(),
            l: dom_l,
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
        })
    }

    /// Solve all bound states with `nu_ref in [nu_min, nu_max]` (`E = E_ref - R_mu / nu_ref^2`).
    ///
    /// Uses an adaptive cluster stencil for high-`L` (`L >= 4`) models (resolving sub-MHz
    /// `G`/`H` fine and hyperfine doublets with `Delta nu ~ 1e-4 .. 1e-6`) and local-extremum
    /// subdivision for `L <= 3` (resolving tight `p-f` avoided crossings).
    pub fn solve_range(
        &self,
        species: &str,
        nu_min: f64,
        nu_max: f64,
        step: f64,
    ) -> Vec<HyperfineMqdtLevel> {
        let mut grid_nu: Vec<f64> = Vec::new();
        if self.l >= 4 {
            // Non-penetrating high-L roots cluster tightly near integer - mu_alpha for each open
            // threshold. Place fine stencils around each predicted cluster plus a sparse background.
            let n_bg = ((nu_max - nu_min) / 0.025).ceil().max(2.0) as usize;
            let h_bg = (nu_max - nu_min) / (n_bg as f64);
            for k in 0..=n_bg {
                grid_nu.push(nu_min + h_bg * (k as f64));
            }
            let mut open_thresholds: Vec<f64> =
                self.open_channels.iter().map(|ch| self.thresholds_cm[ch.idx]).collect();
            open_thresholds.sort_by(|a, b| a.total_cmp(b));
            open_thresholds.dedup_by(|a, b| (*a - *b).abs() < 1.0e-7);

            let nu_mid = 0.5 * (nu_min + nu_max).max(4.0);
            let eps_mid = 1.0 / (nu_mid * nu_mid);
            let open_mus_mid: Vec<f64> = self
                .open_channels
                .iter()
                .map(|ch| eval_poly(&self.mu_polys[ch.idx], eps_mid))
                .collect();
            let mu_mid_center =
                open_mus_mid.iter().sum::<f64>() / (open_mus_mid.len().max(1) as f64);

            for &th in &open_thresholds {
                let e_lo = self.e_ref_cm - self.r_mu_cm / (nu_min * nu_min);
                let e_hi = self.e_ref_cm - self.r_mu_cm / (nu_max * nu_max);
                if e_lo >= th - 1.0e-6 {
                    continue;
                }
                let nuch_lo = (self.r_mu_cm / (th - e_lo).max(1.0e-6)).sqrt();
                let nuch_hi = if e_hi < th - 1.0e-6 {
                    (self.r_mu_cm / (th - e_hi)).sqrt()
                } else {
                    nu_max + 2.0
                };
                let k_lo = (nuch_lo + mu_mid_center - 0.5).floor().max(self.l as f64 + 1.0) as i64;
                let k_hi = (nuch_hi + mu_mid_center + 0.5).ceil() as i64;
                for k_int in k_lo..=k_hi {
                    let eps_k = 1.0 / ((k_int as f64) * (k_int as f64));
                    let mus_k: Vec<f64> = self
                        .open_channels
                        .iter()
                        .map(|ch| eval_poly(&self.mu_polys[ch.idx], eps_k))
                        .collect();
                    let mu_min = mus_k.iter().copied().fold(f64::INFINITY, f64::min);
                    let mu_max = mus_k.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let mu_center = 0.5 * (mu_min + mu_max);
                    let half_win = if self.l >= 5 {
                        (0.5 * (mu_max - mu_min) + 4.0e-5).max(5.0e-5)
                    } else {
                        (0.5 * (mu_max - mu_min) + 0.0020).max(0.0025)
                    };
                    let fine_h = if self.l >= 5 { 4.0e-7 } else { 4.0e-5 };
                    let n_half = (half_win / fine_h).ceil() as i32;

                    let nuch_c = (k_int as f64) - mu_center;
                    if nuch_c <= 1.0 {
                        continue;
                    }
                    let e_c = th - self.r_mu_cm / (nuch_c * nuch_c);
                    if e_c >= self.e_ref_cm - 1.0e-7 {
                        continue;
                    }
                    let nu_c = (self.r_mu_cm / (self.e_ref_cm - e_c)).sqrt();
                    if nu_c + half_win < nu_min || nu_c - half_win > nu_max {
                        continue;
                    }
                    for j in -n_half..=n_half {
                        let nv = nu_c + (j as f64) * fine_h;
                        if nv >= nu_min && nv <= nu_max {
                            grid_nu.push(nv);
                        }
                    }
                }
            }
            grid_nu.sort_by(|a, b| a.total_cmp(b));
            grid_nu.dedup_by(|a, b| (*a - *b).abs() < 1.0e-9);
        } else {
            let n_grid = ((nu_max - nu_min) / step).ceil().max(2.0) as usize;
            let h = (nu_max - nu_min) / (n_grid as f64);
            grid_nu.reserve(n_grid + 1);
            for k in 0..=n_grid {
                grid_nu.push(nu_min + h * (k as f64));
            }
        }

        let dets: Vec<f64> = grid_nu.iter().map(|&nv| self.det_f(nv)).collect();
        let dup_tol = if self.l >= 4 { 5.0e-7 } else { 5.0e-5 };
        let brent_tol = if self.l >= 4 { 1.0e-13 } else { 1.0e-12 };
        let mut root_nus: Vec<f64> = Vec::new();

        for k in 0..grid_nu.len().saturating_sub(1) {
            let d0 = dets[k];
            let d1 = dets[k + 1];
            if !d0.is_finite() || !d1.is_finite() {
                continue;
            }
            if (d0 <= 0.0 && d1 >= 0.0) || (d0 >= 0.0 && d1 <= 0.0) {
                let nr = brentq(|nv| self.det_f(nv), grid_nu[k], grid_nu[k + 1], brent_tol);
                if self.det_f(nr).abs() <= 1.0e-4 {
                    root_nus.push(nr);
                }
            } else if self.l <= 3
                && k > 0
                && dets[k - 1].is_finite()
                && d0.abs() < dets[k - 1].abs()
                && d0.abs() < d1.abs()
                && dets[k - 1].signum() == d0.signum()
                && d0.abs() < 0.05
            {
                // Possible unresolved tight double sign change (e.g. near a p-f avoided crossing).
                let a = grid_nu[k - 1];
                let b = grid_nu[k + 1];
                let n_sub = 24usize;
                let hs = (b - a) / (n_sub as f64);
                let mut prev_x = a;
                let mut prev_d = dets[k - 1];
                for s in 1..=n_sub {
                    let x = a + hs * (s as f64);
                    let d = self.det_f(x);
                    if prev_d.is_finite()
                        && d.is_finite()
                        && ((prev_d <= 0.0 && d >= 0.0) || (prev_d >= 0.0 && d <= 0.0))
                    {
                        let nr = brentq(|nv| self.det_f(nv), prev_x, x, brent_tol);
                        if self.det_f(nr).abs() <= 1.0e-4 {
                            root_nus.push(nr);
                        }
                    }
                    prev_x = x;
                    prev_d = d;
                }
            }
        }

        root_nus.sort_by(|a, b| a.total_cmp(b));
        let mut levels: Vec<HyperfineMqdtLevel> = Vec::new();
        let mut rad_cache = RydbergRadialCache::new(0.0, 1.0);
        for nr in root_nus {
            if levels.last().is_some_and(|lv| (nr - lv.nu).abs() < dup_tol) {
                continue;
            }
            if let Some(lv) = self.build_level_at_root(species, nr, &mut rad_cache) {
                levels.push(lv);
            }
        }
        levels
    }
}

/// Complete nuclear-spin `FJ` MQDT solver for odd divalent isotopes (`171Yb`, `173Yb`, `87Sr`).
#[derive(Debug, Clone)]
pub struct HyperfineMqdtAtom {
    pub data: AtomData,
    /// Signed ionic-core magnetic dipole hyperfine constant `A_core` in GHz
    /// (`+12.6428121185 GHz` for `171Yb+`, `-3.49724007985 GHz` for `173Yb+`,
    /// `-1.000473673 GHz` for `87Sr+`).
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
    /// True when this atom is specifically `171Yb` (`Z = 70, I = 1/2`) with Peper/Kuroda
    /// explicit closed-channel and `p-f` mixed tables.
    #[inline]
    pub(crate) fn is_yb171(&self) -> bool {
        self.data.atomic_number() == 70 && (self.data.nuclear_spin_i.value - 0.5).abs() < 1.0e-6
    }

    /// Construct a nuclear-spin `FJ` MQDT solver for an odd divalent isotope (`171Yb`, `173Yb`, or `87Sr`).
    pub fn new(data: AtomData) -> Result<Self> {
        let a_core_ghz = match data.atomic_number() {
            70 if (data.nuclear_spin_i.value - 0.5).abs() < 1.0e-6 => 12.642_812_118_5,
            // Munch et al., PRA 35, 4147 (1987): Delta nu(6s 2S1/2, Fc=2..3) = 10.49172023955(9) GHz,
            // inverted ordering (Fc=3 below Fc=2) because mu_I(173Yb) = -0.67989 mu_N < 0.
            70 if (data.nuclear_spin_i.value - 2.5).abs() < 1.0e-6 => -3.497_240_079_85,
            38 if (data.nuclear_spin_i.value - 4.5).abs() < 1.0e-6 => -1.000_473_673,
            _ => bail!(
                "nuclear-spin FJ MQDT is implemented for 171Yb (I=1/2), 173Yb (I=5/2), and 87Sr (I=9/2); got {} (I={})",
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
        let is_yb171 = data.atomic_number() == 70 && (i_nuc - 0.5).abs() < 1.0e-6;
        let i_cog = if is_yb171 { 50_443.112_033_25 } else { data.ip_cm.value };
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
            70 if self.is_yb171() => self.build_yb171_model(l, f),
            70 => self.build_yb173_model(l, f),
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
            // Peper 2025 Table S6 (PRX 15, 011009): 171Yb |nu, L=0, F=1/2> (7 channels;
            // primary experimental source for n=50..80 S states, 1.6 MHz median vs Tab. S25)
            (0, 1) => {
                let (_, _, u2) = u_ls_to_fj_matrix(0, 0.5, 0.5);
                let mut u = Mat::<f64>::identity(7, 7);
                u[(0, 0)] = u2[(0, 0)];
                u[(0, 6)] = u2[(0, 1)];
                u[(6, 0)] = u2[(1, 0)];
                u[(6, 6)] = u2[(1, 1)];
                u[(2, 2)] = (2.0_f64 / 3.0).sqrt();
                u[(2, 4)] = -(1.0_f64 / 3.0).sqrt();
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
                        vec![0.357491394, 0.163628397],
                        vec![0.203904259],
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
            // Peper 2025 Table S6 / App. E1: 171Yb |nu, L=0, F=3/2> (single channel 3S1)
            (0, 3) => Ok(FanoMqdtSpec {
                l: 0,
                f: 1.5,
                i_nuc: 0.5,
                r_mu_cm: rmu,
                e_ref_cm: e_ref,
                thresholds_cm: vec![i1],
                u_base: Mat::<f64>::identity(1, 1),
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
            // Kuroda 2025 Table S10: 171Yb |nu, l=1, F=1/2> (8 channels)
            (1, 1) => {
                let mut u = Mat::<f64>::identity(8, 8);
                u[(0, 0)] = -(2.0_f64 / 3.0).sqrt();
                u[(0, 1)] = -(1.0_f64 / 3.0).sqrt();
                u[(0, 6)] = 0.0;
                u[(1, 0)] = 1.0 / (2.0 * 3.0_f64.sqrt());
                u[(1, 1)] = -(1.0_f64 / 6.0).sqrt();
                u[(1, 6)] = 3.0_f64.sqrt() / 2.0;
                u[(6, 0)] = -0.5;
                u[(6, 1)] = 1.0 / 2.0_f64.sqrt();
                u[(6, 6)] = 0.5;
                let spec = FanoMqdtSpec {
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
                        vec![0.922046003, 2.17932092],
                        vec![0.981076381, -4.48995034],
                        vec![0.229019212],
                        vec![0.205999445],
                        vec![0.19352756],
                        vec![0.181271472],
                        vec![0.953288122, -0.0298396847],
                        vec![0.198451139],
                    ],
                    rotations: vec![
                        (0, 1, vec![-0.100292816, 149.140925, -13487.7692]),
                        (1, 6, vec![-0.0016592076]),
                        (0, 2, vec![-0.0727917308]),
                        (0, 3, vec![-0.0669120237]),
                        (0, 4, vec![-0.0221321759]),
                        (0, 5, vec![-0.107302569]),
                        (1, 2, vec![0.0396527798]),
                        (1, 3, vec![0.0596597186]),
                        (1, 4, vec![0.0861416497]),
                        (1, 5, vec![0.0565415641]),
                        (6, 7, vec![0.163175562]),
                    ],
                    singlet_alpha_indices: vec![0],
                    triplet_alpha_indices: vec![1, 6],
                };
                Ok(spec.rephase_spin_first_open_channels())
            }
            // Kuroda 2025 Table S14: unified odd-parity p-f mixed F=3/2 (11 channels: 3 P + 1 F + 7 5d)
            // Note: Table S14 header prints typo "11 (Fc=0)" while threshold I_11 = 50443.217463 (Fc=1).
            (1 | 3, 3) => {
                let mut u = Mat::<f64>::identity(11, 11);
                // Block on open P channels (0: Fc=1 p3/2, 1: Fc=1 p1/2, 6: Fc=0 p3/2)
                // -> (0: 1P1, 1: 3P1, 6: 3P2)
                u[(0, 0)] = 0.5 * (5.0_f64 / 3.0).sqrt();
                u[(0, 1)] = 0.5 * (5.0_f64 / 6.0).sqrt();
                u[(0, 6)] = -0.5 * (3.0_f64 / 2.0).sqrt();
                u[(1, 0)] = -1.0 / 3.0_f64.sqrt();
                u[(1, 1)] = (2.0_f64 / 3.0).sqrt();
                u[(1, 6)] = 0.0;
                u[(6, 0)] = 0.5;
                u[(6, 1)] = 1.0 / (2.0 * 2.0_f64.sqrt());
                u[(6, 6)] = 0.5 * (5.0_f64 / 2.0).sqrt();
                // Channel 10: 6snf 3F2 (Fc=1, f5/2) with printed phase U_{11,11} = -1
                u[(10, 10)] = -1.0;

                let spec = FanoMqdtSpec {
                    l: 1,
                    f: 1.5,
                    i_nuc: 0.5,
                    r_mu_cm: rmu,
                    e_ref_cm: e_ref,
                    thresholds_cm: vec![
                        i1, i1, 83967.7, 83967.7, 83967.7, 83967.7, i0, 83967.7, 83967.7, 83967.7,
                        i1,
                    ],
                    u_base: u,
                    open_channels: vec![
                        FjOpenChannel { idx: 0, fc: 1.0, lr: 1, jr: 1.5 },
                        FjOpenChannel { idx: 1, fc: 1.0, lr: 1, jr: 0.5 },
                        FjOpenChannel { idx: 6, fc: 0.0, lr: 1, jr: 1.5 },
                        FjOpenChannel { idx: 10, fc: 1.0, lr: 3, jr: 2.5 },
                    ],
                    mu_polys: vec![
                        vec![0.922046003, 2.17932092],
                        vec![0.981076381, -4.48995034],
                        vec![0.229019212],
                        vec![0.205999445],
                        vec![0.19352756],
                        vec![0.181271472],
                        vec![0.926908753, -4.6228148, 453.565911],
                        vec![0.223859222],
                        vec![0.240057861],
                        vec![0.184824687],
                        vec![0.0718810048, -1.08216233, -38.2507093],
                    ],
                    rotations: vec![
                        (0, 1, vec![-0.100292816, 149.140925, -13487.7692]),
                        (0, 2, vec![-0.0727917308]),
                        (0, 3, vec![-0.0669120237]),
                        (0, 4, vec![-0.0221321759]),
                        (0, 5, vec![-0.107302569]),
                        (1, 2, vec![0.0396527798]),
                        (1, 3, vec![0.0596597186]),
                        (1, 4, vec![0.0861416497]),
                        (1, 5, vec![0.0565415641]),
                        (6, 7, vec![0.0657620037]),
                        (6, 8, vec![0.0215995148]),
                        (6, 9, vec![-0.028252844]),
                        // Core-quadrupole Delta l = 2 mixing: 6snp 3P2 <-> 6snf 3F2
                        (6, 10, vec![0.0184267375]),
                    ],
                    singlet_alpha_indices: vec![0],
                    triplet_alpha_indices: vec![1, 6, 10],
                };
                Ok(spec.rephase_spin_first_open_channels())
            }
            // Kuroda 2025 Table S15: unified odd-parity p-f mixed F=5/2 (12 channels: 3 F + 1 P + 8 5d)
            (1 | 3, 5) => {
                let mut u = Mat::<f64>::identity(12, 12);
                // Open F channels (0: Fc=1 f7/2, 1: Fc=1 f5/2, 11: Fc=0 f5/2)
                // -> (0: 1F3, 1: 3F3, 11: 3F2)
                u[(0, 0)] = -2.0 / 7.0_f64.sqrt();
                u[(0, 1)] = -(3.0_f64 / 7.0).sqrt();
                u[(0, 11)] = 0.0;
                u[(1, 0)] = 0.5 * (5.0_f64 / 7.0).sqrt();
                u[(1, 1)] = -(5.0_f64 / 21.0).sqrt();
                u[(1, 11)] = 0.5 * (7.0_f64 / 3.0).sqrt();
                u[(11, 0)] = -0.5;
                u[(11, 1)] = 1.0 / 3.0_f64.sqrt();
                u[(11, 11)] = (5.0_f64 / 12.0).sqrt();
                // Channel 7: 6snp 3P2 (Fc=1, p3/2) has U_{8,8} = +1 (already 1 from identity)

                let spec = FanoMqdtSpec {
                    l: 3,
                    f: 2.5,
                    i_nuc: 0.5,
                    r_mu_cm: rmu,
                    e_ref_cm: e_ref,
                    thresholds_cm: vec![
                        i1, i1, 83967.7, 83967.7, 83967.7, 83967.7, 83967.7, i1, 83967.7, 83967.7,
                        83967.7, i0,
                    ],
                    u_base: u,
                    open_channels: vec![
                        FjOpenChannel { idx: 0, fc: 1.0, lr: 3, jr: 3.5 },
                        FjOpenChannel { idx: 1, fc: 1.0, lr: 3, jr: 2.5 },
                        FjOpenChannel { idx: 7, fc: 1.0, lr: 1, jr: 1.5 },
                        FjOpenChannel { idx: 11, fc: 0.0, lr: 3, jr: 2.5 },
                    ],
                    mu_polys: vec![
                        vec![0.27707535, -13.2829133],
                        vec![0.0719827367, -0.741492064],
                        vec![0.250829254],
                        vec![0.227042016],
                        vec![0.17576256],
                        vec![0.19654694],
                        vec![0.214351625],
                        vec![0.926908753, -4.6228148, 453.565911],
                        vec![0.223859222],
                        vec![0.240057861],
                        vec![0.184824687],
                        vec![0.0718810048, -1.08216233, -38.2507093],
                    ],
                    rotations: vec![
                        (0, 1, vec![-0.0208481417, 0.239045493]),
                        (0, 2, vec![-0.0593782568]),
                        (0, 3, vec![-0.0755947274]),
                        (0, 4, vec![0.122678758]),
                        (0, 5, vec![-0.0400418576]),
                        (0, 6, vec![0.0646373252]),
                        (1, 2, vec![-0.0684538786]),
                        (1, 3, vec![0.0352130279]),
                        (1, 4, vec![-0.0326572035]),
                        (1, 5, vec![-0.050215299]),
                        (1, 6, vec![0.0453892695]),
                        (7, 8, vec![0.0657620037]),
                        (7, 9, vec![0.0215995148]),
                        (7, 10, vec![-0.028252844]),
                        // Core-quadrupole Delta l = 2 mixing: 6snp 3P2 (ch 8) <-> 6snf 3F2 (ch 12)
                        (7, 11, vec![0.0184267375]),
                    ],
                    singlet_alpha_indices: vec![0],
                    triplet_alpha_indices: vec![1, 7, 11],
                };
                Ok(spec.rephase_spin_first_open_channels())
            }
            // Kuroda 2025 Table S12 / Peper App. E3: 171Yb |nu, L=2, F=1/2> (pure 3D1)
            (2, 1) => Ok(FanoMqdtSpec {
                l: 2,
                f: 0.5,
                i_nuc: 0.5,
                r_mu_cm: rmu,
                e_ref_cm: e_ref,
                thresholds_cm: vec![i1],
                u_base: Mat::<f64>::identity(1, 1),
                open_channels: vec![FjOpenChannel { idx: 0, fc: 1.0, lr: 2, jr: 1.5 }],
                mu_polys: vec![vec![0.75334159, -1.80187083, 986.918851]],
                rotations: vec![],
                singlet_alpha_indices: vec![],
                triplet_alpha_indices: vec![0],
            }),
            // Kuroda 2025 Table S12: 171Yb |nu, L=2, F=3/2> (6 channels)
            (2, 3) => {
                let mut u = Mat::<f64>::identity(6, 6);
                u[(0, 0)] = -(3.0_f64 / 5.0).sqrt();
                u[(0, 1)] = -(2.0_f64 / 5.0).sqrt();
                u[(0, 5)] = 0.0;
                u[(1, 0)] = 0.5 * (3.0_f64 / 5.0).sqrt();
                u[(1, 1)] = -3.0 / (2.0 * 10.0_f64.sqrt());
                u[(1, 5)] = 0.5 * (5.0_f64 / 2.0).sqrt();
                u[(5, 0)] = -0.5;
                u[(5, 1)] = 0.5 * (3.0_f64 / 2.0).sqrt();
                u[(5, 5)] = 0.5 * (3.0_f64 / 2.0).sqrt();
                let spec = FanoMqdtSpec {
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
                        vec![0.730541589, -0.0967938662],
                        vec![0.751542685, 0.00038836127],
                        vec![0.195864083],
                        vec![0.235944408],
                        vec![0.147483609],
                        vec![0.75334159, -1.80187083, 986.918851],
                    ],
                    rotations: vec![
                        (0, 1, vec![0.220048245, -14.9486]),
                        (0, 2, vec![0.00427599]),
                        (0, 3, vec![0.0381563093]),
                        (1, 3, vec![-0.00700797918]),
                        (0, 4, vec![0.109380331]),
                        (1, 4, vec![0.0635544456]),
                    ],
                    singlet_alpha_indices: vec![0],
                    triplet_alpha_indices: vec![1, 5],
                };
                Ok(spec.rephase_spin_first_open_channels())
            }
            // Kuroda 2025 Table S13: 171Yb |nu, L=2, F=5/2> (6 channels)
            (2, 5) => {
                let mut u = Mat::<f64>::identity(6, 6);
                u[(0, 0)] = 0.5 * (7.0_f64 / 5.0).sqrt();
                u[(0, 1)] = (7.0_f64 / 30.0).sqrt();
                u[(0, 5)] = -0.5 * (5.0_f64 / 3.0).sqrt();
                u[(1, 0)] = -(2.0_f64 / 5.0).sqrt();
                u[(1, 1)] = (3.0_f64 / 5.0).sqrt();
                u[(1, 5)] = 0.0;
                u[(5, 0)] = 0.5;
                u[(5, 1)] = (1.0_f64 / 6.0).sqrt();
                u[(5, 5)] = 0.5 * (7.0_f64 / 3.0).sqrt();
                let spec = FanoMqdtSpec {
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
                        vec![0.730541589, -0.0967938662],
                        vec![0.751542685, 0.00038836127],
                        vec![0.195864083],
                        vec![0.235944408],
                        vec![0.147483609],
                        vec![0.72865616, 0.793185994, -523.858959],
                    ],
                    rotations: vec![
                        (0, 1, vec![0.220048245, -14.9486]),
                        (0, 2, vec![0.00427599]),
                        (0, 3, vec![0.0381563093]),
                        (1, 3, vec![-0.00700797918]),
                        (0, 4, vec![0.109380331]),
                        (1, 4, vec![0.0635544456]),
                    ],
                    singlet_alpha_indices: vec![0],
                    triplet_alpha_indices: vec![1, 5],
                };
                Ok(spec.rephase_spin_first_open_channels())
            }
            // Kuroda 2025 Table S13 / Peper App. E3: 171Yb |nu, L=2, F=7/2> (pure 3D3)
            (2, 7) => Ok(FanoMqdtSpec {
                l: 2,
                f: 3.5,
                i_nuc: 0.5,
                r_mu_cm: rmu,
                e_ref_cm: e_ref,
                thresholds_cm: vec![i1],
                u_base: Mat::<f64>::identity(1, 1),
                open_channels: vec![FjOpenChannel { idx: 0, fc: 1.0, lr: 2, jr: 2.5 }],
                mu_polys: vec![vec![0.72865616, 0.793185994, -523.858959]],
                rotations: vec![],
                singlet_alpha_indices: vec![],
                triplet_alpha_indices: vec![0],
            }),
            // Kuroda 2025 Table S11: 171Yb |nu, l=3, F=7/2> (8 channels)
            // Fixes published typesetting typo U_{2,2} = sqrt(2/7) -> 2/sqrt(7) = sqrt(4/7) for exact unitarity.
            (3, 7) => {
                let mut u = Mat::<f64>::identity(8, 8);
                u[(0, 0)] = 3.0 / (2.0 * 7.0_f64.sqrt());
                u[(0, 1)] = (3.0 * 3.0_f64.sqrt()) / (4.0 * 7.0_f64.sqrt());
                u[(0, 7)] = -7.0_f64.sqrt() / 4.0;
                u[(1, 0)] = -(3.0_f64 / 7.0).sqrt();
                u[(1, 1)] = 2.0 / 7.0_f64.sqrt();
                u[(1, 7)] = 0.0;
                u[(7, 0)] = 0.5;
                u[(7, 1)] = 3.0_f64.sqrt() / 4.0;
                u[(7, 7)] = 0.75;
                let spec = FanoMqdtSpec {
                    l: 3,
                    f: 3.5,
                    i_nuc: 0.5,
                    r_mu_cm: rmu,
                    e_ref_cm: e_ref,
                    thresholds_cm: vec![i1, i1, 83967.7, 83967.7, 83967.7, 83967.7, 83967.7, i0],
                    u_base: u,
                    open_channels: vec![
                        FjOpenChannel { idx: 0, fc: 1.0, lr: 3, jr: 3.5 },
                        FjOpenChannel { idx: 1, fc: 1.0, lr: 3, jr: 2.5 },
                        FjOpenChannel { idx: 7, fc: 0.0, lr: 3, jr: 3.5 },
                    ],
                    mu_polys: vec![
                        vec![0.27707535, -13.2829133],
                        vec![0.0719827367, -0.741492064],
                        vec![0.250829254],
                        vec![0.227042016],
                        vec![0.17576256],
                        vec![0.19654694],
                        vec![0.214351625],
                        vec![0.0834066138, -1.11349283, -1539.63739],
                    ],
                    rotations: vec![
                        (0, 1, vec![-0.0208481417, 0.239045493]),
                        (0, 2, vec![-0.0593782568]),
                        (0, 3, vec![-0.0755947274]),
                        (0, 4, vec![0.122678758]),
                        (0, 5, vec![-0.0400418576]),
                        (0, 6, vec![0.0646373252]),
                        (1, 2, vec![-0.0684538786]),
                        (1, 3, vec![0.0352130279]),
                        (1, 4, vec![-0.0326572035]),
                        (1, 5, vec![-0.050215299]),
                        (1, 6, vec![0.0453892695]),
                    ],
                    singlet_alpha_indices: vec![0],
                    triplet_alpha_indices: vec![1, 7],
                };
                Ok(spec.rephase_spin_first_open_channels())
            }
            // Kuroda 2025 Table S11: 171Yb |nu, l=3, F=9/2> (pure 3F4 converging to I_Fc1)
            (3, 9) => Ok(FanoMqdtSpec {
                l: 3,
                f: 4.5,
                i_nuc: 0.5,
                r_mu_cm: rmu,
                e_ref_cm: e_ref,
                thresholds_cm: vec![i1],
                u_base: Mat::<f64>::identity(1, 1),
                open_channels: vec![FjOpenChannel { idx: 0, fc: 1.0, lr: 3, jr: 3.5 }],
                mu_polys: vec![vec![0.0834066138, -1.11349283, -1539.63739]],
                rotations: vec![],
                singlet_alpha_indices: vec![],
                triplet_alpha_indices: vec![0],
            }),
            // Kuroda 2025 Table S16: 171Yb |nu, l=4, F=5/2> (pure 6sng 3G3)
            (4, 5) => Ok(FanoMqdtSpec {
                l: 4,
                f: 2.5,
                i_nuc: 0.5,
                r_mu_cm: rmu,
                e_ref_cm: e_ref,
                thresholds_cm: vec![i1],
                u_base: Mat::<f64>::identity(1, 1),
                open_channels: vec![FjOpenChannel { idx: 0, fc: 1.0, lr: 4, jr: 3.5 }],
                mu_polys: vec![vec![0.02611627, -0.13079392]],
                rotations: vec![],
                singlet_alpha_indices: vec![],
                triplet_alpha_indices: vec![0],
            }),
            // Kuroda 2025 Table S17: 171Yb |nu, l=4, F=7/2> (3-channel jj -> FJ: +G4, -G4, 3G3)
            // Fixes published copy-paste typo in Tab. S17: -G4 mu_0 = 0.02547095 (matches Tab. S18,
            // removing 7.8 MHz error on Tab. S39 levels).
            (4, 7) => {
                let mut u = Mat::<f64>::zeros(3, 3);
                u[(0, 0)] = -1.0;
                u[(1, 1)] = -7.0_f64.sqrt() / 4.0;
                u[(1, 2)] = 0.75;
                u[(2, 1)] = 0.75;
                u[(2, 2)] = 7.0_f64.sqrt() / 4.0;
                Ok(FanoMqdtSpec {
                    l: 4,
                    f: 3.5,
                    i_nuc: 0.5,
                    r_mu_cm: rmu,
                    e_ref_cm: e_ref,
                    thresholds_cm: vec![i1, i1, i0],
                    u_base: u,
                    open_channels: vec![
                        FjOpenChannel { idx: 0, fc: 1.0, lr: 4, jr: 4.5 },
                        FjOpenChannel { idx: 1, fc: 1.0, lr: 4, jr: 3.5 },
                        FjOpenChannel { idx: 2, fc: 0.0, lr: 4, jr: 3.5 },
                    ],
                    mu_polys: vec![
                        vec![0.02627822, -0.13288481],
                        vec![0.02547095, -0.11668088],
                        vec![0.02611627, -0.13079392],
                    ],
                    rotations: vec![(0, 1, vec![-0.08222676])],
                    singlet_alpha_indices: vec![],
                    triplet_alpha_indices: vec![],
                })
            }
            // Kuroda 2025 Table S18: 171Yb |nu, l=4, F=9/2> (3-channel jj -> FJ: +G4, -G4, 3G5)
            (4, 9) => {
                let mut u = Mat::<f64>::zeros(3, 3);
                u[(0, 0)] = (11.0_f64 / 20.0).sqrt();
                u[(0, 2)] = -(9.0_f64 / 20.0).sqrt();
                u[(1, 1)] = 1.0;
                u[(2, 0)] = (9.0_f64 / 20.0).sqrt();
                u[(2, 2)] = (11.0_f64 / 20.0).sqrt();
                Ok(FanoMqdtSpec {
                    l: 4,
                    f: 4.5,
                    i_nuc: 0.5,
                    r_mu_cm: rmu,
                    e_ref_cm: e_ref,
                    thresholds_cm: vec![i1, i1, i0],
                    u_base: u,
                    open_channels: vec![
                        FjOpenChannel { idx: 0, fc: 1.0, lr: 4, jr: 4.5 },
                        FjOpenChannel { idx: 1, fc: 1.0, lr: 4, jr: 3.5 },
                        FjOpenChannel { idx: 2, fc: 0.0, lr: 4, jr: 4.5 },
                    ],
                    mu_polys: vec![
                        vec![0.02627822, -0.13288481],
                        vec![0.02547095, -0.11668088],
                        vec![0.02536987, -0.2007948],
                    ],
                    rotations: vec![(0, 1, vec![-0.08222676])],
                    singlet_alpha_indices: vec![],
                    triplet_alpha_indices: vec![],
                })
            }
            // Kuroda 2025 Table S1 / S18: 171Yb |nu, l=4, F=11/2> (pure 6sng 3G5)
            (4, 11) => Ok(FanoMqdtSpec {
                l: 4,
                f: 5.5,
                i_nuc: 0.5,
                r_mu_cm: rmu,
                e_ref_cm: e_ref,
                thresholds_cm: vec![i1],
                u_base: Mat::<f64>::identity(1, 1),
                open_channels: vec![FjOpenChannel { idx: 0, fc: 1.0, lr: 4, jr: 4.5 }],
                mu_polys: vec![vec![0.02536987, -0.2007948]],
                rotations: vec![],
                singlet_alpha_indices: vec![],
                triplet_alpha_indices: vec![0],
            }),
            // Non-penetrating high-L (L >= 5: H, I, K, ...): jj -> FJ frame transformation
            // with Yb+ core-polarization defects + hydrogenic fine structure.
            (l_hi, _) if l_hi >= 5 => self.build_high_l_core_pol_model(l_hi, f),
            _ => bail!("unsupported 171Yb FJ manifold (L={l}, F={f})"),
        }
    }

    /// Build a non-penetrating high-`L` (`L >= 4`) `jj -> FJ` MQDT model using the species'
    /// ionic-core polarizabilities `(alpha_d, alpha_q)` and hydrogenic fine-structure splitting.
    fn build_high_l_core_pol_model(&self, l: usize, f: f64) -> Result<FanoMqdtSpec> {
        let i_nuc = self.data.nuclear_spin_i.value;
        let (fj_chans, jj_chans, u_mat) = u_jj_to_fj_matrix(l, i_nuc, f);
        if fj_chans.is_empty() {
            bail!("no allowed FJ channels for {} (L={l}, F={f})", self.data.species);
        }
        let ad = self.data.alpha_d_core_au.value;
        let aq = self.data.alpha_q_core_au.value;
        let base_poly = core_polarization_mu_poly(l, ad, aq);

        let mut thresholds_cm = Vec::with_capacity(fj_chans.len());
        let mut open_channels = Vec::with_capacity(fj_chans.len());
        for (idx, &(fc, jr)) in fj_chans.iter().enumerate() {
            let th = if fc > i_nuc { self.i_fc_plus_cm } else { self.i_fc_minus_cm };
            thresholds_cm.push(th);
            open_channels.push(FjOpenChannel { idx, fc, lr: l, jr });
        }

        let mut mu_polys = Vec::with_capacity(jj_chans.len());
        for &(jr, _j) in &jj_chans {
            let mut poly = base_poly.clone();
            poly[0] += hydrogenic_fs_mu_shift(jr);
            mu_polys.push(poly);
        }

        Ok(FanoMqdtSpec {
            l,
            f,
            i_nuc,
            r_mu_cm: self.data.r_mu_cm.value,
            e_ref_cm: self.i_fc_hi_cm,
            thresholds_cm,
            u_base: u_mat,
            open_channels,
            mu_polys,
            rotations: vec![],
            singlet_alpha_indices: vec![],
            triplet_alpha_indices: vec![],
        })
    }

    /// Build the nuclear-spin `FJ` MQDT model for fermionic `173Yb` (`I = 5/2`, inverted core
    /// hyperfine splitting `10.491720 GHz` with `F_c = 3` below `F_c = 2`), transferring the
    /// isotope-independent Peper 2025 / Kuroda 2025 short-range `174Yb` eigenchannel defects
    /// and singlet-triplet mixing angles via exact orthogonal `LS -> jj -> FJ` (`L <= 3`) and
    /// `jj -> FJ` (`L >= 4`) frame transformations.
    fn build_yb173_model(&self, l: usize, f: f64) -> Result<FanoMqdtSpec> {
        if l >= 5 {
            return self.build_high_l_core_pol_model(l, f);
        }
        let rmu = self.data.r_mu_cm.value;
        let i_nuc = self.data.nuclear_spin_i.value;

        // L = 4 (6sng): exact jj -> FJ frame transformation with Kuroda 2025 Table S8 / S16-S18 defects
        if l == 4 {
            let (fj_chans, jj_chans, mut u_mat) = u_jj_to_fj_matrix(4, i_nuc, f);
            if fj_chans.is_empty() {
                bail!("no allowed FJ channels for 173Yb (L=4, F={f})");
            }
            let mut thresholds_cm = Vec::with_capacity(fj_chans.len());
            let mut open_channels = Vec::with_capacity(fj_chans.len());
            for (idx, &(fc, jr)) in fj_chans.iter().enumerate() {
                let th = if fc > i_nuc { self.i_fc_plus_cm } else { self.i_fc_minus_cm };
                thresholds_cm.push(th);
                open_channels.push(FjOpenChannel { idx, fc, lr: 4, jr });
            }
            let mut mu_polys = Vec::with_capacity(jj_chans.len());
            let mut idx_g4_plus = None;
            let mut idx_g4_minus = None;
            for (c, &(jr, j)) in jj_chans.iter().enumerate() {
                let ji = j.round() as usize;
                let poly = match (ji, (2.0 * jr).round() as i32) {
                    (3, 7) => vec![0.02611627, -0.13079392], // 3G3
                    (4, 9) => {
                        idx_g4_plus = Some(c);
                        // Align (j_c, j_r) Condon-Shortley phase with Kuroda Table S8 (+G4 / -G4)
                        for r in 0..u_mat.nrows() {
                            u_mat[(r, c)] = -u_mat[(r, c)];
                        }
                        vec![0.02627822, -0.13288481]
                    }
                    (4, 7) => {
                        idx_g4_minus = Some(c);
                        vec![0.02547095, -0.11668088]
                    }
                    (5, 9) => vec![0.02536987, -0.2007948], // 3G5
                    _ => core_polarization_mu_poly(
                        4,
                        self.data.alpha_d_core_au.value,
                        self.data.alpha_q_core_au.value,
                    ),
                };
                mu_polys.push(poly);
            }
            let mut rotations = Vec::new();
            if let (Some(ip_g), Some(im_g)) = (idx_g4_plus, idx_g4_minus) {
                rotations.push((ip_g, im_g, vec![-0.08222676]));
            }
            return Ok(FanoMqdtSpec {
                l: 4,
                f,
                i_nuc,
                r_mu_cm: rmu,
                e_ref_cm: self.i_fc_hi_cm,
                thresholds_cm,
                u_base: u_mat,
                open_channels,
                mu_polys,
                rotations,
                singlet_alpha_indices: vec![],
                triplet_alpha_indices: vec![],
            });
        }

        // L = 0, 1, 2, 3 (S, P, D, F): exact LS -> jj -> FJ frame transformation
        let (fj_chans, ls_chans, u_mat) = u_ls_to_fj_matrix(l, i_nuc, f);
        if fj_chans.is_empty() {
            bail!("no allowed FJ channels for 173Yb (L={l}, F={f})");
        }

        // Peper 2025 (PRX 15, 011009) & Kuroda 2025 (arXiv:2507.11487) asymptotic Yb LS defects (mod 1)
        let yb_ls_mu_poly = |s: usize, j: f64| -> Vec<f64> {
            let ji = j.round() as usize;
            match (l, s, ji) {
                // 6sns 1S0 (Peper Tab. S1/S6) & 3S1 (Peper Tab. S6/App. E1)
                (0, 0, 0) => vec![0.355097325, 0.278368431],
                (0, 1, 1) => vec![0.438426851, 3.91762642, -10612.6828],
                // 6snp 1P1 / 3P0,1,2 (Peper Tab. S3 & Kuroda Tab. S10/S14)
                (1, 0, 1) => vec![0.92271098, 2.6036257],
                (1, 1, 0) => vec![0.953288122, -0.0298396847],
                (1, 1, 1) => vec![0.98208719, -5.4562725],
                (1, 1, 2) => vec![0.926908753, -4.6228148, 453.565911],
                // 6snd 1D2 / 3D1,2,3 (Kuroda Tab. S6/S12/S13)
                (2, 0, 2) => vec![0.729513646, -0.0377841183],
                (2, 1, 1) => vec![0.75334159, -1.80187083, 986.918851],
                (2, 1, 2) => vec![0.752292223, 0.104072325],
                (2, 1, 3) => vec![0.72865616, 0.793185994, -523.858959],
                // 6snf 1F3 / 3F2,3,4 (Kuroda Tab. S1/S7/S11)
                (3, 0, 3) => vec![0.276158949, -12.7258012],
                (3, 1, 2) => vec![0.0718252326, -1.00091963, -106.291066],
                (3, 1, 3) => vec![0.0715123712, -0.768462937],
                (3, 1, 4) => vec![0.0839027969, -2.91009023],
                _ => core_polarization_mu_poly(
                    l,
                    self.data.alpha_d_core_au.value,
                    self.data.alpha_q_core_au.value,
                ),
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
        let mut idx_singlet_l = None;
        let mut idx_triplet_l = None;
        for (idx, &(s, j)) in ls_chans.iter().enumerate() {
            mu_polys.push(yb_ls_mu_poly(s, j));
            if s == 0 {
                singlet_idx.push(idx);
                if (j - l as f64).abs() < 1.0e-6 {
                    idx_singlet_l = Some(idx);
                }
            } else {
                triplet_idx.push(idx);
                if (j - l as f64).abs() < 1.0e-6 {
                    idx_triplet_l = Some(idx);
                }
            }
        }

        // Preserve exact Peper/Kuroda spin-orbit singlet-triplet mixing angles for J = L (P1, D2, F3),
        // matching the relative column phase of `u_ls_to_jj` against Peper/Kuroda's positive top-row convention.
        let mut rotations = Vec::new();
        if let (Some(i0), Some(i1)) = (idx_singlet_l, idx_triplet_l) {
            let lf = l as f64;
            let s0 = u_ls_to_jj(0.0, 0.5, 0.5, lf, 0.5, lf + 0.5, lf, 0.0, lf);
            let s1 = u_ls_to_jj(0.0, 0.5, 0.5, lf, 0.5, lf + 0.5, lf, 1.0, lf);
            let phase_sgn = if s0 * s1 >= 0.0 { 1.0 } else { -1.0 };
            let raw_rot = match l {
                1 => Some(vec![-0.08410871, 120.37555, -9314.23]),
                2 => Some(vec![0.21157531, -15.3844]),
                3 => Some(vec![-0.0208481417, 0.239045493]),
                _ => None,
            };
            if let Some(poly) = raw_rot {
                let signed_poly: Vec<f64> = poly.into_iter().map(|c| phase_sgn * c).collect();
                rotations.push((i0, i1, signed_poly));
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
            rotations,
            singlet_alpha_indices: singlet_idx,
            triplet_alpha_indices: triplet_idx,
        })
    }

    fn build_sr87_model(&self, l: usize, f: f64) -> Result<FanoMqdtSpec> {
        if l >= 4 {
            return self.build_high_l_core_pol_model(l, f);
        }
        let rmu = self.data.r_mu_cm.value;
        let i_nuc = 4.5;
        let (fj_chans, ls_chans, u_mat) = u_ls_to_fj_matrix(l, i_nuc, f);
        if fj_chans.is_empty() {
            bail!("no allowed FJ channels for 87Sr (L={l}, F={f})");
        }

        // Asymptotic 88Sr LS quantum defects (Ding 2018 PRA 98, 042505 / Vaillant 2024 /
        // Hummel 2024 / ARC 3.0 5snf 1,3F_J) expressed mod 1 as mu(eps) = mu0 + mu2*eps + mu4*eps^2:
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
                // 5snf 1F3 (0.0909 - 2.44/nu^2 + 62/nu^4) & 3F2,3,4 (ARC 3.0 / Sansonetti-Nave)
                (3, 0, 3) => vec![0.0909, -2.44, 62.0],
                (3, 1, 2) => vec![0.120, -2.2, 100.0],
                (3, 1, 3) => vec![0.119, -2.0, 100.0],
                (3, 1, 4) => vec![0.120, -2.4, 120.0],
                _ => core_polarization_mu_poly(
                    l,
                    self.data.alpha_d_core_au.value,
                    self.data.alpha_q_core_au.value,
                ),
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
    ///
    /// For `171Yb` `p-f` mixed manifolds (`F = 3/2, 5/2`), solves the unified odd-parity model
    /// (Kuroda 2025 Tables S14-S15) and returns levels with dominant orbital angular momentum `l`,
    /// preserving the exact mixed `p` and `f` open-channel amplitudes on every returned level.
    pub fn series_nu(
        &self,
        l: usize,
        f: f64,
        nu_min: f64,
        nu_max: f64,
    ) -> Result<Vec<HyperfineMqdtLevel>> {
        let model = self.build_model(l, f)?;
        let f2 = (2.0 * f).round() as i32;
        let is_yb_pf = self.is_yb171() && (l == 1 || l == 3) && (f2 == 3 || f2 == 5);
        let step = if is_yb_pf {
            0.002
        } else if l >= 1 {
            0.004
        } else if nu_max > 80.0 {
            0.008
        } else {
            0.01
        };
        let all = model.solve_range(&self.data.species, nu_min, nu_max, step);
        if is_yb_pf {
            Ok(all.into_iter().filter(|lv| lv.l == l).collect())
        } else {
            Ok(all)
        }
    }

    /// Solve all odd-parity (`P` + `F` coupled) levels for total angular momentum `f` in one pass
    /// without duplicating `p-f` mixed roots (used internally by Stark, Forster, and pair solvers).
    pub fn series_odd_parity_nu(
        &self,
        f: f64,
        nu_min: f64,
        nu_max: f64,
    ) -> Result<Vec<HyperfineMqdtLevel>> {
        let f2 = (2.0 * f).round() as i32;
        if self.is_yb171() && (f2 == 3 || f2 == 5) {
            let model = self.build_yb171_model(1, f)?;
            return Ok(model.solve_range(&self.data.species, nu_min, nu_max, 0.002));
        }
        let mut out = Vec::new();
        for l in [1usize, 3usize] {
            if let Ok(mut lvs) = self.series_nu(l, f, nu_min, nu_max) {
                out.append(&mut lvs);
            }
        }
        Ok(out)
    }

    /// Resolve a state label in its FJ manifold. An LSJ label identifies a
    /// principal-n series member by position and dominant open LSJ character.
    pub fn level_resolved(&self, state: &StateSpec) -> Result<HyperfineMqdtLevel> {
        let f = state.f.ok_or_else(|| anyhow::anyhow!("FJ level requires an F label"))?;
        let i = self.data.nuclear_spin_i.value;
        state.check_hyperfine_f(i, state.nu_target.is_some())?;
        if let Some(nu) = state.nu_target {
            let target = (nu.fract() > 1e-6).then_some(nu);
            return self.find_level(state.l, f, target, state.n);
        }

        ensure!(state.s == 0.0 || state.s == 1.0, "FJ level requires an LSJ singlet or triplet");
        let centroid = crate::DivalentAtom::new(self.data.clone())?
            .level(state.n, state.l, state.s as usize, state.j)
            .with_context(|| {
                format!(
                    "FJ label {} has no centre-of-gravity level; candidate roots: unavailable",
                    state.display_label()
                )
            })?;
        let threshold = self.i_fc_hi_cm;
        ensure!(
            centroid.energy_cm < threshold,
            "{} centroid is above the FJ ionization threshold",
            state.display_label()
        );
        let nu = (self.data.r_mu_cm.value / (threshold - centroid.energy_cm)).sqrt();
        let lo = (nu - 0.5).max(8.0);
        let hi = nu + 0.5;
        let levels = if lo < hi { self.series_nu(state.l, f, lo, hi)? } else { Vec::new() };

        let term = (state.s as usize, state.j);
        let mut candidates = Vec::new();
        let mut matching = Vec::new();
        for level in levels {
            let mut weights = ls_weights(level.l, f, i, &level.open_channels, &level.channel_amps);
            weights.sort_by(|a, b| b.1.total_cmp(&a.1));
            let character = weights
                .iter()
                .map(|&((spin, j), weight)| {
                    format!("{}{}{j}={weight:.3}", 2 * spin + 1, l_letter(level.l))
                })
                .collect::<Vec<_>>()
                .join(", ");
            candidates.push(format!("nu={:.6} ({character})", level.nu));
            if weights.first().is_some_and(|&(t, w)| {
                t == term
                    && w > f64::EPSILON
                    && weights.get(1).is_none_or(|other| w - other.1 > f64::EPSILON)
            }) {
                matching.push(level);
            }
        }
        let candidates = if candidates.is_empty() { "none".into() } else { candidates.join("; ") };
        // At large n, a core-threshold displacement can exceed half a Rydberg
        // spacing. A root in the centroid window could then be a neighboring n.
        let ion_centroid =
            (i * self.i_fc_minus_cm + (i + 1.0) * self.i_fc_plus_cm) / (2.0 * i + 1.0);
        let energy_at = |nu: f64| threshold - self.data.r_mu_cm.value / nu.powi(2);
        ensure!(
            centroid.energy_cm + (self.i_fc_lo_cm - ion_centroid) >= energy_at(lo)
                && centroid.energy_cm + (self.i_fc_hi_cm - ion_centroid) <= energy_at(hi),
            "FJ label {} cannot use an isolated principal-n window across the ionic thresholds; candidate roots: {candidates}",
            state.display_label()
        );
        ensure!(
            matching.len() == 1,
            "FJ label {} has {} matching roots near centroid nu={nu:.6}; candidate roots: {candidates}",
            state.display_label(),
            matching.len()
        );
        Ok(matching.pop().unwrap())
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
    /// (Peper et al. 2025 Eq. A22), summing over all open channel pairs with `|l_r1 - l_r2| == 1`
    /// so `p-f` mixed transitions (e.g. `S <-> F` in `171Yb`) carry exact dipole amplitudes.
    pub fn reduced_e1_fj(&self, lv1: &HyperfineMqdtLevel, lv2: &HyperfineMqdtLevel) -> f64 {
        if (lv1.l + lv2.l).is_multiple_of(2)
            || (lv1.f - lv2.f).abs() > 1.0 + 1.0e-9
            || (lv1.f + lv2.f) < 1.0 - 1.0e-9
        {
            return 0.0;
        }
        let mut tot = 0.0;
        for ch1 in &lv1.open_channels {
            let a1 = lv1.channel_amps[ch1.idx];
            if a1.abs() < 1.0e-10 {
                continue;
            }
            for ch2 in &lv2.open_channels {
                if (ch1.fc - ch2.fc).abs() > 1.0e-9 || ch1.lr.abs_diff(ch2.lr) != 1 {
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

    /// Channel-weighted reduced E2 quadrupole `<lv1 || Q || lv2>` in `e a0^2` between two `FJ`
    /// states across open hyperfine thresholds (`|l_r1 - l_r2| in {0, 2}`, `l_r1 + l_r2 >= 2`).
    pub fn reduced_e2_fj(&self, lv1: &HyperfineMqdtLevel, lv2: &HyperfineMqdtLevel) -> f64 {
        if !(lv1.l + lv2.l).is_multiple_of(2)
            || (lv1.f - lv2.f).abs() > 2.0 + 1.0e-9
            || (lv1.f + lv2.f) < 2.0 - 1.0e-9
        {
            return 0.0;
        }
        let mut tot = 0.0;
        for ch1 in &lv1.open_channels {
            let a1 = lv1.channel_amps[ch1.idx];
            if a1.abs() < 1.0e-10 {
                continue;
            }
            for ch2 in &lv2.open_channels {
                let dl = ch1.lr.abs_diff(ch2.lr);
                if (ch1.fc - ch2.fc).abs() > 1.0e-9 || (dl != 0 && dl != 2) || (ch1.lr + ch2.lr < 2)
                {
                    continue;
                }
                let a2 = lv2.channel_amps[ch2.idx];
                if a2.abs() < 1.0e-10 {
                    continue;
                }
                let ang = ck_fj(ch1.fc, ch1.lr, ch1.jr, lv1.f, ch2.fc, ch2.lr, ch2.jr, lv2.f, 2);
                if ang.abs() < 1.0e-12 {
                    continue;
                }
                let rad = radial_e2_rydberg(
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

    /// Hyperfine-resolved multichannel E1 line strength `S(1 <-> 2) = |<lv1 || d || lv2>|^2` (`e^2 a0^2`).
    pub fn line_strength_e1_fj(&self, lv1: &HyperfineMqdtLevel, lv2: &HyperfineMqdtLevel) -> f64 {
        let d = self.reduced_e1_fj(lv1, lv2);
        d * d
    }

    /// Hyperfine-resolved multichannel Einstein `A_E1` spontaneous decay rate (`s^-1`) from the
    /// upper state of `(lv1, lv2)`.
    pub fn einstein_a_e1_fj(&self, lv1: &HyperfineMqdtLevel, lv2: &HyperfineMqdtLevel) -> f64 {
        let e1 = lv1.energy_au();
        let e2 = lv2.energy_au();
        let omega = (e1 - e2).abs();
        if omega < 1.0e-10 {
            return 0.0;
        }
        let f_upper = if e1 >= e2 { lv1.f } else { lv2.f };
        let s = self.line_strength_e1_fj(lv1, lv2);
        4.0 * omega.powi(3) * s / (3.0 * C_AU.powi(3) * (2.0 * f_upper + 1.0) * TIME_AU_S)
    }

    /// Hyperfine-resolved multichannel radiative and BBR lifetime (`T >= 0 K`) for an odd-isotope
    /// divalent Rydberg state (`171Yb`, `173Yb`, `87Sr`), summing `FJ` E1 transition strengths
    /// over all dipole-coupled open-channel manifolds (`l' = l +- 1`, `|F' - F| <= 1`).
    pub fn compute_lifetime(
        &self,
        lv0: &HyperfineMqdtLevel,
        temperature_k: f64,
    ) -> Result<crate::fields::LifetimeResult> {
        let e0 = lv0.energy_au();
        let pref_a = 4.0 / (3.0 * C_AU.powi(3) * (2.0 * lv0.f + 1.0) * TIME_AU_S);
        let nu_lo = 2.2_f64;
        let nu_hi = lv0.nu + 12.0;

        let mut rate_rad = 0.0_f64;
        let mut rate_bbr = 0.0_f64;
        let mut channels: Vec<crate::fields::DecayChannel> = Vec::new();

        for dl in [-1i32, 1i32] {
            let lp_i = lv0.l as i32 + dl;
            if !(0..=4).contains(&lp_i) {
                continue;
            }
            let lp = lp_i as usize;
            for fp in self.allowed_f_for_l(lp) {
                if (fp - lv0.f).abs() > 1.0 + 1.0e-9 || (fp + lv0.f) < 1.0 - 1.0e-9 {
                    continue;
                }
                let Ok(cands) = self.series_nu(lp, fp, nu_lo, nu_hi) else {
                    continue;
                };
                for lv_p in &cands {
                    let ep = lv_p.energy_au();
                    let omega = (e0 - ep).abs();
                    if omega < 1.0e-10 {
                        continue;
                    }
                    let d = self.reduced_e1_fj(lv0, lv_p);
                    if d.abs() < 1.0e-9 {
                        continue;
                    }
                    let a_rate = pref_a * omega.powi(3) * d * d;
                    if ep < e0 {
                        rate_rad += a_rate;
                        if a_rate > 0.0 {
                            channels.push(crate::fields::DecayChannel {
                                energy_methods: vec![Method::HyperfineMqdt],
                                matrix_method: Some(Method::CoulombRadial),
                                e1_source: None,
                                final_state: lv_p.display_label(),
                                frequency_ghz: omega * HA_TO_GHZ,
                                rate_s_inv: a_rate,
                                kind: "spontaneous".to_string(),
                            });
                        }
                    }
                    if temperature_k > 0.0 {
                        let x = omega / (crate::constants::KB_AU_PER_K * temperature_k);
                        if x < 50.0 {
                            let n_bar = 1.0 / (x.exp() - 1.0);
                            let bbr_r = a_rate * n_bar;
                            rate_bbr += bbr_r;
                            if bbr_r > 0.0 {
                                channels.push(crate::fields::DecayChannel {
                                    energy_methods: vec![Method::HyperfineMqdt],
                                    matrix_method: Some(Method::CoulombRadial),
                                    e1_source: None,
                                    final_state: lv_p.display_label(),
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

        // FJ levels here are excited states of the Rydberg manifolds.
        crate::fields::require_modeled_decay(rate_rad, false)?;
        channels.sort_by(|a, b| b.rate_s_inv.total_cmp(&a.rate_s_inv));

        let rate_tot = rate_rad + rate_bbr;
        let tau_rad_us = if rate_rad > 0.0 { 1.0e6 / rate_rad } else { f64::INFINITY };
        let tau_bbr_us = if rate_bbr > 0.0 { 1.0e6 / rate_bbr } else { f64::INFINITY };
        let tau_tot_us = if rate_tot > 0.0 { 1.0e6 / rate_tot } else { f64::INFINITY };

        Ok(crate::fields::LifetimeResult {
            initial_energy_methods: lv0.methods.clone(),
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

    /// Allowed `F'` values from coupling each electronic `J` of this orbital manifold to `I`.
    pub(crate) fn allowed_f_for_l(&self, l: usize) -> Vec<f64> {
        let i2 = (2.0 * self.data.nuclear_spin_i.value).round() as usize;
        let mut allowed = BTreeSet::new();
        for s in [0, 1] {
            for j2 in (l.abs_diff(s)..=l + s).map(|j| 2 * j) {
                allowed.extend((i2.abs_diff(j2)..=i2 + j2).step_by(2));
            }
        }
        allowed.into_iter().map(|f2| 0.5 * f2 as f64).collect()
    }

    /// Collect all dipole-coupled opposite-parity levels within `nu in [nu_lo, nu_hi]` and
    /// `|F' - target.f| <= 1`, including `p-f` mixed channels (`S <-> F`) and high-`L` (`D <-> F`,
    /// `F <-> G`, `G <-> H`).
    fn collect_dipole_coupled_levels(
        &self,
        target: &HyperfineMqdtLevel,
        nu_lo: f64,
        nu_hi: f64,
        l_cap: usize,
        min_d_red: f64,
        mf_filter: Option<f64>,
    ) -> Vec<(HyperfineMqdtLevel, f64)> {
        let mut out = Vec::new();
        let mut visited_yb_odd_f2: Vec<i32> = Vec::new();
        let mut l_list: Vec<usize> = Vec::new();
        if target.l > 0 {
            l_list.push(target.l - 1);
        }
        if target.l < l_cap {
            l_list.push(target.l + 1);
        }
        // In 171Yb, p-f mixing couples S (l=0) directly into F (l=3) via odd-parity F=3/2.
        if self.is_yb171() && target.l == 0 && 3 <= l_cap && !l_list.contains(&3) {
            l_list.push(3);
        }

        for lp in l_list {
            for fp in self.allowed_f_for_l(lp) {
                if (fp - target.f).abs() > 1.0 + 1.0e-9 {
                    continue;
                }
                if let Some(mf) = mf_filter {
                    if mf.abs() > fp + 1.0e-9 {
                        continue;
                    }
                }
                let fp2 = (2.0 * fp).round() as i32;
                let lvs = if self.is_yb171() && (lp == 1 || lp == 3) && (fp2 == 3 || fp2 == 5) {
                    if visited_yb_odd_f2.contains(&fp2) {
                        continue;
                    }
                    visited_yb_odd_f2.push(fp2);
                    match self.series_odd_parity_nu(fp, nu_lo, nu_hi) {
                        Ok(v) => v,
                        Err(_) => continue,
                    }
                } else {
                    match self.series_nu(lp, fp, nu_lo, nu_hi) {
                        Ok(v) => v,
                        Err(_) => continue,
                    }
                };
                for lv in lvs {
                    let d_red = self.reduced_e1_fj(target, &lv);
                    if d_red.abs() > min_d_red {
                        out.push((lv, d_red));
                    }
                }
            }
        }
        out
    }

    /// Compute DC Stark map and static polarizability for an `FJ` hyperfine Rydberg state,
    /// including `F`, `G`, and `H` dipole couplings and `171Yb` `p-f` mixed channels.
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
        let l_cap = (target.l + 2).max(5);

        let mut basis: Vec<HyperfineMqdtLevel> = vec![target.clone()];
        let target_idx = 0usize;

        for (lv, _) in
            self.collect_dipole_coupled_levels(target, nu_lo, nu_hi, l_cap, 0.5, Some(mf))
        {
            basis.push(lv);
        }

        let dim = basis.len();
        let e0 = target.energy_au();
        let mut z_mat = Mat::<f64>::zeros(dim, dim);
        for i in 0..dim {
            for k in (i + 1)..dim {
                if !(basis[i].l + basis[k].l).is_multiple_of(2)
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

        let alpha_methods =
            vec![Method::HyperfineMqdt, Method::CoulombRadial, Method::StarkPerturbation];
        Ok(StarkResult {
            methods: vec![
                Method::HyperfineMqdt,
                Method::CoulombRadial,
                Method::FieldDiagonalisation,
            ],
            field_methods: [
                ("alpha_dc_mhz_per_vcm2".into(), alpha_methods.clone()),
                ("alpha_dc_au".into(), alpha_methods),
            ]
            .into(),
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
            methods: vec![Method::HyperfineMqdt, Method::CoulombRadial],
            field_methods: [("lande_gj".into(), target.methods.clone())].into(),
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
        let l_cap = (target.l + 2).max(5);

        let p_cands = self.collect_dipole_coupled_levels(target, nu_lo, nu_hi, l_cap, 1.0, None);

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
                let energies = target.methods.clone();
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

    /// Compute non-perturbative dense multi-multipole `FJ` pair interaction curve `V(R, theta, E, B)`
    /// for a homonuclear or hetero-state hyperfine pair `|target_a, mf_a; target_b, mf_b>`.
    ///
    /// Performs exact single-atom `(E, B)` prediagonalization (Zeeman + Paschen-Back + diamagnetic
    /// `B^2` + DC Stark) per `m_F`, exact pre-truncation asymptotic `C5, C6, C8`, 3-tier short-range
    /// pair basis construction (1-hop `V_dd`/`V_dq`/`V_qq`, near-resonant `|S'>|D'>`/`|S'>|S''>`
    /// intruders, and 2-hop `|P''>|F'>` pushers), and full dense pair-to-pair `R^-3 + R^-4 + R^-5`
    /// diagonalization across the `R` grid.
    pub fn compute_pair_interaction_ext(
        &self,
        cfg: &HyperfinePairConfig<'_>,
    ) -> Result<PairInteractionResult> {
        let order = cfg.multipole_order.clamp(3, 5);
        let dnu = (cfg.dn.max(3) as f64) + 0.6;
        let nu_lo = (cfg.target_a.nu.min(cfg.target_b.nu) - dnu).max(10.0);
        let nu_hi = cfg.target_a.nu.max(cfg.target_b.nu) + dnu;
        let l_max = cfg.l_max.max(cfg.target_a.l.max(cfg.target_b.l) + 1);
        let max_basis = cfg.max_basis.clamp(40, 1200);
        let theta_rad = cfg.theta_deg.to_radians();
        let conserve_mtot = theta_rad.sin().abs() < 1.0e-12;
        let b_au = cfg.b_field_gauss / B_AU_GAUSS;
        let e_au = cfg.e_field_v_cm / E_AU_V_PER_CM;
        let i_nuc = self.data.nuclear_spin_i.value;
        let is_yb171 = self.is_yb171();

        let same_target = cfg.target_a.l == cfg.target_b.l
            && (cfg.target_a.f - cfg.target_b.f).abs() < 1.0e-9
            && (cfg.target_a.nu - cfg.target_b.nu).abs() < 1.0e-5
            && (cfg.mf_a - cfg.mf_b).abs() < 1.0e-9;

        // 1. Collect bare single-atom FJ MQDT levels across l = 0..=l_max (deduplicating 171Yb odd p-f)
        let f_reach = if is_yb171 {
            10.0 // 171Yb has small F (1/2..11/2): keep every allowed F
        } else if order >= 4 {
            3.0
        } else {
            2.0
        };
        let mut bare_levels: Vec<HyperfineMqdtLevel> = Vec::new();
        let mut visited_yb_odd_f2: Vec<i32> = Vec::new();
        for l in 0..=l_max {
            for f in self.allowed_f_for_l(l) {
                if (f - cfg.target_a.f).abs() > f_reach + 1.0e-9
                    && (f - cfg.target_b.f).abs() > f_reach + 1.0e-9
                {
                    continue;
                }
                let f2 = (2.0 * f).round() as i32;
                let lvs = if is_yb171 && (l == 1 || l == 3) && (f2 == 3 || f2 == 5) {
                    if visited_yb_odd_f2.contains(&f2) {
                        continue;
                    }
                    visited_yb_odd_f2.push(f2);
                    self.series_odd_parity_nu(f, nu_lo, nu_hi).unwrap_or_default()
                } else {
                    self.series_nu(l, f, nu_lo, nu_hi).unwrap_or_default()
                };
                bare_levels.extend(lvs);
            }
        }

        let snap_or_insert = |pool: &mut Vec<HyperfineMqdtLevel>, target: &HyperfineMqdtLevel| {
            if let Some((idx, _)) = pool
                .iter()
                .enumerate()
                .filter(|(_, lv)| (lv.f - target.f).abs() < 1.0e-9 && lv.l == target.l)
                .min_by(|(_, a), (_, b)| {
                    (a.nu - target.nu).abs().total_cmp(&(b.nu - target.nu).abs())
                })
                .filter(|(_, lv)| (lv.nu - target.nu).abs() < 1.0e-3)
            {
                idx
            } else {
                let idx = pool.len();
                pool.push(target.clone());
                idx
            }
        };
        let bare_a_idx = snap_or_insert(&mut bare_levels, cfg.target_a);
        let bare_b_idx = snap_or_insert(&mut bare_levels, cfg.target_b);
        let n_bare = bare_levels.len();

        // Single-orbital Numerov wavefunction cache: integrates each unique (nu, l) ONCE
        // instead of re-integrating both orbitals on every (u, v) pair query!
        let mut rad_cache = crate::numerov::RydbergRadialCache::new(0.0, 1.0);
        let mut rad_get = |nu1: f64, l1: usize, nu2: f64, l2: usize, kind: u8| -> f64 {
            rad_cache.radial_rk(nu1, l1, nu2, l2, kind as usize)
        };

        let has_b = cfg.b_field_gauss.abs() >= 1.0e-12;
        let has_e = cfg.e_field_v_cm.abs() >= 1.0e-12;
        let need_d2 = order >= 4 || has_b;

        // Precompute bare reduced E1, E2 (for order >= 4 or diamagnetic B^2), and B-field operators ONCE
        let mut d1_red = vec![0.0_f64; n_bare * n_bare];
        let mut d2_red = if need_d2 { vec![0.0_f64; n_bare * n_bare] } else { Vec::new() };
        let mut mu_red = if has_b { vec![0.0_f64; n_bare * n_bare] } else { Vec::new() };
        let mut r2_iso = if has_b { vec![0.0_f64; n_bare * n_bare] } else { Vec::new() };
        for u in 0..n_bare {
            let lu = &bare_levels[u];
            // Diagonal isotropic <r^2> when has_b
            if has_b {
                let mut iso = 0.0;
                for ch1 in &lu.open_channels {
                    let a1 = lu.channel_amps[ch1.idx];
                    if a1.abs() < 1.0e-10 {
                        continue;
                    }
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
                        let r2 = rad_get(
                            lu.channel_nus[ch1.idx],
                            ch1.lr,
                            lu.channel_nus[ch2.idx],
                            ch2.lr,
                            2,
                        );
                        iso += a1 * a2 * r2;
                    }
                }
                r2_iso[u * n_bare + u] = iso;
            }
            // Diagonal E2 when order >= 4 or has_b
            if need_d2 && lu.f >= 1.0 - 1.0e-9 {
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
                        let rad = rad_get(
                            lu.channel_nus[ch1.idx],
                            ch1.lr,
                            lu.channel_nus[ch2.idx],
                            ch2.lr,
                            2,
                        );
                        tot2 += a1 * a2 * ang * rad;
                    }
                }
                d2_red[u * n_bare + u] = tot2;
            }
            for v in (u + 1)..n_bare {
                let lv = &bare_levels[v];
                let df = (lu.f - lv.f).abs();
                let odd_parity = !(lu.l + lv.l).is_multiple_of(2);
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
                            let rad = rad_get(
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
                        let sgn_uv = if ((lu.f - lv.f).round() as i32).rem_euclid(2) == 0 {
                            1.0
                        } else {
                            -1.0
                        };
                        d1_red[u * n_bare + v] = tot1;
                        d1_red[v * n_bare + u] = sgn_uv * tot1;
                    }
                } else if !odd_parity {
                    let dnu_uv = (lu.nu - lv.nu).abs();
                    if has_b && df <= 1.0 + 1.0e-9 && dnu_uv <= 3.0 {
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
                                    let ov = rad_get(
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
                            let sgn_uv = if ((lu.f - lv.f).round() as i32).rem_euclid(2) == 0 {
                                1.0
                            } else {
                                -1.0
                            };
                            mu_red[u * n_bare + v] = m_uv;
                            mu_red[v * n_bare + u] = sgn_uv * m_uv;
                        }
                    }
                    if has_b && df < 1.0e-9 && dnu_uv <= 3.5 {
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
                                let r2 = rad_get(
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
                    let want_d2_pair = (order >= 4 || (has_b && dnu_uv <= 3.5))
                        && df <= 2.0 + 1.0e-9
                        && (lu.f + lv.f) >= 2.0 - 1.0e-9;
                    if want_d2_pair {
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
                                let rad = rad_get(
                                    lu.channel_nus[ch1.idx],
                                    ch1.lr,
                                    lv.channel_nus[ch2.idx],
                                    ch2.lr,
                                    2,
                                );
                                tot2 += a1 * a2 * ang * rad;
                            }
                        }
                        if tot2.abs() > 1.0e-7 {
                            let sgn_uv = if ((lu.f - lv.f).round() as i32).rem_euclid(2) == 0 {
                                1.0
                            } else {
                                -1.0
                            };
                            d2_red[u * n_bare + v] = tot2;
                            d2_red[v * n_bare + u] = sgn_uv * tot2;
                        }
                    }
                }
            }
        }

        // 2. Single-atom (E, B) prediagonalization per active m_F block
        #[derive(Clone)]
        struct DressedSingle {
            energy_au: f64,
            m_f: f64,
            m2: i32,
            dom_bare: usize,
            open_frac: f64,
            blk_idx: usize,
            local_idx: usize,
        }
        struct DressedBlock {
            m2: i32,
            mf: f64,
            blk: Vec<usize>,
            evecs: Mat<f64>,
        }

        let max_f2 = bare_levels.iter().map(|lv| (2.0 * lv.f).round() as i32).max().unwrap_or(1);
        let mf_a2 = (2.0 * cfg.mf_a).round() as i32;
        let mf_b2 = (2.0 * cfg.mf_b).round() as i32;
        let m_reach2 = if is_yb171 {
            max_f2 * 2 // Keep all m_F for 171Yb
        } else if order >= 4 {
            6
        } else {
            4
        };

        let mut active_m2: Vec<i32> = Vec::new();
        let mut m2 = -max_f2;
        while m2 <= max_f2 {
            if (m2 - mf_a2).abs() <= m_reach2 || (m2 - mf_b2).abs() <= m_reach2 {
                active_m2.push(m2);
            }
            m2 += 2;
        }
        if !active_m2.contains(&mf_a2) {
            active_m2.push(mf_a2);
        }
        if !active_m2.contains(&mf_b2) {
            active_m2.push(mf_b2);
        }
        active_m2.sort_unstable();

        let e_ref_au = bare_levels[bare_a_idx].energy_au();
        let mut dressed: Vec<DressedSingle> = Vec::new();
        let mut blocks: Vec<DressedBlock> = Vec::new();
        let mut target_a_dressed = 0usize;
        let mut target_b_dressed = 0usize;
        let mut best_a_ov = -1.0_f64;
        let mut best_b_ov = -1.0_f64;

        for &m2_val in &active_m2 {
            let mf = 0.5 * m2_val as f64;
            let blk: Vec<usize> =
                (0..n_bare).filter(|&u| bare_levels[u].f >= mf.abs() - 1.0e-9).collect();
            let nb = blk.len();
            if nb == 0 {
                continue;
            }
            let blk_idx = blocks.len();
            if !has_b && !has_e {
                for (local_idx, &u) in blk.iter().enumerate() {
                    let idx = dressed.len();
                    let lv = &bare_levels[u];
                    if u == bare_a_idx && m2_val == mf_a2 {
                        target_a_dressed = idx;
                        best_a_ov = 1.0;
                    }
                    if u == bare_b_idx && m2_val == mf_b2 {
                        target_b_dressed = idx;
                        best_b_ov = 1.0;
                    }
                    dressed.push(DressedSingle {
                        energy_au: lv.energy_au(),
                        m_f: mf,
                        m2: m2_val,
                        dom_bare: u,
                        open_frac: lv.open_channel_fraction,
                        blk_idx,
                        local_idx,
                    });
                }
                blocks.push(DressedBlock { m2: m2_val, mf, blk, evecs: Mat::zeros(0, 0) });
                continue;
            }

            let mut h1 = Mat::<f64>::zeros(nb, nb);
            for p in 0..nb {
                let u = blk[p];
                let lu = &bare_levels[u];
                let sgn_u =
                    if ((lu.f - mf).round() as i32).rem_euclid(2) == 0 { 1.0 } else { -1.0 };
                let mut diag = lu.energy_au() - e_ref_au;
                if has_b {
                    diag += 0.5 * lu.lande_gf * mf * b_au;
                    let c2_u =
                        sgn_u * wigner3j(lu.f, 2.0, lu.f, -mf, 0.0, mf) * d2_red[u * n_bare + u];
                    let sin2_r2 = (2.0 / 3.0) * (r2_iso[u * n_bare + u] - c2_u);
                    diag += 0.125 * b_au * b_au * sin2_r2;
                }
                h1[(p, p)] = diag;

                let row_u = u * n_bare;
                for q in (p + 1)..nb {
                    let v = blk[q];
                    let lv = &bare_levels[v];
                    let mut off = 0.0;
                    let same_parity = (lu.l + lv.l).is_multiple_of(2);
                    if has_e && !same_parity && (lu.f - lv.f).abs() <= 1.0 + 1.0e-9 {
                        let d_uv = d1_red[row_u + v];
                        if d_uv.abs() > 1.0e-9 {
                            off += e_au * sgn_u * wigner3j(lu.f, 1.0, lv.f, -mf, 0.0, mf) * d_uv;
                        }
                    }
                    if has_b && same_parity {
                        let m_uv = mu_red[row_u + v];
                        if m_uv.abs() > 1.0e-12 {
                            off +=
                                0.5 * b_au * sgn_u * wigner3j(lu.f, 1.0, lv.f, -mf, 0.0, mf) * m_uv;
                        }
                        if (lu.f - lv.f).abs() <= 2.0 + 1.0e-9 && (lu.nu - lv.nu).abs() <= 3.5 {
                            let iso = r2_iso[row_u + v];
                            let d2_uv = d2_red[row_u + v];
                            if iso.abs() > 1.0e-12 || d2_uv.abs() > 1.0e-7 {
                                let c2_uv = if d2_uv.abs() > 1.0e-7 {
                                    sgn_u * wigner3j(lu.f, 2.0, lv.f, -mf, 0.0, mf) * d2_uv
                                } else {
                                    0.0
                                };
                                off += 0.125 * b_au * b_au * (2.0 / 3.0) * (iso - c2_uv);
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
                if m2_val == mf_a2 && ov_a > best_a_ov {
                    best_a_ov = ov_a;
                    target_a_dressed = idx;
                }
                if m2_val == mf_b2 && ov_b > best_b_ov {
                    best_b_ov = ov_b;
                    target_b_dressed = idx;
                }
                dressed.push(DressedSingle {
                    energy_au: e_ref_au + evals[col],
                    m_f: mf,
                    m2: m2_val,
                    dom_bare: dom_u,
                    open_frac: open_f,
                    blk_idx,
                    local_idx: col,
                });
            }
            blocks.push(DressedBlock { m2: m2_val, mf, blk, evecs });
        }

        let n_dressed = dressed.len();
        let e0_a = dressed[target_a_dressed].energy_au;
        let e0_b = dressed[target_b_dressed].energy_au;
        let e_pair_0 = e0_a + e0_b;
        let m2_tot_0 = dressed[target_a_dressed].m2 + dressed[target_b_dressed].m2;

        // Precompute dressed spherical tensor block matrices C_i^T * D_bare^(k) * C_j via colmat GEMM
        // when external fields dress the single-atom blocks, making every eval_tk(alpha, beta, k) O(1).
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
                let mf_i = blocks[bi].mf;
                for bj in bi..n_blocks {
                    let q = (blocks[bi].m2 - blocks[bj].m2) / 2;
                    if q.abs() > k as i32 {
                        continue;
                    }
                    let nb_j = blocks[bj].blk.len();
                    let mf_j = blocks[bj].mf;
                    let qf = q as f64;
                    let mut d_bare = Mat::<f64>::zeros(nb_i, nb_j);
                    let mut any_nz = false;
                    for (p, &u) in blocks[bi].blk.iter().enumerate() {
                        let fu = bare_levels[u].f;
                        let sgn = if ((fu - mf_i).round() as i32).rem_euclid(2) == 0 {
                            1.0
                        } else {
                            -1.0
                        };
                        let row = u * n_bare;
                        for (r, &v) in blocks[bj].blk.iter().enumerate() {
                            let red = d_table[row + v];
                            if red.abs() < 1.0e-12 {
                                continue;
                            }
                            let fv = bare_levels[v].f;
                            let w3 = wigner3j(fu, kf, fv, -mf_i, qf, mf_j);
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
            let q = (da.m2 - db.m2) / 2;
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
            let fu = bare_levels[u].f;
            let fv = bare_levels[v].f;
            let sgn = if ((fu - da.m_f).round() as i32).rem_euclid(2) == 0 { 1.0 } else { -1.0 };
            let w3 = wigner3j(fu, k as f64, fv, -da.m_f, q as f64, db.m_f);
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
        // Group Forster channel contributions by unordered bare-level pair (min, max)
        let mut forster_acc: BTreeMap<(usize, usize), (f64, f64, f64)> = BTreeMap::new();

        for &(ga, q1, v1) in &t1_from_a {
            let ea = dressed[ga].energy_au;
            let ba = dressed[ga].dom_bare;
            for &(gb, q2, v2) in &t1_from_b {
                if conserve_mtot && (dressed[ga].m2 + dressed[gb].m2) != m2_tot_0 {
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
                let entry = forster_acc.entry(fk).or_insert((0.0, 0.0, de));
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
                            if conserve_mtot && (dressed[ga].m2 + dressed[gb].m2) != m2_tot_0 {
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
                        if conserve_mtot && (dressed[ga].m2 + dressed[gb].m2) != m2_tot_0 {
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
            .filter(|(_, (v2, _, _))| *v2 > 1.0e-8)
            .map(|((ba, bb), (v2, c6_part, _))| {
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
        // Use exact gerade symmetrization when order == 3 and target_a == target_b (doubles effective Hilbert space).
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

        // Index 0 is ALWAYS the target pair state
        let p0 = canonical_pair(target_a_dressed, target_b_dressed);
        in_basis.insert(p0, 0);
        basis_pairs.push(p0);

        // Tier A: top 1-hop DD (and DQ/QQ when order >= 4) pair states
        let cap_a_dd = ((max_basis as f64) * 0.45).round() as usize;
        let cap_a_mp = if order >= 4 { ((max_basis as f64) * 0.12).round() as usize } else { 0 };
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
        // (automatically captures |S'>|D'>, |S'>|S''>, hyperfine Zeeman manifolds, etc.)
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
                if conserve_mtot && (dressed[ga].m2 + dressed[gb].m2) != m2_tot_0 {
                    continue;
                }
                let p = canonical_pair(ga, gb);
                if in_basis.contains_key(&p) {
                    continue;
                }
                let de_abs = ((ea + eb) - e_pair_0).abs();
                // Prefer states near zero detuning AND same parity as target (2-hop reachable via V_dd)
                let la = bare_levels[dressed[ga].dom_bare].l;
                let lb = bare_levels[dressed[gb].dom_bare].l;
                let same_pair_par = (la + lb + cfg.target_a.l + cfg.target_b.l).is_multiple_of(2);
                let par_boost = if same_pair_par { 2.0 } else { 1.0 };
                let score = par_boost / (de_abs * HA_TO_MHZ + 25.0);
                tier_b_cands.push((score, ga, gb));
            }
        }
        tier_b_cands.sort_by(|x, y| y.0.total_cmp(&x.0));
        let cap_b_end =
            (basis_pairs.len() + ((max_basis as f64) * 0.28).round() as usize).min(max_basis);
        let mut tier_b_added: Vec<(usize, usize)> = Vec::new();
        for &(_, ga, gb) in &tier_b_cands {
            if basis_pairs.len() >= cap_b_end {
                break;
            }
            if insert_pair(&mut basis_pairs, &mut in_basis, ga, gb, cap_b_end) {
                tier_b_added.push((ga, gb));
            }
        }

        // Tier C: strongest 1-hop V_dd partners of Tier B states (captures 2-hop pushers such as
        // |P''>|F'> pushing |S'>|D'> upward into blockade-violating resonance!)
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
                let na = get_t1_top(ba);
                let nb = get_t1_top(bb);
                for &(ga, q1, v1) in &na {
                    let ea = dressed[ga].energy_au;
                    for &(gb, q2, v2) in &nb {
                        if conserve_mtot && (dressed[ga].m2 + dressed[gb].m2) != m2_tot_0 {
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

        // 5. Assemble FULL dense M_dd, M_dq (order >= 4), M_qq (order >= 5) on compact active dressed subset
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
        let act_m2: Vec<i32> = active_singles.iter().map(|&s| dressed[s].m2).collect();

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
                let la = &bare_levels[dressed[a].dom_bare];
                let lb = &bare_levels[dressed[b].dom_bare];
                format!(
                    "{}(m={:+.1}) + {}(m={:+.1})",
                    la.display_label(),
                    dressed[a].m_f,
                    lb.display_label(),
                    dressed[b].m_f
                )
            })
            .collect();

        let eval_v_pair = |a: usize, b: usize, c: usize, d: usize, k1: usize, k2: usize| -> f64 {
            let q1 = (act_m2[a] - act_m2[c]) / 2;
            let q2 = (act_m2[b] - act_m2[d]) / 2;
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
            let w = multipole_angular_weight(k1, k2, q1, q2, theta_rad);
            w * m1 * m2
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
        let mut c6_methods = vec![Method::HyperfineMqdt];
        if has_e || has_b {
            Method::extend(&mut c6_methods, [Method::FieldDiagonalisation]);
        }
        Method::extend(&mut c6_methods, [Method::CoulombRadial, Method::PerturbativePair]);
        let diagonalisation_methods = Method::combine(&c6_methods, &[Method::PairDiagonalisation]);
        let r_b = (c6_ghz_um6.abs() / omega_ghz).powf(1.0 / 6.0);
        let le_roy_radius_um = 2.0
            * (cfg.target_a.r2_expectation_a02().max(0.0).sqrt()
                + cfg.target_b.r2_expectation_a02().max(0.0).sqrt())
            * A0_UM;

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
            methods: diagonalisation_methods,
            field_methods: crate::pair::pair_field_methods(&c6_methods),
            species: self.data.species.clone(),
            state: cfg.target_a.display_label(),
            mj: cfg.mf_a,
            species2: self.data.species.clone(),
            state2: cfg.target_b.display_label(),
            mj2: cfg.mf_b,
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
            truncation_est_c6_ghz_um6: None,
            truncation_est_rel: None,
        })
    }

    /// Compute non-perturbative dense `FJ` pair interaction curve `V(R, theta, B)` and asymptotic `C6`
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
        let mut cfg = HyperfinePairConfig::homonuclear(
            target,
            mf,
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
}

/// Configuration for the dense multi-multipole `FJ` hyperfine short-range pair solver
/// (`HyperfineMqdtAtom::compute_pair_interaction_ext`).
#[derive(Debug, Clone)]
pub struct HyperfinePairConfig<'a> {
    pub target_a: &'a HyperfineMqdtLevel,
    pub mf_a: f64,
    pub target_b: &'a HyperfineMqdtLevel,
    pub mf_b: f64,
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

impl<'a> HyperfinePairConfig<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn homonuclear(
        target: &'a HyperfineMqdtLevel,
        mf: f64,
        theta_deg: f64,
        b_field_gauss: f64,
        r_min_um: f64,
        r_max_um: f64,
        steps: usize,
        omega_mhz: f64,
    ) -> Self {
        Self {
            target_a: target,
            mf_a: mf,
            target_b: target,
            mf_b: mf,
            theta_deg,
            e_field_v_cm: 0.0,
            b_field_gauss,
            multipole_order: 3,
            r_min_um,
            r_max_um,
            steps,
            omega_mhz,
            dn: 4,
            l_max: (target.l + 3).max(3),
            max_basis: 280,
            pair_window_ghz: 2.0,
        }
    }
}

/// Build the published Peper 2025 (Tables S1-S5) and Kuroda 2025 (Tables S1, S6-S8) Fano MQDT
/// models for even-isotope `174Yb` (`I = 0`), covering `S`, `P`, `D`, `F` (`1,3F3`, `3F2`, `3F4`),
/// and `jj`-coupled `G` (`+-G4`, `3G3`, `3G5`).
pub fn build_yb174_fano_model(r_mu_cm: f64, l: usize, s: usize, j: f64) -> Option<FanoMqdtSpec> {
    let ip = 50_443.070_393;
    let ji = j.round() as usize;
    match (l, s, ji) {
        // Table S1: 6sns 1S0 (6 channels)
        (0, 0, 0) => {
            let mut u = Mat::<f64>::identity(6, 6);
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
            let mut u = Mat::<f64>::identity(6, 6);
            u[(0, 0)] = (2.0_f64 / 3.0).sqrt();
            u[(0, 1)] = (1.0_f64 / 3.0).sqrt();
            u[(1, 0)] = -(1.0_f64 / 3.0).sqrt();
            u[(1, 1)] = (2.0_f64 / 3.0).sqrt();
            let spec = FanoMqdtSpec {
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
            };
            Some(spec.rephase_spin_first_open_channels())
        }
        // Kuroda 2025 Table S6 (refining Peper Table S2): coupled 6snd 1D2 / 3D2 (5 channels)
        (2, 0 | 1, 2) => {
            let mut u = Mat::<f64>::identity(5, 5);
            u[(0, 0)] = (3.0_f64 / 5.0).sqrt();
            u[(0, 1)] = (2.0_f64 / 5.0).sqrt();
            u[(1, 0)] = -(2.0_f64 / 5.0).sqrt();
            u[(1, 1)] = (3.0_f64 / 5.0).sqrt();
            let spec = FanoMqdtSpec {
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
                    vec![0.729513646, -0.0377841183],
                    vec![0.752292223, 0.104072325],
                    vec![0.19612036],
                    vec![0.233752026],
                    vec![0.152911249],
                ],
                rotations: vec![
                    (0, 1, vec![0.21157531, -15.3844]),
                    (0, 2, vec![0.00521559431]),
                    (0, 3, vec![0.0398131577]),
                    (1, 3, vec![-0.0071658109]),
                    (0, 4, vec![0.10481227]),
                    (1, 4, vec![0.0721660042]),
                ],
                singlet_alpha_indices: vec![0],
                triplet_alpha_indices: vec![1],
            };
            Some(spec.rephase_spin_first_open_channels())
        }
        // Kuroda 2025 Table S1: 6snf 3F2 (single channel)
        (3, 1, 2) => Some(FanoMqdtSpec {
            l: 3,
            f: 2.0,
            i_nuc: 0.0,
            r_mu_cm,
            e_ref_cm: ip,
            thresholds_cm: vec![ip],
            u_base: Mat::<f64>::identity(1, 1),
            open_channels: vec![FjOpenChannel { idx: 0, fc: 0.5, lr: 3, jr: 2.5 }],
            mu_polys: vec![vec![0.0718252326, -1.00091963, -106.291066]],
            rotations: vec![],
            singlet_alpha_indices: vec![],
            triplet_alpha_indices: vec![0],
        }),
        // Kuroda 2025 Table S7: coupled 6snf 1F3 / 3F3 (7 channels)
        (3, 0 | 1, 3) => {
            let mut u = Mat::<f64>::identity(7, 7);
            u[(0, 0)] = (4.0_f64 / 7.0).sqrt();
            u[(0, 1)] = (3.0_f64 / 7.0).sqrt();
            u[(1, 0)] = -(3.0_f64 / 7.0).sqrt();
            u[(1, 1)] = (4.0_f64 / 7.0).sqrt();
            let spec = FanoMqdtSpec {
                l: 3,
                f: 3.0,
                i_nuc: 0.0,
                r_mu_cm,
                e_ref_cm: ip,
                thresholds_cm: vec![ip, ip, 83967.7, 83967.7, 83967.7, 83967.7, 83967.7],
                u_base: u,
                open_channels: vec![
                    FjOpenChannel { idx: 0, fc: 0.5, lr: 3, jr: 3.5 },
                    FjOpenChannel { idx: 1, fc: 0.5, lr: 3, jr: 2.5 },
                ],
                mu_polys: vec![
                    vec![0.276158949, -12.7258012],
                    vec![0.0715123712, -0.768462937],
                    vec![0.239015576],
                    vec![0.226770354],
                    vec![0.175354845],
                    vec![0.196660618],
                    vec![0.21069642],
                ],
                rotations: vec![
                    (0, 1, vec![-0.0208481417, 0.239045493]),
                    (0, 2, vec![-0.00411835457]),
                    (0, 3, vec![-0.0962784945]),
                    (0, 4, vec![0.132826901]),
                    (0, 5, vec![-0.0439244317]),
                    (0, 6, vec![0.0508460294]),
                    (1, 2, vec![-0.0376574252]),
                    (1, 3, vec![0.026944623]),
                    (1, 4, vec![-0.0148474857]),
                    (1, 5, vec![-0.0521244126]),
                    (1, 6, vec![0.0349516329]),
                ],
                singlet_alpha_indices: vec![0],
                triplet_alpha_indices: vec![1],
            };
            Some(spec.rephase_spin_first_open_channels())
        }
        // Kuroda 2025 Table S1: 6snf 3F4 (single channel)
        (3, 1, 4) => Some(FanoMqdtSpec {
            l: 3,
            f: 4.0,
            i_nuc: 0.0,
            r_mu_cm,
            e_ref_cm: ip,
            thresholds_cm: vec![ip],
            u_base: Mat::<f64>::identity(1, 1),
            open_channels: vec![FjOpenChannel { idx: 0, fc: 0.5, lr: 3, jr: 3.5 }],
            mu_polys: vec![vec![0.0839027969, -2.91009023]],
            rotations: vec![],
            singlet_alpha_indices: vec![],
            triplet_alpha_indices: vec![0],
        }),
        // Kuroda 2025 Table S1: 6sng 3G3 (single channel)
        (4, 1, 3) => Some(FanoMqdtSpec {
            l: 4,
            f: 3.0,
            i_nuc: 0.0,
            r_mu_cm,
            e_ref_cm: ip,
            thresholds_cm: vec![ip],
            u_base: Mat::<f64>::identity(1, 1),
            open_channels: vec![FjOpenChannel { idx: 0, fc: 0.5, lr: 4, jr: 3.5 }],
            mu_polys: vec![vec![0.0260964574, -0.14139526]],
            rotations: vec![],
            singlet_alpha_indices: vec![],
            triplet_alpha_indices: vec![0],
        }),
        // Kuroda 2025 Table S8: jj-coupled 6sng +G4 / -G4 (2 channels)
        // Fixes published Tab. S8 row/col transposition of mu^{(0)} and mu^{(2)};
        // u_base[(0,0)] = -1 aligns (j_c, j_r) Condon-Shortley phase with Kuroda's theta_12 = -0.0822
        // so +G4 shifts toward 1G4 (g_J = 1.0182 vs measured 1.0174) and -G4 toward 3G4 (1.0319 vs 1.0327).
        (4, 0 | 1, 4) => {
            let mut u = Mat::<f64>::identity(2, 2);
            u[(0, 0)] = -1.0;
            Some(FanoMqdtSpec {
                l: 4,
                f: 4.0,
                i_nuc: 0.0,
                r_mu_cm,
                e_ref_cm: ip,
                thresholds_cm: vec![ip, ip],
                u_base: u,
                open_channels: vec![
                    FjOpenChannel { idx: 0, fc: 0.5, lr: 4, jr: 4.5 },
                    FjOpenChannel { idx: 1, fc: 0.5, lr: 4, jr: 3.5 },
                ],
                mu_polys: vec![vec![0.0262659964, -0.148808463], vec![0.0254568575, -0.134219071]],
                rotations: vec![(0, 1, vec![-0.08222676])],
                singlet_alpha_indices: vec![],
                triplet_alpha_indices: vec![],
            })
        }
        // Kuroda 2025 Table S1: 6sng 3G5 (single channel)
        (4, 1, 5) => Some(FanoMqdtSpec {
            l: 4,
            f: 5.0,
            i_nuc: 0.0,
            r_mu_cm,
            e_ref_cm: ip,
            thresholds_cm: vec![ip],
            u_base: Mat::<f64>::identity(1, 1),
            open_channels: vec![FjOpenChannel { idx: 0, fc: 0.5, lr: 4, jr: 4.5 }],
            mu_polys: vec![vec![0.02529201, -0.11588052]],
            rotations: vec![],
            singlet_alpha_indices: vec![],
            triplet_alpha_indices: vec![0],
        }),
        _ => None,
    }
}

#[cfg(all(test, feature = "embedded-data"))]
mod tests;
