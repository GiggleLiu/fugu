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

use std::collections::{BTreeMap, BTreeSet};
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
    l_letter, StateSpec, ALPHA_FS, B_AU_GAUSS, C3_AU_TO_GHZ_UM3, C6_AU_TO_GHZ_UM6, CM_TO_GHZ, C_AU,
    E_AU_V_PER_CM, HA_TO_CM, HA_TO_GHZ, HA_TO_MHZ, MU_B_MHZ_PER_G, POL_AU_TO_MHZ_PER_VCM2,
    TIME_AU_S,
};
use crate::fields::{StarkPoint, StarkResult, ZeemanPoint, ZeemanResult};
use crate::numerov::{radial_e1_rydberg, radial_e2_rydberg, RydbergRadialCache};
use crate::pair::{ForsterCandidate, ForsterScanResult, PairInteractionResult};

mod fields_pair;
mod models;
pub use fields_pair::HyperfinePairConfig;
pub use models::build_yb174_fano_model;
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

/// Project the open-channel amplitudes onto LSJ states of orbital momentum L,
/// optionally applying a custom frame matrix `u_override` (e.g. rotated physical `I=0` eigenstates).
fn ls_weights_with_frame(
    l: usize,
    f: f64,
    i: f64,
    channels: &[FjOpenChannel],
    amps: &[f64],
    u_override: Option<&Mat<f64>>,
) -> Vec<((usize, f64), f64)> {
    let (fj, ls, u_default) = u_ls_to_fj_matrix(l, i, f);
    let u = u_override
        .filter(|mat| mat.nrows() == fj.len() && mat.ncols() == ls.len())
        .unwrap_or(&u_default);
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

/// Project the open-channel amplitudes onto pure LSJ states of orbital momentum L.
fn ls_weights(
    l: usize,
    f: f64,
    i: f64,
    channels: &[FjOpenChannel],
    amps: &[f64],
) -> Vec<((usize, f64), f64)> {
    ls_weights_with_frame(l, f, i, channels, amps, None)
}

/// Find the unique maximum-weight 1-to-1 bijection mapping each row `r in 0..m` to a distinct
/// column `perm[r] in 0..m` for small square weight matrices (`m <= 6`). Returns `None` if two
/// assignments tie within `1e-6`.
fn unique_max_weight_bijection(weights: &[Vec<f64>]) -> Option<Vec<usize>> {
    let m = weights.len();
    if m == 0 || m > 6 || weights.iter().any(|row| row.len() != m) {
        return None;
    }
    let mut best_score = f64::NEG_INFINITY;
    let mut second_score = f64::NEG_INFINITY;
    let mut best_perm = vec![0usize; m];
    let mut cur = vec![0usize; m];
    let mut used = vec![false; m];

    #[allow(clippy::too_many_arguments)]
    fn dfs(
        row: usize,
        m: usize,
        score: f64,
        weights: &[Vec<f64>],
        used: &mut [bool],
        cur: &mut [usize],
        best_score: &mut f64,
        second_score: &mut f64,
        best_perm: &mut [usize],
    ) {
        if row == m {
            if score > *best_score {
                *second_score = *best_score;
                *best_score = score;
                best_perm.copy_from_slice(cur);
            } else if score > *second_score {
                *second_score = score;
            }
            return;
        }
        for col in 0..m {
            if !used[col] {
                used[col] = true;
                cur[row] = col;
                dfs(
                    row + 1,
                    m,
                    score + weights[row][col],
                    weights,
                    used,
                    cur,
                    best_score,
                    second_score,
                    best_perm,
                );
                used[col] = false;
            }
        }
    }

    dfs(
        0,
        m,
        0.0,
        weights,
        &mut used,
        &mut cur,
        &mut best_score,
        &mut second_score,
        &mut best_perm,
    );
    if best_score.is_finite() && (m == 1 || best_score - second_score > 1.0e-6) {
        Some(best_perm)
    } else {
        None
    }
}

/// Minimum effective quantum number `nu` where the 87Sr 5snd Ding et al. (2018) Table III
/// asymptotic open-channel model is physically valid (above the 4d6s closed-channel perturber).
const SR87_5SND_MIN_NU: f64 = 22.0;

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
    /// Optional lower effective-quantum-number validity bound (`None` = unbounded).
    pub min_nu: Option<f64>,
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

fn brentq(f: impl FnMut(f64) -> f64, a: f64, b: f64, tol: f64) -> f64 {
    crate::numerics::bisect(f, a, b, tol, 0.0, 90)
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

    /// True if this model mixes `P` (`l=1`) and `F` (`l=3`) open channels in one coupled block.
    pub fn has_pf_coupling(&self) -> bool {
        self.open_channels.iter().any(|c| c.lr == 1) && self.open_channels.iter().any(|c| c.lr == 3)
    }

    fn eval_u(&self, e_cm: f64) -> Mat<f64> {
        let eps = (self.e_ref_cm - e_cm) / self.r_mu_cm;
        let mut u = self.u_base.clone();
        for (a, b, poly) in &self.rotations {
            let th = eval_poly(poly, eps);
            if th.abs() > 1.0e-15 {
                apply_rotation(&mut u, *a, *b, th);
            }
        }
        u
    }

    fn eval_f_u_nus_mus(&self, e_cm: f64) -> (Mat<f64>, Mat<f64>, Vec<f64>, Vec<f64>) {
        let nch = self.thresholds_cm.len();
        let eps = (self.e_ref_cm - e_cm) / self.r_mu_cm;
        let mus: Vec<f64> = self.mu_polys.iter().map(|p| eval_poly(p, eps)).collect();
        let u = self.eval_u(e_cm);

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
        let nu_min = self.min_nu.map_or(nu_min, |m| nu_min.max(m));
        if nu_min >= nu_max {
            return Vec::new();
        }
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

    /// True if `(l, f)` uses a coupled odd-parity `P + F` Fano block on this species.
    #[inline]
    pub(crate) fn has_coupled_odd_pf(&self, l: usize, f: f64) -> bool {
        (l == 1 || l == 3) && self.build_model(l, f).is_ok_and(|model| model.has_pf_coupling())
    }

    /// Construct a nuclear-spin `FJ` MQDT solver for an odd divalent isotope (`171Yb`, `173Yb`, or `87Sr`).
    pub fn new(data: AtomData) -> Result<Self> {
        let a_core_ghz = data.core_hfs_a_ghz.as_ref().map(|q| q.value).ok_or_else(|| {
            anyhow::anyhow!(
                "nuclear-spin FJ MQDT requires signed core_hfs_a_GHz in catalog for {} (I={})",
                data.species,
                data.nuclear_spin_i.value
            )
        })?;
        Self::with_core_hfs(data, a_core_ghz)
    }

    /// Construct with an explicit signed core hyperfine constant `a_core_ghz` (e.g. `0.0` for
    /// the zero-HFS even-isotope reduction negative control).
    pub fn with_core_hfs(data: AtomData, a_core_ghz: f64) -> Result<Self> {
        let i_nuc = data.nuclear_spin_i.value;
        if i_nuc < 0.4 {
            bail!("species {} has nuclear spin I = 0; use DivalentAtom", data.species);
        }
        let i_cog = data.ip_cog_cm.unwrap_or(data.ip_cm.value);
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

    /// Minimum valid effective quantum number `nu` for series `(self, l)`, if bounded below.
    #[inline]
    pub(crate) fn series_min_nu(&self, l: usize) -> Option<f64> {
        (self.data.atomic_number() == 38 && l == 2).then_some(SR87_5SND_MIN_NU)
    }

    /// Reject requests whose lower effective quantum number enters an unmodeled perturber domain.
    pub(crate) fn check_series_domain(&self, l: usize, nu_min: f64) -> Result<()> {
        if let Some(min_nu) = self.series_min_nu(l) {
            if nu_min < min_nu {
                bail!(
                    "87Sr 5snd hyperfine MQDT uses the Ding et al. (2018) asymptotic open-channel model \
                     (valid for nu >= {min_nu:.0}, above the 4d6s perturber); requested nu_min={nu_min:.2}"
                );
            }
        }
        Ok(())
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
        self.check_series_domain(l, nu_min)?;
        let model = self.build_model(l, f)?;
        let is_pf_coupled = model.has_pf_coupling();
        let step = if is_pf_coupled {
            0.002
        } else if l >= 1 {
            0.004
        } else if nu_max > 80.0 {
            0.008
        } else {
            0.01
        };
        let all = model.solve_range(&self.data.species, nu_min, nu_max, step);
        if is_pf_coupled {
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
        if let Ok(model) = self.build_model(1, f) {
            if model.has_pf_coupling() {
                return Ok(model.solve_range(&self.data.species, nu_min, nu_max, 0.002));
            }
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
            if state.odd_parity {
                return self.find_odd_parity_level(f, nu);
            }
            let target = (nu.fract() > 1e-6).then_some(nu);
            return self.find_level(state.l, f, target, state.n);
        }

        ensure!(state.s == 0.0 || state.s == 1.0, "FJ level requires an LSJ singlet or triplet");
        let div = crate::DivalentAtom::new(self.data.clone())?;
        let centroid =
            div.level(state.n, state.l, state.s as usize, state.j).with_context(|| {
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
        self.check_series_domain(state.l, nu)?;
        // Bound the principal-n search window by the exact Voronoi midpoints to adjacent n-1
        // and n+1 centroids so neighboring principal quantum numbers have strictly disjoint
        // half-open intervals [lo, hi) and can never resolve to the same root.
        let mid_lo = state
            .n
            .checked_sub(1)
            .and_then(|n_prev| div.level(n_prev, state.l, state.s as usize, state.j).ok())
            .filter(|lv| lv.energy_cm < threshold)
            .map(|lv| {
                let nu_prev = (self.data.r_mu_cm.value / (threshold - lv.energy_cm)).sqrt();
                0.5 * (nu_prev + nu)
            })
            .unwrap_or(nu - 0.5);
        let mid_hi = div
            .level(state.n + 1, state.l, state.s as usize, state.j)
            .ok()
            .filter(|lv| lv.energy_cm < threshold)
            .map(|lv| {
                let nu_next = (self.data.r_mu_cm.value / (threshold - lv.energy_cm)).sqrt();
                0.5 * (nu + nu_next)
            })
            .unwrap_or(nu + 0.5);
        let domain_min = self.series_min_nu(state.l).unwrap_or(8.0);
        let lo = (nu - 0.5).max(mid_lo).max(8.0).max(domain_min);
        let hi = (nu + 0.5).min(mid_hi);
        let mut levels = if lo < hi { self.series_nu(state.l, f, lo, hi)? } else { Vec::new() };
        levels.retain(|lv| lv.nu >= lo && lv.nu < hi);
        let model = self.build_model(state.l, f)?;
        let (fj_terms, ls_terms, u_ls) = u_ls_to_fj_matrix(state.l, i, f);
        let use_model_u = !model.rotations.is_empty()
            && !model.has_pf_coupling()
            && model.thresholds_cm.len() == ls_terms.len()
            && model.open_channels.len() == fj_terms.len()
            && model.u_base.nrows() == u_ls.nrows()
            && model.u_base.ncols() == u_ls.ncols()
            && model.open_channels.iter().enumerate().all(|(r, ch)| {
                ch.idx == r
                    && ch.lr == state.l
                    && (ch.fc - fj_terms[r].0).abs() < 1.0e-6
                    && (ch.jr - fj_terms[r].1).abs() < 1.0e-6
            })
            && (0..u_ls.nrows()).all(|r| {
                (0..u_ls.ncols()).all(|c| (model.u_base[(r, c)] - u_ls[(r, c)]).abs() < 1.0e-12)
            });

        let term = (state.s as usize, state.j);
        let mut candidates = Vec::new();
        let mut weight_rows: Vec<Vec<f64>> = Vec::with_capacity(levels.len());
        let mut matching = Vec::new();
        for (root_idx, level) in levels.iter().enumerate() {
            let u_eff = use_model_u.then(|| model.eval_u(level.energy_cm));
            let raw_weights = ls_weights_with_frame(
                level.l,
                f,
                i,
                &level.open_channels,
                &level.channel_amps,
                u_eff.as_ref(),
            );
            weight_rows.push(raw_weights.iter().map(|&(_, w)| w).collect());
            let mut weights = raw_weights;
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
                matching.push(root_idx);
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
        // When an isolated principal-n window contains one root per allowed LSJ channel,
        // resolve strong hyperfine mixing via exact maximum-weight 1-to-1 bijection so two
        // heavily mixed states sharing an argmax never collide or swap labels.
        if levels.len() == ls_terms.len() {
            if let Some(term_col) = ls_terms.iter().position(|&t| t == term) {
                if let Some(perm) = unique_max_weight_bijection(&weight_rows) {
                    if let Some(root_idx) = perm.iter().position(|&col| col == term_col) {
                        if weight_rows[root_idx][term_col] >= 0.20 {
                            return Ok(levels[root_idx].clone());
                        }
                    }
                }
            }
        }
        ensure!(
            matching.len() == 1,
            "FJ label {} has {} matching roots near centroid nu={nu:.6}; candidate roots: {candidates}",
            state.display_label(),
            matching.len()
        );
        Ok(levels[matching[0]].clone())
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
        let domain_min = self.series_min_nu(l).unwrap_or(8.0);
        let (lo, hi) = if let Some(nt) = nu_target {
            self.check_series_domain(l, nt)?;
            ((nt - 0.5).max(8.0).max(domain_min), nt + 0.5)
        } else {
            let nf = n_int as f64;
            self.check_series_domain(l, nf)?;
            ((nf - 0.25).max(8.0).max(domain_min), nf + 1.1)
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

    /// Resolve a unique mixed odd-parity (`P` + `F`) `FJ` level closest to `nu_target` at fixed `f`,
    /// rejecting ambiguous near-ties or misses beyond `1e-2` in `nu`.
    pub fn find_odd_parity_level(&self, f: f64, nu_target: f64) -> Result<HyperfineMqdtLevel> {
        ensure!(
            nu_target.is_finite() && nu_target > 8.0,
            "odd-parity FJ lookup requires nu > 8.0 (got {nu_target})"
        );
        let lo = (nu_target - 0.5).max(8.0);
        let hi = nu_target + 0.5;
        let mut levels = self.series_odd_parity_nu(f, lo, hi)?;
        ensure!(
            !levels.is_empty(),
            "no odd-parity FJ MQDT level found for {} (F={f}) in nu=[{lo:.2}, {hi:.2}]",
            self.data.species
        );
        levels.sort_by(|a, b| (a.nu - nu_target).abs().total_cmp(&(b.nu - nu_target).abs()));
        let best = &levels[0];
        let best_dnu = (best.nu - nu_target).abs();
        ensure!(
            best_dnu <= 1.0e-2,
            "nearest odd-parity FJ root for {} (F={f}) is {:.4e} away from target nu={nu_target:.7} (got nu={:.7})",
            self.data.species,
            best_dnu,
            best.nu
        );
        if let Some(second) = levels.get(1) {
            let second_dnu = (second.nu - nu_target).abs();
            ensure!(
                second_dnu > best_dnu + 1.0e-5 && second_dnu >= 5.0 * best_dnu.max(1.0e-6),
                "ambiguous odd-parity FJ roots for {} (F={f}) near nu={nu_target:.7}: nu1={:.7} (dnu={best_dnu:.2e}) vs nu2={:.7} (dnu={second_dnu:.2e})",
                self.data.species,
                best.nu,
                second.nu
            );
        }
        Ok(levels.swap_remove(0))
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
}

#[cfg(all(test, feature = "embedded-data"))]
#[path = "unit_tests/hyperfine_mqdt.rs"]
mod tests;
