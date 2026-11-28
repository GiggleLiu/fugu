//! Two-atom Rydberg interaction engine: asymptotic van der Waals `C6`, resonant dipole-dipole `C3`,
//! blockade radius `R_b`, dominant Forster channels, and non-perturbative pair potential curves
//! `V(R, theta)` via exact angular-rotated dipole-dipole diagonalization.

use std::f64::consts::PI;

use nalgebra::DMatrix;
use serde::{Deserialize, Serialize};

use crate::alkali::AlkaliAtom;
use crate::angular::angular_e1_me;
use crate::constants::{l_letter, A0_UM, C3_AU_TO_GHZ_UM3, C6_AU_TO_GHZ_UM6, HA_TO_GHZ, HA_TO_MHZ};
use crate::numerov::radial_e1_rydberg;

/// Dominant pair-coupling Forster channel contributing to `C6`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ForsterChannel {
    pub state_a: String,
    pub state_b: String,
    pub defect_mhz: f64,
    pub c3_ghz_um3: f64,
    pub c6_contrib_ghz_um6: f64,
}

/// One distance point on a non-perturbative pair potential curve `V(R, theta)`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairCurvePoint {
    pub r_um: f64,
    pub energy_shift_mhz: f64,
    pub perturbative_c6_mhz: f64,
    pub target_overlap_sq: f64,
    pub dominant_admixture: String,
}

/// Complete two-atom interaction calculation for an alkali pair `|n l j m_j; n l j m_j>`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairInteractionResult {
    pub species: String,
    pub state: String,
    pub mj: f64,
    pub theta_deg: f64,
    pub c6_ghz_um6: f64,
    pub blockade_radius_um: f64,
    pub omega_mhz: f64,
    pub basis_size: usize,
    pub top_forster_channels: Vec<ForsterChannel>,
    pub curve: Vec<PairCurvePoint>,
}

/// Exact Wigner small-d rotation `d^(2)_{0, q}(theta)` for the dipole-dipole interaction tensor
/// at polar angle `theta` between the quantization axis `z` and interatomic vector `R`:
///
/// `V_dd(R, theta) = (1 / R^3) * sum_{q1, q2} C_{q1, q2}(theta) d^(1)_{q1} d^(2)_{q2}`.
///
/// Expressing `V_dd = (d1 . d2 - 3 (d1 . R_hat)(d2 . R_hat)) / R^3` in spherical basis `q in {-1, 0, +1}`
/// for `R_hat = (sin theta, 0, cos theta)` gives exact, transparent coefficients!
fn dd_angular_weight(q1: i32, q2: i32, theta_rad: f64) -> f64 {
    let ct = theta_rad.cos();
    let st = theta_rad.sin();
    // Spherical components of R_hat = (sin theta, 0, cos theta):
    // R_{+1} = -sin(theta) / sqrt(2),  R_0 = cos(theta),  R_{-1} = +sin(theta) / sqrt(2)
    // Scalar product d . R_hat = sum_q (-1)^q d_q R_{-q}:
    // For q = +1: (-1)^1 R_{-1} = -st / sqrt(2)
    // For q =  0: R_0 = ct
    // For q = -1: (-1)^{-1} R_{+1} = +st / sqrt(2)
    let r_dot = |q: i32| -> f64 {
        match q {
            1 => -st / std::f64::consts::SQRT_2,
            0 => ct,
            -1 => st / std::f64::consts::SQRT_2,
            _ => 0.0,
        }
    };
    let dot_term = if q1 + q2 == 0 {
        if q1 == 0 {
            1.0
        } else {
            -1.0
        }
    } else {
        0.0
    };
    dot_term - 3.0 * r_dot(q1) * r_dot(q2)
}

#[derive(Debug, Clone)]
struct PairState {
    n1: usize,
    l1: usize,
    j1: f64,
    n2: usize,
    l2: usize,
    j2: f64,
    defect_au: f64,
}

impl PairState {
    fn label(&self) -> String {
        let j1_2 = (2.0 * self.j1).round() as i32;
        let j2_2 = (2.0 * self.j2).round() as i32;
        format!(
            "{}{}{}/2 + {}{}{}/2",
            self.n1,
            l_letter(self.l1),
            j1_2,
            self.n2,
            l_letter(self.l2),
            j2_2
        )
    }
}

/// Compute asymptotic `C6`, dominant Forster resonances, blockade radius, and non-perturbative
/// pair potential curve `V(R, theta)` for two identical alkali atoms in `(n0, l0, j0, mj0)`.
#[allow(clippy::too_many_arguments)]
pub fn compute_pair_interaction(
    atom: &AlkaliAtom,
    n0: usize,
    l0: usize,
    j0: f64,
    mj0: f64,
    theta_deg: f64,
    r_min_um: f64,
    r_max_um: f64,
    steps: usize,
    omega_mhz: f64,
    dn_cut: usize,
) -> PairInteractionResult {
    let e0 = atom.energy_au(n0, l0, j0);
    let nu0 = 1.0 / (-2.0 * e0).max(1.0e-12).sqrt();
    let ad = atom.data.alpha_d_core_au.value;
    let theta_rad = theta_deg * PI / 180.0;

    // Collect single-atom dipole-coupled states reachable from (n0, l0, j0)
    let mut single_cands: Vec<(usize, usize, f64, f64, f64)> = Vec::new(); // (n, l, j, e_au, rad_e1)
    let n_lo = n0.saturating_sub(dn_cut).max(atom.data.n_base(0));
    let n_hi = n0 + dn_cut;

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
            for np in n_lo.max(atom.data.n_base(lp))..=n_hi {
                let ep = atom.energy_au(np, lp, jp);
                let nup = 1.0 / (-2.0 * ep).max(1.0e-12).sqrt();
                let rad = radial_e1_rydberg(nu0, l0, nup, lp, ad);
                if rad.abs() > 1.0e-2 {
                    single_cands.push((np, lp, jp, ep, rad));
                }
            }
        }
    }

    // Compute exact perturbative C6 and rank all dipole-coupled pair states for non-perturbative basis
    let mut c6_au = 0.0;
    let mut channel_scores: Vec<(f64, ForsterChannel)> = Vec::new();
    let mut coupled_states: Vec<(f64, PairState, f64)> = Vec::new(); // (|V|^2/|dE|, state, v_dd_au)

    for &(n1, l1, j1, e1, r1) in &single_cands {
        for &(n2, l2, j2, e2, r2) in &single_cands {
            let defect_au = (e1 + e2) - 2.0 * e0;
            if defect_au.abs() < 1.0e-12 {
                continue;
            }
            // Sum over accessible m1, m2 within Delta m in {-1, 0, +1}
            let mut ch_v2 = 0.0;
            for q1 in -1i32..=1 {
                let m1 = mj0 + q1 as f64;
                if m1.abs() > j1 + 1.0e-9 {
                    continue;
                }
                let a1 = angular_e1_me(l1, j1, m1, l0, j0, mj0, q1);
                if a1.abs() < 1.0e-12 {
                    continue;
                }
                for q2 in -1i32..=1 {
                    let m2 = mj0 + q2 as f64;
                    if m2.abs() > j2 + 1.0e-9 {
                        continue;
                    }
                    let w_ang = dd_angular_weight(q1, q2, theta_rad);
                    if w_ang.abs() < 1.0e-12 {
                        continue;
                    }
                    let a2 = angular_e1_me(l2, j2, m2, l0, j0, mj0, q2);
                    if a2.abs() < 1.0e-12 {
                        continue;
                    }
                    let v_dd = w_ang * a1 * r1 * a2 * r2;
                    let v2 = v_dd * v_dd;
                    ch_v2 += v2;
                    let weight = v2 / defect_au.abs();
                    coupled_states.push((
                        weight,
                        PairState { n1, l1, j1, n2, l2, j2, defect_au },
                        v_dd,
                    ));
                }
            }
            if ch_v2 > 1.0e-20 {
                // C6 = -sum |V_dd|^2 / Delta_E  (convention: repulsive shift V(R) = +C6 / R^6 when Delta_E < 0 -> C6 > 0)
                let c6_ch_au = -ch_v2 / defect_au;
                c6_au += c6_ch_au;
                let j1_2 = (2.0 * j1).round() as i32;
                let j2_2 = (2.0 * j2).round() as i32;
                channel_scores.push((
                    c6_ch_au.abs(),
                    ForsterChannel {
                        state_a: format!("{}{}{}/2", n1, l_letter(l1), j1_2),
                        state_b: format!("{}{}{}/2", n2, l_letter(l2), j2_2),
                        defect_mhz: defect_au * HA_TO_MHZ,
                        c3_ghz_um3: ch_v2.sqrt() * C3_AU_TO_GHZ_UM3,
                        c6_contrib_ghz_um6: c6_ch_au * C6_AU_TO_GHZ_UM6,
                    },
                ));
            }
        }
    }

    let c6_ghz_um6 = c6_au * C6_AU_TO_GHZ_UM6;
    let blockade_radius_um = if omega_mhz > 0.0 && c6_ghz_um6.abs() > 0.0 {
        (c6_ghz_um6.abs() * 1.0e3 / omega_mhz).powf(1.0 / 6.0)
    } else {
        0.0
    };

    channel_scores.sort_by(|a, b| b.0.total_cmp(&a.0));
    let top_forster_channels: Vec<ForsterChannel> =
        channel_scores.into_iter().take(8).map(|(_, c)| c).collect();

    // Build compact non-perturbative pair basis: target state (index 0) + top 70 dipole-coupled pair states
    coupled_states.sort_by(|a, b| b.0.total_cmp(&a.0));
    coupled_states.truncate(70);
    let dim = 1 + coupled_states.len();

    // Assemble R^-3 interaction matrix M_dd (exact target-to-coupled couplings + intra-coupled couplings!)
    let mut m_dd = DMatrix::<f64>::zeros(dim, dim);
    for (idx, &(_, _, v_dd)) in coupled_states.iter().enumerate() {
        m_dd[(0, idx + 1)] = v_dd;
        m_dd[(idx + 1, 0)] = v_dd;
    }

    // Evaluate non-perturbative pair potential curve V(R, theta) across r_min_um..=r_max_um
    let n_pts = steps.max(2);
    let mut curve = Vec::with_capacity(n_pts);
    for s in 0..n_pts {
        let t = (s as f64) / ((n_pts - 1) as f64);
        let r_um = r_min_um + t * (r_max_um - r_min_um);
        let r_au = r_um / A0_UM;
        let inv_r3 = 1.0 / (r_au * r_au * r_au);

        let mut h = &m_dd * inv_r3;
        for (idx, (_, ps, _)) in coupled_states.iter().enumerate() {
            h[(idx + 1, idx + 1)] = ps.defect_au;
        }
        let eig = h.symmetric_eigen();
        let mut best_col = 0usize;
        let mut best_ov = -1.0f64;
        for c in 0..dim {
            let ov = eig.eigenvectors[(0, c)].powi(2);
            if ov > best_ov {
                best_ov = ov;
                best_col = c;
            }
        }
        let e_shift_mhz = eig.eigenvalues[best_col] * HA_TO_MHZ;
        let pert_mhz = (c6_ghz_um6 * 1.0e3) / r_um.powi(6);

        // Identify strongest perturbing pair state in the eigenstate
        let mut max_adm = 0.0f64;
        let mut adm_lbl = "none".to_string();
        for (idx, (_, ps, _)) in coupled_states.iter().enumerate() {
            let w = eig.eigenvectors[(idx + 1, best_col)].powi(2);
            if w > max_adm {
                max_adm = w;
                adm_lbl = format!("{} ({:.1}%)", ps.label(), 100.0 * w);
            }
        }

        curve.push(PairCurvePoint {
            r_um,
            energy_shift_mhz: e_shift_mhz,
            perturbative_c6_mhz: pert_mhz,
            target_overlap_sq: best_ov,
            dominant_admixture: adm_lbl,
        });
    }

    let j2 = (2.0 * j0).round() as i32;
    let _ = HA_TO_GHZ;
    PairInteractionResult {
        species: atom.data.species.clone(),
        state: format!("{}{}{}/2", n0, l_letter(l0), j2),
        mj: mj0,
        theta_deg,
        c6_ghz_um6,
        blockade_radius_um,
        omega_mhz,
        basis_size: dim,
        top_forster_channels,
        curve,
    }
}

/// Compute resonant dipole-dipole coupling `C3` in `GHz * um^3` between
/// `|s0a, s0b>` and `|s1, s2>` at polar angle `theta_deg`.
#[allow(clippy::too_many_arguments)]
pub fn compute_resonant_c3(
    atom: &AlkaliAtom,
    s0a: (usize, usize, f64, f64),
    s0b: (usize, usize, f64, f64),
    s1: (usize, usize, f64, f64),
    s2: (usize, usize, f64, f64),
    theta_deg: f64,
) -> f64 {
    let ad = atom.data.alpha_d_core_au.value;
    let nu0a = atom.level(s0a.0, s0a.1, s0a.2).nu;
    let nu0b = atom.level(s0b.0, s0b.1, s0b.2).nu;
    let nu1 = atom.level(s1.0, s1.1, s1.2).nu;
    let nu2 = atom.level(s2.0, s2.1, s2.2).nu;
    let r1 = radial_e1_rydberg(nu0a, s0a.1, nu1, s1.1, ad);
    let r2 = radial_e1_rydberg(nu0b, s0b.1, nu2, s2.1, ad);

    let q1 = (s1.3 - s0a.3).round() as i32;
    let q2 = (s2.3 - s0b.3).round() as i32;
    let a1 = angular_e1_me(s1.1, s1.2, s1.3, s0a.1, s0a.2, s0a.3, q1);
    let a2 = angular_e1_me(s2.1, s2.2, s2.3, s0b.1, s0b.2, s0b.3, q2);
    let w = dd_angular_weight(q1, q2, theta_deg * PI / 180.0);
    (w * a1 * r1 * a2 * r2).abs() * C3_AU_TO_GHZ_UM3
}
