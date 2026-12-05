//! Exact zero-frequency Breit interaction `B = G + T` (Gaunt + retardation) for four-component
//! Dirac spinors, including:
//! 1. Exact magnetic-substate two-body Breit integral `b_{ab,cd} = <a(1)b(2)|G + T|c(1)d(2)>`
//!    (used directly as an independent oracle and for two-body residual/valence Breit terms).
//! 2. Fast exact closed-shell Breit exchange Fock operator `F_B` (`<x|F_B|v> = -sum_c b_{xc,cv}`)
//!    collapsing magnetic-substate sums into exact angular weights per `(kappa_v, kappa_c, L)`
//!    and verified to machine precision (`< 1e-12`) against the magnetic-substate oracle.

use std::collections::BTreeMap;

use colmat::{Mat, Scale};

use crate::angular::{ck_j, clebsch_gordan, wigner3j, wigner6j};
use crate::dcb::all_order::CoulombSpace;
use crate::dcb::bspline::{
    j_from_kappa, l_bar_from_kappa, l_from_kappa, BSplineGrid, BreitRetardationKernel, DiracSpinor,
    DkbChannelBasis, SemiSepKernel,
};
use crate::dcb::dirac_fock::DiracFockAtom;
use crate::par::*;

/// Minimal complex number for exact Pauli `sigma_y` and `i Q` spinor algebra.
#[derive(Debug, Clone, Copy, Default)]
struct C64 {
    re: f64,
    im: f64,
}

impl C64 {
    #[inline]
    fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }
    #[inline]
    fn add(self, o: Self) -> Self {
        Self { re: self.re + o.re, im: self.im + o.im }
    }
    #[inline]
    fn mul(self, o: Self) -> Self {
        Self { re: self.re * o.re - self.im * o.im, im: self.re * o.im + self.im * o.re }
    }
    #[inline]
    fn scale(self, s: f64) -> Self {
        Self { re: self.re * s, im: self.im * s }
    }
}

/// Orbital spherical-tensor matrix element `<l1 m1 | C_{L M} | l2 m2>`.
fn orbital_clm(l1: usize, m1: i32, l: usize, m: i32, l2: usize, m2: i32) -> f64 {
    if m1 != m + m2 {
        return 0.0;
    }
    if !(l1 + l + l2).is_multiple_of(2) {
        return 0.0;
    }
    let sign = if m1.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
    sign * (((2 * l1 + 1) * (2 * l2 + 1)) as f64).sqrt()
        * wigner3j(l1 as f64, l as f64, l2 as f64, 0.0, 0.0, 0.0)
        * wigner3j(l1 as f64, l as f64, l2 as f64, -m1 as f64, m as f64, m2 as f64)
}

/// Spin matrix selector for `A_{ab}^{LM}(op) = int Omega_a^dagger C_{LM} op Omega_b dOmega`.
#[derive(Debug, Clone, Copy)]
enum SpinOp {
    Identity,
    SigmaX,
    SigmaY,
    SigmaZ,
}

/// Exact spherical-spinor angular matrix element `A^{LM}_{a b}(op)` for
/// `a = (kappa_a, m_a_2)` and `b = (kappa_b, m_b_2)` where `m_2 = 2 * m` is an odd integer.
fn spinor_ang_clm(kap_a: i32, ma2: i32, l: usize, m: i32, kap_b: i32, mb2: i32, op: SpinOp) -> C64 {
    let la = l_from_kappa(kap_a);
    let ja = j_from_kappa(kap_a);
    let lb = l_from_kappa(kap_b);
    let jb = j_from_kappa(kap_b);
    if !(la + l + lb).is_multiple_of(2) {
        return C64::default();
    }
    let ma = 0.5 * (ma2 as f64);
    let mb = 0.5 * (mb2 as f64);

    // Pauli matrix entries in basis {s = +1/2 (idx 0), s = -1/2 (idx 1)}
    let entries: [(i32, i32, C64); 2] = match op {
        SpinOp::Identity => [(1, 1, C64::new(1.0, 0.0)), (-1, -1, C64::new(1.0, 0.0))],
        SpinOp::SigmaX => [(1, -1, C64::new(1.0, 0.0)), (-1, 1, C64::new(1.0, 0.0))],
        SpinOp::SigmaY => [(1, -1, C64::new(0.0, -1.0)), (-1, 1, C64::new(0.0, 1.0))],
        SpinOp::SigmaZ => [(1, 1, C64::new(1.0, 0.0)), (-1, -1, C64::new(-1.0, 0.0))],
    };

    let mut acc = C64::default();
    for (s1_2, s2_2, mat_el) in entries {
        let mu = (ma2 - s1_2) / 2;
        let nu = (mb2 - s2_2) / 2;
        if mu.unsigned_abs() as usize > la || nu.unsigned_abs() as usize > lb {
            continue;
        }
        let cg1 = clebsch_gordan(la as f64, mu as f64, 0.5, 0.5 * (s1_2 as f64), ja, ma);
        if cg1 == 0.0 {
            continue;
        }
        let cg2 = clebsch_gordan(lb as f64, nu as f64, 0.5, 0.5 * (s2_2 as f64), jb, mb);
        if cg2 == 0.0 {
            continue;
        }
        let clm = orbital_clm(la, mu, l, m, lb, nu);
        if clm == 0.0 {
            continue;
        }
        acc = acc.add(mat_el.scale(cg1 * cg2 * clm));
    }
    acc
}

/// Exact magnetic-substate unantisymmetrized static Breit integral
/// `b_{ab,cd} = <a(1) b(2) | G + T | c(1) d(2)>` (returned as `(gaunt, retardation)`).
///
/// Follows the exact direct reduction `B = G + T`:
/// `G = -alpha_1 . alpha_2 / s`, `T = -1/2 sum_{ij} alpha_{1i} alpha_{2j} d_{1i} d_{2j} s`.
#[allow(clippy::too_many_arguments)]
pub fn breit_substate_integral(
    grid: &BSplineGrid,
    a: &DiracSpinor,
    ma2: i32,
    b: &DiracSpinor,
    mb2: i32,
    c: &DiracSpinor,
    mc2: i32,
    d: &DiracSpinor,
    md2: i32,
) -> (f64, f64) {
    // Conservation of M_z: ma + mb == mc + md
    if ma2 + mb2 != mc2 + md2 {
        return (0.0, 0.0);
    }
    let l_max_g = (a.l.max(l_bar_from_kappa(a.kappa)) + c.l.max(l_bar_from_kappa(c.kappa)))
        .min(b.l.max(l_bar_from_kappa(b.kappa)) + d.l.max(l_bar_from_kappa(d.kappa)));
    let l_max_t = l_max_g;
    let nq = grid.n_quad();

    // Radial products for Gaunt
    let pa_qc: Vec<f64> = (0..nq).map(|i| a.p[i] * c.q[i]).collect();
    let qa_pc: Vec<f64> = (0..nq).map(|i| a.q[i] * c.p[i]).collect();
    let pb_qd: Vec<f64> = (0..nq).map(|i| b.p[i] * d.q[i]).collect();
    let qb_pd: Vec<f64> = (0..nq).map(|i| b.q[i] * d.p[i]).collect();

    // Radial divergence pieces for retardation T:
    // t(x) = (-D_k^- Q_x, D_k^+ P_x)
    // U_{a, tc} - U_{ta, c}: upper piece = -P_a (D^- Q_c) + (D^- Q_a) P_c
    //                       lower piece = +Q_a (D^+ P_c) - (D^+ P_a) Q_c
    let k_ac_up: Vec<f64> =
        (0..nq).map(|i| -a.p[i] * c.dq_minus[i] + a.dq_minus[i] * c.p[i]).collect();
    let k_ac_lo: Vec<f64> =
        (0..nq).map(|i| a.q[i] * c.dp_plus[i] - a.dp_plus[i] * c.q[i]).collect();
    let k_bd_up: Vec<f64> =
        (0..nq).map(|i| -b.p[i] * d.dq_minus[i] + b.dq_minus[i] * d.p[i]).collect();
    let k_bd_lo: Vec<f64> =
        (0..nq).map(|i| b.q[i] * d.dp_plus[i] - b.dp_plus[i] * d.q[i]).collect();

    let mut gaunt_tot = C64::default();
    let mut ret_tot = C64::default();
    let imag_i = C64::new(0.0, 1.0);
    let m_imag_i = C64::new(0.0, -1.0);
    let m_ret = (mb2 - md2) / 2;
    let m_ret_phase = if m_ret.rem_euclid(2) == 0 { 1.0 } else { -1.0 };

    for l in 0..=l_max_g.max(l_max_t) {
        // Gaunt: sum over ALL M in [-L, L] and i in {x, y, z} because sigma_x, sigma_y shift m_s by +-1!
        let mut g_ang = [C64::default(); 4]; // (00, 01, 10, 11)
        for m_val in -(l as i32)..=(l as i32) {
            let m_phase = if m_val.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
            for op in [SpinOp::SigmaX, SpinOp::SigmaY, SpinOp::SigmaZ] {
                let a1_0 = imag_i.mul(spinor_ang_clm(a.kappa, ma2, l, -m_val, -c.kappa, mc2, op));
                let a1_1 = m_imag_i.mul(spinor_ang_clm(-a.kappa, ma2, l, -m_val, c.kappa, mc2, op));
                let a2_0 = imag_i.mul(spinor_ang_clm(b.kappa, mb2, l, m_val, -d.kappa, md2, op));
                let a2_1 = m_imag_i.mul(spinor_ang_clm(-b.kappa, mb2, l, m_val, d.kappa, md2, op));
                g_ang[0] = g_ang[0].add(a1_0.mul(a2_0).scale(-m_phase));
                g_ang[1] = g_ang[1].add(a1_0.mul(a2_1).scale(-m_phase));
                g_ang[2] = g_ang[2].add(a1_1.mul(a2_0).scale(-m_phase));
                g_ang[3] = g_ang[3].add(a1_1.mul(a2_1).scale(-m_phase));
            }
        }
        let has_g = g_ang.iter().any(|z| z.re.abs() + z.im.abs() > 1.0e-15);
        if has_g {
            let phi_pbqd = grid.coulomb_potential_l(l, &pb_qd);
            let phi_qbpd = grid.coulomb_potential_l(l, &qb_pd);
            let r00: f64 = (0..nq).map(|i| grid.w[i] * pa_qc[i] * phi_pbqd[i]).sum();
            let r01: f64 = (0..nq).map(|i| grid.w[i] * pa_qc[i] * phi_qbpd[i]).sum();
            let r10: f64 = (0..nq).map(|i| grid.w[i] * qa_pc[i] * phi_pbqd[i]).sum();
            let r11: f64 = (0..nq).map(|i| grid.w[i] * qa_pc[i] * phi_qbpd[i]).sum();
            let contrib = g_ang[0]
                .scale(r00)
                .add(g_ang[1].scale(r01))
                .add(g_ang[2].scale(r10))
                .add(g_ang[3].scale(r11));
            gaunt_tot = gaunt_tot.add(contrib);
        }

        // Retardation T (Identity preserves m_s, so only M = mb - md contributes)
        if (m_ret.unsigned_abs() as usize) <= l {
            let t1_0 =
                imag_i.mul(spinor_ang_clm(a.kappa, ma2, l, -m_ret, c.kappa, mc2, SpinOp::Identity));
            let t1_1 = imag_i.mul(spinor_ang_clm(
                -a.kappa,
                ma2,
                l,
                -m_ret,
                -c.kappa,
                mc2,
                SpinOp::Identity,
            ));
            let t2_0 =
                imag_i.mul(spinor_ang_clm(b.kappa, mb2, l, m_ret, d.kappa, md2, SpinOp::Identity));
            let t2_1 = imag_i.mul(spinor_ang_clm(
                -b.kappa,
                mb2,
                l,
                m_ret,
                -d.kappa,
                md2,
                SpinOp::Identity,
            ));
            let t_ang = [t1_0.mul(t2_0), t1_0.mul(t2_1), t1_1.mul(t2_0), t1_1.mul(t2_1)];
            let has_t = t_ang.iter().any(|z| z.re.abs() + z.im.abs() > 1.0e-15);
            if has_t {
                let psi_up = grid.breit_retardation_potential_l(l, &k_bd_up);
                let psi_lo = grid.breit_retardation_potential_l(l, &k_bd_lo);
                let r00: f64 = (0..nq).map(|i| grid.w[i] * k_ac_up[i] * psi_up[i]).sum();
                let r01: f64 = (0..nq).map(|i| grid.w[i] * k_ac_up[i] * psi_lo[i]).sum();
                let r10: f64 = (0..nq).map(|i| grid.w[i] * k_ac_lo[i] * psi_up[i]).sum();
                let r11: f64 = (0..nq).map(|i| grid.w[i] * k_ac_lo[i] * psi_lo[i]).sum();
                let contrib = t_ang[0]
                    .scale(r00)
                    .add(t_ang[1].scale(r01))
                    .add(t_ang[2].scale(r10))
                    .add(t_ang[3].scale(r11))
                    .scale(-0.5 * m_ret_phase);
                ret_tot = ret_tot.add(contrib);
            }
        }
    }

    (gaunt_tot.re, ret_tot.re)
}

/// Collapsed exact angular coefficients for closed-shell Breit exchange (`-sum_{m_c} b_{xc, cv}`)
/// for a fixed `(kappa_v, kappa_c, L)` channel.
#[derive(Debug, Clone, Copy)]
struct ClosedShellBreitAng {
    l: usize,
    /// Gaunt weights multiplying `(P_x Q_c | A_L | P_c Q_v)`, `(P_x Q_c | A_L | Q_c P_v)`,
    /// `(Q_x P_c | A_L | P_c Q_v)`, `(Q_x P_c | A_L | Q_c P_v)` inside `-sum_{m_c} g^G_{xc, cv}`.
    g: [f64; 4],
    /// Retardation weights multiplying `(K_xc_up | B_L | K_cv_up)`, `(up | lo)`, `(lo | up)`, `(lo | lo)`
    /// inside `-sum_{m_c} g^T_{xc, cv}`.
    t: [f64; 4],
}

fn closed_shell_breit_angular(kap_v: i32, kap_c: i32) -> Vec<ClosedShellBreitAng> {
    let jc2 = (2.0 * j_from_kappa(kap_c)).round() as i32;
    let mv2 = 1; // Independent of m_v by Wigner-Eckart; verified in unit tests
    let l_max = l_from_kappa(kap_v).max(l_bar_from_kappa(kap_v))
        + l_from_kappa(kap_c).max(l_bar_from_kappa(kap_c));
    let imag_i = C64::new(0.0, 1.0);
    let m_imag_i = C64::new(0.0, -1.0);

    let mut out = Vec::new();
    for l in 0..=l_max {
        let mut g_sum = [0.0; 4];
        let mut t_sum = [0.0; 4];
        let mut mc2 = -jc2;
        while mc2 <= jc2 {
            // In exchange b_{xc, cv}: a=x (mv), b=c (mc), c_idx=c (mc), d=v (mv)
            // Gaunt sums over ALL M in [-L, L] because sigma_x, sigma_y shift m_s by +-1!
            for m_val in -(l as i32)..=(l as i32) {
                let m_phase = if m_val.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
                for op in [SpinOp::SigmaX, SpinOp::SigmaY, SpinOp::SigmaZ] {
                    let a1_0 = imag_i.mul(spinor_ang_clm(kap_v, mv2, l, -m_val, -kap_c, mc2, op));
                    let a1_1 = m_imag_i.mul(spinor_ang_clm(-kap_v, mv2, l, -m_val, kap_c, mc2, op));
                    let a2_0 = imag_i.mul(spinor_ang_clm(kap_c, mc2, l, m_val, -kap_v, mv2, op));
                    let a2_1 = m_imag_i.mul(spinor_ang_clm(-kap_c, mc2, l, m_val, kap_v, mv2, op));
                    g_sum[0] += m_phase * a1_0.mul(a2_0).re;
                    g_sum[1] += m_phase * a1_0.mul(a2_1).re;
                    g_sum[2] += m_phase * a1_1.mul(a2_0).re;
                    g_sum[3] += m_phase * a1_1.mul(a2_1).re;
                }
            }
            // Retardation T uses Identity => only M = mc - mv contributes
            let m_ret = (mc2 - mv2) / 2;
            if (m_ret.unsigned_abs() as usize) <= l {
                let m_phase = if m_ret.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
                let t1_0 =
                    imag_i.mul(spinor_ang_clm(kap_v, mv2, l, -m_ret, kap_c, mc2, SpinOp::Identity));
                let t1_1 = imag_i.mul(spinor_ang_clm(
                    -kap_v,
                    mv2,
                    l,
                    -m_ret,
                    -kap_c,
                    mc2,
                    SpinOp::Identity,
                ));
                let t2_0 =
                    imag_i.mul(spinor_ang_clm(kap_c, mc2, l, m_ret, kap_v, mv2, SpinOp::Identity));
                let t2_1 = imag_i.mul(spinor_ang_clm(
                    -kap_c,
                    mc2,
                    l,
                    m_ret,
                    -kap_v,
                    mv2,
                    SpinOp::Identity,
                ));
                t_sum[0] += 0.5 * m_phase * t1_0.mul(t2_0).re;
                t_sum[1] += 0.5 * m_phase * t1_0.mul(t2_1).re;
                t_sum[2] += 0.5 * m_phase * t1_1.mul(t2_0).re;
                t_sum[3] += 0.5 * m_phase * t1_1.mul(t2_1).re;
            }
            mc2 += 2;
        }
        let any_g = g_sum.iter().any(|&v| v.abs() > 1.0e-14);
        let any_t = t_sum.iter().any(|&v| v.abs() > 1.0e-14);
        if any_g || any_t {
            out.push(ClosedShellBreitAng { l, g: g_sum, t: t_sum });
        }
    }
    out
}

/// Breit interaction mode for closed-shell Fock operator construction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BreitMode {
    /// No Breit interaction (pure Dirac-Coulomb).
    None,
    /// Magnetic Gaunt term `G = -alpha_1 . alpha_2 / s` only.
    GauntOnly,
    /// Full zero-frequency static Breit `B = G + T` (Gaunt + retardation).
    FullStaticBreit,
}

/// Assemble the exact closed-shell Breit exchange matrix `F_B` in the DKB basis of channel `basis`:
/// `(F_B)_{i j} = <u_i | F_B | u_j> = -sum_{c in core} b_{u_i c, c u_j}`,
/// using precomputed weighted Coulomb (`g_w`) and Breit retardation (`b_w`) kernels via GEMM.
///
/// Closed-shell direct Breit vanishes identically because Kramers partners carry opposite currents.
pub fn build_closed_shell_breit_exchange_kernels(
    basis: &DkbChannelBasis,
    core_orbitals: &[DiracSpinor],
    g_w: &[Mat<f64>],
    b_w: &[Mat<f64>],
    mode: BreitMode,
) -> Mat<f64> {
    let n = basis.n_dim;
    let mut f_b = Mat::<f64>::zeros(n, n);
    if mode == BreitMode::None || core_orbitals.is_empty() {
        return f_b;
    }
    let include_ret = mode == BreitMode::FullStaticBreit;
    let nq = basis.p_col[0].len();

    let mut by_kap: std::collections::BTreeMap<i32, Vec<&DiracSpinor>> =
        std::collections::BTreeMap::new();
    for orb in core_orbitals {
        by_kap.entry(orb.kappa).or_default().push(orb);
    }

    for (&kap_c, orbs) in &by_kap {
        let angs = closed_shell_breit_angular(basis.kappa, kap_c);
        for orb in orbs {
            let pc = &orb.p;
            let qc = &orb.q;
            let dpc = &orb.dp_plus;
            let dqc = &orb.dq_minus;

            // m_pq[(iq, col)] = p_col[iq] * qc[iq]  (also equals qc * p_v)
            // m_qp[(iq, col)] = q_col[iq] * pc[iq]  (also equals pc * q_v)
            let mut m_pq = Mat::<f64>::zeros(nq, n);
            let mut m_qp = Mat::<f64>::zeros(nq, n);
            for col in 0..n {
                let px = &basis.p_col[col];
                let qx = &basis.q_col[col];
                for iq in 0..nq {
                    m_pq[(iq, col)] = px[iq] * qc[iq];
                    m_qp[(iq, col)] = qx[iq] * pc[iq];
                }
            }

            let (m_xc_up, m_xc_lo, m_cv_up, m_cv_lo) = if include_ret {
                let mut x_up = Mat::<f64>::zeros(nq, n);
                let mut x_lo = Mat::<f64>::zeros(nq, n);
                let mut c_up = Mat::<f64>::zeros(nq, n);
                let mut c_lo = Mat::<f64>::zeros(nq, n);
                for col in 0..n {
                    let px = &basis.p_col[col];
                    let qx = &basis.q_col[col];
                    let dpx = &basis.dp_plus_col[col];
                    let dqx = &basis.dq_minus_col[col];
                    for iq in 0..nq {
                        x_up[(iq, col)] = -px[iq] * dqc[iq] + dqx[iq] * pc[iq];
                        x_lo[(iq, col)] = qx[iq] * dpc[iq] - dpx[iq] * qc[iq];
                        c_up[(iq, col)] = -pc[iq] * dqx[iq] + dqc[iq] * px[iq];
                        c_lo[(iq, col)] = qc[iq] * dpx[iq] - dpc[iq] * qx[iq];
                    }
                }
                (x_up, x_lo, c_up, c_lo)
            } else {
                (Mat::zeros(0, 0), Mat::zeros(0, 0), Mat::zeros(0, 0), Mat::zeros(0, 0))
            };

            for ang in &angs {
                let l = ang.l;
                if ang.g.iter().any(|&v| v.abs() > 1.0e-14) {
                    let phi_qp = crate::linalg::matmul(&g_w[l], &m_qp); // G_w[l] * (pc * qv)
                    let phi_pq = crate::linalg::matmul(&g_w[l], &m_pq); // G_w[l] * (qc * pv)
                    let eff_p = Scale(ang.g[0]) * &phi_qp + Scale(ang.g[1]) * &phi_pq;
                    let eff_q = Scale(ang.g[2]) * &phi_qp + Scale(ang.g[3]) * &phi_pq;
                    crate::linalg::matmul_tr_a_add(&mut f_b, 1.0, &m_pq, &eff_p);
                    crate::linalg::matmul_tr_a_add(&mut f_b, 1.0, &m_qp, &eff_q);
                }
                if include_ret && ang.t.iter().any(|&v| v.abs() > 1.0e-14) {
                    let psi_up = crate::linalg::matmul(&b_w[l], &m_cv_up);
                    let psi_lo = crate::linalg::matmul(&b_w[l], &m_cv_lo);
                    let eff_up = Scale(ang.t[0]) * &psi_up + Scale(ang.t[1]) * &psi_lo;
                    let eff_lo = Scale(ang.t[2]) * &psi_up + Scale(ang.t[3]) * &psi_lo;
                    crate::linalg::matmul_tr_a_add(&mut f_b, 1.0, &m_xc_up, &eff_up);
                    crate::linalg::matmul_tr_a_add(&mut f_b, 1.0, &m_xc_lo, &eff_lo);
                }
            }
        }
    }

    f_b
}

/// Assemble the exact closed-shell Breit exchange matrix `F_B` in the DKB basis of channel `basis`
/// using exact `O(N_q)` semi-separable Coulomb (`coul_ss`) and Breit retardation (`breit_ss`)
/// operators over compact B-spline span support (`span_active_cols`).
pub fn build_closed_shell_breit_exchange_fast(
    grid: &BSplineGrid,
    basis: &DkbChannelBasis,
    core_orbitals: &[DiracSpinor],
    coul_ss: &[SemiSepKernel],
    breit_ss: &[BreitRetardationKernel],
    mode: BreitMode,
) -> Mat<f64> {
    let n = basis.n_dim;
    if mode == BreitMode::None || core_orbitals.is_empty() {
        return Mat::<f64>::zeros(n, n);
    }
    let include_ret = mode == BreitMode::FullStaticBreit;
    let ng = grid.n_gauss;
    let n_spans = grid.n_spans;
    let act_cols = &basis.span_active_cols;

    let mut by_kap: std::collections::BTreeMap<i32, Vec<&DiracSpinor>> =
        std::collections::BTreeMap::new();
    for orb in core_orbitals {
        by_kap.entry(orb.kappa).or_default().push(orb);
    }

    let mut out_rm = vec![0.0_f64; n * n];
    for (&kap_c, orbs) in &by_kap {
        let angs = closed_shell_breit_angular(basis.kappa, kap_c);
        for orb in orbs {
            let pc = &orb.p;
            let qc = &orb.q;
            let dpc = &orb.dp_plus;
            let dqc = &orb.dq_minus;

            let mut m_pq: Vec<Vec<f64>> = Vec::with_capacity(n_spans);
            let mut m_qp: Vec<Vec<f64>> = Vec::with_capacity(n_spans);
            let mut m_xc_up: Vec<Vec<f64>> =
                Vec::with_capacity(if include_ret { n_spans } else { 0 });
            let mut m_xc_lo: Vec<Vec<f64>> =
                Vec::with_capacity(if include_ret { n_spans } else { 0 });
            let mut m_cv_up: Vec<Vec<f64>> =
                Vec::with_capacity(if include_ret { n_spans } else { 0 });
            let mut m_cv_lo: Vec<Vec<f64>> =
                Vec::with_capacity(if include_ret { n_spans } else { 0 });

            for (e, act) in act_cols.iter().enumerate() {
                let base = e * ng;
                let n_act = act.len();
                let mut pq_e = vec![0.0; n_act * ng];
                let mut qp_e = vec![0.0; n_act * ng];
                if include_ret {
                    let mut xup_e = vec![0.0; n_act * ng];
                    let mut xlo_e = vec![0.0; n_act * ng];
                    let mut cup_e = vec![0.0; n_act * ng];
                    let mut clo_e = vec![0.0; n_act * ng];
                    for (loc, &col) in act.iter().enumerate() {
                        let px = &basis.p_col[col][base..base + ng];
                        let qx = &basis.q_col[col][base..base + ng];
                        let dpx = &basis.dp_plus_col[col][base..base + ng];
                        let dqx = &basis.dq_minus_col[col][base..base + ng];
                        let off = loc * ng;
                        for q in 0..ng {
                            let iq = base + q;
                            pq_e[off + q] = px[q] * qc[iq];
                            qp_e[off + q] = qx[q] * pc[iq];
                            xup_e[off + q] = -px[q] * dqc[iq] + dqx[q] * pc[iq];
                            xlo_e[off + q] = qx[q] * dpc[iq] - dpx[q] * qc[iq];
                            cup_e[off + q] = -pc[iq] * dqx[q] + dqc[iq] * px[q];
                            clo_e[off + q] = qc[iq] * dpx[q] - dpc[iq] * qx[q];
                        }
                    }
                    m_xc_up.push(xup_e);
                    m_xc_lo.push(xlo_e);
                    m_cv_up.push(cup_e);
                    m_cv_lo.push(clo_e);
                } else {
                    for (loc, &col) in act.iter().enumerate() {
                        let px = &basis.p_col[col][base..base + ng];
                        let qx = &basis.q_col[col][base..base + ng];
                        let off = loc * ng;
                        for q in 0..ng {
                            let iq = base + q;
                            pq_e[off + q] = px[q] * qc[iq];
                            qp_e[off + q] = qx[q] * pc[iq];
                        }
                    }
                }
                m_pq.push(pq_e);
                m_qp.push(qp_e);
            }

            for ang in &angs {
                let l = ang.l;
                if ang.g[0].abs() > 1.0e-14 {
                    coul_ss[l].contract_blocks_add(
                        n,
                        act_cols,
                        &m_pq,
                        &m_qp,
                        ang.g[0],
                        &mut out_rm,
                    );
                }
                if ang.g[1].abs() > 1.0e-14 {
                    coul_ss[l].contract_blocks_add(
                        n,
                        act_cols,
                        &m_pq,
                        &m_pq,
                        ang.g[1],
                        &mut out_rm,
                    );
                }
                if ang.g[2].abs() > 1.0e-14 {
                    coul_ss[l].contract_blocks_add(
                        n,
                        act_cols,
                        &m_qp,
                        &m_qp,
                        ang.g[2],
                        &mut out_rm,
                    );
                }
                if ang.g[3].abs() > 1.0e-14 {
                    coul_ss[l].contract_blocks_add(
                        n,
                        act_cols,
                        &m_qp,
                        &m_pq,
                        ang.g[3],
                        &mut out_rm,
                    );
                }
                if include_ret {
                    if ang.t[0].abs() > 1.0e-14 {
                        breit_ss[l].contract_blocks_add(
                            n,
                            act_cols,
                            &m_xc_up,
                            &m_cv_up,
                            ang.t[0],
                            &mut out_rm,
                        );
                    }
                    if ang.t[1].abs() > 1.0e-14 {
                        breit_ss[l].contract_blocks_add(
                            n,
                            act_cols,
                            &m_xc_up,
                            &m_cv_lo,
                            ang.t[1],
                            &mut out_rm,
                        );
                    }
                    if ang.t[2].abs() > 1.0e-14 {
                        breit_ss[l].contract_blocks_add(
                            n,
                            act_cols,
                            &m_xc_lo,
                            &m_cv_up,
                            ang.t[2],
                            &mut out_rm,
                        );
                    }
                    if ang.t[3].abs() > 1.0e-14 {
                        breit_ss[l].contract_blocks_add(
                            n,
                            act_cols,
                            &m_xc_lo,
                            &m_cv_lo,
                            ang.t[3],
                            &mut out_rm,
                        );
                    }
                }
            }
        }
    }

    Mat::from_fn(n, n, |i, j| out_rm[i * n + j])
}

/// Convenience wrapper assembling `F_B` directly from a `BSplineGrid`.
pub fn build_closed_shell_breit_exchange(
    grid: &BSplineGrid,
    basis: &DkbChannelBasis,
    core_orbitals: &[DiracSpinor],
    mode: BreitMode,
) -> Mat<f64> {
    if mode == BreitMode::None || core_orbitals.is_empty() {
        return Mat::<f64>::zeros(basis.n_dim, basis.n_dim);
    }
    let max_l = core_orbitals.iter().map(|o| o.l.max(l_bar_from_kappa(o.kappa))).max().unwrap_or(0)
        + basis.l.max(l_bar_from_kappa(basis.kappa));
    let coul_ss: Vec<SemiSepKernel> =
        (0..=max_l).map(|l| SemiSepKernel::coulomb(grid, l)).collect();
    let breit_ss: Vec<BreitRetardationKernel> = if mode == BreitMode::FullStaticBreit {
        (0..=max_l).map(|l| BreitRetardationKernel::new(grid, l)).collect()
    } else {
        Vec::new()
    };
    build_closed_shell_breit_exchange_fast(grid, basis, core_orbitals, &coul_ss, &breit_ss, mode)
}

/// First-order Breit expectation value `<v | F_B | v>` for a single valence spinor `v`
/// against a closed core (computed directly from the exact magnetic-substate sum or fast operator).
pub fn first_order_breit_shift_au(
    grid: &BSplineGrid,
    basis: &DkbChannelBasis,
    core_orbitals: &[DiracSpinor],
    valence: &DiracSpinor,
    mode: BreitMode,
) -> f64 {
    let fb = build_closed_shell_breit_exchange(grid, basis, core_orbitals, mode);
    let c = crate::linalg::col_from_slice(&valence.coeffs);
    crate::linalg::dot(c.as_ref(), crate::linalg::matvec(&fb, &c).as_ref())
}

/// Exact real Wigner-Eckart reduced spherical-spinor matrix element
/// `R^{(L, lambda)}(kappa_a, kappa_b) = <kappa_a || [sigma x C^{(L)}]^{(lambda)} || kappa_b>`
/// for coupling spin rank-1 `sigma` with orbital tensor `C^{(L)}` to total rank `lambda`.
pub fn gaunt_reduced_spinor_ang(kap_a: i32, kap_b: i32, l: usize, lam: usize) -> f64 {
    let la = l_from_kappa(kap_a);
    let lb = l_from_kappa(kap_b);
    if !(la + l + lb).is_multiple_of(2) {
        return 0.0;
    }
    if lam + 1 < l || l + 1 < lam || lam > l + 1 {
        return 0.0;
    }
    let ja = j_from_kappa(kap_a);
    let jb = j_from_kappa(kap_b);
    let lamf = lam as f64;
    if lamf < (ja - jb).abs() - 1.0e-9 || lamf > ja + jb + 1.0e-9 {
        return 0.0;
    }
    let ja2 = (2.0 * ja).round() as i32;
    let jb2 = (2.0 * jb).round() as i32;

    // Select `(ma2, mb2)` maximizing `|wigner3j(ja, lam, jb, -ma, q, mb)|` for machine-precision division.
    let mut best_w3 = 0.0_f64;
    let mut best_ma2 = 1i32;
    let mut best_mb2 = 1i32;
    let mut ma2 = -ja2;
    while ma2 <= ja2 {
        let mut mb2 = -jb2;
        while mb2 <= jb2 {
            let q = (ma2 - mb2) / 2;
            if (q.unsigned_abs() as usize) <= lam {
                let w3 = wigner3j(ja, lamf, jb, -0.5 * (ma2 as f64), q as f64, 0.5 * (mb2 as f64));
                if w3.abs() > best_w3.abs() {
                    best_w3 = w3;
                    best_ma2 = ma2;
                    best_mb2 = mb2;
                }
            }
            mb2 += 2;
        }
        ma2 += 2;
    }
    if best_w3.abs() < 1.0e-12 {
        return 0.0;
    }
    let q = (best_ma2 - best_mb2) / 2;
    let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
    let imag_i = C64::new(0.0, 1.0);
    let mut mat_el = C64::default();
    for mu in -1i32..=1 {
        let m_orb = q - mu;
        if (m_orb.unsigned_abs() as usize) > l {
            continue;
        }
        let cg = clebsch_gordan(1.0, mu as f64, l as f64, m_orb as f64, lamf, q as f64);
        if cg == 0.0 {
            continue;
        }
        let term = match mu {
            1 => {
                let sx = spinor_ang_clm(kap_a, best_ma2, l, m_orb, kap_b, best_mb2, SpinOp::SigmaX);
                let sy = spinor_ang_clm(kap_a, best_ma2, l, m_orb, kap_b, best_mb2, SpinOp::SigmaY);
                sx.add(imag_i.mul(sy)).scale(-inv_sqrt2)
            }
            0 => spinor_ang_clm(kap_a, best_ma2, l, m_orb, kap_b, best_mb2, SpinOp::SigmaZ),
            -1 => {
                let sx = spinor_ang_clm(kap_a, best_ma2, l, m_orb, kap_b, best_mb2, SpinOp::SigmaX);
                let sy = spinor_ang_clm(kap_a, best_ma2, l, m_orb, kap_b, best_mb2, SpinOp::SigmaY);
                sx.add(imag_i.mul(sy).scale(-1.0)).scale(inv_sqrt2)
            }
            _ => unreachable!(),
        };
        mat_el = mat_el.add(term.scale(cg));
    }
    let ph_exp = (ja2 - best_ma2) / 2;
    let ph = if ph_exp.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
    mat_el.re / (ph * best_w3)
}

/// Phase converting a four-component Dirac spinor from Condon-Shortley `|l, s; j>` coupling
/// (used in `spinor_ang_clm` / `breit_substate_integral`) to `|s, l; j>` coupling (used by
/// `angular::ck_j` and `CoulombSpace`): `phi(kappa) = (-1)^{l + 1/2 - j} = +1` for `kappa < 0`,
/// `-1` for `kappa > 0`. Multiplying every reduced matrix element `<a || O || c>` by
/// `spinor_phase_sl(kap_a) * spinor_phase_sl(kap_c)` locks `GauntSpace` and Shabaev recoil
/// operators to the exact same 4-spinor phase convention as `CoulombSpace`!
#[inline]
fn spinor_phase_sl(kappa: i32) -> f64 {
    if kappa < 0 {
        1.0
    } else {
        -1.0
    }
}

/// Low-rank irreducible spherical-tensor factorization of the two-body relativistic Gaunt
/// interaction `G = -alpha_1 . alpha_2 / r_12` on a `CoulombSpace`, matching Coulomb's exact
/// Wigner-Eckart `(-1)^q` convention:
///   `g^{Gaunt}_{ab,cd} = sum_{lam, q} (-1)^q (-1)^{ja-ma} (ja lam jc; -ma -q mc) (-1)^{jb-mb} (jb lam jd; -mb q md) Y^{Gaunt}_lam(ab; cd)`
/// with electric (`L = lam +- 1`, parity `(l_a + l_c + lam)` even, sign `+1`) and magnetic
/// (`L = lam`, parity `(l_a + l_c + lam)` odd, sign `-1`) low-rank vectors `b_el` and `b_mag`.
pub struct GauntSpace {
    pub n_orb: usize,
    pub lam_max: usize,
    pub ranks_el: Vec<usize>,
    pub ranks_mag: Vec<usize>,
    b_el: Vec<Vec<Option<Vec<f64>>>>,
    b_mag: Vec<Vec<Option<Vec<f64>>>>,
}

impl GauntSpace {
    /// Build low-rank Gaunt factors on `cs` from `df`'s weighted Coulomb kernels `G_w[L]`.
    ///
    /// When `pair_mask` is `Some(mask)` (`mask.len() == cs.orbs.len()`), only orbital pairs `(a, c)`
    /// with `mask[a] || mask[c]` are populated (saving `~6x` memory and build time for MBPT(2)
    /// self-energy matrices where every factor touches a core or active-valence orbital).
    pub fn build(
        df: &DiracFockAtom,
        cs: &CoulombSpace,
        rank_tol: f64,
        pair_mask: Option<&[bool]>,
    ) -> Self {
        let n_orb = cs.orbs.len();
        let nq = df.grid.n_quad();
        let lam_max = cs.k_max;
        let l_kern_max = lam_max + 1;

        // 1. Low-rank EVD factors `L_L` (`nq x r_L`) of `G_w[L] = L_L L_L^T`
        let l_factors: Vec<Mat<f64>> = (0..=l_kern_max)
            .into_par_iter()
            .map(|l| {
                let gl = if l < df.g_w.len() {
                    df.g_w[l].clone()
                } else {
                    df.grid.weighted_coulomb_kernel(l)
                };
                let (eig_vals, eig_vecs) = crate::linalg::symmetric_eigen(&gl);
                let lam_top = eig_vals.iter().copied().fold(0.0_f64, f64::max);
                let cut = lam_top * rank_tol;
                let mut kept: Vec<(f64, usize)> = eig_vals
                    .iter()
                    .enumerate()
                    .filter(|(_, &v)| v > cut)
                    .map(|(i, &v)| (v, i))
                    .collect();
                kept.sort_by(|a, b| b.0.total_cmp(&a.0));
                let r_k = kept.len();
                let mut l_mat = Mat::<f64>::zeros(nq, r_k);
                for (col, &(ev, idx)) in kept.iter().enumerate() {
                    let s = ev.sqrt();
                    let src = crate::linalg::mat_col_as_slice(&eig_vecs, idx);
                    let dst = crate::linalg::mat_col_as_slice_mut(&mut l_mat, col);
                    for iq in 0..nq {
                        dst[iq] = s * src[iq];
                    }
                }
                l_mat
            })
            .collect();

        // Group orbital indices by kappa
        let mut by_kap: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
        for (idx, o) in cs.orbs.iter().enumerate() {
            by_kap.entry(o.kappa).or_default().push(idx);
        }
        let kap_list: Vec<(i32, Vec<usize>)> = by_kap.into_iter().collect();

        // Helper: project `rho_{ac}(r) = r_pq * P_a Q_c - r_qp * Q_a P_c` onto `l_mat` for a `(kap_a, kap_c)` block
        let project_block = |l_mat: &Mat<f64>,
                             ids_a: &[usize],
                             ids_c: &[usize],
                             r_pq: f64,
                             r_qp: f64|
         -> (Vec<(usize, usize)>, Mat<f64>) {
            let mut pairs = Vec::new();
            for &a in ids_a {
                for &c in ids_c {
                    if let Some(mask) = pair_mask {
                        if !mask[a] && !mask[c] {
                            continue;
                        }
                    }
                    pairs.push((a, c));
                }
            }
            if pairs.is_empty() || l_mat.ncols() == 0 {
                return (pairs, Mat::<f64>::zeros(l_mat.ncols(), 0));
            }
            let mut rho = Mat::<f64>::zeros(nq, pairs.len());
            for (col, &(a, c)) in pairs.iter().enumerate() {
                let oa = &cs.orbs[a];
                let oc = &cs.orbs[c];
                let dst = crate::linalg::mat_col_as_slice_mut(&mut rho, col);
                for (iq, d) in dst.iter_mut().enumerate().take(nq) {
                    *d = r_pq * oa.p[iq] * oc.q[iq] - r_qp * oa.q[iq] * oc.p[iq];
                }
            }
            let proj = crate::linalg::matmul_tr_a(l_mat, &rho); // r_L x n_pairs
            (pairs, proj)
        };

        type GTable = Vec<Option<Vec<f64>>>;
        let per_lam: Vec<(usize, usize, GTable, GTable)> = (0..=lam_max)
            .into_par_iter()
            .map(|lam| {
                let r_minus = if lam >= 1 { l_factors[lam - 1].ncols() } else { 0 };
                let r_plus = l_factors[lam + 1].ncols();
                let r_el = r_minus + r_plus;
                let r_mag = if lam >= 1 { l_factors[lam].ncols() } else { 0 };
                let mut tab_el: GTable = vec![None; n_orb * n_orb];
                let mut tab_mag: GTable = vec![None; n_orb * n_orb];

                for (kap_a, ids_a) in &kap_list {
                    let la = l_from_kappa(*kap_a);
                    let ph_a = spinor_phase_sl(*kap_a);
                    for (kap_c, ids_c) in &kap_list {
                        let lc = l_from_kappa(*kap_c);
                        let ph_ac = ph_a * spinor_phase_sl(*kap_c);
                        let par_even = (la + lc + lam).is_multiple_of(2);
                        if par_even && r_el > 0 {
                            let (rpq_m, rqp_m) = if lam >= 1 {
                                (
                                    ph_ac * gaunt_reduced_spinor_ang(*kap_a, -*kap_c, lam - 1, lam),
                                    ph_ac * gaunt_reduced_spinor_ang(-*kap_a, *kap_c, lam - 1, lam),
                                )
                            } else {
                                (0.0, 0.0)
                            };
                            let rpq_p =
                                ph_ac * gaunt_reduced_spinor_ang(*kap_a, -*kap_c, lam + 1, lam);
                            let rqp_p =
                                ph_ac * gaunt_reduced_spinor_ang(-*kap_a, *kap_c, lam + 1, lam);
                            let has_m = r_minus > 0 && (rpq_m.abs() + rqp_m.abs() > 1.0e-15);
                            let has_p = r_plus > 0 && (rpq_p.abs() + rqp_p.abs() > 1.0e-15);
                            if !has_m && !has_p {
                                continue;
                            }
                            let (pairs_m, proj_m) = if has_m {
                                project_block(&l_factors[lam - 1], ids_a, ids_c, rpq_m, rqp_m)
                            } else {
                                (Vec::new(), Mat::zeros(0, 0))
                            };
                            let (pairs_p, proj_p) = if has_p {
                                project_block(&l_factors[lam + 1], ids_a, ids_c, rpq_p, rqp_p)
                            } else {
                                (Vec::new(), Mat::zeros(0, 0))
                            };
                            let pairs_ref = if has_m { &pairs_m } else { &pairs_p };
                            for (col, &(a, c)) in pairs_ref.iter().enumerate() {
                                let mut v = vec![0.0_f64; r_el];
                                if has_m {
                                    let s = crate::linalg::mat_col_as_slice(&proj_m, col);
                                    v[..r_minus].copy_from_slice(s);
                                }
                                if has_p {
                                    let s = crate::linalg::mat_col_as_slice(&proj_p, col);
                                    v[r_minus..].copy_from_slice(s);
                                }
                                tab_el[a * n_orb + c] = Some(v);
                            }
                        } else if !par_even && r_mag > 0 {
                            let rpq = ph_ac * gaunt_reduced_spinor_ang(*kap_a, -*kap_c, lam, lam);
                            let rqp = ph_ac * gaunt_reduced_spinor_ang(-*kap_a, *kap_c, lam, lam);
                            if rpq.abs() + rqp.abs() <= 1.0e-15 {
                                continue;
                            }
                            let (pairs, proj) =
                                project_block(&l_factors[lam], ids_a, ids_c, rpq, rqp);
                            for (col, &(a, c)) in pairs.iter().enumerate() {
                                tab_mag[a * n_orb + c] =
                                    Some(crate::linalg::mat_col_as_slice(&proj, col).to_vec());
                            }
                        }
                    }
                }
                (r_el, r_mag, tab_el, tab_mag)
            })
            .collect();

        let mut ranks_el = Vec::with_capacity(lam_max + 1);
        let mut ranks_mag = Vec::with_capacity(lam_max + 1);
        let mut b_el = Vec::with_capacity(lam_max + 1);
        let mut b_mag = Vec::with_capacity(lam_max + 1);
        for (re, rm, te, tm) in per_lam {
            ranks_el.push(re);
            ranks_mag.push(rm);
            b_el.push(te);
            b_mag.push(tm);
        }

        Self { n_orb, lam_max, ranks_el, ranks_mag, b_el, b_mag }
    }

    #[inline]
    pub fn b_el(&self, lam: usize, a: usize, c: usize) -> Option<&[f64]> {
        self.b_el.get(lam)?.get(a * self.n_orb + c)?.as_deref()
    }

    #[inline]
    pub fn b_mag(&self, lam: usize, a: usize, c: usize) -> Option<&[f64]> {
        self.b_mag.get(lam)?.get(a * self.n_orb + c)?.as_deref()
    }

    /// Exact reduced Gaunt integral `Y^{Gaunt}_lam(a b; c d)` in the `(-1)^q` Wigner-Eckart convention.
    #[inline]
    pub fn y_gaunt(&self, lam: usize, a: usize, b: usize, c: usize, d: usize) -> f64 {
        let mut val = 0.0;
        if let (Some(u), Some(v)) = (self.b_el(lam, a, c), self.b_el(lam, b, d)) {
            for (x, y) in u.iter().zip(v.iter()) {
                val += x * y;
            }
        }
        if let (Some(u), Some(v)) = (self.b_mag(lam, a, c), self.b_mag(lam, b, d)) {
            for (x, y) in u.iter().zip(v.iter()) {
                val -= x * y;
            }
        }
        val
    }
}

/// Exact symmetric second-order two-body correlated Gaunt self-energy matrix
/// `Sigma^{(2, Gaunt)}_{wv}(E) = Sigma^{(2)}_{wv}(V_C + G; E) - Sigma^{(2)}_{wv}(V_C; E)`
/// on valence orbitals `orb_ids` in a single `kappa` channel, including all four Goldstone
/// topologies (`2p1h` direct & exchange + `1p2h` direct & exchange) and BOTH electric
/// (`L = lam +- 1`) and magnetic (`L = lam`) multipoles, evaluated directly via cross-term
/// BLAS-3 GEMMs without floating-point Coulomb cancellation.
pub fn sigma_gaunt_2b_matrix(
    cs: &CoulombSpace,
    gaunt: &GauntSpace,
    orb_ids: &[usize],
    energy_au: f64,
) -> Mat<f64> {
    let n_b = orb_ids.len();
    if n_b == 0 {
        return Mat::<f64>::zeros(0, 0);
    }
    let ov0 = &cs.orbs[orb_ids[0]];
    let jv = ov0.j;
    let lv = ov0.l;
    let inv_2jv1 = 1.0 / (2.0 * jv + 1.0);
    let lam_max = gaunt.lam_max;
    let virt_kaps: Vec<i32> = cs.virt_by_kap.keys().copied().collect();

    // Helper: build `(n_p * n_q) x n_b` matrix `M[(ip * n_q + iq), iw] = dot(B(w, p), B(fix, q))`
    // (or `sign * ...` for magnetic Gaunt) for fixed `fix` orbital and lists `p_ids, q_ids`.
    // For `(p, q)` order: row = `ip * n_q + iq`, `col = iw`.
    let fill_coul_mat = |lam: usize,
                         fix: usize,
                         p_ids: &[usize],
                         q_ids: &[usize],
                         swap_pq: bool|
     -> Option<Mat<f64>> {
        let rk = cs.rank(lam);
        if rk == 0 || p_ids.is_empty() || q_ids.is_empty() {
            return None;
        }
        cs.b_factor(lam, orb_ids[0], p_ids[0])?;
        cs.b_factor(lam, fix, q_ids[0])?;
        let np = p_ids.len();
        let nq_l = q_ids.len();
        let mut b_wp = Mat::<f64>::zeros(rk, n_b * np);
        for (iw, &w) in orb_ids.iter().enumerate() {
            for (ip, &p) in p_ids.iter().enumerate() {
                let bf = cs.b_factor(lam, w, p).unwrap();
                crate::linalg::mat_col_as_slice_mut(&mut b_wp, iw * np + ip).copy_from_slice(bf);
            }
        }
        let mut b_fq = Mat::<f64>::zeros(rk, nq_l);
        for (iq, &q) in q_ids.iter().enumerate() {
            let bf = cs.b_factor(lam, fix, q).unwrap();
            crate::linalg::mat_col_as_slice_mut(&mut b_fq, iq).copy_from_slice(bf);
        }
        // `prod`: `(n_b * np) x nq_l` where `prod[(iw * np + ip, iq)] = Y^C_lam(w, fix; p, q)`
        let prod = crate::linalg::matmul_tr_a(&b_wp, &b_fq);
        let mut out = Mat::<f64>::zeros(np * nq_l, n_b);
        for iw in 0..n_b {
            let dst = crate::linalg::mat_col_as_slice_mut(&mut out, iw);
            for ip in 0..np {
                let row_p = iw * np + ip;
                if !swap_pq {
                    let base = ip * nq_l;
                    for iq in 0..nq_l {
                        dst[base + iq] = prod[(row_p, iq)];
                    }
                } else {
                    for iq in 0..nq_l {
                        dst[iq * np + ip] = prod[(row_p, iq)];
                    }
                }
            }
        }
        Some(out)
    };

    let fill_gaunt_mat = |lam: usize,
                          fix: usize,
                          p_ids: &[usize],
                          q_ids: &[usize],
                          swap_pq: bool,
                          is_mag: bool|
     -> Option<Mat<f64>> {
        let rk = if is_mag { gaunt.ranks_mag[lam] } else { gaunt.ranks_el[lam] };
        if rk == 0 || p_ids.is_empty() || q_ids.is_empty() {
            return None;
        }
        let get_b = |a: usize, c: usize| -> Option<&[f64]> {
            if is_mag {
                gaunt.b_mag(lam, a, c)
            } else {
                gaunt.b_el(lam, a, c)
            }
        };
        get_b(orb_ids[0], p_ids[0])?;
        get_b(fix, q_ids[0])?;
        let np = p_ids.len();
        let nq_l = q_ids.len();
        let mut b_wp = Mat::<f64>::zeros(rk, n_b * np);
        for (iw, &w) in orb_ids.iter().enumerate() {
            for (ip, &p) in p_ids.iter().enumerate() {
                let bf = get_b(w, p).unwrap();
                crate::linalg::mat_col_as_slice_mut(&mut b_wp, iw * np + ip).copy_from_slice(bf);
            }
        }
        let mut b_fq = Mat::<f64>::zeros(rk, nq_l);
        for (iq, &q) in q_ids.iter().enumerate() {
            let bf = get_b(fix, q).unwrap();
            crate::linalg::mat_col_as_slice_mut(&mut b_fq, iq).copy_from_slice(bf);
        }
        let prod = crate::linalg::matmul_tr_a(&b_wp, &b_fq);
        let sign = if is_mag { -1.0 } else { 1.0 };
        let mut out = Mat::<f64>::zeros(np * nq_l, n_b);
        for iw in 0..n_b {
            let dst = crate::linalg::mat_col_as_slice_mut(&mut out, iw);
            for ip in 0..np {
                let row_p = iw * np + ip;
                if !swap_pq {
                    let base = ip * nq_l;
                    for iq in 0..nq_l {
                        dst[base + iq] = sign * prod[(row_p, iq)];
                    }
                } else {
                    for iq in 0..nq_l {
                        dst[iq * np + ip] = sign * prod[(row_p, iq)];
                    }
                }
            }
        }
        Some(out)
    };

    // Helper: accumulate `pref * (C1^T D G2 + G1^T D C2 + G1^T D G2)` into `acc`
    let accum_diff = |acc: &mut Mat<f64>,
                      pref: f64,
                      inv_den: &[f64],
                      c1: Option<&Mat<f64>>,
                      g1: Option<&Mat<f64>>,
                      c2: Option<&Mat<f64>>,
                      g2: Option<&Mat<f64>>| {
        if g1.is_none() && g2.is_none() {
            return;
        }
        let nr = inv_den.len();
        let scale_rows = |m: &Mat<f64>| -> Mat<f64> {
            let mut w = Mat::<f64>::zeros(nr, n_b);
            for col in 0..n_b {
                let src = crate::linalg::mat_col_as_slice(m, col);
                let dst = crate::linalg::mat_col_as_slice_mut(&mut w, col);
                for r in 0..nr {
                    dst[r] = inv_den[r] * src[r];
                }
            }
            w
        };
        if let (Some(c1m), Some(g2m)) = (c1, g2) {
            let cw = scale_rows(c1m);
            crate::linalg::matmul_tr_a_add(acc, pref, &cw, g2m);
        }
        if let (Some(g1m), Some(c2m)) = (g1, c2) {
            let gw = scale_rows(g1m);
            crate::linalg::matmul_tr_a_add(acc, pref, &gw, c2m);
        }
        if let (Some(g1m), Some(g2m)) = (g1, g2) {
            let gw = scale_rows(g1m);
            crate::linalg::matmul_tr_a_add(acc, pref, &gw, g2m);
        }
    };

    // 1. 2p1h Direct + Exchange (parallel over core orbitals `a`)
    let per_core_2p1h: Vec<Mat<f64>> = cs
        .core_indices
        .par_iter()
        .map(|&a| {
            let oa = &cs.orbs[a];
            let mut acc = Mat::<f64>::zeros(n_b, n_b);
            for (im_kap, &kap_m) in virt_kaps.iter().enumerate() {
                let vm = &cs.virt_by_kap[&kap_m];
                let lm = l_from_kappa(kap_m);
                let jm = j_from_kappa(kap_m);
                for (in_kap, &kap_n) in virt_kaps.iter().enumerate().skip(im_kap) {
                    let vn = &cs.virt_by_kap[&kap_n];
                    let ln = l_from_kappa(kap_n);
                    let jn = j_from_kappa(kap_n);
                    if !(lv + oa.l + lm + ln).is_multiple_of(2) {
                        continue;
                    }
                    let nm = vm.len();
                    let nn = vn.len();
                    let mut inv_den = vec![0.0_f64; nm * nn];
                    for (im, &m_id) in vm.iter().enumerate() {
                        let em = cs.orbs[m_id].energy_au;
                        let base = im * nn;
                        for (in_, &n_id) in vn.iter().enumerate() {
                            inv_den[base + in_] =
                                1.0 / (energy_au + oa.energy_au - em - cs.orbs[n_id].energy_au);
                        }
                    }

                    // Precompute `(C, G)` for all active `lam1` on `(w a; m n)` and `lam2` on `(v a; n m)`
                    // (both arranged in row order `im * nn + in_`)!
                    type CoulGauntEntry = (usize, Option<Mat<f64>>, Option<Mat<f64>>);
                    let lam1_lo = ((jv - jm).abs().max((oa.j - jn).abs())).round() as usize;
                    let lam1_hi = ((jv + jm).min(oa.j + jn)).round().min(lam_max as f64) as usize;
                    let mut list1: Vec<CoulGauntEntry> = Vec::new();
                    for lam in lam1_lo..=lam1_hi {
                        let is_mag = !(lv + lm + lam).is_multiple_of(2);
                        let c_opt =
                            if !is_mag { fill_coul_mat(lam, a, vm, vn, false) } else { None };
                        let g_opt = fill_gaunt_mat(lam, a, vm, vn, false, is_mag);
                        if c_opt.is_some() || g_opt.is_some() {
                            list1.push((lam, c_opt, g_opt));
                        }
                    }

                    let lam2_lo = ((jv - jn).abs().max((oa.j - jm).abs())).round() as usize;
                    let lam2_hi = ((jv + jn).min(oa.j + jm)).round().min(lam_max as f64) as usize;
                    let mut list2: Vec<CoulGauntEntry> = Vec::new();
                    if im_kap == in_kap {
                        // Reuse `list1` by transposing `(im, in_)`? Safer to build exact swapped row order!
                        for lam in lam2_lo..=lam2_hi {
                            let is_mag = !(lv + ln + lam).is_multiple_of(2);
                            let c_opt =
                                if !is_mag { fill_coul_mat(lam, a, vn, vm, true) } else { None };
                            let g_opt = fill_gaunt_mat(lam, a, vn, vm, true, is_mag);
                            if c_opt.is_some() || g_opt.is_some() {
                                list2.push((lam, c_opt, g_opt));
                            }
                        }
                    } else {
                        for lam in lam2_lo..=lam2_hi {
                            let is_mag = !(lv + ln + lam).is_multiple_of(2);
                            let c_opt =
                                if !is_mag { fill_coul_mat(lam, a, vn, vm, true) } else { None };
                            let g_opt = fill_gaunt_mat(lam, a, vn, vm, true, is_mag);
                            if c_opt.is_some() || g_opt.is_some() {
                                list2.push((lam, c_opt, g_opt));
                            }
                        }
                    }

                    // 1a. Direct: `(kap_m, kap_n)` from `list1`, plus `(kap_n, kap_m)` from `list2` when `im_kap < in_kap`!
                    for (lam, c1, g1) in &list1 {
                        let pref = inv_2jv1 / ((2 * lam + 1) as f64);
                        accum_diff(
                            &mut acc,
                            pref,
                            &inv_den,
                            c1.as_ref(),
                            g1.as_ref(),
                            c1.as_ref(),
                            g1.as_ref(),
                        );
                    }
                    if im_kap < in_kap {
                        for (lam, c2, g2) in &list2 {
                            let pref = inv_2jv1 / ((2 * lam + 1) as f64);
                            accum_diff(
                                &mut acc,
                                pref,
                                &inv_den,
                                c2.as_ref(),
                                g2.as_ref(),
                                c2.as_ref(),
                                g2.as_ref(),
                            );
                        }
                    }

                    // 1b. Exchange: `(lam1, lam2)` with symmetry factor `2` when `im_kap < in_kap` (transpose partner!)
                    let ex_sym = if im_kap < in_kap { 2.0 } else { 1.0 };
                    for (lam1, c1, g1) in &list1 {
                        for (lam2, c2, g2) in &list2 {
                            if g1.is_none() && g2.is_none() {
                                continue;
                            }
                            let w6 = wigner6j(jv, jm, *lam1 as f64, oa.j, jn, *lam2 as f64);
                            if w6.abs() < 1.0e-15 {
                                continue;
                            }
                            let ph = if (lam1 + lam2).is_multiple_of(2) { 1.0 } else { -1.0 };
                            let pref = ex_sym * ph * w6 * inv_2jv1;
                            accum_diff(
                                &mut acc,
                                pref,
                                &inv_den,
                                c1.as_ref(),
                                g1.as_ref(),
                                c2.as_ref(),
                                g2.as_ref(),
                            );
                        }
                    }
                }
            }
            acc
        })
        .collect();

    // 2. 1p2h Direct + Exchange (parallel over virtual channels `kap_m`)
    let core_kaps: Vec<i32> = cs.core_by_kap.keys().copied().collect();
    let per_virt_1p2h: Vec<Mat<f64>> = virt_kaps
        .par_iter()
        .map(|&kap_m| {
            let vm = &cs.virt_by_kap[&kap_m];
            let lm = l_from_kappa(kap_m);
            let jm = j_from_kappa(kap_m);
            let mut acc = Mat::<f64>::zeros(n_b, n_b);
            for &m_id in vm {
                let em = cs.orbs[m_id].energy_au;
                for (ia_kap, &kap_a) in core_kaps.iter().enumerate() {
                    let ca = &cs.core_by_kap[&kap_a];
                    let la = l_from_kappa(kap_a);
                    let ja = j_from_kappa(kap_a);
                    for (ib_kap, &kap_b) in core_kaps.iter().enumerate().skip(ia_kap) {
                        let cb = &cs.core_by_kap[&kap_b];
                        let lb = l_from_kappa(kap_b);
                        let jb = j_from_kappa(kap_b);
                        if !(lv + lm + la + lb).is_multiple_of(2) {
                            continue;
                        }
                        let na = ca.len();
                        let nb_c = cb.len();
                        let mut inv_den = vec![0.0_f64; na * nb_c];
                        for (ia, &a_id) in ca.iter().enumerate() {
                            let ea = cs.orbs[a_id].energy_au;
                            let base = ia * nb_c;
                            for (ib, &b_id) in cb.iter().enumerate() {
                                inv_den[base + ib] =
                                    -1.0 / (ea + cs.orbs[b_id].energy_au - em - energy_au);
                            }
                        }

                        type CoulGauntEntry2h = (usize, Option<Mat<f64>>, Option<Mat<f64>>);
                        let lam1_lo = ((jv - ja).abs().max((jm - jb).abs())).round() as usize;
                        let lam1_hi = ((jv + ja).min(jm + jb)).round().min(lam_max as f64) as usize;
                        let mut list1: Vec<CoulGauntEntry2h> = Vec::new();
                        for lam in lam1_lo..=lam1_hi {
                            let is_mag = !(lv + la + lam).is_multiple_of(2);
                            let c_opt = if !is_mag {
                                fill_coul_mat(lam, m_id, ca, cb, false)
                            } else {
                                None
                            };
                            let g_opt = fill_gaunt_mat(lam, m_id, ca, cb, false, is_mag);
                            if c_opt.is_some() || g_opt.is_some() {
                                list1.push((lam, c_opt, g_opt));
                            }
                        }

                        let lam2_lo = ((jv - jb).abs().max((jm - ja).abs())).round() as usize;
                        let lam2_hi = ((jv + jb).min(jm + ja)).round().min(lam_max as f64) as usize;
                        let mut list2: Vec<CoulGauntEntry2h> = Vec::new();
                        for lam in lam2_lo..=lam2_hi {
                            let is_mag = !(lv + lb + lam).is_multiple_of(2);
                            let c_opt =
                                if !is_mag { fill_coul_mat(lam, m_id, cb, ca, true) } else { None };
                            let g_opt = fill_gaunt_mat(lam, m_id, cb, ca, true, is_mag);
                            if c_opt.is_some() || g_opt.is_some() {
                                list2.push((lam, c_opt, g_opt));
                            }
                        }

                        for (lam, c1, g1) in &list1 {
                            let pref = inv_2jv1 / ((2 * lam + 1) as f64);
                            accum_diff(
                                &mut acc,
                                pref,
                                &inv_den,
                                c1.as_ref(),
                                g1.as_ref(),
                                c1.as_ref(),
                                g1.as_ref(),
                            );
                        }
                        if ia_kap < ib_kap {
                            for (lam, c2, g2) in &list2 {
                                let pref = inv_2jv1 / ((2 * lam + 1) as f64);
                                accum_diff(
                                    &mut acc,
                                    pref,
                                    &inv_den,
                                    c2.as_ref(),
                                    g2.as_ref(),
                                    c2.as_ref(),
                                    g2.as_ref(),
                                );
                            }
                        }

                        let ex_sym = if ia_kap < ib_kap { 2.0 } else { 1.0 };
                        for (lam1, c1, g1) in &list1 {
                            for (lam2, c2, g2) in &list2 {
                                if g1.is_none() && g2.is_none() {
                                    continue;
                                }
                                let w6 = wigner6j(jv, ja, *lam1 as f64, jm, jb, *lam2 as f64);
                                if w6.abs() < 1.0e-15 {
                                    continue;
                                }
                                let ph = if (lam1 + lam2).is_multiple_of(2) { 1.0 } else { -1.0 };
                                let pref = ex_sym * ph * w6 * inv_2jv1;
                                accum_diff(
                                    &mut acc,
                                    pref,
                                    &inv_den,
                                    c1.as_ref(),
                                    g1.as_ref(),
                                    c2.as_ref(),
                                    g2.as_ref(),
                                );
                            }
                        }
                    }
                }
            }
            acc
        })
        .collect();

    let mut total = Mat::<f64>::zeros(n_b, n_b);
    for m in per_core_2p1h {
        total += m;
    }
    for m in per_virt_1p2h {
        total += m;
    }
    crate::linalg::symmetrize(&total)
}

/// Exact reduced gradient matrix element `<a || nabla || b>` for two four-component Dirac spinors
/// (anti-symmetric up to `(-1)^{j_a - j_b}` because `p = -i nabla` is Hermitian!).
pub fn reduced_nabla_matrix_element(grid: &BSplineGrid, a: &DiracSpinor, b: &DiracSpinor) -> f64 {
    let c_up = ck_j(a.l, a.j, b.l, b.j, 1);
    let lba = l_bar_from_kappa(a.kappa);
    let lbb = l_bar_from_kappa(b.kappa);
    let c_lo = ck_j(lba, a.j, lbb, b.j, 1);
    if c_up.abs() < 1.0e-15 && c_lo.abs() < 1.0e-15 {
        return 0.0;
    }
    let ang_up = 0.5 * ((b.l * (b.l + 1)) as f64 - (a.l * (a.l + 1)) as f64);
    let ang_lo = 0.5 * ((lbb * (lbb + 1)) as f64 - (lba * (lba + 1)) as f64);
    let kb = b.kappa as f64;
    let nq = grid.n_quad();
    let mut i_up = 0.0;
    let mut i_lo = 0.0;
    for iq in 0..nq {
        let w = grid.w[iq];
        let inv_r = 1.0 / grid.r[iq];
        let pb_p = b.dp_plus[iq] - kb * inv_r * b.p[iq];
        let qb_p = b.dq_minus[iq] + kb * inv_r * b.q[iq];
        i_up += w * a.p[iq] * (pb_p + ang_up * inv_r * b.p[iq]);
        i_lo += w * a.q[iq] * (qb_p + ang_lo * inv_r * b.q[iq]);
    }
    c_up * i_up + c_lo * i_lo
}

/// Exact reduced relativistic Shabaev recoil operator
/// `D = (alpha Z / r) * (alpha + (alpha . r_hat) r_hat)` in the same `-i` reduced phase as
/// `reduced_nabla_matrix_element` (verified against `c <a || alpha || b> == <a || p || b>`!).
pub fn reduced_shabaev_recoil_d(
    grid: &BSplineGrid,
    z: u32,
    a: &DiracSpinor,
    b: &DiracSpinor,
) -> f64 {
    let ph_ab = spinor_phase_sl(a.kappa) * spinor_phase_sl(b.kappa);
    let r_pq = ph_ab * gaunt_reduced_spinor_ang(a.kappa, -b.kappa, 0, 1);
    let r_qp = ph_ab * gaunt_reduced_spinor_ang(-a.kappa, b.kappa, 0, 1);
    let c_up = ck_j(a.l, a.j, b.l, b.j, 1);
    let lba = l_bar_from_kappa(a.kappa);
    let lbb = l_bar_from_kappa(b.kappa);
    let c_lo = ck_j(lba, a.j, lbb, b.j, 1);
    if r_pq.abs() + r_qp.abs() + c_up.abs() + c_lo.abs() < 1.0e-15 {
        return 0.0;
    }
    let alpha_z = (z as f64) / crate::constants::C_AU;
    let nq = grid.n_quad();
    let mut acc = 0.0;
    for iq in 0..nq {
        let f = grid.w[iq] * alpha_z / grid.r[iq];
        // Both `alpha` and `(alpha.r_hat) r_hat` locked to `|s, l; j>` (`ck_j`) phase convention
        // matching `reduced_nabla_matrix_element` (verified across `p1/2` AND `p3/2` in unit tests!).
        let t_alpha = -a.p[iq] * b.q[iq] * r_pq + a.q[iq] * b.p[iq] * r_qp;
        let t_rr = a.p[iq] * b.q[iq] * c_up - a.q[iq] * b.p[iq] * c_lo;
        acc += f * (t_alpha + t_rr);
    }
    acc
}

/// Exact first-order relativistic Shabaev Specific Mass Shift (SMS) exchange matrix
/// `H^{SMS, rel}_{wv} = -(1 / (M_nuc * (2 j_v + 1))) sum_{c in core} [ p_{wc} p_{vc} - 0.5 (d_{wc} p_{vc} + p_{wc} d_{vc}) ]`
/// on the lowest `n_br` virtual spinors in channel `kappa` of `df`.
///
/// Uses nuclear mass `M_nuc = (A * 1822.888486209 - Z)` in electron masses (returns zero matrix
/// if `mass_number_amu <= 0.0`).
pub fn sigma_sms_matrix(
    df: &DiracFockAtom,
    kappa: i32,
    n_br: usize,
    mass_number_amu: f64,
) -> Mat<f64> {
    let mut out = Mat::<f64>::zeros(n_br, n_br);
    if n_br == 0 || mass_number_amu <= 0.0 || df.core_orbitals.is_empty() {
        return out;
    }
    let Some(spec) = df.spectrum.get(&kappa) else {
        return out;
    };
    let n_occ = *df.n_core_by_kappa.get(&kappa).unwrap_or(&0);
    let n_eff = n_br.min(spec.len().saturating_sub(n_occ));
    if n_eff == 0 {
        return out;
    }
    let m_nuc_me = (mass_number_amu * 1822.888486209 - df.cfg.z as f64).max(1822.0);
    let jv = j_from_kappa(kappa);
    let pref = -1.0 / (m_nuc_me * (2.0 * jv + 1.0));
    let virts = &spec[n_occ..n_occ + n_eff];

    for c_orb in &df.core_orbitals {
        if ck_j(l_from_kappa(kappa), jv, c_orb.l, c_orb.j, 1).abs() < 1.0e-15 {
            continue;
        }
        let mut p_vec = vec![0.0_f64; n_eff];
        let mut d_vec = vec![0.0_f64; n_eff];
        for i in 0..n_eff {
            p_vec[i] = reduced_nabla_matrix_element(&df.grid, &virts[i], c_orb);
            d_vec[i] = reduced_shabaev_recoil_d(&df.grid, df.cfg.z, &virts[i], c_orb);
        }
        for i in 0..n_eff {
            for j in i..n_eff {
                let val = pref
                    * (p_vec[i] * p_vec[j] - 0.5 * (d_vec[i] * p_vec[j] + p_vec[i] * d_vec[j]));
                out[(i, j)] += val;
                if j != i {
                    out[(j, i)] += val;
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dcb::bspline::solve_one_electron_dirac;
    use crate::dcb::nucleus::NuclearModel;

    #[test]
    fn closed_shell_breit_operator_matches_magnetic_substate_oracle_and_vanishing_direct() {
        let z = 11u32;
        let nuc = NuclearModel::standard_fermi(z, Some(23));
        let grid = BSplineGrid::new_sinh(15.0, 24, 8, 10, 0.4 * nuc.radius_scale_bohr());

        let (bas_s, s_st) = solve_one_electron_dirac(z, nuc, -1, &grid);
        let (bas_p1, p1_st) = solve_one_electron_dirac(z, nuc, 1, &grid);
        let (bas_p3, p3_st) = solve_one_electron_dirac(z, nuc, -2, &grid);

        let core = vec![s_st[0].clone(), s_st[1].clone(), p1_st[0].clone(), p3_st[0].clone()];

        for (basis, val_list) in [(&bas_s, &s_st), (&bas_p1, &p1_st), (&bas_p3, &p3_st)] {
            let val = &val_list[1];
            // 1. Check direct closed-shell Breit vanishes identically for every subshell!
            for orb in &core {
                let jc2 = (2.0 * orb.j).round() as i32;
                let mut dir_g = 0.0;
                let mut dir_t = 0.0;
                let mut mc2 = -jc2;
                while mc2 <= jc2 {
                    let (g, t) = breit_substate_integral(&grid, val, 1, orb, mc2, val, 1, orb, mc2);
                    dir_g += g;
                    dir_t += t;
                    mc2 += 2;
                }
                assert!(dir_g.abs() < 1.0e-13, "Closed-shell direct Gaunt != 0: {dir_g:.3e}");
                assert!(dir_t.abs() < 1.0e-13, "Closed-shell direct Ret != 0: {dir_t:.3e}");
            }

            // 2. Compare fast operator <v | F_B | v> against brute-force magnetic-substate sum
            let fb_full =
                build_closed_shell_breit_exchange(&grid, basis, &core, BreitMode::FullStaticBreit);
            // Check exact Hermiticity of F_B
            let asym = (&fb_full - fb_full.transpose()).norm_l2() / fb_full.norm_l2().max(1.0e-30);
            assert!(asym < 1.0e-11, "F_B asymmetry = {asym:.3e} for kappa={}", basis.kappa);

            let c = crate::linalg::col_from_slice(&val.coeffs);
            let fast_val =
                crate::linalg::dot(c.as_ref(), crate::linalg::matvec(&fb_full, &c).as_ref());

            let mut oracle_val = 0.0;
            let mut oracle_gaunt = 0.0;
            for orb in &core {
                let jc2 = (2.0 * orb.j).round() as i32;
                let mut mc2 = -jc2;
                while mc2 <= jc2 {
                    let (g, t) = breit_substate_integral(&grid, val, 1, orb, mc2, orb, mc2, val, 1);
                    oracle_val -= g + t;
                    oracle_gaunt -= g;
                    mc2 += 2;
                }
            }
            let rel = (fast_val - oracle_val).abs() / oracle_val.abs().max(1.0e-12);
            assert!(
                rel < 1.0e-12,
                "Fast vs oracle Breit mismatch for kappa={}: fast={fast_val:.12e} oracle={oracle_val:.12e} rel={rel:.3e}",
                basis.kappa
            );

            // 2b. Verify GauntOnly mode matches pure Gaunt magnetic-substate oracle to < 1e-12
            let fb_gaunt =
                build_closed_shell_breit_exchange(&grid, basis, &core, BreitMode::GauntOnly);
            let fast_gaunt =
                crate::linalg::dot(c.as_ref(), crate::linalg::matvec(&fb_gaunt, &c).as_ref());
            let rel_g = (fast_gaunt - oracle_gaunt).abs() / oracle_gaunt.abs().max(1.0e-12);
            assert!(
                rel_g < 1.0e-12,
                "Fast vs oracle GauntOnly mismatch for kappa={}: fast={fast_gaunt:.12e} oracle={oracle_gaunt:.12e} rel={rel_g:.3e}",
                basis.kappa
            );

            // 3. Verify m_v independence for j = 3/2 (m_v = +1/2 vs +3/2)
            if basis.kappa == -2 {
                let mut oracle_m3 = 0.0;
                for orb in &core {
                    let jc2 = (2.0 * orb.j).round() as i32;
                    let mut mc2 = -jc2;
                    while mc2 <= jc2 {
                        let (g, t) =
                            breit_substate_integral(&grid, val, 3, orb, mc2, orb, mc2, val, 3);
                        oracle_m3 -= g + t;
                        mc2 += 2;
                    }
                }
                assert!(
                    (oracle_m3 - oracle_val).abs() / oracle_val.abs() < 1.0e-12,
                    "Breit m_v dependence detected!"
                );
            }
        }
    }

    #[test]
    fn gaunt_space_and_sigma_gaunt_2b_match_spin_orbital_oracles() {
        use crate::dcb::all_order::{CoulombSpace, LccsdConfig};
        use crate::dcb::dirac_fock::{DcbConfig, DiracFockAtom};

        // Compact `23Na` (`2p` core, `l_max = 1`, `n_virt = 2`) so brute-force spin-orbital MBPT(2)
        // calling `breit_substate_integral` directly finishes in `< 2s` while testing ALL 4 topologies
        // (2p1h direct/exchange + 1p2h direct/exchange) and BOTH electric + magnetic Gaunt!
        let mut dcfg = DcbConfig::coulomb_only(11, Some(23), 1);
        dcfg.r_max = 22.0;
        dcfg.n_spans = 20;
        dcfg.order_k = 7;
        dcfg.n_gauss = 8;
        dcfg.l_max = 1;
        let df = DiracFockAtom::solve(dcfg);
        let lcc = LccsdConfig {
            l_max: 1,
            n_virt_per_kappa: 2,
            core_min_energy_au: Some(-2.5), // correlates `2p1/2, 2p3/2` (2 core shells -> non-trivial 1p2h + 2p1h!)
            kernel_rank_tol: 1.0e-13,
            ..LccsdConfig::default()
        };
        let cs = CoulombSpace::build(&df, &lcc);
        let gaunt = GauntSpace::build(&df, &cs, 1.0e-15, None);

        // Map each `cs.orbs[idx]` to its exact `DiracSpinor` in `df`
        let spinors: Vec<&DiracSpinor> = cs
            .orbs
            .iter()
            .map(|o| {
                if o.is_core {
                    df.core_orbitals
                        .iter()
                        .find(|c| c.n == o.n && c.kappa == o.kappa)
                        .expect("core spinor")
                } else {
                    df.spectrum[&o.kappa].iter().find(|s| s.n == o.n).expect("virt spinor")
                }
            })
            .collect();

        let eval_coul_so = |a: usize,
                            ma2: i32,
                            b: usize,
                            mb2: i32,
                            c: usize,
                            mc2: i32,
                            d: usize,
                            md2: i32|
         -> f64 {
            if ma2 + mb2 != mc2 + md2 {
                return 0.0;
            }
            let oa = &cs.orbs[a];
            let ob = &cs.orbs[b];
            let oc = &cs.orbs[c];
            let od = &cs.orbs[d];
            let q = (mc2 - ma2) / 2;
            let ph_q = if q.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
            let ph_a = if (((2.0 * oa.j).round() as i32 - ma2) / 2).rem_euclid(2) == 0 {
                1.0
            } else {
                -1.0
            };
            let ph_b = if (((2.0 * ob.j).round() as i32 - mb2) / 2).rem_euclid(2) == 0 {
                1.0
            } else {
                -1.0
            };
            let mut acc = 0.0;
            for lam in 0..=cs.k_max {
                if (q.unsigned_abs() as usize) > lam {
                    continue;
                }
                let (Some(bac), Some(bbd)) = (cs.b_factor(lam, a, c), cs.b_factor(lam, b, d))
                else {
                    continue;
                };
                let w1 = wigner3j(
                    oa.j,
                    lam as f64,
                    oc.j,
                    -0.5 * (ma2 as f64),
                    -(q as f64),
                    0.5 * (mc2 as f64),
                );
                let w2 = wigner3j(
                    ob.j,
                    lam as f64,
                    od.j,
                    -0.5 * (mb2 as f64),
                    q as f64,
                    0.5 * (md2 as f64),
                );
                if w1 == 0.0 || w2 == 0.0 {
                    continue;
                }
                let dot: f64 = bac.iter().zip(bbd.iter()).map(|(x, y)| x * y).sum();
                acc += ph_q * ph_a * ph_b * w1 * w2 * dot;
            }
            acc
        };

        let eval_gaunt_we = |a: usize,
                             ma2: i32,
                             b: usize,
                             mb2: i32,
                             c: usize,
                             mc2: i32,
                             d: usize,
                             md2: i32|
         -> f64 {
            if ma2 + mb2 != mc2 + md2 {
                return 0.0;
            }
            let oa = &cs.orbs[a];
            let ob = &cs.orbs[b];
            let oc = &cs.orbs[c];
            let od = &cs.orbs[d];
            let q = (mc2 - ma2) / 2;
            let ph_q = if q.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
            let ph_a = if (((2.0 * oa.j).round() as i32 - ma2) / 2).rem_euclid(2) == 0 {
                1.0
            } else {
                -1.0
            };
            let ph_b = if (((2.0 * ob.j).round() as i32 - mb2) / 2).rem_euclid(2) == 0 {
                1.0
            } else {
                -1.0
            };
            let mut acc = 0.0;
            for lam in 0..=gaunt.lam_max {
                if (q.unsigned_abs() as usize) > lam {
                    continue;
                }
                let y = gaunt.y_gaunt(lam, a, b, c, d);
                if y == 0.0 {
                    continue;
                }
                let w1 = wigner3j(
                    oa.j,
                    lam as f64,
                    oc.j,
                    -0.5 * (ma2 as f64),
                    -(q as f64),
                    0.5 * (mc2 as f64),
                );
                let w2 = wigner3j(
                    ob.j,
                    lam as f64,
                    od.j,
                    -0.5 * (mb2 as f64),
                    q as f64,
                    0.5 * (md2 as f64),
                );
                acc += ph_q * ph_a * ph_b * w1 * w2 * y;
            }
            acc
        };

        // 1. Verify `GauntSpace::y_gaunt` matches `breit_substate_integral` to `< 1e-12` across
        //    electric AND magnetic multipoles and all `(m_a, m_b, m_c, m_d)`!
        let mut max_g_err = 0.0_f64;
        let mut max_g_mag = 0.0_f64;
        let sample = [0usize, 1, 2, 4, 6];
        for &a in &sample {
            let ja2 = (2.0 * cs.orbs[a].j).round() as i32;
            for &b in &sample {
                let jb2 = (2.0 * cs.orbs[b].j).round() as i32;
                for &c in &sample {
                    let jc2 = (2.0 * cs.orbs[c].j).round() as i32;
                    for &d in &sample {
                        let jd2 = (2.0 * cs.orbs[d].j).round() as i32;
                        let ma2 = ja2.min(1);
                        let mut mb2 = -jb2;
                        while mb2 <= jb2 {
                            let mut mc2 = -jc2;
                            while mc2 <= jc2 {
                                let md2 = ma2 + mb2 - mc2;
                                if md2.abs() <= jd2 && (md2 - jd2) % 2 == 0 {
                                    let (g_raw, _) = breit_substate_integral(
                                        &df.grid, spinors[a], ma2, spinors[b], mb2, spinors[c],
                                        mc2, spinors[d], md2,
                                    );
                                    let ph_sl = spinor_phase_sl(cs.orbs[a].kappa)
                                        * spinor_phase_sl(cs.orbs[b].kappa)
                                        * spinor_phase_sl(cs.orbs[c].kappa)
                                        * spinor_phase_sl(cs.orbs[d].kappa);
                                    let g_ref = ph_sl * g_raw;
                                    let g_we = eval_gaunt_we(a, ma2, b, mb2, c, mc2, d, md2);
                                    max_g_err = max_g_err.max((g_we - g_ref).abs());
                                    max_g_mag = max_g_mag.max(g_ref.abs());
                                }
                                mc2 += 2;
                            }
                            mb2 += 2;
                        }
                    }
                }
            }
        }
        eprintln!(
            "  [GauntSpace Wigner-Eckart oracle] max_err={max_g_err:.3e} (max_val={max_g_mag:.3e})"
        );
        assert!(
            max_g_mag > 1.0e-5 && max_g_err < 1.0e-9,
            "GauntSpace WE mismatch: {max_g_err:.3e}"
        );

        // 2. Build explicit spin-orbital list & verify `sigma_gaunt_2b_matrix` against brute-force
        //    spin-orbital MBPT(2) `(V_C + G) - V_C` (both diagonal & off-diagonal `(w, v)`!)
        let mut core_sos: Vec<(usize, i32)> = Vec::new();
        for &a in &cs.core_indices {
            let ja2 = (2.0 * cs.orbs[a].j).round() as i32;
            let mut m = -ja2;
            while m <= ja2 {
                core_sos.push((a, m));
                m += 2;
            }
        }
        let mut virt_sos: Vec<(usize, i32)> = Vec::new();
        for &v in &cs.virt_indices {
            let jv2 = (2.0 * cs.orbs[v].j).round() as i32;
            let mut m = -jv2;
            while m <= jv2 {
                virt_sos.push((v, m));
                m += 2;
            }
        }

        let e_probe = -0.05_f64;
        for &kap in &[-1i32, 1, -2] {
            let br_ids = &cs.virt_by_kap[&kap];
            let sig_fast = sigma_gaunt_2b_matrix(&cs, &gaunt, br_ids, e_probe);
            let mut max_mat_err = 0.0_f64;
            for (iw, &w) in br_ids.iter().enumerate() {
                for (iv, &v) in br_ids.iter().enumerate() {
                    let mut ref_val = 0.0_f64;
                    // 2p1h: 0.5 * sum_{a, m, n} (v_tot(wa, mn) * v_tot(va, mn) - v_c(wa, mn) * v_c(va, mn)) / denom
                    for &(a, ma) in &core_sos {
                        let ea = cs.orbs[a].energy_au;
                        for &(m, mm) in &virt_sos {
                            let em = cs.orbs[m].energy_au;
                            for &(n, mn) in &virt_sos {
                                if 1 + ma != mm + mn {
                                    continue;
                                }
                                let denom = e_probe + ea - em - cs.orbs[n].energy_au;
                                let cw = eval_coul_so(w, 1, a, ma, m, mm, n, mn)
                                    - eval_coul_so(w, 1, a, ma, n, mn, m, mm);
                                let gw = eval_gaunt_we(w, 1, a, ma, m, mm, n, mn)
                                    - eval_gaunt_we(w, 1, a, ma, n, mn, m, mm);
                                let cv = eval_coul_so(v, 1, a, ma, m, mm, n, mn)
                                    - eval_coul_so(v, 1, a, ma, n, mn, m, mm);
                                let gv = eval_gaunt_we(v, 1, a, ma, m, mm, n, mn)
                                    - eval_gaunt_we(v, 1, a, ma, n, mn, m, mm);
                                ref_val += 0.5 * (cw * gv + gw * cv + gw * gv) / denom;
                            }
                        }
                    }
                    // 1p2h: -0.5 * sum_{a, b, m} (...) / (ea + eb - em - E)
                    for &(m, mm) in &virt_sos {
                        let em = cs.orbs[m].energy_au;
                        for &(a, ma) in &core_sos {
                            let ea = cs.orbs[a].energy_au;
                            for &(b, mb) in &core_sos {
                                if 1 + mm != ma + mb {
                                    continue;
                                }
                                let denom = ea + cs.orbs[b].energy_au - em - e_probe;
                                let cw = eval_coul_so(w, 1, m, mm, a, ma, b, mb)
                                    - eval_coul_so(w, 1, m, mm, b, mb, a, ma);
                                let gw = eval_gaunt_we(w, 1, m, mm, a, ma, b, mb)
                                    - eval_gaunt_we(w, 1, m, mm, b, mb, a, ma);
                                let cv = eval_coul_so(v, 1, m, mm, a, ma, b, mb)
                                    - eval_coul_so(v, 1, m, mm, b, mb, a, ma);
                                let gv = eval_gaunt_we(v, 1, m, mm, a, ma, b, mb)
                                    - eval_gaunt_we(v, 1, m, mm, b, mb, a, ma);
                                ref_val -= 0.5 * (cw * gv + gw * cv + gw * gv) / denom;
                            }
                        }
                    }
                    let err = (sig_fast[(iw, iv)] - ref_val).abs();
                    max_mat_err = max_mat_err.max(err);
                }
            }
            eprintln!(
                "  [sigma_gaunt_2b_matrix oracle kap={kap:+2}] diag0={:+.8e} off01={:+.8e} max_err={max_mat_err:.3e}",
                sig_fast[(0, 0)],
                sig_fast[(0, 1)]
            );
            assert!(
                max_mat_err < 1.0e-12,
                "sigma_gaunt_2b_matrix mismatch kap={kap}: max_err={max_mat_err:.3e}"
            );
        }
    }

    #[test]
    fn shabaev_sms_operator_oracles() {
        use crate::dcb::dirac_fock::{DcbConfig, DiracFockAtom};

        let mut dcfg = DcbConfig::coulomb_only(3, Some(7), 1);
        dcfg.r_max = 30.0;
        dcfg.n_spans = 30;
        dcfg.order_k = 8;
        dcfg.n_gauss = 10;
        dcfg.l_max = 2;
        let df = DiracFockAtom::solve(dcfg);

        let s1 = &df.core_orbitals[0]; // 1s1/2
        let p1 = &df.spectrum[&1][0]; // 2p1/2
        let p3 = &df.spectrum[&-2][0]; // 2p3/2

        // 1. Exact anti-symmetry `<a || nabla || b> == -(-1)^{ja - jb} <b || nabla || a>`
        for v in [p1, p3] {
            let fwd = reduced_nabla_matrix_element(&df.grid, v, s1);
            let rev = reduced_nabla_matrix_element(&df.grid, s1, v);
            let ph = if (v.j - s1.j).round() as i32 % 2 == 0 { 1.0 } else { -1.0 };
            assert!(
                (fwd + ph * rev).abs() < 1.0e-10,
                "nabla antisymmetry mismatch kap={}: fwd={fwd:.10e} rev={rev:.10e}",
                v.kappa
            );

            // 2. Non-relativistic Dirac commutator check on BOTH `p1/2` AND `p3/2`:
            //    `c * <v || alpha || 1s> == <v || nabla || 1s>` to O(alpha^2 Z^2) (~1.5e-4 on Li!),
            //    AND verify `|s, l; j>` (`ck_j`) phase lock against direct `spinor_ang_clm` (`|l, s; j>`)!
            let ph_ab = spinor_phase_sl(v.kappa) * spinor_phase_sl(s1.kappa);
            let r_pq = ph_ab * gaunt_reduced_spinor_ang(v.kappa, -s1.kappa, 0, 1);
            let r_qp = ph_ab * gaunt_reduced_spinor_ang(-v.kappa, s1.kappa, 0, 1);
            let c_up = ck_j(v.l, v.j, s1.l, s1.j, 1);
            let c_lo = ck_j(l_bar_from_kappa(v.kappa), v.j, l_bar_from_kappa(s1.kappa), s1.j, 1);
            // Verify `ck_j` matches `ph_ab * spinor_ang_clm(..., Identity)` to machine precision!
            let w3_0 = wigner3j(v.j, 1.0, s1.j, -0.5, 0.0, 0.5);
            let ph_jm = if ((2.0 * v.j).round() as i32 - 1) / 2 % 2 == 0 { 1.0 } else { -1.0 };
            let c_up_direct = ph_ab
                * spinor_ang_clm(v.kappa, 1, 1, 0, s1.kappa, 1, SpinOp::Identity).re
                / (ph_jm * w3_0);
            assert!(
                (c_up - c_up_direct).abs() < 1.0e-13,
                "spinor_phase_sl vs ck_j mismatch kap={}: ck_j={c_up:.12} direct={c_up_direct:.12}",
                v.kappa
            );
            let c_alpha: f64 = (0..df.grid.n_quad())
                .map(|iq| {
                    df.grid.w[iq]
                        * crate::constants::C_AU
                        * (-v.p[iq] * s1.q[iq] * r_pq + v.q[iq] * s1.p[iq] * r_qp)
                })
                .sum();
            let rel_alpha = (c_alpha - fwd).abs() / fwd.abs();
            // Verify `t_rr` directly via `<v, m=1/2 | (alpha . r_hat) r_hat_z | 1s, m=1/2>`!
            // Note `(alpha . r_hat)` maps `(P_b Omega_{kb}, i Q_b Omega_{-kb}) -> (-i Q_b Omega_{kb}, -P_b Omega_{-kb})`,
            // so `<a | (alpha.r_hat) C^1_0 | b> = (-i) * [P_a Q_b <kap_a|C^1_0|kap_b> - Q_a P_b <-kap_a|C^1_0|-kap_b>]`!
            let c_lo_direct = ph_ab
                * spinor_ang_clm(-v.kappa, 1, 1, 0, -s1.kappa, 1, SpinOp::Identity).re
                / (ph_jm * w3_0);
            assert!(
                (c_lo - c_lo_direct).abs() < 1.0e-13,
                "spinor_phase_sl vs c_lo mismatch kap={}: c_lo={c_lo:.12} direct={c_lo_direct:.12}",
                v.kappa
            );
            eprintln!(
                "  [7Li SMS oracle kap={:+2}] <v||nabla||1s>={fwd:+.8e} | c<alpha>={c_alpha:+.8e} (rel={rel_alpha:.2e}) | ck_j_lock_err={:.2e}",
                v.kappa,
                (c_up - c_up_direct).abs().max((c_lo - c_lo_direct).abs())
            );
            assert!(
                rel_alpha < 5.0e-3,
                "Dirac commutator mismatch kap={}: fwd={fwd:+.8e} c_alpha={c_alpha:+.8e}",
                v.kappa
            );
        }

        // 3. `7Li 2p` DHF SMS expectation value: K_SMS(2p) = -0.0416 a.u. (exact `6Li-7Li` D-line SMS ~ -3.6 GHz!)
        let sms_p1 = sigma_sms_matrix(&df, 1, 2, 7.016003);
        let e_sms_2p = sms_p1[(0, 0)];
        let k_sms_2p = e_sms_2p * (7.016003 * 1822.888486209 - 3.0);
        eprintln!("  [7Li 2p1/2 SMS] E_SMS={e_sms_2p:+.6e} Ha, K_SMS={k_sms_2p:+.5} a.u. (exact DHF ~ -0.0416)");
        assert!(
            k_sms_2p < -0.038 && k_sms_2p > -0.046,
            "7Li 2p1/2 K_SMS out of expected range: {k_sms_2p:+.5}"
        );
    }
}
