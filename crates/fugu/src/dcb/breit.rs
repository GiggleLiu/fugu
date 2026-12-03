//! Exact zero-frequency Breit interaction `B = G + T` (Gaunt + retardation) for four-component
//! Dirac spinors, including:
//! 1. Exact magnetic-substate two-body Breit integral `b_{ab,cd} = <a(1)b(2)|G + T|c(1)d(2)>`
//!    (used directly as an independent oracle and for two-body residual/valence Breit terms).
//! 2. Fast exact closed-shell Breit exchange Fock operator `F_B` (`<x|F_B|v> = -sum_c b_{xc,cv}`)
//!    collapsing magnetic-substate sums into exact angular weights per `(kappa_v, kappa_c, L)`
//!    and verified to machine precision (`< 1e-12`) against the magnetic-substate oracle.

use colmat::{Mat, Scale};

use crate::angular::{clebsch_gordan, wigner3j};
use crate::dcb::bspline::{
    j_from_kappa, l_bar_from_kappa, l_from_kappa, BSplineGrid, BreitRetardationKernel, DiracSpinor,
    DkbChannelBasis, SemiSepKernel,
};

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
}
