//! Order-`k` open B-splines on a sinh radial grid and Shabaev Dual-Kinetic-Balance (DKB)
//! four-component radial Dirac basis with exact regular origin, reflecting cavity wall
//! `P(R) = 0`, and overflow-free piecewise-Gauss cumulative Coulomb (`A_L`) and Breit
//! retardation (`B_L`) radial integral kernels.

use colmat::Mat;

use crate::constants::C_AU;
use crate::dcb::nucleus::{gauss_legendre_nodes_weights, NuclearModel};
use crate::fedvr::FeDvr;

/// A single four-component radial Dirac spinor `(P(r), Q(r))` evaluated on the
/// B-spline Gauss-Legendre quadrature grid, together with its DKB basis expansion.
#[derive(Debug, Clone)]
pub struct DiracSpinor {
    pub n: usize,
    pub kappa: i32,
    pub l: usize,
    pub j: f64,
    /// Signed orbital energy in Hartrees (`E = E_total - c^2 < 0` for bound states).
    pub energy_au: f64,
    /// Large component `P(r_q)` on quadrature nodes.
    pub p: Vec<f64>,
    /// Small component `Q(r_q)` on quadrature nodes (`+i Q` spinor convention).
    pub q: Vec<f64>,
    /// `D_kappa^+ P(r_q) = P'(r_q) + (kappa / r_q) P(r_q)` on quadrature nodes.
    pub dp_plus: Vec<f64>,
    /// `D_kappa^- Q(r_q) = Q'(r_q) - (kappa / r_q) Q(r_q)` on quadrature nodes.
    pub dq_minus: Vec<f64>,
    /// Expansion coefficients in the channel's DKB basis.
    pub coeffs: Vec<f64>,
}

pub use crate::angular::{j_from_kappa, kappa_from_lj, l_bar_from_kappa, l_from_kappa};

/// Open B-spline radial grid on `[0, r_max]` with sinh knot grading and span-wise
/// Gauss-Legendre quadrature + precomputed piecewise cumulative integration matrices.
#[derive(Debug, Clone)]
pub struct BSplineGrid {
    /// B-spline order `k` (polynomial degree `k - 1`; `k >= l_max + 3`, typically `8` or `9`).
    pub order_k: usize,
    /// Number of nonempty knot spans `M`.
    pub n_spans: usize,
    /// Number of raw open B-splines `N_raw = M + k - 1`.
    pub n_raw: usize,
    /// Cavity radius `r_max` in Bohr radii.
    pub r_max: f64,
    /// Sinh grading parameter `eta > 0`.
    pub eta: f64,
    /// Distinct span boundaries `edges[0..=M]` (`0.0 .. r_max`).
    pub edges: Vec<f64>,
    /// Full open knot vector `knots[0..N_raw + k]`.
    pub knots: Vec<f64>,
    /// Number of Gauss-Legendre quadrature points per knot span (`n_g >= k + 2`).
    pub n_gauss: usize,
    /// Flattened quadrature nodes `r[e * n_gauss + q]`.
    pub r: Vec<f64>,
    /// Flattened quadrature weights `w[e * n_gauss + q]` (including span Jacobian `h_e / 2`).
    pub w: Vec<f64>,
    /// Reference Gauss-Legendre weights on `[-1, 1]`.
    ref_w: Vec<f64>,
    /// Precomputed exact Lagrange sub-interval integration weights `W_lo[q][p] = int_{-1}^{xi_q} l_p(t) dt`.
    w_lo: Vec<Vec<f64>>,
    /// Precomputed exact Lagrange sub-interval integration weights `W_hi[q][p] = int_{xi_q}^{1} l_p(t) dt`.
    w_hi: Vec<Vec<f64>>,
    /// Raw B-spline values `b_val[j][iq]` for `j = 0..n_raw`, `iq = 0..n_quad`.
    pub b_val: Vec<Vec<f64>>,
    /// First derivatives `b_d1[j][iq]`.
    pub b_d1: Vec<Vec<f64>>,
    /// Second derivatives `b_d2[j][iq]`.
    pub b_d2: Vec<Vec<f64>>,
}

impl BSplineGrid {
    /// Construct a sinh-graded open B-spline grid resolving `[0, r_max]`.
    ///
    /// If `first_knot_target` is provided (e.g. `0.25 * b_nuc`), solves for `eta` so that
    /// `edges[1] = r_max * sinh(eta / M) / sinh(eta) == first_knot_target`.
    pub fn new_sinh(
        r_max: f64,
        n_spans: usize,
        order_k: usize,
        n_gauss: usize,
        first_knot_target: f64,
    ) -> Self {
        assert!(n_spans >= 4 && order_k >= 4 && n_gauss >= order_k);
        let ratio_target = (first_knot_target / r_max).clamp(1.0e-10, 0.5 / (n_spans as f64));
        // Solve sinh(eta / M) / sinh(eta) = ratio_target by bisection on eta in [1e-4, 30]
        let eval_ratio = |eta: f64| -> f64 { (eta / (n_spans as f64)).sinh() / eta.sinh() };
        let mut lo = 1.0e-4_f64;
        let mut hi = 30.0_f64;
        for _ in 0..80 {
            let mid = 0.5 * (lo + hi);
            if eval_ratio(mid) > ratio_target {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let eta = 0.5 * (lo + hi);
        Self::new_with_eta(r_max, n_spans, order_k, n_gauss, eta)
    }

    /// Construct a sinh-graded open B-spline grid with explicit `eta`.
    pub fn new_with_eta(
        r_max: f64,
        n_spans: usize,
        order_k: usize,
        n_gauss: usize,
        eta: f64,
    ) -> Self {
        let mut edges = Vec::with_capacity(n_spans + 1);
        let sh_eta = eta.sinh();
        edges.push(0.0);
        for i in 1..n_spans {
            let t = (i as f64) / (n_spans as f64);
            edges.push(r_max * (eta * t).sinh() / sh_eta);
        }
        edges.push(r_max);

        let n_raw = n_spans + order_k - 1;
        let mut knots = vec![0.0; order_k];
        for &e in &edges[1..n_spans] {
            knots.push(e);
        }
        for _ in 0..order_k {
            knots.push(r_max);
        }

        let (ref_x, ref_w) = gauss_legendre_nodes_weights(n_gauss);
        let (w_lo, w_hi) = build_lagrange_cumulative_weights(&ref_x, &ref_w);

        let n_quad = n_spans * n_gauss;
        let mut r = Vec::with_capacity(n_quad);
        let mut w = Vec::with_capacity(n_quad);
        for e in 0..n_spans {
            let a = edges[e];
            let b = edges[e + 1];
            let half = 0.5 * (b - a);
            let mid = 0.5 * (a + b);
            for (&xi, &wi) in ref_x.iter().zip(ref_w.iter()) {
                r.push(mid + half * xi);
                w.push(half * wi);
            }
        }

        let mut b_val = vec![vec![0.0; n_quad]; n_raw];
        let mut b_d1 = vec![vec![0.0; n_quad]; n_raw];
        let mut b_d2 = vec![vec![0.0; n_quad]; n_raw];

        for e in 0..n_spans {
            let span_knot_idx = order_k - 1 + e;
            for q in 0..n_gauss {
                let iq = e * n_gauss + q;
                let rq = r[iq];
                let (vals, d1s, d2s) = eval_bsplines_d012(&knots, order_k, span_knot_idx, rq);
                for local_j in 0..order_k {
                    let j = span_knot_idx + 1 - order_k + local_j;
                    b_val[j][iq] = vals[local_j];
                    b_d1[j][iq] = d1s[local_j];
                    b_d2[j][iq] = d2s[local_j];
                }
            }
        }

        Self {
            order_k,
            n_spans,
            n_raw,
            r_max,
            eta,
            edges,
            knots,
            n_gauss,
            r,
            w,
            ref_w,
            w_lo,
            w_hi,
            b_val,
            b_d1,
            b_d2,
        }
    }

    /// Total number of Gauss-Legendre quadrature nodes.
    #[inline]
    pub fn n_quad(&self) -> usize {
        self.r.len()
    }

    /// Exact overflow-free inner cumulative radial integral:
    /// `I_in[q] = r_q^{-beta} * int_0^{r_q} r'^alpha * f(r') dr'`.
    pub fn cumulative_inner(&self, alpha: i32, beta: i32, f: &[f64]) -> Vec<f64> {
        let ng = self.n_gauss;
        let mut out = vec![0.0; self.n_quad()];
        let mut s_prev = 0.0_f64; // tau_e^{-beta} * int_0^{tau_e} r'^alpha f(r') dr'

        for e in 0..self.n_spans {
            let t0 = self.edges[e];
            let t1 = self.edges[e + 1];
            let half = 0.5 * (t1 - t0);
            let base = e * ng;

            // Scale integrand by t1^alpha on span e so numbers remain O(1)
            let mut g_loc = vec![0.0; ng];
            for p in 0..ng {
                let rp = self.r[base + p];
                g_loc[p] = (rp / t1).powi(alpha) * f[base + p];
            }
            let scale_pow = t1.powi(alpha - beta);

            for q in 0..ng {
                let rq = self.r[base + q];
                let loc_int: f64 = self.w_lo[q].iter().zip(&g_loc).map(|(&w, &g)| w * g).sum();
                let prev_term = if e == 0 { 0.0 } else { (t0 / rq).powi(beta) * s_prev };
                out[base + q] = prev_term + scale_pow * (t1 / rq).powi(beta) * half * loc_int;
            }

            let span_int: f64 = self.ref_w.iter().zip(&g_loc).map(|(&w, &g)| w * g).sum();
            let prev_at_t1 = if e == 0 { 0.0 } else { (t0 / t1).powi(beta) * s_prev };
            s_prev = prev_at_t1 + scale_pow * half * span_int;
        }
        out
    }

    /// Exact overflow-free outer cumulative radial integral:
    /// `I_out[q] = r_q^{alpha} * int_{r_q}^{r_max} r'^{-beta} * f(r') dr'`.
    pub fn cumulative_outer(&self, alpha: i32, beta: i32, f: &[f64]) -> Vec<f64> {
        let ng = self.n_gauss;
        let mut out = vec![0.0; self.n_quad()];
        let mut t_next = 0.0_f64; // tau_{e+1}^{alpha} * int_{tau_{e+1}}^{r_max} r'^{-beta} f(r') dr'

        for e in (0..self.n_spans).rev() {
            let t0 = self.edges[e];
            let t1 = self.edges[e + 1];
            let half = 0.5 * (t1 - t0);
            let base = e * ng;
            // Use t_ref = t0 for e >= 1 and t1 for e == 0 to avoid dividing by t0 = 0
            let t_ref = if e == 0 { t1 } else { t0 };

            let mut g_loc = vec![0.0; ng];
            for p in 0..ng {
                let rp = self.r[base + p];
                g_loc[p] = (t_ref / rp).powi(beta) * f[base + p];
            }
            let scale_pow = t_ref.powi(alpha - beta);

            for q in 0..ng {
                let rq = self.r[base + q];
                let loc_int: f64 = self.w_hi[q].iter().zip(&g_loc).map(|(&w, &g)| w * g).sum();
                let next_term = (rq / t1).powi(alpha) * t_next;
                out[base + q] = next_term + scale_pow * (rq / t_ref).powi(alpha) * half * loc_int;
            }

            if e > 0 {
                let span_int: f64 = self.ref_w.iter().zip(&g_loc).map(|(&w, &g)| w * g).sum();
                t_next = (t0 / t1).powi(alpha) * t_next + scale_pow * half * span_int;
            }
        }
        out
    }

    /// Exact Coulomb Slater radial potential `Phi_L[f](r) = int_0^R (r_<^L / r_>^{L+1}) f(r') dr'`.
    pub fn coulomb_potential_l(&self, l: usize, f: &[f64]) -> Vec<f64> {
        let li = l as i32;
        let mut inner = self.cumulative_inner(li, li + 1, f);
        let outer = self.cumulative_outer(li, li + 1, f);
        for (a, b) in inner.iter_mut().zip(outer.iter()) {
            *a += *b;
        }
        inner
    }

    /// Exact weighted Coulomb kernel matrix `G_w[k]` (`n_quad x n_quad`) such that for any two
    /// radial densities `f`, `g` on the quadrature grid,
    /// `f^T * G_w[k] * g == int dr dr' f(r) (r_<^k / r_>^{k+1}) g(r')` to full piecewise-Gauss precision.
    pub fn weighted_coulomb_kernel(&self, k: usize) -> Mat<f64> {
        let nq = self.n_quad();
        let ng = self.n_gauss;
        let ki = k as i32;
        let mut mat = Mat::<f64>::zeros(nq, nq);

        for ep in 0..self.n_spans {
            let bp = ep * ng;
            let hp = 0.5 * (self.edges[ep + 1] - self.edges[ep]);
            for eq in 0..self.n_spans {
                let bq = eq * ng;
                if eq < ep {
                    for lp in 0..ng {
                        let ip = bp + lp;
                        let rp = self.r[ip];
                        let wp_over_rp = self.w[ip] / rp;
                        for lq in 0..ng {
                            let iq = bq + lq;
                            let rq = self.r[iq];
                            mat[(ip, iq)] = wp_over_rp * (rq / rp).powi(ki) * self.w[iq];
                        }
                    }
                } else if eq > ep {
                    for lp in 0..ng {
                        let ip = bp + lp;
                        let rp = self.r[ip];
                        let wp = self.w[ip];
                        for lq in 0..ng {
                            let iq = bq + lq;
                            let rq = self.r[iq];
                            mat[(ip, iq)] = wp * (rp / rq).powi(ki) * (self.w[iq] / rq);
                        }
                    }
                } else {
                    for lp in 0..ng {
                        let ip = bp + lp;
                        let rp = self.r[ip];
                        let wp = self.w[ip];
                        for lq in 0..ng {
                            let iq = bq + lq;
                            let rq = self.r[iq];
                            let inner = self.w_lo[lp][lq] * (rq / rp).powi(ki) / rp;
                            let outer = self.w_hi[lp][lq] * (rp / rq).powi(ki) / rq;
                            mat[(ip, iq)] = wp * hp * (inner + outer);
                        }
                    }
                }
            }
        }
        mat
    }

    /// Exact weighted Breit retardation kernel matrix `B_w[l]` (`n_quad x n_quad`) such that
    /// `f^T * B_w[l] * g == int dr dr' f(r) B_l(r, r') g(r')` to full piecewise-Gauss precision.
    pub fn weighted_breit_retardation_kernel(&self, l: usize) -> Mat<f64> {
        let nq = self.n_quad();
        let ng = self.n_gauss;
        let li = l as i32;
        let c1 = 1.0 / ((2 * li + 3) as f64);
        let c2 = 1.0 / ((2 * li - 1) as f64);
        let mut mat = Mat::<f64>::zeros(nq, nq);

        for ep in 0..self.n_spans {
            let bp = ep * ng;
            let hp = 0.5 * (self.edges[ep + 1] - self.edges[ep]);
            for eq in 0..self.n_spans {
                let bq = eq * ng;
                if eq < ep {
                    // rq < rp: u = rp, x = rq / rp
                    for lp in 0..ng {
                        let ip = bp + lp;
                        let rp = self.r[ip];
                        let wp_rp = self.w[ip] * rp;
                        for lq in 0..ng {
                            let iq = bq + lq;
                            let x = self.r[iq] / rp;
                            let x_l = x.powi(li);
                            let bl = c1 * x_l * x * x - c2 * x_l;
                            mat[(ip, iq)] = wp_rp * bl * self.w[iq];
                        }
                    }
                } else if eq > ep {
                    // rp < rq: u = rq, x = rp / rq
                    for lp in 0..ng {
                        let ip = bp + lp;
                        let rp = self.r[ip];
                        let wp = self.w[ip];
                        for lq in 0..ng {
                            let iq = bq + lq;
                            let rq = self.r[iq];
                            let x = rp / rq;
                            let x_l = x.powi(li);
                            let bl = c1 * x_l * x * x - c2 * x_l;
                            mat[(ip, iq)] = wp * rq * bl * self.w[iq];
                        }
                    }
                } else {
                    for lp in 0..ng {
                        let ip = bp + lp;
                        let rp = self.r[ip];
                        let wp = self.w[ip];
                        for lq in 0..ng {
                            let iq = bq + lq;
                            let rq = self.r[iq];
                            let x_in = rq / rp;
                            let x_in_l = x_in.powi(li);
                            let k_in = rp * (c1 * x_in_l * x_in * x_in - c2 * x_in_l);
                            let x_out = rp / rq;
                            let x_out_l = x_out.powi(li);
                            let k_out = rq * (c1 * x_out_l * x_out * x_out - c2 * x_out_l);
                            mat[(ip, iq)] =
                                wp * hp * (self.w_lo[lp][lq] * k_in + self.w_hi[lp][lq] * k_out);
                        }
                    }
                }
            }
        }
        mat
    }

    /// Exact Breit retardation radial potential:
    /// `Psi_L[f](r) = int_0^R B_L(r, r') f(r') dr'`, where
    /// `B_L(r, r') = u * [ x^{L+2}/(2L+3) - x^L/(2L-1) ]`, `u = max(r, r')`, `x = min(r, r')/u`.
    pub fn breit_retardation_potential_l(&self, l: usize, f: &[f64]) -> Vec<f64> {
        let li = l as i32;
        let c1 = 1.0 / ((2 * li + 3) as f64);
        let c2 = 1.0 / ((2 * li - 1) as f64);
        let in1 = self.cumulative_inner(li + 2, li + 1, f);
        let out1 = self.cumulative_outer(li + 2, li + 1, f);
        let in2 = self.cumulative_inner(li, li - 1, f);
        let out2 = self.cumulative_outer(li, li - 1, f);
        let nq = self.n_quad();
        let mut res = vec![0.0; nq];
        for i in 0..nq {
            res[i] = c1 * (in1[i] + out1[i]) - c2 * (in2[i] + out2[i]);
        }
        res
    }
}

/// Exact overflow-free `O(N_q)` semi-separable piecewise-Gauss radial integral operator for
/// `K_w(r, r') = w(r) * [ r^{-beta} r'^alpha (r' < r) + r^alpha r'^{-beta} (r < r') ] * w(r')`.
///
/// Contracts `F^T K_w G` over compactly supported B-spline span blocks (`span_active_cols`) in
/// `O(n_spans * order_k^2 * n_gauss^2 + n_spans * order_k * n_dim)` time instead of dense
/// `O(n_quad^2 * n_dim)` GEMMs, matching `weighted_coulomb_kernel` / `weighted_breit_retardation_kernel`
/// to full IEEE-754 precision.
#[derive(Debug, Clone)]
pub struct SemiSepKernel {
    n_spans: usize,
    ng: usize,
    u_in: Vec<Vec<f64>>,
    v_in: Vec<Vec<f64>>,
    step_in: Vec<f64>,
    u_out: Vec<Vec<f64>>,
    v_out: Vec<Vec<f64>>,
    step_out: Vec<f64>,
    diag: Vec<Vec<f64>>,
}

/// Scratch shared by all orbital and multipole contractions for one exchange matrix.
pub(super) struct ExchangeWorkspace<'a> {
    n: usize,
    active: &'a [Vec<usize>],
    out: &'a mut [f64],
    moments: Vec<Vec<[f64; 4]>>,
    forward: Vec<f64>,
    backward: Vec<f64>,
    local: Vec<f64>,
}

impl<'a> ExchangeWorkspace<'a> {
    pub(super) fn new(n: usize, active: &'a [Vec<usize>], out: &'a mut [f64]) -> Self {
        Self {
            n,
            active,
            out,
            moments: active.iter().map(|a| vec![[0.0; 4]; a.len()]).collect(),
            forward: vec![0.0; n * active.len()],
            backward: vec![0.0; n * active.len()],
            local: Vec::new(),
        }
    }
}

fn add_scaled(dst: &mut [f64], scale: f64, src: &[f64]) {
    for (v, &x) in dst.iter_mut().zip(src) {
        *v += scale * x;
    }
}

impl SemiSepKernel {
    /// Build the exact semi-separable operator for exponents `(alpha, beta)`.
    pub fn from_alpha_beta(grid: &BSplineGrid, alpha: i32, beta: i32) -> Self {
        let n_spans = grid.n_spans;
        let ng = grid.n_gauss;
        let mut u_in = Vec::with_capacity(n_spans);
        let mut v_in = Vec::with_capacity(n_spans);
        let mut step_in = Vec::with_capacity(n_spans);
        let mut u_out = Vec::with_capacity(n_spans);
        let mut v_out = Vec::with_capacity(n_spans);
        let mut step_out = Vec::with_capacity(n_spans);
        let mut diag = Vec::with_capacity(n_spans);

        for e in 0..n_spans {
            let t0 = grid.edges[e];
            let t1 = grid.edges[e + 1];
            let half = 0.5 * (t1 - t0);
            let base = e * ng;
            let scale_in = t1.powi(alpha - beta);
            let t_ref = if e == 0 { t1 } else { t0 };
            let scale_out = t_ref.powi(alpha - beta);

            let mut uin = vec![0.0; ng];
            let mut vin = vec![0.0; ng];
            let mut uout = vec![0.0; ng];
            let mut vout = vec![0.0; ng];
            let mut dmat = vec![0.0; ng * ng];

            let st_in = if e == 0 { 0.0 } else { (t0 / t1).powi(beta) };
            let st_out = if e == 0 { 0.0 } else { (t0 / t1).powi(alpha) };

            let mut rp_in = vec![0.0; ng];
            let mut rp_out = vec![0.0; ng];
            for p in 0..ng {
                let rp = grid.r[base + p];
                rp_in[p] = (rp / t1).powi(alpha);
                rp_out[p] = (t_ref / rp).powi(beta);
                vin[p] = scale_in * half * grid.ref_w[p] * rp_in[p];
                if e > 0 {
                    vout[p] = scale_out * half * grid.ref_w[p] * rp_out[p];
                }
            }

            for q in 0..ng {
                let rq = grid.r[base + q];
                let wq = grid.w[base + q];
                if e > 0 {
                    uin[q] = wq * (t0 / rq).powi(beta);
                }
                uout[q] = wq * (rq / t1).powi(alpha);
                let in_pref = wq * scale_in * (t1 / rq).powi(beta) * half;
                let out_pref = wq * scale_out * (rq / t_ref).powi(alpha) * half;
                let row = q * ng;
                let wlo_q = &grid.w_lo[q];
                let whi_q = &grid.w_hi[q];
                for p in 0..ng {
                    dmat[row + p] = in_pref * wlo_q[p] * rp_in[p] + out_pref * whi_q[p] * rp_out[p];
                }
            }

            u_in.push(uin);
            v_in.push(vin);
            step_in.push(st_in);
            u_out.push(uout);
            v_out.push(vout);
            step_out.push(st_out);
            diag.push(dmat);
        }

        Self { n_spans, ng, u_in, v_in, step_in, u_out, v_out, step_out, diag }
    }

    /// Build the exact semi-separable Coulomb multipole kernel `k` (`r_<^k / r_>^{k+1}`).
    pub fn coulomb(grid: &BSplineGrid, k: usize) -> Self {
        let ki = k as i32;
        Self::from_alpha_beta(grid, ki, ki + 1)
    }

    /// Accumulate `out_rm += scale * F^T * K_w * G` into row-major `out_rm` (`n * n`), where
    /// `f_blocks[e]` and `g_blocks[e]` store `span_active_cols[e].len() * ng` contiguous entries
    /// `(loc * ng + q)` for each span `e = 0..n_spans`.
    pub fn contract_blocks_add(
        &self,
        n: usize,
        span_active_cols: &[Vec<usize>],
        f_blocks: &[Vec<f64>],
        g_blocks: &[Vec<f64>],
        scale: f64,
        out_rm: &mut [f64],
    ) {
        if scale != 0.0 && n != 0 {
            self.add(
                &mut ExchangeWorkspace::new(n, span_active_cols, out_rm),
                f_blocks,
                g_blocks,
                scale,
            );
        }
    }

    pub(super) fn add(
        &self,
        work: &mut ExchangeWorkspace<'_>,
        f_blocks: &[Vec<f64>],
        g_blocks: &[Vec<f64>],
        scale: f64,
    ) {
        let n = work.n;
        let span_active_cols = work.active;
        let out_rm = &mut *work.out;
        let n_spans = self.n_spans;
        let ng = self.ng;
        for e in 0..n_spans {
            let act = &span_active_cols[e];
            let n_act = act.len();
            let fb = &f_blocks[e];
            let gb = &g_blocks[e];
            let uin = &self.u_in[e];
            let uout = &self.u_out[e];
            let vin = &self.v_in[e];
            let vout = &self.v_out[e];
            let dmat = &self.diag[e];

            let moments = &mut work.moments[e];
            for loc in 0..n_act {
                let f_sl = &fb[loc * ng..(loc + 1) * ng];
                let g_sl = &gb[loc * ng..(loc + 1) * ng];
                let mut sai = 0.0;
                let mut sbo = 0.0;
                let mut smi = 0.0;
                let mut smo = 0.0;
                for q in 0..ng {
                    let fv = f_sl[q];
                    let gv = g_sl[q];
                    sai += fv * uin[q];
                    sbo += fv * uout[q];
                    smi += gv * vin[q];
                    smo += gv * vout[q];
                }
                moments[loc] = [sai, sbo, smi, smo];
            }

            // Multiply the entire active block D G, then F^T (D G). Keep
            // the right-hand sides contiguous for vectorized row updates.
            if n_act == 0 {
                continue;
            }
            let size = ng * n_act;
            work.local.resize(2 * size + n_act, 0.0);
            let (g, rest) = work.local.split_at_mut(size);
            let (dg, row) = rest.split_at_mut(size);
            for (j, col) in gb.chunks_exact(ng).enumerate() {
                for (q, &x) in col.iter().enumerate() {
                    g[q * n_act + j] = x;
                }
            }
            for (d, result) in dmat.chunks_exact(ng).zip(dg.chunks_exact_mut(n_act)) {
                result.fill(0.0);
                for (&coeff, values) in d.iter().zip(g.chunks_exact(n_act)) {
                    add_scaled(result, coeff, values);
                }
            }
            for (&col_f, f) in act.iter().zip(fb.chunks_exact(ng)) {
                row.fill(0.0);
                for (&coeff, values) in f.iter().zip(dg.chunks_exact(n_act)) {
                    add_scaled(row, coeff, values);
                }
                let dst = &mut out_rm[col_f * n..(col_f + 1) * n];
                for (&col_g, &dot) in act.iter().zip(row.iter()) {
                    dst[col_g] += scale * dot;
                }
            }
        }

        // Exact overflow-free forward & backward span sweeps (`n_spans x n` row-major)
        let s_at = &mut work.forward;
        for e in 0..n_spans.saturating_sub(1) {
            let step = self.step_in[e];
            let (prev_all, next_all) = s_at.split_at_mut((e + 1) * n);
            let prev_row = &prev_all[e * n..];
            let next_row = &mut next_all[..n];
            if step != 0.0 {
                for (dst, &src) in next_row.iter_mut().zip(prev_row.iter()) {
                    *dst = step * src;
                }
            } else {
                next_row.fill(0.0);
            }
            for (&col, m) in span_active_cols[e].iter().zip(&work.moments[e]) {
                next_row[col] += m[2];
            }
        }

        let t_at = &mut work.backward;
        for e in (1..n_spans).rev() {
            let step = self.step_out[e];
            let (prev_all, cur_all) = t_at.split_at_mut(e * n);
            let prev_row = &mut prev_all[(e - 1) * n..];
            let cur_row = &cur_all[..n];
            if step != 0.0 {
                for (dst, &src) in prev_row.iter_mut().zip(cur_row.iter()) {
                    *dst = step * src;
                }
            } else {
                prev_row.fill(0.0);
            }
            for (&col, m) in span_active_cols[e].iter().zip(&work.moments[e]) {
                prev_row[col] += m[3];
            }
        }

        // Contiguous SIMD row-major rank-1 accumulation over active spans only
        for e in 0..n_spans {
            let s_row = &s_at[e * n..(e + 1) * n];
            let t_row = &t_at[e * n..(e + 1) * n];
            for (&col_f, m) in span_active_cols[e].iter().zip(&work.moments[e]) {
                let sc_in = scale * m[0];
                let sc_out = scale * m[1];
                let out_row = &mut out_rm[col_f * n..(col_f + 1) * n];
                for ((dst, &sv), &tv) in out_row.iter_mut().zip(s_row.iter()).zip(t_row.iter()) {
                    *dst += sc_in * sv + sc_out * tv;
                }
            }
        }
    }
}

/// Exact `O(N_q)` semi-separable Breit retardation kernel `B_w[l] = c1 K(l+2, l+1) - c2 K(l, l-1)`.
#[derive(Debug, Clone)]
pub struct BreitRetardationKernel {
    k1: SemiSepKernel,
    k2: SemiSepKernel,
    c1: f64,
    c2: f64,
}

impl BreitRetardationKernel {
    pub fn new(grid: &BSplineGrid, l: usize) -> Self {
        let li = l as i32;
        Self {
            k1: SemiSepKernel::from_alpha_beta(grid, li + 2, li + 1),
            k2: SemiSepKernel::from_alpha_beta(grid, li, li - 1),
            c1: 1.0 / ((2 * li + 3) as f64),
            c2: 1.0 / ((2 * li - 1) as f64),
        }
    }

    /// Accumulate `out_rm += scale * F^T * B_w[l] * G` into row-major `out_rm` (`n * n`).
    pub fn contract_blocks_add(
        &self,
        n: usize,
        span_active_cols: &[Vec<usize>],
        f_blocks: &[Vec<f64>],
        g_blocks: &[Vec<f64>],
        scale: f64,
        out_rm: &mut [f64],
    ) {
        if scale != 0.0 && n != 0 {
            self.add(
                &mut ExchangeWorkspace::new(n, span_active_cols, out_rm),
                f_blocks,
                g_blocks,
                scale,
            );
        }
    }

    pub(super) fn add(
        &self,
        work: &mut ExchangeWorkspace<'_>,
        f_blocks: &[Vec<f64>],
        g_blocks: &[Vec<f64>],
        scale: f64,
    ) {
        self.k1.add(work, f_blocks, g_blocks, scale * self.c1);
        self.k2.add(work, f_blocks, g_blocks, -scale * self.c2);
    }
}

/// Precompute exact Lagrange interpolation weights for integrating over `[-1, xi_q]` and `[xi_q, 1]`.
fn build_lagrange_cumulative_weights(
    ref_x: &[f64],
    ref_w: &[f64],
) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let n = ref_x.len();
    // Sub-interval Gauss quadrature of order n integrates degree (2n-1) polynomials exactly,
    // hence integrates degree (n-1) Lagrange basis functions to machine precision.
    let (sub_x, sub_w) = gauss_legendre_nodes_weights(n);

    // Precompute barycentric weights lambda_p = 1 / prod_{m != p} (x_p - x_m)
    let mut bary = vec![1.0; n];
    for p in 0..n {
        let mut prod = 1.0;
        for m in 0..n {
            if m != p {
                prod *= ref_x[p] - ref_x[m];
            }
        }
        bary[p] = 1.0 / prod;
    }

    let eval_lagrange = |t: f64| -> Vec<f64> {
        let mut vals = vec![0.0; n];
        for p in 0..n {
            if (t - ref_x[p]).abs() < 1.0e-15 {
                vals[p] = 1.0;
                return vals;
            }
        }
        let mut denom = 0.0;
        for p in 0..n {
            let term = bary[p] / (t - ref_x[p]);
            vals[p] = term;
            denom += term;
        }
        for v in &mut vals {
            *v /= denom;
        }
        vals
    };

    let mut w_lo = vec![vec![0.0; n]; n];
    let mut w_hi = vec![vec![0.0; n]; n];
    for q in 0..n {
        let xq = ref_x[q];
        // [-1, xq]
        let half_lo = 0.5 * (xq - (-1.0));
        let mid_lo = 0.5 * (xq + (-1.0));
        for (&sx, &sw) in sub_x.iter().zip(sub_w.iter()) {
            let t = mid_lo + half_lo * sx;
            let lvals = eval_lagrange(t);
            for p in 0..n {
                w_lo[q][p] += half_lo * sw * lvals[p];
            }
        }
        // [xq, 1]
        for p in 0..n {
            w_hi[q][p] = ref_w[p] - w_lo[q][p];
        }
    }
    (w_lo, w_hi)
}

/// Evaluate the `order_k` nonzero B-splines and their 1st and 2nd derivatives at point `x`
/// lying in knot span `[knots[span], knots[span+1]]` via Piegl & Tiller Algorithm A2.3.
fn eval_bsplines_d012(
    knots: &[f64],
    order_k: usize,
    span: usize,
    x: f64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let p = order_k - 1; // polynomial degree
    let mut ndu = vec![vec![0.0; order_k]; order_k];
    let mut left = vec![0.0; order_k];
    let mut right = vec![0.0; order_k];

    ndu[0][0] = 1.0;
    for j in 1..=p {
        left[j] = x - knots[span + 1 - j];
        right[j] = knots[span + j] - x;
        let mut saved = 0.0;
        for r in 0..j {
            ndu[j][r] = right[r + 1] + left[j - r];
            let temp = ndu[r][j - 1] / ndu[j][r];
            ndu[r][j] = saved + right[r + 1] * temp;
            saved = left[j - r] * temp;
        }
        ndu[j][j] = saved;
    }

    let mut ders = vec![vec![0.0; order_k]; 3];
    for j in 0..=p {
        ders[0][j] = ndu[j][p];
    }

    let mut a = vec![vec![0.0; order_k]; 2];
    for r in 0..=p {
        let mut s1 = 0usize;
        let mut s2 = 1usize;
        a[0][0] = 1.0;
        for k in 1..=2usize {
            let mut d = 0.0;
            let rk = r as isize - k as isize;
            let pk = p as isize - k as isize;
            if r >= k {
                a[s2][0] = a[s1][0] / ndu[(pk + 1) as usize][rk as usize];
                d = a[s2][0] * ndu[rk as usize][pk as usize];
            }
            let j1 = if rk >= -1 { 1 } else { (-rk) as usize };
            let j2 = if (r as isize - 1) <= pk { k - 1 } else { p - r };
            for j in j1..=j2 {
                a[s2][j] =
                    (a[s1][j] - a[s1][j - 1]) / ndu[(pk + 1) as usize][(rk + j as isize) as usize];
                d += a[s2][j] * ndu[(rk + j as isize) as usize][pk as usize];
            }
            if (r as isize) <= pk {
                a[s2][k] = -a[s1][k - 1] / ndu[(pk + 1) as usize][r];
                d += a[s2][k] * ndu[r][pk as usize];
            }
            ders[k][r] = d;
            std::mem::swap(&mut s1, &mut s2);
        }
    }

    let mut mult = p as f64;
    for (k, row) in ders.iter_mut().enumerate().take(3).skip(1) {
        for v in row.iter_mut().take(p + 1) {
            *v *= mult;
        }
        mult *= (p - k) as f64;
    }

    (ders[0].clone(), ders[1].clone(), ders[2].clone())
}

/// Dual-Kinetic-Balance (Shabaev 2004) radial basis for a single Dirac partial wave `kappa`.
///
/// Columns `0..n_f` have the positive-energy kinetic-balance form `(f_i, D_kappa^+ f_i / (2c))`,
/// and columns `n_f..n_dim` have the negative-energy form `(D_kappa^- f_i / (2c), f_i)`,
/// using an identical clamped scalar generator set `{f_i}` that vanishes at `r = 0` and `r = R`.
#[derive(Debug, Clone)]
pub struct DkbChannelBasis {
    pub kappa: i32,
    pub l: usize,
    pub j: f64,
    pub n_f: usize,
    pub n_g: usize,
    pub n_dim: usize,
    /// Upper component `p_i(r_q)` for basis column `i = 0..n_dim`.
    pub p_col: Vec<Vec<f64>>,
    /// Lower component `q_i(r_q)` for basis column `i = 0..n_dim`.
    pub q_col: Vec<Vec<f64>>,
    /// `D_kappa^+ p_i(r_q)` for basis column `i = 0..n_dim`.
    pub dp_plus_col: Vec<Vec<f64>>,
    /// `D_kappa^- q_i(r_q)` for basis column `i = 0..n_dim`.
    pub dq_minus_col: Vec<Vec<f64>>,
    /// Per-span list of basis column indices (`0..n_dim`) with nonzero support on span `e`.
    pub span_active_cols: Vec<Vec<usize>>,
    /// Exact symmetric positive-definite overlap matrix `S_{ij} = <p_i p_j + q_i q_j>_G`.
    pub overlap: Mat<f64>,
    /// Free Dirac kinetic + rest-mass matrix `H_0` (with `-2c^2` on lower-lower block).
    pub h_free: Mat<f64>,
    /// Precomputed inverse Cholesky factor `L^{-1}` where `S = L L^T`, for fast `H C = S C E`.
    chol_l_inv: Mat<f64>,
}

impl DkbChannelBasis {
    /// Build the Shabaev DKB basis for Dirac partial wave `kappa` on `grid` with vanishing cavity
    /// boundary `P(R) = Q(R) = 0`.
    ///
    /// Requires `grid.order_k >= l + 3` for exact finite-nucleus origin regularity.
    pub fn build(grid: &BSplineGrid, kappa: i32) -> Self {
        Self::build_inner(grid, kappa, false).0
    }

    /// Build the unconstrained Shabaev DKB basis for relativistic Bloch R-matrix matching at
    /// `r_0 = grid.r_max` (`end_idx = n_raw`, zero dropped outer B-splines!), with exact symmetric
    /// Dirac-Bloch free Hamiltonian `H_0 + L_D(b=0)` (`L_D(0) = c delta(r - r_0) [0 1; 0 0]`):
    ///   `H_{0,Bloch}[i, j] = <-2c^2 q_i q_j + c ((D_k^+ p_i) q_j + q_i (D_k^+ p_j))>_G`.
    ///
    /// Returns `(basis, u_r0)` where `u_r0[col] = P_col(r_0)` is the exact upper-component
    /// boundary amplitude at `r_0` for solving `(H_Bloch + V - E S) x = u_r0` ->
    /// `R_rel(E) = P(r_0) / (2 c Q(r_0)) = 0.5 * u_r0^T x`.
    pub fn build_bloch(grid: &BSplineGrid, kappa: i32) -> (Self, Vec<f64>) {
        Self::build_inner(grid, kappa, true)
    }

    fn build_inner(grid: &BSplineGrid, kappa: i32, bloch: bool) -> (Self, Vec<f64>) {
        let l = l_from_kappa(kappa);
        let j = j_from_kappa(kappa);
        let n_raw = grid.n_raw;
        let kf = kappa as f64;
        let inv_2c = 0.5 / C_AU;

        let start_idx = if kappa.unsigned_abs() == 1 { 1usize } else { 2usize };
        let end_idx = if bloch { n_raw } else { n_raw - 2 };
        assert!(start_idx + 2 < end_idx, "Not enough B-splines for DKB basis");
        let shared_gens: Vec<Vec<(usize, f64)>> =
            (start_idx..end_idx).map(|i| vec![(i, 1.0)]).collect();
        let f_gens = shared_gens.clone();
        let g_gens = shared_gens;

        let n_f = f_gens.len();
        let n_g = g_gens.len();
        let n_dim = n_f + n_g;
        let nq = grid.n_quad();

        let mut p_col = Vec::with_capacity(n_dim);
        let mut q_col = Vec::with_capacity(n_dim);
        let mut dp_plus_col = Vec::with_capacity(n_dim);
        let mut dq_minus_col = Vec::with_capacity(n_dim);
        let mut u_r0 = vec![0.0; n_dim];

        // Exact boundary values & derivatives of open B-splines at `r_0 = grid.r_max`:
        // Only `B_{n_raw - 1}(r_0) = 1`, `B'_{n_raw - 1}(r_0) = +(k - 1) / h_last`,
        // `B'_{n_raw - 2}(r_0) = -(k - 1) / h_last` are nonzero!
        let r0 = grid.r_max;
        let h_last = grid.edges[grid.n_spans] - grid.edges[grid.n_spans - 1];
        let d_edge = ((grid.order_k - 1) as f64) / h_last;

        let kp1 = kf * (kf + 1.0);
        let km1 = kf * (kf - 1.0);

        // Positive-energy branch u_i = (f_i, D_k^+ f_i / (2c))
        for (col_idx, gen) in f_gens.iter().enumerate() {
            let mut p = vec![0.0; nq];
            let mut q = vec![0.0; nq];
            let mut dp = vec![0.0; nq];
            let mut dq = vec![0.0; nq];
            for &(raw_idx, coef) in gen {
                let bv = &grid.b_val[raw_idx];
                let bd1 = &grid.b_d1[raw_idx];
                let bd2 = &grid.b_d2[raw_idx];
                for iq in 0..nq {
                    let r = grid.r[iq];
                    let f0 = bv[iq];
                    let f1 = bd1[iq];
                    let f2 = bd2[iq];
                    let d_plus_f = f1 + (kf / r) * f0;
                    // D_k^- D_k^+ f = f'' - kappa(kappa + 1) f / r^2
                    let d_minus_d_plus_f = f2 - (kp1 / (r * r)) * f0;
                    p[iq] += coef * f0;
                    dp[iq] += coef * d_plus_f;
                    q[iq] += coef * inv_2c * d_plus_f;
                    dq[iq] += coef * inv_2c * d_minus_d_plus_f;
                }
                if bloch && raw_idx == n_raw - 1 {
                    u_r0[col_idx] += coef;
                }
            }
            p_col.push(p);
            q_col.push(q);
            dp_plus_col.push(dp);
            dq_minus_col.push(dq);
        }

        // Negative-energy branch u_{n_f + i} = (D_k^- g_i / (2c), g_i)
        for (loc_idx, gen) in g_gens.iter().enumerate() {
            let col_idx = n_f + loc_idx;
            let mut p = vec![0.0; nq];
            let mut q = vec![0.0; nq];
            let mut dp = vec![0.0; nq];
            let mut dq = vec![0.0; nq];
            for &(raw_idx, coef) in gen {
                let bv = &grid.b_val[raw_idx];
                let bd1 = &grid.b_d1[raw_idx];
                let bd2 = &grid.b_d2[raw_idx];
                for iq in 0..nq {
                    let r = grid.r[iq];
                    let g0 = bv[iq];
                    let g1 = bd1[iq];
                    let g2 = bd2[iq];
                    let d_minus_g = g1 - (kf / r) * g0;
                    // D_k^+ D_k^- g = g'' - kappa(kappa - 1) g / r^2
                    let d_plus_d_minus_g = g2 - (km1 / (r * r)) * g0;
                    p[iq] += coef * inv_2c * d_minus_g;
                    dp[iq] += coef * inv_2c * d_plus_d_minus_g;
                    q[iq] += coef * g0;
                    dq[iq] += coef * d_minus_g;
                }
                if bloch {
                    if raw_idx == n_raw - 1 {
                        u_r0[col_idx] += coef * inv_2c * (d_edge - kf / r0);
                    } else if raw_idx == n_raw - 2 {
                        u_r0[col_idx] += coef * inv_2c * (-d_edge);
                    }
                }
            }
            p_col.push(p);
            q_col.push(q);
            dp_plus_col.push(dp);
            dq_minus_col.push(dq);
        }

        // Normalize each basis column by its L2 norm sqrt(<p^2 + q^2>) for optimal conditioning of S
        for col in 0..n_dim {
            let mut norm2 = 0.0;
            for iq in 0..nq {
                norm2 += grid.w[iq]
                    * (p_col[col][iq] * p_col[col][iq] + q_col[col][iq] * q_col[col][iq]);
            }
            let inv_norm = 1.0 / norm2.sqrt();
            u_r0[col] *= inv_norm;
            for iq in 0..nq {
                p_col[col][iq] *= inv_norm;
                q_col[col][iq] *= inv_norm;
                dp_plus_col[col][iq] *= inv_norm;
                dq_minus_col[col][iq] *= inv_norm;
            }
        }

        // Record exact compact B-spline span support per span (80-85% of spans are zero per column)
        let ng = grid.n_gauss;
        let mut span_active_cols: Vec<Vec<usize>> = (0..grid.n_spans).map(|_| Vec::new()).collect();
        for col in 0..n_dim {
            let pc = &p_col[col];
            let qc = &q_col[col];
            let dpc = &dp_plus_col[col];
            let dqc = &dq_minus_col[col];
            for (e, act) in span_active_cols.iter_mut().enumerate() {
                let base = e * ng;
                let nonzero = (0..ng).any(|q| {
                    let iq = base + q;
                    pc[iq] != 0.0 || qc[iq] != 0.0 || dpc[iq] != 0.0 || dqc[iq] != 0.0
                });
                if nonzero {
                    act.push(col);
                }
            }
        }

        // Assemble exact overlap S and free Dirac Hamiltonian H_0 (or symmetric H_0 + L_D(0) for Bloch)
        // summing strictly over spans where both basis columns have nonzero support.
        let mut overlap = Mat::<f64>::zeros(n_dim, n_dim);
        let mut h_free = Mat::<f64>::zeros(n_dim, n_dim);
        let minus_2c2 = -2.0 * C_AU * C_AU;

        for (e, act) in span_active_cols.iter().enumerate() {
            let base = e * ng;
            for &i in act {
                let pi = &p_col[i][base..base + ng];
                let qi = &q_col[i][base..base + ng];
                let dpi = &dp_plus_col[i][base..base + ng];
                for &j_col in act {
                    let pj = &p_col[j_col][base..base + ng];
                    let qj = &q_col[j_col][base..base + ng];
                    let dpj = &dp_plus_col[j_col][base..base + ng];
                    let dqj = &dq_minus_col[j_col][base..base + ng];
                    let mut s_acc = 0.0;
                    let mut h_acc = 0.0;
                    if bloch {
                        for q in 0..ng {
                            let wq = grid.w[base + q];
                            s_acc += wq * (pi[q] * pj[q] + qi[q] * qj[q]);
                            h_acc += wq
                                * (minus_2c2 * qi[q] * qj[q]
                                    + C_AU * (dpi[q] * qj[q] + qi[q] * dpj[q]));
                        }
                    } else {
                        for q in 0..ng {
                            let wq = grid.w[base + q];
                            s_acc += wq * (pi[q] * pj[q] + qi[q] * qj[q]);
                            h_acc += wq
                                * (minus_2c2 * qi[q] * qj[q] - C_AU * pi[q] * dqj[q]
                                    + C_AU * qi[q] * dpj[q]);
                        }
                    }
                    overlap[(i, j_col)] += s_acc;
                    h_free[(i, j_col)] += h_acc;
                }
            }
        }

        // Symmetrize floating-point rounding only after building raw matrix (tests check raw asymmetry!)
        let s_sym = crate::linalg::symmetrize(&overlap);
        let l_mat = crate::linalg::cholesky_lower(&s_sym)
            .expect("DKB overlap matrix S must be strictly positive definite");
        let eye = Mat::<f64>::identity(n_dim, n_dim);
        let chol_l_inv = crate::linalg::solve_lower_triangular_mat(&l_mat, &eye)
            .expect("Cholesky lower-triangular solve failed");

        (
            Self {
                kappa,
                l,
                j,
                n_f,
                n_g,
                n_dim,
                p_col,
                q_col,
                dp_plus_col,
                dq_minus_col,
                span_active_cols,
                overlap: s_sym,
                h_free,
                chol_l_inv,
            },
            u_r0,
        )
    }

    /// Assemble a local scalar potential matrix `<p_i V p_j + q_i V q_j>_G` using compact B-spline support.
    pub fn build_local_potential(&self, grid: &BSplineGrid, v_loc: &[f64]) -> Mat<f64> {
        let n = self.n_dim;
        let ng = grid.n_gauss;
        let mut mat = Mat::<f64>::zeros(n, n);
        let wv: Vec<f64> = grid.w.iter().zip(v_loc.iter()).map(|(&w, &v)| w * v).collect();
        for (e, act) in self.span_active_cols.iter().enumerate() {
            let base = e * ng;
            let wv_e = &wv[base..base + ng];
            for (ia, &i) in act.iter().enumerate() {
                let pi = &self.p_col[i][base..base + ng];
                let qi = &self.q_col[i][base..base + ng];
                for &j_col in &act[ia..] {
                    let pj = &self.p_col[j_col][base..base + ng];
                    let qj = &self.q_col[j_col][base..base + ng];
                    let mut acc = 0.0;
                    for q in 0..ng {
                        acc += wv_e[q] * (pi[q] * pj[q] + qi[q] * qj[q]);
                    }
                    mat[(i, j_col)] += acc;
                }
            }
        }
        for i in 0..n {
            for j_col in (i + 1)..n {
                mat[(j_col, i)] = mat[(i, j_col)];
            }
        }
        mat
    }

    /// Assemble an off-diagonal radial matrix `<(p_i q_j + q_i p_j) v_off>_G`
    /// (used directly by the Flambaum-Ginges magnetic self-energy potential `V_mag`).
    pub fn build_offdiag_potential(&self, grid: &BSplineGrid, v_off: &[f64]) -> Mat<f64> {
        let n = self.n_dim;
        let ng = grid.n_gauss;
        let mut mat = Mat::<f64>::zeros(n, n);
        let wv: Vec<f64> = grid.w.iter().zip(v_off.iter()).map(|(&w, &v)| w * v).collect();
        for (e, act) in self.span_active_cols.iter().enumerate() {
            let base = e * ng;
            let wv_e = &wv[base..base + ng];
            for (ia, &i) in act.iter().enumerate() {
                let pi = &self.p_col[i][base..base + ng];
                let qi = &self.q_col[i][base..base + ng];
                for &j_col in &act[ia..] {
                    let pj = &self.p_col[j_col][base..base + ng];
                    let qj = &self.q_col[j_col][base..base + ng];
                    let mut acc = 0.0;
                    for q in 0..ng {
                        acc += wv_e[q] * (pi[q] * qj[q] + qi[q] * pj[q]);
                    }
                    mat[(i, j_col)] += acc;
                }
            }
        }
        for i in 0..n {
            for j_col in (i + 1)..n {
                mat[(j_col, i)] = mat[(i, j_col)];
            }
        }
        mat
    }

    /// Solve the symmetric-definite generalized eigenproblem `H C = S C diag(E)` using the
    /// precomputed Cholesky factor `S = L L^T` and `FeDvr::checked_symmetric_eigen`,
    /// returning `(eigenvalues, eigenvectors_in_dkb_basis)` sorted ascending in energy.
    ///
    /// Positive-energy electron states sit above `-c^2` (`E > -c^2`, with bound electrons
    /// at `-c^2 < E < 0` and discretized continuum electrons at `E > 0`); positron states sit
    /// below `-2c^2`.
    pub fn solve_eigen(&self, h_mat: &Mat<f64>) -> (Vec<f64>, Mat<f64>) {
        let h_sym = crate::linalg::symmetrize(h_mat);
        // Transform to standard symmetric eigenproblem: A = L^{-1} H L^{-T}
        let a_mat = crate::linalg::sym_congruence_lower(&self.chol_l_inv, &h_sym);
        let (mut evals, y_vecs) = FeDvr::checked_symmetric_eigen(&a_mat);
        // Back-transform C = L^{-T} Y so C^T S C = I (evals already sorted ascending)
        let mut c_vecs = crate::linalg::matmul_lower_tr_left(&self.chol_l_inv, &y_vecs);
        // Refine eigenvalues via generalized Rayleigh quotient in the original (H, S) basis
        // to eliminate O(||L^{-1} H L^{-T}|| eps_mach) ~ 1e-11 Ha Householder noise on bound
        // states when nuclear-scale B-splines give ||A|| ~ 10^6-10^7 Ha.
        let hc = crate::linalg::matmul(&h_sym, &c_vecs);
        let sc = crate::linalg::matmul(&self.overlap, &c_vecs);
        let n = evals.len();
        let mut needs_sort = false;
        for k in 0..n {
            let ck = crate::linalg::mat_col_as_slice(&c_vecs, k);
            let hck = crate::linalg::mat_col_as_slice(&hc, k);
            let sck = crate::linalg::mat_col_as_slice(&sc, k);
            let num: f64 = ck.iter().zip(hck).map(|(&c, &hc_i)| c * hc_i).sum();
            let den: f64 = ck.iter().zip(sck).map(|(&c, &sc_i)| c * sc_i).sum();
            if num.is_finite() && den.is_finite() && den > 0.0 {
                let rq = num / den;
                if rq.is_finite() {
                    evals[k] = rq;
                }
            }
            if k > 0 && evals[k] < evals[k - 1] {
                needs_sort = true;
            }
        }
        if needs_sort {
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|&a, &b| evals[a].total_cmp(&evals[b]));
            let sorted_evals: Vec<f64> = order.iter().map(|&idx| evals[idx]).collect();
            let mut sorted_vecs = Mat::<f64>::zeros(c_vecs.nrows(), n);
            for (new_col, &old_col) in order.iter().enumerate() {
                crate::linalg::mat_col_as_slice_mut(&mut sorted_vecs, new_col)
                    .copy_from_slice(crate::linalg::mat_col_as_slice(&c_vecs, old_col));
            }
            evals = sorted_evals;
            c_vecs = sorted_vecs;
        }
        (evals, c_vecs)
    }

    /// Reconstruct a `DiracSpinor` on the quadrature grid from its DKB coefficient vector `c`,
    /// fixing the sign phase so the first significant near-origin lobe of `P(r)` is positive.
    pub fn reconstruct_spinor(&self, n_principal: usize, energy_au: f64, c: &[f64]) -> DiracSpinor {
        let nq = self.p_col[0].len();
        let mut p = vec![0.0; nq];
        let mut q = vec![0.0; nq];
        let mut dp = vec![0.0; nq];
        let mut dq = vec![0.0; nq];
        for (col, &coef) in c.iter().enumerate() {
            if coef == 0.0 {
                continue;
            }
            let pc = &self.p_col[col];
            let qc = &self.q_col[col];
            let dpc = &self.dp_plus_col[col];
            let dqc = &self.dq_minus_col[col];
            for iq in 0..nq {
                p[iq] += coef * pc[iq];
                q[iq] += coef * qc[iq];
                dp[iq] += coef * dpc[iq];
                dq[iq] += coef * dqc[iq];
            }
        }

        let mut coeffs = c.to_vec();
        let max_p = p.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        let thresh = 1.0e-3 * max_p;
        if let Some(&first_sig) = p.iter().find(|&&v| v.abs() > thresh) {
            if first_sig < 0.0 {
                for v in &mut p {
                    *v = -*v;
                }
                for v in &mut q {
                    *v = -*v;
                }
                for v in &mut dp {
                    *v = -*v;
                }
                for v in &mut dq {
                    *v = -*v;
                }
                for v in &mut coeffs {
                    *v = -*v;
                }
            }
        }

        DiracSpinor {
            n: n_principal,
            kappa: self.kappa,
            l: self.l,
            j: self.j,
            energy_au,
            p,
            q,
            dp_plus: dp,
            dq_minus: dq,
            coeffs,
        }
    }

    /// Return all positive-energy electron eigenpairs (`E > -c^2`) from `(evals, evecs)`,
    /// indexing principal quantum number `n = l + 1 + idx`.
    pub fn extract_electron_spectrum(&self, evals: &[f64], evecs: &Mat<f64>) -> Vec<DiracSpinor> {
        let thresh = -C_AU * C_AU;
        let mut out = Vec::new();
        let mut idx = 0usize;
        for (col, &e) in evals.iter().enumerate() {
            if e > thresh {
                let c = crate::linalg::mat_col_as_slice(evecs, col);
                out.push(self.reconstruct_spinor(self.l + 1 + idx, e, c));
                idx += 1;
            }
        }
        out
    }
}

/// Exact point-Coulomb Dirac bound-state energy `E = E_tot - c^2` in Hartrees.
pub use crate::constants::exact_dirac_hydrogen_energy_au;

/// Convenience helper: solve one-electron Dirac equation in a local spherical nuclear potential.
pub fn solve_one_electron_dirac(
    z: u32,
    nuclear: NuclearModel,
    kappa: i32,
    grid: &BSplineGrid,
) -> (DkbChannelBasis, Vec<DiracSpinor>) {
    let basis = DkbChannelBasis::build(grid, kappa);
    let v_nuc = nuclear.potential_on_grid(z, &grid.r);
    let h_tot = &basis.h_free + basis.build_local_potential(grid, &v_nuc);
    let (evals, evecs) = basis.solve_eigen(&h_tot);
    let states = basis.extract_electron_spectrum(&evals, &evecs);
    (basis, states)
}

#[cfg(test)]
#[path = "../unit_tests/dcb/bspline.rs"]
mod tests;
