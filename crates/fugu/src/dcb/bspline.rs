//! Order-`k` open B-splines on a sinh radial grid and Shabaev Dual-Kinetic-Balance (DKB)
//! four-component radial Dirac basis with exact regular origin, reflecting cavity wall
//! `P(R) = 0`, and overflow-free piecewise-Gauss cumulative Coulomb (`A_L`) and Breit
//! retardation (`B_L`) radial integral kernels.

use colmat::{Col, Mat};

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

/// Helper: orbital angular momentum `l` from Dirac `kappa`.
#[inline]
pub fn l_from_kappa(kappa: i32) -> usize {
    if kappa > 0 {
        kappa as usize
    } else {
        (-kappa - 1) as usize
    }
}

/// Helper: total angular momentum `j = |kappa| - 1/2`.
#[inline]
pub fn j_from_kappa(kappa: i32) -> f64 {
    (kappa.unsigned_abs() as f64) - 0.5
}

/// Helper: lower-component orbital angular momentum `l_bar = l(-kappa)`.
#[inline]
pub fn l_bar_from_kappa(kappa: i32) -> usize {
    l_from_kappa(-kappa)
}

/// Helper: Dirac `kappa` from `(l, j)`.
#[inline]
pub fn kappa_from_lj(l: usize, j: f64) -> i32 {
    if j > l as f64 {
        -((l + 1) as i32)
    } else {
        l as i32
    }
}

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
        if scale == 0.0 || n == 0 {
            return;
        }
        let n_spans = self.n_spans;
        let ng = self.ng;
        let mut a_in: Vec<Vec<f64>> = Vec::with_capacity(n_spans);
        let mut b_out: Vec<Vec<f64>> = Vec::with_capacity(n_spans);
        let mut m_in: Vec<Vec<f64>> = Vec::with_capacity(n_spans);
        let mut m_out: Vec<Vec<f64>> = Vec::with_capacity(n_spans);
        let mut tmp = vec![0.0; ng];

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

            let mut ai = vec![0.0; n_act];
            let mut bo = vec![0.0; n_act];
            let mut mi = vec![0.0; n_act];
            let mut mo = vec![0.0; n_act];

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
                ai[loc] = sai;
                bo[loc] = sbo;
                mi[loc] = smi;
                mo[loc] = smo;
            }

            // Local diagonal-span contraction `out[col_f, col_g] += scale * f_loc^T * diag[e] * g_loc`
            for (loc_g, &col_g) in act.iter().enumerate() {
                let g_sl = &gb[loc_g * ng..(loc_g + 1) * ng];
                for (q, dst) in tmp.iter_mut().enumerate() {
                    let drow = &dmat[q * ng..(q + 1) * ng];
                    let mut acc = 0.0;
                    for (&d, &g) in drow.iter().zip(g_sl.iter()) {
                        acc += d * g;
                    }
                    *dst = acc;
                }
                for (loc_f, &col_f) in act.iter().enumerate() {
                    let f_sl = &fb[loc_f * ng..(loc_f + 1) * ng];
                    let mut dot = 0.0;
                    for (&f, &t) in f_sl.iter().zip(tmp.iter()) {
                        dot += f * t;
                    }
                    out_rm[col_f * n + col_g] += scale * dot;
                }
            }

            a_in.push(ai);
            b_out.push(bo);
            m_in.push(mi);
            m_out.push(mo);
        }

        // Exact overflow-free forward & backward span sweeps (`n_spans x n` row-major)
        let mut s_at = vec![0.0; n_spans * n];
        for e in 0..n_spans.saturating_sub(1) {
            let step = self.step_in[e];
            let (prev_all, next_all) = s_at.split_at_mut((e + 1) * n);
            let prev_row = &prev_all[e * n..];
            let next_row = &mut next_all[..n];
            if step != 0.0 {
                for (dst, &src) in next_row.iter_mut().zip(prev_row.iter()) {
                    *dst = step * src;
                }
            }
            for (&col, &mv) in span_active_cols[e].iter().zip(m_in[e].iter()) {
                next_row[col] += mv;
            }
        }

        let mut t_at = vec![0.0; n_spans * n];
        for e in (1..n_spans).rev() {
            let step = self.step_out[e];
            let (prev_all, cur_all) = t_at.split_at_mut(e * n);
            let prev_row = &mut prev_all[(e - 1) * n..];
            let cur_row = &cur_all[..n];
            if step != 0.0 {
                for (dst, &src) in prev_row.iter_mut().zip(cur_row.iter()) {
                    *dst = step * src;
                }
            }
            for (&col, &mv) in span_active_cols[e].iter().zip(m_out[e].iter()) {
                prev_row[col] += mv;
            }
        }

        // Contiguous SIMD row-major rank-1 accumulation over active spans only
        for e in 0..n_spans {
            let s_row = &s_at[e * n..(e + 1) * n];
            let t_row = &t_at[e * n..(e + 1) * n];
            let ai = &a_in[e];
            let bo = &b_out[e];
            for (loc, &col_f) in span_active_cols[e].iter().enumerate() {
                let sc_in = scale * ai[loc];
                let sc_out = scale * bo[loc];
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
        if scale == 0.0 || n == 0 {
            return;
        }
        self.k1.contract_blocks_add(
            n,
            span_active_cols,
            f_blocks,
            g_blocks,
            scale * self.c1,
            out_rm,
        );
        self.k2.contract_blocks_add(
            n,
            span_active_cols,
            f_blocks,
            g_blocks,
            -scale * self.c2,
            out_rm,
        );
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
        let (evals, y_vecs) = FeDvr::checked_symmetric_eigen(&a_mat);
        // Back-transform C = L^{-T} Y so C^T S C = I (evals already sorted ascending)
        let c_vecs = crate::linalg::matmul_lower_tr_left(&self.chol_l_inv, &y_vecs);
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

    /// Project an arbitrary local radial spinor action `(vp_q, vq_q)` onto the DKB basis vector:
    /// `vec[i] = <p_i * vp + q_i * vq>_G`.
    pub fn project_spinor_rhs(&self, grid: &BSplineGrid, vp: &[f64], vq: &[f64]) -> Col<f64> {
        let nq = grid.n_quad();
        let mut out = Col::<f64>::zeros(self.n_dim);
        for i in 0..self.n_dim {
            let pi = &self.p_col[i];
            let qi = &self.q_col[i];
            let mut acc = 0.0;
            for iq in 0..nq {
                acc += grid.w[iq] * (pi[iq] * vp[iq] + qi[iq] * vq[iq]);
            }
            out[i] = acc;
        }
        out
    }
}

/// Exact point-Coulomb Dirac bound-state energy `E = E_tot - c^2` in Hartrees.
pub fn exact_dirac_hydrogen_energy_au(z: f64, n: usize, kappa: i32) -> f64 {
    let za = z / C_AU;
    let kf = kappa.unsigned_abs() as f64;
    let nr = (n - kappa.unsigned_abs() as usize) as f64;
    let gamma = (kf * kf - za * za).sqrt();
    let ratio = za / (nr + gamma);
    C_AU * C_AU * ((1.0 + ratio * ratio).powf(-0.5) - 1.0)
}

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
mod tests {
    use super::*;
    use crate::constants::HA_TO_J;

    const HA_TO_EV: f64 = HA_TO_J / crate::constants::E_CHARGE_SI;

    #[test]
    fn bspline_partition_of_unity_and_cumulative_kernels_are_exact() {
        let grid = BSplineGrid::new_sinh(40.0, 48, 8, 12, 1.0e-4);
        let nq = grid.n_quad();

        // Partition of unity: sum B_j = 1, sum B'_j = 0, sum B''_j = 0
        for iq in 0..nq {
            let s0: f64 = (0..grid.n_raw).map(|j| grid.b_val[j][iq]).sum();
            let s1: f64 = (0..grid.n_raw).map(|j| grid.b_d1[j][iq]).sum();
            let s2: f64 = (0..grid.n_raw).map(|j| grid.b_d2[j][iq]).sum();
            assert!((s0 - 1.0).abs() < 1.0e-13, "sum B != 1 at iq={iq}: {s0}");
            assert!(s1.abs() < 1.0e-9, "sum B' != 0 at iq={iq}: {s1}");
            assert!(s2.abs() < 1.0e-5, "sum B'' != 0 at iq={iq}: {s2}");
        }

        // Exact analytical Coulomb kernel check on f(r) = 4 r^2 e^{-2 r} (exact 1s^2 density)
        // Phi_0[f](r) = [1 - (1 + r) e^{-2r}] / r = [-expm1(-2r) - r e^{-2r}] / r (cancellation-free!)
        let f_1s: Vec<f64> = grid.r.iter().map(|&r| 4.0 * r * r * (-2.0 * r).exp()).collect();
        let phi0 = grid.coulomb_potential_l(0, &f_1s);
        let mut max_rel_0 = 0.0_f64;
        for (iq, &r) in grid.r.iter().enumerate() {
            let exact = if r < 1.0e-3 {
                // Exact Taylor series: (1 - (1+r)e^{-2r})/r = 1 - (2/3) r^2 + (2/3) r^3 - (2/5) r^4 + ...
                1.0 - (2.0 / 3.0) * r * r + (2.0 / 3.0) * r.powi(3) - 0.4 * r.powi(4)
            } else {
                (-(-2.0 * r).exp_m1() - r * (-2.0 * r).exp()) / r
            };
            let rel = (phi0[iq] - exact).abs() / exact.abs();
            max_rel_0 = max_rel_0.max(rel);
        }
        assert!(max_rel_0 < 1.0e-12, "Coulomb L=0 max rel err = {max_rel_0:.3e}");

        // Exact analytical check on Breit retardation kernel B_0(r, r') = r_> + r_<^2 / (3 r_>)
        // For f(r) = 4 r^2 e^{-2r} on [0, inf):
        // int_0^r (r'^2/(3r) + r) 4 r'^2 e^{-2r'} dr' + int_r^inf (r^2/(3r') + r') 4 r'^2 e^{-2r'} dr'
        // Evaluate via exact analytical closed form:
        // int_0^r r'^4 e^{-2r'} dr' = (3/4) - e^{-2r}(r^4/2 + r^3 + 3r^2/2 + 3r/2 + 3/4)
        // int_0^r r'^2 e^{-2r'} dr' = (1/4) - e^{-2r}(r^2/2 + r/2 + 1/4)
        // int_r^inf r' e^{-2r'} dr' = e^{-2r}(r/2 + 1/4)
        // int_r^inf r'^3 e^{-2r'} dr' = e^{-2r}(r^3/2 + 3r^2/4 + 3r/4 + 3/8)
        let psi0 = grid.breit_retardation_potential_l(0, &f_1s);
        let mut max_rel_b0 = 0.0_f64;
        for (iq, &r) in grid.r.iter().enumerate() {
            let e2 = (-2.0 * r).exp();
            let i4_in = 0.75 - e2 * (0.5 * r.powi(4) + r.powi(3) + 1.5 * r * r + 1.5 * r + 0.75);
            let i2_in = 0.25 - e2 * (0.5 * r * r + 0.5 * r + 0.25);
            let i1_out = e2 * (0.5 * r + 0.25);
            let i3_out = e2 * (0.5 * r.powi(3) + 0.75 * r * r + 0.75 * r + 0.375);
            let exact = 4.0 * (i4_in / (3.0 * r) + r * i2_in + (r * r / 3.0) * i1_out + i3_out);
            let rel = (psi0[iq] - exact).abs() / exact.abs();
            max_rel_b0 = max_rel_b0.max(rel);
        }
        assert!(max_rel_b0 < 1.0e-12, "Breit B_0 max rel err = {max_rel_b0:.3e}");

        // Symmetry check for L = 1, 2, 3: int g(r) Psi_L[h](r) dr == int h(r) Psi_L[g](r) dr
        let g_fn: Vec<f64> = grid.r.iter().map(|&r| r.powi(3) * (-1.3 * r).exp()).collect();
        let h_fn: Vec<f64> = grid.r.iter().map(|&r| r.powi(4) * (-0.9 * r).exp()).collect();
        for l in 0..=4 {
            let ph = grid.coulomb_potential_l(l, &h_fn);
            let pg = grid.coulomb_potential_l(l, &g_fn);
            let lhs: f64 = grid.w.iter().enumerate().map(|(i, &w)| w * g_fn[i] * ph[i]).sum();
            let rhs: f64 = grid.w.iter().enumerate().map(|(i, &w)| w * h_fn[i] * pg[i]).sum();
            assert!((lhs - rhs).abs() / lhs.abs() < 1.0e-13, "Coulomb L={l} asymmetry");

            let bh = grid.breit_retardation_potential_l(l, &h_fn);
            let bg = grid.breit_retardation_potential_l(l, &g_fn);
            let blhs: f64 = grid.w.iter().enumerate().map(|(i, &w)| w * g_fn[i] * bh[i]).sum();
            let brhs: f64 = grid.w.iter().enumerate().map(|(i, &w)| w * h_fn[i] * bg[i]).sum();
            assert!((blhs - brhs).abs() / blhs.abs() < 1.0e-13, "Breit B_{l} asymmetry");
        }
    }

    #[test]
    fn dkb_hermiticity_zero_spurious_states_and_exact_dirac_hydrogen() {
        let grid = BSplineGrid::new_sinh(45.0, 44, 8, 10, 1.0e-5);

        // Verify raw unsymmetrized Hermiticity for both kappa < 0 and kappa > 0
        for &kap in &[-1, 1, -2, 2, -3] {
            let basis = DkbChannelBasis::build(&grid, kap);
            let diff = (&basis.h_free - basis.h_free.transpose()).norm_l2();
            let norm = basis.h_free.norm_l2();
            assert!(
                diff / norm < 1.0e-11,
                "DKB H_free non-Hermitian for kappa={kap}: rel diff = {:.3e}",
                diff / norm
            );
        }

        // Hydrogen with resolved tiny finite nucleus (r_rms = 0.05 fm -> 9.4e-7 a0, resolved by first knot)
        // matches exact point-Dirac limit to < 1e-10 while preserving exact finite-nucleus origin regularity
        let tiny_nuc = NuclearModel::fermi_with_diffuseness(1, 0.05, 0.01);
        let h_grid = BSplineGrid::new_sinh(42.0, 76, 8, 10, 0.4 * tiny_nuc.radius_scale_bohr());
        let (_, s_states) = solve_one_electron_dirac(1, tiny_nuc, -1, &h_grid);
        let (_, p1_states) = solve_one_electron_dirac(1, tiny_nuc, 1, &h_grid);
        let (_, p3_states) = solve_one_electron_dirac(1, tiny_nuc, -2, &h_grid);

        let e_1s_ex = exact_dirac_hydrogen_energy_au(1.0, 1, -1);
        let e_2s_ex = exact_dirac_hydrogen_energy_au(1.0, 2, -1);
        let e_2p1_ex = exact_dirac_hydrogen_energy_au(1.0, 2, 1);
        let e_2p3_ex = exact_dirac_hydrogen_energy_au(1.0, 2, -2);

        // Check zero spurious states: lowest kappa=+1 electron state MUST be 2p_{1/2} (~ -0.125 Ha), NOT 1s!
        assert!(
            (p1_states[0].energy_au - e_2p1_ex).abs() < 1.0e-10,
            "spurious state or error in H 2p1/2: got {:.15}, exact {:.15}",
            p1_states[0].energy_au,
            e_2p1_ex
        );
        assert!(
            (s_states[0].energy_au - e_1s_ex).abs() < 1.0e-10,
            "H 1s: got {:.15}, exact {:.15}",
            s_states[0].energy_au,
            e_1s_ex
        );
        assert!(
            (s_states[1].energy_au - e_2s_ex).abs() < 1.0e-10,
            "H 2s: got {:.15}, exact {:.15}",
            s_states[1].energy_au,
            e_2s_ex
        );
        assert!(
            (p3_states[0].energy_au - e_2p3_ex).abs() < 1.0e-10,
            "H 2p3/2: got {:.15}, exact {:.15}",
            p3_states[0].energy_au,
            e_2p3_ex
        );
    }

    #[test]
    fn kozhedub_spherical_fermi_u238_finite_size_shifts_match_published_values() {
        // Kozhedub et al. (2008) Table I spherical 238U91+:
        // r_rms = 5.8569 fm, a = 0.50 fm => E_Fermi - E_point = +198.68, +37.740, +4.413 eV
        let nuc = NuclearModel::fermi_with_diffuseness(92, 5.8569, 0.50);
        let grid = BSplineGrid::new_sinh(0.8, 56, 8, 12, 0.25 * nuc.radius_scale_bohr());

        let (_, s_states) = solve_one_electron_dirac(92, nuc, -1, &grid);
        let (_, p1_states) = solve_one_electron_dirac(92, nuc, 1, &grid);

        let d1s_ev =
            (s_states[0].energy_au - exact_dirac_hydrogen_energy_au(92.0, 1, -1)) * HA_TO_EV;
        let d2s_ev =
            (s_states[1].energy_au - exact_dirac_hydrogen_energy_au(92.0, 2, -1)) * HA_TO_EV;
        let d2p1_ev =
            (p1_states[0].energy_au - exact_dirac_hydrogen_energy_au(92.0, 2, 1)) * HA_TO_EV;

        assert!(
            (d1s_ev - 198.68).abs() < 0.08,
            "U91+ 1s Fermi shift = {d1s_ev:.4} eV (Kozhedub: +198.68 eV)"
        );
        assert!(
            (d2s_ev - 37.740).abs() < 0.02,
            "U91+ 2s Fermi shift = {d2s_ev:.4} eV (Kozhedub: +37.740 eV)"
        );
        assert!(
            (d2p1_ev - 4.413).abs() < 0.01,
            "U91+ 2p1/2 Fermi shift = {d2p1_ev:.4} eV (Kozhedub: +4.413 eV)"
        );
    }
}
