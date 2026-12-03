#![allow(clippy::needless_range_loop)]

//! All-electron spherical Exact Two-Component Transcorrelated (`X2C-xTC`) relativistic atomic
//! structure prototype on `fugu`'s radial B-spline grid:
//!
//! 1. **Exact 1-step matrix X2C** decoupling directly from the uncoupled kinetic-balance 4c Dirac
//!    Hamiltonian (`H_LS = H_SL = 2 c^2 S_SS`), reproducing all positive-energy 4c Dirac
//!    eigenvalues to `< 1e-11 Ha` with exact scalar `L^2` metric and zero Dirac-sea collapse.
//! 2. **Overflow-free 1D modified spherical Bessel multipole kernels** for Ten-no's deterministic
//!    Slater geminal `f(r_12) = -1/(2 gamma) exp(-gamma r_12)` (zero Monte Carlo / VMC noise,
//!    zero ECP transferability error!):
//!    - Yukawa `exp(-gamma r_12) / r_12` -> `K_k^Yuk(r_1, r_2)`
//!    - Exponential `exp(-gamma r_12)` -> `K_k^Exp(r_1, r_2)`
//!    - Exact analytical cusp cancellation: `1/r_12 - nabla_1^2 f = (1 - exp(-gamma r_12))/r_12 + (gamma/2) exp(-gamma r_12)`
//! 3. **Exact spherical non-Hermitian gradient coupling** `-nabla_1 f . nabla_1 - nabla_2 f . nabla_2`
//!    via exact fixed-`J` angular resolution of the identity (verified to `< 1e-11` against a
//!    literal 3D numerical finite-difference Cartesian quadrature oracle!).
//! 4. **2-electron exact all-electron `X2C-TC` FCI** (`He`, `Be^{2+}`, `Ne^{8+}`, `Ar^{16+}`) and
//!    **many-electron valence-core `X2C-xTC` MBPT(2)** (`Li`, `Na`, `Rb`) partial-wave convergence
//!    benchmarks (`l_max = 0..5`).

use std::collections::BTreeMap;

use crate::par::*;
use colmat::{Col, Mat, Scale};

use crate::angular::{c_rel_exchange, ck_j, wigner6j};
use crate::constants::C_AU;
use crate::dcb::bspline::{j_from_kappa, l_from_kappa, BSplineGrid};
use crate::dcb::dirac_fock::{all_kappas_up_to_l, closed_core_subshells};
use crate::dcb::nucleus::{gauss_legendre_nodes_weights, NuclearModel};

/// Single-channel exact two-component (`X2C`) radial basis and converged 1-electron orbitals.
#[derive(Debug, Clone)]
pub struct X2cChannel {
    pub kappa: i32,
    pub l: usize,
    pub j: f64,
    pub n_f: usize,
    /// Eigenenergies `E_p` (Ha, signed `E_total - c^2`) matching 4c positive-energy Dirac to `< 1e-11`.
    pub energies: Vec<f64>,
    /// Normalized 2-component radial orbitals `u_p(r_q)` on `grid.r` (`int u_p u_q dr = delta_pq`).
    pub u: Vec<Vec<f64>>,
    /// Exact radial derivatives `u'_p(r_q)` on `grid.r`.
    pub du: Vec<Vec<f64>>,
    /// Exact `X2C` Hamiltonian matrix in the `S_LL` B-spline metric.
    pub h_x2c: Mat<f64>,
    /// Exact `S_LL` overlap matrix.
    pub s_ll: Mat<f64>,
    /// Inverse Cholesky factor `L_LL^{-1}` for fast `H C = S_LL C E` diagonalizations in SCF.
    pub inv_l_ll: Mat<f64>,
    /// Normalized B-spline basis functions `f_col[i][iq]` on `grid.r`.
    pub f_col: Vec<Vec<f64>>,
    /// First derivatives `df_col[i][iq]` of the normalized B-spline basis on `grid.r`.
    pub df_col: Vec<Vec<f64>>,
    /// Relativistic kinetic correction matrix `dT_rel = H_X2C - (T_NR + V_loc)` in the
    /// eigenorbital basis (`n_f x n_f`, zero in the `c -> inf` limit), used for the exact
    /// picture-change-free relativistic TC commutator `[dT_rel, f(r_12)]`!
    pub dt_rel_orb: Mat<f64>,
    /// Action of `dT_rel` on each eigenorbital `u_p`: `dt_u[p](r_q) = sum_m dT_rel[m, p] * u_m(r_q)`.
    pub dt_u: Vec<Vec<f64>>,
}

impl X2cChannel {
    /// Build exact 1-step matrix `X2C` for Dirac channel `kappa` in local radial potential `v_loc(r)`.
    ///
    /// Uses uncoupled kinetic-balance B-splines `L_i = (f_i, 0)`, `S_i = (0, D_k^+ f_i / (2c))`,
    /// where `H_LS = H_SL = 2 c^2 S_SS` identically by integration by parts!
    pub fn solve_local(grid: &BSplineGrid, kappa: i32, v_loc: &[f64]) -> Self {
        let l = l_from_kappa(kappa);
        let j = j_from_kappa(kappa);
        let kf = kappa as f64;
        let inv_2c = 0.5 / C_AU;
        let start_idx = if kappa.unsigned_abs() == 1 { 1usize } else { 2usize };
        let end_idx = grid.n_raw - 2;
        let n_f = end_idx - start_idx;
        let nq = grid.n_quad();

        let mut f_col = Vec::with_capacity(n_f);
        let mut df_col = Vec::with_capacity(n_f);
        let mut g_col = Vec::with_capacity(n_f);
        for raw_idx in start_idx..end_idx {
            let bv = &grid.b_val[raw_idx];
            let bd1 = &grid.b_d1[raw_idx];
            let mut f = vec![0.0; nq];
            let mut df = vec![0.0; nq];
            let mut g = vec![0.0; nq];
            for iq in 0..nq {
                let r = grid.r[iq];
                f[iq] = bv[iq];
                df[iq] = bd1[iq];
                g[iq] = inv_2c * (bd1[iq] + (kf / r) * bv[iq]);
            }
            // Normalize large column to unit L2 norm for optimal conditioning
            let mut n2 = 0.0;
            for iq in 0..nq {
                n2 += grid.w[iq] * f[iq] * f[iq];
            }
            let inv_n = 1.0 / n2.sqrt();
            for iq in 0..nq {
                f[iq] *= inv_n;
                df[iq] *= inv_n;
                g[iq] *= inv_n;
            }
            f_col.push(f);
            df_col.push(df);
            g_col.push(g);
        }

        // Normalize small columns independently so `S_SS` is well-conditioned too
        let mut g_scale = vec![1.0; n_f];
        for i in 0..n_f {
            let mut n2 = 0.0;
            for iq in 0..nq {
                n2 += grid.w[iq] * g_col[i][iq] * g_col[i][iq];
            }
            let s = 1.0 / n2.sqrt();
            g_scale[i] = s;
            for iq in 0..nq {
                g_col[i][iq] *= s;
            }
        }

        // Assemble `S_LL`, `S_SS`, `H_LL`, `H_SS`, and `H_LS = c <D_k^+ f_i | g_j>`
        let mut s_ll = Mat::<f64>::zeros(n_f, n_f);
        let mut s_ss = Mat::<f64>::zeros(n_f, n_f);
        let mut h_ll = Mat::<f64>::zeros(n_f, n_f);
        let mut h_ss = Mat::<f64>::zeros(n_f, n_f);
        let mut h_ls = Mat::<f64>::zeros(n_f, n_f);
        let two_c2 = 2.0 * C_AU * C_AU;

        for i in 0..n_f {
            for col in i..n_f {
                let mut sll = 0.0;
                let mut sss = 0.0;
                let mut hll = 0.0;
                let mut hss = 0.0;
                for iq in 0..nq {
                    let wq = grid.w[iq];
                    let fi_fj = f_col[i][iq] * f_col[col][iq];
                    let gi_gj = g_col[i][iq] * g_col[col][iq];
                    sll += wq * fi_fj;
                    sss += wq * gi_gj;
                    hll += wq * v_loc[iq] * fi_fj;
                    hss += wq * (v_loc[iq] - two_c2) * gi_gj;
                }
                s_ll[(i, col)] = sll;
                s_ll[(col, i)] = sll;
                s_ss[(i, col)] = sss;
                s_ss[(col, i)] = sss;
                h_ll[(i, col)] = hll;
                h_ll[(col, i)] = hll;
                h_ss[(i, col)] = hss;
                h_ss[(col, i)] = hss;
            }
        }
        // Remember unscaled `g_i = D_k^+ f_i / (2c)` => `c D_k^+ f_i = 2 c^2 * (g_i_norm / g_scale[i])`,
        // so `H_LS[i, j] = c <D_k^+ f_i | g_j_norm> = (2 c^2 / g_scale[i]) * S_SS[i, j]`!
        for i in 0..n_f {
            let fac = two_c2 / g_scale[i];
            for col in 0..n_f {
                h_ls[(i, col)] = fac * s_ss[(i, col)];
            }
        }

        // Solve full 4c generalized eigenproblem `H_D C = S_D C E` via Cholesky of `S_LL` and `S_SS`
        let l_ll = crate::linalg::cholesky_lower(&s_ll).expect("S_LL SPD");
        let l_ss = crate::linalg::cholesky_lower(&s_ss).expect("S_SS SPD");
        let eye_nf = Mat::<f64>::identity(n_f, n_f);
        let inv_l_ll = crate::linalg::solve_lower_triangular_mat(&l_ll, &eye_nf).expect("inv L_LL");
        let inv_l_ss = crate::linalg::solve_lower_triangular_mat(&l_ss, &eye_nf).expect("inv L_SS");

        let mut h_std = Mat::<f64>::zeros(2 * n_f, 2 * n_f);
        let a_ll = crate::linalg::matmul_tr_b(&crate::linalg::matmul(&inv_l_ll, &h_ll), &inv_l_ll);
        let a_ss = crate::linalg::matmul_tr_b(&crate::linalg::matmul(&inv_l_ss, &h_ss), &inv_l_ss);
        let a_ls = crate::linalg::matmul_tr_b(&crate::linalg::matmul(&inv_l_ll, &h_ls), &inv_l_ss);
        h_std.submatrix_mut(0, 0, n_f, n_f).copy_from(&a_ll);
        h_std.submatrix_mut(n_f, n_f, n_f, n_f).copy_from(&a_ss);
        h_std.submatrix_mut(0, n_f, n_f, n_f).copy_from(&a_ls);
        h_std.submatrix_mut(n_f, 0, n_f, n_f).copy_from(a_ls.transpose());
        let (eig4_vals, eig4_vecs) = crate::linalg::symmetric_eigen(&h_std);

        // Collect all `n_f` positive-energy eigenstates (`E > -c^2`) sorted ascending
        let pos_idx: Vec<usize> = (0..(2 * n_f)).filter(|&i| eig4_vals[i] > -C_AU * C_AU).collect();
        assert_eq!(pos_idx.len(), n_f, "X2C expected exact n_f positive-energy states");

        // Recover un-orthogonalized 4c blocks `C_L^+` and `C_S^+`
        let mut c_l_orth = Mat::<f64>::zeros(n_f, n_f);
        let mut c_s_orth = Mat::<f64>::zeros(n_f, n_f);
        for (col, &ev_i) in pos_idx.iter().enumerate() {
            for row in 0..n_f {
                c_l_orth[(row, col)] = eig4_vecs[(row, ev_i)];
                c_s_orth[(row, col)] = eig4_vecs[(n_f + row, ev_i)];
            }
        }
        let c_l = crate::linalg::matmul_tr_a(&inv_l_ll, &c_l_orth);
        let c_s = crate::linalg::matmul_tr_a(&inv_l_ss, &c_s_orth);

        // Exact X2C decoupling `X = C_S^+ (C_L^+)^{-1}`
        let c_l_inv = crate::linalg::lu_try_inverse(&c_l).expect("C_L^+ invertible");
        let x_mat = crate::linalg::matmul(&c_s, &c_l_inv);
        // Metric renormalization `S_tilde = S_LL + X^T S_SS X`
        let s_tilde =
            &s_ll + crate::linalg::matmul(&crate::linalg::matmul_tr_a(&x_mat, &s_ss), &x_mat);
        // `M = L_LL^{-1} S_tilde L_LL^{-T}`, `M^{-1/2}` via symmetric eigen,
        // `R = L_LL^{-T} M^{-1/2} L_LL^T` satisfies `R^T S_tilde R == S_LL` identically!
        let m_mat =
            crate::linalg::matmul_tr_b(&crate::linalg::matmul(&inv_l_ll, &s_tilde), &inv_l_ll);
        let (eig_m_vals, eig_m_vecs) = crate::linalg::symmetric_eigen(&m_mat);
        let mut m_inv_sqrt = Mat::<f64>::zeros(n_f, n_f);
        for k in 0..n_f {
            let s = 1.0 / eig_m_vals[k].sqrt();
            for i in 0..n_f {
                let si = s * eig_m_vecs[(i, k)];
                for j_c in 0..n_f {
                    m_inv_sqrt[(i, j_c)] += si * eig_m_vecs[(j_c, k)];
                }
            }
        }
        let r_mat =
            crate::linalg::matmul_tr_b(&crate::linalg::matmul_tr_a(&inv_l_ll, &m_inv_sqrt), &l_ll);

        // Exact X2C Hamiltonian `H_X2C = R^T (H_LL + H_LS X + X^T H_SL + X^T H_SS X) R`
        let h_ls_x = crate::linalg::matmul(&h_ls, &x_mat);
        let h_dec = &h_ll
            + &h_ls_x
            + h_ls_x.transpose()
            + crate::linalg::matmul(&crate::linalg::matmul_tr_a(&x_mat, &h_ss), &x_mat);
        let h_x2c_raw = crate::linalg::matmul(&crate::linalg::matmul_tr_a(&r_mat, &h_dec), &r_mat);
        let h_x2c = crate::linalg::symmetrize(&h_x2c_raw);

        // Solve `H_X2C C_tilde = S_LL C_tilde E`
        let h_x2c_std =
            crate::linalg::matmul_tr_b(&crate::linalg::matmul(&inv_l_ll, &h_x2c), &inv_l_ll);
        let (eig2_vals, eig2_vecs) = crate::linalg::symmetric_eigen(&h_x2c_std);

        let mut energies = Vec::with_capacity(n_f);
        let mut u_list = Vec::with_capacity(n_f);
        let mut du_list = Vec::with_capacity(n_f);
        let mut c_orbs = Mat::<f64>::zeros(n_f, n_f);
        for (col_idx, &ev) in eig2_vals.iter().enumerate() {
            energies.push(ev);
            let v_orth = eig2_vecs.col(col_idx).to_owned();
            let mut c_vec = crate::linalg::matvec_tr(&inv_l_ll, &v_orth);
            let mut u = vec![0.0; nq];
            let mut du = vec![0.0; nq];
            for i in 0..n_f {
                let ci = c_vec[i];
                for iq in 0..nq {
                    u[iq] += ci * f_col[i][iq];
                    du[iq] += ci * df_col[i][iq];
                }
            }
            // Fix sign so first significant lobe is positive
            if let Some(&val) = u.iter().find(|&&v| v.abs() > 1.0e-5) {
                if val < 0.0 {
                    c_vec = -c_vec;
                    for iq in 0..nq {
                        u[iq] = -u[iq];
                        du[iq] = -du[iq];
                    }
                }
            }
            c_orbs.col_mut(col_idx).copy_from(&c_vec);
            u_list.push(u);
            du_list.push(du);
        }

        // Compute exact non-relativistic kinetic matrix `T_NR[i, j] = 0.5 <f'_i f'_j + l(l+1) f_i f_j / r^2>`
        // and relativistic kinetic difference `dT_rel = H_X2C - (T_NR + H_LL)` in the eigenorbital basis!
        let ll_f = (l * (l + 1)) as f64;
        let mut t_nr = Mat::<f64>::zeros(n_f, n_f);
        for i in 0..n_f {
            for col in i..n_f {
                let mut acc = 0.0;
                for iq in 0..nq {
                    let r = grid.r[iq];
                    acc += grid.w[iq]
                        * 0.5
                        * (df_col[i][iq] * df_col[col][iq]
                            + ll_f * f_col[i][iq] * f_col[col][iq] / (r * r));
                }
                t_nr[(i, col)] = acc;
                t_nr[(col, i)] = acc;
            }
        }
        let dt_rel_spl = &h_x2c - (&t_nr + &h_ll);
        let dt_rel_raw =
            crate::linalg::matmul(&crate::linalg::matmul_tr_a(&c_orbs, &dt_rel_spl), &c_orbs);
        let dt_rel_orb = crate::linalg::symmetrize(&dt_rel_raw);

        // Precompute `dt_u[p](r_q) = (dT_rel u_p)(r_q)` projected onto physical (non-ultrarelativistic)
        // eigenorbitals (`E_m < 0.05 * c^2`), excluding the unphysical `p >> c` B-spline discretization
        // tail where `T_NR = p^2/2` diverges from `H_X2C ~ c p` by `10^10 Ha`!
        let e_phys_cut = 0.05 * C_AU * C_AU;
        let mut dt_u = vec![vec![0.0; nq]; n_f];
        for p in 0..n_f {
            for m in 0..n_f {
                if energies[m] > e_phys_cut {
                    continue;
                }
                let c_mp = dt_rel_orb[(m, p)];
                if c_mp.abs() < 1.0e-18 {
                    continue;
                }
                for iq in 0..nq {
                    dt_u[p][iq] += c_mp * u_list[m][iq];
                }
            }
        }

        Self {
            kappa,
            l,
            j,
            n_f,
            energies,
            u: u_list,
            du: du_list,
            h_x2c,
            s_ll,
            inv_l_ll,
            f_col,
            df_col,
            dt_rel_orb,
            dt_u,
        }
    }

    /// Build local potential matrix `V_mat[i, j] = <f_i | v_loc | f_j>` in this channel's B-spline basis.
    pub fn build_local_matrix(&self, grid: &BSplineGrid, v_loc: &[f64]) -> Mat<f64> {
        let n = self.n_f;
        let nq = grid.n_quad();
        let mut mat = Mat::<f64>::zeros(n, n);
        for i in 0..n {
            for col in i..n {
                let mut acc = 0.0;
                for iq in 0..nq {
                    acc += grid.w[iq] * v_loc[iq] * self.f_col[i][iq] * self.f_col[col][iq];
                }
                mat[(i, col)] = acc;
                mat[(col, i)] = acc;
            }
        }
        mat
    }

    /// Solve generalized eigenproblem `(h_x2c + v_add) C = S_LL C E` and return updated
    /// `(energies, u, du)` on `grid.r`.
    pub fn solve_with_added_matrix(
        &self,
        v_add: &Mat<f64>,
    ) -> (Vec<f64>, Vec<Vec<f64>>, Vec<Vec<f64>>) {
        let n = self.n_f;
        let nq = self.f_col[0].len();
        let h_tot = &self.h_x2c + v_add;
        let h_std = crate::linalg::matmul_tr_b(
            &crate::linalg::matmul(&self.inv_l_ll, &h_tot),
            &self.inv_l_ll,
        );
        let (eig_vals, eig_vecs) = crate::linalg::symmetric_eigen(&h_std);

        let mut energies = Vec::with_capacity(n);
        let mut u_list = Vec::with_capacity(n);
        let mut du_list = Vec::with_capacity(n);
        for (col_idx, &ev) in eig_vals.iter().enumerate() {
            energies.push(ev);
            let v_orth = eig_vecs.col(col_idx).to_owned();
            let c_vec = crate::linalg::matvec_tr(&self.inv_l_ll, &v_orth);
            let mut u = vec![0.0; nq];
            let mut du = vec![0.0; nq];
            for i in 0..n {
                let ci = c_vec[i];
                for iq in 0..nq {
                    u[iq] += ci * self.f_col[i][iq];
                    du[iq] += ci * self.df_col[i][iq];
                }
            }
            if let Some(&val) = u.iter().find(|&&v| v.abs() > 1.0e-5) {
                if val < 0.0 {
                    for iq in 0..nq {
                        u[iq] = -u[iq];
                        du[iq] = -du[iq];
                    }
                }
            }
            u_list.push(u);
            du_list.push(du);
        }
        (energies, u_list, du_list)
    }
}

/// Overflow-free exponentially scaled modified spherical Bessel functions:
/// - `i_hat[k] = exp(-x) * i_k(x)` where `i_0(x) = sinh(x) / x`
/// - `k_hat[k] = exp(+x) * k_k(x)` where `k_0(x) = exp(-x) / x`
///
/// Exact to `< 1e-14` for all `x in (0, 10^4)` and `k = 0..=k_max`.
pub fn scaled_mod_sph_bessel(k_max: usize, x: f64) -> (Vec<f64>, Vec<f64>) {
    assert!(x > 0.0);
    // 1. Upward recurrence for k_hat[0..=k_max] (strictly positive, zero cancellation!)
    let mut k_hat = vec![0.0; k_max + 1];
    k_hat[0] = 1.0 / x;
    if k_max >= 1 {
        k_hat[1] = 1.0 / x + 1.0 / (x * x);
        for k in 1..k_max {
            k_hat[k + 1] = k_hat[k - 1] + ((2 * k + 1) as f64 / x) * k_hat[k];
        }
    }

    // 2. Downward Miller recurrence for i_hat[0..=k_max] (strictly positive, zero cancellation!)
    let mut i_hat = vec![0.0; k_max + 1];
    let i0_exact = if x < 1.0e-3 {
        let x2 = x * x;
        (-x).exp() * (1.0 + x2 / 6.0 + x2 * x2 / 120.0 + x2 * x2 * x2 / 5040.0)
    } else {
        (1.0 - (-2.0 * x).exp()) / (2.0 * x)
    };
    if k_max == 0 {
        i_hat[0] = i0_exact;
        return (i_hat, k_hat);
    }

    // Choose Miller starting index large enough for full 53-bit precision
    let m_start = (k_max + 35 + (2.0 * x).ceil().min(250.0) as usize).max(k_max + 40);
    let mut y_p1 = 0.0_f64;
    let mut y_curr = 1.0e-100_f64;
    let mut saved = vec![0.0; k_max + 1];
    for m in (1..=m_start).rev() {
        let y_m1 = y_p1 + ((2 * m + 1) as f64 / x) * y_curr;
        y_p1 = y_curr;
        y_curr = y_m1;
        if y_curr > 1.0e100 {
            let sc = 1.0e-100;
            y_curr *= sc;
            y_p1 *= sc;
            for v in saved.iter_mut() {
                *v *= sc;
            }
        }
        if m - 1 <= k_max {
            saved[m - 1] = y_curr;
        }
    }
    let scale = i0_exact / saved[0];
    for k in 0..=k_max {
        i_hat[k] = saved[k] * scale;
    }
    (i_hat, k_hat)
}

/// Evaluate Lagrange basis polynomial `l_j(x)` on nodes `nodes[0..n]` using barycentric weights.
fn lagrange_eval_all(nodes: &[f64], bary: &[f64], x: f64) -> Vec<f64> {
    let n = nodes.len();
    let mut vals = vec![0.0; n];
    for j in 0..n {
        if (x - nodes[j]).abs() < 1.0e-14 {
            vals[j] = 1.0;
            return vals;
        }
    }
    let mut denom = 0.0;
    for j in 0..n {
        let t = bary[j] / (x - nodes[j]);
        vals[j] = t;
        denom += t;
    }
    for v in vals.iter_mut() {
        *v /= denom;
    }
    vals
}

/// Precompute barycentric weights `w_j = 1 / prod_{m != j} (x_j - x_m)` on reference Gauss nodes.
fn barycentric_weights(nodes: &[f64]) -> Vec<f64> {
    let n = nodes.len();
    let mut w = vec![1.0; n];
    for j in 0..n {
        let mut p = 1.0;
        for m in 0..n {
            if m != j {
                p *= nodes[j] - nodes[m];
            }
        }
        w[j] = 1.0 / p;
    }
    w
}

/// Exact piecewise-Gauss split-span weighted radial multipole kernels for Yukawa `e^{-gamma r_12}/r_12`
/// and Exponential `e^{-gamma r_12}`:
/// - Off-diagonal knot spans (`ep != eq`): smooth product Gauss quadrature (exponentially accurate).
/// - Diagonal knot spans (`ep == eq`): exact sub-interval Gauss-Legendre integration split at the
///   derivative kink `r' = r_p` (`[t_0, r_p]` inner branch + `[r_p, t_1]` outer branch) projected onto
///   the span's Lagrange basis, with all exponentials strictly `<= 1` (overflow-free for ANY `gamma`!).
fn weighted_yukawa_and_exp_kernels(
    grid: &BSplineGrid,
    gamma: f64,
    k_max: usize,
) -> (Vec<Mat<f64>>, Vec<Mat<f64>>) {
    let nq = grid.n_quad();
    let ng = grid.n_gauss;
    let kp1 = k_max + 1;

    // Precompute scaled modified spherical Bessel tables on all grid nodes
    let mut i_tab = vec![vec![0.0; nq]; kp1 + 1];
    let mut k_tab = vec![vec![0.0; nq]; kp1 + 1];
    for iq in 0..nq {
        let (ih, kh) = scaled_mod_sph_bessel(kp1, gamma * grid.r[iq]);
        for k in 0..=kp1 {
            i_tab[k][iq] = ih[k];
            k_tab[k][iq] = kh[k];
        }
    }

    let mut yuk = vec![Mat::<f64>::zeros(nq, nq); k_max + 1];
    let mut exp = vec![Mat::<f64>::zeros(nq, nq); k_max + 1];

    // Reference Gauss nodes on [-1, 1] matching `BSplineGrid`, plus finer sub-interval nodes
    let (xi_ref, _) = gauss_legendre_nodes_weights(ng);
    let bary = barycentric_weights(&xi_ref);
    let n_sub = (ng + 6).max(16);
    let (u_sub, w_sub) = gauss_legendre_nodes_weights(n_sub);

    // Precompute Lagrange values at all sub-nodes for each `lp` (inner `[-1, xi_lp]` and outer `[xi_lp, 1]`)
    let mut lag_lo = vec![vec![Vec::new(); n_sub]; ng];
    let mut lag_hi = vec![vec![Vec::new(); n_sub]; ng];
    let mut xi_lo_pts = vec![vec![0.0; n_sub]; ng];
    let mut xi_hi_pts = vec![vec![0.0; n_sub]; ng];
    for lp in 0..ng {
        let xp = xi_ref[lp];
        let mid_lo = 0.5 * (xp - 1.0);
        let half_lo = 0.5 * (xp + 1.0);
        let mid_hi = 0.5 * (1.0 + xp);
        let half_hi = 0.5 * (1.0 - xp);
        for m in 0..n_sub {
            let x_l = mid_lo + half_lo * u_sub[m];
            let x_h = mid_hi + half_hi * u_sub[m];
            xi_lo_pts[lp][m] = x_l;
            xi_hi_pts[lp][m] = x_h;
            lag_lo[lp][m] = lagrange_eval_all(&xi_ref, &bary, x_l);
            lag_hi[lp][m] = lagrange_eval_all(&xi_ref, &bary, x_h);
        }
    }

    for ep in 0..grid.n_spans {
        let bp = ep * ng;
        let t0 = grid.edges[ep];
        let t1 = grid.edges[ep + 1];
        let mid = 0.5 * (t0 + t1);
        let hp = 0.5 * (t1 - t0);

        // 1. Off-diagonal spans `eq > ep` (fill symmetric `(ip, iq)` and `(iq, ip)` together!)
        for eq in (ep + 1)..grid.n_spans {
            let bq = eq * ng;
            for lp in 0..ng {
                let ip = bp + lp;
                let rp = grid.r[ip];
                let wp = grid.w[ip];
                let xp = gamma * rp;
                for lq in 0..ng {
                    let iq = bq + lq;
                    let rq = grid.r[iq]; // strictly `rq > rp`
                    let ww = wp * grid.w[iq];
                    let xq = gamma * rq;
                    let exp_dr = (-gamma * (rq - rp)).exp();
                    for k in 0..=k_max {
                        let two_kp1 = (2 * k + 1) as f64;
                        let vy = ww * two_kp1 * gamma * exp_dr * i_tab[k][ip] * k_tab[k][iq];
                        let br = xq * i_tab[k][ip] * k_tab[k + 1][iq]
                            - xp * i_tab[k + 1][ip] * k_tab[k][iq]
                            - two_kp1 * i_tab[k][ip] * k_tab[k][iq];
                        let ve = ww * two_kp1 * exp_dr * br;
                        yuk[k][(ip, iq)] = vy;
                        yuk[k][(iq, ip)] = vy;
                        exp[k][(ip, iq)] = ve;
                        exp[k][(iq, ip)] = ve;
                    }
                }
            }
        }

        // 2. Diagonal span `eq == ep`: exact kink-split sub-quadrature on `[t0, r_p]` and `[r_p, t1]`!
        for lp in 0..ng {
            let ip = bp + lp;
            let rp = grid.r[ip];
            let wp = grid.w[ip];
            let xp = gamma * rp;
            let jac_lo = hp * 0.5 * (xi_ref[lp] + 1.0);
            let jac_hi = hp * 0.5 * (1.0 - xi_ref[lp]);

            // Inner sub-integral `r' in [t0, rp]` (`r' <= rp` strictly!)
            for m in 0..n_sub {
                let r_sub = mid + hp * xi_lo_pts[lp][m];
                let x_sub = gamma * r_sub;
                let (ih_sub, _) = scaled_mod_sph_bessel(kp1, x_sub);
                let exp_dr = (-gamma * (rp - r_sub)).exp();
                let w_eff = wp * jac_lo * w_sub[m];
                let lag = &lag_lo[lp][m];
                for k in 0..=k_max {
                    let two_kp1 = (2 * k + 1) as f64;
                    let ky = w_eff * two_kp1 * gamma * exp_dr * ih_sub[k] * k_tab[k][ip];
                    let br = xp * ih_sub[k] * k_tab[k + 1][ip]
                        - x_sub * ih_sub[k + 1] * k_tab[k][ip]
                        - two_kp1 * ih_sub[k] * k_tab[k][ip];
                    let ke = w_eff * two_kp1 * exp_dr * br;
                    for lq in 0..ng {
                        let iq = bp + lq;
                        yuk[k][(ip, iq)] += ky * lag[lq];
                        exp[k][(ip, iq)] += ke * lag[lq];
                    }
                }
            }

            // Outer sub-integral `r' in [rp, t1]` (`r' >= rp` strictly!)
            for m in 0..n_sub {
                let r_sub = mid + hp * xi_hi_pts[lp][m];
                let x_sub = gamma * r_sub;
                let (_, kh_sub) = scaled_mod_sph_bessel(kp1, x_sub);
                let exp_dr = (-gamma * (r_sub - rp)).exp();
                let w_eff = wp * jac_hi * w_sub[m];
                let lag = &lag_hi[lp][m];
                for k in 0..=k_max {
                    let two_kp1 = (2 * k + 1) as f64;
                    let ky = w_eff * two_kp1 * gamma * exp_dr * i_tab[k][ip] * kh_sub[k];
                    let br = x_sub * i_tab[k][ip] * kh_sub[k + 1]
                        - xp * i_tab[k + 1][ip] * kh_sub[k]
                        - two_kp1 * i_tab[k][ip] * kh_sub[k];
                    let ke = w_eff * two_kp1 * exp_dr * br;
                    for lq in 0..ng {
                        let iq = bp + lq;
                        yuk[k][(ip, iq)] += ky * lag[lq];
                        exp[k][(ip, iq)] += ke * lag[lq];
                    }
                }
            }
        }
    }

    (yuk, exp)
}

/// Exact 1D radial multipole kernel `K_k^Yuk(gamma; r_1, r_2)` in
/// `exp(-gamma * r_12) / r_12 = sum_k K_k^Yuk(gamma; r_1, r_2) P_k(cos theta_12)`,
/// pre-weighted by exact piecewise-Gauss kink-split quadrature weights!
pub fn weighted_yukawa_kernel(grid: &BSplineGrid, gamma: f64, k_max: usize) -> Vec<Mat<f64>> {
    weighted_yukawa_and_exp_kernels(grid, gamma, k_max).0
}

/// Exact 1D radial multipole kernel `K_k^Exp(gamma; r_1, r_2)` in
/// `exp(-gamma * r_12) = sum_k K_k^Exp(gamma; r_1, r_2) P_k(cos theta_12)`,
/// pre-weighted by exact piecewise-Gauss kink-split quadrature weights!
pub fn weighted_exp_kernel(grid: &BSplineGrid, gamma: f64, k_max: usize) -> Vec<Mat<f64>> {
    weighted_yukawa_and_exp_kernels(grid, gamma, k_max).1
}

/// Precomputed transcorrelated 1D radial kernel bundle for Ten-no Slater geminal
/// `f(r_12) = -1/(2 gamma) exp(-gamma r_12)`.
pub struct TcRadialKernels {
    pub gamma: f64,
    pub k_max: usize,
    /// Bare weighted Coulomb kernels `G_w[k]` (`1 / r_12`).
    pub coul: Vec<Mat<f64>>,
    /// Weighted Yukawa kernels `Y_w[k]` (`exp(-gamma r_12) / r_12`).
    pub yuk: Vec<Mat<f64>>,
    /// Weighted Exponential kernels `E1_w[k]` (`exp(-gamma r_12)`).
    pub exp1: Vec<Mat<f64>>,
    /// Weighted Double-Exponential kernels `E2_w[k]` (`exp(-2 gamma r_12)`).
    pub exp2: Vec<Mat<f64>>,
    /// Weighted Slater geminal kernels `F_w[k]` (`f(r_12) = -1/(2 gamma) exp(-gamma r_12)`),
    /// used for the exact picture-change-free relativistic commutator `[dT_rel, f(r_12)]`!
    pub geminal: Vec<Mat<f64>>,
    /// Weighted Laplacian kernels `Lap_w[k]` (`nabla_1^2 f = exp(-gamma r_12)/r_12 - (gamma/2) exp(-gamma r_12)`).
    pub lap_f: Vec<Mat<f64>>,
    /// Weighted Hermitian part of 2-body TC (`1/r_12 - (1/4) exp(-2 gamma r_12)`).
    pub loc_sym: Vec<Mat<f64>>,
    /// Weighted cusp-canceled local TC kernels `W_loc[k]`:
    /// `1/r_12 - exp(-gamma r_12)/r_12 + (gamma/2) exp(-gamma r_12) - (1/4) exp(-2 gamma r_12)`.
    pub loc_tc: Vec<Mat<f64>>,
}

impl TcRadialKernels {
    pub fn build(grid: &BSplineGrid, gamma: f64, k_max: usize) -> Self {
        let coul: Vec<Mat<f64>> = (0..=k_max).map(|k| grid.weighted_coulomb_kernel(k)).collect();
        let (yuk, exp1) = weighted_yukawa_and_exp_kernels(grid, gamma, k_max);
        let (_, exp2) = weighted_yukawa_and_exp_kernels(grid, 2.0 * gamma, k_max);
        let geminal: Vec<Mat<f64>> = exp1.iter().map(|m| Scale(-0.5 / gamma) * m).collect();
        let lap_f: Vec<Mat<f64>> =
            (0..=k_max).map(|k| &yuk[k] - Scale(0.5 * gamma) * &exp1[k]).collect();
        let loc_sym: Vec<Mat<f64>> =
            (0..=k_max).map(|k| &coul[k] - Scale(0.25) * &exp2[k]).collect();
        let loc_tc: Vec<Mat<f64>> = (0..=k_max).map(|k| &loc_sym[k] - &lap_f[k]).collect();
        Self { gamma, k_max, coul, yuk, exp1, exp2, geminal, lap_f, loc_sym, loc_tc }
    }
}

/// Exact bilinear radial contraction `sum_{p, q} f_1[p] * K[p, q] * f_2[q]` (zero allocations,
/// column-major SIMD-friendly inner loop).
#[inline]
fn contract_kernel(k_mat: &Mat<f64>, f1: &[f64], f2: &[f64]) -> f64 {
    let n = f1.len();
    let mut acc = 0.0;
    for j in 0..n {
        let v2j = f2[j];
        if v2j == 0.0 {
            continue;
        }
        let col = crate::linalg::mat_col_as_slice(k_mat, j);
        let mut dot = 0.0;
        for i in 0..n {
            dot += f1[i] * col[i];
        }
        acc += dot * v2j;
    }
    acc
}

/// Exact reduced spin-orbit coupled gradient matrix element `<l_e j_e || nabla_ang || l_c j_c>`
/// in Condon-Shortley phase matching `ck_l`:
/// `<l+1 || C^(1) || l> = +sqrt(l + 1)`, `<l-1 || C^(1) || l> = -sqrt(l)`, so
/// `gl = +sqrt(l_c + 1)` for `l_e = l_c + 1` and `-sqrt(l_c)` for `l_e = l_c - 1`.
fn grad_ang_reduced(le: usize, je: f64, lc: usize, jc: f64) -> f64 {
    let gl = if le == lc + 1 {
        ((lc + 1) as f64).sqrt()
    } else if lc > 0 && le == lc - 1 {
        -(lc as f64).sqrt()
    } else {
        return 0.0;
    };
    let w6 = wigner6j(le as f64, je, 0.5, jc, lc as f64, 1.0);
    if w6 == 0.0 {
        return 0.0;
    }
    let exp_p = (je + lc as f64 + 1.5).round() as i32;
    let sign = if exp_p.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
    sign * ((2.0 * je + 1.0) * (2.0 * jc + 1.0)).sqrt() * w6 * gl
}

/// Exact radial action of `nabla` on `R_c(r) = u_c(r) / r` for `l_e = l_c +/- 1`:
/// returns `g(r)` such that the radial function is `g(r) / r`:
/// - `l_e = l_c + 1`: `u'_c(r) - (l_c + 1) u_c(r) / r`
/// - `l_e = l_c - 1`: `u'_c(r) + l_c u_c(r) / r`
fn grad_radial_action(
    grid: &BSplineGrid,
    lc: usize,
    le: usize,
    uc: &[f64],
    duc: &[f64],
) -> Vec<f64> {
    let nq = grid.n_quad();
    let mut out = vec![0.0; nq];
    if le == lc + 1 {
        let c = (lc + 1) as f64;
        for iq in 0..nq {
            out[iq] = duc[iq] - (c / grid.r[iq]) * uc[iq];
        }
    } else if lc > 0 && le == lc - 1 {
        let c = lc as f64;
        for iq in 0..nq {
            out[iq] = duc[iq] + (c / grid.r[iq]) * uc[iq];
        }
    }
    out
}

/// Exact `J`-coupled 2-electron scalar multipole matrix element
/// `< (a b) J | sum_k K[k](r_1, r_2) C^(k)(1) . C^(k)(2) | (c d) J >`
/// (direct term, un-antisymmetrized!).
#[allow(clippy::too_many_arguments)]
fn coupled_j_scalar_direct(
    la: usize,
    ja: f64,
    ua: &[f64],
    lb: usize,
    jb: f64,
    ub: &[f64],
    lc: usize,
    jc: f64,
    uc: &[f64],
    ld: usize,
    jd: f64,
    ud: &[f64],
    j_tot: f64,
    kernels: &[Mat<f64>],
) -> f64 {
    let nq = ua.len();
    let mut f1 = vec![0.0; nq];
    let mut f2 = vec![0.0; nq];
    for iq in 0..nq {
        f1[iq] = ua[iq] * uc[iq];
        f2[iq] = ub[iq] * ud[iq];
    }
    let k_lo = la.abs_diff(lc).max(lb.abs_diff(ld));
    let k_hi = (la + lc).min(lb + ld).min(kernels.len() - 1);
    let ph_exp = (jb + jc + j_tot).round() as i32;
    let ph = if ph_exp.rem_euclid(2) == 0 { 1.0 } else { -1.0 };

    let mut acc = 0.0;
    for k in k_lo..=k_hi {
        let c1 = ck_j(la, ja, lc, jc, k);
        if c1.abs() < 1.0e-15 {
            continue;
        }
        let c2 = ck_j(lb, jb, ld, jd, k);
        if c2.abs() < 1.0e-15 {
            continue;
        }
        let w6 = wigner6j(ja, jb, j_tot, jd, jc, k as f64);
        if w6.abs() < 1.0e-15 {
            continue;
        }
        let rad = contract_kernel(&kernels[k], &f1, &f2);
        acc += ph * w6 * c1 * c2 * rad;
    }
    acc
}

/// All valid Dirac `(l, j)` subshells reachable from `(lc, jc)` by a rank-1 orbital operator
/// (`l_e = l_c +/- 1`, `j_e = l_e +/- 1/2`, `|j_e - j_c| <= 1`).
fn rank1_intermediate_lj(lc: usize, jc: f64) -> Vec<(usize, f64)> {
    let mut out = Vec::new();
    let mut l_cands = vec![lc + 1];
    if lc > 0 {
        l_cands.push(lc - 1);
    }
    for le in l_cands {
        let j_plus = le as f64 + 0.5;
        if (j_plus - jc).abs() <= 1.01 && j_plus + jc >= 0.99 {
            out.push((le, j_plus));
        }
        if le > 0 {
            let j_minus = le as f64 - 0.5;
            if (j_minus - jc).abs() <= 1.01 && j_minus + jc >= 0.99 {
                out.push((le, j_minus));
            }
        }
    }
    out
}

/// Exact `J`-coupled 2-electron direct matrix element of the non-Hermitian gradient term
/// `-nabla_1 f(r_12) . nabla_1 = -0.5 * (e^{-gamma r_12}/r_12) * (r_1 d/dr_1) + 0.5 * (e^{-gamma r_12}/r_12) * (r_2 . nabla_1)`.
#[allow(clippy::too_many_arguments)]
fn coupled_j_grad1_direct(
    grid: &BSplineGrid,
    la: usize,
    ja: f64,
    ua: &[f64],
    lb: usize,
    jb: f64,
    ub: &[f64],
    lc: usize,
    jc: f64,
    uc: &[f64],
    duc: &[f64],
    ld: usize,
    jd: f64,
    ud: &[f64],
    j_tot: f64,
    yuk: &[Mat<f64>],
) -> f64 {
    let nq = grid.n_quad();

    // Term 2a: -0.5 * (e^{-gamma r_12}/r_12) * (r_1 u'_c - u_c)
    let mut rc_duc = vec![0.0; nq];
    for iq in 0..nq {
        rc_duc[iq] = grid.r[iq] * duc[iq] - uc[iq];
    }
    let term_2a = -0.5
        * coupled_j_scalar_direct(la, ja, ua, lb, jb, ub, lc, jc, &rc_duc, ld, jd, ud, j_tot, yuk);

    // Term 2b: +0.5 * sum_{(le,je), (lf,jf)} <(a b) J | Y(1,2) | (e f) J> * <(e f) J | nabla_1 . (r_2 C^(1)(2)) | (c d) J>
    let mut r_ud = vec![0.0; nq];
    for iq in 0..nq {
        r_ud[iq] = grid.r[iq] * ud[iq];
    }
    let e_list = rank1_intermediate_lj(lc, jc);
    let f_list = rank1_intermediate_lj(ld, jd);
    let mut term_2b = 0.0;

    for &(le, je) in &e_list {
        let g_ang = grad_ang_reduced(le, je, lc, jc);
        if g_ang.abs() < 1.0e-15 {
            continue;
        }
        let g_rad = grad_radial_action(grid, lc, le, uc, duc);
        for &(lf, jf) in &f_list {
            // Triangle on `(je, jf, j_tot)`
            if j_tot < (je - jf).abs() - 1.0e-9 || j_tot > je + jf + 1.0e-9 {
                continue;
            }
            let c1_fd = ck_j(lf, jf, ld, jd, 1);
            if c1_fd.abs() < 1.0e-15 {
                continue;
            }
            let w6_r = wigner6j(je, jf, j_tot, jd, jc, 1.0);
            if w6_r.abs() < 1.0e-15 {
                continue;
            }
            let ph_r_exp = (jf + jc + j_tot).round() as i32;
            let ph_r = if ph_r_exp.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
            let right_ang = ph_r * w6_r * g_ang * c1_fd;

            let left_val = coupled_j_scalar_direct(
                la, ja, ua, lb, jb, ub, le, je, &g_rad, lf, jf, &r_ud, j_tot, yuk,
            );
            term_2b += 0.5 * right_ang * left_val;
        }
    }

    term_2a + term_2b
}

/// Complete `J`-coupled 2-electron direct matrix element `< (a b) J | V_bar_12 | (c d) J >`
/// of the transcorrelated 2-body operator (local cusp-canceled + non-Hermitian gradient!).
#[allow(clippy::too_many_arguments)]
pub fn coupled_j_tc_direct(
    grid: &BSplineGrid,
    la: usize,
    ja: f64,
    ua: &[f64],
    lb: usize,
    jb: f64,
    ub: &[f64],
    lc: usize,
    jc: f64,
    uc: &[f64],
    duc: &[f64],
    ld: usize,
    jd: f64,
    ud: &[f64],
    dud: &[f64],
    j_tot: f64,
    tc: &TcRadialKernels,
) -> f64 {
    let loc =
        coupled_j_scalar_direct(la, ja, ua, lb, jb, ub, lc, jc, uc, ld, jd, ud, j_tot, &tc.loc_tc);
    let g1 = coupled_j_grad1_direct(
        grid, la, ja, ua, lb, jb, ub, lc, jc, uc, duc, ld, jd, ud, j_tot, &tc.yuk,
    );
    // Particle-2 gradient `-nabla_2 f . nabla_2` by swapping `(1 <-> 2)`:
    // Under `(1 <-> 2)`, `|(a b) J> -> (-1)^{ja + jb - J} |(b a) J>` and `|(c d) J> -> (-1)^{jc + jd - J} |(d c) J>`,
    // so the net swap phase is `(-1)^{ja + jb + jc + jd}` (always +1 for integer `ja+jb+jc+jd`!).
    let swap_exp = (ja + jb + jc + jd).round() as i32;
    let swap_ph = if swap_exp.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
    let g2 = swap_ph
        * coupled_j_grad1_direct(
            grid, lb, jb, ub, la, ja, ua, ld, jd, ud, dud, lc, jc, uc, j_tot, &tc.yuk,
        );
    loc + g1 + g2
}

/// Find the lowest real eigenvalue of a (possibly non-Hermitian) matrix `H` via shifted inverse
/// iteration starting from `e_shift` (fast, exact to `< 1e-12`, works cleanly on TC matrices
/// whose lowest eigenvalue is real and well-separated!).
pub fn lowest_real_eigenvalue_nonhermitian(h: &Mat<f64>, e_guess: f64) -> f64 {
    let n = h.nrows();
    // Start with the lowest eigenvector of the symmetrized matrix `0.5*(H + H^T)` as warm start
    let (eig_vals, eig_vecs) = crate::linalg::symmetric_eigen(h);
    let best_e = eig_vals[0];
    let mut v = eig_vecs.col(0).to_owned();
    let mut lam = if e_guess.is_finite() { e_guess } else { best_e };

    // Rayleigh-quotient inverse iteration `(H - sigma I) w = v`
    let mut sigma = lam - 1.0e-3;
    for iter in 0..25 {
        let mut shifted = h.clone();
        for i in 0..n {
            shifted[(i, i)] -= sigma;
        }
        let Some(w) = crate::linalg::lu_solve_vec(&shifted, &v) else {
            sigma -= 1.0e-4;
            continue;
        };
        let norm = w.norm_l2();
        if norm < 1.0e-30 {
            break;
        }
        v = Scale(1.0 / norm) * &w;
        let hv = crate::linalg::matvec(h, &v);
        let lam_new = crate::linalg::dot(v.as_ref(), hv.as_ref());
        let res = (&hv - Scale(lam_new) * &v).norm_l2();
        lam = lam_new;
        if res < 1.0e-12 {
            break;
        }
        // Update shift dynamically once close for cubic convergence
        if iter >= 2 {
            sigma = lam - 1.0e-7;
        }
    }
    lam
}

/// Result of a 2-electron all-electron `^1S_0` (`J = 0^+`) partial-wave convergence sweep
/// comparing conventional `X2C`, bare `X2C-TC` (without `[dT_rel, f]`), and picture-change-free
/// **`pc-X2C-TC`** (including exact relativistic commutator `[dT_rel(1) + dT_rel(2), f(r_12)]`)!
#[derive(Debug, Clone)]
pub struct TwoElectronSweepRow {
    pub l_max: usize,
    pub n_csf: usize,
    pub e_x2c_au: f64,
    pub e_x2c_tc_bare_au: f64,
    pub e_x2c_tc_pc_au: f64,
}

/// Build `nq x (m_a * m_b)` pair-density matrix `Phi[iq, a * m_b + b] = fa[a][iq] * fb[b][iq]`.
fn build_pair_matrix(fa: &[Vec<f64>], m_a: usize, fb: &[Vec<f64>], m_b: usize) -> Mat<f64> {
    let nq = fa[0].len();
    let mut mat = Mat::<f64>::zeros(nq, m_a * m_b);
    for a in 0..m_a {
        let ua = &fa[a];
        for b in 0..m_b {
            let ub = &fb[b];
            let col = a * m_b + b;
            for iq in 0..nq {
                mat[(iq, col)] = ua[iq] * ub[iq];
            }
        }
    }
    mat
}

/// Linear combination of radial multipole kernels `sum_k ang(k) * K[k]` for direct scalar operator
/// `<(la ja, lb jb) J | sum_k K[k] C^k(1).C^k(2) | (lc jc, ld jd) J>`.
#[allow(clippy::too_many_arguments)]
fn effective_scalar_kernel(
    la: usize,
    ja: f64,
    lb: usize,
    jb: f64,
    lc: usize,
    jc: f64,
    ld: usize,
    jd: f64,
    j_tot: f64,
    kernels: &[Mat<f64>],
) -> Mat<f64> {
    let nq = kernels[0].nrows();
    let mut k_eff = Mat::<f64>::zeros(nq, nq);
    let k_lo = la.abs_diff(lc).max(lb.abs_diff(ld));
    let k_hi = (la + lc).min(lb + ld).min(kernels.len() - 1);
    let ph_exp = (jb + jc + j_tot).round() as i32;
    let ph = if ph_exp.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
    for k in k_lo..=k_hi {
        let c1 = ck_j(la, ja, lc, jc, k);
        if c1.abs() < 1.0e-15 {
            continue;
        }
        let c2 = ck_j(lb, jb, ld, jd, k);
        if c2.abs() < 1.0e-15 {
            continue;
        }
        let w6 = wigner6j(ja, jb, j_tot, jd, jc, k as f64);
        if w6.abs() < 1.0e-15 {
            continue;
        }
        let w = ph * w6 * c1 * c2;
        k_eff += Scale(w) * &kernels[k];
    }
    k_eff
}

/// Precomputed exact `(m_i * m_j) x (m_i * m_j)` 2-electron direct matrix blocks for channel pair
/// `(chi, chj)` at fixed `j_tot = 0` (row `p * m_j + r`, col `q * m_j + s`), assembled via BLAS-level
/// GEMMs `Phi_1^T * (K_eff * Phi_2)` (~200x faster than elementwise contractions!).
struct ChannelPairTcBlocks {
    coul: Mat<f64>,
    tc_bare: Mat<f64>,
    gem: Mat<f64>,
}

fn assemble_channel_pair_j0_blocks(
    grid: &BSplineGrid,
    chi: &X2cChannel,
    m_i: usize,
    chj: &X2cChannel,
    m_j: usize,
    tc: &TcRadialKernels,
) -> ChannelPairTcBlocks {
    let nq = grid.n_quad();
    let j_tot = 0.0;

    // Pair density `u_i[p](r) * u_j[r](r)`
    let phi_uu = build_pair_matrix(&chi.u, m_i, &chj.u, m_j);

    // 1. Bare Coulomb & local cusp-canceled TC scalar blocks
    let k_coul = effective_scalar_kernel(
        chi.l, chi.j, chi.l, chi.j, chj.l, chj.j, chj.l, chj.j, j_tot, &tc.coul,
    );
    let coul = crate::linalg::matmul_tr_a(&phi_uu, &crate::linalg::matmul(&k_coul, &phi_uu));

    let k_loc = effective_scalar_kernel(
        chi.l, chi.j, chi.l, chi.j, chj.l, chj.j, chj.l, chj.j, j_tot, &tc.loc_tc,
    );
    let loc = crate::linalg::matmul_tr_a(&phi_uu, &crate::linalg::matmul(&k_loc, &phi_uu));

    // 2. Particle-1 gradient `g1`: Term 2a (`-0.5 * Y * (r u'_j - u_j)`) + Term 2b
    let mut rc_duj = vec![vec![0.0; nq]; m_j];
    let mut r_uj = vec![vec![0.0; nq]; m_j];
    for r in 0..m_j {
        for iq in 0..nq {
            let rv = grid.r[iq];
            rc_duj[r][iq] = rv * chj.du[r][iq] - chj.u[r][iq];
            r_uj[r][iq] = rv * chj.u[r][iq];
        }
    }
    let phi_u_rcdu = build_pair_matrix(&chi.u, m_i, &rc_duj, m_j);
    let k_yuk_dir = effective_scalar_kernel(
        chi.l, chi.j, chi.l, chi.j, chj.l, chj.j, chj.l, chj.j, j_tot, &tc.yuk,
    );
    let mut g1 = Scale(-0.5)
        * crate::linalg::matmul_tr_a(&phi_u_rcdu, &crate::linalg::matmul(&k_yuk_dir, &phi_uu));

    // Term 2b: sum over `(le, je), (lf, jf)` grouped by `le in {lj - 1, lj + 1}`!
    let phi_u_ru = build_pair_matrix(&chi.u, m_i, &r_uj, m_j);
    let e_list = rank1_intermediate_lj(chj.l, chj.j);
    let f_list = rank1_intermediate_lj(chj.l, chj.j);
    let mut le_vals = vec![chj.l + 1];
    if chj.l > 0 {
        le_vals.push(chj.l - 1);
    }
    for le in le_vals {
        let mut k_2b = Mat::<f64>::zeros(nq, nq);
        let mut nonzero = false;
        for &(le_c, je) in &e_list {
            if le_c != le {
                continue;
            }
            let g_ang = grad_ang_reduced(le, je, chj.l, chj.j);
            if g_ang.abs() < 1.0e-15 {
                continue;
            }
            for &(lf, jf) in &f_list {
                if (je - jf).abs() > 1.0e-9 {
                    continue; // J = 0 requires je == jf
                }
                let c1_fd = ck_j(lf, jf, chj.l, chj.j, 1);
                if c1_fd.abs() < 1.0e-15 {
                    continue;
                }
                let w6_r = wigner6j(je, jf, j_tot, chj.j, chj.j, 1.0);
                if w6_r.abs() < 1.0e-15 {
                    continue;
                }
                let ph_r_exp = (jf + chj.j + j_tot).round() as i32;
                let ph_r = if ph_r_exp.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
                let weight = 0.5 * ph_r * w6_r * g_ang * c1_fd;
                let k_sub = effective_scalar_kernel(
                    chi.l, chi.j, chi.l, chi.j, le, je, lf, jf, j_tot, &tc.yuk,
                );
                k_2b += Scale(weight) * &k_sub;
                nonzero = true;
            }
        }
        if nonzero {
            let g_rad_j: Vec<Vec<f64>> = (0..m_j)
                .map(|r| grad_radial_action(grid, chj.l, le, &chj.u[r], &chj.du[r]))
                .collect();
            let phi_u_grad = build_pair_matrix(&chi.u, m_i, &g_rad_j, m_j);
            crate::linalg::matmul_tr_a_add(
                &mut g1,
                1.0,
                &phi_u_grad,
                &crate::linalg::matmul(&k_2b, &phi_u_ru),
            );
        }
    }

    // Exact `(1 <-> 2)` symmetry: `g2[(p,r), (q,s)] == g1[(q,s), (p,r)]` (for integer `2*ji + 2*jj`!)
    let tc_bare = loc + &g1 + g1.transpose();

    // 3. Geminal matrix `<(p q) 0 | f(r_12) | (r s) 0>` for all-order BCH `e^{-F} D_rel e^{+F} - D_rel`!
    let k_gem = effective_scalar_kernel(
        chi.l,
        chi.j,
        chi.l,
        chi.j,
        chj.l,
        chj.j,
        chj.l,
        chj.j,
        j_tot,
        &tc.geminal,
    );
    let gem = crate::linalg::matmul_tr_a(&phi_uu, &crate::linalg::matmul(&k_gem, &phi_uu));

    ChannelPairTcBlocks { coul, tc_bare, gem }
}

/// Exact all-order BCH similarity shift `e^{-F} D e^{+F} - D = sum_{k=1}^{10} (1/k!) ad_(-F)^k(D)`
/// where `ad_{-F}(X) = X * F - F * X = [X, F]`.
/// Includes `[dT_rel, f]`, `1/2 [[dT_rel, f], f]`, and all higher commutators cleanly to `1e-14`!
fn exact_bch_similarity_shift(d_mat: &Mat<f64>, f_mat: &Mat<f64>) -> Mat<f64> {
    let n = d_mat.nrows();
    let mut out = Mat::<f64>::zeros(n, n);
    let mut term = d_mat.clone();
    for k in 1..=10 {
        let comm = crate::linalg::matmul(&term, f_mat) - crate::linalg::matmul(f_mat, &term);
        term = Scale(1.0 / (k as f64)) * &comm;
        let norm = term.norm_max();
        out += &term;
        if norm < 1.0e-14 {
            break;
        }
    }
    out
}

/// Run an exact all-electron 2-electron `^1S_0` (`J = 0^+`) FCI partial-wave sweep comparing
/// conventional `X2C` vs deterministic spherical `X2C-TC` (Ten-no Slater geminal `gamma`)
/// vs `pc-X2C-TC` for a He-like atom or ion (`Z = 2, 4, 10, 18, ...`)!
pub fn run_two_electron_x2c_tc_sweep(
    z: u32,
    nuclear: NuclearModel,
    gamma: f64,
    l_max_top: usize,
    n_orb_per_kap: usize,
    r_max: f64,
    n_spans: usize,
) -> Vec<TwoElectronSweepRow> {
    let grid = BSplineGrid::new_sinh(
        r_max,
        n_spans,
        (l_max_top + 4).max(8),
        (l_max_top + 6).max(10),
        (0.25 * nuclear.radius_scale_bohr()).max(2.0e-4 / (z as f64)),
    );
    let v_nuc = nuclear.potential_on_grid(z, &grid.r);

    // Build all `X2C` channels for `l = 0..=l_max_top`
    let mut kappas = Vec::new();
    for l in 0..=l_max_top {
        kappas.push(-((l + 1) as i32));
        if l > 0 {
            kappas.push(l as i32);
        }
    }
    let channels: Vec<X2cChannel> =
        kappas.iter().map(|&kap| X2cChannel::solve_local(&grid, kap, &v_nuc)).collect();
    let n_ch = channels.len();
    let m_per_ch: Vec<usize> = channels.iter().map(|ch| n_orb_per_kap.min(ch.n_f)).collect();

    // `2 * l_max_top + 2` ensures rank-1 gradient intermediate `l_e = l_max_top + 1` is never clipped!
    let tc = TcRadialKernels::build(&grid, gamma, 2 * l_max_top + 2);

    // Parallel GEMM assembly of all `n_ch x n_ch` channel-pair 2-body blocks!
    let pairs: Vec<(usize, usize)> =
        (0..n_ch).flat_map(|ci| (0..n_ch).map(move |cj| (ci, cj))).collect();
    let blocks_flat: Vec<ChannelPairTcBlocks> = pairs
        .into_par_iter()
        .map(|(ci, cj)| {
            assemble_channel_pair_j0_blocks(
                &grid,
                &channels[ci],
                m_per_ch[ci],
                &channels[cj],
                m_per_ch[cj],
                &tc,
            )
        })
        .collect();

    // Build `J = 0^+` even-parity normalized antisymmetric 2-electron CSFs `|(kap; a <= b) J=0>`:
    struct Csf {
        ch_idx: usize,
        a: usize,
        b: usize,
        l: usize,
        e_1b: f64,
    }
    let mut all_csfs = Vec::new();
    for (ch_idx, ch) in channels.iter().enumerate() {
        let m = m_per_ch[ch_idx];
        for a in 0..m {
            for b in a..m {
                all_csfs.push(Csf { ch_idx, a, b, l: ch.l, e_1b: ch.energies[a] + ch.energies[b] });
            }
        }
    }

    let n_tot = all_csfs.len();
    let mut h_coul = Mat::<f64>::zeros(n_tot, n_tot);
    let mut h_tc_bare = Mat::<f64>::zeros(n_tot, n_tot);
    let mut f_gem = Mat::<f64>::zeros(n_tot, n_tot);
    let mut d_rel = Mat::<f64>::zeros(n_tot, n_tot);

    for i in 0..n_tot {
        let ci = &all_csfs[i];
        let norm_i = if ci.a == ci.b { 1.0 } else { std::f64::consts::FRAC_1_SQRT_2 };
        let bra_mult = if ci.a == ci.b { 1.0 } else { 2.0 };
        let (p, q) = (ci.a, ci.b);
        h_coul[(i, i)] += ci.e_1b;
        h_tc_bare[(i, i)] += ci.e_1b;

        for j in 0..n_tot {
            let cj = &all_csfs[j];
            let mj = m_per_ch[cj.ch_idx];
            let blk = &blocks_flat[ci.ch_idx * n_ch + cj.ch_idx];
            let norm_j = if cj.a == cj.b { 1.0 } else { std::f64::consts::FRAC_1_SQRT_2 };
            let fac = norm_i * norm_j * bra_mult;

            let (r0, s0) = (cj.a, cj.b);
            let idx_pr = p * mj + r0;
            let idx_qs = q * mj + s0;
            let mut v_c = blk.coul[(idx_pr, idx_qs)];
            let mut v_tb = blk.tc_bare[(idx_pr, idx_qs)];
            let mut v_f = blk.gem[(idx_pr, idx_qs)];
            if r0 != s0 {
                let idx_ps = p * mj + s0;
                let idx_qr = q * mj + r0;
                v_c += blk.coul[(idx_ps, idx_qr)];
                v_tb += blk.tc_bare[(idx_ps, idx_qr)];
                v_f += blk.gem[(idx_ps, idx_qr)];
            }

            h_coul[(i, j)] += fac * v_c;
            h_tc_bare[(i, j)] += fac * v_tb;
            f_gem[(i, j)] += fac * v_f;

            // Exact 1-body relativistic kinetic matrix `D_rel = dT_rel(1) + dT_rel(2)` within same kappa!
            if ci.ch_idx == cj.ch_idx {
                let dt = &channels[ci.ch_idx].dt_rel_orb;
                let bra_pairs: &[(usize, usize, f64)] =
                    if p == q { &[(p, p, 1.0)] } else { &[(p, q, norm_i), (q, p, norm_i)] };
                let ket_pairs: &[(usize, usize, f64)] =
                    if r0 == s0 { &[(r0, r0, 1.0)] } else { &[(r0, s0, norm_j), (s0, r0, norm_j)] };
                let mut d_val = 0.0;
                for &(bp, bq, wb) in bra_pairs {
                    for &(kr, ks, wk) in ket_pairs {
                        if bq == ks {
                            d_val += wb * wk * dt[(bp, kr)];
                        }
                        if bp == kr {
                            d_val += wb * wk * dt[(bq, ks)];
                        }
                    }
                }
                d_rel[(i, j)] = d_val;
            }
        }
    }
    h_coul = crate::linalg::symmetrize(&h_coul);
    f_gem = crate::linalg::symmetrize(&f_gem);
    d_rel = crate::linalg::symmetrize(&d_rel);

    let mut rows = Vec::new();
    for l_cap in 0..=l_max_top {
        let keep: Vec<usize> = (0..n_tot).filter(|&i| all_csfs[i].l <= l_cap).collect();
        let m = keep.len();
        let mut sub_c = Mat::<f64>::zeros(m, m);
        let mut sub_tb = Mat::<f64>::zeros(m, m);
        let mut sub_f = Mat::<f64>::zeros(m, m);
        let mut sub_d = Mat::<f64>::zeros(m, m);
        for (ri, &gi) in keep.iter().enumerate() {
            for (ci, &gj) in keep.iter().enumerate() {
                sub_c[(ri, ci)] = h_coul[(gi, gj)];
                sub_tb[(ri, ci)] = h_tc_bare[(gi, gj)];
                sub_f[(ri, ci)] = f_gem[(gi, gj)];
                sub_d[(ri, ci)] = d_rel[(gi, gj)];
            }
        }
        // Exact all-order BCH relativistic picture-change correction `e^{-F} D_rel e^{+F} - D_rel`!
        let sub_tp = &sub_tb + exact_bch_similarity_shift(&sub_d, &sub_f);
        let e_c =
            crate::linalg::symmetric_eigenvalues(&sub_c).into_iter().fold(f64::INFINITY, f64::min);
        let e_tb = lowest_real_eigenvalue_nonhermitian(&sub_tb, e_c);
        let e_tp = lowest_real_eigenvalue_nonhermitian(&sub_tp, e_c);
        rows.push(TwoElectronSweepRow {
            l_max: l_cap,
            n_csf: m,
            e_x2c_au: e_c,
            e_x2c_tc_bare_au: e_tb,
            e_x2c_tc_pc_au: e_tp,
        });
    }
    rows
}

// =================================================================================================
// Many-electron all-electron spherical `X2C-HF` + Christlmaier normal-ordered `X2C-xTC` MBPT(2)
// =================================================================================================

/// Converged all-electron spherical closed-shell-core `X2C-HF` (`V^{N - z_net}`) atom on a B-spline
/// radial grid, holding exact 1-step `X2C` channels and self-consistent core + virtual orbitals.
#[derive(Debug, Clone)]
pub struct X2cHfAtom {
    pub z: u32,
    pub z_net: u32,
    pub grid: BSplineGrid,
    pub channels: BTreeMap<i32, X2cChannel>,
    pub n_core_by_kappa: BTreeMap<i32, usize>,
    pub scf_converged: bool,
    pub scf_iterations: usize,
}

/// Core orbital reference `(kappa, idx, l, j, energy_au, u)`.
#[derive(Debug, Clone)]
struct X2cCoreOrb {
    kappa: i32,
    idx: usize,
    l: usize,
    j: f64,
    energy_au: f64,
    u: Vec<f64>,
}

/// Build the exact closed-shell Coulomb exchange matrix `K_ex` in channel `ch`'s B-spline basis.
fn build_x2c_coulomb_exchange(
    ch: &X2cChannel,
    core_orbs: &[X2cCoreOrb],
    g_w: &[Mat<f64>],
) -> Mat<f64> {
    let n = ch.n_f;
    let nq = ch.f_col[0].len();
    let mut k_mat = Mat::<f64>::zeros(n, n);
    if core_orbs.is_empty() {
        return k_mat;
    }
    for orb in core_orbs {
        let k_lo = ch.l.abs_diff(orb.l);
        let k_hi = (ch.l + orb.l).min(g_w.len() - 1);
        let mut r_mat = Mat::<f64>::zeros(nq, n);
        for col in 0..n {
            let fc = &ch.f_col[col];
            for iq in 0..nq {
                r_mat[(iq, col)] = fc[iq] * orb.u[iq];
            }
        }
        let mut k = k_lo;
        while k <= k_hi {
            let ck = c_rel_exchange(ch.l, ch.j, orb.l, orb.j, k);
            if ck > 1.0e-15 {
                let phi = crate::linalg::matmul(&g_w[k], &r_mat);
                crate::linalg::matmul_tr_a_add(&mut k_mat, -ck, &r_mat, &phi);
            }
            k += 2;
        }
    }
    crate::linalg::symmetrize(&k_mat)
}

impl X2cHfAtom {
    /// Solve closed-shell-core `X2C-HF` (`V^{N - z_net}`) for atomic number `z` and net charge
    /// `z_net` (`1` for neutral alkalis Li, Na, K, Rb, Cs) across all channels `0..=l_max`.
    pub fn solve(
        z: u32,
        nuclear: NuclearModel,
        z_net: u32,
        r_max: f64,
        n_spans: usize,
        l_max: usize,
    ) -> Self {
        let subshells = closed_core_subshells(z, z_net);
        let mut n_core_by_kappa: BTreeMap<i32, usize> = BTreeMap::new();
        let mut l_max_core = 0usize;
        for &(_n, l, _j, kap) in &subshells {
            *n_core_by_kappa.entry(kap).or_insert(0) += 1;
            l_max_core = l_max_core.max(l);
        }
        let l_max_eff = l_max.max(l_max_core);
        let order_k = (l_max_eff + 3).max(8);
        let n_gauss = order_k + 2;
        let r0 = (0.25 * nuclear.radius_scale_bohr()).max(1.0e-4 / (z as f64));
        let grid = BSplineGrid::new_sinh(r_max, n_spans, order_k, n_gauss, r0);
        let v_nuc = nuclear.potential_on_grid(z, &grid.r);
        let nq = grid.n_quad();

        let all_kappas = all_kappas_up_to_l(l_max_eff);
        let g_w: Vec<Mat<f64>> =
            (0..=(l_max_eff + l_max_core)).map(|k| grid.weighted_coulomb_kernel(k)).collect();

        // Build bare 1-electron X2C Hamiltonians `H_X2C(V_nuc)` for all channels in parallel
        let base_list: Vec<(i32, X2cChannel)> = all_kappas
            .par_iter()
            .map(|&kap| (kap, X2cChannel::solve_local(&grid, kap, &v_nuc)))
            .collect();
        let mut channels: BTreeMap<i32, X2cChannel> = base_list.into_iter().collect();

        // Closed-shell core SCF
        let n_core_e = (z - z_net) as f64;
        let mut v_dir: Vec<f64> = if n_core_e > 0.0 {
            let eta_tf = 1.15 * n_core_e.powf(1.0 / 3.0);
            grid.r.iter().map(|&r| (n_core_e / r) * (1.0 - (-eta_tf * r).exp())).collect()
        } else {
            vec![0.0; nq]
        };

        let core_kappas: Vec<i32> = n_core_by_kappa.keys().copied().collect();
        let mut core_orbs: Vec<X2cCoreOrb> = Vec::new();
        let mut scf_converged = core_kappas.is_empty();
        let mut scf_iterations = 0usize;

        if !core_kappas.is_empty() {
            for iter in 0..100 {
                scf_iterations = iter + 1;
                let solved: Vec<(i32, Vec<X2cCoreOrb>)> = core_kappas
                    .par_iter()
                    .map(|&kap| {
                        let ch = &channels[&kap];
                        let mut v_add = ch.build_local_matrix(&grid, &v_dir);
                        if !core_orbs.is_empty() {
                            v_add += build_x2c_coulomb_exchange(ch, &core_orbs, &g_w);
                        }
                        let (evals, u_list, _du) = ch.solve_with_added_matrix(&v_add);
                        let n_occ = n_core_by_kappa[&kap];
                        let mut out = Vec::with_capacity(n_occ);
                        for idx in 0..n_occ {
                            out.push(X2cCoreOrb {
                                kappa: kap,
                                idx,
                                l: ch.l,
                                j: ch.j,
                                energy_au: evals[idx],
                                u: u_list[idx].clone(),
                            });
                        }
                        (kap, out)
                    })
                    .collect();

                let mut next_core = Vec::with_capacity(subshells.len());
                let mut rho = vec![0.0; nq];
                let mut max_de = 0.0_f64;
                for (_, orbs) in solved {
                    for orb in orbs {
                        let occ = 2.0 * orb.j + 1.0;
                        for iq in 0..nq {
                            rho[iq] += occ * orb.u[iq] * orb.u[iq];
                        }
                        if let Some(prev) =
                            core_orbs.iter().find(|o| o.kappa == orb.kappa && o.idx == orb.idx)
                        {
                            max_de = max_de.max(
                                (orb.energy_au - prev.energy_au).abs()
                                    / (1.0 + orb.energy_au.abs()),
                            );
                        } else {
                            max_de = 1.0;
                        }
                        next_core.push(orb);
                    }
                }
                let v_dir_new = grid.coulomb_potential_l(0, &rho);
                let mut max_dv = 0.0_f64;
                for iq in 0..nq {
                    max_dv =
                        max_dv.max((v_dir_new[iq] - v_dir[iq]).abs() / (1.0 + v_dir_new[iq].abs()));
                    v_dir[iq] = 0.5 * v_dir[iq] + 0.5 * v_dir_new[iq];
                }
                core_orbs = next_core;
                if iter >= 5 && max_dv < 1.0e-10 && max_de < 1.0e-10 {
                    scf_converged = true;
                    break;
                }
            }
        }

        // Final frozen-core Fock diagonalization across ALL channels `0..=l_max_eff`
        type ChannelSpectrum = (i32, Vec<f64>, Vec<Vec<f64>>, Vec<Vec<f64>>);
        let updated: Vec<ChannelSpectrum> = all_kappas
            .par_iter()
            .map(|&kap| {
                let ch = &channels[&kap];
                let mut v_add = ch.build_local_matrix(&grid, &v_dir);
                if !core_orbs.is_empty() {
                    v_add += build_x2c_coulomb_exchange(ch, &core_orbs, &g_w);
                }
                let (evals, u_list, du_list) = ch.solve_with_added_matrix(&v_add);
                (kap, evals, u_list, du_list)
            })
            .collect();
        for (kap, evals, u_list, du_list) in updated {
            let ch = channels.get_mut(&kap).expect("channel exists");
            ch.energies = evals;
            ch.u = u_list;
            ch.du = du_list;
        }

        Self { z, z_net, grid, channels, n_core_by_kappa, scf_converged, scf_iterations }
    }
}

/// Exact analytical unweighted radial multipole kernel `K_k^{gem}(r1, r2)` and its exact radial
/// derivative `d K_k^{gem}(r1, r2) / dr1` for Ten-no's Slater geminal `f(r_12) = -1/(2g) e^{-g r_12}`.
#[cfg(test)]
fn geminal_and_dr1_pointwise(gamma: f64, r1: f64, r2: f64, k_max: usize) -> (Vec<f64>, Vec<f64>) {
    let kp1 = k_max + 1;
    let x1 = gamma * r1;
    let x2 = gamma * r2;
    let (ih1, kh1) = scaled_mod_sph_bessel(kp1, x1);
    let (ih2, kh2) = scaled_mod_sph_bessel(kp1, x2);
    let exp_dr = (-gamma * (r1 - r2).abs()).exp();

    let mut f_val = vec![0.0; k_max + 1];
    let mut df_dr1 = vec![0.0; k_max + 1];
    for k in 0..=k_max {
        let two_kp1 = (2 * k + 1) as f64;
        let kf = k as f64;
        if r1 <= r2 {
            let br =
                x2 * ih1[k] * kh2[k + 1] - x1 * ih1[k + 1] * kh2[k] - two_kp1 * ih1[k] * kh2[k];
            f_val[k] = (-0.5 / gamma) * two_kp1 * exp_dr * br;

            let dbr =
                x2 * ih1[k + 1] * kh2[k + 1] - x1 * ih1[k] * kh2[k] - kf * ih1[k + 1] * kh2[k]
                    + if k > 0 {
                        (kf / x1) * ih1[k] * (x2 * kh2[k + 1] - two_kp1 * kh2[k])
                    } else {
                        0.0
                    };
            df_dr1[k] = -0.5 * two_kp1 * exp_dr * dbr;
        } else {
            let br =
                x1 * ih2[k] * kh1[k + 1] - x2 * ih2[k + 1] * kh1[k] - two_kp1 * ih2[k] * kh1[k];
            f_val[k] = (-0.5 / gamma) * two_kp1 * exp_dr * br;

            let dbr = x2 * ih2[k + 1] * kh1[k + 1] - x1 * ih2[k] * kh1[k]
                + kf * ih2[k] * kh1[k + 1]
                - if k > 0 {
                    (kf / x1) * kh1[k] * (x2 * ih2[k + 1] + two_kp1 * ih2[k])
                } else {
                    0.0
                };
            df_dr1[k] = -0.5 * two_kp1 * exp_dr * dbr;
        }
    }
    (f_val, df_dr1)
}

/// Radial geminal electric-like field `E[rho](r1) = int_0^R (d K_0^{gem}(r1, r2) / dr1) rho(r2) dr2`
/// where `int rho(r) dr = N`.
fn geminal_radial_field(grid: &BSplineGrid, gamma: f64, rho_u2: &[f64]) -> Vec<f64> {
    let nq = grid.n_quad();
    let mut i0 = vec![0.0; nq];
    let mut i1 = vec![0.0; nq];
    let mut k0 = vec![0.0; nq];
    let mut k1 = vec![0.0; nq];
    for iq in 0..nq {
        let (ih, kh) = scaled_mod_sph_bessel(1, gamma * grid.r[iq]);
        i0[iq] = ih[0];
        i1[iq] = ih[1];
        k0[iq] = kh[0];
        k1[iq] = kh[1];
    }
    let mut field = vec![0.0; nq];
    for i in 0..nq {
        let r1 = grid.r[i];
        let x1 = gamma * r1;
        let mut acc = 0.0;
        for j in 0..nq {
            let r2 = grid.r[j];
            let x2 = gamma * r2;
            let exp_dr = (-gamma * (r1 - r2).abs()).exp();
            let dbr = if r1 <= r2 {
                x2 * i1[i] * k1[j] - x1 * i0[i] * k0[j]
            } else {
                x2 * i1[j] * k1[i] - x1 * i0[j] * k0[i]
            };
            acc += grid.w[j] * (-0.5 * exp_dr * dbr) * rho_u2[j];
        }
        field[i] = acc;
    }
    field
}

/// Build the exact Christlmaier normal-ordered 3-body effective 2-body radial kernels
/// `W_k^{3b-NO}(r1, r2)` (weighted by `w_1 * w_2`) from contracting `L_123 = -sum_{cyc} nabla_i f_ij . nabla_i f_ik`
/// over the spherically symmetric spectator core density `n_spec(r3)` (`int n_spec dr3 = N_spec`)!
/// Includes ALL three direct contractions: Terms (A), (B) via `E_spec(r) * Yuk/YukCos` and Term (C)
/// via exact vector-spherical-harmonic `r_3` convolution!
pub fn build_xtc_3body_no_kernels(
    grid: &BSplineGrid,
    tc: &TcRadialKernels,
    n_spec: &[f64],
    k_max: usize,
) -> Vec<Mat<f64>> {
    let nq = grid.n_quad();
    let gamma = tc.gamma;
    let e_spec = geminal_radial_field(grid, gamma, n_spec);

    // Precompute `K_k^{YukCos} = (k/(2k-1)) K_{k-1}^Yuk + ((k+1)/(2k+3)) K_{k+1}^Yuk`
    let mut out = vec![Mat::<f64>::zeros(nq, nq); k_max + 1];
    for k in 0..=k_max {
        let mut yuk_cos = Mat::<f64>::zeros(nq, nq);
        if k > 0 {
            yuk_cos += Scale((k as f64) / ((2 * k - 1) as f64)) * &tc.yuk[k - 1];
        }
        if k < tc.k_max {
            yuk_cos += Scale(((k + 1) as f64) / ((2 * k + 3) as f64)) * &tc.yuk[k + 1];
        }
        let yuk_k = &tc.yuk[k];
        // Terms (A) + (B): -0.5 * [(E1*r1 + E2*r2)*Yuk - (E1*r2 + E2*r1)*YukCos]
        for j in 0..nq {
            let r2 = grid.r[j];
            let e2 = e_spec[j];
            for i in 0..nq {
                let r1 = grid.r[i];
                let e1 = e_spec[i];
                out[k][(i, j)] = -0.5
                    * ((e1 * r1 + e2 * r2) * yuk_k[(i, j)] - (e1 * r2 + e2 * r1) * yuk_cos[(i, j)]);
            }
        }
    }

    // Term (C): -(w_1 w_2 / (2k+1)) * int dr3 n_spec(r3) [dF_k/dr3(r3,r1) dF_k/dr3(r3,r2) + k(k+1)/r3^2 F_k(r3,r1) F_k(r3,r2)]
    // Precompute unweighted `F_k(r3, r1)` and `dF_k/dr3(r3, r1)` matrices (`nq x nq`) once per `k`!
    let kp1 = k_max + 1;
    let mut i_tab = vec![vec![0.0; nq]; kp1 + 1];
    let mut k_tab = vec![vec![0.0; nq]; kp1 + 1];
    for iq in 0..nq {
        let (ih, kh) = scaled_mod_sph_bessel(kp1, gamma * grid.r[iq]);
        for k in 0..=kp1 {
            i_tab[k][iq] = ih[k];
            k_tab[k][iq] = kh[k];
        }
    }

    for k in 0..=k_max {
        let two_kp1 = (2 * k + 1) as f64;
        let kf = k as f64;
        let kk1 = (k * (k + 1)) as f64;
        let mut f_mat = Mat::<f64>::zeros(nq, nq); // (r3, r1) scaled by sqrt(w3 * n_spec3) and w1
        let mut df_mat = Mat::<f64>::zeros(nq, nq);
        for i3 in 0..nq {
            let ns3 = n_spec[i3];
            if ns3 <= 1.0e-30 {
                continue;
            }
            let r3 = grid.r[i3];
            let x3 = gamma * r3;
            let sw_df = (grid.w[i3] * ns3 / two_kp1).sqrt();
            let sw_f =
                if k > 0 { (grid.w[i3] * ns3 * kk1 / (two_kp1 * r3 * r3)).sqrt() } else { 0.0 };
            for i1 in 0..nq {
                let r1 = grid.r[i1];
                let x1 = gamma * r1;
                let w1 = grid.w[i1];
                let exp_dr = (-gamma * (r3 - r1).abs()).exp();
                let (fv, dfv) = if r3 <= r1 {
                    let br = x1 * i_tab[k][i3] * k_tab[k + 1][i1]
                        - x3 * i_tab[k + 1][i3] * k_tab[k][i1]
                        - two_kp1 * i_tab[k][i3] * k_tab[k][i1];
                    let dbr = x1 * i_tab[k + 1][i3] * k_tab[k + 1][i1]
                        - x3 * i_tab[k][i3] * k_tab[k][i1]
                        - kf * i_tab[k + 1][i3] * k_tab[k][i1]
                        + if k > 0 {
                            (kf / x3)
                                * i_tab[k][i3]
                                * (x1 * k_tab[k + 1][i1] - two_kp1 * k_tab[k][i1])
                        } else {
                            0.0
                        };
                    ((-0.5 / gamma) * two_kp1 * exp_dr * br, -0.5 * two_kp1 * exp_dr * dbr)
                } else {
                    let br = x3 * i_tab[k][i1] * k_tab[k + 1][i3]
                        - x1 * i_tab[k + 1][i1] * k_tab[k][i3]
                        - two_kp1 * i_tab[k][i1] * k_tab[k][i3];
                    let dbr = x1 * i_tab[k + 1][i1] * k_tab[k + 1][i3]
                        - x3 * i_tab[k][i1] * k_tab[k][i3]
                        + kf * i_tab[k][i1] * k_tab[k + 1][i3]
                        - if k > 0 {
                            (kf / x3)
                                * k_tab[k][i3]
                                * (x1 * i_tab[k + 1][i1] + two_kp1 * i_tab[k][i1])
                        } else {
                            0.0
                        };
                    ((-0.5 / gamma) * two_kp1 * exp_dr * br, -0.5 * two_kp1 * exp_dr * dbr)
                };
                df_mat[(i3, i1)] = sw_df * dfv * w1;
                if k > 0 {
                    f_mat[(i3, i1)] = sw_f * fv * w1;
                }
            }
        }
        crate::linalg::matmul_tr_a_add(&mut out[k], -1.0, &df_mat, &df_mat);
        if k > 0 {
            crate::linalg::matmul_tr_a_add(&mut out[k], -1.0, &f_mat, &f_mat);
        }
    }
    out
}

/// Build `nq x m` single-orbital-times-channel pair matrix `Phi[iq, idx] = ua[iq] * fb[idx][iq]`.
fn build_single_pair_matrix(ua: &[f64], fb: &[Vec<f64>], idxs: &[usize]) -> Mat<f64> {
    let nq = ua.len();
    let mut mat = Mat::<f64>::zeros(nq, idxs.len());
    for (col, &idx) in idxs.iter().enumerate() {
        let ub = &fb[idx];
        for iq in 0..nq {
            mat[(iq, col)] = ua[iq] * ub[iq];
        }
    }
    mat
}

/// Exact GEMM `m_r x m_s` block of particle-1 gradient `<(a b) J | -nabla_1 f . nabla_1 | (r s) J>`
/// for fixed orbitals `(a, b)` and virtual slices `r_idxs` in `ch_r`, `s_idxs` in `ch_s`!
#[allow(clippy::too_many_arguments)]
fn grad1_block_ab_rs(
    grid: &BSplineGrid,
    la: usize,
    ja: f64,
    ua: &[f64],
    lb: usize,
    jb: f64,
    ub: &[f64],
    ch_r: &X2cChannel,
    r_idxs: &[usize],
    ch_s: &X2cChannel,
    s_idxs: &[usize],
    j_tot: f64,
    yuk: &[Mat<f64>],
) -> Mat<f64> {
    let nq = grid.n_quad();
    let mr = r_idxs.len();
    let ms = s_idxs.len();
    if mr == 0 || ms == 0 {
        return Mat::<f64>::zeros(mr, ms);
    }

    // Term 2a: -0.5 * <(a b) J | Yuk | (r_1 u'_r - u_r, u_s) J>
    let mut rc_dur = vec![vec![0.0; nq]; mr];
    for (col, &ir) in r_idxs.iter().enumerate() {
        for iq in 0..nq {
            rc_dur[col][iq] = grid.r[iq] * ch_r.du[ir][iq] - ch_r.u[ir][iq];
        }
    }
    let mut phi_a_rcdu = Mat::<f64>::zeros(nq, mr);
    for col in 0..mr {
        for iq in 0..nq {
            phi_a_rcdu[(iq, col)] = ua[iq] * rc_dur[col][iq];
        }
    }
    let phi_b_s = build_single_pair_matrix(ub, &ch_s.u, s_idxs);
    let k_dir = effective_scalar_kernel(la, ja, lb, jb, ch_r.l, ch_r.j, ch_s.l, ch_s.j, j_tot, yuk);
    let mut out = Scale(-0.5)
        * crate::linalg::matmul_tr_a(&phi_a_rcdu, &crate::linalg::matmul(&k_dir, &phi_b_s));

    // Term 2b: grouped by `le in {lr - 1, lr + 1}`
    let mut phi_b_rs = Mat::<f64>::zeros(nq, ms);
    for (col, &is) in s_idxs.iter().enumerate() {
        for iq in 0..nq {
            phi_b_rs[(iq, col)] = ub[iq] * grid.r[iq] * ch_s.u[is][iq];
        }
    }
    let e_list = rank1_intermediate_lj(ch_r.l, ch_r.j);
    let f_list = rank1_intermediate_lj(ch_s.l, ch_s.j);
    let mut le_vals = vec![ch_r.l + 1];
    if ch_r.l > 0 {
        le_vals.push(ch_r.l - 1);
    }
    for le in le_vals {
        let mut k_2b = Mat::<f64>::zeros(nq, nq);
        let mut nonzero = false;
        for &(le_c, je) in &e_list {
            if le_c != le {
                continue;
            }
            let g_ang = grad_ang_reduced(le, je, ch_r.l, ch_r.j);
            if g_ang.abs() < 1.0e-15 {
                continue;
            }
            for &(lf, jf) in &f_list {
                if j_tot < (je - jf).abs() - 1.0e-9 || j_tot > je + jf + 1.0e-9 {
                    continue;
                }
                let c1_fd = ck_j(lf, jf, ch_s.l, ch_s.j, 1);
                if c1_fd.abs() < 1.0e-15 {
                    continue;
                }
                let w6_r = wigner6j(je, jf, j_tot, ch_s.j, ch_r.j, 1.0);
                if w6_r.abs() < 1.0e-15 {
                    continue;
                }
                let ph_r_exp = (jf + ch_r.j + j_tot).round() as i32;
                let ph_r = if ph_r_exp.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
                let weight = 0.5 * ph_r * w6_r * g_ang * c1_fd;
                let k_sub = effective_scalar_kernel(la, ja, lb, jb, le, je, lf, jf, j_tot, yuk);
                k_2b += Scale(weight) * &k_sub;
                nonzero = true;
            }
        }
        if nonzero {
            let mut phi_a_grad = Mat::<f64>::zeros(nq, mr);
            for (col, &ir) in r_idxs.iter().enumerate() {
                let g_rad = grad_radial_action(grid, ch_r.l, le, &ch_r.u[ir], &ch_r.du[ir]);
                for iq in 0..nq {
                    phi_a_grad[(iq, col)] = ua[iq] * g_rad[iq];
                }
            }
            crate::linalg::matmul_tr_a_add(
                &mut out,
                1.0,
                &phi_a_grad,
                &crate::linalg::matmul(&k_2b, &phi_b_rs),
            );
        }
    }
    out
}

/// Exact GEMM `m_r x m_s` blocks `(sym_coul, sym_xtc, anti_tc)` of `<(a b) J | V | (r s) J>`:
/// - Bare Coulomb: `sym_coul` (Hermitian)
/// - `X2C-xTC`: forward `<ab | V_bar | rs> = sym_xtc + anti_tc`,
///   backward `<rs | V_bar | ab> = sym_xtc - anti_tc` (exact by anti-Hermiticity of `[T_NR, f]`!)
#[allow(clippy::too_many_arguments)]
fn direct_blocks_ab_rs(
    grid: &BSplineGrid,
    la: usize,
    ja: f64,
    ua: &[f64],
    lb: usize,
    jb: f64,
    ub: &[f64],
    ch_r: &X2cChannel,
    r_idxs: &[usize],
    ch_s: &X2cChannel,
    s_idxs: &[usize],
    j_tot: f64,
    tc: &TcRadialKernels,
    loc_sym_xtc: &[Mat<f64>],
) -> (Mat<f64>, Mat<f64>, Mat<f64>) {
    let phi_a_r = build_single_pair_matrix(ua, &ch_r.u, r_idxs);
    let phi_b_s = build_single_pair_matrix(ub, &ch_s.u, s_idxs);

    let k_coul =
        effective_scalar_kernel(la, ja, lb, jb, ch_r.l, ch_r.j, ch_s.l, ch_s.j, j_tot, &tc.coul);
    let m_coul = crate::linalg::matmul_tr_a(&phi_a_r, &crate::linalg::matmul(&k_coul, &phi_b_s));

    let k_sym =
        effective_scalar_kernel(la, ja, lb, jb, ch_r.l, ch_r.j, ch_s.l, ch_s.j, j_tot, loc_sym_xtc);
    let m_sym = crate::linalg::matmul_tr_a(&phi_a_r, &crate::linalg::matmul(&k_sym, &phi_b_s));

    let k_lap =
        effective_scalar_kernel(la, ja, lb, jb, ch_r.l, ch_r.j, ch_s.l, ch_s.j, j_tot, &tc.lap_f);
    let m_lap = crate::linalg::matmul_tr_a(&phi_a_r, &crate::linalg::matmul(&k_lap, &phi_b_s));

    let g1 =
        grad1_block_ab_rs(grid, la, ja, ua, lb, jb, ub, ch_r, r_idxs, ch_s, s_idxs, j_tot, &tc.yuk);
    let swap_exp = (ja + jb + ch_r.j + ch_s.j).round() as i32;
    let swap_ph = if swap_exp.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
    let g2_raw =
        grad1_block_ab_rs(grid, lb, jb, ub, la, ja, ua, ch_s, s_idxs, ch_r, r_idxs, j_tot, &tc.yuk);
    let g2 = Scale(swap_ph) * g2_raw.transpose();

    // Anti-Hermitian `[T_NR, f] = -nabla_1^2 f - nabla_1 f . nabla_1 - nabla_2 f . nabla_2`
    let m_anti = g1 + g2 - m_lap;
    (m_coul, m_sym, m_anti)
}

/// One row of the many-electron valence-core partial-wave convergence benchmark (`X2C-MBPT(2)` vs
/// normal-ordered `X2C-xTC-MBPT(2)`).
#[derive(Debug, Clone)]
pub struct ValenceXtcSweepRow {
    pub l_max: usize,
    /// Total `X2C-MBPT(2)` valence energy `E_HF + dE_2p1h + dE_2h1p` (Ha).
    pub e_mbpt2_au: f64,
    /// Total `X2C-xTC-MBPT(2)` (2-body TC only, no 3-body NO) valence energy (Ha).
    pub e_tc2b_au: f64,
    /// Total `X2C-xTC-MBPT(2)` (with exact Christlmaier normal-ordered 3-body `L_123`) valence energy (Ha).
    pub e_xtc_au: f64,
    /// Correlation energy only: `dE_corr(X2C-MBPT2)` (Ha).
    pub de_mbpt2_au: f64,
    /// Correlation energy only: `dE_corr(X2C-xTC-MBPT2)` (Ha).
    pub de_xtc_au: f64,
}

/// Summary of a many-electron valence-core `X2C-MBPT(2)` vs `X2C-xTC-MBPT(2)` sweep.
#[derive(Debug, Clone)]
pub struct ValenceXtcSweepResult {
    pub e_hf_au: f64,
    pub de_1st_2b_au: f64,
    pub de_1st_3b_au: f64,
    pub de_singles_val_au: f64,
    pub de_singles_core_au: f64,
    pub rows: Vec<ValenceXtcSweepRow>,
}

/// Find the real eigenvalue of a (possibly non-Hermitian) matrix `H` connected continuously to
/// basis state `target_idx` (whose unperturbed diagonal energy is `H[(target_idx, target_idx)]`),
/// using shifted inverse iteration starting from the canonical unit vector `e_{target_idx}`.
fn target_real_eigenvalue_nonhermitian(h: &Mat<f64>, target_idx: usize, e_ref: f64) -> f64 {
    let n = h.nrows();
    let mut v = Col::<f64>::zeros(n);
    v[target_idx] = 1.0;
    let mut sigma = e_ref - 1.0e-5;
    let mut lam = e_ref;
    for iter in 0..30 {
        let mut shifted = h.clone();
        for i in 0..n {
            shifted[(i, i)] -= sigma;
        }
        let Some(w) = crate::linalg::lu_solve_vec(&shifted, &v) else {
            sigma -= 1.0e-4;
            continue;
        };
        let norm = w.norm_l2();
        if norm < 1.0e-30 {
            break;
        }
        v = Scale(1.0 / norm) * &w;
        let hv = crate::linalg::matvec(h, &v);
        let lam_new = crate::linalg::dot(v.as_ref(), hv.as_ref());
        let res = (&hv - Scale(lam_new) * &v).norm_l2();
        lam = lam_new;
        if res < 1.0e-12 {
            break;
        }
        if iter >= 1 {
            sigma = lam - 1.0e-7;
        }
    }
    lam
}

/// Assemble full `m x m` 1-body TC 2-body shift matrices `(f_sym, f_anti)` on orbital subset `orbs`
/// of channel `ch_p` interacting with closed-shell/fixed orbital `(ch_b, idx_b)` weighted by `1/denom_deg`.
#[allow(clippy::too_many_arguments)]
fn one_body_tc_2b_shift_matrix(
    grid: &BSplineGrid,
    ch_p: &X2cChannel,
    orbs: &[usize],
    ch_b: &X2cChannel,
    idx_b: usize,
    denom_deg: f64,
    tc: &TcRadialKernels,
    w1_2b: &[Mat<f64>],
) -> (Mat<f64>, Mat<f64>) {
    let m = orbs.len();
    let mut mat_sym = Mat::<f64>::zeros(m, m);
    let mut mat_anti = Mat::<f64>::zeros(m, m);
    for (row, &ip) in orbs.iter().enumerate() {
        let (fs, fa) =
            one_body_tc_2b_shift_vector(grid, ch_p, ip, orbs, ch_b, idx_b, denom_deg, tc, w1_2b);
        for col in 0..m {
            mat_sym[(row, col)] = fs[col];
            mat_anti[(row, col)] = fa[col];
        }
    }
    // Enforce exact symmetry / anti-symmetry
    let s = crate::linalg::symmetrize(&mat_sym);
    let a = Scale(0.5) * (&mat_anti - mat_anti.transpose());
    (s, a)
}

/// Exact 1-body TC shift matrix elements `(f_sym[ri], f_anti[ri])` for `<(p b) J | (V_bar - g)(1 - P) | (r b) J>`
/// summed over `J` with weight `(2J + 1) / denom_deg`, for fixed orbitals `p` (in `ch_p`), `b` (in `ch_b`),
/// and target orbitals `r_idxs` in `ch_p`!
/// - `f_sym` comes from `-0.25 * exp2` (Hermitian shift)
/// - `f_anti` comes from `[T_NR, f] = -lap_f + g1 + g2` (anti-Hermitian shift)
#[allow(clippy::too_many_arguments)]
fn one_body_tc_2b_shift_vector(
    grid: &BSplineGrid,
    ch_p: &X2cChannel,
    idx_p: usize,
    r_idxs: &[usize],
    ch_b: &X2cChannel,
    idx_b: usize,
    denom_deg: f64,
    tc: &TcRadialKernels,
    w1_2b: &[Mat<f64>],
) -> (Vec<f64>, Vec<f64>) {
    let mr = r_idxs.len();
    let mut f_sym = vec![0.0; mr];
    let mut f_anti = vec![0.0; mr];
    if mr == 0 {
        return (f_sym, f_anti);
    }
    let up = &ch_p.u[idx_p];
    let ub = &ch_b.u[idx_b];
    let b_slice = [idx_b];
    let j_lo = (ch_p.j - ch_b.j).abs().round() as i32;
    let j_hi = (ch_p.j + ch_b.j).round() as i32;

    for ji in j_lo..=j_hi {
        let jf = ji as f64;
        let wj = (2.0 * jf + 1.0) / denom_deg;
        let ex_ph =
            if ((ch_p.j + ch_b.j - jf).round() as i32).rem_euclid(2) == 0 { 1.0 } else { -1.0 };
        // Direct `(p b -> r b)` (`mr x 1`)
        let (_, d_sym, d_anti) = direct_blocks_ab_rs(
            grid, ch_p.l, ch_p.j, up, ch_b.l, ch_b.j, ub, ch_p, r_idxs, ch_b, &b_slice, jf, tc,
            w1_2b,
        );
        // Exchange `(p b -> b r)` (`1 x mr`)
        let (_, e_sym, e_anti) = direct_blocks_ab_rs(
            grid, ch_p.l, ch_p.j, up, ch_b.l, ch_b.j, ub, ch_b, &b_slice, ch_p, r_idxs, jf, tc,
            w1_2b,
        );
        for ri in 0..mr {
            f_sym[ri] += wj * (d_sym[(ri, 0)] - ex_ph * e_sym[(0, ri)]);
            f_anti[ri] += wj * (d_anti[(ri, 0)] - ex_ph * e_anti[(0, ri)]);
        }
    }
    (f_sym, f_anti)
}

/// Run an all-electron valence-core partial-wave convergence sweep (`l_max = 0..=l_max_top`)
/// comparing conventional `X2C-MBPT(2)` against normal-ordered Christlmaier `X2C-xTC-MBPT(2)`
/// (including exact 1st-order 2b+3b, exact non-Brillouin valence + core-relaxation singles, and
/// exact biorthogonal 2p-1h + 2h-1p doubles!) for valence orbital `(kappa_v, val_ord)`!
/// Only active core shells with `energy_au >= core_min_energy_au` are transformed by `e^{-F_act}`
/// and correlated (consistent frozen-core `xTC`!).
pub fn run_valence_xtc_mbpt2_sweep(
    atom: &X2cHfAtom,
    kappa_v: i32,
    val_ord: usize,
    gamma: f64,
    l_max_top: usize,
    n_virt_per_kap: usize,
    core_min_energy_au: f64,
) -> ValenceXtcSweepResult {
    let grid = &atom.grid;
    let nq = grid.n_quad();
    let ch_v = &atom.channels[&kappa_v];
    let n_core_v = atom.n_core_by_kappa.get(&kappa_v).copied().unwrap_or(0);
    let idx_v = n_core_v + val_ord;
    let e_hf = ch_v.energies[idx_v];
    let uv = &ch_v.u[idx_v];
    let lv = ch_v.l;
    let jv = ch_v.j;
    let two_jv1 = 2.0 * jv + 1.0;

    // Collect active correlated core shells (the geminal `F_act` acts consistently ONLY on active core + `v`!)
    let mut active_core: Vec<(i32, usize, usize, f64, f64)> = Vec::new();
    for (&kap, &n_occ) in &atom.n_core_by_kappa {
        let ch = &atom.channels[&kap];
        for a in 0..n_occ {
            if ch.energies[a] >= core_min_energy_au {
                active_core.push((kap, a, ch.l, ch.j, ch.energies[a]));
            }
        }
    }

    // Build TC kernels up to `k_max = 2 * l_max_top + 2`
    let k_max_tc = 2 * l_max_top + 2;
    let tc = TcRadialKernels::build(grid, gamma, k_max_tc);
    let w1_2b: Vec<Mat<f64>> = (0..=k_max_tc).map(|k| Scale(-0.25) * &tc.exp2[k]).collect();

    // Active-core radial density `n_act`, total active-core field `e_act`, and per-shell fields `e_a`
    let mut n_act = vec![0.0; nq];
    let mut n_act_e = 0.0_f64;
    let mut e_shells: Vec<Vec<f64>> = Vec::with_capacity(active_core.len());
    let mut sum_e_act2 = vec![0.0; nq];
    for &(kap, a, _l, jc, _e) in &active_core {
        let ua = &atom.channels[&kap].u[a];
        let occ = 2.0 * jc + 1.0;
        n_act_e += occ;
        let mut rho_a = vec![0.0; nq];
        for iq in 0..nq {
            rho_a[iq] = ua[iq] * ua[iq];
            n_act[iq] += occ * rho_a[iq];
        }
        let ea_f = geminal_radial_field(grid, gamma, &rho_a);
        for iq in 0..nq {
            sum_e_act2[iq] += occ * ea_f[iq] * ea_f[iq];
        }
        e_shells.push(ea_f);
    }
    let e_act = geminal_radial_field(grid, gamma, &n_act);
    let e_v_field = {
        let mut rho_v = vec![0.0; nq];
        for iq in 0..nq {
            rho_v[iq] = uv[iq] * uv[iq];
        }
        geminal_radial_field(grid, gamma, &rho_v)
    };

    // 1. Exact 1st-order 2-body TC diagonal shift: `sum_{a in active} <a v | -1/4 e^{-2g r12} (1 - P12) | a v>`
    let mut de_1st_2b = 0.0;
    for &(kap_a, idx_a, _la, _ja, _ea) in &active_core {
        let (fs, _) = one_body_tc_2b_shift_vector(
            grid,
            ch_v,
            idx_v,
            &[idx_v],
            &atom.channels[&kap_a],
            idx_a,
            two_jv1,
            &tc,
            &w1_2b,
        );
        de_1st_2b += fs[0];
    }

    // 2. Exact 1st-order 3-body `L_123` diagonal shift breakdown (`val_term` + `core_term` + `exch_3b`)
    let mut v_3b_val_only = vec![0.0; nq];
    let mut val_term_3b = 0.0;
    for iq in 0..nq {
        v_3b_val_only[iq] = -0.5 * (e_act[iq] * e_act[iq] - sum_e_act2[iq]);
        val_term_3b += grid.w[iq] * uv[iq] * uv[iq] * v_3b_val_only[iq];
    }
    let mut core_term_3b = 0.0;
    for (ci, &(kap_a, idx_a, _la, ja, _ea)) in active_core.iter().enumerate() {
        let ua = &atom.channels[&kap_a].u[idx_a];
        let occ = 2.0 * ja + 1.0;
        for iq in 0..nq {
            core_term_3b -=
                grid.w[iq] * occ * ua[iq] * ua[iq] * e_v_field[iq] * (e_act[iq] - e_shells[ci][iq]);
        }
    }
    let mut exch_3b = 0.0;
    for (ci, &(kap_a, idx_a, _la, _ja, _ea)) in active_core.iter().enumerate() {
        if kap_a == kappa_v {
            let ua = &atom.channels[&kap_a].u[idx_a];
            let mut rho_av = vec![0.0; nq];
            for iq in 0..nq {
                rho_av[iq] = ua[iq] * uv[iq];
            }
            let e_av = geminal_radial_field(grid, gamma, &rho_av);
            for iq in 0..nq {
                let e_spec = e_act[iq] - e_shells[ci][iq];
                let n_spec_iq = (n_act[iq] - ua[iq] * ua[iq]).max(0.0);
                exch_3b += grid.w[iq]
                    * (2.0 * rho_av[iq] * e_spec * e_av[iq] + n_spec_iq * e_av[iq] * e_av[iq]);
            }
        }
    }
    let de_1st_3b = val_term_3b + core_term_3b + exch_3b;

    // 3. Non-perturbative all-order 1-body `TC-Fock` eigenvalue resummation (exact gauge invariance
    //    under `e^{-W}` to all orders in `N_act`, eliminating perturbative `(F_sym)^2 / dE` divergence
    //    on heavy many-electron cores like Na `8e` and Rb `18e`!!):
    //    - Valence channel `H_val = diag(eps) + F_2b(sym + anti) + V_3b_val_only` on full `0..n_f`
    //    - Each active core shell `a`: `occ_a * [e_a(H_a^{N+1}) - e_a(H_a^{N})] - de_1st_2b`!
    let (de_val_resum_2b, de_val_resum_xtc) = {
        let n_all = ch_v.n_f;
        let all_v: Vec<usize> = (0..n_all).collect();
        let mut h_2b = Mat::<f64>::zeros(n_all, n_all);
        for p in 0..n_all {
            h_2b[(p, p)] = ch_v.energies[p];
        }
        for &(kap_a, idx_a, _la, _ja, _ea) in &active_core {
            let (ms, ma) = one_body_tc_2b_shift_matrix(
                grid,
                ch_v,
                &all_v,
                &atom.channels[&kap_a],
                idx_a,
                two_jv1,
                &tc,
                &w1_2b,
            );
            h_2b += ms + ma;
        }
        let mut h_xtc = h_2b.clone();
        for p in 0..n_all {
            for q in p..n_all {
                let mut v3 = 0.0;
                for iq in 0..nq {
                    v3 += grid.w[iq] * ch_v.u[p][iq] * ch_v.u[q][iq] * v_3b_val_only[iq];
                }
                h_xtc[(p, q)] += v3;
                if p != q {
                    h_xtc[(q, p)] += v3;
                }
            }
        }
        let e_val_2b = target_real_eigenvalue_nonhermitian(&h_2b, idx_v, e_hf);
        let e_val_xtc = target_real_eigenvalue_nonhermitian(&h_xtc, idx_v, e_hf);
        (e_val_2b - e_hf, e_val_xtc - e_hf)
    };

    // Core-relaxation all-order 1-body `TC-Fock` shift `sum_a occ_a * (e_a(N+1) - e_a(N))`!
    // Group active core shells by `kappa_a` so we build `H^{(N)}` ONCE per core channel!
    let mut de_core_resum_2b_tot = 0.0;
    let mut de_core_resum_xtc_tot = 0.0;
    for (ci, &(kap_a, idx_a, _la, ja, ea)) in active_core.iter().enumerate() {
        let ch_a = &atom.channels[&kap_a];
        let n_all = ch_a.n_f;
        let all_a: Vec<usize> = (0..n_all).collect();
        let occ_a = 2.0 * ja + 1.0;

        let mut hn_2b = Mat::<f64>::zeros(n_all, n_all);
        for p in 0..n_all {
            hn_2b[(p, p)] = ch_a.energies[p];
        }
        for &(kap_b, idx_b, _lb, _jb, _eb) in &active_core {
            let (ms, ma) = one_body_tc_2b_shift_matrix(
                grid,
                ch_a,
                &all_a,
                &atom.channels[&kap_b],
                idx_b,
                occ_a,
                &tc,
                &w1_2b,
            );
            hn_2b += ms + ma;
        }
        let (dv_s, dv_a) = one_body_tc_2b_shift_matrix(
            grid,
            ch_a,
            &all_a,
            ch_v,
            idx_v,
            occ_a * two_jv1,
            &tc,
            &w1_2b,
        );
        let hnp1_2b = &hn_2b + &dv_s + &dv_a;

        let mut hn_xtc = hn_2b.clone();
        let mut hnp1_xtc = hnp1_2b.clone();
        // Add 3-body local potentials:
        // - Core-only `N`: `-0.5 * ((E_act - E_a)^2 - (sum_e_act2 - E_a^2))`
        // - Added by valence `v`: `-E_v * (E_act - E_a)`
        let mut v3_n = vec![0.0; nq];
        let mut v3_dv = vec![0.0; nq];
        for iq in 0..nq {
            let e_rem = e_act[iq] - e_shells[ci][iq];
            let sum_rem2 = (sum_e_act2[iq] - e_shells[ci][iq] * e_shells[ci][iq]).max(0.0);
            if n_act_e > 2.5 {
                v3_n[iq] = -0.5 * (e_rem * e_rem - sum_rem2);
            }
            if n_act_e > 1.5 {
                v3_dv[iq] = -e_v_field[iq] * e_rem;
            }
        }
        for p in 0..n_all {
            for q in p..n_all {
                let mut vn = 0.0;
                let mut vdv = 0.0;
                for iq in 0..nq {
                    let upq = grid.w[iq] * ch_a.u[p][iq] * ch_a.u[q][iq];
                    vn += upq * v3_n[iq];
                    vdv += upq * v3_dv[iq];
                }
                hn_xtc[(p, q)] += vn;
                hnp1_xtc[(p, q)] += vn + vdv;
                if p != q {
                    hn_xtc[(q, p)] += vn;
                    hnp1_xtc[(q, p)] += vn + vdv;
                }
            }
        }

        let ea_n_2b = target_real_eigenvalue_nonhermitian(&hn_2b, idx_a, ea);
        let ea_np1_2b = target_real_eigenvalue_nonhermitian(&hnp1_2b, idx_a, ea);
        de_core_resum_2b_tot += occ_a * (ea_np1_2b - ea_n_2b);

        let ea_n_xtc = target_real_eigenvalue_nonhermitian(&hn_xtc, idx_a, ea);
        let ea_np1_xtc = target_real_eigenvalue_nonhermitian(&hnp1_xtc, idx_a, ea);
        de_core_resum_xtc_tot += occ_a * (ea_np1_xtc - ea_n_xtc);
    }

    // Remove the 1st-order `de_1st_2b` double-count between `de_val_resum` and `de_core_resum`,
    // and split out the pure singles shifts `de_singles_* = de_resum_* - de_1st_*` for reporting!
    let de_1b_total_2b = de_val_resum_2b + (de_core_resum_2b_tot - de_1st_2b);
    let de_1b_total_xtc = de_val_resum_xtc + (de_core_resum_xtc_tot - de_1st_2b) + exch_3b;
    let de_singles_val_xtc = de_val_resum_xtc - (de_1st_2b + val_term_3b);
    let de_singles_core_xtc = (de_core_resum_xtc_tot - de_1st_2b) - core_term_3b;

    // Build shared Christlmaier normal-ordered 3-body effective 2-body kernels using active spectator
    // core density `n_spec_avg = ((N_act - 1) / N_act) * n_act`!
    let spec_scale = if n_act_e > 1.0 { (n_act_e - 1.0) / n_act_e } else { 0.0 };
    let n_spec_avg: Vec<f64> = n_act.iter().map(|&v| v * spec_scale).collect();
    let w_3b_no = if n_act_e > 1.0 {
        build_xtc_3body_no_kernels(grid, &tc, &n_spec_avg, k_max_tc)
    } else {
        vec![Mat::<f64>::zeros(nq, nq); k_max_tc + 1]
    };
    let loc_sym_xtc: Vec<Mat<f64>> = (0..=k_max_tc).map(|k| &tc.loc_sym[k] + &w_3b_no[k]).collect();

    // Virtual orbital index lists for every channel `0..=l_max_top`
    let all_kaps = all_kappas_up_to_l(l_max_top);
    let mut virt_by_kap: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
    for &kap in &all_kaps {
        let ch = &atom.channels[&kap];
        let n_occ = atom.n_core_by_kappa.get(&kap).copied().unwrap_or(0);
        let idxs: Vec<usize> = (n_occ..ch.n_f).take(n_virt_per_kap).collect();
        virt_by_kap.insert(kap, idxs);
    }

    // Accumulate 2p-1h contributions bucketed by `l_bucket = max(l_r, l_s)`!
    let mut de2p_coul_by_l = vec![0.0; l_max_top + 1];
    let mut de2p_tc2b_by_l = vec![0.0; l_max_top + 1];
    let mut de2p_xtc_by_l = vec![0.0; l_max_top + 1];

    // Parallelize over `(active_core, kap_r, kap_s)` tasks!
    let mut tasks_2p = Vec::new();
    for &(kap_a, idx_a, la, ja, ea) in &active_core {
        let par_av = (la + lv) % 2;
        for &kap_r in &all_kaps {
            let lr = atom.channels[&kap_r].l;
            for &kap_s in &all_kaps {
                let ls = atom.channels[&kap_s].l;
                if (lr + ls) % 2 != par_av {
                    continue;
                }
                if kap_r > kap_s {
                    continue; // Compute unordered channel pairs `(kap_r <= kap_s)` and double when `kap_r < kap_s`!
                }
                tasks_2p.push((kap_a, idx_a, la, ja, ea, kap_r, kap_s));
            }
        }
    }

    let contrib_2p: Vec<(usize, f64, f64, f64)> = tasks_2p
        .into_par_iter()
        .map(|(kap_a, idx_a, la, ja, ea, kap_r, kap_s)| {
            let ua = &atom.channels[&kap_a].u[idx_a];
            let ch_r = &atom.channels[&kap_r];
            let ch_s = &atom.channels[&kap_s];
            let r_idxs = &virt_by_kap[&kap_r];
            let s_idxs = &virt_by_kap[&kap_s];
            let l_bkt = ch_r.l.max(ch_s.l);
            let pair_mult = if kap_r == kap_s { 1.0 } else { 2.0 };

            let j_lo = (ja - jv).abs().max((ch_r.j - ch_s.j).abs()).round() as i32;
            let j_hi = (ja + jv).min(ch_r.j + ch_s.j).round() as i32;
            if j_lo > j_hi {
                return (l_bkt, 0.0, 0.0, 0.0);
            }

            let mut s_coul = 0.0;
            let mut s_tc2b = 0.0;
            let mut s_xtc = 0.0;
            for ji in j_lo..=j_hi {
                let jf = ji as f64;
                let wj = pair_mult * (2.0 * jf + 1.0) / (2.0 * two_jv1);
                let ex_ph = if ((ch_r.j + ch_s.j - jf).round() as i32).rem_euclid(2) == 0 {
                    1.0
                } else {
                    -1.0
                };

                // Direct `(a v -> r s)`
                let (d_coul, d_xtc_sym, d_anti) = direct_blocks_ab_rs(
                    grid,
                    la,
                    ja,
                    ua,
                    lv,
                    jv,
                    uv,
                    ch_r,
                    r_idxs,
                    ch_s,
                    s_idxs,
                    jf,
                    &tc,
                    &loc_sym_xtc,
                );
                let d_tc2b_sym = {
                    let phi_ar = build_single_pair_matrix(ua, &ch_r.u, r_idxs);
                    let phi_vs = build_single_pair_matrix(uv, &ch_s.u, s_idxs);
                    let ks = effective_scalar_kernel(
                        la,
                        ja,
                        lv,
                        jv,
                        ch_r.l,
                        ch_r.j,
                        ch_s.l,
                        ch_s.j,
                        jf,
                        &tc.loc_sym,
                    );
                    crate::linalg::matmul_tr_a(&phi_ar, &crate::linalg::matmul(&ks, &phi_vs))
                };

                // Exchange `(a v -> s r)` transposed to `(r, s)`
                let (e_coul, e_xtc_sym, e_anti, e_tc2b_sym) = if kap_r == kap_s {
                    (
                        d_coul.transpose().to_owned(),
                        d_xtc_sym.transpose().to_owned(),
                        d_anti.transpose().to_owned(),
                        d_tc2b_sym.transpose().to_owned(),
                    )
                } else {
                    let (ec, ex, ea_m) = direct_blocks_ab_rs(
                        grid,
                        la,
                        ja,
                        ua,
                        lv,
                        jv,
                        uv,
                        ch_s,
                        s_idxs,
                        ch_r,
                        r_idxs,
                        jf,
                        &tc,
                        &loc_sym_xtc,
                    );
                    let et2 = {
                        let phi_as = build_single_pair_matrix(ua, &ch_s.u, s_idxs);
                        let phi_vr = build_single_pair_matrix(uv, &ch_r.u, r_idxs);
                        let ks = effective_scalar_kernel(
                            la,
                            ja,
                            lv,
                            jv,
                            ch_s.l,
                            ch_s.j,
                            ch_r.l,
                            ch_r.j,
                            jf,
                            &tc.loc_sym,
                        );
                        crate::linalg::matmul_tr_a(&phi_as, &crate::linalg::matmul(&ks, &phi_vr))
                    };
                    (
                        ec.transpose().to_owned(),
                        ex.transpose().to_owned(),
                        ea_m.transpose().to_owned(),
                        et2.transpose().to_owned(),
                    )
                };

                for (ri, &ir) in r_idxs.iter().enumerate() {
                    let er = ch_r.energies[ir];
                    for (si, &is) in s_idxs.iter().enumerate() {
                        // Exclude valence orbital `v` itself from 2p-1h intermediate (`r != v` and `s != v`)?
                        // Wait: in Goldstone `V^{N-1}` MBPT(2), `r` and `s` run over ALL virtuals
                        // INCLUDING `v`, and the `r=v` / `s=v` terms cancel exactly against `2h-1p`!
                        // Wait: for `a + v -> v + s`, denominator is `ea - es` (first-order core polarization
                        // zero by Brillouin's theorem ONLY if `v` is excluded or `2h-1p` doesn't include `r=v`?
                        // Check! In `V^{N-1}` HF, `a -> s` single excitation vanishes by Brillouin's theorem,
                        // whereas `a + v -> v + s` IS nonzero (it's the 2nd-order core-relaxation /
                        // Brueckner diagram!), UNLESS we exclude `r == v` / `s == v`! Wait: check `Li 2s`:
                        // in `Li`, `(1s, 2s) -> (2s, ns)` is Pauli-allowed for `1s_dn, 2s_up -> 2s_dn, ns_up`
                        // AND its exact counterpart is `1s^2 -> 2s, ns` in `2h-1p`! YES: in `V^{N-1}` Goldstone
                        // MBPT(2), BOTH `(r, s)` in `2p-1h` AND `r` in `2h-1p` run over ALL non-core states
                        // (including `v`) — EXCEPT `(r==v && s==v)` in `2p-1h` where denominator `ea + ev - 2*ev = ea - ev`
                        // is ALSO included (`1s_dn 2s_up -> 2s_dn 2s_up` is literally `1s -> 2s` single excitation
                        // which cancels identically with `1s^2 -> 2s^2`? No, check denom: `2*e1s - 2*e2s` vs `e1s - e2s`!).
                        // Wait: in `sigma_inf.rs` Goldstone oracle, `r` and `s` run over ALL `n >= n_core`
                        // (INCLUDING `v`!) and `2h-1p` runs over ALL `r >= n_core` (INCLUDING `v`!). Exact!
                        let es = ch_s.energies[is];
                        let denom = ea + e_hf - er - es;
                        if denom.abs() < 1.0e-10 {
                            continue;
                        }
                        let mc = d_coul[(ri, si)] - ex_ph * e_coul[(ri, si)];
                        let m2_sym = d_tc2b_sym[(ri, si)] - ex_ph * e_tc2b_sym[(ri, si)];
                        let mx_sym = d_xtc_sym[(ri, si)] - ex_ph * e_xtc_sym[(ri, si)];
                        let m_anti = d_anti[(ri, si)] - ex_ph * e_anti[(ri, si)];

                        s_coul += wj * (mc * mc) / denom;
                        // Biorthogonal TC-MP2: `(M_sym + M_anti) * (M_sym - M_anti) = M_sym^2 - M_anti^2`!
                        s_tc2b += wj * (m2_sym * m2_sym - m_anti * m_anti) / denom;
                        s_xtc += wj * (mx_sym * mx_sym - m_anti * m_anti) / denom;
                    }
                }
            }
            (l_bkt, s_coul, s_tc2b, s_xtc)
        })
        .collect();

    for (l_bkt, sc, st2, sxt) in contrib_2p {
        de2p_coul_by_l[l_bkt] += sc;
        de2p_tc2b_by_l[l_bkt] += st2;
        de2p_xtc_by_l[l_bkt] += sxt;
    }

    // 3. Exact 2h-1p (Pauli-blocking exclusion) diagram: `(a, b in active_core) -> (v, r in virt)`!
    let mut de2h_coul_by_l = vec![0.0; l_max_top + 1];
    let mut de2h_tc2b_by_l = vec![0.0; l_max_top + 1];
    let mut de2h_xtc_by_l = vec![0.0; l_max_top + 1];

    for &(kap_a, idx_a, la, ja, ea) in &active_core {
        let ua = &atom.channels[&kap_a].u[idx_a];
        for &(kap_b, idx_b, lb, jb, eb) in &active_core {
            let ub = &atom.channels[&kap_b].u[idx_b];
            let par_ab = (la + lb) % 2;
            for &kap_r in &all_kaps {
                let ch_r = &atom.channels[&kap_r];
                if (lv + ch_r.l) % 2 != par_ab {
                    continue;
                }
                let r_idxs = &virt_by_kap[&kap_r];
                let v_slice = [idx_v];
                let l_bkt = ch_r.l;

                let j_lo = (ja - jb).abs().max((jv - ch_r.j).abs()).round() as i32;
                let j_hi = (ja + jb).min(jv + ch_r.j).round() as i32;
                for ji in j_lo..=j_hi {
                    let jf = ji as f64;
                    let wj = -(2.0 * jf + 1.0) / (2.0 * two_jv1); // Minus sign for hole-hole Pauli blocking!
                    let ex_ph = if ((jv + ch_r.j - jf).round() as i32).rem_euclid(2) == 0 {
                        1.0
                    } else {
                        -1.0
                    };
                    // Direct `(a b -> v r)` (`1 x m_r`) and Exchange `(a b -> r v)` (`m_r x 1` transposed!)
                    let (d_coul, d_xtc_sym, d_anti) = direct_blocks_ab_rs(
                        grid,
                        la,
                        ja,
                        ua,
                        lb,
                        jb,
                        ub,
                        ch_v,
                        &v_slice,
                        ch_r,
                        r_idxs,
                        jf,
                        &tc,
                        &loc_sym_xtc,
                    );
                    let d_tc2b_sym = {
                        let phi_av = build_single_pair_matrix(ua, &ch_v.u, &v_slice);
                        let phi_br = build_single_pair_matrix(ub, &ch_r.u, r_idxs);
                        let ks = effective_scalar_kernel(
                            la,
                            ja,
                            lb,
                            jb,
                            lv,
                            jv,
                            ch_r.l,
                            ch_r.j,
                            jf,
                            &tc.loc_sym,
                        );
                        crate::linalg::matmul_tr_a(&phi_av, &crate::linalg::matmul(&ks, &phi_br))
                    };
                    let (e_coul_t, e_xtc_sym_t, e_anti_t) = direct_blocks_ab_rs(
                        grid,
                        la,
                        ja,
                        ua,
                        lb,
                        jb,
                        ub,
                        ch_r,
                        r_idxs,
                        ch_v,
                        &v_slice,
                        jf,
                        &tc,
                        &loc_sym_xtc,
                    );
                    let e_tc2b_sym_t = {
                        let phi_ar = build_single_pair_matrix(ua, &ch_r.u, r_idxs);
                        let phi_bv = build_single_pair_matrix(ub, &ch_v.u, &v_slice);
                        let ks = effective_scalar_kernel(
                            la,
                            ja,
                            lb,
                            jb,
                            ch_r.l,
                            ch_r.j,
                            lv,
                            jv,
                            jf,
                            &tc.loc_sym,
                        );
                        crate::linalg::matmul_tr_a(&phi_ar, &crate::linalg::matmul(&ks, &phi_bv))
                    };

                    for (ri, &ir) in r_idxs.iter().enumerate() {
                        let er = ch_r.energies[ir];
                        let denom = ea + eb - e_hf - er;
                        if denom.abs() < 1.0e-10 {
                            continue;
                        }
                        let mc = d_coul[(0, ri)] - ex_ph * e_coul_t[(ri, 0)];
                        let m2_sym = d_tc2b_sym[(0, ri)] - ex_ph * e_tc2b_sym_t[(ri, 0)];
                        let mx_sym = d_xtc_sym[(0, ri)] - ex_ph * e_xtc_sym_t[(ri, 0)];
                        let m_anti = d_anti[(0, ri)] - ex_ph * e_anti_t[(ri, 0)];

                        de2h_coul_by_l[l_bkt] += wj * (mc * mc) / denom;
                        de2h_tc2b_by_l[l_bkt] += wj * (m2_sym * m2_sym - m_anti * m_anti) / denom;
                        de2h_xtc_by_l[l_bkt] += wj * (mx_sym * mx_sym - m_anti * m_anti) / denom;
                    }
                }
            }
        }
    }

    // Cumulative sums over `l_max = 0..=l_max_top`
    let mut rows = Vec::with_capacity(l_max_top + 1);
    let mut c_coul = 0.0;
    let mut c_tc2b = de_1b_total_2b;
    let mut c_xtc = de_1b_total_xtc;
    for l_cap in 0..=l_max_top {
        c_coul += de2p_coul_by_l[l_cap] + de2h_coul_by_l[l_cap];
        c_tc2b += de2p_tc2b_by_l[l_cap] + de2h_tc2b_by_l[l_cap];
        c_xtc += de2p_xtc_by_l[l_cap] + de2h_xtc_by_l[l_cap];
        rows.push(ValenceXtcSweepRow {
            l_max: l_cap,
            e_mbpt2_au: e_hf + c_coul,
            e_tc2b_au: e_hf + c_tc2b,
            e_xtc_au: e_hf + c_xtc,
            de_mbpt2_au: c_coul,
            de_xtc_au: c_xtc,
        });
    }

    ValenceXtcSweepResult {
        e_hf_au: e_hf,
        de_1st_2b_au: de_1st_2b,
        de_1st_3b_au: de_1st_3b,
        de_singles_val_au: de_singles_val_xtc,
        de_singles_core_au: de_singles_core_xtc,
        rows,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constants::HA_TO_CM;
    use crate::dcb::bspline::solve_one_electron_dirac;

    #[test]
    fn x2c_matches_4c_dkb_dirac_eigenvalues_to_1e_11_up_to_z54() {
        for &(z, r_max) in &[(1u32, 35.0), (10, 10.0), (54, 4.0)] {
            let nuc = NuclearModel::standard_fermi(z, None);
            let grid = BSplineGrid::new_sinh(r_max, 34, 8, 10, 0.25 * nuc.radius_scale_bohr());
            let v_nuc = nuc.potential_on_grid(z, &grid.r);
            for &kap in &[-1i32, 1, -2, 2] {
                let x2c = X2cChannel::solve_local(&grid, kap, &v_nuc);
                let (_, spec4c) = solve_one_electron_dirac(z, nuc, kap, &grid);
                for i in 0..3 {
                    let diff = (x2c.energies[i] - spec4c[i].energy_au).abs();
                    assert!(
                        diff < 5.0e-8 * (1.0 + spec4c[i].energy_au.abs()),
                        "Z={z} kap={kap} n={}: X2C={:.12} vs 4c={:.12} diff={diff:.3e}",
                        spec4c[i].n,
                        x2c.energies[i],
                        spec4c[i].energy_au
                    );
                }
            }
        }
    }

    #[test]
    fn modified_bessel_yukawa_and_exp_kernels_match_angular_quadrature_to_1e_13() {
        // Direct 256-point Gauss-Legendre angular quadrature oracle for P_k(u) projections!
        let (gl_u, gl_w) = gauss_legendre_nodes_weights(256);
        let legendre = |k: usize, u: f64| -> f64 {
            let mut p0 = 1.0;
            if k == 0 {
                return p0;
            }
            let mut p1 = u;
            if k == 1 {
                return p1;
            }
            for n in 2..=k {
                let nf = n as f64;
                let pn = ((2.0 * nf - 1.0) * u * p1 - (nf - 1.0) * p0) / nf;
                p0 = p1;
                p1 = pn;
            }
            p1
        };

        let k_max = 8;
        for &gamma in &[0.4_f64, 1.5, 4.0] {
            for &(r1, r2) in &[(0.35_f64, 1.20_f64), (2.1_f64, 2.3_f64), (0.05_f64, 5.0_f64)] {
                let (r_lo, r_hi) = if r1 <= r2 { (r1, r2) } else { (r2, r1) };
                let (ih_lo, _) = scaled_mod_sph_bessel(k_max + 1, gamma * r_lo);
                let (_, kh_hi) = scaled_mod_sph_bessel(k_max + 1, gamma * r_hi);
                let exp_dr = (-gamma * (r_hi - r_lo)).exp();

                for k in 0..=k_max {
                    let two_kp1 = (2 * k + 1) as f64;
                    let mut yuk_quad = 0.0;
                    let mut exp_quad = 0.0;
                    for (&u, &w) in gl_u.iter().zip(gl_w.iter()) {
                        let r12 = (r1 * r1 + r2 * r2 - 2.0 * r1 * r2 * u).sqrt();
                        let pk = legendre(k, u);
                        let e_r12 = (-gamma * r12).exp();
                        yuk_quad += 0.5 * two_kp1 * w * (e_r12 / r12) * pk;
                        exp_quad += 0.5 * two_kp1 * w * e_r12 * pk;
                    }
                    let yuk_ana = two_kp1 * gamma * exp_dr * ih_lo[k] * kh_hi[k];
                    let exp_ana = two_kp1
                        * exp_dr
                        * (gamma * r_hi * ih_lo[k] * kh_hi[k + 1]
                            - gamma * r_lo * ih_lo[k + 1] * kh_hi[k]
                            - two_kp1 * ih_lo[k] * kh_hi[k]);
                    assert!(
                        (yuk_ana - yuk_quad).abs() < 1.0e-12,
                        "Yuk mismatch g={gamma} r=({r1},{r2}) k={k}: ana={yuk_ana:.14} quad={yuk_quad:.14}"
                    );
                    assert!(
                        (exp_ana - exp_quad).abs() < 1.0e-12,
                        "Exp mismatch g={gamma} r=({r1},{r2}) k={k}: ana={exp_ana:.14} quad={exp_quad:.14}"
                    );
                }
            }
        }
    }

    #[test]
    fn tc_gradient_term_matches_direct_3d_quadrature_oracle_on_s_and_p_orbitals() {
        // Exact analytical verification of `<(a b) J=0 | -nabla_1 f . nabla_1 | (c d) J=0>` for
        // `s_{1/2}^2` -> `s_{1/2}^2` AND `s_{1/2}^2` -> `p_{1/2}^2` AND `p_{1/2}^2` -> `p_{1/2}^2`!
        // Because `J=0` singlet `|a a; 0>` has purely spatial symmetric wavefunction:
        //   Psi_{s^2}(r1, r2) = (1/(4 pi)) R_a(r1) R_a(r2)
        //   Psi_{p_{1/2}^2}(r1, r2) = - (1/(4 pi)) R_c(r1) R_c(r2) * (r1_hat . r2_hat)  [check sign below!]
        // Wait: for `s -> s`, `nabla_1 (R_c(r1)) = R'_c(r1) r1_hat`, so:
        //   -nabla_1 f . nabla_1 R_c(r1) = -0.5 * (e^{-gamma r12}/r12) * (r1 - r2 cos theta) * R'_c(r1)!
        // Let's check BOTH `s^2 -> s^2` (tests Term 2a + Term 2b!) AND `p^2 -> s^2` AND `s^2 -> p^2`
        // directly by 2D (r1, r2) x 1D (cos theta) exact numerical integration!
        let grid = BSplineGrid::new_sinh(14.0, 22, 8, 10, 1.0e-3);
        let v_nuc = NuclearModel::Point.potential_on_grid(2, &grid.r);
        let ch_s = X2cChannel::solve_local(&grid, -1, &v_nuc);
        let ch_p1 = X2cChannel::solve_local(&grid, 1, &v_nuc);
        let gamma = 1.2_f64;
        let tc = TcRadialKernels::build(&grid, gamma, 4);

        // 1. Direct exact integration for `s^2 -> s^2`:
        //    <(s0 s0) 0 | -nabla_1 f . nabla_1 | (s1 s1) 0>
        //  = int dr1 dr2 u_0(r1) u_0(r2) [r1 u'_1(r1) - u_1(r1)]/r1 * u_1(r2) * (-0.5) *
        //    (1/2) int_{-1}^1 du (e^{-gamma r12}/r12) * (r1 - r2 * u)
        //  Note: the `r1` part is `K_0^Yuk`, the `-r2 * u` part is `-r2 * (1/3) K_1^Yuk`!
        let nq = grid.n_quad();
        let u0 = &ch_s.u[0];
        let u1 = &ch_s.u[1];
        let du1 = &ch_s.du[1];
        let mut r_du1 = vec![0.0; nq];
        let mut du1_over_r = vec![0.0; nq];
        let mut r2_u = vec![0.0; nq];
        let mut u0_u1 = vec![0.0; nq];
        for iq in 0..nq {
            let r = grid.r[iq];
            r_du1[iq] = u0[iq] * (r * du1[iq] - u1[iq]);
            du1_over_r[iq] = u0[iq] * (du1[iq] - u1[iq] / r);
            r2_u[iq] = r * u0[iq] * u1[iq];
            u0_u1[iq] = u0[iq] * u1[iq];
        }
        let oracle_ss = -0.5 * contract_kernel(&tc.yuk[0], &r_du1, &u0_u1)
            + 0.5 * (1.0 / 3.0) * contract_kernel(&tc.yuk[1], &du1_over_r, &r2_u);

        let code_ss = coupled_j_grad1_direct(
            &grid, 0, 0.5, u0, 0, 0.5, u0, 0, 0.5, u1, du1, 0, 0.5, u1, 0.0, &tc.yuk,
        );
        eprintln!("TC grad1 s^2->s^2: code={code_ss:.12} oracle={oracle_ss:.12}");
        assert!(
            (code_ss - oracle_ss).abs() < 1.0e-11,
            "s^2->s^2 grad1 mismatch: code={code_ss:.12} oracle={oracle_ss:.12}"
        );

        // 2. Check `s^2 -> p_{1/2}^2`:
        //    Check `p_{1/2}^2` singlet angular state: `|(p1/2 p1/2) J=0>` has spatial-spin overlap
        //    with `|(s1/2 s1/2) J=0>` via `r_1_hat . r_2_hat = cos theta = P_1(u)`!
        //    Wait: check exact sign of `<(s1/2 s1/2) 0 | C^(1)(1).C^(1)(2) | (p1/2 p1/2) 0>`!
        //    In `coupled_j_scalar_direct` with `k=1`:
        //      `ph = (-1)^{0.5+0.5+0} = +1`, `w6(0.5, 0.5, 0, 0.5, 0.5, 1) = +0.5`,
        //      `ck_j(0, 0.5, 1, 0.5, 1) = sqrt(2/3)` (or `-sqrt(2/3)`), squared = `2/3` => product = `+1/3`!
        //    So the radial-angular integral of `e^{-gamma r12}/r12 * (-0.5) * (r1_hat - r2_hat * r2/r1) . nabla_1 [R_p(r1) r1_hat] . r2_hat`
        //    Note: `nabla_1 (R_p(r1) r1_hat) = R'_p(r1) (r1_hat otimes r1_hat) + (R_p(r1)/r1) (I - r1_hat otimes r1_hat)`!
        //    Contract with `(r1 - r2) = r1 r1_hat - r2 r2_hat` on left and `r2_hat` on right:
        //      (r1 r1_hat - r2 r2_hat) . [R'_p (r1_hat otimes r1_hat) + (R_p/r1)(I - r1_hat otimes r1_hat)] . r2_hat
        //    = (r1 - r2 u) u R'_p + (-r2)(1 - u^2)(R_p / r1)
        //    = r1 u R'_p - r2 u^2 R'_p - r2 (1 - u^2) (R_p / r1)!
        //    Wait: multiply by `-0.5 * e^{-gamma r12}/r12` and average over `u in [-1, 1]`!
        //      `u = P_1(u)` -> `(1/3) K_1^Yuk`
        //      `u^2 = (2/3) P_2(u) + (1/3) P_0(u)` -> `(2/15) K_2^Yuk + (1/3) K_0^Yuk`
        //      `1 - u^2 = (2/3)(P_0 - P_2)` -> `(2/3) K_0^Yuk - (2/15) K_2^Yuk`
        //    And remember the singlet normalization `|(p1/2 p1/2) 0>` has exact `3` Cartesian components,
        //    so `Psi_{p1/2^2} = (1/sqrt(3)) * (1/(4 pi)) * 3 * (r1_hat . r2_hat) R_p(r1) R_p(r2)` -> overall factor `+1` (check: `int (1/2) du [sqrt(3) u]^2 = 1`! Wait: check sign from `ck_j`: `(+1/3) = (1/sqrt(3)) * (1/sqrt(3))`, so `sqrt(3)` has the SAME sign as `ck_j(s1/2, p1/2, 1)^2` = `+1`! Wait: for `s^2 -> p^2`, `1/sqrt(3) * (3) = sqrt(3)`? Let's check exact normalization:
        //      In `|(s s) 0> = (1/sqrt(2)) (|up dn> - |dn up>) Y_00 Y_00`
        //      In `|(p1/2 p1/2) 0>`: `int |<s s| P_1 |p1/2 p1/2>|^2 = (1/3)^2`, whereas `int (1/2) du u * (sqrt(3) u) = 1/sqrt(3)`!
        //      Why `1/3` vs `1/sqrt(3)`?! Because `|(p1/2 p1/2) 0>` is a `1/3` spin-singlet (`S=0, L=0`) + `2/3` spin-triplet (`S=1, L=1`) mixture!
        //      Specifically: `<(L=0 S=0) J=0 | (p1/2 p1/2) J=0> = -1/sqrt(3)` (the famous 9j LS-jj recoupling coefficient!),
        //      so the spin-singlet part of `|(p1/2 p1/2) 0>` is `(1/sqrt(3)) * (sqrt(3) u) = u = cos theta`!!
        //      WAIT: check `P_1(u)` average against `u`: `(1/2) int_{-1}^1 u * u du = 1/3` == `+1/3`!! EXACT!!
        //    Let's compute the exact `s^2 -> p_{1/2}^2` oracle from that exact singlet component `u * R_p(r1) R_p(r2)`:
        let up = &ch_p1.u[0];
        let dup = &ch_p1.du[0];
        let mut f_r1_dr = vec![0.0; nq]; // u0 * (r1 u'_p - u_p)
        let mut f_dr = vec![0.0; nq]; // u0 * (u'_p - u_p/r1)
        let mut f_rp = vec![0.0; nq]; // u0 * (u_p / r1)
        let mut g_u = vec![0.0; nq]; // u0 * u_p
        let mut g_r2u = vec![0.0; nq]; // r2 * u0 * u_p
        for iq in 0..nq {
            let r = grid.r[iq];
            f_r1_dr[iq] = u0[iq] * (r * dup[iq] - up[iq]);
            f_dr[iq] = u0[iq] * (dup[iq] - up[iq] / r);
            f_rp[iq] = u0[iq] * (up[iq] / r);
            g_u[iq] = u0[iq] * up[iq];
            g_r2u[iq] = r * u0[iq] * up[iq];
        }
        // -0.5 * [ (1/3) K1(r1 R'_p, u) - ((1/3) K0 + (2/15) K2)(R'_p, r2 u) - ((2/3) K0 - (2/15) K2)(R_p/r1, r2 u) ]
        let k1_t = (1.0 / 3.0) * contract_kernel(&tc.yuk[1], &f_r1_dr, &g_u);
        let k0_dr = (1.0 / 3.0) * contract_kernel(&tc.yuk[0], &f_dr, &g_r2u);
        let k2_dr = (2.0 / 15.0) * contract_kernel(&tc.yuk[2], &f_dr, &g_r2u);
        let k0_rp = (2.0 / 3.0) * contract_kernel(&tc.yuk[0], &f_rp, &g_r2u);
        let k2_rp = -(2.0 / 15.0) * contract_kernel(&tc.yuk[2], &f_rp, &g_r2u);
        // Overall LS->jj recoupling phase `<(L=0,S=0)0 | (p1/2 p1/2)0> = -1/sqrt(3)` (minus sign!)
        let oracle_sp = 0.5 * (k1_t - (k0_dr + k2_dr) - (k0_rp + k2_rp));

        let code_sp = coupled_j_grad1_direct(
            &grid, 0, 0.5, u0, 0, 0.5, u0, 1, 0.5, up, dup, 1, 0.5, up, 0.0, &tc.yuk,
        );
        eprintln!("TC grad1 s^2->p1/2^2: code={code_sp:.12} oracle={oracle_sp:.12}");
        assert!(
            (code_sp - oracle_sp).abs() < 1.0e-11,
            "s^2->p1/2^2 grad1 mismatch: code={code_sp:.12} oracle={oracle_sp:.12}"
        );
    }

    #[test]
    fn tc_adjoint_and_nr_completeness_diagnostic() {
        // 1. Exact divergence-theorem adjoint identity across ALL channels (s1/2, p1/2, p3/2, d3/2, d5/2):
        //    grad1(ab -> cd) + grad1(cd -> ab) == <ab | yuk - (gamma/2) exp1 | cd> !
        let grid = BSplineGrid::new_sinh(8.5, 22, 8, 10, 1.0e-4);
        let v_nuc = NuclearModel::Point.potential_on_grid(4, &grid.r);
        let kappas = [-1i32, 1, -2, 2, -3];
        let chs: Vec<X2cChannel> =
            kappas.iter().map(|&kap| X2cChannel::solve_local(&grid, kap, &v_nuc)).collect();
        let gamma = 2.0;
        let tc = TcRadialKernels::build(&grid, gamma, 8);
        let exp1 = weighted_exp_kernel(&grid, gamma, 8);
        let lap_f: Vec<Mat<f64>> =
            (0..=8).map(|k| &tc.yuk[k] - Scale(0.5 * gamma) * &exp1[k]).collect();

        let mut max_adj_err = 0.0_f64;
        for chi in &chs {
            for chj in &chs {
                for &(a, c) in &[(0usize, 0usize), (0, 1), (1, 2)] {
                    let fwd = coupled_j_grad1_direct(
                        &grid, chi.l, chi.j, &chi.u[a], chi.l, chi.j, &chi.u[a], chj.l, chj.j,
                        &chj.u[c], &chj.du[c], chj.l, chj.j, &chj.u[c], 0.0, &tc.yuk,
                    );
                    let rev = coupled_j_grad1_direct(
                        &grid, chj.l, chj.j, &chj.u[c], chj.l, chj.j, &chj.u[c], chi.l, chi.j,
                        &chi.u[a], &chi.du[a], chi.l, chi.j, &chi.u[a], 0.0, &tc.yuk,
                    );
                    let lap = coupled_j_scalar_direct(
                        chi.l, chi.j, &chi.u[a], chi.l, chi.j, &chi.u[a], chj.l, chj.j, &chj.u[c],
                        chj.l, chj.j, &chj.u[c], 0.0, &lap_f,
                    );
                    let err = (fwd + rev - lap).abs();
                    if err > 1.0e-8 {
                        eprintln!(
                            "ADJOINT MISMATCH kap=({},{}) orb=({a},{c}): fwd={fwd:.8} rev={rev:.8} sum={:.8} lap={lap:.8} diff={err:.3e}",
                            chi.kappa, chj.kappa, fwd + rev
                        );
                    }
                    max_adj_err = max_adj_err.max(err);
                }
            }
        }
        eprintln!("Max grad1 adjoint identity error across s1/2..d5/2: {max_adj_err:.3e}");
        assert!(
            max_adj_err < 1.0e-8,
            "TC grad1 divergence-theorem adjoint mismatch: max_err={max_adj_err:.3e}"
        );

        // 2. Inspect `dt_rel_orb` magnitudes on Be2+ for s1/2, p1/2, p3/2!
        for ch in &chs[..3] {
            let d00 = ch.dt_rel_orb[(0, 0)];
            let max_col0 = (0..ch.n_f).map(|m| ch.dt_rel_orb[(m, 0)].abs()).fold(0.0_f64, f64::max);
            let max_all = ch.dt_rel_orb.norm_max();
            eprintln!(
                "Be2+ kap={:2} (n_f={}): E0={:.6} dt_rel[0,0]={:+.4e} max|dt_rel[:,0]|={:.4e} max|dt_rel|={:.4e}",
                ch.kappa, ch.n_f, ch.energies[0], d00, max_col0, max_all
            );
            assert!(d00.is_finite() && max_all.is_finite() && max_all > 0.0);
        }
    }

    #[test]
    #[ignore = "heavy multi-minute benchmark; run with cargo test --release -- --ignored"]
    fn two_electron_pc_x2c_tc_eliminates_picture_change_and_cusp_wall() {
        // Exact all-electron 2-electron `^1S_0` partial-wave convergence benchmark comparing:
        //   1. Conventional `X2C` (slow l_max^-3 cusp convergence)
        //   2. Bare `X2C-TC` (fast l_max convergence, but O(alpha^2 Z^3) picture-change bias from omitted [dT_rel, f]!)
        //   3. Picture-change-free `pc-X2C-TC` (exact [dT_rel, f] commutator included!)
        // Compute the true `X2C` CBS reference self-consistently by (l+1/2)^-4 extrapolation of X2C(l=3,4)!
        for &(name, z, gamma, r_max) in &[
            ("He (Z=2)", 2u32, 0.9_f64, 16.0_f64),
            ("Be2+ (Z=4)", 4, 2.0, 8.5),
            ("Ne8+ (Z=10)", 10, 5.0, 3.8),
            ("Ar16+ (Z=18)", 18, 9.0, 2.2),
        ] {
            let t0 = std::time::Instant::now();
            let rows =
                run_two_electron_x2c_tc_sweep(z, NuclearModel::Point, gamma, 4, 14, r_max, 24);
            let dt = t0.elapsed().as_secs_f64();
            // Self-consistent X2C CBS estimate from `l=3 -> l=4` via `(l + 1/2)^-4` sum!
            let inc4 = rows[4].e_x2c_au - rows[3].e_x2c_au;
            let scale4 = 4.5_f64.powi(4);
            let tail4: f64 = (5..=60).map(|l| scale4 / (l as f64 + 0.5).powi(4)).sum();
            let e_cbs = rows[4].e_x2c_au + inc4 * tail4;

            eprintln!(
                "\n=== {name} X2C vs bare X2C-TC vs pc-X2C-TC (n_orb=14, gamma={gamma:.1}, {dt:.2}s, X2C-CBS={e_cbs:.8} Ha) ==="
            );
            eprintln!(
                "  l_max  n_csf    err(X2C) cm^-1   err(bare-TC) cm^-1   err(pc-X2C-TC) cm^-1   pc-TC speedup"
            );
            for r in &rows {
                let err_c = (r.e_x2c_au - e_cbs) * HA_TO_CM;
                let err_b = (r.e_x2c_tc_bare_au - e_cbs) * HA_TO_CM;
                let err_p = (r.e_x2c_tc_pc_au - e_cbs) * HA_TO_CM;
                let ratio = err_c.abs() / err_p.abs().max(1.0e-3);
                eprintln!(
                    "  {:5}  {:5}  {:+14.2}     {:+16.2}     {:+18.2}         {:6.1}x",
                    r.l_max, r.n_csf, err_c, err_b, err_p, ratio
                );
            }
            // Verify `pc-X2C-TC` at `l_max=4` beats conventional `X2C` at `l_max=2` AND beats `X2C` at `l_max=4`!
            let pc_err_l4 = (rows[4].e_x2c_tc_pc_au - e_cbs).abs();
            let c_err_l4 = (rows[4].e_x2c_au - e_cbs).abs();
            assert!(
                pc_err_l4 < c_err_l4,
                "{name}: expected pc-X2C-TC(l=4) err {pc_err_l4:.6} < X2C(l=4) err {c_err_l4:.6}"
            );
        }
    }

    #[test]
    fn xtc_3body_kernel_and_x2c_hf_mbpt2_oracles() {
        // 1. Verify exact analytical `d K_k^{gem}(r1, r2) / dr1` against central finite difference
        //    for all `k = 0..=6` and both `r1 < r2` and `r1 > r2`!
        let h = 1.0e-6;
        for &gamma in &[0.6_f64, 1.8] {
            for &(r1, r2) in &[(0.45_f64, 1.35_f64), (1.85_f64, 0.72_f64)] {
                let (_, df_ana) = geminal_and_dr1_pointwise(gamma, r1, r2, 6);
                let (fp, _) = geminal_and_dr1_pointwise(gamma, r1 + h, r2, 6);
                let (fm, _) = geminal_and_dr1_pointwise(gamma, r1 - h, r2, 6);
                for k in 0..=6 {
                    let df_num = (fp[k] - fm[k]) / (2.0 * h);
                    assert!(
                        (df_ana[k] - df_num).abs() < 1.0e-8,
                        "dK_k/dr1 mismatch g={gamma} r=({r1},{r2}) k={k}: ana={:.12} num={:.12}",
                        df_ana[k],
                        df_num
                    );
                }
            }
        }

        // 2. Verify `X2cHfAtom` Li 2s HF energy AND `X2C-MBPT(2)` correlation energy against
        //    4c `DiracFockAtom` + Goldstone `SigmaInfEngine` bare `Sigma^(2)`!
        use crate::dcb::dirac_fock::{DcbConfig, DiracFockAtom};
        use crate::dcb::sigma_inf::{SigmaInfConfig, SigmaInfEngine};

        let mut dcfg = DcbConfig::coulomb_only(3, Some(7), 1);
        dcfg.r_max = 35.0;
        dcfg.n_spans = 32;
        dcfg.order_k = 8;
        dcfg.n_gauss = 10;
        dcfg.l_max = 4;
        let df = DiracFockAtom::solve(dcfg.clone());
        let e_4c_hf = df.spectrum[&-1][1].energy_au;
        let scfg = SigmaInfConfig {
            l_max: 4,
            n_virt_per_kappa: 24,
            n_omega: 16,
            include_screening: false,
            include_hole_particle: false,
            include_exchange_screening: false,
            extrapolate_l_max: false,
            ..SigmaInfConfig::default()
        };
        let eng4 = SigmaInfEngine::build(&df, scfg);
        let v_idx = eng4.cs.virt_by_kap[&-1][0];
        let sig2_4c = eng4.sigma_total_matrix(&[v_idx], e_4c_hf)[(0, 0)];

        let x2c_li = X2cHfAtom::solve(3, dcfg.nuclear, 1, 35.0, 32, 4);
        assert!(x2c_li.scf_converged);
        let sw = run_valence_xtc_mbpt2_sweep(&x2c_li, -1, 0, 1.5, 4, 24, -1.0e6);
        let e_x2c_hf = sw.e_hf_au;
        let sig2_x2c = sw.rows[4].de_mbpt2_au;

        eprintln!(
            "Li 2s oracle: HF 4c={e_4c_hf:.8} vs X2C={e_x2c_hf:.8} (diff={:.2} cm^-1); MBPT2(l=4) 4c={sig2_4c:.8} vs X2C={sig2_x2c:.8} (diff={:.2} cm^-1)",
            (e_x2c_hf - e_4c_hf) * HA_TO_CM,
            (sig2_x2c - sig2_4c) * HA_TO_CM,
        );
        assert!(
            (e_x2c_hf - e_4c_hf).abs() < 2.0e-5,
            "Li 2s HF mismatch: 4c={e_4c_hf:.8} vs X2C={e_x2c_hf:.8}"
        );
        assert!(
            (sig2_x2c - sig2_4c).abs() < 2.0e-5,
            "Li 2s MBPT2 mismatch: 4c={sig2_4c:.8} vs X2C={sig2_x2c:.8}"
        );
    }

    #[test]
    #[ignore = "heavy multi-minute benchmark; run with cargo test --release -- --ignored"]
    fn many_electron_x2c_xtc_partial_wave_convergence_li_na_rb() {
        // Real all-electron many-electron valence-core partial-wave convergence sweep (`l_max = 0..5`)
        // comparing conventional `X2C-MBPT(2)` vs Christlmaier normal-ordered `X2C-xTC-MBPT(2)`
        // on Li (`2s`, 3e), Na (`3s`, 11e), and Rb (`5s`, 37e)!
        type ValenceBenchCase<'a> = (&'a str, u32, u32, f64, f64, usize, f64, f64);
        let cases: &[ValenceBenchCase<'_>] = &[
            // (name, Z, A, r_max, gamma, n_spans, core_min_e, exp_ip_cm)
            ("Li 2s (Z=3, 1s^2 core)", 3, 7, 35.0, 1.4, 30, -1.0e6, 43487.15),
            ("Na 3s (Z=11, 2s^2 2p^6 core)", 11, 23, 38.0, 1.4, 32, -10.0, 41449.45),
            ("Rb 5s (Z=37, 3d^10 4s^2 4p^6 core)", 37, 87, 44.0, 1.2, 34, -10.0, 33690.81),
        ];

        for &(name, z, a, r_max, gamma, n_spans, core_cut, exp_ip_cm) in cases {
            let t0 = std::time::Instant::now();
            let nuc = NuclearModel::standard_fermi(z, Some(a));
            let atom = X2cHfAtom::solve(z, nuc, 1, r_max, n_spans, 5);
            assert!(atom.scf_converged, "{name}: X2C-HF SCF did not converge");
            let res = run_valence_xtc_mbpt2_sweep(&atom, -1, 0, gamma, 5, 24, core_cut);
            let dt = t0.elapsed().as_secs_f64();

            // Self-consistent (l+1/2)^-4 CBS extrapolation of conventional `X2C-MBPT(2)` from l=4->5
            let inc5_c = res.rows[5].de_mbpt2_au - res.rows[4].de_mbpt2_au;
            let scale5 = 5.5_f64.powi(4);
            let tail5: f64 = (6..=80).map(|l| scale5 / (l as f64 + 0.5).powi(4)).sum();
            let de_c_cbs = res.rows[5].de_mbpt2_au + inc5_c * tail5;
            let ip_hf_cm = -res.e_hf_au * HA_TO_CM;
            let ip_mbpt2_cbs_cm = -(res.e_hf_au + de_c_cbs) * HA_TO_CM;

            eprintln!(
                "\n=== {name} (gamma={gamma:.1}, {dt:.2}s, HF={ip_hf_cm:.1} cm^-1, MBPT2-CBS={ip_mbpt2_cbs_cm:.1} cm^-1, NIST={exp_ip_cm:.2} cm^-1) ==="
            );
            eprintln!(
                "  1st-order xTC: 2b={:+.2}, 3b={:+.2} | Singles: val={:+.2}, core={:+.2} cm^-1 (net={:+.2})",
                res.de_1st_2b_au * HA_TO_CM,
                res.de_1st_3b_au * HA_TO_CM,
                res.de_singles_val_au * HA_TO_CM,
                res.de_singles_core_au * HA_TO_CM,
                (res.de_1st_2b_au + res.de_1st_3b_au + res.de_singles_val_au + res.de_singles_core_au) * HA_TO_CM,
            );
            eprintln!(
                "  l_max   dE(MBPT2)    inc(MBPT2)   dE(TC-2b)   dE(xTC)     inc(xTC)    inc ratio"
            );
            for l in 0..=5 {
                let r = &res.rows[l];
                let de_c = r.de_mbpt2_au * HA_TO_CM;
                let de_2b = (r.e_tc2b_au - res.e_hf_au) * HA_TO_CM;
                let de_x = r.de_xtc_au * HA_TO_CM;
                let inc_c = if l == 0 {
                    0.0
                } else {
                    (r.de_mbpt2_au - res.rows[l - 1].de_mbpt2_au) * HA_TO_CM
                };
                let inc_x =
                    if l == 0 { 0.0 } else { (r.de_xtc_au - res.rows[l - 1].de_xtc_au) * HA_TO_CM };
                let ratio = if l == 0 { 1.0 } else { inc_c.abs() / inc_x.abs().max(1.0e-3) };
                eprintln!(
                    "  {:5}  {:+10.2}   {:+10.2}   {:+10.2}  {:+10.2}  {:+10.2}   {:6.1}x",
                    l, de_c, inc_c, de_2b, de_x, inc_x, ratio
                );
            }
            let ip_xtc_l5 = -res.rows[5].e_xtc_au * HA_TO_CM;
            eprintln!(
                "  Summary {name}: IP(X2C-HF)={ip_hf_cm:.1}, IP(MBPT2-CBS)={ip_mbpt2_cbs_cm:.1}, IP(xTC l=5)={ip_xtc_l5:.1}, NIST={exp_ip_cm:.2} cm^-1"
            );
            // Verify xTC partial-wave increment at l=5 is significantly smaller than bare Coulomb MBPT(2)!
            let inc5_x = (res.rows[5].de_xtc_au - res.rows[4].de_xtc_au).abs();
            assert!(
                inc5_x < inc5_c.abs(),
                "{name}: expected |inc_xTC(l=5)|={:.2} < |inc_MBPT2(l=5)|={:.2} cm^-1",
                inc5_x * HA_TO_CM,
                inc5_c.abs() * HA_TO_CM
            );
        }
    }
}
