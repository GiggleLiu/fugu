//! Gauss-Lobatto Finite-Element Discrete Variable Representation (FE-DVR),
//! relativistic ZORA kinetic operator, exact multipole Poisson kernels,
//! and generalized commutator TRK gauge-consistency checks.

use colmat::{Col, Mat, Scale};

use crate::constants::C_AU;

/// Compute Legendre-Gauss-Lobatto nodes `xi in [-1, 1]`, weights `w`, and
/// spectral derivative matrix `D_{ij} = l'_j(xi_i)` for polynomial order `p`.
pub fn gauss_lobatto(p: usize) -> (Vec<f64>, Vec<f64>, Mat<f64>) {
    let n = p + 1;
    let mut xi = vec![0.0; n];
    xi[0] = -1.0;
    xi[p] = 1.0;

    // Initial Chebyshev-Lobatto guesses refined by Newton on P'_p(x) = 0
    for (i, xi_i) in xi.iter_mut().enumerate().take(p).skip(1) {
        let mut x = -(std::f64::consts::PI * (i as f64) / (p as f64)).cos();
        for _ in 0..40 {
            let (pn, dpn, d2pn) = legendre_p_d1_d2(p, x);
            let _ = pn;
            let dx = dpn / d2pn;
            x -= dx;
            if dx.abs() < 1.0e-15 {
                break;
            }
        }
        *xi_i = x;
    }

    let mut p_vals = vec![0.0; n];
    let mut w = vec![0.0; n];
    for i in 0..n {
        let (pn, _, _) = legendre_p_d1_d2(p, xi[i]);
        p_vals[i] = pn;
        w[i] = 2.0 / ((p * (p + 1)) as f64 * pn * pn);
    }

    let mut d = Mat::<f64>::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            if i != j {
                d[(i, j)] = p_vals[i] / (p_vals[j] * (xi[i] - xi[j]));
            }
        }
    }
    d[(0, 0)] = -0.25 * (p * (p + 1)) as f64;
    d[(p, p)] = 0.25 * (p * (p + 1)) as f64;

    (xi, w, d)
}

fn legendre_p_d1_d2(p: usize, x: f64) -> (f64, f64, f64) {
    let mut p0 = 1.0;
    let mut p1 = x;
    for k in 2..=p {
        let kf = k as f64;
        let pk = ((2.0 * kf - 1.0) * x * p1 - (kf - 1.0) * p0) / kf;
        p0 = p1;
        p1 = pk;
    }
    let pn = if p == 0 { 1.0 } else { p1 };
    let pf = p as f64;
    let denom = 1.0 - x * x;
    let dpn = if denom.abs() < 1.0e-14 {
        let s = if x > 0.0 || p % 2 == 1 { 1.0 } else { -1.0 };
        0.5 * s * pf * (pf + 1.0)
    } else {
        pf * (p0 - x * pn) / denom
    };
    let d2pn =
        if denom.abs() < 1.0e-14 { 1.0 } else { (2.0 * x * dpn - pf * (pf + 1.0) * pn) / denom };
    (pn, dpn, d2pn)
}

/// Graded radial FE-DVR grid with Dirichlet condition at `r = 0` and
/// optional Dirichlet (`right_dirichlet = true`) or free Bloch-Neumann (`false`) boundary at `r_max`.
#[derive(Debug, Clone)]
pub struct FeDvr {
    pub edges: Vec<f64>,
    pub order: usize,
    pub right_dirichlet: bool,
    pub r_max: f64,
    /// Interior grid points `r_i`.
    pub r: Vec<f64>,
    /// Quadrature weights `w_i` at interior nodes.
    pub w: Vec<f64>,
    /// Non-relativistic kinetic energy matrix `T = -1/2 d^2/dr^2` in orthonormal DVR basis.
    pub t_kin: Mat<f64>,
    /// First-derivative matrix `D_r` (anti-Hermitian up to boundary term at `r_max`).
    pub d_r: Mat<f64>,
    /// Boundary surface amplitude `phi_i(r_max)` (`nonzero` only on last node when `!right_dirichlet`).
    pub boundary_amp: f64,
    // Element-local geometry retained for exact ZORA assembly
    elem_maps: Vec<Vec<Option<usize>>>,
    elem_h: Vec<f64>,
    ref_w: Vec<f64>,
    ref_d: Mat<f64>,
}

impl FeDvr {
    /// Construct a graded element partition `[0, r_max]` with fine resolution near the nucleus.
    pub fn graded_edges(
        r_max: f64,
        n_core: usize,
        n_outer: usize,
        h_min: f64,
        r_mid: f64,
        p_exp: f64,
    ) -> Vec<f64> {
        let mut edges = Vec::with_capacity(n_core + n_outer + 2);
        edges.push(0.0);
        let r_m = r_mid.min(r_max * 0.6);
        // Inner core elements: geometric progression from h_min to r_m
        let ratio = (r_m / h_min).powf(1.0 / (n_core as f64));
        for i in 1..=n_core {
            edges.push(h_min * ratio.powi(i as i32));
        }
        // Outer elements: power-graded from r_m to r_max
        for i in 1..=n_outer {
            let t = (i as f64) / (n_outer as f64);
            edges.push(r_m + (r_max - r_m) * t.powf(p_exp));
        }
        edges
    }

    /// Build the FE-DVR radial operators on element boundaries `edges`.
    pub fn new(edges: Vec<f64>, order: usize, right_dirichlet: bool) -> Self {
        let n_el = edges.len() - 1;
        let (xi, ref_w, ref_d) = gauss_lobatto(order);
        let r_max = *edges.last().expect("edges must be non-empty");

        // Total raw nodes: n_el * order + 1. Drop node 0 (r=0 Dirichlet); drop last node if right_dirichlet.
        let total_raw = n_el * order + 1;
        let n_int = if right_dirichlet { total_raw - 2 } else { total_raw - 1 };

        let mut r = vec![0.0; n_int];
        let mut w = vec![0.0; n_int];
        let mut elem_maps = Vec::with_capacity(n_el);
        let mut elem_h = Vec::with_capacity(n_el);

        for e in 0..n_el {
            let a = edges[e];
            let b = edges[e + 1];
            let h = b - a;
            elem_h.push(h);
            let mut map = vec![None; order + 1];
            for k in 0..=order {
                let raw_idx = e * order + k;
                if raw_idx == 0 || (right_dirichlet && raw_idx == total_raw - 1) {
                    continue;
                }
                let idx = raw_idx - 1;
                map[k] = Some(idx);
                r[idx] = 0.5 * ((b - a) * xi[k] + (a + b));
                w[idx] += 0.5 * h * ref_w[k];
            }
            elem_maps.push(map);
        }

        let mut t_kin = Mat::<f64>::zeros(n_int, n_int);
        let mut d_r = Mat::<f64>::zeros(n_int, n_int);
        for (e, map) in elem_maps.iter().enumerate() {
            let jac = 2.0 / elem_h[e];
            let scale_t = 0.5 * jac; // 0.5 * (2/h) * w_k * D_{ka} * D_{kb}
            for a in 0..=order {
                let Some(ia) = map[a] else { continue };
                for b in 0..=order {
                    let Some(ib) = map[b] else { continue };
                    let mut sum_t = 0.0;
                    for k in 0..=order {
                        sum_t += ref_w[k] * ref_d[(k, a)] * ref_d[(k, b)];
                    }
                    let norm = (w[ia] * w[ib]).sqrt();
                    t_kin[(ia, ib)] += scale_t * sum_t / norm;
                    // First derivative <phi_ia | d/dr | phi_ib> = ref_w[a] * ref_d[(a, b)] / sqrt(w[ia]*w[ib])
                    d_r[(ia, ib)] += ref_w[a] * ref_d[(a, b)] / norm;
                }
            }
        }

        let boundary_amp = if right_dirichlet { 0.0 } else { 1.0 / w[n_int - 1].sqrt() };

        Self {
            edges,
            order,
            right_dirichlet,
            r_max,
            r,
            w,
            t_kin,
            d_r,
            boundary_amp,
            elem_maps,
            elem_h,
            ref_w,
            ref_d,
        }
    }

    /// Number of active interior DVR basis functions.
    pub fn n(&self) -> usize {
        self.r.len()
    }

    /// Build the exact relativistic ZORA kinetic-plus-spin-orbit operator for Dirac quantum number
    /// `kappa` (`kappa = -(l+1)` for `j = l + 1/2`, `kappa = +l` for `j = l - 1/2`) and local mass
    /// factor `m_r[i] = 1 / (1 - V_loc(r_i) / (2 c^2))`:
    ///
    /// `T_ZORA(kappa) = 1/2 * (d/dr + kappa/r)^dagger * M(r) * (d/dr + kappa/r)`.
    pub fn build_zora_t(&self, kappa: i32, m_r: &[f64]) -> Mat<f64> {
        let n = self.n();
        let mut t = Mat::<f64>::zeros(n, n);
        let kf = kappa as f64;
        for (e, map) in self.elem_maps.iter().enumerate() {
            let jac = 2.0 / self.elem_h[e];
            let half_h = 0.5 * self.elem_h[e];
            // Precompute element-local operator O_{k, a} = (d/dr + kappa/r) chi_a at node k
            let p1 = self.order + 1;
            let mut o_mat = vec![0.0; p1 * p1];
            let mut w_m = vec![0.0; p1];
            for k in 0..p1 {
                if let Some(ik) = map[k] {
                    w_m[k] = half_h * self.ref_w[k] * m_r[ik];
                    let kr = kf / self.r[ik];
                    for a in 0..p1 {
                        let d_val = jac * self.ref_d[(k, a)];
                        let val = if k == a { d_val + kr } else { d_val };
                        o_mat[k * p1 + a] = val;
                    }
                }
            }
            for a in 0..p1 {
                let Some(ia) = map[a] else { continue };
                for b in 0..p1 {
                    let Some(ib) = map[b] else { continue };
                    let mut acc = 0.0;
                    for k in 0..p1 {
                        if map[k].is_some() {
                            acc += w_m[k] * o_mat[k * p1 + a] * o_mat[k * p1 + b];
                        }
                    }
                    t[(ia, ib)] += 0.5 * acc / (self.w[ia] * self.w[ib]).sqrt();
                }
            }
        }
        t
    }

    /// Build `T_ZORA(kappa)` including the finite-nucleus origin Gauss-Lobatto endpoint term
    /// `0.25 * h_0 * w_0^ref * M(0) * [(1 + kappa) u'(0)]^2` when `V_N(0)` is finite (`m0_origin > 0`).
    pub fn build_zora_t_with_origin(&self, kappa: i32, m_r: &[f64], m0_origin: f64) -> Mat<f64> {
        let mut t = self.build_zora_t(kappa, m_r);
        if m0_origin > 0.0 {
            let pref = 0.25 * self.elem_h[0] * self.ref_w[0] * m0_origin;
            let jac0 = 2.0 / self.elem_h[0];
            let factor = (1 + kappa) as f64 * jac0;
            if factor.abs() > 0.0 {
                let map0 = &self.elem_maps[0];
                let p1 = self.order + 1;
                let mut d_vec = Vec::new();
                for (a, slot) in map0.iter().enumerate().take(p1) {
                    if let Some(ia) = *slot {
                        d_vec.push((ia, factor * self.ref_d[(0, a)] / self.w[ia].sqrt()));
                    }
                }
                for &(ia, da) in &d_vec {
                    for &(ib, db) in &d_vec {
                        t[(ia, ib)] += pref * da * db;
                    }
                }
            }
        }
        t
    }

    /// Extend an `n x n` right-Dirichlet FE-DVR Hamiltonian `h_dir` (built on `self` with
    /// `self.right_dirichlet == true`) onto a larger domain `[0, r_ext]` by appending optional
    /// outer element right-endpoints `extra_edges` (strictly increasing above `self.r_max`) with
    /// either Dirichlet (`right_dirichlet_outer = true`) or free Bloch-Neumann (`false`) boundary
    /// at the outer end `r_ext`.
    ///
    /// Returns `(grid_ext, h_ext, w_boundary, m_boundary)`, where `grid_ext.r[0..n] == self.r`,
    /// `w_boundary` is the Gauss-Lobatto weight at `r_ext` (`0.0` when `right_dirichlet_outer`),
    /// and `m_boundary` is the ZORA mass factor at `r_ext` (`1.0` for `zora_kappa = None`).
    ///
    /// Inside `0..n`, `h_ext` preserves `h_dir` verbatim (retaining nonlocal exchange, Brueckner
    /// self-energy, and core potentials) plus the restored bridge quadrature contribution on the
    /// last inner element when `zora_kappa.is_some()`. On all outer nodes `n..grid_ext.n()`,
    /// `v_diag_outer(r)` supplies the diagonal potential (local + centrifugal for nonrelativistic,
    /// local only for ZORA) and `v_loc_at(interior_idx_opt, r)` supplies the local ZORA potential.
    pub fn extend_hamiltonian_outer(
        &self,
        h_dir: &Mat<f64>,
        extra_edges: &[f64],
        right_dirichlet_outer: bool,
        zora_kappa: Option<i32>,
        v_diag_outer: impl Fn(f64) -> f64,
        v_loc_at: impl Fn(Option<usize>, f64) -> f64,
    ) -> (Self, Mat<f64>, f64, f64) {
        let n = self.n();
        debug_assert!(self.right_dirichlet);
        debug_assert_eq!(h_dir.nrows(), n);
        debug_assert_eq!(h_dir.ncols(), n);

        let mut ext_edges = Vec::with_capacity(self.edges.len() + extra_edges.len());
        ext_edges.extend_from_slice(&self.edges);
        ext_edges.extend_from_slice(extra_edges);
        let grid_ext = Self::new(ext_edges, self.order, right_dirichlet_outer);
        let n_ext = grid_ext.n();

        let mut h_ext = Mat::<f64>::zeros(n_ext, n_ext);
        for col in 0..n {
            for row in 0..n {
                h_ext[(row, col)] = h_dir[(row, col)];
            }
        }

        let p = self.order;
        let p1 = p + 1;
        let e_bridge = self.elem_h.len() - 1;
        let w_b = if right_dirichlet_outer { 0.0 } else { grid_ext.w[n_ext - 1] };

        if let Some(kappa) = zora_kappa {
            let two_c2 = 2.0 * C_AU * C_AU;
            let kf = kappa as f64;
            let m_of =
                |ik: Option<usize>, r: f64| -> f64 { 1.0 / (1.0 - v_loc_at(ik, r) / two_c2) };
            let m_b = m_of(None, grid_ext.r_max);

            // 1) Last inner element (`e_bridge`): interior-interior pairs (`a < p && b < p`)
            // already summed `k < p` inside `h_dir`; add only the restored bridge quadrature point
            // `k = p` (at `r = self.r_max`), and assemble all entries touching the bridge node `n`.
            if n < n_ext {
                let map = &grid_ext.elem_maps[e_bridge];
                let h = grid_ext.elem_h[e_bridge];
                let jac = 2.0 / h;
                let half_h = 0.5 * h;
                let mut o_mat = vec![0.0; p1 * p1];
                let mut w_m = vec![0.0; p1];
                for k in 0..p1 {
                    if let Some(ik) = map[k] {
                        let ik_inner = (ik < n).then_some(ik);
                        let m_k = m_of(ik_inner, grid_ext.r[ik]);
                        w_m[k] = half_h * grid_ext.ref_w[k] * m_k;
                        let kr = kf / grid_ext.r[ik];
                        for a in 0..p1 {
                            let d_val = jac * grid_ext.ref_d[(k, a)];
                            o_mat[k * p1 + a] = if k == a { d_val + kr } else { d_val };
                        }
                    }
                }
                for a in 0..p1 {
                    let Some(ia) = map[a] else { continue };
                    for b in 0..p1 {
                        let Some(ib) = map[b] else { continue };
                        let norm = (grid_ext.w[ia] * grid_ext.w[ib]).sqrt();
                        if ia < n && ib < n {
                            h_ext[(ia, ib)] +=
                                0.5 * w_m[p] * o_mat[p * p1 + a] * o_mat[p * p1 + b] / norm;
                        } else {
                            let mut acc = 0.0;
                            for k in 0..p1 {
                                if map[k].is_some() {
                                    acc += w_m[k] * o_mat[k * p1 + a] * o_mat[k * p1 + b];
                                }
                            }
                            h_ext[(ia, ib)] += 0.5 * acc / norm;
                        }
                    }
                }
            }

            // 2) Outer elements (`e > e_bridge`): every node has index `>= n`.
            for e in (e_bridge + 1)..grid_ext.elem_h.len() {
                let map = &grid_ext.elem_maps[e];
                let h = grid_ext.elem_h[e];
                let jac = 2.0 / h;
                let half_h = 0.5 * h;
                let mut o_mat = vec![0.0; p1 * p1];
                let mut w_m = vec![0.0; p1];
                for k in 0..p1 {
                    if let Some(ik) = map[k] {
                        let m_k = m_of(None, grid_ext.r[ik]);
                        w_m[k] = half_h * grid_ext.ref_w[k] * m_k;
                        let kr = kf / grid_ext.r[ik];
                        for a in 0..p1 {
                            let d_val = jac * grid_ext.ref_d[(k, a)];
                            o_mat[k * p1 + a] = if k == a { d_val + kr } else { d_val };
                        }
                    }
                }
                for a in 0..p1 {
                    let Some(ia) = map[a] else { continue };
                    for b in 0..p1 {
                        let Some(ib) = map[b] else { continue };
                        let mut acc = 0.0;
                        for k in 0..p1 {
                            if map[k].is_some() {
                                acc += w_m[k] * o_mat[k * p1 + a] * o_mat[k * p1 + b];
                            }
                        }
                        h_ext[(ia, ib)] += 0.5 * acc / (grid_ext.w[ia] * grid_ext.w[ib]).sqrt();
                    }
                }
            }

            for i in n..n_ext {
                h_ext[(i, i)] += v_diag_outer(grid_ext.r[i]);
            }
            (grid_ext, h_ext, w_b, m_b)
        } else {
            // Nonrelativistic `t_kin`: interior block `0..n x 0..n` is bit-for-bit identical;
            // copy kinetic entries for any row/col touching `n..n_ext` and add outer diagonal.
            for col in 0..n_ext {
                for row in 0..n_ext {
                    if row >= n || col >= n {
                        h_ext[(row, col)] = grid_ext.t_kin[(row, col)];
                    }
                }
            }
            for i in n..n_ext {
                h_ext[(i, i)] += v_diag_outer(grid_ext.r[i]);
            }
            (grid_ext, h_ext, w_b, 1.0)
        }
    }

    /// Evaluate the exact spectral derivative `u'(r_right^-)` at the right endpoint of element `e`
    /// given DVR coefficients `u_in[i] = sqrt(w_i) * u(r_i)` for `i < m` and endpoint value `u_right = u(r_m)`.
    pub fn elem_right_deriv(&self, e: usize, u_in: &[f64], u_right: f64) -> f64 {
        let p = self.order;
        let jac = 2.0 / self.elem_h[e];
        let map = &self.elem_maps[e];
        let mut acc = 0.0;
        for (k, slot) in map.iter().enumerate() {
            let u_val = if k == p {
                u_right
            } else if let Some(idx) = *slot {
                u_in[idx] / self.w[idx].sqrt()
            } else {
                0.0
            };
            acc += self.ref_d[(p, k)] * u_val;
        }
        jac * acc
    }

    /// Build exact multipole Poisson kernels `G^(k)` (`k = 0..=k_max`) such that for any
    /// radial density `rho_i = psi_a(r_i) * psi_b(r_i)` stored in the DVR basis (i.e. `psi_i`
    /// is the normalized DVR coefficient so `u(r_i) = psi_i / sqrt(w_i)`), the radial Slater
    /// multipole potential `y_k(r_i) / r_i = int r_<^k / r_>^(k+1) u_a(r') u_b(r') dr'` equals
    /// `(G^(k) * (psi_a .* psi_b))_i` directly!
    pub fn build_poisson_kernels(&self, k_max: usize) -> Vec<Mat<f64>> {
        let n = self.n();
        let mut kernels = Vec::with_capacity(k_max + 1);
        for k in 0..=k_max {
            let kf = k as f64;
            // Solve (-d^2/dr^2 + k(k+1)/r^2) y = (2k+1) * rho / r with Dirichlet at r_max,
            // then add homogeneous solution (r / r_max)^k * Q_k / r_max!
            // Here T_kin has factor 1/2, so 2 * T_kin = -d^2/dr^2.
            // If !right_dirichlet, enforce Dirichlet on last node by working on interior 0..n-1
            // and setting boundary value analytically.
            let m_dim = if self.right_dirichlet { n } else { n - 1 };
            let mut a_mat = Mat::<f64>::zeros(m_dim, m_dim);
            for i in 0..m_dim {
                for j in 0..m_dim {
                    a_mat[(i, j)] = 2.0 * self.t_kin[(i, j)];
                }
                let ri = self.r[i];
                a_mat[(i, i)] += kf * (kf + 1.0) / (ri * ri);
            }
            let a_inv = crate::linalg::lu_try_inverse(&a_mat)
                .expect("FE-DVR Poisson operator must be invertible");

            let mut gk = Mat::<f64>::zeros(n, n);
            let scale = 2.0 * kf + 1.0;
            for i in 0..n {
                let ri = self.r[i];
                let sw_i = self.w[i].sqrt();
                let ri_rmax_k = (ri / self.r_max).powi(k as i32);
                for j in 0..n {
                    let rj = self.r[j];
                    let sw_j = self.w[j].sqrt();
                    let rj_rmax_k = (rj / self.r_max).powi(k as i32);
                    // Homogeneous boundary piece: (r_i^k r_j^k) / r_max^(2k+1)
                    let hom = (ri_rmax_k * rj_rmax_k) / self.r_max;
                    let part = if i < m_dim && j < m_dim {
                        scale * a_inv[(i, j)] / (ri * sw_i * rj * sw_j)
                    } else {
                        0.0
                    };
                    gk[(i, j)] = part + hom;
                }
            }
            kernels.push(gk);
        }
        kernels
    }

    /// Verified symmetric eigensolver returning ascending `(eigenvalues, eigenvectors)`.
    ///
    /// Guards against rare symmetric eigensolver eigenvector orthogonality loss
    /// on stiff high-order FE-DVR matrices (where `max_eig ~ 10^8 Ha`)
    /// by checking per-vector residuals `||H u_k - E_k u_k||_2` and orthogonality `U^T U - I`,
    /// repairing any degraded eigenpair via safeguarded shifted inverse iteration, two-pass
    /// modified Gram-Schmidt reorthogonalization, and subspace Rayleigh-Ritz projection.
    pub fn checked_symmetric_eigen(h: &Mat<f64>) -> (Vec<f64>, Mat<f64>) {
        let n = h.nrows();
        let hs = crate::linalg::symmetrize(h);
        let (mut vals, mut vecs) = crate::linalg::symmetric_eigen_presym(&hs);

        // Check per-pair residuals via a single blocked GEMM `H * U` and column orthogonality `U^T U`
        let hv = crate::linalg::matmul(&hs, &vecs);
        let mut bad: Vec<usize> = Vec::new();
        for (k, &ek) in vals.iter().enumerate() {
            let mut res2 = 0.0_f64;
            for i in 0..n {
                let d = hv[(i, k)] - ek * vecs[(i, k)];
                res2 += d * d;
            }
            let res = res2.sqrt();
            let tol = 1.0e-7 * (ek.abs() + 1.0);
            if !res.is_finite() || res > tol {
                bad.push(k);
            }
        }
        if bad.is_empty() {
            // Check orthogonality drift across all eigenvectors
            let gram = crate::linalg::matmul_tr_a(&vecs, &vecs);
            for k in 0..n {
                let mut max_off = (gram[(k, k)] - 1.0).abs();
                for j in 0..n {
                    if j != k {
                        max_off = max_off.max(gram[(k, j)].abs());
                    }
                }
                if max_off > 1.0e-7 {
                    bad.push(k);
                }
            }
        }

        if !bad.is_empty() {
            let mut is_bad = vec![false; n];
            for &k in &bad {
                is_bad[k] = true;
            }
            let good_cols: Vec<usize> = (0..n).filter(|&i| !is_bad[i]).collect();

            let mut refined_cols: Vec<Col<f64>> = Vec::with_capacity(bad.len());
            for (bi, &k) in bad.iter().enumerate() {
                let ek = vals[k];
                let mut w = vecs.col(k).to_owned();
                let init_res = (crate::linalg::matvec(&hs, &w) - Scale(ek) * &w).norm_l2();
                // Build a clean starting vector orthogonal to all good & previously refined columns
                if !init_res.is_finite() || init_res > 1.0e-2 * (ek.abs() + 1.0) {
                    w = Col::from_fn(n, |i| {
                        let phase = ((i + 1) * (k + 3) + bi * 17) as f64;
                        (phase * 0.713_19).sin() + 0.37 * (phase * 1.319_7).cos()
                    });
                }
                for _pass in 0..2 {
                    for &g in &good_cols {
                        let ug = vecs.col(g);
                        let dot = crate::linalg::dot(ug, w.as_ref());
                        w -= Scale(dot) * ug;
                    }
                    for prev in &refined_cols {
                        let dot = crate::linalg::dot(prev.as_ref(), w.as_ref());
                        w -= Scale(dot) * prev;
                    }
                }
                let wn = w.norm_l2();
                if wn > 1.0e-14 {
                    w /= Scale(wn);
                }

                // Safeguarded shifted inverse iteration around nominal eigenvalue ek
                let mut shift = ek - 1.0e-7 * (ek.abs() + 1.0);
                let mut h_sh = hs.clone();
                for i in 0..n {
                    h_sh[(i, i)] -= shift;
                }
                let mut lu = crate::linalg::LuFactor::new(&h_sh);
                let mut best_w = w.clone();
                let hs_best_w = crate::linalg::matvec(&hs, &best_w);
                let mut best_mu = crate::linalg::dot(best_w.as_ref(), hs_best_w.as_ref());
                let mut best_res = (&hs_best_w - Scale(best_mu) * &best_w).norm_l2();

                for step in 0..10 {
                    if let Some(mut sol) = lu.solve_vec(&w) {
                        for _pass in 0..2 {
                            for &g in &good_cols {
                                let ug = vecs.col(g);
                                let dot = crate::linalg::dot(ug, sol.as_ref());
                                sol -= Scale(dot) * ug;
                            }
                            for prev in &refined_cols {
                                let dot = crate::linalg::dot(prev.as_ref(), sol.as_ref());
                                sol -= Scale(dot) * prev;
                            }
                        }
                        let nm = sol.norm_l2();
                        if nm > 1.0e-14 && nm.is_finite() {
                            w = crate::linalg::scale_col(&sol, 1.0 / nm);
                            let hs_w = crate::linalg::matvec(&hs, &w);
                            let mu = crate::linalg::dot(w.as_ref(), hs_w.as_ref());
                            let res = (&hs_w - Scale(mu) * &w).norm_l2();
                            if res < best_res {
                                best_res = res;
                                best_mu = mu;
                                best_w = w.clone();
                            }
                            if best_res <= 1.0e-11 * (best_mu.abs() + 1.0) {
                                break;
                            }
                            if step == 3 {
                                shift = best_mu - 1.0e-10 * (best_mu.abs() + 1.0);
                                h_sh = hs.clone();
                                for i in 0..n {
                                    h_sh[(i, i)] -= shift;
                                }
                                lu = crate::linalg::LuFactor::new(&h_sh);
                            }
                        } else {
                            break;
                        }
                    } else {
                        break;
                    }
                }
                refined_cols.push(best_w);
            }

            // Rayleigh-Ritz diagonalization inside the refined subspace for exact mutual orthogonality
            let m_bad = bad.len();
            let mut q_mat = Mat::<f64>::zeros(n, m_bad);
            for (c, col_v) in refined_cols.into_iter().enumerate() {
                q_mat.col_mut(c).copy_from(&col_v);
            }
            if m_bad == 1 {
                let k = bad[0];
                let u = q_mat.col(0).to_owned();
                let hs_u = crate::linalg::matvec(&hs, &u);
                vals[k] = crate::linalg::dot(u.as_ref(), hs_u.as_ref());
                vecs.col_mut(k).copy_from(&u);
            } else {
                let h_q = crate::linalg::matmul(&hs, &q_mat);
                let h_sub = crate::linalg::matmul_tr_a(&q_mat, &h_q);
                let (sub_vals, sub_vecs) = crate::linalg::symmetric_eigen(&h_sub);
                let q_rot = crate::linalg::matmul(&q_mat, &sub_vecs);
                for (c, &k) in bad.iter().enumerate() {
                    vals[k] = sub_vals[c];
                    vecs.col_mut(k).copy_from(q_rot.col(c));
                }
            }

            // Re-sort ascending by eigenvalue
            let mut order2: Vec<usize> = (0..n).collect();
            order2.sort_by(|&a, &b| vals[a].total_cmp(&vals[b]));
            let mut vals_sorted = Vec::with_capacity(n);
            let mut vecs_sorted = Mat::<f64>::zeros(n, n);
            for (new_c, &old_c) in order2.iter().enumerate() {
                vals_sorted.push(vals[old_c]);
                vecs_sorted.col_mut(new_c).copy_from(vecs.col(old_c));
            }
            return (vals_sorted, vecs_sorted);
        }

        (vals, vecs)
    }

    /// Evaluate the exact generalized Thomas-Reiche-Kuhn and velocity-length commutator identities
    /// for two channel Hamiltonians `H1` (`l1`) and `H2` (`l2`):
    ///
    /// `sum_m (E_m - E_0) |<m | r | 0>|^2 == <0 | r (H2 r - r H1) | 0>`
    /// and `<m | H2 r - r H1 | 0> == (E_m - E_0) <m | r | 0>`.
    pub fn check_commutator_gauge(&self, h1: &Mat<f64>, h2: &Mat<f64>) -> (f64, f64) {
        let n = self.n();
        let (evals1, evecs1) = Self::checked_symmetric_eigen(h1);
        let (evals2, evecs2) = Self::checked_symmetric_eigen(h2);
        let e0 = evals1[0];
        let psi0 = evecs1.col(0).to_owned();

        // Vector r * psi0
        let mut r_psi0 = psi0.clone();
        for i in 0..n {
            r_psi0[i] *= self.r[i];
        }
        // Generalized velocity-length check: <m | H2 r - r H1 | 0> == (E_m - E_0) <m | r | 0>
        let h2_r_psi0 = crate::linalg::matvec(h2, &r_psi0);
        let mut r_h1_psi0 = crate::linalg::matvec(h1, &psi0);
        for i in 0..n {
            r_h1_psi0[i] *= self.r[i];
        }
        let comm_psi0 = h2_r_psi0 - r_h1_psi0;

        let mut max_gauge_err = 0.0f64;
        let mut sum_osc = 0.0;
        for (m, &em) in evals2.iter().enumerate() {
            let psim = evecs2.col(m);
            let d_len = crate::linalg::dot(psim, r_psi0.as_ref());
            let d_vel = crate::linalg::dot(psim, comm_psi0.as_ref());
            sum_osc += (em - e0) * d_len * d_len;
            if d_len.abs() > 1.0e-3 && (em - e0).abs() > 1.0e-5 {
                let err = (d_vel - (em - e0) * d_len).abs() / ((em - e0) * d_len).abs();
                max_gauge_err = max_gauge_err.max(err);
            }
        }
        // Exact generalized TRK right-hand side: <0 | r (H2 r - r H1) | 0>
        let rhs_trk = crate::linalg::dot(r_psi0.as_ref(), comm_psi0.as_ref());
        let trk_err = (sum_osc - rhs_trk).abs() / rhs_trk.abs().max(1.0);
        (max_gauge_err, trk_err)
    }

    /// Relativistic ZORA mass factor `M(r) = 1 / (1 - V_loc(r) / (2 c^2))`.
    pub fn zora_mass_factor(v_loc: &[f64]) -> Vec<f64> {
        let two_c2 = 2.0 * C_AU * C_AU;
        v_loc.iter().map(|&v| 1.0 / (1.0 - v / two_c2)).collect()
    }
}
