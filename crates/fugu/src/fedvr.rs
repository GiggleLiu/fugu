//! Gauss-Lobatto Finite-Element Discrete Variable Representation (FE-DVR),
//! relativistic ZORA kinetic operator, exact multipole Poisson kernels,
//! and generalized commutator TRK gauge-consistency checks.

use nalgebra::{DMatrix, DVector};

use crate::constants::C_AU;

/// Compute Legendre-Gauss-Lobatto nodes `xi in [-1, 1]`, weights `w`, and
/// spectral derivative matrix `D_{ij} = l'_j(xi_i)` for polynomial order `p`.
pub fn gauss_lobatto(p: usize) -> (Vec<f64>, Vec<f64>, DMatrix<f64>) {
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

    let mut d = DMatrix::<f64>::zeros(n, n);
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
    pub t_kin: DMatrix<f64>,
    /// First-derivative matrix `D_r` (anti-Hermitian up to boundary term at `r_max`).
    pub d_r: DMatrix<f64>,
    /// Boundary surface amplitude `phi_i(r_max)` (`nonzero` only on last node when `!right_dirichlet`).
    pub boundary_amp: f64,
    // Element-local geometry retained for exact ZORA assembly
    elem_maps: Vec<Vec<Option<usize>>>,
    elem_h: Vec<f64>,
    ref_w: Vec<f64>,
    ref_d: DMatrix<f64>,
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

        let mut t_kin = DMatrix::<f64>::zeros(n_int, n_int);
        let mut d_r = DMatrix::<f64>::zeros(n_int, n_int);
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
    pub fn build_zora_t(&self, kappa: i32, m_r: &[f64]) -> DMatrix<f64> {
        let n = self.n();
        let mut t = DMatrix::<f64>::zeros(n, n);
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
    pub fn build_zora_t_with_origin(
        &self,
        kappa: i32,
        m_r: &[f64],
        m0_origin: f64,
    ) -> DMatrix<f64> {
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
    pub fn build_poisson_kernels(&self, k_max: usize) -> Vec<DMatrix<f64>> {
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
            let mut a_mat = DMatrix::<f64>::zeros(m_dim, m_dim);
            for i in 0..m_dim {
                for j in 0..m_dim {
                    a_mat[(i, j)] = 2.0 * self.t_kin[(i, j)];
                }
                let ri = self.r[i];
                a_mat[(i, i)] += kf * (kf + 1.0) / (ri * ri);
            }
            let a_inv = a_mat.try_inverse().expect("FE-DVR Poisson operator must be invertible");

            let mut gk = DMatrix::<f64>::zeros(n, n);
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
    /// Guards against rare `nalgebra::SymmetricEigen` implicit tridiagonal-QR eigenvector
    /// orthogonality loss on stiff high-order FE-DVR matrices (where `max_eig ~ 10^8 Ha`)
    /// by checking per-vector residuals `||H u_k - E_k u_k||_2` and orthogonality `U^T U - I`,
    /// repairing any degraded eigenpair via safeguarded shifted inverse iteration, two-pass
    /// modified Gram-Schmidt reorthogonalization, and subspace Rayleigh-Ritz projection.
    pub fn checked_symmetric_eigen(h: &DMatrix<f64>) -> (Vec<f64>, DMatrix<f64>) {
        let n = h.nrows();
        let mut hs = DMatrix::<f64>::zeros(n, n);
        for i in 0..n {
            for j in 0..=i {
                let v = 0.5 * (h[(i, j)] + h[(j, i)]);
                hs[(i, j)] = v;
                hs[(j, i)] = v;
            }
        }
        let eig = hs.clone().symmetric_eigen();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| eig.eigenvalues[a].total_cmp(&eig.eigenvalues[b]));
        let mut vals: Vec<f64> = Vec::with_capacity(n);
        let mut vecs = DMatrix::<f64>::zeros(n, n);
        for (new_c, &old_c) in order.iter().enumerate() {
            vals.push(eig.eigenvalues[old_c]);
            vecs.set_column(new_c, &eig.eigenvectors.column(old_c));
        }

        // Check per-pair residuals and column orthogonality
        let mut bad: Vec<usize> = Vec::new();
        for (k, &ek) in vals.iter().enumerate() {
            let uk = vecs.column(k).into_owned();
            let res = (&hs * &uk - &uk * ek).norm();
            let tol = 1.0e-7 * (ek.abs() + 1.0);
            if !res.is_finite() || res > tol {
                bad.push(k);
            }
        }
        if bad.is_empty() {
            // Quick check for orthogonality drift on low-lying vectors against all columns
            let gram = vecs.transpose() * &vecs;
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

            let mut refined_cols: Vec<DVector<f64>> = Vec::with_capacity(bad.len());
            for (bi, &k) in bad.iter().enumerate() {
                let ek = vals[k];
                let mut w = vecs.column(k).into_owned();
                let init_res = (&hs * &w - &w * ek).norm();
                // Build a clean starting vector orthogonal to all good & previously refined columns
                if !init_res.is_finite() || init_res > 1.0e-2 * (ek.abs() + 1.0) {
                    w = DVector::from_fn(n, |i, _| {
                        let phase = ((i + 1) * (k + 3) + bi * 17) as f64;
                        (phase * 0.713_19).sin() + 0.37 * (phase * 1.319_7).cos()
                    });
                }
                for _pass in 0..2 {
                    for &g in &good_cols {
                        let ug = vecs.column(g);
                        let dot = ug.dot(&w);
                        w -= ug * dot;
                    }
                    for prev in &refined_cols {
                        let dot = prev.dot(&w);
                        w -= prev * dot;
                    }
                }
                let wn = w.norm();
                if wn > 1.0e-14 {
                    w /= wn;
                }

                // Safeguarded shifted inverse iteration around nominal eigenvalue ek
                let mut shift = ek - 1.0e-7 * (ek.abs() + 1.0);
                let mut h_sh = hs.clone();
                for i in 0..n {
                    h_sh[(i, i)] -= shift;
                }
                let mut lu = h_sh.lu();
                let mut best_w = w.clone();
                let mut best_mu = best_w.dot(&(&hs * &best_w));
                let mut best_res = (&hs * &best_w - &best_w * best_mu).norm();

                for step in 0..10 {
                    if let Some(mut sol) = lu.solve(&w) {
                        for _pass in 0..2 {
                            for &g in &good_cols {
                                let ug = vecs.column(g);
                                let dot = ug.dot(&sol);
                                sol -= ug * dot;
                            }
                            for prev in &refined_cols {
                                let dot = prev.dot(&sol);
                                sol -= prev * dot;
                            }
                        }
                        let nm = sol.norm();
                        if nm > 1.0e-14 && nm.is_finite() {
                            w = sol / nm;
                            let mu = w.dot(&(&hs * &w));
                            let res = (&hs * &w - &w * mu).norm();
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
                                lu = h_sh.lu();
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
            let mut q_mat = DMatrix::<f64>::zeros(n, m_bad);
            for (c, col_v) in refined_cols.into_iter().enumerate() {
                q_mat.set_column(c, &col_v);
            }
            if m_bad == 1 {
                let k = bad[0];
                let u = q_mat.column(0).into_owned();
                vals[k] = u.dot(&(&hs * &u));
                vecs.set_column(k, &u);
            } else {
                let h_sub = q_mat.transpose() * (&hs * &q_mat);
                let sub_eig = h_sub.symmetric_eigen();
                let q_rot = &q_mat * sub_eig.eigenvectors;
                for (c, &k) in bad.iter().enumerate() {
                    vals[k] = sub_eig.eigenvalues[c];
                    vecs.set_column(k, &q_rot.column(c));
                }
            }

            // Re-sort ascending by eigenvalue
            let mut order2: Vec<usize> = (0..n).collect();
            order2.sort_by(|&a, &b| vals[a].total_cmp(&vals[b]));
            let mut vals_sorted = Vec::with_capacity(n);
            let mut vecs_sorted = DMatrix::<f64>::zeros(n, n);
            for (new_c, &old_c) in order2.iter().enumerate() {
                vals_sorted.push(vals[old_c]);
                vecs_sorted.set_column(new_c, &vecs.column(old_c));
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
    pub fn check_commutator_gauge(&self, h1: &DMatrix<f64>, h2: &DMatrix<f64>) -> (f64, f64) {
        let n = self.n();
        let (evals1, evecs1) = Self::checked_symmetric_eigen(h1);
        let (evals2, evecs2) = Self::checked_symmetric_eigen(h2);
        let e0 = evals1[0];
        let psi0 = evecs1.column(0).into_owned();

        // Vector r * psi0
        let mut r_psi0 = psi0.clone();
        for i in 0..n {
            r_psi0[i] *= self.r[i];
        }
        // Generalized velocity-length check: <m | H2 r - r H1 | 0> == (E_m - E_0) <m | r | 0>
        let h2_r_psi0 = h2 * &r_psi0;
        let mut r_h1_psi0 = h1 * &psi0;
        for i in 0..n {
            r_h1_psi0[i] *= self.r[i];
        }
        let comm_psi0 = h2_r_psi0 - r_h1_psi0;

        let mut max_gauge_err = 0.0f64;
        let mut sum_osc = 0.0;
        for (m, &em) in evals2.iter().enumerate() {
            let psim = evecs2.column(m);
            let d_len = psim.dot(&r_psi0);
            let d_vel = psim.dot(&comm_psi0);
            sum_osc += (em - e0) * d_len * d_len;
            if d_len.abs() > 1.0e-3 && (em - e0).abs() > 1.0e-5 {
                let err = (d_vel - (em - e0) * d_len).abs() / ((em - e0) * d_len).abs();
                max_gauge_err = max_gauge_err.max(err);
            }
        }
        // Exact generalized TRK right-hand side: <0 | r (H2 r - r H1) | 0>
        let rhs_trk = r_psi0.dot(&comm_psi0);
        let trk_err = (sum_osc - rhs_trk).abs() / rhs_trk.abs().max(1.0);
        (max_gauge_err, trk_err)
    }

    /// Relativistic ZORA mass factor `M(r) = 1 / (1 - V_loc(r) / (2 c^2))`.
    pub fn zora_mass_factor(v_loc: &[f64]) -> Vec<f64> {
        let two_c2 = 2.0 * C_AU * C_AU;
        v_loc.iter().map(|&v| 1.0 / (1.0 - v / two_c2)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core_df::{build_fock_exchange, solve_frozen_core_rel_hf};

    #[test]
    fn stiff_p9_rb_zora_df_trk_and_gauge_identities_hold() {
        // Regression test for nalgebra symmetric_eigen orthogonality loss at p = 9 (max_eig ~ 5e7 Ha)
        let edges = FeDvr::graded_edges(55.0, 12, 10, 0.003, 6.0, 1.35);
        let grid = FeDvr::new(edges, 9, true);
        let g_k = grid.build_poisson_kernels(4);
        let (v_dir, orbs) = solve_frozen_core_rel_hf(37, &grid, &g_k);
        let n = grid.n();
        let v_loc: Vec<f64> =
            grid.r.iter().enumerate().map(|(i, &r)| -37.0 / r + v_dir[i]).collect();
        let m_r = FeDvr::zora_mass_factor(&v_loc);
        let mut h_s = grid.build_zora_t(-1, &m_r);
        let mut h_p = grid.build_zora_t(-2, &m_r);
        for i in 0..n {
            h_s[(i, i)] += v_loc[i];
            h_p[(i, i)] += v_loc[i];
        }
        h_s += build_fock_exchange(0, 0.5, &orbs, &g_k);
        h_p += build_fock_exchange(1, 1.5, &orbs, &g_k);
        let (gauge_err, trk_err) = grid.check_commutator_gauge(&h_s, &h_p);
        assert!(gauge_err < 1.0e-10, "p=9 gauge error too large: {gauge_err:.3e}");
        assert!(trk_err < 1.0e-12, "p=9 TRK error too large: {trk_err:.3e}");
    }
}
