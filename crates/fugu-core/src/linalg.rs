//! Dense linear algebra helpers built directly on `colmat::Mat<f64>` and `colmat::Col<f64>`.
//!
//! All calls pass `Par::Seq` so dense kernels never oversubscribe `fugu`'s outer `rayon`
//! task parallelism while using `colmat`'s blocked SIMD, Apple SME, and x86 AVX2/AVX-512
//! microkernels.

use colmat::linalg::matmul::triangular::{self, BlockStructure};
use colmat::linalg::solvers::{DenseSolveCore, Llt, PartialPivLu, SelfAdjointEigen, Solve};
use colmat::linalg::triangular_solve::solve_lower_triangular_in_place;
use colmat::{c64, Accum, Col, ColRef, Mat, MatMut, MatRef, Par, Scale, Side};

/// Construct a `Mat<f64>` from a compact column-major slice of length `nrows * ncols`.
#[inline]
pub fn mat_from_col_slice(nrows: usize, ncols: usize, slice: &[f64]) -> Mat<f64> {
    if nrows == 0 || ncols == 0 {
        return Mat::zeros(nrows, ncols);
    }
    MatRef::from_column_major_slice(slice, nrows, ncols).to_owned()
}

/// Pack a `Mat<f64>` into a compact column-major `Vec<f64>` (stripping any SIMD column stride padding).
#[inline]
pub fn mat_to_col_vec(a: &Mat<f64>) -> Vec<f64> {
    let (nr, nc) = (a.nrows(), a.ncols());
    let mut out = Vec::with_capacity(nr * nc);
    for col in 0..nc {
        out.extend_from_slice(mat_col_as_slice(a, col));
    }
    out
}

/// Construct a `Col<f64>` from a slice.
#[inline]
pub fn col_from_slice(slice: &[f64]) -> Col<f64> {
    ColRef::from_slice(slice).to_owned()
}

/// Contiguous slice view of a `Col<f64>`.
#[inline]
pub fn col_as_slice(v: &Col<f64>) -> &[f64] {
    v.try_as_col_major().expect("Col is column-major").as_slice()
}

/// Contiguous slice view of column `col` of a `Mat<f64>`.
#[inline]
pub fn mat_col_as_slice(a: &Mat<f64>, col: usize) -> &[f64] {
    a.col(col).try_as_col_major().expect("Mat column is contiguous").as_slice()
}

/// Contiguous mutable slice view of column `col` of a `Mat<f64>`.
#[inline]
pub fn mat_col_as_slice_mut(a: &mut Mat<f64>, col: usize) -> &mut [f64] {
    a.col_mut(col).try_as_col_major_mut().expect("Mat column is contiguous").as_slice_mut()
}

/// Euclidean inner product `a^T b` of two column views.
#[inline]
pub fn dot(a: ColRef<'_, f64>, b: ColRef<'_, f64>) -> f64 {
    a.transpose() * b
}

/// Scale a column vector `s * v`.
#[inline]
pub fn scale_col(v: &Col<f64>, s: f64) -> Col<f64> {
    Scale(s) * v
}

/// Frobenius inner product `sum_{i,j} a[(i, j)] * b[(i, j)]` over contiguous columns.
#[inline]
pub fn frobenius_dot(a: &Mat<f64>, b: &Mat<f64>) -> f64 {
    let mut sum = 0.0;
    for col in 0..a.ncols() {
        let sa = mat_col_as_slice(a, col);
        let sb = mat_col_as_slice(b, col);
        sum += sa.iter().zip(sb.iter()).map(|(&x, &y)| x * y).sum::<f64>();
    }
    sum
}

/// In-place scaled matrix accumulation `dst += alpha * src`.
#[inline]
pub fn axpy_mat(dst: &mut Mat<f64>, alpha: f64, src: &Mat<f64>) {
    for col in 0..dst.ncols() {
        let ds = mat_col_as_slice_mut(dst, col);
        let ss = mat_col_as_slice(src, col);
        for (d, &s) in ds.iter_mut().zip(ss.iter()) {
            *d += alpha * s;
        }
    }
}

/// Real parts of eigenvalues of a general (non-symmetric) real square matrix.
/// Real parts of the eigenvalues of a general square matrix (used by non-Hermitian CC/IP oracles).
pub fn nonsymmetric_eigenvalues_re(a: &Mat<f64>) -> Vec<f64> {
    if a.nrows() == 0 {
        return Vec::new();
    }
    a.as_ref()
        .eigenvalues(Par::Seq)
        .expect("colmat general eigenvalues failed")
        .into_iter()
        .map(|z| z.re)
        .collect()
}

/// Dense matrix product `C = A * B`.
#[inline]
pub fn matmul(a: &Mat<f64>, b: &Mat<f64>) -> Mat<f64> {
    let (m, n) = (a.nrows(), b.ncols());
    let mut c = Mat::<f64>::zeros(m, n);
    if m == 0 || n == 0 || a.ncols() == 0 {
        return c;
    }
    colmat::linalg::matmul::matmul(
        c.as_mut(),
        Accum::Replace,
        a.as_ref(),
        b.as_ref(),
        1.0,
        Par::Seq,
    );
    c
}

/// Dense matrix product `C = A^T * B`.
#[inline]
pub fn matmul_tr_a(a: &Mat<f64>, b: &Mat<f64>) -> Mat<f64> {
    let (m, n) = (a.ncols(), b.ncols());
    let mut c = Mat::<f64>::zeros(m, n);
    if m == 0 || n == 0 || a.nrows() == 0 {
        return c;
    }
    colmat::linalg::matmul::matmul(
        c.as_mut(),
        Accum::Replace,
        a.as_ref().transpose(),
        b.as_ref(),
        1.0,
        Par::Seq,
    );
    c
}

/// Dense matrix product `C = A * B^T`.
#[inline]
pub fn matmul_tr_b(a: &Mat<f64>, b: &Mat<f64>) -> Mat<f64> {
    let (m, n) = (a.nrows(), b.nrows());
    let mut c = Mat::<f64>::zeros(m, n);
    if m == 0 || n == 0 || a.ncols() == 0 {
        return c;
    }
    colmat::linalg::matmul::matmul(
        c.as_mut(),
        Accum::Replace,
        a.as_ref(),
        b.as_ref().transpose(),
        1.0,
        Par::Seq,
    );
    c
}

/// Accumulate `dst += alpha * A * B`.
#[inline]
pub fn matmul_add(dst: &mut Mat<f64>, alpha: f64, a: &Mat<f64>, b: &Mat<f64>) {
    if dst.nrows() == 0 || dst.ncols() == 0 || a.ncols() == 0 {
        return;
    }
    colmat::linalg::matmul::matmul(
        dst.as_mut(),
        Accum::Add,
        a.as_ref(),
        b.as_ref(),
        alpha,
        Par::Seq,
    );
}

/// Accumulate `dst += alpha * A^T * B`.
#[inline]
pub fn matmul_tr_a_add(dst: &mut Mat<f64>, alpha: f64, a: &Mat<f64>, b: &Mat<f64>) {
    if dst.nrows() == 0 || dst.ncols() == 0 || a.nrows() == 0 {
        return;
    }
    colmat::linalg::matmul::matmul(
        dst.as_mut(),
        Accum::Add,
        a.as_ref().transpose(),
        b.as_ref(),
        alpha,
        Par::Seq,
    );
}

/// Accumulate `dst += alpha * A * B^T`.
#[inline]
pub fn matmul_tr_b_add(dst: &mut Mat<f64>, alpha: f64, a: &Mat<f64>, b: &Mat<f64>) {
    if dst.nrows() == 0 || dst.ncols() == 0 || a.ncols() == 0 {
        return;
    }
    colmat::linalg::matmul::matmul(
        dst.as_mut(),
        Accum::Add,
        a.as_ref(),
        b.as_ref().transpose(),
        alpha,
        Par::Seq,
    );
}

/// Compute `A * B` directly into a preallocated compact column-major slice `dst` of length
/// `a.nrows() * b.ncols()` (zero heap allocation).
#[inline]
pub fn matmul_into_slice(dst: &mut [f64], a: &Mat<f64>, b: &Mat<f64>) {
    let (m, n) = (a.nrows(), b.ncols());
    if m == 0 || n == 0 || a.ncols() == 0 {
        dst[..m * n].fill(0.0);
        return;
    }
    let dst_view = MatMut::from_column_major_slice_mut(&mut dst[..m * n], m, n);
    colmat::linalg::matmul::matmul(dst_view, Accum::Replace, a.as_ref(), b.as_ref(), 1.0, Par::Seq);
}

/// Accumulate into column subslice `dst[:, col_start..col_start + b_cols] += alpha * A * B`
/// where `B` is a compact column-major slice of shape `b_rows x b_cols` (zero heap allocation).
#[inline]
pub fn matmul_mat_slice_subcols_add(
    dst: &mut Mat<f64>,
    col_start: usize,
    alpha: f64,
    a: &Mat<f64>,
    b_slice: &[f64],
    b_rows: usize,
    b_cols: usize,
) {
    if a.nrows() == 0 || b_cols == 0 || b_rows == 0 {
        return;
    }
    colmat::linalg::matmul::matmul(
        dst.as_mut().subcols_mut(col_start, b_cols),
        Accum::Add,
        a.as_ref(),
        MatRef::from_column_major_slice(b_slice, b_rows, b_cols),
        alpha,
        Par::Seq,
    );
}

/// Compute `A * B` directly into a compact unpadded column-major `Vec<f64>` of length `a.nrows() * b.ncols()`.
#[inline]
pub fn matmul_to_flat_col_major(a: &Mat<f64>, b: &Mat<f64>) -> Vec<f64> {
    let (m, n) = (a.nrows(), b.ncols());
    let mut buf = vec![0.0_f64; m * n];
    if m == 0 || n == 0 || a.ncols() == 0 {
        return buf;
    }
    let dst = MatMut::from_column_major_slice_mut(&mut buf, m, n);
    colmat::linalg::matmul::matmul(dst, Accum::Replace, a.as_ref(), b.as_ref(), 1.0, Par::Seq);
    buf
}

/// Accumulate `dst^T += alpha * A * B` (equivalently `dst += alpha * (A * B)^T`)
/// where `B` is a compact column-major slice of shape `b_rows x b_cols`.
#[inline]
pub fn matmul_slice_into_tr_add(
    dst: &mut Mat<f64>,
    alpha: f64,
    a: &Mat<f64>,
    b_slice: &[f64],
    b_rows: usize,
    b_cols: usize,
) {
    if a.nrows() == 0 || b_cols == 0 || b_rows == 0 {
        return;
    }
    colmat::linalg::matmul::matmul(
        dst.as_mut().transpose_mut(),
        Accum::Add,
        a.as_ref(),
        MatRef::from_column_major_slice(b_slice, b_rows, b_cols),
        alpha,
        Par::Seq,
    );
}

/// Accumulate `dst += alpha * A^T * B` where `A` and `B` are compact column-major slices
/// of shape `rows x cols_a` and `rows x cols_b`.
#[inline]
pub fn matmul_flat_tr_a_add(
    dst: &mut Mat<f64>,
    alpha: f64,
    a_slice: &[f64],
    b_slice: &[f64],
    rows: usize,
    cols_a: usize,
    cols_b: usize,
) {
    if rows == 0 || cols_a == 0 || cols_b == 0 {
        return;
    }
    colmat::linalg::matmul::matmul(
        dst.as_mut(),
        Accum::Add,
        MatRef::from_column_major_slice(a_slice, rows, cols_a).transpose(),
        MatRef::from_column_major_slice(b_slice, rows, cols_b),
        alpha,
        Par::Seq,
    );
}

/// Matrix-vector product `y = A * x`.
#[inline]
pub fn matvec(a: &Mat<f64>, x: &Col<f64>) -> Col<f64> {
    if a.nrows() == 0 || a.ncols() == 0 {
        return Col::zeros(a.nrows());
    }
    a * x
}

/// Matrix-transpose-vector product `y = A^T * x`.
#[inline]
pub fn matvec_tr(a: &Mat<f64>, x: &Col<f64>) -> Col<f64> {
    if a.nrows() == 0 || a.ncols() == 0 {
        return Col::zeros(a.ncols());
    }
    a.transpose() * x
}

/// Symmetric congruence `A = L * H * L^T` where `L` is lower triangular and `H` is symmetric.
///
/// Exploits both triangular operands and writes only the lower triangle of `A`, then mirrors
/// to the upper triangle so `A` is bit-for-bit symmetric.
pub fn sym_congruence_lower(l_lower: &Mat<f64>, h_sym: &Mat<f64>) -> Mat<f64> {
    let n = l_lower.nrows();
    if n == 0 {
        return Mat::zeros(0, 0);
    }
    let mut tmp = Mat::<f64>::zeros(n, n);
    triangular::matmul(
        tmp.as_mut(),
        BlockStructure::Rectangular,
        Accum::Replace,
        l_lower.as_ref(),
        BlockStructure::TriangularLower,
        h_sym.as_ref(),
        BlockStructure::Rectangular,
        1.0,
        Par::Seq,
    );
    let mut out = Mat::<f64>::zeros(n, n);
    triangular::matmul(
        out.as_mut(),
        BlockStructure::TriangularLower,
        Accum::Replace,
        tmp.as_ref(),
        BlockStructure::Rectangular,
        l_lower.as_ref().transpose(),
        BlockStructure::TriangularUpper,
        1.0,
        Par::Seq,
    );
    for col in 0..n {
        for row in (col + 1)..n {
            out[(col, row)] = out[(row, col)];
        }
    }
    out
}

/// Multiply `C = L^T * B` where `L` is lower triangular (so `L^T` is upper triangular).
pub fn matmul_lower_tr_left(l_lower: &Mat<f64>, b: &Mat<f64>) -> Mat<f64> {
    let (m, n) = (l_lower.ncols(), b.ncols());
    let mut out = Mat::<f64>::zeros(m, n);
    if m == 0 || n == 0 {
        return out;
    }
    triangular::matmul(
        out.as_mut(),
        BlockStructure::Rectangular,
        Accum::Replace,
        l_lower.as_ref().transpose(),
        BlockStructure::TriangularUpper,
        b.as_ref(),
        BlockStructure::Rectangular,
        1.0,
        Par::Seq,
    );
    out
}

/// Solve `L X = B` for lower-triangular `L`, returning `None` if any diagonal pivot is zero.
pub fn solve_lower_triangular_mat(l_lower: &Mat<f64>, rhs: &Mat<f64>) -> Option<Mat<f64>> {
    let n = l_lower.nrows();
    if (0..n).any(|i| {
        let d = l_lower[(i, i)];
        !d.is_finite() || d == 0.0
    }) {
        return None;
    }
    let mut x = rhs.clone();
    if n == 0 || x.ncols() == 0 {
        return Some(x);
    }
    solve_lower_triangular_in_place(l_lower.as_ref(), x.as_mut(), Par::Seq);
    for col in 0..x.ncols() {
        if !mat_col_as_slice(&x, col).iter().all(|v| v.is_finite()) {
            return None;
        }
    }
    Some(x)
}

/// Symmetrize `h` in place to `0.5 * (h + h^T)` without allocating a second matrix.
pub fn symmetrize_in_place(h: &mut Mat<f64>) {
    let n = h.nrows();
    for col in 0..n {
        for row in (col + 1)..n {
            let v = 0.5 * (h[(row, col)] + h[(col, row)]);
            h[(row, col)] = v;
            h[(col, row)] = v;
        }
    }
}

/// Symmetrize `h` into a fresh matrix `0.5 * (h + h^T)`.
pub fn symmetrize(h: &Mat<f64>) -> Mat<f64> {
    let n = h.nrows();
    let mut hs = Mat::<f64>::zeros(n, n);
    for col in 0..n {
        hs[(col, col)] = h[(col, col)];
        for row in (col + 1)..n {
            let v = 0.5 * (h[(row, col)] + h[(col, row)]);
            hs[(row, col)] = v;
            hs[(col, row)] = v;
        }
    }
    hs
}

/// Symmetric eigendecomposition of an already-symmetric matrix `hs`, returning ascending
/// `(eigenvalues, eigenvectors)`.
pub fn symmetric_eigen_presym(hs: &Mat<f64>) -> (Vec<f64>, Mat<f64>) {
    let n = hs.nrows();
    if n == 0 {
        return (Vec::new(), Mat::zeros(0, 0));
    }
    let eig = SelfAdjointEigen::new(hs.as_ref(), Side::Lower, Par::Seq)
        .expect("colmat self-adjoint eigendecomposition failed to converge");
    let s_col = eig.S().column_vector();
    let vals: Vec<f64> = (0..n).map(|i| s_col[i]).collect();
    (vals, eig.U().to_owned())
}

/// Symmetric eigendecomposition of `h` (symmetrizing `0.5 * (h + h^T)`), returning ascending
/// `(eigenvalues, eigenvectors)`.
pub fn symmetric_eigen(h: &Mat<f64>) -> (Vec<f64>, Mat<f64>) {
    let hs = symmetrize(h);
    symmetric_eigen_presym(&hs)
}

/// Certify via Sylvester's law of inertia (Cholesky factorization) that no eigenvalue of `hs`
/// orthogonal to the converged `k`-dimensional orthonormal eigenspace `x` lies below
/// `theta[k - 1] - tol_gap`.
///
/// Forms the lower triangle of `M = (H - mu I) + X diag((mu - theta) + pad) X^T` with
/// `mu = theta[k - 1] - tol_gap`. On `span(X)` every eigenvalue of `M` equals `pad >= 1.0`,
/// while on `X^perp` the eigenvalues equal `lambda - mu`. Hence `M` is symmetric positive
/// definite (`Llt::new` succeeds) if and only if every remaining eigenvalue of `H` exceeds `mu`.
fn certify_lowest_eigenpairs(hs: &Mat<f64>, theta: &[f64], x: &Mat<f64>) -> bool {
    let n = hs.nrows();
    let k = theta.len();
    if k == 0 || k >= n {
        return true;
    }
    let mu_base = theta[k - 1];
    let tol_gap = 1.0e-11 * (1.0 + mu_base.abs());
    let mu = mu_base - tol_gap;
    let pad = 1.0 + mu.abs() + (mu_base - theta[0]).abs();

    let mut x_scaled = Mat::<f64>::zeros(n, k);
    for j in 0..k {
        let s_j = (mu - theta[j]) + pad;
        if !s_j.is_finite() || s_j <= 0.0 {
            return false;
        }
        let scale = s_j.sqrt();
        let src = mat_col_as_slice(x, j);
        let dst = mat_col_as_slice_mut(&mut x_scaled, j);
        for (d, &v) in dst.iter_mut().zip(src.iter()) {
            *d = scale * v;
        }
    }

    let mut m = hs.clone();
    for i in 0..n {
        m[(i, i)] -= mu;
    }
    triangular::matmul(
        m.as_mut(),
        BlockStructure::TriangularLower,
        Accum::Add,
        x_scaled.as_ref(),
        BlockStructure::Rectangular,
        x_scaled.as_ref().transpose(),
        BlockStructure::Rectangular,
        1.0,
        Par::Seq,
    );
    Llt::new(m.as_ref(), Side::Lower, Par::Seq).is_ok()
}

/// Compute the lowest `n_roots` eigenpairs `(eigenvalues, eigenvectors)` of an already-symmetric
/// matrix `hs` via thick-restart Block-Davidson with Cholesky inertia completeness certification,
/// falling back to full dense `symmetric_eigen_presym` for small matrices, non-convergence, or
/// any subspace whose completeness cannot be certified.
pub fn symmetric_eigen_lowest(hs: &Mat<f64>, n_roots: usize) -> (Vec<f64>, Mat<f64>) {
    let n = hs.nrows();
    let k = n_roots.min(n);
    if k == 0 {
        return (Vec::new(), Mat::zeros(n, 0));
    }
    const N_PROBES: usize = 4;

    let m_target = (k + 4).min(n);
    let m_coord = (2 * m_target).min(m_target + 12);
    let m_init = m_coord + N_PROBES;
    let max_sub = (m_target * 6).max(m_init + 2 * m_target).max(64);
    if n <= 256 || k * 6 >= n || m_init >= n || max_sub >= n {
        let (mut vals, vecs) = symmetric_eigen_presym(hs);
        vals.truncate(k);
        return (vals, vecs.subcols(0, k).to_owned());
    }
    let m_restart = (2 * m_target).max(m_target + N_PROBES).min(max_sub - m_target).max(m_target);

    // Column-major scan to collect diagonals plus L1 (Gershgorin) and L2 off-diagonal row norms.
    let mut diag = vec![0.0; n];
    let mut r1 = vec![0.0; n];
    let mut r2_sq = vec![0.0; n];
    for col in 0..n {
        let col_slice = mat_col_as_slice(hs, col);
        diag[col] = col_slice[col];
        for (row, &val) in col_slice.iter().enumerate() {
            if row != col {
                r1[row] += val.abs();
                r2_sq[row] += val * val;
            }
        }
    }
    let r2: Vec<f64> = r2_sq.into_iter().map(f64::sqrt).collect();

    let mut ord_diag: Vec<usize> = (0..n).collect();
    ord_diag.sort_by(|&a, &b| diag[a].total_cmp(&diag[b]));
    let mut ord_r2: Vec<usize> = (0..n).collect();
    ord_r2.sort_by(|&a, &b| (diag[a] - r2[a]).total_cmp(&(diag[b] - r2[b])));
    let mut ord_r1: Vec<usize> = (0..n).collect();
    ord_r1.sort_by(|&a, &b| (diag[a] - r1[a]).total_cmp(&(diag[b] - r1[b])));

    // Seed initial coordinate vectors from the union of lowest diagonals and lowest L2/Gershgorin
    // bounds so both diagonally-dominant roots and strongly coupled disconnected blocks enter early.
    let mut in_coord = vec![false; n];
    let mut chosen: Vec<usize> = Vec::with_capacity(m_coord);
    let mut cursors = [0usize; 3];
    let orders = [&ord_diag, &ord_r2, &ord_r1];
    while chosen.len() < m_coord {
        let mut progressed = false;
        for (slot, ord) in orders.iter().enumerate() {
            if chosen.len() >= m_coord {
                break;
            }
            while cursors[slot] < n && in_coord[ord[cursors[slot]]] {
                cursors[slot] += 1;
            }
            if cursors[slot] < n {
                let idx = ord[cursors[slot]];
                cursors[slot] += 1;
                in_coord[idx] = true;
                chosen.push(idx);
                progressed = true;
            }
        }
        if !progressed {
            break;
        }
    }

    // Add deterministic orthonormal dense probe vectors spanning every remaining coordinate so
    // disconnected invariant subspaces outside `chosen` still have nonzero overlap with `V`.
    let rest: Vec<usize> = ord_diag.iter().copied().filter(|&i| !in_coord[i]).collect();
    let d_min = diag[ord_diag[0]];
    const GOLDEN_ANGLE: f64 = 2.399_963_229_728_653;
    let mut probes: Vec<Vec<f64>> = Vec::with_capacity(N_PROBES);
    for p in 0..N_PROBES {
        let mut vec = vec![0.0; n];
        for (r, &idx) in rest.iter().enumerate() {
            let weight = 1.0 / (1.0 + (diag[idx] - d_min).max(0.0));
            let phase = match p {
                0 => 1.0,
                1 => {
                    if r % 2 == 0 {
                        1.0
                    } else {
                        -1.0
                    }
                }
                2 => ((r + 1) as f64 * GOLDEN_ANGLE).cos(),
                _ => ((r + 1) as f64 * GOLDEN_ANGLE).sin(),
            };
            vec[idx] = weight * phase;
        }
        for _pass in 0..2 {
            for prev in &probes {
                let dot: f64 = prev.iter().zip(vec.iter()).map(|(&a, &b)| a * b).sum();
                for (vi, &pi) in vec.iter_mut().zip(prev.iter()) {
                    *vi -= dot * pi;
                }
            }
        }
        let norm = vec.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm > 1.0e-10 {
            for vi in &mut vec {
                *vi /= norm;
            }
            probes.push(vec);
        }
    }

    let n_cols_init = chosen.len() + probes.len();
    let mut v = Mat::<f64>::zeros(n, n_cols_init);
    for (col, &idx) in chosen.iter().enumerate() {
        v[(idx, col)] = 1.0;
    }
    for (p, probe) in probes.iter().enumerate() {
        mat_col_as_slice_mut(&mut v, chosen.len() + p).copy_from_slice(probe);
    }
    let mut w = matmul(hs, &v);

    for _iter in 0..80 {
        let m = v.ncols();
        let t = matmul_tr_a(&v, &w);
        let (theta, s) = symmetric_eigen(&t);

        let s_target = s.subcols(0, m_target).to_owned();
        let x = matmul(&v, &s_target);
        let ax = matmul(&w, &s_target);

        let mut converged_k = true;
        let mut candidates: Vec<Vec<f64>> = Vec::new();
        for j in 0..m_target {
            let lam = theta[j];
            let xj = mat_col_as_slice(&x, j);
            let axj = mat_col_as_slice(&ax, j);
            let mut r_norm2 = 0.0;
            for i in 0..n {
                let ri = axj[i] - lam * xj[i];
                r_norm2 += ri * ri;
            }
            let r_norm = r_norm2.sqrt();
            let tol = 1.0e-11 * (1.0 + lam.abs());
            if j < k && r_norm > tol {
                converged_k = false;
            }
            if r_norm > 0.1 * tol {
                let mut corr = vec![0.0; n];
                for i in 0..n {
                    let ri = axj[i] - lam * xj[i];
                    let diff = lam - diag[i];
                    let denom = if diff.abs() < 1.0e-4 {
                        if diff >= 0.0 {
                            1.0e-4
                        } else {
                            -1.0e-4
                        }
                    } else {
                        diff
                    };
                    corr[i] = ri / denom;
                }
                candidates.push(corr);
            }
        }

        if converged_k {
            let x_k = x.subcols(0, k).to_owned();
            if certify_lowest_eigenpairs(hs, &theta[..k], &x_k) {
                return (theta[..k].to_vec(), x_k);
            }
            // Completeness certification detected a missed lower eigenvalue in `X^perp`;
            // fall back immediately to exact full dense diagonalization.
            break;
        }

        // Thick restart when appending new directions would exceed `max_sub`.
        if m + candidates.len() > max_sub {
            let keep = m_restart.min(m);
            let s_keep = s.subcols(0, keep).to_owned();
            v = matmul(&v, &s_keep);
            w = matmul(&w, &s_keep);
        }

        // Double modified Gram-Schmidt against `v` and already-accepted new vectors.
        let m_cur = v.ncols();
        let mut accepted: Vec<Vec<f64>> = Vec::new();
        for mut q in candidates {
            for _pass in 0..2 {
                for col in 0..m_cur {
                    let vc = mat_col_as_slice(&v, col);
                    let dot_v: f64 = vc.iter().zip(q.iter()).map(|(&a, &b)| a * b).sum();
                    for (qi, &vi) in q.iter_mut().zip(vc.iter()) {
                        *qi -= dot_v * vi;
                    }
                }
                for prev in &accepted {
                    let dot_p: f64 = prev.iter().zip(q.iter()).map(|(&a, &b)| a * b).sum();
                    for (qi, &pi) in q.iter_mut().zip(prev.iter()) {
                        *qi -= dot_p * pi;
                    }
                }
            }
            let norm = q.iter().map(|x| x * x).sum::<f64>().sqrt();
            if norm > 1.0e-10 {
                for qi in &mut q {
                    *qi /= norm;
                }
                accepted.push(q);
                if m_cur + accepted.len() >= max_sub {
                    break;
                }
            }
        }

        if accepted.is_empty() {
            break;
        }

        let n_new = accepted.len();
        let mut v_new = Mat::<f64>::zeros(n, n_new);
        for (c, col_vec) in accepted.iter().enumerate() {
            mat_col_as_slice_mut(&mut v_new, c).copy_from_slice(col_vec);
        }
        let w_new = matmul(hs, &v_new);

        let mut v_ext = Mat::<f64>::zeros(n, m_cur + n_new);
        let mut w_ext = Mat::<f64>::zeros(n, m_cur + n_new);
        for c in 0..m_cur {
            mat_col_as_slice_mut(&mut v_ext, c).copy_from_slice(mat_col_as_slice(&v, c));
            mat_col_as_slice_mut(&mut w_ext, c).copy_from_slice(mat_col_as_slice(&w, c));
        }
        for c in 0..n_new {
            mat_col_as_slice_mut(&mut v_ext, m_cur + c)
                .copy_from_slice(mat_col_as_slice(&v_new, c));
            mat_col_as_slice_mut(&mut w_ext, m_cur + c)
                .copy_from_slice(mat_col_as_slice(&w_new, c));
        }
        v = v_ext;
        w = w_ext;
    }

    let (mut vals, vecs) = symmetric_eigen_presym(hs);
    vals.truncate(k);
    (vals, vecs.subcols(0, k).to_owned())
}

/// Eigenvalues-only symmetric eigendecomposition of `h` (symmetrizing `0.5 * (h + h^T)`),
/// returning eigenvalues sorted ascending.
pub fn symmetric_eigenvalues(h: &Mat<f64>) -> Vec<f64> {
    let n = h.nrows();
    if n == 0 {
        return Vec::new();
    }
    let hs = symmetrize(h);
    hs.as_ref()
        .self_adjoint_eigenvalues(Side::Lower, Par::Seq)
        .expect("colmat self-adjoint eigenvalues failed to converge")
}

/// Dense complex matrix product `C = A * B`.
#[inline]
pub fn matmul_c64(a: &Mat<c64>, b: &Mat<c64>) -> Mat<c64> {
    let (m, n) = (a.nrows(), b.ncols());
    let mut c = Mat::<c64>::zeros(m, n);
    if m == 0 || n == 0 || a.ncols() == 0 {
        return c;
    }
    colmat::linalg::matmul::matmul(
        c.as_mut(),
        Accum::Replace,
        a.as_ref(),
        b.as_ref(),
        c64::new(1.0, 0.0),
        Par::Seq,
    );
    c
}

/// Dense complex matrix product `C = A^\dagger * B`.
#[inline]
pub fn matmul_adj_a_c64(a: &Mat<c64>, b: &Mat<c64>) -> Mat<c64> {
    let (m, n) = (a.ncols(), b.ncols());
    let mut c = Mat::<c64>::zeros(m, n);
    if m == 0 || n == 0 || a.nrows() == 0 {
        return c;
    }
    colmat::linalg::matmul::matmul(
        c.as_mut(),
        Accum::Replace,
        a.as_ref().adjoint(),
        b.as_ref(),
        c64::new(1.0, 0.0),
        Par::Seq,
    );
    c
}

/// Hermitian eigendecomposition of complex Hermitian matrix `h` (enforcing `0.5 * (h + h^\dagger)`),
/// returning ascending real eigenvalues and unitary eigenvectors `U` (`H U = U diag(evals)`).
pub fn hermitian_eigen(h: &Mat<c64>) -> (Vec<f64>, Mat<c64>) {
    let n = h.nrows();
    if n == 0 {
        return (Vec::new(), Mat::zeros(0, 0));
    }
    let mut hs = Mat::<c64>::zeros(n, n);
    for col in 0..n {
        hs[(col, col)] = c64::new(h[(col, col)].re, 0.0);
        for row in (col + 1)..n {
            let v = c64::new(
                0.5 * (h[(row, col)].re + h[(col, row)].re),
                0.5 * (h[(row, col)].im - h[(col, row)].im),
            );
            hs[(row, col)] = v;
            hs[(col, row)] = c64::new(v.re, -v.im);
        }
    }
    let eig = SelfAdjointEigen::new(hs.as_ref(), Side::Lower, Par::Seq)
        .expect("colmat Hermitian eigendecomposition failed to converge");
    let s_col = eig.S().column_vector();
    let vals: Vec<f64> = (0..n).map(|i| s_col[i].re).collect();
    (vals, eig.U().to_owned())
}

/// Reusable partial-pivoting LU factorization backed by `colmat`.
pub struct LuFactor {
    lu: PartialPivLu<f64>,
    nonsingular: bool,
}

impl LuFactor {
    /// Factor square matrix `a` with partial pivoting.
    pub fn new(a: &Mat<f64>) -> Self {
        let lu = PartialPivLu::new(a.as_ref(), Par::Seq);
        let u = lu.U();
        let n = u.nrows().min(u.ncols());
        let nonsingular = (0..n).all(|i| {
            let d = u[(i, i)];
            d.is_finite() && d != 0.0
        });
        Self { lu, nonsingular }
    }

    /// Solve `A x = b` for a vector right-hand side, returning `None` if singular or non-finite.
    pub fn solve_vec(&self, b: &Col<f64>) -> Option<Col<f64>> {
        if !self.nonsingular {
            return None;
        }
        if b.nrows() == 0 {
            return Some(Col::zeros(0));
        }
        let mut x = b.clone();
        self.lu.solve_in_place(x.as_mut().as_mat_mut(), Par::Seq);
        col_as_slice(&x).iter().all(|v| v.is_finite()).then_some(x)
    }

    /// Solve `A X = B` for a matrix right-hand side, returning `None` if singular or non-finite.
    pub fn solve_mat(&self, b: &Mat<f64>) -> Option<Mat<f64>> {
        if !self.nonsingular {
            return None;
        }
        let mut x = b.clone();
        if x.nrows() == 0 || x.ncols() == 0 {
            return Some(x);
        }
        self.lu.solve_in_place(x.as_mut(), Par::Seq);
        for col in 0..x.ncols() {
            if !mat_col_as_slice(&x, col).iter().all(|v| v.is_finite()) {
                return None;
            }
        }
        Some(x)
    }

    /// Compute `A^{-1}`, returning `None` if singular or non-finite.
    pub fn try_inverse(&self) -> Option<Mat<f64>> {
        if !self.nonsingular {
            return None;
        }
        let inv = self.lu.inverse(Par::Seq);
        for col in 0..inv.ncols() {
            if !mat_col_as_slice(&inv, col).iter().all(|v| v.is_finite()) {
                return None;
            }
        }
        Some(inv)
    }
}

/// Solve `A x = b` via partial-pivoting LU.
#[inline]
pub fn lu_solve_vec(a: &Mat<f64>, b: &Col<f64>) -> Option<Col<f64>> {
    LuFactor::new(a).solve_vec(b)
}

/// Solve `A X = B` via partial-pivoting LU.
#[inline]
pub fn lu_solve_mat(a: &Mat<f64>, b: &Mat<f64>) -> Option<Mat<f64>> {
    LuFactor::new(a).solve_mat(b)
}

/// Compute `A^{-1}` via partial-pivoting LU.
#[inline]
pub fn lu_try_inverse(a: &Mat<f64>) -> Option<Mat<f64>> {
    LuFactor::new(a).try_inverse()
}

/// Compute lower-triangular Cholesky factor `L` with `A = L L^T`, or `None` if not SPD.
pub fn cholesky_lower(a: &Mat<f64>) -> Option<Mat<f64>> {
    let n = a.nrows();
    if n == 0 {
        return Some(Mat::zeros(0, 0));
    }
    let llt = Llt::new(a.as_ref(), Side::Lower, Par::Seq).ok()?;
    Some(llt.L().to_owned())
}

/// Return whether the lower triangle of symmetric matrix `a` is strictly positive definite.
pub fn is_spd_lower(a: &Mat<f64>) -> bool {
    a.nrows() == 0 || Llt::new(a.as_ref(), Side::Lower, Par::Seq).is_ok()
}

/// Compute thin SVD `A = U diag(S) V^T`, returning `(singular_values, U, V)` with `S` descending.
pub fn thin_svd(a: &Mat<f64>) -> Option<(Vec<f64>, Mat<f64>, Mat<f64>)> {
    let svd = a.as_ref().thin_svd(Par::Seq).ok()?;
    let s_col = svd.S().column_vector();
    let s: Vec<f64> = (0..s_col.nrows()).map(|i| s_col[i]).collect();
    Some((s, svd.U().to_owned(), svd.V().to_owned()))
}

/// Compute singular values of `A` in descending order without computing singular vectors.
pub fn singular_values(a: &Mat<f64>) -> Vec<f64> {
    if a.nrows() == 0 || a.ncols() == 0 {
        return Vec::new();
    }
    a.as_ref().singular_values(Par::Seq).unwrap_or_default()
}

#[cfg(test)]
#[path = "unit_tests/linalg.rs"]
mod tests;
