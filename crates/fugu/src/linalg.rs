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
pub(crate) fn mat_from_col_slice(nrows: usize, ncols: usize, slice: &[f64]) -> Mat<f64> {
    if nrows == 0 || ncols == 0 {
        return Mat::zeros(nrows, ncols);
    }
    MatRef::from_column_major_slice(slice, nrows, ncols).to_owned()
}

/// Pack a `Mat<f64>` into a compact column-major `Vec<f64>` (stripping any SIMD column stride padding).
#[inline]
pub(crate) fn mat_to_col_vec(a: &Mat<f64>) -> Vec<f64> {
    let (nr, nc) = (a.nrows(), a.ncols());
    let mut out = Vec::with_capacity(nr * nc);
    for col in 0..nc {
        out.extend_from_slice(mat_col_as_slice(a, col));
    }
    out
}

/// Construct a `Col<f64>` from a slice.
#[inline]
pub(crate) fn col_from_slice(slice: &[f64]) -> Col<f64> {
    ColRef::from_slice(slice).to_owned()
}

/// Contiguous slice view of a `Col<f64>`.
#[inline]
pub(crate) fn col_as_slice(v: &Col<f64>) -> &[f64] {
    v.try_as_col_major().expect("Col is column-major").as_slice()
}

/// Contiguous slice view of column `col` of a `Mat<f64>`.
#[inline]
pub(crate) fn mat_col_as_slice(a: &Mat<f64>, col: usize) -> &[f64] {
    a.col(col).try_as_col_major().expect("Mat column is contiguous").as_slice()
}

/// Contiguous mutable slice view of column `col` of a `Mat<f64>`.
#[inline]
pub(crate) fn mat_col_as_slice_mut(a: &mut Mat<f64>, col: usize) -> &mut [f64] {
    a.col_mut(col).try_as_col_major_mut().expect("Mat column is contiguous").as_slice_mut()
}

/// Euclidean inner product `a^T b` of two column views.
#[inline]
pub(crate) fn dot(a: ColRef<'_, f64>, b: ColRef<'_, f64>) -> f64 {
    a.transpose() * b
}

/// Scale a column vector `s * v`.
#[inline]
pub(crate) fn scale_col(v: &Col<f64>, s: f64) -> Col<f64> {
    Scale(s) * v
}

/// Frobenius inner product `sum_{i,j} a[(i, j)] * b[(i, j)]` over contiguous columns.
#[inline]
pub(crate) fn frobenius_dot(a: &Mat<f64>, b: &Mat<f64>) -> f64 {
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
pub(crate) fn axpy_mat(dst: &mut Mat<f64>, alpha: f64, src: &Mat<f64>) {
    for col in 0..dst.ncols() {
        let ds = mat_col_as_slice_mut(dst, col);
        let ss = mat_col_as_slice(src, col);
        for (d, &s) in ds.iter_mut().zip(ss.iter()) {
            *d += alpha * s;
        }
    }
}

/// Real parts of eigenvalues of a general (non-symmetric) real square matrix.
#[cfg(test)]
pub(crate) fn nonsymmetric_eigenvalues_re(a: &Mat<f64>) -> Vec<f64> {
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
pub(crate) fn matmul(a: &Mat<f64>, b: &Mat<f64>) -> Mat<f64> {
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
pub(crate) fn matmul_tr_a(a: &Mat<f64>, b: &Mat<f64>) -> Mat<f64> {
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
pub(crate) fn matmul_tr_b(a: &Mat<f64>, b: &Mat<f64>) -> Mat<f64> {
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
pub(crate) fn matmul_add(dst: &mut Mat<f64>, alpha: f64, a: &Mat<f64>, b: &Mat<f64>) {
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
pub(crate) fn matmul_tr_a_add(dst: &mut Mat<f64>, alpha: f64, a: &Mat<f64>, b: &Mat<f64>) {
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
pub(crate) fn matmul_tr_b_add(dst: &mut Mat<f64>, alpha: f64, a: &Mat<f64>, b: &Mat<f64>) {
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
pub(crate) fn matmul_into_slice(dst: &mut [f64], a: &Mat<f64>, b: &Mat<f64>) {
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
pub(crate) fn matmul_mat_slice_subcols_add(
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
pub(crate) fn matmul_to_flat_col_major(a: &Mat<f64>, b: &Mat<f64>) -> Vec<f64> {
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
pub(crate) fn matmul_slice_into_tr_add(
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
pub(crate) fn matmul_flat_tr_a_add(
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
pub(crate) fn matvec(a: &Mat<f64>, x: &Col<f64>) -> Col<f64> {
    if a.nrows() == 0 || a.ncols() == 0 {
        return Col::zeros(a.nrows());
    }
    a * x
}

/// Matrix-transpose-vector product `y = A^T * x`.
#[inline]
pub(crate) fn matvec_tr(a: &Mat<f64>, x: &Col<f64>) -> Col<f64> {
    if a.nrows() == 0 || a.ncols() == 0 {
        return Col::zeros(a.ncols());
    }
    a.transpose() * x
}

/// Symmetric congruence `A = L * H * L^T` where `L` is lower triangular and `H` is symmetric.
///
/// Exploits both triangular operands and writes only the lower triangle of `A`, then mirrors
/// to the upper triangle so `A` is bit-for-bit symmetric.
pub(crate) fn sym_congruence_lower(l_lower: &Mat<f64>, h_sym: &Mat<f64>) -> Mat<f64> {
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
pub(crate) fn matmul_lower_tr_left(l_lower: &Mat<f64>, b: &Mat<f64>) -> Mat<f64> {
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
pub(crate) fn solve_lower_triangular_mat(l_lower: &Mat<f64>, rhs: &Mat<f64>) -> Option<Mat<f64>> {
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

/// Symmetrize `h` into a fresh matrix `0.5 * (h + h^T)`.
pub(crate) fn symmetrize(h: &Mat<f64>) -> Mat<f64> {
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
pub(crate) fn symmetric_eigen_presym(hs: &Mat<f64>) -> (Vec<f64>, Mat<f64>) {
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
pub(crate) fn symmetric_eigen(h: &Mat<f64>) -> (Vec<f64>, Mat<f64>) {
    let hs = symmetrize(h);
    symmetric_eigen_presym(&hs)
}

/// Eigenvalues-only symmetric eigendecomposition of `h` (symmetrizing `0.5 * (h + h^T)`),
/// returning eigenvalues sorted ascending.
pub(crate) fn symmetric_eigenvalues(h: &Mat<f64>) -> Vec<f64> {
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
pub(crate) fn matmul_c64(a: &Mat<c64>, b: &Mat<c64>) -> Mat<c64> {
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
pub(crate) fn matmul_adj_a_c64(a: &Mat<c64>, b: &Mat<c64>) -> Mat<c64> {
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
pub(crate) fn hermitian_eigen(h: &Mat<c64>) -> (Vec<f64>, Mat<c64>) {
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
pub(crate) struct LuFactor {
    lu: PartialPivLu<f64>,
    nonsingular: bool,
}

impl LuFactor {
    /// Factor square matrix `a` with partial pivoting.
    pub(crate) fn new(a: &Mat<f64>) -> Self {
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
    pub(crate) fn solve_vec(&self, b: &Col<f64>) -> Option<Col<f64>> {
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
    pub(crate) fn solve_mat(&self, b: &Mat<f64>) -> Option<Mat<f64>> {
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
    pub(crate) fn try_inverse(&self) -> Option<Mat<f64>> {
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
pub(crate) fn lu_solve_vec(a: &Mat<f64>, b: &Col<f64>) -> Option<Col<f64>> {
    LuFactor::new(a).solve_vec(b)
}

/// Solve `A X = B` via partial-pivoting LU.
#[inline]
pub(crate) fn lu_solve_mat(a: &Mat<f64>, b: &Mat<f64>) -> Option<Mat<f64>> {
    LuFactor::new(a).solve_mat(b)
}

/// Compute `A^{-1}` via partial-pivoting LU.
#[inline]
pub(crate) fn lu_try_inverse(a: &Mat<f64>) -> Option<Mat<f64>> {
    LuFactor::new(a).try_inverse()
}

/// Compute lower-triangular Cholesky factor `L` with `A = L L^T`, or `None` if not SPD.
pub(crate) fn cholesky_lower(a: &Mat<f64>) -> Option<Mat<f64>> {
    let n = a.nrows();
    if n == 0 {
        return Some(Mat::zeros(0, 0));
    }
    let llt = Llt::new(a.as_ref(), Side::Lower, Par::Seq).ok()?;
    Some(llt.L().to_owned())
}

/// Compute thin SVD `A = U diag(S) V^T`, returning `(singular_values, U, V)` with `S` descending.
pub(crate) fn thin_svd(a: &Mat<f64>) -> Option<(Vec<f64>, Mat<f64>, Mat<f64>)> {
    let svd = a.as_ref().thin_svd(Par::Seq).ok()?;
    let s_col = svd.S().column_vector();
    let s: Vec<f64> = (0..s_col.nrows()).map(|i| s_col[i]).collect();
    Some((s, svd.U().to_owned(), svd.V().to_owned()))
}

/// Compute singular values of `A` in descending order without computing singular vectors.
pub(crate) fn singular_values(a: &Mat<f64>) -> Vec<f64> {
    if a.nrows() == 0 || a.ncols() == 0 {
        return Vec::new();
    }
    a.as_ref().singular_values(Par::Seq).unwrap_or_default()
}

#[cfg(test)]
#[path = "unit_tests/linalg.rs"]
mod tests;
