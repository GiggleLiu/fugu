use super::*;
fn sample_mat(m: usize, n: usize, seed: f64) -> Mat<f64> {
    Mat::from_fn(m, n, |i, j| {
        let x = (i + 1) as f64 * 0.37 + (j + 1) as f64 * 0.71 + seed;
        x.sin() + 0.25 * (2.3 * x).cos()
    })
}

#[test]
fn test_colmat_matmul_congruence_and_triangular_identities() {
    let a = sample_mat(29, 37, 0.1);
    let b = sample_mat(37, 23, 0.4);
    let ab = matmul(&a, &b);
    let flat = matmul_to_flat_col_major(&a, &b);
    let ab_flat = mat_from_col_slice(29, 23, &flat);
    assert!((&ab - &ab_flat).norm_l2() < 1.0e-13);

    let mut dst = sample_mat(23, 29, 0.5);
    let mut expected = dst.clone();
    for row in 0..29 {
        for col in 0..23 {
            expected[(col, row)] += -0.75 * ab[(row, col)];
        }
    }
    let b_flat = mat_to_col_vec(&b);
    matmul_slice_into_tr_add(&mut dst, -0.75, &a, &b_flat, b.nrows(), b.ncols());
    assert!((&dst - &expected).norm_l2() < 1.0e-12);

    let n = 32;
    let mut l = Mat::<f64>::zeros(n, n);
    for col in 0..n {
        l[(col, col)] = 1.5 + 0.03 * col as f64;
        for row in (col + 1)..n {
            l[(row, col)] = 0.05 * ((row * 3 + col) as f64).sin();
        }
    }
    let h = symmetrize(&sample_mat(n, n, 0.9));
    let cong = sym_congruence_lower(&l, &h);
    let cong_ref = matmul_tr_b(&matmul(&l, &h), &l);
    assert!((&cong - &cong_ref).norm_l2() < 1.0e-12);

    let eye = Mat::<f64>::identity(n, n);
    let l_inv = solve_lower_triangular_mat(&l, &eye).expect("nonsingular L");
    assert!((&matmul(&l, &l_inv) - &eye).norm_l2() < 1.0e-12);
}

#[test]
fn test_colmat_eigen_lu_cholesky_and_svd_identities() {
    let n = 48;
    let raw = sample_mat(n, n, 1.7);
    let h = symmetrize(&raw);
    let (vals, vecs) = symmetric_eigen(&h);
    let vals_only = symmetric_eigenvalues(&h);
    assert_eq!(vals.len(), n);
    for (a, b) in vals.iter().zip(vals_only.iter()) {
        assert!((a - b).abs() < 1.0e-12);
    }
    for w in vals.windows(2) {
        assert!(w[0] <= w[1]);
    }
    let hv = matmul(&h, &vecs);
    let mut err = 0.0_f64;
    for col in 0..n {
        let ek = vals[col];
        for row in 0..n {
            err = err.max((hv[(row, col)] - ek * vecs[(row, col)]).abs());
        }
    }
    assert!(err < 1.0e-12, "eigen residual {err:.3e}");
    let gram = matmul_tr_a(&vecs, &vecs);
    assert!((&gram - &Mat::<f64>::identity(n, n)).norm_l2() < 1.0e-12);

    let a = &raw + Scale(4.0) * &Mat::<f64>::identity(n, n);
    let b_vec = Col::from_fn(n, |i| ((i + 1) as f64 * 0.43).cos());
    let x_vec = lu_solve_vec(&a, &b_vec).expect("nonsingular");
    assert!((&matvec(&a, &x_vec) - &b_vec).norm_l2() < 1.0e-12);

    let b_mat = sample_mat(n, 11, 2.3);
    let x_mat = lu_solve_mat(&a, &b_mat).expect("nonsingular");
    assert!((&matmul(&a, &x_mat) - &b_mat).norm_l2() < 1.0e-12);

    let a_inv = lu_try_inverse(&a).expect("invertible");
    assert!((&matmul(&a, &a_inv) - &Mat::<f64>::identity(n, n)).norm_l2() < 1.0e-12);

    let mut singular = a.clone();
    for row in 0..n {
        singular[(row, 0)] = 0.0;
    }
    assert!(lu_solve_vec(&singular, &b_vec).is_none());

    let spd = matmul_tr_a(&raw, &raw) + Mat::<f64>::identity(n, n);
    let l = cholesky_lower(&spd).expect("SPD");
    assert!((&matmul_tr_b(&l, &l) - &spd).norm_l2() < 1.0e-12);

    let rect = sample_mat(30, 18, 3.1);
    let (sv, u, v) = thin_svd(&rect).expect("SVD");
    let sv_only = singular_values(&rect);
    assert_eq!(sv.len(), 18);
    for (a, b) in sv.iter().zip(sv_only.iter()) {
        assert!((a - b).abs() < 1.0e-12);
    }
    let mut us = u.clone();
    for col in 0..18 {
        for row in 0..30 {
            us[(row, col)] *= sv[col];
        }
    }
    assert!((&matmul_tr_b(&us, &v) - &rect).norm_l2() < 1.0e-12);
}

#[test]
fn test_symmetric_eigen_lowest_matches_full_eigen() {
    let n = 320;
    let k = 6;
    let mut h = Mat::<f64>::zeros(n, n);
    for i in 0..n {
        // Diagonally-dominant CI-like spectrum with a close doublet near the bottom.
        h[(i, i)] = if i == 2 { 1.02 } else { (i as f64) * 0.5 - 2.0 };
        for j in (i + 1)..n {
            let v = 0.08 / (1.0 + ((i + j) as f64) * 0.15) * ((i * 7 + j * 13) as f64).sin();
            h[(i, j)] = v;
            h[(j, i)] = v;
        }
    }
    let (full_vals, full_vecs) = symmetric_eigen_presym(&h);
    let (dav_vals, dav_vecs) = symmetric_eigen_lowest(&h, k);
    assert_eq!(dav_vals.len(), k);
    assert_eq!(dav_vecs.nrows(), n);
    assert_eq!(dav_vecs.ncols(), k);
    for r in 0..k {
        assert!(
            (dav_vals[r] - full_vals[r]).abs() < 1.0e-11,
            "root {r} mismatch: dav={}, full={}",
            dav_vals[r],
            full_vals[r]
        );
        let ov: f64 = (0..n).map(|i| dav_vecs[(i, r)] * full_vecs[(i, r)]).sum::<f64>().abs();
        assert!((ov - 1.0).abs() < 1.0e-10, "root {r} eigenvector overlap {ov}");
    }
}
