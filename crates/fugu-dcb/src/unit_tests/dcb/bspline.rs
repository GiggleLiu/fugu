use super::*;

#[test]
fn test_bspline_partition_of_unity_and_cumulative_kernels_are_exact() {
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
fn test_dkb_hermiticity_zero_spurious_states_and_exact_dirac_hydrogen() {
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
fn test_exchange_blocks_match_dense_products_on_irregular_support() {
    use crate::linalg::{matmul, matmul_tr_a};

    let n = 11;
    for grid in
        [BSplineGrid::new_sinh(12.0, 4, 4, 6, 1e-2), BSplineGrid::new_sinh(40.0, 32, 8, 10, 1e-4)]
    {
        let ng = grid.n_gauss;
        // Empty, singleton and non-contiguous spans. The final column is always inactive.
        let active: Vec<Vec<usize>> = (0..grid.n_spans)
            .map(|e| match e % 4 {
                1 => vec![],
                2 => vec![3],
                _ => (0..n - 1).filter(|j| (3 * j + 2 * e) % 5 < 2).collect(),
            })
            .collect();
        let blocks = |phase: f64| {
            let mut dense = Mat::zeros(grid.n_quad(), n);
            let mut spans = Vec::new();
            for (e, cols) in active.iter().enumerate() {
                let mut span = Vec::new();
                for &j in cols {
                    for q in e * ng..(e + 1) * ng {
                        let x = (phase + 0.37 * q as f64 + 0.71 * j as f64).sin();
                        dense[(q, j)] = x;
                        span.push(x);
                    }
                }
                spans.push(span);
            }
            (spans, dense)
        };
        let (f, left) = blocks(0.25);
        let (g, right) = blocks(1.5);
        let mut actual = vec![0.125; n * n];
        let mut expected = actual.clone();
        let mut work = ExchangeWorkspace::new(n, &active, &mut actual);
        let mut check = |actual: &[f64], kernel: Mat<f64>, scale: f64| {
            let product = matmul_tr_a(&left, &matmul(&kernel, &right));
            for i in 0..n {
                for j in 0..n {
                    expected[i * n + j] += scale * product[(i, j)];
                }
            }
            let norm = expected.iter().map(|v| v.abs()).fold(1.0, f64::max);
            for (&a, &b) in actual.iter().zip(&expected) {
                assert!((a - b).abs() < 1e-12 * norm, "scale={scale}: {a} vs {b}");
            }
        };
        for l in 0..=3 {
            SemiSepKernel::coulomb(&grid, l).add(&mut work, &f, &g, 1.37);
            check(work.out, grid.weighted_coulomb_kernel(l), 1.37);
            BreitRetardationKernel::new(&grid, l).add(&mut work, &f, &g, -0.61);
            check(work.out, grid.weighted_breit_retardation_kernel(l), -0.61);
        }
        let before = actual.clone();
        SemiSepKernel::coulomb(&grid, 1).contract_blocks_add(n, &active, &f, &g, 0.0, &mut actual);
        BreitRetardationKernel::new(&grid, 1).contract_blocks_add(
            n,
            &active,
            &f,
            &g,
            0.0,
            &mut actual,
        );
        assert_eq!(actual, before);
    }
}

#[test]
fn test_dkb_solve_eigen_rayleigh_quotient_smooth_linear_pencil() {
    let grid = BSplineGrid::new_sinh(40.0, 16, 8, 10, 1.0e-5);
    let bas = DkbChannelBasis::build(&grid, 1);
    let v_nuc: Vec<f64> = grid.r.iter().map(|&r| -3.0 / r).collect();
    let v_pert_vals: Vec<f64> = grid.r.iter().map(|&r| (-r).exp()).collect();
    let h0 = &bas.h_free + bas.build_local_potential(&grid, &v_nuc);
    let v_pert = bas.build_local_potential(&grid, &v_pert_vals);

    let lowest_electron = |lambda: f64| -> f64 {
        let h = &h0 + colmat::Scale(lambda) * &v_pert;
        let (evals, _) = bas.solve_eigen(&h);
        evals.into_iter().find(|&e| e > -C_AU * C_AU).expect("expected electron eigenvalue")
    };
    let h = 4.0e-4;
    let e_m2 = lowest_electron(-2.0 * h);
    let e_m1 = lowest_electron(-h);
    let e_0 = lowest_electron(0.0);
    let e_p1 = lowest_electron(h);
    let e_p2 = lowest_electron(2.0 * h);
    let d4 = (e_p2 - 4.0 * e_p1 + 6.0 * e_0 - 4.0 * e_m1 + e_m2).abs();
    assert!(d4 < 1.0e-13, "expected smooth 4th difference < 1e-13 Ha, got {d4:.3e} Ha");
}
