use super::*;
use crate::angular::wigner3j;
use crate::dcb::breit::breit_substate_integral;
use crate::dcb::dirac_fock::DcbConfig;

type Substate<'a> = (&'a DiracSpinor, i32);

fn we(a: Substate, k: usize, b: Substate) -> f64 {
    let q = (a.1 - b.1) / 2;
    phase(((2.0 * a.0.j) as i32 - a.1) / 2)
        * wigner3j(a.0.j, k as f64, b.0.j, -0.5 * a.1 as f64, q as f64, 0.5 * b.1 as f64)
}

fn integral(df: &DiracFockAtom, a: Substate, b: Substate, c: Substate, d: Substate) -> f64 {
    let (g, _) = breit_substate_integral(&df.grid, a.0, a.1, b.0, b.1, c.0, c.1, d.0, d.1);
    let mut value = g * [a, b, c, d].iter().map(|x| spinor_phase_sl(x.0.kappa)).product::<f64>();
    let rho = |x: Substate, y: Substate| -> Vec<f64> {
        (0..df.grid.n_quad()).map(|n| x.0.p[n] * y.0.p[n] + x.0.q[n] * y.0.q[n]).collect()
    };
    for k in 0..=(a.0.l + c.0.l).min(b.0.l + d.0.l) {
        let coeff = phase((a.1 - c.1) / 2)
            * we(a, k, c)
            * we(b, k, d)
            * ck_j(a.0.l, a.0.j, c.0.l, c.0.j, k)
            * ck_j(b.0.l, b.0.j, d.0.l, d.0.j, k);
        if coeff.abs() < 1e-15 {
            continue;
        }
        let y = df.grid.coulomb_potential_l(k, &rho(b, d));
        value += coeff
            * rho(a, c).iter().zip(y).zip(&df.grid.w).map(|((r, y), w)| r * y * w).sum::<f64>();
    }
    value
}

/// Independently diagonalize F[rho(F)] = F0 + F D + G[rho(F)-rho0]
/// in each conserved m block. Real symmetric density pairs carry both
/// orientations in the direct and exchange contraction.
fn finite_field(df: &DiracFockAtom) -> [f64; 3] {
    let mut blocks: BTreeMap<i32, Vec<(&DiracSpinor, bool)>> = BTreeMap::new();
    for (s, occ) in
        df.core_orbitals.iter().map(|s| (s, true)).chain(df.spectrum.iter().flat_map(|(k, v)| {
            v.iter().skip(df.n_core_by_kappa.get(k).copied().unwrap_or(0)).map(|s| (s, false))
        }))
    {
        let max = (2.0 * s.j) as i32;
        for m in (-max..=max).step_by(2) {
            blocks.entry(m).or_default().push((s, occ));
        }
    }
    let blocks: Vec<_> = blocks.into_iter().collect();
    let mut pairs = Vec::new();
    for (idx, (_, states)) in blocks.iter().enumerate() {
        for i in 0..states.len() {
            for j in 0..=i {
                pairs.push((idx, i, j));
            }
        }
    }
    let substates = |(k, i, j): (usize, usize, usize)| {
        let (m, states) = &blocks[k];
        ((states[i].0, *m), (states[j].0, *m))
    };
    let initial: Vec<_> =
        pairs.iter().map(|&(k, i, j)| if i == j && blocks[k].1[i].1 { 1.0 } else { 0.0 }).collect();
    let d: Vec<_> = pairs
        .iter()
        .map(|&pair| {
            let (i, j) = substates(pair);
            we(i, 1, j) * df.reduced_e1_df(i.0, j.0)
        })
        .collect();
    let n = pairs.len();
    let jac = Mat::from_fn(n, n, |r, c| {
        let (i, a) = substates(pairs[r]);
        let (u, b) = substates(pairs[c]);
        let mut v = integral(df, i, b, a, u) - integral(df, i, b, u, a);
        if pairs[c].1 != pairs[c].2 {
            v += integral(df, i, u, a, b) - integral(df, i, u, b, a);
        }
        v
    });
    let field = |amp: f64| {
        let mut rho = initial.clone();
        for _ in 0..180 {
            let potential: Vec<_> = (0..n)
                .map(|r| {
                    amp * d[r] + (0..n).map(|c| jac[(r, c)] * (rho[c] - initial[c])).sum::<f64>()
                })
                .collect();
            let mut next = vec![0.0; n];
            for (k, (_, states)) in blocks.iter().enumerate() {
                let mut h = Mat::<f64>::zeros(states.len(), states.len());
                for (idx, &(bk, i, j)) in pairs.iter().enumerate().filter(|(_, p)| p.0 == k) {
                    debug_assert_eq!(bk, k);
                    let val = potential[idx] + if i == j { states[i].0.energy_au } else { 0.0 };
                    h[(i, j)] = val;
                    h[(j, i)] = val;
                }
                let (_, c) = crate::linalg::symmetric_eigen(&h);
                let occ = states.iter().filter(|s| s.1).count();
                for (idx, &(_, i, j)) in pairs.iter().enumerate().filter(|(_, p)| p.0 == k) {
                    next[idx] = (0..occ).map(|v| c[(i, v)] * c[(j, v)]).sum();
                }
            }
            let err = rho.iter().zip(&next).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
            if err < 4e-15 {
                let alpha = -(0..n)
                    .map(|k| {
                        if pairs[k].1 == pairs[k].2 {
                            d[k] * next[k]
                        } else {
                            2.0 * d[k] * next[k]
                        }
                    })
                    .sum::<f64>();
                let mut out = [alpha, 0.0, 0.0];
                for (idx, &p) in pairs.iter().enumerate() {
                    let (u, v) = substates(p);
                    if u.1 != 1 || blocks[p.0].1[p.1].1 || blocks[p.0].1[p.2].1 {
                        continue;
                    }
                    let (line, ref_u, ref_v) = if u.0.kappa == -1 {
                        (v.0.kappa, v, u)
                    } else if v.0.kappa == -1 {
                        (u.0.kappa, u, v)
                    } else {
                        continue;
                    };
                    if line == 1 || line == -2 {
                        let first =
                            |k| &df.spectrum[&k][df.n_core_by_kappa.get(&k).copied().unwrap_or(0)];
                        if std::ptr::eq(ref_u.0, first(line)) && std::ptr::eq(ref_v.0, first(-1)) {
                            out[if line == 1 { 1 } else { 2 }] =
                                potential[idx] / we(ref_u, 1, ref_v);
                        }
                    }
                }
                return out;
            }
            for (r, v) in rho.iter_mut().zip(next) {
                *r = 0.4 * *r + 0.6 * v;
            }
        }
        panic!("finite field SCF did not converge");
    };
    let derivative = |h| {
        let plus = field(h);
        let minus = field(-h);
        std::array::from_fn::<_, 3, _>(|i| (plus[i] - minus[i]) / (2.0 * h))
    };
    let coarse = derivative(0.001);
    let fine = derivative(0.0005);
    std::array::from_fn(|i| (4.0 * fine[i] - coarse[i]) / 3.0)
}

#[test]
fn test_gaunt_spin_orbital_oracle() {
    for (z, mass) in [(3, 7), (11, 23)] {
        let mut cfg = DcbConfig::coulomb_only(z, Some(mass), 1);
        cfg.breit_mode = crate::dcb::breit::BreitMode::GauntOnly;
        cfg.breit_in_scf = true;
        cfg.r_max = 22.0;
        cfg.n_spans = 12;
        cfg.order_k = 7;
        cfg.n_gauss = 8;
        cfg.l_max = 1;
        let mut df = DiracFockAtom::solve(cfg);
        // Use identical finite positive-energy spaces in the two linear systems.
        for (kap, spec) in &mut df.spectrum {
            spec.truncate(df.n_core_by_kappa.get(kap).copied().unwrap_or(0) + 1);
        }
        let now = std::time::Instant::now();
        let ws = Rpa4cWorkspace::new_with_gaunt(&df, 1);
        let coul_ws = Rpa4cWorkspace::new(&df, 1);
        let mut exc = Vec::new();
        for a in &df.core_orbitals {
            for (&kap, spec) in &df.spectrum {
                for v in spec.iter().skip(df.n_core_by_kappa.get(&kap).copied().unwrap_or(0)) {
                    if ck_j(v.l, v.j, a.l, a.j, 1).abs() < 1e-14 {
                        continue;
                    }
                    let mmax = (2.0 * a.j.min(v.j)) as i32;
                    for m in (-mmax..=mmax).step_by(2) {
                        exc.push(((v, m), (a, m)));
                    }
                }
            }
        }
        let dip = |i: Substate, a: Substate| we(i, 1, a) * df.reduced_e1_df(i.0, a.0);
        let induced = |i, a, u, b| {
            let forward = integral(&df, i, b, a, u) - integral(&df, i, b, u, a);
            let backward = integral(&df, i, u, a, b) - integral(&df, i, u, b, a);
            [forward + backward, forward - backward]
        };
        let n = exc.len();
        let mut even = Mat::<f64>::zeros(n, n);
        let mut odd = Mat::<f64>::zeros(n, n);
        for col in 0..n {
            for row in 0..n {
                let (i, a) = exc[row];
                let (u, b) = exc[col];
                let [e, o] = induced(i, a, u, b);
                let de = if row == col { i.0.energy_au - a.0.energy_au } else { 0.0 };
                even[(row, col)] = de + e;
                odd[(row, col)] = de + o;
            }
        }
        let rhs = Col::from_fn(2 * n, |j| if j < n { -dip(exc[j].0, exc[j].1) } else { 0.0 });
        let lowest = |k| &df.spectrum[&k][df.n_core_by_kappa.get(&k).copied().unwrap_or(0)];
        let a = (lowest(-1), 1);
        let ff = finite_field(&df);
        let static_sol = ws.solve_real(0.0, None);
        let static_response = [
            static_sol.alpha_core_au,
            static_sol.reduced_matrix_element(&df, lowest(1), lowest(-1)),
            static_sol.reduced_matrix_element(&df, lowest(-2), lowest(-1)),
        ];
        let ff_defect = std::array::from_fn::<_, 3, _>(|i| ff[i] - static_response[i]);
        eprintln!("Gaunt {mass} Z={z} self-consistent finite-field defects [alpha_core,D1,D2]={ff_defect:?}");
        assert!(ff_defect.iter().all(|e| e.abs() < 1e-9));
        for omega in [0.0, 0.06] {
            let h = Mat::from_fn(2 * n, 2 * n, |r, c| match (r < n, c < n) {
                (true, true) => even[(r, c)],
                (false, false) => odd[(r - n, c - n)],
                _ if r.abs_diff(c) == n => -omega,
                _ => 0.0,
            });
            let x = crate::linalg::lu_solve_vec(&h, &rhs).unwrap();
            let alpha = 2.0 * (0..n).map(|j| rhs[j] * x[j]).sum::<f64>();
            let sol = ws.solve_real(omega, None);
            let coul = coul_ws.solve_real(omega, None);
            assert!(sol.converged);
            if omega == 0.0 {
                // For an s1/2 valence level the q=0 sum at m=1/2 is scalar.
                // Including occupied p spinors with their negative energy gaps
                // gives the core-valence Pauli counterterm.
                let mut total = alpha;
                for spinor in df
                    .spectrum
                    .iter()
                    .flat_map(|(kap, spec)| {
                        spec.iter().skip(df.n_core_by_kappa.get(kap).copied().unwrap_or(0))
                    })
                    .chain(&df.core_orbitals)
                    .filter(|s| s.l == 1)
                {
                    let i = (spinor, 1);
                    let bare = dip(i, a);
                    let dressed = bare
                        + (0..n).map(|j| induced(i, a, exc[j].0, exc[j].1)[0] * x[j]).sum::<f64>();
                    total += 2.0 * bare * dressed / (i.0.energy_au - a.0.energy_au);
                }
                let total_defect = static_pol_df_rpa_4c(&df, &sol, a.0) - total;
                eprintln!(
                    "Gaunt {mass} Z={z} total static alpha={total:.12} defect={total_defect:.3e}"
                );
                assert!(total_defect.abs() < 1e-10);
            }
            for k in [1, -2] {
                let i = (lowest(k), 1);
                let mut d = [dip(i, a), 0.0];
                for j in 0..n {
                    let [e, o] = induced(i, a, exc[j].0, exc[j].1);
                    d[0] += e * x[j];
                    d[1] += o * x[n + j];
                }
                let d = d.map(|v| v / we(i, 1, a));
                let (e, o) = sol.apply_to_spinor_even_odd(&df, i.0.l, i.0.j, a.0);
                let [de, do_] = [e, o].map(|(p, q)| {
                    (0..df.grid.n_quad())
                        .map(|j| df.grid.w[j] * (p[j] * i.0.p[j] + q[j] * i.0.q[j]))
                        .sum::<f64>()
                });
                let dc = coul.reduced_matrix_element(&df, i.0, a.0);
                eprintln!("Gaunt {mass} Z={z} w={omega} k={k} alpha={alpha:.12} alpha_err={:.3e} D={:.12} D_err={:.3e} odd_err={:.3e} Coulomb controls dAlpha={:.3e} dD={:.3e} elapsed={:?}",sol.alpha_core_au-alpha,d[0],de-d[0],do_-d[1],coul.alpha_core_au-alpha,dc-d[0],now.elapsed());
                assert!(
                    (de - d[0]).abs() < 1e-10
                        && (do_ - d[1]).abs() < 1e-10
                        && (alpha - sol.alpha_core_au).abs() < 1e-10
                );
                assert!((dc - d[0]).abs() > 1e-10 && (coul.alpha_core_au - alpha).abs() > 1e-10);
            }
        }
    }
}
