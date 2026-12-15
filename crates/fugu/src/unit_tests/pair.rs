use super::*;
use crate::atoms::load_atom;

#[test]
fn test_pair_inversion_exchange_symmetry_octupole_and_forster_cancellation() {
    let li = AlkaliAtom::new(load_atom("7Li").unwrap()).unwrap();
    let ad = li.data.alpha_d_core_au.value;
    let z_net = li.data.z_net_f();
    let (n0, l0, j0, m0) = (25usize, 2usize, 1.5f64, 1.5f64);
    let key0 = SingleStateKey::new(n0, l0, j0, m0);
    let e0 = li.energy_au(n0, l0, j0);
    let nu0 = li.level(n0, l0, j0).nu;

    // 1. Verify exact P_ex = I_elec * P_12 symmetry reduction against full unsymmetrized
    //    order-5 Hamiltonian (V_11 + V_12 + V_21 + V_22 + V_13 + V_31) at theta = 0 and 37 deg.
    let mut rad_a = RydbergRadialCache::new(ad, z_net);
    let mut rad_b = RydbergRadialCache::new(ad, z_net);
    let mut singles: Vec<(SingleStateKey, f64, f64)> = Vec::new();
    for l in 1..=3 {
        for j in [l as f64 - 0.5, l as f64 + 0.5] {
            let j2 = (2.0 * j).round() as i32;
            for n in n0 - 1..=n0 + 1 {
                let lv = li.level(n, l, j);
                let e = lv.energy_au;
                let mut m2 = -j2;
                while m2 <= j2 {
                    singles.push((SingleStateKey { n, l, j2, m2 }, lv.nu, e));
                    m2 += 2;
                }
            }
        }
    }
    let de_max = 1_500.0 / HA_TO_MHZ;
    let de_odd_max = 25_000.0 / HA_TO_MHZ;
    let mut full_basis = vec![PairBasisState {
        key: PairBasisKey { a: key0, b: key0 },
        nu1: nu0,
        nu2: nu0,
        defect_au: 0.0,
    }];
    let mut sym_basis = full_basis.clone();
    let mut n_odd_pairs = 0usize;
    for &(ka, nua, ea) in &singles {
        for &(kb, nub, eb) in &singles {
            if ka > kb || ka.m2 + kb.m2 != 6 || (ka == key0 && kb == key0) {
                continue;
            }
            let def = (ea + eb) - 2.0 * e0;
            let is_odd_parity = !(ka.l + kb.l).is_multiple_of(2);
            // Explicitly include symmetric partner pairs (ka,kb) & (kb,ka) with odd l_A + l_B
            // so V_{1,2}+V_{2,1} is nonzero and the (-1)^{l_A+l_B} inversion-exchange sign is tested.
            let keep = if is_odd_parity {
                def.abs() <= de_odd_max && (ka.n == n0 || kb.n == n0) && n_odd_pairs < 16
            } else {
                def.abs() <= de_max
            };
            if keep {
                let ps = PairBasisState {
                    key: PairBasisKey { a: ka, b: kb },
                    nu1: nua,
                    nu2: nub,
                    defect_au: def,
                };
                full_basis.push(ps.clone());
                sym_basis.push(ps);
                if ka != kb {
                    full_basis.push(PairBasisState {
                        key: PairBasisKey { a: kb, b: ka },
                        nu1: nub,
                        nu2: nua,
                        defect_au: def,
                    });
                }
                if is_odd_parity {
                    n_odd_pairs += 1;
                }
            }
        }
    }
    assert!(n_odd_pairs >= 8, "expected odd l_A+l_B pairs to test V_12+V_21, got {n_odd_pairs}");
    let r_au = 0.8 / A0_UM;
    let inv_r3 = 1.0 / r_au.powi(3);
    let inv_r4 = inv_r3 / r_au;
    let inv_r5 = inv_r4 / r_au;

    // Verify V_{1,2} + V_{2,1} is genuinely nonzero between (25D, 25D) and odd-parity states.
    let max_v12_odd = full_basis
        .iter()
        .skip(1)
        .filter(|s| !(s.key.a.l + s.key.b.l).is_multiple_of(2))
        .map(|s| {
            (pair_multipole_me(&full_basis[0], s, 1, 2, 0.0, &mut rad_a, &mut rad_b)
                + pair_multipole_me(&full_basis[0], s, 2, 1, 0.0, &mut rad_a, &mut rad_b))
            .abs()
                * inv_r4
                * HA_TO_MHZ
        })
        .fold(0.0_f64, f64::max);
    assert!(
        max_v12_odd > 0.1,
        "expected nonzero dipole-quadrupole coupling (>0.1 MHz) on odd-parity pairs, got {max_v12_odd}"
    );

    for &theta_deg in &[0.0_f64, 37.0_f64] {
        let th = theta_deg * PI / 180.0;
        let mut eval_full_v = |s1: &PairBasisState, s2: &PairBasisState| -> f64 {
            let v11 = pair_multipole_me(s1, s2, 1, 1, th, &mut rad_a, &mut rad_b);
            let v12 = pair_multipole_me(s1, s2, 1, 2, th, &mut rad_a, &mut rad_b);
            let v21 = pair_multipole_me(s1, s2, 2, 1, th, &mut rad_a, &mut rad_b);
            let v22 = pair_multipole_me(s1, s2, 2, 2, th, &mut rad_a, &mut rad_b);
            let v13 = pair_multipole_me(s1, s2, 1, 3, th, &mut rad_a, &mut rad_b);
            let v31 = pair_multipole_me(s1, s2, 3, 1, th, &mut rad_a, &mut rad_b);
            v11 * inv_r3 + (v12 + v21) * inv_r4 + (v22 + v13 + v31) * inv_r5
        };

        let nf = full_basis.len();
        let mut hf = Mat::<f64>::zeros(nf, nf);
        for i in 0..nf {
            hf[(i, i)] = full_basis[i].defect_au + eval_full_v(&full_basis[i], &full_basis[i]);
            for j in (i + 1)..nf {
                let v = eval_full_v(&full_basis[i], &full_basis[j]);
                hf[(i, j)] = v;
                hf[(j, i)] = v;
            }
        }
        let (evf, vecf) = crate::linalg::symmetric_eigen(&hf);
        let bf =
            (0..nf).max_by(|&a, &b| vecf[(0, a)].powi(2).total_cmp(&vecf[(0, b)].powi(2))).unwrap();

        let ns = sym_basis.len();
        let mut hs = Mat::<f64>::zeros(ns, ns);
        for i in 0..ns {
            let si = &sym_basis[i];
            let sym_i = si.key.a == si.key.b;
            let sgn_i = if (si.key.a.l + si.key.b.l).is_multiple_of(2) { 1.0 } else { -1.0 };
            let vd = if sym_i {
                eval_full_v(si, si)
            } else {
                let sw = PairBasisState {
                    key: PairBasisKey { a: si.key.b, b: si.key.a },
                    nu1: si.nu2,
                    nu2: si.nu1,
                    defect_au: si.defect_au,
                };
                eval_full_v(si, si) + sgn_i * eval_full_v(si, &sw)
            };
            hs[(i, i)] = si.defect_au + vd;
            for j in (i + 1)..ns {
                let sj = &sym_basis[j];
                let sym_j = sj.key.a == sj.key.b;
                let sgn_j = if (sj.key.a.l + sj.key.b.l).is_multiple_of(2) { 1.0 } else { -1.0 };
                let v = if sym_i && sym_j {
                    eval_full_v(si, sj)
                } else if sym_i || sym_j {
                    std::f64::consts::SQRT_2 * eval_full_v(si, sj)
                } else {
                    let sw = PairBasisState {
                        key: PairBasisKey { a: sj.key.b, b: sj.key.a },
                        nu1: sj.nu2,
                        nu2: sj.nu1,
                        defect_au: sj.defect_au,
                    };
                    eval_full_v(si, sj) + sgn_j * eval_full_v(si, &sw)
                };
                hs[(i, j)] = v;
                hs[(j, i)] = v;
            }
        }
        let (evs, vecs) = crate::linalg::symmetric_eigen(&hs);
        let bs =
            (0..ns).max_by(|&a, &b| vecs[(0, a)].powi(2).total_cmp(&vecs[(0, b)].powi(2))).unwrap();
        let diff_mhz = (evf[bf] - evs[bs]).abs() * HA_TO_MHZ;
        assert!(
            diff_mhz < 1.0e-10,
            "P_ex symmetry mismatch at theta={theta_deg}: full={:.12} sym={:.12} diff={diff_mhz:.2e} MHz",
            evf[bf] * HA_TO_MHZ,
            evs[bs] * HA_TO_MHZ
        );
    }

    // The same 25F5/2 pair has weak cancellation at 90 degrees and strong cancellation at zero.
    let transverse = compute_pair_interaction(&li, 25, 3, 2.5, 2.5, 90.0, 0.8, 1.6, 2, 2.0, 2);
    let axial = compute_pair_interaction(&li, 25, 3, 2.5, 2.5, 0.0, 0.8, 1.6, 2, 2.0, 2);
    assert!(
        transverse.forster_cancellation_factor < 1.5,
        "transverse 25F5/2 cancellation factor should be near one: {:.2}",
        transverse.forster_cancellation_factor
    );
    assert!(
        axial.forster_cancellation_factor > 5.0,
        "axial 25F5/2 cancellation factor should flag strong cancellation: {:.2}",
        axial.forster_cancellation_factor
    );
}

fn reference_stark_energy_au(
    atom: &AlkaliAtom,
    state: (usize, usize, f64, f64),
    e_field_v_cm: f64,
    dn: usize,
    l_max: usize,
) -> f64 {
    let (n0, l0, j0, mj) = state;
    let e0 = atom.energy_au(n0, l0, j0);
    if e_field_v_cm.abs() < 1.0e-12 {
        return e0;
    }
    let ef_au = e_field_v_cm / crate::constants::E_AU_V_PER_CM;
    let ad = atom.data.alpha_d_core_au.value;
    let l_hi = l_max;
    let n_min_basis = (0..=l_hi).map(|l| atom.data.n_base(l)).min().unwrap_or(1);
    let n_lo = n0.saturating_sub(dn).max(n_min_basis).min(n0);
    let n_hi = n0 + dn;
    let z_net = atom.data.z_net_f();

    let mut basis = Vec::new();
    let mut target_idx = None;
    for n in n_lo..=n_hi {
        for l in 0..=l_hi.min(n - 1) {
            let js: &[f64] = if l == 0 { &[0.5] } else { &[l as f64 - 0.5, l as f64 + 0.5] };
            for &j in js {
                if mj.abs() <= j + 1.0e-9 && n >= atom.data.n_base(l) {
                    let e_au = atom.energy_au(n, l, j);
                    let nu = z_net / (-2.0 * e_au).max(1.0e-12).sqrt();
                    if n == n0 && l == l0 && (j - j0).abs() < 1.0e-6 {
                        target_idx = Some(basis.len());
                    }
                    basis.push((l, j, e_au, nu));
                }
            }
        }
    }
    let target_idx = target_idx.expect("target state present in independent reference basis");
    let dim = basis.len();
    let mut h = Mat::<f64>::zeros(dim, dim);
    for (i, &(l1, j1, e_au, nu1)) in basis.iter().enumerate() {
        h[(i, i)] = e_au - e0;
        for (k, &(l2, j2, _, nu2)) in basis.iter().enumerate().skip(i + 1) {
            if l1.abs_diff(l2) == 1 && (j1 - j2).abs() <= 1.0 + 1.0e-9 {
                let ang = crate::angular::angular_e1_me(l1, j1, mj, l2, j2, mj, 0);
                if ang.abs() > 1.0e-12 {
                    let v = ef_au
                        * ang
                        * crate::numerov::radial_e1_rydberg_znet(nu1, l1, nu2, l2, ad, z_net);
                    h[(i, k)] = v;
                    h[(k, i)] = v;
                }
            }
        }
    }
    let (vals, vecs) = crate::linalg::symmetric_eigen(&h);
    let best = (0..dim)
        .max_by(|&a, &b| vecs[(target_idx, a)].powi(2).total_cmp(&vecs[(target_idx, b)].powi(2)))
        .unwrap();
    e0 + vals[best]
}

#[test]
fn test_single_atom_stark_model_matches_dressed_energy() {
    let rb = AlkaliAtom::new(load_atom("85Rb").unwrap()).unwrap();
    let model = SingleAtomStarkModel::new(&rb, 41, 2, 2.5, 0.5, 2, 5);
    assert!(model.has_target());
    for &ef in &[0.0, 0.02, 0.08, 0.25] {
        let fast = model.energy_au(ef);
        let oracle = reference_stark_energy_au(&rb, (41, 2, 2.5, 0.5), ef, 2, 5);
        assert!(
            (fast - oracle).abs() < 1.0e-14,
            "Stark model mismatch at E={ef} V/cm: fast={fast:.15}, oracle={oracle:.15}"
        );
    }

    // Valid lower-n D state with n0 < n_base(0) (40Ca+ 3D5/2 has n0=3 while n_base(0)=4):
    // both dn = 2 and dn = 0 must include the target state and match the independent oracle.
    let ca_plus = AlkaliAtom::new(load_atom("40Ca+").unwrap()).unwrap();
    let e0_3d = ca_plus.energy_au(3, 2, 2.5);
    let m_dn0 = SingleAtomStarkModel::new(&ca_plus, 3, 2, 2.5, 0.5, 0, 4);
    assert!(m_dn0.has_target());
    assert!((m_dn0.energy_au(100.0) - e0_3d).abs() < 1.0e-12);
    let m_dn2 = SingleAtomStarkModel::new(&ca_plus, 3, 2, 2.5, 0.5, 2, 4);
    assert!(m_dn2.has_target());
    let e_fast = m_dn2.energy_au(10.0);
    let e_oracle = reference_stark_energy_au(&ca_plus, (3, 2, 2.5, 0.5), 10.0, 2, 4);
    assert!((e_fast - e_oracle).abs() < 1.0e-14);
    assert!((e_fast - e0_3d).abs() < 1.0e-8);

    // Invalid magnetic projections (|mj| > j or non-quantized mj = 0.0 for half-integer j)
    // must not panic and must report has_target() == false.
    let invalid = SingleAtomStarkModel::new(&rb, 41, 0, 0.5, 1.5, 2, 5);
    assert!(!invalid.has_target());
    assert_eq!(invalid.energy_au(0.1), rb.energy_au(41, 0, 0.5));
    let non_quantized = SingleAtomStarkModel::new(&rb, 41, 0, 0.5, 0.0, 2, 5);
    assert!(!non_quantized.has_target());
    assert_eq!(non_quantized.energy_au(0.1), rb.energy_au(41, 0, 0.5));
    let stark_empty = crate::fields::compute_stark_map(&rb, 41, 0, 0.5, 0.0, 0.0, 0.1, 2, 2, 5);
    assert_eq!(stark_empty.basis_size, 0);
    let zeeman_empty = crate::fields::compute_zeeman_map(&rb, 41, 0, 0.5, 0.0, 0.0, 10.0, 2, 2);
    assert_eq!(zeeman_empty.basis_size, 0);

    // Zero principal quantum number must not underflow `n - 1`, and huge `l_max` must stay bounded.
    assert_eq!(
        crate::fields::compute_stark_map(&rb, 0, 0, 0.5, 0.5, 0.0, 0.1, 2, 0, 10).basis_size,
        0
    );
    assert_eq!(
        crate::fields::compute_zeeman_map(&rb, 0, 0, 0.5, 0.5, 0.0, 10.0, 2, 2).basis_size,
        0
    );
    assert!(!SingleAtomStarkModel::new(&rb, 0, 0, 0.5, 0.5, 0, 10_000_000).has_target());
    let huge_lmax = SingleAtomStarkModel::new(&ca_plus, 3, 2, 2.5, 0.5, 0, 10_000_000);
    assert!(huge_lmax.has_target());
    assert!((huge_lmax.energy_au(100.0) - e0_3d).abs() < 1.0e-12);

    // Explicit `l_max` must be honored strictly (never silently expanded), enabling convergence
    // studies (`40P3/2 --l-max 1` excludes D states), while `l_max = l0 + 1` couples stretched 70H11/2.
    let p_lmax1 = crate::fields::compute_stark_map(&rb, 40, 1, 1.5, 0.5, 0.0, 0.05, 2, 1, 1);
    let p_lmax2 = crate::fields::compute_stark_map(&rb, 40, 1, 1.5, 0.5, 0.0, 0.05, 2, 1, 2);
    assert!(p_lmax1.basis_size > 0 && p_lmax1.basis_size < p_lmax2.basis_size);
    assert!((p_lmax1.alpha_dc_au - p_lmax2.alpha_dc_au).abs() > 1.0);
    let m_p_l1 = SingleAtomStarkModel::new(&rb, 40, 1, 1.5, 0.5, 1, 1);
    let m_p_l2 = SingleAtomStarkModel::new(&rb, 40, 1, 1.5, 0.5, 1, 2);
    let e0_40p = rb.energy_au(40, 1, 1.5);
    assert!(
        ((m_p_l1.energy_au(0.05) - e0_40p) * crate::constants::HA_TO_MHZ
            - p_lmax1.points[1].energy_shift_mhz)
            .abs()
            < 1.0e-9
    );
    assert!(
        ((m_p_l2.energy_au(0.05) - e0_40p) * crate::constants::HA_TO_MHZ
            - p_lmax2.points[1].energy_shift_mhz)
            .abs()
            < 1.0e-9
    );
    assert!((m_p_l1.energy_au(0.05) - m_p_l2.energy_au(0.05)).abs() > 1.0e-12);
    assert!(!SingleAtomStarkModel::new(&rb, 70, 5, 5.5, 5.5, 1, 4).has_target());
    assert_eq!(
        crate::fields::compute_stark_map(&rb, 70, 5, 5.5, 5.5, 0.0, 0.05, 2, 1, 4).basis_size,
        0
    );
    let stretched_stark =
        crate::fields::compute_stark_map(&rb, 70, 5, 5.5, 5.5, 0.0, 0.05, 2, 1, 6);
    assert!(stretched_stark.basis_size >= 2);
    assert!(
        stretched_stark.alpha_dc_au.abs() > 1.0,
        "expected nonzero DC polarizability for stretched 70H11/2, got {}",
        stretched_stark.alpha_dc_au
    );
    assert!(
        stretched_stark.points[1].energy_shift_mhz.abs() > 1.0e-6,
        "expected nonzero Stark shift for stretched 70H11/2"
    );
}
