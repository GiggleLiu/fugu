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

#[test]
fn test_single_atom_stark_model_matches_dressed_energy() {
    let rb = AlkaliAtom::new(load_atom("85Rb").unwrap()).unwrap();
    let model = SingleAtomStarkModel::new(&rb, 41, 2, 2.5, 0.5, 2, 5);
    for &ef in &[0.0, 0.02, 0.08, 0.25] {
        let fast = model.energy_au(ef);
        let direct = single_atom_dressed_energy_au(&rb, 41, 2, 2.5, 0.5, ef, 0.0, 2, 5);
        assert!(
            (fast - direct).abs() < 1.0e-14,
            "Stark model mismatch at E={ef} V/cm: fast={fast:.15}, direct={direct:.15}"
        );
    }

    // Valid lower-n D state with n0 < n_base(0) (40Ca+ 3D5/2 has n0=3 while n_base(0)=4):
    // both dn = 2 and dn = 0 must include the target state and track its energy smoothly.
    let ca_plus = AlkaliAtom::new(load_atom("40Ca+").unwrap()).unwrap();
    let e0_3d = ca_plus.energy_au(3, 2, 2.5);
    let m_dn0 = SingleAtomStarkModel::new(&ca_plus, 3, 2, 2.5, 0.5, 0, 4);
    assert!((m_dn0.energy_au(100.0) - e0_3d).abs() < 1.0e-12);
    let m_dn2 = SingleAtomStarkModel::new(&ca_plus, 3, 2, 2.5, 0.5, 2, 4);
    let e_small_field = m_dn2.energy_au(10.0);
    assert!(
        (e_small_field - e0_3d).abs() < 1.0e-8,
        "40Ca+ 3D5/2 small-field Stark energy jumped off target: e0={e0_3d:.12}, e={e_small_field:.12}"
    );
}
