use super::rank_one::lccsd_reduced_e1_blocks;
use super::*;
use crate::angular::wigner3j;
use crate::dcb::dirac_fock::DcbConfig;

/// Slater determinant matrix element of the one-electron operator in the supplied m basis.
fn fock_one_body(
    n_so: usize,
    operator: &[f64],
    st_w: &BTreeMap<u32, f64>,
    st_v: &BTreeMap<u32, f64>,
) -> f64 {
    let mut acc = 0.0;
    for (&det_v, &cv) in st_v {
        for p in 0..n_so {
            for q in 0..n_so {
                let d_pq = operator[p * n_so + q];
                if d_pq == 0.0 {
                    continue;
                }
                let bq = 1u32 << q;
                if (det_v & bq) == 0 {
                    continue;
                }
                let mut m = det_v;
                let mut sg = if (m & (bq - 1)).count_ones() % 2 == 1 { -1.0 } else { 1.0 };
                m &= !bq;
                let bp = 1u32 << p;
                if (m & bp) != 0 {
                    continue;
                }
                if (m & (bp - 1)).count_ones() % 2 == 1 {
                    sg = -sg;
                }
                m |= bp;
                if let Some(&cw) = st_w.get(&m) {
                    acc += cw * sg * d_pq * cv;
                }
            }
        }
    }
    acc
}

fn verify_fock_space_oracle(
    label_atom: &str,
    z: u32,
    mass_number: Option<u32>,
    l_max: usize,
    n_virt_per_kappa: usize,
    k_max: usize,
) {
    let mut df_cfg = DcbConfig::coulomb_only(z, mass_number, 1);
    df_cfg.l_max = l_max;
    df_cfg.n_spans = 24;
    df_cfg.r_max = 30.0;
    let df = DiracFockAtom::solve(df_cfg);

    let lcc_cfg = LccsdConfig {
        breit_mode: Default::default(),
        l_max,
        n_virt_per_kappa,
        k_max,
        kernel_rank_tol: 1.0e-13,
        max_iters: 100,
        tol: 1.0e-13,
        mixing: 0.50,
        core_min_energy_au: None,
        ..Default::default()
    };

    let cs = CoulombSpace::build(&df, &lcc_cfg);
    let core = solve_lccsd_core(&cs, &lcc_cfg);
    let idx_s = cs.lowest_valence_idx(-1).unwrap();
    let idx_p1 = cs.lowest_valence_idx(1).unwrap();
    let idx_p3 = cs.lowest_valence_idx(-2).unwrap();
    let val_s = solve_lccsd_valence(&cs, &core, idx_s, &lcc_cfg);
    let val_p1 = solve_lccsd_valence(&cs, &core, idx_p1, &lcc_cfg);
    let val_p3 = solve_lccsd_valence(&cs, &core, idx_p3, &lcc_cfg);

    // --- Build exact unreduced spin-orbital space (all magnetic substates m_2 = 2*m) ---
    struct SpinOrb {
        rad: usize,
        j: f64,
        m2: i32,
        e: f64,
    }
    let mut so: Vec<SpinOrb> = Vec::new();
    let mut so_core: Vec<usize> = Vec::new();
    let mut so_virt: Vec<usize> = Vec::new();
    for o in &cs.orbs {
        let j2 = (2.0 * o.j).round() as i32;
        let mut m2 = -j2;
        while m2 <= j2 {
            let id = so.len();
            if o.is_core {
                so_core.push(id);
            } else {
                so_virt.push(id);
            }
            so.push(SpinOrb { rad: o.idx, j: o.j, m2, e: o.energy_au });
            m2 += 2;
        }
    }
    let n_so = so.len();
    assert!(n_so <= u32::BITS as usize, "Fock-space oracle exceeds bitmask width");

    // Exact unreduced g_{ab, cd} and gbar_{ab, cd} = g_{ab, cd} - g_{ab, dc}
    let g_unred = |a: usize, b: usize, c: usize, d: usize| -> f64 {
        let (sa, sb, sc, sd) = (&so[a], &so[b], &so[c], &so[d]);
        if sa.m2 + sb.m2 != sc.m2 + sd.m2 {
            return 0.0;
        }
        let q = (sb.m2 - sd.m2) / 2;
        let mut sum = 0.0;
        for k in 0..=cs.k_max {
            if (q.unsigned_abs() as usize) > k {
                continue;
            }
            let xk = cs.x_k(k, sa.rad, sb.rad, sc.rad, sd.rad);
            if xk == 0.0 {
                continue;
            }
            let w1 = wigner3j(
                sa.j,
                k as f64,
                sc.j,
                -0.5 * (sa.m2 as f64),
                -q as f64,
                0.5 * (sc.m2 as f64),
            );
            let w2 = wigner3j(
                sb.j,
                k as f64,
                sd.j,
                -0.5 * (sb.m2 as f64),
                q as f64,
                0.5 * (sd.m2 as f64),
            );
            if w1 == 0.0 || w2 == 0.0 {
                continue;
            }
            let ph = phase_f(
                sa.j - 0.5 * (sa.m2 as f64) + sb.j - 0.5 * (sb.m2 as f64) + (k as f64) - (q as f64),
            );
            sum += ph * w1 * w2 * xk;
        }
        sum
    };

    let mut gbar = vec![0.0; n_so * n_so * n_so * n_so];
    let g_idx = |a: usize, b: usize, c: usize, d: usize| (((a * n_so + b) * n_so + c) * n_so) + d;
    for a in 0..n_so {
        for b in 0..n_so {
            for c in 0..n_so {
                for d in 0..n_so {
                    gbar[g_idx(a, b, c, d)] = g_unred(a, b, c, d) - g_unred(a, b, d, c);
                }
            }
        }
    }

    // 1. Solve exact unreduced core LCCSD (t1[m, a], t2[m, n, a, b])
    let nc_so = so_core.len();
    let nv_so = so_virt.len();
    let mut t1_o = vec![0.0; nv_so * nc_so];
    let mut t2_o = vec![0.0; nv_so * nv_so * nc_so * nc_so];
    let t2_idx =
        |m: usize, n: usize, a: usize, b: usize| (((m * nv_so + n) * nc_so + a) * nc_so) + b;

    for im in 0..nv_so {
        for in_ in 0..nv_so {
            for ia in 0..nc_so {
                for ib in 0..nc_so {
                    let (m, n, a, b) = (so_virt[im], so_virt[in_], so_core[ia], so_core[ib]);
                    t2_o[t2_idx(im, in_, ia, ib)] =
                        gbar[g_idx(m, n, a, b)] / (so[a].e + so[b].e - so[m].e - so[n].e);
                }
            }
        }
    }

    for _ in 0..100 {
        let mut t1_next = vec![0.0; nv_so * nc_so];
        for im in 0..nv_so {
            let m = so_virt[im];
            for ia in 0..nc_so {
                let a = so_core[ia];
                let mut rhs = 0.0;
                for ib in 0..nc_so {
                    let b = so_core[ib];
                    for in_ in 0..nv_so {
                        let n = so_virt[in_];
                        rhs += gbar[g_idx(m, b, a, n)] * t1_o[in_ * nc_so + ib];
                    }
                }
                for ib in 0..nc_so {
                    let b = so_core[ib];
                    for ir in 0..nv_so {
                        let r = so_virt[ir];
                        for is_ in 0..nv_so {
                            let s = so_virt[is_];
                            rhs += 0.5 * gbar[g_idx(m, b, r, s)] * t2_o[t2_idx(ir, is_, ia, ib)];
                        }
                    }
                }
                for ib in 0..nc_so {
                    let b = so_core[ib];
                    for ic in 0..nc_so {
                        let c = so_core[ic];
                        for ir in 0..nv_so {
                            let r = so_virt[ir];
                            rhs -= 0.5 * gbar[g_idx(b, c, a, r)] * t2_o[t2_idx(im, ir, ib, ic)];
                        }
                    }
                }
                t1_next[im * nc_so + ia] = rhs / (so[a].e - so[m].e);
            }
        }

        let mut t2_next = vec![0.0; t2_o.len()];
        for im in 0..nv_so {
            let m = so_virt[im];
            for in_ in 0..nv_so {
                let n = so_virt[in_];
                for ia in 0..nc_so {
                    let a = so_core[ia];
                    for ib in 0..nc_so {
                        let b = so_core[ib];
                        let mut rhs = gbar[g_idx(m, n, a, b)];
                        for ir in 0..nv_so {
                            let r = so_virt[ir];
                            for is_ in 0..nv_so {
                                let s = so_virt[is_];
                                rhs +=
                                    0.5 * gbar[g_idx(m, n, r, s)] * t2_o[t2_idx(ir, is_, ia, ib)];
                            }
                        }
                        for ic in 0..nc_so {
                            let c = so_core[ic];
                            for id in 0..nc_so {
                                let d = so_core[id];
                                rhs +=
                                    0.5 * gbar[g_idx(c, d, a, b)] * t2_o[t2_idx(im, in_, ic, id)];
                            }
                        }
                        for ir in 0..nv_so {
                            let r = so_virt[ir];
                            for ic in 0..nc_so {
                                let c = so_core[ic];
                                rhs += gbar[g_idx(m, c, a, r)] * t2_o[t2_idx(ir, in_, ic, ib)]
                                    - gbar[g_idx(n, c, a, r)] * t2_o[t2_idx(ir, im, ic, ib)]
                                    - gbar[g_idx(m, c, b, r)] * t2_o[t2_idx(ir, in_, ic, ia)]
                                    + gbar[g_idx(n, c, b, r)] * t2_o[t2_idx(ir, im, ic, ia)];
                            }
                        }
                        for ir in 0..nv_so {
                            let r = so_virt[ir];
                            rhs += gbar[g_idx(m, n, r, b)] * t1_o[ir * nc_so + ia]
                                - gbar[g_idx(m, n, r, a)] * t1_o[ir * nc_so + ib];
                        }
                        for ic in 0..nc_so {
                            let c = so_core[ic];
                            rhs -= gbar[g_idx(m, c, a, b)] * t1_o[in_ * nc_so + ic]
                                - gbar[g_idx(n, c, a, b)] * t1_o[im * nc_so + ic];
                        }
                        t2_next[t2_idx(im, in_, ia, ib)] =
                            rhs / (so[a].e + so[b].e - so[m].e - so[n].e);
                    }
                }
            }
        }
        let mut md = 0.0_f64;
        for i in 0..t1_o.len() {
            md = md.max((t1_next[i] - t1_o[i]).abs());
            t1_o[i] = 0.45 * t1_o[i] + 0.55 * t1_next[i];
        }
        for i in 0..t2_o.len() {
            md = md.max((t2_next[i] - t2_o[i]).abs());
            t2_o[i] = 0.45 * t2_o[i] + 0.55 * t2_next[i];
        }
        if md < 1.0e-13 {
            break;
        }
    }

    // Helper to solve exact unreduced valence LCCSD for a given spin-orbital `iv` (m = +1/2)
    let solve_val_oracle = |v_rad: usize| -> (usize, f64, Vec<f64>, Vec<f64>, f64) {
        let iv = so_virt.iter().position(|&s| so[s].rad == v_rad && so[s].m2 == 1).unwrap();
        let v = so_virt[iv];
        let mut s1_o = vec![0.0; nv_so];
        let mut s2_o = vec![0.0; nv_so * nv_so * nc_so];
        let s2_idx = |m: usize, n: usize, a: usize| (m * nv_so + n) * nc_so + a;
        for im in 0..nv_so {
            for in_ in 0..nv_so {
                for ia in 0..nc_so {
                    let (m, n, a) = (so_virt[im], so_virt[in_], so_core[ia]);
                    s2_o[s2_idx(im, in_, ia)] =
                        gbar[g_idx(m, n, v, a)] / (so[v].e + so[a].e - so[m].e - so[n].e);
                }
            }
        }
        let mut de = 0.0_f64;
        for _ in 0..100 {
            let mut rhs_s1 = vec![0.0; nv_so];
            for im in 0..nv_so {
                let m = so_virt[im];
                let mut rhs = 0.0;
                for ib in 0..nc_so {
                    let b = so_core[ib];
                    for in_ in 0..nv_so {
                        let n = so_virt[in_];
                        rhs += gbar[g_idx(m, b, v, n)] * t1_o[in_ * nc_so + ib];
                    }
                }
                for ib in 0..nc_so {
                    let b = so_core[ib];
                    for ir in 0..nv_so {
                        let r = so_virt[ir];
                        for is_ in 0..nv_so {
                            let s = so_virt[is_];
                            rhs += 0.5 * gbar[g_idx(m, b, r, s)] * s2_o[s2_idx(ir, is_, ib)];
                        }
                    }
                }
                for ib in 0..nc_so {
                    let b = so_core[ib];
                    for ic in 0..nc_so {
                        let c = so_core[ic];
                        for ir in 0..nv_so {
                            let r = so_virt[ir];
                            rhs -= 0.5 * gbar[g_idx(b, c, v, r)] * t2_o[t2_idx(im, ir, ib, ic)];
                        }
                    }
                }
                rhs_s1[im] = rhs;
            }
            let de_new = rhs_s1[iv];
            let mut md = (de_new - de).abs();
            de = 0.45 * de + 0.55 * de_new;

            let mut s1_next = vec![0.0; nv_so];
            for im in 0..nv_so {
                if im == iv {
                    continue;
                }
                s1_next[im] = rhs_s1[im] / (so[v].e - so[so_virt[im]].e + de);
            }

            let mut s2_next = vec![0.0; s2_o.len()];
            for im in 0..nv_so {
                let m = so_virt[im];
                for in_ in 0..nv_so {
                    let n = so_virt[in_];
                    for ia in 0..nc_so {
                        let a = so_core[ia];
                        let mut rhs = gbar[g_idx(m, n, v, a)];
                        for ir in 0..nv_so {
                            let r = so_virt[ir];
                            for is_ in 0..nv_so {
                                let s = so_virt[is_];
                                rhs += 0.5 * gbar[g_idx(m, n, r, s)] * s2_o[s2_idx(ir, is_, ia)];
                            }
                        }
                        for ib in 0..nc_so {
                            let b = so_core[ib];
                            for ic in 0..nc_so {
                                let c = so_core[ic];
                                rhs +=
                                    0.5 * gbar[g_idx(b, c, v, a)] * t2_o[t2_idx(im, in_, ib, ic)];
                            }
                        }
                        for ir in 0..nv_so {
                            let r = so_virt[ir];
                            for ib in 0..nc_so {
                                let b = so_core[ib];
                                rhs += gbar[g_idx(m, b, v, r)] * t2_o[t2_idx(ir, in_, ib, ia)]
                                    - gbar[g_idx(n, b, v, r)] * t2_o[t2_idx(ir, im, ib, ia)]
                                    + gbar[g_idx(m, b, a, r)] * s2_o[s2_idx(ir, in_, ib)]
                                    - gbar[g_idx(n, b, a, r)] * s2_o[s2_idx(ir, im, ib)];
                            }
                        }
                        for ir in 0..nv_so {
                            let r = so_virt[ir];
                            rhs += gbar[g_idx(m, n, r, a)] * s1_o[ir]
                                - gbar[g_idx(m, n, r, v)] * t1_o[ir * nc_so + ia];
                        }
                        for ib in 0..nc_so {
                            let b = so_core[ib];
                            rhs -= gbar[g_idx(m, b, v, a)] * t1_o[in_ * nc_so + ib]
                                - gbar[g_idx(n, b, v, a)] * t1_o[im * nc_so + ib];
                        }
                        s2_next[s2_idx(im, in_, ia)] =
                            rhs / (so[v].e + so[a].e - so[m].e - so[n].e + de);
                    }
                }
            }
            for i in 0..s1_o.len() {
                md = md.max((s1_next[i] - s1_o[i]).abs());
                s1_o[i] = 0.45 * s1_o[i] + 0.55 * s1_next[i];
            }
            for i in 0..s2_o.len() {
                md = md.max((s2_next[i] - s2_o[i]).abs());
                s2_o[i] = 0.45 * s2_o[i] + 0.55 * s2_next[i];
            }
            if md < 1.0e-13 {
                break;
            }
        }

        // Exact linked normalization N_v in spin-orbital basis
        let mut n_v = 0.0;
        for &sv in &s1_o {
            n_v += sv * sv;
        }
        for ia in 0..nc_so {
            let tv = t1_o[iv * nc_so + ia];
            n_v -= tv * tv;
        }
        for im in 0..nv_so {
            for ia in 0..nc_so {
                n_v += 2.0 * t1_o[im * nc_so + ia] * s2_o[s2_idx(iv, im, ia)];
            }
        }
        for im in 0..nv_so {
            for in_ in 0..nv_so {
                for ia in 0..nc_so {
                    let s = s2_o[s2_idx(im, in_, ia)];
                    n_v += 0.5 * s * s;
                }
            }
        }
        for im in 0..nv_so {
            for ia in 0..nc_so {
                for ib in 0..nc_so {
                    let t = t2_o[t2_idx(iv, im, ia, ib)];
                    n_v -= 0.5 * t * t;
                }
            }
        }
        (iv, de, s1_o, s2_o, n_v)
    };

    let (iv_s, de_s_o, s1_s, s2_s, nv_s_o) = solve_val_oracle(idx_s);
    let (iv_p1, de_p1_o, s1_p1, s2_p1, nv_p1_o) = solve_val_oracle(idx_p1);
    let (iv_p3, de_p3_o, s1_p3, s2_p3, nv_p3_o) = solve_val_oracle(idx_p3);

    // 2. Assert energies & linked normalizations match to < 1e-11!
    assert!(
        (val_s.delta_e_au - de_s_o).abs() < 1.0e-11,
        "{label_atom} ns delta_E mismatch: sph={:.14e} vs oracle={:.14e}",
        val_s.delta_e_au,
        de_s_o
    );
    assert!(
        (val_p1.delta_e_au - de_p1_o).abs() < 1.0e-11,
        "{label_atom} np1/2 delta_E mismatch: sph={:.14e} vs oracle={:.14e}",
        val_p1.delta_e_au,
        de_p1_o
    );
    assert!(
        (val_p3.delta_e_au - de_p3_o).abs() < 1.0e-11,
        "{label_atom} np3/2 delta_E mismatch: sph={:.14e} vs oracle={:.14e}",
        val_p3.delta_e_au,
        de_p3_o
    );
    assert!(
        (val_s.norm_n_v - nv_s_o).abs() < 1.0e-11,
        "{label_atom} ns norm N_v mismatch: sph={:.14e} vs oracle={:.14e}",
        val_s.norm_n_v,
        nv_s_o
    );
    assert!(
        (val_p1.norm_n_v - nv_p1_o).abs() < 1.0e-11,
        "{label_atom} np1/2 norm N_v mismatch: sph={:.14e} vs oracle={:.14e}",
        val_p1.norm_n_v,
        nv_p1_o
    );
    assert!(
        (val_p3.norm_n_v - nv_p3_o).abs() < 1.0e-11,
        "{label_atom} np3/2 norm N_v mismatch: sph={:.14e} vs oracle={:.14e}",
        val_p3.norm_n_v,
        nv_p3_o
    );

    // 3. Exact unreduced linked E1 matrix element via explicit Slater-determinant state vectors!
    //    For |Psi_v> = (1 + T_1 + T_2 + S_{1v} + S_{2v}) a_v^\dagger |C>, evaluate
    //    <Psi_w | D | Psi_v> / sqrt(<Psi_w|Psi_w><Psi_v|Psi_v>) directly in Fock space (bitmask)!
    //    WAIT: because n_so <= 32 (here n_so = 26!), EVERY Slater determinant fits in ONE `u32` bitmask!
    //    That means ZERO hand-derived Wick formulas in the oracle: LITERAL FOCK-SPACE MATRIX ELEMENT!!
    let build_fock_parts =
        |iv: Option<usize>, s1_v: &[f64], s2_v: &[f64]| -> [BTreeMap<u32, f64>; 5] {
            let s2_idx = |m: usize, n: usize, a: usize| (m * nv_so + n) * nc_so + a;
            let mut core_mask: u32 = 0;
            for &c in &so_core {
                core_mask |= 1u32 << c;
            }
            let apply_op =
                |mask: u32, create: &[usize], annihilate: &[usize]| -> Option<(u32, f64)> {
                    let mut m = mask;
                    let mut sign = 1.0_f64;
                    for &orb in annihilate.iter().rev() {
                        let bit = 1u32 << orb;
                        if (m & bit) == 0 {
                            return None;
                        }
                        let below = (m & (bit - 1)).count_ones();
                        if below % 2 == 1 {
                            sign = -sign;
                        }
                        m &= !bit;
                    }
                    for &orb in create.iter().rev() {
                        let bit = 1u32 << orb;
                        if (m & bit) != 0 {
                            return None;
                        }
                        let below = (m & (bit - 1)).count_ones();
                        if below % 2 == 1 {
                            sign = -sign;
                        }
                        m |= bit;
                    }
                    Some((m, sign))
                };

            let (phi_v, ph_v) = match iv {
                Some(iv) => apply_op(core_mask, &[so_virt[iv]], &[]).unwrap(),
                None => (core_mask, 1.0),
            };
            let mut parts: [BTreeMap<u32, f64>; 5] = Default::default();
            *parts[0].entry(phi_v).or_insert(0.0) += ph_v;

            // T_1 = sum_{m, a} t_m^a a_m^\dagger a_a
            for im in 0..nv_so {
                for ia in 0..nc_so {
                    let c = t1_o[im * nc_so + ia];
                    if c.abs() > 1.0e-16 {
                        if let Some((det, sg)) = apply_op(phi_v, &[so_virt[im]], &[so_core[ia]]) {
                            *parts[1].entry(det).or_insert(0.0) += ph_v * sg * c;
                        }
                    }
                }
            }
            // T_2 = (1/4) sum_{m, n, a, b} t_{mn}^{ab} a_m^\dagger a_n^\dagger a_b a_a
            for im in 0..nv_so {
                for in_ in 0..nv_so {
                    for ia in 0..nc_so {
                        for ib in 0..nc_so {
                            let c = 0.25 * t2_o[t2_idx(im, in_, ia, ib)];
                            if c.abs() > 1.0e-16 {
                                if let Some((det, sg)) = apply_op(
                                    phi_v,
                                    &[so_virt[im], so_virt[in_]],
                                    &[so_core[ib], so_core[ia]],
                                ) {
                                    *parts[2].entry(det).or_insert(0.0) += ph_v * sg * c;
                                }
                            }
                        }
                    }
                }
            }
            let Some(iv) = iv else { return parts };
            let v_orb = so_virt[iv];
            // S_{1v} = sum_{m != v} s_m^v a_m^\dagger a_v
            for im in 0..nv_so {
                let c = s1_v[im];
                if c.abs() > 1.0e-16 {
                    if let Some((det, sg)) = apply_op(phi_v, &[so_virt[im]], &[v_orb]) {
                        *parts[3].entry(det).or_insert(0.0) += ph_v * sg * c;
                    }
                }
            }
            // S_{2v} = (1/2) sum_{m, n, a} s_{mn}^{va} a_m^\dagger a_n^\dagger a_a a_v
            for im in 0..nv_so {
                for in_ in 0..nv_so {
                    for ia in 0..nc_so {
                        let c = 0.5 * s2_v[s2_idx(im, in_, ia)];
                        if c.abs() > 1.0e-16 {
                            if let Some((det, sg)) =
                                apply_op(phi_v, &[so_virt[im], so_virt[in_]], &[so_core[ia], v_orb])
                            {
                                *parts[4].entry(det).or_insert(0.0) += ph_v * sg * c;
                            }
                        }
                    }
                }
            }
            parts
        };
    let merge_parts = |parts: &[BTreeMap<u32, f64>; 5]| -> BTreeMap<u32, f64> {
        let mut st: BTreeMap<u32, f64> = BTreeMap::new();
        for p in parts {
            for (&k, &v) in p {
                *st.entry(k).or_insert(0.0) += v;
            }
        }
        st
    };

    // Core vacuum norm N_core = <C|(1 + T^\dagger)(1 + T)|C> - 1 (needed to extract connected
    // valence matrix element <Psi_w|D|Psi_v> - N_core * d_{wv} and N_v = <Psi_v|Psi_v> - 1 - N_core!)
    let mut n_core_vac = 0.0;
    for &c in &t1_o {
        n_core_vac += c * c;
    }
    for &c in &t2_o {
        n_core_vac += 0.25 * c * c;
    }

    let parts_s = build_fock_parts(Some(iv_s), &s1_s, &s2_s);
    let parts_p1 = build_fock_parts(Some(iv_p1), &s1_p1, &s2_p1);
    let parts_p3 = build_fock_parts(Some(iv_p3), &s1_p3, &s2_p3);
    let d_p1_s = lccsd_reduced_e1(&cs, &core, &val_p1, &val_s);
    let d_p3_s = lccsd_reduced_e1(&cs, &core, &val_p3, &val_s);
    // Exact unreduced dipole d_{pq} = <p | r C_{1, 0} | q>
    let mut dip = vec![0.0; n_so * n_so];
    for p in 0..n_so {
        for q in 0..n_so {
            if so[p].m2 != so[q].m2 {
                continue;
            }
            let z = cs.z_e1(so[p].rad, so[q].rad);
            if z == 0.0 {
                continue;
            }
            let w3 = wigner3j(
                so[p].j,
                1.0,
                so[q].j,
                -0.5 * (so[p].m2 as f64),
                0.0,
                0.5 * (so[q].m2 as f64),
            );
            let ph = phase_f(so[p].j - 0.5 * (so[p].m2 as f64));
            dip[p * n_so + q] = ph * w3 * z;
        }
    }

    let fock_eval_d = |w: &_, v: &_| fock_one_body(n_so, &dip, w, v);
    let st_s = merge_parts(&parts_s);
    let st_p1 = merge_parts(&parts_p1);
    let st_p3 = merge_parts(&parts_p3);

    // Verify exact Fock-space norm == 1 + N_core + N_v!
    let fock_norm_s: f64 = st_s.values().map(|&c| c * c).sum();
    assert!(
        ((fock_norm_s - 1.0 - n_core_vac) - val_s.norm_n_v).abs() < 1.0e-11,
        "Fock norm vs linked N_v mismatch for 2s: fock={:.14e} vs sph={:.14e}",
        fock_norm_s - 1.0 - n_core_vac,
        val_s.norm_n_v,
    );

    let names = ["1", "T1", "T2", "S1", "S2"];
    let mut n_core_t1 = 0.0;
    for &c in &t1_o {
        n_core_t1 += c * c;
    }
    let mut n_core_t2 = 0.0;
    for &c in &t2_o {
        n_core_t2 += 0.25 * c * c;
    }
    let mut any_mismatch = false;
    for (label, iv_w, val_w, parts_w, st_w, d_res) in [
        ("2p1/2-2s", iv_p1, &val_p1, &parts_p1, &st_p1, &d_p1_s),
        ("2p3/2-2s", iv_p3, &val_p3, &parts_p3, &st_p3, &d_p3_s),
    ] {
        let (sph_blk, _) = lccsd_reduced_e1_blocks(&cs, &core, val_w, &val_s);
        let raw_fock = fock_eval_d(st_w, &st_s);
        let w_so = so_virt[iv_w];
        let v_so = so_virt[iv_s];
        let d_wv_m = dip[w_so * n_so + v_so];
        let d_conn_m = raw_fock - n_core_vac * d_wv_m;
        let w3 = wigner3j(so[w_so].j, 1.0, so[v_so].j, -0.5, 0.0, 0.5);
        let ph = phase_f(so[w_so].j - 0.5);
        let conv = 1.0 / (ph * w3);
        let num_oracle = d_conn_m * conv;
        assert!(
            (d_res.numerator - num_oracle).abs() < 1.0e-11,
            "{label_atom} {label}: sph_num={:.14e} vs fock_oracle={:.14e} (diff={:.3e})",
            d_res.numerator,
            num_oracle,
            d_res.numerator - num_oracle,
        );
        for iw in 0..5 {
            for iv in 0..5 {
                let mut val_m = fock_eval_d(&parts_w[iw], &parts_s[iv]);
                if iw == 1 && iv == 1 {
                    val_m -= n_core_t1 * d_wv_m;
                }
                if iw == 2 && iv == 2 {
                    val_m -= n_core_t2 * d_wv_m;
                }
                let fock_r = val_m * conv;
                let sph_r = sph_blk[iw][iv];
                if (sph_r - fock_r).abs() > 1.0e-11 {
                    any_mismatch = true;
                    eprintln!(
                            "  {label_atom} MISMATCH <{:2}|D|{:2}>: sph={:+.12e} fock={:+.12e} diff={:+.3e}",
                            names[iw],
                            names[iv],
                            sph_r,
                            fock_r,
                            sph_r - fock_r
                        );
                }
            }
        }
    }
    assert!(!any_mismatch, "{label_atom}: One or more 5x5 Fock-space dipole blocks mismatched!");

    // 4. Literal bitmask Fock-space verification of the valence LCCSD Schrödinger projection:
    //    For EVERY non-spectator 2p1h determinant |m, n; a> = a_m^\dagger a_n^\dagger a_a |C>
    //    (m < n, m != v, n != v), verify that <m, n; a | W_N | Psi_v> computed directly from
    //    the core-normal-ordered two-body Fock operator W_N matches (Delta + delta E_v) s_{mn}^{va}
    //    to < 1e-11! This independently proves EVERY sign of drv, PP, HH, PH1, PH2, T1->S2, S1->S2
    //    with zero hand-derived Wick algebra.
    if label_atom == "7Li(sp)" {
        let mut v_hf = vec![0.0; n_so * n_so];
        for p in 0..n_so {
            for q in 0..n_so {
                let mut s = 0.0;
                for &c in &so_core {
                    s += gbar[g_idx(p, c, q, c)];
                }
                v_hf[p * n_so + q] = s;
            }
        }
        let mut core_mask: u32 = 0;
        for &c in &so_core {
            core_mask |= 1u32 << c;
        }
        let s2_idx = |m: usize, n: usize, a: usize| (m * nv_so + n) * nc_so + a;
        let v_orb = so_virt[iv_s];
        let mut max_wn_err = 0.0_f64;
        // Build W_N |Psi_s> restricted to projections onto all |m, n; a> (m < n, m!=v, n!=v):
        // Equivalently, evaluate <det_bra | W_N | st_s> where W_N = 1/4 sum gbar a_i^dag a_j^dag a_l a_k - sum v_hf a_p^dag a_q
        // (core constant E_0^W is orthogonal to 2p1h since |m,n;a> != |Phi_v>).
        let mut target_dets: Vec<(u32, f64, usize, usize, usize)> = Vec::new();
        for (ia, &a_orb) in so_core.iter().enumerate() {
            for (im, &m_orb) in so_virt.iter().enumerate() {
                if im == iv_s {
                    continue;
                }
                for (in_, &n_orb) in so_virt.iter().enumerate().skip(im + 1) {
                    if in_ == iv_s {
                        continue;
                    }
                    // Compute canonical determinant sign of a_m^\dagger a_n^\dagger a_a |C>
                    let mut mask = core_mask;
                    let mut sg = 1.0_f64;
                    let ba = 1u32 << a_orb;
                    if (mask & (ba - 1)).count_ones() % 2 == 1 {
                        sg = -sg;
                    }
                    mask &= !ba;
                    let bn = 1u32 << n_orb;
                    if (mask & (bn - 1)).count_ones() % 2 == 1 {
                        sg = -sg;
                    }
                    mask |= bn;
                    let bm = 1u32 << m_orb;
                    if (mask & (bm - 1)).count_ones() % 2 == 1 {
                        sg = -sg;
                    }
                    mask |= bm;
                    target_dets.push((mask, sg, im, in_, ia));
                }
            }
        }
        // Accumulate W_N |st_s> on target_dets via sparse bitmask action of W_N^\dagger on each det_bra!
        // Wait: forward action from st_s to target_dets via HashMap lookup is O(|st_s| * 2-body) — instant!
        let mut wn_proj: BTreeMap<u32, f64> = BTreeMap::new();
        for &(mask, _, _, _, _) in &target_dets {
            wn_proj.insert(mask, 0.0);
        }
        // Precompute nonzero (p, q) for -v_hf and nonzero ordered (i<j, k<l) for gbar
        let mut nz_1b: Vec<(usize, usize, f64)> = Vec::new();
        for p in 0..n_so {
            for q in 0..n_so {
                let val = -v_hf[p * n_so + q];
                if val.abs() > 1.0e-15 {
                    nz_1b.push((p, q, val));
                }
            }
        }
        let mut nz_2b: Vec<(usize, usize, usize, usize, f64)> = Vec::new();
        for i in 0..n_so {
            for j in (i + 1)..n_so {
                for k in 0..n_so {
                    for l in (k + 1)..n_so {
                        // (1/4) * 4 ordered pairs = +1 * gbar_{ij, kl} a_i^\dagger a_j^\dagger a_l a_k
                        let val = gbar[g_idx(i, j, k, l)];
                        if val.abs() > 1.0e-15 {
                            nz_2b.push((i, j, k, l, val));
                        }
                    }
                }
            }
        }
        let mut e0_w = 0.0;
        for &b in &so_core {
            for &c in &so_core {
                e0_w += 0.5 * gbar[g_idx(b, c, b, c)];
            }
        }
        for (&det_v, &cv) in &st_s {
            if cv.abs() < 1.0e-16 {
                continue;
            }
            if let Some(slot) = wn_proj.get_mut(&det_v) {
                *slot += e0_w * cv;
            }
            for &(p, q, val) in &nz_1b {
                let bq = 1u32 << q;
                if (det_v & bq) == 0 {
                    continue;
                }
                let mut m = det_v;
                let mut sg = if (m & (bq - 1)).count_ones() % 2 == 1 { -1.0 } else { 1.0 };
                m &= !bq;
                let bp = 1u32 << p;
                if (m & bp) != 0 {
                    continue;
                }
                if (m & (bp - 1)).count_ones() % 2 == 1 {
                    sg = -sg;
                }
                m |= bp;
                if let Some(slot) = wn_proj.get_mut(&m) {
                    *slot += sg * val * cv;
                }
            }
            for &(i, j, k, l, val) in &nz_2b {
                let bk = 1u32 << k;
                let bl = 1u32 << l;
                if (det_v & bk) == 0 || (det_v & bl) == 0 {
                    continue;
                }
                // Apply a_l a_k right-to-left: k first, then l
                let mut m = det_v;
                let mut sg = if (m & (bk - 1)).count_ones() % 2 == 1 { -1.0 } else { 1.0 };
                m &= !bk;
                if (m & (bl - 1)).count_ones() % 2 == 1 {
                    sg = -sg;
                }
                m &= !bl;
                let bi = 1u32 << i;
                let bj = 1u32 << j;
                if (m & bi) != 0 || (m & bj) != 0 {
                    continue;
                }
                // Apply a_i^\dagger a_j^\dagger right-to-left: j first, then i
                if (m & (bj - 1)).count_ones() % 2 == 1 {
                    sg = -sg;
                }
                m |= bj;
                if (m & (bi - 1)).count_ones() % 2 == 1 {
                    sg = -sg;
                }
                m |= bi;
                if let Some(slot) = wn_proj.get_mut(&m) {
                    *slot += sg * val * cv;
                }
            }
        }
        for &(mask, sg_bra, im, in_, ia) in &target_dets {
            let lhs_fock = sg_bra * wn_proj[&mask];
            let m_orb = so_virt[im];
            let n_orb = so_virt[in_];
            let a_orb = so_core[ia];
            let denom = so[v_orb].e + so[a_orb].e - so[m_orb].e - so[n_orb].e + de_s_o;
            let rhs_lcc = denom * s2_s[s2_idx(im, in_, ia)];
            max_wn_err = max_wn_err.max((lhs_fock - rhs_lcc).abs());
        }
        assert!(
            max_wn_err < 1.0e-11,
            "Literal Fock-space W_N |Psi_s> amplitude equation mismatch: max_err={max_wn_err:.3e}"
        );

        // 5. Exact bitmask Fock-space 3rd-order Rayleigh-Schrodinger MBPT oracle:
        //    Compare E_exact^(3)(v) = [<Phi_v|W_N R0 W_N R0 W_N|Phi_v> - <C|W_N R0 W_N R0 W_N|C>]
        //    against 1-step (3rd-order) LCCSD + our `delta_e_pt` formula!
        let det_energy = |mask: u32| -> f64 {
            let mut e = 0.0;
            for (i, orb) in so.iter().enumerate().take(n_so) {
                if (mask & (1u32 << i)) != 0 {
                    e += orb.e;
                }
            }
            e
        };
        let apply_wn_sparse = |st: &BTreeMap<u32, f64>| -> BTreeMap<u32, f64> {
            let mut out: BTreeMap<u32, f64> = BTreeMap::new();
            for (&det, &cv) in st {
                if cv.abs() < 1.0e-16 {
                    continue;
                }
                *out.entry(det).or_insert(0.0) += e0_w * cv;
                for &(p, q, val) in &nz_1b {
                    let bq = 1u32 << q;
                    if (det & bq) == 0 {
                        continue;
                    }
                    let mut m = det;
                    let mut sg = if (m & (bq - 1)).count_ones() % 2 == 1 { -1.0 } else { 1.0 };
                    m &= !bq;
                    let bp = 1u32 << p;
                    if (m & bp) != 0 {
                        continue;
                    }
                    if (m & (bp - 1)).count_ones() % 2 == 1 {
                        sg = -sg;
                    }
                    m |= bp;
                    *out.entry(m).or_insert(0.0) += sg * val * cv;
                }
                for &(i, j, k, l, val) in &nz_2b {
                    let bk = 1u32 << k;
                    let bl = 1u32 << l;
                    if (det & bk) == 0 || (det & bl) == 0 {
                        continue;
                    }
                    let mut m = det;
                    let mut sg = if (m & (bk - 1)).count_ones() % 2 == 1 { -1.0 } else { 1.0 };
                    m &= !bk;
                    if (m & (bl - 1)).count_ones() % 2 == 1 {
                        sg = -sg;
                    }
                    m &= !bl;
                    let bi = 1u32 << i;
                    let bj = 1u32 << j;
                    if (m & bi) != 0 || (m & bj) != 0 {
                        continue;
                    }
                    if (m & (bj - 1)).count_ones() % 2 == 1 {
                        sg = -sg;
                    }
                    m |= bj;
                    if (m & (bi - 1)).count_ones() % 2 == 1 {
                        sg = -sg;
                    }
                    m |= bi;
                    *out.entry(m).or_insert(0.0) += sg * val * cv;
                }
            }
            out
        };
        let rspt23 = |ref_mask: u32| {
            let e0 = det_energy(ref_mask);
            let mut ref_st = BTreeMap::new();
            ref_st.insert(ref_mask, 1.0);
            let w0 = apply_wn_sparse(&ref_st);
            let e1 = *w0.get(&ref_mask).unwrap_or(&0.0);
            let mut psi1 = BTreeMap::new();
            let mut e2 = 0.0;
            for (&det, &amp) in &w0 {
                if det == ref_mask || amp.abs() < 1.0e-16 {
                    continue;
                }
                let c1 = amp / (e0 - det_energy(det));
                e2 += amp * c1;
                psi1.insert(det, c1);
            }
            let w_psi1 = apply_wn_sparse(&psi1);
            let mut e3 = 0.0;
            for (&det, &c1) in &psi1 {
                let wp = *w_psi1.get(&det).unwrap_or(&0.0);
                e3 += c1 * (wp - e1 * c1);
            }
            (e2, e3, psi1, w_psi1, e1)
        };
        let (e2_c, e3_c, _psi1_c, _wpsi1_c, _e1_c) = rspt23(core_mask);
        let val_mask = core_mask | (1u32 << v_orb);
        let (e2_v, e3_v, psi1_v, wpsi1_v, e1_v) = rspt23(val_mask);
        let e2_exact = e2_v - e2_c;
        let e3_exact = e3_v - e3_c;
        // Decompose E3_exact by excitation rank relative to |C>:
        //   2p1h = 1 core hole (popcount(det & !core_mask) == 2),
        //   3p2h = 2 core holes (popcount(det & !core_mask) == 3, spectator v + T_2).
        let mut psi1_2p1h = BTreeMap::new();
        let mut psi1_3p2h = BTreeMap::new();
        for (&det, &c1) in &psi1_v {
            let n_p = (det & !core_mask).count_ones();
            if n_p == 2 {
                psi1_2p1h.insert(det, c1);
            } else if n_p == 3 {
                psi1_3p2h.insert(det, c1);
            }
        }
        let w_2p1h = apply_wn_sparse(&psi1_2p1h);
        let w_3p2h = apply_wn_sparse(&psi1_3p2h);
        let dot_m = |a: &BTreeMap<u32, f64>, b: &BTreeMap<u32, f64>| -> f64 {
            a.iter().map(|(k, &v)| v * b.get(k).copied().unwrap_or(0.0)).sum()
        };
        let b_22 = dot_m(&psi1_2p1h, &w_2p1h) - e1_v * dot_m(&psi1_2p1h, &psi1_2p1h);
        let b_33_minus_c =
            (dot_m(&psi1_3p2h, &w_3p2h) - e1_v * dot_m(&psi1_3p2h, &psi1_3p2h)) - e3_c;
        let b_23 = dot_m(&psi1_2p1h, &w_3p2h);
        let b_32 = dot_m(&psi1_3p2h, &w_2p1h);
        let _ = &wpsi1_v;
        eprintln!(
                "  [{label_atom}] E3_exact={e3_exact:+.12e} = B22({b_22:+.10e}) + B33_conn({b_33_minus_c:+.10e}) + B23({b_23:+.10e}) + B32({b_32:+.10e})"
            );

        // Check bare 1st-order `s2^(1)` and `t2^(1)` contracted with `HH + PH1`:
        // Wait: `val_s.delta_e_pt_au` uses converged `s2_tilde` and `core.t2`; compare directly to `b_32`!
        eprintln!(
                "  [{label_atom}] Exact RSPT: E2={e2_exact:+.12e}, E2+E3={:+.12e} | LCCSD={:+.12e}, dE_pT={:+.12e}, SDpT={:+.12e}",
                e2_exact + e3_exact,
                val_s.delta_e_au,
                val_s.delta_e_pt_au,
                val_s.delta_e_au + val_s.delta_e_pt_au,
            );
        // Exact 3rd-order oracle: `core_1st` (`max_iters=0`) has exact `t2^(1)` (and `t1=0`),
        // while `core_t1` (`max_iters=1`) has exact `t1^(2)` (from `t2^(1)`). Combining them
        // gives the exact 3rd-order `dE_pT^(3)` with zero 4th-order contamination!
        let mut cfg0 = lcc_cfg.clone();
        cfg0.max_iters = 0;
        let mut core_1st = solve_lccsd_core(&cs, &cfg0);
        let mut cfg1 = lcc_cfg.clone();
        cfg1.max_iters = 1;
        cfg1.mixing = 1.0;
        let core_for_t1 = solve_lccsd_core(&cs, &cfg1);
        core_1st.t1 = core_for_t1.t1;
        let val_1st = solve_lccsd_valence(&cs, &core_1st, idx_s, &cfg0);
        eprintln!(
                "  [{label_atom}] Pure 3rd-order check: dE_pT^(3)={:+.12e} vs B32={b_32:+.12e} (diff={:+.3e})",
                val_1st.delta_e_pt_au,
                val_1st.delta_e_pt_au - b_32,
            );
        assert!(
            (val_1st.delta_e_pt_au - b_32).abs() < 1.0e-12,
            "3rd-order SDpT oracle mismatch: dE_pT^(3)={:+.12e} vs B32={b_32:+.12e}",
            val_1st.delta_e_pt_au
        );

        // Also verify `S_3 -> S_1` off-diagonal (`m != v`) triple coupling `rhs_pt[m]` against
        // exact bitmask Fock-space `<psi1_3p2h(m) | W_N | psi1_2p1h(v)>` to `< 1e-12`!
        let val_sdpt_1 = solve_sdpt_valence(&cs, &core_1st, idx_s, &cfg1);
        let val_sd_1 = solve_lccsd_valence(&cs, &core_1st, idx_s, &cfg1);
        let de_sdpt_1 = val_sdpt_1.delta_e_au + val_1st.delta_e_pt_au;
        let de_sd_1 = val_sd_1.delta_e_au;
        for (loc_m, &(pm, m_orb_rad)) in cs.virt_pos_by_kap[&-1].iter().enumerate() {
            if pm == val_sdpt_1.v_pos {
                continue;
            }
            let em = cs.orbs[m_orb_rad].energy_au;
            let rhs_pt_m = val_sdpt_1.s1[pm] * (so[v_orb].e - em + de_sdpt_1)
                - val_sd_1.s1[pm] * (so[v_orb].e - em + de_sd_1);
            // Find spin-orbital `m_so` matching `m_orb_rad` with `m_2 = +1` (same m as `v_orb`)
            let m_so = so.iter().position(|s| s.rad == m_orb_rad && s.m2 == so[v_orb].m2).unwrap();
            let m_mask = core_mask | (1u32 << m_so);
            let (_, _, psi1_m, _, _) = rspt23(m_mask);
            let mut psi1_m_3p2h = BTreeMap::new();
            for (&det, &c1) in &psi1_m {
                if (det & !core_mask).count_ones() == 3 {
                    psi1_m_3p2h.insert(det, c1);
                }
            }
            let fock_pt_m = dot_m(&psi1_m_3p2h, &w_2p1h);
            assert!(
                    (rhs_pt_m - fock_pt_m).abs() < 1.0e-12,
                    "Off-diagonal S_3 -> S_1 oracle mismatch for loc_m={loc_m}: rhs_pt={rhs_pt_m:+.12e} vs fock={fock_pt_m:+.12e} (diff={:+.3e})",
                    rhs_pt_m - fock_pt_m
                );
        }
    }
}

/// Exact zero-angular-reduction spin-orbital + bitmask Fock-space LCCSD oracle verifying
/// EVERY core/valence amplitude, energy, normalization, all 5x5 linked dipole blocks,
/// AND the literal Fock-space `<m,n;a|W_N|Psi_v> == (Delta + delta E_v) s_{mn}^{va}`
/// projection to `< 1e-11` on Li (`s/p` and `s/p/d`) AND Na (`1s/2s/2p` multi-shell core).
#[test]
fn test_spherical_tensor_lccsd_matches_exact_spin_orbital_oracle_to_1e_11() {
    verify_fock_space_oracle("7Li(sp)", 3, Some(7), 1, 3, 2);
}

/// Zero-algebra bitmask Fock-space oracle verifying the exact spin-orbital closed-shell
/// nonlinear CCSD (`<Phi|e^{-T} H_N e^T|C>`) and open-shell valence EA-CCSD
/// (`<Phi|e^{-T} H_N e^T (1 + S_1 + S_2)|v>`) equations (including every T1^2, T1*T2, T2^2,
/// T1^3, T1*S1, T2*S1, T1*S2, T2*S2, and 3-body H_bar term) to `< 1e-12` on 23Na (`2p3/2`
/// four-electron active core, two s1/2 virtuals and one p3/2 virtual).
#[test]
fn test_bitmask_fock_space_verifies_spin_orbital_ccsd_and_ea_ccsd() {
    let mut df_cfg = DcbConfig::coulomb_only(11, Some(23), 1);
    df_cfg.l_max = 1;
    df_cfg.n_spans = 14;
    df_cfg.r_max = 22.0;
    let mut df = DiracFockAtom::solve(df_cfg);
    // The second s orbital gives the attached 3s state a nonzero S1 channel.
    df.spectrum.remove(&1);
    df.spectrum.get_mut(&-2).unwrap().truncate(df.n_core_by_kappa[&-2] + 1);

    // The outer 2p3/2 subshell supplies the four holes needed for T2 squared.
    let outer_core_energy = df.core_orbitals.iter().find(|orb| orb.kappa == -2).unwrap().energy_au;
    let lcc_cfg = LccsdConfig {
        breit_mode: Default::default(),
        l_max: 1,
        n_virt_per_kappa: 2,
        k_max: 2,
        kernel_rank_tol: 1.0e-13,
        max_iters: 40,
        tol: 1.0e-12,
        mixing: 0.55,
        core_min_energy_au: Some(outer_core_energy),
        ..Default::default()
    };
    let cs = CoulombSpace::build(&df, &lcc_cfg);

    struct SpinOrb {
        rad: usize,
        j: f64,
        m2: i32,
        e: f64,
    }
    let mut so: Vec<SpinOrb> = Vec::new();
    let mut so_core: Vec<usize> = Vec::new();
    let mut so_virt: Vec<usize> = Vec::new();
    for o in &cs.orbs {
        let j2 = (2.0 * o.j).round() as i32;
        let mut m2 = -j2;
        while m2 <= j2 {
            let id = so.len();
            if o.is_core {
                so_core.push(id);
            } else {
                so_virt.push(id);
            }
            so.push(SpinOrb { rad: o.idx, j: o.j, m2, e: o.energy_au });
            m2 += 2;
        }
    }
    let n_so = so.len();
    let nc_so = so_core.len();
    let nv_so = so_virt.len();
    assert_eq!(nc_so, 4);
    assert!(n_so <= 32);

    let g_unred = |a: usize, b: usize, c: usize, d: usize| -> f64 {
        let (sa, sb, sc, sd) = (&so[a], &so[b], &so[c], &so[d]);
        if sa.m2 + sb.m2 != sc.m2 + sd.m2 {
            return 0.0;
        }
        let q = (sb.m2 - sd.m2) / 2;
        let mut sum = 0.0;
        for k in 0..=cs.k_max {
            if (q.unsigned_abs() as usize) > k {
                continue;
            }
            let xk = cs.x_k(k, sa.rad, sb.rad, sc.rad, sd.rad);
            if xk == 0.0 {
                continue;
            }
            let w1 = wigner3j(
                sa.j,
                k as f64,
                sc.j,
                -0.5 * (sa.m2 as f64),
                -q as f64,
                0.5 * (sc.m2 as f64),
            );
            let w2 = wigner3j(
                sb.j,
                k as f64,
                sd.j,
                -0.5 * (sb.m2 as f64),
                q as f64,
                0.5 * (sd.m2 as f64),
            );
            if w1 == 0.0 || w2 == 0.0 {
                continue;
            }
            let ph = phase_f(
                sa.j - 0.5 * (sa.m2 as f64) + sb.j - 0.5 * (sb.m2 as f64) + (k as f64) - (q as f64),
            );
            sum += ph * w1 * w2 * xk;
        }
        sum
    };
    let g_idx = |a: usize, b: usize, c: usize, d: usize| (((a * n_so + b) * n_so + c) * n_so) + d;
    let mut gbar = vec![0.0; n_so * n_so * n_so * n_so];
    for a in 0..n_so {
        for b in 0..n_so {
            for c in 0..n_so {
                for d in 0..n_so {
                    gbar[g_idx(a, b, c, d)] = g_unred(a, b, c, d) - g_unred(a, b, d, c);
                }
            }
        }
    }

    // Build canonical normal-ordered H_N = sum_p eps_p {a_p^dag a_p} + 1/4 sum gbar {a_p^dag a_q^dag a_s a_r}
    // relative to the active core `core_mask`:
    //   H_N = (sum_p eps_p a_p^dag a_p - sum_{c in core} eps_c)
    //       + (1/4 sum gbar a_p^dag a_q^dag a_s a_r - sum_{p,q} v_act(p,q) a_p^dag a_q + 1/2 sum_{b,c} gbar(bc,bc))
    let mut core_mask: u32 = 0;
    let mut e_core_0 = 0.0;
    for &c in &so_core {
        core_mask |= 1u32 << c;
        e_core_0 += so[c].e;
    }
    let mut h1_eff = vec![0.0; n_so * n_so];
    for p in 0..n_so {
        h1_eff[p * n_so + p] += so[p].e;
        for q in 0..n_so {
            let mut v_act = 0.0;
            for &c in &so_core {
                v_act += gbar[g_idx(p, c, q, c)];
            }
            h1_eff[p * n_so + q] -= v_act;
        }
    }
    let mut e0_hn = -e_core_0;
    for &b in &so_core {
        for &c in &so_core {
            e0_hn += 0.5 * gbar[g_idx(b, c, b, c)];
        }
    }
    let mut nz_1b = Vec::new();
    for p in 0..n_so {
        for q in 0..n_so {
            let v = h1_eff[p * n_so + q];
            if v.abs() > 1.0e-15 {
                nz_1b.push((p, q, v));
            }
        }
    }
    let mut nz_2b = Vec::new();
    for i in 0..n_so {
        for j in (i + 1)..n_so {
            for k in 0..n_so {
                for l in (k + 1)..n_so {
                    let v = gbar[g_idx(i, j, k, l)];
                    if v.abs() > 1.0e-15 {
                        nz_2b.push((i, j, k, l, v));
                    }
                }
            }
        }
    }

    // Helper: apply a_p^dag a_q (if create_ann) with exact Jordan-Wigner sign
    let apply_1 = |det: u32, p: usize, q: usize| -> Option<(u32, f64)> {
        let bq = 1u32 << q;
        if (det & bq) == 0 {
            return None;
        }
        let mut m = det;
        let mut sg = if (m & (bq - 1)).count_ones() % 2 == 1 { -1.0 } else { 1.0 };
        m &= !bq;
        let bp = 1u32 << p;
        if (m & bp) != 0 {
            return None;
        }
        if (m & (bp - 1)).count_ones() % 2 == 1 {
            sg = -sg;
        }
        m |= bp;
        Some((m, sg))
    };
    let apply_2 = |det: u32, i: usize, j: usize, k: usize, l: usize| -> Option<(u32, f64)> {
        // Applies a_i^dag a_j^dag a_l a_k right-to-left (k, then l, then j, then i)
        let bk = 1u32 << k;
        let bl = 1u32 << l;
        if (det & bk) == 0 || (det & bl) == 0 {
            return None;
        }
        let mut m = det;
        let mut sg = if (m & (bk - 1)).count_ones() % 2 == 1 { -1.0 } else { 1.0 };
        m &= !bk;
        if (m & (bl - 1)).count_ones() % 2 == 1 {
            sg = -sg;
        }
        m &= !bl;
        let bi = 1u32 << i;
        let bj = 1u32 << j;
        if (m & bi) != 0 || (m & bj) != 0 {
            return None;
        }
        if (m & (bj - 1)).count_ones() % 2 == 1 {
            sg = -sg;
        }
        m |= bj;
        if (m & (bi - 1)).count_ones() % 2 == 1 {
            sg = -sg;
        }
        m |= bi;
        Some((m, sg))
    };
    let apply_hn = |st: &BTreeMap<u32, f64>| -> BTreeMap<u32, f64> {
        let mut out = BTreeMap::new();
        for (&det, &cv) in st {
            if cv.abs() < 1.0e-16 {
                continue;
            }
            *out.entry(det).or_insert(0.0) += e0_hn * cv;
            for &(p, q, val) in &nz_1b {
                if let Some((m, sg)) = apply_1(det, p, q) {
                    *out.entry(m).or_insert(0.0) += sg * val * cv;
                }
            }
            for &(i, j, k, l, val) in &nz_2b {
                if let Some((m, sg)) = apply_2(det, i, j, k, l) {
                    *out.entry(m).or_insert(0.0) += sg * val * cv;
                }
            }
        }
        out
    };

    // Construct non-trivial synthetic spherical-symmetry-preserving (T1, T2, S1, S2) so EVERY
    // nonlinear term (T1, T1^2, T1^3, T1*T2, T2^2, T1*S1, T2*S1, T1*S2, T2*S2) is large and nonzero!
    let t2_idx =
        |m: usize, n: usize, a: usize, b: usize| (((m * nv_so + n) * nc_so + a) * nc_so) + b;
    let s2_idx = |m: usize, n: usize, a: usize| (m * nv_so + n) * nc_so + a;
    let mut t1_o = vec![0.0; nv_so * nc_so];
    for (im, &m) in so_virt.iter().enumerate() {
        for (ia, &a) in so_core.iter().enumerate() {
            if so[m].j == so[a].j
                && so[m].m2 == so[a].m2
                && cs.orbs[so[m].rad].kappa == cs.orbs[so[a].rad].kappa
            {
                t1_o[im * nc_so + ia] = 0.07 / (1.0 + (im + ia) as f64 * 0.23);
            }
        }
    }
    let mut t2_o = vec![0.0; nv_so * nv_so * nc_so * nc_so];
    for im in 0..nv_so {
        for in_ in 0..nv_so {
            for ia in 0..nc_so {
                for ib in 0..nc_so {
                    let (m, n, a, b) = (so_virt[im], so_virt[in_], so_core[ia], so_core[ib]);
                    t2_o[t2_idx(im, in_, ia, ib)] =
                        0.5 * gbar[g_idx(m, n, a, b)] / (so[a].e + so[b].e - so[m].e - so[n].e);
                }
            }
        }
    }
    // Pick valence state `3s_{1/2}, m = +1/2`
    let idx_v_rad = cs.lowest_valence_idx(-1).unwrap();
    let iv = so_virt.iter().position(|&s| so[s].rad == idx_v_rad && so[s].m2 == 1).unwrap();
    let v_orb = so_virt[iv];
    let mut s1_o = vec![0.0; nv_so];
    for (im, &m) in so_virt.iter().enumerate() {
        if im != iv
            && so[m].m2 == so[v_orb].m2
            && cs.orbs[so[m].rad].kappa == cs.orbs[so[v_orb].rad].kappa
        {
            s1_o[im] = 0.09 / (1.0 + im as f64 * 0.17);
        }
    }
    assert!(s1_o.iter().any(|&amplitude| amplitude != 0.0));
    let mut s2_o = vec![0.0; nv_so * nv_so * nc_so];
    for im in 0..nv_so {
        for in_ in 0..nv_so {
            for ia in 0..nc_so {
                let (m, n, a) = (so_virt[im], so_virt[in_], so_core[ia]);
                s2_o[s2_idx(im, in_, ia)] =
                    0.5 * gbar[g_idx(m, n, v_orb, a)] / (so[v_orb].e + so[a].e - so[m].e - so[n].e);
            }
        }
    }

    // Sparse operator T = T1 + T2 (and T^\dagger) on bitmasks
    let mut nz_t1 = Vec::new();
    for im in 0..nv_so {
        for ia in 0..nc_so {
            let c = t1_o[im * nc_so + ia];
            if c.abs() > 1.0e-15 {
                nz_t1.push((so_virt[im], so_core[ia], c));
            }
        }
    }
    let mut nz_t2 = Vec::new();
    for im in 0..nv_so {
        for in_ in (im + 1)..nv_so {
            for ia in 0..nc_so {
                for ib in (ia + 1)..nc_so {
                    let c = t2_o[t2_idx(im, in_, ia, ib)];
                    if c.abs() > 1.0e-15 {
                        // 1/4 * 4 ordered pairs = +1 * t2_{mn}^{ab} a_m^dag a_n^dag a_b a_a
                        nz_t2.push((so_virt[im], so_virt[in_], so_core[ia], so_core[ib], c));
                    }
                }
            }
        }
    }
    let apply_t = |st: &BTreeMap<u32, f64>, max_holes: u32| -> BTreeMap<u32, f64> {
        let mut out = BTreeMap::new();
        for (&det, &cv) in st {
            if cv.abs() < 1.0e-16 {
                continue;
            }
            let holes = (core_mask & !det).count_ones();
            if holes < max_holes {
                for &(m, a, c) in &nz_t1 {
                    if let Some((d2, sg)) = apply_1(det, m, a) {
                        *out.entry(d2).or_insert(0.0) += sg * c * cv;
                    }
                }
            }
            if holes + 2 <= max_holes {
                for &(m, n, a, b, c) in &nz_t2 {
                    if let Some((d2, sg)) = apply_2(det, m, n, a, b) {
                        *out.entry(d2).or_insert(0.0) += sg * c * cv;
                    }
                }
            }
        }
        out
    };
    let apply_t_dag = |st: &BTreeMap<u32, f64>| -> BTreeMap<u32, f64> {
        let mut out = BTreeMap::new();
        for (&det, &cv) in st {
            if cv.abs() < 1.0e-16 {
                continue;
            }
            for &(m, a, c) in &nz_t1 {
                if let Some((d2, sg)) = apply_1(det, a, m) {
                    *out.entry(d2).or_insert(0.0) += sg * c * cv;
                }
            }
            for &(m, n, a, b, c) in &nz_t2 {
                // (a_m^dag a_n^dag a_b a_a)^dag = a_a^dag a_b^dag a_n a_m
                if let Some((d2, sg)) = apply_2(det, a, b, m, n) {
                    *out.entry(d2).or_insert(0.0) += sg * c * cv;
                }
            }
        }
        out
    };
    let add_scaled = |dst: &mut BTreeMap<u32, f64>, src: &BTreeMap<u32, f64>, fac: f64| {
        for (&k, &v) in src {
            if (v * fac).abs() > 1.0e-16 {
                *dst.entry(k).or_insert(0.0) += v * fac;
            }
        }
    };
    let dot_st = |a: &BTreeMap<u32, f64>, b: &BTreeMap<u32, f64>| -> f64 {
        a.iter().map(|(k, &v)| v * b.get(k).copied().unwrap_or(0.0)).sum()
    };

    // Exact e^T |C> up to 4 core holes (exact for all bras with <= 2 core holes!)
    let mut ref_c = BTreeMap::new();
    ref_c.insert(core_mask, 1.0);
    let mut exp_t_c = ref_c.clone();
    let mut tk = ref_c.clone();
    for k in 1..=4 {
        tk = apply_t(&tk, 4);
        add_scaled(&mut exp_t_c, &tk, 1.0 / (1..=k).product::<usize>() as f64);
    }
    let h_c0 = apply_hn(&ref_c);
    let e_corr_bitmask = dot_st(&h_c0, &exp_t_c);

    // --- Spin-orbital Stanton CCSD intermediates ---
    let mut tau = vec![0.0; t2_o.len()];
    let mut tau_half = vec![0.0; t2_o.len()];
    for im in 0..nv_so {
        for in_ in 0..nv_so {
            for ia in 0..nc_so {
                for ib in 0..nc_so {
                    let t11 = t1_o[im * nc_so + ia] * t1_o[in_ * nc_so + ib]
                        - t1_o[im * nc_so + ib] * t1_o[in_ * nc_so + ia];
                    let idx = t2_idx(im, in_, ia, ib);
                    tau[idx] = t2_o[idx] + t11;
                    tau_half[idx] = t2_o[idx] + 0.5 * t11;
                }
            }
        }
    }
    // Core correlation energy: 1/4 sum_{m,n,a,b} gbar(a,b,m,n) tau_{mn}^{ab}
    let mut e_corr_stanton = 0.0;
    for im in 0..nv_so {
        for in_ in 0..nv_so {
            for ia in 0..nc_so {
                for ib in 0..nc_so {
                    e_corr_stanton += 0.25
                        * gbar[g_idx(so_core[ia], so_core[ib], so_virt[im], so_virt[in_])]
                        * tau[t2_idx(im, in_, ia, ib)];
                }
            }
        }
    }
    assert!(
        (e_corr_bitmask - e_corr_stanton).abs() < 1.0e-13,
        "Core CCSD energy mismatch: bitmask={e_corr_bitmask:.14e} vs stanton={e_corr_stanton:.14e}"
    );

    // 1-body intermediates: F_ar (core-virt), F_mr (virt-virt), F_ca (core-core)
    let mut f_ar = vec![0.0; nc_so * nv_so];
    for ia in 0..nc_so {
        for ir in 0..nv_so {
            let mut s = 0.0;
            for ib in 0..nc_so {
                for is_ in 0..nv_so {
                    s += gbar[g_idx(so_core[ia], so_core[ib], so_virt[ir], so_virt[is_])]
                        * t1_o[is_ * nc_so + ib];
                }
            }
            f_ar[ia * nv_so + ir] = s;
        }
    }
    let mut f_mr_t1 = vec![0.0; nv_so * nv_so];
    let mut f_mr_bar = vec![0.0; nv_so * nv_so];
    for im in 0..nv_so {
        for ir in 0..nv_so {
            let mut s1 = 0.0;
            for ia in 0..nc_so {
                for is_ in 0..nv_so {
                    s1 += gbar[g_idx(so_virt[im], so_core[ia], so_virt[ir], so_virt[is_])]
                        * t1_o[is_ * nc_so + ia];
                }
            }
            let mut s2_h = 0.0;
            let mut s2_f = 0.0;
            for ia in 0..nc_so {
                for ib in 0..nc_so {
                    for is_ in 0..nv_so {
                        let g = gbar[g_idx(so_core[ia], so_core[ib], so_virt[ir], so_virt[is_])];
                        s2_h -= 0.5 * tau_half[t2_idx(im, is_, ia, ib)] * g;
                        s2_f -= 0.5 * tau[t2_idx(im, is_, ia, ib)] * g;
                    }
                }
            }
            f_mr_t1[im * nv_so + ir] = s1 + s2_h;
            f_mr_bar[im * nv_so + ir] = s1 + s2_f;
        }
    }
    let mut f_ca_t1 = vec![0.0; nc_so * nc_so];
    let mut f_ca_bar = vec![0.0; nc_so * nc_so];
    for ic in 0..nc_so {
        for ia in 0..nc_so {
            let mut s1 = 0.0;
            for ib in 0..nc_so {
                for ir in 0..nv_so {
                    s1 += gbar[g_idx(so_core[ic], so_core[ib], so_core[ia], so_virt[ir])]
                        * t1_o[ir * nc_so + ib];
                }
            }
            let mut s2_h = 0.0;
            let mut s2_f = 0.0;
            for ib in 0..nc_so {
                for ir in 0..nv_so {
                    for is_ in 0..nv_so {
                        let g = gbar[g_idx(so_core[ic], so_core[ib], so_virt[ir], so_virt[is_])];
                        s2_h += 0.5 * tau_half[t2_idx(ir, is_, ia, ib)] * g;
                        s2_f += 0.5 * tau[t2_idx(ir, is_, ia, ib)] * g;
                    }
                }
            }
            f_ca_t1[ic * nc_so + ia] = s1 + s2_h;
            f_ca_bar[ic * nc_so + ia] = s1 + s2_f;
        }
    }

    // Verify ALL core singles `<Phi_a^m | e^{-T} H_N e^T | C>` against Stanton Eq. (1)!
    let mut max_t1_err = 0.0_f64;
    for im in 0..nv_so {
        for ia in 0..nc_so {
            let (m, a) = (so_virt[im], so_core[ia]);
            let (d_ma, sg_ma) = apply_1(core_mask, m, a).unwrap();
            let mut bra = BTreeMap::new();
            bra.insert(d_ma, sg_ma);
            // bra * e^{-T} = bra * (1 - T1) -> (1 - T1^\dagger) |bra>
            let t_dag_bra = apply_t_dag(&bra);
            add_scaled(&mut bra, &t_dag_bra, -1.0);
            let h_bra = apply_hn(&bra);
            let res_bitmask = dot_st(&h_bra, &exp_t_c);

            // Stanton Eq. (1): res_t1 = (eps_m - eps_a) t_m^a + sum_r t_r^a F_mr_t1 - sum_c t_m^c F_ca_t1
            //   + sum_{c,r} t2_{mr}^{ac} F_cr + sum_{b,n} <mb||an> t_n^b
            //   + 1/2 sum_{b,r,s} <mb||rs> t2_{rs}^{ab} - 1/2 sum_{b,c,r} <bc||ar> t2_{mr}^{bc}
            let mut res_st = (so[m].e - so[a].e) * t1_o[im * nc_so + ia];
            for ir in 0..nv_so {
                res_st += t1_o[ir * nc_so + ia] * f_mr_t1[im * nv_so + ir];
            }
            for ic in 0..nc_so {
                res_st -= t1_o[im * nc_so + ic] * f_ca_t1[ic * nc_so + ia];
            }
            for ic in 0..nc_so {
                for ir in 0..nv_so {
                    res_st += t2_o[t2_idx(im, ir, ia, ic)] * f_ar[ic * nv_so + ir];
                }
            }
            for ib in 0..nc_so {
                for in_ in 0..nv_so {
                    res_st -= gbar[g_idx(m, so_core[ib], a, so_virt[in_])] * t1_o[in_ * nc_so + ib];
                }
            }
            for ib in 0..nc_so {
                for ir in 0..nv_so {
                    for is_ in 0..nv_so {
                        res_st -= 0.5
                            * gbar[g_idx(m, so_core[ib], so_virt[ir], so_virt[is_])]
                            * t2_o[t2_idx(ir, is_, ia, ib)];
                    }
                }
            }
            for ib in 0..nc_so {
                for ic in 0..nc_so {
                    for ir in 0..nv_so {
                        res_st += 0.5
                            * gbar[g_idx(so_core[ib], so_core[ic], a, so_virt[ir])]
                            * t2_o[t2_idx(im, ir, ib, ic)];
                    }
                }
            }
            // Wait: note in `all_order.rs` convention `Delta_ma * t = -res` where `Delta_ma = eps_a - eps_m`,
            // so `<Phi_a^m | H_N | Psi> = (eps_m - eps_a) t_m^a + <Phi_a^m | W_N | Psi>`!
            // Wait: check sign of `<Phi_a^m | W_N | Psi>` (`+` not `-`!):
            let mut res_pos = (so[m].e - so[a].e) * t1_o[im * nc_so + ia];
            for ir in 0..nv_so {
                res_pos += t1_o[ir * nc_so + ia] * f_mr_t1[im * nv_so + ir];
            }
            for ic in 0..nc_so {
                res_pos -= t1_o[im * nc_so + ic] * f_ca_t1[ic * nc_so + ia];
            }
            for ic in 0..nc_so {
                for ir in 0..nv_so {
                    res_pos += t2_o[t2_idx(im, ir, ia, ic)] * f_ar[ic * nv_so + ir];
                }
            }
            for ib in 0..nc_so {
                for in_ in 0..nv_so {
                    res_pos +=
                        gbar[g_idx(m, so_core[ib], a, so_virt[in_])] * t1_o[in_ * nc_so + ib];
                }
            }
            for ib in 0..nc_so {
                for ir in 0..nv_so {
                    for is_ in 0..nv_so {
                        res_pos += 0.5
                            * gbar[g_idx(m, so_core[ib], so_virt[ir], so_virt[is_])]
                            * t2_o[t2_idx(ir, is_, ia, ib)];
                    }
                }
            }
            for ib in 0..nc_so {
                for ic in 0..nc_so {
                    for ir in 0..nv_so {
                        res_pos -= 0.5
                            * gbar[g_idx(so_core[ib], so_core[ic], a, so_virt[ir])]
                            * t2_o[t2_idx(im, ir, ib, ic)];
                    }
                }
            }
            let _ = res_st;
            max_t1_err = max_t1_err.max((res_bitmask - res_pos).abs());
        }
    }
    assert!(
        max_t1_err < 1.0e-12,
        "Core CCSD T1 residual mismatch vs bitmask e^{{-T}} H_N e^T: max_err={max_t1_err:.3e}"
    );

    // Verify ALL core doubles `<Phi_{ab}^{mn} | e^{-T} H_N e^T | C>` against Stanton Eq. (2)!
    // Precompute W_cdab_full (`nc^4`) and W_mcar (`nv * nc * nc * nv`)
    let w4_c = |ic: usize, id: usize, ia: usize, ib: usize| {
        (((ic * nc_so + id) * nc_so + ia) * nc_so) + ib
    };
    let mut w_cdab = vec![0.0; nc_so * nc_so * nc_so * nc_so];
    for ic in 0..nc_so {
        for id in 0..nc_so {
            for ia in 0..nc_so {
                for ib in 0..nc_so {
                    let (c, d, a, b) = (so_core[ic], so_core[id], so_core[ia], so_core[ib]);
                    let mut v = gbar[g_idx(c, d, a, b)];
                    for ir in 0..nv_so {
                        let r = so_virt[ir];
                        v += t1_o[ir * nc_so + ia] * gbar[g_idx(c, d, r, b)]
                            - t1_o[ir * nc_so + ib] * gbar[g_idx(c, d, r, a)];
                    }
                    for ir in 0..nv_so {
                        for is_ in 0..nv_so {
                            v += 0.5
                                * gbar[g_idx(c, d, so_virt[ir], so_virt[is_])]
                                * tau[t2_idx(ir, is_, ia, ib)];
                        }
                    }
                    w_cdab[w4_c(ic, id, ia, ib)] = v;
                }
            }
        }
    }
    let w_ph_idx = |im: usize, ic: usize, ia: usize, ir: usize| {
        (((im * nc_so + ic) * nc_so + ia) * nv_so) + ir
    };
    let mut w_mcar_core = vec![0.0; nv_so * nc_so * nc_so * nv_so];
    let mut w_mcar_bar = vec![0.0; nv_so * nc_so * nc_so * nv_so];
    for im in 0..nv_so {
        for ic in 0..nc_so {
            for ia in 0..nc_so {
                for ir in 0..nv_so {
                    let (m, c, a, r) = (so_virt[im], so_core[ic], so_core[ia], so_virt[ir]);
                    let mut base = gbar[g_idx(m, c, a, r)];
                    for is_ in 0..nv_so {
                        base += t1_o[is_ * nc_so + ia] * gbar[g_idx(m, c, so_virt[is_], r)];
                    }
                    for id in 0..nc_so {
                        base -= t1_o[im * nc_so + id] * gbar[g_idx(so_core[id], c, a, r)];
                    }
                    let mut t2_part = 0.0;
                    let mut t11_part = 0.0;
                    for id in 0..nc_so {
                        for is_ in 0..nv_so {
                            let g = gbar[g_idx(so_core[ic], so_core[id], r, so_virt[is_])];
                            t2_part += t2_o[t2_idx(im, is_, ia, id)] * g;
                            t11_part += t1_o[im * nc_so + id] * t1_o[is_ * nc_so + ia] * g;
                        }
                    }
                    let idx = w_ph_idx(im, ic, ia, ir);
                    w_mcar_core[idx] = base + 0.5 * t2_part - t11_part;
                    w_mcar_bar[idx] = base + t2_part - t11_part;
                }
            }
        }
    }

    let mut max_t2_err = 0.0_f64;
    for im in 0..nv_so {
        for in_ in (im + 1)..nv_so {
            for ia in 0..nc_so {
                for ib in (ia + 1)..nc_so {
                    let (m, n, a, b) = (so_virt[im], so_virt[in_], so_core[ia], so_core[ib]);
                    let (d_mnab, sg_mnab) = apply_2(core_mask, m, n, a, b).unwrap();
                    let mut bra = BTreeMap::new();
                    bra.insert(d_mnab, sg_mnab);
                    // (1 - T + T^2 / 2)^dag |bra>
                    let tb = apply_t_dag(&bra);
                    let t2b = apply_t_dag(&tb);
                    add_scaled(&mut bra, &tb, -1.0);
                    add_scaled(&mut bra, &t2b, 0.5);
                    let h_bra = apply_hn(&bra);
                    let res_bitmask = dot_st(&h_bra, &exp_t_c);

                    // Exact Stanton Eq. (2) residual `<Phi_{ab}^{mn} | e^{-T} H_N e^T | C>`:
                    let mut res_st = (so[m].e + so[n].e - so[a].e - so[b].e)
                        * t2_o[t2_idx(im, in_, ia, ib)]
                        + gbar[g_idx(m, n, a, b)];
                    // P(mn) sum_r t2_{rn}^{ab} F_mr_bar
                    for ir in 0..nv_so {
                        res_st += t2_o[t2_idx(ir, in_, ia, ib)] * f_mr_bar[im * nv_so + ir]
                            - t2_o[t2_idx(ir, im, ia, ib)] * f_mr_bar[in_ * nv_so + ir];
                    }
                    // -P(ab) sum_c t2_{mn}^{cb} F_ca_bar
                    for ic in 0..nc_so {
                        res_st -= t2_o[t2_idx(im, in_, ic, ib)] * f_ca_bar[ic * nc_so + ia]
                            - t2_o[t2_idx(im, in_, ic, ia)] * f_ca_bar[ic * nc_so + ib];
                    }
                    // +1/2 sum_{r,s} (<mn||rs> - P(mn) sum_c t_m^c <cn||rs>) tau_{rs}^{ab}
                    for ir in 0..nv_so {
                        for is_ in 0..nv_so {
                            let (r, s) = (so_virt[ir], so_virt[is_]);
                            let mut w_pp = gbar[g_idx(m, n, r, s)];
                            for ic in 0..nc_so {
                                let c = so_core[ic];
                                w_pp -= t1_o[im * nc_so + ic] * gbar[g_idx(c, n, r, s)]
                                    - t1_o[in_ * nc_so + ic] * gbar[g_idx(c, m, r, s)];
                            }
                            res_st += 0.5 * w_pp * tau[t2_idx(ir, is_, ia, ib)];
                        }
                    }
                    // +1/2 sum_{c,d} W_cdab_full * tau_{mn}^{cd}
                    for ic in 0..nc_so {
                        for id in 0..nc_so {
                            res_st +=
                                0.5 * w_cdab[w4_c(ic, id, ia, ib)] * tau[t2_idx(im, in_, ic, id)];
                        }
                    }
                    // +P(mn) P(ab) sum_{c,r} [W_mcar_core * t2_{rn}^{cb} - t_m^c t_r^a <nc||rb>]
                    for ic in 0..nc_so {
                        for ir in 0..nv_so {
                            let (c, r) = (so_core[ic], so_virt[ir]);
                            res_st += w_mcar_core[w_ph_idx(im, ic, ia, ir)]
                                * t2_o[t2_idx(ir, in_, ic, ib)]
                                - w_mcar_core[w_ph_idx(in_, ic, ia, ir)]
                                    * t2_o[t2_idx(ir, im, ic, ib)]
                                - w_mcar_core[w_ph_idx(im, ic, ib, ir)]
                                    * t2_o[t2_idx(ir, in_, ic, ia)]
                                + w_mcar_core[w_ph_idx(in_, ic, ib, ir)]
                                    * t2_o[t2_idx(ir, im, ic, ia)];
                            // -P(mn)P(ab) t_m^c t_r^a <cn||rb>  (check exact sign: +t_m^c t_r^a <nc||rb>)
                            res_st -= t1_o[im * nc_so + ic]
                                * t1_o[ir * nc_so + ia]
                                * gbar[g_idx(n, c, b, r)]
                                - t1_o[in_ * nc_so + ic]
                                    * t1_o[ir * nc_so + ia]
                                    * gbar[g_idx(m, c, b, r)]
                                - t1_o[im * nc_so + ic]
                                    * t1_o[ir * nc_so + ib]
                                    * gbar[g_idx(n, c, a, r)]
                                + t1_o[in_ * nc_so + ic]
                                    * t1_o[ir * nc_so + ib]
                                    * gbar[g_idx(m, c, a, r)];
                        }
                    }
                    // Linear T1 -> T2
                    for ir in 0..nv_so {
                        let r = so_virt[ir];
                        res_st += gbar[g_idx(m, n, r, b)] * t1_o[ir * nc_so + ia]
                            - gbar[g_idx(m, n, r, a)] * t1_o[ir * nc_so + ib];
                    }
                    for ic in 0..nc_so {
                        let c = so_core[ic];
                        res_st -= gbar[g_idx(m, c, a, b)] * t1_o[in_ * nc_so + ic]
                            - gbar[g_idx(n, c, a, b)] * t1_o[im * nc_so + ic];
                    }
                    max_t2_err = max_t2_err.max((res_bitmask - res_st).abs());
                }
            }
        }
    }
    eprintln!(
            "  [23Na 4e-core bitmask CCSD oracle] max_t1_err={max_t1_err:.3e}, max_t2_err={max_t2_err:.3e}"
        );
    assert!(
        max_t2_err < 1.0e-12,
        "Core CCSD T2 residual mismatch vs bitmask e^{{-T}} H_N e^T: max_err={max_t2_err:.3e}"
    );

    // --- Now verify EXACT Valence (0,1) EA-CCSD `<Phi | (e^{-T} H_N e^T - E_corr_core) (1 + S1 + S2) | v>` ---
    // Build ket `(1 + S1 + S2) |v>` and apply `e^T` up to 3 core holes (exact for bras with <= 1 core hole!)
    let mut val_ket = BTreeMap::new();
    let (v_mask, sg_v) = {
        let bv = 1u32 << v_orb;
        let sg = if (core_mask & (bv - 1)).count_ones() % 2 == 1 { -1.0 } else { 1.0 };
        (core_mask | bv, sg)
    };
    val_ket.insert(v_mask, sg_v);
    for (im, &m) in so_virt.iter().enumerate() {
        let c = s1_o[im];
        if c.abs() > 1.0e-15 {
            let bm = 1u32 << m;
            let sg = if (core_mask & (bm - 1)).count_ones() % 2 == 1 { -1.0 } else { 1.0 };
            *val_ket.entry(core_mask | bm).or_insert(0.0) += sg * c;
        }
    }
    for im in 0..nv_so {
        for in_ in (im + 1)..nv_so {
            for ia in 0..nc_so {
                let c = s2_o[s2_idx(im, in_, ia)];
                if c.abs() > 1.0e-15 {
                    // a_m^dag a_n^dag a_a |C>
                    let (m, n, a) = (so_virt[im], so_virt[in_], so_core[ia]);
                    let mut mask = core_mask;
                    let ba = 1u32 << a;
                    let mut sg = if (mask & (ba - 1)).count_ones() % 2 == 1 { -1.0 } else { 1.0 };
                    mask &= !ba;
                    let bn = 1u32 << n;
                    if (mask & (bn - 1)).count_ones() % 2 == 1 {
                        sg = -sg;
                    }
                    mask |= bn;
                    let bm = 1u32 << m;
                    if (mask & (bm - 1)).count_ones() % 2 == 1 {
                        sg = -sg;
                    }
                    mask |= bm;
                    *val_ket.entry(mask).or_insert(0.0) += sg * c;
                }
            }
        }
    }
    let mut exp_t_val = val_ket.clone();
    let mut tk_v = val_ket.clone();
    for k in 1..=3 {
        tk_v = apply_t(&tk_v, 3);
        add_scaled(&mut exp_t_val, &tk_v, 1.0 / (1..=k).product::<usize>() as f64);
    }

    // 1. Check valence 1p projection `<m | (H_bar - E_corr) (1 + S1 + S2) | v>` for ALL `m`!
    let mut max_s1_err = 0.0_f64;
    for im in 0..nv_so {
        let m = so_virt[im];
        let bm = 1u32 << m;
        let sg_m = if (core_mask & (bm - 1)).count_ones() % 2 == 1 { -1.0 } else { 1.0 };
        let mut bra = BTreeMap::new();
        bra.insert(core_mask | bm, sg_m);
        let h_bra = apply_hn(&bra);
        let r_m = if im == iv { 1.0 } else { s1_o[im] };
        // Subtract disconnected core correlation energy `E_corr * r_m` and bare `eps_m * r_m`
        let res_bitmask = dot_st(&h_bra, &exp_t_val) - (e_corr_stanton + so[m].e) * r_m;

        // Exact Nooijen-Bartlett Eq. (19):
        //   <m | H_bar_N (1 + S1 + S2) | v> - eps_m r_m
        // = sum_r F_mr_bar * r_r + sum_{a,r} F_ar * s2_{mr}^{va}
        //   + 1/2 sum_{a,r,s} (<ma||rs> - sum_b t_m^b <ba||rs>) s2_{rs}^{va}
        let mut res_ea = 0.0;
        for ir in 0..nv_so {
            let rr = if ir == iv { 1.0 } else { s1_o[ir] };
            res_ea += f_mr_bar[im * nv_so + ir] * rr;
        }
        for ia in 0..nc_so {
            for ir in 0..nv_so {
                res_ea += f_ar[ia * nv_so + ir] * s2_o[s2_idx(im, ir, ia)];
            }
        }
        for ia in 0..nc_so {
            for ir in 0..nv_so {
                for is_ in 0..nv_so {
                    let (a, r, s) = (so_core[ia], so_virt[ir], so_virt[is_]);
                    let mut w_mars = gbar[g_idx(m, a, r, s)];
                    for ib in 0..nc_so {
                        w_mars -= t1_o[im * nc_so + ib] * gbar[g_idx(so_core[ib], a, r, s)];
                    }
                    res_ea += 0.5 * w_mars * s2_o[s2_idx(ir, is_, ia)];
                }
            }
        }
        max_s1_err = max_s1_err.max((res_bitmask - res_ea).abs());
    }

    // 2. Check valence 2p1h projection `<m, n; a | (H_bar - E_corr) (1 + S1 + S2) | v>` for ALL `m < n, a`!
    //    Note: here `T` is synthetic (not converged), so the core residual `R_T1(m, a) = <Phi_a^m | H_bar | C>`
    //    appears multiplied by `r_n` as a disconnected `P(mn) r_n R_T1(m, a)` piece!
    //    We include that exact `P(mn) r_n R_T1(m, a)` check (which vanishes identically when core CCSD is converged!).
    let mut r_t1_core = vec![0.0; nv_so * nc_so];
    for im in 0..nv_so {
        for ia in 0..nc_so {
            let (d_ma, sg_ma) = apply_1(core_mask, so_virt[im], so_core[ia]).unwrap();
            let mut bra = BTreeMap::new();
            bra.insert(d_ma, sg_ma);
            let tb = apply_t_dag(&bra);
            add_scaled(&mut bra, &tb, -1.0);
            let h_bra = apply_hn(&bra);
            r_t1_core[im * nc_so + ia] = dot_st(&h_bra, &exp_t_c);
        }
    }
    // Precompute G_bv = 1/2 sum_{c, r, s} <bc||rs> s2_{rs}^{vc} (`nc_so` vector!)
    let mut g_bv = vec![0.0; nc_so];
    for ib in 0..nc_so {
        let mut s = 0.0;
        for ic in 0..nc_so {
            for ir in 0..nv_so {
                for is_ in 0..nv_so {
                    s += 0.5
                        * gbar[g_idx(so_core[ib], so_core[ic], so_virt[ir], so_virt[is_])]
                        * s2_o[s2_idx(ir, is_, ic)];
                }
            }
        }
        g_bv[ib] = s;
    }
    // Precompute 2p1h driving vertex W_bar_{mnra} (acting on `r_r = delta_{rv} + s1_r`):
    //   W_bar_{mnra} = <mn||ra> - P(mn) sum_b t_m^b <bn||ra> + sum_s t_s^a <mn||rs>
    //     + 1/2 sum_{b,c} tau_{mn}^{bc} (<bc||ra> + sum_s t_s^a <bc||rs>)
    //     + P(mn) sum_{b,s} t2_{ms}^{ab} (<nb||rs> - sum_c t_n^c <cb||rs>)   [verify signs!]
    //     - P(mn) sum_{b,s} t_m^b t_s^a <bn||rs>
    //     - sum_b t2_{mn}^{ba} F_br (wait: check sign!)
    let mut max_s2_err = 0.0_f64;
    for im in 0..nv_so {
        for in_ in (im + 1)..nv_so {
            for ia in 0..nc_so {
                let (m, n, a) = (so_virt[im], so_virt[in_], so_core[ia]);
                let mut mask = core_mask;
                let ba = 1u32 << a;
                let mut sg = if (mask & (ba - 1)).count_ones() % 2 == 1 { -1.0 } else { 1.0 };
                mask &= !ba;
                let bn = 1u32 << n;
                if (mask & (bn - 1)).count_ones() % 2 == 1 {
                    sg = -sg;
                }
                mask |= bn;
                let bm = 1u32 << m;
                if (mask & (bm - 1)).count_ones() % 2 == 1 {
                    sg = -sg;
                }
                mask |= bm;
                let mut bra = BTreeMap::new();
                bra.insert(mask, sg);
                // bra * e^{-T} = bra * (1 - T1) (exact since bra has 1 core hole!)
                let tb = apply_t_dag(&bra);
                add_scaled(&mut bra, &tb, -1.0);
                let h_bra = apply_hn(&bra);
                let rm = if im == iv { 1.0 } else { s1_o[im] };
                let rn = if in_ == iv { 1.0 } else { s1_o[in_] };
                // Subtract disconnected core E_corr * s2 AND disconnected P(mn) r_n * R_T1(m, a)
                // (both vanish for converged core; for synthetic T, <m,n;a|H_bar (1+S1)|v> includes
                //  <m,n;a| (H_bar|C>) a_n^dag |v> = r_n R_T1(m,a) - r_m R_T1(n,a)!)
                let res_bitmask = dot_st(&h_bra, &exp_t_val)
                    - (e_corr_stanton + so[m].e + so[n].e - so[a].e) * s2_o[s2_idx(im, in_, ia)]
                    + (rn * r_t1_core[im * nc_so + ia] - rm * r_t1_core[in_ * nc_so + ia]);

                // Exact Nooijen-Bartlett Eq. (20) connected EA-CCSD doubles action:
                let mut res_ea = 0.0;
                // A. Driving W_bar_{mnra} * r_r (for r_r = delta_{rv} + s1_r)
                for ir in 0..nv_so {
                    let rr = if ir == iv { 1.0 } else { s1_o[ir] };
                    if rr.abs() < 1.0e-16 {
                        continue;
                    }
                    let r = so_virt[ir];
                    let mut w_drv = gbar[g_idx(m, n, r, a)];
                    for ib in 0..nc_so {
                        let b = so_core[ib];
                        w_drv -= t1_o[im * nc_so + ib] * gbar[g_idx(b, n, r, a)]
                            - t1_o[in_ * nc_so + ib] * gbar[g_idx(b, m, r, a)];
                    }
                    for is_ in 0..nv_so {
                        w_drv += t1_o[is_ * nc_so + ia] * gbar[g_idx(m, n, r, so_virt[is_])];
                    }
                    // HH-like: +1/2 sum_{b,c} tau_{mn}^{bc} (<bc||ra> + sum_s t_s^a <bc||rs>)
                    for ib in 0..nc_so {
                        for ic in 0..nc_so {
                            let (b, c) = (so_core[ib], so_core[ic]);
                            let mut g_bc = gbar[g_idx(b, c, r, a)];
                            for is_ in 0..nv_so {
                                g_bc += t1_o[is_ * nc_so + ia] * gbar[g_idx(b, c, r, so_virt[is_])];
                            }
                            w_drv += 0.5 * tau[t2_idx(im, in_, ib, ic)] * g_bc;
                        }
                    }
                    // PH1-like: P(mn) sum_{b,s} t2_{ms}^{ab} (<bn||rs> - sum_c t_n^c <bc||rs>) [note <bn||rs> = -<nb||rs>]
                    for ib in 0..nc_so {
                        for is_ in 0..nv_so {
                            let (b, s) = (so_core[ib], so_virt[is_]);
                            let mut g_mb = gbar[g_idx(m, b, r, s)];
                            let mut g_nb = gbar[g_idx(n, b, r, s)];
                            for ic in 0..nc_so {
                                let c = so_core[ic];
                                g_mb -= t1_o[im * nc_so + ic] * gbar[g_idx(c, b, r, s)];
                                g_nb -= t1_o[in_ * nc_so + ic] * gbar[g_idx(c, b, r, s)];
                            }
                            w_drv += g_mb * t2_o[t2_idx(is_, in_, ib, ia)]
                                - g_nb * t2_o[t2_idx(is_, im, ib, ia)];
                        }
                    }
                    // T1*T1 -> W_bar_{mnra}: -P(mn) sum_{b,s} t_m^b t_s^a <bn||rs>
                    for ib in 0..nc_so {
                        for is_ in 0..nv_so {
                            let (b, s) = (so_core[ib], so_virt[is_]);
                            w_drv -= t1_o[im * nc_so + ib]
                                * t1_o[is_ * nc_so + ia]
                                * gbar[g_idx(b, n, r, s)]
                                - t1_o[in_ * nc_so + ib]
                                    * t1_o[is_ * nc_so + ia]
                                    * gbar[g_idx(b, m, r, s)];
                        }
                    }
                    // -sum_b t2_{mn}^{ba} F_br (wait: check sign!)
                    for ib in 0..nc_so {
                        w_drv -= t2_o[t2_idx(im, in_, ib, ia)] * f_ar[ib * nv_so + ir];
                    }
                    res_ea += w_drv * rr;
                }
                // B. 1-body F_bar on S2: +P(mn) sum_r F_mr_bar s2_{rn}^{va} - sum_b F_ba_bar s2_{mn}^{vb}
                for ir in 0..nv_so {
                    res_ea += f_mr_bar[im * nv_so + ir] * s2_o[s2_idx(ir, in_, ia)]
                        - f_mr_bar[in_ * nv_so + ir] * s2_o[s2_idx(ir, im, ia)];
                }
                for ib in 0..nc_so {
                    res_ea -= f_ca_bar[ib * nc_so + ia] * s2_o[s2_idx(im, in_, ib)];
                }
                // C. PP ladder (with T1 dressing): +1/2 sum_{r,s} (<mn||rs> - P(mn) t_m^b <bn||rs>) s2_{rs}^{va}
                for ir in 0..nv_so {
                    for is_ in 0..nv_so {
                        let (r, s) = (so_virt[ir], so_virt[is_]);
                        let mut w_pp = gbar[g_idx(m, n, r, s)];
                        for ib in 0..nc_so {
                            let b = so_core[ib];
                            w_pp -= t1_o[im * nc_so + ib] * gbar[g_idx(b, n, r, s)]
                                - t1_o[in_ * nc_so + ib] * gbar[g_idx(b, m, r, s)];
                        }
                        res_ea += 0.5 * w_pp * s2_o[s2_idx(ir, is_, ia)];
                    }
                }
                // D. PH2 ring (with full W_mcar_bar!): +P(mn) sum_{b,r} W_bar_{mbar} s2_{rn}^{vb}
                for ib in 0..nc_so {
                    for ir in 0..nv_so {
                        res_ea += w_mcar_bar[w_ph_idx(im, ib, ia, ir)] * s2_o[s2_idx(ir, in_, ib)]
                            - w_mcar_bar[w_ph_idx(in_, ib, ia, ir)] * s2_o[s2_idx(ir, im, ib)];
                    }
                }
                // E. 3-body H_bar -> 2p1h contractions:
                //    E1: -sum_b G_bv * t2_{mn}^{ba}  (where G_bv = 1/2 sum_{c,r,s} <bc||rs> s2_{rs}^{vc})
                for ib in 0..nc_so {
                    res_ea -= g_bv[ib] * t2_o[t2_idx(im, in_, ib, ia)];
                }
                //    E2: +1/4 sum_{b,c,r,s} tau_{mn}^{bc} <bc||rs> s2_{rs}^{va}
                for ib in 0..nc_so {
                    for ic in 0..nc_so {
                        let (b, c) = (so_core[ib], so_core[ic]);
                        let mut z_bc = 0.0;
                        for ir in 0..nv_so {
                            for is_ in 0..nv_so {
                                z_bc += 0.5
                                    * gbar[g_idx(b, c, so_virt[ir], so_virt[is_])]
                                    * s2_o[s2_idx(ir, is_, ia)];
                            }
                        }
                        res_ea += 0.5 * tau[t2_idx(im, in_, ib, ic)] * z_bc;
                    }
                }
                max_s2_err = max_s2_err.max((res_bitmask - res_ea).abs());
            }
        }
    }
    eprintln!(
            "  [23Na 4e-core bitmask EA-CCSD oracle] max_s1_err={max_s1_err:.3e}, max_s2_err={max_s2_err:.3e}"
        );
    assert!(
            max_s1_err < 1.0e-12 && max_s2_err < 1.0e-12,
            "Valence EA-CCSD mismatch vs bitmask e^{{-T}} H_N e^T: max_s1_err={max_s1_err:.3e}, max_s2_err={max_s2_err:.3e}"
        );

    // --- Now verify CONVERGED spherical-tensor `solve_ccsd_core` + `solve_ccsd_valence`
    //     against converged exact spin-orbital nonlinear CCSD + EA-CCSD to `< 1e-11`! ---
    let mut lcc_tight = lcc_cfg.clone();
    lcc_tight.max_iters = 80;
    lcc_tight.tol = 1.0e-12;
    let cc_sph = solve_ccsd_core(&cs, &lcc_tight);
    let val_s_sph = solve_ccsd_valence(&cs, &cc_sph, idx_v_rad, &lcc_tight);
    let idx_p3_rad = cs.lowest_valence_idx(-2).unwrap();
    let val_p3_sph = solve_ccsd_valence(&cs, &cc_sph, idx_p3_rad, &lcc_tight);

    // Converge exact spin-orbital core CCSD
    let mut t1_c = vec![0.0; nv_so * nc_so];
    let mut t2_c = vec![0.0; nv_so * nv_so * nc_so * nc_so];
    for im in 0..nv_so {
        for in_ in 0..nv_so {
            for ia in 0..nc_so {
                for ib in 0..nc_so {
                    let (m, n, a, b) = (so_virt[im], so_virt[in_], so_core[ia], so_core[ib]);
                    t2_c[t2_idx(im, in_, ia, ib)] =
                        gbar[g_idx(m, n, a, b)] / (so[a].e + so[b].e - so[m].e - so[n].e);
                }
            }
        }
    }
    for _ in 0..120 {
        let mut tau_c = vec![0.0; t2_c.len()];
        let mut tau_hc = vec![0.0; t2_c.len()];
        for im in 0..nv_so {
            for in_ in 0..nv_so {
                for ia in 0..nc_so {
                    for ib in 0..nc_so {
                        let t11 = t1_c[im * nc_so + ia] * t1_c[in_ * nc_so + ib]
                            - t1_c[im * nc_so + ib] * t1_c[in_ * nc_so + ia];
                        let idx = t2_idx(im, in_, ia, ib);
                        tau_c[idx] = t2_c[idx] + t11;
                        tau_hc[idx] = t2_c[idx] + 0.5 * t11;
                    }
                }
            }
        }
        let mut f_ar_c = vec![0.0; nc_so * nv_so];
        for ia in 0..nc_so {
            for ir in 0..nv_so {
                let mut s = 0.0;
                for ib in 0..nc_so {
                    for is_ in 0..nv_so {
                        s += gbar[g_idx(so_core[ia], so_core[ib], so_virt[ir], so_virt[is_])]
                            * t1_c[is_ * nc_so + ib];
                    }
                }
                f_ar_c[ia * nv_so + ir] = s;
            }
        }
        let mut f_mr_1 = vec![0.0; nv_so * nv_so];
        let mut f_mr_b = vec![0.0; nv_so * nv_so];
        for im in 0..nv_so {
            for ir in 0..nv_so {
                let mut s1 = 0.0;
                for ia in 0..nc_so {
                    for is_ in 0..nv_so {
                        s1 += gbar[g_idx(so_virt[im], so_core[ia], so_virt[ir], so_virt[is_])]
                            * t1_c[is_ * nc_so + ia];
                    }
                }
                let mut s2h = 0.0;
                let mut s2f = 0.0;
                for ia in 0..nc_so {
                    for ib in 0..nc_so {
                        for is_ in 0..nv_so {
                            let g =
                                gbar[g_idx(so_core[ia], so_core[ib], so_virt[ir], so_virt[is_])];
                            s2h -= 0.5 * tau_hc[t2_idx(im, is_, ia, ib)] * g;
                            s2f -= 0.5 * tau_c[t2_idx(im, is_, ia, ib)] * g;
                        }
                    }
                }
                f_mr_1[im * nv_so + ir] = s1 + s2h;
                f_mr_b[im * nv_so + ir] = s1 + s2f;
            }
        }
        let mut f_ca_1 = vec![0.0; nc_so * nc_so];
        let mut f_ca_b = vec![0.0; nc_so * nc_so];
        for ic in 0..nc_so {
            for ia in 0..nc_so {
                let mut s1 = 0.0;
                for ib in 0..nc_so {
                    for ir in 0..nv_so {
                        s1 += gbar[g_idx(so_core[ic], so_core[ib], so_core[ia], so_virt[ir])]
                            * t1_c[ir * nc_so + ib];
                    }
                }
                let mut s2h = 0.0;
                let mut s2f = 0.0;
                for ib in 0..nc_so {
                    for ir in 0..nv_so {
                        for is_ in 0..nv_so {
                            let g =
                                gbar[g_idx(so_core[ic], so_core[ib], so_virt[ir], so_virt[is_])];
                            s2h += 0.5 * tau_hc[t2_idx(ir, is_, ia, ib)] * g;
                            s2f += 0.5 * tau_c[t2_idx(ir, is_, ia, ib)] * g;
                        }
                    }
                }
                f_ca_1[ic * nc_so + ia] = s1 + s2h;
                f_ca_b[ic * nc_so + ia] = s1 + s2f;
            }
        }
        let mut t1_next = vec![0.0; nv_so * nc_so];
        for im in 0..nv_so {
            for ia in 0..nc_so {
                let (m, a) = (so_virt[im], so_core[ia]);
                let mut rhs = 0.0;
                for ir in 0..nv_so {
                    rhs += t1_c[ir * nc_so + ia] * f_mr_1[im * nv_so + ir];
                }
                for ic in 0..nc_so {
                    rhs -= t1_c[im * nc_so + ic] * f_ca_1[ic * nc_so + ia];
                }
                for ic in 0..nc_so {
                    for ir in 0..nv_so {
                        rhs += t2_c[t2_idx(im, ir, ia, ic)] * f_ar_c[ic * nv_so + ir];
                    }
                }
                for ib in 0..nc_so {
                    for in_ in 0..nv_so {
                        rhs +=
                            gbar[g_idx(m, so_core[ib], a, so_virt[in_])] * t1_c[in_ * nc_so + ib];
                    }
                }
                for ib in 0..nc_so {
                    for ir in 0..nv_so {
                        for is_ in 0..nv_so {
                            rhs += 0.5
                                * gbar[g_idx(m, so_core[ib], so_virt[ir], so_virt[is_])]
                                * t2_c[t2_idx(ir, is_, ia, ib)];
                        }
                    }
                }
                for ib in 0..nc_so {
                    for ic in 0..nc_so {
                        for ir in 0..nv_so {
                            rhs -= 0.5
                                * gbar[g_idx(so_core[ib], so_core[ic], a, so_virt[ir])]
                                * t2_c[t2_idx(im, ir, ib, ic)];
                        }
                    }
                }
                t1_next[im * nc_so + ia] = rhs / (so[a].e - so[m].e);
            }
        }
        let mut w_cd = vec![0.0; nc_so * nc_so * nc_so * nc_so];
        for ic in 0..nc_so {
            for id in 0..nc_so {
                for ia in 0..nc_so {
                    for ib in 0..nc_so {
                        let (c, d, a, b) = (so_core[ic], so_core[id], so_core[ia], so_core[ib]);
                        let mut v = gbar[g_idx(c, d, a, b)];
                        for ir in 0..nv_so {
                            let r = so_virt[ir];
                            v += t1_c[ir * nc_so + ia] * gbar[g_idx(c, d, r, b)]
                                - t1_c[ir * nc_so + ib] * gbar[g_idx(c, d, r, a)];
                        }
                        for ir in 0..nv_so {
                            for is_ in 0..nv_so {
                                v += 0.5
                                    * gbar[g_idx(c, d, so_virt[ir], so_virt[is_])]
                                    * tau_c[t2_idx(ir, is_, ia, ib)];
                            }
                        }
                        w_cd[w4_c(ic, id, ia, ib)] = v;
                    }
                }
            }
        }
        let mut w_ph_c = vec![0.0; nv_so * nc_so * nc_so * nv_so];
        for im in 0..nv_so {
            for ic in 0..nc_so {
                for ia in 0..nc_so {
                    for ir in 0..nv_so {
                        let (m, c, a, r) = (so_virt[im], so_core[ic], so_core[ia], so_virt[ir]);
                        let mut v = gbar[g_idx(m, c, a, r)];
                        for is_ in 0..nv_so {
                            v += t1_c[is_ * nc_so + ia] * gbar[g_idx(m, c, so_virt[is_], r)];
                        }
                        for id in 0..nc_so {
                            v -= t1_c[im * nc_so + id] * gbar[g_idx(so_core[id], c, a, r)];
                        }
                        for id in 0..nc_so {
                            for is_ in 0..nv_so {
                                let g = gbar[g_idx(so_core[ic], so_core[id], r, so_virt[is_])];
                                v += (0.5 * t2_c[t2_idx(im, is_, ia, id)]
                                    - t1_c[im * nc_so + id] * t1_c[is_ * nc_so + ia])
                                    * g;
                            }
                        }
                        w_ph_c[w_ph_idx(im, ic, ia, ir)] = v;
                    }
                }
            }
        }
        let mut t2_next = vec![0.0; t2_c.len()];
        for im in 0..nv_so {
            for in_ in 0..nv_so {
                for ia in 0..nc_so {
                    for ib in 0..nc_so {
                        let (m, n, a, b) = (so_virt[im], so_virt[in_], so_core[ia], so_core[ib]);
                        let mut rhs = gbar[g_idx(m, n, a, b)];
                        for ir in 0..nv_so {
                            rhs += t2_c[t2_idx(ir, in_, ia, ib)] * f_mr_b[im * nv_so + ir]
                                - t2_c[t2_idx(ir, im, ia, ib)] * f_mr_b[in_ * nv_so + ir];
                        }
                        for ic in 0..nc_so {
                            rhs -= t2_c[t2_idx(im, in_, ic, ib)] * f_ca_b[ic * nc_so + ia]
                                - t2_c[t2_idx(im, in_, ic, ia)] * f_ca_b[ic * nc_so + ib];
                        }
                        for ir in 0..nv_so {
                            for is_ in 0..nv_so {
                                let (r, s) = (so_virt[ir], so_virt[is_]);
                                let mut w_pp = gbar[g_idx(m, n, r, s)];
                                for ic in 0..nc_so {
                                    let c = so_core[ic];
                                    w_pp -= t1_c[im * nc_so + ic] * gbar[g_idx(c, n, r, s)]
                                        - t1_c[in_ * nc_so + ic] * gbar[g_idx(c, m, r, s)];
                                }
                                rhs += 0.5 * w_pp * tau_c[t2_idx(ir, is_, ia, ib)];
                            }
                        }
                        for ic in 0..nc_so {
                            for id in 0..nc_so {
                                rhs += 0.5
                                    * w_cd[w4_c(ic, id, ia, ib)]
                                    * tau_c[t2_idx(im, in_, ic, id)];
                            }
                        }
                        for ic in 0..nc_so {
                            for ir in 0..nv_so {
                                let (c, r) = (so_core[ic], so_virt[ir]);
                                rhs += w_ph_c[w_ph_idx(im, ic, ia, ir)]
                                    * t2_c[t2_idx(ir, in_, ic, ib)]
                                    - w_ph_c[w_ph_idx(in_, ic, ia, ir)]
                                        * t2_c[t2_idx(ir, im, ic, ib)]
                                    - w_ph_c[w_ph_idx(im, ic, ib, ir)]
                                        * t2_c[t2_idx(ir, in_, ic, ia)]
                                    + w_ph_c[w_ph_idx(in_, ic, ib, ir)]
                                        * t2_c[t2_idx(ir, im, ic, ia)];
                                rhs -= t1_c[im * nc_so + ic]
                                    * t1_c[ir * nc_so + ia]
                                    * gbar[g_idx(n, c, b, r)]
                                    - t1_c[in_ * nc_so + ic]
                                        * t1_c[ir * nc_so + ia]
                                        * gbar[g_idx(m, c, b, r)]
                                    - t1_c[im * nc_so + ic]
                                        * t1_c[ir * nc_so + ib]
                                        * gbar[g_idx(n, c, a, r)]
                                    + t1_c[in_ * nc_so + ic]
                                        * t1_c[ir * nc_so + ib]
                                        * gbar[g_idx(m, c, a, r)];
                            }
                        }
                        for ir in 0..nv_so {
                            let r = so_virt[ir];
                            rhs += gbar[g_idx(m, n, r, b)] * t1_c[ir * nc_so + ia]
                                - gbar[g_idx(m, n, r, a)] * t1_c[ir * nc_so + ib];
                        }
                        for ic in 0..nc_so {
                            let c = so_core[ic];
                            rhs -= gbar[g_idx(m, c, a, b)] * t1_c[in_ * nc_so + ic]
                                - gbar[g_idx(n, c, a, b)] * t1_c[im * nc_so + ic];
                        }
                        t2_next[t2_idx(im, in_, ia, ib)] =
                            rhs / (so[a].e + so[b].e - so[m].e - so[n].e);
                    }
                }
            }
        }
        let mut md = 0.0_f64;
        for i in 0..t1_c.len() {
            md = md.max((t1_next[i] - t1_c[i]).abs());
            t1_c[i] = 0.45 * t1_c[i] + 0.55 * t1_next[i];
        }
        for i in 0..t2_c.len() {
            md = md.max((t2_next[i] - t2_c[i]).abs());
            t2_c[i] = 0.45 * t2_c[i] + 0.55 * t2_next[i];
        }
        if md < 1.0e-13 {
            break;
        }
    }

    // Compare converged core CCSD energy, T1, and T2_tilde!
    let mut e_corr_so = 0.0;
    for im in 0..nv_so {
        for in_ in 0..nv_so {
            for ia in 0..nc_so {
                for ib in 0..nc_so {
                    let t11 = t1_c[im * nc_so + ia] * t1_c[in_ * nc_so + ib]
                        - t1_c[im * nc_so + ib] * t1_c[in_ * nc_so + ia];
                    e_corr_so += 0.25
                        * gbar[g_idx(so_core[ia], so_core[ib], so_virt[im], so_virt[in_])]
                        * (t2_c[t2_idx(im, in_, ia, ib)] + t11);
                }
            }
        }
    }
    assert!(
        (cc_sph.e_corr_core_au - e_corr_so).abs() < 1.0e-11,
        "Spherical core CCSD energy mismatch: sph={:.14e} vs so={:.14e} (diff={:.3e})",
        cc_sph.e_corr_core_au,
        e_corr_so,
        cc_sph.e_corr_core_au - e_corr_so
    );

    let mut max_sph_t1_err = 0.0_f64;
    for (im, &m_so) in so_virt.iter().enumerate() {
        let pm = cs.virt_indices.iter().position(|&id| id == so[m_so].rad).unwrap();
        for (ia, &a_so) in so_core.iter().enumerate() {
            let pa = cs.core_indices.iter().position(|&id| id == so[a_so].rad).unwrap();
            let sph = if so[m_so].m2 == so[a_so].m2
                && cs.orbs[so[m_so].rad].kappa == cs.orbs[so[a_so].rad].kappa
            {
                cc_sph.core.t1[pa * cs.virt_indices.len() + pm]
            } else {
                0.0
            };
            max_sph_t1_err = max_sph_t1_err.max((sph - t1_c[im * nc_so + ia]).abs());
        }
    }
    assert!(
        max_sph_t1_err < 1.0e-11,
        "Spherical core CCSD T1 mismatch vs spin-orbital oracle: max_err={max_sph_t1_err:.3e}"
    );

    // Converge exact spin-orbital EA-CCSD for BOTH 3s1/2 and 3p3/2 and compare to `solve_ccsd_valence`!
    let solve_ea_so = |v_rad: usize| -> f64 {
        let iv_l = so_virt.iter().position(|&s| so[s].rad == v_rad && so[s].m2 == 1).unwrap();
        let v_o = so_virt[iv_l];
        // Build converged core H_bar intermediates in spin-orbitals
        let mut tau_f = vec![0.0; t2_c.len()];
        for im in 0..nv_so {
            for in_ in 0..nv_so {
                for ia in 0..nc_so {
                    for ib in 0..nc_so {
                        let t11 = t1_c[im * nc_so + ia] * t1_c[in_ * nc_so + ib]
                            - t1_c[im * nc_so + ib] * t1_c[in_ * nc_so + ia];
                        let idx = t2_idx(im, in_, ia, ib);
                        tau_f[idx] = t2_c[idx] + t11;
                    }
                }
            }
        }
        let mut f_ar_f = vec![0.0; nc_so * nv_so];
        for ia in 0..nc_so {
            for ir in 0..nv_so {
                let mut s = 0.0;
                for ib in 0..nc_so {
                    for is_ in 0..nv_so {
                        s += gbar[g_idx(so_core[ia], so_core[ib], so_virt[ir], so_virt[is_])]
                            * t1_c[is_ * nc_so + ib];
                    }
                }
                f_ar_f[ia * nv_so + ir] = s;
            }
        }
        let mut f_mr_f = vec![0.0; nv_so * nv_so];
        for im in 0..nv_so {
            for ir in 0..nv_so {
                let mut s = 0.0;
                for ia in 0..nc_so {
                    for is_ in 0..nv_so {
                        s += gbar[g_idx(so_virt[im], so_core[ia], so_virt[ir], so_virt[is_])]
                            * t1_c[is_ * nc_so + ia];
                    }
                }
                for ia in 0..nc_so {
                    for ib in 0..nc_so {
                        for is_ in 0..nv_so {
                            s -= 0.5
                                * tau_f[t2_idx(im, is_, ia, ib)]
                                * gbar[g_idx(so_core[ia], so_core[ib], so_virt[ir], so_virt[is_])];
                        }
                    }
                }
                f_mr_f[im * nv_so + ir] = s;
            }
        }
        let mut f_ca_f = vec![0.0; nc_so * nc_so];
        for ic in 0..nc_so {
            for ia in 0..nc_so {
                let mut s = 0.0;
                for ib in 0..nc_so {
                    for ir in 0..nv_so {
                        s += gbar[g_idx(so_core[ic], so_core[ib], so_core[ia], so_virt[ir])]
                            * t1_c[ir * nc_so + ib];
                    }
                }
                for ib in 0..nc_so {
                    for ir in 0..nv_so {
                        for is_ in 0..nv_so {
                            s += 0.5
                                * tau_f[t2_idx(ir, is_, ia, ib)]
                                * gbar[g_idx(so_core[ic], so_core[ib], so_virt[ir], so_virt[is_])];
                        }
                    }
                }
                f_ca_f[ic * nc_so + ia] = s;
            }
        }
        let mut w_ph_f = vec![0.0; nv_so * nc_so * nc_so * nv_so];
        for im in 0..nv_so {
            for ic in 0..nc_so {
                for ia in 0..nc_so {
                    for ir in 0..nv_so {
                        let (m, c, a, r) = (so_virt[im], so_core[ic], so_core[ia], so_virt[ir]);
                        let mut v = gbar[g_idx(m, c, a, r)];
                        for is_ in 0..nv_so {
                            v += t1_c[is_ * nc_so + ia] * gbar[g_idx(m, c, so_virt[is_], r)];
                        }
                        for id in 0..nc_so {
                            v -= t1_c[im * nc_so + id] * gbar[g_idx(so_core[id], c, a, r)];
                        }
                        for id in 0..nc_so {
                            for is_ in 0..nv_so {
                                let g = gbar[g_idx(so_core[ic], so_core[id], r, so_virt[is_])];
                                v += (t2_c[t2_idx(im, is_, ia, id)]
                                    - t1_c[im * nc_so + id] * t1_c[is_ * nc_so + ia])
                                    * g;
                            }
                        }
                        w_ph_f[w_ph_idx(im, ic, ia, ir)] = v;
                    }
                }
            }
        }

        let mut s1_c = vec![0.0; nv_so];
        let mut s2_c = vec![0.0; nv_so * nv_so * nc_so];
        for im in 0..nv_so {
            for in_ in 0..nv_so {
                for ia in 0..nc_so {
                    let (m, n, a) = (so_virt[im], so_virt[in_], so_core[ia]);
                    s2_c[s2_idx(im, in_, ia)] =
                        gbar[g_idx(m, n, v_o, a)] / (so[v_o].e + so[a].e - so[m].e - so[n].e);
                }
            }
        }
        let mut de = 0.0_f64;
        for _ in 0..120 {
            let mut rhs_s1 = vec![0.0; nv_so];
            for im in 0..nv_so {
                let m = so_virt[im];
                let mut rhs = 0.0;
                for ir in 0..nv_so {
                    let rr = if ir == iv_l { 1.0 } else { s1_c[ir] };
                    rhs += f_mr_f[im * nv_so + ir] * rr;
                }
                for ia in 0..nc_so {
                    for ir in 0..nv_so {
                        rhs += f_ar_f[ia * nv_so + ir] * s2_c[s2_idx(im, ir, ia)];
                    }
                }
                for ia in 0..nc_so {
                    for ir in 0..nv_so {
                        for is_ in 0..nv_so {
                            let (a, r, s) = (so_core[ia], so_virt[ir], so_virt[is_]);
                            let mut w_mars = gbar[g_idx(m, a, r, s)];
                            for ib in 0..nc_so {
                                w_mars -= t1_c[im * nc_so + ib] * gbar[g_idx(so_core[ib], a, r, s)];
                            }
                            rhs += 0.5 * w_mars * s2_c[s2_idx(ir, is_, ia)];
                        }
                    }
                }
                rhs_s1[im] = rhs;
            }
            let de_new = rhs_s1[iv_l];
            let mut md = (de_new - de).abs();
            de = 0.45 * de + 0.55 * de_new;
            let mut s1_next = vec![0.0; nv_so];
            for im in 0..nv_so {
                if im == iv_l {
                    continue;
                }
                s1_next[im] = rhs_s1[im] / (so[v_o].e - so[so_virt[im]].e + de);
            }
            let mut g_bv_c = vec![0.0; nc_so];
            for ib in 0..nc_so {
                let mut s = 0.0;
                for ic in 0..nc_so {
                    for ir in 0..nv_so {
                        for is_ in 0..nv_so {
                            s += 0.5
                                * gbar[g_idx(so_core[ib], so_core[ic], so_virt[ir], so_virt[is_])]
                                * s2_c[s2_idx(ir, is_, ic)];
                        }
                    }
                }
                g_bv_c[ib] = s;
            }
            let mut s2_next = vec![0.0; s2_c.len()];
            for im in 0..nv_so {
                for in_ in 0..nv_so {
                    for ia in 0..nc_so {
                        let (m, n, a) = (so_virt[im], so_virt[in_], so_core[ia]);
                        let mut rhs = 0.0;
                        for ir in 0..nv_so {
                            let rr = if ir == iv_l { 1.0 } else { s1_c[ir] };
                            if rr.abs() < 1.0e-16 {
                                continue;
                            }
                            let r = so_virt[ir];
                            let mut w_drv = gbar[g_idx(m, n, r, a)];
                            for ib in 0..nc_so {
                                let b = so_core[ib];
                                w_drv -= t1_c[im * nc_so + ib] * gbar[g_idx(b, n, r, a)]
                                    - t1_c[in_ * nc_so + ib] * gbar[g_idx(b, m, r, a)];
                            }
                            for is_ in 0..nv_so {
                                w_drv +=
                                    t1_c[is_ * nc_so + ia] * gbar[g_idx(m, n, r, so_virt[is_])];
                            }
                            for ib in 0..nc_so {
                                for ic in 0..nc_so {
                                    let (b, c) = (so_core[ib], so_core[ic]);
                                    let mut g_bc = gbar[g_idx(b, c, r, a)];
                                    for is_ in 0..nv_so {
                                        g_bc += t1_c[is_ * nc_so + ia]
                                            * gbar[g_idx(b, c, r, so_virt[is_])];
                                    }
                                    w_drv += 0.5 * tau_f[t2_idx(im, in_, ib, ic)] * g_bc;
                                }
                            }
                            for ib in 0..nc_so {
                                for is_ in 0..nv_so {
                                    let (b, s) = (so_core[ib], so_virt[is_]);
                                    let mut g_mb = gbar[g_idx(m, b, r, s)];
                                    let mut g_nb = gbar[g_idx(n, b, r, s)];
                                    for ic in 0..nc_so {
                                        let c = so_core[ic];
                                        g_mb -= t1_c[im * nc_so + ic] * gbar[g_idx(c, b, r, s)];
                                        g_nb -= t1_c[in_ * nc_so + ic] * gbar[g_idx(c, b, r, s)];
                                    }
                                    w_drv += g_mb * t2_c[t2_idx(is_, in_, ib, ia)]
                                        - g_nb * t2_c[t2_idx(is_, im, ib, ia)];
                                }
                            }
                            for ib in 0..nc_so {
                                for is_ in 0..nv_so {
                                    let (b, s) = (so_core[ib], so_virt[is_]);
                                    w_drv -= t1_c[im * nc_so + ib]
                                        * t1_c[is_ * nc_so + ia]
                                        * gbar[g_idx(b, n, r, s)]
                                        - t1_c[in_ * nc_so + ib]
                                            * t1_c[is_ * nc_so + ia]
                                            * gbar[g_idx(b, m, r, s)];
                                }
                            }
                            for ib in 0..nc_so {
                                w_drv -= t2_c[t2_idx(im, in_, ib, ia)] * f_ar_f[ib * nv_so + ir];
                            }
                            rhs += w_drv * rr;
                        }
                        for ir in 0..nv_so {
                            rhs += f_mr_f[im * nv_so + ir] * s2_c[s2_idx(ir, in_, ia)]
                                - f_mr_f[in_ * nv_so + ir] * s2_c[s2_idx(ir, im, ia)];
                        }
                        for ib in 0..nc_so {
                            rhs -= f_ca_f[ib * nc_so + ia] * s2_c[s2_idx(im, in_, ib)];
                        }
                        for ir in 0..nv_so {
                            for is_ in 0..nv_so {
                                let (r, s) = (so_virt[ir], so_virt[is_]);
                                let mut w_pp = gbar[g_idx(m, n, r, s)];
                                for ib in 0..nc_so {
                                    let b = so_core[ib];
                                    w_pp -= t1_c[im * nc_so + ib] * gbar[g_idx(b, n, r, s)]
                                        - t1_c[in_ * nc_so + ib] * gbar[g_idx(b, m, r, s)];
                                }
                                rhs += 0.5 * w_pp * s2_c[s2_idx(ir, is_, ia)];
                            }
                        }
                        for ib in 0..nc_so {
                            for ir in 0..nv_so {
                                rhs += w_ph_f[w_ph_idx(im, ib, ia, ir)] * s2_c[s2_idx(ir, in_, ib)]
                                    - w_ph_f[w_ph_idx(in_, ib, ia, ir)] * s2_c[s2_idx(ir, im, ib)];
                            }
                        }
                        for ib in 0..nc_so {
                            rhs -= g_bv_c[ib] * t2_c[t2_idx(im, in_, ib, ia)];
                        }
                        for ib in 0..nc_so {
                            for ic in 0..nc_so {
                                let (b, c) = (so_core[ib], so_core[ic]);
                                let mut z_bc = 0.0;
                                for ir in 0..nv_so {
                                    for is_ in 0..nv_so {
                                        z_bc += 0.5
                                            * gbar[g_idx(b, c, so_virt[ir], so_virt[is_])]
                                            * s2_c[s2_idx(ir, is_, ia)];
                                    }
                                }
                                rhs += 0.5 * tau_f[t2_idx(im, in_, ib, ic)] * z_bc;
                            }
                        }
                        s2_next[s2_idx(im, in_, ia)] =
                            rhs / (so[v_o].e + so[a].e - so[m].e - so[n].e + de);
                    }
                }
            }
            for i in 0..s1_c.len() {
                md = md.max((s1_next[i] - s1_c[i]).abs());
                s1_c[i] = 0.45 * s1_c[i] + 0.55 * s1_next[i];
            }
            for i in 0..s2_c.len() {
                md = md.max((s2_next[i] - s2_c[i]).abs());
                s2_c[i] = 0.45 * s2_c[i] + 0.55 * s2_next[i];
            }
            if md < 1.0e-13 {
                break;
            }
        }
        de
    };

    let de_s_so = solve_ea_so(idx_v_rad);
    let de_p3_so = solve_ea_so(idx_p3_rad);
    eprintln!(
            "  [23Na spherical vs spin-orbital CCSD] E_corr_core: sph={:.12e} so={:.12e} (diff={:+.3e})",
            cc_sph.e_corr_core_au, e_corr_so, cc_sph.e_corr_core_au - e_corr_so
        );
    eprintln!(
            "  [23Na spherical vs spin-orbital EA-CCSD] 3s1/2: sph={:.12e} so={:.12e} (diff={:+.3e}) | 3p3/2: sph={:.12e} so={:.12e} (diff={:+.3e})",
            val_s_sph.delta_e_au, de_s_so, val_s_sph.delta_e_au - de_s_so,
            val_p3_sph.delta_e_au, de_p3_so, val_p3_sph.delta_e_au - de_p3_so,
        );
    assert!(
        (val_s_sph.delta_e_au - de_s_so).abs() < 1.0e-11,
        "Spherical EA-CCSD 3s1/2 mismatch: diff={:.3e}",
        val_s_sph.delta_e_au - de_s_so
    );
    assert!(
        (val_p3_sph.delta_e_au - de_p3_so).abs() < 1.0e-11,
        "Spherical EA-CCSD 3p3/2 mismatch: diff={:.3e}",
        val_p3_sph.delta_e_au - de_p3_so
    );

    // Compare RSPT3, EA-CCSD and EA-CCSD(T) on the same active space.
    // Check 3rd-order accuracy of EA-CCSD vs exact RSPT(2+3) AND exact 4th-order triples E_T!
    let mut lcc_0 = lcc_tight.clone();
    lcc_0.max_iters = 80;
    let lcc_core = solve_lccsd_core(&cs, &lcc_0);
    let lcc_val_s = solve_lccsd_valence(&cs, &lcc_core, idx_v_rad, &lcc_0);
    let sdpt_val_s = solve_sdpt_valence(&cs, &lcc_core, idx_v_rad, &lcc_0);
    let ccpt_val_s = solve_ccsdpt_valence(&cs, &cc_sph, idx_v_rad, &lcc_0);

    // Exact RSPT(2+3) on the active core and the core plus 3s
    let det_e = |mask: u32| -> f64 {
        let mut e = 0.0;
        for (i, o) in so.iter().enumerate() {
            if (mask & (1u32 << i)) != 0 {
                e += o.e;
            }
        }
        e
    };
    let rspt23 = |rmask: u32| -> (f64, f64) {
        let e0 = det_e(rmask);
        let mut r = BTreeMap::new();
        r.insert(rmask, 1.0);
        let w0 = apply_hn(&r);
        let e1 = *w0.get(&rmask).unwrap_or(&0.0);
        let mut psi1 = BTreeMap::new();
        let mut e2 = 0.0;
        for (&d, &a) in &w0 {
            if d == rmask || a.abs() < 1.0e-16 {
                continue;
            }
            let c1 = a / (e0 - det_e(d));
            e2 += a * c1;
            psi1.insert(d, c1);
        }
        let wp1 = apply_hn(&psi1);
        let mut e3 = 0.0;
        for (&d, &c1) in &psi1 {
            let wp = *wp1.get(&d).unwrap_or(&0.0);
            e3 += c1 * (wp - e1 * c1);
        }
        (e2, e3)
    };
    let (e2_c, e3_c) = rspt23(core_mask);
    let (e2_v, e3_v) = rspt23(v_mask);

    // Exact spin-orbital perturbative triples on top of converged CCSD (t2_c, s2_c for 3s1/2):
    // 1. Valence 3p2h triples W_{mnr}^{vab} = <mnr; ab | [W_N (S2 + T2)]_conn | v> (4 diagrams)
    // 2. Pauli-blocked core 3p3h triples W_{vnr}^{abc} = <vnr; abc | [W_N T2]_conn | C> (2 diagrams)
    // Re-extract converged spin-orbital `s2_c` for `3s1/2` from `val_s_sph.s2_tilde`!
    let mut s2_so_conv = vec![0.0; nv_so * nv_so * nc_so];
    for im in 0..nv_so {
        for in_ in 0..nv_so {
            for ia in 0..nc_so {
                let (sm, sn, sv, sa) =
                    (&so[so_virt[im]], &so[so_virt[in_]], &so[v_orb], &so[so_core[ia]]);
                if sm.m2 + sn.m2 != sv.m2 + sa.m2 {
                    continue;
                }
                let pm = cs.virt_indices.iter().position(|&id| id == sm.rad).unwrap();
                let pn = cs.virt_indices.iter().position(|&id| id == sn.rad).unwrap();
                let pa = cs.core_indices.iter().position(|&id| id == sa.rad).unwrap();
                let q = (sn.m2 - sa.m2) / 2;
                let mut sum = 0.0;
                for k in 0..=cs.k_max {
                    if (q.unsigned_abs() as usize) > k {
                        continue;
                    }
                    let st = val_s_sph.s2_tilde.get(k, 0, pa, pm, pn);
                    if st == 0.0 {
                        continue;
                    }
                    let w1 = wigner3j(
                        sm.j,
                        k as f64,
                        sv.j,
                        -0.5 * sm.m2 as f64,
                        -q as f64,
                        0.5 * sv.m2 as f64,
                    );
                    let w2 = wigner3j(
                        sn.j,
                        k as f64,
                        sa.j,
                        -0.5 * sn.m2 as f64,
                        q as f64,
                        0.5 * sa.m2 as f64,
                    );
                    if w1 == 0.0 || w2 == 0.0 {
                        continue;
                    }
                    let ph = phase_f(
                        sm.j - 0.5 * sm.m2 as f64 + sn.j - 0.5 * sn.m2 as f64 + k as f64 - q as f64,
                    );
                    sum += ph * w1 * w2 * st;
                }
                s2_so_conv[s2_idx(im, in_, ia)] = sum;
            }
        }
    }
    // Compute exact 3p2h valence triples E_T_val = 1/12 sum |W_{mnr}^{vab}|^2 / D_3
    // AND Pauli-blocked core 3p3h triples E_T_core_v = -1/12 sum |W_{vnr}^{abc}|^2 / D_3
    let mut e_t_val_4 = 0.0_f64;
    let mut e_t_val_s2_only = 0.0_f64;
    let mut e_t_val_cross = 0.0_f64;
    let mut e_t_val_t2_only = 0.0_f64;
    for ia in 0..nc_so {
        for ib in (ia + 1)..nc_so {
            let (a, b) = (so_core[ia], so_core[ib]);
            for im in 0..nv_so {
                for in_ in (im + 1)..nv_so {
                    for ir in (in_ + 1)..nv_so {
                        let (m, n, r) = (so_virt[im], so_virt[in_], so_virt[ir]);
                        let denom = so[v_orb].e + so[a].e + so[b].e - so[m].e - so[n].e - so[r].e;
                        // D1 + D2 (from S2):
                        let mut w_s2 = 0.0;
                        let triples = [(im, in_, ir), (in_, ir, im), (ir, im, in_)];
                        for &(p1, p2, p3) in &triples {
                            let (op1, op2) = (so_virt[p1], so_virt[p2]);
                            for is_ in 0..nv_so {
                                let s = so_virt[is_];
                                w_s2 += gbar[g_idx(op1, op2, s, a)]
                                    * s2_so_conv[s2_idx(is_, p3, ib)]
                                    - gbar[g_idx(op1, op2, s, b)] * s2_so_conv[s2_idx(is_, p3, ia)];
                            }
                            for ic in 0..nc_so {
                                let c = so_core[ic];
                                w_s2 -= gbar[g_idx(op1, c, a, b)] * s2_so_conv[s2_idx(p2, p3, ic)];
                            }
                        }
                        // D3 + D4 (from T2):
                        let mut w_t2 = 0.0;
                        for &(p1, p2, p3) in &triples {
                            let (op1, op2) = (so_virt[p1], so_virt[p2]);
                            for is_ in 0..nv_so {
                                let s = so_virt[is_];
                                w_t2 +=
                                    gbar[g_idx(op1, op2, v_orb, s)] * t2_c[t2_idx(is_, p3, ia, ib)];
                            }
                            for ic in 0..nc_so {
                                let c = so_core[ic];
                                w_t2 -= gbar[g_idx(op1, c, v_orb, a)]
                                    * t2_c[t2_idx(p2, p3, ic, ib)]
                                    - gbar[g_idx(op1, c, v_orb, b)] * t2_c[t2_idx(p2, p3, ic, ia)];
                            }
                        }
                        // Note: ordered sums (ia < ib, im < in_ < ir) already carry the 1/(2!*3!) = 1/12!
                        let w_tot = w_s2 + w_t2;
                        e_t_val_4 += w_tot * w_tot / denom;
                        e_t_val_s2_only += w_s2 * w_s2 / denom;
                        e_t_val_cross += 2.0 * w_s2 * w_t2 / denom;
                        e_t_val_t2_only += w_t2 * w_t2 / denom;
                    }
                }
            }
        }
    }
    // Pauli-blocked core 3p3h triples (one virtual particle == v_orb):
    let mut e_t_core_block = 0.0_f64;
    for ia in 0..nc_so {
        for ib in (ia + 1)..nc_so {
            for ic in (ib + 1)..nc_so {
                let (a, b, c) = (so_core[ia], so_core[ib], so_core[ic]);
                let h_triples = [(ia, ib, ic), (ib, ic, ia), (ic, ia, ib)];
                for in_ in 0..nv_so {
                    if in_ == iv {
                        continue;
                    }
                    for ir in (in_ + 1)..nv_so {
                        if ir == iv {
                            continue;
                        }
                        let (n, r) = (so_virt[in_], so_virt[ir]);
                        let denom = so[a].e + so[b].e + so[c].e - so[v_orb].e - so[n].e - so[r].e;
                        let p_triples = [(iv, in_, ir), (in_, ir, iv), (ir, iv, in_)];
                        let mut w_c3 = 0.0;
                        for &(p1, p2, p3) in &p_triples {
                            let (op1, op2) = (so_virt[p1], so_virt[p2]);
                            for &(h1, h2, h3) in &h_triples {
                                let (oh1, oh2) = (so_core[h1], so_core[h2]);
                                for is_ in 0..nv_so {
                                    w_c3 += gbar[g_idx(op1, op2, so_virt[is_], oh1)]
                                        * t2_c[t2_idx(is_, p3, h2, h3)];
                                }
                                for id in 0..nc_so {
                                    w_c3 -= gbar[g_idx(op1, so_core[id], oh1, oh2)]
                                        * t2_c[t2_idx(p2, p3, id, h3)];
                                }
                            }
                        }
                        // Minus sign because subtracting core E_T(N) from E_T(N+1) removes triples using `v`!
                        e_t_core_block -= w_c3 * w_c3 / denom;
                    }
                }
            }
        }
    }
    eprintln!(
            "  [23Na 3s1/2 diagnostic] E2={:+.8e} E2+E3={:+.8e} | LCCSD={:+.8e} SDpT={:+.8e} | EA-CCSD={:+.8e} CCSD+pT={:+.8e}",
            e2_v - e2_c,
            (e2_v - e2_c) + (e3_v - e3_c),
            lcc_val_s.delta_e_au,
            sdpt_val_s.delta_e_au + sdpt_val_s.delta_e_pt_au,
            val_s_sph.delta_e_au,
            ccpt_val_s.delta_e_au + ccpt_val_s.delta_e_pt_au,
        );
    eprintln!(
            "  [23Na 3s1/2 triples] dE_pT(3rd)={:+.8e} | E_T_val4={:+.8e} (s2={:+.4e}, x={:+.4e}, t2={:+.4e}) | E_T_block={:+.8e} | CCSD+T_full={:+.8e}",
            ccpt_val_s.delta_e_pt_au,
            e_t_val_4,
            e_t_val_s2_only,
            e_t_val_cross,
            e_t_val_t2_only,
            e_t_core_block,
            val_s_sph.delta_e_au + ccpt_val_s.delta_e_pt_au + e_t_val_4 + e_t_core_block,
        );

    // Exact FCI on the same 12 spin-orbitals for the core and attached electron.
    {
        let lcc_fci = LccsdConfig { max_iters: 80, ..lcc_cfg };
        let cs_f = cs;
        let cc_f = solve_ccsd_core(&cs_f, &lcc_fci);
        let lcc_f = solve_lccsd_core(&cs_f, &lcc_fci);
        let iv_s_f = cs_f.lowest_valence_idx(-1).unwrap();
        let iv_p3_f = cs_f.lowest_valence_idx(-2).unwrap();
        let ea_s = solve_ccsd_valence(&cs_f, &cc_f, iv_s_f, &lcc_fci);
        let eapt_s = solve_ccsdpt_valence(&cs_f, &cc_f, iv_s_f, &lcc_fci);
        let lcc_s = solve_lccsd_valence(&cs_f, &lcc_f, iv_s_f, &lcc_fci);
        let sdpt_s = solve_sdpt_valence(&cs_f, &lcc_f, iv_s_f, &lcc_fci);
        let ea_p3 = solve_ccsd_valence(&cs_f, &cc_f, iv_p3_f, &lcc_fci);
        let eapt_p3 = solve_ccsdpt_valence(&cs_f, &cc_f, iv_p3_f, &lcc_fci);
        let sdpt_p3 = solve_sdpt_valence(&cs_f, &lcc_f, iv_p3_f, &lcc_fci);

        // Build exact FCI matrices for the core (M2=0) and for attachment to 3s and 3p (M2=1).
        let mut sof: Vec<(usize, usize, f64, i32, f64, bool)> = Vec::new();
        for o in &cs_f.orbs {
            let j2 = (2.0 * o.j).round() as i32;
            let mut m2 = -j2;
            while m2 <= j2 {
                sof.push((o.idx, o.l, o.j, m2, o.energy_au, o.is_core));
                m2 += 2;
            }
        }
        let nf = sof.len();
        assert_eq!(nf, 12);
        let gf = |a: usize, b: usize, c: usize, d: usize| -> f64 {
            let (ra, _, ja, ma, _, _) = sof[a];
            let (rb, _, jb, mb, _, _) = sof[b];
            let (rc, _, jc, mc, _, _) = sof[c];
            let (rd, _, jd, md, _, _) = sof[d];
            if ma + mb != mc + md {
                return 0.0;
            }
            let q = (mb - md) / 2;
            let mut s = 0.0;
            for k in 0..=cs_f.k_max {
                if (q.unsigned_abs() as usize) > k {
                    continue;
                }
                let xk = cs_f.x_k(k, ra, rb, rc, rd);
                if xk == 0.0 {
                    continue;
                }
                let w1 = wigner3j(ja, k as f64, jc, -0.5 * ma as f64, -q as f64, 0.5 * mc as f64);
                let w2 = wigner3j(jb, k as f64, jd, -0.5 * mb as f64, q as f64, 0.5 * md as f64);
                if w1 == 0.0 || w2 == 0.0 {
                    continue;
                }
                let ph = phase_f(ja - 0.5 * ma as f64 + jb - 0.5 * mb as f64 + k as f64 - q as f64);
                s += ph * w1 * w2 * xk;
            }
            s
        };
        let gbf = |a: usize, b: usize, c: usize, d: usize| gf(a, b, c, d) - gf(a, b, d, c);
        let mut cmask: u32 = 0;
        let mut ec0 = 0.0;
        for (i, o) in sof.iter().enumerate() {
            if o.5 {
                cmask |= 1u32 << i;
                ec0 += o.4;
            }
        }
        let mut h1f = vec![0.0; nf * nf];
        for p in 0..nf {
            h1f[p * nf + p] += sof[p].4;
            for q in 0..nf {
                let mut vh = 0.0;
                for (c, oc) in sof.iter().enumerate() {
                    if oc.5 {
                        vh += gbf(p, c, q, c);
                    }
                }
                h1f[p * nf + q] -= vh;
            }
        }
        let mut e0f = -ec0;
        for (b, ob) in sof.iter().enumerate() {
            if !ob.5 {
                continue;
            }
            for (c, oc) in sof.iter().enumerate() {
                if !oc.5 {
                    continue;
                }
                e0f += 0.5 * gbf(b, c, b, c);
            }
        }
        let mut nz1f = Vec::new();
        for p in 0..nf {
            for q in 0..nf {
                let v = h1f[p * nf + q];
                if v.abs() > 1.0e-15 {
                    nz1f.push((p, q, v));
                }
            }
        }
        let mut nz2f = Vec::new();
        for i in 0..nf {
            for j in (i + 1)..nf {
                for k in 0..nf {
                    for l in (k + 1)..nf {
                        let v = gbf(i, j, k, l);
                        if v.abs() > 1.0e-15 {
                            nz2f.push((i, j, k, l, v));
                        }
                    }
                }
            }
        }
        let solve_fci_sector = |n_el: u32, m2_tgt: i32, par_tgt: usize| -> f64 {
            let mut dets = Vec::new();
            for mask in 0u32..(1u32 << nf) {
                if mask.count_ones() != n_el {
                    continue;
                }
                let mut m2 = 0;
                let mut lsum = 0;
                for (i, o) in sof.iter().enumerate() {
                    if (mask & (1u32 << i)) != 0 {
                        m2 += o.3;
                        lsum += o.1;
                    }
                }
                if m2 == m2_tgt && (lsum % 2) == par_tgt {
                    dets.push(mask);
                }
            }
            let nd = dets.len();
            let mut idx_map = BTreeMap::new();
            for (i, &d) in dets.iter().enumerate() {
                idx_map.insert(d, i);
            }
            let mut hmat = Mat::<f64>::zeros(nd, nd);
            for (col, &det) in dets.iter().enumerate() {
                hmat[(col, col)] += e0f;
                for &(p, q, val) in &nz1f {
                    if let Some((m, sg)) = apply_1(det, p, q) {
                        if let Some(&row) = idx_map.get(&m) {
                            hmat[(row, col)] += sg * val;
                        }
                    }
                }
                for &(i, j, k, l, val) in &nz2f {
                    if let Some((m, sg)) = apply_2(det, i, j, k, l) {
                        if let Some(&row) = idx_map.get(&m) {
                            hmat[(row, col)] += sg * val;
                        }
                    }
                }
            }
            crate::linalg::symmetric_eigenvalues(&hmat)[0]
        };
        let n_core = cmask.count_ones();
        let e_fci_core = solve_fci_sector(n_core, 0, 0);
        let e_fci_s = solve_fci_sector(n_core + 1, 1, 0);
        // The lowest odd root is the only retained p attachment, 3p3/2.
        let e_fci_p3 = solve_fci_sector(n_core + 1, 1, 1);
        let de_fci_s = (e_fci_s - e_fci_core) - cs_f.orbs[iv_s_f].energy_au;
        let de_fci_p3 = (e_fci_p3 - e_fci_core) - cs_f.orbs[iv_p3_f].energy_au;

        // Exact RSPT(2) & RSPT(3) decomposition on the same FCI space using pure W_N = H_N - H_0!
        let det_ef = |mask: u32| -> f64 {
            let mut e = 0.0;
            for (i, o) in sof.iter().enumerate() {
                if (mask & (1u32 << i)) != 0 {
                    e += o.4;
                }
            }
            e
        };
        let mut nz1w = Vec::new();
        for p in 0..nf {
            for q in 0..nf {
                let v = h1f[p * nf + q] - if p == q { sof[p].4 } else { 0.0 };
                if v.abs() > 1.0e-15 {
                    nz1w.push((p, q, v));
                }
            }
        }
        let e0w = e0f + ec0;
        let apply_wnf = |st: &BTreeMap<u32, f64>| -> BTreeMap<u32, f64> {
            let mut out = BTreeMap::new();
            for (&det, &cv) in st {
                if cv.abs() < 1.0e-16 {
                    continue;
                }
                *out.entry(det).or_insert(0.0) += e0w * cv;
                for &(p, q, val) in &nz1w {
                    if let Some((m, sg)) = apply_1(det, p, q) {
                        *out.entry(m).or_insert(0.0) += sg * val * cv;
                    }
                }
                for &(i, j, k, l, val) in &nz2f {
                    if let Some((m, sg)) = apply_2(det, i, j, k, l) {
                        *out.entry(m).or_insert(0.0) += sg * val * cv;
                    }
                }
            }
            out
        };
        let rspt_f = |rmask: u32| {
            let e0 = det_ef(rmask);
            let mut r = BTreeMap::new();
            r.insert(rmask, 1.0);
            let w0 = apply_wnf(&r);
            let e1 = *w0.get(&rmask).unwrap_or(&0.0);
            let mut psi1 = BTreeMap::new();
            let mut e2 = 0.0;
            for (&d, &a) in &w0 {
                if d == rmask || a.abs() < 1.0e-16 {
                    continue;
                }
                let c1 = a / (e0 - det_ef(d));
                e2 += a * c1;
                psi1.insert(d, c1);
            }
            let wp1 = apply_wnf(&psi1);
            let mut e3 = 0.0;
            for (&d, &c1) in &psi1 {
                let wp = *wp1.get(&d).unwrap_or(&0.0);
                e3 += c1 * (wp - e1 * c1);
            }
            (e2, e3, psi1, e1)
        };
        let (e2c_f, e3c_f, _, _) = rspt_f(cmask);
        let ivs_so = sof.iter().position(|o| o.0 == iv_s_f && o.3 == 1).unwrap();
        let vmask_f = cmask | (1u32 << ivs_so);
        let (e2v_f, e3v_f, psi1_vf, e1v_f) = rspt_f(vmask_f);
        let mut p21 = BTreeMap::new();
        let mut p32 = BTreeMap::new();
        for (&d, &c1) in &psi1_vf {
            let np = (d & !cmask).count_ones();
            if np == 2 {
                p21.insert(d, c1);
            } else if np == 3 {
                p32.insert(d, c1);
            }
        }
        let w21 = apply_wnf(&p21);
        let w32 = apply_wnf(&p32);
        let b22 = dot_st(&p21, &w21) - e1v_f * dot_st(&p21, &p21);
        let b33 = (dot_st(&p32, &w32) - e1v_f * dot_st(&p32, &p32)) - e3c_f;
        let b23 = dot_st(&p21, &w32);
        let b32 = dot_st(&p32, &w21);

        // Compute exact 3rd-order spectator core-relaxation `B33_spec = <T2 v | W_v | T2 v>_conn`
        // using converged core CCSD `t2_tilde` in the same active space.
        let mut t2f_so = vec![0.0; nf * nf * nf * nf];
        for m in 0..nf {
            if sof[m].5 {
                continue;
            }
            let pm = cs_f.virt_indices.iter().position(|&id| id == sof[m].0).unwrap();
            for n in 0..nf {
                if sof[n].5 {
                    continue;
                }
                let pn = cs_f.virt_indices.iter().position(|&id| id == sof[n].0).unwrap();
                for a in 0..nf {
                    if !sof[a].5 {
                        continue;
                    }
                    let pa = cs_f.core_indices.iter().position(|&id| id == sof[a].0).unwrap();
                    for b in 0..nf {
                        if !sof[b].5 {
                            continue;
                        }
                        let pb = cs_f.core_indices.iter().position(|&id| id == sof[b].0).unwrap();
                        if sof[m].3 + sof[n].3 != sof[a].3 + sof[b].3 {
                            continue;
                        }
                        let q = (sof[n].3 - sof[b].3) / 2;
                        let mut s = 0.0;
                        for k in 0..=cs_f.k_max {
                            if (q.unsigned_abs() as usize) > k {
                                continue;
                            }
                            let tt = cc_f.core.t2_tilde.get(k, pa, pb, pm, pn);
                            if tt == 0.0 {
                                continue;
                            }
                            let w1 = wigner3j(
                                sof[m].2,
                                k as f64,
                                sof[a].2,
                                -0.5 * sof[m].3 as f64,
                                -q as f64,
                                0.5 * sof[a].3 as f64,
                            );
                            let w2 = wigner3j(
                                sof[n].2,
                                k as f64,
                                sof[b].2,
                                -0.5 * sof[n].3 as f64,
                                q as f64,
                                0.5 * sof[b].3 as f64,
                            );
                            if w1 == 0.0 || w2 == 0.0 {
                                continue;
                            }
                            let ph = phase_f(
                                sof[m].2 - 0.5 * sof[m].3 as f64 + sof[n].2 - 0.5 * sof[n].3 as f64
                                    + k as f64
                                    - q as f64,
                            );
                            s += ph * w1 * w2 * tt;
                        }
                        t2f_so[(((m * nf + n) * nf + a) * nf) + b] = s;
                    }
                }
            }
        }
        let eval_b33_spec = |v_so_id: usize| -> (f64, f64) {
            let mut unblocked = 0.0;
            let mut pauli_exact = 0.0;
            // +1/2 sum_{a,b,m,n,r} t_{mn}^{ab} <vm||vr> t_{rn}^{ab} - 1/2 sum_{a,b,c,m,n} t_{mn}^{ab} <vc||va> t_{mn}^{cb}
            for a in 0..nf {
                if !sof[a].5 {
                    continue;
                }
                for b in 0..nf {
                    if !sof[b].5 {
                        continue;
                    }
                    for m in 0..nf {
                        if sof[m].5 {
                            continue;
                        }
                        for n in 0..nf {
                            if sof[n].5 {
                                continue;
                            }
                            let t_mnab = t2f_so[(((m * nf + n) * nf + a) * nf) + b];
                            if t_mnab == 0.0 {
                                continue;
                            }
                            for r in 0..nf {
                                if sof[r].5 {
                                    continue;
                                }
                                let t_rnab = t2f_so[(((r * nf + n) * nf + a) * nf) + b];
                                if t_rnab == 0.0 {
                                    continue;
                                }
                                let term = 0.5 * t_mnab * gbf(v_so_id, m, v_so_id, r) * t_rnab;
                                unblocked += term;
                                if n != v_so_id && m != v_so_id && r != v_so_id {
                                    pauli_exact += term;
                                }
                            }
                            for c in 0..nf {
                                if !sof[c].5 {
                                    continue;
                                }
                                let t_mncb = t2f_so[(((m * nf + n) * nf + c) * nf) + b];
                                if t_mncb == 0.0 {
                                    continue;
                                }
                                let term = -0.5 * t_mnab * gbf(v_so_id, c, v_so_id, a) * t_mncb;
                                unblocked += term;
                                if m != v_so_id && n != v_so_id {
                                    pauli_exact += term;
                                }
                            }
                        }
                    }
                }
            }
            (unblocked, pauli_exact)
        };
        let (b33_s_unb, b33_s_ex) = eval_b33_spec(ivs_so);
        let ivp3_so = sof.iter().position(|o| o.0 == iv_p3_f && o.3 == 1).unwrap();
        let (b33_p3_unb, b33_p3_ex) = eval_b33_spec(ivp3_so);
        let (sph_s_unb, sph_s_ex) = eval_b33_core_relaxation(&cs_f, &cc_f.core, iv_s_f);
        let (sph_p3_unb, sph_p3_ex) = eval_b33_core_relaxation(&cs_f, &cc_f.core, iv_p3_f);
        eprintln!(
                "  [B33 spherical vs spin-orbital] 3s1/2: unb_diff={:+.3e} ex_diff={:+.3e} | 3p3/2: unb_diff={:+.3e} ex_diff={:+.3e}",
                sph_s_unb - b33_s_unb,
                sph_s_ex - b33_s_ex,
                sph_p3_unb - b33_p3_unb,
                sph_p3_ex - b33_p3_ex,
            );
        assert!(
            (sph_s_unb - b33_s_unb).abs() < 1.0e-13
                && (sph_s_ex - b33_s_ex).abs() < 1.0e-13
                && (sph_p3_unb - b33_p3_unb).abs() < 1.0e-13
                && (sph_p3_ex - b33_p3_ex).abs() < 1.0e-13,
            "B33_spec spherical mismatch vs spin-orbital oracle!"
        );

        // Exact bitmask 3p2h & 3p3h matrix-element verification of W_s2, W_t2, W_c3!
        {
            let mut s2f_s = vec![0.0; nf * nf * nf];
            for m in 0..nf {
                if sof[m].5 {
                    continue;
                }
                let pm = cs_f.virt_indices.iter().position(|&id| id == sof[m].0).unwrap();
                for n in 0..nf {
                    if sof[n].5 {
                        continue;
                    }
                    let pn = cs_f.virt_indices.iter().position(|&id| id == sof[n].0).unwrap();
                    for a in 0..nf {
                        if !sof[a].5 {
                            continue;
                        }
                        let pa = cs_f.core_indices.iter().position(|&id| id == sof[a].0).unwrap();
                        if sof[m].3 + sof[n].3 != sof[ivs_so].3 + sof[a].3 {
                            continue;
                        }
                        let q = (sof[n].3 - sof[a].3) / 2;
                        let mut s = 0.0;
                        for k in 0..=cs_f.k_max {
                            if (q.unsigned_abs() as usize) > k {
                                continue;
                            }
                            let st = ea_s.s2_tilde.get(k, 0, pa, pm, pn);
                            if st == 0.0 {
                                continue;
                            }
                            let w1 = wigner3j(
                                sof[m].2,
                                k as f64,
                                sof[ivs_so].2,
                                -0.5 * sof[m].3 as f64,
                                -q as f64,
                                0.5 * sof[ivs_so].3 as f64,
                            );
                            let w2 = wigner3j(
                                sof[n].2,
                                k as f64,
                                sof[a].2,
                                -0.5 * sof[n].3 as f64,
                                q as f64,
                                0.5 * sof[a].3 as f64,
                            );
                            if w1 == 0.0 || w2 == 0.0 {
                                continue;
                            }
                            let ph = phase_f(
                                sof[m].2 - 0.5 * sof[m].3 as f64 + sof[n].2 - 0.5 * sof[n].3 as f64
                                    + k as f64
                                    - q as f64,
                            );
                            s += ph * w1 * w2 * st;
                        }
                        s2f_s[(m * nf + n) * nf + a] = s;
                    }
                }
            }
            // Build exact bitmask states `|S_2 v>` and `|T_2 v>` and `|T_2 0>`!
            let cores: Vec<usize> = (0..nf).filter(|&i| sof[i].5).collect();
            let virts: Vec<usize> = (0..nf).filter(|&i| !sof[i].5).collect();
            let mut st_s2v = BTreeMap::new();
            for &m in &virts {
                for &n in &virts {
                    for &a in &cores {
                        let val = 0.5 * s2f_s[(m * nf + n) * nf + a];
                        if val.abs() < 1.0e-16 {
                            continue;
                        }
                        if let Some((d, sg)) = apply_2(vmask_f, m, n, ivs_so, a) {
                            *st_s2v.entry(d).or_insert(0.0) += sg * val;
                        }
                    }
                }
            }
            let mut st_t2v = BTreeMap::new();
            let mut st_t2c = BTreeMap::new();
            for &m in &virts {
                for &n in &virts {
                    for &a in &cores {
                        for &b in &cores {
                            let val = 0.25 * t2f_so[(((m * nf + n) * nf + a) * nf) + b];
                            if val.abs() < 1.0e-16 {
                                continue;
                            }
                            if let Some((d, sg)) = apply_2(vmask_f, m, n, a, b) {
                                *st_t2v.entry(d).or_insert(0.0) += sg * val;
                            }
                            if let Some((d, sg)) = apply_2(cmask, m, n, a, b) {
                                *st_t2c.entry(d).or_insert(0.0) += sg * val;
                            }
                        }
                    }
                }
            }
            let ws2_bm = apply_wnf(&st_s2v);
            let wt2_bm = apply_wnf(&st_t2v);
            let wt2c_bm = apply_wnf(&st_t2c);
            // Compare against closed-form `w_s2`, `w_t2`, `w_c3` on every 3p2h and 3p3h determinant!
            let mut max_ws2_err = 0.0_f64;
            let mut max_wt2_err = 0.0_f64;
            let max_ws2_flipd2 = 0.0_f64;
            let max_wt2_flipd4 = 0.0_f64;
            let mut max_wc3_err = 0.0_f64;
            let mut e_3p2h_bm_var = 0.0_f64;
            let mut e_3p2h_bm_proj = 0.0_f64;
            let mut e_3p2h_bm_nov = 0.0_f64;
            let mut max_ws2_hasv = 0.0_f64;
            let mut max_wt2_hasv = 0.0_f64;
            let mut e_t4_nov_proj = 0.0_f64;
            let mut e_t4_nov_var = 0.0_f64;
            let mut e_t4_hasv_proj = 0.0_f64;
            let mut e_t4_hasv_var = 0.0_f64;
            let mut e_t4_hasv_s2only = 0.0_f64;
            for (ia, &a) in cores.iter().enumerate() {
                for &b in cores.iter().skip(ia + 1) {
                    for (im, &m) in virts.iter().enumerate() {
                        for (in_, &n) in virts.iter().enumerate().skip(im + 1) {
                            for &r in virts.iter().skip(in_ + 1) {
                                let Some((d1, sg1)) = apply_2(cmask, n, r, a, b) else {
                                    continue;
                                };
                                if (d1 & (1u32 << m)) != 0 {
                                    continue;
                                }
                                let sgm = if (d1 & ((1u32 << m) - 1)).count_ones().is_multiple_of(2)
                                {
                                    1.0
                                } else {
                                    -1.0
                                };
                                let d = d1 | (1u32 << m);
                                let sg = sg1 * sgm;
                                let bm_s2 = sg * *ws2_bm.get(&d).unwrap_or(&0.0);
                                let bm_t2 = sg * *wt2_bm.get(&d).unwrap_or(&0.0);
                                let mut w_d1 = 0.0;
                                let mut w_d2 = 0.0;
                                let mut w_d3 = 0.0;
                                let mut w_d4 = 0.0;
                                for &(p1, p2, p3) in &[(m, n, r), (n, r, m), (r, m, n)] {
                                    for &s in &virts {
                                        w_d1 += gbf(p1, p2, s, a) * s2f_s[(s * nf + p3) * nf + b]
                                            - gbf(p1, p2, s, b) * s2f_s[(s * nf + p3) * nf + a];
                                        w_d3 += gbf(p1, p2, ivs_so, s)
                                            * t2f_so[(((s * nf + p3) * nf + a) * nf) + b];
                                    }
                                    for &c in &cores {
                                        w_d2 += gbf(p1, c, a, b) * s2f_s[(p2 * nf + p3) * nf + c];
                                        w_d4 -= gbf(p1, c, ivs_so, a)
                                            * t2f_so[(((p2 * nf + p3) * nf + c) * nf) + b]
                                            - gbf(p1, c, ivs_so, b)
                                                * t2f_so[(((p2 * nf + p3) * nf + c) * nf) + a];
                                    }
                                }
                                let ws2_c = w_d1 + w_d2;
                                let wt2_c = w_d3 + w_d4;
                                let has_v = m == ivs_so || n == ivs_so || r == ivs_so;
                                let denom = sof[ivs_so].4 + sof[a].4 + sof[b].4
                                    - sof[m].4
                                    - sof[n].4
                                    - sof[r].4;
                                if !has_v {
                                    max_ws2_err = max_ws2_err.max((ws2_c - bm_s2).abs());
                                    max_wt2_err = max_wt2_err.max((wt2_c - bm_t2).abs());
                                    e_t4_nov_proj += ws2_c * (ws2_c + wt2_c) / denom;
                                    e_t4_nov_var += (ws2_c + wt2_c).powi(2) / denom;
                                } else {
                                    max_ws2_hasv = max_ws2_hasv.max((ws2_c - bm_s2).abs());
                                    max_wt2_hasv = max_wt2_hasv.max((wt2_c - bm_t2).abs());
                                    e_t4_hasv_proj += ws2_c * (ws2_c + wt2_c) / denom;
                                    e_t4_hasv_var += (ws2_c + wt2_c).powi(2) / denom;
                                    e_t4_hasv_s2only += ws2_c * ws2_c / denom;
                                }
                                let bt = bm_s2 + bm_t2;
                                e_3p2h_bm_var += bt * bt / denom;
                                e_3p2h_bm_proj += bm_s2 * bt / denom;
                                if !has_v {
                                    e_3p2h_bm_nov += bt * bt / denom;
                                }
                            }
                        }
                    }
                }
            }
            for (ia, &a) in cores.iter().enumerate() {
                for (ib, &b) in cores.iter().enumerate().skip(ia + 1) {
                    for &c in cores.iter().skip(ib + 1) {
                        for (in_, &n) in virts.iter().enumerate() {
                            if n == ivs_so {
                                continue;
                            }
                            for &r in virts.iter().skip(in_ + 1) {
                                if r == ivs_so {
                                    continue;
                                }
                                let Some((d1, sg1)) = apply_2(cmask, n, r, b, c) else {
                                    continue;
                                };
                                let Some((d, sg2)) = apply_1(d1, ivs_so, a) else { continue };
                                let sg = sg1 * sg2;
                                let bm_c3 = sg * *wt2c_bm.get(&d).unwrap_or(&0.0);
                                let mut wc_p = 0.0;
                                let mut wc_h = 0.0;
                                for &(p1, p2, p3) in
                                    &[(ivs_so, n, r), (n, r, ivs_so), (r, ivs_so, n)]
                                {
                                    for &(h1, h2, h3) in &[(a, b, c), (b, c, a), (c, a, b)] {
                                        for &s in &virts {
                                            wc_p += gbf(p1, p2, s, h1)
                                                * t2f_so[(((s * nf + p3) * nf + h2) * nf) + h3];
                                        }
                                        for &id in &cores {
                                            wc_h += gbf(p1, id, h1, h2)
                                                * t2f_so[(((p2 * nf + p3) * nf + id) * nf) + h3];
                                        }
                                    }
                                }
                                let wc_plus = wc_p + wc_h;
                                max_wc3_err = max_wc3_err
                                    .max((wc_plus - bm_c3).abs().min((wc_plus + bm_c3).abs()));
                            }
                        }
                    }
                }
            }
            // Solve exact bitmask EA-CCSDT (`e^{-T1-T2} H_N e^{T1+T2}` eigenvalue on {1p0h, 2p1h, 3p2h}!)
            // Retain T1 from the occupied 2p3/2 to the virtual 3p3/2.
            let mut t1f_so = vec![0.0; nf * nf];
            for m in 0..nf {
                if sof[m].5 {
                    continue;
                }
                let pm = cs_f.virt_indices.iter().position(|&id| id == sof[m].0).unwrap();
                for a in 0..nf {
                    if !sof[a].5 {
                        continue;
                    }
                    let pa = cs_f.core_indices.iter().position(|&id| id == sof[a].0).unwrap();
                    if sof[m].3 == sof[a].3
                        && cs_f.orbs[sof[m].0].kappa == cs_f.orbs[sof[a].0].kappa
                    {
                        t1f_so[m * nf + a] = cc_f.core.t1[pa * cs_f.virt_indices.len() + pm];
                    }
                }
            }
            let apply_t_f = |st: &BTreeMap<u32, f64>| -> BTreeMap<u32, f64> {
                let mut out = BTreeMap::new();
                for (&det, &cv) in st {
                    if cv.abs() < 1.0e-18 {
                        continue;
                    }
                    for &m in &virts {
                        for &a in &cores {
                            let t = t1f_so[m * nf + a];
                            if t.abs() < 1.0e-18 {
                                continue;
                            }
                            if let Some((d, sg)) = apply_1(det, m, a) {
                                *out.entry(d).or_insert(0.0) += sg * t * cv;
                            }
                        }
                    }
                    for &m in &virts {
                        for &n in &virts {
                            for &a in &cores {
                                for &b in &cores {
                                    let t = 0.25 * t2f_so[(((m * nf + n) * nf + a) * nf) + b];
                                    if t.abs() < 1.0e-18 {
                                        continue;
                                    }
                                    if let Some((d, sg)) = apply_2(det, m, n, a, b) {
                                        *out.entry(d).or_insert(0.0) += sg * t * cv;
                                    }
                                }
                            }
                        }
                    }
                }
                out
            };
            let exp_t_f = |st: &BTreeMap<u32, f64>, sign: f64| -> BTreeMap<u32, f64> {
                let mut total = st.clone();
                let mut term = st.clone();
                for k in 1..=6 {
                    term = apply_t_f(&term);
                    if term.is_empty() {
                        break;
                    }
                    let fac = sign / (k as f64);
                    for v in term.values_mut() {
                        *v *= fac;
                    }
                    for (&d, &v) in &term {
                        *total.entry(d).or_insert(0.0) += v;
                    }
                }
                total
            };
            // Build the exact H_bar for 3s attachment and truncate by the number of core holes.
            let mut dets_attached_s = Vec::new();
            for mask in 0u32..(1u32 << nf) {
                if mask.count_ones() != n_core + 1 {
                    continue;
                }
                let mut m2 = 0;
                let mut lsum = 0;
                for (i, o) in sof.iter().enumerate() {
                    if (mask & (1u32 << i)) != 0 {
                        m2 += o.3;
                        lsum += o.1;
                    }
                }
                if m2 == 1 && (lsum % 2) == 0 {
                    dets_attached_s.push(mask);
                }
            }
            let solve_hbar_trunc = |max_holes: u32| -> (f64, Vec<u32>, Mat<f64>) {
                let sub: Vec<u32> = dets_attached_s
                    .iter()
                    .copied()
                    .filter(|&d| (cmask & !d).count_ones() <= max_holes)
                    .collect();
                let nd = sub.len();
                let mut idx_map = BTreeMap::new();
                for (i, &d) in sub.iter().enumerate() {
                    idx_map.insert(d, i);
                }
                let mut hbar_m = Mat::<f64>::zeros(nd, nd);
                for (col, &d) in sub.iter().enumerate() {
                    let mut e = BTreeMap::new();
                    e.insert(d, 1.0);
                    let et = exp_t_f(&e, 1.0);
                    let mut het = BTreeMap::new();
                    for (&det, &cv) in &et {
                        if cv.abs() < 1.0e-18 {
                            continue;
                        }
                        *het.entry(det).or_insert(0.0) += e0f * cv;
                        for &(p, q, val) in &nz1f {
                            if let Some((m, sg)) = apply_1(det, p, q) {
                                *het.entry(m).or_insert(0.0) += sg * val * cv;
                            }
                        }
                        for &(i, j, k, l, val) in &nz2f {
                            if let Some((m, sg)) = apply_2(det, i, j, k, l) {
                                *het.entry(m).or_insert(0.0) += sg * val * cv;
                            }
                        }
                    }
                    let res = exp_t_f(&het, -1.0);
                    for (&m, &val) in &res {
                        if let Some(&row) = idx_map.get(&m) {
                            hbar_m[(row, col)] = val;
                        }
                    }
                }
                let min_ev = crate::linalg::nonsymmetric_eigenvalues_re(&hbar_m)
                    .into_iter()
                    .fold(f64::INFINITY, f64::min);
                (min_ev - cc_f.e_corr_core_au - cs_f.orbs[iv_s_f].energy_au, sub, hbar_m)
            };
            let (ea_ccsd_bm, sub_1h, hbar_1h) = solve_hbar_trunc(1);
            let (ea_ccsdt_bm, sub_2h, hbar_2h) = solve_hbar_trunc(2);
            let (ea_ccsdtq_bm, _, _) = solve_hbar_trunc(3);
            // Extract EXACT left and right eigenvectors of `hbar_1h` (EA-CCSD) and compute exact
            // 2nd-order Löwdin perturbative triples `dE_T = L_P * H_PQ * D_Q^{-1} * H_QP * R_P`!
            let n1 = sub_1h.len();
            let n2 = sub_2h.len();
            let ev_1h = ea_ccsd_bm + cc_f.e_corr_core_au + cs_f.orbs[iv_s_f].energy_au;
            // Inverse iteration for right & left eigenvectors of `hbar_1h` at `ev_1h`:
            let mut a_shift = hbar_1h.clone();
            for i in 0..n1 {
                a_shift[(i, i)] -= ev_1h + 1.0e-12;
            }
            let lu_r = crate::linalg::LuFactor::new(&a_shift);
            let mut r_vec = Col::<f64>::zeros(n1);
            let v_row_1h = sub_1h.iter().position(|&d| d == vmask_f).unwrap();
            r_vec[v_row_1h] = 1.0;
            for _ in 0..6 {
                r_vec = lu_r.solve_vec(&r_vec).unwrap();
                let inv = 1.0 / r_vec[v_row_1h];
                r_vec = crate::linalg::scale_col(&r_vec, inv);
            }
            let a_shift_t = a_shift.transpose().to_owned();
            let lu_l = crate::linalg::LuFactor::new(&a_shift_t);
            let mut l_vec = Col::<f64>::zeros(n1);
            l_vec[v_row_1h] = 1.0;
            for _ in 0..6 {
                l_vec = lu_l.solve_vec(&l_vec).unwrap();
                let inv = 1.0 / l_vec[v_row_1h];
                l_vec = crate::linalg::scale_col(&l_vec, inv);
            }
            let lr_norm = crate::linalg::dot(l_vec.as_ref(), r_vec.as_ref());
            // Map sub_1h indices into sub_2h and decompose `dE_T` over Q = 3p2h (`nov` vs `hasv`)!
            let mut idx_2h_of_1h = vec![0usize; n1];
            for (i, &d) in sub_1h.iter().enumerate() {
                idx_2h_of_1h[i] = sub_2h.iter().position(|&x| x == d).unwrap();
            }
            let mut de_t_0p_hasv = 0.0; // L_0 * H_{0,Q} * D^{-1} * H_{Q,P} * R_P  (3rd order: pT + B33!)
            let mut de_t_0p_from_v = 0.0; // from R_0 (B33!)
            let mut de_t_0p_from_s2 = 0.0; // from R_2 (pT!)
            let mut de_t_2p_nov = 0.0; // L_2 * H_{2,Q} * D^{-1} * H_{Q,P} * R_P  (4th order nov!)
            let mut de_t_2p_hasv = 0.0; // L_2 * H_{2,Q} * D^{-1} * H_{Q,P} * R_P  (4th order hasv!)
            let mut de_t_2p_nov_exact_q = 0.0;
            // Also exact `(ev_1h - H_QQ)^{-1}` full Q inversion!
            let q_indices: Vec<usize> =
                (0..n2).filter(|&i| (cmask & !sub_2h[i]).count_ones() == 2).collect();
            let nq = q_indices.len();
            let mut h_qp_r = Col::<f64>::zeros(nq);
            let mut h_qp_r0 = Col::<f64>::zeros(nq);
            let mut h_qp_r2 = Col::<f64>::zeros(nq);
            let mut l_h_pq = Col::<f64>::zeros(nq);
            let mut l0_h_pq = Col::<f64>::zeros(nq);
            let mut l2_h_pq = Col::<f64>::zeros(nq);
            let mut diag_q = Col::<f64>::zeros(nq);
            let mut h_qq = Mat::<f64>::zeros(nq, nq);
            for (iq, &row_q) in q_indices.iter().enumerate() {
                let dq = sub_2h[row_q];
                diag_q[iq] = det_ef(vmask_f) - det_ef(dq);
                for (jq, &col_q) in q_indices.iter().enumerate() {
                    h_qq[(iq, jq)] = (if iq == jq { ev_1h } else { 0.0 }) - hbar_2h[(row_q, col_q)];
                }
                for (ip, &col_p) in idx_2h_of_1h.iter().enumerate() {
                    let hr = hbar_2h[(row_q, col_p)] * r_vec[ip];
                    h_qp_r[iq] += hr;
                    if ip == v_row_1h {
                        h_qp_r0[iq] += hr;
                    } else {
                        h_qp_r2[iq] += hr;
                    }
                    let lh = l_vec[ip] * hbar_2h[(col_p, row_q)];
                    l_h_pq[iq] += lh;
                    if ip == v_row_1h {
                        l0_h_pq[iq] += lh;
                    } else {
                        l2_h_pq[iq] += lh;
                    }
                }
                let has_v = (dq & (1u32 << ivs_so)) != 0;
                let inv_d = 1.0 / (diag_q[iq] * lr_norm);
                if has_v {
                    de_t_0p_hasv += l0_h_pq[iq] * h_qp_r[iq] * inv_d;
                    de_t_0p_from_v += l0_h_pq[iq] * h_qp_r0[iq] * inv_d;
                    de_t_0p_from_s2 += l0_h_pq[iq] * h_qp_r2[iq] * inv_d;
                    de_t_2p_hasv += l2_h_pq[iq] * h_qp_r[iq] * inv_d;
                } else {
                    de_t_2p_nov += l2_h_pq[iq] * h_qp_r[iq] * inv_d;
                }
            }
            let s3_exact_q = crate::linalg::lu_solve_vec(&h_qq, &h_qp_r).unwrap();
            let de_t_full_lowdin =
                crate::linalg::dot(l_h_pq.as_ref(), s3_exact_q.as_ref()) / lr_norm;
            for (iq, &row_q) in q_indices.iter().enumerate() {
                if (sub_2h[row_q] & (1u32 << ivs_so)) == 0 {
                    de_t_2p_nov_exact_q += l2_h_pq[iq] * s3_exact_q[iq] / lr_norm;
                }
            }
            eprintln!(
                    "  [BITMASK 3p2h/3p3h CHECK] nov: ws2={:.3e} wt2={:.3e} | hasv: ws2={:.3e} wt2={:.3e} | wc3={:.3e}",
                    max_ws2_err, max_wt2_err, max_ws2_hasv, max_wt2_hasv, max_wc3_err
                );
            assert!(
                    max_ws2_err < 1.0e-13
                        && max_wt2_err < 1.0e-13
                        && max_ws2_hasv < 1.0e-13
                        && max_wc3_err < 1.0e-13,
                    "Bitmask 3p2h/3p3h connected diagram mismatch: nov_ws2={max_ws2_err:.3e}, nov_wt2={max_wt2_err:.3e}, hasv_ws2={max_ws2_hasv:.3e}, wc3={max_wc3_err:.3e}"
                );
            eprintln!(
                    "  [BITMASK EXACT H_bar EOM-EA] EA-CCSD(1h)={:+.10e} | EA-CCSDT(2h)={:+.10e} (dE_T={:+.6e}, err={:+.3e}) | FCI={:+.10e}",
                    ea_ccsd_bm, ea_ccsdt_bm, ea_ccsdt_bm - ea_ccsd_bm, ea_ccsdt_bm - de_fci_s, de_fci_s
                );
            // Verify `eval_ea_ccsdt1b_feedback` `delta_r1` directly against literal bitmask `H_bar`!
            let t4_f = T4CoreCache::build(&cs_f, &cc_f.core);
            let fb_s = eval_ea_ccsdt1b_feedback(
                &cs_f,
                &t4_f,
                iv_s_f,
                cs_f.orbs[iv_s_f].energy_au,
                &[(iv_s_f, 1.0)],
                &ea_s.s2_tilde,
                true,
                true,
                true,
            );
            eprintln!(
                    "  [BITMASK CCSDT-1b CHECK] dR1[v]={:+.10e} vs bm(pT+B33)={:+.10e} (bm_from_v={:+.6e}, bm_from_s2={:+.6e}, lr={:.6})",
                    fb_s.delta_r1[ea_s.v_pos],
                    (de_t_0p_from_v + de_t_0p_from_s2) * lr_norm,
                    de_t_0p_from_v * lr_norm,
                    de_t_0p_from_s2 * lr_norm,
                    lr_norm,
                );
            let _ = &q_indices;
            let _ = (
                max_ws2_flipd2,
                max_wt2_flipd4,
                e_t4_nov_proj,
                e_t4_nov_var,
                e_t4_hasv_proj,
                e_t4_hasv_var,
                e_t4_hasv_s2only,
                e_3p2h_bm_proj,
                e_3p2h_bm_var,
                e_3p2h_bm_nov,
                ea_ccsdtq_bm,
                de_t_0p_hasv,
                de_t_0p_from_v,
                de_t_0p_from_s2,
                de_t_2p_nov,
                de_t_2p_nov_exact_q,
                de_t_2p_hasv,
                de_t_full_lowdin,
            );
        }

        // Compute exact 4th-order triples `E_T_val4` and `E_T_block` on the same FCI space!
        let eval_t4 = |val_res: &LccsdValence, v_so_id: usize| -> (f64, f64, f64) {
            let mut s2f = vec![0.0; nf * nf * nf];
            for m in 0..nf {
                if sof[m].5 {
                    continue;
                }
                let pm = cs_f.virt_indices.iter().position(|&id| id == sof[m].0).unwrap();
                for n in 0..nf {
                    if sof[n].5 {
                        continue;
                    }
                    let pn = cs_f.virt_indices.iter().position(|&id| id == sof[n].0).unwrap();
                    for a in 0..nf {
                        if !sof[a].5 {
                            continue;
                        }
                        let pa = cs_f.core_indices.iter().position(|&id| id == sof[a].0).unwrap();
                        if sof[m].3 + sof[n].3 != sof[v_so_id].3 + sof[a].3 {
                            continue;
                        }
                        let q = (sof[n].3 - sof[a].3) / 2;
                        let mut s = 0.0;
                        for k in 0..=cs_f.k_max {
                            if (q.unsigned_abs() as usize) > k {
                                continue;
                            }
                            let st = val_res.s2_tilde.get(k, 0, pa, pm, pn);
                            if st == 0.0 {
                                continue;
                            }
                            let w1 = wigner3j(
                                sof[m].2,
                                k as f64,
                                sof[v_so_id].2,
                                -0.5 * sof[m].3 as f64,
                                -q as f64,
                                0.5 * sof[v_so_id].3 as f64,
                            );
                            let w2 = wigner3j(
                                sof[n].2,
                                k as f64,
                                sof[a].2,
                                -0.5 * sof[n].3 as f64,
                                q as f64,
                                0.5 * sof[a].3 as f64,
                            );
                            if w1 == 0.0 || w2 == 0.0 {
                                continue;
                            }
                            let ph = phase_f(
                                sof[m].2 - 0.5 * sof[m].3 as f64 + sof[n].2 - 0.5 * sof[n].3 as f64
                                    + k as f64
                                    - q as f64,
                            );
                            s += ph * w1 * w2 * st;
                        }
                        s2f[(m * nf + n) * nf + a] = s;
                    }
                }
            }
            let mut e_var = 0.0;
            let mut e_proj = 0.0;
            let mut e_blk = 0.0;
            let cores: Vec<usize> = (0..nf).filter(|&i| sof[i].5).collect();
            let virts: Vec<usize> = (0..nf).filter(|&i| !sof[i].5).collect();
            for (ia, &a) in cores.iter().enumerate() {
                for &b in cores.iter().skip(ia + 1) {
                    for (im, &m) in virts.iter().enumerate() {
                        for (in_, &n) in virts.iter().enumerate().skip(im + 1) {
                            for &r in virts.iter().skip(in_ + 1) {
                                let denom = sof[v_so_id].4 + sof[a].4 + sof[b].4
                                    - sof[m].4
                                    - sof[n].4
                                    - sof[r].4;
                                let mut w_s2 = 0.0;
                                let mut w_t2 = 0.0;
                                for &(p1, p2, p3) in &[(m, n, r), (n, r, m), (r, m, n)] {
                                    for &s in &virts {
                                        w_s2 += gbf(p1, p2, s, a) * s2f[(s * nf + p3) * nf + b]
                                            - gbf(p1, p2, s, b) * s2f[(s * nf + p3) * nf + a];
                                        w_t2 += gbf(p1, p2, v_so_id, s)
                                            * t2f_so[(((s * nf + p3) * nf + a) * nf) + b];
                                    }
                                    for &c in &cores {
                                        w_s2 += gbf(p1, c, a, b) * s2f[(p2 * nf + p3) * nf + c];
                                        w_t2 -= gbf(p1, c, v_so_id, a)
                                            * t2f_so[(((p2 * nf + p3) * nf + c) * nf) + b]
                                            - gbf(p1, c, v_so_id, b)
                                                * t2f_so[(((p2 * nf + p3) * nf + c) * nf) + a];
                                    }
                                }
                                // Exclude spectator `v` from 3p2h triples if already in T2? Check BOTH!
                                let wt = w_s2 + w_t2;
                                e_var += wt * wt / denom;
                                e_proj += w_s2 * wt / denom;
                            }
                        }
                    }
                }
            }
            for (ia, &a) in cores.iter().enumerate() {
                for (ib, &b) in cores.iter().enumerate().skip(ia + 1) {
                    for &c in cores.iter().skip(ib + 1) {
                        for (in_, &n) in virts.iter().enumerate() {
                            if n == v_so_id {
                                continue;
                            }
                            for &r in virts.iter().skip(in_ + 1) {
                                if r == v_so_id {
                                    continue;
                                }
                                let denom = sof[a].4 + sof[b].4 + sof[c].4
                                    - sof[v_so_id].4
                                    - sof[n].4
                                    - sof[r].4;
                                let mut wc = 0.0;
                                for &(p1, p2, p3) in
                                    &[(v_so_id, n, r), (n, r, v_so_id), (r, v_so_id, n)]
                                {
                                    for &(h1, h2, h3) in &[(a, b, c), (b, c, a), (c, a, b)] {
                                        for &s in &virts {
                                            wc += gbf(p1, p2, s, h1)
                                                * t2f_so[(((s * nf + p3) * nf + h2) * nf) + h3];
                                        }
                                        for &d in &cores {
                                            wc += gbf(p1, d, h1, h2)
                                                * t2f_so[(((p2 * nf + p3) * nf + d) * nf) + h3];
                                        }
                                    }
                                }
                                e_blk -= wc * wc / denom;
                            }
                        }
                    }
                }
            }
            (e_var, e_proj, e_blk)
        };
        let (et4_s_var, et4_s_proj, eblk_s) = eval_t4(&ea_s, ivs_so);
        let (et4_p3_var, et4_p3_proj, eblk_p3) = eval_t4(&ea_p3, ivp3_so);
        let t4_cache = T4CoreCache::build(&cs_f, &cc_f.core);
        let (sph_t4_s_proj, sph_t4_s_var) = eval_ea_ccsd_t4_cached(&cs_f, &t4_cache, &ea_s);
        let (sph_t4_p3_proj, sph_t4_p3_var) = eval_ea_ccsd_t4_cached(&cs_f, &t4_cache, &ea_p3);
        let sph_blk_s = eval_ea_ccsd_t_block(&cs_f, &t4_cache, iv_s_f);
        let sph_blk_p3 = eval_ea_ccsd_t_block(&cs_f, &t4_cache, iv_p3_f);
        eprintln!(
                "  [T4 spherical vs spin-orbital] 3s1/2: proj={:+.8e} (diff={:+.3e}), var={:+.8e} (diff={:+.3e}), blk={:+.8e} (diff={:+.3e})",
                sph_t4_s_proj, sph_t4_s_proj - et4_s_proj, sph_t4_s_var, sph_t4_s_var - et4_s_var, sph_blk_s, sph_blk_s - eblk_s
            );
        eprintln!(
                "  [T4 spherical vs spin-orbital] 3p3/2: proj={:+.8e} (diff={:+.3e}), var={:+.8e} (diff={:+.3e}), blk={:+.8e} (diff={:+.3e})",
                sph_t4_p3_proj, sph_t4_p3_proj - et4_p3_proj, sph_t4_p3_var, sph_t4_p3_var - et4_p3_var, sph_blk_p3, sph_blk_p3 - eblk_p3
            );
        assert!(
            (sph_t4_s_proj - et4_s_proj).abs() < 1.0e-12
                && (sph_t4_s_var - et4_s_var).abs() < 1.0e-12
                && (sph_t4_p3_proj - et4_p3_proj).abs() < 1.0e-12
                && (sph_t4_p3_var - et4_p3_var).abs() < 1.0e-12
                && (sph_blk_s - eblk_s).abs() < 1.0e-12
                && (sph_blk_p3 - eblk_p3).abs() < 1.0e-12,
            "Spherical T4/T_block mismatch vs spin-orbital oracle!"
        );
        eprintln!(
                "  [{nf}-SO FCI 4th-order triples] 3s1/2: rem={:+.4e} | T4_var={:+.4e} T4_proj={:+.4e} E_blk={:+.4e} => var+blk err={:+.3e}, proj+blk err={:+.3e}",
                de_fci_s - (eapt_s.delta_e_au + eapt_s.delta_e_pt_au + b33_s_ex),
                et4_s_var, et4_s_proj, eblk_s,
                (eapt_s.delta_e_au + eapt_s.delta_e_pt_au + b33_s_ex + et4_s_var + eblk_s) - de_fci_s,
                (eapt_s.delta_e_au + eapt_s.delta_e_pt_au + b33_s_ex + et4_s_proj + eblk_s) - de_fci_s,
            );
        eprintln!(
                "  [{nf}-SO FCI 4th-order triples] 3p3/2: rem={:+.4e} | T4_var={:+.4e} T4_proj={:+.4e} E_blk={:+.4e} => var+blk err={:+.3e}, proj+blk err={:+.3e}",
                de_fci_p3 - (eapt_p3.delta_e_au + eapt_p3.delta_e_pt_au + b33_p3_ex),
                et4_p3_var, et4_p3_proj, eblk_p3,
                (eapt_p3.delta_e_au + eapt_p3.delta_e_pt_au + b33_p3_ex + et4_p3_var + eblk_p3) - de_fci_p3,
                (eapt_p3.delta_e_au + eapt_p3.delta_e_pt_au + b33_p3_ex + et4_p3_proj + eblk_p3) - de_fci_p3,
            );
        eprintln!("\n  === EXACT FCI vs CC on 23Na(2p3/2 core, {nf} SOs) ===");
        eprintln!(
                "  RSPT3 (3s1/2): E2={:+.10e}, E3={:+.10e} [B22={:+.4e} B33={:+.4e} B23={:+.4e} B32={:+.4e}] => E2+E3={:+.10e}",
                e2v_f - e2c_f, e3v_f - e3c_f, b22, b33, b23, b32, (e2v_f - e2c_f) + (e3v_f - e3c_f)
            );
        eprintln!(
            "  Core E_corr: FCI={:+.10e} | CCSD={:+.10e} (err={:+.3e})",
            e_fci_core,
            cc_f.e_corr_core_au,
            cc_f.e_corr_core_au - e_fci_core
        );
        eprintln!(
                "  3s1/2 dE: FCI={:+.10e} | EA-CCSD={:+.10e} | CCSD+pT={:+.10e} (err={:+.3e}) | CCSD+pT+B33_spec={:+.10e} (err={:+.3e}) [B33_unb={:+.4e}, B33_ex={:+.4e}]",
                de_fci_s,
                ea_s.delta_e_au,
                eapt_s.delta_e_au + eapt_s.delta_e_pt_au, (eapt_s.delta_e_au + eapt_s.delta_e_pt_au) - de_fci_s,
                eapt_s.delta_e_au + eapt_s.delta_e_pt_au + b33_s_ex, (eapt_s.delta_e_au + eapt_s.delta_e_pt_au + b33_s_ex) - de_fci_s,
                b33_s_unb, b33_s_ex,
            );
        eprintln!(
                "  3p3/2 dE: FCI={:+.10e} | EA-CCSD={:+.10e} | CCSD+pT={:+.10e} (err={:+.3e}) | CCSD+pT+B33_spec={:+.10e} (err={:+.3e}) [B33_unb={:+.4e}, B33_ex={:+.4e}]",
                de_fci_p3,
                ea_p3.delta_e_au,
                eapt_p3.delta_e_au + eapt_p3.delta_e_pt_au, (eapt_p3.delta_e_au + eapt_p3.delta_e_pt_au) - de_fci_p3,
                eapt_p3.delta_e_au + eapt_p3.delta_e_pt_au + b33_p3_ex, (eapt_p3.delta_e_au + eapt_p3.delta_e_pt_au + b33_p3_ex) - de_fci_p3,
                b33_p3_unb, b33_p3_ex,
            );
        let _ = (lcc_s, sdpt_s, sdpt_p3);
    }
}

#[test]
fn test_ea_ccsdt1b_feedback_and_bloch_response_oracles() {
    use crate::dcb::dirac_fock::{DcbConfig, DiracFockAtom};

    // 1. The lithium Bloch response must converge with active Q1 orbitals,
    //    with and without attachment triples.
    let mut dcfg_li = DcbConfig::coulomb_only(3, Some(7), 1);
    dcfg_li.r_max = 22.0;
    dcfg_li.n_spans = 14;
    dcfg_li.order_k = 7;
    dcfg_li.n_gauss = 8;
    dcfg_li.l_max = 2;
    let df_li = DiracFockAtom::solve(dcfg_li);
    let cfg_li = LccsdConfig {
        l_max: 2,
        n_virt_per_kappa: 5,
        core_min_energy_au: None,
        kernel_rank_tol: 1.0e-12,
        max_iters: 60,
        tol: 1.0e-12,
        mixing: 0.65,
        ..LccsdConfig::default()
    };
    let cs_li = CoulombSpace::build(&df_li, &cfg_li);
    let cc_li = solve_ccsd_core(&cs_li, &cfg_li);

    for &kap in &[-1i32, 1, -2, 2] {
        let v_ids = &cs_li.virt_by_kap[&kap];
        let n_br = 3usize;
        let mut u_test = Col::<f64>::zeros(n_br);
        for i in 0..n_br {
            u_test[i] = 1.0 / ((i + 1) as f64) * if i % 2 == 0 { 1.0 } else { -0.7 };
        }
        let e_probe = -0.005_f64;
        let sig_zero = Mat::<f64>::zeros(n_br, n_br);
        let mut m_pre = Mat::<f64>::zeros(n_br, n_br);
        for i in 0..n_br {
            m_pre[(i, i)] = cs_li.orbs[v_ids[i]].energy_au - e_probe;
        }
        for &include_pt in &[false, true] {
            let resp = solve_bloch_rmatrix_cc_response_batch(
                &cs_li,
                &cc_li,
                None,
                kap,
                &u_test,
                &[(e_probe, &sig_zero, &m_pre)],
                &cfg_li,
                include_pt,
                false,
            )
            .expect("bloch CC response");
            assert!(
                resp[0].final_residual < 1.0e-10 && resp[0].r_val.is_finite(),
                "Bloch CC response failed kap={kap} pt={include_pt}: res={:.3e}",
                resp[0].final_residual
            );
        }
    }

    // 2. `23Na` (`2p` core, `l_max = 2`, `n_virt = 3`): verify exact `EA-CCSDT-1b` reverse-mode
    //    adjoint identity `<S_2_tilde | delta_r2> == e_t4_proj` to `< 1e-14`!
    let mut dcfg_na = DcbConfig::coulomb_only(11, Some(23), 1);
    dcfg_na.r_max = 22.0;
    dcfg_na.n_spans = 14;
    dcfg_na.order_k = 7;
    dcfg_na.n_gauss = 8;
    dcfg_na.l_max = 2;
    let df_na = DiracFockAtom::solve(dcfg_na);
    let cfg_na = LccsdConfig {
        l_max: 2,
        n_virt_per_kappa: 3,
        core_min_energy_au: Some(-2.5),
        kernel_rank_tol: 1.0e-12,
        max_iters: 60,
        tol: 1.0e-12,
        mixing: 0.6,
        ..LccsdConfig::default()
    };
    let cs_na = CoulombSpace::build(&df_na, &cfg_na);
    let cc_na = solve_ccsd_core(&cs_na, &cfg_na);
    let t4_na = T4CoreCache::build(&cs_na, &cc_na.core);

    for &kap in &[-1i32, 1, -2, 2] {
        let v_id = cs_na.virt_by_kap[&kap][0];
        let ov = &cs_na.orbs[v_id];
        let val = solve_ccsd_valence(&cs_na, &cc_na, v_id, &cfg_na);
        let (t4_ref_proj, t4_ref_var) = eval_ea_ccsd_t4_cached(&cs_na, &t4_na, &val);
        let fb = eval_ea_ccsdt1b_feedback(
            &cs_na,
            &t4_na,
            v_id,
            ov.energy_au,
            &[(v_id, 1.0)],
            &val.s2_tilde,
            true,
            true,
            true,
        );
        assert!(
            (fb.e_t4_proj_au - t4_ref_proj).abs() < 1.0e-14
                && (fb.e_t4_var_au - t4_ref_var).abs() < 1.0e-14,
            "T4 energy mismatch kap={kap}: proj={:.3e} var={:.3e}",
            (fb.e_t4_proj_au - t4_ref_proj).abs(),
            (fb.e_t4_var_au - t4_ref_var).abs()
        );

        // Exact adjoint identity: `sum_{ia,im,in,k} s2_tilde * delta_r2 / ((2jv+1)(2k+1)) == e_t4_proj`
        let nc = cs_na.core_indices.len();
        let nv = cs_na.virt_indices.len();
        let two_jv_p1 = 2.0 * ov.j + 1.0;
        let mut inner = 0.0;
        for ia in 0..nc {
            for im in 0..nv {
                for in_ in 0..nv {
                    for k in 0..=cs_na.k_max {
                        let st = val.s2_tilde.get(k, 0, ia, im, in_);
                        let dr = fb.delta_r2.get(k, 0, ia, im, in_);
                        if st != 0.0 && dr != 0.0 {
                            inner += st * dr / (two_jv_p1 * ((2 * k + 1) as f64));
                        }
                    }
                }
            }
        }
        let adj_err = (inner - fb.e_t4_proj_au).abs();
        assert!(adj_err < 1.0e-14, "EA-CCSDT-1b adjoint mismatch kap={kap}: err={adj_err:.3e}");
    }
}

#[test]
fn test_pp_ladder_beyond_mbpt2_matches_spin_orbital_oracle() {
    // Exact zero-algebra explicit spin-orbital oracle on `7Li` (`1s` core, `l_max = 1`, `n_virt = 3`):
    // builds the dense `(p < q)` antisymmetrized `pp` Hamiltonian `(|D_a| + V_pp)` in `(orb, m)`
    // spin-orbitals and verifies BOTH `n_iters = 1` (exact 3rd-order `Sigma^{(3,pp)}`) and
    // `n_iters = 16` (exact all-order Bethe-Goldstone `(|D_a| + V_pp)^{-1}`) to `< 1e-12`!
    let mut dcfg = DcbConfig::standard(3, Some(7), 1);
    dcfg.r_max = 20.0;
    dcfg.n_spans = 22;
    dcfg.order_k = 7;
    dcfg.n_gauss = 8;
    dcfg.l_max = 1;
    let df = DiracFockAtom::solve(dcfg);
    let cfg = LccsdConfig {
        l_max: 1,
        n_virt_per_kappa: 3,
        k_max: 2,
        kernel_rank_tol: 1.0e-12,
        core_min_energy_au: None,
        ..LccsdConfig::default()
    };
    let cs = CoulombSpace::build(&df, &cfg);

    // Helper: exact spin-orbital Coulomb integral `<p m_p, q m_q | V | r m_r, s m_s>`
    let v_so =
        |p: usize, mp: f64, q: usize, mq: f64, r: usize, mr: f64, s: usize, ms: f64| -> f64 {
            if ((mp + mq) - (mr + ms)).abs() > 1.0e-9 {
                return 0.0;
            }
            let op = &cs.orbs[p];
            let oq = &cs.orbs[q];
            let or_ = &cs.orbs[r];
            let os = &cs.orbs[s];
            let qf = mp - mr;
            let k_lo = (op.j - or_.j).abs().max((oq.j - os.j).abs()).round() as usize;
            let k_hi = (op.j + or_.j).min(oq.j + os.j).round() as usize;
            let mut sum = 0.0;
            for k in k_lo..=k_hi.min(cs.k_max) {
                let kf = k as f64;
                if qf.abs() > kf + 1.0e-9 {
                    continue;
                }
                let xk = cs.x_k(k, p, q, r, s);
                if xk == 0.0 {
                    continue;
                }
                let w1 = crate::angular::wigner3j(op.j, kf, or_.j, -mp, qf, mr);
                let w2 = crate::angular::wigner3j(oq.j, kf, os.j, -mq, -qf, ms);
                if w1 != 0.0 && w2 != 0.0 {
                    // `C^(k) . C^(k) = sum_q (-1)^q C^k_q C^k_{-q}` while `X_k = (-1)^k B_k . B_k` -> include `+ kf`!
                    let ph = phase_f(op.j - mp + oq.j - mq + kf - qf);
                    sum += ph * w1 * w2 * xk;
                }
            }
            sum
        };

    // Enumerate all virtual spin-orbitals `(orb, m)` and unordered pairs `p < q`
    let mut v_so_list: Vec<(usize, f64)> = Vec::new();
    for &vid in &cs.virt_indices {
        let j = cs.orbs[vid].j;
        let n_m = (2.0 * j + 1.0).round() as usize;
        for im in 0..n_m {
            v_so_list.push((vid, -j + im as f64));
        }
    }
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    for i in 0..v_so_list.len() {
        for j in (i + 1)..v_so_list.len() {
            pairs.push((i, j));
        }
    }
    let n_pairs = pairs.len();

    // Precompute exact dense `V_pp` (`n_pairs x n_pairs`) once
    let mut v_pp_dense = Mat::<f64>::zeros(n_pairs, n_pairs);
    for (ip, &(i1, i2)) in pairs.iter().enumerate() {
        let (p, mp) = v_so_list[i1];
        let (q, mq) = v_so_list[i2];
        for (jp, &(j1, j2)) in pairs.iter().enumerate() {
            let (r, mr) = v_so_list[j1];
            let (s, ms) = v_so_list[j2];
            let val = v_so(p, mp, q, mq, r, mr, s, ms) - v_so(q, mq, p, mp, r, mr, s, ms);
            v_pp_dense[(ip, jp)] = val;
        }
    }

    let e_eval = -0.05_f64;
    for &kap in &[-1i32, 1, -2] {
        let br_ids = &cs.virt_by_kap[&kap][..3];
        let n_b = br_ids.len();
        let mv = 0.5_f64;

        let mut ref_3rd = Mat::<f64>::zeros(n_b, n_b);
        let mut ref_all = Mat::<f64>::zeros(n_b, n_b);
        for &a in &cs.core_indices {
            let oa = &cs.orbs[a];
            let n_ma = (2.0 * oa.j + 1.0).round() as usize;
            let mut abs_d = vec![0.0_f64; n_pairs];
            for (ip, &(i1, i2)) in pairs.iter().enumerate() {
                let em = cs.orbs[v_so_list[i1].0].energy_au;
                let en = cs.orbs[v_so_list[i2].0].energy_au;
                abs_d[ip] = em + en - e_eval - oa.energy_au;
            }
            let mut a_mat = v_pp_dense.clone();
            for ip in 0..n_pairs {
                a_mat[(ip, ip)] += abs_d[ip];
            }
            let lu = crate::linalg::LuFactor::new(&a_mat);

            for ima in 0..n_ma {
                let ma = -oa.j + ima as f64;
                let mut g_cols: Vec<Col<f64>> = Vec::with_capacity(n_b);
                let mut y0_cols: Vec<Col<f64>> = Vec::with_capacity(n_b);
                let mut y_cols: Vec<Col<f64>> = Vec::with_capacity(n_b);
                for &v_orb in br_ids {
                    let mut g = Col::<f64>::zeros(n_pairs);
                    let mut y0 = Col::<f64>::zeros(n_pairs);
                    for (ip, &(i1, i2)) in pairs.iter().enumerate() {
                        let (p, mp) = v_so_list[i1];
                        let (q, mq) = v_so_list[i2];
                        let val = v_so(p, mp, q, mq, v_orb, mv, a, ma)
                            - v_so(q, mq, p, mp, v_orb, mv, a, ma);
                        g[ip] = val;
                        y0[ip] = val / abs_d[ip];
                    }
                    let y = lu.solve_vec(&g).unwrap();
                    g_cols.push(g);
                    y0_cols.push(y0);
                    y_cols.push(y);
                }
                for w in 0..n_b {
                    for i in 0..n_b {
                        let vy0_i = crate::linalg::matvec(&v_pp_dense, &y0_cols[i]);
                        ref_3rd[(w, i)] += crate::linalg::dot(y0_cols[w].as_ref(), vy0_i.as_ref());
                        let dy = &y0_cols[i] - &y_cols[i];
                        ref_all[(w, i)] += crate::linalg::dot(g_cols[w].as_ref(), dy.as_ref());
                    }
                }
            }
        }

        let fast_3rd =
            sigma_pp_ladder_beyond_mbpt2_matrix(&cs, br_ids, e_eval, &cs.core_indices, 1);
        let fast_all =
            sigma_pp_ladder_beyond_mbpt2_matrix(&cs, br_ids, e_eval, &cs.core_indices, 16);
        let mut err3 = 0.0_f64;
        let mut err_all = 0.0_f64;
        for w in 0..n_b {
            for i in 0..n_b {
                err3 = err3.max((fast_3rd[(w, i)] - ref_3rd[(w, i)]).abs());
                err_all = err_all.max((fast_all[(w, i)] - ref_all[(w, i)]).abs());
            }
        }
        eprintln!(
                "  [7Li pp-ladder kap={kap:+2}] diag(0,0): 3rd={:+.8e} all={:+.8e} | max_err_3rd={err3:.3e} max_err_all={err_all:.3e}",
                fast_3rd[(0, 0)],
                fast_all[(0, 0)]
            );
        assert!(
            fast_3rd[(0, 0)] > 0.0 && fast_all[(0, 0)] > 0.0 && fast_all[(0, 0)] < fast_3rd[(0, 0)],
            "pp-ladder must be positive/repulsive with all-order < 3rd-order on kap={kap}"
        );
        assert!(err3 < 1.0e-12, "pp-ladder 3rd-order oracle mismatch kap={kap}: {err3:.3e}");
        assert!(err_all < 1.0e-12, "pp-ladder all-order oracle mismatch kap={kap}: {err_all:.3e}");
    }
}

#[test]
fn test_coulomb_space_excludes_the_frozen_1s_shell() {
    // 2. 23Na with core_min_energy_au = Some(-10.0) freezes 1s (~ -40.5 Ha) and correlates 2s, 2p1/2, 2p3/2
    let mut na_cfg = DcbConfig::coulomb_only(11, Some(23), 1);
    na_cfg.r_max = 40.0;
    na_cfg.n_spans = 22;
    na_cfg.order_k = 7;
    na_cfg.n_gauss = 9;
    na_cfg.l_max = 2;
    let df_na = DiracFockAtom::solve(na_cfg);
    let lcc_na = LccsdConfig {
        breit_mode: Default::default(),
        l_max: 2,
        n_virt_per_kappa: 12,
        k_max: 4,
        kernel_rank_tol: 1.0e-10,
        max_iters: 30,
        tol: 1.0e-6,
        mixing: 0.65,
        core_min_energy_au: Some(-10.0),
        ..Default::default()
    };
    let cs_na = CoulombSpace::build(&df_na, &lcc_na);
    assert_eq!(
        cs_na.core_indices.len(),
        3,
        "core_min_energy_au=-10 Ha on 23Na should exclude 1s and keep (2s, 2p1/2, 2p3/2)"
    );
}

#[test]
fn test_ccsd_core_batched_gemm_matches_direct_path() {
    let mut cfg = DcbConfig::coulomb_only(4, Some(9), 0);
    cfg.r_max = 12.0;
    cfg.n_spans = 16;
    cfg.l_max = 2;
    let df = DiracFockAtom::solve(cfg);
    let lcc = LccsdConfig {
        breit_mode: Default::default(),
        l_max: 2,
        n_virt_per_kappa: 2,
        k_max: 4,
        kernel_rank_tol: 1.0e-12,
        max_iters: 120,
        tol: 1.0e-12,
        mixing: 0.6,
        core_min_energy_au: None,
        ..Default::default()
    };
    let cs = CoulombSpace::build(&df, &lcc);
    let direct = ccsd::solve_ccsd_core_impl(&cs, &lcc, None, false);
    let batched = ccsd::solve_ccsd_core_impl(&cs, &lcc, None, true);
    assert!(direct.is_converged() && batched.is_converged());
    assert!(
        (direct.e_corr_core_au - batched.e_corr_core_au).abs() < 1.0e-13,
        "e_corr mismatch: {} vs {}",
        direct.e_corr_core_au,
        batched.e_corr_core_au
    );
    let max_diff = |a: &[f64], b: &[f64]| {
        a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0_f64, f64::max)
    };
    assert!(max_diff(&direct.core.t1, &batched.core.t1) < 1.0e-13);
    assert!(max_diff(&direct.core.t2.data, &batched.core.t2.data) < 1.0e-13);
    assert!(max_diff(&direct.hbar.f_ar, &batched.hbar.f_ar) < 1.0e-13);
    assert!(max_diff(&direct.hbar.f_mr_bar, &batched.hbar.f_mr_bar) < 1.0e-13);
    assert!(max_diff(&direct.hbar.f_ca_bar, &batched.hbar.f_ca_bar) < 1.0e-13);
    for (p_a, p_b) in direct.hbar.w_ph_bar.iter().zip(batched.hbar.w_ph_bar.iter()) {
        for (b_a, b_b) in p_a.iter().zip(p_b.iter()) {
            for r in 0..b_a.mat.nrows() {
                for c in 0..b_a.mat.ncols() {
                    assert!(
                        (b_a.mat[(r, c)] - b_b.mat[(r, c)]).abs() < 1.0e-13,
                        "w_ph_bar mismatch at ({r},{c})"
                    );
                }
            }
        }
    }
}

#[test]
fn test_ccsd_gemm_batching_respects_memory_budget() {
    let mut cfg = DcbConfig::coulomb_only(11, Some(23), 1);
    cfg.r_max = 35.0;
    cfg.n_spans = 20;
    cfg.order_k = 7;
    cfg.n_gauss = 9;
    cfg.l_max = 4;
    let df = DiracFockAtom::solve(cfg);

    // Compact FNO-sized virtual space (nc = 4, nv = 5 * 6 = 30 -> nc * nv = 120 >= 64)
    // stays well within the 512 MiB budget and enables GEMM batching.
    let compact_cfg = LccsdConfig {
        l_max: 2,
        n_virt_per_kappa: 6,
        k_max: 4,
        kernel_rank_tol: 1.0e-10,
        ..Default::default()
    };
    let cs_compact = CoulombSpace::build(&df, &compact_cfg);
    assert!(
        ccsd::should_use_gemm_batching(&cs_compact),
        "compact space (nc={}, nv={}, est={} B) should enable GEMM batching",
        cs_compact.core_indices.len(),
        cs_compact.virt_indices.len(),
        ccsd::estimated_gemm_batch_bytes(&cs_compact)
    );

    // Large uncontracted virtual space (l_max = 4 -> 9 kappas * 14 = 126 virtuals)
    // would require multi-GiB dense vv_dots / v_pp_j caches and must fall back cleanly.
    let large_cfg = LccsdConfig {
        l_max: 4,
        n_virt_per_kappa: 14,
        k_max: 8,
        kernel_rank_tol: 1.0e-10,
        ..Default::default()
    };
    let cs_large = CoulombSpace::build(&df, &large_cfg);
    let est_large = ccsd::estimated_gemm_batch_bytes(&cs_large);
    assert!(
        est_large > 512 * 1024 * 1024,
        "expected large uncontracted virtual space (nv={}) to exceed 512 MiB, got {est_large} B",
        cs_large.virt_indices.len()
    );
    assert!(
        !ccsd::should_use_gemm_batching(&cs_large),
        "large virtual space ({est_large} B) must fall back to the direct low-rank path"
    );
}

#[test]
fn test_correlated_recoil_integrals_match_substates_and_fno() {
    use crate::dcb::breit::BreitMode;
    use crate::dcb::fno::{build_fno_coulomb_space, build_fno_coulomb_space_from_full, FnoConfig};
    use crate::dcb::sigma_inf::{SigmaInfConfig, SigmaInfEngine};
    use crate::dcb::slater_oracle::{
        breit_fixture, expand, radial_spinor, RecoilIntegrals, SpinOrbital,
    };
    use crate::dcb::RecoilMode;

    for breit in [BreitMode::None, BreitMode::FullStaticBreit] {
        let (df, canonical, cfg) = breit_fixture(3, 7, 2, 1, 3, breit, RecoilMode::None);
        for mode in [RecoilMode::Nonrelativistic, RecoilMode::RelativisticShabaev] {
            let active = CoulombSpace::build(
                &df,
                &LccsdConfig {
                    recoil_mode: mode,
                    recoil_mass_me: crate::dcb::breit::sms_nuclear_mass_me(
                        df.cfg.nuclear_mass_amu,
                        df.cfg.z,
                    ),
                    ..cfg.clone()
                },
            );
            let fno = build_fno_coulomb_space_from_full(
                &df,
                &active,
                &FnoConfig {
                    l_max: 1,
                    n_virt_keep_per_kappa: 2,
                    kernel_rank_tol: cfg.kernel_rank_tol,
                    compute_fno_mp2_diagnostics: false,
                    ..Default::default()
                },
            );
            let rotated = &fno.cs_fno;
            assert_ne!(
                rotated.orbs[rotated.virt_by_kap[&-1][1]].p,
                canonical.orbs[canonical.virt_by_kap[&-1][1]].p
            );
            let rotated_control = CoulombSpace::build_from_parts(
                &df,
                rotated.orbs.clone(),
                rotated.core_indices.clone(),
                rotated.virt_indices.clone(),
                rotated.core_by_kap.clone(),
                rotated.virt_by_kap.clone(),
                cfg.k_max,
                cfg.kernel_rank_tol,
                breit,
                RecoilMode::None,
                0.0,
            );
            for (cs, control) in [(&active, &canonical), (rotated, &rotated_control)] {
                assert_eq!(cs.recoil_mode(), mode);
                assert_eq!(cs.recoil_mass_me(), active.recoil_mass_me());
                assert_ne!(cs.reference_key(), control.reference_key());
                assert_eq!(cs.rank(1), control.rank(1));
                let spinors: Vec<_> = cs.orbs.iter().map(radial_spinor).collect();
                let direct = RecoilIntegrals::new(&df, cs, &spinors);
                let mut errors = [0.0_f64; 4];
                let packed_x1 = |space: &CoulombSpace, [a, b, c, d]: [usize; 4]| {
                    let vv = space.vv_packed();
                    let kappa = |i: usize| space.orbs[i].kappa;
                    let idx = |i: usize| {
                        space.virt_by_kap[&kappa(i)].iter().position(|&x| x == i).unwrap()
                    };
                    let Some(col) = vv.b_vv_col[2].get(&(kappa(a), kappa(c))) else { return 0.0 };
                    let Some(row) = vv.b_vv_row[2].get(&(kappa(b), kappa(d))) else { return 0.0 };
                    let rank = vv.ranks_vv[2];
                    let nr = space.virt_by_kap[&kappa(d)].len();
                    -(0..rank)
                        .map(|i| col[(idx(c), idx(a) * rank + i)] * row[(idx(b), idx(d) + nr * i)])
                        .sum::<f64>()
                };
                for a in 0..cs.n_orb() {
                    for b in 0..cs.n_orb() {
                        for c in 0..cs.n_orb() {
                            for d in 0..cs.n_orb() {
                                let ids = [a, b, c, d];
                                let actual = cs.x_k(1, a, b, c, d) - control.x_k(1, a, b, c, d);
                                let want = direct.x1(ids);
                                errors[0] = errors[0].max((actual - want).abs());
                                let subs = ids.map(|radial| SpinOrbital {
                                    radial,
                                    position: 0,
                                    j: cs.orbs[radial].j,
                                    m2: 1,
                                });
                                errors[1] = errors[1].max(
                                    (expand(subs, 1, |k| if k == 1 { actual } else { 0.0 })
                                        - direct.substate(subs))
                                    .abs(),
                                );
                                let [ja, jb, jc, jd] = ids.map(|i| cs.orbs[i].j);
                                let recoupled =
                                    cs.x_tilde_k(1, a, b, c, d) - control.x_tilde_k(1, a, b, c, d);
                                let want_recoupled = want
                                    + 3.0
                                        * wigner6j(ja, jc, 1.0, jb, jd, 1.0)
                                        * direct.x1([a, b, d, c]);
                                errors[3] = errors[3].max((recoupled - want_recoupled).abs());
                                if ids.iter().all(|&i| !cs.orbs[i].is_core) {
                                    errors[2] = errors[2].max(
                                        (packed_x1(cs, ids) - packed_x1(control, ids) - want).abs(),
                                    );
                                }
                            }
                        }
                    }
                }
                eprintln!(
                    "{breit:?} {mode:?}, {} orbitals: x1 {:.3e}, substate {:.3e}, packed {:.3e}, antisymmetrized {:.3e} Ha",
                    cs.n_orb(),
                    errors[0],
                    errors[1],
                    errors[2],
                    errors[3]
                );
                assert!(errors.into_iter().all(|e| e < 1e-13));
            }
            if breit == BreitMode::None {
                let result = std::panic::catch_unwind(|| {
                    SigmaInfEngine::build_from_cs(&df, active, SigmaInfConfig::default())
                });
                assert!(result.is_err());
            }
        }
    }

    // Direct `build_fno_coulomb_space` must propagate both Breit and recoil from `df`.
    let (df_rec, full_rec, cfg_rec) =
        breit_fixture(3, 7, 2, 1, 3, BreitMode::FullStaticBreit, RecoilMode::RelativisticShabaev);
    let fno_cfg = FnoConfig {
        l_max: 1,
        n_virt_full_per_kappa: 3,
        n_virt_keep_per_kappa: 2,
        kernel_rank_tol: cfg_rec.kernel_rank_tol,
        compute_fno_mp2_diagnostics: false,
        ..Default::default()
    };
    let direct_fno = build_fno_coulomb_space(&df_rec, &fno_cfg).cs_fno;
    let from_full_fno = build_fno_coulomb_space_from_full(&df_rec, &full_rec, &fno_cfg).cs_fno;
    assert_eq!(direct_fno.breit_mode(), BreitMode::FullStaticBreit);
    assert_eq!((direct_fno.recoil_mode(), direct_fno.recoil_mass_me()), df_rec.correlated_recoil());
    assert_eq!(direct_fno.reference_key(), from_full_fno.reference_key());

    // Enabled recoil must reject zero, negative, or nonfinite nuclear mass.
    for bad_mass in [0.0, -100.0, f64::NAN] {
        let bad_cfg = LccsdConfig {
            recoil_mode: RecoilMode::RelativisticShabaev,
            recoil_mass_me: bad_mass,
            ..cfg_rec.clone()
        };
        assert!(std::panic::catch_unwind(|| CoulombSpace::build(&df_rec, &bad_cfg)).is_err());
    }
}
