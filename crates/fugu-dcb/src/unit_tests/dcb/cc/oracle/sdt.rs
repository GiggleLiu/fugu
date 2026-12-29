//! Gate 4 independent determinant and exact 3-electron FCI oracles for active-space
//! `CCSDT` and `EA-EOM-CCSDT`.

#![allow(clippy::type_complexity, clippy::too_many_arguments)]

use super::*;
use crate::dcb::all_order::{solve_ccsd_valence, CoulombSpace, LccsdConfig};
use crate::dcb::cc::ea::EaHamiltonian;
use crate::dcb::cc::sdt::{
    core_drive_sdt, eval_ccsdt_core_residual, pack_scalar_sd_from_core, solve_ccsdt_core,
    solve_ccsdt_core_with_active, unpack_scalar_sd_to_core, ActiveTriplesSpace, CoreT3Basis,
    EaKetDriveCache, EaSdtCoreFieldResponse, EaSdtElectric, EaSdtHamiltonian, EaSdtMomentResponse,
    EaSdtTensor, EaSdtTransitionResponse, SdtSector, SdtStateCoreDerivative,
};
use crate::dcb::hyperfine::{
    reduced_e2_hfs_matrix, reduced_m1_matrix, NuclearMagnetizationModel, NuclearQuadrupoleModel,
};

/// Build exact 3-electron normal-ordered Hamiltonian `H_N = H - E_core_ref` in the determinant
/// space with total `m2 = projection` and `parity`.
fn fci_3e_lowest_energy(
    cs: &CoulombSpace,
    o: &Oracle,
    projection: i32,
    parity: u8,
    e_core_ref: f64,
) -> f64 {
    let dets = electron_determinants(cs, o, 3, projection, Some(parity), u32::MAX);
    assert!(!dets.is_empty(), "empty 3e FCI space for m2={projection}, parity={parity}");
    let h = Mat::from_fn(dets.len(), dets.len(), |i, j| {
        let state = apply(&o.hn, &State::from([(dets[j], 1.0)]));
        *state.get(&dets[i]).unwrap_or(&0.0) - if i == j { e_core_ref } else { 0.0 }
    });
    let (evals, _) = symmetric_eigen(&h);
    evals[0]
}

/// Build orthonormal coupled columns `U_3` mapping `Ea3p2hBasis` (`m2 = projection`) into
/// sorted 3-electron determinants `dets`.
fn ea_3p2h_columns(
    o: &Oracle,
    dets: &[u32],
    basis: &crate::dcb::cc::sdt::Ea3p2hBasis,
    projection: i32,
) -> Mat<f64> {
    use crate::dcb::slater_oracle::act;
    let mut u = Mat::zeros(dets.len(), basis.len());
    let jv = basis.jv;
    let mv = 0.5 * f64::from(projection);
    for (col, st) in basis.states.iter().enumerate() {
        let p_tr = &basis.particles[st.p_idx];
        let hp = basis.hole_pairs[st.h_idx];
        let big_p = 0.5 * f64::from(p_tr.j2);
        let big_h = hp.jh as f64;
        // Build `|P, M_P>` determinant contributions from `peel` (average over 3).
        let mut p_terms: std::collections::BTreeMap<(u32, i32), f64> =
            std::collections::BTreeMap::new();
        for peel in &p_tr.peel {
            let jp = peel.j as f64;
            let norm_p = if peel.p == peel.q { std::f64::consts::SQRT_2 } else { 1.0 };
            for (idx_a, &a) in o.virtuals.iter().enumerate() {
                let pa = o.orbitals[a];
                if pa.radial != peel.p {
                    continue;
                }
                let start_b = if peel.p == peel.q { idx_a + 1 } else { 0 };
                for &b in &o.virtuals[start_b..] {
                    let pb = o.orbitals[b];
                    if pb.radial != peel.q {
                        continue;
                    }
                    let mpq = 0.5 * f64::from(pa.m2 + pb.m2);
                    let cg_pq = clebsch_gordan(
                        pa.j,
                        0.5 * f64::from(pa.m2),
                        pb.j,
                        0.5 * f64::from(pb.m2),
                        jp,
                        mpq,
                    );
                    if cg_pq == 0.0 {
                        continue;
                    }
                    for &c in &o.virtuals {
                        let pc = o.orbitals[c];
                        if pc.radial != peel.spectator || c == a || c == b {
                            continue;
                        }
                        let m_p2 = pa.m2 + pb.m2 + pc.m2;
                        let mp = 0.5 * f64::from(m_p2);
                        let cg_p = clebsch_gordan(jp, mpq, pc.j, 0.5 * f64::from(pc.m2), big_p, mp);
                        if cg_p == 0.0 {
                            continue;
                        }
                        // `a^\dagger_a a^\dagger_b a^\dagger_c |0>` = act with `c`, then `b`, then `a`.
                        if let Some((det_p, sgn)) = act(0, [(c, true), (b, true), (a, true)]) {
                            *p_terms.entry((det_p, m_p2)).or_insert(0.0) +=
                                (peel.weight / 3.0) * norm_p * cg_pq * cg_p * sgn;
                        }
                    }
                }
            }
        }
        let norm_h = if hp.i == hp.j { std::f64::consts::SQRT_2 } else { 1.0 };
        for (idx_i, &i) in o.core.iter().enumerate() {
            let hi = o.orbitals[i];
            if hi.radial != hp.i {
                continue;
            }
            let mi = 0.5 * f64::from(hi.m2);
            let start_j = if hp.i == hp.j { idx_i + 1 } else { 0 };
            for &j in &o.core[start_j..] {
                let hj = o.orbitals[j];
                if hj.radial != hp.j {
                    continue;
                }
                let mj = 0.5 * f64::from(hj.m2);
                let mh = -mi - mj;
                let cg_h = clebsch_gordan(hi.j, -mi, hj.j, -mj, big_h, mh);
                if cg_h == 0.0 {
                    continue;
                }
                let t_phase = (-1.0_f64).powi((hi.j - mi + hj.j - mj).round() as i32);
                let (det_h, sh) = act(o.reference, [(j, false), (i, false)]).unwrap();
                for (&(det_p, m_p2), &wp) in &p_terms {
                    if m_p2 - hi.m2 - hj.m2 != projection || (det_p & det_h) != 0 {
                        continue;
                    }
                    let cg_tot = clebsch_gordan(big_p, 0.5 * f64::from(m_p2), big_h, mh, jv, mv);
                    if cg_tot == 0.0 {
                        continue;
                    }
                    // Combine particle creation on `det_h` in canonical order (`a^\dagger_a a^\dagger_b a^\dagger_c`).
                    let mut p_bits: Vec<usize> =
                        (0..o.orbitals.len()).filter(|&b| (det_p & (1 << b)) != 0).collect();
                    p_bits.reverse();
                    let ops: Vec<(usize, bool)> = p_bits.into_iter().map(|b| (b, true)).collect();
                    let (det, sp) = act(det_h, [ops[0], ops[1], ops[2]]).unwrap();
                    // Note `det_p` from `act(0, ...)` already has sign relative to ascending order.
                    let row = dets.binary_search(&det).unwrap();
                    u[(row, col)] += wp * norm_h * cg_h * t_phase * sh * cg_tot * sp;
                }
            }
        }
    }
    u
}

fn assert_ea_sdt_blocks_match_oracle(
    cs: &CoulombSpace,
    o: &Oracle,
    sector: &EaSdtHamiltonian<'_>,
    e_ground: f64,
) {
    let parity = (crate::dcb::bspline::l_from_kappa(sector.ea_sd.kappa) % 2) as u8;
    let m2 = 2 * sector.ea_sd.kappa.abs() - 1;
    let dets = electron_determinants(cs, o, 3, m2, Some(parity), u32::MAX);
    let n12 = sector.sd_dim();
    let n3 = sector.t3_basis.len();
    let u12 = super::ea::coupled_columns_at(o, &dets, &sector.ea_sd, m2);
    let u3 = ea_3p2h_columns(o, &dets, &sector.t3_basis, m2);
    let u =
        Mat::from_fn(
            dets.len(),
            n12 + n3,
            |r, c| {
                if c < n12 {
                    u12[(r, c)]
                } else {
                    u3[(r, c - n12)]
                }
            },
        );
    let g3 = matmul_tr_a(&u3, &u3);
    let mut ortho_err = 0.0_f64;
    for r in 0..n3 {
        for c in 0..n3 {
            let want = if r == c { 1.0 } else { 0.0 };
            ortho_err = ortho_err.max((g3[(r, c)] - want).abs());
        }
    }
    assert!(ortho_err < 1e-12, "kap={} U3 ortho_err={ortho_err:.3e}", sector.ea_sd.kappa);
    let proj = Projection::from_determinants(o, dets);
    let mut h_ref = matmul_tr_a(&u, &matmul(&proj.h, &u));
    for i in 0..h_ref.nrows() {
        h_ref[(i, i)] -= e_ground;
    }
    let n = n12 + n3;
    let n1 = sector.ea_sd.singles.len();
    let mut h_act = Mat::zeros(n, n);
    for c in 0..n {
        let mut e = vec![0.0; n];
        e[c] = 1.0;
        let y = sector.apply(&e);
        for r in 0..n {
            h_act[(r, c)] = y[r];
        }
    }
    let max_blk = |r0: usize, r1: usize, c0: usize, c1: usize| -> (f64, usize, usize, f64, f64) {
        let mut best = (0.0_f64, 0, 0, 0.0, 0.0);
        for r in r0..r1 {
            for c in c0..c1 {
                let d = (h_act[(r, c)] - h_ref[(r, c)]).abs();
                if d > best.0 {
                    best = (d, r, c, h_act[(r, c)], h_ref[(r, c)]);
                }
            }
        }
        best
    };
    for (name, r0, r1, c0, c1) in [
        ("1<-1", 0, n1, 0, n1),
        ("1<-2", 0, n1, n1, n12),
        ("2<-1", n1, n12, 0, n1),
        ("2<-2", n1, n12, n1, n12),
        ("1<-3", 0, n1, n12, n),
        ("2<-3", n1, n12, n12, n),
        ("3<-1", n12, n, 0, n1),
        ("3<-2", n12, n, n1, n12),
        ("3<-3", n12, n, n12, n),
    ] {
        let (d, r, c, a, b) = max_blk(r0, r1, c0, c1);
        assert!(
            d < 1e-12,
            "kap={} block {name}: max_err={d:.3e} at ({r},{c}) act={a:.12e} ref={b:.12e}",
            sector.ea_sd.kappa
        );
    }
}

#[test]
fn test_ccsdt_3e_matches_exact_fci_li_and_be_plus() {
    for (z, a, ion_q, kappas) in [(3u32, 7u32, 1u32, vec![-1, 1, -2]), (4u32, 9u32, 2u32, vec![-1])]
    {
        let mut dcb = DcbConfig::coulomb_only(z, Some(a), ion_q);
        dcb.l_max = 1;
        dcb.n_spans = 14;
        dcb.r_max = 26.0;
        dcb.order_k = 6;
        dcb.n_gauss = 8;
        let df = DiracFockAtom::solve(dcb);
        assert!(df.scf_converged);
        let lcc = LccsdConfig {
            l_max: 1,
            k_max: 2,
            n_virt_per_kappa: 2,
            core_min_energy_au: None,
            tol: 1e-13,
            max_iters: 160,
            kernel_rank_tol: 1e-13,
            ..Default::default()
        };
        let cs = CoulombSpace::build(&df, &lcc);
        let ccsdt = solve_ccsdt_core(&cs, &lcc, 0).unwrap();
        assert!(ccsdt.is_converged());
        assert!(ccsdt.t3_basis.is_empty(), "2e core must have empty T3 basis");

        let o = Oracle::new(&cs, &ccsdt.ccsd);
        // `o.hn` includes the DF reference energy on the diagonal; subtract `e_ref = <0|H|0>`.
        let e_ref = *apply(&o.hn, &State::from([(o.reference, 1.0)])).get(&o.reference).unwrap();
        let dets_2e = electron_determinants(&cs, &o, 2, 0, Some(0), u32::MAX);
        let h_2e = Mat::from_fn(dets_2e.len(), dets_2e.len(), |i, j| {
            let state = apply(&o.hn, &State::from([(dets_2e[j], 1.0)]));
            *state.get(&dets_2e[i]).unwrap_or(&0.0) - if i == j { e_ref } else { 0.0 }
        });
        let (e2_vals, _) = symmetric_eigen(&h_2e);
        let e2_fci = e2_vals[0];
        assert!(
            (e2_fci - ccsdt.e_corr_core_au).abs() < 1e-11,
            "Z={z} 2e FCI vs CCSDT core: {e2_fci:.14e} vs {:.14e}",
            ccsdt.e_corr_core_au
        );
        let e2_total = e_ref + e2_fci;

        let base = EaSdtHamiltonian::new(&ccsdt, &cs, -1).unwrap();
        for kap in kappas {
            let ea_sd = EaHamiltonian::new(&cs, &ccsdt.ccsd, kap).unwrap();
            let v_idx = cs.lowest_valence_idx(kap).unwrap();
            let val = solve_ccsd_valence(&cs, &ccsdt.ccsd, v_idx, &lcc);
            let sd_root = ea_sd.root(&val).unwrap();
            let sector = if kap == -1 {
                EaSdtHamiltonian::new(&ccsdt, &cs, kap).unwrap()
            } else {
                base.with_symmetry(kap, &ccsdt.active).unwrap()
            };
            // Verify exact transpose identity `<y | A x> = <A^T y | x>` before solving.
            let n = sector.dimension();
            let x: Vec<f64> = (0..n).map(|i| ((i * 37 + 13) % 97) as f64 / 97.0 - 0.5).collect();
            let y: Vec<f64> = (0..n).map(|i| ((i * 53 + 7) % 89) as f64 / 89.0 - 0.5).collect();
            let ax = sector.apply(&x);
            let aty = sector.apply_transpose(&y);
            let lhs: f64 = y.iter().zip(&ax).map(|(a, b)| a * b).sum();
            let rhs: f64 = x.iter().zip(&aty).map(|(a, b)| a * b).sum();
            let scale = lhs.abs().max(rhs.abs()).max(1.0);
            assert!(
                (lhs - rhs).abs() < 1e-12 * scale,
                "Z={z} kap={kap} EA-CCSDT transpose mismatch: lhs={lhs:.15e} rhs={rhs:.15e}"
            );

            let roots = sector.solve(1, 1e-11, &[sd_root]).unwrap();
            let r = &roots[0];
            let parity = (crate::dcb::bspline::l_from_kappa(kap) % 2) as u8;
            let m2 = 2 * kap.abs() - 1;
            let e3_fci = fci_3e_lowest_energy(&cs, &o, m2, parity, e2_total);
            assert_ea_sdt_blocks_match_oracle(&cs, &o, &sector, e2_fci);
            assert!(
                (r.energy - e3_fci).abs() < 1e-11,
                "Z={z} kap={kap} EA-EOM-CCSDT vs exact 3e FCI: got {:.14e}, fci {:.14e}, diff {:.3e}",
                r.energy,
                e3_fci,
                r.energy - e3_fci
            );
        }
    }
}

/// Excitation string normalized to produce a positive canonical determinant from the reference
/// (matching `oracle/triples.rs::StringOp`).
fn string_op_ref_sign(reference: u32, det: u32) -> f64 {
    let mut holes = reference & !det;
    let mut particles = det & !reference;
    let mut d = reference;
    let mut ph = 0u32;
    while holes != 0 {
        let bit = holes & holes.wrapping_neg();
        ph += (d & (bit - 1)).count_ones();
        d ^= bit;
        holes ^= bit;
    }
    while particles != 0 {
        let bit = 1 << (31 - particles.leading_zeros());
        ph += (d & (bit - 1)).count_ones();
        d ^= bit;
        particles ^= bit;
    }
    assert_eq!(d, det);
    if ph.is_multiple_of(2) {
        1.0
    } else {
        -1.0
    }
}

/// Magnetic wave function of a normalized triple, resolved by occupied bits and M
/// (matching `oracle/triples.rs::expand_triple`).
fn expand_triple_sdt(
    cs: &CoulombSpace,
    o: &Oracle,
    t: &crate::dcb::cc::triples::basis::Triple,
) -> Vec<(u32, i32, f64)> {
    use crate::dcb::slater_oracle::act;
    let mut out = std::collections::BTreeMap::new();
    for p in &t.peel {
        let orbs = [p.p, p.q, p.spectator];
        let js = orbs.map(|s| cs.orbs[s].j);
        let spin = |orb| o.orbitals.iter().enumerate().filter(move |(_, s)| s.radial == orb);
        for (a, oa) in spin(orbs[0]) {
            for (b, ob) in spin(orbs[1]) {
                let ma = f64::from(oa.m2) / 2.0;
                let mb = f64::from(ob.m2) / 2.0;
                let j = p.j as f64;
                let cg = clebsch_gordan(js[0], ma, js[1], mb, j, ma + mb);
                for (c, oc) in spin(orbs[2]) {
                    if let Some((bits, sign)) = act(0, [(c, true), (b, true), (a, true)]) {
                        let m2 = oa.m2 + ob.m2 + oc.m2;
                        let total = f64::from(t.j2) / 2.0;
                        let mc = f64::from(oc.m2) / 2.0;
                        let cg3 = clebsch_gordan(j, ma + mb, js[2], mc, total, ma + mb + mc);
                        let norm = (1.0 + f64::from(p.p == p.q)).sqrt();
                        *out.entry((bits, m2)).or_insert(0.0) +=
                            sign * p.weight * cg * cg3 / (3.0 * norm);
                    }
                }
            }
        }
    }
    out.into_iter().filter(|(_, v)| v.abs() > 1e-14).map(|((bits, m2), v)| (bits, m2, v)).collect()
}

/// Build orthonormal coupled columns `U_3` mapping `CoreT3Basis(k, parity)` into sorted
/// `N`-electron `3p3h` determinants `dets` (`m2 = 0, parity`).
fn core_t3_columns(cs: &CoulombSpace, o: &Oracle, dets: &[u32], basis: &CoreT3Basis) -> Mat<f64> {
    let mut u = Mat::zeros(dets.len(), basis.len());
    let p_spin: Vec<_> = basis.particles.iter().map(|t| expand_triple_sdt(cs, o, t)).collect();
    let h_spin: Vec<_> = basis.holes.iter().map(|t| expand_triple_sdt(cs, o, t)).collect();
    let kf = basis.k as f64;
    for (col, st) in basis.states.iter().enumerate() {
        let jp = 0.5 * f64::from(basis.particles[st.p_idx].j2);
        let jh = 0.5 * f64::from(basis.holes[st.h_idx].j2);
        for &(pm, m2, pv) in &p_spin[st.p_idx] {
            let m = f64::from(m2) / 2.0;
            let phase = (-1.0_f64).powi((jh - m).round() as i32);
            let cg = clebsch_gordan(jp, m, jh, -m, kf, 0.0);
            if cg == 0.0 {
                continue;
            }
            for &(hm, mh, hv) in &h_spin[st.h_idx] {
                if mh == m2 {
                    let det = (o.reference ^ hm) | pm;
                    let row = dets.binary_search(&det).unwrap();
                    let phase_ref = string_op_ref_sign(o.reference, det);
                    u[(row, col)] += phase_ref * phase * cg * pv * hv;
                }
            }
        }
    }
    let g = matmul_tr_a(&u, &u);
    let mut err = 0.0_f64;
    for r in 0..basis.len() {
        for c in 0..basis.len() {
            err = err.max((g[(r, c)] - if r == c { 1.0 } else { 0.0 }).abs());
        }
    }
    assert!(err < 1e-12, "CoreT3Basis(k={},par={}) ortho_err={err:.3e}", basis.k, basis.parity);
    u
}

/// Build orthonormal coupled columns `U_SD` mapping `Basis(k, parity)` into sorted
/// `N`-electron determinants `dets` (`m2 = 0, parity`).
fn core_sd_columns(o: &Oracle, basis: &crate::dcb::cc::basis::Basis, dets: &[u32]) -> Mat<f64> {
    let k = basis.k as f64;
    let ns = basis.singles.len();
    let mut angular = Mat::zeros(dets.len(), basis.diagonal.len());
    let sign = |x: f64| if (x.round() as i32) & 1 == 0 { 1.0 } else { -1.0 };
    for (row, &mask) in dets.iter().enumerate() {
        let holes: Vec<_> = o.core.iter().copied().filter(|h| mask & (1 << h) == 0).collect();
        let parts: Vec<_> = o.virtuals.iter().copied().filter(|p| mask & (1 << p) != 0).collect();
        let spin = |id: usize| {
            let s = &o.orbitals[id];
            (s.radial, s.j, 0.5 * s.m2 as f64)
        };
        match (holes.as_slice(), parts.as_slice()) {
            ([i], [a]) => {
                let (h, ji, mi) = spin(*i);
                let (p, ja, ma) = spin(*a);
                if let Some(c) = basis.singles.iter().position(|s| s.i == h && s.a == p) {
                    let (_, f) = Term::One(*a, *i).apply(o.reference).unwrap();
                    angular[(row, c)] = f * sign(ji - mi) * clebsch_gordan(ja, ma, ji, -mi, k, 0.0);
                }
            }
            ([i, j], [a, bp]) => {
                let (i0, ji, mi) = spin(*i);
                let (j0, jj, mj) = spin(*j);
                let (a0, ja, ma) = spin(*a);
                let (b0, jb, mb) = spin(*bp);
                let (_, f) = Term::Two(*a, *bp, *i, *j).apply(o.reference).unwrap();
                let norm = ((1 + usize::from(i0 == j0)) * (1 + usize::from(a0 == b0))) as f64;
                for (c, d) in basis
                    .doubles
                    .iter()
                    .enumerate()
                    .filter(|(_, d)| (d.i, d.j, d.a, d.b) == (i0, j0, a0, b0))
                {
                    let (p, h) = (d.jp as f64, d.jh as f64);
                    angular[(row, c + ns)] = f
                        * norm.sqrt()
                        * sign(h - mi - mj)
                        * clebsch_gordan(ja, ma, jb, mb, p, ma + mb)
                        * clebsch_gordan(ji, mi, jj, mj, h, mi + mj)
                        * clebsch_gordan(p, ma + mb, h, -mi - mj, k, 0.0);
                }
            }
            _ => {}
        }
    }
    angular
}

/// Gate 4 4-electron `Na^{7+}` (`{1s, 2s}`) determinant oracle verifying core `CCSDT`
/// (`R_1, R_2, R_3`, energy), `EA-EOM-CCSDT` (all 9 blocks forward + transpose, energies), and
/// `EaSdtTensor` (`E1, M1, E2` forward, transpose, and reduced moments) for BOTH full `O_3` and
/// active subset `O_3 = {2s}`.
#[test]
fn test_ccsdt_core_and_ea_match_determinant_oracle_4e_na() {
    let mut dcb = DcbConfig::coulomb_only(11, Some(23), 1);
    dcb.l_max = 1;
    dcb.n_spans = 14;
    dcb.r_max = 20.0;
    dcb.order_k = 6;
    dcb.n_gauss = 8;
    let mut df = DiracFockAtom::solve(dcb);
    assert!(df.scf_converged);
    // Keep the two complete closed `s` shells `{1s, 2s}` (4 core spin-orbitals) so the full
    // 4e/5e determinant spaces (`C(12,4)=495`, `C(12,5)=792`) are exact and fast.
    df.core_orbitals.retain(|o| o.l == 0);
    let lcc = LccsdConfig {
        l_max: 1,
        k_max: 2,
        n_virt_per_kappa: 1,
        core_min_energy_au: None,
        tol: 1e-13,
        max_iters: 180,
        kernel_rank_tol: 1e-13,
        ..Default::default()
    };
    let cs = CoulombSpace::build(&df, &lcc);
    assert_eq!(cs.core_indices.len(), 2, "expected 2 core shells (1s, 2s)");
    let m1 = reduced_m1_matrix(&df, &cs, NuclearMagnetizationModel::Point);
    let e2 = reduced_e2_hfs_matrix(&df, &cs, NuclearQuadrupoleModel::Point);

    for triples_core_nl in [0usize, 1usize] {
        let ccsdt = solve_ccsdt_core(&cs, &lcc, triples_core_nl).unwrap();
        assert!(ccsdt.is_converged());
        if triples_core_nl == 0 {
            assert!(!ccsdt.t3_basis.is_empty(), "full 4e core must have non-empty T3 basis");
        } else {
            assert!(ccsdt.t3_basis.is_empty(), "2s-only core must have empty T3 basis");
        }
        let o = Oracle::new(&cs, &ccsdt.ccsd);

        // Build exact 4e even determinant space and `T = T_1 + T_2 + T_3` matrix.
        let dets_4e = electron_determinants(&cs, &o, 4, 0, Some(0), u32::MAX);
        let ref_row = dets_4e.binary_search(&o.reference).unwrap();
        let h_4e = normal_hamiltonian(&cs, &o, &dets_4e);
        // Build `T_SD + T_3` on `dets_4e` using exact string operators.
        let make_t_mat = |dets: &[u32], t3_vec_4e: &[f64]| -> Mat<f64> {
            let n = dets.len();
            let mut t = Mat::zeros(n, n);
            let on_ref_sd = apply(&o.cluster, &State::from([(o.reference, 1.0)]));
            for (r4, &d4) in dets_4e.iter().enumerate() {
                let rank = (o.reference & !d4).count_ones();
                let amp = if rank == 1 || rank == 2 {
                    *on_ref_sd.get(&d4).unwrap_or(&0.0)
                } else if rank == 3 {
                    t3_vec_4e[r4]
                } else {
                    0.0
                };
                if amp.abs() < 1e-16 {
                    continue;
                }
                let holes = o.reference & !d4;
                let parts = d4 & !o.reference;
                let mut h_b = Vec::new();
                let mut p_b = Vec::new();
                for b in 0..o.orbitals.len() {
                    if (holes & (1 << b)) != 0 {
                        h_b.push(b);
                    }
                    if (parts & (1 << b)) != 0 {
                        p_b.push(b);
                    }
                }
                // Canonical reference sign for `act(ref, holes asc, parts desc)` -> `d4`.
                let mut ops: Vec<(usize, bool)> = Vec::new();
                for &hb in h_b.iter().rev() {
                    ops.push((hb, false));
                }
                for &pb in &p_b {
                    ops.push((pb, true));
                }
                let apply_ops = |mut det: u32| -> Option<(u32, f64)> {
                    let mut ph = 0u32;
                    for &(b, create) in &ops {
                        if create {
                            if (det & (1 << b)) != 0 {
                                return None;
                            }
                            ph += (det & ((1 << b) - 1)).count_ones();
                            det |= 1 << b;
                        } else {
                            if (det & (1 << b)) == 0 {
                                return None;
                            }
                            ph += (det & ((1 << b) - 1)).count_ones();
                            det ^= 1 << b;
                        }
                    }
                    Some((det, if ph.is_multiple_of(2) { 1.0 } else { -1.0 }))
                };
                let (chk, ref_sgn) = apply_ops(o.reference).unwrap();
                assert_eq!(chk, d4);
                for (c, &dc) in dets.iter().enumerate() {
                    if let Some((dr, sgn)) = apply_ops(dc) {
                        if let Ok(r) = dets.binary_search(&dr) {
                            t[(r, c)] += amp * sgn * ref_sgn;
                        }
                    }
                }
            }
            t
        };
        let t3_vec_4e = if ccsdt.t3_basis.is_empty() {
            vec![0.0; dets_4e.len()]
        } else {
            let u3 = core_t3_columns(&cs, &o, &dets_4e, &ccsdt.t3_basis);
            mul_vec(&u3, &ccsdt.t3)
        };
        let sim_transform = |h_mat: &Mat<f64>, t_mat: &Mat<f64>, max_p: usize| -> Mat<f64> {
            let n = h_mat.nrows();
            let mut pow = Mat::identity(n, n);
            let mut pos = pow.clone();
            let mut neg = pow.clone();
            let mut fac = 1.0_f64;
            for k in 1..=max_p {
                pow = matmul(&pow, t_mat);
                fac *= k as f64;
                let inv = 1.0 / fac;
                let sgn = if k % 2 == 0 { inv } else { -inv };
                for c in 0..n {
                    for r in 0..n {
                        pos[(r, c)] += inv * pow[(r, c)];
                        neg[(r, c)] += sgn * pow[(r, c)];
                    }
                }
            }
            matmul(&neg, &matmul(h_mat, &pos))
        };
        let t_4e = make_t_mat(&dets_4e, &t3_vec_4e);
        let hbar_4e = sim_transform(&h_4e, &t_4e, 4);
        let e_corr_det = hbar_4e[(ref_row, ref_row)];
        let mut max_r1 = 0.0_f64;
        let mut max_r2 = 0.0_f64;
        let mut max_r3 = 0.0_f64;
        for (r, &d) in dets_4e.iter().enumerate() {
            match (o.reference & !d).count_ones() {
                1 => max_r1 = max_r1.max(hbar_4e[(r, ref_row)].abs()),
                2 => max_r2 = max_r2.max(hbar_4e[(r, ref_row)].abs()),
                3 => max_r3 = max_r3.max(hbar_4e[(r, ref_row)].abs()),
                _ => {}
            }
        }
        assert!(
            (e_corr_det - ccsdt.e_corr_core_au).abs() < 1e-11,
            "4e Na nl={triples_core_nl} core dE={:.3e}",
            (e_corr_det - ccsdt.e_corr_core_au).abs()
        );
        assert!(max_r1 < 1e-11, "4e Na nl={triples_core_nl} core max_r1={max_r1:.3e}");
        assert!(max_r2 < 1e-11, "4e Na nl={triples_core_nl} core max_r2={max_r2:.3e}");
        if triples_core_nl == 0 {
            assert!(max_r3 < 1e-11, "4e Na nl=0 core max_r3={max_r3:.3e}");
        }

        // Now check `EA-EOM-CCSDT` Hamiltonian (all 9 blocks + transpose + roots) on `kap = -1, 1, -2`.
        let base = EaSdtHamiltonian::new(&ccsdt, &cs, -1).unwrap();
        let mut sectors = Vec::new();
        for kap in [-1, 1, -2] {
            let sec = if kap == -1 {
                EaSdtHamiltonian::new(&ccsdt, &cs, kap).unwrap()
            } else {
                base.with_symmetry(kap, &ccsdt.active).unwrap()
            };
            let n = sec.dimension();
            let x: Vec<f64> = (0..n).map(|i| ((i * 37 + 13) % 97) as f64 / 97.0 - 0.5).collect();
            let y: Vec<f64> = (0..n).map(|i| ((i * 53 + 7) % 89) as f64 / 89.0 - 0.5).collect();
            let lhs: f64 = y.iter().zip(sec.apply(&x)).map(|(a, b)| a * b).sum();
            let rhs: f64 = x.iter().zip(sec.apply_transpose(&y)).map(|(a, b)| a * b).sum();
            let scale = lhs.abs().max(rhs.abs()).max(1.0);
            assert!(
                (lhs - rhs).abs() < 1e-12 * scale,
                "4e Na nl={triples_core_nl} kap={kap} transpose mismatch: {lhs:.15e} vs {rhs:.15e}"
            );

            let parity = (crate::dcb::bspline::l_from_kappa(kap) % 2) as u8;
            let m2 = 2 * kap.abs() - 1;
            let dets_5e = electron_determinants(&cs, &o, 5, m2, Some(parity), u32::MAX);
            let h_5e = normal_hamiltonian(&cs, &o, &dets_5e);
            let t_5e = make_t_mat(&dets_5e, &t3_vec_4e);
            let hbar_5e = sim_transform(&h_5e, &t_5e, 4);
            let n12 = sec.sd_dim();
            let n3 = sec.t3_basis.len();
            let u12 = super::ea::coupled_columns_at(&o, &dets_5e, &sec.ea_sd, m2);
            let u3 = ea_3p2h_columns(&o, &dets_5e, &sec.t3_basis, m2);
            let u = Mat::from_fn(dets_5e.len(), n12 + n3, |r, c| {
                if c < n12 {
                    u12[(r, c)]
                } else {
                    u3[(r, c - n12)]
                }
            });
            let mut h_ref = matmul_tr_a(&u, &matmul(&hbar_5e, &u));
            for i in 0..h_ref.nrows() {
                h_ref[(i, i)] -= ccsdt.e_corr_core_au;
            }
            let n1 = sec.ea_sd.singles.len();
            let mut h_act = Mat::zeros(n, n);
            for c in 0..n {
                let mut e = vec![0.0; n];
                e[c] = 1.0;
                let y = sec.apply(&e);
                for r in 0..n {
                    h_act[(r, c)] = y[r];
                }
            }
            for (name, r0, r1, c0, c1) in [
                ("1<-1", 0, n1, 0, n1),
                ("1<-2", 0, n1, n1, n12),
                ("2<-1", n1, n12, 0, n1),
                ("2<-2", n1, n12, n1, n12),
                ("1<-3", 0, n1, n12, n),
                ("2<-3", n1, n12, n12, n),
                ("3<-1", n12, n, 0, n1),
                ("3<-2", n12, n, n1, n12),
                ("3<-3", n12, n, n12, n),
            ] {
                let mut best = (0.0_f64, 0, 0, 0.0, 0.0);
                for r in r0..r1 {
                    for c in c0..c1 {
                        let dd = (h_act[(r, c)] - h_ref[(r, c)]).abs();
                        if dd > best.0 {
                            best = (dd, r, c, h_act[(r, c)], h_ref[(r, c)]);
                        }
                    }
                }
                assert!(
                    best.0 < 1e-12,
                    "4e Na nl={triples_core_nl} kap={kap} H {name}: max_err={:.3e} at ({},{}) act={:.12e} ref={:.12e}",
                    best.0, best.1, best.2, best.3, best.4
                );
            }

            let v_idx = cs.lowest_valence_idx(kap).unwrap();
            let val = solve_ccsd_valence(&cs, &ccsdt.ccsd, v_idx, &lcc);
            let sd_root = sec.ea_sd.root(&val).unwrap();
            let root = sec.solve(1, 1e-11, &[sd_root]).unwrap().into_iter().next().unwrap();
            let hr = mul_vec(&h_ref, &root.right);
            let r_res = hr
                .iter()
                .zip(&root.right)
                .map(|(hv, rv)| (hv - root.energy * rv).abs())
                .fold(0.0_f64, f64::max);
            let mut h_ref_t = Mat::zeros(n, n);
            for c in 0..n {
                for r in 0..n {
                    h_ref_t[(c, r)] = h_ref[(r, c)];
                }
            }
            let htl = mul_vec(&h_ref_t, &root.left);
            let l_res = htl
                .iter()
                .zip(&root.left)
                .map(|(hv, lv)| (hv - root.energy * lv).abs())
                .fold(0.0_f64, f64::max);
            let ov: f64 = root.left.iter().zip(&root.right).map(|(a, b)| a * b).sum();
            assert!(
                r_res < 1e-10,
                "4e Na nl={triples_core_nl} kap={kap} right eigen residual {r_res:.3e}"
            );
            assert!(
                l_res < 1e-10,
                "4e Na nl={triples_core_nl} kap={kap} left eigen residual {l_res:.3e}"
            );
            assert!(
                (ov - 1.0).abs() < 1e-11,
                "4e Na nl={triples_core_nl} kap={kap} biorthogonality err {:.3e}",
                (ov - 1.0).abs()
            );
            sectors.push((sec, root));
        }

        // Check `EaSdtTensor` for `E1`, `M1`, and `E2` using `q = 0` (`m2 = 1`) determinants.
        for (label, bra_i, ket_i, rank, mat) in [
            ("M1", 0usize, 0usize, 1usize, &m1),
            ("E1", 0, 1, 1, &cs.z_e1),
            ("E1_p3", 0, 2, 1, &cs.z_e1),
            ("E2_p3", 2, 2, 2, &e2),
        ] {
            let (bra, bra_root) = &sectors[bra_i];
            let (ket, ket_root) = &sectors[ket_i];
            let op = EaSdtTensor::new(bra, ket, &ccsdt.t3_basis, &ccsdt.t3, rank, mat).unwrap();
            let direct = EaSdtTensor::moment_direct(
                bra,
                ket,
                &ccsdt.t3_basis,
                &ccsdt.t3,
                rank,
                mat,
                &bra_root.left,
                &ket_root.right,
            )
            .unwrap();
            let mat_val = op.moment(&bra_root.left, &ket_root.right);
            assert!(
                (direct - mat_val).abs() < 1e-13,
                "4e_Na {label} moment_direct mismatch: direct={direct:.15e} mat={mat_val:.15e} diff={:.3e}",
                (direct - mat_val).abs()
            );
            let nb = bra.dimension();
            let nk = ket.dimension();
            let pb = (crate::dcb::bspline::l_from_kappa(bra.ea_sd.kappa) % 2) as u8;
            let pk = (crate::dcb::bspline::l_from_kappa(ket.ea_sd.kappa) % 2) as u8;
            let bd = electron_determinants(&cs, &o, 5, 1, Some(pb), u32::MAX);
            let kd = electron_determinants(&cs, &o, 5, 1, Some(pk), u32::MAX);
            let bt = make_t_mat(&bd, &t3_vec_4e);
            let kt = make_t_mat(&kd, &t3_vec_4e);
            let bu12 = super::ea::coupled_columns_at(&o, &bd, &bra.ea_sd, 1);
            let bu3 = ea_3p2h_columns(&o, &bd, &bra.t3_basis, 1);
            let bu = Mat::from_fn(bd.len(), bra.sd_dim() + bra.t3_basis.len(), |r, c| {
                if c < bra.sd_dim() {
                    bu12[(r, c)]
                } else {
                    bu3[(r, c - bra.sd_dim())]
                }
            });
            let ku12 = super::ea::coupled_columns_at(&o, &kd, &ket.ea_sd, 1);
            let ku3 = ea_3p2h_columns(&o, &kd, &ket.t3_basis, 1);
            let ku = Mat::from_fn(kd.len(), ket.sd_dim() + ket.t3_basis.len(), |r, c| {
                if c < ket.sd_dim() {
                    ku12[(r, c)]
                } else {
                    ku3[(r, c - ket.sd_dim())]
                }
            });
            let terms = rank_tensor(&cs, &o, rank, mat);
            let o_mat = Mat::from_fn(bd.len(), kd.len(), |r, c| {
                let s = apply(&terms, &State::from([(kd[c], 1.0)]));
                *s.get(&bd[r]).unwrap_or(&0.0)
            });
            let exp_t = |t_m: &Mat<f64>, sign: f64| -> Mat<f64> {
                let n = t_m.nrows();
                let mut pow = Mat::identity(n, n);
                let mut acc = pow.clone();
                let mut fac = 1.0_f64;
                for k in 1..=4 {
                    pow = matmul(&pow, t_m);
                    fac *= k as f64;
                    let w = sign.powi(k) / fac;
                    for c in 0..n {
                        for r in 0..n {
                            acc[(r, c)] += w * pow[(r, c)];
                        }
                    }
                }
                acc
            };
            let obar = matmul(&exp_t(&bt, -1.0), &matmul(&o_mat, &exp_t(&kt, 1.0)));
            let jb = crate::dcb::bspline::j_from_kappa(bra.ea_sd.kappa);
            let jk = crate::dcb::bspline::j_from_kappa(ket.ea_sd.kappa);
            let we = (-1.0_f64).powi((jb - 0.5).round() as i32)
                * wigner3j(jb, rank as f64, jk, -0.5, 0.0, 0.5);
            assert!(we.abs() > 1e-12);
            let o_ref = matmul_tr_a(&bu, &matmul(&obar, &ku)) * colmat::Scale(1.0 / we);
            let mut o_act = Mat::zeros(nb, nk);
            for c in 0..nk {
                let mut e = vec![0.0; nk];
                e[c] = 1.0;
                for (r, &v) in op.apply(&e).iter().enumerate() {
                    o_act[(r, c)] = v;
                }
            }
            let (nb1, nb12) = (bra.ea_sd.singles.len(), bra.sd_dim());
            let (nk1, nk12) = (ket.ea_sd.singles.len(), ket.sd_dim());
            for (bname, r0, r1, c0, c1) in [
                ("1<-1", 0, nb1, 0, nk1),
                ("1<-2", 0, nb1, nk1, nk12),
                ("2<-1", nb1, nb12, 0, nk1),
                ("2<-2", nb1, nb12, nk1, nk12),
                ("1<-3", 0, nb1, nk12, nk),
                ("2<-3", nb1, nb12, nk12, nk),
                ("3<-1", nb12, nb, 0, nk1),
                ("3<-2", nb12, nb, nk1, nk12),
                ("3<-3", nb12, nb, nk12, nk),
            ] {
                let mut best = (0.0_f64, 0, 0, 0.0, 0.0);
                for r in r0..r1 {
                    for c in c0..c1 {
                        let dd = (o_act[(r, c)] - o_ref[(r, c)]).abs();
                        if dd > best.0 {
                            best = (dd, r, c, o_act[(r, c)], o_ref[(r, c)]);
                        }
                    }
                }
                assert!(
                    best.0 < 1e-12,
                    "4e Na nl={triples_core_nl} Op {label} {bname}: max_err={:.3e} at ({},{}) act={:.12e} ref={:.12e}",
                    best.0, best.1, best.2, best.3, best.4
                );
            }
            let mut tr_err = 0.0_f64;
            for r in 0..nb {
                let mut e = vec![0.0; nb];
                e[r] = 1.0;
                for (c, &v) in op.apply_transpose(&e).iter().enumerate() {
                    tr_err = tr_err.max((v - o_ref[(r, c)]).abs());
                }
            }
            assert!(tr_err < 1e-12, "4e Na nl={triples_core_nl} Op {label}: tr_err={tr_err:.3e}");
            let mom_act = op.moment(&bra_root.left, &ket_root.right);
            let o_ket = mul_vec(&o_ref, &ket_root.right);
            let mom_ref: f64 = bra_root.left.iter().zip(&o_ket).map(|(a, b)| a * b).sum();
            assert!(
                (mom_act - mom_ref).abs() < 1e-12,
                "4e Na nl={triples_core_nl} Op {label}: moment act={mom_act:.12e} ref={mom_ref:.12e}"
            );
        }
    }
}

/// Gate 5A oracle verifying `SdtSector` (central FD Jacobian, exact determinant oracle across
/// `(K, parity) = (0,0), (1,0), (1,1), (2,0)`, exact Euclidean transpose, `shifted_solve`) and
/// `core_drive_sdt` (`M1, E1, E2`) on BOTH `4e Na` (`{1s, 2s}`, `nl = 0, 1`) and spin-rich
/// `6e Na` (`{2s1/2, 2p3/2}`, `nl = 0, 1` with non-empty proper active subset `P_3`).
fn run_sdt_sector_case(label: &str, keep_6e: bool, k_max: usize, max_p: usize, nls: &[usize]) {
    let mut dcb = DcbConfig::coulomb_only(11, Some(23), 1);
    dcb.l_max = 1;
    dcb.n_spans = 14;
    dcb.r_max = 20.0;
    dcb.order_k = 6;
    dcb.n_gauss = 8;
    let mut df = DiracFockAtom::solve(dcb);
    assert!(df.scf_converged);
    if keep_6e {
        df.core_orbitals.retain(|o| (o.n == 2 && o.l == 0) || (o.n == 2 && o.kappa == -2));
    } else {
        df.core_orbitals.retain(|o| o.l == 0);
    }
    let lcc = LccsdConfig {
        l_max: 1,
        k_max,
        n_virt_per_kappa: 1,
        core_min_energy_au: None,
        tol: 1e-13,
        max_iters: 180,
        kernel_rank_tol: 1e-13,
        ..Default::default()
    };
    let cs = CoulombSpace::build(&df, &lcc);
    let n_el = if keep_6e { 6u32 } else { 4u32 };
    let m1 = reduced_m1_matrix(&df, &cs, NuclearMagnetizationModel::Point);
    let e2 = reduced_e2_hfs_matrix(&df, &cs, NuclearQuadrupoleModel::Point);

    for &triples_core_nl in nls {
        let ccsdt = solve_ccsdt_core(&cs, &lcc, triples_core_nl).unwrap();
        assert!(ccsdt.is_converged());
        if keep_6e {
            assert!(
                !ccsdt.t3_basis.is_empty(),
                "{label} nl={triples_core_nl} expected non-empty T3"
            );
        }
        let o = Oracle::new(&cs, &ccsdt.ccsd);

        // Round-trip `pack_scalar_sd_from_core(unpack_scalar_sd_to_core(v)) == v`.
        let scalar_sd = crate::dcb::cc::basis::Basis::new(&cs, 0, 0);
        let n_sd0 = scalar_sd.diagonal.len();
        let v_rand: Vec<f64> =
            (0..n_sd0).map(|i| ((i * 29 + 5) % 71) as f64 / 71.0 - 0.5).collect();
        let mut u1 = vec![0.0; cs.core_indices.len() * cs.virt_indices.len()];
        let mut u2 = crate::dcb::all_order::DoublesTensor::zeros(
            cs.k_max,
            cs.core_indices.len(),
            cs.core_indices.len(),
            cs.virt_indices.len(),
        );
        unpack_scalar_sd_to_core(&cs, &scalar_sd, &v_rand, &mut u1, &mut u2);
        let v_rt = pack_scalar_sd_from_core(&cs, &scalar_sd, &u1, &u2);
        let rt_err = v_rand.iter().zip(&v_rt).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max);
        assert!(
            rt_err < 1e-13,
            "{label} nl={triples_core_nl} pack/unpack round-trip err={rt_err:.3e}"
        );

        // Build `SdtSector` across all 4 symmetries.
        let base = SdtSector::new(&cs, &ccsdt, 0, 0).unwrap();
        let scalar_sd_sec =
            crate::dcb::cc::sector_2p2h::Sector::new(&cs, &ccsdt.ccsd, 0, 0).unwrap();

        // 1. Central finite-difference Jacobian check on `(K=0, par=0)`.
        let ws = crate::dcb::all_order::CcsdCoreWorkspace::new(&cs);
        let n0 = base.dimension();
        let n3_0 = base.t3_basis.len();
        let h_fd = 1e-6_f64;
        let eval_res = |dv: &[f64]| -> Vec<f64> {
            let mut t1 = ccsdt.ccsd.core.t1.clone();
            let mut t2 = ccsdt.ccsd.core.t2.clone();
            unpack_scalar_sd_to_core(&cs, &scalar_sd, &dv[..n_sd0], &mut t1, &mut t2);
            let t3: Vec<f64> = ccsdt.t3.iter().zip(&dv[n_sd0..]).map(|(a, b)| a + b).collect();
            let (r1, r2, r3) = eval_ccsdt_core_residual(
                &cs,
                &ws,
                &ccsdt.active,
                &scalar_sd,
                &ccsdt.t3_basis,
                &t1,
                &t2,
                &t3,
                lcc.tol,
            );
            let mut out = pack_scalar_sd_from_core(&cs, &scalar_sd, &r1, &r2);
            out.extend_from_slice(&r3);
            out
        };
        let mut max_fd_err = 0.0_f64;
        for col in 0..n0 {
            let mut ep = vec![0.0; n0];
            let mut em = vec![0.0; n0];
            ep[col] = h_fd;
            em[col] = -h_fd;
            let rp = eval_res(&ep);
            let rm = eval_res(&em);
            let mut e = vec![0.0; n0];
            e[col] = 1.0;
            let acol = base.apply(&e);
            for row in 0..n0 {
                let fd = (rp[row] - rm[row]) / (2.0 * h_fd);
                max_fd_err = max_fd_err.max((acol[row] - fd).abs());
            }
        }
        assert!(
            max_fd_err < 1e-10,
            "{label} nl={triples_core_nl} SdtSector(0,0) FD err={max_fd_err:.3e}"
        );

        let dets_even = electron_determinants(&cs, &o, n_el, 0, Some(0), u32::MAX);
        let t_even = build_t_mat_on_dets(&cs, &o, &ccsdt, &dets_even, &dets_even);
        let exp_neg_even = exp_t_mat(&t_even, -1.0, max_p);
        let exp_pos_even = exp_t_mat(&t_even, 1.0, max_p);
        let ref_row = dets_even.binary_search(&o.reference).unwrap();
        let h_even = normal_hamiltonian(&cs, &o, &dets_even);
        let hbar_even = matmul(&exp_neg_even, &matmul(&h_even, &exp_pos_even));
        assert!(
            (hbar_even[(ref_row, ref_row)] - ccsdt.e_corr_core_au).abs() < 1e-11,
            "{label} nl={triples_core_nl} core dE={:.3e}",
            (hbar_even[(ref_row, ref_row)] - ccsdt.e_corr_core_au).abs()
        );
        let u3_0 = core_t3_columns(&cs, &o, &dets_even, &ccsdt.t3_basis);
        let mut max_r12 = 0.0_f64;
        for (r, &d) in dets_even.iter().enumerate() {
            let exc = (o.reference & !d).count_ones();
            if exc == 1 || exc == 2 {
                max_r12 = max_r12.max(hbar_even[(r, ref_row)].abs());
            }
        }
        let hbar_ref_col: Vec<f64> =
            (0..dets_even.len()).map(|r| hbar_even[(r, ref_row)]).collect();
        let r3_proj =
            mul_vec(&Mat::from_fn(n3_0, dets_even.len(), |r, c| u3_0[(c, r)]), &hbar_ref_col);
        let max_r3 = r3_proj.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        assert!(max_r12 < 1e-11, "{label} nl={triples_core_nl} core max_r12={max_r12:.3e}");
        assert!(max_r3 < 1e-11, "{label} nl={triples_core_nl} core max_r3={max_r3:.3e}");

        let dets_odd = electron_determinants(&cs, &o, n_el, 0, Some(1), u32::MAX);
        let h_odd = normal_hamiltonian(&cs, &o, &dets_odd);
        let t_odd = build_t_mat_on_dets(&cs, &o, &ccsdt, &dets_even, &dets_odd);
        let exp_neg_odd = exp_t_mat(&t_odd, -1.0, max_p);
        let exp_pos_odd = exp_t_mat(&t_odd, 1.0, max_p);
        let hbar_odd = matmul(&exp_neg_odd, &matmul(&h_odd, &exp_pos_odd));

        for (k, par) in [(0usize, 0u8), (1, 0), (1, 1), (2, 0)] {
            let sec = if (k, par) == (0, 0) {
                SdtSector::new(&cs, &ccsdt, 0, 0).unwrap()
            } else {
                base.with_symmetry(k, par).unwrap()
            };
            let n = sec.dimension();
            let n_s = sec.sd.basis.singles.len();
            let n_sd = sec.sd_dim();
            let x: Vec<f64> = (0..n).map(|i| ((i * 37 + 13) % 97) as f64 / 97.0 - 0.5).collect();
            let y: Vec<f64> = (0..n).map(|i| ((i * 53 + 7) % 89) as f64 / 89.0 - 0.5).collect();
            let lhs: f64 = y.iter().zip(sec.apply(&x)).map(|(a, b)| a * b).sum();
            let rhs: f64 = x.iter().zip(sec.apply_transpose(&y)).map(|(a, b)| a * b).sum();
            let scale = lhs.abs().max(rhs.abs()).max(1.0);
            assert!(
                (lhs - rhs).abs() < 1e-12 * scale,
                "{label} nl={triples_core_nl} ({k},{par}) transpose mismatch: {lhs:.15e} vs {rhs:.15e}"
            );

            let (dets, hbar_mat) =
                if par == 0 { (&dets_even, &hbar_even) } else { (&dets_odd, &hbar_odd) };
            let u_sd = core_sd_columns(&o, &sec.sd.basis, dets);
            let u_3 = core_t3_columns(&cs, &o, dets, &sec.t3_basis);
            let u = Mat::from_fn(dets.len(), n, |r, c| {
                if c < n_sd {
                    u_sd[(r, c)]
                } else {
                    u_3[(r, c - n_sd)]
                }
            });
            let mut h_ref = matmul_tr_a(&u, &matmul(hbar_mat, &u));
            for i in 0..n {
                h_ref[(i, i)] -= ccsdt.e_corr_core_au;
            }
            let mut h_act = Mat::zeros(n, n);
            for c in 0..n {
                let mut e = vec![0.0; n];
                e[c] = 1.0;
                for (r, &v) in sec.apply(&e).iter().enumerate() {
                    h_act[(r, c)] = v;
                }
            }
            for (bname, r0, r1, c0, c1) in [
                ("1<-1", 0, n_s, 0, n_s),
                ("1<-2", 0, n_s, n_s, n_sd),
                ("2<-1", n_s, n_sd, 0, n_s),
                ("2<-2", n_s, n_sd, n_s, n_sd),
                ("1<-3", 0, n_s, n_sd, n),
                ("2<-3", n_s, n_sd, n_sd, n),
                ("3<-1", n_sd, n, 0, n_s),
                ("3<-2", n_sd, n, n_s, n_sd),
                ("3<-3", n_sd, n, n_sd, n),
            ] {
                let mut best = (0.0_f64, 0, 0, 0.0, 0.0);
                for r in r0..r1 {
                    for c in c0..c1 {
                        let dd = (h_act[(r, c)] - h_ref[(r, c)]).abs();
                        if dd > best.0 {
                            best = (dd, r, c, h_act[(r, c)], h_ref[(r, c)]);
                        }
                    }
                }
                assert!(
                    best.0 < 1e-12,
                    "{label} nl={triples_core_nl} ({k},{par}) H {bname}: max_err={:.3e} at ({},{}) act={:.12e} ref={:.12e}",
                    best.0, best.1, best.2, best.3, best.4
                );
            }

            let op_opt: Option<(&str, &[f64])> = match (k, par) {
                (1, 0) => Some(("M1", &m1)),
                (1, 1) => Some(("E1", &cs.z_e1)),
                (2, 0) => Some(("E2", &e2)),
                _ => None,
            };
            if let Some((op_name, mat)) = op_opt {
                let drive = core_drive_sdt(&scalar_sd_sec, &sec, mat);
                let terms = rank_tensor(&cs, &o, k, mat);
                let (bra_dets, exp_neg_bra) =
                    if par == 0 { (&dets_even, &exp_neg_even) } else { (&dets_odd, &exp_neg_odd) };
                let o_mat = Mat::from_fn(bra_dets.len(), dets_even.len(), |r, c| {
                    let s = apply(&terms, &State::from([(dets_even[c], 1.0)]));
                    *s.get(&bra_dets[r]).unwrap_or(&0.0)
                });
                let obar = matmul(exp_neg_bra, &matmul(&o_mat, &exp_pos_even));
                let obar_col: Vec<f64> = (0..bra_dets.len()).map(|r| obar[(r, ref_row)]).collect();
                let ref_drive =
                    mul_vec(&Mat::from_fn(n, bra_dets.len(), |r, c| u[(c, r)]), &obar_col);
                for (bname, i0, i1) in [("1p1h", 0, n_s), ("2p2h", n_s, n_sd), ("3p3h", n_sd, n)] {
                    let mut best = (0.0_f64, 0, 0.0, 0.0);
                    for i in i0..i1 {
                        let dd = (drive[i] - ref_drive[i]).abs();
                        if dd > best.0 {
                            best = (dd, i, drive[i], ref_drive[i]);
                        }
                    }
                    assert!(
                        best.0 < 1e-12,
                        "{label} nl={triples_core_nl} drive {op_name} {bname}: max_err={:.3e} at {} act={:.12e} ref={:.12e}",
                        best.0, best.1, best.2, best.3
                    );
                }

                for shift in [0.0_f64, 0.15] {
                    for tr in [false, true] {
                        let sol = sec.shifted_solve(&drive, shift, tr).unwrap();
                        let mut ax = if tr { sec.apply_transpose(&sol) } else { sec.apply(&sol) };
                        for (a, &s) in ax.iter_mut().zip(&sol) {
                            *a -= shift * s;
                        }
                        let res = ax
                            .iter()
                            .zip(&drive)
                            .map(|(a, b)| (a - b).abs())
                            .fold(0.0_f64, f64::max);
                        let dnorm = drive.iter().map(|v| v * v).sum::<f64>().sqrt().max(1.0);
                        assert!(
                            res < 1e-11 * dnorm,
                            "{label} nl={triples_core_nl} ({k},{par}) shift={shift} tr={tr} res={res:.3e}"
                        );
                    }
                }
            }
        }
    }
}

fn build_t_mat_on_dets(
    cs: &CoulombSpace,
    o: &Oracle,
    ccsdt: &crate::dcb::cc::sdt::CcsdtCore,
    dets_even: &[u32],
    dets: &[u32],
) -> Mat<f64> {
    let t3_vec_even = if ccsdt.t3_basis.is_empty() {
        vec![0.0; dets_even.len()]
    } else {
        let u3 = core_t3_columns(cs, o, dets_even, &ccsdt.t3_basis);
        mul_vec(&u3, &ccsdt.t3)
    };
    let n = dets.len();
    let mut t = Mat::zeros(n, n);
    let on_ref_sd = apply(&o.cluster, &State::from([(o.reference, 1.0)]));
    for (re, &de) in dets_even.iter().enumerate() {
        let rank = (o.reference & !de).count_ones();
        let amp = if rank == 1 || rank == 2 {
            *on_ref_sd.get(&de).unwrap_or(&0.0)
        } else if rank == 3 {
            t3_vec_even[re]
        } else {
            0.0
        };
        if amp.abs() < 1e-16 {
            continue;
        }
        let holes = o.reference & !de;
        let parts = de & !o.reference;
        let mut ops: Vec<(usize, bool)> = Vec::new();
        for b in (0..o.orbitals.len()).rev() {
            if (holes & (1 << b)) != 0 {
                ops.push((b, false));
            }
        }
        for b in 0..o.orbitals.len() {
            if (parts & (1 << b)) != 0 {
                ops.push((b, true));
            }
        }
        let apply_ops = |mut det: u32| -> Option<(u32, f64)> {
            let mut ph = 0u32;
            for &(b, create) in &ops {
                if create {
                    if (det & (1 << b)) != 0 {
                        return None;
                    }
                    ph += (det & ((1 << b) - 1)).count_ones();
                    det |= 1 << b;
                } else {
                    if (det & (1 << b)) == 0 {
                        return None;
                    }
                    ph += (det & ((1 << b) - 1)).count_ones();
                    det ^= 1 << b;
                }
            }
            Some((det, if ph.is_multiple_of(2) { 1.0 } else { -1.0 }))
        };
        let (chk, ref_sgn) = apply_ops(o.reference).unwrap();
        assert_eq!(chk, de);
        for (c, &dc) in dets.iter().enumerate() {
            if let Some((dr, sgn)) = apply_ops(dc) {
                if let Ok(r) = dets.binary_search(&dr) {
                    t[(r, c)] += amp * sgn * ref_sgn;
                }
            }
        }
    }
    t
}

fn exp_t_mat(t_m: &Mat<f64>, sign: f64, max_p: usize) -> Mat<f64> {
    let n = t_m.nrows();
    let mut pow = Mat::identity(n, n);
    let mut acc = pow.clone();
    let mut fac = 1.0_f64;
    for p in 1..=max_p {
        pow = matmul(&pow, t_m);
        fac *= p as f64;
        let w = sign.powi(p as i32) / fac;
        for c in 0..n {
            for r in 0..n {
                acc[(r, c)] += w * pow[(r, c)];
            }
        }
    }
    acc
}

fn build_ea_columns_full(
    o: &Oracle,
    dets: &[u32],
    ea: &EaSdtHamiltonian<'_>,
    projection: i32,
) -> Mat<f64> {
    let u_sd = ea::coupled_columns_at(o, dets, &ea.ea_sd, projection);
    let u_3 = ea_3p2h_columns(o, dets, &ea.t3_basis, projection);
    let n_sd = ea.sd_dim();
    let n = ea.dimension();
    Mat::from_fn(dets.len(), n, |r, c| if c < n_sd { u_sd[(r, c)] } else { u_3[(r, c - n_sd)] })
}

fn make_op_ops(
    cs: &CoulombSpace,
    o: &Oracle,
    u_core: &Mat<f64>,
    dets_even: &[u32],
    dets_x: &[u32],
    x_vec: &[f64],
) -> Vec<(Vec<(usize, bool)>, f64)> {
    let _ = cs;
    let ref_row = dets_even.binary_search(&o.reference).unwrap();
    let x_det = mul_vec(u_core, x_vec);
    let mut out = Vec::new();
    for (r, &de) in dets_x.iter().enumerate() {
        let amp = x_det[r];
        if amp.abs() < 1e-16 {
            continue;
        }
        let holes = o.reference & !de;
        let parts = de & !o.reference;
        let mut ops = Vec::new();
        for b in (0..o.orbitals.len()).rev() {
            if (holes & (1 << b)) != 0 {
                ops.push((b, false));
            }
        }
        for b in 0..o.orbitals.len() {
            if (parts & (1 << b)) != 0 {
                ops.push((b, true));
            }
        }
        let mut det = o.reference;
        let mut ph = 0u32;
        for &(b, create) in &ops {
            ph += (det & ((1 << b) - 1)).count_ones();
            if create {
                det |= 1 << b;
            } else {
                det ^= 1 << b;
            }
        }
        let _ = ref_row;
        assert_eq!(det, de);
        let rs = if ph.is_multiple_of(2) { 1.0 } else { -1.0 };
        out.push((ops, amp * rs));
    }
    out
}

fn apply_str_ops(
    ops_list: &[(Vec<(usize, bool)>, f64)],
    bra_dets: &[u32],
    ket_dets: &[u32],
) -> Mat<f64> {
    let mut m = Mat::zeros(bra_dets.len(), ket_dets.len());
    for (c, &dc) in ket_dets.iter().enumerate() {
        for (ops, w) in ops_list {
            let mut det = dc;
            let mut ph = 0u32;
            let mut ok = true;
            for &(b, create) in ops {
                if create {
                    if (det & (1 << b)) != 0 {
                        ok = false;
                        break;
                    }
                    ph += (det & ((1 << b) - 1)).count_ones();
                    det |= 1 << b;
                } else {
                    if (det & (1 << b)) == 0 {
                        ok = false;
                        break;
                    }
                    ph += (det & ((1 << b) - 1)).count_ones();
                    det ^= 1 << b;
                }
            }
            if ok {
                if let Ok(r) = bra_dets.binary_search(&det) {
                    let sgn = if ph.is_multiple_of(2) { 1.0 } else { -1.0 };
                    m[(r, c)] += w * sgn;
                }
            }
        }
    }
    m
}

#[test]
fn test_sdt_sector_fd_and_transpose_4e_na() {
    run_sdt_sector_case("4e_Na", false, 2, 4, &[0, 1]);
}

#[test]
fn test_sdt_sector_fd_and_transpose_6e_na_nl0() {
    run_sdt_sector_case("6e_Na", true, 3, 6, &[0]);
}

#[test]
fn test_sdt_sector_fd_and_transpose_6e_na_nl1() {
    run_sdt_sector_case("6e_Na", true, 3, 6, &[1]);
}

#[test]
fn test_active_sd_plan_matches_unplanned_and_adjoint() {
    let cases: &[(&str, bool, usize, usize, Option<(Option<usize>, Option<usize>)>)] = &[
        ("4e_Na_full", false, 2, 0, None),
        ("4e_Na_proj", false, 2, 0, Some((Some(1), Some(1)))),
        ("6e_Na_nl1_proj", true, 3, 1, Some((Some(1), Some(1)))),
        ("6e_Na_s_only", true, 3, 0, Some((Some(2), Some(0)))),
    ];
    for &(label, keep_6e, k_max, nl, virt_opt) in cases {
        let mut dcb = DcbConfig::coulomb_only(11, Some(23), 1);
        dcb.l_max = 1;
        dcb.n_spans = 14;
        dcb.r_max = 20.0;
        dcb.order_k = 6;
        dcb.n_gauss = 8;
        let mut df = DiracFockAtom::solve(dcb);
        assert!(df.scf_converged);
        if keep_6e {
            df.core_orbitals.retain(|o| (o.n == 2 && o.l == 0) || (o.n == 2 && o.kappa == -2));
        } else {
            df.core_orbitals.retain(|o| o.l == 0);
        }
        let cfg = LccsdConfig {
            l_max: 1,
            k_max,
            n_virt_per_kappa: 2,
            tol: 1e-12,
            max_iters: 120,
            kernel_rank_tol: 1e-12,
            ..Default::default()
        };
        let cs = CoulombSpace::build(&df, &cfg);
        let cc = solve_ccsd_core(&cs, &cfg);
        assert!(cc.is_converged(), "{label}: ccsd did not converge");
        let active = match virt_opt {
            Some((vk, ml)) => ActiveTriplesSpace::with_virt_cap(&cs, nl, vk, ml),
            None => ActiveTriplesSpace::new(&cs, nl),
        };
        let ccsdt = solve_ccsdt_core_with_active(&cs, &cc, &cfg, active).unwrap();
        assert!(ccsdt.is_converged(), "{label}: ccsdt did not converge");
        for &(k, par) in &[(0usize, 0u8), (1, 0), (1, 1), (2, 0)] {
            let sec = SdtSector::new(&cs, &ccsdt, k, par).unwrap();
            let dim = sec.dimension();
            if dim == 0 {
                continue;
            }
            let plan = sec.build_plan();
            // Deliberately fill every SD (active AND inactive) and 3p3h component with nonzero values.
            let x: Vec<f64> = (0..dim).map(|i| ((i as f64 + 1.0) * 0.731_29).sin()).collect();
            let y: Vec<f64> = (0..dim).map(|i| ((i as f64 + 2.0) * 1.193_71).cos()).collect();
            let ax_ref = sec.apply_with_sector_plan(&x, None);
            let ax_pln = sec.apply_with_sector_plan(&x, Some(&plan));
            let aty_ref = sec.apply_transpose_with_sector_plan(&y, None);
            let aty_pln = sec.apply_transpose_with_sector_plan(&y, Some(&plan));
            assert!(ax_pln.iter().all(|v| v.is_finite()), "{label} ({k},{par}) non-finite fwd");
            assert!(aty_pln.iter().all(|v| v.is_finite()), "{label} ({k},{par}) non-finite tr");
            let fwd_err =
                ax_ref.iter().zip(&ax_pln).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max);
            let tr_err =
                aty_ref.iter().zip(&aty_pln).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max);
            let fwd_scale = ax_ref.iter().map(|v| v.abs()).fold(1.0_f64, f64::max);
            let tr_scale = aty_ref.iter().map(|v| v.abs()).fold(1.0_f64, f64::max);
            let lhs: f64 = y.iter().zip(&ax_pln).map(|(a, b)| a * b).sum();
            let rhs: f64 = aty_pln.iter().zip(&x).map(|(a, b)| a * b).sum();
            let adj_err = (lhs - rhs).abs();
            let adj_scale = lhs.abs().max(rhs.abs()).max(1.0);
            assert!(
                fwd_err <= 1e-12 * fwd_scale,
                "{label} ({k},{par}) fwd plan mismatch: {fwd_err:.3e} (scale {fwd_scale:.3e})"
            );
            assert!(
                tr_err <= 1e-12 * tr_scale,
                "{label} ({k},{par}) tr plan mismatch: {tr_err:.3e} (scale {tr_scale:.3e})"
            );
            assert!(
                adj_err <= 1e-12 * adj_scale,
                "{label} ({k},{par}) adjoint mismatch: {adj_err:.3e} (lhs={lhs:.12e} rhs={rhs:.12e})"
            );
            // Tiny-amplitude linearity & adjoint check (guards against hidden cutoffs like 1e-18),
            // plus exact streamed `WVvvvOp::Streamed` fallback verification.
            if k == 1 && par == 0 {
                let s = 1e-20_f64;
                let xs: Vec<f64> = x.iter().map(|v| v * s).collect();
                let axs = sec.apply_with_sector_plan(&xs, Some(&plan));
                let lhs_s: f64 = y.iter().zip(&axs).map(|(a, b)| a * b).sum();
                let rhs_s: f64 = aty_pln.iter().zip(&xs).map(|(a, b)| a * b).sum();
                let scale_s = lhs_s.abs().max(rhs_s.abs()).max(s);
                assert!(
                    (lhs_s - rhs_s).abs() <= 1e-12 * scale_s,
                    "{label} ({k},{par}) tiny-amplitude adjoint mismatch: {:.3e}",
                    (lhs_s - rhs_s).abs()
                );
                let plan_s = sec.build_plan_streamed_w_vvvv();
                let ax_str = sec.apply_with_sector_plan(&x, Some(&plan_s));
                let aty_str = sec.apply_transpose_with_sector_plan(&y, Some(&plan_s));
                let sf_err =
                    ax_ref.iter().zip(&ax_str).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max);
                let st_err = aty_ref
                    .iter()
                    .zip(&aty_str)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f64, f64::max);
                let s_lhs: f64 = y.iter().zip(&ax_str).map(|(a, b)| a * b).sum();
                let s_rhs: f64 = aty_str.iter().zip(&x).map(|(a, b)| a * b).sum();
                assert!(
                    sf_err <= 1e-12 * fwd_scale,
                    "{label} ({k},{par}) streamed WVvvv fwd mismatch: {sf_err:.3e}"
                );
                assert!(
                    st_err <= 1e-12 * tr_scale,
                    "{label} ({k},{par}) streamed WVvvv tr mismatch: {st_err:.3e}"
                );
                assert!(
                    (s_lhs - s_rhs).abs() <= 1e-12 * s_lhs.abs().max(s_rhs.abs()).max(1.0),
                    "{label} ({k},{par}) streamed WVvvv adjoint mismatch: {:.3e}",
                    (s_lhs - s_rhs).abs()
                );
            }
        }
    }
}

#[test]
fn test_flat_w_vovo_packed_and_wide_match() {
    let (is_packed, is_wide, packed, wide) =
        crate::dcb::cc::sdt::flat_w_vovo_packed_wide_roundtrip();
    assert!(is_packed, "expected Packed variant for small dimensions");
    assert!(is_wide, "expected Wide variant above cap");
    assert_eq!(packed, wide);
    assert_eq!(packed, vec![1.25, -2.5, 0.75, 0.0, 0.0]);
}

/// Gate 5B Test 2: For a 2-electron Li core, `core T_3 = 0` while `EA 3p2h` is non-empty,
/// so `SdtStateCoreDerivative` matches the exact determinant oracle `Phi` and duality, and the
/// `3p2h` coupling cleanly produces a non-zero shift relative to `EaSD`.
#[test]
fn test_sdt_2e_li_core_gradient_vanishes() {
    let mut dcb = DcbConfig::coulomb_only(3, Some(7), 1);
    dcb.l_max = 1;
    dcb.n_spans = 14;
    dcb.r_max = 20.0;
    dcb.order_k = 6;
    dcb.n_gauss = 8;
    let df = DiracFockAtom::solve(dcb);
    assert!(df.scf_converged);
    let lcc = LccsdConfig {
        l_max: 1,
        k_max: 2,
        n_virt_per_kappa: 1,
        core_min_energy_au: None,
        tol: 1e-13,
        max_iters: 180,
        kernel_rank_tol: 1e-13,
        ..Default::default()
    };
    let cs = CoulombSpace::build(&df, &lcc);
    let ccsdt = solve_ccsdt_core(&cs, &lcc, 0).unwrap();
    assert!(ccsdt.is_converged());
    assert!(ccsdt.t3_basis.is_empty(), "2e Li core must have empty 3p3h");
    let o = Oracle::new(&cs, &ccsdt.ccsd);
    let m1 = reduced_m1_matrix(&df, &cs, NuclearMagnetizationModel::Point);
    let ea_sdt = EaSdtHamiltonian::new(&ccsdt, &cs, -1).unwrap();
    assert!(!ea_sdt.t3_basis.is_empty(), "2e Li EA must have non-empty 3p2h");
    let val = solve_ccsd_valence(&cs, &ccsdt.ccsd, cs.lowest_valence_idx(-1).unwrap(), &lcc);
    let sd_root = ea_sdt.ea_sd.root(&val).unwrap();
    let sdt_roots = ea_sdt.solve(1, 1e-13, std::slice::from_ref(&sd_root)).unwrap();
    let sdt_root = &sdt_roots[0];

    let sec_m1 = SdtSector::new(&cs, &ccsdt, 1, 0).unwrap();
    let scalar_sd = crate::dcb::cc::sector_2p2h::Sector::new(&cs, &ccsdt.ccsd, 0, 0).unwrap();
    let vertices = std::sync::Arc::new(crate::dcb::cc::ea::EaHRows::new(&ea_sdt.ea_sd.hbar));
    let deriv = SdtStateCoreDerivative::new(&ea_sdt, &sec_m1, &ea_sdt, vertices.clone());
    let grad = deriv.gradient(&sdt_root.left, &sdt_root.right);
    let x: Vec<f64> =
        (0..sec_m1.dimension()).map(|i| ((i * 23 + 5) % 67) as f64 / 67.0 - 0.5).collect();
    let drv = deriv.apply_drive(&x, &sdt_root.right);
    let phi_g = inner(&grad, &x);
    let phi_d = inner(&sdt_root.left, &drv);
    assert!((phi_g - phi_d).abs() < 1e-12 * phi_g.abs().max(1.0));

    // Exact determinant oracle on 3e even m2=1 space.
    let dets_core = electron_determinants(&cs, &o, 2, 0, Some(0), u32::MAX);
    let dets_ea = electron_determinants(&cs, &o, 3, 1, Some(0), u32::MAX);
    let u_ea = build_ea_columns_full(&o, &dets_ea, &ea_sdt, 1);
    let u_c = core_sd_columns(&o, &sec_m1.sd.basis, &dets_core);
    let x_ops = make_op_ops(&cs, &o, &u_c, &dets_core, &dets_core, &x);
    let x_mat = apply_str_ops(&x_ops, &dets_ea, &dets_ea);
    let t_ea = build_t_mat_on_dets(&cs, &o, &ccsdt, &dets_core, &dets_ea);
    let mut hb_ea = matmul(
        &exp_t_mat(&t_ea, -1.0, 3),
        &matmul(&normal_hamiltonian(&cs, &o, &dets_ea), &exp_t_mat(&t_ea, 1.0, 3)),
    );
    for i in 0..dets_ea.len() {
        hb_ea[(i, i)] -= ccsdt.e_corr_core_au;
    }
    let l_det = mul_vec(&u_ea, &sdt_root.left);
    let r_det = mul_vec(&u_ea, &sdt_root.right);
    let mut q_xr = mul_vec(&x_mat, &r_det);
    for c in 0..ea_sdt.dimension() {
        let mut ov = 0.0;
        for r in 0..dets_ea.len() {
            ov += u_ea[(r, c)] * q_xr[r];
        }
        for r in 0..dets_ea.len() {
            q_xr[r] -= ov * u_ea[(r, c)];
        }
    }
    let phi_exact = inner(&l_det, &mul_vec(&hb_ea, &q_xr));
    let max_grad = grad.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    let max_drv = drv.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    let mom_sd = ea_sdt.ea_sd.relaxed_m1(&sd_root, &m1).unwrap();
    let mom_sdt = EaSdtMomentResponse::new(&ea_sdt, sdt_root, &sec_m1, &scalar_sd, vertices)
        .unwrap()
        .evaluate(&m1)
        .unwrap();
    eprintln!(
        "2e Li (Q_EA=0): max|grad|={max_grad:.3e} max|drv|={max_drv:.3e} |phi_exact|={:.3e} \
         fixed={:.12e} relaxed={:.12e} sd_relaxed={:.12e} diff_3p2h={:.3e}",
        phi_exact.abs(),
        mom_sdt.fixed,
        mom_sdt.relaxed,
        mom_sd.relaxed,
        (mom_sdt.relaxed - mom_sd.relaxed).abs()
    );
    assert!(max_grad < 1e-13, "2e Li max|grad|={max_grad:.3e}");
    assert!(max_drv < 1e-13, "2e Li max|drv|={max_drv:.3e}");
    assert!(phi_exact.abs() < 1e-13, "2e Li |phi_exact|={:.3e}", phi_exact.abs());
    assert!(
        (mom_sdt.relaxed - mom_sdt.fixed).abs() < 1e-13,
        "2e Li |relaxed - fixed|={:.3e}",
        (mom_sdt.relaxed - mom_sdt.fixed).abs()
    );
}

#[allow(clippy::too_many_arguments)]
fn check_sdt_derivative_and_ff(
    label: &str,
    keep_6e: bool,
    k_max: usize,
    max_p: usize,
    triples_core_nl: usize,
    do_deriv: bool,
    ff_m1: bool,
    ff_e2: bool,
) {
    check_sdt_derivative_and_ff_virt(
        label,
        keep_6e,
        k_max,
        max_p,
        triples_core_nl,
        None,
        do_deriv,
        ff_m1,
        ff_e2,
    );
}

#[allow(clippy::too_many_arguments)]
fn check_sdt_derivative_and_ff_virt(
    label: &str,
    keep_6e: bool,
    k_max: usize,
    max_p: usize,
    triples_core_nl: usize,
    virt_proj: Option<(Option<usize>, Option<usize>)>,
    do_deriv: bool,
    ff_m1: bool,
    ff_e2: bool,
) {
    let mut dcb = DcbConfig::coulomb_only(11, Some(23), 1);
    dcb.l_max = 1;
    dcb.n_spans = 14;
    dcb.r_max = 20.0;
    dcb.order_k = 6;
    dcb.n_gauss = 8;
    let mut df = DiracFockAtom::solve(dcb);
    assert!(df.scf_converged);
    if keep_6e {
        df.core_orbitals.retain(|o| (o.n == 2 && o.l == 0) || (o.n == 2 && o.kappa == -2));
    } else {
        df.core_orbitals.retain(|o| o.l == 0);
    }
    let n_virt_per_kappa = if virt_proj.is_some() {
        // Keep `s1/2 x 2, p1/2 x 1, p3/2 x 1` (`s2p1`) so both radial and angular projections
        // stay within small determinant spaces while exercising genuine `Q_3` complements.
        for kap in [1i32, -2] {
            let n_occ = df.n_core_by_kappa.get(&kap).copied().unwrap_or(0);
            if let Some(spec) = df.spectrum.get_mut(&kap) {
                spec.truncate(n_occ + 1);
            }
        }
        2
    } else {
        1
    };
    let lcc = LccsdConfig {
        l_max: 1,
        k_max,
        n_virt_per_kappa,
        core_min_energy_au: None,
        tol: 1e-13,
        max_iters: 180,
        kernel_rank_tol: 1e-13,
        ..Default::default()
    };
    let cs = CoulombSpace::build(&df, &lcc);
    let n_el = if keep_6e { 6u32 } else { 4u32 };
    let ccsdt = match virt_proj {
        Some((cap, max_l)) => {
            let ccsd = crate::dcb::all_order::solve_ccsd_core(&cs, &lcc);
            assert!(ccsd.is_converged());
            let active = ActiveTriplesSpace::with_virt_cap(&cs, triples_core_nl, cap, max_l);
            assert!(!active.is_full_virt, "{label}: expected genuinely projected virtual space");
            if triples_core_nl > 0 && keep_6e {
                assert!(!active.is_full_core, "{label}: expected genuinely projected core space");
            }
            solve_ccsdt_core_with_active(&cs, &ccsd, &lcc, active).unwrap()
        }
        None => solve_ccsdt_core(&cs, &lcc, triples_core_nl).unwrap(),
    };
    assert!(ccsdt.is_converged());
    let o = Oracle::new(&cs, &ccsdt.ccsd);
    let vertices = std::sync::Arc::new(crate::dcb::cc::ea::EaHRows::new(
        &crate::dcb::cc::hbar::RadialHBar::checked(&cs, &ccsdt.ccsd).unwrap(),
    ));
    let base_sec = SdtSector::new(&cs, &ccsdt, 0, 0).unwrap();
    let scalar_sd = crate::dcb::cc::sector_2p2h::Sector::new(&cs, &ccsdt.ccsd, 0, 0).unwrap();
    let dets_core_even = electron_determinants(&cs, &o, n_el, 0, Some(0), u32::MAX);
    let ea_kaps = [-1i32, 1, -2];
    let ea_hams: Vec<EaSdtHamiltonian<'_>> =
        ea_kaps.iter().map(|&kap| EaSdtHamiltonian::new(&ccsdt, &cs, kap).unwrap()).collect();
    let m1 = reduced_m1_matrix(&df, &cs, NuclearMagnetizationModel::Point);
    let e2 = reduced_e2_hfs_matrix(&df, &cs, NuclearQuadrupoleModel::Point);

    // 1. Exact determinant oracle for `SdtStateCoreDerivative::{gradient, apply_drive}` + duality
    //    across all 4 symmetries `(0,0), (1,0), (1,1), (2,0)` and all valid `(kap_w, kap_v)` pairs,
    //    plus `EaSdtTensor::apply` vs exact determinant `obar_ea0` for `M1 (kap=-1)` and `E2 (kap=-2)`.
    if do_deriv {
        let dets_core_odd = electron_determinants(&cs, &o, n_el, 0, Some(1), u32::MAX);
        let ea_dets: Vec<Vec<u32>> = ea_kaps
            .iter()
            .map(|&kap| {
                let par = (crate::dcb::bspline::l_from_kappa(kap) % 2) as u8;
                electron_determinants(&cs, &o, n_el + 1, 1, Some(par), u32::MAX)
            })
            .collect();
        let ea_cols: Vec<Mat<f64>> = ea_hams
            .iter()
            .zip(&ea_dets)
            .map(|(ea, dets)| build_ea_columns_full(&o, dets, ea, 1))
            .collect();
        let ea_exps: Vec<(Mat<f64>, Mat<f64>, Mat<f64>)> = ea_dets
            .iter()
            .map(|dets| {
                let h = normal_hamiltonian(&cs, &o, dets);
                let t = build_t_mat_on_dets(&cs, &o, &ccsdt, &dets_core_even, dets);
                let en = exp_t_mat(&t, -1.0, max_p + 1);
                let ep = exp_t_mat(&t, 1.0, max_p + 1);
                let mut hb = matmul(&en, &matmul(&h, &ep));
                for i in 0..dets.len() {
                    hb[(i, i)] -= ccsdt.e_corr_core_au;
                }
                (en, ep, hb)
            })
            .collect();

        // Check `EaSdtTensor::apply` against exact determinant `obar_ea0` for `M1` and `E2`.
        for (idx, kap, rank, reduced) in [(0usize, -1i32, 1usize, &m1), (2, -2, 2, &e2)] {
            let op = EaSdtTensor::new(
                &ea_hams[idx],
                &ea_hams[idx],
                &ea_hams[idx].core_t3_basis,
                &ea_hams[idx].t3,
                rank,
                reduced,
            )
            .unwrap();
            let dets = &ea_dets[idx];
            let (en, ep, _) = &ea_exps[idx];
            let terms_o = rank_tensor(&cs, &o, rank, reduced);
            let o_mat = bare_matrix(dets, dets, &terms_o, 0.0);
            let obar = matmul(en, &matmul(&o_mat, ep));
            let u = &ea_cols[idx];
            let jv = crate::dcb::bspline::j_from_kappa(kap);
            let we = (-1.0_f64).powi((jv - 0.5).round() as i32)
                * wigner3j(jv, rank as f64, jv, -0.5, 0.0, 0.5);
            let obar_ea = matmul_tr_a(u, &matmul(&obar, u));
            let n = ea_hams[idx].dimension();
            let rv: Vec<f64> = (0..n).map(|i| ((i * 29 + 7) % 71) as f64 / 71.0 - 0.5).collect();
            let got = op.apply(&rv);
            let want: Vec<f64> = mul_vec(&obar_ea, &rv).into_iter().map(|v| v / we).collect();
            let scale = want.iter().map(|v| v.abs()).fold(1.0_f64, f64::max);
            let max_err = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max);
            assert!(
                max_err < 1e-12 * scale,
                "{label} nl={triples_core_nl} EaSdtTensor kap={kap} K={rank} max_err={max_err:.3e}"
            );
        }

        for (k, par) in [(0usize, 0u8), (1, 0), (1, 1), (2, 0)] {
            let core_sec = if (k, par) == (0, 0) {
                SdtSector::new(&cs, &ccsdt, 0, 0).unwrap()
            } else {
                base_sec.with_symmetry(k, par).unwrap()
            };
            let nc = core_sec.dimension();
            let n_sd_c = core_sec.sd_dim();
            let dets_x = if par == 0 { &dets_core_even } else { &dets_core_odd };
            let u_sd_c = core_sd_columns(&o, &core_sec.sd.basis, dets_x);
            let u_3_c = core_t3_columns(&cs, &o, dets_x, &core_sec.t3_basis);
            let u_c = Mat::from_fn(dets_x.len(), nc, |r, c| {
                if c < n_sd_c {
                    u_sd_c[(r, c)]
                } else {
                    u_3_c[(r, c - n_sd_c)]
                }
            });
            let x: Vec<f64> = (0..nc).map(|i| ((i * 41 + 7) % 83) as f64 / 83.0 - 0.5).collect();
            let x_ops = make_op_ops(&cs, &o, &u_c, &dets_core_even, dets_x, &x);

            for (iw, &kw) in ea_kaps.iter().enumerate() {
                let par_w = (crate::dcb::bspline::l_from_kappa(kw) % 2) as u8;
                let nw = ea_hams[iw].dimension();
                let l_vec: Vec<f64> =
                    (0..nw).map(|i| ((i * 31 + 11) % 79) as f64 / 79.0 - 0.5).collect();
                let l_det = mul_vec(&ea_cols[iw], &l_vec);
                for (iv, &kv) in ea_kaps.iter().enumerate() {
                    let par_v = (crate::dcb::bspline::l_from_kappa(kv) % 2) as u8;
                    if (par_w ^ par_v) != par {
                        continue;
                    }
                    let jw = crate::dcb::bspline::j_from_kappa(kw);
                    let jv = crate::dcb::bspline::j_from_kappa(kv);
                    if (jw - jv).abs() > k as f64 || jw + jv < k as f64 {
                        continue;
                    }
                    let nv = ea_hams[iv].dimension();
                    let r_vec: Vec<f64> =
                        (0..nv).map(|i| ((i * 59 + 3) % 73) as f64 / 73.0 - 0.5).collect();
                    let deriv = SdtStateCoreDerivative::new(
                        &ea_hams[iw],
                        &core_sec,
                        &ea_hams[iv],
                        vertices.clone(),
                    );
                    let grad = deriv.gradient(&l_vec, &r_vec);
                    let drv = deriv.apply_drive(&x, &r_vec);
                    let phi_g: f64 = grad.iter().zip(&x).map(|(a, b)| a * b).sum();
                    let phi_d: f64 = l_vec.iter().zip(&drv).map(|(a, b)| a * b).sum();
                    let scale = phi_g.abs().max(phi_d.abs()).max(1.0);
                    assert!(
                        (phi_g - phi_d).abs() < 1e-12 * scale,
                        "{label} nl={triples_core_nl} ({k},{par}) ({kw},{kv}) duality err={:.3e}",
                        (phi_g - phi_d).abs()
                    );
                    if virt_proj.is_some() {
                        let ak = deriv.apply_ket(&l_vec, &x);
                        let phi_k: f64 = ak.iter().zip(&r_vec).map(|(a, b)| a * b).sum();
                        assert!(
                            (phi_k - phi_d).abs() < 1e-12 * scale,
                            "{label} nl={triples_core_nl} ({k},{par}) ({kw},{kv}) apply_ket err={:.3e}",
                            (phi_k - phi_d).abs()
                        );
                    }

                    // Exact Fock-space `Phi = <L_w | (Hbar - E_0) Q_EA (X R_v)>`.
                    let r_det = mul_vec(&ea_cols[iv], &r_vec);
                    let x_mat = apply_str_ops(&x_ops, &ea_dets[iw], &ea_dets[iv]);
                    let mut q_xr = mul_vec(&x_mat, &r_det);
                    let uw = &ea_cols[iw];
                    for c in 0..nw {
                        let mut ov = 0.0;
                        for r in 0..ea_dets[iw].len() {
                            ov += uw[(r, c)] * q_xr[r];
                        }
                        for r in 0..ea_dets[iw].len() {
                            q_xr[r] -= ov * uw[(r, c)];
                        }
                    }
                    let h_q_xr = mul_vec(&ea_exps[iw].2, &q_xr);
                    let phi_exact = inner(&l_det, &h_q_xr);
                    let err = (phi_d - phi_exact).abs();
                    assert!(
                        err < 1e-11 * scale,
                        "{label} nl={triples_core_nl} ({k},{par}) ({kw},{kv}) phi err={err:.3e} got={phi_d:.12e} exact={phi_exact:.12e}"
                    );
                }
            }
        }
    }

    if !ff_m1 && !ff_e2 {
        return;
    }

    // 2. Richardson central finite-difference check for `M1` (`kap=-1`) and/or `E2` (`kap=-2`)
    //    with frozen DF orbitals, plus `EaSdtCoreFieldResponse` agreement.
    let check_ff = |kap: i32,
                    rank: usize,
                    projection: i32,
                    reduced: &[f64],
                    ea_h: &EaSdtHamiltonian<'_>| {
        let sec = base_sec.with_symmetry(rank, 0).unwrap();
        let cf = EaSdtCoreFieldResponse::new(&scalar_sd, &sec, reduced).unwrap();
        let val = solve_ccsd_valence(&cs, &ccsdt.ccsd, cs.lowest_valence_idx(kap).unwrap(), &lcc);
        let sd_root = ea_h.ea_sd.root(&val).unwrap();
        let roots = ea_h.solve(1, 1e-13, &[sd_root]).unwrap();
        let root = &roots[0];
        let resp =
            EaSdtMomentResponse::new(ea_h, root, &sec, &scalar_sd, vertices.clone()).unwrap();
        let mom = resp.evaluate(reduced).unwrap();
        let (cf_fixed, cf_relaxed) =
            cf.evaluate_with_gradient(ea_h, root, reduced, &mom.gradient).unwrap();
        assert!((cf_fixed - mom.fixed).abs() < 1e-12);
        assert!((cf_relaxed - mom.relaxed).abs() < 1e-12);

        // Determinant finite-field with frozen DF orbitals and exact
        // `P_core = (K=0 ⊕ K=rank)(1p1h, 2p2h, active 3p3h)` + `P_EA = (1p, 2p1h, active 3p2h)`.
        let n_c0 = base_sec.dimension();
        let n_ck = sec.dimension();
        let n_c = n_c0 + n_ck;
        let u_sd0 = core_sd_columns(&o, &base_sec.sd.basis, &dets_core_even);
        let u_30 = core_t3_columns(&cs, &o, &dets_core_even, &base_sec.t3_basis);
        let u_sdk = core_sd_columns(&o, &sec.sd.basis, &dets_core_even);
        let u_3k = core_t3_columns(&cs, &o, &dets_core_even, &sec.t3_basis);
        let u0 = Mat::from_fn(dets_core_even.len(), n_c, |r, c| {
            if c < n_c0 {
                if c < base_sec.sd_dim() {
                    u_sd0[(r, c)]
                } else {
                    u_30[(r, c - base_sec.sd_dim())]
                }
            } else {
                let ck = c - n_c0;
                if ck < sec.sd_dim() {
                    u_sdk[(r, ck)]
                } else {
                    u_3k[(r, ck - sec.sd_dim())]
                }
            }
        });
        let par_ea = (crate::dcb::bspline::l_from_kappa(kap) % 2) as u8;
        let dets_ea = electron_determinants(&cs, &o, n_el + 1, projection, Some(par_ea), u32::MAX);
        let u_ea = build_ea_columns_full(&o, &dets_ea, ea_h, projection);
        let h_core0 = normal_hamiltonian(&cs, &o, &dets_core_even);
        let h_ea0 = normal_hamiltonian(&cs, &o, &dets_ea);
        let terms_o = rank_tensor(&cs, &o, rank, reduced);
        let o_core = bare_matrix(&dets_core_even, &dets_core_even, &terms_o, 0.0);
        let o_ea = bare_matrix(&dets_ea, &dets_ea, &terms_o, 0.0);
        let ref_row = dets_core_even.binary_search(&o.reference).unwrap();

        let mut t_vec0 = vec![0.0; n_c];
        let on_ref = apply(&o.cluster, &State::from([(o.reference, 1.0)]));
        let mut t_det0 = vec![0.0; dets_core_even.len()];
        let u3_only = core_t3_columns(&cs, &o, &dets_core_even, &ccsdt.t3_basis);
        let t3_det0 = mul_vec(&u3_only, &ccsdt.t3);
        for (r, &d) in dets_core_even.iter().enumerate() {
            let exc = (o.reference & !d).count_ones();
            t_det0[r] = if exc == 1 || exc == 2 {
                *on_ref.get(&d).unwrap_or(&0.0)
            } else if exc == 3 {
                t3_det0[r]
            } else {
                0.0
            };
        }
        for c in 0..n_c0 {
            let mut s = 0.0;
            for r in 0..dets_core_even.len() {
                s += u0[(r, c)] * t_det0[r];
            }
            t_vec0[c] = s;
        }

        let jv = crate::dcb::bspline::j_from_kappa(kap);
        let m = 0.5 * f64::from(projection);
        let we =
            (-1.0_f64).powi((jv - m).round() as i32) * wigner3j(jv, rank as f64, jv, -m, 0.0, m);

        let core_res_at = |h_c: &Mat<f64>, tv: &[f64]| -> (Vec<f64>, f64) {
            let ops = make_op_ops(&cs, &o, &u0, &dets_core_even, &dets_core_even, tv);
            let tm = apply_str_ops(&ops, &dets_core_even, &dets_core_even);
            let en = exp_t_mat(&tm, -1.0, max_p);
            let ep = exp_t_mat(&tm, 1.0, max_p);
            let col0: Vec<f64> = (0..dets_core_even.len()).map(|r| ep[(r, ref_row)]).collect();
            let hcol = mul_vec(h_c, &col0);
            let rcol = mul_vec(&en, &hcol);
            let e0 = rcol[ref_row];
            let mut res = vec![0.0; n_c];
            for c in 0..n_c {
                let mut s = 0.0;
                for r in 0..dets_core_even.len() {
                    s += u0[(r, c)] * rcol[r];
                }
                res[c] = s;
            }
            (res, e0)
        };

        let t_ff = std::time::Instant::now();
        // Verify fixed-amplitude determinant matrix element directly.
        let t_ea0 = apply_str_ops(
            &make_op_ops(&cs, &o, &u0, &dets_core_even, &dets_core_even, &t_vec0),
            &dets_ea,
            &dets_ea,
        );
        let obar_ea0 = matmul(
            &exp_t_mat(&t_ea0, -1.0, max_p + 1),
            &matmul(&o_ea, &exp_t_mat(&t_ea0, 1.0, max_p + 1)),
        );
        let fixed_det =
            inner(&mul_vec(&u_ea, &root.left), &mul_vec(&obar_ea0, &mul_vec(&u_ea, &root.right)))
                / we;
        let fixed_err = (fixed_det - mom.fixed).abs();
        assert!(
            fixed_err < 1e-11 * fixed_det.abs().max(1.0),
            "{label} nl={triples_core_nl} kap={kap} K={rank} fixed_err={fixed_err:.3e}"
        );

        // Precompute f = 0 core Jacobian and LU factor once for chord Newton.
        let (res0, _) = core_res_at(&h_core0, &t_vec0);
        let mut jac0 = Mat::zeros(n_c, n_c);
        let dh = 1e-7;
        for col in 0..n_c {
            let mut tp = t_vec0.clone();
            tp[col] += dh;
            let (rp, _) = core_res_at(&h_core0, &tp);
            for row in 0..n_c {
                jac0[(row, col)] = (rp[row] - res0[row]) / dh;
            }
        }
        let lu0 = crate::linalg::LuFactor::new(&jac0);

        let eval_ea_energy = |f: f64| -> f64 {
            let mut h_c = h_core0.clone();
            let mut h_e = h_ea0.clone();
            for c in 0..h_c.ncols() {
                for r in 0..h_c.nrows() {
                    h_c[(r, c)] += f * o_core[(r, c)];
                }
            }
            for c in 0..h_e.ncols() {
                for r in 0..h_e.nrows() {
                    h_e[(r, c)] += f * o_ea[(r, c)];
                }
            }
            let mut tv = t_vec0.clone();
            let mut e0 = 0.0;
            let mut rn = f64::INFINITY;
            for _ in 0..15 {
                let (res, ec) = core_res_at(&h_c, &tv);
                e0 = ec;
                rn = res.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
                if rn < 1e-13 {
                    break;
                }
                let rhs = colmat::Col::from_fn(n_c, |i| -res[i]);
                let step = lu0.solve_vec(&rhs).expect("singular core Jacobian");
                for i in 0..n_c {
                    tv[i] += step[i];
                }
            }
            assert!(rn < 1e-12, "{label} nl={triples_core_nl} f={f:.3e} chord Newton rn={rn:.3e}");
            let ops = make_op_ops(&cs, &o, &u0, &dets_core_even, &dets_core_even, &tv);
            let t_ea = apply_str_ops(&ops, &dets_ea, &dets_ea);
            let en = exp_t_mat(&t_ea, -1.0, max_p + 1);
            let ep = exp_t_mat(&t_ea, 1.0, max_p + 1);
            let hb_full = matmul(&en, &matmul(&h_e, &ep));
            let mut hb_ea = matmul_tr_a(&u_ea, &matmul(&hb_full, &u_ea));
            for i in 0..hb_ea.nrows() {
                hb_ea[(i, i)] -= e0;
            }
            let mut r = root.right.clone();
            let mut ev = root.energy;
            let mut eig_res = f64::INFINITY;
            for _ in 0..20 {
                let mut a = hb_ea.clone();
                for i in 0..a.nrows() {
                    a[(i, i)] -= ev;
                }
                let rhs = colmat::Col::from_fn(r.len(), |i| r[i]);
                let nxt: Vec<f64> =
                    crate::linalg::lu_solve_vec(&a, &rhs).unwrap().iter().copied().collect();
                let nrm = nxt.iter().map(|v| v * v).sum::<f64>().sqrt();
                r = nxt.iter().map(|v| v / nrm).collect();
                let hr = mul_vec(&hb_ea, &r);
                let new_ev = inner(&r, &hr);
                eig_res =
                    hr.iter().zip(&r).map(|(a, b)| (a - new_ev * b).powi(2)).sum::<f64>().sqrt();
                ev = new_ev;
                if eig_res < 1e-13 {
                    break;
                }
            }
            assert!(
                eig_res < 1e-13,
                "{label} nl={triples_core_nl} f={f:.3e} inverse iter eig_res={eig_res:.3e}"
            );
            ev
        };

        let de0 = (root.energy - eval_ea_energy(0.0)).abs();
        assert!(de0 < 1e-12, "{label} nl={triples_core_nl} dE0={de0:.3e}");
        let h_step = if rank == 2 { 1e-5_f64 } else { 2e-5_f64 };
        let cd = |s: f64| (eval_ea_energy(s) - eval_ea_energy(-s)) / (2.0 * s) / we;
        let d1 = cd(h_step);
        let d2 = cd(h_step / 2.0);
        let rich = (4.0 * d2 - d1) / 3.0;
        let err = (mom.relaxed - rich).abs();
        eprintln!(
            "{label} nl={triples_core_nl} kap={kap} K={rank}: fixed={:.12e} relaxed={:.12e} \
             rich={rich:.12e} err={err:.3e} fixed_err={fixed_err:.3e} ({:.2}s)",
            mom.fixed,
            mom.relaxed,
            t_ff.elapsed().as_secs_f64()
        );
        assert!(
            err < 1e-9 * rich.abs().max(1.0),
            "{label} nl={triples_core_nl} FF kap={kap} K={rank}: got={:.12e} rich={rich:.12e} err={err:.3e}",
            mom.relaxed
        );
    };

    if ff_m1 {
        check_ff(-1, 1, 1, &m1, &ea_hams[0]);
    }
    if ff_e2 {
        check_ff(-2, 2, 3, &e2, &ea_hams[2]);
    }
}

#[test]
fn test_sdt_moment_response_matches_richardson_ff_4e_na() {
    check_sdt_derivative_and_ff("4e_Na", false, 2, 4, 0, true, true, true);
}

#[test]
fn test_sdt_derivative_oracle_6e_na_nl1() {
    check_sdt_derivative_and_ff("6e_Na", true, 3, 6, 1, true, false, false);
}

#[test]
fn test_sdt_moment_ff_6e_na_nl1_m1() {
    check_sdt_derivative_and_ff("6e_Na", true, 3, 6, 1, false, true, false);
}

#[test]
fn test_sdt_moment_ff_6e_na_nl1_e2() {
    check_sdt_derivative_and_ff("6e_Na", true, 3, 6, 1, false, false, true);
}

/// Gate 5B Test 5: Exact on-shell Floquet oracle for `E1`, `M1`, and `E2` transitions in both
/// directions (`v -> w` and `w -> v`) on `4e_Na`.
#[test]
fn test_sdt_transition_response_matches_floquet_oracle() {
    let mut dcb = DcbConfig::coulomb_only(11, Some(23), 1);
    dcb.l_max = 1;
    dcb.n_spans = 14;
    dcb.r_max = 20.0;
    dcb.order_k = 6;
    dcb.n_gauss = 8;
    let mut df = DiracFockAtom::solve(dcb);
    assert!(df.scf_converged);
    df.core_orbitals.retain(|o| o.l == 0);
    let lcc = LccsdConfig {
        l_max: 1,
        k_max: 2,
        n_virt_per_kappa: 1,
        core_min_energy_au: None,
        tol: 1e-13,
        max_iters: 180,
        kernel_rank_tol: 1e-13,
        ..Default::default()
    };
    let cs = CoulombSpace::build(&df, &lcc);
    let ccsdt = solve_ccsdt_core(&cs, &lcc, 0).unwrap();
    assert!(ccsdt.is_converged());
    let o = Oracle::new(&cs, &ccsdt.ccsd);
    let hbar_sd = crate::dcb::cc::hbar::RadialHBar::checked(&cs, &ccsdt.ccsd).unwrap();
    let vertices = std::sync::Arc::new(crate::dcb::cc::ea::EaHRows::new(&hbar_sd));
    let scalar_sd = crate::dcb::cc::sector_2p2h::Sector::new(&cs, &ccsdt.ccsd, 0, 0).unwrap();
    let base_sec = SdtSector::new(&cs, &ccsdt, 0, 0).unwrap();

    let ea_s = EaSdtHamiltonian::new(&ccsdt, &cs, -1).unwrap();
    let ea_p1 = EaSdtHamiltonian::new(&ccsdt, &cs, 1).unwrap();
    let ea_p3 = EaSdtHamiltonian::new(&ccsdt, &cs, -2).unwrap();
    let root_of = |ea: &EaSdtHamiltonian<'_>, kap: i32| {
        let v = solve_ccsd_valence(&cs, &ccsdt.ccsd, cs.lowest_valence_idx(kap).unwrap(), &lcc);
        let sd = ea.ea_sd.root(&v).unwrap();
        ea.solve(1, 1e-13, &[sd]).unwrap().pop().unwrap()
    };
    let r_s = root_of(&ea_s, -1);
    let r_p1 = root_of(&ea_p1, 1);
    let r_p3 = root_of(&ea_p3, -2);

    let dets_core_even = electron_determinants(&cs, &o, 4, 0, Some(0), u32::MAX);
    let dets_core_odd = electron_determinants(&cs, &o, 4, 0, Some(1), u32::MAX);
    let dets_even = electron_determinants(&cs, &o, 5, 1, Some(0), u32::MAX);
    let dets_odd = electron_determinants(&cs, &o, 5, 1, Some(1), u32::MAX);
    let t_even = build_t_mat_on_dets(&cs, &o, &ccsdt, &dets_core_even, &dets_even);
    let t_odd = build_t_mat_on_dets(&cs, &o, &ccsdt, &dets_core_even, &dets_odd);
    let en_e = exp_t_mat(&t_even, -1.0, 5);
    let ep_e = exp_t_mat(&t_even, 1.0, 5);
    let en_o = exp_t_mat(&t_odd, -1.0, 5);
    let ep_o = exp_t_mat(&t_odd, 1.0, 5);
    let hbar_e = matmul(&en_e, &matmul(&normal_hamiltonian(&cs, &o, &dets_even), &ep_e));
    let hbar_o = matmul(&en_o, &matmul(&normal_hamiltonian(&cs, &o, &dets_odd), &ep_o));
    let u_s = build_ea_columns_full(&o, &dets_even, &ea_s, 1);
    let u_p1 = build_ea_columns_full(&o, &dets_odd, &ea_p1, 1);
    let u_p3 = build_ea_columns_full(&o, &dets_odd, &ea_p3, 1);

    let m1 = reduced_m1_matrix(&df, &cs, NuclearMagnetizationModel::Point);
    let e2 = reduced_e2_hfs_matrix(&df, &cs, NuclearQuadrupoleModel::Point);

    let cases: [(
        &str,
        usize,
        u8,
        &[f64],
        &EaSdtHamiltonian<'_>,
        &crate::dcb::cc::sdt::EaSdtRoot,
        &Mat<f64>,
        &[u32],
        &Mat<f64>,
        &Mat<f64>,
        &Mat<f64>,
        &EaSdtHamiltonian<'_>,
        &crate::dcb::cc::sdt::EaSdtRoot,
        &Mat<f64>,
        &[u32],
        &Mat<f64>,
        &Mat<f64>,
        &Mat<f64>,
    ); 6] = [
        (
            "E1 s->p1", 1, 1, &cs.z_e1, &ea_p1, &r_p1, &u_p1, &dets_odd, &hbar_o, &en_o, &ep_o,
            &ea_s, &r_s, &u_s, &dets_even, &hbar_e, &en_e, &ep_e,
        ),
        (
            "E1 p1->s", 1, 1, &cs.z_e1, &ea_s, &r_s, &u_s, &dets_even, &hbar_e, &en_e, &ep_e,
            &ea_p1, &r_p1, &u_p1, &dets_odd, &hbar_o, &en_o, &ep_o,
        ),
        (
            "M1 p1->p3",
            1,
            0,
            &m1,
            &ea_p3,
            &r_p3,
            &u_p3,
            &dets_odd,
            &hbar_o,
            &en_o,
            &ep_o,
            &ea_p1,
            &r_p1,
            &u_p1,
            &dets_odd,
            &hbar_o,
            &en_o,
            &ep_o,
        ),
        (
            "M1 p3->p1",
            1,
            0,
            &m1,
            &ea_p1,
            &r_p1,
            &u_p1,
            &dets_odd,
            &hbar_o,
            &en_o,
            &ep_o,
            &ea_p3,
            &r_p3,
            &u_p3,
            &dets_odd,
            &hbar_o,
            &en_o,
            &ep_o,
        ),
        (
            "E2 p1->p3",
            2,
            0,
            &e2,
            &ea_p3,
            &r_p3,
            &u_p3,
            &dets_odd,
            &hbar_o,
            &en_o,
            &ep_o,
            &ea_p1,
            &r_p1,
            &u_p1,
            &dets_odd,
            &hbar_o,
            &en_o,
            &ep_o,
        ),
        (
            "E2 p3->p1",
            2,
            0,
            &e2,
            &ea_p1,
            &r_p1,
            &u_p1,
            &dets_odd,
            &hbar_o,
            &en_o,
            &ep_o,
            &ea_p3,
            &r_p3,
            &u_p3,
            &dets_odd,
            &hbar_o,
            &en_o,
            &ep_o,
        ),
    ];

    for (name, rank, par, reduced, bra, w, uw, dw, hw, enw, _epw, ket, v, uv, dv, hv, _env, epv) in
        cases
    {
        let sec = base_sec.with_symmetry(rank, par).unwrap();
        let tr = EaSdtTransitionResponse::new(&scalar_sd, &sec, reduced, vertices.clone());
        let corr = tr.correction(bra, w, ket, v).unwrap();
        let op = EaSdtTensor::new(bra, ket, &bra.core_t3_basis, &bra.t3, rank, reduced).unwrap();
        let fixed = op.moment(&w.left, &v.right);
        let got = fixed + corr;

        // Exact Floquet vertex on the determinant space:
        // `(A - omega I) X = -Obar |0>`, `val = <L_w | Obar + [Hbar, X] - omega X | R_v> / factor`.
        let omega = w.energy - v.energy;
        let drive = core_drive_sdt(&scalar_sd, &sec, reduced);
        let rhs: Vec<f64> = drive.iter().map(|z| -z).collect();
        let x_sol = sec.shifted_solve(&rhs, omega, false).unwrap();
        let dets_x = if par == 0 { &dets_core_even } else { &dets_core_odd };
        let u_sd_c = core_sd_columns(&o, &sec.sd.basis, dets_x);
        let u_3_c = core_t3_columns(&cs, &o, dets_x, &sec.t3_basis);
        let n_sd_c = sec.sd_dim();
        let u_c = Mat::from_fn(dets_x.len(), sec.dimension(), |r, c| {
            if c < n_sd_c {
                u_sd_c[(r, c)]
            } else {
                u_3_c[(r, c - n_sd_c)]
            }
        });
        let x_ops = make_op_ops(&cs, &o, &u_c, &dets_core_even, dets_x, &x_sol);
        let x_mat = apply_str_ops(&x_ops, dw, dv);

        let terms = rank_tensor(&cs, &o, rank, reduced);
        let o_bare = bare_matrix(dw, dv, &terms, 0.0);
        let obar = matmul(enw, &matmul(&o_bare, epv));
        let l_det = mul_vec(uw, &w.left);
        let r_det = mul_vec(uv, &v.right);
        let xr = mul_vec(&x_mat, &r_det);
        let hxr = mul_vec(hw, &xr);
        let xhr = mul_vec(&x_mat, &mul_vec(hv, &r_det));
        let or = mul_vec(&obar, &r_det);
        let jw = crate::dcb::bspline::j_from_kappa(bra.ea_sd.kappa);
        let jv = crate::dcb::bspline::j_from_kappa(ket.ea_sd.kappa);
        let we = (-1.0_f64).powi((jw - 0.5).round() as i32)
            * wigner3j(jw, rank as f64, jv, -0.5, 0.0, 0.5);
        let mut num = 0.0;
        for i in 0..dw.len() {
            num += l_det[i] * (or[i] + hxr[i] - xhr[i] - omega * xr[i]);
        }
        let want = num / we;
        let err = (got - want).abs();
        assert!(
            err < 1e-10 * want.abs().max(1.0),
            "Floquet {name}: got={got:.12e} want={want:.12e} err={err:.3e}"
        );
    }
}

/// Gate 5C-1 Test 1: 3-way duality for `SdtStateCoreDerivative::{apply_drive, gradient, apply_ket}`
/// on `6e_Na` with `triples_core_nl = 0` (full core) and `triples_core_nl = 1` (partial core).
#[test]
fn test_sdt_state_core_derivative_apply_ket_duality() {
    for triples_core_nl in [0usize, 1] {
        let mut dcb = DcbConfig::coulomb_only(11, Some(23), 1);
        dcb.l_max = 1;
        dcb.n_spans = 14;
        dcb.r_max = 20.0;
        dcb.order_k = 6;
        dcb.n_gauss = 8;
        let mut df = DiracFockAtom::solve(dcb);
        assert!(df.scf_converged);
        df.core_orbitals.retain(|o| (o.n == 2 && o.l == 0) || (o.n == 2 && o.kappa == -2));
        let lcc = LccsdConfig {
            l_max: 1,
            k_max: 3,
            n_virt_per_kappa: 1,
            core_min_energy_au: None,
            tol: 1e-13,
            max_iters: 180,
            kernel_rank_tol: 1e-13,
            ..Default::default()
        };
        let cs = CoulombSpace::build(&df, &lcc);
        let ccsdt = solve_ccsdt_core(&cs, &lcc, triples_core_nl).unwrap();
        assert!(ccsdt.is_converged());
        let vertices = std::sync::Arc::new(crate::dcb::cc::ea::EaHRows::new(
            &crate::dcb::cc::hbar::RadialHBar::checked(&cs, &ccsdt.ccsd).unwrap(),
        ));
        let base_sec = SdtSector::new(&cs, &ccsdt, 0, 0).unwrap();
        let ea_s = EaSdtHamiltonian::new(&ccsdt, &cs, -1).unwrap();
        let ea_p1 = EaSdtHamiltonian::new(&ccsdt, &cs, 1).unwrap();
        let ea_p3 = EaSdtHamiltonian::new(&ccsdt, &cs, -2).unwrap();

        for (k, par) in [(0usize, 0u8), (1, 1)] {
            let sec = if (k, par) == (0, 0) {
                SdtSector::new(&cs, &ccsdt, 0, 0).unwrap()
            } else {
                base_sec.with_symmetry(k, par).unwrap()
            };
            let nc = sec.dimension();
            let x: Vec<f64> = (0..nc).map(|i| ((i * 41 + 7) % 83) as f64 / 83.0 - 0.5).collect();
            let pairs: Vec<(&str, &EaSdtHamiltonian<'_>, &EaSdtHamiltonian<'_>)> = if par == 0 {
                vec![("s->s", &ea_s, &ea_s)]
            } else {
                vec![("s->p1", &ea_s, &ea_p1), ("s->p3", &ea_s, &ea_p3), ("p3->s", &ea_p3, &ea_s)]
            };
            for (tag, bra, ket) in pairs {
                let nw = bra.dimension();
                let nv = ket.dimension();
                let l_vec: Vec<f64> =
                    (0..nw).map(|i| ((i * 31 + 11) % 79) as f64 / 79.0 - 0.5).collect();
                let r_vec: Vec<f64> =
                    (0..nv).map(|i| ((i * 59 + 3) % 73) as f64 / 73.0 - 0.5).collect();
                let deriv = SdtStateCoreDerivative::new(bra, &sec, ket, vertices.clone());
                let drv = deriv.apply_drive(&x, &r_vec);
                let grad = deriv.gradient(&l_vec, &r_vec);
                let ket_adj = deriv.apply_ket(&l_vec, &x);
                let phi_d = inner(&l_vec, &drv);
                let phi_g = inner(&grad, &x);
                let phi_k = inner(&ket_adj, &r_vec);
                let scale = phi_d.abs().max(phi_g.abs()).max(phi_k.abs()).max(1.0);
                assert!(
                    (phi_d - phi_g).abs() < 1e-13 * scale
                        && (phi_d - phi_k).abs() < 1e-13 * scale,
                    "nl={triples_core_nl} ({k},{par}) {tag}: phi_d={phi_d:.14e} phi_g={phi_g:.14e} phi_k={phi_k:.14e}"
                );
            }
        }
    }
}

fn check_sdt_electric_determinant_oracle(
    label: &str,
    keep_6e: bool,
    k_max: usize,
    max_p: usize,
    triples_core_nl: usize,
    tol: f64,
) {
    check_sdt_electric_determinant_oracle_virt(
        label,
        keep_6e,
        k_max,
        max_p,
        triples_core_nl,
        None,
        tol,
    );
}

fn check_sdt_electric_determinant_oracle_virt(
    label: &str,
    keep_6e: bool,
    k_max: usize,
    max_p: usize,
    triples_core_nl: usize,
    virt_proj: Option<(Option<usize>, Option<usize>)>,
    tol: f64,
) {
    let mut dcb = DcbConfig::coulomb_only(11, Some(23), 1);
    dcb.l_max = 1;
    dcb.n_spans = 14;
    dcb.r_max = 20.0;
    dcb.order_k = 6;
    dcb.n_gauss = 8;
    let mut df = DiracFockAtom::solve(dcb);
    assert!(df.scf_converged);
    if keep_6e {
        df.core_orbitals.retain(|o| (o.n == 2 && o.l == 0) || (o.n == 2 && o.kappa == -2));
    } else {
        df.core_orbitals.retain(|o| o.l == 0);
    }
    let n_virt_per_kappa = if virt_proj.is_some() {
        for kap in [1i32, -2] {
            let n_occ = df.n_core_by_kappa.get(&kap).copied().unwrap_or(0);
            if let Some(spec) = df.spectrum.get_mut(&kap) {
                spec.truncate(n_occ + 1);
            }
        }
        2
    } else {
        1
    };
    let lcc = LccsdConfig {
        l_max: 1,
        k_max,
        n_virt_per_kappa,
        core_min_energy_au: None,
        tol: 1e-13,
        max_iters: 180,
        kernel_rank_tol: 1e-13,
        ..Default::default()
    };
    let cs = CoulombSpace::build(&df, &lcc);
    let n_el = if keep_6e { 6u32 } else { 4u32 };
    let ccsdt = match virt_proj {
        Some((cap, max_l)) => {
            let ccsd = crate::dcb::all_order::solve_ccsd_core(&cs, &lcc);
            assert!(ccsd.is_converged());
            let active = ActiveTriplesSpace::with_virt_cap(&cs, triples_core_nl, cap, max_l);
            assert!(!active.is_full_virt, "{label}: expected genuinely projected virtual space");
            solve_ccsdt_core_with_active(&cs, &ccsd, &lcc, active).unwrap()
        }
        None => solve_ccsdt_core(&cs, &lcc, triples_core_nl).unwrap(),
    };
    assert!(ccsdt.is_converged());
    let o = Oracle::new(&cs, &ccsdt.ccsd);

    let even = SdtSector::new(&cs, &ccsdt, 0, 0).unwrap();
    let odd = even.with_symmetry(1, 1).unwrap();
    let vertices = std::sync::Arc::new(crate::dcb::cc::ea::EaHRows::new(
        &crate::dcb::cc::hbar::RadialHBar::checked(&cs, &ccsdt.ccsd).unwrap(),
    ));

    let dets_core_even = electron_determinants(&cs, &o, n_el, 0, Some(0), u32::MAX);
    let dets_core_odd = electron_determinants(&cs, &o, n_el, 0, Some(1), u32::MAX);
    let ref_row = dets_core_even.binary_search(&o.reference).unwrap();

    let u_even = {
        let u_sd = core_sd_columns(&o, &even.sd.basis, &dets_core_even);
        let u_3 = core_t3_columns(&cs, &o, &dets_core_even, &even.t3_basis);
        let n_sd = even.sd_dim();
        Mat::from_fn(dets_core_even.len(), even.dimension(), |r, c| {
            if c < n_sd {
                u_sd[(r, c)]
            } else {
                u_3[(r, c - n_sd)]
            }
        })
    };
    let u_odd = {
        let u_sd = core_sd_columns(&o, &odd.sd.basis, &dets_core_odd);
        let u_3 = core_t3_columns(&cs, &o, &dets_core_odd, &odd.t3_basis);
        let n_sd = odd.sd_dim();
        Mat::from_fn(dets_core_odd.len(), odd.dimension(), |r, c| {
            if c < n_sd {
                u_sd[(r, c)]
            } else {
                u_3[(r, c - n_sd)]
            }
        })
    };

    // Core similarity-transformed operators on full determinant space.
    let h_ce = normal_hamiltonian(&cs, &o, &dets_core_even);
    let h_co = normal_hamiltonian(&cs, &o, &dets_core_odd);
    let t_ce = build_t_mat_on_dets(&cs, &o, &ccsdt, &dets_core_even, &dets_core_even);
    let t_co = build_t_mat_on_dets(&cs, &o, &ccsdt, &dets_core_even, &dets_core_odd);
    let en_ce = exp_t_mat(&t_ce, -1.0, max_p);
    let ep_ce = exp_t_mat(&t_ce, 1.0, max_p);
    let en_co = exp_t_mat(&t_co, -1.0, max_p);
    let ep_co = exp_t_mat(&t_co, 1.0, max_p);
    let hbar_ce = matmul(&en_ce, &matmul(&h_ce, &ep_ce));
    let hbar_co = matmul(&en_co, &matmul(&h_co, &ep_co));
    let e0 = hbar_ce[(ref_row, ref_row)];

    let terms_d = rank_tensor(&cs, &o, 1, &cs.z_e1);
    let o_ce_co = bare_matrix(&dets_core_even, &dets_core_odd, &terms_d, 0.0);
    let o_co_ce = bare_matrix(&dets_core_odd, &dets_core_even, &terms_d, 0.0);
    let obar_eo = matmul(&en_ce, &matmul(&o_ce_co, &ep_co));
    let obar_oe = matmul(&en_co, &matmul(&o_co_ce, &ep_ce));

    // Exact core Jacobian A_even and A_odd via `SdtSector::apply` (verified against determinants in Gate 5A).
    let n_ce = even.dimension();
    let n_co = odd.dimension();
    let mut a_even = Mat::zeros(n_ce, n_ce);
    for c in 0..n_ce {
        let mut e = vec![0.0; n_ce];
        e[c] = 1.0;
        let y = even.apply(&e);
        for r in 0..n_ce {
            a_even[(r, c)] = y[r];
        }
    }
    let mut a_odd = Mat::zeros(n_co, n_co);
    for c in 0..n_co {
        let mut e = vec![0.0; n_co];
        e[c] = 1.0;
        let y = odd.apply(&e);
        for r in 0..n_co {
            a_odd[(r, c)] = y[r];
        }
    }

    // Core Lambda_0 and dipole drive d_core directly from determinant matrices.
    let mut l0_rhs = colmat::Col::zeros(n_ce);
    for r in 0..n_ce {
        let mut s = 0.0;
        for i in 0..dets_core_even.len() {
            s += u_even[(i, r)] * hbar_ce[(ref_row, i)];
        }
        l0_rhs[r] = -s;
    }
    let a_even_t = Mat::from_fn(n_ce, n_ce, |r, c| a_even[(c, r)]);
    let lambda0: Vec<f64> =
        crate::linalg::lu_solve_vec(&a_even_t, &l0_rhs).unwrap().iter().copied().collect();
    let d_core: Vec<f64> = (0..n_co)
        .map(|r| {
            let mut s = 0.0;
            for i in 0..dets_core_odd.len() {
                s += u_odd[(i, r)] * obar_oe[(i, ref_row)];
            }
            s
        })
        .collect();

    // `core_even_left` = `<0| (1 + Lambda_0^T U_even^T)` as a row vector on `dets_core_even`.
    let l0_det = mul_vec(&u_even, &lambda0);
    let mut bra_c0 = l0_det.clone();
    bra_c0[ref_row] += 1.0;

    // Precompute `X_k` operator strings for each basis index of `odd`.
    let mut odd_ops = Vec::with_capacity(n_co);
    for c in 0..n_co {
        let mut e = vec![0.0; n_co];
        e[c] = 1.0;
        odd_ops.push(make_op_ops(&cs, &o, &u_odd, &dets_core_even, &dets_core_odd, &e));
    }

    let make_x_on = |x: &[f64], d_bra: &[u32], d_ket: &[u32]| -> Mat<f64> {
        let mut out = Mat::zeros(d_bra.len(), d_ket.len());
        for (c, &xc) in x.iter().enumerate() {
            if xc.abs() < 1e-18 {
                continue;
            }
            let m = apply_str_ops(&odd_ops[c], d_bra, d_ket);
            for col in 0..d_ket.len() {
                for row in 0..d_bra.len() {
                    out[(row, col)] += xc * m[(row, col)];
                }
            }
        }
        out
    };

    // Even- and odd-sector EA Hamiltonians available in `l_max = 1` (including `d3/2, d5/2`,
    // whose `2p1h` and `3p2h` manifolds couple via `E1` to `2P3/2` even with zero `d` virtuals).
    let even_kaps = [-1i32, 2, -3];
    let odd_kaps = [1i32, -2];
    let ea_even_hams: Vec<EaSdtHamiltonian<'_>> =
        even_kaps.iter().map(|&kap| EaSdtHamiltonian::new(&ccsdt, &cs, kap).unwrap()).collect();
    let ea_odd_hams: Vec<EaSdtHamiltonian<'_>> =
        odd_kaps.iter().map(|&kap| EaSdtHamiltonian::new(&ccsdt, &cs, kap).unwrap()).collect();

    for kap_v in [-1i32, -2] {
        let ea_v = EaSdtHamiltonian::new(&ccsdt, &cs, kap_v).unwrap();
        let val = solve_ccsd_valence(&cs, &ccsdt.ccsd, cs.lowest_valence_idx(kap_v).unwrap(), &lcc);
        let sd_root = ea_v.ea_sd.root(&val).unwrap();
        let root = ea_v.solve(1, 1e-13, std::slice::from_ref(&sd_root)).unwrap().pop().unwrap();
        let elec = EaSdtElectric::with_sectors(
            &ea_v,
            &root,
            &ccsdt.active,
            even.with_symmetry(0, 0).unwrap(),
            even.with_symmetry(1, 1).unwrap(),
            vertices.clone(),
        )
        .unwrap();

        let par_v = (crate::dcb::bspline::l_from_kappa(kap_v) % 2) as u8;
        let par_w = 1 - par_v;
        let m2_list: &[i32] = if kap_v == -1 { &[1] } else { &[1, 3] };

        // Prebuild determinant spaces & matrices for each projection `m2`.
        let (opp_kaps, opp_hams): (&[i32], &[EaSdtHamiltonian<'_>]) =
            if par_w == 0 { (&even_kaps, &ea_even_hams) } else { (&odd_kaps, &ea_odd_hams) };
        let mut proj_data = Vec::new();
        for &m2 in m2_list {
            let dets_v = electron_determinants(&cs, &o, n_el + 1, m2, Some(par_v), u32::MAX);
            let dets_w = electron_determinants(&cs, &o, n_el + 1, m2, Some(par_w), u32::MAX);
            let u_v = build_ea_columns_full(&o, &dets_v, &ea_v, m2);
            // Collect all opposite-parity EA channels with `2*j_w >= m2`.
            let mut w_blocks = Vec::new();
            let mut nw_tot = 0usize;
            for (iw, &kw) in opp_kaps.iter().enumerate() {
                let two_jw = 2 * kw.abs() - 1;
                if two_jw >= m2 {
                    let uw = build_ea_columns_full(&o, &dets_w, &opp_hams[iw], m2);
                    nw_tot += uw.ncols();
                    w_blocks.push(uw);
                }
            }
            let mut u_w = Mat::zeros(dets_w.len(), nw_tot);
            let mut off = 0usize;
            for uw in &w_blocks {
                for c in 0..uw.ncols() {
                    for r in 0..dets_w.len() {
                        u_w[(r, off + c)] = uw[(r, c)];
                    }
                }
                off += uw.ncols();
            }

            let t_v = build_t_mat_on_dets(&cs, &o, &ccsdt, &dets_core_even, &dets_v);
            let t_w = build_t_mat_on_dets(&cs, &o, &ccsdt, &dets_core_even, &dets_w);
            let en_v = exp_t_mat(&t_v, -1.0, max_p + 1);
            let ep_v = exp_t_mat(&t_v, 1.0, max_p + 1);
            let en_w = exp_t_mat(&t_w, -1.0, max_p + 1);
            let ep_w = exp_t_mat(&t_w, 1.0, max_p + 1);
            let h_v = normal_hamiltonian(&cs, &o, &dets_v);
            let h_w = normal_hamiltonian(&cs, &o, &dets_w);
            let mut hbar_v = matmul(&en_v, &matmul(&h_v, &ep_v));
            let mut hbar_w = matmul(&en_w, &matmul(&h_w, &ep_w));
            for i in 0..dets_v.len() {
                hbar_v[(i, i)] -= e0;
            }
            for i in 0..dets_w.len() {
                hbar_w[(i, i)] -= e0;
            }
            let hbar_w_sub = matmul_tr_a(&u_w, &matmul(&hbar_w, &u_w));
            let o_wv = bare_matrix(&dets_w, &dets_v, &terms_d, 0.0);
            let o_vw = bare_matrix(&dets_v, &dets_w, &terms_d, 0.0);
            let obar_wv = matmul(&en_w, &matmul(&o_wv, &ep_v));
            let obar_vw = matmul(&en_v, &matmul(&o_vw, &ep_w));

            let l_det = mul_vec(&u_v, &root.left);
            let r_det = mul_vec(&u_v, &root.right);

            // Exact `g_even` and `Z_adj` on `dets_core_even` for this projection `m2`.
            let mut g_ev = colmat::Col::zeros(n_ce);
            for c in 0..n_ce {
                let mut e = vec![0.0; n_ce];
                e[c] = 1.0;
                let ops = make_op_ops(&cs, &o, &u_even, &dets_core_even, &dets_core_even, &e);
                let x_vv = apply_str_ops(&ops, &dets_v, &dets_v);
                // `g_c = <L_0 | [Hbar_v, X_c] | R_0>` (connected, no `-E_0` contribution).
                let hxr = mul_vec(&hbar_v, &mul_vec(&x_vv, &r_det));
                let xhr = mul_vec(&x_vv, &mul_vec(&hbar_v, &r_det));
                let mut s = 0.0;
                for i in 0..dets_v.len() {
                    s += l_det[i] * (hxr[i] - xhr[i]);
                }
                g_ev[c] = -s;
            }
            let z_adj: Vec<f64> =
                crate::linalg::lu_solve_vec(&a_even_t, &g_ev).unwrap().iter().copied().collect();
            let z_det = mul_vec(&u_even, &z_adj);

            proj_data.push((
                dets_v, dets_w, u_w, hbar_v, hbar_w, hbar_w_sub, obar_wv, obar_vw, l_det, r_det,
                z_det,
            ));
        }

        for omega in [0.0_f64, 0.07] {
            let got = elec.polarizability(omega).unwrap();

            // Solve core linear response `(A_odd ∓ omega) X^(±) = -d_core`.
            let solve_x = |w: f64| -> Vec<f64> {
                let mut m = a_odd.clone();
                for i in 0..n_co {
                    m[(i, i)] -= w;
                }
                let rhs = colmat::Col::from_fn(n_co, |i| -d_core[i]);
                crate::linalg::lu_solve_vec(&m, &rhs).unwrap().iter().copied().collect()
            };
            let xp = solve_x(omega);
            let xm = if omega == 0.0 { xp.clone() } else { solve_x(-omega) };
            let xs: Vec<f64> = xp.iter().zip(&xm).map(|(a, b)| a + b).collect();

            // Exact core second-order terms on `dets_core_even`.
            let xp_eo = make_x_on(&xp, &dets_core_even, &dets_core_odd);
            let xm_eo = make_x_on(&xm, &dets_core_even, &dets_core_odd);
            let xs_eo = make_x_on(&xs, &dets_core_even, &dets_core_odd);
            let xp_oe = make_x_on(&xp, &dets_core_odd, &dets_core_even);
            let xm_oe = make_x_on(&xm, &dets_core_odd, &dets_core_even);
            let xs_oe = make_x_on(&xs, &dets_core_odd, &dets_core_even);
            // `[Obar, X_sum] |0>` = `Obar_eo X_sum_oe |0> - X_sum_eo Obar_oe |0>`.
            let o_xs_col: Vec<f64> = (0..dets_core_even.len())
                .map(|r| {
                    let mut s = 0.0;
                    for k in 0..dets_core_odd.len() {
                        s += obar_eo[(r, k)] * xs_oe[(k, ref_row)]
                            - xs_eo[(r, k)] * obar_oe[(k, ref_row)];
                    }
                    s
                })
                .collect();
            // `[[Hbar, X^+], X^-] |0>` = `Hbar_ce X^+_eo X^-_oe |0> - X^+_eo Hbar_co X^-_oe |0>
            //                          - X^-_eo Hbar_co X^+_oe |0> + X^+_eo X^-_oe Hbar_ce |0>`.
            let xpm_col = mul_vec(
                &xp_eo,
                &(0..dets_core_odd.len()).map(|k| xm_oe[(k, ref_row)]).collect::<Vec<_>>(),
            );
            let hx_m = mul_vec(
                &hbar_co,
                &(0..dets_core_odd.len()).map(|k| xm_oe[(k, ref_row)]).collect::<Vec<_>>(),
            );
            let hx_p = mul_vec(
                &hbar_co,
                &(0..dets_core_odd.len()).map(|k| xp_oe[(k, ref_row)]).collect::<Vec<_>>(),
            );
            let h_ref: Vec<f64> =
                (0..dets_core_even.len()).map(|r| hbar_ce[(r, ref_row)]).collect();
            let xp_h = mul_vec(&xp_eo, &mul_vec(&xm_oe, &h_ref));
            let hh_col: Vec<f64> = {
                let t1 = mul_vec(&hbar_ce, &xpm_col);
                let t2 = mul_vec(&xp_eo, &hx_m);
                let t3 = mul_vec(&xm_eo, &hx_p);
                (0..dets_core_even.len()).map(|r| t1[r] - t2[r] - t3[r] + xp_h[r]).collect()
            };
            let core_vec: Vec<f64> =
                (0..dets_core_even.len()).map(|r| o_xs_col[r] + hh_col[r]).collect();
            let want_core = -inner(&bra_c0, &core_vec);
            let d2_e0_unrel = core_vec[ref_row];

            let mut want_total = 0.0;
            let wt = 1.0 / (m2_list.len() as f64);
            for (
                dets_v,
                dets_w,
                u_w,
                hbar_v,
                hbar_w,
                hbar_w_sub,
                obar_wv,
                obar_vw,
                l_det,
                r_det,
                z_det,
            ) in &proj_data
            {
                let xp_wv = make_x_on(&xp, dets_w, dets_v);
                let xm_wv = make_x_on(&xm, dets_w, dets_v);
                let xp_vw = make_x_on(&xp, dets_v, dets_w);
                let xm_vw = make_x_on(&xm, dets_v, dets_w);
                let xs_wv = make_x_on(&xs, dets_w, dets_v);
                let xs_vw = make_x_on(&xs, dets_v, dets_w);

                // First-order EA response right-hand sides `g_w^(±) = -U_w^T (Obar_wv + [Hbar, X^(±)] ∓ ω X^(±)) R_0`.
                let build_gw = |x_wv: &Mat<f64>, shift: f64| -> Vec<f64> {
                    let xr = mul_vec(x_wv, r_det);
                    let hxr = mul_vec(hbar_w, &xr);
                    let xhr = mul_vec(x_wv, &mul_vec(hbar_v, r_det));
                    let obr = mul_vec(obar_wv, r_det);
                    let full: Vec<f64> = (0..dets_w.len())
                        .map(|r| -(obr[r] + hxr[r] - xhr[r] - shift * xr[r]))
                        .collect();
                    let mut out = vec![0.0; u_w.ncols()];
                    for c in 0..u_w.ncols() {
                        let mut s = 0.0;
                        for r in 0..dets_w.len() {
                            s += u_w[(r, c)] * full[r];
                        }
                        out[c] = s;
                    }
                    out
                };
                let solve_rw = |g_w: &[f64], w: f64| -> Vec<f64> {
                    let n = hbar_w_sub.nrows();
                    let mut m = hbar_w_sub.clone();
                    for i in 0..n {
                        m[(i, i)] -= root.energy + w;
                    }
                    let rhs = colmat::Col::from_fn(n, |i| g_w[i]);
                    let sub: Vec<f64> =
                        crate::linalg::lu_solve_vec(&m, &rhs).unwrap().iter().copied().collect();
                    mul_vec(u_w, &sub)
                };
                let rp = solve_rw(&build_gw(&xp_wv, omega), omega);
                let rm = if omega == 0.0 {
                    rp.clone()
                } else {
                    solve_rw(&build_gw(&xm_wv, -omega), -omega)
                };

                // `Z_adj` term.
                let mut acc = inner(z_det, &core_vec);
                // Direct `L_0^T ([Obar, X_sum] + [[Hbar, X^+], X^-]) R_0` (matches `EaElectric::total`
                // and `oracle/ea/field.rs::static_alpha`, which include the ionic contribution).
                let o_xs_r: Vec<f64> = {
                    let t1 = mul_vec(obar_vw, &mul_vec(&xs_wv, r_det));
                    let t2 = mul_vec(&xs_vw, &mul_vec(obar_wv, r_det));
                    (0..dets_v.len()).map(|r| t1[r] - t2[r]).collect()
                };
                let hh_r: Vec<f64> = {
                    let xpm_r = mul_vec(&xp_vw, &mul_vec(&xm_wv, r_det));
                    let t1 = mul_vec(hbar_v, &xpm_r);
                    let t2 = mul_vec(&xp_vw, &mul_vec(hbar_w, &mul_vec(&xm_wv, r_det)));
                    let t3 = mul_vec(&xm_vw, &mul_vec(hbar_w, &mul_vec(&xp_wv, r_det)));
                    let t4 = mul_vec(&xp_vw, &mul_vec(&xm_wv, &mul_vec(hbar_v, r_det)));
                    (0..dets_v.len()).map(|r| t1[r] - t2[r] - t3[r] + t4[r]).collect()
                };
                let _ = d2_e0_unrel;
                acc += inner(l_det, &o_xs_r) + inner(l_det, &hh_r);
                // `L_0^T (Obar_vw + [Hbar, X^-] + ω X^-) R^+ + L_0^T (Obar_vw + [Hbar, X^+] - ω X^+) R^-`.
                let l_term = |x_vw: &Mat<f64>, rw: &[f64], shift_x: f64| -> f64 {
                    let ob = mul_vec(obar_vw, rw);
                    let xrw = mul_vec(x_vw, rw);
                    let hx = mul_vec(hbar_v, &xrw);
                    let xh = mul_vec(x_vw, &mul_vec(hbar_w, rw));
                    let mut s = 0.0;
                    for r in 0..dets_v.len() {
                        s += l_det[r] * (ob[r] + hx[r] - xh[r] - shift_x * xrw[r]);
                    }
                    s
                };
                acc += l_term(&xm_vw, &rp, -omega) + l_term(&xp_vw, &rm, omega);
                want_total += -wt * acc;
            }

            let ec = (got.core - want_core).abs();
            let et = (got.total - want_total).abs();
            eprintln!(
                "{label} nl={triples_core_nl} kap={kap_v} w={omega:.2}: core={:.12e} (err={ec:.3e}) \
                 total={:.12e} (err={et:.3e})",
                got.core, got.total
            );
            assert!(
                ec < tol * want_core.abs().max(1.0),
                "{label} nl={triples_core_nl} kap={kap_v} w={omega} core got={:.12e} want={want_core:.12e} err={ec:.3e}",
                got.core
            );
            assert!(
                et < tol * want_total.abs().max(1.0),
                "{label} nl={triples_core_nl} kap={kap_v} w={omega} total got={:.12e} want={want_total:.12e} err={et:.3e}",
                got.total
            );
        }
    }
}

/// Gate 5C-1 Test 2: `3e_Li` dynamic polarizability against exact 2e/3e FCI sum-over-states.
#[test]
fn test_sdt_electric_polarizability_3e_li_fci() {
    let mut dcb = DcbConfig::coulomb_only(3, Some(7), 1);
    dcb.l_max = 1;
    dcb.n_spans = 14;
    dcb.r_max = 26.0;
    dcb.order_k = 6;
    dcb.n_gauss = 8;
    let df = DiracFockAtom::solve(dcb);
    assert!(df.scf_converged);
    let lcc = LccsdConfig {
        l_max: 1,
        k_max: 2,
        n_virt_per_kappa: 2,
        core_min_energy_au: None,
        tol: 1e-13,
        max_iters: 160,
        kernel_rank_tol: 1e-13,
        ..Default::default()
    };
    let cs = CoulombSpace::build(&df, &lcc);
    let ccsdt = solve_ccsdt_core(&cs, &lcc, 0).unwrap();
    assert!(ccsdt.is_converged());
    let o = Oracle::new(&cs, &ccsdt.ccsd);
    let terms_d = rank_tensor(&cs, &o, 1, &cs.z_e1);

    // Exact 2e/3e FCI polarizability via sum-over-states selecting eigenstate closest to `target_e`.
    let e_ref = *apply(&o.hn, &State::from([(o.reference, 1.0)])).get(&o.reference).unwrap();
    let e2_fci = {
        let d2 = electron_determinants(&cs, &o, 2, 0, Some(0), u32::MAX);
        let h2 = normal_hamiltonian(&cs, &o, &d2);
        let (e2, _) = symmetric_eigen(&h2);
        e2[0]
    };
    let fci_alpha = |n_el: u32, m2: i32, par0: u8, target_e: Option<f64>, omega: f64| -> f64 {
        let d0 = electron_determinants(&cs, &o, n_el, m2, Some(par0), u32::MAX);
        let d1 = electron_determinants(&cs, &o, n_el, m2, Some(1 - par0), u32::MAX);
        let h0 = normal_hamiltonian(&cs, &o, &d0);
        let h1 = normal_hamiltonian(&cs, &o, &d1);
        let (e0, v0) = symmetric_eigen(&h0);
        let (e1, v1) = symmetric_eigen(&h1);
        let k0 = if let Some(te) = target_e {
            let best = (0..e0.len())
                .min_by(|&a, &b| (e0[a] - te).abs().total_cmp(&(e0[b] - te).abs()))
                .unwrap();
            assert!(
                (e0[best] - te).abs() < 1e-10,
                "3e FCI target mismatch: e0[{best}]={:.12e} vs target={te:.12e}",
                e0[best]
            );
            best
        } else {
            0
        };
        let o10 = bare_matrix(&d1, &d0, &terms_d, 0.0);
        let g0: Vec<f64> = (0..d0.len()).map(|r| v0[(r, k0)]).collect();
        let o_g0 = mul_vec(&o10, &g0);
        let mut alpha = 0.0;
        for k in 0..d1.len() {
            let mut m = 0.0;
            for r in 0..d1.len() {
                m += v1[(r, k)] * o_g0[r];
            }
            let de = e1[k] - e0[k0];
            alpha += 2.0 * de * m * m / (de * de - omega * omega);
        }
        alpha
    };
    let _ = e_ref;

    for kap_v in [-1i32, -2] {
        let ea_v = EaSdtHamiltonian::new(&ccsdt, &cs, kap_v).unwrap();
        let val = solve_ccsd_valence(&cs, &ccsdt.ccsd, cs.lowest_valence_idx(kap_v).unwrap(), &lcc);
        let sd_root = ea_v.ea_sd.root(&val).unwrap();
        let root = ea_v.solve(1, 1e-13, std::slice::from_ref(&sd_root)).unwrap().pop().unwrap();
        let elec = EaSdtElectric::new(&ccsdt, &ea_v, &root).unwrap();
        let par_v = (crate::dcb::bspline::l_from_kappa(kap_v) % 2) as u8;
        let m2_list: &[i32] = if kap_v == -1 { &[1] } else { &[1, 3] };
        let target_3e = e2_fci + root.energy;

        for omega in [0.0_f64, 0.07] {
            let got = elec.polarizability(omega).unwrap();
            let sd_alpha = crate::dcb::cc::ea::EaElectric::new(&ea_v.ea_sd, &sd_root)
                .unwrap()
                .polarizability(omega)
                .unwrap();
            let want_core = fci_alpha(2, 0, 0, None, omega);
            let mut want_3e = 0.0;
            for &m2 in m2_list {
                want_3e += fci_alpha(3, m2, par_v, Some(target_3e), omega) / (m2_list.len() as f64);
            }
            let want_total = want_3e;
            let ec = (got.core - want_core).abs();
            let et = (got.total - want_total).abs();
            let e_sd_tot = (got.total - sd_alpha.total).abs();
            let e_sd_core = (got.core - sd_alpha.core).abs();
            eprintln!(
                "3e_Li FCI kap={kap_v} w={omega:.2}: core={:.12e} (err={ec:.3e}, vs_sd={e_sd_core:.3e}) \
                 total={:.12e} (err={et:.3e}, vs_sd={e_sd_tot:.3e})",
                got.core, got.total
            );
            assert!(
                ec < 1e-10 * want_core.abs().max(1.0),
                "3e_Li FCI kap={kap_v} w={omega} core got={:.12e} want={want_core:.12e} err={ec:.3e}",
                got.core
            );
            assert!(
                e_sd_core < 1e-13 * sd_alpha.core.abs().max(1.0),
                "3e_Li SDT vs EaElectric core kap={kap_v} w={omega} got={:.12e} sd={:.12e} err={e_sd_core:.3e}",
                got.core, sd_alpha.core
            );
            assert!(
                et < 1e-10 * want_total.abs().max(1.0),
                "3e_Li FCI kap={kap_v} w={omega} total got={:.12e} want={want_total:.12e} err={et:.3e}",
                got.total
            );
        }
    }
}

/// Gate 5C-1 Test 3: `4e_Na` dynamic polarizability against determinant oracle.
#[test]
fn test_sdt_electric_polarizability_4e_na() {
    check_sdt_electric_determinant_oracle("4e_Na", false, 2, 4, 0, 1e-11);
}

/// Gate 5C-1 Test 4: `6e_Na` partial-core (`triples_core_nl = 1`) dynamic polarizability.
#[test]
fn test_sdt_electric_polarizability_6e_na_nl1() {
    check_sdt_electric_determinant_oracle("6e_Na", true, 3, 6, 1, 1e-10);
}

/// Complete `Q_3 = I - P_particles P_holes` oracle: `4e_Na` (`s2p1`) radial and angular
/// active-virtual projections vs determinant `Phi`, 3-way duality, and Richardson `M1`/`E2`.
#[test]
fn test_projected_virt_derivative_and_ff_4e_na() {
    check_sdt_derivative_and_ff_virt(
        "4e_Na_proj_rad",
        false,
        2,
        4,
        0,
        Some((Some(1), Some(1))),
        true,
        true,
        true,
    );
    check_sdt_derivative_and_ff_virt(
        "4e_Na_proj_s",
        false,
        2,
        4,
        0,
        Some((Some(2), Some(0))),
        true,
        true,
        true,
    );
}

/// Complete `Q_3 = I - P_particles P_holes` oracle: `6e_Na` (`s2p1`) simultaneous core and
/// virtual projection (`!is_full_core && !is_full_virt`) vs determinant `Phi`, 3-way duality,
/// and Richardson `M1`.
#[test]
fn test_projected_virt_and_core_derivative_and_ff_6e_na_nl1() {
    check_sdt_derivative_and_ff_virt(
        "6e_Na_nl1_proj_rad",
        true,
        3,
        6,
        1,
        Some((Some(1), Some(1))),
        true,
        true,
        false,
    );
}

/// Complete `Q_3 = I - P_particles P_holes` polarizability oracle (including `+D'_{vv}` and
/// parity-empty odd channel `t3_basis`) on `4e_Na` (`s2p1`).
#[test]
fn test_projected_virt_electric_polarizability_4e_na() {
    check_sdt_electric_determinant_oracle_virt(
        "4e_Na_pol_proj_rad",
        false,
        2,
        4,
        0,
        Some((Some(1), Some(1))),
        1e-10,
    );
    check_sdt_electric_determinant_oracle_virt(
        "4e_Na_pol_proj_s",
        false,
        2,
        4,
        0,
        Some((Some(2), Some(0))),
        1e-10,
    );
}

/// Cross-parity `EaKetDriveCache` regression test: `2p^4` active core (`l=1`, odd) with
/// `max_l = 0` (`s1/2 x 2`, even) yields empty `1+` (`even`) and non-empty `1-` (`odd`)
/// core triples; a cache built from `1+` must still match uncached `1-` E1 derivatives.
#[test]
fn test_cross_parity_ket_cache_matches_uncached_e1() {
    let mut dcb = DcbConfig::coulomb_only(11, Some(23), 1);
    dcb.l_max = 1;
    dcb.n_spans = 14;
    dcb.r_max = 20.0;
    dcb.order_k = 6;
    dcb.n_gauss = 8;
    let mut df = DiracFockAtom::solve(dcb);
    assert!(df.scf_converged);
    df.core_orbitals.retain(|o| (o.n == 2 && o.l == 0) || (o.n == 2 && o.kappa == -2));
    for kap in [1i32, -2] {
        let n_occ = df.n_core_by_kappa.get(&kap).copied().unwrap_or(0);
        if let Some(spec) = df.spectrum.get_mut(&kap) {
            spec.truncate(n_occ + 1);
        }
    }
    let lcc = LccsdConfig {
        l_max: 1,
        k_max: 3,
        n_virt_per_kappa: 2,
        core_min_energy_au: None,
        tol: 1e-13,
        max_iters: 180,
        kernel_rank_tol: 1e-13,
        ..Default::default()
    };
    let cs = CoulombSpace::build(&df, &lcc);
    let ccsd = crate::dcb::all_order::solve_ccsd_core(&cs, &lcc);
    assert!(ccsd.is_converged());
    let active = ActiveTriplesSpace::with_virt_cap(&cs, 1, Some(2), Some(0));
    assert!(!active.is_full_core && !active.is_full_virt);
    let ccsdt = solve_ccsdt_core_with_active(&cs, &ccsd, &lcc, active).unwrap();
    assert!(ccsdt.is_converged());

    let sec_even1 = SdtSector::new(&cs, &ccsdt, 1, 0).unwrap();
    let sec_odd1 = sec_even1.with_symmetry(1, 1).unwrap();
    assert!(sec_even1.t3_basis.is_empty(), "expected empty (1+) triples manifold");
    assert!(!sec_odd1.t3_basis.is_empty(), "expected non-empty (1-) triples manifold");

    let ea_s = EaSdtHamiltonian::new(&ccsdt, &cs, -1).unwrap();
    let ea_p = ea_s.with_symmetry(-2, &ccsdt.active).unwrap();
    assert!(!ea_s.t3_basis.is_empty(), "expected non-empty s1/2 3p2h manifold (s^3 p^-2 is even)");
    let vertices = std::sync::Arc::new(crate::dcb::cc::ea::EaHRows::new(
        &crate::dcb::cc::hbar::RadialHBar::checked(&cs, &ccsdt.ccsd).unwrap(),
    ));
    let n_r = ea_p.dimension();
    let n_l = ea_s.dimension();
    let n_x = sec_odd1.dimension();
    let r_vec: Vec<f64> = (0..n_r).map(|i| ((i * 59 + 3) % 73) as f64 / 73.0 - 0.5).collect();
    let l_vec: Vec<f64> = (0..n_l).map(|i| ((i * 31 + 11) % 79) as f64 / 79.0 - 0.5).collect();
    let x_vec: Vec<f64> = (0..n_x).map(|i| ((i * 41 + 7) % 83) as f64 / 83.0 - 0.5).collect();

    // Build cache from EMPTY `1+` sector, then reuse on NON-EMPTY `1-` sector!
    let cache_from_even = EaKetDriveCache::new(&sec_even1, &ea_p, &r_vec);
    let deriv = SdtStateCoreDerivative::new(&ea_s, &sec_odd1, &ea_p, vertices);
    let grad_cached = deriv.gradient_cached(&l_vec, &r_vec, Some(&cache_from_even));
    let grad_uncached = deriv.gradient_cached(&l_vec, &r_vec, None);
    let drv_cached =
        deriv.apply_drive_with_plan_and_cache(&x_vec, &r_vec, None, Some(&cache_from_even));
    let drv_uncached = deriv.apply_drive_with_plan_and_cache(&x_vec, &r_vec, None, None);

    let g_scale = grad_uncached.iter().map(|v| v.abs()).fold(1.0_f64, f64::max);
    let d_scale = drv_uncached.iter().map(|v| v.abs()).fold(1.0_f64, f64::max);
    let g_err =
        grad_cached.iter().zip(&grad_uncached).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max);
    let d_err =
        drv_cached.iter().zip(&drv_uncached).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max);
    assert!(g_err < 1e-12 * g_scale, "cross-parity gradient err={g_err:.3e}");
    assert!(d_err < 1e-12 * d_scale, "cross-parity apply_drive err={d_err:.3e}");

    // Confirm `x3` (non-empty odd triples) genuinely couples through the cached kernels.
    let mut x_sd_only = x_vec.clone();
    for v in &mut x_sd_only[sec_odd1.sd_dim()..] {
        *v = 0.0;
    }
    let drv_sd =
        deriv.apply_drive_with_plan_and_cache(&x_sd_only, &r_vec, None, Some(&cache_from_even));
    let t3_diff =
        drv_cached.iter().zip(&drv_sd).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max);
    assert!(
        t3_diff > 1e-8,
        "expected non-trivial odd-triples kernel-R contribution, got {t3_diff:.3e}"
    );
}

/// Regression for Codex P1: verify `apply_33_core_cross` matches the exact subblock of full
/// `apply_33_core` when `F_{hh}` is non-Hermitian (specifically `F_{1s,2s} != F_{2s,1s}`).
#[test]
fn test_apply_33_core_cross_matches_full_subblock_nonhermitian_fhh() {
    let mut dcb = DcbConfig::coulomb_only(11, Some(23), 1);
    dcb.l_max = 1;
    dcb.n_spans = 14;
    dcb.r_max = 20.0;
    dcb.order_k = 6;
    dcb.n_gauss = 8;
    let mut df = DiracFockAtom::solve(dcb);
    assert!(df.scf_converged);
    // Keep 1s^2, 2s^2, 2p3/2^4 (8e): triples_core_nl=2 retains 2s,2p3/2 (6 SO) and excludes 1s.
    df.core_orbitals.retain(|o| o.l == 0 || (o.n == 2 && o.kappa == -2));
    let lcc = LccsdConfig {
        l_max: 1,
        k_max: 3,
        n_virt_per_kappa: 1,
        core_min_energy_au: None,
        tol: 1e-13,
        max_iters: 180,
        kernel_rank_tol: 1e-13,
        ..Default::default()
    };
    let cs = CoulombSpace::build(&df, &lcc);
    let ccsd = crate::dcb::all_order::solve_ccsd_core(&cs, &lcc);
    assert!(ccsd.is_converged());
    let hbar = crate::dcb::cc::hbar::RadialHBar::checked(&cs, &ccsd).unwrap();
    let s_orbs: Vec<usize> = cs.core_by_kap[&-1].clone();
    assert_eq!(s_orbs.len(), 2);
    let (i1s, i2s) = (s_orbs[0], s_orbs[1]);
    let f_asym = (hbar.f(i1s, i2s) - hbar.f(i2s, i1s)).abs();
    assert!(f_asym > 1e-7, "expected non-Hermitian F_hh(1s,2s), got |F-F^T|={f_asym:.3e}");

    let active = ActiveTriplesSpace::new(&cs, 2);
    assert!(!active.is_full_core && active.is_full_virt);
    let ccsdt_act = solve_ccsdt_core_with_active(&cs, &ccsd, &lcc, active.clone()).unwrap();
    assert!(ccsdt_act.is_converged());
    let full_active = ActiveTriplesSpace::new(&cs, 0);
    let full_basis = CoreT3Basis::new(&cs, &full_active, 0, 0);
    let act_basis = CoreT3Basis::new(&cs, &active, 0, 0);
    let inact_basis = CoreT3Basis::inactive_scalar(&cs, &active);
    assert!(!act_basis.is_empty() && !inact_basis.is_empty());

    let sec = SdtSector::new(&cs, &ccsdt_act, 0, 0).unwrap();
    let ccsdt_full = crate::dcb::cc::sdt::CcsdtCore {
        e_corr_core_au: ccsdt_act.e_corr_core_au,
        iterations: ccsdt_act.iterations,
        final_residual: ccsdt_act.final_residual,
        ccsd: ccsdt_act.ccsd.clone(),
        active: full_active,
        t3_basis: full_basis.clone(),
        t3: vec![0.0; full_basis.len()],
    };
    let sec_full = SdtSector::new(&cs, &ccsdt_full, 0, 0).unwrap();
    let x_inact: Vec<f64> =
        (0..inact_basis.len()).map(|i| ((i * 37 + 5) % 97) as f64 / 97.0 - 0.5).collect();

    // Map `act_basis` and `inact_basis` into `full_basis` by `(p.shells, p.j2, p.mult, h.shells, h.j2, h.mult)`.
    let state_key = |b: &CoreT3Basis, idx: usize| {
        let st = b.states[idx];
        let p = &b.particles[st.p_idx];
        let h = &b.holes[st.h_idx];
        ((p.shells, p.j2, p.mult), (h.shells, h.j2, h.mult))
    };
    let mut full_map = std::collections::HashMap::with_capacity(full_basis.len());
    for i in 0..full_basis.len() {
        full_map.insert(state_key(&full_basis, i), i);
    }
    let mut x_full = vec![0.0_f64; full_basis.len()];
    for (i, &xv) in x_inact.iter().enumerate() {
        x_full[full_map[&state_key(&inact_basis, i)]] = xv;
    }

    let y_cross = sec.apply_33_core_cross_test(&act_basis, &inact_basis, &x_inact);
    let y_full = sec_full.apply_33_core_test(&full_basis, &x_full);
    let mut max_err = 0.0_f64;
    let mut scale = 1.0_f64;
    for (i, &got) in y_cross.iter().enumerate() {
        let want = y_full[full_map[&state_key(&act_basis, i)]];
        max_err = max_err.max((got - want).abs());
        scale = scale.max(want.abs());
    }
    assert!(
        max_err < 1e-12 * scale,
        "apply_33_core_cross vs full subblock max_err={max_err:.3e} (scale={scale:.3e}, f_asym={f_asym:.3e})"
    );
}

/// Regression for Codex 002 review: verify `FlatDoublesIdx` packed (1023) and wide fallback (1024).
#[test]
fn test_flat_doubles_idx_boundary_1023_and_1024() {
    use crate::dcb::cc::basis::Double;
    use crate::dcb::cc::sdt::flat_doubles_idx_roundtrip;

    let d_packed = vec![
        Double { a: 0, b: 1, jp: 0, i: 0, j: 1, jh: 0 },
        Double { a: 1023, b: 1023, jp: 1023, i: 1023, j: 1023, jh: 1023 },
    ];
    let (is_wide, looked_up) = flat_doubles_idx_roundtrip(&d_packed);
    assert!(!is_wide, "1023 must stay on the packed u64 fast path");
    assert_eq!(looked_up, vec![Some(0), Some(1)]);

    let d_wide = vec![
        Double { a: 0, b: 1, jp: 0, i: 0, j: 1, jh: 0 },
        Double { a: 1024, b: 2, jp: 0, i: 0, j: 1, jh: 0 },
    ];
    let (is_wide, looked_up) = flat_doubles_idx_roundtrip(&d_wide);
    assert!(is_wide, "1024 must fall back to the wide HashMap without panicking");
    assert_eq!(looked_up, vec![Some(0), Some(1)]);
}

/// Complete `Q_3` electric polarizability check with simultaneous core + virtual projection.
#[test]
fn test_projected_virt_and_core_electric_polarizability_6e_na_nl1() {
    check_sdt_electric_determinant_oracle_virt(
        "6e_Na_pol_nl1_proj_rad",
        true,
        3,
        6,
        1,
        Some((Some(1), Some(1))),
        1e-10,
    );
}

/// Regression for Codex PR #75 P2 #1: verify `CoreFieldPrecomp` preserves exact-zero filtering
/// and stays linear under tiny `X1` amplitude scaling (`1e-20`) with nonzero `R3` and zero `X2/X3`.
#[test]
fn test_sdt_core_field_precomp_exact_zero_scaling() {
    let mut dcb = DcbConfig::coulomb_only(11, Some(23), 1);
    dcb.l_max = 1;
    dcb.n_spans = 14;
    dcb.r_max = 20.0;
    dcb.order_k = 6;
    dcb.n_gauss = 8;
    let mut df = DiracFockAtom::solve(dcb);
    assert!(df.scf_converged);
    df.core_orbitals.retain(|o| (o.n == 2 && o.l == 0) || (o.n == 2 && o.kappa == -2));
    let lcc = LccsdConfig {
        l_max: 1,
        k_max: 3,
        n_virt_per_kappa: 1,
        core_min_energy_au: None,
        tol: 1e-13,
        max_iters: 180,
        kernel_rank_tol: 1e-13,
        ..Default::default()
    };
    let cs = CoulombSpace::build(&df, &lcc);
    let ccsdt = solve_ccsdt_core(&cs, &lcc, 1).unwrap();
    assert!(ccsdt.is_converged());
    let vertices = std::sync::Arc::new(crate::dcb::cc::ea::EaHRows::new(
        &crate::dcb::cc::hbar::RadialHBar::checked(&cs, &ccsdt.ccsd).unwrap(),
    ));
    let odd = SdtSector::new(&cs, &ccsdt, 0, 0).unwrap().with_symmetry(1, 1).unwrap();
    let ea_s = EaSdtHamiltonian::new(&ccsdt, &cs, -1).unwrap();
    let ea_p1 = EaSdtHamiltonian::new(&ccsdt, &cs, 1).unwrap();
    assert!(!ea_p1.t3_basis.is_empty(), "fixture must include nonzero ket triples");

    let scale = 1e-20_f64;
    let n_s = odd.sd.basis.singles.len();
    let mut x = vec![0.0_f64; odd.dimension()];
    for i in 0..n_s {
        x[i] = scale * (((i * 41 + 7) % 83) as f64 / 83.0 - 0.5);
    }
    let r_vec: Vec<f64> =
        (0..ea_p1.dimension()).map(|i| ((i * 59 + 3) % 73) as f64 / 73.0 - 0.5).collect();
    let pre = crate::dcb::cc::sdt::CoreFieldPrecomp::new(&odd, &x, None);
    let deriv = SdtStateCoreDerivative::new(&ea_s, &odd, &ea_p1, vertices);
    let cached = deriv.apply_drive_with_precomp_and_plan(&x, &r_vec, Some(&pre), None, None);
    let direct = deriv.apply_drive_with_precomp_and_plan(&x, &r_vec, None, None, None);

    let mut max_err = 0.0_f64;
    let mut norm = 0.0_f64;
    for (&c, &d) in cached.iter().zip(&direct) {
        max_err = max_err.max((c - d).abs() / scale);
        norm = norm.max(d.abs() / scale);
    }
    assert!(norm > 1e-6, "test must exercise a nonzero X1-driven contribution (norm={norm:.3e})");
    assert!(
        max_err < 1e-12 * norm,
        "CoreFieldPrecomp cached vs direct mismatch at scale={scale:.1e}: max_err={max_err:.3e}, norm={norm:.3e}"
    );
}

#[test]
fn test_lad_block_checked_bytes_budget_and_overflow() {
    // 65,703 rows (exceeds u16::MAX), 4 cols, 100 q, 65,703 entries.
    let (persistent, scratch) =
        crate::dcb::cc::sdt::lad_block_checked_bytes(65_703, 100, 65_703, 4).unwrap();
    let expected_persistent = 4 * 100 * 8 + 65_703 * 12 + 65_703 * 4 + 100 * 4;
    let expected_scratch = 65_703 * (4 + 100) * 8;
    assert_eq!(persistent, expected_persistent);
    assert_eq!(scratch, expected_scratch);
    assert!(scratch > 50 * 1024 * 1024);
    assert!(crate::dcb::cc::sdt::lad_block_checked_bytes(usize::MAX, 2, 1, 1).is_none());
}

fn small_na_4e_fixture() -> (CoulombSpace, crate::dcb::cc::sdt::CcsdtCore) {
    let mut dcb = DcbConfig::coulomb_only(11, Some(23), 1);
    dcb.l_max = 1;
    dcb.n_spans = 14;
    dcb.r_max = 20.0;
    dcb.order_k = 6;
    dcb.n_gauss = 8;
    let mut df = DiracFockAtom::solve(dcb);
    assert!(df.scf_converged);
    df.core_orbitals.retain(|o| (o.n == 2 && o.l == 0) || (o.n == 2 && o.kappa == -2));
    let lcc = LccsdConfig {
        l_max: 1,
        k_max: 3,
        n_virt_per_kappa: 1,
        core_min_energy_au: None,
        tol: 1e-13,
        max_iters: 180,
        kernel_rank_tol: 1e-13,
        ..Default::default()
    };
    let cs = CoulombSpace::build(&df, &lcc);
    let ccsdt = solve_ccsdt_core(&cs, &lcc, 1).unwrap();
    assert!(ccsdt.is_converged());
    (cs, ccsdt)
}

#[test]
#[should_panic(expected = "duplicate active core orbital")]
fn test_vertices_new_active_rejects_duplicate_core() {
    let (cs, ccsdt) = small_na_4e_fixture();
    assert!(cs.core_indices.len() >= 2);
    let dup = [cs.core_indices[0], cs.core_indices[0]];
    let ladders = std::sync::Arc::new(crate::dcb::cc::ladders::Ladders::new(&cs, &ccsdt.ccsd));
    let _ = crate::dcb::cc::mixed::Vertices::new_active(
        &cs,
        &ccsdt.ccsd,
        ladders,
        &dup,
        &cs.virt_indices,
    );
}

#[test]
fn test_vertices_new_active_one_sided_projection_matches_full() {
    let (cs, ccsdt) = small_na_4e_fixture();
    assert!(cs.core_indices.len() >= 2 && cs.virt_indices.len() >= 2);
    let ladders = std::sync::Arc::new(crate::dcb::cc::ladders::Ladders::new(&cs, &ccsdt.ccsd));
    let full = crate::dcb::cc::mixed::Vertices::new_active(
        &cs,
        &ccsdt.ccsd,
        ladders.clone(),
        &cs.core_indices,
        &cs.virt_indices,
    );
    let sub_c = &cs.core_indices[..cs.core_indices.len() - 1];
    let sub_v = &cs.virt_indices[..cs.virt_indices.len() - 1];
    let proj_c = crate::dcb::cc::mixed::Vertices::new_active(
        &cs,
        &ccsdt.ccsd,
        ladders.clone(),
        sub_c,
        &cs.virt_indices,
    );
    let proj_v = crate::dcb::cc::mixed::Vertices::new_active(
        &cs,
        &ccsdt.ccsd,
        ladders,
        &cs.core_indices,
        sub_v,
    );
    let (c0, v0) = (sub_c[0], sub_v[0]);
    let mut checked = 0usize;
    for rank in 0..=cs.k_max {
        if rank % 2 == 0
            && (cs.orbs[c0].l + cs.orbs[v0].l) % 2 == 0
            && crate::cc::tensor::triangle(cs.orbs[c0].j, cs.orbs[v0].j, rank as f64)
            && crate::cc::tensor::triangle(cs.orbs[v0].j, cs.orbs[v0].j, rank as f64)
            && crate::cc::tensor::triangle(cs.orbs[c0].j, cs.orbs[c0].j, rank as f64)
        {
            let f = full.excite_holes(rank, v0, c0, c0, c0);
            let p = proj_c.excite_holes(rank, v0, c0, c0, c0);
            assert!((f - p).abs() < 1e-13, "proj_c mismatch at rank {rank}: {f} vs {p}");
            let (fv, fo) = full.attachment(rank, v0, v0, c0, v0);
            let (pv, po) = proj_v.attachment(rank, v0, v0, c0, v0);
            assert!((fv - pv).abs() < 1e-13 && (fo - po).abs() < 1e-13);
            checked += 1;
        }
    }
    assert!(checked > 0, "expected at least one rank matching (c0, v0)");
}

#[test]
fn test_ea_sdt_solve_right_rejects_wrong_seed_len() {
    let (cs, ccsdt) = small_na_4e_fixture();
    let ea_s = EaSdtHamiltonian::new(&ccsdt, &cs, -1).unwrap();
    let bad_seed = ea_s.ea_sd.solve_right(1, 1e-6).unwrap().pop().unwrap();
    let mut wrong = bad_seed;
    wrong.right.pop();
    let err = ea_s.solve_right_with_right_seeds(1, 1e-9, &[wrong]).unwrap_err();
    assert!(err.to_string().contains("does not match SD dim"), "unexpected error: {err}");
}
