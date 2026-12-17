//! Linked rank-one matrix elements (`E1`, `M1`), vertex partitions, and Tier-1 monovalent runner.

use super::*;

/// Breakdown of the exact linked LCCSD reduced electric-dipole matrix element `<w || D^{SD} || v>`.
#[derive(Debug, Clone)]
pub struct LccsdDipoleResult {
    /// Linked signed numerator blocks. Rows and columns follow [1,T1,T2,S1,S2].
    pub blocks: [[f64; 5]; 5],
    /// Internal particle/hole E1 contractions of the linked T2† D T2 block.
    pub core_double_internal: f64,
    /// Bare Dirac-Fock reduced E1 matrix element `<w || r C^(1) || v>`.
    pub z_df: f64,
    /// All-order core polarization (RPA-like `Z^(a)`) contribution.
    pub z_core_pol: f64,
    /// Brueckner single-excitation (`Z^(c)`) contribution (`D S_{1v} + S_{1w}^dagger D`).
    pub z_brueckner: f64,
    /// Quadratic singles/doubles + structure-radiation terms (`Z^(b), Z^(d)..Z^(t)`).
    pub z_higher_and_sr: f64,
    /// Unnormalized linked numerator `D_{wv} = z_df + z_core_pol + z_brueckner + z_higher_and_sr`.
    pub numerator: f64,
    /// Normalization factor `1 / sqrt((1 + N_w)(1 + N_v))`.
    pub norm_factor: f64,
    /// Final normalized all-order reduced E1 dipole `D_{wv}^{SD} = numerator * norm_factor`.
    pub d_sd_au: f64,
}

/// Spatial parity of a Hermitian spherical tensor of rank one.
#[derive(Clone, Copy)]
pub(in crate::dcb) enum OperatorParity {
    Even,
    Odd,
}

impl OperatorParity {
    fn allows(self, l_a: usize, j_a: f64, l_b: usize, j_b: f64) -> bool {
        let parity = match self {
            Self::Even => 0,
            Self::Odd => 1,
        };
        (l_a + l_b) % 2 == parity && (j_a - j_b).abs() <= 1.0 && j_a + j_b >= 1.0
    }
}

#[derive(Default)]
pub(in crate::dcb) struct RankOneBlocks {
    pub blocks: [[f64; 5]; 5],
    pub valence_particle: f64,
    pub valence_hole: f64,
    pub core_particle: f64,
    pub core_hole: f64,
}

/// Evaluate all 5x5 operator blocks `<X_w | D | Y_v>_{val,conn}` for `X, Y in {1, T1, T2, S1, S2}`
/// in spherical-tensor reduced form. Both diagonal and transition elements use
/// the reduced Hermiticity phase (−1)^(j_w−j_v). For w=v the disconnected
/// core expectation of a rank-one tensor vanishes in the closed-shell J=0
/// state. The disconnected core norm times z_vv is excluded in (1,1) and
/// (2,2), while their connected Pauli-blocking terms retain m=v.
pub(in crate::dcb) fn linked_rank_one_blocks(
    cs: &CoulombSpace,
    reduced: &[f64],
    parity: OperatorParity,
    core: &LccsdCore,
    val_w: &LccsdValence,
    val_v: &LccsdValence,
) -> RankOneBlocks {
    let n_orb = cs.orbs.len();
    assert_eq!(reduced.len(), n_orb * n_orb);
    let z = |p, q| reduced[p * n_orb + q];
    let mut result = RankOneBlocks::default();
    let mut blk = [[0.0_f64; 5]; 5];
    let w = val_w.v_idx;
    let v = val_v.v_idx;
    let ow = &cs.orbs[w];
    let ov = &cs.orbs[v];
    let jw = ow.j;
    let jv = ov.j;
    let nc = cs.core_indices.len();
    let nv = cs.virt_indices.len();

    let z_df = z(w, v);
    if !parity.allows(ow.l, jw, ov.l, jv) {
        return result;
    }
    blk[0][0] = z_df;

    // 0-4 and 4-0: Z^(a) linear core-polarization <1|D|S2> + <S2|D|1>
    for ia in 0..nc {
        let a = cs.core_indices[ia];
        let ja = cs.orbs[a].j;
        for im in 0..nv {
            let m = cs.virt_indices[im];
            let jm = cs.orbs[m].j;
            let z_am = z(a, m);
            if z_am != 0.0 {
                let s_v = val_v.s2_tilde.get(1, 0, ia, val_w.v_pos, im);
                if s_v != 0.0 {
                    blk[0][4] += phase_f(ja + jm) * z_am * s_v / 3.0;
                }
            }
            let z_ma = z(m, a);
            if z_ma != 0.0 {
                let s_w = val_w.s2_tilde.get(1, 0, ia, val_v.v_pos, im);
                if s_w != 0.0 {
                    blk[4][0] += phase_f(jv - jw + 1.0) * z_ma * s_w / 3.0;
                }
            }
        }
    }

    // 0-1 and 1-0: linear core-singles <1|D|T1> + <T1|D|1>
    for ia in 0..nc {
        let a = cs.core_indices[ia];
        let twa = core.t1[ia * nv + val_w.v_pos];
        if twa != 0.0 {
            blk[0][1] -= z(a, v) * twa;
        }
        let tva = core.t1[ia * nv + val_v.v_pos];
        if tva != 0.0 {
            blk[1][0] -= tva * z(w, a);
        }
    }

    // 0-3 and 3-0: Z^(c) linear Brueckner <1|D|S1> + <S1|D|1>
    for im in 0..nv {
        let m = cs.virt_indices[im];
        let smv = val_v.s1[im];
        if smv != 0.0 {
            blk[0][3] += z(w, m) * smv;
        }
        let smw = val_w.s1[im];
        if smw != 0.0 {
            blk[3][0] += smw * z(m, v);
        }
    }

    // 3-3: Z^(d) <S1|D|S1> = sum_{m != w, n != v} s_m^w z_{mn} s_n^v
    for im in 0..nv {
        let smw = val_w.s1[im];
        if smw == 0.0 {
            continue;
        }
        let m = cs.virt_indices[im];
        for in_ in 0..nv {
            let snv = val_v.s1[in_];
            if snv == 0.0 {
                continue;
            }
            blk[3][3] += smw * z(m, cs.virt_indices[in_]) * snv;
        }
    }

    // 1-1: <T1|D|T1>_{val,conn}:
    //   (i)  hole-line D_{ba}: +sum_{a, b} t_v^a z_{ba} t_w^b
    //   (ii) Pauli-blocked virtual-line D_{mv} / D_{wm} (includes m=w and m=v spectator blocking!):
    //        -sum_{a, m} t_m^a z_{mv} t_w^a  -  sum_{a, m} t_v^a z_{wm} t_m^a
    for ia in 0..nc {
        let a = cs.core_indices[ia];
        let tva = core.t1[ia * nv + val_v.v_pos];
        if tva != 0.0 {
            for ib in 0..nc {
                let b = cs.core_indices[ib];
                let twb = core.t1[ib * nv + val_w.v_pos];
                if twb != 0.0 {
                    blk[1][1] += tva * z(b, a) * twb;
                }
            }
            for im in 0..nv {
                let tma = core.t1[ia * nv + im];
                if tma != 0.0 {
                    blk[1][1] -= tva * z(w, cs.virt_indices[im]) * tma;
                }
            }
        }
        let twa = core.t1[ia * nv + val_w.v_pos];
        if twa != 0.0 {
            for im in 0..nv {
                let tma = core.t1[ia * nv + im];
                if tma != 0.0 {
                    blk[1][1] -= tma * z(cs.virt_indices[im], v) * twa;
                }
            }
        }
    }

    // 1-3 and 3-1: <T1|D|S1> + <S1|D|T1>
    for ia in 0..nc {
        let a = cs.core_indices[ia];
        let z_wa = z(w, a);
        let z_av = z(a, v);
        for im in 0..nv {
            let tma = core.t1[ia * nv + im];
            if tma == 0.0 {
                continue;
            }
            if z_wa != 0.0 && val_v.s1[im] != 0.0 {
                blk[1][3] -= tma * z_wa * val_v.s1[im];
            }
            if z_av != 0.0 && val_w.s1[im] != 0.0 {
                blk[3][1] -= val_w.s1[im] * z_av * tma;
            }
        }
    }

    // 3-4 and 4-3: <S1|D|S2> + <S2|D|S1>
    for ia in 0..nc {
        let a = cs.core_indices[ia];
        let ja = cs.orbs[a].j;
        for im in 0..nv {
            let m = cs.virt_indices[im];
            let jm = cs.orbs[m].j;
            let z_am = z(a, m);
            let z_ma = z(m, a);
            if z_am != 0.0 {
                let ph = phase_f(ja + jm) / 3.0;
                for (in_, &snw) in val_w.s1.iter().enumerate().take(nv) {
                    if snw != 0.0 {
                        let sv = val_v.s2_tilde.get(1, 0, ia, in_, im);
                        if sv != 0.0 {
                            blk[3][4] += ph * snw * z_am * sv;
                        }
                    }
                }
            }
            if z_ma != 0.0 {
                let ph = phase_f(jv - jw + 1.0) / 3.0;
                for (in_, &snv) in val_v.s1.iter().enumerate().take(nv) {
                    if snv != 0.0 {
                        let sw = val_w.s2_tilde.get(1, 0, ia, in_, im);
                        if sw != 0.0 {
                            blk[4][3] += ph * sw * z_ma * snv;
                        }
                    }
                }
            }
        }
    }

    // 1-4 and 4-1: <T1|D|S2> + <S2|D|T1>
    for ia in 0..nc {
        let a = cs.core_indices[ia];
        let ja = cs.orbs[a].j;
        let two_ja_p1 = 2.0 * ja + 1.0;
        for im in 0..nv {
            let m = cs.virt_indices[im];
            let jm = cs.orbs[m].j;
            let tma = core.t1[ia * nv + im];
            if tma != 0.0 {
                let fac_v = (two_ja_p1 / (2.0 * jv + 1.0)).sqrt();
                let fac_w = (two_ja_p1 / (2.0 * jw + 1.0)).sqrt();
                for in_ in 0..nv {
                    let n = cs.virt_indices[in_];
                    let jn = cs.orbs[n].j;
                    // Case A: D on valence line (k = 0)
                    if cs.orbs[n].kappa == ov.kappa {
                        let s0 = val_v.s2_tilde.get(0, 0, ia, in_, im);
                        if s0 != 0.0 {
                            blk[1][4] += fac_v * tma * z(w, n) * s0;
                        }
                    }
                    if cs.orbs[n].kappa == ow.kappa {
                        let s0 = val_w.s2_tilde.get(0, 0, ia, in_, im);
                        if s0 != 0.0 {
                            blk[4][1] += fac_w * s0 * z(n, v) * tma;
                        }
                    }
                    // Case B: D on T1's virtual line (k = 1)
                    let z_mn = z(m, n);
                    if z_mn != 0.0 {
                        let sv = val_v.s2_tilde.get(1, 0, ia, val_w.v_pos, in_);
                        if sv != 0.0 {
                            blk[1][4] += phase_f(ja + jn) * tma * z_mn * sv / 3.0;
                        }
                    }
                    let z_nm = z(n, m);
                    if z_nm != 0.0 {
                        let sw = val_w.s2_tilde.get(1, 0, ia, val_v.v_pos, in_);
                        if sw != 0.0 {
                            blk[4][1] += phase_f(jv - jw + 1.0) * sw * z_nm * tma / 3.0;
                        }
                    }
                }
            }
            for ib in 0..nc {
                let b = cs.core_indices[ib];
                let tmb = core.t1[ib * nv + im];
                if tmb == 0.0 {
                    continue;
                }
                let z_ab = z(a, b);
                if z_ab != 0.0 {
                    let sv = val_v.s2_tilde.get(1, 0, ia, val_w.v_pos, im);
                    if sv != 0.0 {
                        blk[1][4] -= phase_f(ja + jm) * tmb * z_ab * sv / 3.0;
                    }
                }
                let z_ba = z(b, a);
                if z_ba != 0.0 {
                    let sw = val_w.s2_tilde.get(1, 0, ia, val_v.v_pos, im);
                    if sw != 0.0 {
                        blk[4][1] -= phase_f(jv - jw + 1.0) * sw * z_ba * tmb / 3.0;
                    }
                }
            }
        }
    }

    // 2-1 and 1-2: <T2|D|T1> + <T1|D|T2>
    for ia in 0..nc {
        let a = cs.core_indices[ia];
        let ja = cs.orbs[a].j;
        let z_wa = z(w, a);
        let z_av = z(a, v);
        for ic in 0..nc {
            let c = cs.core_indices[ic];
            let jc = cs.orbs[c].j;
            let two_jc_p1 = 2.0 * jc + 1.0;
            for im in 0..nv {
                let tmc = core.t1[ic * nv + im];
                if tmc == 0.0 {
                    continue;
                }
                if z_wa != 0.0 && cs.orbs[a].kappa == ov.kappa {
                    let t0 = core.t2_tilde.get(0, ia, ic, val_v.v_pos, im);
                    if t0 != 0.0 {
                        blk[2][1] -= (two_jc_p1 / (2.0 * jv + 1.0)).sqrt() * t0 * z_wa * tmc;
                    }
                }
                if z_av != 0.0 && cs.orbs[a].kappa == ow.kappa {
                    let t0 = core.t2_tilde.get(0, ia, ic, val_w.v_pos, im);
                    if t0 != 0.0 {
                        blk[1][2] -= (two_jc_p1 / (2.0 * jw + 1.0)).sqrt() * tmc * z_av * t0;
                    }
                }
            }
            let twc = core.t1[ic * nv + val_w.v_pos];
            if twc != 0.0 {
                for im in 0..nv {
                    let m = cs.virt_indices[im];
                    let z_ma = z(m, a);
                    if z_ma != 0.0 {
                        let t1_val = core.t2_tilde.get(1, ic, ia, val_v.v_pos, im);
                        if t1_val != 0.0 {
                            blk[2][1] -= phase_f(jv - jw + 1.0) * t1_val * z_ma * twc / 3.0;
                        }
                    }
                }
            }
            let tvc = core.t1[ic * nv + val_v.v_pos];
            if tvc != 0.0 {
                for im in 0..nv {
                    let m = cs.virt_indices[im];
                    let jm = cs.orbs[m].j;
                    let z_am = z(a, m);
                    if z_am != 0.0 {
                        let t1_val = core.t2_tilde.get(1, ic, ia, val_w.v_pos, im);
                        if t1_val != 0.0 {
                            blk[1][2] -= phase_f(ja + jm) * tvc * z_am * t1_val / 3.0;
                        }
                    }
                }
            }
        }
    }

    // 4-4: <S2|D|S2> particle-line + hole-line (channel-blocked so wigner6j runs once per channel pair!)
    let kappas: Vec<i32> = cs.virt_pos_by_kap.keys().copied().collect();
    for &km in &kappas {
        let vm = &cs.virt_pos_by_kap[&km];
        let jm = j_from_kappa(km);
        let lm = l_from_kappa(km);
        for &kn in &kappas {
            let jn = j_from_kappa(kn);
            let ln = l_from_kappa(kn);
            if !parity.allows(lm, jm, ln, jn) {
                continue;
            }
            let vn = &cs.virt_pos_by_kap[&kn];
            let mut k_facs: Vec<(usize, f64)> = Vec::new();
            for k in 0..=cs.k_max {
                let w6 = wigner6j(jw, 1.0, jv, jn, k as f64, jm);
                if w6 != 0.0 {
                    k_facs
                        .push((k, phase_f(jw + jn + (k as f64) + 1.0) * w6 / ((2 * k + 1) as f64)));
                }
            }
            if k_facs.is_empty() {
                continue;
            }
            for &(pm, m) in vm {
                for &(pn, n) in vn {
                    let z_mn = z(m, n);
                    if z_mn == 0.0 {
                        continue;
                    }
                    let mut acc = 0.0;
                    for &(k, fac) in &k_facs {
                        let mut dot = 0.0;
                        for ia in 0..nc {
                            let row_w = ((k * nc + ia) * nv + pm) * nv;
                            let row_v = ((k * nc + ia) * nv + pn) * nv;
                            let sw_sl = &val_w.s2_tilde.data[row_w..row_w + nv];
                            let sv_sl = &val_v.s2_tilde.data[row_v..row_v + nv];
                            for ir in 0..nv {
                                dot += sw_sl[ir] * sv_sl[ir];
                            }
                        }
                        acc += fac * dot;
                    }
                    result.valence_particle += z_mn * acc;
                }
            }
        }
    }
    {
        let j_max_s = (jw.max(jv)
            + cs.core_indices.iter().map(|&c| cs.orbs[c].j).fold(0.0_f64, f64::max))
        .round() as usize;
        for j_tot in 0..=j_max_s {
            let jf = j_tot as f64;
            let two_j_p1 = (2 * j_tot + 1) as f64;
            let mut b_list = Vec::new();
            let mut a_list = Vec::new();
            for ib in 0..nc {
                let jb = cs.orbs[cs.core_indices[ib]].j;
                if jf >= (jw - jb).abs() - 1.0e-9 && jf <= jw + jb + 1.0e-9 {
                    b_list.push(ib);
                }
            }
            for ia in 0..nc {
                let ja = cs.orbs[cs.core_indices[ia]].j;
                if jf >= (jv - ja).abs() - 1.0e-9 && jf <= jv + ja + 1.0e-9 {
                    a_list.push(ia);
                }
            }
            if b_list.is_empty() || a_list.is_empty() {
                continue;
            }
            for &ib in &b_list {
                let b = cs.core_indices[ib];
                let jb = cs.orbs[b].j;
                let par_wb = (ow.l + cs.orbs[b].l) % 2;
                for &ia in &a_list {
                    let a = cs.core_indices[ia];
                    let z_ab = z(a, b);
                    if z_ab == 0.0 {
                        continue;
                    }
                    let ja = cs.orbs[a].j;
                    let w6 = wigner6j(jw, 1.0, jv, ja, jf, jb);
                    if w6 == 0.0 {
                        continue;
                    }
                    let ang_fac = -0.5 * phase_f(jv + ja + jf) * two_j_p1 * w6 * z_ab;
                    let mut sum_mn = 0.0;
                    for &km in &kappas {
                        let lm = l_from_kappa(km);
                        let jm = j_from_kappa(km);
                        let vm = &cs.virt_pos_by_kap[&km];
                        for &kn in &kappas {
                            let ln = l_from_kappa(kn);
                            if (lm + ln) % 2 != par_wb {
                                continue;
                            }
                            let jn = j_from_kappa(kn);
                            if jf < (jm - jn).abs() - 1.0e-9 || jf > jm + jn + 1.0e-9 {
                                continue;
                            }
                            let vn = &cs.virt_pos_by_kap[&kn];
                            let mut ww: Vec<(usize, f64)> = Vec::new();
                            let mut wv: Vec<(usize, f64)> = Vec::new();
                            for k in 0..=cs.k_max {
                                let w6w = wigner6j(jm, jn, jf, jb, jw, k as f64);
                                if w6w != 0.0 {
                                    ww.push((k, phase_f(jn + jw + jf + k as f64) * w6w));
                                }
                                let w6v = wigner6j(jm, jn, jf, ja, jv, k as f64);
                                if w6v != 0.0 {
                                    wv.push((k, phase_f(jn + jv + jf + k as f64) * w6v));
                                }
                            }
                            if ww.is_empty() || wv.is_empty() {
                                continue;
                            }
                            for &(pm, _) in vm {
                                for &(pn, _) in vn {
                                    let mut sw_j = 0.0;
                                    for &(k, wt) in &ww {
                                        sw_j += wt * val_w.s2_tilde.get(k, 0, ib, pm, pn);
                                    }
                                    let mut sv_j = 0.0;
                                    for &(k, wt) in &wv {
                                        sv_j += wt * val_v.s2_tilde.get(k, 0, ia, pm, pn);
                                    }
                                    sum_mn += sw_j * sv_j;
                                }
                            }
                        }
                    }
                    result.valence_hole += ang_fac * sum_mn;
                }
            }
        }
    }

    // 2-4 and 4-2: <T2|D|S2> + <S2|D|T2>
    for ia in 0..nc {
        for ib in 0..nc {
            let b = cs.core_indices[ib];
            let z_wb = z(w, b);
            let z_bv = z(b, v);
            if z_wb != 0.0 && cs.orbs[b].kappa == ov.kappa {
                let mut acc = 0.0;
                for im in 0..nv {
                    for in_ in 0..nv {
                        for k in 0..=cs.k_max {
                            let tt = core.t2_tilde.get(k, ib, ia, im, in_);
                            if tt != 0.0 {
                                let sv = val_v.s2_tilde.get(k, 0, ia, im, in_);
                                if sv != 0.0 {
                                    acc += tt * sv / ((2 * k + 1) as f64);
                                }
                            }
                        }
                    }
                }
                blk[2][4] -= 0.5 * z_wb * acc / (2.0 * jv + 1.0);
            }
            if z_bv != 0.0 && cs.orbs[b].kappa == ow.kappa {
                let mut acc = 0.0;
                for im in 0..nv {
                    for in_ in 0..nv {
                        for k in 0..=cs.k_max {
                            let tt = core.t2_tilde.get(k, ib, ia, im, in_);
                            if tt != 0.0 {
                                let sw = val_w.s2_tilde.get(k, 0, ia, im, in_);
                                if sw != 0.0 {
                                    acc += sw * tt / ((2 * k + 1) as f64);
                                }
                            }
                        }
                    }
                }
                blk[4][2] -= 0.5 * z_bv * acc / (2.0 * jw + 1.0);
            }
            for ir in 0..nv {
                let r = cs.virt_indices[ir];
                let jr = cs.orbs[r].j;
                let jb = cs.orbs[b].j;
                let z_rb = z(r, b);
                let z_br = z(b, r);
                if z_rb != 0.0 {
                    for in_ in 0..nv {
                        let tt = core.t2_tilde.get(1, ib, ia, ir, in_);
                        if tt != 0.0 {
                            let sv = val_v.s2_tilde.get(1, 0, ia, val_w.v_pos, in_);
                            if sv != 0.0 {
                                blk[2][4] += (1.0 / 9.0) * z_rb * tt * sv;
                            }
                        }
                    }
                }
                if z_br != 0.0 {
                    let ph = phase_f(jv - jw + jb + jr + 1.0) / 9.0;
                    for in_ in 0..nv {
                        let tt = core.t2_tilde.get(1, ib, ia, ir, in_);
                        if tt != 0.0 {
                            let sw = val_w.s2_tilde.get(1, 0, ia, val_v.v_pos, in_);
                            if sw != 0.0 {
                                blk[4][2] += ph * sw * z_br * tt;
                            }
                        }
                    }
                }
            }
        }
    }

    // 2-2: <T2|D|T2>_{val,conn}:
    //   (i) Pauli-blocked external-leg contractions (includes m=w and m=v spectator blocking!):
    //       -(1/[jw]) sum_{m: kap_m==kap_w} z_{mv} sum_{r,a,b,k} (1/[k]) t_k(mr;ab) t_tilde_k(wr;ab)
    //       -(1/[jv]) sum_{m: kap_m==kap_v} z_{wm} sum_{r,a,b,k} (1/[k]) t_k(vr;ab) t_tilde_k(mr;ab)
    for im in 0..nv {
        let m = cs.virt_indices[im];
        if cs.orbs[m].kappa == ow.kappa {
            let z_mv = z(m, v);
            if z_mv != 0.0 {
                let mut acc = 0.0;
                for ia in 0..nc {
                    for ib in 0..nc {
                        for ir in 0..nv {
                            for k in 0..=cs.k_max {
                                let t1 = core.t2.get(k, ia, ib, im, ir);
                                if t1 != 0.0 {
                                    let t2 = core.t2_tilde.get(k, ia, ib, val_w.v_pos, ir);
                                    if t2 != 0.0 {
                                        acc += t1 * t2 / ((2 * k + 1) as f64);
                                    }
                                }
                            }
                        }
                    }
                }
                blk[2][2] -= z_mv * acc / (2.0 * jw + 1.0);
            }
        }
        if cs.orbs[m].kappa == ov.kappa {
            let z_wm = z(w, m);
            if z_wm != 0.0 {
                let mut acc = 0.0;
                for ia in 0..nc {
                    for ib in 0..nc {
                        for ir in 0..nv {
                            for k in 0..=cs.k_max {
                                let t1 = core.t2.get(k, ia, ib, val_v.v_pos, ir);
                                if t1 != 0.0 {
                                    let t2 = core.t2_tilde.get(k, ia, ib, im, ir);
                                    if t2 != 0.0 {
                                        acc += t1 * t2 / ((2 * k + 1) as f64);
                                    }
                                }
                            }
                        }
                    }
                }
                blk[2][2] -= z_wm * acc / (2.0 * jv + 1.0);
            }
        }
    }
    //   (ii) Hole-line T2^dagger D T2:
    for ib in 0..nc {
        for im in 0..nv {
            for ia in 0..nc {
                let a = cs.core_indices[ia];
                let ja = cs.orbs[a].j;
                for ic in 0..nc {
                    let c = cs.core_indices[ic];
                    let z_ac = z(a, c);
                    if z_ac == 0.0 {
                        continue;
                    }
                    let jc = cs.orbs[c].j;
                    for k in 0..=cs.k_max {
                        let tw = core.t2_tilde.get(k, ia, ib, val_w.v_pos, im);
                        if tw == 0.0 {
                            continue;
                        }
                        let tv = core.t2_tilde.get(k, ic, ib, val_v.v_pos, im);
                        if tv == 0.0 {
                            continue;
                        }
                        let w6 = wigner6j(jw, 1.0, jv, jc, k as f64, ja);
                        if w6 != 0.0 {
                            let fac =
                                phase_f(jv + ja + (k as f64) + 1.0) * w6 / ((2 * k + 1) as f64);
                            result.core_hole += fac * z_ac * tw * tv;
                        }
                    }
                }
            }
        }
    }
    //   (iii) Virtual-line T2^dagger D T2 (J-scheme):
    {
        let j_max_c = (2.0 * cs.core_indices.iter().map(|&c| cs.orbs[c].j).fold(0.0_f64, f64::max))
            .round() as usize;
        for j_tot in 0..=j_max_c {
            let jf = j_tot as f64;
            let two_j_p1 = (2 * j_tot + 1) as f64;
            for im in 0..nv {
                let m = cs.virt_indices[im];
                let jm = cs.orbs[m].j;
                if jf < (jv - jm).abs() - 1.0e-9 || jf > jv + jm + 1.0e-9 {
                    continue;
                }
                let par_vm = (ov.l + cs.orbs[m].l) % 2;
                for in_ in 0..nv {
                    let n = cs.virt_indices[in_];
                    let z_mn = z(m, n);
                    if z_mn == 0.0 {
                        continue;
                    }
                    let jn = cs.orbs[n].j;
                    if jf < (jw - jn).abs() - 1.0e-9 || jf > jw + jn + 1.0e-9 {
                        continue;
                    }
                    let w6 = wigner6j(jw, 1.0, jv, jm, jf, jn);
                    if w6 == 0.0 {
                        continue;
                    }
                    let ang_fac = -0.5 * phase_f(jv + jm + jf) * two_j_p1 * w6 * z_mn;
                    let mut sum_ab = 0.0;
                    for ia in 0..nc {
                        let a = cs.core_indices[ia];
                        let ja = cs.orbs[a].j;
                        let la = cs.orbs[a].l;
                        for ib in 0..nc {
                            let b = cs.core_indices[ib];
                            let jb = cs.orbs[b].j;
                            let lb = cs.orbs[b].l;
                            if (la + lb) % 2 != par_vm {
                                continue;
                            }
                            if jf < (ja - jb).abs() - 1.0e-9 || jf > ja + jb + 1.0e-9 {
                                continue;
                            }
                            let mut tv_j = 0.0;
                            let mut tw_j = 0.0;
                            for k in 0..=cs.k_max {
                                let tvk = core.t2_tilde.get(k, ia, ib, val_v.v_pos, im);
                                if tvk != 0.0 {
                                    let w6v = wigner6j(jv, jm, jf, jb, ja, k as f64);
                                    if w6v != 0.0 {
                                        tv_j += phase_f(jm + ja + jf + k as f64) * w6v * tvk;
                                    }
                                }
                                let twk = core.t2_tilde.get(k, ia, ib, val_w.v_pos, in_);
                                if twk != 0.0 {
                                    let w6w = wigner6j(jw, jn, jf, jb, ja, k as f64);
                                    if w6w != 0.0 {
                                        tw_j += phase_f(jn + ja + jf + k as f64) * w6w * twk;
                                    }
                                }
                            }
                            sum_ab += tv_j * tw_j;
                        }
                    }
                    result.core_particle += ang_fac * sum_ab;
                }
            }
        }
    }

    blk[4][4] = result.valence_particle + result.valence_hole;
    blk[2][2] += result.core_hole + result.core_particle;
    result.blocks = blk;
    result
}

pub(super) fn lccsd_reduced_e1_blocks(
    cs: &CoulombSpace,
    core: &LccsdCore,
    val_w: &LccsdValence,
    val_v: &LccsdValence,
) -> ([[f64; 5]; 5], f64) {
    let result = linked_rank_one_blocks(cs, &cs.z_e1, OperatorParity::Odd, core, val_w, val_v);
    (result.blocks, result.core_particle + result.core_hole)
}

/// Evaluate the complete linked relativistic LCCSD reduced electric-dipole matrix element
/// `<w || D^{SD} || v> = D_{wv} / sqrt((1 + N_w)(1 + N_v))`, including all 20 connected
/// contractions of `(1 + T^dagger + S_w^dagger) D (1 + T + S_v)` (RPA core polarization,
/// Brueckner orbitals, and structure radiation).
///
/// Follows Safronova, Johnson & Derevianko (PRA 60, 4476, 1999) Eq. (18) with every phase
/// verified to `< 1e-11` against the direct Fock-space Slater-determinant oracle.
pub fn lccsd_reduced_e1(
    cs: &CoulombSpace,
    core: &LccsdCore,
    val_w: &LccsdValence,
    val_v: &LccsdValence,
) -> LccsdDipoleResult {
    let (blk, core_double_internal) = lccsd_reduced_e1_blocks(cs, core, val_w, val_v);
    let z_df = blk[0][0];
    let z_a = blk[0][4] + blk[4][0] + blk[0][1] + blk[1][0];
    let z_c = blk[0][3] + blk[3][0];
    let mut z_quad = 0.0;
    for row in blk.iter().skip(1) {
        for &val in row.iter().skip(1) {
            z_quad += val;
        }
    }
    let numerator = z_df + z_a + z_c + z_quad;
    let norm_factor = 1.0 / ((1.0 + val_w.norm_n_v) * (1.0 + val_v.norm_n_v)).sqrt();
    let d_sd_au = numerator * norm_factor;

    LccsdDipoleResult {
        blocks: blk,
        core_double_internal,
        z_df,
        z_core_pol: z_a,
        z_brueckner: z_c,
        z_higher_and_sr: z_quad,
        numerator,
        norm_factor,
        d_sd_au,
    }
}

/// Signed corrections in the same orbital phase convention as `<p_j || D || s>`.
#[derive(Debug, Clone)]
pub struct CcsdVertexLine {
    pub z_df: f64,
    /// Internal particle- and hole-line E1 insertions between pairs of valence or core doubles, normalized.
    pub z_sr: f64,
    /// Additional linked normalization of the common vertex beyond the singles orbital norm.
    pub z_n: f64,
    /// Ratio of full linked to external-singles normalization factors, minus one.
    pub differential_norm: f64,
    /// Normalized mixed/core terms whose topologies require further separation.
    pub unresolved: f64,
    /// CC representation of common BO and core-polarization terms, with singles normalization.
    pub common: f64,
    pub full: LccsdDipoleResult,
}

pub(super) fn partition_vertex(full: LccsdDipoleResult, w: &[f64], v: &[f64]) -> CcsdVertexLine {
    let singles_norm = |s: &[f64]| 1.0 + s.iter().map(|x| x * x).sum::<f64>();
    let orbital_factor = (singles_norm(w) * singles_norm(v)).sqrt().recip();
    let b = &full.blocks;
    // Keep the linear core response and its external-singles cross terms together.
    // The CC amplitudes are not identical to a frequency-dependent TDHF response.
    let common_raw = full.z_df
        + full.z_core_pol
        + full.z_brueckner
        + b[3][3]
        + b[3][4]
        + b[4][3]
        + b[1][3]
        + b[3][1];
    let common = orbital_factor * common_raw;
    let differential_norm = full.norm_factor / orbital_factor - 1.0;
    let sr_raw = b[4][4] + full.core_double_internal;
    let z_sr = full.norm_factor * sr_raw;
    let unresolved = full.norm_factor * (full.numerator - common_raw - sr_raw);
    CcsdVertexLine {
        z_df: full.z_df,
        z_sr,
        z_n: common * differential_norm,
        differential_norm,
        unresolved,
        common,
        full,
    }
}

#[derive(Debug, Clone)]
pub struct PrincipalCcsdVertex {
    /// Principal lines in D1, D2 order.
    pub lines: [CcsdVertexLine; 2],
    /// Core, ns, np1/2 and np3/2 iterations and final residuals.
    pub convergence: [(usize, f64); 4],
    /// Linked N for ns, np1/2, np3/2; full factor is reported on each line.
    pub linked_norms: [f64; 3],
    /// Sum of squared valence singles for ns, np1/2, np3/2.
    pub singles_norms: [f64; 3],
}

/// Evaluate the SD matrix-element functional with nonlinear CCSD amplitudes.
/// The caller supplies the DF Hamiltonian and active-space/convergence configuration.
pub fn principal_ccsd_vertex(
    df: &DiracFockAtom,
    cfg: &LccsdConfig,
) -> Result<PrincipalCcsdVertex, String> {
    if !df.scf_converged {
        return Err("DF failed to converge".into());
    }
    if cfg.l_max < 1
        || cfg.l_max > df.cfg.l_max
        || cfg.k_max < 1
        || cfg.n_virt_per_kappa == 0
        || cfg.max_iters == 0
        || !(cfg.mixing > 0.0 && cfg.mixing <= 1.0)
        || !(cfg.kernel_rank_tol > 0.0 && cfg.kernel_rank_tol < 1.0)
        || !(cfg.tol > 0.0 && cfg.tol.is_finite())
    {
        return Err("invalid CC space, iteration limit or tolerance".into());
    }
    let cs = CoulombSpace::build(df, cfg);
    let get =
        |kap| cs.lowest_valence_idx(kap).ok_or_else(|| format!("missing principal kappa={kap}"));
    let indices = [get(-1)?, get(1)?, get(-2)?];
    let core = solve_ccsd_core(&cs, cfg);
    let check = |label: &str, iterations: usize, residual: f64| {
        if residual_converged(residual, cfg.tol) {
            Ok((iterations, residual))
        } else {
            Err(format!("CCSD {label} failed after {iterations} iterations, residual={residual:e}, tolerance={:e}",cfg.tol))
        }
    };
    let c = check("core", core.core.iterations, core.core.final_residual)?;
    let [s, p1, p3] = indices.map(|i| solve_ccsd_valence(&cs, &core, i, cfg));
    let convergence = [
        c,
        check("s", s.iterations, s.final_residual)?,
        check("p1", p1.iterations, p1.final_residual)?,
        check("p3", p3.iterations, p3.final_residual)?,
    ];
    let linked_norms = [s.norm_n_v, p1.norm_n_v, p3.norm_n_v];
    if linked_norms.iter().any(|n| !n.is_finite() || *n <= -1.0) {
        return Err(format!("invalid CCSD linked norms {linked_norms:?}"));
    }
    let lines = [&p1, &p3]
        .map(|p| partition_vertex(lccsd_reduced_e1(&cs, &core.core, p, &s), &p.s1, &s.s1));
    if lines.iter().any(|l| {
        ![l.z_df, l.z_sr, l.z_n, l.common, l.unresolved, l.differential_norm, l.full.d_sd_au]
            .iter()
            .all(|x| x.is_finite())
    }) {
        return Err("non-finite CCSD E1 vertex or normalization".into());
    }
    Ok(PrincipalCcsdVertex {
        lines,
        convergence,
        linked_norms,
        singles_norms: [&s, &p1, &p3].map(|q| q.s1.iter().map(|x| x * x).sum()),
    })
}

/// Complete ab initio Tier-1 single-valence summary (DF + Breit + QED + LCCSD + RPA).
#[derive(Debug, Clone)]
pub struct Tier1MonovalentSummary {
    pub z: u32,
    pub z_net: u32,
    /// Lowest `ns_{1/2}` DF orbital energy and LCCSD total energy (`Ha`).
    pub e_s_df_au: f64,
    pub e_s_sd_au: f64,
    /// Lowest `np_{1/2}` DF orbital energy and LCCSD total energy (`Ha`).
    pub e_p1_df_au: f64,
    pub e_p1_sd_au: f64,
    /// Lowest `np_{3/2}` DF orbital energy and LCCSD total energy (`Ha`).
    pub e_p3_df_au: f64,
    pub e_p3_sd_au: f64,
    /// Principal `D1` (`ns -> np1/2`) reduced E1 dipole breakdown (`e a0`).
    pub d1: LccsdDipoleResult,
    /// Principal `D2` (`ns -> np3/2`) reduced E1 dipole breakdown (`e a0`).
    pub d2: LccsdDipoleResult,
    /// Static 4c RPA core polarizability (`a0^3`).
    pub alpha_core_au: f64,
    /// Static 4c Pauli-blocking counterterm `Delta alpha_vc` (`a0^3`).
    pub delta_alpha_vc_au: f64,
    /// Total ab initio static ground polarizability `alpha_0` (`a0^3`) using LCCSD principal
    /// dipoles/energies + 4c RPA tail + `alpha_core` + `Delta alpha_vc`.
    pub alpha0_sd_au: f64,
    /// LCCSD core convergence iterations and final amplitude residual.
    pub core_iterations: usize,
    pub core_residual: f64,
    /// LCCSD valence `(ns, np1/2, np3/2)` convergence iterations and final residuals.
    pub s_iterations: usize,
    pub s_residual: f64,
    pub p1_iterations: usize,
    pub p1_residual: f64,
    pub p3_iterations: usize,
    pub p3_residual: f64,
    /// True if core and all three valence LCCSD solves reached `cfg.tol`.
    pub lccsd_converged: bool,
}

/// Run the complete ab initio Tier-1 single-valence calculation (no empirical `lambda_l` scaling!):
/// 4c DKB Dirac-Fock (+ Breit + QED as configured in `df`) -> 4c TDHF-RPA -> LCCSD core &
/// lowest `ns, np1/2, np3/2` (+ higher `np` tail) -> principal dipoles `D1, D2` and static `alpha_0`.
pub fn run_tier1_monovalent(df: &DiracFockAtom, cfg: &LccsdConfig) -> Tier1MonovalentSummary {
    let rpa0 = Rpa4cSolution::solve(df, 1, 0.0);
    run_tier1_monovalent_with_rpa(df, &rpa0, cfg)
}

/// Same as [`run_tier1_monovalent`] but reuses a precomputed static dipole `Rpa4cSolution` (`L = 1, omega = 0`).
pub fn run_tier1_monovalent_with_rpa(
    df: &DiracFockAtom,
    rpa0: &Rpa4cSolution,
    cfg: &LccsdConfig,
) -> Tier1MonovalentSummary {
    assert_eq!(rpa0.rank_l, 1, "run_tier1_monovalent_with_rpa requires L=1 RPA");
    assert!(
        rpa0.omega_au.abs() < 1.0e-12,
        "run_tier1_monovalent_with_rpa requires static omega=0 RPA"
    );
    let cs = CoulombSpace::build(df, cfg);
    let core = solve_lccsd_core(&cs, cfg);

    let idx_s = cs.lowest_valence_idx(-1).expect("missing valence s1/2");
    let idx_p1 = cs.lowest_valence_idx(1).expect("missing valence p1/2");
    let idx_p3 = cs.lowest_valence_idx(-2).expect("missing valence p3/2");

    let val_sols: Vec<LccsdValence> = [idx_s, idx_p1, idx_p3]
        .into_par_iter()
        .map(|idx| solve_lccsd_valence(&cs, &core, idx, cfg))
        .collect();
    let [val_s, val_p1, val_p3]: [LccsdValence; 3] = val_sols.try_into().unwrap();

    let d1 = lccsd_reduced_e1(&cs, &core, &val_p1, &val_s);
    let d2 = lccsd_reduced_e1(&cs, &core, &val_p3, &val_s);

    let e_s_df = cs.orbs[idx_s].energy_au;
    let e_p1_df = cs.orbs[idx_p1].energy_au;
    let e_p3_df = cs.orbs[idx_p3].energy_au;
    let e_s_sd = e_s_df + val_s.delta_e_au;
    let e_p1_sd = e_p1_df + val_p1.delta_e_au;
    let e_p3_sd = e_p3_df + val_p3.delta_e_au;

    // Ground-state static polarizability alpha_0 = main (LCCSD ns -> np1/2, np3/2)
    // + tail (all higher virtual p1/2, p3/2 states in 4c RPA) + alpha_core + delta_alpha_vc!
    let pref = 1.0 / 3.0; // 2 / (3 * (2 * 1/2 + 1)) = 1/3
    let alpha_main = pref * d1.d_sd_au * d1.d_sd_au / (e_p1_sd - e_s_sd)
        + pref * d2.d_sd_au * d2.d_sd_au / (e_p3_sd - e_s_sd);

    let main_p_n: Vec<(i32, usize)> = vec![(1, cs.orbs[idx_p1].n), (-2, cs.orbs[idx_p3].n)];

    // Remaining high-n / continuum tail in 4c DF+RPA (using DF energies)
    let vs_df = df.lowest_valence(0, 0.5).unwrap();
    let mut alpha_tail = 0.0;
    for &kap in &[1, -2] {
        let n_occ = *df.n_core_by_kappa.get(&kap).unwrap_or(&0);
        if let Some(spec) = df.spectrum.get(&kap) {
            for m in spec.iter().skip(n_occ) {
                if main_p_n.contains(&(kap, m.n)) {
                    continue;
                }
                let de = m.energy_au - vs_df.energy_au;
                if de <= 1.0e-8 {
                    continue;
                }
                let d_bare = df.reduced_e1_df(m, vs_df);
                let d_rpa = rpa0.reduced_matrix_element(df, m, vs_df);
                alpha_tail += pref * d_bare * d_rpa / de;
            }
        }
    }

    let dvc = rpa0.delta_alpha_vc_au(df, vs_df);
    let alpha0_sd_au = alpha_main + alpha_tail + rpa0.alpha_core_au + dvc;
    let lccsd_converged = df.scf_converged
        && rpa0.converged
        && residual_converged(core.final_residual, cfg.tol)
        && residual_converged(val_s.final_residual, cfg.tol)
        && residual_converged(val_p1.final_residual, cfg.tol)
        && residual_converged(val_p3.final_residual, cfg.tol);

    Tier1MonovalentSummary {
        z: df.cfg.z,
        z_net: df.cfg.z_net,
        e_s_df_au: e_s_df,
        e_s_sd_au: e_s_sd,
        e_p1_df_au: e_p1_df,
        e_p1_sd_au: e_p1_sd,
        e_p3_df_au: e_p3_df,
        e_p3_sd_au: e_p3_sd,
        d1,
        d2,
        alpha_core_au: rpa0.alpha_core_au,
        delta_alpha_vc_au: dvc,
        alpha0_sd_au,
        core_iterations: core.iterations,
        core_residual: core.final_residual,
        s_iterations: val_s.iterations,
        s_residual: val_s.final_residual,
        p1_iterations: val_p1.iterations,
        p1_residual: val_p1.final_residual,
        p3_iterations: val_p3.iterations,
        p3_residual: val_p3.final_residual,
        lccsd_converged,
    }
}
