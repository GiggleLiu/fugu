//! Reduced fixed-amplitude one-body tensor matrix elements
//! `<Psi_f(J_f, pi_f) || Obar^(K) || Psi_i(J_i, pi_i)>`
//! between `EA-EOM-CCSDT` (`1p + 2p1h + active 3p2h`) sectors on a common closed-shell `CCSDT` reference.
//!
//! Computes `P_EA e^{-T_1-T_2-T_3} O^(K) e^{T_1+T_2+T_3} P_EA` exactly for tensor ranks `K = 1, 2`
//! (`E1`, `M1`, `E2`, and hyperfine operators).

#![allow(clippy::type_complexity, clippy::too_many_arguments)]

use crate::dcb::cc::dea::FastMap as HashMap;
use std::sync::Arc;

use anyhow::{ensure, Result};
use colmat::Mat;
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

use super::basis::{CoreT3Basis, Ea3p2hBasis};
use super::ea::EaSdtHamiltonian;
use crate::angular::{wigner6j, wigner9j};
use crate::dcb::all_order::CoulombSpace;
use crate::dcb::bspline::{j_from_kappa, l_from_kappa};
use crate::dcb::cc::basis::Single;
use crate::dcb::cc::dipole;
use crate::dcb::cc::ea::EaTensor;
use crate::dcb::cc::hbar::RadialHBar;
use crate::dcb::cc::tensor::{hat, lift, pair_norm, phase, triangle};
use crate::linalg::{matmul, matmul_tr_a};

#[inline]
fn pair_legs(cs: &CoulombSpace, a: usize, b: usize, j: usize) -> [(usize, usize, f64); 2] {
    let w0 = 1.0 / pair_norm(a, b);
    let w1 = if a == b { 0.0 } else { -phase(cs.orbs[a].j + cs.orbs[b].j - j as f64) };
    [(a, b, w0), (b, a, w1)]
}

#[inline]
fn pair_leg_count(a: usize, b: usize) -> usize {
    if a == b {
        1
    } else {
        2
    }
}

/// GEMM-factorized Term B1 block (`t2 * z * ang_sum`) in `EaSdtTensor` `3p2h <- 2p1h`.
struct Op32B1Block {
    t2_mat: Mat<f64>,
    n_cols: usize,
    peel_entries: Vec<(u32, u32, u32, f64)>,
    ang_entries: Vec<(u32, u32, u32, f64)>,
}

/// Reduced fixed-amplitude one-body tensor `Obar^(K) = e^{-T_1-T_2-T_3} O^(K) e^{T_1+T_2+T_3}`
/// between two `EA-EOM-CCSDT` sectors (`bra <- ket`).
pub(in crate::dcb::cc) struct EaSdtTensor {
    sd: EaTensor,
    n_bra_1: usize,
    n_bra_2: usize,
    n_bra_3: usize,
    n_ket_1: usize,
    n_ket_2: usize,
    n_ket_3: usize,
    /// `2p1h <- 3p2h` sparse entries `(row, col, val)` (`O_{ov}`).
    e_2_3: Vec<(u32, u32, f64)>,
    /// `3p2h <- 1p` matrix (`n_bra_3 × n_ket_1`, `-O_{ov} * T_3`).
    m_3_1: Mat<f64>,
    /// `3p2h <- 2p1h` sparse entries `(row, col, val)` (Term A `drive` + Term B2).
    e_3_2_a: Vec<(u32, u32, f64)>,
    /// `3p2h <- 2p1h` GEMM-factorized Term B1 blocks.
    b1_3_2: Vec<Op32B1Block>,
    /// `3p2h <- 3p2h` matrix entries `(row, col, val)` (`O_{vv} - O_{hh}`).
    e_3_3: Vec<(usize, usize, f64)>,
}

impl EaSdtTensor {
    /// Construct `<bra || Obar^(rank) || ket>` for a `CCSDT` reference with scalar `t3` amplitudes.
    pub(in crate::dcb::cc) fn new(
        bra: &EaSdtHamiltonian<'_>,
        ket: &EaSdtHamiltonian<'_>,
        core_t3_basis: &CoreT3Basis,
        t3: &[f64],
        rank: usize,
        reduced: &[f64],
    ) -> Result<Self> {
        ensure!(matches!(rank, 1 | 2), "expected tensor rank 1 or 2");
        let hbar = &bra.ea_sd.hbar;
        let cs = hbar.cs;
        ensure!(
            hbar.key == ket.ea_sd.hbar.key,
            "EA-CCSDT transition requires a common closed-shell CCSDT reference"
        );
        let sd = EaTensor::new(&bra.ea_sd, &ket.ea_sd, rank, reduced)?;
        let n_bra_1 = bra.ea_sd.singles.len();
        let n_bra_2 = bra.ea_sd.pairs.len();
        let n_bra_3 = bra.t3_basis.len();
        let n_ket_1 = ket.ea_sd.singles.len();
        let n_ket_2 = ket.ea_sd.pairs.len();
        let n_ket_3 = ket.t3_basis.len();
        let jb = j_from_kappa(bra.ea_sd.kappa);
        let jk = j_from_kappa(ket.ea_sd.kappa);
        let kf = rank as f64;
        if !triangle(jb, jk, kf) || (n_bra_3 == 0 && n_ket_3 == 0) {
            return Ok(Self {
                sd,
                n_bra_1,
                n_bra_2,
                n_bra_3,
                n_ket_1,
                n_ket_2,
                n_ket_3,
                e_2_3: Vec::new(),
                m_3_1: Mat::zeros(n_bra_3, n_ket_1),
                e_3_2_a: Vec::new(),
                b1_3_2: Vec::new(),
                e_3_3: Vec::new(),
            });
        }

        let z = dipole::dressed(cs, hbar.core, reduced);
        let parity = (l_from_kappa(bra.ea_sd.kappa) + l_from_kappa(ket.ea_sd.kappa)) % 2;

        // `2p1h <- 3p2h`: `O_{ov}` annihilates one particle `r` and fills one hole `h_act`.
        let e_2_3 = build_2_3(cs, &bra.ea_sd.pairs, jb, &ket.t3_basis, rank, &z);

        // `3p2h <- 1p`: disconnected `O_bar_{2p2h<-0} ⊗ I_v` + connected `-O_{ov} * T_3`.
        let m_3_1 = build_3_1(hbar, &bra.t3_basis, &ket.ea_sd.singles, core_t3_basis, t3, rank, &z);

        // `3p2h <- 2p1h`: dressed `drive = O_{vo} + [O_{ov}, T_2]` + `[[O_{ov}, T_2], R_2]`.
        let mut singles_k = Vec::new();
        for &i in &cs.core_indices {
            for &a in &cs.virt_indices {
                let (oa, oi) = (&cs.orbs[a], &cs.orbs[i]);
                if (oa.l + oi.l) % 2 == parity && triangle(oa.j, oi.j, kf) {
                    singles_k.push(Single { i, a });
                }
            }
        }
        let mut drive = Mat::<f64>::zeros(cs.orbs.len(), cs.orbs.len());
        for (s, v) in singles_k.iter().zip(dipole::right_singles(hbar, &singles_k, rank, &z)) {
            drive[(s.a, s.i)] = hat(kf) * v;
        }
        let (e_3_2_a, b1_3_2) =
            build_3_2(hbar, &bra.t3_basis, &ket.ea_sd.pairs, jk, rank, &z, &drive);

        // `3p2h <- 3p2h`: `O_{vv} - O_{hh}`.
        let e_3_3 = build_3_3(cs, &bra.t3_basis, &ket.t3_basis, rank, &z);

        Ok(Self {
            sd,
            n_bra_1,
            n_bra_2,
            n_bra_3,
            n_ket_1,
            n_ket_2,
            n_ket_3,
            e_2_3,
            m_3_1,
            e_3_2_a,
            b1_3_2,
            e_3_3,
        })
    }

    pub(in crate::dcb::cc) fn apply(&self, x: &[f64]) -> Vec<f64> {
        let n_ket_sd = self.n_ket_1 + self.n_ket_2;
        let n_bra_sd = self.n_bra_1 + self.n_bra_2;
        assert_eq!(x.len(), n_ket_sd + self.n_ket_3);
        let (x_sd, x_3) = x.split_at(n_ket_sd);
        let x2 = &x_sd[self.n_ket_1..];
        let mut y = vec![0.0; n_bra_sd + self.n_bra_3];
        let y_sd = self.sd.apply(x_sd);
        y[..n_bra_sd].copy_from_slice(&y_sd);
        for &(r, c, v) in &self.e_2_3 {
            y[self.n_bra_1 + r as usize] += v * x_3[c as usize];
        }
        if self.n_bra_3 > 0 && self.n_ket_1 > 0 {
            let xm = Mat::from_fn(self.n_ket_1, 1, |r, _| x_sd[r]);
            let ym = matmul(&self.m_3_1, &xm);
            for r in 0..self.n_bra_3 {
                y[n_bra_sd + r] += ym[(r, 0)];
            }
        }
        for &(r, c, v) in &self.e_3_2_a {
            y[n_bra_sd + r as usize] += v * x2[c as usize];
        }
        for blk in &self.b1_3_2 {
            let n_m = blk.t2_mat.ncols();
            let mut a_mat = Mat::zeros(n_m, blk.n_cols);
            for &(ket_col, m_i, col_grp, coef) in &blk.ang_entries {
                a_mat[(m_i as usize, col_grp as usize)] += coef * x2[ket_col as usize];
            }
            let y_mat = matmul(&blk.t2_mat, &a_mat);
            for &(row, pq_r, col_grp, w) in &blk.peel_entries {
                y[n_bra_sd + row as usize] += w * y_mat[(pq_r as usize, col_grp as usize)];
            }
        }
        for &(r, c, v) in &self.e_3_3 {
            y[n_bra_sd + r] += v * x_3[c];
        }
        y
    }

    pub(in crate::dcb::cc) fn apply_transpose(&self, x: &[f64]) -> Vec<f64> {
        let n_bra_sd = self.n_bra_1 + self.n_bra_2;
        let n_ket_sd = self.n_ket_1 + self.n_ket_2;
        assert_eq!(x.len(), n_bra_sd + self.n_bra_3);
        let (x_sd, x_3) = x.split_at(n_bra_sd);
        let mut y = vec![0.0; n_ket_sd + self.n_ket_3];
        let y_sd = self.sd.apply_transpose(x_sd);
        y[..n_ket_sd].copy_from_slice(&y_sd);
        for &(r, c, v) in &self.e_2_3 {
            y[n_ket_sd + c as usize] += v * x_sd[self.n_bra_1 + r as usize];
        }
        if self.n_bra_3 > 0 && self.n_ket_1 > 0 {
            let xm = Mat::from_fn(self.n_bra_3, 1, |r, _| x_3[r]);
            let ym = matmul_tr_a(&self.m_3_1, &xm);
            for r in 0..self.n_ket_1 {
                y[r] += ym[(r, 0)];
            }
        }
        for &(r, c, v) in &self.e_3_2_a {
            y[self.n_ket_1 + c as usize] += v * x_3[r as usize];
        }
        for blk in &self.b1_3_2 {
            let n_pq = blk.t2_mat.nrows();
            let mut x_mat = Mat::zeros(n_pq, blk.n_cols);
            for &(row, pq_r, col_grp, w) in &blk.peel_entries {
                x_mat[(pq_r as usize, col_grp as usize)] += w * x_3[row as usize];
            }
            let b_mat = matmul_tr_a(&blk.t2_mat, &x_mat);
            for &(ket_col, m_i, col_grp, coef) in &blk.ang_entries {
                y[self.n_ket_1 + ket_col as usize] +=
                    coef * b_mat[(m_i as usize, col_grp as usize)];
            }
        }
        for &(r, c, v) in &self.e_3_3 {
            y[n_ket_sd + c] += v * x_3[r];
        }
        y
    }

    #[cfg(test)]
    pub(in crate::dcb::cc) fn moment(&self, left: &[f64], right: &[f64]) -> f64 {
        let y = self.apply(right);
        assert_eq!(left.len(), y.len());
        left.iter().zip(y).map(|(l, v)| l * v).sum()
    }

    /// Matrix-free reduced matrix element `<left || Obar^(rank) || right>` avoiding building
    /// `EaSdtTensor` blocks. Exact match to `EaSdtTensor::new(...).moment(left, right)`.
    pub(in crate::dcb::cc) fn moment_direct(
        bra: &EaSdtHamiltonian<'_>,
        ket: &EaSdtHamiltonian<'_>,
        core_t3_basis: &CoreT3Basis,
        t3: &[f64],
        rank: usize,
        reduced: &[f64],
        left: &[f64],
        right: &[f64],
    ) -> Result<f64> {
        ensure!(matches!(rank, 1 | 2), "expected tensor rank 1 or 2");
        let hbar = &bra.ea_sd.hbar;
        let cs = hbar.cs;
        ensure!(
            hbar.key == ket.ea_sd.hbar.key,
            "EA-CCSDT transition requires a common closed-shell CCSDT reference"
        );
        let n_bra_1 = bra.ea_sd.singles.len();
        let n_bra_2 = bra.ea_sd.pairs.len();
        let n_bra_sd = n_bra_1 + n_bra_2;
        let n_bra_3 = bra.t3_basis.len();
        let n_ket_1 = ket.ea_sd.singles.len();
        let n_ket_2 = ket.ea_sd.pairs.len();
        let n_ket_sd = n_ket_1 + n_ket_2;
        let n_ket_3 = ket.t3_basis.len();
        ensure!(left.len() == n_bra_sd + n_bra_3, "bra vector length mismatch");
        ensure!(right.len() == n_ket_sd + n_ket_3, "ket vector length mismatch");

        let (l_sd, l3) = left.split_at(n_bra_sd);
        let (_l1, l2) = l_sd.split_at(n_bra_1);
        let (r_sd, r3) = right.split_at(n_ket_sd);
        let (r1, r2) = r_sd.split_at(n_ket_1);

        let prof = super::sdt_prof();
        let tp_start = prof.then(std::time::Instant::now);
        let mut total = EaTensor::new(&bra.ea_sd, &ket.ea_sd, rank, reduced)?.moment(l_sd, r_sd);
        let tp_sd = prof.then(std::time::Instant::now);
        let jb = j_from_kappa(bra.ea_sd.kappa);
        let jk = j_from_kappa(ket.ea_sd.kappa);
        let kf = rank as f64;
        if !triangle(jb, jk, kf) || (n_bra_3 == 0 && n_ket_3 == 0) {
            return Ok(total);
        }

        let z = dipole::dressed(cs, hbar.core, reduced);
        let parity = (l_from_kappa(bra.ea_sd.kappa) + l_from_kappa(ket.ea_sd.kappa)) % 2;

        // 1. `2p1h <- 3p2h`: direct dot product over nonzero `r3`.
        let tp_b23_s = prof.then(std::time::Instant::now);
        if n_bra_2 > 0 && n_ket_3 > 0 {
            let p_idx: HashMap<(usize, usize, usize, usize), usize> = bra
                .ea_sd
                .pairs
                .iter()
                .enumerate()
                .map(|(k, p)| ((p.i, p.a, p.b, p.jp), k))
                .collect();
            let we = phase(jb - jk) * hat(jk) / hat(kf);
            for (col, st) in ket.t3_basis.states.iter().enumerate() {
                let rv = r3[col];
                if rv == 0.0 {
                    continue;
                }
                let p_tr = &ket.t3_basis.particles[st.p_idx];
                let hp = ket.t3_basis.hole_pairs[st.h_idx];
                let big_p = 0.5 * f64::from(p_tr.j2);
                let big_h = hp.jh as f64;
                let legs = pair_legs(cs, hp.i, hp.j, hp.jh);
                let n_legs = pair_leg_count(hp.i, hp.j);
                let mut acc = 0.0;
                for pp in &p_tr.peel {
                    let jp = pp.j as f64;
                    let jr = cs.orbs[pp.spectator].j;
                    for &(h_act, h_spec, wh) in &legs[..n_legs] {
                        let zv = z[(h_act, pp.spectator)];
                        if zv == 0.0 {
                            continue;
                        }
                        let jha = cs.orbs[h_act].j;
                        let jhs = cs.orbs[h_spec].j;
                        if !triangle(jr, jha, kf) {
                            continue;
                        }
                        if let Some(&row) = p_idx.get(&(h_spec, pp.p, pp.q, pp.j)) {
                            let lv = l2[row];
                            if lv != 0.0 {
                                let ang =
                                    recouple_ov_3_to_2(jp, jr, big_p, jha, jhs, big_h, jb, jk, kf);
                                acc += lv * pp.weight * wh * zv * ang * we;
                            }
                        }
                    }
                }
                total += rv * acc;
            }
        }

        // 2. `3p2h <- 1p`: accumulate weights per unique `o2` key before computing `o2_val`.
        let tp_b31_s = prof.then(std::time::Instant::now);
        if n_bra_3 > 0 && n_ket_1 > 0 {
            let s_idx: HashMap<usize, usize> =
                ket.ea_sd.singles.iter().enumerate().map(|(i, &o)| (o, i)).collect();
            let mut l_o2: HashMap<(usize, usize, usize, usize, usize, usize), f64> =
                HashMap::default();
            for (row, st) in bra.t3_basis.states.iter().enumerate() {
                let lv = l3[row];
                if lv == 0.0 {
                    continue;
                }
                let p_tr = &bra.t3_basis.particles[st.p_idx];
                let hp = bra.t3_basis.hole_pairs[st.h_idx];
                let big_p = 0.5 * f64::from(p_tr.j2);
                let big_h = hp.jh as f64;
                for pp in &p_tr.peel {
                    let Some(&col) = s_idx.get(&pp.spectator) else { continue };
                    let rv = r1[col];
                    if rv == 0.0 {
                        continue;
                    }
                    let jp = pp.j as f64;
                    let jv = cs.orbs[pp.spectator].j;
                    let rec = phase(big_p + big_h - jb)
                        * hat(big_p)
                        * hat(jb)
                        * wigner6j(jp, jv, big_p, jb, big_h, kf);
                    if rec != 0.0 {
                        *l_o2.entry((pp.p, pp.q, pp.j, hp.i, hp.j, hp.jh)).or_insert(0.0) +=
                            lv * rv * pp.weight * rec;
                    }
                }
            }
            let has_t3 = !core_t3_basis.is_empty() && t3.iter().any(|&v| v != 0.0);
            if !l_o2.is_empty() {
                let mut o2_t3_map: HashMap<(usize, usize, usize, usize, usize, usize), f64> =
                    HashMap::default();
                if has_t3 {
                    for (t3_idx, st) in core_t3_basis.states.iter().enumerate() {
                        let tv = t3[t3_idx];
                        if tv == 0.0 {
                            continue;
                        }
                        let p_tr = &core_t3_basis.particles[st.p_idx];
                        let h_tr = &core_t3_basis.holes[st.h_idx];
                        let big_j = 0.5 * f64::from(p_tr.j2);
                        for pp in &p_tr.peel {
                            let jp = pp.j as f64;
                            let jc = cs.orbs[pp.spectator].j;
                            for hh in &h_tr.peel {
                                let jh = hh.j as f64;
                                if !triangle(jp, jh, kf) {
                                    continue;
                                }
                                let zv = z[(hh.spectator, pp.spectator)];
                                if zv == 0.0 {
                                    continue;
                                }
                                let jha = cs.orbs[hh.spectator].j;
                                if !triangle(jc, jha, kf) {
                                    continue;
                                }
                                let w = -tv
                                    * pp.weight
                                    * hh.weight
                                    * zv
                                    * phase(jh + big_j - jha)
                                    * hat(big_j)
                                    * wigner6j(jp, jc, big_j, jha, jh, kf);
                                if w != 0.0 {
                                    *o2_t3_map
                                        .entry((pp.p, pp.q, pp.j, hh.p, hh.q, hh.j))
                                        .or_insert(0.0) += w;
                                }
                            }
                        }
                    }
                }
                for (&(p, q, jp, i, j, jh), &wt) in &l_o2 {
                    if wt == 0.0 {
                        continue;
                    }
                    let jpf = jp as f64;
                    let jhf = jh as f64;
                    let mut val = *o2_t3_map.get(&(p, q, jp, i, j, jh)).unwrap_or(&0.0);
                    if triangle(jpf, jhf, kf) {
                        let p_legs = pair_legs(cs, p, q, jp);
                        let n_pl = pair_leg_count(p, q);
                        for &(a, s, wa) in &p_legs[..n_pl] {
                            let ja = cs.orbs[a].j;
                            let js = cs.orbs[s].j;
                            for &b in &cs.virt_indices {
                                let zv = z[(a, b)];
                                if zv == 0.0 {
                                    continue;
                                }
                                let jb_o = cs.orbs[b].j;
                                if !triangle(ja, jb_o, kf) || !triangle(jb_o, js, jhf) {
                                    continue;
                                }
                                let t2 = hbar.ladders.t2(jh, b, s, i, j) / pair_norm(b, s);
                                if t2 != 0.0 {
                                    val += wa * zv * t2 * lift(ja, jb_o, js, jpf, jhf, kf);
                                }
                            }
                        }
                        let h_legs = pair_legs(cs, i, j, jh);
                        let n_hl = pair_leg_count(i, j);
                        for &(i1, s, wi) in &h_legs[..n_hl] {
                            let ji1 = cs.orbs[i1].j;
                            let js = cs.orbs[s].j;
                            for &h1 in &cs.core_indices {
                                let zv = z[(h1, i1)];
                                if zv == 0.0 {
                                    continue;
                                }
                                let jh1 = cs.orbs[h1].j;
                                if !triangle(jh1, ji1, kf) || !triangle(jh1, js, jpf) {
                                    continue;
                                }
                                let t2 = hbar.ladders.t2(jp, p, q, h1, s) / pair_norm(h1, s);
                                if t2 != 0.0 {
                                    val -= wi * zv * t2 * lift(jh1, ji1, js, jpf, jhf, kf);
                                }
                            }
                        }
                    }
                    total += wt * val;
                }
            }
            if has_t3 {
                let p_map: HashMap<([usize; 3], i32, u32), usize> = core_t3_basis
                    .particles
                    .iter()
                    .enumerate()
                    .map(|(i, p)| ((p.shells, p.j2, p.mult), i))
                    .collect();
                let p_bra_to_core: Vec<Option<usize>> = bra
                    .t3_basis
                    .particles
                    .iter()
                    .map(|p| p_map.get(&(p.shells, p.j2, p.mult)).copied())
                    .collect();
                let mut h_by_pair: HashMap<(usize, usize, usize), Vec<(usize, usize, f64)>> =
                    HashMap::default();
                for (hi, h_tr) in core_t3_basis.holes.iter().enumerate() {
                    for hh in &h_tr.peel {
                        h_by_pair.entry((hh.p, hh.q, hh.j)).or_default().push((
                            hi,
                            hh.spectator,
                            hh.weight,
                        ));
                    }
                }
                let inv_hjb = 1.0 / hat(jb);
                for (row, st) in bra.t3_basis.states.iter().enumerate() {
                    let lv = l3[row];
                    if lv == 0.0 {
                        continue;
                    }
                    let Some(p_core_idx) = p_bra_to_core[st.p_idx] else { continue };
                    let hp = bra.t3_basis.hole_pairs[st.h_idx];
                    let Some(h_list) = h_by_pair.get(&(hp.i, hp.j, hp.jh)) else { continue };
                    let mut acc = 0.0;
                    for &(h_core_idx, h_act, wh) in h_list {
                        if cs.orbs[h_act].kappa != bra.t3_basis.kappa {
                            continue;
                        }
                        let Some(t3_idx) = core_t3_basis.get_index(p_core_idx, h_core_idx) else {
                            continue;
                        };
                        let tv = t3[t3_idx];
                        if tv == 0.0 {
                            continue;
                        }
                        for (col, &v_orb) in ket.ea_sd.singles.iter().enumerate() {
                            let rv = r1[col];
                            if rv != 0.0 {
                                let zv = z[(h_act, v_orb)];
                                if zv != 0.0 {
                                    acc += rv * tv * wh * zv * inv_hjb;
                                }
                            }
                        }
                    }
                    total += lv * acc;
                }
            }
        }

        // 3. `3p2h <- 2p1h`: Term A (`drive`), Term B2 (`tz`), and decoupled 2-stage Term B1.
        let tp_b32_s = prof.then(std::time::Instant::now);
        if n_bra_3 > 0 && n_ket_2 > 0 {
            let mut singles_k = Vec::new();
            for &i in &cs.core_indices {
                for &a in &cs.virt_indices {
                    let (oa, oi) = (&cs.orbs[a], &cs.orbs[i]);
                    if (oa.l + oi.l) % 2 == parity && triangle(oa.j, oi.j, kf) {
                        singles_k.push(Single { i, a });
                    }
                }
            }
            let mut drive = Mat::<f64>::zeros(cs.orbs.len(), cs.orbs.len());
            for (s, v) in singles_k.iter().zip(dipole::right_singles(hbar, &singles_k, rank, &z)) {
                drive[(s.a, s.i)] = hat(kf) * v;
            }
            let p_idx: HashMap<(usize, usize, usize, usize), usize> = ket
                .ea_sd
                .pairs
                .iter()
                .enumerate()
                .map(|(k, p)| ((p.i, p.a, p.b, p.jp), k))
                .collect();

            // Factorized Term B2 intermediate `tz`.
            let mut tz: HashMap<(usize, usize, usize, usize, usize), Vec<(usize, f64)>> =
                HashMap::default();
            for hp in &bra.t3_basis.hole_pairs {
                for &r in &cs.virt_indices {
                    for &l in &cs.core_indices {
                        let jl = cs.orbs[l].j;
                        let mut by_je2: HashMap<usize, f64> = HashMap::default();
                        for &e in &cs.virt_indices {
                            let zv = z[(l, e)];
                            if zv == 0.0 {
                                continue;
                            }
                            let je = cs.orbs[e].j;
                            if !triangle(jl, je, kf) {
                                continue;
                            }
                            let t2 = hbar.ladders.t2(hp.jh, e, r, hp.i, hp.j);
                            if t2 == 0.0 {
                                continue;
                            }
                            let je2 = (2.0 * je).round() as usize;
                            *by_je2.entry(je2).or_insert(0.0) += (t2 / pair_norm(e, r)) * zv;
                        }
                        let list: Vec<(usize, f64)> =
                            by_je2.into_iter().filter(|&(_, v)| v != 0.0).collect();
                        if !list.is_empty() {
                            tz.insert((hp.jh, hp.i, hp.j, r, l), list);
                        }
                    }
                }
            }

            // Stage 1 of Term B1 (ket): contract `r2` into `r_tilde[(h_spec, r_orb, m_orb, jov_i)]`.
            let mut r_tilde: HashMap<(usize, usize, usize, usize), f64> = HashMap::default();
            for (col, p) in ket.ea_sd.pairs.iter().enumerate() {
                let rv = r2[col];
                if rv == 0.0 {
                    continue;
                }
                let jif = p.jp as f64;
                let jhs = cs.orbs[p.i].j;
                let legs: [(usize, usize, f64); 2] = if p.a == p.b {
                    [(p.a, p.a, std::f64::consts::SQRT_2), (0, 0, 0.0)]
                } else {
                    [(p.a, p.b, 1.0), (p.b, p.a, -phase(cs.orbs[p.b].j + cs.orbs[p.a].j - jif))]
                };
                let n_legs = if p.a == p.b { 1 } else { 2 };
                for &(r_orb, d, pair_w) in &legs[..n_legs] {
                    let jr = cs.orbs[r_orb].j;
                    let jd = cs.orbs[d].j;
                    for &m_orb in &cs.core_indices {
                        let zv = z[(m_orb, d)];
                        if zv == 0.0 {
                            continue;
                        }
                        let jm = cs.orbs[m_orb].j;
                        if !triangle(jm, jd, kf) {
                            continue;
                        }
                        let jov_lo = (jr - jm).abs().max((jb - jhs).abs()).round() as usize;
                        let jov_hi = (jr + jm).min(jb + jhs).round() as usize;
                        for jov_i in jov_lo..=jov_hi {
                            let jov = jov_i as f64;
                            let swap_rm = phase(jr + jd - jif + jr + jm - jov);
                            let c_o = -swap_rm
                                * lift(jm, jd, jr, jov, jif, kf)
                                * lift(jov, jif, jhs, jb, jk, kf);
                            let w = rv * pair_w * zv * c_o;
                            if w != 0.0 {
                                *r_tilde.entry((p.i, r_orb, m_orb, jov_i)).or_insert(0.0) += w;
                            }
                        }
                    }
                }
            }

            // Stage 2 of Term B1 (bra) + Terms A and B2 (parallelized with angular caches).
            let eval_b32_row = |l_b1_pq: &mut HashMap<
                (usize, usize, i32, usize, usize, usize),
                HashMap<(usize, usize), f64>,
            >,
                                w9_cache: &mut HashMap<u64, f64>,
                                w6_cache: &mut HashMap<u64, f64>,
                                row: usize,
                                st: &super::basis::Ea3p2hState|
             -> f64 {
                let lv = l3[row];
                if lv == 0.0 {
                    return 0.0;
                }
                let p_tr = &bra.t3_basis.particles[st.p_idx];
                let hp = bra.t3_basis.hole_pairs[st.h_idx];
                let big_p = 0.5 * f64::from(p_tr.j2);
                let big_h = hp.jh as f64;
                let legs = pair_legs(cs, hp.i, hp.j, hp.jh);
                let n_legs = pair_leg_count(hp.i, hp.j);
                let mut acc = 0.0;
                for pp in &p_tr.peel {
                    let jp = pp.j as f64;
                    let jr = cs.orbs[pp.spectator].j;
                    let jr2 = (2.0 * jr).round() as u8;
                    for &(h_act, h_spec, wh) in &legs[..n_legs] {
                        let dv = drive[(pp.spectator, h_act)];
                        if dv != 0.0 {
                            let jha = cs.orbs[h_act].j;
                            let jhs = cs.orbs[h_spec].j;
                            if triangle(jr, jha, kf) {
                                if let Some(&col) = p_idx.get(&(h_spec, pp.p, pp.q, pp.j)) {
                                    let rv = r2[col];
                                    if rv != 0.0 {
                                        let key = u64::from_ne_bytes([
                                            pp.j as u8,
                                            jr2,
                                            p_tr.j2 as u8,
                                            (2.0 * jha).round() as u8,
                                            (2.0 * jhs).round() as u8,
                                            hp.jh as u8,
                                            0,
                                            0,
                                        ]);
                                        let ang = *w9_cache.entry(key).or_insert_with(|| {
                                            recouple_vo_2_to_3(
                                                jp, jr, big_p, jha, jhs, big_h, jk, jb, kf,
                                            )
                                        });
                                        acc += rv * pp.weight * wh * dv * ang;
                                    }
                                }
                            }
                        }
                        if !r_tilde.is_empty() {
                            *l_b1_pq
                                .entry((pp.j, h_act, p_tr.j2, hp.jh, h_spec, pp.spectator))
                                .or_default()
                                .entry((pp.p, pp.q))
                                .or_insert(0.0) += lv * pp.weight * wh;
                        }
                    }
                    for &l in &cs.core_indices {
                        let Some(&col) = p_idx.get(&(l, pp.p, pp.q, pp.j)) else { continue };
                        let rv = r2[col];
                        if rv == 0.0 {
                            continue;
                        }
                        let Some(je_list) = tz.get(&(hp.jh, hp.i, hp.j, pp.spectator, l)) else {
                            continue;
                        };
                        let jl = cs.orbs[l].j;
                        let jl2 = (2.0 * jl).round() as u8;
                        let swap_jp = phase(jp + jl - jk);
                        let mut sum = 0.0;
                        for &(je2, tzv) in je_list {
                            let key = u64::from_ne_bytes([
                                pp.j as u8,
                                jr2,
                                p_tr.j2 as u8,
                                hp.jh as u8,
                                jl2,
                                je2 as u8,
                                0,
                                0,
                            ]);
                            let ang = *w6_cache.entry(key).or_insert_with(|| {
                                let je = 0.5 * je2 as f64;
                                let r_t2 = phase(jp + jr + big_h + jb)
                                    * hat(big_p)
                                    * hat(big_h)
                                    * wigner6j(jp, jr, big_p, big_h, jb, je);
                                let c_o = swap_jp
                                    * phase(jp + je - jb)
                                    * phase(jl - je + kf)
                                    * lift(je, jl, jp, jb, jk, kf);
                                r_t2 * c_o
                            });
                            sum += tzv * ang;
                        }
                        acc += rv * pp.weight * sum;
                    }
                }
                lv * acc
            };
            #[cfg(not(target_arch = "wasm32"))]
            let (b32_acc, l_b1_pq) = {
                let (acc_sum, map, _, _) = bra
                    .t3_basis
                    .states
                    .par_iter()
                    .enumerate()
                    .fold(
                        || {
                            (
                                0.0_f64,
                                HashMap::default(),
                                HashMap::<u64, f64>::default(),
                                HashMap::<u64, f64>::default(),
                            )
                        },
                        |(mut s, mut m, mut w9, mut w6), (row, st)| {
                            s += eval_b32_row(&mut m, &mut w9, &mut w6, row, st);
                            (s, m, w9, w6)
                        },
                    )
                    .reduce(
                        || (0.0_f64, HashMap::default(), HashMap::default(), HashMap::default()),
                        |(s1, mut m1, w9, w6), (s2, m2, _, _)| {
                            for (k, inner2) in m2 {
                                let inner1: &mut HashMap<(usize, usize), f64> =
                                    m1.entry(k).or_default();
                                for (pq, v) in inner2 {
                                    *inner1.entry(pq).or_insert(0.0) += v;
                                }
                            }
                            (s1 + s2, m1, w9, w6)
                        },
                    );
                (acc_sum, map)
            };
            #[cfg(target_arch = "wasm32")]
            let (b32_acc, l_b1_pq) = {
                let mut acc_sum = 0.0_f64;
                let mut map = HashMap::default();
                let mut w9 = HashMap::<u64, f64>::default();
                let mut w6 = HashMap::<u64, f64>::default();
                for (row, st) in bra.t3_basis.states.iter().enumerate() {
                    acc_sum += eval_b32_row(&mut map, &mut w9, &mut w6, row, st);
                }
                (acc_sum, map)
            };
            total += b32_acc;
            if !r_tilde.is_empty() && !l_b1_pq.is_empty() {
                let eval_l_b1 = |(&(jp_i, h_act, p_j2, hp_jh, h_spec, r_orb), pq_map): (
                    &(usize, usize, i32, usize, usize, usize),
                    &HashMap<(usize, usize), f64>,
                )|
                 -> f64 {
                    let jp = jp_i as f64;
                    let big_p = 0.5 * f64::from(p_j2);
                    let big_h = hp_jh as f64;
                    let jr = cs.orbs[r_orb].j;
                    let jha = cs.orbs[h_act].j;
                    let jhs = cs.orbs[h_spec].j;
                    let mut s_acc = 0.0;
                    for &m_orb in &cs.core_indices {
                        if m_orb == h_act && !jp_i.is_multiple_of(2) {
                            continue;
                        }
                        let jm = cs.orbs[m_orb].j;
                        if !triangle(jha, jm, jp) {
                            continue;
                        }
                        let jov_lo = (jr - jm).abs().max((jb - jhs).abs()).round() as usize;
                        let jov_hi = (jr + jm).min(jb + jhs).round() as usize;
                        let mut ang_r = 0.0;
                        for jov_i in jov_lo..=jov_hi {
                            let Some(&rt) = r_tilde.get(&(h_spec, r_orb, m_orb, jov_i)) else {
                                continue;
                            };
                            let jov = jov_i as f64;
                            let rec_hole = phase(big_p + jha + jhs + jb)
                                * hat(jov)
                                * hat(big_h)
                                * wigner6j(big_p, jha, jov, jhs, jb, big_h);
                            let rec_3p1h = phase(1.0 + jha + jov - big_p)
                                * hat(big_p)
                                * hat(jm)
                                * wigner6j(jr, jp, big_p, jha, jov, jm);
                            let ea_v = -hat(jp) / hat(jm);
                            ang_r += rt * rec_hole * rec_3p1h * ea_v;
                        }
                        if ang_r == 0.0 {
                            continue;
                        }
                        let pn = pair_norm(h_act, m_orb);
                        let mut lt2 = 0.0;
                        for (&(p, q), &lpq) in pq_map {
                            lt2 += lpq * hbar.ladders.t2(jp_i, p, q, h_act, m_orb);
                        }
                        s_acc += (lt2 / pn) * ang_r;
                    }
                    s_acc
                };
                #[cfg(not(target_arch = "wasm32"))]
                {
                    total += l_b1_pq.par_iter().map(eval_l_b1).sum::<f64>();
                }
                #[cfg(target_arch = "wasm32")]
                {
                    total += l_b1_pq.iter().map(eval_l_b1).sum::<f64>();
                }
            }
        }

        // 4. `3p2h <- 3p2h`: factorized `O_{vv}` via per-`(jp, jh)` `B^T K` GEMMs and `-O_{hh}`.
        let tp_vv_s = prof.then(std::time::Instant::now);
        let mut tp_hh_s = None;
        if n_bra_3 > 0 && n_ket_3 > 0 {
            let nv = cs.virt_indices.len();
            let mut h_map: HashMap<(usize, usize, usize), usize> = HashMap::default();
            for (hi, hp) in ket.t3_basis.hole_pairs.iter().enumerate() {
                h_map.insert((hp.i, hp.j, hp.jh), hi);
            }
            let b_hi_to_k: Vec<Option<usize>> = bra
                .t3_basis
                .hole_pairs
                .iter()
                .map(|hp| h_map.get(&(hp.i, hp.j, hp.jh)).copied())
                .collect();

            let mut b_j2_list: Vec<i32> = Vec::new();
            let mut b_j2_id_by_p: Vec<usize> = Vec::with_capacity(bra.t3_basis.particles.len());
            for p in bra.t3_basis.particles.iter() {
                let id = match b_j2_list.iter().position(|&x| x == p.j2) {
                    Some(i) => i,
                    None => {
                        let i = b_j2_list.len();
                        b_j2_list.push(p.j2);
                        i
                    }
                };
                b_j2_id_by_p.push(id);
            }
            let mut k_j2_list: Vec<i32> = Vec::new();
            let mut k_j2_id_by_p: Vec<usize> = Vec::with_capacity(ket.t3_basis.particles.len());
            for p in ket.t3_basis.particles.iter() {
                let id = match k_j2_list.iter().position(|&x| x == p.j2) {
                    Some(i) => i,
                    None => {
                        let i = k_j2_list.len();
                        k_j2_list.push(p.j2);
                        i
                    }
                };
                k_j2_id_by_p.push(id);
            }
            let n_bj2 = b_j2_list.len();
            let n_kj2 = k_j2_list.len();
            let n_bcol = n_bj2 * nv;
            let n_kcol = n_kj2 * nv;

            // Precompute nonzero `(rb_pos, rk_pos, zv)` entries of `z`.
            let z_nz: Vec<(usize, usize, f64)> = {
                let mut v = Vec::new();
                for (rb_pos, &rb) in cs.virt_indices.iter().enumerate() {
                    let jrb = cs.orbs[rb].j;
                    for (rk_pos, &rk) in cs.virt_indices.iter().enumerate() {
                        let zv = z[(rb, rk)];
                        if zv != 0.0 && triangle(jrb, cs.orbs[rk].j, kf) {
                            v.push((rb_pos, rk_pos, zv));
                        }
                    }
                }
                v
            };

            let mut ket_by_jp_jh: HashMap<
                (usize, usize),
                Vec<(usize, usize, usize, usize, usize, f64)>,
            > = HashMap::default();
            for (col, st) in ket.t3_basis.states.iter().enumerate() {
                let rv = r3[col];
                if rv == 0.0 {
                    continue;
                }
                let k_j2_id = k_j2_id_by_p[st.p_idx];
                let jh = ket.t3_basis.hole_pairs[st.h_idx].jh;
                let kp = &ket.t3_basis.particles[st.p_idx];
                for pp in &kp.peel {
                    ket_by_jp_jh.entry((pp.j, jh)).or_default().push((
                        st.h_idx,
                        pp.p,
                        pp.q,
                        k_j2_id,
                        hbar.pos[pp.spectator],
                        rv * pp.weight,
                    ));
                }
            }
            let mut bra_by_jp_jh: HashMap<
                (usize, usize),
                Vec<(usize, usize, usize, usize, usize, f64)>,
            > = HashMap::default();
            for (row, st) in bra.t3_basis.states.iter().enumerate() {
                let lv = l3[row];
                if lv == 0.0 {
                    continue;
                }
                let Some(k_hi) = b_hi_to_k[st.h_idx] else { continue };
                let b_j2_id = b_j2_id_by_p[st.p_idx];
                let jh = bra.t3_basis.hole_pairs[st.h_idx].jh;
                let bp = &bra.t3_basis.particles[st.p_idx];
                for pp in &bp.peel {
                    let key = (pp.j, jh);
                    if ket_by_jp_jh.contains_key(&key) {
                        bra_by_jp_jh.entry(key).or_default().push((
                            k_hi,
                            pp.p,
                            pp.q,
                            b_j2_id,
                            hbar.pos[pp.spectator],
                            lv * pp.weight,
                        ));
                    }
                }
            }
            let vv_work: Vec<_> = bra_by_jp_jh
                .into_iter()
                .filter_map(|(key, b_list)| {
                    let k_list = ket_by_jp_jh.remove(&key)?;
                    Some((key, b_list, k_list))
                })
                .collect();
            let eval_vv_grp = |((jp_i, jh_i), b_list, k_list): (
                (usize, usize),
                Vec<(usize, usize, usize, usize, usize, f64)>,
                Vec<(usize, usize, usize, usize, usize, f64)>,
            )|
             -> f64 {
                let mut k_rows: HashMap<(usize, usize, usize), usize> = HashMap::default();
                for &(k_hi, p, q, _, _, _) in &k_list {
                    let next = k_rows.len();
                    k_rows.entry((k_hi, p, q)).or_insert(next);
                }
                let mut common_map: HashMap<(usize, usize, usize), usize> = HashMap::default();
                for &(k_hi, p, q, _, _, _) in &b_list {
                    if k_rows.contains_key(&(k_hi, p, q)) {
                        let next = common_map.len();
                        common_map.entry((k_hi, p, q)).or_insert(next);
                    }
                }
                let n_rows = common_map.len();
                if n_rows == 0 {
                    return 0.0;
                }
                let mut b_mat = colmat::Mat::zeros(n_rows, n_bcol);
                for (k_hi, p, q, b_j2_id, rb_pos, w) in b_list {
                    if let Some(&r_i) = common_map.get(&(k_hi, p, q)) {
                        b_mat[(r_i, b_j2_id * nv + rb_pos)] += w;
                    }
                }
                let mut k_mat = colmat::Mat::zeros(n_rows, n_kcol);
                for (k_hi, p, q, k_j2_id, rk_pos, w) in k_list {
                    if let Some(&r_i) = common_map.get(&(k_hi, p, q)) {
                        k_mat[(r_i, k_j2_id * nv + rk_pos)] += w;
                    }
                }
                let bk = crate::linalg::matmul_tr_a(&b_mat, &k_mat);
                let jp = jp_i as f64;
                let big_h = jh_i as f64;
                let mut acc = 0.0;
                for (bi, &b_j2) in b_j2_list.iter().enumerate() {
                    let p_b = 0.5 * f64::from(b_j2);
                    let b_off = bi * nv;
                    for (ki, &k_j2) in k_j2_list.iter().enumerate() {
                        let p_k = 0.5 * f64::from(k_j2);
                        if !triangle(p_b, p_k, kf) {
                            continue;
                        }
                        let l_out = lift(p_b, p_k, big_h, jb, jk, kf);
                        if l_out == 0.0 {
                            continue;
                        }
                        let k_off = ki * nv;
                        for &(rb_pos, rk_pos, zv) in &z_nz {
                            let bkv = bk[(b_off + rb_pos, k_off + rk_pos)];
                            if bkv == 0.0 {
                                continue;
                            }
                            let jrb = cs.orbs[cs.virt_indices[rb_pos]].j;
                            let jrk = cs.orbs[cs.virt_indices[rk_pos]].j;
                            let swap_p = phase(jp + jrb - p_b + jp + jrk - p_k);
                            acc += bkv * swap_p * zv * lift(jrb, jrk, jp, p_b, p_k, kf) * l_out;
                        }
                    }
                }
                acc
            };
            #[cfg(not(target_arch = "wasm32"))]
            {
                total += vv_work.into_par_iter().map(eval_vv_grp).sum::<f64>();
            }
            #[cfg(target_arch = "wasm32")]
            {
                total += vv_work.into_iter().map(eval_vv_grp).sum::<f64>();
            }

            // `-O_{hh}` grouped by `(b_hi, k_hi, p_j2)`.
            tp_hh_s = prof.then(std::time::Instant::now);
            let p_b_to_k: Vec<Option<usize>> =
                if Arc::ptr_eq(&bra.t3_basis.particles, &ket.t3_basis.particles) {
                    (0..bra.t3_basis.particles.len()).map(Some).collect()
                } else {
                    let k_map: HashMap<([usize; 3], i32, u32), usize> = ket
                        .t3_basis
                        .particles
                        .iter()
                        .enumerate()
                        .map(|(i, p)| ((p.shells, p.j2, p.mult), i))
                        .collect();
                    bra.t3_basis
                        .particles
                        .iter()
                        .map(|p| k_map.get(&(p.shells, p.j2, p.mult)).copied())
                        .collect()
                };
            let mut ket_by_p: Vec<Vec<(usize, f64)>> =
                vec![Vec::new(); ket.t3_basis.particles.len()];
            for (col, st) in ket.t3_basis.states.iter().enumerate() {
                let rv = r3[col];
                if rv != 0.0 {
                    ket_by_p[st.p_idx].push((st.h_idx, rv));
                }
            }
            let mut lr_hh: HashMap<(usize, usize, i32), f64> = HashMap::default();
            for (row, st) in bra.t3_basis.states.iter().enumerate() {
                let lv = l3[row];
                if lv == 0.0 {
                    continue;
                }
                let Some(k_pi) = p_b_to_k[st.p_idx] else { continue };
                let p_j2 = bra.t3_basis.particles[st.p_idx].j2;
                for &(k_hi, rv) in &ket_by_p[k_pi] {
                    *lr_hh.entry((st.h_idx, k_hi, p_j2)).or_insert(0.0) += lv * rv;
                }
            }
            for (&(b_hi, k_hi, p_j2), &lr) in &lr_hh {
                if lr == 0.0 {
                    continue;
                }
                let big_p = 0.5 * f64::from(p_j2);
                let bhp = bra.t3_basis.hole_pairs[b_hi];
                let khp = ket.t3_basis.hole_pairs[k_hi];
                let hb = bhp.jh as f64;
                let hk = khp.jh as f64;
                if !triangle(hb, hk, kf) {
                    continue;
                }
                let b_legs = pair_legs(cs, bhp.i, bhp.j, bhp.jh);
                let nb_l = pair_leg_count(bhp.i, bhp.j);
                let k_legs = pair_legs(cs, khp.i, khp.j, khp.jh);
                let nk_l = pair_leg_count(khp.i, khp.j);
                let swaps = phase(big_p + hb - jb + big_p + hk - jk);
                let l_outer = lift(hb, hk, big_p, jb, jk, kf);
                let mut sum = 0.0;
                for &(ho, hs_b, wb) in &b_legs[..nb_l] {
                    for &(hi, hs_k, wk) in &k_legs[..nk_l] {
                        if hs_b != hs_k {
                            continue;
                        }
                        let zv = z[(hi, ho)];
                        if zv == 0.0 {
                            continue;
                        }
                        let jho = cs.orbs[ho].j;
                        let jhi = cs.orbs[hi].j;
                        let jhs = cs.orbs[hs_b].j;
                        if !triangle(jho, jhi, kf) {
                            continue;
                        }
                        sum += -swaps
                            * phase(jho - jhi + kf)
                            * wb
                            * wk
                            * zv
                            * lift(jho, jhi, jhs, hb, hk, kf)
                            * l_outer;
                    }
                }
                total += lr * sum;
            }
        }
        if let (Some(ts), Some(t_sd), Some(t_b23), Some(t_b31), Some(t_b32), Some(t_vv)) =
            (tp_start, tp_sd, tp_b23_s, tp_b31_s, tp_b32_s, tp_vv_s)
        {
            let total_ms = ts.elapsed().as_secs_f64() * 1e3;
            if total_ms > 50.0 {
                let (vv_ms, hh_ms) = match tp_hh_s {
                    Some(t_hh) => (
                        t_hh.duration_since(t_vv).as_secs_f64() * 1e3,
                        t_hh.elapsed().as_secs_f64() * 1e3,
                    ),
                    None => (t_vv.elapsed().as_secs_f64() * 1e3, 0.0),
                };
                eprintln!(
                    "[sdt-prof] moment_direct rank={rank} jb={jb:.1} jk={jk:.1} sd={:.1} b23={:.1} b31={:.1} b32={:.1} vv={vv_ms:.1} hh={hh_ms:.1} total={total_ms:.1}",
                    t_sd.duration_since(ts).as_secs_f64() * 1e3,
                    t_b31.duration_since(t_b23).as_secs_f64() * 1e3,
                    t_b32.duration_since(t_b31).as_secs_f64() * 1e3,
                    t_vv.duration_since(t_b32).as_secs_f64() * 1e3
                );
            }
        }
        Ok(total)
    }
}

/// Reduced matrix element coefficient for annihilating `(r, h_act)` from
/// `|((p,q)_jp, r)_P, (h_act, h_spec)_H; J_k>` to `|(p,q)_jp, h_spec; J_b>` via a rank-`K`
/// one-body operator `O_{h_act, r}` (with `z[(h_act, r)] = <h_act || O^(K) || r>`).
#[inline]
fn recouple_ov_3_to_2(
    jp: f64,
    jr: f64,
    big_p: f64,
    jha: f64,
    jhs: f64,
    big_h: f64,
    jb: f64,
    jk: f64,
    k: f64,
) -> f64 {
    // Recouple `((jp, r)_P, (h_act, h_spec)_H)_{J_k}` -> `((jp, h_spec)_{J_b}, (r, h_act)_K)_{J_k}`.
    // First swap `(h_act, h_spec)_H` to `(h_spec, h_act)_H`: `-phase(jha + jhs - big_h)` — note the
    // fermion anticommutation cancels the pair-order sign on the hole leg, leaving `+phase(jha + jhs - big_h)`.
    let swap_h = phase(jha + jhs - big_h);
    // Apply 9j recoupling `<((jp, r) P, (h_spec, h_act) H) Jk | ((jp, h_spec) Jb, (r, h_act) K) Jk>`.
    let c9 = hat(big_p)
        * hat(big_h)
        * hat(jb)
        * hat(k)
        * wigner9j(jp, jr, big_p, jhs, jha, big_h, jb, k, jk);
    // Contract `<0 || [a^+_{h_act} a_r]^(K) || (r, h_act_tilde)_K>` together with the Wigner-Eckart
    // recoupling phase (`-phase(k)` times `-phase(jr - jha + k)` simplifies to `phase(jr - jha)`):
    // leaves `K = 1` (`E1/M1`) unchanged and matches the Fock-space oracle across `K = 0, 1, 2`.
    let ph = swap_h * phase(jr - jha);
    ph * c9
}

/// Reduced matrix element coefficient for creating `(r, h_act)` from
/// `|(p,q)_jp, h_spec; J_k>` to `|((p,q)_jp, r)_P, (h_act, h_spec)_H; J_b>` via a rank-`K`
/// one-body operator `O_{r, h_act}` (with `drive[(r, h_act)] = <r || O^(K) || h_act>`).
#[inline]
fn recouple_vo_2_to_3(
    jp: f64,
    jr: f64,
    big_p: f64,
    jha: f64,
    jhs: f64,
    big_h: f64,
    jk: f64,
    jb: f64,
    k: f64,
) -> f64 {
    // Reorder `(h_act, h_spec)_H -> (h_spec, h_act)_H` before 9j recoupling.
    let swap_h = phase(jha + jhs - big_h);
    // 9j overlap `<((jp, r)_P, (h_spec, h_act)_H)_{J_b} | ((jp, h_spec)_{J_k}, (r, h_act)_K)_{J_b}>`
    // multiplied by Wigner-Eckart factor `hat(J_b) / hat(K)` (`hat(K)` cancels).
    let c9 = hat(big_p)
        * hat(big_h)
        * hat(jk)
        * hat(jb)
        * wigner9j(jp, jr, big_p, jhs, jha, big_h, jk, k, jb);
    swap_h * c9
}

fn build_2_3(
    cs: &CoulombSpace,
    bra_pairs: &[crate::dcb::cc::ea::hamiltonian::EaPair],
    jb: f64,
    ket_t3: &Ea3p2hBasis,
    rank: usize,
    z: &Mat<f64>,
) -> Vec<(u32, u32, f64)> {
    let nb = bra_pairs.len();
    let nk = ket_t3.len();
    let mut entries = Vec::new();
    if nb == 0 || nk == 0 {
        return entries;
    }
    let jk = ket_t3.jv;
    let kf = rank as f64;
    let p_idx: HashMap<(usize, usize, usize, usize), usize> =
        bra_pairs.iter().enumerate().map(|(k, p)| ((p.i, p.a, p.b, p.jp), k)).collect();
    let we = phase(jb - jk) * hat(jk) / hat(kf);

    for (col, st) in ket_t3.states.iter().enumerate() {
        let p_tr = &ket_t3.particles[st.p_idx];
        let hp = ket_t3.hole_pairs[st.h_idx];
        let big_p = 0.5 * f64::from(p_tr.j2);
        let big_h = hp.jh as f64;
        let legs = pair_legs(cs, hp.i, hp.j, hp.jh);
        let n_legs = pair_leg_count(hp.i, hp.j);
        let mut acc_row: HashMap<usize, f64> = HashMap::default();
        for pp in &p_tr.peel {
            let jp = pp.j as f64;
            let jr = cs.orbs[pp.spectator].j;
            for &(h_act, h_spec, wh) in &legs[..n_legs] {
                let zv = z[(h_act, pp.spectator)];
                if zv == 0.0 {
                    continue;
                }
                let jha = cs.orbs[h_act].j;
                let jhs = cs.orbs[h_spec].j;
                if !triangle(jr, jha, kf) {
                    continue;
                }
                if let Some(&row) = p_idx.get(&(h_spec, pp.p, pp.q, pp.j)) {
                    let ang = recouple_ov_3_to_2(jp, jr, big_p, jha, jhs, big_h, jb, jk, kf);
                    let v = pp.weight * wh * zv * ang * we;
                    if v != 0.0 {
                        *acc_row.entry(row).or_insert(0.0) += v;
                    }
                }
            }
        }
        for (row, v) in acc_row {
            if v != 0.0 {
                entries.push((row as u32, col as u32, v));
            }
        }
    }
    entries
}

fn build_3_1(
    hbar: &RadialHBar<'_>,
    bra_t3: &Ea3p2hBasis,
    ket_singles: &[usize],
    core_t3_basis: &CoreT3Basis,
    t3: &[f64],
    rank: usize,
    z: &Mat<f64>,
) -> Mat<f64> {
    let cs = hbar.cs;
    let nb = bra_t3.len();
    let nk = ket_singles.len();
    let mut m = Mat::zeros(nb, nk);
    if nb == 0 || nk == 0 {
        return m;
    }
    let jb = bra_t3.jv;
    let kf = rank as f64;
    let s_idx: HashMap<usize, usize> =
        ket_singles.iter().enumerate().map(|(i, &o)| (o, i)).collect();

    // Part A: `O_bar_{2p2h<-0} ⊗ I_v` = `<(p, q)_{jp}, (i, j)_{jh}; K || [O, T_2] + O_{ov} T_3 || 0>` with spectator `v`.
    let mut o2_t3_map: HashMap<(usize, usize, usize, usize, usize, usize), f64> =
        HashMap::default();
    if !core_t3_basis.is_empty() && t3.iter().any(|&v| v != 0.0) {
        for (t3_idx, st) in core_t3_basis.states.iter().enumerate() {
            let tv = t3[t3_idx];
            if tv == 0.0 {
                continue;
            }
            let p_tr = &core_t3_basis.particles[st.p_idx];
            let h_tr = &core_t3_basis.holes[st.h_idx];
            let big_j = 0.5 * f64::from(p_tr.j2);
            for pp in &p_tr.peel {
                let jp = pp.j as f64;
                let jc = cs.orbs[pp.spectator].j;
                for hh in &h_tr.peel {
                    let jh = hh.j as f64;
                    if !triangle(jp, jh, kf) {
                        continue;
                    }
                    let zv = z[(hh.spectator, pp.spectator)];
                    if zv == 0.0 {
                        continue;
                    }
                    let jha = cs.orbs[hh.spectator].j;
                    if !triangle(jc, jha, kf) {
                        continue;
                    }
                    let w = -tv
                        * pp.weight
                        * hh.weight
                        * zv
                        * phase(jh + big_j - jha)
                        * hat(big_j)
                        * wigner6j(jp, jc, big_j, jha, jh, kf);
                    if w != 0.0 {
                        *o2_t3_map.entry((pp.p, pp.q, pp.j, hh.p, hh.q, hh.j)).or_insert(0.0) += w;
                    }
                }
            }
        }
    }
    let mut o2_cache: HashMap<(usize, usize, usize, usize, usize, usize), f64> = HashMap::default();
    let o2_val = |p: usize,
                  q: usize,
                  jp: usize,
                  i: usize,
                  j: usize,
                  jh: usize,
                  cache: &mut HashMap<(usize, usize, usize, usize, usize, usize), f64>|
     -> f64 {
        if let Some(&val) = cache.get(&(p, q, jp, i, j, jh)) {
            return val;
        }
        let jpf = jp as f64;
        let jhf = jh as f64;
        let mut val = *o2_t3_map.get(&(p, q, jp, i, j, jh)).unwrap_or(&0.0);
        // Particle substitution: `O_{vv} * T_2`.
        if triangle(jpf, jhf, kf) {
            let p_legs = pair_legs(cs, p, q, jp);
            let n_pl = pair_leg_count(p, q);
            for &(a, s, wa) in &p_legs[..n_pl] {
                let ja = cs.orbs[a].j;
                let js = cs.orbs[s].j;
                for &b in &cs.virt_indices {
                    let zv = z[(a, b)];
                    if zv == 0.0 {
                        continue;
                    }
                    let jb_o = cs.orbs[b].j;
                    if !triangle(ja, jb_o, kf) || !triangle(jb_o, js, jhf) {
                        continue;
                    }
                    let t2 = hbar.ladders.t2(jh, b, s, i, j) / pair_norm(b, s);
                    if t2 != 0.0 {
                        val += wa * zv * t2 * lift(ja, jb_o, js, jpf, jhf, kf);
                    }
                }
            }
            // Hole substitution: `-O_{hh} * T_2`.
            let h_legs = pair_legs(cs, i, j, jh);
            let n_hl = pair_leg_count(i, j);
            for &(i1, s, wi) in &h_legs[..n_hl] {
                let ji1 = cs.orbs[i1].j;
                let js = cs.orbs[s].j;
                for &h1 in &cs.core_indices {
                    let zv = z[(h1, i1)];
                    if zv == 0.0 {
                        continue;
                    }
                    let jh1 = cs.orbs[h1].j;
                    if !triangle(jh1, ji1, kf) || !triangle(jh1, js, jpf) {
                        continue;
                    }
                    let t2 = hbar.ladders.t2(jp, p, q, h1, s) / pair_norm(h1, s);
                    if t2 != 0.0 {
                        val -= wi * zv * t2 * lift(jh1, ji1, js, jpf, jhf, kf);
                    }
                }
            }
        }
        cache.insert((p, q, jp, i, j, jh), val);
        val
    };
    for (row, st) in bra_t3.states.iter().enumerate() {
        let p_tr = &bra_t3.particles[st.p_idx];
        let hp = bra_t3.hole_pairs[st.h_idx];
        let big_p = 0.5 * f64::from(p_tr.j2);
        let big_h = hp.jh as f64;
        for pp in &p_tr.peel {
            let Some(&col) = s_idx.get(&pp.spectator) else { continue };
            let o2 = o2_val(pp.p, pp.q, pp.j, hp.i, hp.j, hp.jh, &mut o2_cache);
            if o2 == 0.0 {
                continue;
            }
            let jp = pp.j as f64;
            let jv = cs.orbs[pp.spectator].j;
            let rec = phase(big_p + big_h - jb)
                * hat(big_p)
                * hat(jb)
                * wigner6j(jp, jv, big_p, jb, big_h, kf);
            m[(row, col)] += pp.weight * o2 * rec;
        }
    }

    // Part B: connected `-O_{ov} * T_3`.
    if core_t3_basis.is_empty() || t3.iter().all(|&v| v == 0.0) {
        return m;
    }
    let p_map: HashMap<([usize; 3], i32, u32), usize> = core_t3_basis
        .particles
        .iter()
        .enumerate()
        .map(|(i, p)| ((p.shells, p.j2, p.mult), i))
        .collect();
    // Map `(shells, j2, mult)` of `bra_t3.particles` -> index in `core_t3_basis.particles`.
    let p_bra_to_core: Vec<Option<usize>> =
        bra_t3.particles.iter().map(|p| p_map.get(&(p.shells, p.j2, p.mult)).copied()).collect();
    let mut h_by_pair: HashMap<(usize, usize, usize), Vec<(usize, usize, f64)>> =
        HashMap::default();
    for (hi, h_tr) in core_t3_basis.holes.iter().enumerate() {
        for hh in &h_tr.peel {
            h_by_pair.entry((hh.p, hh.q, hh.j)).or_default().push((hi, hh.spectator, hh.weight));
        }
    }
    for (row, st) in bra_t3.states.iter().enumerate() {
        let Some(p_core_idx) = p_bra_to_core[st.p_idx] else { continue };
        let hp = bra_t3.hole_pairs[st.h_idx];
        let Some(h_list) = h_by_pair.get(&(hp.i, hp.j, hp.jh)) else { continue };
        for &(h_core_idx, h_act, wh) in h_list {
            let Some(t3_idx) = core_t3_basis.get_index(p_core_idx, h_core_idx) else { continue };
            let tv = t3[t3_idx];
            if tv == 0.0 {
                continue;
            }
            for (col, &v_orb) in ket_singles.iter().enumerate() {
                let zv = z[(h_act, v_orb)];
                if zv == 0.0 {
                    continue;
                }
                if cs.orbs[h_act].kappa != bra_t3.kappa {
                    continue;
                }
                let ang = 1.0 / hat(jb);
                m[(row, col)] += tv * wh * zv * ang;
            }
        }
    }
    m
}

fn build_3_2(
    hbar: &RadialHBar<'_>,
    bra_t3: &Ea3p2hBasis,
    ket_pairs: &[crate::dcb::cc::ea::hamiltonian::EaPair],
    jk: f64,
    rank: usize,
    z: &Mat<f64>,
    drive: &Mat<f64>,
) -> (Vec<(u32, u32, f64)>, Vec<Op32B1Block>) {
    let cs = hbar.cs;
    let nb = bra_t3.len();
    let nk = ket_pairs.len();
    let mut e_3_2_a = Vec::new();
    let mut b1_3_2 = Vec::new();
    if nb == 0 || nk == 0 {
        return (e_3_2_a, b1_3_2);
    }
    let jb = bra_t3.jv;
    let kf = rank as f64;
    let p_idx: HashMap<(usize, usize, usize, usize), usize> =
        ket_pairs.iter().enumerate().map(|(k, p)| ((p.i, p.a, p.b, p.jp), k)).collect();

    // Factorize Term B2: `tz[(jh, i, j, r, l)] -> Vec<(je2, sum_e t2/pn * z[(l, e)])>`.
    let mut tz: HashMap<(usize, usize, usize, usize, usize), Vec<(usize, f64)>> =
        HashMap::default();
    for hp in &bra_t3.hole_pairs {
        for &r in &cs.virt_indices {
            for &l in &cs.core_indices {
                let jl = cs.orbs[l].j;
                let mut by_je2: HashMap<usize, f64> = HashMap::default();
                for &e in &cs.virt_indices {
                    let zv = z[(l, e)];
                    if zv == 0.0 {
                        continue;
                    }
                    let je = cs.orbs[e].j;
                    if !triangle(jl, je, kf) {
                        continue;
                    }
                    let t2 = hbar.ladders.t2(hp.jh, e, r, hp.i, hp.j);
                    if t2 == 0.0 {
                        continue;
                    }
                    let je2 = (2.0 * je).round() as usize;
                    *by_je2.entry(je2).or_insert(0.0) += (t2 / pair_norm(e, r)) * zv;
                }
                let list: Vec<(usize, f64)> =
                    by_je2.into_iter().filter(|&(_, v)| v != 0.0).collect();
                if !list.is_empty() {
                    tz.insert((hp.jh, hp.i, hp.j, r, l), list);
                }
            }
        }
    }

    // Builders for GEMM-factorized Term B1 keyed by `(jp, par_pq, h_act)`.
    type ColKey = (i32, usize, usize, usize);
    struct B1Builder {
        pq_map: HashMap<(usize, usize), u32>,
        pq_list: Vec<(usize, usize)>,
        col_map: HashMap<ColKey, u32>,
        peel_entries: Vec<(u32, u32, u32, f64)>,
        ang_entries: Vec<(u32, u32, u32, f64)>,
    }
    let mut b1_builders: HashMap<(usize, usize, usize), B1Builder> = HashMap::default();
    let mut m_lists: HashMap<(usize, usize, usize), Vec<usize>> = HashMap::default();

    for (row, st) in bra_t3.states.iter().enumerate() {
        let p_tr = &bra_t3.particles[st.p_idx];
        let hp = bra_t3.hole_pairs[st.h_idx];
        let big_p = 0.5 * f64::from(p_tr.j2);
        let big_h = hp.jh as f64;
        let legs = pair_legs(cs, hp.i, hp.j, hp.jh);
        let n_legs = pair_leg_count(hp.i, hp.j);
        let mut acc_col: HashMap<usize, f64> = HashMap::default();

        for pp in &p_tr.peel {
            let jp = pp.j as f64;
            let jr = cs.orbs[pp.spectator].j;
            let par_pq = (cs.orbs[pp.p].l + cs.orbs[pp.q].l) % 2;
            // Term A: `drive = O_{vo} + [O_{ov}, T_2]`.
            for &(h_act, h_spec, wh) in &legs[..n_legs] {
                let dv = drive[(pp.spectator, h_act)];
                if dv != 0.0 {
                    let jha = cs.orbs[h_act].j;
                    let jhs = cs.orbs[h_spec].j;
                    if triangle(jr, jha, kf) {
                        if let Some(&col) = p_idx.get(&(h_spec, pp.p, pp.q, pp.j)) {
                            let ang =
                                recouple_vo_2_to_3(jp, jr, big_p, jha, jhs, big_h, jk, jb, kf);
                            *acc_col.entry(col).or_insert(0.0) += pp.weight * wh * dv * ang;
                        }
                    }
                }
                // Term B1: register in GEMM block `(pp.j, par_pq, h_act)`.
                let bkey = (pp.j, par_pq, h_act);
                let m_list = m_lists.entry(bkey).or_insert_with(|| {
                    let lha = cs.orbs[h_act].l;
                    let jha = cs.orbs[h_act].j;
                    cs.core_indices
                        .iter()
                        .copied()
                        .filter(|&m_orb| {
                            (m_orb != h_act || pp.j.is_multiple_of(2))
                                && (lha + cs.orbs[m_orb].l) % 2 == par_pq
                                && triangle(jha, cs.orbs[m_orb].j, jp)
                        })
                        .collect()
                });
                if !m_list.is_empty() {
                    let bld = b1_builders.entry(bkey).or_insert_with(|| B1Builder {
                        pq_map: HashMap::default(),
                        pq_list: Vec::new(),
                        col_map: HashMap::default(),
                        peel_entries: Vec::new(),
                        ang_entries: Vec::new(),
                    });
                    let pq_row = *bld.pq_map.entry((pp.p, pp.q)).or_insert_with(|| {
                        let r = bld.pq_list.len() as u32;
                        bld.pq_list.push((pp.p, pp.q));
                        r
                    });
                    let ckey: ColKey = (p_tr.j2, hp.jh, h_spec, pp.spectator);
                    let (col_grp, is_new) = match bld.col_map.get(&ckey) {
                        Some(&c) => (c, false),
                        None => {
                            let c = bld.col_map.len() as u32;
                            bld.col_map.insert(ckey, c);
                            (c, true)
                        }
                    };
                    bld.peel_entries.push((row as u32, pq_row, col_grp, pp.weight * wh));
                    if is_new {
                        let jha = cs.orbs[h_act].j;
                        let jhs = cs.orbs[h_spec].j;
                        let mut ang_map: HashMap<(u32, u32), f64> = HashMap::default();
                        for (m_i, &m_orb) in m_list.iter().enumerate() {
                            let jm = cs.orbs[m_orb].j;
                            let jov_lo = (jr - jm).abs().max((jb - jhs).abs()).round() as usize;
                            let jov_hi = (jr + jm).min(jb + jhs).round() as usize;
                            for &d in &cs.virt_indices {
                                let zv = z[(m_orb, d)];
                                if zv == 0.0 {
                                    continue;
                                }
                                let jd = cs.orbs[d].j;
                                if !triangle(jm, jd, kf) {
                                    continue;
                                }
                                let lo_j = (jd - jr).abs().max((jk - jhs).abs()).round() as usize;
                                let hi_j = (jd + jr).min(jk + jhs).round() as usize;
                                for j_in in lo_j..=hi_j {
                                    if pp.spectator == d && !j_in.is_multiple_of(2) {
                                        continue;
                                    }
                                    let jif = j_in as f64;
                                    let (lo, hi, pair_w) = if pp.spectator == d {
                                        (d, d, std::f64::consts::SQRT_2)
                                    } else if pp.spectator < d {
                                        (pp.spectator, d, 1.0)
                                    } else {
                                        (d, pp.spectator, -phase(jr + jd - jif))
                                    };
                                    let Some(&col) = p_idx.get(&(h_spec, lo, hi, j_in)) else {
                                        continue;
                                    };
                                    let mut ang_sum = 0.0;
                                    for jov_i in jov_lo..=jov_hi {
                                        let jov = jov_i as f64;
                                        let swap_rm = phase(jr + jd - jif + jr + jm - jov);
                                        let c_o = -swap_rm
                                            * lift(jm, jd, jr, jov, jif, kf)
                                            * lift(jov, jif, jhs, jb, jk, kf);
                                        let rec_hole = phase(big_p + jha + jhs + jb)
                                            * hat(jov)
                                            * hat(big_h)
                                            * wigner6j(big_p, jha, jov, jhs, jb, big_h);
                                        let rec_3p1h = phase(1.0 + jha + jov - big_p)
                                            * hat(big_p)
                                            * hat(jm)
                                            * wigner6j(jr, jp, big_p, jha, jov, jm);
                                        let ea_v = -hat(jp) / hat(jm);
                                        ang_sum += c_o * rec_hole * rec_3p1h * ea_v;
                                    }
                                    let v = pair_w * zv * ang_sum;
                                    if v != 0.0 {
                                        *ang_map.entry((col as u32, m_i as u32)).or_insert(0.0) +=
                                            v;
                                    }
                                }
                            }
                        }
                        for ((col, m_i), coef) in ang_map {
                            if coef != 0.0 {
                                bld.ang_entries.push((col, m_i, col_grp, coef));
                            }
                        }
                    }
                }
            }
            // Term B2: factorized via `tz[(hp.jh, hp.i, hp.j, pp.spectator, l)]`.
            for &l in &cs.core_indices {
                let Some(&col) = p_idx.get(&(l, pp.p, pp.q, pp.j)) else { continue };
                let Some(je_list) = tz.get(&(hp.jh, hp.i, hp.j, pp.spectator, l)) else {
                    continue;
                };
                let jl = cs.orbs[l].j;
                let swap_jp = phase(jp + jl - jk);
                let mut sum = 0.0;
                for &(je2, tzv) in je_list {
                    let je = 0.5 * je2 as f64;
                    let r_t2 = phase(jp + jr + big_h + jb)
                        * hat(big_p)
                        * hat(big_h)
                        * wigner6j(jp, jr, big_p, big_h, jb, je);
                    let c_o = swap_jp
                        * phase(jp + je - jb)
                        * phase(jl - je + kf)
                        * lift(je, jl, jp, jb, jk, kf);
                    sum += tzv * r_t2 * c_o;
                }
                if sum != 0.0 {
                    *acc_col.entry(col).or_insert(0.0) += pp.weight * sum;
                }
            }
        }
        for (col, v) in acc_col {
            if v != 0.0 {
                e_3_2_a.push((row as u32, col as u32, v));
            }
        }
    }

    for (bkey, bld) in b1_builders {
        if bld.ang_entries.is_empty() || bld.peel_entries.is_empty() {
            continue;
        }
        let (jp, _par_pq, h_act) = bkey;
        let m_list = &m_lists[&bkey];
        let n_pq = bld.pq_list.len();
        let n_m = m_list.len();
        let mut t2_mat = Mat::zeros(n_pq, n_m);
        for (r, &(p, q)) in bld.pq_list.iter().enumerate() {
            for (c, &m_orb) in m_list.iter().enumerate() {
                t2_mat[(r, c)] = hbar.ladders.t2(jp, p, q, h_act, m_orb) / pair_norm(h_act, m_orb);
            }
        }
        b1_3_2.push(Op32B1Block {
            t2_mat,
            n_cols: bld.col_map.len(),
            peel_entries: bld.peel_entries,
            ang_entries: bld.ang_entries,
        });
    }
    (e_3_2_a, b1_3_2)
}

fn build_3_3(
    cs: &CoulombSpace,
    bra_t3: &Ea3p2hBasis,
    ket_t3: &Ea3p2hBasis,
    rank: usize,
    z: &Mat<f64>,
) -> Vec<(usize, usize, f64)> {
    let mut entries = Vec::new();
    if bra_t3.is_empty() || ket_t3.is_empty() {
        return entries;
    }
    let jb = bra_t3.jv;
    let jk = ket_t3.jv;
    let kf = rank as f64;

    // Index `ket` particles by `(p, q, j_p)` for `O_{vv}`.
    let mut ket_by_pair: HashMap<(usize, usize, usize), Vec<(usize, usize, f64, f64)>> =
        HashMap::default();
    for (p_idx, p_tr) in ket_t3.particles.iter().enumerate() {
        let p_j = 0.5 * f64::from(p_tr.j2);
        for pp in &p_tr.peel {
            ket_by_pair.entry((pp.p, pp.q, pp.j)).or_default().push((
                p_idx,
                pp.spectator,
                p_j,
                pp.weight,
            ));
        }
    }
    // Index `ket` states by `h_idx` using flat `ket_col_of_p` when within budget.
    let mut bra_by_h: Vec<Vec<(usize, usize)>> = vec![Vec::new(); bra_t3.hole_pairs.len()];
    for (row, st) in bra_t3.states.iter().enumerate() {
        bra_by_h[st.h_idx].push((row, st.p_idx));
    }
    let use_flat_hp = ket_t3.hole_pairs.len().saturating_mul(ket_t3.particles.len()) <= 4_000_000;
    let mut ket_col_of_p_flat: Vec<Vec<u32>> = Vec::new();
    let mut ket_by_h_map: Vec<HashMap<usize, u32>> = Vec::new();
    if use_flat_hp {
        ket_col_of_p_flat = vec![vec![u32::MAX; ket_t3.particles.len()]; ket_t3.hole_pairs.len()];
        for (col, st) in ket_t3.states.iter().enumerate() {
            ket_col_of_p_flat[st.h_idx][st.p_idx] = col as u32;
        }
    } else {
        ket_by_h_map = vec![HashMap::default(); ket_t3.hole_pairs.len()];
        for (col, st) in ket_t3.states.iter().enumerate() {
            ket_by_h_map[st.h_idx].insert(st.p_idx, col as u32);
        }
    }

    // `O_{vv}`: hole pair `(i, j; j_h)` is spectator.
    let mut h_map: HashMap<(usize, usize, usize), usize> = HashMap::default();
    for (hi, hp) in ket_t3.hole_pairs.iter().enumerate() {
        h_map.insert((hp.i, hp.j, hp.jh), hi);
    }
    for (b_hi, b_hp) in bra_t3.hole_pairs.iter().enumerate() {
        let Some(&k_hi) = h_map.get(&(b_hp.i, b_hp.j, b_hp.jh)) else { continue };
        let b_list = &bra_by_h[b_hi];
        if b_list.is_empty() {
            continue;
        }
        let big_h = b_hp.jh as f64;
        for &(row, b_pi) in b_list {
            let bp = &bra_t3.particles[b_pi];
            let p_b = 0.5 * f64::from(bp.j2);
            for pp_b in &bp.peel {
                let Some(k_list) = ket_by_pair.get(&(pp_b.p, pp_b.q, pp_b.j)) else { continue };
                let jrb = cs.orbs[pp_b.spectator].j;
                let jp = pp_b.j as f64;
                for &(k_pi, rk, p_k, wk) in k_list {
                    let zv = z[(pp_b.spectator, rk)];
                    if zv == 0.0 {
                        continue;
                    }
                    let col = if use_flat_hp {
                        let c = ket_col_of_p_flat[k_hi][k_pi];
                        if c == u32::MAX {
                            continue;
                        }
                        c as usize
                    } else {
                        let Some(&c) = ket_by_h_map[k_hi].get(&k_pi) else { continue };
                        c as usize
                    };
                    let jrk = cs.orbs[rk].j;
                    if !triangle(jrb, jrk, kf) || !triangle(p_b, p_k, kf) {
                        continue;
                    }
                    let swap_p = phase(jp + jrb - p_b + jp + jrk - p_k);
                    let w = swap_p
                        * pp_b.weight
                        * wk
                        * zv
                        * lift(jrb, jrk, jp, p_b, p_k, kf)
                        * lift(p_b, p_k, big_h, jb, jk, kf);
                    if w != 0.0 {
                        entries.push((row, col, w));
                    }
                }
            }
        }
    }

    // `-O_{hh}`: particle triple `P` is spectator (direct index mapping when `particles` Arc matches).
    let p_b_to_k: Vec<Option<usize>> = if Arc::ptr_eq(&bra_t3.particles, &ket_t3.particles) {
        (0..bra_t3.particles.len()).map(Some).collect()
    } else {
        let k_map: HashMap<([usize; 3], i32, u32), usize> = ket_t3
            .particles
            .iter()
            .enumerate()
            .map(|(i, p)| ((p.shells, p.j2, p.mult), i))
            .collect();
        bra_t3.particles.iter().map(|p| k_map.get(&(p.shells, p.j2, p.mult)).copied()).collect()
    };
    let mut ket_by_p: Vec<Vec<(u32, u32)>> = vec![Vec::new(); ket_t3.particles.len()];
    for (col, st) in ket_t3.states.iter().enumerate() {
        ket_by_p[st.p_idx].push((col as u32, st.h_idx as u32));
    }
    for (row, st) in bra_t3.states.iter().enumerate() {
        let Some(k_pi) = p_b_to_k[st.p_idx] else { continue };
        let k_list = &ket_by_p[k_pi];
        if k_list.is_empty() {
            continue;
        }
        let big_p = 0.5 * f64::from(bra_t3.particles[st.p_idx].j2);
        let bhp = bra_t3.hole_pairs[st.h_idx];
        let hb = bhp.jh as f64;
        let b_legs = pair_legs(cs, bhp.i, bhp.j, bhp.jh);
        let nb_l = pair_leg_count(bhp.i, bhp.j);
        for &(col_u32, k_hi_u32) in k_list {
            let khp = ket_t3.hole_pairs[k_hi_u32 as usize];
            let hk = khp.jh as f64;
            if !triangle(hb, hk, kf) {
                continue;
            }
            let k_legs = pair_legs(cs, khp.i, khp.j, khp.jh);
            let nk_l = pair_leg_count(khp.i, khp.j);
            let mut sum = 0.0;
            for &(ho, hs_b, wb) in &b_legs[..nb_l] {
                for &(hi, hs_k, wk) in &k_legs[..nk_l] {
                    if hs_b != hs_k {
                        continue;
                    }
                    let zv = z[(hi, ho)];
                    if zv == 0.0 {
                        continue;
                    }
                    let jho = cs.orbs[ho].j;
                    let jhi = cs.orbs[hi].j;
                    let jhs = cs.orbs[hs_b].j;
                    if !triangle(jho, jhi, kf) {
                        continue;
                    }
                    // Swap `(P, H) -> (H, P)` on both sides so `lift` acts on the hole pair.
                    let swaps = phase(big_p + hb - jb + big_p + hk - jk);
                    let w = -swaps
                        * phase(jho - jhi + kf)
                        * wb
                        * wk
                        * zv
                        * lift(jho, jhi, jhs, hb, hk, kf)
                        * lift(hb, hk, big_p, jb, jk, kf);
                    sum += w;
                }
            }
            if sum != 0.0 {
                entries.push((row, col_u32 as usize, sum));
            }
        }
    }
    entries
}
