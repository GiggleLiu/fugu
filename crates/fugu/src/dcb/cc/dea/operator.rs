//! Reduced fixed-amplitude one-body tensor matrix elements
//! `<Psi_f(J_f, pi_f) || Obar^(K) || Psi_i(J_i, pi_i)>`
//! between `DEA-EOM-CCSD` (`2p + 3p1h`) sectors on a common closed-shell `X^{2+}` CCSD reference.
//!
//! Supports E1 (`rank = 1, odd`), M1 & Lande `g_J` (`rank = 1, even`), and E2 (`rank = 2, even`).

use super::super::basis::Single;
use super::super::dipole;
use super::super::hbar::RadialHBar;
use super::super::tensor::{hat, lift, pair_norm, phase, triangle};
use super::hamiltonian::{DeaHamiltonian, DeaPair, DeaRoot};
use crate::angular::wigner6j;
use crate::dcb::all_order::CoulombSpace;
use crate::dcb::bspline::j_from_kappa;
use crate::linalg::{matmul, matmul_tr_a};
use anyhow::{ensure, Result};
use colmat::Mat;
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

#[derive(Clone, Copy)]
struct Leg {
    index: usize,
    radial: usize,
    weight: f64,
}

type Column = Arc<[Leg]>;

struct TripleBlock {
    matrix: Mat<f64>,
    columns: Vec<(Column, Column)>,
}

/// Reduced similarity-transformed one-body operator `P_DEA exp(-T) O^(K) exp(T) P_DEA`
/// between two `DEA-EOM-CCSD` sectors `bra` and `ket`.
pub struct DeaTensor {
    p2_p2: Mat<f64>,
    /// `bra 2p <- ket 3p1h` stored per `bra 2p` row: `(ket_3p1h_idx, val)`.
    p2_p3: Vec<Vec<(usize, f64)>>,
    /// `bra 3p1h <- ket 2p` stored per `ket 2p` col: `(bra_3p1h_idx, val)`.
    p3_p2: Vec<Vec<(usize, f64)>>,
    p3_p3: Vec<TripleBlock>,
    n_bra_2p: usize,
    n_bra_3p: usize,
    n_ket_2p: usize,
    n_ket_3p: usize,
    bra_sector: (usize, u8),
    ket_sector: (usize, u8),
    rank: usize,
    basis_key: u64,
}

/// Ordered active-first legs of a canonical `2p` pair `|(a, b)_J>`.
fn pair_legs(cs: &CoulombSpace, p: DeaPair, j: f64) -> impl Iterator<Item = (usize, usize, f64)> {
    let norm = 1.0 / pair_norm(p.a, p.b);
    let swap = -phase(cs.orbs[p.a].j + cs.orbs[p.b].j - j);
    [(p.a, p.b, norm), (p.b, p.a, swap)].into_iter().take(if p.a == p.b { 1 } else { 2 })
}

/// Exact recoupling `[(j_pq, j_r)_{J_p}, j_i]_J -> [j_r, (j_pq, j_i)_{j_x}]_J`.
fn recouple_pair_hole(j_pq: f64, jr: f64, jp: f64, ji: f64, jf: f64, jx: f64) -> f64 {
    phase(1.0 + ji + jf - jp) * hat(jp) * hat(jx) * wigner6j(jr, j_pq, jp, ji, jf, jx)
}

impl DeaTensor {
    /// Build `<bra || Obar^(rank) || ket>` in reduced Wigner-Eckart convention from the
    /// single-particle reduced matrix `reduced[p * n + q] = <p || O^(rank) || q>`.
    pub fn new(
        bra: &DeaHamiltonian<'_>,
        ket: &DeaHamiltonian<'_>,
        rank: usize,
        reduced: &[f64],
    ) -> Result<Self> {
        ensure!(matches!(rank, 1 | 2), "expected tensor rank 1 or 2");
        let hbar = &bra.hbar;
        let cs = hbar.cs;
        ensure!(
            hbar.key == ket.hbar.key,
            "DEA transition requires a common closed-shell CCSD reference"
        );
        let n = cs.orbs.len();
        ensure!(
            reduced.len() == n * n && reduced.iter().all(|v| v.is_finite()),
            "invalid reduced one-body operator"
        );
        let jb = bra.j_tot as f64;
        let jk = ket.j_tot as f64;
        let k = rank as f64;
        let (nb2, nb3) = (bra.pairs.len(), bra.triples.len());
        let (nk2, nk3) = (ket.pairs.len(), ket.triples.len());

        if !triangle(jb, jk, k) {
            return Ok(Self {
                p2_p2: Mat::zeros(nb2, nk2),
                p2_p3: vec![Vec::new(); nb2],
                p3_p2: vec![Vec::new(); nk2],
                p3_p3: Vec::new(),
                n_bra_2p: nb2,
                n_bra_3p: nb3,
                n_ket_2p: nk2,
                n_ket_3p: nk3,
                bra_sector: (bra.j_tot, bra.parity),
                ket_sector: (ket.j_tot, ket.parity),
                rank,
                basis_key: hbar.key,
            });
        }

        let z = dipole::dressed(cs, hbar.core, reduced);
        let op_par = usize::from(bra.parity ^ ket.parity);

        // 1. `2p -> 2p`: `<(a b)_{J_b} || z^(K) || (c d)_{J_k}>`
        let mut p2_p2 = Mat::zeros(nb2, nk2);
        for (r, &pb) in bra.pairs.iter().enumerate() {
            for (c, &pk) in ket.pairs.iter().enumerate() {
                let mut val = 0.0;
                for (a, spec_b, wb) in pair_legs(cs, pb, jb) {
                    for (d, spec_k, wk) in pair_legs(cs, pk, jk) {
                        if spec_b != spec_k {
                            continue;
                        }
                        let z_ad = z[(a, d)];
                        if z_ad != 0.0 {
                            let (ja, jd, js) = (cs.orbs[a].j, cs.orbs[d].j, cs.orbs[spec_b].j);
                            val += wb * wk * lift(ja, jd, js, jb, jk, k) * z_ad;
                        }
                    }
                }
                p2_p2[(r, c)] = val;
            }
        }

        // Lookup maps for `2p` pairs in bra and ket.
        let bra_p2_idx: HashMap<(usize, usize), usize> =
            bra.pairs.iter().enumerate().map(|(i, p)| ((p.a, p.b), i)).collect();
        let ket_p2_idx: HashMap<(usize, usize), usize> =
            ket.pairs.iter().enumerate().map(|(i, p)| ((p.a, p.b), i)).collect();

        // 2. `bra 2p <- ket 3p1h`: `z[(i, r)]` annihilates `(r, \tilde{i})_K` leaving `(p, q)_{J_b}`.
        let mut p2_p3_map: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); nb2];
        for (kt_idx, dt) in ket.triples.iter().enumerate() {
            let t = &ket.triples_basis[dt.triple];
            let jp = 0.5 * f64::from(t.j2);
            let oi = &cs.orbs[dt.i];
            let ji = oi.j;
            for peel in &t.peel {
                if peel.j != bra.j_tot {
                    continue;
                }
                let r = peel.spectator;
                let or = &cs.orbs[r];
                if (oi.l + or.l) % 2 != op_par {
                    continue;
                }
                let z_ir = z[(dt.i, r)];
                if z_ir == 0.0 {
                    continue;
                }
                let Some(&bp_idx) = bra_p2_idx.get(&(peel.p, peel.q)) else {
                    continue;
                };
                let jr = or.j;
                // Recouple `[(J_b, j_r)_{Jp}, j_i]_{J_k} -> [J_b, (j_r, j_i)_K]_{J_k}` and reduce
                // `<J_b || z^(K) || [J_b, (r, i)_K]_{J_k}>`:
                //   Edmonds (6.1.5) = phase(J_b + j_r + j_i + J_k) hat(J_p) hat(K) {J_b j_r J_p; j_i J_k K}
                //   WE contraction  = phase(J_b - J_k) hat(J_k) / hat(K) * (-phase(j_r - j_i) z[(i, r)])
                //   Wait: check sign with `EaTensor::one_pair` (`ea/operator.rs:66-73,156-158`):
                //   In `EaTensor`, `x` is first (`(x, a)` -> `-(j_x+j_a-j_p)`); here `(p, q)` is FIRST (`(J_b, r)`),
                //   so no swap needed -> factor:
                let coeff = phase(jb + jr + ji + jk)
                    * phase(jb - jk)
                    * phase(jr - ji)
                    * hat(jp)
                    * hat(jk)
                    * wigner6j(jb, jr, jp, ji, jk, k);
                if coeff != 0.0 {
                    *p2_p3_map[bp_idx].entry(kt_idx).or_insert(0.0) += peel.weight * coeff * z_ir;
                }
            }
        }
        let p2_p3: Vec<Vec<(usize, f64)>> = p2_p3_map
            .into_iter()
            .map(|m| m.into_iter().filter(|&(_, v)| v.abs() > 1e-16).collect())
            .collect();

        // 3. `bra 3p1h <- ket 2p`:
        //    (a) Direct + `T_2` commutator `drive[(r, i)] = hat(K) * right_singles(hbar, ..., rank, &z)`
        //    (b) Hole-substitution `[a_h^dag, T_2]` (`-hole_t * z[(h, x)]` with spectator `r`)
        let mut singles = Vec::new();
        for &i in &cs.core_indices {
            for &a in &cs.virt_indices {
                let (oa, oi) = (&cs.orbs[a], &cs.orbs[i]);
                if (oa.l + oi.l) % 2 == op_par && triangle(oa.j, oi.j, k) {
                    singles.push(Single { i, a });
                }
            }
        }
        let mut drive = Mat::<f64>::zeros(n, n);
        for (s, v) in singles.iter().zip(dipole::right_singles(hbar, &singles, rank, &z)) {
            drive[(s.a, s.i)] = hat(k) * v;
        }

        let mut p3_p2_map: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); nk2];
        let mut holes_by_kap: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
        for &hc in &cs.core_indices {
            holes_by_kap.entry(cs.orbs[hc].kappa).or_default().push(hc);
        }

        for (bt_idx, dt) in bra.triples.iter().enumerate() {
            let t = &bra.triples_basis[dt.triple];
            let jp = 0.5 * f64::from(t.j2);
            let oi = &cs.orbs[dt.i];
            let ji = oi.j;
            for peel in &t.peel {
                let r = peel.spectator;
                let or = &cs.orbs[r];
                let jr = or.j;
                let j_pq = peel.j as f64;

                // (a) Direct + `[z, T_2]` creating `(r, \tilde{i})_K` on top of `(p, q)_{J_k}`:
                if peel.j == ket.j_tot && (oi.l + or.l) % 2 == op_par {
                    let drv = drive[(r, dt.i)];
                    if drv != 0.0 {
                        if let Some(&kp_idx) = ket_p2_idx.get(&(peel.p, peel.q)) {
                            // Adjoint of (2) with `bra <-> ket`:
                            //   Edmonds (6.1.5): phase(J_k + j_r + j_i + J_b) hat(J_p) hat(K) {J_k j_r J_p; j_i J_b K}
                            //   WE reduced: hat(J_b) / hat(K) * drive[(r, i)]
                            let coeff = phase(jk + jr + ji + jb)
                                * hat(jp)
                                * hat(jb)
                                * wigner6j(jk, jr, jp, ji, jb, k);
                            if coeff != 0.0 {
                                *p3_p2_map[kp_idx].entry(bt_idx).or_insert(0.0) +=
                                    peel.weight * coeff * drv;
                            }
                        }
                    }
                }

                // (b) Hole-substitution `[a_h^dag, T_2]` (`-hole_t * z[(h, x)]` with spectator `r`):
                let par_2p1h = (cs.orbs[peel.p].l + cs.orbs[peel.q].l + oi.l) % 2;
                for h_list in holes_by_kap.values() {
                    let oh0 = &cs.orbs[h_list[0]];
                    if oh0.l % 2 != par_2p1h {
                        continue;
                    }
                    let jh = oh0.j;
                    if !triangle(j_pq, ji, jh) || !triangle(jr, jh, jb) {
                        continue;
                    }
                    let rec = recouple_pair_hole(j_pq, jr, jp, ji, jb, jh);
                    if rec.abs() < 1e-16 {
                        continue;
                    }
                    let ea_fac = phase(j_pq + ji - jh + 1.0) * hat(j_pq) / hat(jh);
                    for &hc in h_list {
                        let t2 = hbar.ladders.t2(peel.j, peel.p, peel.q, hc, dt.i);
                        if t2 == 0.0 {
                            continue;
                        }
                        let t_w = -peel.weight * rec * ea_fac * t2 / pair_norm(hc, dt.i);
                        // Now contract `z[(hc, x)]` on active `hc -> x` with spectator `r` (r is FIRST
                        // in `[r, (pq, i)_jh]_{J_b}`, so swap `(r, jh) -> (jh, r)` on bra and `(r, x) -> (x, r)`
                        // on ket, or keep active-first in `lift(jh, jx, jr, jb, jk, k)`!):
                        for &x in &cs.virt_indices {
                            let z_hx = z[(hc, x)];
                            if z_hx == 0.0 {
                                continue;
                            }
                            let jx = cs.orbs[x].j;
                            if !triangle(jh, jx, k) || !triangle(jr, jx, jk) {
                                continue;
                            }
                            let (a, b, pair_w) = if r == x {
                                if !ket.j_tot.is_multiple_of(2) {
                                    continue;
                                }
                                (r, r, std::f64::consts::SQRT_2)
                            } else if r < x {
                                (r, x, 1.0)
                            } else {
                                (x, r, -phase(jr + jx - jk))
                            };
                            let Some(&kp_idx) = ket_p2_idx.get(&(a, b)) else {
                                continue;
                            };
                            // Swap `(r, jh) -> (jh, r)` on bra (`phase(jr + jh - jb)`) and `(r, x) -> (x, r)`
                            // on ket (`phase(jr + jx - jk)` — angular CG swap, fermionic `a_r^dag` stays on left
                            // in both bra and ket so zero fermionic sign!).
                            let swaps = phase(jr + jh - jb + jr + jx - jk);
                            let lf = lift(jh, jx, jr, jb, jk, k);
                            let val = t_w * pair_w * swaps * lf * z_hx;
                            if val != 0.0 {
                                *p3_p2_map[kp_idx].entry(bt_idx).or_insert(0.0) += val;
                            }
                        }
                    }
                }
            }
        }
        let p3_p2: Vec<Vec<(usize, f64)>> = p3_p2_map
            .into_iter()
            .map(|m| m.into_iter().filter(|&(_, v)| v.abs() > 1e-16).collect())
            .collect();

        // 4. `bra 3p1h <- ket 3p1h` (particle `r` + hole `i` blocks, grouped by radial spectators)
        let p3_p3 = build_triple_blocks(bra, ket, k, &z);

        Ok(Self {
            p2_p2,
            p2_p3,
            p3_p2,
            p3_p3,
            n_bra_2p: nb2,
            n_bra_3p: nb3,
            n_ket_2p: nk2,
            n_ket_3p: nk3,
            bra_sector: (bra.j_tot, bra.parity),
            ket_sector: (ket.j_tot, ket.parity),
            rank,
            basis_key: hbar.key,
        })
    }

    pub fn apply(&self, x: &[f64]) -> Vec<f64> {
        self.action(x, false)
    }

    pub fn apply_transpose(&self, x: &[f64]) -> Vec<f64> {
        self.action(x, true)
    }

    pub fn moment(&self, left: &[f64], right: &[f64]) -> f64 {
        let y = self.apply(right);
        assert_eq!(left.len(), y.len());
        left.iter().zip(y).map(|(l, v)| l * v).sum()
    }

    /// Checked directed reduced matrix element `<L_bra || Obar || R_ket>` between two `DeaRoot`s.
    pub fn try_matrix_element(&self, bra: &DeaRoot, ket: &DeaRoot) -> Result<f64> {
        ensure!(bra.sector == self.bra_sector, "DEA bra sector mismatch");
        ensure!(ket.sector == self.ket_sector, "DEA ket sector mismatch");
        ensure!(bra.basis_key == self.basis_key, "DEA bra reference mismatch");
        ensure!(ket.basis_key == self.basis_key, "DEA ket reference mismatch");
        ensure!(bra.left.len() == self.n_bra_2p + self.n_bra_3p, "DEA bra dimension mismatch");
        ensure!(ket.right.len() == self.n_ket_2p + self.n_ket_3p, "DEA ket dimension mismatch");
        Ok(self.moment(&bra.left, &ket.right))
    }

    /// Convenience directed reduced matrix element `<L_bra || Obar || R_ket>` between two `DeaRoot`s.
    pub fn matrix_element(&self, bra: &DeaRoot, ket: &DeaRoot) -> f64 {
        self.try_matrix_element(bra, ket).expect("invalid DEA tensor matrix element arguments")
    }

    /// Diagonal reduced expectation value `<L || Obar || R>`.
    pub fn expectation(&self, root: &DeaRoot) -> f64 {
        self.matrix_element(root, root)
    }
}

/// Evaluate the exact undressed reduced one-body expectation value `<c || O^(rank) || c>` for a
/// normalized `2p` CI amplitude vector `c` over `pairs` at total angular momentum `j_tot`.
pub(crate) fn bare_2p_reduced_expectation(
    cs: &CoulombSpace,
    pairs: &[DeaPair],
    j_tot: usize,
    amps: &[f64],
    rank: usize,
    reduced: &[f64],
) -> f64 {
    let n = cs.orbs.len();
    let jf = j_tot as f64;
    let k = rank as f64;
    if !triangle(jf, jf, k) {
        return 0.0;
    }
    let mut by_spec: BTreeMap<usize, Vec<(usize, f64)>> = BTreeMap::new();
    for (&pair, &amp) in pairs.iter().zip(amps) {
        if amp == 0.0 {
            continue;
        }
        for (active, spec, w) in pair_legs(cs, pair, jf) {
            by_spec.entry(spec).or_default().push((active, amp * w));
        }
    }
    let mut total = 0.0;
    for (spec, list) in by_spec {
        let js = cs.orbs[spec].j;
        for &(a, wa) in &list {
            let ja = cs.orbs[a].j;
            for &(d, wd) in &list {
                let op_ad = reduced[a * n + d];
                if op_ad != 0.0 {
                    total += wa * wd * lift(ja, cs.orbs[d].j, js, jf, jf, k) * op_ad;
                }
            }
        }
    }
    total
}

/// Exact coherent one-particle density matrix per Dirac `kappa` for a `2p` state `amps`
/// (`sum_kap Tr(rho^(kap)) = 2 * ||amps||^2`), preserving all off-diagonal radial interference.
pub(crate) fn coherent_2p_virtual_1rdm(
    cs: &CoulombSpace,
    pairs: &[DeaPair],
    j_tot: usize,
    amps: &[f64],
) -> BTreeMap<i32, Mat<f64>> {
    let mut local = vec![0usize; cs.orbs.len()];
    let mut rdm: BTreeMap<i32, Mat<f64>> = BTreeMap::new();
    for (&kap, ids) in &cs.virt_by_kap {
        for (pos, &id) in ids.iter().enumerate() {
            local[id] = pos;
        }
        rdm.insert(kap, Mat::zeros(ids.len(), ids.len()));
    }
    let jf = j_tot as f64;
    let mut by_spec: BTreeMap<(usize, i32), Vec<(usize, f64)>> = BTreeMap::new();
    for (&pair, &amp) in pairs.iter().zip(amps) {
        if amp == 0.0 {
            continue;
        }
        for (active, spec, w) in pair_legs(cs, pair, jf) {
            let kap = cs.orbs[active].kappa;
            by_spec.entry((spec, kap)).or_default().push((local[active], amp * w));
        }
    }
    for ((_, kap), list) in by_spec {
        let m = rdm.get_mut(&kap).unwrap();
        for &(i, wi) in &list {
            for &(j, wj) in &list {
                m[(i, j)] += wi * wj;
            }
        }
    }
    rdm
}

impl DeaTensor {
    /// Biorthogonal reduced transition magnitude `sqrt(|<L_a || Obar || R_b> <L_b || Obar || R_a>|)`.
    pub fn transition_strength(
        fwd: &Self,
        rev: &Self,
        bra: &DeaRoot,
        ket: &DeaRoot,
    ) -> Result<f64> {
        ensure!(fwd.rank == rev.rank, "transition tensor ranks differ");
        ensure!(
            fwd.basis_key == rev.basis_key,
            "transition tensors belong to different references"
        );
        let ab = fwd.try_matrix_element(bra, ket)?;
        let ba = rev.try_matrix_element(ket, bra)?;
        Ok((ab.abs() * ba.abs()).sqrt())
    }

    fn action(&self, x: &[f64], transpose: bool) -> Vec<f64> {
        let (in2, in3, out2, out3) = if transpose {
            (self.n_bra_2p, self.n_bra_3p, self.n_ket_2p, self.n_ket_3p)
        } else {
            (self.n_ket_2p, self.n_ket_3p, self.n_bra_2p, self.n_bra_3p)
        };
        assert_eq!(x.len(), in2 + in3);
        let (x2, x3) = x.split_at(in2);
        let mut y = vec![0.0; out2 + out3];
        let (y2, y3) = y.split_at_mut(out2);

        // `2p <-> 2p`
        if in2 > 0 && out2 > 0 {
            let xc = Mat::from_fn(in2, 1, |i, _| x2[i]);
            let yc =
                if transpose { matmul_tr_a(&self.p2_p2, &xc) } else { matmul(&self.p2_p2, &xc) };
            for i in 0..out2 {
                y2[i] += yc[(i, 0)];
            }
        }

        // `2p <-> 3p1h`
        if !transpose {
            for (bp, row) in self.p2_p3.iter().enumerate() {
                let mut acc = 0.0;
                for &(kt, w) in row {
                    acc += w * x3[kt];
                }
                y2[bp] += acc;
            }
            for (kp, col) in self.p3_p2.iter().enumerate() {
                let v = x2[kp];
                if v != 0.0 {
                    for &(bt, w) in col {
                        y3[bt] += w * v;
                    }
                }
            }
        } else {
            for (bp, row) in self.p2_p3.iter().enumerate() {
                let v = x2[bp];
                if v != 0.0 {
                    for &(kt, w) in row {
                        y3[kt] += w * v;
                    }
                }
            }
            for (kp, col) in self.p3_p2.iter().enumerate() {
                let mut acc = 0.0;
                for &(bt, w) in col {
                    acc += w * x3[bt];
                }
                y2[kp] += acc;
            }
        }

        // `3p1h <-> 3p1h`
        for b in &self.p3_p3 {
            let (rows, cols) = if transpose {
                (b.matrix.ncols(), b.matrix.nrows())
            } else {
                (b.matrix.nrows(), b.matrix.ncols())
            };
            for chunk in b.columns.chunks(64) {
                let mut panel = Mat::zeros(cols, chunk.len());
                for (c, (b_col, k_col)) in chunk.iter().enumerate() {
                    let src = if transpose { b_col } else { k_col };
                    for leg in src.iter() {
                        panel[(leg.radial, c)] += leg.weight * x3[leg.index];
                    }
                }
                let out = if transpose {
                    matmul_tr_a(&b.matrix, &panel)
                } else {
                    matmul(&b.matrix, &panel)
                };
                for (c, (b_col, k_col)) in chunk.iter().enumerate() {
                    let dst = if transpose { k_col } else { b_col };
                    for leg in dst.iter() {
                        y3[leg.index] += leg.weight * out[(leg.radial, c)];
                    }
                }
            }
            let _ = rows;
        }

        y
    }
}

/// Similarity-transformed single-particle operator blocks `(z, drive)` precomputed once per
/// `(rank, parity, reduced)` on a shared closed-shell CCSD reference `RadialHBar`.
pub struct DressedDeaOperator {
    z: Mat<f64>,
    drive: Mat<f64>,
    rank: usize,
    parity: u8,
    basis_key: u64,
}

impl DressedDeaOperator {
    /// Dress `reduced[p * n + q] = <p || O^(rank) || q>` (`rank` 1 or 2, `parity` 0 even / 1 odd)
    /// once on `sector`'s shared `RadialHBar` for reuse across all sectors sharing that reference.
    pub fn for_sector(
        sector: &DeaHamiltonian<'_>,
        rank: usize,
        parity: u8,
        reduced: &[f64],
    ) -> Result<Self> {
        Self::from_hbar(&sector.hbar, rank, parity, reduced)
    }

    pub(in crate::dcb::cc) fn from_hbar(
        hbar: &RadialHBar<'_>,
        rank: usize,
        parity: u8,
        reduced: &[f64],
    ) -> Result<Self> {
        ensure!(matches!(rank, 1 | 2), "expected tensor rank 1 or 2");
        ensure!(parity <= 1, "operator parity must be 0 or 1");
        let cs = hbar.cs;
        let n = cs.orbs.len();
        ensure!(
            reduced.len() == n * n && reduced.iter().all(|v| v.is_finite()),
            "invalid reduced one-body operator"
        );
        let z = dipole::dressed(cs, hbar.core, reduced);
        let op_par = usize::from(parity);
        let k = rank as f64;
        let mut singles = Vec::new();
        for &i in &cs.core_indices {
            for &a in &cs.virt_indices {
                let (oa, oi) = (&cs.orbs[a], &cs.orbs[i]);
                if (oa.l + oi.l) % 2 == op_par && triangle(oa.j, oi.j, k) {
                    singles.push(Single { i, a });
                }
            }
        }
        let mut drive = Mat::<f64>::zeros(n, n);
        for (s, v) in singles.iter().zip(dipole::right_singles(hbar, &singles, rank, &z)) {
            drive[(s.a, s.i)] = hat(k) * v;
        }
        Ok(Self { z, drive, rank, parity, basis_key: hbar.key })
    }
}

/// Exact biorthogonal `DEA-EOM-CCSD` reduced transition one-particle density matrix
/// `(gamma_z, gamma_drive)` for a directed pair `(L_bra, R_ket)` at tensor rank `K` (`1` or `2`).
///
/// Evaluating `<L_bra || Obar^(K) || R_ket>` for any operator of matching `(rank, parity)` reduces
/// to `Tr(gamma_z^T z) + Tr(gamma_drive^T drive)`, avoiding full `3p1h x 3p1h` operator assembly
/// when only a few eigenstates are needed.
pub struct DeaTransitionDensity {
    gamma_z: Mat<f64>,
    gamma_drive: Mat<f64>,
    rank: usize,
    op_parity: u8,
    basis_key: u64,
}

impl DeaTransitionDensity {
    /// Build the exact rank-`rank` biorthogonal transition density `<L_bra || ... || R_ket>`
    /// directly from eigenvector slices without materializing the full `DeaTensor`.
    pub fn from_vectors(
        bra: &DeaHamiltonian<'_>,
        ket: &DeaHamiltonian<'_>,
        rank: usize,
        bra_left: &[f64],
        ket_right: &[f64],
    ) -> Result<Self> {
        ensure!(matches!(rank, 1 | 2), "expected tensor rank 1 or 2");
        let hbar = &bra.hbar;
        let cs = hbar.cs;
        ensure!(
            hbar.key == ket.hbar.key,
            "DEA transition requires a common closed-shell CCSD reference"
        );
        ensure!(bra_left.len() == bra.dimension(), "DEA bra dimension mismatch");
        ensure!(ket_right.len() == ket.dimension(), "DEA ket dimension mismatch");
        let n = cs.orbs.len();
        let jb = bra.j_tot as f64;
        let jk = ket.j_tot as f64;
        let k = rank as f64;
        let op_parity = bra.parity ^ ket.parity;
        let mut gamma_z = Mat::<f64>::zeros(n, n);
        let mut gamma_drive = Mat::<f64>::zeros(n, n);
        if !triangle(jb, jk, k) {
            return Ok(Self { gamma_z, gamma_drive, rank, op_parity, basis_key: hbar.key });
        }

        let op_par = usize::from(op_parity);
        let (lb2, lb3) = bra_left.split_at(bra.pairs.len());
        let (rk2, rk3) = ket_right.split_at(ket.pairs.len());

        // 1. `2p -> 2p` grouped by spectator orbital: `O(np * N_v)`.
        let mut ket_by_spec: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
        for (c, &pk) in ket.pairs.iter().enumerate() {
            let rk = rk2[c];
            if rk == 0.0 {
                continue;
            }
            for (d, spec_k, wk) in pair_legs(cs, pk, jk) {
                ket_by_spec[spec_k].push((d, rk * wk));
            }
        }
        for (r, &pb) in bra.pairs.iter().enumerate() {
            let lb = lb2[r];
            if lb == 0.0 {
                continue;
            }
            for (a, spec_b, wb) in pair_legs(cs, pb, jb) {
                let list = &ket_by_spec[spec_b];
                if list.is_empty() {
                    continue;
                }
                let (ja, js) = (cs.orbs[a].j, cs.orbs[spec_b].j);
                let lb_wb = lb * wb;
                for &(d, rk_wk) in list {
                    let jd = cs.orbs[d].j;
                    gamma_z[(a, d)] += lb_wb * rk_wk * lift(ja, jd, js, jb, jk, k);
                }
            }
        }

        let bra_p2_idx: HashMap<(usize, usize), usize> =
            bra.pairs.iter().enumerate().map(|(i, p)| ((p.a, p.b), i)).collect();
        let ket_p2_idx: HashMap<(usize, usize), usize> =
            ket.pairs.iter().enumerate().map(|(i, p)| ((p.a, p.b), i)).collect();

        // 2. `bra 2p <- ket 3p1h`: contributes to `gamma_z[(i, r)]`.
        for (kt_idx, dt) in ket.triples.iter().enumerate() {
            let rk = rk3[kt_idx];
            if rk == 0.0 {
                continue;
            }
            let t = &ket.triples_basis[dt.triple];
            let jp = 0.5 * f64::from(t.j2);
            let oi = &cs.orbs[dt.i];
            let ji = oi.j;
            for peel in &t.peel {
                if peel.j != bra.j_tot {
                    continue;
                }
                let r = peel.spectator;
                let or = &cs.orbs[r];
                if (oi.l + or.l) % 2 != op_par {
                    continue;
                }
                let Some(&bp_idx) = bra_p2_idx.get(&(peel.p, peel.q)) else {
                    continue;
                };
                let lb = lb2[bp_idx];
                if lb == 0.0 {
                    continue;
                }
                let jr = or.j;
                let coeff = phase(jb + jr + ji + jk)
                    * phase(jb - jk)
                    * phase(jr - ji)
                    * hat(jp)
                    * hat(jk)
                    * wigner6j(jb, jr, jp, ji, jk, k);
                if coeff != 0.0 {
                    gamma_z[(dt.i, r)] += lb * rk * peel.weight * coeff;
                }
            }
        }

        // 3. `bra 3p1h <- ket 2p`:
        //    (a) Direct + `[z, T_2]` -> `gamma_drive[(r, i)]`
        //    (b) Hole-substitution factored through `u_rh[(r, hc)]` -> `gamma_z[(hc, x)]`
        let mut holes_by_kap: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
        for &hc in &cs.core_indices {
            holes_by_kap.entry(cs.orbs[hc].kappa).or_default().push(hc);
        }
        let mut u_rh = Mat::<f64>::zeros(n, n);
        for (bt_idx, dt) in bra.triples.iter().enumerate() {
            let lb = lb3[bt_idx];
            if lb == 0.0 {
                continue;
            }
            let t = &bra.triples_basis[dt.triple];
            let jp = 0.5 * f64::from(t.j2);
            let oi = &cs.orbs[dt.i];
            let ji = oi.j;
            for peel in &t.peel {
                let r = peel.spectator;
                let or = &cs.orbs[r];
                let jr = or.j;
                let j_pq = peel.j as f64;

                if peel.j == ket.j_tot && (oi.l + or.l) % 2 == op_par {
                    if let Some(&kp_idx) = ket_p2_idx.get(&(peel.p, peel.q)) {
                        let rk = rk2[kp_idx];
                        if rk != 0.0 {
                            let coeff = phase(jk + jr + ji + jb)
                                * hat(jp)
                                * hat(jb)
                                * wigner6j(jk, jr, jp, ji, jb, k);
                            if coeff != 0.0 {
                                gamma_drive[(r, dt.i)] += lb * rk * peel.weight * coeff;
                            }
                        }
                    }
                }

                let par_2p1h = (cs.orbs[peel.p].l + cs.orbs[peel.q].l + oi.l) % 2;
                for h_list in holes_by_kap.values() {
                    let oh0 = &cs.orbs[h_list[0]];
                    if oh0.l % 2 != par_2p1h {
                        continue;
                    }
                    let jh = oh0.j;
                    if !triangle(j_pq, ji, jh) || !triangle(jr, jh, jb) {
                        continue;
                    }
                    let rec = recouple_pair_hole(j_pq, jr, jp, ji, jb, jh);
                    if rec.abs() < 1e-16 {
                        continue;
                    }
                    let ea_fac = phase(j_pq + ji - jh + 1.0) * hat(j_pq) / hat(jh);
                    let base = -lb * peel.weight * rec * ea_fac;
                    for &hc in h_list {
                        let t2 = hbar.ladders.t2(peel.j, peel.p, peel.q, hc, dt.i);
                        if t2 != 0.0 {
                            u_rh[(r, hc)] += base * t2 / pair_norm(hc, dt.i);
                        }
                    }
                }
            }
        }
        for &r in &cs.virt_indices {
            let jr = cs.orbs[r].j;
            for &hc in &cs.core_indices {
                let u = u_rh[(r, hc)];
                if u == 0.0 {
                    continue;
                }
                let jh = cs.orbs[hc].j;
                for &x in &cs.virt_indices {
                    let jx = cs.orbs[x].j;
                    if !triangle(jh, jx, k) || !triangle(jr, jx, jk) {
                        continue;
                    }
                    let (a, b, pair_w) = if r == x {
                        if !ket.j_tot.is_multiple_of(2) {
                            continue;
                        }
                        (r, r, std::f64::consts::SQRT_2)
                    } else if r < x {
                        (r, x, 1.0)
                    } else {
                        (x, r, -phase(jr + jx - jk))
                    };
                    let Some(&kp_idx) = ket_p2_idx.get(&(a, b)) else {
                        continue;
                    };
                    let rk = rk2[kp_idx];
                    if rk == 0.0 {
                        continue;
                    }
                    let swaps = phase(jr + jh - jb + jr + jx - jk);
                    let lf = lift(jh, jx, jr, jb, jk, k);
                    gamma_z[(hc, x)] += u * rk * pair_w * swaps * lf;
                }
            }
        }

        // 4. `bra 3p1h <- ket 3p1h` via linear two-pointer merge on sorted `TripleSpecIndex`.
        let bra_groups = bra.triple_groups();
        let ket_groups = ket.triple_groups();
        let mut factor_cache: HashMap<(TripleGeom, TripleAxis, TripleAxis), f64> = HashMap::new();
        let mut vb_buf = Vec::<f64>::new();
        let mut vk_buf = Vec::<f64>::new();
        let b_list = &bra_groups.entries;
        let k_list = &ket_groups.entries;
        let (mut bi, mut ki) = (0usize, 0usize);
        while bi < b_list.len() && ki < k_list.len() {
            match b_list[bi].0.cmp(&k_list[ki].0) {
                std::cmp::Ordering::Less => {
                    bi += 1;
                    continue;
                }
                std::cmp::Ordering::Greater => {
                    ki += 1;
                    continue;
                }
                std::cmp::Ordering::Equal => {}
            }
            let spec = b_list[bi].0;
            let b_axes = &b_list[bi].1;
            let k_axes = &k_list[ki].1;
            bi += 1;
            ki += 1;
            let geom = match spec {
                TripleSpec::Particle { j_pq, hole, .. } => {
                    TripleGeom::Particle { j_pq, hole_kap: cs.orbs[hole].kappa }
                }
                TripleSpec::Hole { triple } => {
                    TripleGeom::Hole { j2_p: bra.triples_basis[triple].j2 }
                }
            };
            let channels = match geom {
                TripleGeom::Particle { .. } => &cs.virt_by_kap,
                TripleGeom::Hole { .. } => &cs.core_by_kap,
            };
            for &(ba, ref b_col) in b_axes {
                let rows = &channels[&ba.kappa];
                vb_buf.clear();
                vb_buf.resize(rows.len(), 0.0);
                let mut b_nz = false;
                for leg in b_col.iter() {
                    let v = leg.weight * lb3[leg.index];
                    if v != 0.0 {
                        vb_buf[leg.radial] += v;
                        b_nz = true;
                    }
                }
                if !b_nz {
                    continue;
                }
                for &(ka, ref k_col) in k_axes {
                    let factor = *factor_cache.entry((geom, ba, ka)).or_insert_with(|| {
                        let (jo, ji) = (j_from_kappa(ba.kappa), j_from_kappa(ka.kappa));
                        if !triangle(jo, ji, k) {
                            return 0.0;
                        }
                        let (po, pi) = (0.5 * f64::from(ba.j2_p), 0.5 * f64::from(ka.j2_p));
                        match geom {
                            TripleGeom::Particle { j_pq, hole_kap } => {
                                let jp = j_pq as f64;
                                let jh = j_from_kappa(hole_kap);
                                let swaps = phase(jp + jo - po + jp + ji - pi);
                                swaps * lift(jo, ji, jp, po, pi, k) * lift(po, pi, jh, jb, jk, k)
                            }
                            TripleGeom::Hole { j2_p } => {
                                let jp = 0.5 * f64::from(j2_p);
                                let swaps = phase(jp + jo - jb + jp + ji - jk);
                                -swaps * phase(jo - ji + k) * lift(jo, ji, jp, jb, jk, k)
                            }
                        }
                    });
                    if factor == 0.0 {
                        continue;
                    }
                    let cols = &channels[&ka.kappa];
                    vk_buf.clear();
                    vk_buf.resize(cols.len(), 0.0);
                    let mut k_nz = false;
                    for leg in k_col.iter() {
                        let v = leg.weight * rk3[leg.index];
                        if v != 0.0 {
                            vk_buf[leg.radial] += v;
                            k_nz = true;
                        }
                    }
                    if !k_nz {
                        continue;
                    }
                    match geom {
                        TripleGeom::Particle { .. } => {
                            for (r, &rb) in rows.iter().enumerate() {
                                let fvb = factor * vb_buf[r];
                                if fvb == 0.0 {
                                    continue;
                                }
                                for (c, &ck) in cols.iter().enumerate() {
                                    gamma_z[(rb, ck)] += fvb * vk_buf[c];
                                }
                            }
                        }
                        TripleGeom::Hole { .. } => {
                            for (r, &rb) in rows.iter().enumerate() {
                                let fvb = factor * vb_buf[r];
                                if fvb == 0.0 {
                                    continue;
                                }
                                for (c, &ck) in cols.iter().enumerate() {
                                    gamma_z[(ck, rb)] += fvb * vk_buf[c];
                                }
                            }
                        }
                    }
                }
            }
        }

        Ok(Self { gamma_z, gamma_drive, rank, op_parity, basis_key: hbar.key })
    }

    /// Checked transition density `<L_bra || ... || R_ket>` between two `DeaRoot`s.
    pub fn between(
        bra: &DeaHamiltonian<'_>,
        ket: &DeaHamiltonian<'_>,
        rank: usize,
        bra_root: &DeaRoot,
        ket_root: &DeaRoot,
    ) -> Result<Self> {
        ensure!(bra_root.sector == (bra.j_tot, bra.parity), "DEA bra sector mismatch");
        ensure!(ket_root.sector == (ket.j_tot, ket.parity), "DEA ket sector mismatch");
        ensure!(bra_root.basis_key == bra.hbar.key, "DEA bra reference mismatch");
        ensure!(ket_root.basis_key == ket.hbar.key, "DEA ket reference mismatch");
        Self::from_vectors(bra, ket, rank, &bra_root.left, &ket_root.right)
    }

    /// Evaluate `<L_bra || Obar^(rank) || R_ket>` against a pre-dressed one-body operator.
    pub fn expect(&self, op: &DressedDeaOperator) -> Result<f64> {
        ensure!(self.rank == op.rank, "DEA operator rank mismatch");
        ensure!(self.op_parity == op.parity, "DEA operator parity mismatch");
        ensure!(self.basis_key == op.basis_key, "DEA operator reference mismatch");
        let n = self.gamma_z.nrows();
        let mut total = 0.0;
        for c in 0..n {
            for r in 0..n {
                let gz = self.gamma_z[(r, c)];
                if gz != 0.0 {
                    total += gz * op.z[(r, c)];
                }
                let gd = self.gamma_drive[(r, c)];
                if gd != 0.0 {
                    total += gd * op.drive[(r, c)];
                }
            }
        }
        Ok(total)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum TripleSpec {
    Particle { p: usize, q: usize, j_pq: usize, hole: usize },
    Hole { triple: usize },
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum TripleGeom {
    Particle { j_pq: usize, hole_kap: i32 },
    Hole { j2_p: i32 },
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct TripleAxis {
    kappa: i32,
    j2_p: i32,
}

/// Cached sorted per-sector `3p1h` spectator index shared across `DeaTensor` and `DeaTransitionDensity`.
pub(super) struct TripleSpecIndex {
    entries: Vec<(TripleSpec, Vec<(TripleAxis, Column)>)>,
}

pub(super) fn build_triple_spec_index(sector: &DeaHamiltonian<'_>) -> TripleSpecIndex {
    let cs = sector.hbar.cs;
    let mut local = vec![0usize; cs.orbs.len()];
    for ids in cs.core_by_kap.values().chain(cs.virt_by_kap.values()) {
        for (pos, &id) in ids.iter().enumerate() {
            local[id] = pos;
        }
    }
    let mut flat: Vec<(TripleSpec, TripleAxis, Leg)> = Vec::with_capacity(sector.triples.len() * 5);
    for (index, dt) in sector.triples.iter().enumerate() {
        let t = &sector.triples_basis[dt.triple];
        let mut push = |spec, orb: usize, weight: f64| {
            let axis = TripleAxis { kappa: cs.orbs[orb].kappa, j2_p: t.j2 };
            flat.push((spec, axis, Leg { index, radial: local[orb], weight }));
        };
        push(TripleSpec::Hole { triple: dt.triple }, dt.i, 1.0);
        for peel in &t.peel {
            push(
                TripleSpec::Particle { p: peel.p, q: peel.q, j_pq: peel.j, hole: dt.i },
                peel.spectator,
                peel.weight,
            );
        }
    }
    flat.sort_unstable_by_key(|&(spec, axis, _)| (spec, axis));
    let mut entries: Vec<(TripleSpec, Vec<(TripleAxis, Column)>)> = Vec::new();
    let mut i = 0;
    while i < flat.len() {
        let spec = flat[i].0;
        let mut axes = Vec::new();
        while i < flat.len() && flat[i].0 == spec {
            let axis = flat[i].1;
            let start = i;
            while i < flat.len() && flat[i].0 == spec && flat[i].1 == axis {
                i += 1;
            }
            let col: Column = flat[start..i].iter().map(|&(_, _, leg)| leg).collect();
            axes.push((axis, col));
        }
        entries.push((spec, axes));
    }
    TripleSpecIndex { entries }
}

fn build_triple_blocks(
    bra: &DeaHamiltonian<'_>,
    ket: &DeaHamiltonian<'_>,
    rank: f64,
    z: &Mat<f64>,
) -> Vec<TripleBlock> {
    let cs = bra.hbar.cs;
    let bra_groups = bra.triple_groups();
    let ket_groups = ket.triple_groups();
    let (jb, jk) = (bra.j_tot as f64, ket.j_tot as f64);

    let mut blocks: BTreeMap<(TripleGeom, TripleAxis, TripleAxis), TripleBlock> = BTreeMap::new();
    let b_list = &bra_groups.entries;
    let k_list = &ket_groups.entries;
    let (mut bi, mut ki) = (0usize, 0usize);
    while bi < b_list.len() && ki < k_list.len() {
        match b_list[bi].0.cmp(&k_list[ki].0) {
            std::cmp::Ordering::Less => {
                bi += 1;
                continue;
            }
            std::cmp::Ordering::Greater => {
                ki += 1;
                continue;
            }
            std::cmp::Ordering::Equal => {}
        }
        let spec = b_list[bi].0;
        let b_axes = &b_list[bi].1;
        let k_axes = &k_list[ki].1;
        bi += 1;
        ki += 1;
        let geom = match spec {
            TripleSpec::Particle { j_pq, hole, .. } => {
                TripleGeom::Particle { j_pq, hole_kap: cs.orbs[hole].kappa }
            }
            TripleSpec::Hole { triple } => TripleGeom::Hole { j2_p: bra.triples_basis[triple].j2 },
        };
        for &(ba, ref b_col) in b_axes {
            for &(ka, ref k_col) in k_axes {
                let key = (geom, ba, ka);
                if let Some(block) = blocks.get_mut(&key) {
                    block.columns.push((b_col.clone(), k_col.clone()));
                    continue;
                }
                let (jo, ji) = (j_from_kappa(ba.kappa), j_from_kappa(ka.kappa));
                if !triangle(jo, ji, rank) {
                    continue;
                }
                let (po, pi) = (0.5 * f64::from(ba.j2_p), 0.5 * f64::from(ka.j2_p));
                let (factor, channels) = match geom {
                    TripleGeom::Particle { j_pq, hole_kap } => {
                        let jp = j_pq as f64;
                        let jh = j_from_kappa(hole_kap);
                        // Active particle `r` is SECOND in `(j_pq, r)_{J_p}` -> swap on both sides
                        // before active-first `lift`, then lift `J_p` with spectator hole `j_h`.
                        let swaps = phase(jp + jo - po + jp + ji - pi);
                        (
                            swaps * lift(jo, ji, jp, po, pi, rank) * lift(po, pi, jh, jb, jk, rank),
                            &cs.virt_by_kap,
                        )
                    }
                    TripleGeom::Hole { j2_p } => {
                        let jp = 0.5 * f64::from(j2_p);
                        // Hole is SECOND in `(J_p, \tilde{i})_J` -> identical to `ea/operator/pairs.rs:100-101`!
                        let swaps = phase(jp + jo - jb + jp + ji - jk);
                        (
                            -swaps * phase(jo - ji + rank) * lift(jo, ji, jp, jb, jk, rank),
                            &cs.core_by_kap,
                        )
                    }
                };
                if factor == 0.0 {
                    continue;
                }
                let (rows, cols) = (&channels[&ba.kappa], &channels[&ka.kappa]);
                let matrix = Mat::from_fn(rows.len(), cols.len(), |r, c| {
                    let v = match geom {
                        TripleGeom::Particle { .. } => z[(rows[r], cols[c])],
                        TripleGeom::Hole { .. } => z[(cols[c], rows[r])],
                    };
                    factor * v
                });
                if matrix.norm_max() == 0.0 {
                    continue;
                }
                blocks.insert(
                    key,
                    TripleBlock { matrix, columns: vec![(b_col.clone(), k_col.clone())] },
                );
            }
        }
    }
    blocks.into_values().collect()
}
