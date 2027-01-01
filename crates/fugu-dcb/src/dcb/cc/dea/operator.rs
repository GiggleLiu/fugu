//! Reduced fixed-amplitude one-body tensor matrix elements
//! `<Psi_f(J_f, pi_f) || Obar^(K) || Psi_i(J_i, pi_i)>`
//! between `DEA-EOM-CCSD` (`2p + 3p1h`) sectors on a common closed-shell `X^{2+}` CCSD reference.
//!
//! Supports E1 (`rank = 1, odd`), M1 & Lande `g_J` (`rank = 1, even`), and E2 (`rank = 2, even`).

use super::super::basis::{Basis, Double, Single};
use super::super::dipole;
use super::super::hbar::RadialHBar;
use super::super::sector_2p2h::Sector;
use super::super::solver;
use super::super::tensor::{hat, lift, pair_norm, phase, triangle};
use super::hamiltonian::{DeaHamiltonian, DeaPair, DeaRoot, HoleSigmaPair};
use super::FastMap;
use crate::angular::{wigner6j, wigner9j};
use crate::dcb::all_order::CoulombSpace;
use crate::dcb::bspline::j_from_kappa;
use crate::dcb::ip_ccsd::operator::{DressedIpOperator, HoleRho2pBlock, HoleRhoBlock};
use crate::linalg::matmul;
use anyhow::{ensure, Result};
use colmat::linalg::matmul::matmul as gemm;
use colmat::{Accum, Mat, MatMut, MatRef, Par};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

#[derive(Clone, Copy)]
struct Leg {
    index: usize,
    radial: usize,
    weight: f64,
}

type Column = Arc<[Leg]>;

/// Ordered active-first legs of a canonical `2p` pair `|(a, b)_J>`.
fn pair_legs(cs: &CoulombSpace, p: DeaPair, j: f64) -> impl Iterator<Item = (usize, usize, f64)> {
    let norm = 1.0 / pair_norm(p.a, p.b);
    let swap = -phase(cs.orbs[p.a].j + cs.orbs[p.b].j - j);
    [(p.a, p.b, norm), (p.b, p.a, swap)].into_iter().take(if p.a == p.b { 1 } else { 2 })
}

/// Exact recoupling `[(j_pq, j_r)_{J_p}, j_i]_J -> [j_r, (j_pq, j_i)_{j_x}]_J`.
pub(super) fn recouple_pair_hole(j_pq: f64, jr: f64, jp: f64, ji: f64, jf: f64, jx: f64) -> f64 {
    phase(1.0 + ji + jf - jp) * hat(jp) * hat(jx) * wigner6j(jr, j_pq, jp, ji, jf, jx)
}

/// Evaluate the exact undressed reduced one-body matrix element `<bra || O^(rank) || ket>`
/// between two `2p` CI amplitude vectors on `cs`.
#[allow(clippy::too_many_arguments)]
pub(in crate::dcb) fn bare_2p_reduced_transition(
    cs: &CoulombSpace,
    bra_pairs: &[DeaPair],
    bra_j: usize,
    bra_amps: &[f64],
    ket_pairs: &[DeaPair],
    ket_j: usize,
    ket_amps: &[f64],
    rank: usize,
    reduced: &[f64],
) -> f64 {
    let (jaf, jbf, kf) = (bra_j as f64, ket_j as f64, rank as f64);
    if !triangle(jaf, jbf, kf) {
        return 0.0;
    }
    let n = cs.orbs.len();
    let mut by_spec: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    for (&pb, &cb) in ket_pairs.iter().zip(ket_amps) {
        if cb == 0.0 {
            continue;
        }
        for (d, spec, wb) in pair_legs(cs, pb, jbf) {
            by_spec[spec].push((d, cb * wb));
        }
    }
    let mut total = 0.0;
    for (&pa, &ca) in bra_pairs.iter().zip(bra_amps) {
        if ca == 0.0 {
            continue;
        }
        for (a, spec, wa) in pair_legs(cs, pa, jaf) {
            let ja_orb = cs.orbs[a].j;
            let js_orb = cs.orbs[spec].j;
            for &(d, coeff_b) in &by_spec[spec] {
                let op_ad = reduced[a * n + d];
                if op_ad != 0.0 {
                    total += ca
                        * wa
                        * coeff_b
                        * lift(ja_orb, cs.orbs[d].j, js_orb, jaf, jbf, kf)
                        * op_ad;
                }
            }
        }
    }
    total
}

/// Evaluate the exact undressed reduced one-body expectation value `<c || O^(rank) || c>` for a
/// normalized `2p` CI amplitude vector `c` over `pairs` at total angular momentum `j_tot`.
#[doc(hidden)]
pub fn bare_2p_reduced_expectation(
    cs: &CoulombSpace,
    pairs: &[DeaPair],
    j_tot: usize,
    amps: &[f64],
    rank: usize,
    reduced: &[f64],
) -> f64 {
    bare_2p_reduced_transition(cs, pairs, j_tot, amps, pairs, j_tot, amps, rank, reduced)
}

/// Exact coherent one-particle density matrix per Dirac `kappa` for a `2p` state `amps`
/// (`sum_kap Tr(rho^(kap)) = 2 * ||amps||^2`), preserving all off-diagonal radial interference.
#[doc(hidden)]
pub fn coherent_2p_virtual_1rdm(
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

/// Biorthogonal reduced transition magnitude
/// `sqrt((-1)^{J_a - J_b} <L_a || O || R_b> <L_b || O || R_a>)` for a Hermitian tensor operator
/// `O^(K)` between integer-`J` two-valence states.
///
/// Rejects negative biorthogonal line strengths beyond numerical roundoff (`< -1e-20`) rather
/// than silently converting an unphysical opposite-sign product into a real transition rate.
pub(crate) fn biorthogonal_reduced_magnitude(
    j_a: usize,
    j_b: usize,
    ab: f64,
    ba: f64,
) -> Result<f64> {
    crate::dcb::cc::tensor::biorthogonal_reduced_magnitude_two_j(2 * j_a, 2 * j_b, ab, ba)
}

/// Similarity-transformed single-particle operator blocks `(z, drive)` precomputed once per
/// `(rank, parity, reduced)` on a shared closed-shell CCSD reference `RadialHBar`, with optional
/// projected `1h <-> 2h1p <-> 1h` hole-response blocks for folded `DEA-EOM-CCSD(4p2h)` sectors.
pub struct DressedDeaOperator {
    z: Mat<f64>,
    drive: Mat<f64>,
    ip_op: Option<crate::dcb::ip_ccsd::DressedIpOperator>,
    ip_tables_ptr: Option<usize>,
    cbs_rem_ptr: Option<usize>,
    rank: usize,
    parity: u8,
    basis_key: u64,
}

impl DressedDeaOperator {
    #[cfg(test)]
    pub(crate) fn z_ref(&self) -> &Mat<f64> {
        &self.z
    }

    #[cfg(test)]
    pub(crate) fn drive_ref(&self) -> &Mat<f64> {
        &self.drive
    }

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

    /// Dress `reduced` on `sector`'s shared `RadialHBar` AND pre-project the exact folded
    /// `1h <-> 2h1p <-> 1h` IP-EOM-CCSD hole-response blocks for `DEA-EOM-CCSD(4p2h)` observables.
    /// When `cbs_rem` is supplied, `(rem, o_cbs)` supplies the CBS-space bare reduced operator
    /// matrix so the `2h1p` CBS-minus-FNO operator response (`O_PQ + O_QP + O_QQ`) matches the
    /// exact derivative of the CBS-augmented effective Hamiltonian.
    pub(crate) fn for_sector_with_hole_response(
        sector: &DeaHamiltonian<'_>,
        rank: usize,
        parity: u8,
        reduced: &[f64],
        ip_tables: &BTreeMap<i32, crate::dcb::ip_ccsd::IpHoleSelfEnergy>,
        cbs_rem: Option<(&crate::dcb::fno::CoreHoleMp2CbsRemainder, &[f64])>,
    ) -> Result<Self> {
        let mut op = Self::from_hbar(&sector.hbar, rank, parity, reduced)?;
        op.ip_op = Some(
            crate::dcb::ip_ccsd::DressedIpOperator::build(
                sector.hbar.cs,
                sector.hbar.core,
                ip_tables,
                cbs_rem,
                rank,
                parity,
                reduced,
                &op.z,
                &op.drive,
            )
            .map_err(anyhow::Error::msg)?,
        );
        op.ip_tables_ptr = Some(std::ptr::from_ref(ip_tables) as usize);
        op.cbs_rem_ptr = cbs_rem.map(|(rem, _)| std::ptr::from_ref(rem) as usize);
        Ok(op)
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
        Ok(Self {
            z,
            drive,
            ip_op: None,
            ip_tables_ptr: None,
            cbs_rem_ptr: None,
            rank,
            parity,
            basis_key: hbar.key,
        })
    }

    /// Exact matrix-vector action `y_bra = Obar^(rank)(omega_bra, omega_ket) * x_ket` matching
    /// `DeaTransitionDensity::expect` (`<L_bra | apply(x_ket)> == expect`) across all 5 blocks
    /// (including folded `4p2h` hole-response and `Q-Q` self-energy terms when active).
    pub(crate) fn apply(
        &self,
        bra: &DeaHamiltonian<'_>,
        ket: &DeaHamiltonian<'_>,
        omega_bra: Option<f64>,
        omega_ket: Option<f64>,
        ket_right: &[f64],
    ) -> Result<Vec<f64>> {
        self.apply_inner(bra, ket, omega_bra, omega_ket, ket_right, false, None)
    }

    /// Exact transposed matrix-vector action `y_ket = Obar^(rank)(omega_bra, omega_ket)^T * x_bra`
    /// matching `DeaTransitionDensity::expect` (`<apply_transpose(x_bra) | R_ket> == expect`).
    pub(crate) fn apply_transpose(
        &self,
        bra: &DeaHamiltonian<'_>,
        ket: &DeaHamiltonian<'_>,
        omega_bra: Option<f64>,
        omega_ket: Option<f64>,
        bra_left: &[f64],
    ) -> Result<Vec<f64>> {
        self.apply_inner(bra, ket, omega_bra, omega_ket, bra_left, true, None)
    }

    /// Transposed matrix-vector action reusing an immutable `BraFoldedCache` for `bra_left`.
    pub(crate) fn apply_transpose_with_bra_cache(
        &self,
        bra: &DeaHamiltonian<'_>,
        ket: &DeaHamiltonian<'_>,
        omega_bra: Option<f64>,
        omega_ket: Option<f64>,
        bra_left: &[f64],
        shared_bra_cache: Option<&BraFoldedCache>,
    ) -> Result<Vec<f64>> {
        self.apply_inner(bra, ket, omega_bra, omega_ket, bra_left, true, shared_bra_cache)
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_inner(
        &self,
        bra: &DeaHamiltonian<'_>,
        ket: &DeaHamiltonian<'_>,
        omega_bra: Option<f64>,
        omega_ket: Option<f64>,
        vec_in: &[f64],
        transpose: bool,
        shared_bra_cache: Option<&BraFoldedCache>,
    ) -> Result<Vec<f64>> {
        let hbar = &bra.hbar;
        let cs = hbar.cs;
        ensure!(
            hbar.key == ket.hbar.key && hbar.key == self.basis_key,
            "DEA operator/sector reference mismatch"
        );
        ensure!((bra.parity ^ ket.parity) == self.parity, "DEA operator parity mismatch");
        let (in_dim, out_dim) = if transpose {
            (bra.dimension(), ket.dimension())
        } else {
            (ket.dimension(), bra.dimension())
        };
        ensure!(vec_in.len() == in_dim, "DEA operator input vector length mismatch");
        let hole_ctx = match (bra.hole_context(), ket.hole_context()) {
            (None, None) => None,
            (Some(hb), Some(hk)) => {
                ensure!(
                    hb.matches(hk),
                    "DEA bra and ket sectors have incompatible IP hole self-energy contexts"
                );
                Some(hb)
            }
            _ => anyhow::bail!("DEA bra and ket sectors disagree on IP hole self-energy state"),
        };
        let hole_omegas = if let Some(hctx) = hole_ctx {
            let want_tables = Some(std::ptr::from_ref(&*hctx.ip_tables) as usize);
            let want_cbs = hctx.cbs_rem.as_deref().map(|r| std::ptr::from_ref(r) as usize);
            ensure!(
                self.ip_op.is_some()
                    && self.ip_tables_ptr == want_tables
                    && (self.cbs_rem_ptr.is_none() || self.cbs_rem_ptr == want_cbs),
                "DEA(4p2h) operator apply requires a DressedDeaOperator built for the same IP hole self-energy context"
            );
            let wb = omega_bra
                .or_else(|| bra.hole_omega())
                .ok_or_else(|| anyhow::anyhow!("missing DEA(4p2h) bra evaluation energy"))?;
            let wk = omega_ket
                .or_else(|| ket.hole_omega())
                .ok_or_else(|| anyhow::anyhow!("missing DEA(4p2h) ket evaluation energy"))?;
            ensure!(
                wb.is_finite() && wk.is_finite(),
                "non-finite DEA(4p2h) evaluation energies ({wb}, {wk})"
            );
            Some((wb, wk))
        } else {
            ensure!(
                self.ip_op.is_none(),
                "fixed-core DEA operator apply cannot use a DEA(4p2h) hole-response operator"
            );
            None
        };

        let mut out = vec![0.0_f64; out_dim];
        let jb = bra.j_tot as f64;
        let jk = ket.j_tot as f64;
        let k = self.rank as f64;
        if !triangle(jb, jk, k) {
            return Ok(out);
        }
        let n = cs.orbs.len();
        let op_par = usize::from(self.parity);
        let bp_len = bra.pairs.len();
        let kp_len = ket.pairs.len();
        let (in2, in3) = if transpose { vec_in.split_at(bp_len) } else { vec_in.split_at(kp_len) };
        let (out2, out3) =
            if transpose { out.split_at_mut(kp_len) } else { out.split_at_mut(bp_len) };

        // 1. `2p <-> 2p`
        if !transpose {
            let mut ket_by_spec: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
            for (c, &pk) in ket.pairs.iter().enumerate() {
                let rk = in2[c];
                if rk == 0.0 {
                    continue;
                }
                for (d, spec_k, wk) in pair_legs(cs, pk, jk) {
                    ket_by_spec[spec_k].push((d, rk * wk));
                }
            }
            for (r, &pb) in bra.pairs.iter().enumerate() {
                let mut acc = 0.0;
                for (a, spec_b, wb) in pair_legs(cs, pb, jb) {
                    let list = &ket_by_spec[spec_b];
                    if list.is_empty() {
                        continue;
                    }
                    let (ja, js) = (cs.orbs[a].j, cs.orbs[spec_b].j);
                    for &(d, rk_wk) in list {
                        let zv = self.z[(a, d)];
                        if zv != 0.0 {
                            acc += wb * rk_wk * lift(ja, cs.orbs[d].j, js, jb, jk, k) * zv;
                        }
                    }
                }
                out2[r] += acc;
            }
        } else {
            let mut bra_by_spec: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
            for (r, &pb) in bra.pairs.iter().enumerate() {
                let lb = in2[r];
                if lb == 0.0 {
                    continue;
                }
                for (a, spec_b, wb) in pair_legs(cs, pb, jb) {
                    bra_by_spec[spec_b].push((a, lb * wb));
                }
            }
            for (c, &pk) in ket.pairs.iter().enumerate() {
                let mut acc = 0.0;
                for (d, spec_k, wk) in pair_legs(cs, pk, jk) {
                    let list = &bra_by_spec[spec_k];
                    if list.is_empty() {
                        continue;
                    }
                    let (jd, js) = (cs.orbs[d].j, cs.orbs[spec_k].j);
                    for &(a, lb_wb) in list {
                        let zv = self.z[(a, d)];
                        if zv != 0.0 {
                            acc += wk * lb_wb * lift(cs.orbs[a].j, jd, js, jb, jk, k) * zv;
                        }
                    }
                }
                out2[c] += acc;
            }
        }

        let mut bra_pair_lut = vec![usize::MAX; n * n];
        for (i, p) in bra.pairs.iter().enumerate() {
            bra_pair_lut[p.a * n + p.b] = i;
        }
        let mut ket_pair_lut = vec![usize::MAX; n * n];
        for (i, p) in ket.pairs.iter().enumerate() {
            ket_pair_lut[p.a * n + p.b] = i;
        }

        // 2. `bra 2p <- ket 3p1h`
        for (kt_idx, dt) in ket.triples.iter().enumerate() {
            let t = &ket.triples_basis[dt.triple];
            let jp = 0.5 * f64::from(t.j2);
            let oi = &cs.orbs[dt.i];
            let ji = oi.j;
            if !transpose && in3[kt_idx] == 0.0 {
                continue;
            }
            let mut acc_t = 0.0;
            for peel in &t.peel {
                if peel.j != bra.j_tot {
                    continue;
                }
                let r = peel.spectator;
                let or = &cs.orbs[r];
                if (oi.l + or.l) % 2 != op_par {
                    continue;
                }
                let zv = self.z[(dt.i, r)];
                if zv == 0.0 {
                    continue;
                }
                let bp_idx = bra_pair_lut[peel.p * n + peel.q];
                if bp_idx == usize::MAX {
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
                    let w = peel.weight * coeff * zv;
                    if !transpose {
                        out2[bp_idx] += in3[kt_idx] * w;
                    } else {
                        acc_t += in2[bp_idx] * w;
                    }
                }
            }
            if transpose && acc_t != 0.0 {
                out3[kt_idx] += acc_t;
            }
        }

        // 3. `bra 3p1h <- ket 2p` (drive + hole substitution)
        let mut holes_map: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
        for &hc in &cs.core_indices {
            holes_map.entry(cs.orbs[hc].kappa).or_default().push(hc);
        }
        let holes_by_kap: Vec<(i32, usize, f64, Vec<usize>)> = holes_map
            .into_iter()
            .map(|(kap_h, h_list)| {
                let oh0 = &cs.orbs[h_list[0]];
                (kap_h, oh0.l % 2, oh0.j, h_list)
            })
            .collect();
        let mut step3_ang: FastMap<(usize, usize, i32, usize, i32), f64> = FastMap::default();
        if !transpose {
            // Precompute `w_rh[(r, hc)] = sum_x z[(hc, x)] * rk * pair_w * swaps * lift`.
            let mut w_rh = Mat::<f64>::zeros(n, n);
            for &r in &cs.virt_indices {
                let jr = cs.orbs[r].j;
                for &x in &cs.virt_indices {
                    let jx = cs.orbs[x].j;
                    if !triangle(jr, jx, jk) {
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
                    let kp_idx = ket_pair_lut[a * n + b];
                    if kp_idx == usize::MAX {
                        continue;
                    }
                    let rk = in2[kp_idx];
                    if rk == 0.0 {
                        continue;
                    }
                    for &hc in &cs.core_indices {
                        let zv = self.z[(hc, x)];
                        if zv == 0.0 {
                            continue;
                        }
                        let jh = cs.orbs[hc].j;
                        if !triangle(jh, jx, k) {
                            continue;
                        }
                        let swaps = phase(jr + jh - jb + jr + jx - jk);
                        let lf = lift(jh, jx, jr, jb, jk, k);
                        w_rh[(r, hc)] += zv * rk * pair_w * swaps * lf;
                    }
                }
            }
            for (bt_idx, dt) in bra.triples.iter().enumerate() {
                let t = &bra.triples_basis[dt.triple];
                let jp = 0.5 * f64::from(t.j2);
                let oi = &cs.orbs[dt.i];
                let ji = oi.j;
                let ji2 = (2.0 * ji).round() as usize;
                let mut acc = 0.0;
                for peel in &t.peel {
                    let r = peel.spectator;
                    let or = &cs.orbs[r];
                    let jr = or.j;
                    let jr2 = (2.0 * jr).round() as usize;
                    let j_pq = peel.j as f64;
                    if peel.j == ket.j_tot && (oi.l + or.l) % 2 == op_par {
                        let dv = self.drive[(r, dt.i)];
                        if dv != 0.0 {
                            let kp_idx = ket_pair_lut[peel.p * n + peel.q];
                            if kp_idx != usize::MAX {
                                let rk = in2[kp_idx];
                                if rk != 0.0 {
                                    let coeff = phase(jk + jr + ji + jb)
                                        * hat(jp)
                                        * hat(jb)
                                        * wigner6j(jk, jr, jp, ji, jb, k);
                                    acc += rk * peel.weight * coeff * dv;
                                }
                            }
                        }
                    }
                    let par_2p1h = (cs.orbs[peel.p].l + cs.orbs[peel.q].l + oi.l) % 2;
                    for &(kap_h, h_par, jh, ref h_list) in &holes_by_kap {
                        if h_par != par_2p1h {
                            continue;
                        }
                        let ang = *step3_ang.entry((peel.j, jr2, t.j2, ji2, kap_h)).or_insert_with(
                            || {
                                if !triangle(j_pq, ji, jh) || !triangle(jr, jh, jb) {
                                    return 0.0;
                                }
                                let rec = recouple_pair_hole(j_pq, jr, jp, ji, jb, jh);
                                if rec.abs() < 1e-16 {
                                    return 0.0;
                                }
                                rec * phase(j_pq + ji - jh + 1.0) * hat(j_pq) / hat(jh)
                            },
                        );
                        if ang == 0.0 {
                            continue;
                        }
                        let base = -peel.weight * ang;
                        for &hc in h_list {
                            let wrh = w_rh[(r, hc)];
                            if wrh == 0.0 {
                                continue;
                            }
                            let t2 = hbar.ladders.t2(peel.j, peel.p, peel.q, hc, dt.i);
                            if t2 != 0.0 {
                                acc += base * (t2 / pair_norm(hc, dt.i)) * wrh;
                            }
                        }
                    }
                }
                if acc != 0.0 {
                    out3[bt_idx] += acc;
                }
            }
        } else {
            let mut u_rh = Mat::<f64>::zeros(n, n);
            for (bt_idx, dt) in bra.triples.iter().enumerate() {
                let lb = in3[bt_idx];
                if lb == 0.0 {
                    continue;
                }
                let t = &bra.triples_basis[dt.triple];
                let jp = 0.5 * f64::from(t.j2);
                let oi = &cs.orbs[dt.i];
                let ji = oi.j;
                let ji2 = (2.0 * ji).round() as usize;
                for peel in &t.peel {
                    let r = peel.spectator;
                    let or = &cs.orbs[r];
                    let jr = or.j;
                    let jr2 = (2.0 * jr).round() as usize;
                    let j_pq = peel.j as f64;
                    if peel.j == ket.j_tot && (oi.l + or.l) % 2 == op_par {
                        let dv = self.drive[(r, dt.i)];
                        if dv != 0.0 {
                            let kp_idx = ket_pair_lut[peel.p * n + peel.q];
                            if kp_idx != usize::MAX {
                                let coeff = phase(jk + jr + ji + jb)
                                    * hat(jp)
                                    * hat(jb)
                                    * wigner6j(jk, jr, jp, ji, jb, k);
                                out2[kp_idx] += lb * peel.weight * coeff * dv;
                            }
                        }
                    }
                    let par_2p1h = (cs.orbs[peel.p].l + cs.orbs[peel.q].l + oi.l) % 2;
                    for &(kap_h, h_par, jh, ref h_list) in &holes_by_kap {
                        if h_par != par_2p1h {
                            continue;
                        }
                        let ang = *step3_ang.entry((peel.j, jr2, t.j2, ji2, kap_h)).or_insert_with(
                            || {
                                if !triangle(j_pq, ji, jh) || !triangle(jr, jh, jb) {
                                    return 0.0;
                                }
                                let rec = recouple_pair_hole(j_pq, jr, jp, ji, jb, jh);
                                if rec.abs() < 1e-16 {
                                    return 0.0;
                                }
                                rec * phase(j_pq + ji - jh + 1.0) * hat(j_pq) / hat(jh)
                            },
                        );
                        if ang == 0.0 {
                            continue;
                        }
                        let base = -lb * peel.weight * ang;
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
                        let zv = self.z[(hc, x)];
                        if zv == 0.0 {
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
                        let kp_idx = ket_pair_lut[a * n + b];
                        if kp_idx == usize::MAX {
                            continue;
                        }
                        let swaps = phase(jr + jh - jb + jr + jx - jk);
                        let lf = lift(jh, jx, jr, jb, jk, k);
                        out2[kp_idx] += u * zv * pair_w * swaps * lf;
                    }
                }
            }
        }

        // 4. `bra 3p1h <-> ket 3p1h` (particle + hole + folded IP delta)
        let bra_groups = bra.triple_groups();
        let ket_groups = ket.triple_groups();
        let mut factor_cache: FastMap<(TripleGeom, TripleAxis, TripleAxis), f64> =
            FastMap::default();
        let mut vb_buf = Vec::<f64>::new();
        let mut vk_buf = Vec::<f64>::new();
        let mut f_buf = Vec::<f64>::new();
        let mut t_buf = Vec::<f64>::new();
        let b_list = &bra_groups.entries;
        let k_list = &ket_groups.entries;
        // Pre-pass for Section 4-Hole: deduplicate `(kap_b, kap_k, e_3p)` across active nonzero
        // triples and evaluate via BLAS-3 `eval_delta_batch` once per `(kap_b, kap_k)`.
        let mut delta_ip_cache: HashMap<(i32, i32, u64), Mat<f64>> = HashMap::new();
        if let (Some(ip_op), Some((wb, wk))) = (&self.ip_op, hole_omegas) {
            let channels = &cs.core_by_kap;
            let mut reqs_by_kap: BTreeMap<(i32, i32), Vec<u64>> = BTreeMap::new();
            let (mut pbi, mut pki) = (0usize, 0usize);
            while pbi < b_list.len() && pki < k_list.len() {
                match b_list[pbi].0.cmp(&k_list[pki].0) {
                    std::cmp::Ordering::Less => {
                        pbi += 1;
                        continue;
                    }
                    std::cmp::Ordering::Greater => {
                        pki += 1;
                        continue;
                    }
                    std::cmp::Ordering::Equal => {}
                }
                let spec = b_list[pbi].0;
                let b_axes = &b_list[pbi].1;
                let k_axes = &k_list[pki].1;
                pbi += 1;
                pki += 1;
                let TripleSpec::Hole { shells: s, j2, .. } = spec else {
                    continue;
                };
                let e_3p =
                    cs.orbs[s[0]].energy_au + cs.orbs[s[1]].energy_au + cs.orbs[s[2]].energy_au;
                let e_bits = e_3p.to_bits();
                let jp = 0.5 * f64::from(j2);
                for &(ba, ref b_col) in b_axes {
                    let b_any =
                        !transpose || b_col.iter().any(|leg| leg.weight * in3[leg.index] != 0.0);
                    if !b_any {
                        continue;
                    }
                    let jo = j_from_kappa(ba.kappa);
                    for &(ka, ref k_col) in k_axes {
                        let k_any =
                            transpose || k_col.iter().any(|leg| leg.weight * in3[leg.index] != 0.0);
                        if !k_any {
                            continue;
                        }
                        let ji = j_from_kappa(ka.kappa);
                        if !triangle(jo, ji, k) {
                            continue;
                        }
                        let hole_lift =
                            phase(jp + jo - jb + jp + ji - jk) * lift(jo, ji, jp, jb, jk, k);
                        if hole_lift == 0.0 {
                            continue;
                        }
                        reqs_by_kap.entry((ba.kappa, ka.kappa)).or_default().push(e_bits);
                    }
                }
            }
            for ((kap_b, kap_k), mut bits_list) in reqs_by_kap {
                bits_list.sort_unstable();
                bits_list.dedup();
                let b_dim = channels[&kap_b].len();
                let k_dim = channels[&kap_k].len();
                let eps_pairs: Vec<(f64, f64)> = bits_list
                    .iter()
                    .map(|&b| {
                        let e_3p = f64::from_bits(b);
                        (wb - e_3p, wk - e_3p)
                    })
                    .collect();
                let mats = ip_op
                    .eval_delta_batch(kap_b, kap_k, b_dim, k_dim, &eps_pairs)
                    .map_err(anyhow::Error::msg)?;
                for (b, mat) in bits_list.into_iter().zip(mats) {
                    delta_ip_cache.insert((kap_b, kap_k, b), mat);
                }
            }
        }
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
            match spec {
                TripleSpec::Particle { j_pq, hole, .. } => {
                    let geom = TripleGeom::Particle { j_pq, hole_kap: cs.orbs[hole].kappa };
                    let jp = j_pq as f64;
                    let jh = j_from_kappa(cs.orbs[hole].kappa);
                    // Partition `b_axes` and `k_axes` by contiguous `kappa`.
                    let mut b_i = 0;
                    while b_i < b_axes.len() {
                        let kap_b = b_axes[b_i].0.kappa;
                        let b_s = b_i;
                        while b_i < b_axes.len() && b_axes[b_i].0.kappa == kap_b {
                            b_i += 1;
                        }
                        let jo = j_from_kappa(kap_b);
                        let b_orbs = &cs.virt_by_kap[&kap_b];
                        let nb = b_orbs.len();
                        let mb = b_i - b_s;
                        let mut k_i = 0;
                        while k_i < k_axes.len() {
                            let kap_k = k_axes[k_i].0.kappa;
                            let k_s = k_i;
                            while k_i < k_axes.len() && k_axes[k_i].0.kappa == kap_k {
                                k_i += 1;
                            }
                            let ji = j_from_kappa(kap_k);
                            if !triangle(jo, ji, k) {
                                continue;
                            }
                            let k_orbs = &cs.virt_by_kap[&kap_k];
                            let nk = k_orbs.len();
                            let mk = k_i - k_s;
                            f_buf.clear();
                            f_buf.resize(mb * mk, 0.0);
                            let mut f_any = false;
                            for a in 0..mb {
                                let ba = b_axes[b_s + a].0;
                                for b in 0..mk {
                                    let ka = k_axes[k_s + b].0;
                                    let fac =
                                        *factor_cache.entry((geom, ba, ka)).or_insert_with(|| {
                                            let (po, pi) = (
                                                0.5 * f64::from(ba.j2_p),
                                                0.5 * f64::from(ka.j2_p),
                                            );
                                            let swaps = phase(jp + jo - po + jp + ji - pi);
                                            swaps
                                                * lift(jo, ji, jp, po, pi, k)
                                                * lift(po, pi, jh, jb, jk, k)
                                        });
                                    if fac != 0.0 {
                                        f_buf[a * mk + b] = fac;
                                        f_any = true;
                                    }
                                }
                            }
                            if !f_any {
                                continue;
                            }
                            if !transpose {
                                vk_buf.clear();
                                vk_buf.resize(mk * nk, 0.0);
                                let mut any = false;
                                for b in 0..mk {
                                    let base = b * nk;
                                    for leg in k_axes[k_s + b].1.iter() {
                                        let v = leg.weight * in3[leg.index];
                                        if v != 0.0 {
                                            vk_buf[base + leg.radial] += v;
                                            any = true;
                                        }
                                    }
                                }
                                if !any {
                                    continue;
                                }
                                // `t_buf[a * nk + c] = sum_b f_buf[a * mk + b] * vk_buf[b * nk + c]`
                                t_buf.clear();
                                t_buf.resize(mb * nk, 0.0);
                                for a in 0..mb {
                                    for b in 0..mk {
                                        let fv = f_buf[a * mk + b];
                                        if fv != 0.0 {
                                            let dst = &mut t_buf[a * nk..(a + 1) * nk];
                                            let src = &vk_buf[b * nk..(b + 1) * nk];
                                            for c in 0..nk {
                                                dst[c] += fv * src[c];
                                            }
                                        }
                                    }
                                }
                                vb_buf.clear();
                                vb_buf.resize(mb * nb, 0.0);
                                for (r, &rb) in b_orbs.iter().enumerate() {
                                    for (c, &ck) in k_orbs.iter().enumerate() {
                                        let zv = self.z[(rb, ck)];
                                        if zv != 0.0 {
                                            for a in 0..mb {
                                                vb_buf[a * nb + r] += t_buf[a * nk + c] * zv;
                                            }
                                        }
                                    }
                                }
                                for a in 0..mb {
                                    let base = a * nb;
                                    for leg in b_axes[b_s + a].1.iter() {
                                        let v = vb_buf[base + leg.radial];
                                        if v != 0.0 {
                                            out3[leg.index] += leg.weight * v;
                                        }
                                    }
                                }
                            } else {
                                vb_buf.clear();
                                vb_buf.resize(mb * nb, 0.0);
                                let mut any = false;
                                for a in 0..mb {
                                    let base = a * nb;
                                    for leg in b_axes[b_s + a].1.iter() {
                                        let v = leg.weight * in3[leg.index];
                                        if v != 0.0 {
                                            vb_buf[base + leg.radial] += v;
                                            any = true;
                                        }
                                    }
                                }
                                if !any {
                                    continue;
                                }
                                t_buf.clear();
                                t_buf.resize(mb * nk, 0.0);
                                for (r, &rb) in b_orbs.iter().enumerate() {
                                    for (c, &ck) in k_orbs.iter().enumerate() {
                                        let zv = self.z[(rb, ck)];
                                        if zv != 0.0 {
                                            for a in 0..mb {
                                                t_buf[a * nk + c] += vb_buf[a * nb + r] * zv;
                                            }
                                        }
                                    }
                                }
                                vk_buf.clear();
                                vk_buf.resize(mk * nk, 0.0);
                                for a in 0..mb {
                                    for b in 0..mk {
                                        let fv = f_buf[a * mk + b];
                                        if fv != 0.0 {
                                            let src = &t_buf[a * nk..(a + 1) * nk];
                                            let dst = &mut vk_buf[b * nk..(b + 1) * nk];
                                            for c in 0..nk {
                                                dst[c] += fv * src[c];
                                            }
                                        }
                                    }
                                }
                                for b in 0..mk {
                                    let base = b * nk;
                                    for leg in k_axes[k_s + b].1.iter() {
                                        let v = vk_buf[base + leg.radial];
                                        if v != 0.0 {
                                            out3[leg.index] += leg.weight * v;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                TripleSpec::Hole { shells: s, j2, .. } => {
                    let geom = TripleGeom::Hole { j2_p: j2 };
                    let e_3p =
                        cs.orbs[s[0]].energy_au + cs.orbs[s[1]].energy_au + cs.orbs[s[2]].energy_au;
                    let channels = &cs.core_by_kap;
                    for &(ba, ref b_col) in b_axes {
                        let b_orbs = &channels[&ba.kappa];
                        let b_dim = b_orbs.len();
                        let jo = j_from_kappa(ba.kappa);
                        for &(ka, ref k_col) in k_axes {
                            let ji = j_from_kappa(ka.kappa);
                            if !triangle(jo, ji, k) {
                                continue;
                            }
                            let k_orbs = &channels[&ka.kappa];
                            let k_dim = k_orbs.len();
                            let jp = 0.5 * f64::from(j2);
                            let hole_lift =
                                phase(jp + jo - jb + jp + ji - jk) * lift(jo, ji, jp, jb, jk, k);
                            if hole_lift == 0.0 {
                                continue;
                            }
                            let hole_fac = -hole_lift * phase(jo - ji + k);
                            let e_bits = e_3p.to_bits();
                            if !transpose {
                                vk_buf.clear();
                                vk_buf.resize(k_dim, 0.0);
                                let mut any = false;
                                for leg in k_col.iter() {
                                    let v = leg.weight * in3[leg.index];
                                    if v != 0.0 {
                                        vk_buf[leg.radial] += v;
                                        any = true;
                                    }
                                }
                                if !any {
                                    continue;
                                }
                                let delta_ip = delta_ip_cache.get(&(ba.kappa, ka.kappa, e_bits));
                                vb_buf.clear();
                                vb_buf.resize(b_dim, 0.0);
                                for (r, &rb) in b_orbs.iter().enumerate() {
                                    let mut acc = 0.0;
                                    for (c, &ck) in k_orbs.iter().enumerate() {
                                        let m_rc = hole_fac * self.z[(ck, rb)]
                                            + delta_ip.map_or(0.0, |d| hole_lift * d[(r, c)]);
                                        acc += m_rc * vk_buf[c];
                                    }
                                    vb_buf[r] = acc;
                                }
                                for leg in b_col.iter() {
                                    let v = vb_buf[leg.radial];
                                    if v != 0.0 {
                                        out3[leg.index] += leg.weight * v;
                                    }
                                }
                            } else {
                                vb_buf.clear();
                                vb_buf.resize(b_dim, 0.0);
                                let mut any = false;
                                for leg in b_col.iter() {
                                    let v = leg.weight * in3[leg.index];
                                    if v != 0.0 {
                                        vb_buf[leg.radial] += v;
                                        any = true;
                                    }
                                }
                                if !any {
                                    continue;
                                }
                                let delta_ip = delta_ip_cache.get(&(ba.kappa, ka.kappa, e_bits));
                                vk_buf.clear();
                                vk_buf.resize(k_dim, 0.0);
                                for (r, &rb) in b_orbs.iter().enumerate() {
                                    let vb = vb_buf[r];
                                    if vb == 0.0 {
                                        continue;
                                    }
                                    for (c, &ck) in k_orbs.iter().enumerate() {
                                        let m_rc = hole_fac * self.z[(ck, rb)]
                                            + delta_ip.map_or(0.0, |d| hole_lift * d[(r, c)]);
                                        vk_buf[c] += vb * m_rc;
                                    }
                                }
                                for leg in k_col.iter() {
                                    let v = vk_buf[leg.radial];
                                    if v != 0.0 {
                                        out3[leg.index] += leg.weight * v;
                                    }
                                }
                            }
                        }
                    }
                    let _ = geom;
                }
            }
        }

        // 5. Folded `Q-Q` active-`3p` spectator-`2h1p` contribution (`hole_context == Some`)
        if let (Some(hctx), Some((wb, wk))) = (hole_ctx, hole_omegas) {
            let canonical_e3p = |p: usize, q: usize, r: usize| -> f64 {
                let (mut a, mut b, mut c) = (p, q, r);
                if a > b {
                    std::mem::swap(&mut a, &mut b);
                }
                if b > c {
                    std::mem::swap(&mut b, &mut c);
                }
                if a > b {
                    std::mem::swap(&mut a, &mut b);
                }
                cs.orbs[a].energy_au + cs.orbs[b].energy_au + cs.orbs[c].energy_au
            };
            type SigmaCacheEntry<'c> = (
                &'c crate::dcb::ip_ccsd::IpHoleSelfEnergy,
                Vec<(usize, i32)>,
                std::sync::RwLockReadGuard<'c, FastMap<u64, HoleSigmaPair>>,
                FastMap<u64, HoleSigmaPair>,
                usize,
            );
            let mut caches: FastMap<i32, SigmaCacheEntry<'_>> =
                FastMap::with_capacity_and_hasher(hctx.ip_tables.len(), Default::default());
            for (&hkap, tbl) in hctx.ip_tables.iter() {
                let hole_keys: Vec<(usize, i32)> =
                    tbl.singles.iter().map(|&cid| (cs.orbs[cid].n, hkap)).collect();
                let nh = tbl.singles.len();
                caches
                    .insert(hkap, (tbl, hole_keys, hctx.read_cache(hkap)?, FastMap::default(), nh));
            }
            let get_sigma = |entry: &mut SigmaCacheEntry<'_>, e_c: f64| -> Result<HoleSigmaPair> {
                let bits = e_c.to_bits();
                if let Some(p) = entry.2.get(&bits) {
                    return Ok(p.clone());
                }
                if let Some(p) = entry.3.get(&bits) {
                    return Ok(p.clone());
                }
                let p = hctx.eval_uncached(entry.1[0].1, &entry.1, entry.0, e_c)?;
                entry.3.insert(bits, p.clone());
                Ok(p)
            };

            let b_q = bra.triple_particle_q_groups();
            let k_q = ket.triple_particle_q_groups();
            let (mut bqi, mut kqi) = (0usize, 0usize);
            while bqi < b_q.entries.len() && kqi < k_q.entries.len() {
                match b_q.entries[bqi].0.cmp(&k_q.entries[kqi].0) {
                    std::cmp::Ordering::Less => {
                        bqi += 1;
                        continue;
                    }
                    std::cmp::Ordering::Greater => {
                        kqi += 1;
                        continue;
                    }
                    std::cmp::Ordering::Equal => {}
                }
                let qspec = b_q.entries[bqi].0;
                let b_axes = &b_q.entries[bqi].1;
                let k_axes = &k_q.entries[kqi].1;
                bqi += 1;
                kqi += 1;
                let Some(cache) = caches.get_mut(&qspec.hole_kap) else {
                    continue;
                };
                let eps_max = cache.0.eps_max;
                let nh = cache.4;
                let jp = qspec.j_pq as f64;
                let jh = j_from_kappa(qspec.hole_kap);
                let geom = TripleGeom::Particle { j_pq: qspec.j_pq, hole_kap: qspec.hole_kap };

                let mut b_i = 0;
                while b_i < b_axes.len() {
                    let kap_b = b_axes[b_i].0.kappa;
                    let b_s = b_i;
                    while b_i < b_axes.len() && b_axes[b_i].0.kappa == kap_b {
                        b_i += 1;
                    }
                    let jo = j_from_kappa(kap_b);
                    let b_orbs = &cs.virt_by_kap[&kap_b];
                    let nb = b_orbs.len();
                    let mb = b_i - b_s;
                    let mut k_i = 0;
                    while k_i < k_axes.len() {
                        let kap_k = k_axes[k_i].0.kappa;
                        let k_s = k_i;
                        while k_i < k_axes.len() && k_axes[k_i].0.kappa == kap_k {
                            k_i += 1;
                        }
                        let ji = j_from_kappa(kap_k);
                        if !triangle(jo, ji, k) {
                            continue;
                        }
                        let k_orbs = &cs.virt_by_kap[&kap_k];
                        let nk = k_orbs.len();
                        let mk = k_i - k_s;
                        f_buf.clear();
                        f_buf.resize(mb * mk, 0.0);
                        let mut f_any = false;
                        for a in 0..mb {
                            let ba = b_axes[b_s + a].0;
                            for b in 0..mk {
                                let ka = k_axes[k_s + b].0;
                                let fac =
                                    *factor_cache.entry((geom, ba, ka)).or_insert_with(|| {
                                        let (po, pi) =
                                            (0.5 * f64::from(ba.j2_p), 0.5 * f64::from(ka.j2_p));
                                        let swaps = phase(jp + jo - po + jp + ji - pi);
                                        swaps
                                            * lift(jo, ji, jp, po, pi, k)
                                            * lift(po, pi, jh, jb, jk, k)
                                    });
                                if fac != 0.0 {
                                    f_buf[a * mk + b] = fac;
                                    f_any = true;
                                }
                            }
                        }
                        if !f_any {
                            continue;
                        }
                        let mut b_eps_list = vec![0.0_f64; nb];
                        let mut b_sig_list: Vec<Option<HoleSigmaPair>> = vec![None; nb];
                        let mut k_eps_list = vec![0.0_f64; nk];
                        let mut k_sig_list: Vec<Option<HoleSigmaPair>> = vec![None; nk];
                        let mut in_any = false;
                        if !transpose {
                            vk_buf.clear();
                            vk_buf.resize(mk * nk * nh, 0.0);
                            for b in 0..mk {
                                let b_off = b * nk;
                                for leg in k_axes[k_s + b].1.iter() {
                                    let v = leg.weight * in3[leg.index];
                                    if v != 0.0 {
                                        vk_buf[(b_off + leg.virt_radial) * nh + leg.hole_radial] +=
                                            v;
                                        in_any = true;
                                    }
                                }
                            }
                            if !in_any {
                                continue;
                            }
                            for (c, &ck) in k_orbs.iter().enumerate() {
                                let e_k = wk - canonical_e3p(qspec.p, qspec.q, ck);
                                if e_k <= eps_max {
                                    k_eps_list[c] = e_k;
                                    k_sig_list[c] = Some(get_sigma(cache, e_k)?);
                                }
                            }
                            vb_buf.clear();
                            vb_buf.resize(mb * nb * nh, 0.0);
                            for (r, &rb) in b_orbs.iter().enumerate() {
                                let e_b = wb - canonical_e3p(qspec.p, qspec.q, rb);
                                if e_b > eps_max {
                                    continue;
                                }
                                let mut sig_b_opt: Option<HoleSigmaPair> = None;
                                for (c, &ck) in k_orbs.iter().enumerate() {
                                    let zv = self.z[(rb, ck)];
                                    if zv == 0.0 {
                                        continue;
                                    }
                                    let Some(sig_k) = k_sig_list[c].as_ref() else { continue };
                                    let sig_b = match sig_b_opt.as_ref() {
                                        Some(s) => s,
                                        None => {
                                            sig_b_opt = Some(get_sigma(cache, e_b)?);
                                            sig_b_opt.as_ref().unwrap()
                                        }
                                    };
                                    let diff = e_b - k_eps_list[c];
                                    // `w` is an `nh x nh` matrix (`w[ib * nh + ik]`).
                                    for a in 0..mb {
                                        for b in 0..mk {
                                            let fv = f_buf[a * mk + b] * zv;
                                            if fv == 0.0 {
                                                continue;
                                            }
                                            let k_off = (b * nk + c) * nh;
                                            let b_off = (a * nb + r) * nh;
                                            match (sig_b, sig_k) {
                                                (
                                                    HoleSigmaPair::Scalar(sb, dsb),
                                                    HoleSigmaPair::Scalar(sk, dsk),
                                                ) => {
                                                    let w = if diff.abs() > 1e-5 {
                                                        -(sb - sk) / diff
                                                    } else {
                                                        0.5 * (dsb + dsk)
                                                    };
                                                    vb_buf[b_off] += fv * w * vk_buf[k_off];
                                                }
                                                (
                                                    HoleSigmaPair::Dense { sig: sb, dsig: dsb },
                                                    HoleSigmaPair::Dense { sig: sk, dsig: dsk },
                                                ) => {
                                                    for ib in 0..nh {
                                                        let mut sum = 0.0;
                                                        for ik in 0..nh {
                                                            let idx = ib * nh + ik;
                                                            let w = if diff.abs() > 1e-5 {
                                                                -(sb[idx] - sk[idx]) / diff
                                                            } else {
                                                                0.5 * (dsb[idx] + dsk[idx])
                                                            };
                                                            sum += w * vk_buf[k_off + ik];
                                                        }
                                                        vb_buf[b_off + ib] += fv * sum;
                                                    }
                                                }
                                                _ => unreachable!("mismatched HoleSigmaPair"),
                                            }
                                        }
                                    }
                                }
                            }
                            for a in 0..mb {
                                let a_off = a * nb;
                                for leg in b_axes[b_s + a].1.iter() {
                                    let v =
                                        vb_buf[(a_off + leg.virt_radial) * nh + leg.hole_radial];
                                    if v != 0.0 {
                                        out3[leg.index] += leg.weight * v;
                                    }
                                }
                            }
                        } else {
                            vb_buf.clear();
                            vb_buf.resize(mb * nb * nh, 0.0);
                            for a in 0..mb {
                                let a_off = a * nb;
                                for leg in b_axes[b_s + a].1.iter() {
                                    let v = leg.weight * in3[leg.index];
                                    if v != 0.0 {
                                        vb_buf[(a_off + leg.virt_radial) * nh + leg.hole_radial] +=
                                            v;
                                        in_any = true;
                                    }
                                }
                            }
                            if !in_any {
                                continue;
                            }
                            for (r, &rb) in b_orbs.iter().enumerate() {
                                let e_b = wb - canonical_e3p(qspec.p, qspec.q, rb);
                                if e_b <= eps_max {
                                    b_eps_list[r] = e_b;
                                    b_sig_list[r] = Some(get_sigma(cache, e_b)?);
                                }
                            }
                            vk_buf.clear();
                            vk_buf.resize(mk * nk * nh, 0.0);
                            for (c, &ck) in k_orbs.iter().enumerate() {
                                let e_k = wk - canonical_e3p(qspec.p, qspec.q, ck);
                                if e_k > eps_max {
                                    continue;
                                }
                                let mut sig_k_opt: Option<HoleSigmaPair> = None;
                                for (r, &rb) in b_orbs.iter().enumerate() {
                                    let zv = self.z[(rb, ck)];
                                    if zv == 0.0 {
                                        continue;
                                    }
                                    let Some(sig_b) = b_sig_list[r].as_ref() else { continue };
                                    let sig_k = match sig_k_opt.as_ref() {
                                        Some(s) => s,
                                        None => {
                                            sig_k_opt = Some(get_sigma(cache, e_k)?);
                                            sig_k_opt.as_ref().unwrap()
                                        }
                                    };
                                    let diff = b_eps_list[r] - e_k;
                                    for a in 0..mb {
                                        for b in 0..mk {
                                            let fv = f_buf[a * mk + b] * zv;
                                            if fv == 0.0 {
                                                continue;
                                            }
                                            let b_off = (a * nb + r) * nh;
                                            let k_off = (b * nk + c) * nh;
                                            match (sig_b, sig_k) {
                                                (
                                                    HoleSigmaPair::Scalar(sb, dsb),
                                                    HoleSigmaPair::Scalar(sk, dsk),
                                                ) => {
                                                    let w = if diff.abs() > 1e-5 {
                                                        -(sb - sk) / diff
                                                    } else {
                                                        0.5 * (dsb + dsk)
                                                    };
                                                    vk_buf[k_off] += fv * w * vb_buf[b_off];
                                                }
                                                (
                                                    HoleSigmaPair::Dense { sig: sb, dsig: dsb },
                                                    HoleSigmaPair::Dense { sig: sk, dsig: dsk },
                                                ) => {
                                                    for ib in 0..nh {
                                                        let vb = fv * vb_buf[b_off + ib];
                                                        if vb == 0.0 {
                                                            continue;
                                                        }
                                                        for ik in 0..nh {
                                                            let idx = ib * nh + ik;
                                                            let w = if diff.abs() > 1e-5 {
                                                                -(sb[idx] - sk[idx]) / diff
                                                            } else {
                                                                0.5 * (dsb[idx] + dsk[idx])
                                                            };
                                                            vk_buf[k_off + ik] += vb * w;
                                                        }
                                                    }
                                                }
                                                _ => unreachable!("mismatched HoleSigmaPair"),
                                            }
                                        }
                                    }
                                }
                            }
                            for b in 0..mk {
                                let b_off = b * nk;
                                for leg in k_axes[k_s + b].1.iter() {
                                    let v =
                                        vk_buf[(b_off + leg.virt_radial) * nh + leg.hole_radial];
                                    if v != 0.0 {
                                        out3[leg.index] += leg.weight * v;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // 6. Folded `L_{Q, b}^{(2p)}` contributions (Terms 1, 2: `O_QP`, `O_QQ^{IP}`; Term 3: `O_QQ^{3p}`).
        if let (Some(hctx), Some((wb, wk))) = (hole_ctx, hole_omegas) {
            let ip_op = self.ip_op.as_ref().unwrap();
            let q_indices = hctx.q_indices(hbar);
            let canonical_e3p = |p: usize, q: usize, r: usize| -> f64 {
                let (mut a, mut b, mut c) = (p, q, r);
                if a > b {
                    std::mem::swap(&mut a, &mut b);
                }
                if b > c {
                    std::mem::swap(&mut b, &mut c);
                }
                if a > b {
                    std::mem::swap(&mut a, &mut b);
                }
                cs.orbs[a].energy_au + cs.orbs[b].energy_au + cs.orbs[c].energy_au
            };
            let bra_pair_lut = if !bra.pairs.is_empty() {
                let mut lut = vec![usize::MAX; n * n];
                for (idx, p) in bra.pairs.iter().enumerate() {
                    lut[p.a * n + p.b] = idx;
                }
                lut
            } else {
                Vec::new()
            };

            if !transpose {
                let mut v_tilde_by_tb: HashMap<(usize, i32), Vec<colmat::c64>> = HashMap::new();
                let mut w_q_by_tb: HashMap<(usize, i32), Vec<f64>> = HashMap::new();
                let mut r_q_dir_cache: HashMap<(usize, i32), Option<Vec<f64>>> = HashMap::new();
                type FwdSpecReq = (usize, usize, Option<u64>, f64);
                let mut fwd_vk_arena: Vec<Vec<f64>> = Vec::new();
                let mut fwd_spec_reqs: BTreeMap<(i32, i32), Vec<FwdSpecReq>> = BTreeMap::new();

                // Terms 1 & 2 (same `TripleSpec::Hole { shells, j2, mult }`)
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
                    let TripleSpec::Hole { shells: s, j2, .. } = spec else {
                        continue;
                    };
                    let e_3p =
                        cs.orbs[s[0]].energy_au + cs.orbs[s[1]].energy_au + cs.orbs[s[2]].energy_au;
                    let eb = wb - e_3p;
                    let ek = wk - e_3p;
                    let jp = 0.5 * f64::from(j2);
                    let mut active_k: Vec<(i32, usize, usize)> = Vec::new();
                    for &(ka, ref k_col) in k_axes {
                        let k_orbs = &cs.core_by_kap[&ka.kappa];
                        let mut vk = vec![0.0_f64; k_orbs.len()];
                        let mut any = false;
                        for leg in k_col.iter() {
                            let v = leg.weight * in3[leg.index];
                            if v != 0.0 {
                                vk[leg.radial] += v;
                                any = true;
                            }
                        }
                        if any {
                            let k_tid = ket.triples[k_col[0].index].triple;
                            let vk_idx = fwd_vk_arena.len();
                            fwd_vk_arena.push(vk);
                            active_k.push((ka.kappa, k_tid, vk_idx));
                        }
                    }
                    if active_k.is_empty() {
                        continue;
                    }
                    for &(ba, ref b_col) in b_axes {
                        let kap_b = ba.kappa;
                        let Some(tbl_b) = hctx.ip_tables.get(&kap_b) else { continue };
                        if tbl_b.is_zero() {
                            continue;
                        }
                        let jo = j_from_kappa(kap_b);
                        let b_tid = bra.triples[b_col[0].index].triple;
                        for &(kap_k, k_tid, vk_idx) in &active_k {
                            let ji = j_from_kappa(kap_k);
                            if !triangle(jo, ji, k) {
                                continue;
                            }
                            let hole_lift =
                                phase(jp + jo - jb + jp + ji - jk) * lift(jo, ji, jp, jb, jk, k);
                            if hole_lift == 0.0 {
                                continue;
                            }
                            let Some(tbl_k) = hctx.ip_tables.get(&kap_k) else { continue };
                            let include_qq = eb <= tbl_b.eps_max && ek <= tbl_k.eps_max;
                            if tbl_b.spectral_basis().is_some() && tbl_k.spectral_basis().is_some()
                            {
                                let ek_opt = include_qq.then(|| ek.to_bits());
                                fwd_spec_reqs
                                    .entry((kap_b, kap_k))
                                    .or_default()
                                    .push((b_tid, vk_idx, ek_opt, hole_lift));
                            } else {
                                let vk = &fwd_vk_arena[vk_idx];
                                let r_q = if include_qq {
                                    if let std::collections::hash_map::Entry::Vacant(e) =
                                        r_q_dir_cache.entry((k_tid, kap_k))
                                    {
                                        let rv = tbl_k
                                            .eval_direct_right_vec(vk, ek)
                                            .map_err(anyhow::Error::msg)?;
                                        e.insert(Some(rv));
                                    }
                                    r_q_dir_cache[&(k_tid, kap_k)].as_deref()
                                } else {
                                    None
                                };
                                let w_dst = w_q_by_tb
                                    .entry((b_tid, kap_b))
                                    .or_insert_with(|| vec![0.0_f64; tbl_b.pairs.len()]);
                                ip_op.add_2p_ip_direct_forward(
                                    kap_b, kap_k, vk, r_q, hole_lift, w_dst,
                                );
                            }
                        }
                    }
                }
                for ((kap_b, kap_k), reqs) in fwd_spec_reqs {
                    let mut uniq_bits: Vec<u64> =
                        reqs.iter().filter_map(|&(_, _, ek_opt, _)| ek_opt).collect();
                    uniq_bits.sort_unstable();
                    uniq_bits.dedup();
                    let slot_map: HashMap<u64, usize> =
                        uniq_bits.iter().enumerate().map(|(i, &b)| (b, i)).collect();
                    let ek_list: Vec<f64> = uniq_bits.iter().map(|&b| f64::from_bits(b)).collect();
                    let Some((o_qp, q_e)) =
                        ip_op.eval_2p_ip_forward_qq_by_eps(kap_b, kap_k, &ek_list)
                    else {
                        continue;
                    };
                    let mb = o_qp.nrows();
                    let n1_k = o_qp.ncols();
                    for (b_tid, vk_idx, ek_opt, hole_lift) in reqs {
                        let vk = &fwd_vk_arena[vk_idx];
                        let v_dst = v_tilde_by_tb
                            .entry((b_tid, kap_b))
                            .or_insert_with(|| vec![colmat::c64::new(0.0, 0.0); mb]);
                        for (c, &rc) in vk.iter().enumerate().take(n1_k) {
                            if rc == 0.0 {
                                continue;
                            }
                            let w = colmat::c64::new(hole_lift * rc, 0.0);
                            if let Some(eb) = ek_opt {
                                let q_col = slot_map[&eb] * n1_k + c;
                                for nu in 0..mb {
                                    v_dst[nu] += w * (o_qp[(nu, c)] + q_e[(nu, q_col)]);
                                }
                            } else {
                                for nu in 0..mb {
                                    v_dst[nu] += w * o_qp[(nu, c)];
                                }
                            }
                        }
                    }
                }

                // Term 3 (`O_QQ^{3p}` spectator-`2h1p`)
                let mut direct_r_cache: std::collections::HashMap<(i32, u64), Mat<f64>> =
                    std::collections::HashMap::new();
                let mut vr_buf: Vec<f64> = Vec::new();
                let mut vr_nz: Vec<bool> = Vec::new();
                let mut vr_touched: Vec<usize> = Vec::new();
                let mut p_buf: Vec<f64> = Vec::new();
                let mut w_mat_buf: Vec<f64> = Vec::new();
                let mut dv_buf: Vec<f64> = Vec::new();
                let mut k_col_map: FastMap<(usize, usize), usize> = FastMap::default();
                let mut b_tid_row = vec![u32::MAX; bra.triples_basis.len()];
                let mut b_tid_touched: Vec<usize> = Vec::new();
                let mut p_cache: FastMap<(i32, usize, u64), usize> = FastMap::default();
                let mut p_cache_data: Vec<f64> = Vec::new();
                let b_q = bra.triple_particle_q_groups();
                let k_q = ket.triple_particle_q_groups();
                let (mut bqi, mut kqi) = (0usize, 0usize);
                while bqi < b_q.entries.len() && kqi < k_q.entries.len() {
                    match b_q.entries[bqi].0.cmp(&k_q.entries[kqi].0) {
                        std::cmp::Ordering::Less => {
                            bqi += 1;
                            continue;
                        }
                        std::cmp::Ordering::Greater => {
                            kqi += 1;
                            continue;
                        }
                        std::cmp::Ordering::Equal => {}
                    }
                    let qspec = b_q.entries[bqi].0;
                    let b_axes = &b_q.entries[bqi].1;
                    let k_axes = &k_q.entries[kqi].1;
                    bqi += 1;
                    kqi += 1;
                    let hkap = qspec.hole_kap;
                    let Some(tbl) = hctx.ip_tables.get(&hkap) else { continue };
                    if tbl.is_zero() {
                        continue;
                    }
                    let jp = qspec.j_pq as f64;
                    let jh = j_from_kappa(hkap);
                    let geom = TripleGeom::Particle { j_pq: qspec.j_pq, hole_kap: hkap };
                    let eps_max = tbl.eps_max;
                    let nh = tbl.singles.len();
                    let n2 = tbl.pairs.len();

                    if let Some((poles, c_tilde)) = tbl.spectral_poles_and_c_tilde() {
                        let m = poles.len();
                        if m == 0 {
                            continue;
                        }
                        let m2 = 2 * m;
                        p_buf.clear();
                        k_col_map.clear();
                        let mut active_k_axes: Term3AxisItems = Vec::new();
                        for &(ka, ref k_col) in k_axes {
                            let k_orbs = &cs.virt_by_kap[&ka.kappa];
                            let nvr = k_orbs.len();
                            let need = nvr * nh;
                            if vr_buf.len() < need {
                                vr_buf.resize(need, 0.0);
                            }
                            if vr_nz.len() < nvr {
                                vr_nz.resize(nvr, false);
                            }
                            vr_touched.clear();
                            for k_leg in k_col.iter() {
                                let k_val = k_leg.weight * in3[k_leg.index];
                                if k_val == 0.0 {
                                    continue;
                                }
                                let vr = k_leg.virt_radial;
                                let ck = k_orbs[vr];
                                if wk - canonical_e3p(qspec.p, qspec.q, ck) > eps_max {
                                    continue;
                                }
                                if !vr_nz[vr] {
                                    vr_nz[vr] = true;
                                    vr_touched.push(vr);
                                }
                                vr_buf[vr * nh + k_leg.hole_radial] += k_val;
                            }
                            if vr_touched.is_empty() {
                                continue;
                            }
                            let mut k_items = Vec::with_capacity(vr_touched.len());
                            for &vr in &vr_touched {
                                let ck = k_orbs[vr];
                                let e_k = wk - canonical_e3p(qspec.p, qspec.q, ck);
                                let base = vr * nh;
                                for h_rad in 0..nh {
                                    let kv = vr_buf[base + h_rad];
                                    if kv != 0.0 {
                                        let p_col = match k_col_map.get(&(ck, h_rad)) {
                                            Some(&c) => c,
                                            None => {
                                                let e_bits = e_k.to_bits();
                                                let src_off = match p_cache
                                                    .get(&(hkap, h_rad, e_bits))
                                                {
                                                    Some(&o) => o,
                                                    None => {
                                                        let o = p_cache_data.len();
                                                        p_cache_data.resize(o + m2, 0.0);
                                                        for nu in 0..m {
                                                            let ct = c_tilde[(nu, h_rad)];
                                                            let dr = e_k - poles[nu].re;
                                                            let di = -poles[nu].im;
                                                            let inv = 1.0 / (dr * dr + di * di);
                                                            p_cache_data[o + nu] =
                                                                (ct.re * dr + ct.im * di) * inv;
                                                            p_cache_data[o + m + nu] =
                                                                (ct.im * dr - ct.re * di) * inv;
                                                        }
                                                        p_cache.insert((hkap, h_rad, e_bits), o);
                                                        o
                                                    }
                                                };
                                                let c = p_buf.len() / m2;
                                                p_buf.extend_from_slice(
                                                    &p_cache_data[src_off..src_off + m2],
                                                );
                                                k_col_map.insert((ck, h_rad), c);
                                                c
                                            }
                                        };
                                        k_items.push((ck, p_col, kv));
                                        vr_buf[base + h_rad] = 0.0;
                                    }
                                }
                                vr_nz[vr] = false;
                            }
                            if !k_items.is_empty() {
                                active_k_axes.push((ka, k_items));
                            }
                        }
                        if active_k_axes.is_empty() {
                            continue;
                        }
                        let n_pcols = p_buf.len() / m2;
                        for &tid in &b_tid_touched {
                            b_tid_row[tid] = u32::MAX;
                        }
                        b_tid_touched.clear();
                        let mut b_row_tids: Vec<usize> = Vec::new();
                        let mut active_b_axes: Term3AxisItems = Vec::new();
                        for &(ba, ref b_col) in b_axes {
                            let jo = j_from_kappa(ba.kappa);
                            if !active_k_axes
                                .iter()
                                .any(|&(ka, _)| triangle(jo, j_from_kappa(ka.kappa), k))
                            {
                                continue;
                            }
                            let b_orbs = &cs.virt_by_kap[&ba.kappa];
                            let mut b_items = Vec::new();
                            for b_leg in b_col.iter() {
                                if b_leg.hole_radial != 0 {
                                    continue;
                                }
                                let rb = b_orbs[b_leg.virt_radial];
                                if wb - canonical_e3p(qspec.p, qspec.q, rb) > eps_max {
                                    continue;
                                }
                                let b_tid = bra.triples[b_leg.index].triple;
                                let mut b_row = b_tid_row[b_tid];
                                if b_row == u32::MAX {
                                    b_row = b_row_tids.len() as u32;
                                    b_tid_row[b_tid] = b_row;
                                    b_tid_touched.push(b_tid);
                                    b_row_tids.push(b_tid);
                                }
                                b_items.push((rb, b_row as usize, b_leg.weight));
                            }
                            if !b_items.is_empty() {
                                active_b_axes.push((ba, b_items));
                            }
                        }
                        let n_brows = b_row_tids.len();
                        if n_brows == 0 {
                            continue;
                        }
                        let w_len = n_pcols * n_brows;
                        if w_mat_buf.len() < w_len {
                            w_mat_buf.resize(w_len, 0.0);
                        }
                        w_mat_buf[..w_len].fill(0.0);
                        let mut any_w = false;
                        for (ba, b_items) in &active_b_axes {
                            let jo = j_from_kappa(ba.kappa);
                            let po = 0.5 * f64::from(ba.j2_p);
                            for (ka, k_items) in &active_k_axes {
                                let ji = j_from_kappa(ka.kappa);
                                if !triangle(jo, ji, k) {
                                    continue;
                                }
                                let pi = 0.5 * f64::from(ka.j2_p);
                                let fac =
                                    *factor_cache.entry((geom, *ba, *ka)).or_insert_with(|| {
                                        phase(jp + jo - po + jp + ji - pi)
                                            * lift(jo, ji, jp, po, pi, k)
                                            * lift(po, pi, jh, jb, jk, k)
                                    });
                                if fac == 0.0 {
                                    continue;
                                }
                                for &(rb, b_row, bw) in b_items {
                                    let fb = fac * bw;
                                    let col_off = b_row * n_pcols;
                                    for &(ck, p_col, kv) in k_items {
                                        let zv = self.z[(rb, ck)];
                                        if zv != 0.0 {
                                            w_mat_buf[col_off + p_col] += fb * zv * kv;
                                            any_w = true;
                                        }
                                    }
                                }
                            }
                        }
                        if !any_w {
                            continue;
                        }
                        let dv_len = m2 * n_brows;
                        if dv_buf.len() < dv_len {
                            dv_buf.resize(dv_len, 0.0);
                        }
                        gemm(
                            MatMut::from_column_major_slice_mut(&mut dv_buf[..dv_len], m2, n_brows),
                            Accum::Replace,
                            MatRef::from_column_major_slice(&p_buf, m2, n_pcols),
                            MatRef::from_column_major_slice(&w_mat_buf[..w_len], n_pcols, n_brows),
                            1.0,
                            Par::Seq,
                        );
                        for (b_row, b_tid) in b_row_tids.into_iter().enumerate() {
                            let off = b_row * m2;
                            let v_dst = v_tilde_by_tb
                                .entry((b_tid, hkap))
                                .or_insert_with(|| vec![colmat::c64::new(0.0, 0.0); m]);
                            for nu in 0..m {
                                v_dst[nu] +=
                                    colmat::c64::new(dv_buf[off + nu], dv_buf[off + m + nu]);
                            }
                        }
                        continue;
                    }

                    // Direct fallback: collapse `k_axes` once per `qspec` outside `for ba`.
                    let mut active_k_axes: Term3DirectAxisItems = Vec::new();
                    for &(ka, ref k_col) in k_axes {
                        let k_orbs = &cs.virt_by_kap[&ka.kappa];
                        let mut by_vr: HashMap<usize, Vec<f64>> = HashMap::new();
                        for k_leg in k_col.iter() {
                            let k_val = k_leg.weight * in3[k_leg.index];
                            if k_val == 0.0 {
                                continue;
                            }
                            let ck = k_orbs[k_leg.virt_radial];
                            let e_k = wk - canonical_e3p(qspec.p, qspec.q, ck);
                            if e_k > eps_max {
                                continue;
                            }
                            by_vr.entry(k_leg.virt_radial).or_insert_with(|| vec![0.0_f64; nh])
                                [k_leg.hole_radial] += k_val;
                        }
                        if by_vr.is_empty() {
                            continue;
                        }
                        let mut k_items = Vec::with_capacity(by_vr.len());
                        for (vr, r_vec) in by_vr {
                            let ck = k_orbs[vr];
                            let e_k = wk - canonical_e3p(qspec.p, qspec.q, ck);
                            let key = (hkap, e_k.min(eps_max).to_bits());
                            if let std::collections::hash_map::Entry::Vacant(e) =
                                direct_r_cache.entry(key)
                            {
                                let (rm, _) =
                                    tbl.eval_right_resolvent(e_k).map_err(anyhow::Error::msg)?;
                                e.insert(rm);
                            }
                            let rm = &direct_r_cache[&key];
                            let mut rq = vec![0.0_f64; n2];
                            for (col, &rv) in r_vec.iter().enumerate() {
                                if rv != 0.0 {
                                    for (r, dst) in rq.iter_mut().enumerate() {
                                        *dst += rv * rm[(r, col)];
                                    }
                                }
                            }
                            k_items.push((ck, rq));
                        }
                        if !k_items.is_empty() {
                            active_k_axes.push((ka, k_items));
                        }
                    }
                    if active_k_axes.is_empty() {
                        continue;
                    }
                    for &(ba, ref b_col) in b_axes {
                        let jo = j_from_kappa(ba.kappa);
                        let b_orbs = &cs.virt_by_kap[&ba.kappa];
                        let po = 0.5 * f64::from(ba.j2_p);
                        for &(ka, ref k_items) in &active_k_axes {
                            let ji = j_from_kappa(ka.kappa);
                            if !triangle(jo, ji, k) {
                                continue;
                            }
                            let pi = 0.5 * f64::from(ka.j2_p);
                            let fac = *factor_cache.entry((geom, ba, ka)).or_insert_with(|| {
                                phase(jp + jo - po + jp + ji - pi)
                                    * lift(jo, ji, jp, po, pi, k)
                                    * lift(po, pi, jh, jb, jk, k)
                            });
                            if fac == 0.0 {
                                continue;
                            }
                            for b_leg in b_col.iter() {
                                if b_leg.hole_radial != 0 {
                                    continue;
                                }
                                let rb = b_orbs[b_leg.virt_radial];
                                let e_b = wb - canonical_e3p(qspec.p, qspec.q, rb);
                                if e_b > eps_max {
                                    continue;
                                }
                                let b_tid = bra.triples[b_leg.index].triple;
                                let fb = fac * b_leg.weight;
                                for (ck, rq) in k_items {
                                    let zv = self.z[(rb, *ck)];
                                    if zv == 0.0 {
                                        continue;
                                    }
                                    let w = fb * zv;
                                    let w_dst = w_q_by_tb
                                        .entry((b_tid, hkap))
                                        .or_insert_with(|| vec![0.0_f64; n2]);
                                    for (dst, &src) in w_dst.iter_mut().zip(rq) {
                                        *dst += w * src;
                                    }
                                }
                            }
                        }
                    }
                }

                if !bra_pair_lut.is_empty() {
                    let mut v_by_kap: BTreeMap<i32, Vec<(usize, Vec<colmat::c64>)>> =
                        BTreeMap::new();
                    for ((b_tid, kap_b), v_tilde) in v_tilde_by_tb {
                        v_by_kap.entry(kap_b).or_default().push((b_tid, v_tilde));
                    }
                    let mut w_by_kap: BTreeMap<i32, Vec<(usize, Vec<f64>)>> = BTreeMap::new();
                    for (kap_b, list) in v_by_kap {
                        let tbl_b = &hctx.ip_tables[&kap_b];
                        let v_refs: Vec<&[colmat::c64]> =
                            list.iter().map(|(_, v)| v.as_slice()).collect();
                        let eps_list: Vec<f64> = list
                            .iter()
                            .map(|&(b_tid, _)| {
                                let s = bra.triples_basis[b_tid].shells;
                                wb - (cs.orbs[s[0]].energy_au
                                    + cs.orbs[s[1]].energy_au
                                    + cs.orbs[s[2]].energy_au)
                            })
                            .collect();
                        if let Some(w_batch) =
                            tbl_b.eval_spectral_left_adjoint_m_batch(&v_refs, &eps_list)
                        {
                            for ((b_tid, _), w_m) in list.into_iter().zip(w_batch) {
                                if w_m.iter().any(|&x| x != 0.0) {
                                    w_by_kap.entry(kap_b).or_default().push((b_tid, w_m));
                                }
                            }
                        }
                    }
                    for (kap_b, list) in w_by_kap {
                        let q_idx_b = &q_indices[&kap_b];
                        if q_idx_b.spec_m() > 0 {
                            let refs: Vec<(usize, &[f64])> =
                                list.iter().map(|(tid, w)| (*tid, w.as_slice())).collect();
                            let tbl_b = &hctx.ip_tables[&kap_b];
                            if let Some(ch) = bra.spectral_hole_channel(kap_b) {
                                ch.apply_q_proj_forward_batch(tbl_b, q_idx_b, &refs, out2);
                            } else {
                                super::hole_coupling::apply_h2p_q_proj_forward(
                                    hbar,
                                    bra.j_tot,
                                    &bra_pair_lut,
                                    &bra.triples_basis,
                                    kap_b,
                                    q_idx_b,
                                    &refs,
                                    out2,
                                );
                            }
                        } else {
                            let tbl_b = &hctx.ip_tables[&kap_b];
                            for (b_tid, w_m) in list {
                                super::hole_coupling::scatter_q_proj_to_2p(
                                    hbar,
                                    bra.j_tot,
                                    &bra_pair_lut,
                                    &bra.triples_basis[b_tid],
                                    kap_b,
                                    q_idx_b,
                                    tbl_b,
                                    &w_m,
                                    out2,
                                );
                            }
                        }
                    }
                    for ((b_tid, kap_b), w_q) in w_q_by_tb {
                        if w_q.iter().all(|&x| x == 0.0) {
                            continue;
                        }
                        let tbl_b = &hctx.ip_tables[&kap_b];
                        let q_idx_b = &q_indices[&kap_b];
                        let s = bra.triples_basis[b_tid].shells;
                        let eb = wb
                            - (cs.orbs[s[0]].energy_au
                                + cs.orbs[s[1]].energy_au
                                + cs.orbs[s[2]].energy_au);
                        let l_q = tbl_b
                            .eval_right_resolvent_proj_m(&w_q, eb)
                            .map_err(anyhow::Error::msg)?;
                        super::hole_coupling::scatter_q_proj_to_2p(
                            hbar,
                            bra.j_tot,
                            &bra_pair_lut,
                            &bra.triples_basis[b_tid],
                            kap_b,
                            q_idx_b,
                            tbl_b,
                            &l_q,
                            out2,
                        );
                    }
                }
            } else if in2.iter().any(|&v| v != 0.0) {
                let mut bra_cache = match shared_bra_cache {
                    Some(pre) => ActiveBraCache::Shared(pre),
                    None => ActiveBraCache::Local(Box::new(Bra2pQCache::new(
                        bra, hctx, q_indices, in2, wb,
                    ))),
                };

                // Terms 1 & 2
                type TrSpecReq<'l> = (usize, f64, bool, f64, &'l Column);
                let mut tr_spec_reqs: BTreeMap<(i32, i32), Vec<TrSpecReq<'_>>> = BTreeMap::new();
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
                    let TripleSpec::Hole { shells: s, j2, .. } = spec else {
                        continue;
                    };
                    let e_3p =
                        cs.orbs[s[0]].energy_au + cs.orbs[s[1]].energy_au + cs.orbs[s[2]].energy_au;
                    let eb = wb - e_3p;
                    let ek = wk - e_3p;
                    let jp = 0.5 * f64::from(j2);
                    for &(ba, ref b_col) in b_axes {
                        let kap_b = ba.kappa;
                        let Some(tbl_b) = hctx.ip_tables.get(&kap_b) else { continue };
                        if tbl_b.is_zero() {
                            continue;
                        }
                        let b_tid = bra.triples[b_col[0].index].triple;
                        let jo = j_from_kappa(kap_b);
                        let is_spec_b = tbl_b.spectral_basis().is_some();
                        for &(ka, ref k_col) in k_axes {
                            let kap_k = ka.kappa;
                            let ji = j_from_kappa(kap_k);
                            if !triangle(jo, ji, k) {
                                continue;
                            }
                            let hole_lift =
                                phase(jp + jo - jb + jp + ji - jk) * lift(jo, ji, jp, jb, jk, k);
                            if hole_lift == 0.0 {
                                continue;
                            }
                            let Some(tbl_k) = hctx.ip_tables.get(&kap_k) else { continue };
                            let include_qq = eb <= tbl_b.eps_max && ek <= tbl_k.eps_max;
                            if is_spec_b && tbl_k.spectral_basis().is_some() {
                                if bra_cache.get_l_tilde(b_tid, kap_b, false).is_some() {
                                    tr_spec_reqs
                                        .entry((kap_b, kap_k))
                                        .or_default()
                                        .push((b_tid, ek, include_qq, hole_lift, k_col));
                                }
                            } else {
                                let n1_k = cs.core_by_kap[&kap_k].len();
                                let mut vk_out = vec![0.0_f64; n1_k];
                                let Some(lq) = bra_cache.get_l_q_dir(b_tid, kap_b, tbl_b, false)?
                                else {
                                    continue;
                                };
                                let mut w_q_k =
                                    include_qq.then(|| vec![0.0_f64; tbl_k.pairs.len()]);
                                ip_op.add_2p_ip_direct_transpose(
                                    kap_b,
                                    kap_k,
                                    &lq,
                                    hole_lift,
                                    &mut vk_out,
                                    w_q_k.as_deref_mut(),
                                );
                                if let Some(wk_vec) = w_q_k {
                                    let lw = tbl_k
                                        .eval_left_resolvent_row(&wk_vec, ek)
                                        .map_err(anyhow::Error::msg)?;
                                    let ct = tbl_k.eval_direct_c_transpose_vec(&lw);
                                    for (dst, src) in vk_out.iter_mut().zip(ct) {
                                        *dst += src;
                                    }
                                }
                                for leg in k_col.iter() {
                                    let v = vk_out[leg.radial];
                                    if v != 0.0 {
                                        out3[leg.index] += leg.weight * v;
                                    }
                                }
                            }
                        }
                    }
                }
                for ((kap_b, kap_k), reqs) in tr_spec_reqs {
                    let rows: Vec<(&[colmat::c64], f64, bool, f64)> = reqs
                        .iter()
                        .map(|&(b_tid, ek, include_qq, hole_lift, _)| {
                            let lt = bra_cache.get_l_tilde_ref(b_tid, kap_b).unwrap();
                            (lt, ek, include_qq, hole_lift)
                        })
                        .collect();
                    if let Some(batch) = ip_op.eval_2p_ip_transpose_1h_batch(kap_b, kap_k, &rows) {
                        for ((_, _, _, _, k_col), vk_out) in reqs.into_iter().zip(batch) {
                            for leg in k_col.iter() {
                                let v = vk_out[leg.radial];
                                if v != 0.0 {
                                    out3[leg.index] += leg.weight * v;
                                }
                            }
                        }
                    }
                }

                // Term 3 (`O_QQ^{3p}` spectator-`2h1p`)
                let b_q = bra.triple_particle_q_groups();
                let k_q = ket.triple_particle_q_groups();
                let mut w_q_by_kidx: HashMap<usize, (i32, f64, usize, Vec<f64>)> = HashMap::new();
                let mut l_buf: Vec<f64> = Vec::new();
                let mut p_buf: Vec<f64> = Vec::new();
                let mut g_buf: Vec<f64> = Vec::new();
                let mut b_tid_row = vec![u32::MAX; bra.triples_basis.len()];
                let mut b_tid_touched: Vec<usize> = Vec::new();
                let mut k_col_map: FastMap<(usize, usize), usize> = FastMap::default();
                let mut p_cache: FastMap<(i32, usize, u64), usize> = FastMap::default();
                let mut p_cache_data: Vec<f64> = Vec::new();
                let (mut bqi, mut kqi) = (0usize, 0usize);
                while bqi < b_q.entries.len() && kqi < k_q.entries.len() {
                    match b_q.entries[bqi].0.cmp(&k_q.entries[kqi].0) {
                        std::cmp::Ordering::Less => {
                            bqi += 1;
                            continue;
                        }
                        std::cmp::Ordering::Greater => {
                            kqi += 1;
                            continue;
                        }
                        std::cmp::Ordering::Equal => {}
                    }
                    let qspec = b_q.entries[bqi].0;
                    let b_axes = &b_q.entries[bqi].1;
                    let k_axes = &k_q.entries[kqi].1;
                    bqi += 1;
                    kqi += 1;
                    let hkap = qspec.hole_kap;
                    let Some(tbl) = hctx.ip_tables.get(&hkap) else { continue };
                    if tbl.is_zero() {
                        continue;
                    }
                    let jp = qspec.j_pq as f64;
                    let jh = j_from_kappa(hkap);
                    let geom = TripleGeom::Particle { j_pq: qspec.j_pq, hole_kap: hkap };
                    let eps_max = tbl.eps_max;
                    if let Some((poles, c_tilde)) = tbl.spectral_poles_and_c_tilde() {
                        let m = poles.len();
                        if m == 0 {
                            continue;
                        }
                        let m2 = 2 * m;
                        p_buf.clear();
                        k_col_map.clear();
                        let mut active_k_axes: Term3TrAxisItems = Vec::new();
                        for &(ka, ref k_col) in k_axes {
                            let k_orbs = &cs.virt_by_kap[&ka.kappa];
                            let mut k_items = Vec::new();
                            for k_leg in k_col.iter() {
                                let ck = k_orbs[k_leg.virt_radial];
                                let e_k = wk - canonical_e3p(qspec.p, qspec.q, ck);
                                if e_k > eps_max {
                                    continue;
                                }
                                let h_rad = k_leg.hole_radial;
                                let p_col = match k_col_map.get(&(ck, h_rad)) {
                                    Some(&c) => c,
                                    None => {
                                        let e_bits = e_k.to_bits();
                                        let src_off = match p_cache.get(&(hkap, h_rad, e_bits)) {
                                            Some(&o) => o,
                                            None => {
                                                let o = p_cache_data.len();
                                                p_cache_data.resize(o + m2, 0.0);
                                                let ec = colmat::c64::new(e_k, 0.0);
                                                for nu in 0..m {
                                                    let pv =
                                                        c_tilde[(nu, h_rad)] / (ec - poles[nu]);
                                                    p_cache_data[o + nu] = pv.re;
                                                    p_cache_data[o + m + nu] = pv.im;
                                                }
                                                p_cache.insert((hkap, h_rad, e_bits), o);
                                                o
                                            }
                                        };
                                        let c = p_buf.len() / m2;
                                        p_buf.extend_from_slice(
                                            &p_cache_data[src_off..src_off + m2],
                                        );
                                        k_col_map.insert((ck, h_rad), c);
                                        c
                                    }
                                };
                                k_items.push((k_leg.index, ck, p_col, k_leg.weight));
                            }
                            if !k_items.is_empty() {
                                active_k_axes.push((ka, k_items));
                            }
                        }
                        if active_k_axes.is_empty() {
                            continue;
                        }
                        let n_pcols = p_buf.len() / m2;
                        l_buf.clear();
                        for &tid in &b_tid_touched {
                            b_tid_row[tid] = u32::MAX;
                        }
                        b_tid_touched.clear();
                        let shared_kap = match &bra_cache {
                            ActiveBraCache::Shared(sc) => sc.find_kap(hkap),
                            ActiveBraCache::Local(_) => None,
                        };
                        let mut active_b_axes: Term3AxisItems = Vec::new();
                        for &(ba, ref b_col) in b_axes {
                            let jo = j_from_kappa(ba.kappa);
                            if !active_k_axes
                                .iter()
                                .any(|&(ka, _)| triangle(jo, j_from_kappa(ka.kappa), k))
                            {
                                continue;
                            }
                            let b_orbs = &cs.virt_by_kap[&ba.kappa];
                            let mut b_items = Vec::new();
                            for b_leg in b_col.iter() {
                                if b_leg.hole_radial != 0 {
                                    continue;
                                }
                                let rb = b_orbs[b_leg.virt_radial];
                                if wb - canonical_e3p(qspec.p, qspec.q, rb) > eps_max {
                                    continue;
                                }
                                let b_tid = bra.triples[b_leg.index].triple;
                                let mut b_row = b_tid_row[b_tid];
                                if b_row == u32::MAX {
                                    let lt_opt = match shared_kap {
                                        Some(kc) => kc.get(b_tid),
                                        None => bra_cache.get_l_tilde(b_tid, hkap, true),
                                    };
                                    b_row = match lt_opt {
                                        Some(lt) => {
                                            let r = (l_buf.len() / m2) as u32;
                                            let off = l_buf.len();
                                            l_buf.resize(off + m2, 0.0);
                                            for nu in 0..m {
                                                l_buf[off + nu] = lt[nu].re;
                                                l_buf[off + m + nu] = -lt[nu].im;
                                            }
                                            r
                                        }
                                        None => u32::MAX - 1,
                                    };
                                    b_tid_row[b_tid] = b_row;
                                    b_tid_touched.push(b_tid);
                                }
                                if b_row < u32::MAX - 1 {
                                    b_items.push((rb, b_row as usize, b_leg.weight));
                                }
                            }
                            if !b_items.is_empty() {
                                active_b_axes.push((ba, b_items));
                            }
                        }
                        let n_brows = l_buf.len() / m2;
                        if n_brows == 0 {
                            continue;
                        }
                        let g_len = n_brows * n_pcols;
                        if g_buf.len() < g_len {
                            g_buf.resize(g_len, 0.0);
                        }
                        gemm(
                            MatMut::from_column_major_slice_mut(
                                &mut g_buf[..g_len],
                                n_brows,
                                n_pcols,
                            ),
                            Accum::Replace,
                            MatRef::from_column_major_slice(&l_buf, m2, n_brows).transpose(),
                            MatRef::from_column_major_slice(&p_buf, m2, n_pcols),
                            1.0,
                            Par::Seq,
                        );
                        for (ba, b_items) in &active_b_axes {
                            let jo = j_from_kappa(ba.kappa);
                            let po = 0.5 * f64::from(ba.j2_p);
                            for (ka, k_items) in &active_k_axes {
                                let ji = j_from_kappa(ka.kappa);
                                if !triangle(jo, ji, k) {
                                    continue;
                                }
                                let pi = 0.5 * f64::from(ka.j2_p);
                                let fac =
                                    *factor_cache.entry((geom, *ba, *ka)).or_insert_with(|| {
                                        phase(jp + jo - po + jp + ji - pi)
                                            * lift(jo, ji, jp, po, pi, k)
                                            * lift(po, pi, jh, jb, jk, k)
                                    });
                                if fac == 0.0 {
                                    continue;
                                }
                                for &(rb, b_row, bw) in b_items {
                                    let fb = fac * bw;
                                    for &(k_idx, ck, p_col, kw) in k_items {
                                        let zv = self.z[(rb, ck)];
                                        if zv != 0.0 {
                                            out3[k_idx] +=
                                                fb * zv * kw * g_buf[p_col * n_brows + b_row];
                                        }
                                    }
                                }
                            }
                        }
                        continue;
                    }
                    for &(ba, ref b_col) in b_axes {
                        let jo = j_from_kappa(ba.kappa);
                        let b_orbs = &cs.virt_by_kap[&ba.kappa];
                        let po = 0.5 * f64::from(ba.j2_p);
                        for &(ka, ref k_col) in k_axes {
                            let ji = j_from_kappa(ka.kappa);
                            if !triangle(jo, ji, k) {
                                continue;
                            }
                            let k_orbs = &cs.virt_by_kap[&ka.kappa];
                            let pi = 0.5 * f64::from(ka.j2_p);
                            let fac = *factor_cache.entry((geom, ba, ka)).or_insert_with(|| {
                                phase(jp + jo - po + jp + ji - pi)
                                    * lift(jo, ji, jp, po, pi, k)
                                    * lift(po, pi, jh, jb, jk, k)
                            });
                            if fac == 0.0 {
                                continue;
                            }
                            for b_leg in b_col.iter() {
                                if b_leg.hole_radial != 0 {
                                    continue;
                                }
                                let rb = b_orbs[b_leg.virt_radial];
                                let e_b = wb - canonical_e3p(qspec.p, qspec.q, rb);
                                if e_b > eps_max {
                                    continue;
                                }
                                let b_tid = bra.triples[b_leg.index].triple;
                                let Some(lq) = bra_cache.get_l_q_dir(b_tid, hkap, tbl, true)?
                                else {
                                    continue;
                                };
                                for k_leg in k_col.iter() {
                                    let ck = k_orbs[k_leg.virt_radial];
                                    let zv = self.z[(rb, ck)];
                                    if zv == 0.0 {
                                        continue;
                                    }
                                    let e_k = wk - canonical_e3p(qspec.p, qspec.q, ck);
                                    if e_k > eps_max {
                                        continue;
                                    }
                                    let w = fac * zv * b_leg.weight * k_leg.weight;
                                    let entry =
                                        w_q_by_kidx.entry(k_leg.index).or_insert_with(|| {
                                            (
                                                hkap,
                                                e_k,
                                                k_leg.hole_radial,
                                                vec![0.0_f64; tbl.pairs.len()],
                                            )
                                        });
                                    for (dst, &src) in entry.3.iter_mut().zip(lq.iter()) {
                                        *dst += w * src;
                                    }
                                }
                            }
                        }
                    }
                }
                for (k_idx, (hkap, e_k, h_rad, w_q)) in w_q_by_kidx {
                    let tbl = &hctx.ip_tables[&hkap];
                    let lw = tbl.eval_left_resolvent_row(&w_q, e_k).map_err(anyhow::Error::msg)?;
                    let ct = tbl.eval_direct_c_transpose_vec(&lw);
                    out3[k_idx] += ct[h_rad];
                }
            }
        }

        Ok(out)
    }
}

/// Cached lazy evaluations of `u_proj = lb2^T H_{2p, Q}(T, kap) V_m` and
/// `L_tilde / L_Q_dir` across folded `2p <- 4p2h` operator Terms 1, 2, and 3.
struct Bra2pQCache<'a, 'b> {
    hbar: &'a RadialHBar<'b>,
    bra: &'a DeaHamiltonian<'b>,
    hctx: &'a super::hamiltonian::DeaHoleContext,
    q_indices: &'a BTreeMap<i32, super::hole_coupling::ChannelQIndex>,
    pair_lut: Vec<usize>,
    lb2: &'a [f64],
    wb: f64,
    has_lb2: bool,
    u_proj: HashMap<(usize, i32), Vec<f64>>,
    l_tilde: HashMap<(usize, i32), Option<Vec<colmat::c64>>>,
    l_q_dir: HashMap<(usize, i32), Option<Vec<f64>>>,
    scratch: super::hole_coupling::Bra2pQScratch,
}

impl<'a, 'b> Bra2pQCache<'a, 'b> {
    fn new(
        bra: &'a DeaHamiltonian<'b>,
        hctx: &'a super::hamiltonian::DeaHoleContext,
        q_indices: &'a BTreeMap<i32, super::hole_coupling::ChannelQIndex>,
        lb2: &'a [f64],
        wb: f64,
    ) -> Self {
        let has_lb2 = lb2.iter().any(|&v| v != 0.0);
        let n_orb = bra.hbar.cs.orbs.len();
        let pair_lut = if has_lb2 && !bra.pairs.is_empty() {
            let mut lut = vec![usize::MAX; n_orb * n_orb];
            for (idx, p) in bra.pairs.iter().enumerate() {
                lut[p.a * n_orb + p.b] = idx;
            }
            lut
        } else {
            Vec::new()
        };
        Self {
            hbar: &bra.hbar,
            bra,
            hctx,
            q_indices,
            pair_lut,
            lb2,
            wb,
            has_lb2,
            u_proj: HashMap::new(),
            l_tilde: HashMap::new(),
            l_q_dir: HashMap::new(),
            scratch: super::hole_coupling::Bra2pQScratch::default(),
        }
    }

    fn triple_e3p(&self, triple_id: usize) -> f64 {
        let cs = self.hbar.cs;
        let s = self.bra.triples_basis[triple_id].shells;
        cs.orbs[s[0]].energy_au + cs.orbs[s[1]].energy_au + cs.orbs[s[2]].energy_au
    }

    fn get_u_proj(&mut self, triple_id: usize, kap: i32) -> Option<&[f64]> {
        if !self.has_lb2 || self.pair_lut.is_empty() {
            return None;
        }
        let tbl = self.hctx.ip_tables.get(&kap)?;
        let q_idx_tbl = self.q_indices.get(&kap)?;
        let key = (triple_id, kap);
        if !self.u_proj.contains_key(&key) {
            let u = super::hole_coupling::eval_bra_2p_to_q_proj_into(
                self.hbar,
                self.bra.j_tot,
                &self.pair_lut,
                self.lb2,
                &self.bra.triples_basis[triple_id],
                kap,
                q_idx_tbl,
                tbl,
                &mut self.scratch,
            );
            self.u_proj.insert(key, u);
        }
        let v = self.u_proj.get(&key).unwrap();
        v.iter().any(|&x| x != 0.0).then_some(v.as_slice())
    }

    fn prefetch_l_tilde(&mut self, kap: i32, triple_ids: &[usize], unclamped_only: bool) {
        if !self.has_lb2 || self.pair_lut.is_empty() || triple_ids.is_empty() {
            return;
        }
        let Some(tbl) = self.hctx.ip_tables.get(&kap) else { return };
        if tbl.spectral_basis().is_none() {
            return;
        }
        let mut missing: Vec<(usize, f64)> = Vec::new();
        for &tid in triple_ids {
            let key = (tid, kap);
            if self.l_tilde.contains_key(&key) {
                continue;
            }
            let eps_b = self.wb - self.triple_e3p(tid);
            if unclamped_only && eps_b > tbl.eps_max {
                continue;
            }
            if !self.u_proj.contains_key(&key) {
                if let Some(q_idx_tbl) = self.q_indices.get(&kap) {
                    let u = super::hole_coupling::eval_bra_2p_to_q_proj_into(
                        self.hbar,
                        self.bra.j_tot,
                        &self.pair_lut,
                        self.lb2,
                        &self.bra.triples_basis[tid],
                        kap,
                        q_idx_tbl,
                        tbl,
                        &mut self.scratch,
                    );
                    self.u_proj.insert(key, u);
                }
            }
            let nonzero = self.u_proj.get(&key).is_some_and(|v| v.iter().any(|&x| x != 0.0));
            if nonzero {
                missing.push((tid, eps_b));
            } else {
                self.l_tilde.insert(key, None);
            }
        }
        if missing.is_empty() {
            return;
        }
        let u_refs: Vec<&[f64]> =
            missing.iter().map(|&(tid, _)| self.u_proj[&(tid, kap)].as_slice()).collect();
        let eps_list: Vec<f64> = missing.iter().map(|&(_, eps)| eps).collect();
        if let Some(batch) = tbl.eval_spectral_left_tilde_batch(&u_refs, &eps_list) {
            for ((tid, _), lt) in missing.into_iter().zip(batch) {
                self.l_tilde.insert((tid, kap), Some(lt));
            }
        }
    }

    fn get_l_tilde(
        &mut self,
        triple_id: usize,
        kap: i32,
        unclamped_only: bool,
    ) -> Option<&[colmat::c64]> {
        let tbl = self.hctx.ip_tables.get(&kap)?;
        let eps_b = self.wb - self.triple_e3p(triple_id);
        if unclamped_only && eps_b > tbl.eps_max {
            return None;
        }
        let key = (triple_id, kap);
        if !self.l_tilde.contains_key(&key) {
            let val = self
                .get_u_proj(triple_id, kap)
                .and_then(|u| tbl.eval_spectral_left_tilde(u, eps_b));
            self.l_tilde.insert(key, val);
        }
        self.l_tilde.get(&key).and_then(|o| o.as_deref())
    }

    fn get_l_q_dir(
        &mut self,
        triple_id: usize,
        kap: i32,
        unclamped_only: bool,
    ) -> Result<Option<&[f64]>> {
        let Some(tbl) = self.hctx.ip_tables.get(&kap) else { return Ok(None) };
        let eps_b = self.wb - self.triple_e3p(triple_id);
        if unclamped_only && eps_b > tbl.eps_max {
            return Ok(None);
        }
        let key = (triple_id, kap);
        if !self.l_q_dir.contains_key(&key) {
            let val = if tbl.spectral_basis().is_some() {
                self.get_l_tilde(triple_id, kap, unclamped_only)
                    .map(|lt| tbl.lift_spectral_left_tilde_to_q(lt))
            } else {
                match self.get_u_proj(triple_id, kap) {
                    Some(u) => {
                        Some(tbl.eval_left_resolvent_row(u, eps_b).map_err(anyhow::Error::msg)?)
                    }
                    None => None,
                }
            };
            self.l_q_dir.insert(key, val);
        }
        Ok(self.l_q_dir.get(&key).and_then(|o| o.as_deref()))
    }
}

struct KapLTilde {
    kap: i32,
    m: usize,
    eps_max: f64,
    slot_by_tid: Vec<u32>,
    data: Vec<colmat::c64>,
    /// Pre-split contiguous `[re_0..re_{m-1}, -im_0..-im_{m-1}]` per slot (stride `2 * m`).
    data_conj_split: Vec<f64>,
}

impl KapLTilde {
    #[inline]
    fn get(&self, triple_id: usize) -> Option<&[colmat::c64]> {
        let slot = *self.slot_by_tid.get(triple_id)?;
        if slot == u32::MAX {
            return None;
        }
        let off = (slot as usize) * self.m;
        Some(&self.data[off..off + self.m])
    }

    #[inline]
    fn get_conj_split(&self, triple_id: usize) -> Option<&[f64]> {
        let slot = *self.slot_by_tid.get(triple_id)?;
        if slot == u32::MAX {
            return None;
        }
        let m2 = 2 * self.m;
        let off = (slot as usize) * m2;
        Some(&self.data_conj_split[off..off + m2])
    }
}

/// Immutable, `Sync` precomputed folded bra cache (`L_tilde` / `L_Q_dir`) for one DEA bra root,
/// reused across `folded_norm_sq`, diagonal `g_J` / HFS, and all outgoing transition densities.
pub(crate) struct BraFoldedCache {
    wb: f64,
    e3p_by_tid: Vec<f64>,
    eps_max_by_kap: FastMap<i32, f64>,
    kap_l_tilde: Vec<KapLTilde>,
    l_q_dir: HashMap<(usize, i32), Vec<f64>>,
}

impl BraFoldedCache {
    pub(crate) fn build_for_root(bra: &DeaHamiltonian<'_>, root: &DeaRoot) -> Result<Option<Self>> {
        let Some(hctx) = bra.hole_context() else {
            return Ok(None);
        };
        let Some(wb) = root.hole_omega.or_else(|| bra.hole_omega()) else {
            return Ok(None);
        };
        if bra.pairs.is_empty() || bra.triples.is_empty() {
            return Ok(None);
        }
        let lb2 = &root.left[..bra.pairs.len()];
        if lb2.iter().all(|&v| v == 0.0) {
            return Ok(None);
        }
        let hbar = &bra.hbar;
        let cs = hbar.cs;
        let n_orb = cs.orbs.len();
        let mut pair_lut = vec![usize::MAX; n_orb * n_orb];
        for (idx, p) in bra.pairs.iter().enumerate() {
            pair_lut[p.a * n_orb + p.b] = idx;
        }
        let e3p_by_tid: Vec<f64> = bra
            .triples_basis
            .iter()
            .map(|t| {
                let s = t.shells;
                cs.orbs[s[0]].energy_au + cs.orbs[s[1]].energy_au + cs.orbs[s[2]].energy_au
            })
            .collect();
        let mut tids: Vec<usize> = bra.triples.iter().map(|dt| dt.triple).collect();
        tids.sort_unstable();
        tids.dedup();

        let q_indices = hctx.q_indices(hbar);
        let mut eps_max_by_kap =
            FastMap::with_capacity_and_hasher(hctx.ip_tables.len(), Default::default());
        let mut kap_l_tilde: Vec<KapLTilde> = Vec::with_capacity(hctx.ip_tables.len());
        let mut l_q_dir = HashMap::new();

        for (&kap, tbl) in hctx.ip_tables.iter() {
            eps_max_by_kap.insert(kap, tbl.eps_max);
            if tbl.is_zero() {
                continue;
            }
            let Some(q_idx_tbl) = q_indices.get(&kap) else {
                continue;
            };
            let u_nz: Vec<(usize, Vec<f64>)> = if q_idx_tbl.spec_m() > 0 {
                super::hole_coupling::eval_bra_2p_to_q_proj_batch(
                    hbar,
                    bra.j_tot,
                    &pair_lut,
                    lb2,
                    &bra.triples_basis,
                    &tids,
                    kap,
                    q_idx_tbl,
                )
            } else {
                #[cfg(not(target_arch = "wasm32"))]
                {
                    use rayon::prelude::*;
                    tids.par_iter()
                        .map_init(super::hole_coupling::Bra2pQScratch::default, |scratch, &tid| {
                            let u = super::hole_coupling::eval_bra_2p_to_q_proj_into(
                                hbar,
                                bra.j_tot,
                                &pair_lut,
                                lb2,
                                &bra.triples_basis[tid],
                                kap,
                                q_idx_tbl,
                                tbl,
                                scratch,
                            );
                            u.iter().any(|&x| x != 0.0).then_some((tid, u))
                        })
                        .flatten()
                        .collect()
                }
                #[cfg(target_arch = "wasm32")]
                {
                    let mut scratch = super::hole_coupling::Bra2pQScratch::default();
                    tids.iter()
                        .filter_map(|&tid| {
                            let u = super::hole_coupling::eval_bra_2p_to_q_proj_into(
                                hbar,
                                bra.j_tot,
                                &pair_lut,
                                lb2,
                                &bra.triples_basis[tid],
                                kap,
                                q_idx_tbl,
                                tbl,
                                &mut scratch,
                            );
                            u.iter().any(|&x| x != 0.0).then_some((tid, u))
                        })
                        .collect()
                }
            };
            if u_nz.is_empty() {
                continue;
            }
            if let Some((m, _)) = tbl.spectral_basis() {
                let u_refs: Vec<&[f64]> = u_nz.iter().map(|(_, u)| u.as_slice()).collect();
                let eps_list: Vec<f64> =
                    u_nz.iter().map(|(tid, _)| wb - e3p_by_tid[*tid]).collect();
                if let Some(batch) = tbl.eval_spectral_left_tilde_batch(&u_refs, &eps_list) {
                    let mut slot_by_tid = vec![u32::MAX; bra.triples_basis.len()];
                    let mut data = Vec::with_capacity(batch.len() * m);
                    let mut data_conj_split = Vec::with_capacity(batch.len() * 2 * m);
                    for (slot, ((tid, _), lt)) in u_nz.into_iter().zip(batch).enumerate() {
                        slot_by_tid[tid] = slot as u32;
                        let off = data_conj_split.len();
                        data_conj_split.resize(off + 2 * m, 0.0);
                        for nu in 0..m {
                            data_conj_split[off + nu] = lt[nu].re;
                            data_conj_split[off + m + nu] = -lt[nu].im;
                        }
                        data.extend_from_slice(&lt);
                    }
                    kap_l_tilde.push(KapLTilde {
                        kap,
                        m,
                        eps_max: tbl.eps_max,
                        slot_by_tid,
                        data,
                        data_conj_split,
                    });
                }
            } else {
                for (tid, u) in u_nz {
                    let eps_b = wb - e3p_by_tid[tid];
                    let lq = tbl.eval_left_resolvent_row(&u, eps_b).map_err(anyhow::Error::msg)?;
                    l_q_dir.insert((tid, kap), lq);
                }
            }
        }
        Ok(Some(Self { wb, e3p_by_tid, eps_max_by_kap, kap_l_tilde, l_q_dir }))
    }

    #[inline]
    fn find_kap(&self, kap: i32) -> Option<&KapLTilde> {
        self.kap_l_tilde.iter().find(|k| k.kap == kap)
    }

    #[inline]
    pub(crate) fn get_l_tilde(
        &self,
        triple_id: usize,
        kap: i32,
        unclamped_only: bool,
    ) -> Option<&[colmat::c64]> {
        let kc = self.find_kap(kap)?;
        if unclamped_only && self.wb - self.e3p_by_tid[triple_id] > kc.eps_max {
            return None;
        }
        kc.get(triple_id)
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn get_l_q_dir(
        &self,
        triple_id: usize,
        kap: i32,
        unclamped_only: bool,
    ) -> Option<&[f64]> {
        if unclamped_only {
            let eps_max = *self.eps_max_by_kap.get(&kap)?;
            if self.wb - self.e3p_by_tid[triple_id] > eps_max {
                return None;
            }
        }
        self.l_q_dir.get(&(triple_id, kap)).map(Vec::as_slice)
    }
}

enum ActiveBraCache<'a, 'b> {
    Shared(&'a BraFoldedCache),
    Local(Box<Bra2pQCache<'a, 'b>>),
}

impl ActiveBraCache<'_, '_> {
    #[inline]
    fn is_shared(&self) -> bool {
        matches!(self, Self::Shared(_))
    }
    fn prefetch_l_tilde(&mut self, kap: i32, triple_ids: &[usize], unclamped_only: bool) {
        if let Self::Local(c) = self {
            c.prefetch_l_tilde(kap, triple_ids, unclamped_only);
        }
    }
    #[inline]
    fn get_l_tilde(
        &mut self,
        triple_id: usize,
        kap: i32,
        unclamped_only: bool,
    ) -> Option<&[colmat::c64]> {
        match self {
            Self::Shared(c) => c.get_l_tilde(triple_id, kap, unclamped_only),
            Self::Local(c) => c.get_l_tilde(triple_id, kap, unclamped_only),
        }
    }
    #[inline]
    fn get_l_tilde_ref(&self, triple_id: usize, kap: i32) -> Option<&[colmat::c64]> {
        match self {
            Self::Shared(c) => c.find_kap(kap).and_then(|kc| kc.get(triple_id)),
            Self::Local(c) => c.l_tilde.get(&(triple_id, kap)).and_then(|o| o.as_deref()),
        }
    }
    #[inline]
    fn get_l_q_dir(
        &mut self,
        triple_id: usize,
        kap: i32,
        tbl: &crate::dcb::ip_ccsd::IpHoleSelfEnergy,
        unclamped_only: bool,
    ) -> Result<Option<std::borrow::Cow<'_, [f64]>>> {
        match self {
            Self::Shared(c) => {
                if let Some(lq) = c.get_l_q_dir(triple_id, kap, unclamped_only) {
                    return Ok(Some(std::borrow::Cow::Borrowed(lq)));
                }
                if tbl.spectral_basis().is_some() {
                    if let Some(lt) = c.get_l_tilde(triple_id, kap, unclamped_only) {
                        return Ok(Some(std::borrow::Cow::Owned(
                            tbl.lift_spectral_left_tilde_to_q(lt),
                        )));
                    }
                }
                Ok(None)
            }
            Self::Local(c) => {
                Ok(c.get_l_q_dir(triple_id, kap, unclamped_only)?.map(std::borrow::Cow::Borrowed))
            }
        }
    }
}

/// Exact biorthogonal `DEA-EOM-CCSD` reduced transition one-particle density matrix
/// `(gamma_z, gamma_drive)` (plus folded `4p2h` hole-response density and norm factor when
/// `IpHoleSelfEnergy` is attached) for a directed pair `(L_bra, R_ket)` at tensor rank `K`.
pub struct DeaTransitionDensity {
    gamma_z: Mat<f64>,
    gamma_drive: Mat<f64>,
    hole_rho: BTreeMap<(i32, i32), HashMap<u64, HoleRhoBlock>>,
    hole_rho_2p: BTreeMap<(i32, i32), HoleRho2pBlock>,
    delta_omega: f64,
    requires_hole_response: bool,
    ip_tables_ptr: Option<usize>,
    cbs_rem_ptr: Option<usize>,
    inv_norm: f64,
    rank: usize,
    op_parity: u8,
    basis_key: u64,
}

impl DeaTransitionDensity {
    /// Build the exact rank-`rank` biorthogonal transition density `<L_bra || ... || R_ket>`
    /// directly from eigenvector slices.
    #[cfg(test)]
    pub(crate) fn from_vectors(
        bra: &DeaHamiltonian<'_>,
        ket: &DeaHamiltonian<'_>,
        rank: usize,
        bra_left: &[f64],
        ket_right: &[f64],
    ) -> Result<Self> {
        Self::from_vectors_with_omegas(
            bra,
            ket,
            rank,
            bra_left,
            ket_right,
            bra.hole_omega(),
            ket.hole_omega(),
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn from_vectors_with_omegas(
        bra: &DeaHamiltonian<'_>,
        ket: &DeaHamiltonian<'_>,
        rank: usize,
        bra_left: &[f64],
        ket_right: &[f64],
        omega_bra: Option<f64>,
        omega_ket: Option<f64>,
        shared_bra_cache: Option<&BraFoldedCache>,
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
        let hole_ctx = match (bra.hole_context(), ket.hole_context()) {
            (None, None) => None,
            (Some(hb), Some(hk)) => {
                ensure!(
                    hb.matches(hk),
                    "DEA bra and ket sectors have incompatible IP hole self-energy contexts"
                );
                Some(hb)
            }
            _ => anyhow::bail!("DEA bra and ket sectors disagree on IP hole self-energy state"),
        };
        let ip_tables_ptr = hole_ctx.map(|h| std::ptr::from_ref(&*h.ip_tables) as usize);
        let cbs_rem_ptr =
            hole_ctx.and_then(|h| h.cbs_rem.as_deref()).map(|r| std::ptr::from_ref(r) as usize);
        let (hole_omegas, delta_omega) = if hole_ctx.is_some() {
            let wb = omega_bra
                .or_else(|| bra.hole_omega())
                .ok_or_else(|| anyhow::anyhow!("missing DEA(4p2h) bra evaluation energy"))?;
            let wk = omega_ket
                .or_else(|| ket.hole_omega())
                .ok_or_else(|| anyhow::anyhow!("missing DEA(4p2h) ket evaluation energy"))?;
            ensure!(
                wb.is_finite() && wk.is_finite(),
                "non-finite DEA(4p2h) evaluation energies ({wb}, {wk})"
            );
            (Some((wb, wk)), wb - wk)
        } else {
            (None, 0.0)
        };
        let requires_hole_response = hole_ctx.is_some();
        let mut hole_rho: BTreeMap<(i32, i32), HashMap<u64, HoleRhoBlock>> = BTreeMap::new();
        let mut hole_rho_2p: BTreeMap<(i32, i32), HoleRho2pBlock> = BTreeMap::new();
        if !triangle(jb, jk, k) {
            return Ok(Self {
                gamma_z,
                gamma_drive,
                hole_rho,
                hole_rho_2p,
                delta_omega,
                requires_hole_response,
                ip_tables_ptr,
                cbs_rem_ptr,
                inv_norm: 1.0,
                rank,
                op_parity,
                basis_key: hbar.key,
            });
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

        let mut bra_pair_lut = vec![usize::MAX; n * n];
        for (i, p) in bra.pairs.iter().enumerate() {
            bra_pair_lut[p.a * n + p.b] = i;
        }
        let mut ket_pair_lut = vec![usize::MAX; n * n];
        for (i, p) in ket.pairs.iter().enumerate() {
            ket_pair_lut[p.a * n + p.b] = i;
        }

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
                let bp_idx = bra_pair_lut[peel.p * n + peel.q];
                if bp_idx == usize::MAX {
                    continue;
                }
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
        let mut holes_map: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
        for &hc in &cs.core_indices {
            holes_map.entry(cs.orbs[hc].kappa).or_default().push(hc);
        }
        let holes_by_kap: Vec<(i32, usize, f64, Vec<usize>)> = holes_map
            .into_iter()
            .map(|(kap_h, h_list)| {
                let oh0 = &cs.orbs[h_list[0]];
                (kap_h, oh0.l % 2, oh0.j, h_list)
            })
            .collect();
        let mut step3_ang: FastMap<(usize, usize, i32, usize, i32), f64> = FastMap::default();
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
            let ji2 = (2.0 * ji).round() as usize;
            for peel in &t.peel {
                let r = peel.spectator;
                let or = &cs.orbs[r];
                let jr = or.j;
                let jr2 = (2.0 * jr).round() as usize;
                let j_pq = peel.j as f64;

                if peel.j == ket.j_tot && (oi.l + or.l) % 2 == op_par {
                    let kp_idx = ket_pair_lut[peel.p * n + peel.q];
                    if kp_idx != usize::MAX {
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
                for &(kap_h, h_par, jh, ref h_list) in &holes_by_kap {
                    if h_par != par_2p1h {
                        continue;
                    }
                    let ang =
                        *step3_ang.entry((peel.j, jr2, t.j2, ji2, kap_h)).or_insert_with(|| {
                            if !triangle(j_pq, ji, jh) || !triangle(jr, jh, jb) {
                                return 0.0;
                            }
                            let rec = recouple_pair_hole(j_pq, jr, jp, ji, jb, jh);
                            if rec.abs() < 1e-16 {
                                return 0.0;
                            }
                            rec * phase(j_pq + ji - jh + 1.0) * hat(j_pq) / hat(jh)
                        });
                    if ang == 0.0 {
                        continue;
                    }
                    let base = -lb * peel.weight * ang;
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
                    let kp_idx = ket_pair_lut[a * n + b];
                    if kp_idx == usize::MAX {
                        continue;
                    }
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
        //    For `TripleSpec::Particle`, contiguous runs of the same `kappa` in `(kappa, j2_p)`
        //    are grouped so `gamma_z[(rb, ck)]` is accumulated ONCE per `(rb, ck)` pair.
        let bra_groups = bra.triple_groups();
        let ket_groups = ket.triple_groups();
        let mut factor_cache: FastMap<(TripleGeom, TripleAxis, TripleAxis), f64> =
            FastMap::default();
        let mut vb_buf = Vec::<f64>::new();
        let mut vk_buf = Vec::<f64>::new();
        #[derive(Default)]
        struct Step4Side {
            axes: Vec<(TripleAxis, usize, usize, usize)>, // (axis, dim, nz_start, nz_end)
            nz: Vec<(usize, usize, f64)>,                 // (orb_id, radial_idx, val)
        }
        #[derive(Default)]
        struct KapGroup4 {
            groups: Vec<(i32, usize, usize, usize, usize, usize)>, // (kap, j2_s, j2_e, orb_s, orb_e, val_s)
            j2s: Vec<i32>,
            orbs: Vec<usize>,
            vals: Vec<f64>,
            mat: Vec<f64>,
            any_nz: Vec<bool>,
        }
        impl KapGroup4 {
            fn clear(&mut self) {
                self.groups.clear();
                self.j2s.clear();
                self.orbs.clear();
                self.vals.clear();
            }

            fn build(
                &mut self,
                axes: &[(TripleAxis, Column)],
                channels: &BTreeMap<i32, Vec<usize>>,
                vec: &[f64],
            ) {
                self.clear();
                let mut i = 0;
                while i < axes.len() {
                    let kap = axes[i].0.kappa;
                    let start = i;
                    while i < axes.len() && axes[i].0.kappa == kap {
                        i += 1;
                    }
                    let m = i - start;
                    let rows = &channels[&kap];
                    let nr = rows.len();
                    let need = m * nr;
                    self.mat.clear();
                    self.mat.resize(need, 0.0);
                    self.any_nz.clear();
                    self.any_nz.resize(nr, false);
                    let mut group_any = false;
                    for (a, (_, col)) in axes[start..i].iter().enumerate() {
                        let base = a * nr;
                        for leg in col.iter() {
                            let v = leg.weight * vec[leg.index];
                            if v != 0.0 {
                                self.mat[base + leg.radial] += v;
                                self.any_nz[leg.radial] = true;
                                group_any = true;
                            }
                        }
                    }
                    if !group_any {
                        continue;
                    }
                    let j2_s = self.j2s.len();
                    for &(ax, _) in &axes[start..i] {
                        self.j2s.push(ax.j2_p);
                    }
                    let j2_e = self.j2s.len();
                    let orb_s = self.orbs.len();
                    let val_s = self.vals.len();
                    for (r, &orb) in rows.iter().enumerate() {
                        if !self.any_nz[r] {
                            continue;
                        }
                        self.orbs.push(orb);
                        for a in 0..m {
                            self.vals.push(self.mat[a * nr + r]);
                        }
                    }
                    let orb_e = self.orbs.len();
                    if orb_e > orb_s {
                        self.groups.push((kap, j2_s, j2_e, orb_s, orb_e, val_s));
                    }
                }
            }
        }
        let mut b4 = Step4Side::default();
        let mut k4 = Step4Side::default();
        let mut bg4 = KapGroup4::default();
        let mut kg4 = KapGroup4::default();
        let mut f_buf = Vec::<f64>::new();
        let mut t_buf = Vec::<f64>::new();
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
                TripleSpec::Hole { j2, .. } => TripleGeom::Hole { j2_p: j2 },
            };
            if let TripleGeom::Particle { j_pq, hole_kap } = geom {
                bg4.build(b_axes, &cs.virt_by_kap, lb3);
                if bg4.groups.is_empty() {
                    continue;
                }
                kg4.build(k_axes, &cs.virt_by_kap, rk3);
                if kg4.groups.is_empty() {
                    continue;
                }
                let jp = j_pq as f64;
                let jh = j_from_kappa(hole_kap);
                for &(kap_b, bj_s, bj_e, bo_s, bo_e, bv_s) in &bg4.groups {
                    let jo = j_from_kappa(kap_b);
                    let mb = bj_e - bj_s;
                    let b_j2s = &bg4.j2s[bj_s..bj_e];
                    let b_orbs = &bg4.orbs[bo_s..bo_e];
                    let b_len = bo_e - bo_s;
                    for &(kap_k, kj_s, kj_e, ko_s, ko_e, kv_s) in &kg4.groups {
                        let ji = j_from_kappa(kap_k);
                        if !triangle(jo, ji, k) {
                            continue;
                        }
                        let mk = kj_e - kj_s;
                        let k_j2s = &kg4.j2s[kj_s..kj_e];
                        f_buf.clear();
                        f_buf.resize(mb * mk, 0.0);
                        let mut f_any = false;
                        for (a, &j2o) in b_j2s.iter().enumerate() {
                            let ba = TripleAxis { kappa: kap_b, j2_p: j2o };
                            for (b, &j2i) in k_j2s.iter().enumerate() {
                                let ka = TripleAxis { kappa: kap_k, j2_p: j2i };
                                let fac =
                                    *factor_cache.entry((geom, ba, ka)).or_insert_with(|| {
                                        let (po, pi) = (0.5 * f64::from(j2o), 0.5 * f64::from(j2i));
                                        let swaps = phase(jp + jo - po + jp + ji - pi);
                                        swaps
                                            * lift(jo, ji, jp, po, pi, k)
                                            * lift(po, pi, jh, jb, jk, k)
                                    });
                                if fac != 0.0 {
                                    f_buf[a * mk + b] = fac;
                                    f_any = true;
                                }
                            }
                        }
                        if !f_any {
                            continue;
                        }
                        let k_orbs = &kg4.orbs[ko_s..ko_e];
                        let k_len = ko_e - ko_s;
                        t_buf.resize(mk, 0.0);
                        for ir in 0..b_len {
                            let b_row = &bg4.vals[bv_s + ir * mb..bv_s + (ir + 1) * mb];
                            t_buf[..mk].fill(0.0);
                            let mut t_any = false;
                            for (a, &bv) in b_row.iter().enumerate() {
                                if bv == 0.0 {
                                    continue;
                                }
                                let f_row = &f_buf[a * mk..(a + 1) * mk];
                                for b in 0..mk {
                                    let v = bv * f_row[b];
                                    if v != 0.0 {
                                        t_buf[b] += v;
                                        t_any = true;
                                    }
                                }
                            }
                            if !t_any {
                                continue;
                            }
                            let rb = b_orbs[ir];
                            for ic in 0..k_len {
                                let k_row = &kg4.vals[kv_s + ic * mk..kv_s + (ic + 1) * mk];
                                let mut acc = 0.0;
                                for b in 0..mk {
                                    acc += t_buf[b] * k_row[b];
                                }
                                if acc != 0.0 {
                                    gamma_z[(rb, k_orbs[ic])] += acc;
                                }
                            }
                        }
                    }
                }
                continue;
            }
            let channels = &cs.core_by_kap;
            b4.axes.clear();
            b4.nz.clear();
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
                let start = b4.nz.len();
                for (r, &rb) in rows.iter().enumerate() {
                    let v = vb_buf[r];
                    if v != 0.0 {
                        b4.nz.push((rb, r, v));
                    }
                }
                b4.axes.push((ba, rows.len(), start, b4.nz.len()));
            }
            if b4.axes.is_empty() {
                continue;
            }
            k4.axes.clear();
            k4.nz.clear();
            for &(ka, ref k_col) in k_axes {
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
                let start = k4.nz.len();
                for (c, &ck) in cols.iter().enumerate() {
                    let v = vk_buf[c];
                    if v != 0.0 {
                        k4.nz.push((ck, c, v));
                    }
                }
                k4.axes.push((ka, cols.len(), start, k4.nz.len()));
            }
            if k4.axes.is_empty() {
                continue;
            }
            let hole_eps_bits =
                if let (Some((_, wk)), TripleSpec::Hole { shells: s, .. }) = (hole_omegas, spec) {
                    let e_3p =
                        cs.orbs[s[0]].energy_au + cs.orbs[s[1]].energy_au + cs.orbs[s[2]].energy_au;
                    Some((wk - e_3p).to_bits())
                } else {
                    None
                };

            for &(ba, b_dim, b_start, b_end) in &b4.axes {
                let b_slice = &b4.nz[b_start..b_end];
                for &(ka, k_dim, k_start, k_end) in &k4.axes {
                    let factor = *factor_cache.entry((geom, ba, ka)).or_insert_with(|| {
                        let (jo, ji) = (j_from_kappa(ba.kappa), j_from_kappa(ka.kappa));
                        if !triangle(jo, ji, k) {
                            return 0.0;
                        }
                        let TripleGeom::Hole { j2_p } = geom else { unreachable!() };
                        let jp = 0.5 * f64::from(j2_p);
                        let swaps = phase(jp + jo - jb + jp + ji - jk);
                        -swaps * phase(jo - ji + k) * lift(jo, ji, jp, jb, jk, k)
                    });
                    if factor == 0.0 {
                        continue;
                    }
                    let k_slice = &k4.nz[k_start..k_end];
                    let TripleGeom::Hole { j2_p } = geom else { unreachable!() };
                    for &(rb, _, vb) in b_slice {
                        let fvb = factor * vb;
                        for &(ck, _, vk) in k_slice {
                            gamma_z[(ck, rb)] += fvb * vk;
                        }
                    }
                    if let Some(eps_bits) = hole_eps_bits {
                        let (jo, ji) = (j_from_kappa(ba.kappa), j_from_kappa(ka.kappa));
                        let jp = 0.5 * f64::from(j2_p);
                        let swaps = phase(jp + jo - jb + jp + ji - jk);
                        let hole_lift = swaps * lift(jo, ji, jp, jb, jk, k);
                        if hole_lift != 0.0 {
                            let kap_map = hole_rho.entry((ba.kappa, ka.kappa)).or_default();
                            if b_dim == 1 && k_dim == 1 {
                                let w = hole_lift * b_slice[0].2 * k_slice[0].2;
                                if w != 0.0 {
                                    match kap_map.entry(eps_bits) {
                                        std::collections::hash_map::Entry::Occupied(mut e) => {
                                            match e.get_mut() {
                                                HoleRhoBlock::Scalar(s) => *s += w,
                                                HoleRhoBlock::Dense(m) => m[(0, 0)] += w,
                                            }
                                        }
                                        std::collections::hash_map::Entry::Vacant(e) => {
                                            e.insert(HoleRhoBlock::Scalar(w));
                                        }
                                    }
                                }
                            } else {
                                let entry = kap_map.entry(eps_bits).or_insert_with(|| {
                                    HoleRhoBlock::Dense(Mat::zeros(b_dim, k_dim))
                                });
                                if let HoleRhoBlock::Dense(mat) = entry {
                                    for &(_, r, vb) in b_slice {
                                        let hv = hole_lift * vb;
                                        for &(_, c, vk) in k_slice {
                                            mat[(r, c)] += hv * vk;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // 5. Folded `Q-Q` active-`3p` spectator-`2h1p` contribution to `gamma_z`:
        //    `<L_Q || Obar_{3p} || R_Q>` with spectator overlap `W_{hole_kap}(eps_b, eps_k)`.
        //    Evaluated in `O(nh^2)` per `(r, c)` pair via the exact first resolvent identity
        //    `W(eb, ek) = -(Sigma(eb) - Sigma(ek)) / (eb - ek)` for `|eb - ek| > 1e-5` and the
        //    midpoint derivative `0.5 * (W(eb, eb) + W(ek, ek))` for `|eb - ek| <= 1e-5`,
        //    backed by the shared `DeaHoleContext` `(Sigma, -Sigma')` memoization cache.
        if let (Some(hctx), Some((wb, wk))) = (hole_ctx, hole_omegas) {
            let canonical_e3p = |p: usize, q: usize, r: usize| -> f64 {
                let (mut a, mut b, mut c) = (p, q, r);
                if a > b {
                    std::mem::swap(&mut a, &mut b);
                }
                if b > c {
                    std::mem::swap(&mut b, &mut c);
                }
                if a > b {
                    std::mem::swap(&mut a, &mut b);
                }
                cs.orbs[a].energy_au + cs.orbs[b].energy_au + cs.orbs[c].energy_au
            };

            struct HoleSigmaLocal<'a> {
                hctx: &'a super::hamiltonian::DeaHoleContext,
                kap: i32,
                tbl: &'a crate::dcb::ip_ccsd::IpHoleSelfEnergy,
                hole_keys: Vec<(usize, i32)>,
                guard: std::sync::RwLockReadGuard<'a, FastMap<u64, HoleSigmaPair>>,
                nh: usize,
                nn: usize,
                local_idx: FastMap<u64, usize>,
                scalars: Vec<(f64, f64)>,
                dense_sig: Vec<f64>,
                dense_dsig: Vec<f64>,
            }
            impl<'a> HoleSigmaLocal<'a> {
                fn resolve(&mut self, bits: u64) -> Result<usize> {
                    if let Some(&slot) = self.local_idx.get(&bits) {
                        return Ok(slot);
                    }
                    let slot = if let Some(pair) = self.guard.get(&bits) {
                        match pair {
                            HoleSigmaPair::Scalar(s, ds) => {
                                let idx = self.scalars.len();
                                self.scalars.push((*s, *ds));
                                idx
                            }
                            HoleSigmaPair::Dense { sig, dsig } => {
                                let idx = self.dense_sig.len() / self.nn;
                                self.dense_sig.extend_from_slice(sig);
                                self.dense_dsig.extend_from_slice(dsig);
                                idx
                            }
                        }
                    } else {
                        let pair = self.hctx.eval_uncached(
                            self.kap,
                            &self.hole_keys,
                            self.tbl,
                            f64::from_bits(bits),
                        )?;
                        match pair {
                            HoleSigmaPair::Scalar(s, ds) => {
                                let idx = self.scalars.len();
                                self.scalars.push((s, ds));
                                idx
                            }
                            HoleSigmaPair::Dense { sig, dsig } => {
                                let idx = self.dense_sig.len() / self.nn;
                                self.dense_sig.extend_from_slice(&sig);
                                self.dense_dsig.extend_from_slice(&dsig);
                                idx
                            }
                        }
                    };
                    self.local_idx.insert(bits, slot);
                    Ok(slot)
                }
            }

            let mut local_caches: FastMap<i32, HoleSigmaLocal<'_>> =
                FastMap::with_capacity_and_hasher(hctx.ip_tables.len(), Default::default());
            for (&hkap, tbl) in hctx.ip_tables.iter() {
                ensure!(
                    cs.core_by_kap.get(&hkap).is_some_and(|ids| ids == &tbl.singles),
                    "IP hole table singles mismatch for kappa={hkap}"
                );
                let hole_keys: Vec<(usize, i32)> =
                    tbl.singles.iter().map(|&cid| (cs.orbs[cid].n, hkap)).collect();
                let nh = tbl.singles.len();
                local_caches.insert(
                    hkap,
                    HoleSigmaLocal {
                        hctx,
                        kap: hkap,
                        tbl,
                        hole_keys,
                        guard: hctx.read_cache(hkap)?,
                        nh,
                        nn: nh * nh,
                        local_idx: FastMap::default(),
                        scalars: Vec::new(),
                        dense_sig: Vec::new(),
                        dense_dsig: Vec::new(),
                    },
                );
            }

            #[derive(Default)]
            struct KapGroup5 {
                groups: Vec<(i32, usize, usize, usize, usize, usize)>, // (kap, j2_s, j2_e, orb_s, orb_e, val_s)
                j2s: Vec<i32>,
                orbs: Vec<usize>,
                eps: Vec<f64>,
                slots: Vec<usize>,
                vals: Vec<f64>,
                mat: Vec<f64>,
                any_nz: Vec<bool>,
            }
            impl KapGroup5 {
                fn clear(&mut self) {
                    self.groups.clear();
                    self.j2s.clear();
                    self.orbs.clear();
                    self.eps.clear();
                    self.slots.clear();
                    self.vals.clear();
                }

                #[allow(clippy::too_many_arguments)]
                fn build(
                    &mut self,
                    axes: &[(TripleAxis, Arc<[ParticleQLeg]>)],
                    virt_by_kap: &BTreeMap<i32, Vec<usize>>,
                    vec: &[f64],
                    omega: f64,
                    p: usize,
                    q: usize,
                    canonical_e3p: &impl Fn(usize, usize, usize) -> f64,
                    cache: &mut HoleSigmaLocal<'_>,
                ) -> Result<()> {
                    self.clear();
                    let nh = cache.nh;
                    let eps_max = cache.tbl.eps_max;
                    let mut i = 0;
                    while i < axes.len() {
                        let kap = axes[i].0.kappa;
                        let start = i;
                        while i < axes.len() && axes[i].0.kappa == kap {
                            i += 1;
                        }
                        let m = i - start;
                        let rows = &virt_by_kap[&kap];
                        let nr = rows.len();
                        let need = m * nr * nh;
                        self.mat.clear();
                        self.mat.resize(need, 0.0);
                        self.any_nz.clear();
                        self.any_nz.resize(nr, false);
                        let mut group_any = false;
                        for (a, (_, col)) in axes[start..i].iter().enumerate() {
                            let a_off = a * nr;
                            for leg in col.iter() {
                                let v = leg.weight * vec[leg.index];
                                if v != 0.0 {
                                    self.mat[(a_off + leg.virt_radial) * nh + leg.hole_radial] += v;
                                    self.any_nz[leg.virt_radial] = true;
                                    group_any = true;
                                }
                            }
                        }
                        if !group_any {
                            continue;
                        }
                        let j2_s = self.j2s.len();
                        for &(ax, _) in &axes[start..i] {
                            self.j2s.push(ax.j2_p);
                        }
                        let j2_e = self.j2s.len();
                        let orb_s = self.orbs.len();
                        let val_s = self.vals.len();
                        for (r, &orb) in rows.iter().enumerate() {
                            if !self.any_nz[r] {
                                continue;
                            }
                            let e_c = omega - canonical_e3p(p, q, orb);
                            // Clamped triples freeze their `Q-Q` resolvent denominator at
                            // `eps_max`, so their `O_QQ` response vanishes alongside
                            // `-d Sigma / d omega == 0` (preserving both the rotational Ward
                            // identity and Hellmann-Feynman).
                            if e_c > eps_max {
                                continue;
                            }
                            let slot = cache.resolve(e_c.to_bits())?;
                            self.orbs.push(orb);
                            self.eps.push(e_c);
                            self.slots.push(slot);
                            for a in 0..m {
                                let off = (a * nr + r) * nh;
                                self.vals.extend_from_slice(&self.mat[off..off + nh]);
                            }
                        }
                        let orb_e = self.orbs.len();
                        if orb_e > orb_s {
                            self.groups.push((kap, j2_s, j2_e, orb_s, orb_e, val_s));
                        }
                    }
                    Ok(())
                }
            }

            let b_q = bra.triple_particle_q_groups();
            let k_q = ket.triple_particle_q_groups();
            let mut bg5 = KapGroup5::default();
            let mut kg5 = KapGroup5::default();
            let mut m_buf = Vec::<f64>::new();

            let (mut bqi, mut kqi) = (0usize, 0usize);
            while bqi < b_q.entries.len() && kqi < k_q.entries.len() {
                match b_q.entries[bqi].0.cmp(&k_q.entries[kqi].0) {
                    std::cmp::Ordering::Less => {
                        bqi += 1;
                        continue;
                    }
                    std::cmp::Ordering::Greater => {
                        kqi += 1;
                        continue;
                    }
                    std::cmp::Ordering::Equal => {}
                }
                let qspec = b_q.entries[bqi].0;
                let b_axes = &b_q.entries[bqi].1;
                let k_axes = &k_q.entries[kqi].1;
                bqi += 1;
                kqi += 1;
                let Some(cache) = local_caches.get_mut(&qspec.hole_kap) else {
                    continue;
                };
                bg5.build(
                    b_axes,
                    &cs.virt_by_kap,
                    lb3,
                    wb,
                    qspec.p,
                    qspec.q,
                    &canonical_e3p,
                    cache,
                )?;
                if bg5.groups.is_empty() {
                    continue;
                }
                kg5.build(
                    k_axes,
                    &cs.virt_by_kap,
                    rk3,
                    wk,
                    qspec.p,
                    qspec.q,
                    &canonical_e3p,
                    cache,
                )?;
                if kg5.groups.is_empty() {
                    continue;
                }
                let nh = cache.nh;
                let nn = cache.nn;
                let jp = qspec.j_pq as f64;
                let jh = j_from_kappa(qspec.hole_kap);
                let geom = TripleGeom::Particle { j_pq: qspec.j_pq, hole_kap: qspec.hole_kap };

                for &(kap_b, bj_s, bj_e, bo_s, bo_e, bv_s) in &bg5.groups {
                    let jo = j_from_kappa(kap_b);
                    let mb = bj_e - bj_s;
                    let b_j2s = &bg5.j2s[bj_s..bj_e];
                    let b_orbs = &bg5.orbs[bo_s..bo_e];
                    let b_eps = &bg5.eps[bo_s..bo_e];
                    let b_slots = &bg5.slots[bo_s..bo_e];
                    let b_len = bo_e - bo_s;
                    for &(kap_k, kj_s, kj_e, ko_s, ko_e, kv_s) in &kg5.groups {
                        let ji = j_from_kappa(kap_k);
                        if !triangle(jo, ji, k) {
                            continue;
                        }
                        let mk = kj_e - kj_s;
                        let k_j2s = &kg5.j2s[kj_s..kj_e];
                        f_buf.clear();
                        f_buf.resize(mb * mk, 0.0);
                        let mut f_any = false;
                        for (a, &j2o) in b_j2s.iter().enumerate() {
                            let ba = TripleAxis { kappa: kap_b, j2_p: j2o };
                            for (b, &j2i) in k_j2s.iter().enumerate() {
                                let ka = TripleAxis { kappa: kap_k, j2_p: j2i };
                                let fac =
                                    *factor_cache.entry((geom, ba, ka)).or_insert_with(|| {
                                        let (po, pi) = (0.5 * f64::from(j2o), 0.5 * f64::from(j2i));
                                        let swaps = phase(jp + jo - po + jp + ji - pi);
                                        swaps
                                            * lift(jo, ji, jp, po, pi, k)
                                            * lift(po, pi, jh, jb, jk, k)
                                    });
                                if fac != 0.0 {
                                    f_buf[a * mk + b] = fac;
                                    f_any = true;
                                }
                            }
                        }
                        if !f_any {
                            continue;
                        }
                        let k_orbs = &kg5.orbs[ko_s..ko_e];
                        let k_eps = &kg5.eps[ko_s..ko_e];
                        let k_slots = &kg5.slots[ko_s..ko_e];
                        let k_len = ko_e - ko_s;
                        if nh == 1 {
                            let scalars = &cache.scalars;
                            t_buf.resize(mk, 0.0);
                            for ir in 0..b_len {
                                let b_row = &bg5.vals[bv_s + ir * mb..bv_s + (ir + 1) * mb];
                                t_buf[..mk].fill(0.0);
                                let mut t_any = false;
                                for (a, &bv) in b_row.iter().enumerate() {
                                    if bv == 0.0 {
                                        continue;
                                    }
                                    let f_row = &f_buf[a * mk..(a + 1) * mk];
                                    for b in 0..mk {
                                        let v = bv * f_row[b];
                                        if v != 0.0 {
                                            t_buf[b] += v;
                                            t_any = true;
                                        }
                                    }
                                }
                                if !t_any {
                                    continue;
                                }
                                let rb = b_orbs[ir];
                                let ebc = b_eps[ir];
                                let (sig_b, dsig_b) = scalars[b_slots[ir]];
                                for ic in 0..k_len {
                                    let k_row = &kg5.vals[kv_s + ic * mk..kv_s + (ic + 1) * mk];
                                    let mut coeff = 0.0;
                                    for b in 0..mk {
                                        coeff += t_buf[b] * k_row[b];
                                    }
                                    if coeff == 0.0 {
                                        continue;
                                    }
                                    let (sig_k, dsig_k) = scalars[k_slots[ic]];
                                    let diff = ebc - k_eps[ic];
                                    let w = if diff.abs() > 1e-5 {
                                        -(sig_b - sig_k) / diff
                                    } else {
                                        0.5 * (dsig_b + dsig_k)
                                    };
                                    gamma_z[(rb, k_orbs[ic])] += coeff * w;
                                }
                            }
                        } else {
                            let d_sig = &cache.dense_sig;
                            let d_dsig = &cache.dense_dsig;
                            let b_stride = mb * nh;
                            let k_stride = mk * nh;
                            t_buf.resize(nh * mk, 0.0);
                            m_buf.resize(nn, 0.0);
                            for ir in 0..b_len {
                                let b_blk =
                                    &bg5.vals[bv_s + ir * b_stride..bv_s + (ir + 1) * b_stride];
                                t_buf[..nh * mk].fill(0.0);
                                let mut t_any = false;
                                for a in 0..mb {
                                    let b_row = &b_blk[a * nh..(a + 1) * nh];
                                    let f_row = &f_buf[a * mk..(a + 1) * mk];
                                    for ib in 0..nh {
                                        let bv = b_row[ib];
                                        if bv == 0.0 {
                                            continue;
                                        }
                                        let t_row = &mut t_buf[ib * mk..(ib + 1) * mk];
                                        for b in 0..mk {
                                            let v = bv * f_row[b];
                                            if v != 0.0 {
                                                t_row[b] += v;
                                                t_any = true;
                                            }
                                        }
                                    }
                                }
                                if !t_any {
                                    continue;
                                }
                                let rb = b_orbs[ir];
                                let ebc = b_eps[ir];
                                let b_off = b_slots[ir] * nn;
                                let sig_b = &d_sig[b_off..b_off + nn];
                                let dsig_b = &d_dsig[b_off..b_off + nn];
                                for ic in 0..k_len {
                                    let k_blk =
                                        &kg5.vals[kv_s + ic * k_stride..kv_s + (ic + 1) * k_stride];
                                    m_buf[..nn].fill(0.0);
                                    for ib in 0..nh {
                                        let t_row = &t_buf[ib * mk..(ib + 1) * mk];
                                        let m_row = &mut m_buf[ib * nh..(ib + 1) * nh];
                                        for b in 0..mk {
                                            let tv = t_row[b];
                                            if tv == 0.0 {
                                                continue;
                                            }
                                            let k_row = &k_blk[b * nh..(b + 1) * nh];
                                            for ik in 0..nh {
                                                m_row[ik] += tv * k_row[ik];
                                            }
                                        }
                                    }
                                    let k_off = k_slots[ic] * nn;
                                    let diff = ebc - k_eps[ic];
                                    let mut acc = 0.0_f64;
                                    if diff.abs() > 1e-5 {
                                        let sig_k = &d_sig[k_off..k_off + nn];
                                        for idx in 0..nn {
                                            acc += m_buf[idx] * (sig_b[idx] - sig_k[idx]);
                                        }
                                        acc *= -1.0 / diff;
                                    } else {
                                        let dsig_k = &d_dsig[k_off..k_off + nn];
                                        for idx in 0..nn {
                                            acc += 0.5 * m_buf[idx] * (dsig_b[idx] + dsig_k[idx]);
                                        }
                                    }
                                    gamma_z[(rb, k_orbs[ic])] += acc;
                                }
                            }
                        }
                    }
                }
            }
        }

        // 6. Folded `L_{Q, b}^{(2p)}` transition densities (Terms 1, 2 -> `hole_rho_2p`,
        //    Term 3 -> `gamma_z`).
        if let (Some(hctx), Some((wb, wk))) = (hole_ctx, hole_omegas) {
            if lb2.iter().any(|&v| v != 0.0) && rk3.iter().any(|&v| v != 0.0) {
                let q_indices = hctx.q_indices(hbar);
                let mut bra_cache = match shared_bra_cache {
                    Some(pre) => ActiveBraCache::Shared(pre),
                    None => ActiveBraCache::Local(Box::new(Bra2pQCache::new(
                        bra, hctx, q_indices, lb2, wb,
                    ))),
                };
                let mut r_q_dir_cache: HashMap<(usize, i32), Option<Vec<f64>>> = HashMap::new();
                let canonical_e3p = |p: usize, q: usize, r: usize| -> f64 {
                    let (mut a, mut b, mut c) = (p, q, r);
                    if a > b {
                        std::mem::swap(&mut a, &mut b);
                    }
                    if b > c {
                        std::mem::swap(&mut b, &mut c);
                    }
                    if a > b {
                        std::mem::swap(&mut a, &mut b);
                    }
                    cs.orbs[a].energy_au + cs.orbs[b].energy_au + cs.orbs[c].energy_au
                };

                // Terms 1 & 2 (`O_QP`, `O_QQ^{IP}`): pre-collect active `(kap_b, b_tid)` for
                // batched `L_tilde` evaluation (when using a local cache), then accumulate
                // `rho_qq` via chunked `matmul_c64`.
                if !bra_cache.is_shared() {
                    let mut prefetch_12: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
                    let (mut bi2, mut ki2) = (0usize, 0usize);
                    while bi2 < b_list.len() && ki2 < k_list.len() {
                        match b_list[bi2].0.cmp(&k_list[ki2].0) {
                            std::cmp::Ordering::Less => {
                                bi2 += 1;
                                continue;
                            }
                            std::cmp::Ordering::Greater => {
                                ki2 += 1;
                                continue;
                            }
                            std::cmp::Ordering::Equal => {}
                        }
                        let spec = b_list[bi2].0;
                        let b_axes = &b_list[bi2].1;
                        let k_axes = &k_list[ki2].1;
                        bi2 += 1;
                        ki2 += 1;
                        let TripleSpec::Hole { .. } = spec else { continue };
                        let has_k = k_axes.iter().any(|(_, k_col)| {
                            k_col.iter().any(|leg| leg.weight * rk3[leg.index] != 0.0)
                        });
                        if !has_k {
                            continue;
                        }
                        for &(ba, ref b_col) in b_axes {
                            let kap_b = ba.kappa;
                            if hctx
                                .ip_tables
                                .get(&kap_b)
                                .is_some_and(|t| !t.is_zero() && t.spectral_basis().is_some())
                            {
                                let b_tid = bra.triples[b_col[0].index].triple;
                                prefetch_12.entry(kap_b).or_default().push(b_tid);
                            }
                        }
                    }
                    for (kap_b, mut ids) in prefetch_12 {
                        ids.sort_unstable();
                        ids.dedup();
                        bra_cache.prefetch_l_tilde(kap_b, &ids, false);
                    }
                }

                type QqByESplit = (FastMap<u64, usize>, Vec<u64>, Vec<f64>);
                type QpSplitEntry = (usize, usize, usize, Vec<f64>);
                let mut qp_split: BTreeMap<(i32, i32), QpSplitEntry> = BTreeMap::new();
                let mut qq_by_e: BTreeMap<(i32, i32, usize), QqByESplit> = BTreeMap::new();
                let mut active_k: Vec<(i32, usize, usize, usize)> = Vec::new();
                let mut vk_arena: Vec<f64> = Vec::new();
                let mut local_split: Vec<f64> = Vec::new();

                let (mut bi2, mut ki2) = (0usize, 0usize);
                while bi2 < b_list.len() && ki2 < k_list.len() {
                    match b_list[bi2].0.cmp(&k_list[ki2].0) {
                        std::cmp::Ordering::Less => {
                            bi2 += 1;
                            continue;
                        }
                        std::cmp::Ordering::Greater => {
                            ki2 += 1;
                            continue;
                        }
                        std::cmp::Ordering::Equal => {}
                    }
                    let spec = b_list[bi2].0;
                    let b_axes = &b_list[bi2].1;
                    let k_axes = &k_list[ki2].1;
                    bi2 += 1;
                    ki2 += 1;
                    let TripleSpec::Hole { shells: s, j2, .. } = spec else {
                        continue;
                    };
                    let e_3p =
                        cs.orbs[s[0]].energy_au + cs.orbs[s[1]].energy_au + cs.orbs[s[2]].energy_au;
                    let eb = wb - e_3p;
                    let ek = wk - e_3p;
                    let jp = 0.5 * f64::from(j2);
                    active_k.clear();
                    vk_arena.clear();
                    for &(ka, ref k_col) in k_axes {
                        let k_len = cs.core_by_kap[&ka.kappa].len();
                        let off = vk_arena.len();
                        vk_arena.resize(off + k_len, 0.0);
                        let mut any = false;
                        for leg in k_col.iter() {
                            let v = leg.weight * rk3[leg.index];
                            if v != 0.0 {
                                vk_arena[off + leg.radial] += v;
                                any = true;
                            }
                        }
                        if any {
                            let k_tid = ket.triples[k_col[0].index].triple;
                            active_k.push((ka.kappa, k_tid, off, k_len));
                        } else {
                            vk_arena.truncate(off);
                        }
                    }
                    if active_k.is_empty() {
                        continue;
                    }
                    for &(ba, ref b_col) in b_axes {
                        let kap_b = ba.kappa;
                        let Some(tbl_b) = hctx.ip_tables.get(&kap_b) else { continue };
                        if tbl_b.is_zero() {
                            continue;
                        }
                        let jo = j_from_kappa(kap_b);
                        let b_tid = bra.triples[b_col[0].index].triple;
                        let is_spec_b = tbl_b.spectral_basis();
                        for &(kap_k, k_tid, vk_off, vk_len) in &active_k {
                            let vk = &vk_arena[vk_off..vk_off + vk_len];
                            let ji = j_from_kappa(kap_k);
                            if !triangle(jo, ji, k) {
                                continue;
                            }
                            let hole_lift =
                                phase(jp + jo - jb + jp + ji - jk) * lift(jo, ji, jp, jb, jk, k);
                            if hole_lift == 0.0 {
                                continue;
                            }
                            let Some(tbl_k) = hctx.ip_tables.get(&kap_k) else { continue };
                            let include_qq = eb <= tbl_b.eps_max && ek <= tbl_k.eps_max;
                            if let (Some((mb, _)), Some((mk, _))) =
                                (is_spec_b, tbl_k.spectral_basis())
                            {
                                let mb2 = 2 * mb;
                                let s_slice: &[f64] = match &bra_cache {
                                    ActiveBraCache::Shared(sc) => {
                                        let Some(s) = sc
                                            .find_kap(kap_b)
                                            .and_then(|kc| kc.get_conj_split(b_tid))
                                        else {
                                            continue;
                                        };
                                        s
                                    }
                                    ActiveBraCache::Local(_) => {
                                        let Some(lt) = bra_cache.get_l_tilde(b_tid, kap_b, false)
                                        else {
                                            continue;
                                        };
                                        local_split.resize(mb2, 0.0);
                                        for nu in 0..mb {
                                            local_split[nu] = lt[nu].re;
                                            local_split[mb + nu] = -lt[nu].im;
                                        }
                                        &local_split
                                    }
                                };
                                let (_, _, _, qp_buf) =
                                    qp_split.entry((kap_b, kap_k)).or_insert_with(|| {
                                        (mb, mk, vk.len(), vec![0.0_f64; mb2 * vk.len()])
                                    });
                                let ek_bits = ek.to_bits();
                                for (c, &rc) in vk.iter().enumerate() {
                                    if rc != 0.0 {
                                        let w = hole_lift * rc;
                                        let qp_col = &mut qp_buf[c * mb2..(c + 1) * mb2];
                                        for (dst, &sv) in qp_col.iter_mut().zip(s_slice) {
                                            *dst += w * sv;
                                        }
                                        if include_qq {
                                            let (e_idx, e_bits_vec, arena) =
                                                qq_by_e.entry((kap_b, kap_k, c)).or_default();
                                            let off = match e_idx.get(&ek_bits) {
                                                Some(&o) => o,
                                                None => {
                                                    let o = arena.len();
                                                    arena.resize(o + mb2, 0.0);
                                                    e_idx.insert(ek_bits, o);
                                                    e_bits_vec.push(ek_bits);
                                                    o
                                                }
                                            };
                                            let acc = &mut arena[off..off + mb2];
                                            for (dst, &sv) in acc.iter_mut().zip(s_slice) {
                                                *dst += w * sv;
                                            }
                                        }
                                    }
                                }
                            } else {
                                let Some(lq) = bra_cache.get_l_q_dir(b_tid, kap_b, tbl_b, false)?
                                else {
                                    continue;
                                };
                                let rq_opt = if include_qq {
                                    if let std::collections::hash_map::Entry::Vacant(e) =
                                        r_q_dir_cache.entry((k_tid, kap_k))
                                    {
                                        let rv = tbl_k
                                            .eval_direct_right_vec(vk, ek)
                                            .map_err(anyhow::Error::msg)?;
                                        e.insert(Some(rv));
                                    }
                                    r_q_dir_cache[&(k_tid, kap_k)].clone()
                                } else {
                                    None
                                };
                                let entry =
                                    hole_rho_2p.entry((kap_b, kap_k)).or_insert_with(|| {
                                        HoleRho2pBlock::Direct { terms: Vec::new() }
                                    });
                                if let HoleRho2pBlock::Direct { terms } = entry {
                                    terms.push((hole_lift, lq.into_owned(), vk.to_vec(), rq_opt));
                                }
                            }
                        }
                    }
                }
                for ((kap_b, kap_k), (mb, mk, n_c, qp_buf)) in qp_split {
                    let mb2 = 2 * mb;
                    let mut rho_qp: Mat<colmat::c64> = Mat::zeros(mb, n_c);
                    for c in 0..n_c {
                        let col = &qp_buf[c * mb2..(c + 1) * mb2];
                        for nu in 0..mb {
                            rho_qp[(nu, c)] = colmat::c64::new(col[nu], -col[mb + nu]);
                        }
                    }
                    hole_rho_2p.insert(
                        (kap_b, kap_k),
                        HoleRho2pBlock::Spectral { rho_qp, rho_qq: Mat::zeros(mb, mk) },
                    );
                }
                for ((kap_b, kap_k, c), (_, e_bits_vec, arena)) in qq_by_e {
                    let Some((poles_k, c_tilde_k)) =
                        hctx.ip_tables[&kap_k].spectral_poles_and_c_tilde()
                    else {
                        continue;
                    };
                    let Some(HoleRho2pBlock::Spectral { rho_qq, .. }) =
                        hole_rho_2p.get_mut(&(kap_b, kap_k))
                    else {
                        continue;
                    };
                    let mb = rho_qq.nrows();
                    let mb2 = 2 * mb;
                    let mk = poles_k.len();
                    let mut e_order: Vec<(u64, usize)> = e_bits_vec
                        .into_iter()
                        .enumerate()
                        .map(|(slot, bits)| (bits, slot * mb2))
                        .collect();
                    e_order.sort_unstable_by_key(|&(b, _)| b);
                    const E_CHUNK: usize = 256;
                    for start in (0..e_order.len()).step_by(E_CHUNK) {
                        let end = (start + E_CHUNK).min(e_order.len());
                        let k_e = end - start;
                        let l_mat = Mat::from_fn(mb, k_e, |nu, j| {
                            let off = e_order[start + j].1;
                            colmat::c64::new(arena[off + nu], -arena[off + mb + nu])
                        });
                        let inv_mat = Mat::from_fn(k_e, mk, |j, mu| {
                            let ek_f = f64::from_bits(e_order[start + j].0);
                            let pr = poles_k[mu].re;
                            let pi = poles_k[mu].im;
                            let dr = ek_f - pr;
                            let di = -pi;
                            let inv = 1.0 / (dr * dr + di * di);
                            let ct = c_tilde_k[(mu, c)];
                            colmat::c64::new(
                                (ct.re * dr + ct.im * di) * inv,
                                (ct.im * dr - ct.re * di) * inv,
                            )
                        });
                        let prod = crate::linalg::matmul_c64(&l_mat, &inv_mat);
                        for mu in 0..mk {
                            for nu in 0..mb {
                                rho_qq[(nu, mu)] += prod[(nu, mu)];
                            }
                        }
                    }
                }

                // Term 3 (`O_QQ^{3p}` spectator-`2h1p` -> `gamma_z`): collapse `k_axes` outside
                // `for ba`, batch-prefetch Term 3 `L_tilde` rows per `hkap`, and contract each
                // `Spectral` `qspec` via ONE real BLAS-3 GEMM (`G = L^T * P`).
                struct ActiveSpectralQSpec<'c> {
                    qspec: TripleParticleQSpec,
                    b_axes: &'c ParticleQAxisLegs,
                    active_k_axes: Term3AxisItems,
                    p_src_offs: Vec<usize>,
                    m: usize,
                }
                struct ActiveDirectQSpec<'c> {
                    qspec: TripleParticleQSpec,
                    b_axes: &'c ParticleQAxisLegs,
                    active_k_axes: Term3DirectAxisItems,
                }
                let b_q = bra.triple_particle_q_groups();
                let k_q = ket.triple_particle_q_groups();
                let mut spec_qspecs: Vec<ActiveSpectralQSpec<'_>> = Vec::new();
                let mut dir_qspecs: Vec<ActiveDirectQSpec<'_>> = Vec::new();
                let mut prefetch_3: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
                let mut vr_buf: Vec<f64> = Vec::new();
                let mut vr_nz: Vec<bool> = Vec::new();
                let mut vr_touched: Vec<usize> = Vec::new();
                let mut k_col_map: FastMap<(usize, usize), usize> = FastMap::default();
                let mut p_cache: FastMap<(i32, usize, u64), usize> = FastMap::default();
                let mut p_cache_data: Vec<f64> = Vec::new();
                let (mut bqi, mut kqi) = (0usize, 0usize);
                while bqi < b_q.entries.len() && kqi < k_q.entries.len() {
                    match b_q.entries[bqi].0.cmp(&k_q.entries[kqi].0) {
                        std::cmp::Ordering::Less => {
                            bqi += 1;
                            continue;
                        }
                        std::cmp::Ordering::Greater => {
                            kqi += 1;
                            continue;
                        }
                        std::cmp::Ordering::Equal => {}
                    }
                    let qspec = b_q.entries[bqi].0;
                    let b_axes = &b_q.entries[bqi].1;
                    let k_axes = &k_q.entries[kqi].1;
                    bqi += 1;
                    kqi += 1;
                    let hkap = qspec.hole_kap;
                    let Some(tbl) = hctx.ip_tables.get(&hkap) else { continue };
                    if tbl.is_zero() {
                        continue;
                    }
                    let eps_max = tbl.eps_max;
                    let nh = tbl.singles.len();
                    let n2 = tbl.pairs.len();
                    if let Some((poles, c_tilde)) = tbl.spectral_poles_and_c_tilde() {
                        let m = poles.len();
                        if m == 0 {
                            continue;
                        }
                        let m2 = 2 * m;
                        let mut p_src_offs: Vec<usize> = Vec::new();
                        k_col_map.clear();
                        let mut active_k_axes: Term3AxisItems = Vec::new();
                        for &(ka, ref k_col) in k_axes {
                            let k_orbs = &cs.virt_by_kap[&ka.kappa];
                            let nvr = k_orbs.len();
                            let need = nvr * nh;
                            if vr_buf.len() < need {
                                vr_buf.resize(need, 0.0);
                            }
                            if vr_nz.len() < nvr {
                                vr_nz.resize(nvr, false);
                            }
                            vr_touched.clear();
                            for k_leg in k_col.iter() {
                                let k_val = k_leg.weight * rk3[k_leg.index];
                                if k_val == 0.0 {
                                    continue;
                                }
                                let vr = k_leg.virt_radial;
                                let ck = k_orbs[vr];
                                if wk - canonical_e3p(qspec.p, qspec.q, ck) > eps_max {
                                    continue;
                                }
                                if !vr_nz[vr] {
                                    vr_nz[vr] = true;
                                    vr_touched.push(vr);
                                }
                                vr_buf[vr * nh + k_leg.hole_radial] += k_val;
                            }
                            if vr_touched.is_empty() {
                                continue;
                            }
                            let mut k_items = Vec::with_capacity(vr_touched.len());
                            for &vr in &vr_touched {
                                let ck = k_orbs[vr];
                                let e_k = wk - canonical_e3p(qspec.p, qspec.q, ck);
                                let base = vr * nh;
                                for h_rad in 0..nh {
                                    let kv = vr_buf[base + h_rad];
                                    if kv != 0.0 {
                                        let p_col = match k_col_map.get(&(ck, h_rad)) {
                                            Some(&c) => c,
                                            None => {
                                                let e_bits = e_k.to_bits();
                                                let src_off = match p_cache
                                                    .get(&(hkap, h_rad, e_bits))
                                                {
                                                    Some(&o) => o,
                                                    None => {
                                                        let o = p_cache_data.len();
                                                        p_cache_data.resize(o + m2, 0.0);
                                                        for nu in 0..m {
                                                            let ct = c_tilde[(nu, h_rad)];
                                                            let dr = e_k - poles[nu].re;
                                                            let di = -poles[nu].im;
                                                            let inv = 1.0 / (dr * dr + di * di);
                                                            p_cache_data[o + nu] =
                                                                (ct.re * dr + ct.im * di) * inv;
                                                            p_cache_data[o + m + nu] =
                                                                (ct.im * dr - ct.re * di) * inv;
                                                        }
                                                        p_cache.insert((hkap, h_rad, e_bits), o);
                                                        o
                                                    }
                                                };
                                                let c = p_src_offs.len();
                                                p_src_offs.push(src_off);
                                                k_col_map.insert((ck, h_rad), c);
                                                c
                                            }
                                        };
                                        k_items.push((ck, p_col, kv));
                                        vr_buf[base + h_rad] = 0.0;
                                    }
                                }
                                vr_nz[vr] = false;
                            }
                            if !k_items.is_empty() {
                                active_k_axes.push((ka, k_items));
                            }
                        }
                        if active_k_axes.is_empty() {
                            continue;
                        }
                        if !bra_cache.is_shared() {
                            let dst = prefetch_3.entry(hkap).or_default();
                            for &(ba, ref b_col) in b_axes {
                                let b_orbs = &cs.virt_by_kap[&ba.kappa];
                                for b_leg in b_col.iter() {
                                    if b_leg.hole_radial != 0 {
                                        continue;
                                    }
                                    let rb = b_orbs[b_leg.virt_radial];
                                    if wb - canonical_e3p(qspec.p, qspec.q, rb) <= eps_max {
                                        dst.push(bra.triples[b_leg.index].triple);
                                    }
                                }
                            }
                        }
                        spec_qspecs.push(ActiveSpectralQSpec {
                            qspec,
                            b_axes,
                            active_k_axes,
                            p_src_offs,
                            m,
                        });
                    } else {
                        let mut direct_r_cache: std::collections::HashMap<u64, Mat<f64>> =
                            std::collections::HashMap::new();
                        let mut active_k_axes: Term3DirectAxisItems = Vec::new();
                        for &(ka, ref k_col) in k_axes {
                            let k_orbs = &cs.virt_by_kap[&ka.kappa];
                            let nvr = k_orbs.len();
                            let need = nvr * nh;
                            if vr_buf.len() < need {
                                vr_buf.resize(need, 0.0);
                            }
                            if vr_nz.len() < nvr {
                                vr_nz.resize(nvr, false);
                            }
                            vr_touched.clear();
                            for k_leg in k_col.iter() {
                                let k_val = k_leg.weight * rk3[k_leg.index];
                                if k_val == 0.0 {
                                    continue;
                                }
                                let vr = k_leg.virt_radial;
                                let ck = k_orbs[vr];
                                if wk - canonical_e3p(qspec.p, qspec.q, ck) > eps_max {
                                    continue;
                                }
                                if !vr_nz[vr] {
                                    vr_nz[vr] = true;
                                    vr_touched.push(vr);
                                }
                                vr_buf[vr * nh + k_leg.hole_radial] += k_val;
                            }
                            if vr_touched.is_empty() {
                                continue;
                            }
                            let mut k_items = Vec::with_capacity(vr_touched.len());
                            for &vr in &vr_touched {
                                let r_vec = &vr_buf[vr * nh..(vr + 1) * nh];
                                let ck = k_orbs[vr];
                                let e_k = wk - canonical_e3p(qspec.p, qspec.q, ck);
                                let key = e_k.min(eps_max).to_bits();
                                if let std::collections::hash_map::Entry::Vacant(e) =
                                    direct_r_cache.entry(key)
                                {
                                    let (rm, _) = tbl
                                        .eval_right_resolvent(e_k)
                                        .map_err(anyhow::Error::msg)?;
                                    e.insert(rm);
                                }
                                let rm = &direct_r_cache[&key];
                                let mut rq = vec![0.0_f64; n2];
                                for (col, &rv) in r_vec.iter().enumerate() {
                                    if rv != 0.0 {
                                        for (r, dst) in rq.iter_mut().enumerate() {
                                            *dst += rv * rm[(r, col)];
                                        }
                                    }
                                }
                                k_items.push((ck, rq));
                                vr_buf[vr * nh..(vr + 1) * nh].fill(0.0);
                                vr_nz[vr] = false;
                            }
                            if !k_items.is_empty() {
                                active_k_axes.push((ka, k_items));
                            }
                        }
                        if !active_k_axes.is_empty() {
                            dir_qspecs.push(ActiveDirectQSpec { qspec, b_axes, active_k_axes });
                        }
                    }
                }
                if !bra_cache.is_shared() {
                    for (hkap, mut ids) in prefetch_3 {
                        ids.sort_unstable();
                        ids.dedup();
                        bra_cache.prefetch_l_tilde(hkap, &ids, true);
                    }
                }

                let mut p_buf: Vec<f64> = Vec::new();
                let mut l_buf: Vec<f64> = Vec::new();
                let mut g_buf: Vec<f64> = Vec::new();
                let mut b_tid_row = vec![u32::MAX; bra.triples_basis.len()];
                let mut b_tid_touched: Vec<usize> = Vec::new();
                for aq in spec_qspecs {
                    let qspec = aq.qspec;
                    let hkap = qspec.hole_kap;
                    let tbl = &hctx.ip_tables[&hkap];
                    let jp = qspec.j_pq as f64;
                    let jh = j_from_kappa(hkap);
                    let geom = TripleGeom::Particle { j_pq: qspec.j_pq, hole_kap: hkap };
                    let eps_max = tbl.eps_max;
                    let m = aq.m;
                    let m2 = 2 * m;
                    let n_pcols = aq.p_src_offs.len();
                    l_buf.clear();
                    for &tid in &b_tid_touched {
                        b_tid_row[tid] = u32::MAX;
                    }
                    b_tid_touched.clear();
                    let shared_kap = match &bra_cache {
                        ActiveBraCache::Shared(sc) => sc.find_kap(hkap),
                        ActiveBraCache::Local(_) => None,
                    };
                    let mut active_b_axes: Term3AxisItems = Vec::new();
                    for &(ba, ref b_col) in aq.b_axes {
                        let jo = j_from_kappa(ba.kappa);
                        if !aq
                            .active_k_axes
                            .iter()
                            .any(|&(ka, _)| triangle(jo, j_from_kappa(ka.kappa), k))
                        {
                            continue;
                        }
                        let b_orbs = &cs.virt_by_kap[&ba.kappa];
                        let mut b_items = Vec::new();
                        for b_leg in b_col.iter() {
                            if b_leg.hole_radial != 0 {
                                continue;
                            }
                            let rb = b_orbs[b_leg.virt_radial];
                            if wb - canonical_e3p(qspec.p, qspec.q, rb) > eps_max {
                                continue;
                            }
                            let b_tid = bra.triples[b_leg.index].triple;
                            let mut b_row = b_tid_row[b_tid];
                            if b_row == u32::MAX {
                                b_row = match shared_kap {
                                    Some(kc) => match kc.get_conj_split(b_tid) {
                                        Some(s) => {
                                            let r = (l_buf.len() / m2) as u32;
                                            l_buf.extend_from_slice(s);
                                            r
                                        }
                                        None => u32::MAX - 1,
                                    },
                                    None => match bra_cache.get_l_tilde(b_tid, hkap, true) {
                                        Some(lt) => {
                                            let r = (l_buf.len() / m2) as u32;
                                            let off = l_buf.len();
                                            l_buf.resize(off + m2, 0.0);
                                            for nu in 0..m {
                                                l_buf[off + nu] = lt[nu].re;
                                                l_buf[off + m + nu] = -lt[nu].im;
                                            }
                                            r
                                        }
                                        None => u32::MAX - 1,
                                    },
                                };
                                b_tid_row[b_tid] = b_row;
                                b_tid_touched.push(b_tid);
                            }
                            if b_row < u32::MAX - 1 {
                                b_items.push((rb, b_row as usize, b_leg.weight));
                            }
                        }
                        if !b_items.is_empty() {
                            active_b_axes.push((ba, b_items));
                        }
                    }
                    let n_brows = l_buf.len() / m2;
                    if n_brows == 0 {
                        continue;
                    }
                    let g_len = n_brows * n_pcols;
                    if g_buf.len() < g_len {
                        g_buf.resize(g_len, 0.0);
                    }
                    p_buf.clear();
                    for &src_off in &aq.p_src_offs {
                        p_buf.extend_from_slice(&p_cache_data[src_off..src_off + m2]);
                    }
                    gemm(
                        MatMut::from_column_major_slice_mut(&mut g_buf[..g_len], n_brows, n_pcols),
                        Accum::Replace,
                        MatRef::from_column_major_slice(&l_buf, m2, n_brows).transpose(),
                        MatRef::from_column_major_slice(&p_buf, m2, n_pcols),
                        1.0,
                        Par::Seq,
                    );
                    for (ba, b_items) in &active_b_axes {
                        let jo = j_from_kappa(ba.kappa);
                        let po = 0.5 * f64::from(ba.j2_p);
                        for (ka, k_items) in &aq.active_k_axes {
                            let ji = j_from_kappa(ka.kappa);
                            if !triangle(jo, ji, k) {
                                continue;
                            }
                            let pi = 0.5 * f64::from(ka.j2_p);
                            let fac = *factor_cache.entry((geom, *ba, *ka)).or_insert_with(|| {
                                phase(jp + jo - po + jp + ji - pi)
                                    * lift(jo, ji, jp, po, pi, k)
                                    * lift(po, pi, jh, jb, jk, k)
                            });
                            if fac == 0.0 {
                                continue;
                            }
                            for &(ck, p_col, kv) in k_items {
                                let fk = fac * kv;
                                let g_col = &g_buf[p_col * n_brows..(p_col + 1) * n_brows];
                                for &(rb, b_row, bw) in b_items {
                                    gamma_z[(rb, ck)] += fk * bw * g_col[b_row];
                                }
                            }
                        }
                    }
                }

                for aq in dir_qspecs {
                    let qspec = aq.qspec;
                    let hkap = qspec.hole_kap;
                    let tbl = &hctx.ip_tables[&hkap];
                    let jp = qspec.j_pq as f64;
                    let jh = j_from_kappa(hkap);
                    let geom = TripleGeom::Particle { j_pq: qspec.j_pq, hole_kap: hkap };
                    let eps_max = tbl.eps_max;
                    for &(ba, ref b_col) in aq.b_axes {
                        let jo = j_from_kappa(ba.kappa);
                        let b_orbs = &cs.virt_by_kap[&ba.kappa];
                        let po = 0.5 * f64::from(ba.j2_p);
                        for &(ka, ref k_items) in &aq.active_k_axes {
                            let fac = *factor_cache.entry((geom, ba, ka)).or_insert_with(|| {
                                let ji = j_from_kappa(ka.kappa);
                                if !triangle(jo, ji, k) {
                                    return 0.0;
                                }
                                let pi = 0.5 * f64::from(ka.j2_p);
                                phase(jp + jo - po + jp + ji - pi)
                                    * lift(jo, ji, jp, po, pi, k)
                                    * lift(po, pi, jh, jb, jk, k)
                            });
                            if fac == 0.0 {
                                continue;
                            }
                            for b_leg in b_col.iter() {
                                if b_leg.hole_radial != 0 {
                                    continue;
                                }
                                let rb = b_orbs[b_leg.virt_radial];
                                let e_b = wb - canonical_e3p(qspec.p, qspec.q, rb);
                                if e_b > eps_max {
                                    continue;
                                }
                                let b_tid = bra.triples[b_leg.index].triple;
                                let fw = fac * b_leg.weight;
                                let Some(lq) = bra_cache.get_l_q_dir(b_tid, hkap, tbl, true)?
                                else {
                                    continue;
                                };
                                for (ck, rq) in k_items {
                                    let ov = lq.iter().zip(rq).map(|(&a, &b)| a * b).sum::<f64>();
                                    gamma_z[(rb, *ck)] += fw * ov;
                                }
                            }
                        }
                    }
                }
            }
        }

        Ok(Self {
            gamma_z,
            gamma_drive,
            hole_rho,
            hole_rho_2p,
            delta_omega,
            requires_hole_response,
            ip_tables_ptr,
            cbs_rem_ptr,
            inv_norm: 1.0,
            rank,
            op_parity,
            basis_key: hbar.key,
        })
    }

    /// Checked transition density `<L_bra || ... || R_ket>` between two `DeaRoot`s, normalized by
    /// `1 / sqrt(N_bra * N_ket)` when folded `4p2h` hole self-energy is active.
    pub fn between(
        bra: &DeaHamiltonian<'_>,
        ket: &DeaHamiltonian<'_>,
        rank: usize,
        bra_root: &DeaRoot,
        ket_root: &DeaRoot,
    ) -> Result<Self> {
        let norm_b = bra.folded_norm_sq(bra_root)?;
        let norm_k = ket.folded_norm_sq(ket_root)?;
        Self::between_with_norms(bra, ket, rank, bra_root, ket_root, norm_b, norm_k)
    }

    /// Checked transition density with precomputed `(1 + <L_Q|R_Q>)` folded norms for `bra_root`
    /// and `ket_root`.
    pub(crate) fn between_with_norms(
        bra: &DeaHamiltonian<'_>,
        ket: &DeaHamiltonian<'_>,
        rank: usize,
        bra_root: &DeaRoot,
        ket_root: &DeaRoot,
        norm_bra_sq: f64,
        norm_ket_sq: f64,
    ) -> Result<Self> {
        Self::between_with_bra_cache(
            bra,
            ket,
            rank,
            bra_root,
            ket_root,
            norm_bra_sq,
            norm_ket_sq,
            None,
        )
    }

    /// Checked transition density reusing an immutable precomputed `BraFoldedCache` for `bra_root`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn between_with_bra_cache(
        bra: &DeaHamiltonian<'_>,
        ket: &DeaHamiltonian<'_>,
        rank: usize,
        bra_root: &DeaRoot,
        ket_root: &DeaRoot,
        norm_bra_sq: f64,
        norm_ket_sq: f64,
        bra_cache: Option<&BraFoldedCache>,
    ) -> Result<Self> {
        let mut rho = Self::between_unnormalized_with_bra_cache(
            bra, ket, rank, bra_root, ket_root, bra_cache,
        )?;
        rho.inv_norm = 1.0 / (norm_bra_sq * norm_ket_sq).sqrt();
        Ok(rho)
    }

    /// Unnormalized checked transition density reusing an immutable `BraFoldedCache` for `bra_root`.
    pub(crate) fn between_unnormalized_with_bra_cache(
        bra: &DeaHamiltonian<'_>,
        ket: &DeaHamiltonian<'_>,
        rank: usize,
        bra_root: &DeaRoot,
        ket_root: &DeaRoot,
        bra_cache: Option<&BraFoldedCache>,
    ) -> Result<Self> {
        ensure!(bra_root.sector == (bra.j_tot, bra.parity), "DEA bra sector mismatch");
        ensure!(ket_root.sector == (ket.j_tot, ket.parity), "DEA ket sector mismatch");
        ensure!(bra_root.basis_key == bra.hbar.key, "DEA bra reference mismatch");
        ensure!(ket_root.basis_key == ket.hbar.key, "DEA ket reference mismatch");
        Self::from_vectors_with_omegas(
            bra,
            ket,
            rank,
            &bra_root.left,
            &ket_root.right,
            bra_root.hole_omega,
            ket_root.hole_omega,
            bra_cache,
        )
    }

    /// Evaluate `<L_bra || Obar^(rank) || R_ket>` against a pre-dressed one-body operator.
    pub fn expect(&self, op: &DressedDeaOperator) -> Result<f64> {
        ensure!(self.rank == op.rank, "DEA operator rank mismatch");
        ensure!(self.op_parity == op.parity, "DEA operator parity mismatch");
        ensure!(self.basis_key == op.basis_key, "DEA operator reference mismatch");
        if self.requires_hole_response {
            ensure!(
                op.ip_op.is_some()
                    && op.ip_tables_ptr == self.ip_tables_ptr
                    && (op.cbs_rem_ptr.is_none() || op.cbs_rem_ptr == self.cbs_rem_ptr),
                "DEA(4p2h) transition density requires a DressedDeaOperator built for the same IP hole self-energy context"
            );
        } else {
            ensure!(
                op.ip_op.is_none(),
                "fixed-core DEA transition density cannot use a DEA(4p2h) hole-response operator"
            );
        }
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
        if let Some(ip_op) = &op.ip_op {
            total += ip_op
                .contract_hole_rho(&self.hole_rho, self.delta_omega)
                .map_err(anyhow::Error::msg)?;
            if !self.hole_rho_2p.is_empty() {
                total +=
                    ip_op.contract_hole_rho_2p(&self.hole_rho_2p).map_err(anyhow::Error::msg)?;
            }
        }
        Ok(total * self.inv_norm)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum TripleSpec {
    Particle { p: usize, q: usize, j_pq: usize, hole: usize },
    Hole { shells: [usize; 3], j2: i32, mult: u32 },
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

#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct TripleParticleQSpec {
    p: usize,
    q: usize,
    j_pq: usize,
    hole_kap: i32,
}

#[derive(Clone, Copy)]
struct ParticleQLeg {
    index: usize,
    virt_radial: usize,
    hole_radial: usize,
    weight: f64,
}

type ParticleQAxisLegs = Vec<(TripleAxis, Arc<[ParticleQLeg]>)>;
type Term3AxisItems = Vec<(TripleAxis, Vec<(usize, usize, f64)>)>;
type Term3DirectAxisItems = Vec<(TripleAxis, Vec<(usize, Vec<f64>)>)>;
type Term3TrAxisItems = Vec<(TripleAxis, Vec<(usize, usize, usize, f64)>)>;

/// Cached sorted per-sector `3p1h` particle-active index grouped by spectator `(p, q, j_pq, hole_kap)`
/// for folded `Q-Q` (`4p2h`) active-`3p` spectator-`2h1p` overlaps.
pub(super) struct TripleParticleQIndex {
    entries: Vec<(TripleParticleQSpec, ParticleQAxisLegs)>,
}

pub(super) fn build_triple_particle_q_index(sector: &DeaHamiltonian<'_>) -> TripleParticleQIndex {
    let cs = sector.hbar.cs;
    let mut local = vec![0usize; cs.orbs.len()];
    for ids in cs.core_by_kap.values().chain(cs.virt_by_kap.values()) {
        for (pos, &id) in ids.iter().enumerate() {
            local[id] = pos;
        }
    }
    let mut flat: Vec<(TripleParticleQSpec, TripleAxis, ParticleQLeg)> =
        Vec::with_capacity(sector.triples.len() * 4);
    for (index, dt) in sector.triples.iter().enumerate() {
        let t = &sector.triples_basis[dt.triple];
        let hole_kap = cs.orbs[dt.i].kappa;
        let hole_radial = local[dt.i];
        for peel in &t.peel {
            let spec = TripleParticleQSpec { p: peel.p, q: peel.q, j_pq: peel.j, hole_kap };
            let axis = TripleAxis { kappa: cs.orbs[peel.spectator].kappa, j2_p: t.j2 };
            flat.push((
                spec,
                axis,
                ParticleQLeg {
                    index,
                    virt_radial: local[peel.spectator],
                    hole_radial,
                    weight: peel.weight,
                },
            ));
        }
    }
    flat.sort_unstable_by_key(|&(spec, axis, _)| (spec, axis));
    let mut entries = Vec::new();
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
            let col: Arc<[ParticleQLeg]> = flat[start..i].iter().map(|&(_, _, leg)| leg).collect();
            axes.push((axis, col));
        }
        entries.push((spec, axes));
    }
    TripleParticleQIndex { entries }
}

/// Cached sorted per-sector `3p1h` spectator index used by `DeaTransitionDensity`.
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
        push(TripleSpec::Hole { shells: t.shells, j2: t.j2, mult: t.mult }, dt.i, 1.0);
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

// ===========================================================================
// Closed-shell X^{2+} core-field polarization response for DEA-EOM-CCSD
// ===========================================================================

/// Batch result `(rank1_moments, rank2_moments)` indexed as `out[op_idx][state_idx]`.
pub type DeaRelaxedMomentBatch = (Vec<Vec<f64>>, Vec<Vec<f64>>);

#[inline]
fn j2_of(j: f64) -> usize {
    (2.0 * j).round() as usize
}

#[inline]
fn f6_recouple(a: f64, b: f64, c: f64, j: f64, e: f64, f: f64) -> f64 {
    let w = wigner6j(a, b, e, c, j, f);
    if w == 0.0 {
        0.0
    } else {
        phase(a + b + c + j) * hat(e) * hat(f) * w
    }
}

#[inline]
fn oovv_norm(hbar: &RadialHBar<'_>, rank: usize, i: usize, j: usize, a: usize, b: usize) -> f64 {
    if rank <= hbar.cs.k_max {
        hbar.ladders.oovv(rank, i, j, a, b)
    } else {
        hbar.ladders.g(rank, i, j, a, b)
    }
}

#[inline]
fn oovv_unnorm(hbar: &RadialHBar<'_>, rank: usize, i: usize, j: usize, a: usize, b: usize) -> f64 {
    let v = oovv_norm(hbar, rank, i, j, a, b);
    if v == 0.0 {
        0.0
    } else {
        v / (pair_norm(i, j) * pair_norm(a, b))
    }
}

#[inline]
fn g_ov_vv_norm(hbar: &RadialHBar<'_>, rank: usize, i: usize, d: usize, a: usize, b: usize) -> f64 {
    debug_assert!(a <= b);
    if rank <= hbar.cs.k_max {
        hbar.mixed.g_ov_vv(rank, i, d, a, b)
    } else {
        hbar.ladders.g(rank, i, d, a, b)
    }
}

#[inline]
fn g_ov_vv_unnorm(
    hbar: &RadialHBar<'_>,
    rank: usize,
    i: usize,
    d: usize,
    a: usize,
    b: usize,
) -> f64 {
    if a <= b {
        let v = g_ov_vv_norm(hbar, rank, i, d, a, b);
        if v == 0.0 {
            0.0
        } else {
            v / pair_norm(a, b)
        }
    } else {
        let v = g_ov_vv_norm(hbar, rank, i, d, b, a);
        if v == 0.0 {
            0.0
        } else {
            -phase(hbar.cs.orbs[a].j + hbar.cs.orbs[b].j - rank as f64) * v / pair_norm(b, a)
        }
    }
}

#[inline]
fn g_hh_vo_norm(
    hbar: &RadialHBar<'_>,
    rank: usize,
    h0: usize,
    h1: usize,
    p: usize,
    h2: usize,
) -> f64 {
    debug_assert!(h0 <= h1);
    if rank <= hbar.cs.k_max {
        hbar.mixed.g_hh_vo(rank, h0, h1, p, h2)
    } else {
        hbar.ladders.g(rank, h0, h1, p, h2)
    }
}

#[inline]
fn g_hh_vo_unnorm(
    hbar: &RadialHBar<'_>,
    rank: usize,
    h0: usize,
    h1: usize,
    p: usize,
    h2: usize,
) -> f64 {
    if h0 <= h1 {
        let v = g_hh_vo_norm(hbar, rank, h0, h1, p, h2);
        if v == 0.0 {
            0.0
        } else {
            v / pair_norm(h0, h1)
        }
    } else {
        let v = g_hh_vo_norm(hbar, rank, h1, h0, p, h2);
        if v == 0.0 {
            0.0
        } else {
            -phase(hbar.cs.orbs[h0].j + hbar.cs.orbs[h1].j - rank as f64) * v / pair_norm(h1, h0)
        }
    }
}

#[inline]
fn ph_contract_rank(
    cs: &CoulombSpace,
    q: usize,
    p: usize,
    q_orb: usize,
    e: usize,
    m: usize,
    mut g_fn: impl FnMut(usize) -> f64,
) -> f64 {
    let (jp, jq, je, jm) = (cs.orbs[p].j, cs.orbs[q_orb].j, cs.orbs[e].j, cs.orbs[m].j);
    let qf = q as f64;
    let (jp2, jq2, je2, jm2) = (j2_of(jp), j2_of(jq), j2_of(je), j2_of(jm));
    let j_lo = jm2.abs_diff(jp2).max(je2.abs_diff(jq2)) / 2;
    let j_hi = (jm2 + jp2).min(je2 + jq2) / 2;
    let mut acc = 0.0;
    for j_rank in j_lo..=j_hi {
        let gv = g_fn(j_rank);
        if gv == 0.0 {
            continue;
        }
        let w = wigner6j(jp, jq, qf, je, jm, j_rank as f64);
        if w != 0.0 {
            acc += ((2 * j_rank + 1) as f64) * phase(jp + jm + j_rank as f64) * w * gv;
        }
    }
    hat(qf) * acc
}

/// Compact closed-shell core-field solution `(X_1, X_2)` and `A_{12} X_2` for one operator and
/// shift frequency `omega`, retaining `< 1 MiB` even on heavy Yb bases so the closed-shell
/// `Sector` can be dropped before building per-transition tensor contractions.
pub struct DeaCoreFieldSolution {
    pub(crate) rank: usize,
    pub(crate) parity: u8,
    pub(crate) basis_key: u64,
    pub(crate) shift: f64,
    singles: Arc<[Single]>,
    doubles: Arc<[Double]>,
    x: Vec<f64>,
    a12_x2: Vec<f64>,
}

/// Reusable closed-shell `X^{2+}` core-field linear-response solver for one tensor symmetry
/// `(rank, parity)`. Shares a single `Sector` and `ShiftedSubspace` across multiple one-body
/// operators (such as `m1_g`, `m1_mag_rad`, `m1_mag_bare`, `m1_point`) and shift frequencies.
pub struct DeaCoreFieldWorkspace<'a> {
    scalar_basis: Basis,
    sector: Sector<'a>,
    singles: Arc<[Single]>,
    doubles: Arc<[Double]>,
    subspace: solver::ShiftedSubspace,
    tol: f64,
    hole_ctx: Option<Arc<super::hamiltonian::DeaHoleContext>>,
}

impl<'a> DeaCoreFieldWorkspace<'a> {
    /// Build a reusable closed-shell core-field linear-response workspace for `(rank, parity)`.
    pub fn new(dea: &DeaHamiltonian<'a>, rank: usize, parity: u8, tol: f64) -> Result<Self> {
        ensure!(matches!(rank, 1 | 2), "DEA core-field response supports rank 1 or 2");
        ensure!(parity <= 1, "parity must be 0 (even) or 1 (odd)");
        ensure!(tol.is_finite() && tol > 0.0, "invalid DEA core-field tolerance");
        let tol = tol.clamp(1e-13, 1e-6);
        dea.hbar.ladders.prepare_virtual_matrices();
        let scalar_basis = Basis::new(dea.hbar.cs, 0, 0);
        let sector = Sector::build(dea.hbar.clone(), rank, parity);
        let singles: Arc<[Single]> = sector.basis.singles.as_slice().into();
        let doubles: Arc<[Double]> = sector.basis.doubles.as_slice().into();
        let n = sector.basis.diagonal.len().max(1);
        let max_basis = (256 * 1024 * 1024 / (n * std::mem::size_of::<f64>())).clamp(8, 32);
        let hole_ctx = dea.hole_context_arc();
        Ok(Self {
            scalar_basis,
            sector,
            singles,
            doubles,
            subspace: solver::ShiftedSubspace::new(max_basis),
            tol,
            hole_ctx,
        })
    }

    /// Evaluate the right-hand-side closed-shell CCSD core drive `Q_core Obar |0>` for `reduced`.
    pub fn core_drive(&self, reduced: &[f64]) -> Result<Vec<f64>> {
        let cs = self.sector.hbar.cs;
        let n = cs.orbs.len();
        let op_par = usize::from(self.sector.basis.parity);
        ensure!(
            reduced.len() == n * n
                && reduced.iter().enumerate().all(|(i, &v)| {
                    v.is_finite()
                        && (v == 0.0 || (cs.orbs[i / n].l + cs.orbs[i % n].l) % 2 == op_par)
                }),
            "invalid reduced operator for DEA core-field rank={}, parity={}",
            self.sector.basis.k,
            self.sector.basis.parity
        );
        let dressed = dipole::dressed(cs, self.sector.hbar.core, reduced);
        Ok(dipole::core_drive_with(
            &self.sector.hbar,
            &self.scalar_basis,
            &self.sector.basis,
            &dressed,
        ))
    }

    /// Solve `(A - shift I) X = -drive` reusing the shared Krylov subspace, returning the compact
    /// solution `(X, A_{12} X_2)`.
    pub fn solve_raw_shifted_from_drive(
        &mut self,
        drive: &[f64],
        shift: f64,
    ) -> Result<DeaCoreFieldSolution> {
        ensure!(shift.is_finite(), "non-finite DEA core-field response frequency");
        ensure!(drive.len() == self.sector.basis.diagonal.len(), "DEA core-field drive mismatch");
        let ns = self.sector.basis.singles.len();
        let (x, a12_x2) = if drive.is_empty() || drive.iter().all(|&v| v == 0.0) {
            (vec![0.0; drive.len()], vec![0.0; ns])
        } else {
            let rhs: Vec<f64> = drive.iter().map(|&v| -v).collect();
            let x = solver::linear_bounded_shifted_subspace(
                &self.sector.basis.diagonal,
                &rhs,
                shift,
                self.tol,
                32,
                |v| self.sector.apply(v),
                Some(&mut self.subspace),
            )?;
            let ax = self.sector.apply(&x);
            let residual = ax
                .iter()
                .zip(x.iter().zip(drive))
                .map(|(&av, (&xi, &d))| (av - shift * xi + d).abs())
                .fold(0.0_f64, f64::max);
            let scale = rhs.iter().map(|v| v.abs()).fold(1.0_f64, f64::max);
            ensure!(
                residual <= (20.0 * self.tol).max(2e-12) * scale,
                "DEA core-field response residual {residual:e} Ha at shift {shift:.6} Ha"
            );
            let a12_x2 = self.sector.apply_1_from_2(&x[ns..]);
            (x, a12_x2)
        };
        Ok(DeaCoreFieldSolution {
            rank: self.sector.basis.k,
            parity: self.sector.basis.parity,
            basis_key: self.sector.hbar.key,
            shift,
            singles: self.singles.clone(),
            doubles: self.doubles.clone(),
            x,
            a12_x2,
        })
    }

    /// Solve the static (`shift = 0`) closed-shell core-field response `A X = -Q_core Obar |0>`
    /// and precompute operator-only DEA relaxation intermediates reusable across all DEA states.
    pub fn solve_static(&mut self, reduced: &[f64]) -> Result<DeaCoreFieldResponse> {
        let drive = self.core_drive(reduced)?;
        self.solve_shifted_from_drive(&drive, 0.0)
    }

    /// Solve the frequency-shifted closed-shell core-field response `(A - shift I) X = -drive`
    /// and precompute operator-only DEA relaxation intermediates.
    pub fn solve_shifted_from_drive(
        &mut self,
        drive: &[f64],
        shift: f64,
    ) -> Result<DeaCoreFieldResponse> {
        let sol = self.solve_raw_shifted_from_drive(drive, shift)?;
        DeaCoreFieldResponse::from_hbar_solution(&self.sector.hbar, &sol, self.hole_ctx.clone())
    }
}

type D5bRow = (usize, usize, Vec<(usize, usize, f64)>);
type D5bBraBucketMap = FastMap<(usize, usize, usize), Vec<(usize, usize, i32, f64)>>;

struct D5bBlock {
    q1: usize,
    q2: usize,
    /// `(e, hi, [(d, b, w_db)])`
    rows: Vec<D5bRow>,
}

struct RingOpBlock {
    ko: usize,
    ki: usize,
    par_in: usize,
    bra_lut: FastMap<(usize, usize), usize>,
    ket_lut: FastMap<(usize, usize), usize>,
    mat: Mat<f64>,
}

struct PairExchangeBlock {
    j_de: usize,
    par_de: usize,
    j_pq: usize,
    par_pq: usize,
    bra_lut: FastMap<(usize, usize), usize>,
    ket_lut: FastMap<(usize, usize), usize>,
    mat: Mat<f64>,
}

type PqHiKey = (usize, usize, usize, usize);
type PqHiEntries = Vec<(usize, usize, f64)>;
type X2DoubleEntry = (usize, usize, usize, usize, usize, usize, f64);
type F1HoleGroup = (usize, f64, Vec<(i32, usize, usize)>);
type F2KapGroup = (usize, f64, Vec<f64>);

/// Precomputed operator-only closed-shell `X^{2+}` core-field relaxation response for one rank-`K`
/// operator at a fixed shift frequency `omega`.
///
/// Evaluates the exact connected core-amplitude derivative
/// `<L_bra || [Hbar, X(omega)] - omega X(omega) || R_ket>` across all 9 diagrams (25 connected
/// sub-topologies) in pure `DEA-EOM-CCSD`, and automatically switches to the exact
/// zero-double-counting folded `DEA(4p2h)` prescription (`D1..D9` minus analytically canceled
/// `D2, D4a, D8a`, plus folded `F1 + F2 + F3` normalized by `1 / sqrt(N_bra * N_ket)`) whenever
/// `IpHoleSelfEnergy` is attached to the sectors.
pub struct DeaCoreFieldResponse {
    rank: usize,
    parity: u8,
    basis_key: u64,
    shift: f64,
    hole_ctx: Option<Arc<super::hamiltonian::DeaHoleContext>>,
    x1_drive: Mat<f64>,
    drive_x2: Mat<f64>,
    z_vv_gx2: Mat<f64>,
    z_vv_x1: Mat<f64>,
    z_oo_gx2: Mat<f64>,
    z_oo_x1: Mat<f64>,
    z_ov_gx1: Mat<f64>,
    /// Nonzero `x2` entries `(a, b, jp, i, j, jh, xd)`.
    x2_doubles: Vec<X2DoubleEntry>,
    /// Key `(da, db, j_pq, hi)` -> `(m, jh, xd * wh)` for `D3b + D5c + D9-P3H2`.
    x2_by_pq_hi: FastMap<PqHiKey, PqHiEntries>,
    /// Key `(da, db, j_pq, hi)` -> `(c, jh, phase * sum_{di<=dj} xd * g_hh_vo)` for `D7b`.
    t_d7b_by_pq_hi: FastMap<PqHiKey, PqHiEntries>,
    d5b_blocks: Vec<D5bBlock>,
    ring_blocks: Vec<RingOpBlock>,
    pair_exchange_blocks: Vec<PairExchangeBlock>,
    ip_op_x1: Option<DressedIpOperator>,
}

impl DeaCoreFieldResponse {
    /// Materialize operator-only relaxation contractions from a compact [`DeaCoreFieldSolution`].
    pub fn from_solution(dea: &DeaHamiltonian<'_>, sol: &DeaCoreFieldSolution) -> Result<Self> {
        Self::from_hbar_solution(&dea.hbar, sol, dea.hole_context_arc())
    }

    fn from_hbar_solution(
        hbar: &RadialHBar<'_>,
        sol: &DeaCoreFieldSolution,
        hole_ctx: Option<Arc<super::hamiltonian::DeaHoleContext>>,
    ) -> Result<Self> {
        ensure!(sol.basis_key == hbar.key, "DEA core-field solution reference mismatch");
        let cs = hbar.cs;
        let n = cs.orbs.len();
        let rank = sol.rank;
        let parity = sol.parity;
        let kf = rank as f64;
        let hat_k = hat(kf);
        let x_par = usize::from(parity);
        let ns = sol.singles.len();
        let x1_slice = &sol.x[..ns];
        let x2_slice = &sol.x[ns..];

        let mut x1 = Mat::<f64>::zeros(n, n);
        let mut x1_drive = Mat::<f64>::zeros(n, n);
        let mut drive_x2 = Mat::<f64>::zeros(n, n);
        for (idx, s) in sol.singles.iter().enumerate() {
            let xv = x1_slice[idx];
            if xv != 0.0 {
                x1[(s.a, s.i)] = xv;
                x1_drive[(s.a, s.i)] = hat_k * xv;
            }
            let dv = sol.a12_x2[idx];
            if dv != 0.0 {
                drive_x2[(s.a, s.i)] = hat_k * dv;
            }
        }

        let mut x2_doubles: Vec<X2DoubleEntry> = Vec::new();
        for (d, &xd) in sol.doubles.iter().zip(x2_slice) {
            if xd != 0.0 {
                x2_doubles.push((d.a, d.b, d.jp, d.i, d.j, d.jh, xd));
            }
        }

        // 1. Effective 1-body matrices (`z_vv_gx2`, `z_oo_gx2`, `z_vv_x1`, `z_oo_x1`, `z_ov_gx1`).
        let mut z_vv_gx2 = Mat::<f64>::zeros(n, n);
        let mut z_oo_gx2 = Mat::<f64>::zeros(n, n);
        let mut x2_by_pq_hi: FastMap<PqHiKey, PqHiEntries> = FastMap::default();
        for &(da, db, jp, di, dj, jh, xd) in &x2_doubles {
            let jpf = jp as f64;
            let jhf = jh as f64;
            for (e, f, we) in pair_legs(cs, DeaPair { a: da, b: db }, jpf) {
                let (je, jf) = (cs.orbs[e].j, cs.orbs[f].j);
                for &c in &cs.virt_indices {
                    if (cs.orbs[e].l + cs.orbs[c].l) % 2 != x_par {
                        continue;
                    }
                    let jc = cs.orbs[c].j;
                    if !triangle(je, jc, kf) {
                        continue;
                    }
                    let gv = oovv_norm(hbar, jh, di, dj, c, f);
                    if gv == 0.0 {
                        continue;
                    }
                    let g_un = gv / pair_norm(c, f);
                    let ang = hat_k * lift(je, jc, jf, jpf, jhf, kf);
                    z_vv_gx2[(e, c)] -= xd * we * g_un * ang;
                }
            }
            for (hb, hn, wh) in pair_legs(cs, DeaPair { a: di, b: dj }, jhf) {
                x2_by_pq_hi.entry((da, db, jp, hb)).or_default().push((hn, jh, xd * wh));
                let (jhb, jn) = (cs.orbs[hb].j, cs.orbs[hn].j);
                for &hk in &cs.core_indices {
                    if (cs.orbs[hk].l + cs.orbs[hb].l) % 2 != x_par {
                        continue;
                    }
                    let jhk = cs.orbs[hk].j;
                    if !triangle(jhk, jhb, kf) {
                        continue;
                    }
                    let gv = oovv_norm(hbar, jp, hk, hn, da, db);
                    if gv == 0.0 {
                        continue;
                    }
                    let g_un = gv / pair_norm(hk, hn);
                    let ang = hat_k * lift(jhk, jhb, jn, jpf, jhf, kf);
                    z_oo_gx2[(hk, hb)] += xd * wh * g_un * ang;
                }
            }
        }

        let mut z_vv_x1 = Mat::<f64>::zeros(n, n);
        let mut z_oo_x1 = Mat::<f64>::zeros(n, n);
        let mut z_ov_gx1 = Mat::<f64>::zeros(n, n);
        // Collect nonzero x1 entries once to skip zero (e, m) pairs cleanly.
        let nz_x1: Vec<(usize, usize, f64)> = sol
            .singles
            .iter()
            .zip(x1_slice)
            .filter_map(|(s, &v)| (v != 0.0).then_some((s.a, s.i, v)))
            .collect();
        // D4b (`-hat(K) * x1[e, j] * f_ov[j, c]`) and D4a (`+hat(K) * f_ov[i, e] * x1[e, j]`).
        for &(e, m, xv) in &nz_x1 {
            let kap_m = cs.orbs[m].kappa;
            for &c in cs.virt_by_kap.get(&kap_m).into_iter().flatten() {
                let fv = hbar.f(m, c);
                if fv != 0.0 {
                    z_vv_x1[(e, c)] -= hat_k * xv * fv;
                }
            }
            let kap_e = cs.orbs[e].kappa;
            for &i in cs.core_by_kap.get(&kap_e).into_iter().flatten() {
                let fv = hbar.f(i, e);
                if fv != 0.0 {
                    z_oo_x1[(i, m)] += hat_k * fv * xv;
                }
            }
        }
        // D2b (`z_ov_gx1`), D6a (`z_vv_x1`), D8a (`z_oo_x1`).
        if !nz_x1.is_empty() {
            for &i in &cs.core_indices {
                let ji = cs.orbs[i].j;
                let li = cs.orbs[i].l;
                for &r in &cs.virt_indices {
                    if (li + cs.orbs[r].l) % 2 != x_par || !triangle(ji, cs.orbs[r].j, kf) {
                        continue;
                    }
                    let mut acc = 0.0;
                    for &(e, j, xv) in &nz_x1 {
                        acc += xv
                            * ph_contract_rank(cs, rank, i, r, e, j, |j_rank| {
                                oovv_unnorm(hbar, j_rank, j, i, e, r)
                            });
                    }
                    z_ov_gx1[(i, r)] = acc;
                }
            }
            for &d in &cs.virt_indices {
                let jd = cs.orbs[d].j;
                let ld = cs.orbs[d].l;
                for &c in &cs.virt_indices {
                    if (ld + cs.orbs[c].l) % 2 != x_par || !triangle(jd, cs.orbs[c].j, kf) {
                        continue;
                    }
                    let mut acc = 0.0;
                    for &(e, m, xv) in &nz_x1 {
                        acc += xv
                            * ph_contract_rank(cs, rank, d, c, e, m, |j_rank| {
                                g_ov_vv_unnorm(hbar, j_rank, m, d, e, c)
                            });
                    }
                    z_vv_x1[(d, c)] += acc;
                }
            }
            for &hk in &cs.core_indices {
                let jhk = cs.orbs[hk].j;
                let lhk = cs.orbs[hk].l;
                for &hb in &cs.core_indices {
                    if (lhk + cs.orbs[hb].l) % 2 != x_par || !triangle(jhk, cs.orbs[hb].j, kf) {
                        continue;
                    }
                    let mut acc = 0.0;
                    for &(e, m, xv) in &nz_x1 {
                        acc += xv
                            * ph_contract_rank(cs, rank, hk, hb, e, m, |j_rank| {
                                g_hh_vo_unnorm(hbar, j_rank, m, hk, e, hb)
                            });
                    }
                    z_oo_x1[(hk, hb)] += acc;
                }
            }
        }

        // 2. Pre-contract `D7b` hole pairs `(di <= dj)` into `t_d7b_by_pq_hi` via BLAS GEMM.
        let mut t_d7b_by_pq_hi: FastMap<PqHiKey, PqHiEntries> = FastMap::default();
        {
            type X2ByJpJh = BTreeMap<(usize, usize, usize), Vec<(usize, usize, usize, usize, f64)>>;
            let mut by_jp_jh: X2ByJpJh = BTreeMap::new();
            for &(da, db, jp, di, dj, jh, xd) in &x2_doubles {
                let par_hh = (cs.orbs[di].l + cs.orbs[dj].l) % 2;
                by_jp_jh.entry((jp, jh, par_hh)).or_default().push((da, db, di, dj, xd));
            }
            for ((jp, jh, par_hh), entries) in by_jp_jh {
                let jhf = jh as f64;
                let mut ab_list: Vec<(usize, usize)> =
                    entries.iter().map(|&(a, b, _, _, _)| (a, b)).collect();
                ab_list.sort_unstable();
                ab_list.dedup();
                let mut ij_list: Vec<(usize, usize)> =
                    entries.iter().map(|&(_, _, i, j, _)| (i, j)).collect();
                ij_list.sort_unstable();
                ij_list.dedup();
                let ab_idx: FastMap<(usize, usize), usize> =
                    ab_list.iter().enumerate().map(|(idx, &p)| (p, idx)).collect();
                let ij_idx: FastMap<(usize, usize), usize> =
                    ij_list.iter().enumerate().map(|(idx, &p)| (p, idx)).collect();
                let mut x_mat = Mat::<f64>::zeros(ab_list.len(), ij_list.len());
                for &(da, db, di, dj, xd) in &entries {
                    x_mat[(ab_idx[&(da, db)], ij_idx[&(di, dj)])] += xd;
                }
                for &hi in &cs.core_indices {
                    let ji = cs.orbs[hi].j;
                    let li = cs.orbs[hi].l;
                    let c_list: Vec<usize> = cs
                        .virt_indices
                        .iter()
                        .copied()
                        .filter(|&c| {
                            (cs.orbs[c].l + li) % 2 == par_hh && triangle(cs.orbs[c].j, ji, jhf)
                        })
                        .collect();
                    if c_list.is_empty() {
                        continue;
                    }
                    let g_mat = Mat::from_fn(ij_list.len(), c_list.len(), |r, col| {
                        let (di, dj) = ij_list[r];
                        let c = c_list[col];
                        let gv = g_hh_vo_norm(hbar, jh, di, dj, c, hi);
                        if gv == 0.0 {
                            0.0
                        } else {
                            phase(ji + cs.orbs[c].j - jhf) * gv
                        }
                    });
                    let prod = matmul(&x_mat, &g_mat);
                    for (r, &(da, db)) in ab_list.iter().enumerate() {
                        for (col, &c) in c_list.iter().enumerate() {
                            let val = prod[(r, col)];
                            if val.abs() > 1e-18 {
                                t_d7b_by_pq_hi
                                    .entry((da, db, jp, hi))
                                    .or_default()
                                    .push((c, jh, val));
                            }
                        }
                    }
                }
            }
        }

        // 3. Recouple `X_2` into ph-pairs `(q1, q2, par_q2)` ONCE, then build both `D5b` and
        //    the unified ph-ring operator `W_ring = D6c + D8b + D9-P2H2`, then drop `x2_ph`.
        let max_j2 = cs.orbs.iter().map(|o| j2_of(o.j)).max().unwrap_or(0);
        let k_ph_max = max_j2;
        // Pre-list ph basis `ph_basis[(k_ph, par)] = Vec<(virt, core)>`
        let mut ph_basis: BTreeMap<(usize, usize), Vec<(usize, usize)>> = BTreeMap::new();
        let mut ph_lut: BTreeMap<(usize, usize), FastMap<(usize, usize), usize>> = BTreeMap::new();
        for k_ph in 0..=k_ph_max {
            let kpf = k_ph as f64;
            for par_ph in 0..=1 {
                let mut list = Vec::new();
                for &v in &cs.virt_indices {
                    for &c in &cs.core_indices {
                        if (cs.orbs[v].l + cs.orbs[c].l) % 2 == par_ph
                            && triangle(cs.orbs[v].j, cs.orbs[c].j, kpf)
                        {
                            list.push((v, c));
                        }
                    }
                }
                let lut: FastMap<(usize, usize), usize> =
                    list.iter().enumerate().map(|(i, &p)| (p, i)).collect();
                ph_basis.insert((k_ph, par_ph), list);
                ph_lut.insert((k_ph, par_ph), lut);
            }
        }

        let mut x2_ph_mats: BTreeMap<(usize, usize, usize), Mat<f64>> = BTreeMap::new();
        for &(da, db, jp, di, dj, jh, xd) in &x2_doubles {
            let (jpf, jhf) = (jp as f64, jh as f64);
            let h_jp_jh = hat(jpf) * hat(jhf);
            for (e, f, we) in pair_legs(cs, DeaPair { a: da, b: db }, jpf) {
                let (je, jf) = (cs.orbs[e].j, cs.orbs[f].j);
                let (je2, jf2) = (j2_of(je), j2_of(jf));
                for (hi, hm, wh) in pair_legs(cs, DeaPair { a: di, b: dj }, jhf) {
                    let (ji, jm) = (cs.orbs[hi].j, cs.orbs[hm].j);
                    let (ji2, jm2) = (j2_of(ji), j2_of(jm));
                    let par1 = (cs.orbs[e].l + cs.orbs[hi].l) % 2;
                    let par2 = (cs.orbs[f].l + cs.orbs[hm].l) % 2;
                    debug_assert_eq!(par1 ^ par2, x_par);
                    let q1_lo = je2.abs_diff(ji2) / 2;
                    let q1_hi = (je2 + ji2) / 2;
                    let q2_lo = jf2.abs_diff(jm2) / 2;
                    let q2_hi = (jf2 + jm2) / 2;
                    let xd_w = xd * we * wh * h_jp_jh;
                    for q1 in q1_lo..=q1_hi {
                        let q1f = q1 as f64;
                        let r_idx = ph_lut[&(q1, par1)][&(e, hi)];
                        let n_rows = ph_basis[&(q1, par1)].len();
                        for q2 in q2_lo..=q2_hi {
                            let q2f = q2 as f64;
                            if !triangle(q1f, q2f, kf) {
                                continue;
                            }
                            let c9 = hat(q1f)
                                * hat(q2f)
                                * wigner9j(je, jf, jpf, ji, jm, jhf, q1f, q2f, kf);
                            if c9 == 0.0 {
                                continue;
                            }
                            let c_idx = ph_lut[&(q2, par2)][&(f, hm)];
                            let n_cols = ph_basis[&(q2, par2)].len();
                            let mat = x2_ph_mats
                                .entry((q1, q2, par2))
                                .or_insert_with(|| Mat::zeros(n_rows, n_cols));
                            mat[(r_idx, c_idx)] += xd_w * c9;
                        }
                    }
                }
            }
        }

        // 3a. `D5b` blocks via BLAS GEMM `X2_ph * W_ovvv_ph`.
        let mut d5b_blocks: Vec<D5bBlock> = Vec::new();
        for q2 in 0..=k_ph_max {
            let q2f = q2 as f64;
            for par2 in 0..=1 {
                let active_q1s: Vec<usize> = (q2.saturating_sub(rank)..=(q2 + rank).min(k_ph_max))
                    .filter(|&q1| x2_ph_mats.contains_key(&(q1, q2, par2)))
                    .collect();
                if active_q1s.is_empty() {
                    continue;
                }
                let fm_list = &ph_basis[&(q2, par2)];
                if fm_list.is_empty() {
                    continue;
                }
                let mut db_list: Vec<(usize, usize)> = Vec::new();
                for &d in &cs.virt_indices {
                    for &b in &cs.virt_indices {
                        if (cs.orbs[d].l + cs.orbs[b].l) % 2 == par2
                            && triangle(cs.orbs[d].j, cs.orbs[b].j, q2f)
                        {
                            db_list.push((d, b));
                        }
                    }
                }
                if db_list.is_empty() {
                    continue;
                }
                let w_ovvv_ph = Mat::from_fn(fm_list.len(), db_list.len(), |r, c| {
                    let (f, m) = fm_list[r];
                    let (d, b) = db_list[c];
                    ph_contract_rank(cs, q2, d, b, f, m, |j_rank| {
                        g_ov_vv_unnorm(hbar, j_rank, m, d, f, b)
                    })
                });
                let par1 = par2 ^ x_par;
                for q1 in active_q1s {
                    let x_mat = &x2_ph_mats[&(q1, q2, par2)];
                    let prod = matmul(x_mat, &w_ovvv_ph);
                    let ei_list = &ph_basis[&(q1, par1)];
                    let mut rows = Vec::new();
                    for (r, &(e, hi)) in ei_list.iter().enumerate() {
                        let mut db_entries = Vec::new();
                        for (c, &(d, b)) in db_list.iter().enumerate() {
                            let val = prod[(r, c)];
                            if val.abs() > 1e-18 {
                                db_entries.push((d, b, val));
                            }
                        }
                        if !db_entries.is_empty() {
                            rows.push((e, hi, db_entries));
                        }
                    }
                    if !rows.is_empty() {
                        d5b_blocks.push(D5bBlock { q1, q2, rows });
                    }
                }
            }
        }

        // 3b. Unified ph-ring operator `W_ring[(ko, ki, par_in)] = D6c + D8b + D9-P2H2`.
        let mut ring_blocks: Vec<RingOpBlock> = Vec::new();
        for ki in 0..=k_ph_max {
            let kif = ki as f64;
            let hat_ki = hat(kif);
            for par_in in 0..=1 {
                let par_out = par_in ^ x_par;
                let ket_ph = &ph_basis[&(ki, par_in)];
                if ket_ph.is_empty() {
                    continue;
                }
                let ko_lo = ki.saturating_sub(rank);
                let ko_hi = (ki + rank).min(k_ph_max);
                // Precompute `G_oovv_ph` (`D9-P2H2`) ONCE for this `(ki, par_in)` if any `ko` has `x2_ph`.
                let any_d9 = (ko_lo..=ko_hi).any(|ko| x2_ph_mats.contains_key(&(ko, ki, par_in)));
                let g_oovv_ph = any_d9.then(|| {
                    Mat::from_fn(ket_ph.len(), ket_ph.len(), |r, col| {
                        let (f, n_orb) = ket_ph[r];
                        let (c, h_r) = ket_ph[col];
                        let (jf, jn) = (cs.orbs[f].j, cs.orbs[n_orb].j);
                        hat_k
                            * phase(jf - jn + kif)
                            * ph_contract_rank(cs, ki, n_orb, f, c, h_r, |j_rank| {
                                oovv_unnorm(hbar, j_rank, h_r, n_orb, c, f)
                            })
                            / hat_ki
                    })
                });

                // Precompute `U_d6c` grouped by `d` and `U_d8b` grouped by `hL` when `nz_x1` is non-empty.
                let mut u_d6c_by_d: Vec<(usize, Vec<usize>, Mat<f64>)> = Vec::new();
                let mut u_d8b_by_hl: Vec<(usize, Vec<usize>, Mat<f64>)> = Vec::new();
                if !nz_x1.is_empty() {
                    let mut ex_active: Vec<bool> = vec![false; n];
                    let mut hx_active: Vec<bool> = vec![false; n];
                    for &(e, m, _) in &nz_x1 {
                        ex_active[e] = true;
                        hx_active[m] = true;
                    }
                    for &d in &cs.virt_indices {
                        let jd = cs.orbs[d].j;
                        let ld = cs.orbs[d].l;
                        let ex_list: Vec<usize> = cs
                            .virt_indices
                            .iter()
                            .copied()
                            .filter(|&ex| {
                                ex_active[ex]
                                    && (ld + cs.orbs[ex].l) % 2 == par_in
                                    && triangle(jd, cs.orbs[ex].j, kif)
                            })
                            .collect();
                        if ex_list.is_empty() {
                            continue;
                        }
                        let u_mat = Mat::from_fn(ex_list.len(), ket_ph.len(), |r, col| {
                            let ex = ex_list[r];
                            let (c, h_r) = ket_ph[col];
                            ph_contract_rank(cs, ki, d, ex, c, h_r, |j_rank| {
                                g_ov_vv_unnorm(hbar, j_rank, h_r, d, c, ex)
                            })
                        });
                        if u_mat.norm_max() > 0.0 {
                            u_d6c_by_d.push((d, ex_list, u_mat));
                        }
                    }
                    for &h_l in &cs.core_indices {
                        let jhl = cs.orbs[h_l].j;
                        let lhl = cs.orbs[h_l].l;
                        let hx_list: Vec<usize> = cs
                            .core_indices
                            .iter()
                            .copied()
                            .filter(|&hx| {
                                hx_active[hx]
                                    && (cs.orbs[hx].l + lhl) % 2 == par_in
                                    && triangle(cs.orbs[hx].j, jhl, kif)
                            })
                            .collect();
                        if hx_list.is_empty() {
                            continue;
                        }
                        let u_mat = Mat::from_fn(hx_list.len(), ket_ph.len(), |r, col| {
                            let hx = hx_list[r];
                            let (c, h_r) = ket_ph[col];
                            ph_contract_rank(cs, ki, hx, h_l, c, h_r, |j_rank| {
                                g_hh_vo_unnorm(hbar, j_rank, h_r, hx, c, h_l)
                            })
                        });
                        if u_mat.norm_max() > 0.0 {
                            u_d8b_by_hl.push((h_l, hx_list, u_mat));
                        }
                    }
                }

                for ko in ko_lo..=ko_hi {
                    let kof = ko as f64;
                    if !triangle(kof, kif, kf) {
                        continue;
                    }
                    let bra_ph = &ph_basis[&(ko, par_out)];
                    if bra_ph.is_empty() {
                        continue;
                    }
                    let b_lut = &ph_lut[&(ko, par_out)];
                    let mut mat = Mat::<f64>::zeros(bra_ph.len(), ket_ph.len());
                    // D9-P2H2
                    if let (Some(g_ph), Some(x_ph)) =
                        (g_oovv_ph.as_ref(), x2_ph_mats.get(&(ko, ki, par_in)))
                    {
                        mat += matmul(x_ph, g_ph);
                    }
                    let ph_kokik = phase(kof + kif + kf);
                    // D6c
                    for (d, ex_list, u_mat) in &u_d6c_by_d {
                        let d = *d;
                        let jd = cs.orbs[d].j;
                        let hl_rows: Vec<(usize, usize)> = cs
                            .core_indices
                            .iter()
                            .filter_map(|&h_l| b_lut.get(&(d, h_l)).map(|&row| (h_l, row)))
                            .collect();
                        if hl_rows.is_empty() {
                            continue;
                        }
                        let l_mat = Mat::from_fn(hl_rows.len(), ex_list.len(), |r, c| {
                            let h_l = hl_rows[r].0;
                            let ex = ex_list[c];
                            let xv = x1[(ex, h_l)];
                            if xv == 0.0 {
                                0.0
                            } else {
                                ph_kokik
                                    * xv
                                    * lift(jd, cs.orbs[ex].j, cs.orbs[h_l].j, kof, kf, kif)
                            }
                        });
                        if l_mat.norm_max() > 0.0 {
                            let prod = matmul(&l_mat, u_mat);
                            for (r, &(_, b_row)) in hl_rows.iter().enumerate() {
                                for col in 0..ket_ph.len() {
                                    mat[(b_row, col)] += prod[(r, col)];
                                }
                            }
                        }
                    }
                    // D8b
                    for (h_l, hx_list, u_mat) in &u_d8b_by_hl {
                        let h_l = *h_l;
                        let jhl = cs.orbs[h_l].j;
                        let e_rows: Vec<(usize, usize)> = cs
                            .virt_indices
                            .iter()
                            .filter_map(|&e| b_lut.get(&(e, h_l)).map(|&row| (e, row)))
                            .collect();
                        if e_rows.is_empty() {
                            continue;
                        }
                        let l_mat = Mat::from_fn(e_rows.len(), hx_list.len(), |r, c| {
                            let e = e_rows[r].0;
                            let hx = hx_list[c];
                            let xv = x1[(e, hx)];
                            if xv == 0.0 {
                                0.0
                            } else {
                                let je = cs.orbs[e].j;
                                let jhx = cs.orbs[hx].j;
                                let swaps = phase(je + jhl - kof + je + jhx - kf);
                                let h_fac = -phase(jhl - jhx + kif)
                                    * swaps
                                    * lift(jhl, jhx, je, kof, kf, kif);
                                ph_kokik * xv * h_fac
                            }
                        });
                        if l_mat.norm_max() > 0.0 {
                            let prod = matmul(&l_mat, u_mat);
                            for (r, &(_, b_row)) in e_rows.iter().enumerate() {
                                for col in 0..ket_ph.len() {
                                    mat[(b_row, col)] += prod[(r, col)];
                                }
                            }
                        }
                    }
                    if mat.norm_max() > 1e-18 {
                        ring_blocks.push(RingOpBlock {
                            ko,
                            ki,
                            par_in,
                            bra_lut: b_lut.clone(),
                            ket_lut: ph_lut[&(ki, par_in)].clone(),
                            mat,
                        });
                    }
                }
            }
        }
        drop(x2_ph_mats);

        // 4. Unified pair-exchange operator `M_pair = +D9-P3H1 - D6b` via BLAS GEMM.
        let mut pair_exchange_blocks: Vec<PairExchangeBlock> = Vec::new();
        {
            let max_pair_j =
                cs.virt_indices.iter().map(|&v| j2_of(cs.orbs[v].j)).max().unwrap_or(0);
            let mut vp_basis: BTreeMap<(usize, usize), Vec<(usize, usize)>> = BTreeMap::new();
            let mut vp_lut: BTreeMap<(usize, usize), FastMap<(usize, usize), usize>> =
                BTreeMap::new();
            for j_p in 0..=max_pair_j {
                let jpf = j_p as f64;
                for par_p in 0..=1 {
                    let mut list = Vec::new();
                    for (ia, &a) in cs.virt_indices.iter().enumerate() {
                        for &b in &cs.virt_indices[ia..] {
                            if (cs.orbs[a].l + cs.orbs[b].l) % 2 != par_p
                                || !triangle(cs.orbs[a].j, cs.orbs[b].j, jpf)
                                || (a == b && !j_p.is_multiple_of(2))
                            {
                                continue;
                            }
                            list.push((a, b));
                        }
                    }
                    let lut: FastMap<(usize, usize), usize> =
                        list.iter().enumerate().map(|(i, &p)| (p, i)).collect();
                    vp_basis.insert((j_p, par_p), list);
                    vp_lut.insert((j_p, par_p), lut);
                }
            }
            type X2PairMap =
                BTreeMap<(usize, usize, usize, usize), Vec<(usize, usize, usize, usize, f64)>>;
            let mut x2_by_jp_jh: X2PairMap = BTreeMap::new();
            for &(da, db, jp, di, dj, jh, xd) in &x2_doubles {
                let par_de = (cs.orbs[da].l + cs.orbs[db].l) % 2;
                let par_pq = (cs.orbs[di].l + cs.orbs[dj].l) % 2;
                x2_by_jp_jh.entry((jp, par_de, jh, par_pq)).or_default().push((da, db, di, dj, xd));
            }
            for j_pq in 0..=max_pair_j {
                let j_pq_f = j_pq as f64;
                for par_pq in 0..=1 {
                    let par_de = par_pq ^ x_par;
                    let ket_vp = &vp_basis[&(j_pq, par_pq)];
                    if ket_vp.is_empty() {
                        continue;
                    }
                    let jde_lo = j_pq.saturating_sub(rank);
                    let jde_hi = (j_pq + rank).min(max_pair_j);

                    // Precompute `G_ovvv[(hX, d), ket_vp]` ONCE for `(j_pq, par_pq)` if `nz_x1` non-empty.
                    let mut ov_pairs: Vec<(usize, usize)> = Vec::new();
                    let mut ov_lut: FastMap<(usize, usize), usize> = FastMap::default();
                    let g_ovvv = if !nz_x1.is_empty() {
                        for &hx in &cs.core_indices {
                            for &d in &cs.virt_indices {
                                if (cs.orbs[hx].l + cs.orbs[d].l) % 2 == par_pq
                                    && triangle(cs.orbs[hx].j, cs.orbs[d].j, j_pq_f)
                                {
                                    ov_lut.insert((hx, d), ov_pairs.len());
                                    ov_pairs.push((hx, d));
                                }
                            }
                        }
                        (!ov_pairs.is_empty()).then(|| {
                            Mat::from_fn(ov_pairs.len(), ket_vp.len(), |r, c| {
                                let (hx, d) = ov_pairs[r];
                                let (p, q) = ket_vp[c];
                                g_ov_vv_norm(hbar, j_pq, hx, d, p, q)
                            })
                        })
                    } else {
                        None
                    };

                    for j_de in jde_lo..=jde_hi {
                        let j_de_f = j_de as f64;
                        if !triangle(j_de_f, j_pq_f, kf) {
                            continue;
                        }
                        let bra_vp = &vp_basis[&(j_de, par_de)];
                        if bra_vp.is_empty() {
                            continue;
                        }
                        let mut mat = Mat::<f64>::zeros(bra_vp.len(), ket_vp.len());
                        // D9-P3H1 (+)
                        if let Some(entries) = x2_by_jp_jh.get(&(j_de, par_de, j_pq, par_pq)) {
                            let mut hh_list: Vec<(usize, usize)> =
                                entries.iter().map(|&(_, _, i, j, _)| (i, j)).collect();
                            hh_list.sort_unstable();
                            hh_list.dedup();
                            let hh_idx: FastMap<(usize, usize), usize> =
                                hh_list.iter().enumerate().map(|(i, &p)| (p, i)).collect();
                            let b_lut = &vp_lut[&(j_de, par_de)];
                            let mut x_mat = Mat::<f64>::zeros(bra_vp.len(), hh_list.len());
                            for &(da, db, di, dj, xd) in entries {
                                x_mat[(b_lut[&(da, db)], hh_idx[&(di, dj)])] += hat_k * xd;
                            }
                            let g_oovv = Mat::from_fn(hh_list.len(), ket_vp.len(), |r, c| {
                                let (di, dj) = hh_list[r];
                                let (p, q) = ket_vp[c];
                                oovv_norm(hbar, j_pq, di, dj, p, q)
                            });
                            mat += matmul(&x_mat, &g_oovv);
                        }
                        // D6b (-)
                        if let Some(g_ov) = g_ovvv.as_ref() {
                            let mut l_x1 = Mat::<f64>::zeros(bra_vp.len(), ov_pairs.len());
                            let mut any_l = false;
                            for (b_row, &(lp, lq)) in bra_vp.iter().enumerate() {
                                for (e, d, we) in pair_legs(cs, DeaPair { a: lp, b: lq }, j_de_f) {
                                    let (je, jd) = (cs.orbs[e].j, cs.orbs[d].j);
                                    for &hx in &cs.core_indices {
                                        let xv = x1_drive[(e, hx)];
                                        if xv == 0.0 {
                                            continue;
                                        }
                                        let Some(&col) = ov_lut.get(&(hx, d)) else {
                                            continue;
                                        };
                                        let lf_e = lift(je, cs.orbs[hx].j, jd, j_de_f, j_pq_f, kf);
                                        if lf_e != 0.0 {
                                            l_x1[(b_row, col)] += we * xv * lf_e;
                                            any_l = true;
                                        }
                                    }
                                }
                            }
                            if any_l {
                                mat -= matmul(&l_x1, g_ov);
                            }
                        }
                        if mat.norm_max() > 1e-18 {
                            pair_exchange_blocks.push(PairExchangeBlock {
                                j_de,
                                par_de,
                                j_pq,
                                par_pq,
                                bra_lut: vp_lut[&(j_de, par_de)].clone(),
                                ket_lut: vp_lut[&(j_pq, par_pq)].clone(),
                                mat,
                            });
                        }
                    }
                }
            }
        }

        // 5. Optional IP-space `X_1^{IP}` operator (`z = 0, drive = x1_drive`) for folded `4p2h` F3.
        let ip_op_x1 = match hole_ctx.as_deref().map(|c| &*c.ip_tables) {
            Some(tables) if tables.values().any(|t| !t.is_zero()) => {
                let zero_z = Mat::<f64>::zeros(n, n);
                Some(
                    DressedIpOperator::build(
                        cs,
                        hbar.core,
                        tables,
                        None,
                        rank,
                        parity,
                        &[],
                        &zero_z,
                        &x1_drive,
                    )
                    .map_err(anyhow::Error::msg)?,
                )
            }
            _ => None,
        };

        Ok(Self {
            rank,
            parity,
            basis_key: hbar.key,
            shift: sol.shift,
            hole_ctx,
            x1_drive,
            drive_x2,
            z_vv_gx2,
            z_vv_x1,
            z_oo_gx2,
            z_oo_x1,
            z_ov_gx1,
            x2_doubles,
            x2_by_pq_hi,
            t_d7b_by_pq_hi,
            d5b_blocks,
            ring_blocks,
            pair_exchange_blocks,
            ip_op_x1,
        })
    }

    /// Evaluate the normalized on-shell core-field relaxation contribution
    /// `<L_bra || [Hbar, X(omega)] - omega X(omega) || R_ket> / sqrt(N_bra * N_ket)` between two
    /// DEA eigenstates whose transition energy satisfies `E_bra - E_ket == omega`.
    pub fn relaxation_between(
        &self,
        bra: &DeaHamiltonian<'_>,
        ket: &DeaHamiltonian<'_>,
        bra_root: &DeaRoot,
        ket_root: &DeaRoot,
    ) -> Result<f64> {
        let norm_b = bra.folded_norm_sq(bra_root)?;
        let norm_k = ket.folded_norm_sq(ket_root)?;
        let raw =
            self.relaxation_unnormalized_with_bra_cache(bra, ket, bra_root, ket_root, None)?;
        Ok(raw / (norm_b * norm_k).sqrt())
    }

    /// Evaluate `(fixed, relaxed)` where `fixed = <L_bra || Obar || R_ket>` and
    /// `relaxed = fixed + relaxation_between(...)` for an on-shell transition `E_bra - E_ket == omega`.
    pub fn evaluate_between(
        &self,
        bra: &DeaHamiltonian<'_>,
        ket: &DeaHamiltonian<'_>,
        dressed: &DressedDeaOperator,
        bra_root: &DeaRoot,
        ket_root: &DeaRoot,
    ) -> Result<(f64, f64)> {
        ensure!(
            dressed.rank == self.rank,
            "DEA operator rank mismatch ({} vs response rank {})",
            dressed.rank,
            self.rank
        );
        ensure!(
            dressed.parity == self.parity,
            "DEA operator parity mismatch ({} vs response parity {})",
            dressed.parity,
            self.parity
        );
        let bra_cache = BraFoldedCache::build_for_root(bra, bra_root)?;
        let norm_b = bra.folded_norm_sq_with_bra_cache(bra_root, bra_cache.as_ref())?;
        let norm_k = if std::ptr::eq(bra, ket) && std::ptr::eq(bra_root, ket_root) {
            norm_b
        } else {
            ket.folded_norm_sq(ket_root)?
        };
        let fixed = DeaTransitionDensity::between_with_bra_cache(
            bra,
            ket,
            self.rank,
            bra_root,
            ket_root,
            norm_b,
            norm_k,
            bra_cache.as_ref(),
        )?
        .expect(dressed)?;
        let relax = self.relaxation_unnormalized_with_bra_cache(
            bra,
            ket,
            bra_root,
            ket_root,
            bra_cache.as_ref(),
        )? / (norm_b * norm_k).sqrt();
        Ok((fixed, fixed + relax))
    }

    /// Evaluate the unnormalized core-field relaxation contribution reusing an immutable
    /// [`BraFoldedCache`] when folded `4p2h` hole self-energy is active.
    pub(crate) fn relaxation_unnormalized_with_bra_cache(
        &self,
        bra: &DeaHamiltonian<'_>,
        ket: &DeaHamiltonian<'_>,
        bra_root: &DeaRoot,
        ket_root: &DeaRoot,
        shared_bra_cache: Option<&BraFoldedCache>,
    ) -> Result<f64> {
        ensure!(bra_root.sector == (bra.j_tot, bra.parity), "DEA bra sector mismatch");
        ensure!(ket_root.sector == (ket.j_tot, ket.parity), "DEA ket sector mismatch");
        ensure!(bra_root.basis_key == bra.hbar.key, "DEA bra reference mismatch");
        ensure!(ket_root.basis_key == ket.hbar.key, "DEA ket reference mismatch");
        ensure!(
            bra.hbar.key == self.basis_key && ket.hbar.key == self.basis_key,
            "DEA core-field response reference mismatch"
        );
        let op_parity = bra.parity ^ ket.parity;
        ensure!(op_parity == self.parity, "DEA core-field response parity mismatch");
        let on_shell = bra_root.energy - ket_root.energy;
        let shift_tol = 1e-7 * (1.0 + on_shell.abs() + self.shift.abs());
        ensure!(
            (on_shell - self.shift).abs() <= shift_tol,
            "DEA core-field response shift {:.6e} Ha does not match transition energy E_bra - E_ket = {:.6e} Ha",
            self.shift,
            on_shell
        );
        let active_hole_ctx = match (bra.hole_context(), ket.hole_context()) {
            (None, None) => None,
            (Some(hb), Some(hk)) => {
                ensure!(
                    hb.matches(hk),
                    "DEA bra and ket sectors have incompatible IP hole self-energy contexts"
                );
                Some(hb)
            }
            _ => anyhow::bail!("DEA bra and ket sectors disagree on IP hole self-energy state"),
        };
        match (active_hole_ctx, self.hole_ctx.as_deref()) {
            (None, None) => {}
            (Some(hctx), Some(rctx)) => ensure!(
                hctx.matches(rctx),
                "DEA(4p2h) core-field response was built for a different IP hole self-energy context"
            ),
            (Some(_), None) => anyhow::bail!(
                "DEA(4p2h) core-field response requires matching IP hole self-energy context during response construction"
            ),
            (None, Some(_)) => anyhow::bail!(
                "fixed-core DEA sectors cannot use a DEA(4p2h) core-field response"
            ),
        }
        let (jb, jk, kf) = (bra.j_tot as f64, ket.j_tot as f64, self.rank as f64);
        if !triangle(jb, jk, kf) {
            return Ok(0.0);
        }
        let hole_ctx = active_hole_ctx.filter(|hb| hb.ip_tables.values().any(|t| !t.is_zero()));
        let folded_4p2h = hole_ctx.is_some();
        if folded_4p2h {
            ensure!(
                self.ip_op_x1.is_some(),
                "DEA(4p2h) core-field response requires IP tables during response construction"
            );
        }

        let hbar = &bra.hbar;
        let cs = hbar.cs;
        let n = cs.orbs.len();
        let op_par = usize::from(self.parity);
        let (lb2, lb3) = bra_root.left.split_at(bra.pairs.len());
        let (rk2, rk3) = ket_root.right.split_at(ket.pairs.len());
        let has_lb2 = lb2.iter().any(|&v| v != 0.0);
        let has_lb3 = lb3.iter().any(|&v| v != 0.0);
        let has_rk2 = rk2.iter().any(|&v| v != 0.0);
        let has_rk3 = rk3.iter().any(|&v| v != 0.0);

        let mut bra_pair_lut = vec![usize::MAX; n * n];
        for (i, p) in bra.pairs.iter().enumerate() {
            bra_pair_lut[p.a * n + p.b] = i;
        }
        let mut ket_pair_lut = vec![usize::MAX; n * n];
        for (i, p) in ket.pairs.iter().enumerate() {
            ket_pair_lut[p.a * n + p.b] = i;
        }

        let mut total = 0.0_f64;

        // ---------------------------------------------------------------
        // Block 1: Effective 1-body contractions (`D1b`, `D2b`*, `D3a+D5a+D7a`,
        //          `D4a`*, `D4b`, `D6a`, `D8a`*, `D9-P1H2`, `D9-P2H1`).
        // ---------------------------------------------------------------
        // 1a. `2p <- 2p` (`D1b`: `z_vv_gx2`)
        if has_lb2 && has_rk2 && self.z_vv_gx2.norm_max() > 0.0 {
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
                        let zv = self.z_vv_gx2[(a, d)];
                        if zv != 0.0 {
                            total += lb_wb * rk_wk * lift(ja, cs.orbs[d].j, js, jb, jk, kf) * zv;
                        }
                    }
                }
            }
        }

        // 1b. `2p <- 3p1h` (`D2b`: `z_ov_gx1`, skipped when `folded_4p2h`)
        if !folded_4p2h && has_lb2 && has_rk3 && self.z_ov_gx1.norm_max() > 0.0 {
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
                    let zv = self.z_ov_gx1[(dt.i, r)];
                    if zv == 0.0 {
                        continue;
                    }
                    let bp_idx = bra_pair_lut[peel.p * n + peel.q];
                    if bp_idx == usize::MAX {
                        continue;
                    }
                    let lb = lb2[bp_idx];
                    if lb == 0.0 {
                        continue;
                    }
                    let jr = cs.orbs[r].j;
                    let coeff = phase(jb + jr + ji + jk)
                        * phase(jb - jk)
                        * phase(jr - ji)
                        * hat(jp)
                        * hat(jk)
                        * wigner6j(jb, jr, jp, ji, jk, kf);
                    total += lb * rk * peel.weight * coeff * zv;
                }
            }
        }

        // Reusable helper: contract `<L_3p1h || drive_vo || vec_2p>`
        let contract_3p1h_2p = |drive: &Mat<f64>, vec_2p: &[f64]| -> f64 {
            if !has_lb3 || vec_2p.iter().all(|&v| v == 0.0) || drive.norm_max() == 0.0 {
                return 0.0;
            }
            let mut acc = 0.0;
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
                    if peel.j != ket.j_tot {
                        continue;
                    }
                    let r = peel.spectator;
                    let dv = drive[(r, dt.i)];
                    if dv == 0.0 {
                        continue;
                    }
                    let kp_idx = ket_pair_lut[peel.p * n + peel.q];
                    if kp_idx == usize::MAX {
                        continue;
                    }
                    let rk = vec_2p[kp_idx];
                    if rk == 0.0 {
                        continue;
                    }
                    let jr = cs.orbs[r].j;
                    let coeff = phase(jk + jr + ji + jb)
                        * hat(jp)
                        * hat(jb)
                        * wigner6j(jk, jr, jp, ji, jb, kf);
                    acc += lb * rk * peel.weight * coeff * dv;
                }
            }
            acc
        };

        // 1c. `3p1h <- 2p` (`D3a + D5a + D7a`: `drive_x2`)
        total += contract_3p1h_2p(&self.drive_x2, rk2);

        // 1d. `3p1h <- 3p1h` particle (`z_vv_gx2 + z_vv_x1`) and hole (`z_oo_gx2 [+ z_oo_x1]`)
        //     via linear two-pointer merge on sorted `TripleSpecIndex` (O(nt)).
        if has_lb3 && has_rk3 {
            let mut z_vv_3p = self.z_vv_gx2.clone();
            z_vv_3p += &self.z_vv_x1;
            let mut z_oo_3p = self.z_oo_gx2.clone();
            if !folded_4p2h {
                z_oo_3p += &self.z_oo_x1;
            }
            let has_z_vv = z_vv_3p.norm_max() > 0.0;
            let has_z_oo = z_oo_3p.norm_max() > 0.0;
            if has_z_vv || has_z_oo {
                let b_list = &bra.triple_groups().entries;
                let k_list = &ket.triple_groups().entries;
                let mut factor_cache: FastMap<(TripleGeom, TripleAxis, TripleAxis), f64> =
                    FastMap::default();
                let mut vb_buf = Vec::<f64>::new();
                let mut vk_buf = Vec::<f64>::new();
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
                    let (geom, channels, is_part) = match spec {
                        TripleSpec::Particle { j_pq, hole, .. } => {
                            if !has_z_vv {
                                continue;
                            }
                            (
                                TripleGeom::Particle { j_pq, hole_kap: cs.orbs[hole].kappa },
                                &cs.virt_by_kap,
                                true,
                            )
                        }
                        TripleSpec::Hole { j2, .. } => {
                            if !has_z_oo {
                                continue;
                            }
                            (TripleGeom::Hole { j2_p: j2 }, &cs.core_by_kap, false)
                        }
                    };
                    let mut b_nz_axes: Vec<(TripleAxis, Vec<(usize, f64)>)> = Vec::new();
                    for &(ba, ref b_col) in b_axes {
                        let rows = &channels[&ba.kappa];
                        vb_buf.clear();
                        vb_buf.resize(rows.len(), 0.0);
                        let mut any = false;
                        for leg in b_col.iter() {
                            let v = leg.weight * lb3[leg.index];
                            if v != 0.0 {
                                vb_buf[leg.radial] += v;
                                any = true;
                            }
                        }
                        if any {
                            let nz: Vec<(usize, f64)> = rows
                                .iter()
                                .copied()
                                .zip(&vb_buf)
                                .filter_map(|(o, &v)| (v != 0.0).then_some((o, v)))
                                .collect();
                            b_nz_axes.push((ba, nz));
                        }
                    }
                    if b_nz_axes.is_empty() {
                        continue;
                    }
                    let mut k_nz_axes: Vec<(TripleAxis, Vec<(usize, f64)>)> = Vec::new();
                    for &(ka, ref k_col) in k_axes {
                        let cols = &channels[&ka.kappa];
                        vk_buf.clear();
                        vk_buf.resize(cols.len(), 0.0);
                        let mut any = false;
                        for leg in k_col.iter() {
                            let v = leg.weight * rk3[leg.index];
                            if v != 0.0 {
                                vk_buf[leg.radial] += v;
                                any = true;
                            }
                        }
                        if any {
                            let nz: Vec<(usize, f64)> = cols
                                .iter()
                                .copied()
                                .zip(&vk_buf)
                                .filter_map(|(o, &v)| (v != 0.0).then_some((o, v)))
                                .collect();
                            k_nz_axes.push((ka, nz));
                        }
                    }
                    if k_nz_axes.is_empty() {
                        continue;
                    }
                    for (ba, b_nz) in &b_nz_axes {
                        for (ka, k_nz) in &k_nz_axes {
                            let fac = *factor_cache.entry((geom, *ba, *ka)).or_insert_with(|| {
                                let (jo, ji) = (j_from_kappa(ba.kappa), j_from_kappa(ka.kappa));
                                if !triangle(jo, ji, kf) {
                                    return 0.0;
                                }
                                match geom {
                                    TripleGeom::Particle { j_pq, hole_kap } => {
                                        let jp = j_pq as f64;
                                        let jh = j_from_kappa(hole_kap);
                                        let (po, pi) =
                                            (0.5 * f64::from(ba.j2_p), 0.5 * f64::from(ka.j2_p));
                                        let swaps = phase(jp + jo - po + jp + ji - pi);
                                        swaps
                                            * lift(jo, ji, jp, po, pi, kf)
                                            * lift(po, pi, jh, jb, jk, kf)
                                    }
                                    TripleGeom::Hole { j2_p } => {
                                        let jp = 0.5 * f64::from(j2_p);
                                        let swaps = phase(jp + jo - jb + jp + ji - jk);
                                        -swaps * phase(jo - ji + kf) * lift(jo, ji, jp, jb, jk, kf)
                                    }
                                }
                            });
                            if fac == 0.0 {
                                continue;
                            }
                            let mut blk_sum = 0.0;
                            if is_part {
                                for &(rb, vb) in b_nz {
                                    for &(ck, vk) in k_nz {
                                        blk_sum += vb * vk * z_vv_3p[(rb, ck)];
                                    }
                                }
                            } else {
                                for &(rb, vb) in b_nz {
                                    for &(ck, vk) in k_nz {
                                        blk_sum += vb * vk * z_oo_3p[(ck, rb)];
                                    }
                                }
                            }
                            total += fac * blk_sum;
                        }
                    }
                }
            }
        }

        // ---------------------------------------------------------------
        // Block 2: `D1c` (`2p <- 2p` 2-body ladder with `X_2`)
        // ---------------------------------------------------------------
        if has_lb2 && has_rk2 && !self.x2_doubles.is_empty() {
            let mut g_hh_r2: FastMap<(usize, usize), f64> = FastMap::default();
            for (kp_idx, &kp) in ket.pairs.iter().enumerate() {
                let rk = rk2[kp_idx];
                if rk == 0.0 {
                    continue;
                }
                for (ii, &i) in cs.core_indices.iter().enumerate() {
                    for &j in &cs.core_indices[ii..] {
                        let gv = oovv_norm(hbar, ket.j_tot, i, j, kp.a, kp.b);
                        if gv != 0.0 {
                            *g_hh_r2.entry((i, j)).or_insert(0.0) += gv * rk;
                        }
                    }
                }
            }
            if !g_hh_r2.is_empty() {
                let hat_k = hat(kf);
                for &(da, db, jp, di, dj, jh, xd) in &self.x2_doubles {
                    if jp != bra.j_tot || jh != ket.j_tot {
                        continue;
                    }
                    let bp_idx = bra_pair_lut[da * n + db];
                    if bp_idx == usize::MAX || lb2[bp_idx] == 0.0 {
                        continue;
                    }
                    if let Some(&gh) = g_hh_r2.get(&(di, dj)) {
                        total += hat_k * lb2[bp_idx] * xd * gh;
                    }
                }
            }
        }

        // ---------------------------------------------------------------
        // Block 3: Factorized `2p <-> 3p1h` & `mr` terms
        //   - `D2a` (skipped when `folded_4p2h`)
        //   - `D4c + D6d`
        //   - `D3b + D5c + D9-P3H2`
        //   - `D7b`
        //   - `D5b`
        // ---------------------------------------------------------------
        // Shared `gr_mr_d2[m, r]` from `R_3p1h` (used for `D2a` with `+1` and `D9-P3H2` with `-1`).
        let mut gr_mr_d2 = Mat::<f64>::zeros(n, n);
        let mut any_gr_mr = false;
        if has_rk3 && ((!folded_4p2h && has_lb2) || (has_lb3 && !self.x2_by_pq_hi.is_empty())) {
            for (kt_idx, dt) in ket.triples.iter().enumerate() {
                let rk = rk3[kt_idx];
                if rk == 0.0 {
                    continue;
                }
                let t = &ket.triples_basis[dt.triple];
                let jp = 0.5 * f64::from(t.j2);
                let ji = cs.orbs[dt.i].j;
                for peel in &t.peel {
                    let r = peel.spectator;
                    let jr = cs.orbs[r].j;
                    let j_pq_f = peel.j as f64;
                    let par_pqi = (cs.orbs[peel.p].l + cs.orbs[peel.q].l + cs.orbs[dt.i].l) % 2;
                    for &m in &cs.core_indices {
                        if cs.orbs[m].l % 2 != par_pqi {
                            continue;
                        }
                        let jm = cs.orbs[m].j;
                        if !triangle(j_pq_f, ji, jm) || !triangle(jr, jm, jk) {
                            continue;
                        }
                        let gv = oovv_norm(hbar, peel.j, m, dt.i, peel.p, peel.q);
                        if gv == 0.0 {
                            continue;
                        }
                        let g_un = gv / pair_norm(m, dt.i);
                        let rec = recouple_pair_hole(j_pq_f, jr, jp, ji, jk, jm);
                        let ea_fac = phase(j_pq_f + ji - jm + 1.0) * hat(j_pq_f) / hat(jm);
                        let sw = phase(jr + jm - jk);
                        let val = rk * peel.weight * rec * ea_fac * sw * g_un;
                        if val != 0.0 {
                            gr_mr_d2[(m, r)] += val;
                            any_gr_mr = true;
                        }
                    }
                }
            }
        }

        // 3a. `D2a` (`L_2p * X_1 * gr_mr_d2`, skipped when `folded_4p2h`)
        if !folded_4p2h && has_lb2 && any_gr_mr && self.x1_drive.norm_max() > 0.0 {
            let mut l2_er = Mat::<f64>::zeros(n, n);
            for (bp_idx, &pb) in bra.pairs.iter().enumerate() {
                let lb = lb2[bp_idx];
                if lb == 0.0 {
                    continue;
                }
                for (e, r, w) in pair_legs(cs, pb, jb) {
                    l2_er[(e, r)] += lb * w;
                }
            }
            for &r in &cs.virt_indices {
                let jr = cs.orbs[r].j;
                for &m in &cs.core_indices {
                    let gmr = gr_mr_d2[(m, r)];
                    if gmr == 0.0 {
                        continue;
                    }
                    let jm = cs.orbs[m].j;
                    for &e in &cs.virt_indices {
                        let xv = self.x1_drive[(e, m)];
                        let lv = l2_er[(e, r)];
                        if xv == 0.0 || lv == 0.0 {
                            continue;
                        }
                        total += lv * gmr * lift(cs.orbs[e].j, jm, jr, jb, jk, kf) * xv;
                    }
                }
            }
        }

        // 3b. `D4c + D6d` (`L_3p1h | X_1 * (H_{2p, 3p1h} R_{3p1h})`)
        if has_lb3 && has_rk3 && self.x1_drive.norm_max() > 0.0 {
            let mut v2p = vec![0.0_f64; ket.pairs.len()];
            for (kt_idx, dt) in ket.triples.iter().enumerate() {
                let rk = rk3[kt_idx];
                if rk == 0.0 {
                    continue;
                }
                let t = &ket.triples_basis[dt.triple];
                let jp = 0.5 * f64::from(t.j2);
                let ji = cs.orbs[dt.i].j;
                for peel in &t.peel {
                    let r = peel.spectator;
                    let jr = cs.orbs[r].j;
                    let j_pq_f = peel.j as f64;
                    if peel.j == ket.j_tot && cs.orbs[r].kappa == cs.orbs[dt.i].kappa {
                        let fv = hbar.f(dt.i, r);
                        if fv != 0.0 {
                            let kp_idx = ket_pair_lut[peel.p * n + peel.q];
                            if kp_idx != usize::MAX {
                                let c1 = phase(jk + jr - jp) * hat(jp) / hat(jk);
                                v2p[kp_idx] += rk * peel.weight * c1 * fv;
                            }
                        }
                    }
                    let par_2p1h = (cs.orbs[peel.p].l + cs.orbs[peel.q].l + cs.orbs[dt.i].l) % 2;
                    for &x_orb in &cs.virt_indices {
                        if cs.orbs[x_orb].l % 2 != par_2p1h {
                            continue;
                        }
                        let jx = cs.orbs[x_orb].j;
                        if !triangle(j_pq_f, ji, jx) || !triangle(jr, jx, jk) {
                            continue;
                        }
                        let rec = recouple_pair_hole(j_pq_f, jr, jp, ji, jk, jx);
                        if rec.abs() < 1e-16 {
                            continue;
                        }
                        let (pa, pb, pair_w) = if r == x_orb {
                            if !ket.j_tot.is_multiple_of(2) {
                                continue;
                            }
                            (r, r, std::f64::consts::SQRT_2)
                        } else if r < x_orb {
                            (r, x_orb, 1.0)
                        } else {
                            (x_orb, r, -phase(jr + jx - jk))
                        };
                        let kp_idx = ket_pair_lut[pa * n + pb];
                        if kp_idx == usize::MAX {
                            continue;
                        }
                        let gv = g_ov_vv_norm(hbar, peel.j, dt.i, x_orb, peel.p, peel.q);
                        if gv != 0.0 {
                            let ea_v = -hat(j_pq_f) / hat(jx);
                            v2p[kp_idx] += rk * peel.weight * rec * ea_v * pair_w * gv;
                        }
                    }
                }
            }
            total += contract_3p1h_2p(&self.x1_drive, &v2p);
        }

        // 3c & 3d. Unified `D3b + D5c + D9-P3H2` and `D7b` via grouped `L_3p1h` peels.
        if has_lb3
            && ((has_rk2 || any_gr_mr)
                && (!self.x2_by_pq_hi.is_empty() || !self.t_d7b_by_pq_hi.is_empty()))
        {
            // Group `L_3p1h` peels by `(p, q, j_pq, hi)` -> `Vec<(r, jp2, lpw)>`.
            let mut l3_by_pqhi: FastMap<PqHiKey, Vec<(usize, i32, f64)>> = FastMap::default();
            for (bt_idx, dt) in bra.triples.iter().enumerate() {
                let lb = lb3[bt_idx];
                if lb == 0.0 {
                    continue;
                }
                let t = &bra.triples_basis[dt.triple];
                for peel in &t.peel {
                    let key = (peel.p, peel.q, peel.j, dt.i);
                    if self.x2_by_pq_hi.contains_key(&key) || self.t_d7b_by_pq_hi.contains_key(&key)
                    {
                        l3_by_pqhi.entry(key).or_default().push((
                            peel.spectator,
                            t.j2,
                            lb * peel.weight,
                        ));
                    }
                }
            }
            if !l3_by_pqhi.is_empty() {
                let we = phase(jb + kf - jk) * hat(jb);
                let mut ang_cache: FastMap<(usize, usize, usize, usize, usize, i32), f64> =
                    FastMap::default();
                let mut eval_mr_contraction = |table: &FastMap<PqHiKey, PqHiEntries>,
                                               mr_mat: &Mat<f64>|
                 -> f64 {
                    if table.is_empty() || mr_mat.norm_max() == 0.0 {
                        return 0.0;
                    }
                    let mut acc = 0.0;
                    for (&key, x_list) in table {
                        let Some(l_list) = l3_by_pqhi.get(&key) else {
                            continue;
                        };
                        let (_, _, j_pq, hi) = key;
                        let j_pq_f = j_pq as f64;
                        let ji = cs.orbs[hi].j;
                        let ji2 = j2_of(ji);
                        for &(m, jh, xw) in x_list {
                            let jm = cs.orbs[m].j;
                            let jm2 = j2_of(jm);
                            let jhf = jh as f64;
                            for &(r, jp2, lpw) in l_list {
                                let mv = mr_mat[(m, r)];
                                if mv == 0.0 {
                                    continue;
                                }
                                let jr = cs.orbs[r].j;
                                let jr2 = j2_of(jr);
                                let ang = *ang_cache
                                    .entry((j_pq, ji2, jm2, jh, jr2, jp2))
                                    .or_insert_with(|| {
                                        let jp = 0.5 * f64::from(jp2);
                                        let jy_lo = (2 * j_pq).abs_diff(ji2);
                                        let jy_hi = 2 * j_pq + ji2;
                                        let mut s = 0.0;
                                        for jy2 in (jy_lo..=jy_hi).step_by(2) {
                                            let jy = 0.5 * jy2 as f64;
                                            if !triangle(jy, jm, kf) || !triangle(jy, jr, jb) {
                                                continue;
                                            }
                                            let c1 = f6_recouple(j_pq_f, ji, jm, kf, jy, jhf);
                                            if c1 == 0.0 {
                                                continue;
                                            }
                                            let c2 = f6_recouple(jy, jm, jk, jb, kf, jr)
                                                * phase(jm + jr + jk)
                                                * hat(jk)
                                                / hat(jr);
                                            if c2 == 0.0 {
                                                continue;
                                            }
                                            let c3 = phase(jy + jr - jb)
                                                * recouple_pair_hole(j_pq_f, jr, jp, ji, jb, jy);
                                            s += c1 * c2 * c3;
                                        }
                                        s
                                    });
                                if ang != 0.0 {
                                    acc += we * xw * lpw * mv * ang;
                                }
                            }
                        }
                    }
                    acc
                };

                // Build `mr_mat = fr_mr + wr_mr - gr_mr_d2` (`D3b + D5c + D9-P3H2`).
                if !self.x2_by_pq_hi.is_empty() {
                    let mut mr_mat = Mat::<f64>::zeros(n, n);
                    if any_gr_mr {
                        for &r in &cs.virt_indices {
                            for &m in &cs.core_indices {
                                mr_mat[(m, r)] = -gr_mr_d2[(m, r)];
                            }
                        }
                    }
                    if has_rk2 {
                        for (kp_idx, &kp) in ket.pairs.iter().enumerate() {
                            let rk = rk2[kp_idx];
                            if rk == 0.0 {
                                continue;
                            }
                            for (c, r, w) in pair_legs(cs, kp, jk) {
                                for &m in
                                    cs.core_by_kap.get(&cs.orbs[c].kappa).into_iter().flatten()
                                {
                                    let fv = hbar.f(m, c);
                                    if fv != 0.0 {
                                        mr_mat[(m, r)] += rk * w * fv;
                                    }
                                }
                            }
                            for &m in &cs.core_indices {
                                for &r in &cs.virt_indices {
                                    let gv = g_ov_vv_norm(hbar, ket.j_tot, m, r, kp.a, kp.b);
                                    if gv != 0.0 {
                                        mr_mat[(m, r)] += rk * gv;
                                    }
                                }
                            }
                        }
                    }
                    total += eval_mr_contraction(&self.x2_by_pq_hi, &mr_mat);
                }

                // `D7b` via `t_d7b_by_pq_hi` and `r2_cr[c, r]`.
                if has_rk2 && !self.t_d7b_by_pq_hi.is_empty() {
                    let mut r2_cr = Mat::<f64>::zeros(n, n);
                    for (kp_idx, &kp) in ket.pairs.iter().enumerate() {
                        let rk = rk2[kp_idx];
                        if rk == 0.0 {
                            continue;
                        }
                        for (c, r, wc) in pair_legs(cs, kp, jk) {
                            r2_cr[(c, r)] += rk * wc;
                        }
                    }
                    total += eval_mr_contraction(&self.t_d7b_by_pq_hi, &r2_cr);
                }
            }
        }

        // 3e. `D5b` (`L_3p1h | W_ovvv | X_2 R_2p`)
        if has_lb3 && has_rk2 && !self.d5b_blocks.is_empty() {
            let mut r2_by_b: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
            for (kp_idx, &kp) in ket.pairs.iter().enumerate() {
                let rk = rk2[kp_idx];
                if rk == 0.0 {
                    continue;
                }
                for (b_orb, r_orb, wb) in pair_legs(cs, kp, jk) {
                    r2_by_b[b_orb].push((r_orb, rk * wb));
                }
            }
            // Index `L_3p1h` peels by `(e, hi, j_mid)` -> `Vec<(p, q, jp2, lpw)>`.
            let mut l3_by_ehi_jmid: D5bBraBucketMap = FastMap::default();
            for (bt_idx, dt) in bra.triples.iter().enumerate() {
                let lb = lb3[bt_idx];
                if lb == 0.0 {
                    continue;
                }
                let t = &bra.triples_basis[dt.triple];
                for peel in &t.peel {
                    l3_by_ehi_jmid.entry((peel.spectator, dt.i, peel.j)).or_default().push((
                        peel.p,
                        peel.q,
                        t.j2,
                        lb * peel.weight,
                    ));
                }
            }
            let mut ket_2p: FastMap<(usize, usize), f64> = FastMap::default();
            for blk in &self.d5b_blocks {
                let (q1f, q2f) = (blk.q1 as f64, blk.q2 as f64);
                let hat_q1 = hat(q1f);
                let jmid_lo = bra.j_tot.abs_diff(blk.q1).max(ket.j_tot.abs_diff(blk.q2));
                let jmid_hi = (bra.j_tot + blk.q1).min(ket.j_tot + blk.q2);
                for j_mid in jmid_lo..=jmid_hi {
                    let jmf = j_mid as f64;
                    let c_prod =
                        phase(jb + jk + kf) * hat(kf) * wigner6j(q1f, q2f, kf, jk, jb, jmf);
                    if c_prod == 0.0 {
                        continue;
                    }
                    for (e, hi, db_list) in &blk.rows {
                        let Some(l_list) = l3_by_ehi_jmid.get(&(*e, *hi, j_mid)) else {
                            continue;
                        };
                        let (je, ji) = (cs.orbs[*e].j, cs.orbs[*hi].j);
                        ket_2p.clear();
                        for &(d, b_orb, w_db) in db_list {
                            let r_list = &r2_by_b[b_orb];
                            if r_list.is_empty() {
                                continue;
                            }
                            let (jd, jb_o) = (cs.orbs[d].j, cs.orbs[b_orb].j);
                            for &(r_orb, rv) in r_list {
                                let jr = cs.orbs[r_orb].j;
                                if !triangle(jd, jr, jmf) {
                                    continue;
                                }
                                let (pa, pb, pw_m) = if d == r_orb {
                                    if !j_mid.is_multiple_of(2) {
                                        continue;
                                    }
                                    (d, d, std::f64::consts::SQRT_2)
                                } else if d < r_orb {
                                    (d, r_orb, 1.0)
                                } else {
                                    (r_orb, d, -phase(jd + jr - jmf))
                                };
                                let lf = lift(jd, jb_o, jr, jmf, jk, q2f);
                                if lf != 0.0 {
                                    *ket_2p.entry((pa, pb)).or_insert(0.0) += rv * pw_m * lf * w_db;
                                }
                            }
                        }
                        if ket_2p.is_empty() {
                            continue;
                        }
                        let mut acc = 0.0;
                        for &(p, q, jp2, lpw) in l_list {
                            let Some(&kv) = ket_2p.get(&(p, q)) else {
                                continue;
                            };
                            let jp = 0.5 * f64::from(jp2);
                            let coeff = phase(jmf + je + ji + jb)
                                * hat(jp)
                                * hat(jb)
                                * wigner6j(jmf, je, jp, ji, jb, q1f);
                            acc += lpw * kv * coeff;
                        }
                        total += c_prod * hat_q1 * acc;
                    }
                }
            }
        }

        // ---------------------------------------------------------------
        // Block 4: Unified ph-ring operator (`D6c + D8b + D9-P2H2`)
        // ---------------------------------------------------------------
        if has_lb3 && has_rk3 && !self.ring_blocks.is_empty() {
            type SpecKey = (usize, usize, usize);
            type RingBucket = FastMap<SpecKey, Vec<(usize, usize, usize, f64)>>;
            let build_ring_side = |sec: &DeaHamiltonian<'_>, vec3: &[f64]| -> RingBucket {
                let jf = sec.j_tot as f64;
                let mut map: RingBucket = FastMap::default();
                for (idx, dt) in sec.triples.iter().enumerate() {
                    let v3 = vec3[idx];
                    if v3 == 0.0 {
                        continue;
                    }
                    let t = &sec.triples_basis[dt.triple];
                    let jp = 0.5 * f64::from(t.j2);
                    let ji = cs.orbs[dt.i].j;
                    let ji2 = j2_of(ji);
                    for peel in &t.peel {
                        let r = peel.spectator;
                        let jr = cs.orbs[r].j;
                        let jr2 = j2_of(jr);
                        let j_pq_f = peel.j as f64;
                        let k_lo = (jr2.abs_diff(ji2) / 2).max(peel.j.abs_diff(sec.j_tot));
                        let k_hi = ((jr2 + ji2) / 2).min(peel.j + sec.j_tot);
                        let v_pw = v3 * peel.weight;
                        for k_ph in k_lo..=k_hi {
                            let kpf = k_ph as f64;
                            let rec = phase(j_pq_f + jr + ji + jf)
                                * hat(jp)
                                * hat(kpf)
                                * wigner6j(j_pq_f, jr, jp, ji, jf, kpf);
                            if rec.abs() > 1e-16 {
                                map.entry((peel.p, peel.q, peel.j)).or_default().push((
                                    r,
                                    dt.i,
                                    k_ph,
                                    v_pw * rec,
                                ));
                            }
                        }
                    }
                }
                map
            };
            let b_ring = build_ring_side(bra, lb3);
            let k_ring = build_ring_side(ket, rk3);
            let mut b_by_k: FastMap<usize, f64> = FastMap::default();
            let mut k_by_k: FastMap<usize, f64> = FastMap::default();
            for (&spec, b_items) in &b_ring {
                let Some(k_items) = k_ring.get(&spec) else {
                    continue;
                };
                let par_spec = (cs.orbs[spec.0].l + cs.orbs[spec.1].l) % 2;
                let par_in = par_spec ^ usize::from(ket.parity);
                debug_assert_eq!(par_spec ^ usize::from(bra.parity), par_in ^ op_par);
                let j_pq_f = spec.2 as f64;
                for blk in &self.ring_blocks {
                    if blk.par_in != par_in {
                        continue;
                    }
                    let (kof, kif) = (blk.ko as f64, blk.ki as f64);
                    let lf = lift(kof, kif, j_pq_f, jb, jk, kf);
                    if lf == 0.0 {
                        continue;
                    }
                    b_by_k.clear();
                    for &(e, h_l, ko, bw) in b_items {
                        if ko == blk.ko {
                            if let Some(&r_id) = blk.bra_lut.get(&(e, h_l)) {
                                *b_by_k.entry(r_id).or_insert(0.0) += bw;
                            }
                        }
                    }
                    if b_by_k.is_empty() {
                        continue;
                    }
                    k_by_k.clear();
                    for &(c, h_r, ki, kw) in k_items {
                        if ki == blk.ki {
                            if let Some(&c_id) = blk.ket_lut.get(&(c, h_r)) {
                                *k_by_k.entry(c_id).or_insert(0.0) += kw;
                            }
                        }
                    }
                    if k_by_k.is_empty() {
                        continue;
                    }
                    let b_collapsed: Vec<(usize, f64)> = b_by_k
                        .iter()
                        .map(|(&r_id, &bw)| (r_id, bw))
                        .filter(|&(_, s)| s != 0.0)
                        .collect();
                    let mut blk_sum = 0.0;
                    for (&c_id, &kw) in &k_by_k {
                        if kw == 0.0 {
                            continue;
                        }
                        for &(r_id, bw) in &b_collapsed {
                            blk_sum += bw * blk.mat[(r_id, c_id)] * kw;
                        }
                    }
                    let swaps = phase(j_pq_f + kof - jb + j_pq_f + kif - jk);
                    total += swaps * lf * blk_sum;
                }
            }
        }

        // ---------------------------------------------------------------
        // Block 5: Unified pair-exchange operator (`+D9-P3H1 - D6b`)
        // ---------------------------------------------------------------
        if has_lb3 && has_rk3 && !self.pair_exchange_blocks.is_empty() {
            type SpecRH = (usize, usize);
            type PairSideBucket =
                FastMap<SpecRH, FastMap<(usize, usize, i32), Vec<(usize, usize, f64)>>>;
            let build_pair_side = |sec: &DeaHamiltonian<'_>, vec3: &[f64]| -> PairSideBucket {
                let mut map: PairSideBucket = FastMap::default();
                for (idx, dt) in sec.triples.iter().enumerate() {
                    let v3 = vec3[idx];
                    if v3 == 0.0 {
                        continue;
                    }
                    let t = &sec.triples_basis[dt.triple];
                    for peel in &t.peel {
                        let par_pq = (cs.orbs[peel.p].l + cs.orbs[peel.q].l) % 2;
                        map.entry((peel.spectator, dt.i))
                            .or_default()
                            .entry((peel.j, par_pq, t.j2))
                            .or_default()
                            .push((peel.p, peel.q, v3 * peel.weight));
                    }
                }
                map
            };
            let b_pair = build_pair_side(bra, lb3);
            let k_pair = build_pair_side(ket, rk3);
            for (&(r_orb, hi), b_groups) in &b_pair {
                let Some(k_groups) = k_pair.get(&(r_orb, hi)) else {
                    continue;
                };
                let (jr, ji) = (cs.orbs[r_orb].j, cs.orbs[hi].j);
                for blk in &self.pair_exchange_blocks {
                    let (j_de_f, j_pq_f) = (blk.j_de as f64, blk.j_pq as f64);
                    for (&(j_de, par_de, jp_l2), b_list) in b_groups {
                        if j_de != blk.j_de || par_de != blk.par_de {
                            continue;
                        }
                        let jp_l = 0.5 * f64::from(jp_l2);
                        let b_rows: Vec<(usize, f64)> = b_list
                            .iter()
                            .filter_map(|&(lp, lq, w)| blk.bra_lut.get(&(lp, lq)).map(|&r| (r, w)))
                            .collect();
                        if b_rows.is_empty() {
                            continue;
                        }
                        for (&(j_pq, par_pq, jp_r2), k_list) in k_groups {
                            if j_pq != blk.j_pq || par_pq != blk.par_pq {
                                continue;
                            }
                            let jp_r = 0.5 * f64::from(jp_r2);
                            let lf_h = lift(jp_l, jp_r, ji, jb, jk, kf);
                            if lf_h == 0.0 {
                                continue;
                            }
                            let lf_p = lift(j_de_f, j_pq_f, jr, jp_l, jp_r, kf);
                            if lf_p == 0.0 {
                                continue;
                            }
                            let mut blk_sum = 0.0;
                            for &(p, q, kw) in k_list {
                                let Some(&c_id) = blk.ket_lut.get(&(p, q)) else {
                                    continue;
                                };
                                for &(r_id, bw) in &b_rows {
                                    blk_sum += bw * blk.mat[(r_id, c_id)] * kw;
                                }
                            }
                            total += lf_h * lf_p * blk_sum;
                        }
                    }
                }
            }
        }

        // ---------------------------------------------------------------
        // Block 6: Folded `DEA(4p2h)` zero-double-counting terms `F1 + F2 + F3`
        //   (exact cancellation of `D2`, `D4a`, `D8a` already applied above!)
        // ---------------------------------------------------------------
        if let Some(hctx) = hole_ctx {
            let wb = bra_root
                .hole_omega
                .or_else(|| bra.hole_omega())
                .ok_or_else(|| anyhow::anyhow!("missing DEA(4p2h) bra evaluation energy"))?;
            let wk = ket_root
                .hole_omega
                .or_else(|| ket.hole_omega())
                .ok_or_else(|| anyhow::anyhow!("missing DEA(4p2h) ket evaluation energy"))?;
            ensure!(
                wb.is_finite() && wk.is_finite(),
                "non-finite DEA(4p2h) evaluation energies ({wb}, {wk})"
            );
            ensure!(
                ((wb - wk) - self.shift).abs() <= shift_tol,
                "DEA(4p2h) core-field response requires hole_omega difference wb - wk = {:.6e} Ha matching shift {:.6e} Ha",
                wb - wk,
                self.shift
            );
            let q_indices = hctx.q_indices(hbar);
            let mut bra_cache = match shared_bra_cache {
                Some(pre) => ActiveBraCache::Shared(pre),
                None => {
                    ActiveBraCache::Local(Box::new(Bra2pQCache::new(bra, hctx, q_indices, lb2, wb)))
                }
            };

            // F1: `-<L_a | Sigma_tot(wb) | (0, P_{3p1h} X_1 R_b^{2p})>`
            if has_rk2 && self.x1_drive.norm_max() > 0.0 && !bra.triples.is_empty() {
                let mut v3 = vec![0.0_f64; bra.triples.len()];
                let mut any_v3 = false;
                for (bt_idx, dt) in bra.triples.iter().enumerate() {
                    let t = &bra.triples_basis[dt.triple];
                    let jp = 0.5 * f64::from(t.j2);
                    let ji = cs.orbs[dt.i].j;
                    let mut acc = 0.0;
                    for peel in &t.peel {
                        if peel.j != ket.j_tot {
                            continue;
                        }
                        let r = peel.spectator;
                        let dv = self.x1_drive[(r, dt.i)];
                        if dv == 0.0 {
                            continue;
                        }
                        let kp_idx = ket_pair_lut[peel.p * n + peel.q];
                        if kp_idx == usize::MAX {
                            continue;
                        }
                        let rk = rk2[kp_idx];
                        if rk == 0.0 {
                            continue;
                        }
                        let jr = cs.orbs[r].j;
                        let coeff = phase(jk + jr + ji + jb)
                            * hat(jp)
                            * hat(jb)
                            * wigner6j(jk, jr, jp, ji, jb, kf);
                        acc += rk * peel.weight * coeff * dv;
                    }
                    if acc != 0.0 {
                        v3[bt_idx] = acc;
                        any_v3 = true;
                    }
                }
                if any_v3 {
                    let mut req_by_kap: BTreeMap<i32, Vec<u64>> = BTreeMap::new();
                    let mut active_groups: Vec<F1HoleGroup> = Vec::new();
                    for group in bra.triple_hole_groups() {
                        if group.is_empty() {
                            continue;
                        }
                        if !group.iter().any(|&(idx, _)| v3[idx] != 0.0) {
                            continue;
                        }
                        let tid = bra.triples[group[0].0].triple;
                        let s = bra.triples_basis[tid].shells;
                        let e_3p = cs.orbs[s[0]].energy_au
                            + cs.orbs[s[1]].energy_au
                            + cs.orbs[s[2]].energy_au;
                        let eps_b = wb - e_3p;
                        let mut items = Vec::with_capacity(group.len());
                        for &(idx, _) in group {
                            let cid = bra.triples[idx].i;
                            let kap = cs.orbs[cid].kappa;
                            if let Some(tbl) = hctx.ip_tables.get(&kap) {
                                req_by_kap
                                    .entry(kap)
                                    .or_default()
                                    .push(eps_b.min(tbl.eps_max).to_bits());
                                items.push((kap, idx, cid));
                            }
                        }
                        if !items.is_empty() {
                            items.sort_unstable_by_key(|&(kap, _, _)| kap);
                            active_groups.push((tid, e_3p, items));
                        }
                    }
                    let mut sig_by_kap: HashMap<i32, HashMap<u64, HoleSigmaPair>> =
                        HashMap::with_capacity(req_by_kap.len());
                    let mut resolved = Vec::new();
                    for (kap, mut bits) in req_by_kap {
                        let tbl = &hctx.ip_tables[&kap];
                        bits.sort_unstable();
                        bits.dedup();
                        let hole_keys: Vec<(usize, i32)> =
                            tbl.singles.iter().map(|&cid| (cs.orbs[cid].n, kap)).collect();
                        resolved.clear();
                        hctx.batch_lookup_or_eval(
                            kap,
                            &hole_keys,
                            tbl,
                            &bits,
                            false,
                            &mut resolved,
                        )?;
                        let mut map = HashMap::with_capacity(resolved.len());
                        for (b, pair) in resolved.drain(..) {
                            map.insert(b, pair);
                        }
                        sig_by_kap.insert(kap, map);
                    }
                    for (tid, e_3p, items) in active_groups {
                        let eps_b = wb - e_3p;
                        let mut start = 0usize;
                        while start < items.len() {
                            let kap = items[start].0;
                            let mut end = start + 1;
                            while end < items.len() && items[end].0 == kap {
                                end += 1;
                            }
                            let list = &items[start..end];
                            start = end;
                            let tbl = &hctx.ip_tables[&kap];
                            let nh = tbl.singles.len();
                            let bits = eps_b.min(tbl.eps_max).to_bits();
                            let static_shift = hctx.triples_ref_omega.and_then(|w_ref| {
                                hctx.static_triples_shift(kap, tbl, w_ref - e_3p)
                            });
                            let static_shift = static_shift.as_deref();
                            // Piece 1a: `3p1h - 3p1h` of `-<L_a | Sigma_tot(wb) | (0, v3)>`
                            if has_lb3 {
                                match &sig_by_kap[&kap][&bits] {
                                    HoleSigmaPair::Scalar(val, _) => {
                                        let sig = *val + static_shift.map_or(0.0, |m| m[(0, 0)]);
                                        let c_t = tbl.singles[0];
                                        for &(_, ia, ca) in list {
                                            if ca != c_t || lb3[ia] == 0.0 {
                                                continue;
                                            }
                                            for &(_, ib, cb) in list {
                                                if cb == c_t && v3[ib] != 0.0 {
                                                    total -= lb3[ia] * sig * v3[ib];
                                                }
                                            }
                                        }
                                    }
                                    HoleSigmaPair::Dense { sig, .. } => {
                                        for &(_, ia, ca) in list {
                                            if lb3[ia] == 0.0 {
                                                continue;
                                            }
                                            let Some(ra) =
                                                tbl.singles.iter().position(|&id| id == ca)
                                            else {
                                                continue;
                                            };
                                            for &(_, ib, cb) in list {
                                                if v3[ib] == 0.0 {
                                                    continue;
                                                }
                                                let Some(cb_pos) =
                                                    tbl.singles.iter().position(|&id| id == cb)
                                                else {
                                                    continue;
                                                };
                                                let sv = sig[ra * nh + cb_pos]
                                                    + static_shift.map_or(0.0, |m| m[(ra, cb_pos)]);
                                                total -= lb3[ia] * sv * v3[ib];
                                            }
                                        }
                                    }
                                }
                            }
                            // Piece 1b: `2p - 3p1h` of `-<L_a^Q_2p | H_QP | v3>`
                            if has_lb2 && !tbl.is_zero() {
                                if let Some((_, c_tilde)) = tbl.spectral_poles_and_c_tilde() {
                                    if let Some(lt) = bra_cache.get_l_tilde(tid, kap, false) {
                                        for &(_, ib, cb) in list {
                                            let vb = v3[ib];
                                            if vb == 0.0 {
                                                continue;
                                            }
                                            let Some(h_rad) =
                                                tbl.singles.iter().position(|&id| id == cb)
                                            else {
                                                continue;
                                            };
                                            let mut dot_val = 0.0;
                                            for (nu, &lt_nu) in lt.iter().enumerate() {
                                                dot_val += (lt_nu * c_tilde[(nu, h_rad)]).re;
                                            }
                                            total -= dot_val * vb;
                                        }
                                    }
                                } else if let Some(lq) =
                                    bra_cache.get_l_q_dir(tid, kap, tbl, false)?
                                {
                                    let ct = tbl.eval_direct_c_transpose_vec(&lq);
                                    for &(_, ib, cb) in list {
                                        let vb = v3[ib];
                                        if vb == 0.0 {
                                            continue;
                                        }
                                        if let Some(h_rad) =
                                            tbl.singles.iter().position(|&id| id == cb)
                                        {
                                            total -= ct[h_rad] * vb;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // F2: `+<L_a^{3p1h} | X_1 | H_{2p, Q} G(wk) H_{QP} R_b^{3p1h}>`
            if has_lb3 && has_rk3 && self.x1_drive.norm_max() > 0.0 && !ket.pairs.is_empty() {
                let mut u2 = vec![0.0_f64; ket.pairs.len()];
                let mut by_kap_tid: BTreeMap<i32, Vec<F2KapGroup>> = BTreeMap::new();
                for group in ket.triple_hole_groups() {
                    if group.is_empty() || !group.iter().any(|&(idx, _)| rk3[idx] != 0.0) {
                        continue;
                    }
                    let tid = ket.triples[group[0].0].triple;
                    let s = ket.triples_basis[tid].shells;
                    let e_3p =
                        cs.orbs[s[0]].energy_au + cs.orbs[s[1]].energy_au + cs.orbs[s[2]].energy_au;
                    let ek = wk - e_3p;
                    let mut per_kap: BTreeMap<i32, Vec<f64>> = BTreeMap::new();
                    for &(idx, _) in group {
                        let rv = rk3[idx];
                        if rv == 0.0 {
                            continue;
                        }
                        let cid = ket.triples[idx].i;
                        let kap = cs.orbs[cid].kappa;
                        let Some(tbl) = hctx.ip_tables.get(&kap) else {
                            continue;
                        };
                        if tbl.is_zero() {
                            continue;
                        }
                        if let Some(h_rad) = tbl.singles.iter().position(|&id| id == cid) {
                            per_kap
                                .entry(kap)
                                .or_insert_with(|| vec![0.0_f64; tbl.singles.len()])[h_rad] += rv;
                        }
                    }
                    for (kap, r3_loc) in per_kap {
                        by_kap_tid.entry(kap).or_default().push((tid, ek, r3_loc));
                    }
                }
                for (kap, list) in by_kap_tid {
                    let tbl = &hctx.ip_tables[&kap];
                    let Some(q_idx_tbl) = q_indices.get(&kap) else {
                        continue;
                    };
                    if let (Some((poles, c_tilde)), true) =
                        (tbl.spectral_poles_and_c_tilde(), q_idx_tbl.spec_m() > 0)
                    {
                        let m = poles.len();
                        let mut v_rows: Vec<Vec<colmat::c64>> = Vec::with_capacity(list.len());
                        let mut eps_list: Vec<f64> = Vec::with_capacity(list.len());
                        for (_, ek, r3_loc) in &list {
                            let mut v_tilde = vec![colmat::c64::new(0.0, 0.0); m];
                            for (h_rad, &rv) in r3_loc.iter().enumerate() {
                                if rv != 0.0 {
                                    let rc = colmat::c64::new(rv, 0.0);
                                    for (nu, dst) in v_tilde.iter_mut().enumerate() {
                                        *dst += c_tilde[(nu, h_rad)] * rc;
                                    }
                                }
                            }
                            v_rows.push(v_tilde);
                            eps_list.push(*ek);
                        }
                        let v_refs: Vec<&[colmat::c64]> =
                            v_rows.iter().map(Vec::as_slice).collect();
                        if let Some(w_batch) =
                            tbl.eval_spectral_left_adjoint_m_batch(&v_refs, &eps_list)
                        {
                            let refs: Vec<(usize, &[f64])> = list
                                .iter()
                                .zip(&w_batch)
                                .map(|((tid, _, _), w_m)| (*tid, w_m.as_slice()))
                                .collect();
                            super::hole_coupling::apply_h2p_q_proj_forward(
                                hbar,
                                ket.j_tot,
                                &ket_pair_lut,
                                &ket.triples_basis,
                                kap,
                                q_idx_tbl,
                                &refs,
                                &mut u2,
                            );
                        }
                    } else {
                        for (tid, ek, r3_loc) in list {
                            let rq = tbl
                                .eval_direct_right_vec(&r3_loc, ek)
                                .map_err(anyhow::Error::msg)?;
                            super::hole_coupling::scatter_q_proj_to_2p(
                                hbar,
                                ket.j_tot,
                                &ket_pair_lut,
                                &ket.triples_basis[tid],
                                kap,
                                q_idx_tbl,
                                tbl,
                                &rq,
                                &mut u2,
                            );
                        }
                    }
                }
                total += contract_3p1h_2p(&self.x1_drive, &u2);
            }

            // F3: `+<L_a^Q | X_1^{IP} ((min(wb - E_3p, eps_max_b) - (wb - wk)) I - H_{1h}^{IP}) | R_b^{3p1h}>`
            if has_rk3 && (has_lb3 || has_lb2) && self.x1_drive.norm_max() > 0.0 {
                let ip_op_x1 = self.ip_op_x1.as_ref().expect("checked above");
                let b_list = &bra.triple_groups().entries;
                let k_list = &ket.triple_groups().entries;
                let mut hole_rho_f3: BTreeMap<(i32, i32), HashMap<u64, HoleRhoBlock>> =
                    BTreeMap::new();
                let mut hole_rho_2p_f3: BTreeMap<(i32, i32), HoleRho2pBlock> = BTreeMap::new();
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
                    let TripleSpec::Hole { shells: s, j2, .. } = spec else {
                        continue;
                    };
                    let e_3p =
                        cs.orbs[s[0]].energy_au + cs.orbs[s[1]].energy_au + cs.orbs[s[2]].energy_au;
                    let eb = wb - e_3p;
                    let eb_bits = eb.to_bits();
                    let jp = 0.5 * f64::from(j2);

                    let mut active_k: Vec<(i32, Vec<f64>)> = Vec::new();
                    for &(ka, ref k_col) in k_axes {
                        let k_len = cs.core_by_kap[&ka.kappa].len();
                        let mut vk = vec![0.0_f64; k_len];
                        let mut any = false;
                        for leg in k_col.iter() {
                            let v = leg.weight * rk3[leg.index];
                            if v != 0.0 {
                                vk[leg.radial] += v;
                                any = true;
                            }
                        }
                        if any {
                            active_k.push((ka.kappa, vk));
                        }
                    }
                    if active_k.is_empty() {
                        continue;
                    }

                    for &(ba, ref b_col) in b_axes {
                        let kap_b = ba.kappa;
                        let Some(tbl_b) = hctx.ip_tables.get(&kap_b) else {
                            continue;
                        };
                        if tbl_b.is_zero() {
                            continue;
                        }
                        let jo = j_from_kappa(kap_b);
                        let lb_orb = crate::dcb::bspline::l_from_kappa(kap_b);
                        let b_tid = bra.triples[b_col[0].index].triple;
                        let n1_b = tbl_b.singles.len();
                        let mut vb = vec![0.0_f64; n1_b];
                        let mut any_vb = false;
                        if has_lb3 {
                            for leg in b_col.iter() {
                                let v = leg.weight * lb3[leg.index];
                                if v != 0.0 {
                                    vb[leg.radial] += v;
                                    any_vb = true;
                                }
                            }
                        }
                        let shift_eff = eb.min(tbl_b.eps_max) - (wb - wk);
                        let is_spec_b = tbl_b.spectral_basis();

                        for (kap_k, vk) in &active_k {
                            let kap_k = *kap_k;
                            let ji = j_from_kappa(kap_k);
                            let lk_orb = crate::dcb::bspline::l_from_kappa(kap_k);
                            if (lb_orb + lk_orb) % 2 != op_par || !triangle(jo, ji, kf) {
                                continue;
                            }
                            let Some(tbl_k) = hctx.ip_tables.get(&kap_k) else {
                                continue;
                            };
                            let hole_lift =
                                phase(jp + jo - jb + jp + ji - jk) * lift(jo, ji, jp, jb, jk, kf);
                            if hole_lift == 0.0 {
                                continue;
                            }
                            let n1_k = tbl_k.singles.len();
                            let mut wk_eff = vec![0.0_f64; n1_k];
                            let mut any_wk = false;
                            for (r, dst) in wk_eff.iter_mut().enumerate() {
                                let mut val = shift_eff * vk[r];
                                let r_orb = tbl_k.singles[r];
                                for (c, &vc) in vk.iter().enumerate() {
                                    if vc != 0.0 {
                                        val += hbar.f(tbl_k.singles[c], r_orb) * vc;
                                    }
                                }
                                *dst = val;
                                if val != 0.0 {
                                    any_wk = true;
                                }
                            }
                            if !any_wk {
                                continue;
                            }
                            if any_vb {
                                let kap_map = hole_rho_f3.entry((kap_b, kap_k)).or_default();
                                if n1_b == 1 && n1_k == 1 {
                                    let w = hole_lift * vb[0] * wk_eff[0];
                                    if w != 0.0 {
                                        match kap_map.entry(eb_bits) {
                                            std::collections::hash_map::Entry::Occupied(mut e) => {
                                                match e.get_mut() {
                                                    HoleRhoBlock::Scalar(s) => *s += w,
                                                    HoleRhoBlock::Dense(m) => m[(0, 0)] += w,
                                                }
                                            }
                                            std::collections::hash_map::Entry::Vacant(e) => {
                                                e.insert(HoleRhoBlock::Scalar(w));
                                            }
                                        }
                                    }
                                } else {
                                    let entry = kap_map.entry(eb_bits).or_insert_with(|| {
                                        HoleRhoBlock::Dense(Mat::zeros(n1_b, n1_k))
                                    });
                                    if let HoleRhoBlock::Dense(mat) = entry {
                                        for (r, &vbr) in vb.iter().enumerate() {
                                            if vbr == 0.0 {
                                                continue;
                                            }
                                            let hv = hole_lift * vbr;
                                            for (c, &wkc) in wk_eff.iter().enumerate() {
                                                mat[(r, c)] += hv * wkc;
                                            }
                                        }
                                    }
                                }
                            }
                            if has_lb2 {
                                if let (Some((mb, _)), Some((mk, _))) =
                                    (is_spec_b, tbl_k.spectral_basis())
                                {
                                    if let Some(lt) = bra_cache.get_l_tilde(b_tid, kap_b, false) {
                                        let entry = hole_rho_2p_f3
                                            .entry((kap_b, kap_k))
                                            .or_insert_with(|| HoleRho2pBlock::Spectral {
                                                rho_qp: Mat::zeros(mb, n1_k),
                                                rho_qq: Mat::zeros(mb, mk),
                                            });
                                        if let HoleRho2pBlock::Spectral { rho_qp, .. } = entry {
                                            for (c, &wkc) in wk_eff.iter().enumerate() {
                                                if wkc != 0.0 {
                                                    let w = colmat::c64::new(hole_lift * wkc, 0.0);
                                                    for (nu, &lt_nu) in lt.iter().enumerate() {
                                                        rho_qp[(nu, c)] += lt_nu * w;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                } else if let Some(lq) =
                                    bra_cache.get_l_q_dir(b_tid, kap_b, tbl_b, false)?
                                {
                                    let entry =
                                        hole_rho_2p_f3.entry((kap_b, kap_k)).or_insert_with(|| {
                                            HoleRho2pBlock::Direct { terms: Vec::new() }
                                        });
                                    if let HoleRho2pBlock::Direct { terms } = entry {
                                        terms.push((
                                            hole_lift,
                                            lq.into_owned(),
                                            wk_eff.clone(),
                                            None,
                                        ));
                                    }
                                }
                            }
                        }
                    }
                }
                if !hole_rho_f3.is_empty() {
                    total += ip_op_x1
                        .contract_hole_rho(&hole_rho_f3, 0.0)
                        .map_err(anyhow::Error::msg)?;
                }
                if !hole_rho_2p_f3.is_empty() {
                    total += ip_op_x1
                        .contract_hole_rho_2p(&hole_rho_2p_f3)
                        .map_err(anyhow::Error::msg)?;
                }
            }
        }

        Ok(total)
    }
}

/// Evaluate exact core-relaxed diagonal reduced matrix elements (fixed-core `Obar` + closed-shell
/// `X^{2+}` core-field polarization response) for a batch of DEA states and even-parity rank-1 /
/// rank-2 operators, sharing one Krylov subspace per rank and one `BraFoldedCache` per state.
pub(super) fn dea_relaxed_moments_batch_with_tol(
    base: &DeaHamiltonian<'_>,
    states: &[(&DeaHamiltonian<'_>, &DeaRoot)],
    rank1_ops: &[&[f64]],
    rank2_ops: &[&[f64]],
    tol: f64,
) -> Result<DeaRelaxedMomentBatch> {
    let tol = tol.clamp(1e-13, 1e-6);
    let cs = base.hbar.cs;
    let n = cs.orbs.len();
    for &(st, root) in states {
        ensure!(st.hbar.key == base.hbar.key, "mismatched DEA Hamiltonian core reference");
        ensure!(root.sector == (st.j_tot, st.parity), "DEA root sector mismatch");
        ensure!(root.basis_key == st.hbar.key, "DEA root reference mismatch");
        match (base.hole_context(), st.hole_context()) {
            (None, None) => {}
            (Some(hb), Some(hs)) => ensure!(
                hb.matches(hs),
                "DEA batch states have incompatible IP hole self-energy contexts"
            ),
            _ => anyhow::bail!("DEA batch states disagree on IP hole self-energy state"),
        }
    }
    let validate_op = |rank: usize, reduced: &[f64]| -> Result<()> {
        ensure!(
            reduced.len() == n * n
                && reduced.iter().enumerate().all(|(i, &v)| {
                    v.is_finite()
                        && (v == 0.0 || (cs.orbs[i / n].l + cs.orbs[i % n].l).is_multiple_of(2))
                }),
            "invalid even-parity reduced operator for DEA rank {rank}"
        );
        Ok(())
    };
    for &op in rank1_ops {
        validate_op(1, op)?;
    }
    for &op in rank2_ops {
        validate_op(2, op)?;
    }

    let mut out1 = vec![vec![0.0; states.len()]; rank1_ops.len()];
    let mut out2 = vec![vec![0.0; states.len()]; rank2_ops.len()];
    if states.is_empty() || (rank1_ops.is_empty() && rank2_ops.is_empty()) {
        return Ok((out1, out2));
    }
    let need_k1 = !rank1_ops.is_empty() && states.iter().any(|(st, _)| st.j_tot >= 1);
    let need_k2 = !rank2_ops.is_empty() && states.iter().any(|(st, _)| st.j_tot >= 1);
    if !need_k1 && !need_k2 {
        return Ok((out1, out2));
    }

    // Build per-state `BraFoldedCache`, folded norms, and fixed-core transition densities ONCE.
    let mut caches: Vec<Option<BraFoldedCache>> = Vec::with_capacity(states.len());
    let mut norms: Vec<f64> = Vec::with_capacity(states.len());
    for &(st, root) in states {
        let cache = BraFoldedCache::build_for_root(st, root)?;
        let norm = st.folded_norm_sq_with_bra_cache(root, cache.as_ref())?;
        caches.push(cache);
        norms.push(norm);
    }

    let eval_rank = |rank: usize, ops: &[&[f64]], out: &mut [Vec<f64>]| -> Result<()> {
        let dressed_ops: Vec<DressedDeaOperator> =
            ops.iter().map(|&op| base.dress_operator(rank, 0, op)).collect::<Result<_>>()?;
        let rhos: Vec<Option<DeaTransitionDensity>> = states
            .iter()
            .enumerate()
            .map(|(si, &(st, root))| {
                if st.j_tot == 0 {
                    Ok(None)
                } else {
                    DeaTransitionDensity::between_with_bra_cache(
                        st,
                        st,
                        rank,
                        root,
                        root,
                        norms[si],
                        norms[si],
                        caches[si].as_ref(),
                    )
                    .map(Some)
                }
            })
            .collect::<Result<_>>()?;
        let mut ws = DeaCoreFieldWorkspace::new(base, rank, 0, tol)?;
        for (oi, (&op, dressed)) in ops.iter().zip(&dressed_ops).enumerate() {
            let resp = ws.solve_static(op)?;
            for (si, &(st, root)) in states.iter().enumerate() {
                if let Some(rho) = &rhos[si] {
                    let fixed = rho.expect(dressed)?;
                    let relax = resp.relaxation_unnormalized_with_bra_cache(
                        st,
                        st,
                        root,
                        root,
                        caches[si].as_ref(),
                    )? / norms[si];
                    out[oi][si] = fixed + relax;
                }
            }
        }
        Ok(())
    };

    if need_k1 {
        eval_rank(1, rank1_ops, &mut out1)?;
    }
    if need_k2 {
        eval_rank(2, rank2_ops, &mut out2)?;
    }
    Ok((out1, out2))
}

/// Evaluate diagonal fixed-core and core-relaxed reduced matrix elements for a single DEA root
/// reusing one `BraFoldedCache`, one `folded_norm_sq`, and one `DeaTransitionDensity` per tensor
/// rank, dropping all per-root caches before returning so multi-sector callers hold at most one
/// sector and one `BraFoldedCache` in RAM.
pub(super) fn dea_evaluate_relaxed_root_moments(
    sector: &DeaHamiltonian<'_>,
    root: &DeaRoot,
    rank1_fixed: &[&DressedDeaOperator],
    rank1_relaxed: &[(&DressedDeaOperator, &DeaCoreFieldResponse)],
    rank2_relaxed: &[(&DressedDeaOperator, &DeaCoreFieldResponse)],
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    ensure!(root.sector == (sector.j_tot, sector.parity), "DEA root sector mismatch");
    ensure!(root.basis_key == sector.hbar.key, "DEA root reference mismatch");
    for &op in rank1_fixed {
        ensure!(
            op.rank == 1 && op.parity == 0,
            "expected even-parity rank-1 DEA operator (got rank={}, parity={})",
            op.rank,
            op.parity
        );
    }
    for &(op, resp) in rank1_relaxed {
        ensure!(
            op.rank == 1 && op.parity == 0 && resp.rank == 1 && resp.parity == 0,
            "expected even-parity rank-1 DEA operator and core-field response (got op=({},{}), resp=({},{}))",
            op.rank,
            op.parity,
            resp.rank,
            resp.parity
        );
    }
    for &(op, resp) in rank2_relaxed {
        ensure!(
            op.rank == 2 && op.parity == 0 && resp.rank == 2 && resp.parity == 0,
            "expected even-parity rank-2 DEA operator and core-field response (got op=({},{}), resp=({},{}))",
            op.rank,
            op.parity,
            resp.rank,
            resp.parity
        );
    }
    let mut out1_fixed = vec![0.0; rank1_fixed.len()];
    let mut out1_relaxed = vec![0.0; rank1_relaxed.len()];
    let mut out2_relaxed = vec![0.0; rank2_relaxed.len()];
    if sector.j_tot == 0
        || (rank1_fixed.is_empty() && rank1_relaxed.is_empty() && rank2_relaxed.is_empty())
    {
        return Ok((out1_fixed, out1_relaxed, out2_relaxed));
    }
    let cache = BraFoldedCache::build_for_root(sector, root)?;
    let norm = sector.folded_norm_sq_with_bra_cache(root, cache.as_ref())?;
    if !rank1_fixed.is_empty() || !rank1_relaxed.is_empty() {
        let rho1 = DeaTransitionDensity::between_with_bra_cache(
            sector,
            sector,
            1,
            root,
            root,
            norm,
            norm,
            cache.as_ref(),
        )?;
        for (slot, &op) in out1_fixed.iter_mut().zip(rank1_fixed) {
            *slot = rho1.expect(op)?;
        }
        for (slot, &(op, resp)) in out1_relaxed.iter_mut().zip(rank1_relaxed) {
            let fixed = rho1.expect(op)?;
            let relax = resp.relaxation_unnormalized_with_bra_cache(
                sector,
                sector,
                root,
                root,
                cache.as_ref(),
            )? / norm;
            *slot = fixed + relax;
        }
    }
    if !rank2_relaxed.is_empty() {
        let rho2 = DeaTransitionDensity::between_with_bra_cache(
            sector,
            sector,
            2,
            root,
            root,
            norm,
            norm,
            cache.as_ref(),
        )?;
        for (slot, &(op, resp)) in out2_relaxed.iter_mut().zip(rank2_relaxed) {
            let fixed = rho2.expect(op)?;
            let relax = resp.relaxation_unnormalized_with_bra_cache(
                sector,
                sector,
                root,
                root,
                cache.as_ref(),
            )? / norm;
            *slot = fixed + relax;
        }
    }
    Ok((out1_fixed, out1_relaxed, out2_relaxed))
}
