//! Reduced fixed-amplitude one-body tensor matrix elements
//! `<Psi_f(J_f, pi_f) || Obar^(K) || Psi_i(J_i, pi_i)>`
//! between `DEA-EOM-CCSD` (`2p + 3p1h`) sectors on a common closed-shell `X^{2+}` CCSD reference.
//!
//! Supports E1 (`rank = 1, odd`), M1 & Lande `g_J` (`rank = 1, even`), and E2 (`rank = 2, even`).

use super::super::basis::Single;
use super::super::dipole;
use super::super::hbar::RadialHBar;
use super::super::tensor::{hat, lift, pair_norm, phase, triangle};
use super::hamiltonian::{DeaHamiltonian, DeaPair, DeaRoot, HoleSigmaPair};
use crate::angular::wigner6j;
use crate::dcb::all_order::CoulombSpace;
use crate::dcb::bspline::j_from_kappa;
use crate::dcb::ip_ccsd::operator::HoleRhoBlock;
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
    ensure!(
        ab.is_finite() && ba.is_finite(),
        "non-finite biorthogonal transition matrix elements (ab={ab}, ba={ba})"
    );
    let sign = if (j_a.abs_diff(j_b) & 1) == 0 { 1.0 } else { -1.0 };
    let strength = sign * ab * ba;
    if strength >= 0.0 {
        Ok(strength.sqrt())
    } else if -strength <= 1e-20 {
        Ok(0.0)
    } else {
        anyhow::bail!(
            "negative biorthogonal transition strength S = {strength:.6e} (J_a={j_a}, J_b={j_b}, ab={ab:.6e}, ba={ba:.6e})"
        )
    }
}

/// Similarity-transformed single-particle operator blocks `(z, drive)` precomputed once per
/// `(rank, parity, reduced)` on a shared closed-shell CCSD reference `RadialHBar`, with optional
/// projected `1h <-> 2h1p <-> 1h` hole-response blocks for folded `DEA-EOM-CCSD(4p2h)` sectors.
pub struct DressedDeaOperator {
    z: Mat<f64>,
    drive: Mat<f64>,
    ip_op: Option<crate::dcb::ip_ccsd::DressedIpOperator>,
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
        Ok(Self { z, drive, ip_op: None, rank, parity, basis_key: hbar.key })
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
        self.apply_inner(bra, ket, omega_bra, omega_ket, ket_right, false)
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
        self.apply_inner(bra, ket, omega_bra, omega_ket, bra_left, true)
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
            (Some(hb), Some(_)) => Some(hb),
            _ => anyhow::bail!("DEA bra and ket sectors disagree on IP hole self-energy state"),
        };
        let hole_omegas = if hole_ctx.is_some() {
            ensure!(
                self.ip_op.is_some(),
                "DEA(4p2h) operator apply requires a DressedDeaOperator built with hole response"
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

        let bra_p2_idx: HashMap<(usize, usize), usize> =
            bra.pairs.iter().enumerate().map(|(i, p)| ((p.a, p.b), i)).collect();
        let ket_p2_idx: HashMap<(usize, usize), usize> =
            ket.pairs.iter().enumerate().map(|(i, p)| ((p.a, p.b), i)).collect();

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
                let Some(&bp_idx) = bra_p2_idx.get(&(peel.p, peel.q)) else {
                    continue;
                };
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
        let mut holes_by_kap: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
        for &hc in &cs.core_indices {
            holes_by_kap.entry(cs.orbs[hc].kappa).or_default().push(hc);
        }
        let mut step3_ang: HashMap<(usize, usize, i32, usize, i32), f64> = HashMap::new();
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
                    let Some(&kp_idx) = ket_p2_idx.get(&(a, b)) else {
                        continue;
                    };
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
                            if let Some(&kp_idx) = ket_p2_idx.get(&(peel.p, peel.q)) {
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
                    for (&kap_h, h_list) in &holes_by_kap {
                        let oh0 = &cs.orbs[h_list[0]];
                        if oh0.l % 2 != par_2p1h {
                            continue;
                        }
                        let jh = oh0.j;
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
                            if let Some(&kp_idx) = ket_p2_idx.get(&(peel.p, peel.q)) {
                                let coeff = phase(jk + jr + ji + jb)
                                    * hat(jp)
                                    * hat(jb)
                                    * wigner6j(jk, jr, jp, ji, jb, k);
                                out2[kp_idx] += lb * peel.weight * coeff * dv;
                            }
                        }
                    }
                    let par_2p1h = (cs.orbs[peel.p].l + cs.orbs[peel.q].l + oi.l) % 2;
                    for (&kap_h, h_list) in &holes_by_kap {
                        let oh0 = &cs.orbs[h_list[0]];
                        if oh0.l % 2 != par_2p1h {
                            continue;
                        }
                        let jh = oh0.j;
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
                        let Some(&kp_idx) = ket_p2_idx.get(&(a, b)) else {
                            continue;
                        };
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
        let mut factor_cache: HashMap<(TripleGeom, TripleAxis, TripleAxis), f64> = HashMap::new();
        let mut vb_buf = Vec::<f64>::new();
        let mut vk_buf = Vec::<f64>::new();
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
                            let delta_ip = match (&self.ip_op, hole_omegas) {
                                (Some(ip_op), Some((wb, wk))) => Some(
                                    ip_op
                                        .eval_delta(
                                            ba.kappa,
                                            ka.kappa,
                                            b_dim,
                                            k_dim,
                                            wb - e_3p,
                                            wk - e_3p,
                                        )
                                        .map_err(anyhow::Error::msg)?,
                                ),
                                _ => None,
                            };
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
                                vb_buf.clear();
                                vb_buf.resize(b_dim, 0.0);
                                for (r, &rb) in b_orbs.iter().enumerate() {
                                    let mut acc = 0.0;
                                    for (c, &ck) in k_orbs.iter().enumerate() {
                                        let m_rc = hole_fac * self.z[(ck, rb)]
                                            + delta_ip
                                                .as_ref()
                                                .map_or(0.0, |d| hole_lift * d[(r, c)]);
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
                                vk_buf.clear();
                                vk_buf.resize(k_dim, 0.0);
                                for (r, &rb) in b_orbs.iter().enumerate() {
                                    let vb = vb_buf[r];
                                    if vb == 0.0 {
                                        continue;
                                    }
                                    for (c, &ck) in k_orbs.iter().enumerate() {
                                        let m_rc = hole_fac * self.z[(ck, rb)]
                                            + delta_ip
                                                .as_ref()
                                                .map_or(0.0, |d| hole_lift * d[(r, c)]);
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
                std::sync::RwLockReadGuard<'c, HashMap<u64, HoleSigmaPair>>,
                HashMap<u64, HoleSigmaPair>,
                usize,
            );
            let mut caches: HashMap<i32, SigmaCacheEntry<'_>> =
                HashMap::with_capacity(hctx.ip_tables.len());
            for (&hkap, tbl) in hctx.ip_tables.iter() {
                let hole_keys: Vec<(usize, i32)> =
                    tbl.singles.iter().map(|&cid| (cs.orbs[cid].n, hkap)).collect();
                let nh = tbl.singles.len();
                caches.insert(hkap, (tbl, hole_keys, hctx.read_cache(hkap)?, HashMap::new(), nh));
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

        Ok(out)
    }
}

/// Exact biorthogonal `DEA-EOM-CCSD` reduced transition one-particle density matrix
/// `(gamma_z, gamma_drive)` (plus folded `4p2h` hole-response density and norm factor when
/// `IpHoleSelfEnergy` is attached) for a directed pair `(L_bra, R_ket)` at tensor rank `K`.
pub struct DeaTransitionDensity {
    gamma_z: Mat<f64>,
    gamma_drive: Mat<f64>,
    hole_rho: BTreeMap<(i32, i32), HashMap<u64, HoleRhoBlock>>,
    delta_omega: f64,
    requires_hole_response: bool,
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
        )
    }

    fn from_vectors_with_omegas(
        bra: &DeaHamiltonian<'_>,
        ket: &DeaHamiltonian<'_>,
        rank: usize,
        bra_left: &[f64],
        ket_right: &[f64],
        omega_bra: Option<f64>,
        omega_ket: Option<f64>,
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
            (Some(hb), Some(_)) => Some(hb),
            _ => anyhow::bail!("DEA bra and ket sectors disagree on IP hole self-energy state"),
        };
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
        if !triangle(jb, jk, k) {
            return Ok(Self {
                gamma_z,
                gamma_drive,
                hole_rho,
                delta_omega,
                requires_hole_response,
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
        let mut step3_ang: HashMap<(usize, usize, i32, usize, i32), f64> = HashMap::new();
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
                for (&kap_h, h_list) in &holes_by_kap {
                    let oh0 = &cs.orbs[h_list[0]];
                    if oh0.l % 2 != par_2p1h {
                        continue;
                    }
                    let jh = oh0.j;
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
        //    For `TripleSpec::Particle`, contiguous runs of the same `kappa` in `(kappa, j2_p)`
        //    are grouped so `gamma_z[(rb, ck)]` is accumulated ONCE per `(rb, ck)` pair.
        let bra_groups = bra.triple_groups();
        let ket_groups = ket.triple_groups();
        let mut factor_cache: HashMap<(TripleGeom, TripleAxis, TripleAxis), f64> = HashMap::new();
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
                guard: std::sync::RwLockReadGuard<'a, HashMap<u64, HoleSigmaPair>>,
                nh: usize,
                nn: usize,
                local_idx: HashMap<u64, usize>,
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

            let mut local_caches: HashMap<i32, HoleSigmaLocal<'_>> =
                HashMap::with_capacity(hctx.ip_tables.len());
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
                        local_idx: HashMap::new(),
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

        Ok(Self {
            gamma_z,
            gamma_drive,
            hole_rho,
            delta_omega,
            requires_hole_response,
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
        ensure!(bra_root.sector == (bra.j_tot, bra.parity), "DEA bra sector mismatch");
        ensure!(ket_root.sector == (ket.j_tot, ket.parity), "DEA ket sector mismatch");
        ensure!(bra_root.basis_key == bra.hbar.key, "DEA bra reference mismatch");
        ensure!(ket_root.basis_key == ket.hbar.key, "DEA ket reference mismatch");
        let mut rho = Self::from_vectors_with_omegas(
            bra,
            ket,
            rank,
            &bra_root.left,
            &ket_root.right,
            bra_root.hole_omega,
            ket_root.hole_omega,
        )?;
        rho.inv_norm = 1.0 / (norm_bra_sq * norm_ket_sq).sqrt();
        Ok(rho)
    }

    /// Evaluate `<L_bra || Obar^(rank) || R_ket>` against a pre-dressed one-body operator.
    pub fn expect(&self, op: &DressedDeaOperator) -> Result<f64> {
        ensure!(self.rank == op.rank, "DEA operator rank mismatch");
        ensure!(self.op_parity == op.parity, "DEA operator parity mismatch");
        ensure!(self.basis_key == op.basis_key, "DEA operator reference mismatch");
        if self.requires_hole_response {
            ensure!(
                op.ip_op.is_some(),
                "DEA(4p2h) transition density requires a DressedDeaOperator built with hole response"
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
