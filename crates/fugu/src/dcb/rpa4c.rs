//! Four-component relativistic coupled `j`-subshell TDHF-RPA (direct + exchange)
//! for electric-dipole (`L = 1`) and electric-quadrupole (`L = 2`) external fields,
//! evaluated on the converged DKB Dirac-Fock spectrum (no-pair electron subspace).

mod gaunt;

use std::collections::BTreeMap;

use anyhow::{ensure, Result};
use colmat::{Col, Mat};

use crate::angular::{ck_j, wigner6j};
use crate::dcb::all_order::CoulombSpace;
use crate::dcb::bspline::{j_from_kappa, kappa_from_lj, l_from_kappa, DiracSpinor};
use crate::dcb::dirac_fock::DiracFockAtom;
use crate::par::*;

/// Radial upper and lower components `(P(r_q), Q(r_q))` on a Dirac-Fock quadrature grid.
pub type RadialSpinorVec = (Vec<f64>, Vec<f64>);

/// Frequency-even and frequency-odd dressed spinor pair `(d_+ |v>, d_- |v>)`.
pub type EvenOddSpinorVec = (RadialSpinorVec, RadialSpinorVec);

/// A single converged 4-component core RPA response amplitude `u_{a -> (l', j')}(r) = (u_P, u_Q)`
/// paired with its frequency-odd exchange partner `v_{a -> (l', j')}(r) = (v_P, v_Q)` satisfying
/// `(A - B) v = |w| u_+` (identically zero at `omega = 0`).
#[derive(Debug, Clone)]
pub struct Rpa4cChannel {
    pub core_idx: usize,
    pub lp: usize,
    pub jp: f64,
    pub kappa_p: i32,
    /// Upper component of frequency-even response `u_P(r_q)` on quadrature grid.
    pub u_p: Vec<f64>,
    /// Lower component of frequency-even response `u_Q(r_q)` on quadrature grid.
    pub u_q: Vec<f64>,
    /// Upper component of frequency-odd exchange response `v_P(r_q)` on quadrature grid.
    pub v_p: Vec<f64>,
    /// Lower component of frequency-odd exchange response `v_Q(r_q)` on quadrature grid.
    pub v_q: Vec<f64>,
}

/// Converged four-component TDHF-RPA core response for multipole rank `L` (`1` = E1, `2` = E2)
/// at real frequency `omega_au` (`is_imag = false`) or imaginary frequency `i * omega_au` (`is_imag = true`).
#[derive(Debug, Clone)]
pub struct Rpa4cSolution {
    /// Include the residual two-body Gaunt current in the response and induced vertex.
    pub residual_gaunt: bool,
    pub rank_l: usize,
    pub omega_au: f64,
    /// `true` if solved at imaginary frequency `omega = i * omega_au` (`w^2 = -omega_au^2`).
    pub is_imag: bool,
    /// Core multipole polarizability `alpha_L^core(omega)` in atomic units (`a0^{2L+1}`).
    pub alpha_core_au: f64,
    /// Non-adiabatic core dipole parameter `beta_core` (meaningful for `L = 1, omega = 0`).
    pub beta_core_au: f64,
    /// Direct induced core screening potential `delta V_dir^{(L)}(r_q)` on quadrature nodes.
    pub dv_dir: Vec<f64>,
    /// Converged coupled core-to-virtual response spinors `(u, v)_{a -> gamma}`.
    pub channels: Vec<Rpa4cChannel>,
    /// Whether the coupled RPA fixed-point iteration converged within tolerance.
    pub converged: bool,
    /// Number of RPA iterations performed (`0` for empty core).
    pub iterations: usize,
    /// Final channel-update residual `max ||du||_2`.
    pub final_residual: f64,
}

impl Rpa4cSolution {
    /// Solve coupled 4-component relativistic `j`-subshell TDHF-RPA (direct + exchange)
    /// for multipole rank `rank_l` (`1` for E1 dipole, `2` for E2 quadrupole) at frequency `omega_au`
    /// inside the no-pair positive-energy virtual subspace of `df`.
    pub fn solve(df: &DiracFockAtom, rank_l: usize, omega_au: f64) -> Self {
        Self::solve_excluding_active(df, rank_l, omega_au, &[], &BTreeMap::new())
    }

    /// Solve E1 TDHF in the occupied and virtual spaces of a CC calculation.
    /// Virtual energies and both radial components come directly from `cs`,
    /// including the rotated semicanonical FNOs. Core labels in the returned
    /// channels address the original `df`, for use by `reduced_matrix_element`.
    pub fn solve_active_e1(
        df: &DiracFockAtom,
        cs: &CoulombSpace,
        omega_au: f64,
        residual_gaunt: bool,
    ) -> Result<Self> {
        ensure!(omega_au.is_finite(), "nonfinite active E1 frequency");
        let mut core_ids = Vec::with_capacity(cs.core_indices.len());
        for &id in &cs.core_indices {
            let c = &cs.orbs[id];
            let core_id = df
                .core_orbitals
                .iter()
                .position(|d| {
                    d.n == c.n
                        && d.kappa == c.kappa
                        && d.energy_au == c.energy_au
                        && d.p == c.p
                        && d.q == c.q
                })
                .ok_or_else(|| {
                    anyhow::anyhow!("active core orbital {id} absent from DF reference")
                })?;
            core_ids.push(core_id);
        }
        core_ids.sort_unstable();
        let mut virtuals = BTreeMap::<_, Vec<_>>::new();
        let nq = df.grid.n_quad();
        for &id in &cs.virt_indices {
            let v = &cs.orbs[id];
            ensure!(v.p.len() == nq && v.q.len() == nq, "active virtual {id} on different grid");
            virtuals.entry(v.kappa).or_default().push(RpaVirtual {
                energy_au: v.energy_au,
                p: &v.p,
                q: &v.q,
            });
        }
        let mut ws =
            Rpa4cWorkspace::with_orbitals(df, 1, df.grid.r.clone(), false, &core_ids, virtuals);
        if residual_gaunt {
            ws.enable_gaunt();
        }
        let solution = ws.solve_real(omega_au, None);
        ensure!(solution.converged, "active-space E1 TDHF failed to converge");
        Ok(solution)
    }

    /// Solve coupled 4-component TDHF-RPA while excluding excitations from core shells `(n, l)`
    /// in `excluded_core_shells` into the first `excluded_active_by_kappa[kap]` virtual orbitals
    /// (preserving all deep-core and high-energy continuum polarization while eliminating
    /// double-counting with explicit open-core `3p1h` multireference CI!).
    pub fn solve_excluding_active(
        df: &DiracFockAtom,
        rank_l: usize,
        omega_au: f64,
        excluded_core_shells: &[(usize, usize)],
        excluded_active_by_kappa: &BTreeMap<i32, usize>,
    ) -> Self {
        let ranges: BTreeMap<i32, (usize, usize)> =
            excluded_active_by_kappa.iter().map(|(&k, &hi)| (k, (0, hi))).collect();
        Self::solve_excluding_ranges(df, rank_l, omega_au, excluded_core_shells, &ranges)
    }

    /// Solve coupled 4-component TDHF-RPA while excluding excitations from core shells `(n, l)`
    /// in `excluded_core_shells` into virtual ordinals `lo <= ord < hi` specified by
    /// `excluded_ranges_by_kappa[kap] = (lo, hi)` (enabling exact non-double-counted `3p1h`
    /// and `4p1h` open-core MR-RPA).
    pub fn solve_excluding_ranges(
        df: &DiracFockAtom,
        rank_l: usize,
        omega_au: f64,
        excluded_core_shells: &[(usize, usize)],
        excluded_ranges_by_kappa: &BTreeMap<i32, (usize, usize)>,
    ) -> Self {
        assert!(rank_l == 1 || rank_l == 2, "Only L=1 (E1) and L=2 (E2) RPA supported");
        let nq = df.grid.n_quad();
        if df.core_orbitals.is_empty() {
            return Self {
                residual_gaunt: false,
                rank_l,
                omega_au,
                is_imag: false,
                alpha_core_au: 0.0,
                beta_core_au: 0.0,
                dv_dir: vec![0.0; nq],
                channels: Vec::new(),
                converged: true,
                iterations: 0,
                final_residual: 0.0,
            };
        }

        // Virtual electron spinors (m >= n_core(kappa)) per channel kappa
        let mut virt_by_kap: BTreeMap<i32, Vec<&DiracSpinor>> = BTreeMap::new();
        for (&kap, spec) in &df.spectrum {
            let n_occ = *df.n_core_by_kappa.get(&kap).unwrap_or(&0);
            virt_by_kap.insert(kap, spec.iter().skip(n_occ).collect());
        }

        // Enumerate all multipole-allowed core -> virtual channel pairs
        struct PairMeta {
            core_idx: usize,
            lp: usize,
            jp: f64,
            kap: i32,
            c_l: f64,
        }
        let mut pairs: Vec<PairMeta> = Vec::new();
        let l_max_avail =
            df.spectrum.keys().map(|&k| crate::dcb::bspline::l_from_kappa(k)).max().unwrap_or(0);

        for (oi, oa) in df.core_orbitals.iter().enumerate() {
            let l_lo = oa.l.saturating_sub(rank_l);
            let l_hi = (oa.l + rank_l).min(l_max_avail);
            for lp in l_lo..=l_hi {
                if !(oa.l + lp + rank_l).is_multiple_of(2) {
                    continue;
                }
                let jps: Vec<f64> =
                    if lp == 0 { vec![0.5] } else { vec![lp as f64 - 0.5, lp as f64 + 0.5] };
                for jp in jps {
                    let kap = kappa_from_lj(lp, jp);
                    if !virt_by_kap.contains_key(&kap) {
                        continue;
                    }
                    let c_l = ck_j(lp, jp, oa.l, oa.j, rank_l);
                    if c_l.abs() > 1.0e-14 {
                        pairs.push(PairMeta { core_idx: oi, lp, jp, kap, c_l });
                    }
                }
            }
        }

        let n_pairs = pairs.len();
        let r_pow: Vec<f64> = df.grid.r.iter().map(|&r| r.powi(rank_l as i32)).collect();
        let w2 = omega_au * omega_au;
        let sigma = omega_au.abs();
        let has_freq = sigma > 1.0e-15;
        let two_over_2l1 = 2.0 / ((2 * rank_l + 1) as f64);
        let k_max_g = df.g_w.len() - 1;

        let mut u_p: Vec<Vec<f64>> = vec![vec![0.0; nq]; n_pairs];
        let mut u_q: Vec<Vec<f64>> = vec![vec![0.0; nq]; n_pairs];
        let mut v_p: Vec<Vec<f64>> = vec![vec![0.0; nq]; n_pairs];
        let mut v_q: Vec<Vec<f64>> = vec![vec![0.0; nq]; n_pairs];

        // Exact coupled 2x2 diagonal resolvent for full-exchange TDHF-RPA:
        //   D u_+ - sigma v = r_+  (where r_+ = -d - dV_dir[u_+] + K_X[u_+] + K_Y[u_+])
        //   -sigma u_+ + D v = r_- (where r_- = +K_X[v] - K_Y[v])
        // Inverting the 2x2 block for each virtual spinor |m> with gap de = e_m - e_a:
        //   u_{+,m} = (de * r_{+,m} + sigma * r_{-,m}) / (de^2 - w^2)
        //   v_m     = (sigma * r_{+,m} + de * r_{-,m}) / (de^2 - w^2)
        let solve_channel_coupled = |kap: i32,
                                     e_core: f64,
                                     skip_range: (usize, usize),
                                     rhs_up: &[f64],
                                     rhs_uq: &[f64],
                                     rhs_vp: &[f64],
                                     rhs_vq: &[f64]|
         -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
            let virts = &virt_by_kap[&kap];
            let w_up: Vec<f64> =
                df.grid.w.iter().zip(rhs_up.iter()).map(|(&w, &r)| w * r).collect();
            let w_uq: Vec<f64> =
                df.grid.w.iter().zip(rhs_uq.iter()).map(|(&w, &r)| w * r).collect();
            let (w_vp, w_vq) = if has_freq {
                (
                    df.grid.w.iter().zip(rhs_vp.iter()).map(|(&w, &r)| w * r).collect::<Vec<f64>>(),
                    df.grid.w.iter().zip(rhs_vq.iter()).map(|(&w, &r)| w * r).collect::<Vec<f64>>(),
                )
            } else {
                (Vec::new(), Vec::new())
            };
            let mut sol_up = vec![0.0; nq];
            let mut sol_uq = vec![0.0; nq];
            let mut sol_vp = vec![0.0; nq];
            let mut sol_vq = vec![0.0; nq];
            for (ord, vm) in virts.iter().enumerate() {
                if ord >= skip_range.0 && ord < skip_range.1 {
                    continue;
                }
                let de = vm.energy_au - e_core;
                let denom = de * de - w2;
                if denom.abs() < 1.0e-12 {
                    continue;
                }
                let mut ov_u = 0.0;
                for ((&vp, &wp), (&vq, &wq)) in
                    vm.p.iter().zip(w_up.iter()).zip(vm.q.iter().zip(w_uq.iter()))
                {
                    ov_u += vp * wp + vq * wq;
                }
                if has_freq {
                    let mut ov_v = 0.0;
                    for ((&vp, &wp), (&vq, &wq)) in
                        vm.p.iter().zip(w_vp.iter()).zip(vm.q.iter().zip(w_vq.iter()))
                    {
                        ov_v += vp * wp + vq * wq;
                    }
                    let fac_u = (de * ov_u + sigma * ov_v) / denom;
                    let fac_v = (sigma * ov_u + de * ov_v) / denom;
                    for iq in 0..nq {
                        sol_up[iq] += fac_u * vm.p[iq];
                        sol_uq[iq] += fac_u * vm.q[iq];
                        sol_vp[iq] += fac_v * vm.p[iq];
                        sol_vq[iq] += fac_v * vm.q[iq];
                    }
                } else {
                    let fac_u = ov_u / de;
                    for (dst, &vp) in sol_up.iter_mut().zip(vm.p.iter()) {
                        *dst += fac_u * vp;
                    }
                    for (dst, &vq) in sol_uq.iter_mut().zip(vm.q.iter()) {
                        *dst += fac_u * vq;
                    }
                }
            }
            (sol_up, sol_uq, sol_vp, sol_vq)
        };

        // Precompute static core-core Coulomb potentials `Y^k(a, b; r)` ONCE (independent of RPA iter)
        let n_core = df.core_orbitals.len();
        let mut yk_core_cache: BTreeMap<(usize, usize, usize), Vec<f64>> = BTreeMap::new();
        for a in 0..n_core {
            let oa = &df.core_orbitals[a];
            for b in a..n_core {
                let ob = &df.core_orbitals[b];
                let k_lo = oa.l.abs_diff(ob.l);
                let k_hi = (oa.l + ob.l).min(k_max_g);
                let prod_ba: Vec<f64> =
                    (0..nq).map(|i| ob.p[i] * oa.p[i] + ob.q[i] * oa.q[i]).collect();
                for k in k_lo..=k_hi {
                    if !(oa.l + ob.l + k).is_multiple_of(2) {
                        continue;
                    }
                    let yk = df.grid.coulomb_potential_l(k, &prod_ba);
                    yk_core_cache.insert((a, b, k), yk);
                }
            }
        }

        // Precompute collapsed X-block static radial kernels and non-zero Y-block angular couplings
        // once per pair so each RPA iteration executes zero Wigner-6j or static Coulomb builds.
        let x_kernels: Vec<Vec<(usize, Vec<f64>)>> = (0..n_pairs)
            .into_par_iter()
            .map(|idx| {
                let pc = &pairs[idx];
                let oa = &df.core_orbitals[pc.core_idx];
                let mut list = Vec::new();
                for (idx2, pc2) in pairs.iter().enumerate() {
                    let ob = &df.core_orbitals[pc2.core_idx];
                    let kx_lo = pc.lp.abs_diff(pc2.lp).max(oa.l.abs_diff(ob.l));
                    let kx_hi = (pc.lp + pc2.lp).min(oa.l + ob.l).min(k_max_g);
                    let mut kern = Vec::new();
                    let (a_lo, b_hi) = if pc.core_idx <= pc2.core_idx {
                        (pc.core_idx, pc2.core_idx)
                    } else {
                        (pc2.core_idx, pc.core_idx)
                    };
                    for k in kx_lo..=kx_hi {
                        if !(pc.lp + pc2.lp + k).is_multiple_of(2)
                            || !(oa.l + ob.l + k).is_multiple_of(2)
                        {
                            continue;
                        }
                        let w6 = wigner6j(pc.jp, rank_l as f64, oa.j, ob.j, k as f64, pc2.jp);
                        if w6 == 0.0 {
                            continue;
                        }
                        let p_int = (pc2.jp + ob.j + (k + rank_l) as f64).round() as i32;
                        let ph = if p_int.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
                        let coef_x = ph
                            * w6
                            * ck_j(pc.lp, pc.jp, pc2.lp, pc2.jp, k)
                            * ck_j(ob.l, ob.j, oa.l, oa.j, k);
                        if coef_x.abs() < 1.0e-15 {
                            continue;
                        }
                        if let Some(yk) = yk_core_cache.get(&(a_lo, b_hi, k)) {
                            if kern.is_empty() {
                                kern = vec![0.0; nq];
                            }
                            for iq in 0..nq {
                                kern[iq] += coef_x * yk[iq];
                            }
                        }
                    }
                    if !kern.is_empty() {
                        list.push((idx2, kern));
                    }
                }
                list
            })
            .collect();

        // Group non-zero Y-block couplings by `(idx2, Vec<(k, coef_y)>)`
        type YPairCouplings = Vec<(usize, Vec<(usize, f64)>)>;
        let y_couplings: Vec<YPairCouplings> = (0..n_pairs)
            .into_par_iter()
            .map(|idx| {
                let pc = &pairs[idx];
                let oa = &df.core_orbitals[pc.core_idx];
                let mut list = Vec::new();
                for (idx2, pc2) in pairs.iter().enumerate() {
                    let ob = &df.core_orbitals[pc2.core_idx];
                    let ky_lo = pc.lp.abs_diff(ob.l).max(oa.l.abs_diff(pc2.lp));
                    let ky_hi = (pc.lp + ob.l).min(oa.l + pc2.lp).min(k_max_g);
                    let mut ks = Vec::new();
                    for k in ky_lo..=ky_hi {
                        if !(pc.lp + ob.l + k).is_multiple_of(2)
                            || !(oa.l + pc2.lp + k).is_multiple_of(2)
                        {
                            continue;
                        }
                        let w6 = wigner6j(pc.jp, rank_l as f64, oa.j, pc2.jp, k as f64, ob.j);
                        if w6 == 0.0 {
                            continue;
                        }
                        let ph = if (k + rank_l + 1).is_multiple_of(2) { 1.0 } else { -1.0 };
                        let coef_y = ph
                            * w6
                            * ck_j(pc.lp, pc.jp, ob.l, ob.j, k)
                            * ck_j(pc2.lp, pc2.jp, oa.l, oa.j, k);
                        if coef_y.abs() >= 1.0e-15 {
                            ks.push((k, coef_y));
                        }
                    }
                    if !ks.is_empty() {
                        list.push((idx2, ks));
                    }
                }
                list
            })
            .collect();

        // Self-consistent direct + exchange 4c TDHF-RPA iterations with Pulay DIIS acceleration
        // solving the exact coupled `(A + B) u_+ - sigma v = -d`, `(A - B) v = sigma u_+` system.
        type RpaState = (Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<Vec<f64>>);
        struct PairUpdate {
            sol_up: Vec<f64>,
            sol_uq: Vec<f64>,
            sol_vp: Vec<f64>,
            sol_vq: Vec<f64>,
            res_up: Vec<f64>,
            res_uq: Vec<f64>,
            res_vp: Vec<f64>,
            res_vq: Vec<f64>,
            du: f64,
        }
        let mut converged = false;
        let mut iterations = 0usize;
        let mut final_residual = 0.0_f64;
        let diis_max = 6usize;
        let mut diis_u: Vec<RpaState> = Vec::with_capacity(diis_max);
        let mut diis_r: Vec<RpaState> = Vec::with_capacity(diis_max);

        for iter in 0..70 {
            iterations = iter + 1;
            // Induced multipole radial density drho_L(r) = sum_{a, gamma} c_L (P_a u_P + Q_a u_Q)
            let mut drho = vec![0.0; nq];
            for (idx, pc) in pairs.iter().enumerate() {
                let oa = &df.core_orbitals[pc.core_idx];
                for iq in 0..nq {
                    drho[iq] += pc.c_l * (oa.p[iq] * u_p[idx][iq] + oa.q[iq] * u_q[idx][iq]);
                }
            }
            let phi_dir = df.grid.coulomb_potential_l(rank_l, &drho);
            let dv_dir: Vec<f64> = phi_dir.iter().map(|&v| two_over_2l1 * v).collect();

            let updated: Vec<PairUpdate> = (0..n_pairs)
                .into_par_iter()
                .map(|idx| {
                    let pc = &pairs[idx];
                    let oa = &df.core_orbitals[pc.core_idx];
                    // Driving term for u_+: -c_L (r^L + dV_dir) * psi_a
                    let mut rhs_up = vec![0.0; nq];
                    let mut rhs_uq = vec![0.0; nq];
                    let mut rhs_vp = vec![0.0; nq];
                    let mut rhs_vq = vec![0.0; nq];
                    for iq in 0..nq {
                        let f = -pc.c_l * (r_pow[iq] + dv_dir[iq]);
                        rhs_up[iq] = f * oa.p[iq];
                        rhs_uq[iq] = f * oa.q[iq];
                    }

                    // Nonlocal X and Y exchange blocks:
                    //   r_+ += +K_X[u_+] + K_Y[u_+]   (from A + B = D + V_dir - K_X - K_Y)
                    //   r_- += +K_X[v]   - K_Y[v]     (from A - B = D         - K_X + K_Y)
                    if iter > 0 {
                        for (idx2, xk) in &x_kernels[idx] {
                            let up_b = &u_p[*idx2];
                            let uq_b = &u_q[*idx2];
                            for iq in 0..nq {
                                let f = xk[iq];
                                rhs_up[iq] += f * up_b[iq];
                                rhs_uq[iq] += f * uq_b[iq];
                            }
                            if has_freq {
                                let vp_b = &v_p[*idx2];
                                let vq_b = &v_q[*idx2];
                                for iq in 0..nq {
                                    let f = xk[iq];
                                    rhs_vp[iq] += f * vp_b[iq];
                                    rhs_vq[iq] += f * vq_b[iq];
                                }
                            }
                        }
                        for (idx2, ks) in &y_couplings[idx] {
                            let ob = &df.core_orbitals[pairs[*idx2].core_idx];
                            let up_b = &u_p[*idx2];
                            let uq_b = &u_q[*idx2];
                            let prod_ua: Vec<f64> =
                                (0..nq).map(|i| up_b[i] * oa.p[i] + uq_b[i] * oa.q[i]).collect();
                            let prod_va: Vec<f64> = if has_freq {
                                let vp_b = &v_p[*idx2];
                                let vq_b = &v_q[*idx2];
                                (0..nq).map(|i| vp_b[i] * oa.p[i] + vq_b[i] * oa.q[i]).collect()
                            } else {
                                Vec::new()
                            };
                            for &(k, coef_y) in ks {
                                let yk_u = df.grid.coulomb_potential_l(k, &prod_ua);
                                for iq in 0..nq {
                                    let f = coef_y * yk_u[iq];
                                    rhs_up[iq] += f * ob.p[iq];
                                    rhs_uq[iq] += f * ob.q[iq];
                                }
                                if has_freq {
                                    let yk_v = df.grid.coulomb_potential_l(k, &prod_va);
                                    for iq in 0..nq {
                                        let f = coef_y * yk_v[iq];
                                        rhs_vp[iq] -= f * ob.p[iq];
                                        rhs_vq[iq] -= f * ob.q[iq];
                                    }
                                }
                            }
                        }
                    }

                    let skip_range = if excluded_core_shells.contains(&(oa.n, oa.l)) {
                        excluded_ranges_by_kappa.get(&pc.kap).copied().unwrap_or((0, 0))
                    } else {
                        (0, 0)
                    };
                    let (sol_up, sol_uq, sol_vp, sol_vq) = solve_channel_coupled(
                        pc.kap,
                        oa.energy_au,
                        skip_range,
                        &rhs_up,
                        &rhs_uq,
                        &rhs_vp,
                        &rhs_vq,
                    );
                    let mut res_up = vec![0.0; nq];
                    let mut res_uq = vec![0.0; nq];
                    let mut res_vp = vec![0.0; nq];
                    let mut res_vq = vec![0.0; nq];
                    let mut diff2 = 0.0;
                    for iq in 0..nq {
                        let dup = sol_up[iq] - u_p[idx][iq];
                        let duq = sol_uq[iq] - u_q[idx][iq];
                        res_up[iq] = dup;
                        res_uq[iq] = duq;
                        let mut d2 = dup * dup + duq * duq;
                        if has_freq {
                            let dvp = sol_vp[iq] - v_p[idx][iq];
                            let dvq = sol_vq[iq] - v_q[idx][iq];
                            res_vp[iq] = dvp;
                            res_vq[iq] = dvq;
                            d2 += dvp * dvp + dvq * dvq;
                        }
                        diff2 += df.grid.w[iq] * d2;
                    }
                    PairUpdate {
                        sol_up,
                        sol_uq,
                        sol_vp,
                        sol_vq,
                        res_up,
                        res_uq,
                        res_vp,
                        res_vq,
                        du: diff2.sqrt(),
                    }
                })
                .collect();

            let mut raw_up = Vec::with_capacity(n_pairs);
            let mut raw_uq = Vec::with_capacity(n_pairs);
            let mut raw_vp = Vec::with_capacity(n_pairs);
            let mut raw_vq = Vec::with_capacity(n_pairs);
            let mut res_up = Vec::with_capacity(n_pairs);
            let mut res_uq = Vec::with_capacity(n_pairs);
            let mut res_vp = Vec::with_capacity(n_pairs);
            let mut res_vq = Vec::with_capacity(n_pairs);
            let mut max_du = 0.0_f64;
            for upd in updated {
                max_du = max_du.max(upd.du);
                raw_up.push(upd.sol_up);
                raw_uq.push(upd.sol_uq);
                raw_vp.push(upd.sol_vp);
                raw_vq.push(upd.sol_vq);
                res_up.push(upd.res_up);
                res_uq.push(upd.res_uq);
                res_vp.push(upd.res_vp);
                res_vq.push(upd.res_vq);
            }

            final_residual = max_du;
            if iter >= 2 && max_du < 1.0e-10 {
                u_p = raw_up;
                u_q = raw_uq;
                v_p = raw_vp;
                v_q = raw_vq;
                converged = true;
                break;
            }

            if iter == 0 {
                u_p = raw_up;
                u_q = raw_uq;
                v_p = raw_vp;
                v_q = raw_vq;
            } else {
                if diis_u.len() >= diis_max {
                    diis_u.remove(0);
                    diis_r.remove(0);
                }
                diis_u.push((raw_up.clone(), raw_uq.clone(), raw_vp.clone(), raw_vq.clone()));
                diis_r.push((res_up, res_uq, res_vp, res_vq));

                let m = diis_u.len();
                let mut extrapolated: Option<RpaState> = None;
                if m >= 2 {
                    let mut b_mat = Mat::<f64>::zeros(m + 1, m + 1);
                    let mut rhs = Col::<f64>::zeros(m + 1);
                    for (i, ri) in diis_r.iter().enumerate() {
                        for (j, rj) in diis_r.iter().enumerate().skip(i) {
                            let mut dot = 0.0;
                            for p_idx in 0..n_pairs {
                                let rpi = &ri.0[p_idx];
                                let rqi = &ri.1[p_idx];
                                let rpj = &rj.0[p_idx];
                                let rqj = &rj.1[p_idx];
                                for iq in 0..nq {
                                    dot += df.grid.w[iq] * (rpi[iq] * rpj[iq] + rqi[iq] * rqj[iq]);
                                }
                                if has_freq {
                                    let rvpi = &ri.2[p_idx];
                                    let rvqi = &ri.3[p_idx];
                                    let rvpj = &rj.2[p_idx];
                                    let rvqj = &rj.3[p_idx];
                                    for iq in 0..nq {
                                        dot += df.grid.w[iq]
                                            * (rvpi[iq] * rvpj[iq] + rvqi[iq] * rvqj[iq]);
                                    }
                                }
                            }
                            b_mat[(i, j)] = dot;
                            b_mat[(j, i)] = dot;
                        }
                        b_mat[(i, m)] = -1.0;
                        b_mat[(m, i)] = -1.0;
                    }
                    rhs[m] = -1.0;
                    if let Some(sol) = crate::linalg::lu_solve_vec(&b_mat, &rhs) {
                        let sol_slice = crate::linalg::col_as_slice(&sol);
                        let max_c =
                            sol_slice[..m].iter().copied().map(f64::abs).fold(0.0_f64, f64::max);
                        if max_c.is_finite() && max_c < 25.0 {
                            let mut next_up = vec![vec![0.0; nq]; n_pairs];
                            let mut next_uq = vec![vec![0.0; nq]; n_pairs];
                            let mut next_vp = vec![vec![0.0; nq]; n_pairs];
                            let mut next_vq = vec![vec![0.0; nq]; n_pairs];
                            for (ui, &ci) in diis_u.iter().zip(sol_slice.iter()) {
                                for p_idx in 0..n_pairs {
                                    for iq in 0..nq {
                                        next_up[p_idx][iq] += ci * ui.0[p_idx][iq];
                                        next_uq[p_idx][iq] += ci * ui.1[p_idx][iq];
                                        if has_freq {
                                            next_vp[p_idx][iq] += ci * ui.2[p_idx][iq];
                                            next_vq[p_idx][iq] += ci * ui.3[p_idx][iq];
                                        }
                                    }
                                }
                            }
                            extrapolated = Some((next_up, next_uq, next_vp, next_vq));
                        }
                    }
                }
                if let Some((nup, nuq, nvp, nvq)) = extrapolated {
                    u_p = nup;
                    u_q = nuq;
                    v_p = nvp;
                    v_q = nvq;
                } else {
                    let mix = 0.6;
                    for p_idx in 0..n_pairs {
                        for iq in 0..nq {
                            u_p[p_idx][iq] = (1.0 - mix) * u_p[p_idx][iq] + mix * raw_up[p_idx][iq];
                            u_q[p_idx][iq] = (1.0 - mix) * u_q[p_idx][iq] + mix * raw_uq[p_idx][iq];
                            if has_freq {
                                v_p[p_idx][iq] =
                                    (1.0 - mix) * v_p[p_idx][iq] + mix * raw_vp[p_idx][iq];
                                v_q[p_idx][iq] =
                                    (1.0 - mix) * v_q[p_idx][iq] + mix * raw_vq[p_idx][iq];
                            }
                        }
                    }
                }
            }
        }

        // Compute converged drho, dV_dir, alpha_L^core, beta_core
        let mut drho = vec![0.0; nq];
        let mut beta_core = 0.0;
        for (idx, pc) in pairs.iter().enumerate() {
            let oa = &df.core_orbitals[pc.core_idx];
            for iq in 0..nq {
                drho[iq] += pc.c_l * (oa.p[iq] * u_p[idx][iq] + oa.q[iq] * u_q[idx][iq]);
                beta_core += (1.0 / 3.0)
                    * df.grid.w[iq]
                    * (u_p[idx][iq] * u_p[idx][iq] + u_q[idx][iq] * u_q[idx][iq]);
            }
        }
        let phi_dir = df.grid.coulomb_potential_l(rank_l, &drho);
        let dv_dir: Vec<f64> = phi_dir.iter().map(|&v| two_over_2l1 * v).collect();
        let mut alpha_core = 0.0;
        for iq in 0..nq {
            alpha_core -= two_over_2l1 * df.grid.w[iq] * r_pow[iq] * drho[iq];
        }

        let channels = pairs
            .into_iter()
            .zip(u_p.into_iter().zip(u_q).zip(v_p.into_iter().zip(v_q)))
            .map(|(pc, ((up, uq), (vp, vq)))| Rpa4cChannel {
                core_idx: pc.core_idx,
                lp: pc.lp,
                jp: pc.jp,
                kappa_p: pc.kap,
                u_p: up,
                u_q: uq,
                v_p: vp,
                v_q: vq,
            })
            .collect();

        Self {
            residual_gaunt: false,
            rank_l,
            omega_au,
            is_imag: false,
            alpha_core_au: alpha_core,
            beta_core_au: beta_core,
            dv_dir,
            channels,
            converged,
            iterations,
            final_residual,
        }
    }

    /// Apply the exact 4-component RPA-screened reduced multipole operator
    /// `T_RPA^{(L)}(omega) | v2 >` projected onto channel `(l1, j1)`, returning the radial
    /// spinor `(eff_p, eff_q)` on `df.grid` such that for any spinor `v1` with `(l1, j1)`,
    /// `<v1 || T_RPA^{(L)} || v2> = sum_iq w[iq] * (v1.p[iq] * eff_p[iq] + v1.q[iq] * eff_q[iq])`.
    ///
    /// Computing `(eff_p, eff_q)` once per `(v2, l1, j1)` avoids repeating Coulomb solves across
    /// all virtual and core `v1` orbitals during dynamic polarizability and Casimir-Polder sums.
    pub fn apply_to_spinor(
        &self,
        df: &DiracFockAtom,
        l1: usize,
        j1: f64,
        v2: &DiracSpinor,
    ) -> (Vec<f64>, Vec<f64>) {
        if self.residual_gaunt {
            return self.apply_components(df, l1, j1, v2, false).0;
        }
        let nq = df.grid.n_quad();
        let mut eff_p = vec![0.0; nq];
        let mut eff_q = vec![0.0; nq];
        let c_l = ck_j(l1, j1, v2.l, v2.j, self.rank_l);
        if c_l.abs() < 1.0e-14 {
            return (eff_p, eff_q);
        }
        for iq in 0..nq {
            let r_pow = df.grid.r[iq].powi(self.rank_l as i32);
            let f = c_l * (r_pow + self.dv_dir[iq]);
            eff_p[iq] = f * v2.p[iq];
            eff_q[iq] = f * v2.q[iq];
        }
        self.add_static_exchange(df, l1, j1, v2, &mut eff_p, &mut eff_q);
        (eff_p, eff_q)
    }

    /// Exchange from the Hermitian density response, for either electric or magnetic parity.
    pub(super) fn add_static_exchange(
        &self,
        df: &DiracFockAtom,
        l1: usize,
        j1: f64,
        v2: &DiracSpinor,
        eff_p: &mut [f64],
        eff_q: &mut [f64],
    ) {
        let nq = df.grid.n_quad();
        let k_max_g = df.g_w.len() - 1;

        // Cache Coulomb potentials `Y^k(ob, v2)` once per `(core_idx, k)` across all channels `ch`
        let mut yk_b2_cache: BTreeMap<(usize, usize), Vec<f64>> = BTreeMap::new();
        for ch in &self.channels {
            let ob = &df.core_orbitals[ch.core_idx];
            // Direct-order X block
            let kx_lo = l1.abs_diff(ch.lp).max(v2.l.abs_diff(ob.l));
            let kx_hi = (l1 + ch.lp).min(v2.l + ob.l).min(k_max_g);
            for k in kx_lo..=kx_hi {
                if !(l1 + ch.lp + k).is_multiple_of(2) || !(v2.l + ob.l + k).is_multiple_of(2) {
                    continue;
                }
                let w6 = wigner6j(j1, self.rank_l as f64, v2.j, ob.j, k as f64, ch.jp);
                if w6 == 0.0 {
                    continue;
                }
                let p_int = (ch.jp + ob.j + (k + self.rank_l) as f64).round() as i32;
                let ph = if p_int.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
                let coef =
                    ph * w6 * ck_j(l1, j1, ch.lp, ch.jp, k) * ck_j(ob.l, ob.j, v2.l, v2.j, k);
                if coef.abs() < 1.0e-15 {
                    continue;
                }
                let yk = yk_b2_cache.entry((ch.core_idx, k)).or_insert_with(|| {
                    let prod_b2: Vec<f64> =
                        (0..nq).map(|i| ob.p[i] * v2.p[i] + ob.q[i] * v2.q[i]).collect();
                    df.grid.coulomb_potential_l(k, &prod_b2)
                });
                for iq in 0..nq {
                    let f = coef * yk[iq];
                    eff_p[iq] -= f * ch.u_p[iq];
                    eff_q[iq] -= f * ch.u_q[iq];
                }
            }

            // Crossed-order Y block
            let ky_lo = l1.abs_diff(ob.l).max(v2.l.abs_diff(ch.lp));
            let ky_hi = (l1 + ob.l).min(v2.l + ch.lp).min(k_max_g);
            let mut prod_u2: Option<Vec<f64>> = None;
            for k in ky_lo..=ky_hi {
                if !(l1 + ob.l + k).is_multiple_of(2) || !(v2.l + ch.lp + k).is_multiple_of(2) {
                    continue;
                }
                let w6 = wigner6j(j1, self.rank_l as f64, v2.j, ch.jp, k as f64, ob.j);
                if w6 == 0.0 {
                    continue;
                }
                let ph = if (k + self.rank_l + 1).is_multiple_of(2) { 1.0 } else { -1.0 };
                let coef =
                    ph * w6 * ck_j(l1, j1, ob.l, ob.j, k) * ck_j(ch.lp, ch.jp, v2.l, v2.j, k);
                if coef.abs() < 1.0e-15 {
                    continue;
                }
                let p_u2 = prod_u2.get_or_insert_with(|| {
                    (0..nq).map(|i| ch.u_p[i] * v2.p[i] + ch.u_q[i] * v2.q[i]).collect()
                });
                let yk = df.grid.coulomb_potential_l(k, p_u2);
                for iq in 0..nq {
                    let f = coef * yk[iq];
                    eff_p[iq] -= f * ob.p[iq];
                    eff_q[iq] -= f * ob.q[iq];
                }
            }
        }
    }

    /// Apply both the frequency-even Hermitian part `d_+ = d + dV_dir - K_X[u_+] - K_Y[u_+]`
    /// and the frequency-odd anti-Hermitian exchange part `d_- = -K_X[v] + K_Y[v]`
    /// (with `d_eff(+w) = d_+ + d_-` at real `w >= 0` and `d_eff(+i*xi) = d_+ + i*d_-` at `i*xi`)
    /// to `v2`, projected onto channel `(l1, j1)`, in one pass reusing `Y^k(core, v2)`.
    pub fn apply_to_spinor_even_odd(
        &self,
        df: &DiracFockAtom,
        l1: usize,
        j1: f64,
        v2: &DiracSpinor,
    ) -> EvenOddSpinorVec {
        self.apply_components(df, l1, j1, v2, self.omega_au.abs() > 1.0e-15)
    }

    fn apply_components(
        &self,
        df: &DiracFockAtom,
        l1: usize,
        j1: f64,
        v2: &DiracSpinor,
        has_odd: bool,
    ) -> EvenOddSpinorVec {
        let nq = df.grid.n_quad();
        let mut even_p = vec![0.0; nq];
        let mut even_q = vec![0.0; nq];
        let mut odd_p = vec![0.0; nq];
        let mut odd_q = vec![0.0; nq];
        let c_l = ck_j(l1, j1, v2.l, v2.j, self.rank_l);
        if c_l.abs() < 1.0e-14 {
            return ((even_p, even_q), (odd_p, odd_q));
        }
        let k_max_g = df.g_w.len() - 1;

        for iq in 0..nq {
            let r_pow = df.grid.r[iq].powi(self.rank_l as i32);
            let f = c_l * (r_pow + self.dv_dir[iq]);
            even_p[iq] = f * v2.p[iq];
            even_q[iq] = f * v2.q[iq];
        }
        if self.channels.is_empty() {
            return ((even_p, even_q), (odd_p, odd_q));
        }

        let mut yk_b2_cache: BTreeMap<(usize, usize), Vec<f64>> = BTreeMap::new();
        for ch in &self.channels {
            let ob = &df.core_orbitals[ch.core_idx];
            if self.residual_gaunt {
                let kernel = gaunt::Coupling::new(
                    self.rank_l,
                    kappa_from_lj(l1, j1),
                    v2.kappa,
                    ch.kappa_p,
                    ob.kappa,
                );
                kernel.add(
                    &df.grid,
                    (&v2.p, &v2.q),
                    (&ob.p, &ob.q),
                    (&ch.u_p, &ch.u_q),
                    false,
                    1.0,
                    &mut even_p,
                    &mut even_q,
                );
                if has_odd {
                    kernel.add(
                        &df.grid,
                        (&v2.p, &v2.q),
                        (&ob.p, &ob.q),
                        (&ch.v_p, &ch.v_q),
                        true,
                        1.0,
                        &mut odd_p,
                        &mut odd_q,
                    );
                }
            }
            // Direct-order X block: enters both d_+ (-K_X[u_+]) and d_- (-K_X[v]) with minus sign
            let kx_lo = l1.abs_diff(ch.lp).max(v2.l.abs_diff(ob.l));
            let kx_hi = (l1 + ch.lp).min(v2.l + ob.l).min(k_max_g);
            for k in kx_lo..=kx_hi {
                if !(l1 + ch.lp + k).is_multiple_of(2) || !(v2.l + ob.l + k).is_multiple_of(2) {
                    continue;
                }
                let w6 = wigner6j(j1, self.rank_l as f64, v2.j, ob.j, k as f64, ch.jp);
                if w6 == 0.0 {
                    continue;
                }
                let p_int = (ch.jp + ob.j + (k + self.rank_l) as f64).round() as i32;
                let ph = if p_int.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
                let coef =
                    ph * w6 * ck_j(l1, j1, ch.lp, ch.jp, k) * ck_j(ob.l, ob.j, v2.l, v2.j, k);
                if coef.abs() < 1.0e-15 {
                    continue;
                }
                let yk = yk_b2_cache.entry((ch.core_idx, k)).or_insert_with(|| {
                    let prod_b2: Vec<f64> =
                        (0..nq).map(|i| ob.p[i] * v2.p[i] + ob.q[i] * v2.q[i]).collect();
                    df.grid.coulomb_potential_l(k, &prod_b2)
                });
                for iq in 0..nq {
                    let f = coef * yk[iq];
                    even_p[iq] -= f * ch.u_p[iq];
                    even_q[iq] -= f * ch.u_q[iq];
                }
                if has_odd && !ch.v_p.is_empty() {
                    for iq in 0..nq {
                        let f = coef * yk[iq];
                        odd_p[iq] -= f * ch.v_p[iq];
                        odd_q[iq] -= f * ch.v_q[iq];
                    }
                }
            }

            // Crossed-order Y block: enters d_+ as -K_Y[u_+], and d_- as +K_Y[v]
            let ky_lo = l1.abs_diff(ob.l).max(v2.l.abs_diff(ch.lp));
            let ky_hi = (l1 + ob.l).min(v2.l + ch.lp).min(k_max_g);
            let mut prod_u2: Option<Vec<f64>> = None;
            let mut prod_v2: Option<Vec<f64>> = None;
            for k in ky_lo..=ky_hi {
                if !(l1 + ob.l + k).is_multiple_of(2) || !(v2.l + ch.lp + k).is_multiple_of(2) {
                    continue;
                }
                let w6 = wigner6j(j1, self.rank_l as f64, v2.j, ch.jp, k as f64, ob.j);
                if w6 == 0.0 {
                    continue;
                }
                let ph = if (k + self.rank_l + 1).is_multiple_of(2) { 1.0 } else { -1.0 };
                let coef =
                    ph * w6 * ck_j(l1, j1, ob.l, ob.j, k) * ck_j(ch.lp, ch.jp, v2.l, v2.j, k);
                if coef.abs() < 1.0e-15 {
                    continue;
                }
                let p_u2 = prod_u2.get_or_insert_with(|| {
                    (0..nq).map(|i| ch.u_p[i] * v2.p[i] + ch.u_q[i] * v2.q[i]).collect()
                });
                let yk_u = df.grid.coulomb_potential_l(k, p_u2);
                for iq in 0..nq {
                    let f = coef * yk_u[iq];
                    even_p[iq] -= f * ob.p[iq];
                    even_q[iq] -= f * ob.q[iq];
                }
                if has_odd && !ch.v_p.is_empty() {
                    let p_v2 = prod_v2.get_or_insert_with(|| {
                        (0..nq).map(|i| ch.v_p[i] * v2.p[i] + ch.v_q[i] * v2.q[i]).collect()
                    });
                    let yk_v = df.grid.coulomb_potential_l(k, p_v2);
                    for iq in 0..nq {
                        let f = coef * yk_v[iq];
                        odd_p[iq] += f * ob.p[iq];
                        odd_q[iq] += f * ob.q[iq];
                    }
                }
            }
        }
        ((even_p, even_q), (odd_p, odd_q))
    }

    /// Evaluate the exact 4-component RPA-screened reduced multipole matrix element
    /// `<v1 || T_RPA^{(L)}(omega) || v2>` (`e a0^L`) between any two Dirac spinors `v1` and `v2`.
    pub fn reduced_matrix_element(
        &self,
        df: &DiracFockAtom,
        v1: &DiracSpinor,
        v2: &DiracSpinor,
    ) -> f64 {
        let (eff_p, eff_q) = self.apply_to_spinor(df, v1.l, v1.j, v2);
        let mut total = 0.0;
        for iq in 0..df.grid.n_quad() {
            total += df.grid.w[iq] * (v1.p[iq] * eff_p[iq] + v1.q[iq] * eff_q[iq]);
        }
        total
    }

    /// Four-component valence-core Pauli-blocking polarizability counterterm at imaginary
    /// frequency `omega = i * xi_au` (`a0^3`) for a single occupied valence orbital `v` (`rank_l == 1`),
    /// including both frequency-even `d_+` and frequency-odd exchange `d_-` parts of full TDHF-RPA:
    /// `Delta alpha_vc(i*xi) = -(2 / (3 (2 j_v + 1))) sum_{c in core} d_bare * [de * d_+ + xi * d_-] / (de^2 + xi^2)`.
    pub fn delta_alpha_vc_imag_au(&self, df: &DiracFockAtom, v: &DiracSpinor, xi_au: f64) -> f64 {
        assert_eq!(self.rank_l, 1);
        let pref = 2.0 / (3.0 * (2.0 * v.j + 1.0));
        let xi2 = xi_au * xi_au;
        let mut dvc = 0.0;
        let mut chan_cache: BTreeMap<(usize, i32), EvenOddSpinorVec> = BTreeMap::new();
        for oc in &df.core_orbitals {
            if v.l.abs_diff(oc.l) != 1 || (v.j - oc.j).abs() > 1.0 + 1.0e-9 {
                continue;
            }
            let de = v.energy_au - oc.energy_au;
            let denom = de * de + xi2;
            if denom.abs() < 1.0e-12 {
                continue;
            }
            let key = (oc.l, oc.kappa);
            let ((ep, eq), (op, oq)) = chan_cache
                .entry(key)
                .or_insert_with(|| self.apply_to_spinor_even_odd(df, oc.l, oc.j, v));
            let d_bare = df.reduced_e1_df(oc, v);
            let mut d_plus = 0.0;
            let mut d_odd = 0.0;
            for iq in 0..df.grid.n_quad() {
                d_plus += df.grid.w[iq] * (oc.p[iq] * ep[iq] + oc.q[iq] * eq[iq]);
                d_odd += df.grid.w[iq] * (oc.p[iq] * op[iq] + oc.q[iq] * oq[iq]);
            }
            dvc -= pref * d_bare * (de * d_plus + xi_au * d_odd) / denom;
        }
        dvc
    }

    /// Four-component valence-core Pauli-blocking polarizability counterterm `Delta alpha_vc(omega)`
    /// (`a0^3`) for a single occupied valence orbital `v` (`rank_l == 1`):
    /// `Delta alpha_vc = -(2 / (3 (2 j_v + 1))) sum_{c in core} (e_v - e_c) <c||d||v><c||d_RPA||v> / ((e_v - e_c)^2 - w^2)`.
    pub fn delta_alpha_vc_au(&self, df: &DiracFockAtom, v: &DiracSpinor) -> f64 {
        self.delta_alpha_vc_excluding_au(df, v, &[])
    }

    /// Same as [`Self::delta_alpha_vc_au`], skipping open core shells `(n, l)` whose transitions
    /// into `v` were already excluded from the core RPA response.
    pub fn delta_alpha_vc_excluding_au(
        &self,
        df: &DiracFockAtom,
        v: &DiracSpinor,
        excluded_core_shells: &[(usize, usize)],
    ) -> f64 {
        assert_eq!(self.rank_l, 1);
        let pref = 2.0 / (3.0 * (2.0 * v.j + 1.0));
        let w2 = self.omega_au * self.omega_au;
        let mut dvc = 0.0;
        for oc in &df.core_orbitals {
            if excluded_core_shells.contains(&(oc.n, oc.l)) {
                continue;
            }
            if v.l.abs_diff(oc.l) != 1 || (v.j - oc.j).abs() > 1.0 + 1.0e-9 {
                continue;
            }
            let de = v.energy_au - oc.energy_au;
            let denom = de * de - w2;
            if denom.abs() < 1.0e-12 {
                continue;
            }
            let d_bare = df.reduced_e1_df(oc, v);
            let d_rpa = self.reduced_matrix_element(df, oc, v);
            dvc -= pref * de * d_bare * d_rpa / denom;
        }
        dvc
    }
}

/// Evaluate the 4c DF+RPA static valence polarizability of valence orbital `v` by summing
/// over all positive-energy virtual states in dipole-allowed channels, plus `alpha_core + delta_alpha_vc`.
pub fn static_pol_df_rpa_4c(df: &DiracFockAtom, rpa: &Rpa4cSolution, v: &DiracSpinor) -> f64 {
    assert_eq!(rpa.rank_l, 1, "static_pol_df_rpa_4c requires L=1 dipole RPA solution");
    assert!(
        rpa.omega_au.abs() < 1.0e-12,
        "static_pol_df_rpa_4c requires static omega_au == 0, got {}",
        rpa.omega_au
    );
    let pref = 2.0 / (3.0 * (2.0 * v.j + 1.0));
    let mut alpha_v = 0.0;
    for (&kap, spec) in &df.spectrum {
        let lp = crate::dcb::bspline::l_from_kappa(kap);
        let jp = crate::dcb::bspline::j_from_kappa(kap);
        if lp.abs_diff(v.l) != 1 || (jp - v.j).abs() > 1.0 + 1.0e-9 {
            continue;
        }
        let n_occ = *df.n_core_by_kappa.get(&kap).unwrap_or(&0);
        for m in spec.iter().skip(n_occ) {
            let de = m.energy_au - v.energy_au;
            if de.abs() < 1.0e-10 {
                continue;
            }
            let d_bare = df.reduced_e1_df(m, v);
            let d_rpa = rpa.reduced_matrix_element(df, m, v);
            alpha_v += pref * d_bare * d_rpa / de;
        }
    }
    alpha_v + rpa.alpha_core_au + rpa.delta_alpha_vc_au(df, v)
}

#[derive(Debug, Clone)]
struct Rpa4cPairMeta {
    core_idx: usize,
    lp: usize,
    jp: f64,
    kap: i32,
    c_l: f64,
}

type Rpa4cYPairCouplings = Vec<(usize, Vec<(usize, f64)>)>;

struct RpaVirtual<'a> {
    energy_au: f64,
    p: &'a [f64],
    q: &'a [f64],
}

/// Reusable precomputed workspace for multi-frequency (real `omega` or imaginary `i * xi`)
/// four-component relativistic TDHF-RPA solves on a converged [`DiracFockAtom`].
///
/// Precomputes all core-virtual channel pairs, static core-core Coulomb potentials, collapsed
/// `X`-block exchange kernels, and `Y`-block angular couplings once, then supports fast
/// warm-started frequency sweeps (e.g., 48-64 Gauss-Legendre imaginary-frequency Casimir-Polder
/// quadrature nodes for ab initio ground-state `C6`).
pub struct Rpa4cWorkspace<'a> {
    gaunt: Option<Vec<Vec<gaunt::Coupling>>>,
    df: &'a DiracFockAtom,
    rank_l: usize,
    virt_by_kap: BTreeMap<i32, Vec<RpaVirtual<'a>>>,
    pairs: Vec<Rpa4cPairMeta>,
    radial_field: Vec<f64>,
    magnetic: bool,
    x_kernels: Vec<Vec<(usize, Vec<f64>)>>,
    y_couplings: Vec<Rpa4cYPairCouplings>,
}

impl<'a> Rpa4cWorkspace<'a> {
    /// Precompute all frequency-independent four-component TDHF-RPA kernels for multipole rank
    /// `rank_l` (`1` = E1 dipole, `2` = E2 quadrupole).
    pub fn new(df: &'a DiracFockAtom, rank_l: usize) -> Self {
        assert!(rank_l == 1 || rank_l == 2, "Only L=1 (E1) and L=2 (E2) RPA supported");
        let field = df.grid.r.iter().map(|&r| r.powi(rank_l as i32)).collect();
        Self::with_field(df, rank_l, field, false)
    }

    /// Static, parity-even M1 response driven by F(r)/r².
    pub(super) fn solve_m1(df: &'a DiracFockAtom, field: Vec<f64>) -> Rpa4cSolution {
        Self::with_field(df, 1, field, true).solve_real(0.0, None)
    }

    fn with_field(
        df: &'a DiracFockAtom,
        rank_l: usize,
        radial_field: Vec<f64>,
        magnetic: bool,
    ) -> Self {
        let virt_by_kap = df
            .spectrum
            .iter()
            .map(|(&kap, spec)| {
                let occupied = df.n_core_by_kappa.get(&kap).copied().unwrap_or(0);
                let virtuals = spec
                    .iter()
                    .skip(occupied)
                    .map(|v| RpaVirtual { energy_au: v.energy_au, p: &v.p, q: &v.q })
                    .collect();
                (kap, virtuals)
            })
            .collect();
        let core_ids: Vec<usize> = (0..df.core_orbitals.len()).collect();
        Self::with_orbitals(df, rank_l, radial_field, magnetic, &core_ids, virt_by_kap)
    }

    fn with_orbitals(
        df: &'a DiracFockAtom,
        rank_l: usize,
        radial_field: Vec<f64>,
        magnetic: bool,
        core_ids: &[usize],
        virt_by_kap: BTreeMap<i32, Vec<RpaVirtual<'a>>>,
    ) -> Self {
        let nq = df.grid.n_quad();
        let mut pairs: Vec<Rpa4cPairMeta> = Vec::new();
        for &core_idx in core_ids {
            let core = &df.core_orbitals[core_idx];
            for (&kap, virtuals) in &virt_by_kap {
                if virtuals.is_empty() {
                    continue;
                }
                let (lp, jp) = (l_from_kappa(kap), j_from_kappa(kap));
                let c_l = if magnetic {
                    super::hyperfine::m1_angular(kap, core.kappa)
                } else {
                    ck_j(lp, jp, core.l, core.j, rank_l)
                };
                if c_l.abs() > 1.0e-14 {
                    pairs.push(Rpa4cPairMeta { core_idx, lp, jp, kap, c_l });
                }
            }
        }

        // Preserve (core, l', j') ordering for electric warm starts from Rpa4cSolution.
        pairs.sort_by_key(|pc| (pc.core_idx, pc.lp, pc.kap.unsigned_abs()));

        let n_pairs = pairs.len();
        let k_max_g = df.g_w.len() - 1;
        let mut yk_core_cache: BTreeMap<(usize, usize, usize), Vec<f64>> = BTreeMap::new();
        for (pos, &a) in core_ids.iter().enumerate() {
            let oa = &df.core_orbitals[a];
            for &b in &core_ids[pos..] {
                let ob = &df.core_orbitals[b];
                let k_lo = oa.l.abs_diff(ob.l);
                let k_hi = (oa.l + ob.l).min(k_max_g);
                let prod_ba: Vec<f64> =
                    (0..nq).map(|i| ob.p[i] * oa.p[i] + ob.q[i] * oa.q[i]).collect();
                for k in k_lo..=k_hi {
                    if !(oa.l + ob.l + k).is_multiple_of(2) {
                        continue;
                    }
                    let yk = df.grid.coulomb_potential_l(k, &prod_ba);
                    yk_core_cache.insert((a, b, k), yk);
                }
            }
        }

        let x_kernels: Vec<Vec<(usize, Vec<f64>)>> = (0..n_pairs)
            .into_par_iter()
            .map(|idx| {
                let pc = &pairs[idx];
                let oa = &df.core_orbitals[pc.core_idx];
                let mut list = Vec::new();
                for (idx2, pc2) in pairs.iter().enumerate() {
                    let ob = &df.core_orbitals[pc2.core_idx];
                    let kx_lo = pc.lp.abs_diff(pc2.lp).max(oa.l.abs_diff(ob.l));
                    let kx_hi = (pc.lp + pc2.lp).min(oa.l + ob.l).min(k_max_g);
                    let mut kern = Vec::new();
                    let (a_lo, b_hi) = if pc.core_idx <= pc2.core_idx {
                        (pc.core_idx, pc2.core_idx)
                    } else {
                        (pc2.core_idx, pc.core_idx)
                    };
                    for k in kx_lo..=kx_hi {
                        if !(pc.lp + pc2.lp + k).is_multiple_of(2)
                            || !(oa.l + ob.l + k).is_multiple_of(2)
                        {
                            continue;
                        }
                        let w6 = wigner6j(pc.jp, rank_l as f64, oa.j, ob.j, k as f64, pc2.jp);
                        if w6 == 0.0 {
                            continue;
                        }
                        let p_int = (pc2.jp + ob.j + (k + rank_l) as f64).round() as i32;
                        let ph = if p_int.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
                        let coef_x = ph
                            * w6
                            * ck_j(pc.lp, pc.jp, pc2.lp, pc2.jp, k)
                            * ck_j(ob.l, ob.j, oa.l, oa.j, k);
                        if coef_x.abs() < 1.0e-15 {
                            continue;
                        }
                        if let Some(yk) = yk_core_cache.get(&(a_lo, b_hi, k)) {
                            if kern.is_empty() {
                                kern = vec![0.0; nq];
                            }
                            for iq in 0..nq {
                                kern[iq] += coef_x * yk[iq];
                            }
                        }
                    }
                    if !kern.is_empty() {
                        list.push((idx2, kern));
                    }
                }
                list
            })
            .collect();

        let y_couplings: Vec<Rpa4cYPairCouplings> = (0..n_pairs)
            .into_par_iter()
            .map(|idx| {
                let pc = &pairs[idx];
                let oa = &df.core_orbitals[pc.core_idx];
                let mut list = Vec::new();
                for (idx2, pc2) in pairs.iter().enumerate() {
                    let ob = &df.core_orbitals[pc2.core_idx];
                    let ky_lo = pc.lp.abs_diff(ob.l).max(oa.l.abs_diff(pc2.lp));
                    let ky_hi = (pc.lp + ob.l).min(oa.l + pc2.lp).min(k_max_g);
                    let mut ks = Vec::new();
                    for k in ky_lo..=ky_hi {
                        if !(pc.lp + ob.l + k).is_multiple_of(2)
                            || !(oa.l + pc2.lp + k).is_multiple_of(2)
                        {
                            continue;
                        }
                        let w6 = wigner6j(pc.jp, rank_l as f64, oa.j, pc2.jp, k as f64, ob.j);
                        if w6 == 0.0 {
                            continue;
                        }
                        let ph = if (k + rank_l + 1).is_multiple_of(2) { 1.0 } else { -1.0 };
                        let coef_y = ph
                            * w6
                            * ck_j(pc.lp, pc.jp, ob.l, ob.j, k)
                            * ck_j(pc2.lp, pc2.jp, oa.l, oa.j, k);
                        if coef_y.abs() >= 1.0e-15 {
                            ks.push((k, coef_y));
                        }
                    }
                    if !ks.is_empty() {
                        list.push((idx2, ks));
                    }
                }
                list
            })
            .collect();

        Self {
            gaunt: None,
            df,
            rank_l,
            virt_by_kap,
            pairs,
            radial_field,
            magnetic,
            x_kernels,
            y_couplings,
        }
    }

    pub(super) fn is_dipole_for(&self, df: &DiracFockAtom) -> bool {
        !self.magnetic && self.rank_l == 1 && std::ptr::eq(self.df, df)
    }

    /// Include the residual two-body Gaunt interaction on the supplied reference.
    pub fn new_with_gaunt(df: &'a DiracFockAtom, rank_l: usize) -> Self {
        let mut ws = Self::new(df, rank_l);
        ws.enable_gaunt();
        ws
    }

    fn enable_gaunt(&mut self) {
        let df = self.df;
        let rank_l = self.rank_l;
        self.gaunt = Some(
            self.pairs
                .par_iter()
                .map(|i| {
                    self.pairs
                        .iter()
                        .map(|u| {
                            gaunt::Coupling::new(
                                rank_l,
                                i.kap,
                                df.core_orbitals[i.core_idx].kappa,
                                u.kap,
                                df.core_orbitals[u.core_idx].kappa,
                            )
                            .cache_exchange_x(
                                &df.grid,
                                &df.core_orbitals[i.core_idx],
                                &df.core_orbitals[u.core_idx],
                            )
                        })
                        .collect()
                })
                .collect(),
        );
    }

    /// Solve exact coupled full-exchange 4c TDHF-RPA for squared frequency `w2`
    /// (`+omega^2` real, `-xi^2` imaginary), optionally warm-started from a nearby [`Rpa4cSolution`].
    pub fn solve_w2(
        &self,
        w2: f64,
        omega_label: f64,
        warm: Option<&Rpa4cSolution>,
    ) -> Rpa4cSolution {
        let df = self.df;
        let rank_l = self.rank_l;
        let nq = df.grid.n_quad();
        let n_pairs = self.pairs.len();
        let is_imag = w2 < 0.0;
        let sigma = w2.abs().sqrt();
        let sign_w2 = if is_imag { -1.0 } else { 1.0 };
        let has_freq = sigma > 1.0e-15;
        if n_pairs == 0 {
            return Rpa4cSolution {
                residual_gaunt: self.gaunt.is_some(),
                rank_l,
                omega_au: omega_label,
                is_imag,
                alpha_core_au: 0.0,
                beta_core_au: 0.0,
                dv_dir: vec![0.0; nq],
                channels: Vec::new(),
                converged: true,
                iterations: 0,
                final_residual: 0.0,
            };
        }

        let two_over_2l1 = 2.0 / ((2 * rank_l + 1) as f64);
        let mut u_p: Vec<Vec<f64>> = vec![vec![0.0; nq]; n_pairs];
        let mut u_q: Vec<Vec<f64>> = vec![vec![0.0; nq]; n_pairs];
        let mut v_p: Vec<Vec<f64>> = vec![vec![0.0; nq]; n_pairs];
        let mut v_q: Vec<Vec<f64>> = vec![vec![0.0; nq]; n_pairs];
        let mut has_warm = false;
        if let Some(prev) = warm {
            if prev.rank_l == rank_l && prev.channels.len() == n_pairs {
                for (idx, ch) in prev.channels.iter().enumerate() {
                    if ch.u_p.len() == nq && ch.u_q.len() == nq {
                        u_p[idx] = ch.u_p.clone();
                        u_q[idx] = ch.u_q.clone();
                    }
                    if has_freq && ch.v_p.len() == nq && ch.v_q.len() == nq {
                        v_p[idx] = ch.v_p.clone();
                        v_q[idx] = ch.v_q.clone();
                    }
                }
                has_warm = true;
            }
        }

        let solve_channel_coupled = |kap: i32,
                                     e_core: f64,
                                     rhs_up: &[f64],
                                     rhs_uq: &[f64],
                                     rhs_vp: &[f64],
                                     rhs_vq: &[f64]|
         -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
            let virts = &self.virt_by_kap[&kap];
            let w_up: Vec<f64> =
                df.grid.w.iter().zip(rhs_up.iter()).map(|(&w, &r)| w * r).collect();
            let w_uq: Vec<f64> =
                df.grid.w.iter().zip(rhs_uq.iter()).map(|(&w, &r)| w * r).collect();
            let (w_vp, w_vq) = if has_freq {
                (
                    df.grid.w.iter().zip(rhs_vp.iter()).map(|(&w, &r)| w * r).collect::<Vec<f64>>(),
                    df.grid.w.iter().zip(rhs_vq.iter()).map(|(&w, &r)| w * r).collect::<Vec<f64>>(),
                )
            } else {
                (Vec::new(), Vec::new())
            };
            let mut sol_up = vec![0.0; nq];
            let mut sol_uq = vec![0.0; nq];
            let mut sol_vp = vec![0.0; nq];
            let mut sol_vq = vec![0.0; nq];
            for vm in virts {
                let de = vm.energy_au - e_core;
                let denom = de * de - w2;
                if denom.abs() < 1.0e-12 {
                    continue;
                }
                let mut ov_u = 0.0;
                for ((&vp, &wp), (&vq, &wq)) in
                    vm.p.iter().zip(w_up.iter()).zip(vm.q.iter().zip(w_uq.iter()))
                {
                    ov_u += vp * wp + vq * wq;
                }
                if has_freq {
                    let mut ov_v = 0.0;
                    for ((&vp, &wp), (&vq, &wq)) in
                        vm.p.iter().zip(w_vp.iter()).zip(vm.q.iter().zip(w_vq.iter()))
                    {
                        ov_v += vp * wp + vq * wq;
                    }
                    let fac_u = (de * ov_u + sign_w2 * sigma * ov_v) / denom;
                    let fac_v = (sigma * ov_u + de * ov_v) / denom;
                    for iq in 0..nq {
                        sol_up[iq] += fac_u * vm.p[iq];
                        sol_uq[iq] += fac_u * vm.q[iq];
                        sol_vp[iq] += fac_v * vm.p[iq];
                        sol_vq[iq] += fac_v * vm.q[iq];
                    }
                } else {
                    let fac_u = ov_u / de;
                    for (dst, &vp) in sol_up.iter_mut().zip(vm.p.iter()) {
                        *dst += fac_u * vp;
                    }
                    for (dst, &vq) in sol_uq.iter_mut().zip(vm.q.iter()) {
                        *dst += fac_u * vq;
                    }
                }
            }
            (sol_up, sol_uq, sol_vp, sol_vq)
        };

        type RpaState = (Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<Vec<f64>>);
        struct PairUpdate {
            sol_up: Vec<f64>,
            sol_uq: Vec<f64>,
            sol_vp: Vec<f64>,
            sol_vq: Vec<f64>,
            res_up: Vec<f64>,
            res_uq: Vec<f64>,
            res_vp: Vec<f64>,
            res_vq: Vec<f64>,
            du: f64,
        }
        let mut converged = false;
        let mut iterations = 0usize;
        let mut final_residual = 0.0_f64;
        let diis_max = 6usize;
        let mut diis_u: Vec<RpaState> = Vec::with_capacity(diis_max);
        let mut diis_r: Vec<RpaState> = Vec::with_capacity(diis_max);

        let tolerance = if self.magnetic { 1.0e-13 } else { 1.0e-10 };
        for iter in 0..70 {
            iterations = iter + 1;
            let include_ex = iter > 0 || has_warm;
            let mut drho = vec![0.0; nq];
            if include_ex && !self.magnetic {
                for (idx, pc) in self.pairs.iter().enumerate() {
                    let oa = &df.core_orbitals[pc.core_idx];
                    for iq in 0..nq {
                        drho[iq] += pc.c_l * (oa.p[iq] * u_p[idx][iq] + oa.q[iq] * u_q[idx][iq]);
                    }
                }
            }
            let dv_dir: Vec<f64> = if include_ex && !self.magnetic {
                df.grid
                    .coulomb_potential_l(rank_l, &drho)
                    .into_iter()
                    .map(|v| two_over_2l1 * v)
                    .collect()
            } else {
                vec![0.0; nq]
            };

            let updated: Vec<PairUpdate> = (0..n_pairs)
                .into_par_iter()
                .map(|idx| {
                    let pc = &self.pairs[idx];
                    let oa = &df.core_orbitals[pc.core_idx];
                    let mut rhs_up = vec![0.0; nq];
                    let mut rhs_uq = vec![0.0; nq];
                    let mut rhs_vp = vec![0.0; nq];
                    let mut rhs_vq = vec![0.0; nq];
                    let (p, q) = if self.magnetic { (&oa.q, &oa.p) } else { (&oa.p, &oa.q) };
                    for iq in 0..nq {
                        let f = -pc.c_l * (self.radial_field[iq] + dv_dir[iq]);
                        rhs_up[iq] = f * p[iq];
                        rhs_uq[iq] = f * q[iq];
                    }
                    if include_ex {
                        for (idx2, xk) in &self.x_kernels[idx] {
                            let up_b = &u_p[*idx2];
                            let uq_b = &u_q[*idx2];
                            for iq in 0..nq {
                                let f = xk[iq];
                                rhs_up[iq] += f * up_b[iq];
                                rhs_uq[iq] += f * uq_b[iq];
                            }
                            if has_freq {
                                let vp_b = &v_p[*idx2];
                                let vq_b = &v_q[*idx2];
                                for iq in 0..nq {
                                    let f = xk[iq];
                                    rhs_vp[iq] += f * vp_b[iq];
                                    rhs_vq[iq] += f * vq_b[iq];
                                }
                            }
                        }
                        for (idx2, ks) in &self.y_couplings[idx] {
                            let ob = &df.core_orbitals[self.pairs[*idx2].core_idx];
                            let up_b = &u_p[*idx2];
                            let uq_b = &u_q[*idx2];
                            let prod_ua: Vec<f64> =
                                (0..nq).map(|i| up_b[i] * oa.p[i] + uq_b[i] * oa.q[i]).collect();
                            let prod_va: Vec<f64> = if has_freq {
                                let vp_b = &v_p[*idx2];
                                let vq_b = &v_q[*idx2];
                                (0..nq).map(|i| vp_b[i] * oa.p[i] + vq_b[i] * oa.q[i]).collect()
                            } else {
                                Vec::new()
                            };
                            for &(k, coef_y) in ks {
                                let yk_u = df.grid.coulomb_potential_l(k, &prod_ua);
                                for iq in 0..nq {
                                    let f = coef_y * yk_u[iq];
                                    rhs_up[iq] += f * ob.p[iq];
                                    rhs_uq[iq] += f * ob.q[iq];
                                }
                                if has_freq {
                                    let yk_v = df.grid.coulomb_potential_l(k, &prod_va);
                                    for iq in 0..nq {
                                        let f = coef_y * yk_v[iq];
                                        rhs_vp[iq] -= f * ob.p[iq];
                                        rhs_vq[iq] -= f * ob.q[iq];
                                    }
                                }
                            }
                        }
                    }
                    if let Some(kernels) = self.gaunt.as_ref().filter(|_| include_ex) {
                        for (j, kernel) in kernels[idx].iter().enumerate() {
                            let b = &df.core_orbitals[self.pairs[j].core_idx];
                            kernel.add(
                                &df.grid,
                                (&oa.p, &oa.q),
                                (&b.p, &b.q),
                                (&u_p[j], &u_q[j]),
                                false,
                                -1.0,
                                &mut rhs_up,
                                &mut rhs_uq,
                            );
                            if has_freq {
                                kernel.add(
                                    &df.grid,
                                    (&oa.p, &oa.q),
                                    (&b.p, &b.q),
                                    (&v_p[j], &v_q[j]),
                                    true,
                                    -1.0,
                                    &mut rhs_vp,
                                    &mut rhs_vq,
                                );
                            }
                        }
                    }
                    let (sol_up, sol_uq, sol_vp, sol_vq) = solve_channel_coupled(
                        pc.kap,
                        oa.energy_au,
                        &rhs_up,
                        &rhs_uq,
                        &rhs_vp,
                        &rhs_vq,
                    );
                    let mut res_up = vec![0.0; nq];
                    let mut res_uq = vec![0.0; nq];
                    let mut res_vp = vec![0.0; nq];
                    let mut res_vq = vec![0.0; nq];
                    let mut diff2 = 0.0;
                    for iq in 0..nq {
                        let dup = sol_up[iq] - u_p[idx][iq];
                        let duq = sol_uq[iq] - u_q[idx][iq];
                        res_up[iq] = dup;
                        res_uq[iq] = duq;
                        let mut d2 = dup * dup + duq * duq;
                        if has_freq {
                            let dvp = sol_vp[iq] - v_p[idx][iq];
                            let dvq = sol_vq[iq] - v_q[idx][iq];
                            res_vp[iq] = dvp;
                            res_vq[iq] = dvq;
                            d2 += dvp * dvp + dvq * dvq;
                        }
                        diff2 += df.grid.w[iq] * d2;
                    }
                    PairUpdate {
                        sol_up,
                        sol_uq,
                        sol_vp,
                        sol_vq,
                        res_up,
                        res_uq,
                        res_vp,
                        res_vq,
                        du: diff2.sqrt(),
                    }
                })
                .collect();

            let mut raw_up = Vec::with_capacity(n_pairs);
            let mut raw_uq = Vec::with_capacity(n_pairs);
            let mut raw_vp = Vec::with_capacity(n_pairs);
            let mut raw_vq = Vec::with_capacity(n_pairs);
            let mut res_up = Vec::with_capacity(n_pairs);
            let mut res_uq = Vec::with_capacity(n_pairs);
            let mut res_vp = Vec::with_capacity(n_pairs);
            let mut res_vq = Vec::with_capacity(n_pairs);
            let mut max_du = 0.0_f64;
            for upd in updated {
                max_du = max_du.max(upd.du);
                raw_up.push(upd.sol_up);
                raw_uq.push(upd.sol_uq);
                raw_vp.push(upd.sol_vp);
                raw_vq.push(upd.sol_vq);
                res_up.push(upd.res_up);
                res_uq.push(upd.res_uq);
                res_vp.push(upd.res_vp);
                res_vq.push(upd.res_vq);
            }

            final_residual = max_du;
            if (has_warm || iter >= 2) && max_du < tolerance {
                u_p = raw_up;
                u_q = raw_uq;
                v_p = raw_vp;
                v_q = raw_vq;
                converged = true;
                break;
            }

            if iter == 0 && !has_warm {
                u_p = raw_up;
                u_q = raw_uq;
                v_p = raw_vp;
                v_q = raw_vq;
            } else {
                if diis_u.len() >= diis_max {
                    diis_u.remove(0);
                    diis_r.remove(0);
                }
                diis_u.push((raw_up.clone(), raw_uq.clone(), raw_vp.clone(), raw_vq.clone()));
                diis_r.push((res_up, res_uq, res_vp, res_vq));

                let m = diis_u.len();
                let mut extrapolated: Option<RpaState> = None;
                if m >= 2 {
                    let mut b_mat = Mat::<f64>::zeros(m + 1, m + 1);
                    let mut rhs = Col::<f64>::zeros(m + 1);
                    for (i, ri) in diis_r.iter().enumerate() {
                        for (j, rj) in diis_r.iter().enumerate().skip(i) {
                            let mut dot = 0.0;
                            for p_idx in 0..n_pairs {
                                let rpi = &ri.0[p_idx];
                                let rqi = &ri.1[p_idx];
                                let rpj = &rj.0[p_idx];
                                let rqj = &rj.1[p_idx];
                                for iq in 0..nq {
                                    dot += df.grid.w[iq] * (rpi[iq] * rpj[iq] + rqi[iq] * rqj[iq]);
                                }
                                if has_freq {
                                    let rvpi = &ri.2[p_idx];
                                    let rvqi = &ri.3[p_idx];
                                    let rvpj = &rj.2[p_idx];
                                    let rvqj = &rj.3[p_idx];
                                    for iq in 0..nq {
                                        dot += df.grid.w[iq]
                                            * (rvpi[iq] * rvpj[iq] + rvqi[iq] * rvqj[iq]);
                                    }
                                }
                            }
                            b_mat[(i, j)] = dot;
                            b_mat[(j, i)] = dot;
                        }
                        b_mat[(i, m)] = -1.0;
                        b_mat[(m, i)] = -1.0;
                    }
                    rhs[m] = -1.0;
                    if let Some(sol) = crate::linalg::lu_solve_vec(&b_mat, &rhs) {
                        let sol_slice = crate::linalg::col_as_slice(&sol);
                        let max_c =
                            sol_slice[..m].iter().copied().map(f64::abs).fold(0.0_f64, f64::max);
                        if max_c.is_finite() && max_c < 25.0 {
                            let mut next_up = vec![vec![0.0; nq]; n_pairs];
                            let mut next_uq = vec![vec![0.0; nq]; n_pairs];
                            let mut next_vp = vec![vec![0.0; nq]; n_pairs];
                            let mut next_vq = vec![vec![0.0; nq]; n_pairs];
                            for (ui, &ci) in diis_u.iter().zip(sol_slice.iter()) {
                                for p_idx in 0..n_pairs {
                                    for iq in 0..nq {
                                        next_up[p_idx][iq] += ci * ui.0[p_idx][iq];
                                        next_uq[p_idx][iq] += ci * ui.1[p_idx][iq];
                                        if has_freq {
                                            next_vp[p_idx][iq] += ci * ui.2[p_idx][iq];
                                            next_vq[p_idx][iq] += ci * ui.3[p_idx][iq];
                                        }
                                    }
                                }
                            }
                            extrapolated = Some((next_up, next_uq, next_vp, next_vq));
                        }
                    }
                }
                if let Some((nup, nuq, nvp, nvq)) = extrapolated {
                    u_p = nup;
                    u_q = nuq;
                    v_p = nvp;
                    v_q = nvq;
                } else {
                    let mix = 0.6;
                    for p_idx in 0..n_pairs {
                        for iq in 0..nq {
                            u_p[p_idx][iq] = (1.0 - mix) * u_p[p_idx][iq] + mix * raw_up[p_idx][iq];
                            u_q[p_idx][iq] = (1.0 - mix) * u_q[p_idx][iq] + mix * raw_uq[p_idx][iq];
                            if has_freq {
                                v_p[p_idx][iq] =
                                    (1.0 - mix) * v_p[p_idx][iq] + mix * raw_vp[p_idx][iq];
                                v_q[p_idx][iq] =
                                    (1.0 - mix) * v_q[p_idx][iq] + mix * raw_vq[p_idx][iq];
                            }
                        }
                    }
                }
            }
        }

        let (dv_dir, alpha_core, beta_core) = if self.magnetic {
            (vec![0.0; nq], 0.0, 0.0)
        } else {
            let mut drho = vec![0.0; nq];
            let mut beta_core = 0.0;
            for (idx, pc) in self.pairs.iter().enumerate() {
                let oa = &df.core_orbitals[pc.core_idx];
                for iq in 0..nq {
                    drho[iq] += pc.c_l * (oa.p[iq] * u_p[idx][iq] + oa.q[iq] * u_q[idx][iq]);
                    beta_core += (1.0 / 3.0)
                        * df.grid.w[iq]
                        * (u_p[idx][iq] * u_p[idx][iq] + u_q[idx][iq] * u_q[idx][iq]);
                }
            }
            let phi_dir = df.grid.coulomb_potential_l(rank_l, &drho);
            let dv_dir = phi_dir.iter().map(|&v| two_over_2l1 * v).collect();
            let alpha_core: f64 = df
                .grid
                .w
                .iter()
                .zip(self.radial_field.iter().zip(drho.iter()))
                .map(|(&w, (&rp, &dr))| -two_over_2l1 * w * rp * dr)
                .sum();
            (dv_dir, alpha_core, beta_core)
        };

        let channels = self
            .pairs
            .iter()
            .zip(u_p.into_iter().zip(u_q).zip(v_p.into_iter().zip(v_q)))
            .map(|(pc, ((up, uq), (vp, vq)))| Rpa4cChannel {
                core_idx: pc.core_idx,
                lp: pc.lp,
                jp: pc.jp,
                kappa_p: pc.kap,
                u_p: up,
                u_q: uq,
                v_p: vp,
                v_q: vq,
            })
            .collect();

        Rpa4cSolution {
            residual_gaunt: self.gaunt.is_some(),
            rank_l,
            omega_au: omega_label,
            is_imag,
            alpha_core_au: alpha_core,
            beta_core_au: beta_core,
            dv_dir,
            channels,
            converged,
            iterations,
            final_residual,
        }
    }

    /// Solve coupled 4c TDHF-RPA at real frequency `omega_au`.
    pub fn solve_real(&self, omega_au: f64, warm: Option<&Rpa4cSolution>) -> Rpa4cSolution {
        self.solve_w2(omega_au * omega_au, omega_au, warm)
    }

    /// Solve coupled 4c TDHF-RPA at imaginary frequency `omega = i * xi_au` (pole-free, strictly real).
    pub fn solve_imag(&self, xi_au: f64, warm: Option<&Rpa4cSolution>) -> Rpa4cSolution {
        self.solve_w2(-(xi_au * xi_au), xi_au, warm)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dcb::dirac_fock::DcbConfig;

    #[test]
    fn rpa4c_core_polarizabilities_and_cs_6s_6p1_amplitude_match_primary_tables() {
        // Safronova et al. (1999) Table IX closed-core RPA dipole polarizabilities:
        // Rb+ = 9.08, Cs+ = 15.8, Fr+ = 20.4 a0^3
        // Roberts et al. (2022) Table IV Cs 6p1/2 - 6s:
        // |RHF| = 5.2777, delta_RPA = -0.3030 at transition frequency
        let checks = [
            (37u32, 87u32, 9.08_f64, 0.08_f64),
            (55u32, 133u32, 15.8_f64, 0.15_f64),
            (87u32, 223u32, 20.4_f64, 0.25_f64),
        ];

        for (z, a_num, ref_alpha, tol) in checks {
            let mut cfg = DcbConfig::coulomb_only(z, Some(a_num), 1);
            cfg.l_max = 3;
            cfg.n_spans = 42;
            cfg.r_max = 50.0;
            let df = DiracFockAtom::solve(cfg);
            let rpa0 = Rpa4cSolution::solve(&df, 1, 0.0);

            assert!(
                (rpa0.alpha_core_au - ref_alpha).abs() < tol,
                "Z={z} core 4c RPA alpha_d = {:.4} a0^3 (ref {ref_alpha})",
                rpa0.alpha_core_au
            );

            // Check Hermitian symmetry <v1 || d_RPA || v2> == (-1)^{j1 - j2} <v2 || d_RPA || v1>
            let vs = df.lowest_valence(0, 0.5).unwrap();
            let vp1 = df.lowest_valence(1, 0.5).unwrap();
            let vp3 = df.lowest_valence(1, 1.5).unwrap();
            let d_sp3 = rpa0.reduced_matrix_element(&df, vs, vp3);
            let d_p3s = rpa0.reduced_matrix_element(&df, vp3, vs);
            assert!(
                (d_sp3 + d_p3s).abs() < 1.0e-10,
                "4c RPA symmetry violation for s-p3/2: {d_sp3} vs {d_p3s}"
            );

            if z == 55 {
                let omega_d1 = (vp1.energy_au - vs.energy_au).abs();
                let rpa_d1 = Rpa4cSolution::solve(&df, 1, omega_d1);
                let d_rhf = df.reduced_e1_df(vp1, vs);
                let d_rpa = rpa_d1.reduced_matrix_element(&df, vp1, vs);
                let delta_rpa = d_rpa.abs() - d_rhf.abs();
                assert!(
                    (d_rhf.abs() - 5.2777).abs() < 0.004,
                    "Cs 6p1/2-6s |RHF| = {:.5} (Roberts Table IV: 5.2777)",
                    d_rhf.abs()
                );
                assert!(
                    (delta_rpa - (-0.3030)).abs() < 0.008,
                    "Cs 6p1/2-6s delta_RPA = {delta_rpa:+.5} (Roberts Table IV: -0.3030)"
                );
            }
        }
    }

    #[test]
    fn rpa4c_quadrupole_e2_static_pol_and_hydrogen_empty_core() {
        // 1. Empty-core 1H: zero core response, converged immediately, exact ~4.50 a0^3 polarizability
        let mut h_cfg = DcbConfig::coulomb_only(1, Some(1), 1);
        h_cfg.l_max = 2;
        h_cfg.n_spans = 24;
        h_cfg.r_max = 35.0;
        let df_h = DiracFockAtom::solve(h_cfg);
        assert!(df_h.scf_converged && df_h.scf_iterations == 0);
        let rpa_h = Rpa4cSolution::solve(&df_h, 1, 0.0);
        assert!(rpa_h.converged && rpa_h.channels.is_empty() && rpa_h.alpha_core_au == 0.0);
        let h_1s = df_h.lowest_valence(0, 0.5).unwrap();
        let alpha_h = static_pol_df_rpa_4c(&df_h, &rpa_h, h_1s);
        assert!((alpha_h - 4.5).abs() < 0.01, "1H 4c alpha_0 = {alpha_h:.5} (expected ~4.5)");

        // 2. Quadrupole L=2 RPA on 23Na (10-electron [Ne] core): alpha_2^core > 0 and Hermitian E2
        let mut na_cfg = DcbConfig::coulomb_only(11, Some(23), 1);
        na_cfg.l_max = 3;
        na_cfg.n_spans = 24;
        na_cfg.r_max = 40.0;
        let df_na = DiracFockAtom::solve(na_cfg);
        assert!(
            df_na.scf_converged,
            "Na SCF did not converge in {} iters (final_dv={:.3e})",
            df_na.scf_iterations, df_na.scf_final_dv
        );
        let rpa_e2 = Rpa4cSolution::solve(&df_na, 2, 0.0);
        assert!(rpa_e2.converged, "Na E2 RPA did not converge");
        // Na+ static quadrupole polarizability is ~1.52 a0^5
        assert!(
            rpa_e2.alpha_core_au > 1.2 && rpa_e2.alpha_core_au < 1.9,
            "Na+ alpha_2^core = {:.4} a0^5 (expected ~1.52)",
            rpa_e2.alpha_core_au
        );
        let vs = df_na.lowest_valence(0, 0.5).unwrap();
        let vd5 = df_na.lowest_valence(2, 2.5).unwrap();
        let q_sd = rpa_e2.reduced_matrix_element(&df_na, vs, vd5);
        let q_ds = rpa_e2.reduced_matrix_element(&df_na, vd5, vs);
        assert!(q_sd.abs() > 10.0, "Na 3s-3d5/2 E2 should be nonzero: {q_sd}");
        assert!(
            (q_sd - q_ds).abs() < 1.0e-10,
            "E2 Hermitian symmetry violation (j_s=1/2, j_d=5/2 => (-1)^2 = +1): {q_sd} vs {q_ds}"
        );

        // 3. Verify Rpa4cWorkspace exact match against Rpa4cSolution::solve + warm-start consistency
        //    + delta_alpha_vc_imag_au(0) == delta_alpha_vc_au + apply_to_spinor identity.
        let rpa_e1 = Rpa4cSolution::solve(&df_na, 1, 0.0);
        let ws = Rpa4cWorkspace::new(&df_na, 1);
        let rpa_ws0 = ws.solve_imag(0.0, None);
        assert!(rpa_ws0.converged);
        assert!(
            (rpa_ws0.alpha_core_au - rpa_e1.alpha_core_au).abs() < 1.0e-11,
            "Rpa4cWorkspace(0) mismatch: {} vs {}",
            rpa_ws0.alpha_core_au,
            rpa_e1.alpha_core_au
        );
        let vp1 = df_na.lowest_valence(1, 0.5).unwrap();
        let d_direct = rpa_e1.reduced_matrix_element(&df_na, vp1, vs);
        let d_ws = rpa_ws0.reduced_matrix_element(&df_na, vp1, vs);
        assert!((d_direct - d_ws).abs() < 1.0e-11, "d_direct={d_direct} vs d_ws={d_ws}");
        let dvc_0 = rpa_e1.delta_alpha_vc_au(&df_na, vs);
        let dvc_imag0 = rpa_ws0.delta_alpha_vc_imag_au(&df_na, vs, 0.0);
        assert!((dvc_0 - dvc_imag0).abs() < 1.0e-11, "dvc_0={dvc_0} vs dvc_imag0={dvc_imag0}");

        let rpa_cold = ws.solve_imag(0.35, None);
        let rpa_warm = ws.solve_imag(0.35, Some(&rpa_ws0));
        assert!(rpa_cold.converged && rpa_warm.converged);
        assert!(
            (rpa_cold.alpha_core_au - rpa_warm.alpha_core_au).abs() < 1.0e-10,
            "warm vs cold imag RPA mismatch: {} vs {}",
            rpa_warm.alpha_core_au,
            rpa_cold.alpha_core_au
        );
        assert!(
            rpa_cold.alpha_core_au > 0.0 && rpa_cold.alpha_core_au < rpa_ws0.alpha_core_au,
            "alpha_core(i*xi) must decrease monotonically with xi: {} vs {}",
            rpa_cold.alpha_core_au,
            rpa_ws0.alpha_core_au
        );
    }
}
