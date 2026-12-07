//! Four-component relativistic coupled `j`-subshell TDHF-RPA (direct + exchange)
//! for electric-dipole (`L = 1`) and electric-quadrupole (`L = 2`) external fields,
//! evaluated on the converged DKB Dirac-Fock spectrum (no-pair electron subspace).

use std::collections::BTreeMap;

use colmat::{Col, Mat};

use crate::angular::{ck_j, wigner6j};
use crate::dcb::bspline::{kappa_from_lj, DiracSpinor};
use crate::dcb::dirac_fock::DiracFockAtom;
use crate::par::*;

/// A single converged 4-component core RPA response amplitude `u_{a -> (l', j')}(r) = (u_P, u_Q)`.
#[derive(Debug, Clone)]
pub struct Rpa4cChannel {
    pub core_idx: usize,
    pub lp: usize,
    pub jp: f64,
    pub kappa_p: i32,
    /// Upper component `u_P(r_q)` on quadrature grid.
    pub u_p: Vec<f64>,
    /// Lower component `u_Q(r_q)` on quadrature grid.
    pub u_q: Vec<f64>,
}

/// Converged four-component TDHF-RPA core response for multipole rank `L` (`1` = E1, `2` = E2)
/// at frequency `omega_au`.
#[derive(Debug, Clone)]
pub struct Rpa4cSolution {
    pub rank_l: usize,
    pub omega_au: f64,
    /// Core multipole polarizability `alpha_L^core(omega)` in atomic units (`a0^{2L+1}`).
    pub alpha_core_au: f64,
    /// Non-adiabatic core dipole parameter `beta_core` (meaningful for `L = 1, omega = 0`).
    pub beta_core_au: f64,
    /// Direct induced core screening potential `delta V_dir^{(L)}(r_q)` on quadrature nodes.
    pub dv_dir: Vec<f64>,
    /// Converged coupled core-to-virtual response spinors `u_{a -> gamma}`.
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
                rank_l,
                omega_au,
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
        let two_over_2l1 = 2.0 / ((2 * rank_l + 1) as f64);
        let k_max_g = df.g_w.len() - 1;

        let mut u_p: Vec<Vec<f64>> = vec![vec![0.0; nq]; n_pairs];
        let mut u_q: Vec<Vec<f64>> = vec![vec![0.0; nq]; n_pairs];

        // Precompute spectral resolvent helper: project a radial spinor RHS `(rhs_p, rhs_q)`
        // (already WITHOUT quadrature weights `w`, i.e., `V * psi_a`) onto virtual states `|m>`
        // via `<m | rhs> = sum_iq w[iq] (P_m rhs_p + Q_m rhs_q)`, scale by `de / (de^2 - w^2)`,
        // and reconstruct `(sol_p, sol_q)`.
        let solve_channel = |kap: i32,
                             e_core: f64,
                             skip_range: (usize, usize),
                             rhs_p: &[f64],
                             rhs_q: &[f64]|
         -> (Vec<f64>, Vec<f64>) {
            let virts = &virt_by_kap[&kap];
            let w_rhs_p: Vec<f64> =
                df.grid.w.iter().zip(rhs_p.iter()).map(|(&w, &r)| w * r).collect();
            let w_rhs_q: Vec<f64> =
                df.grid.w.iter().zip(rhs_q.iter()).map(|(&w, &r)| w * r).collect();
            let mut sol_p = vec![0.0; nq];
            let mut sol_q = vec![0.0; nq];
            for (ord, vm) in virts.iter().enumerate() {
                if ord >= skip_range.0 && ord < skip_range.1 {
                    continue;
                }
                let mut ov = 0.0;
                for ((&vp, &wp), (&vq, &wq)) in
                    vm.p.iter().zip(w_rhs_p.iter()).zip(vm.q.iter().zip(w_rhs_q.iter()))
                {
                    ov += vp * wp + vq * wq;
                }
                let de = vm.energy_au - e_core;
                let denom = de * de - w2;
                if denom.abs() < 1.0e-12 {
                    continue;
                }
                let fac = ov * de / denom;
                for (dst, &vp) in sol_p.iter_mut().zip(vm.p.iter()) {
                    *dst += fac * vp;
                }
                for (dst, &vq) in sol_q.iter_mut().zip(vm.q.iter()) {
                    *dst += fac * vq;
                }
            }
            (sol_p, sol_q)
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
        // (equivalent to GMRES on the linear RPA map `u -> T(u)`, converging in ~8-12 iters).
        type RpaState = (Vec<Vec<f64>>, Vec<Vec<f64>>);
        struct PairUpdate {
            sol_p: Vec<f64>,
            sol_q: Vec<f64>,
            res_p: Vec<f64>,
            res_q: Vec<f64>,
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
                    // Driving term: -c_L (r^L + dV_dir) * psi_a
                    let mut rhs_p = vec![0.0; nq];
                    let mut rhs_q = vec![0.0; nq];
                    for iq in 0..nq {
                        let f = -pc.c_l * (r_pow[iq] + dv_dir[iq]);
                        rhs_p[iq] = f * oa.p[iq];
                        rhs_q[iq] = f * oa.q[iq];
                    }

                    // Nonlocal X and Y exchange blocks (matching core_df.rs exact signs verified to 1e-13!)
                    if iter > 0 {
                        for (idx2, xk) in &x_kernels[idx] {
                            let up_b = &u_p[*idx2];
                            let uq_b = &u_q[*idx2];
                            for iq in 0..nq {
                                let f = xk[iq];
                                rhs_p[iq] += f * up_b[iq];
                                rhs_q[iq] += f * uq_b[iq];
                            }
                        }
                        for (idx2, ks) in &y_couplings[idx] {
                            let ob = &df.core_orbitals[pairs[*idx2].core_idx];
                            let up_b = &u_p[*idx2];
                            let uq_b = &u_q[*idx2];
                            let prod_ua: Vec<f64> =
                                (0..nq).map(|i| up_b[i] * oa.p[i] + uq_b[i] * oa.q[i]).collect();
                            for &(k, coef_y) in ks {
                                let yk = df.grid.coulomb_potential_l(k, &prod_ua);
                                for iq in 0..nq {
                                    let f = coef_y * yk[iq];
                                    rhs_p[iq] += f * ob.p[iq];
                                    rhs_q[iq] += f * ob.q[iq];
                                }
                            }
                        }
                    }

                    let skip_range = if excluded_core_shells.contains(&(oa.n, oa.l)) {
                        excluded_ranges_by_kappa.get(&pc.kap).copied().unwrap_or((0, 0))
                    } else {
                        (0, 0)
                    };
                    let (sol_p, sol_q) =
                        solve_channel(pc.kap, oa.energy_au, skip_range, &rhs_p, &rhs_q);
                    let mut res_p = vec![0.0; nq];
                    let mut res_q = vec![0.0; nq];
                    let mut diff2 = 0.0;
                    for iq in 0..nq {
                        let dp = sol_p[iq] - u_p[idx][iq];
                        let dq = sol_q[iq] - u_q[idx][iq];
                        res_p[iq] = dp;
                        res_q[iq] = dq;
                        diff2 += df.grid.w[iq] * (dp * dp + dq * dq);
                    }
                    PairUpdate { sol_p, sol_q, res_p, res_q, du: diff2.sqrt() }
                })
                .collect();

            let mut raw_up = Vec::with_capacity(n_pairs);
            let mut raw_uq = Vec::with_capacity(n_pairs);
            let mut res_up = Vec::with_capacity(n_pairs);
            let mut res_uq = Vec::with_capacity(n_pairs);
            let mut max_du = 0.0_f64;
            for upd in updated {
                max_du = max_du.max(upd.du);
                raw_up.push(upd.sol_p);
                raw_uq.push(upd.sol_q);
                res_up.push(upd.res_p);
                res_uq.push(upd.res_q);
            }

            final_residual = max_du;
            if iter >= 2 && max_du < 1.0e-10 {
                u_p = raw_up;
                u_q = raw_uq;
                converged = true;
                break;
            }

            if iter == 0 {
                u_p = raw_up;
                u_q = raw_uq;
            } else {
                if diis_u.len() >= diis_max {
                    diis_u.remove(0);
                    diis_r.remove(0);
                }
                diis_u.push((raw_up.clone(), raw_uq.clone()));
                diis_r.push((res_up, res_uq));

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
                            let mut next_p = vec![vec![0.0; nq]; n_pairs];
                            let mut next_q = vec![vec![0.0; nq]; n_pairs];
                            for (ui, &ci) in diis_u.iter().zip(sol_slice.iter()) {
                                for ((np_ch, nq_ch), (sp, sq)) in next_p
                                    .iter_mut()
                                    .zip(next_q.iter_mut())
                                    .zip(ui.0.iter().zip(ui.1.iter()))
                                {
                                    for ((dp, dq), (&s_p, &s_q)) in np_ch
                                        .iter_mut()
                                        .zip(nq_ch.iter_mut())
                                        .zip(sp.iter().zip(sq.iter()))
                                    {
                                        *dp += ci * s_p;
                                        *dq += ci * s_q;
                                    }
                                }
                            }
                            extrapolated = Some((next_p, next_q));
                        }
                    }
                }
                if let Some((np, nq_v)) = extrapolated {
                    u_p = np;
                    u_q = nq_v;
                } else {
                    let mix = 0.6;
                    for ((up_ch, uq_ch), (rp_ch, rq_ch)) in
                        u_p.iter_mut().zip(u_q.iter_mut()).zip(raw_up.iter().zip(raw_uq.iter()))
                    {
                        for ((up_v, uq_v), (&rp_v, &rq_v)) in up_ch
                            .iter_mut()
                            .zip(uq_ch.iter_mut())
                            .zip(rp_ch.iter().zip(rq_ch.iter()))
                        {
                            *up_v = (1.0 - mix) * *up_v + mix * rp_v;
                            *uq_v = (1.0 - mix) * *uq_v + mix * rq_v;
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
            .zip(u_p.into_iter().zip(u_q))
            .map(|(pc, (up, uq))| Rpa4cChannel {
                core_idx: pc.core_idx,
                lp: pc.lp,
                jp: pc.jp,
                kappa_p: pc.kap,
                u_p: up,
                u_q: uq,
            })
            .collect();

        Self {
            rank_l,
            omega_au,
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
        let nq = df.grid.n_quad();
        let mut eff_p = vec![0.0; nq];
        let mut eff_q = vec![0.0; nq];
        let c_l = ck_j(l1, j1, v2.l, v2.j, self.rank_l);
        if c_l.abs() < 1.0e-14 {
            return (eff_p, eff_q);
        }
        let k_max_g = df.g_w.len() - 1;

        for iq in 0..nq {
            let r_pow = df.grid.r[iq].powi(self.rank_l as i32);
            let f = c_l * (r_pow + self.dv_dir[iq]);
            eff_p[iq] = f * v2.p[iq];
            eff_q[iq] = f * v2.q[iq];
        }
        if self.channels.is_empty() {
            return (eff_p, eff_q);
        }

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
        (eff_p, eff_q)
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
    /// frequency `omega = i * xi_au` (`a0^3`) for a single occupied valence orbital `v` (`rank_l == 1`):
    /// `Delta alpha_vc(i*xi) = -(2 / (3 (2 j_v + 1))) sum_{c in core} (e_v - e_c) <c||d||v><c||d_RPA(i*xi)||v> / ((e_v - e_c)^2 + xi^2)`.
    pub fn delta_alpha_vc_imag_au(&self, df: &DiracFockAtom, v: &DiracSpinor, xi_au: f64) -> f64 {
        assert_eq!(self.rank_l, 1);
        let pref = 2.0 / (3.0 * (2.0 * v.j + 1.0));
        let xi2 = xi_au * xi_au;
        let mut dvc = 0.0;
        for oc in &df.core_orbitals {
            if v.l.abs_diff(oc.l) != 1 || (v.j - oc.j).abs() > 1.0 + 1.0e-9 {
                continue;
            }
            let de = v.energy_au - oc.energy_au;
            let denom = de * de + xi2;
            if denom.abs() < 1.0e-12 {
                continue;
            }
            let d_bare = df.reduced_e1_df(oc, v);
            let d_rpa = self.reduced_matrix_element(df, oc, v);
            dvc -= pref * de * d_bare * d_rpa / denom;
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

/// Reusable precomputed workspace for multi-frequency (real `omega` or imaginary `i * xi`)
/// four-component relativistic TDHF-RPA solves on a converged [`DiracFockAtom`].
///
/// Precomputes all core-virtual channel pairs, static core-core Coulomb potentials, collapsed
/// `X`-block exchange kernels, and `Y`-block angular couplings once, then supports fast
/// warm-started frequency sweeps (e.g., 48-64 Gauss-Legendre imaginary-frequency Casimir-Polder
/// quadrature nodes for ab initio ground-state `C6`).
pub struct Rpa4cWorkspace<'a> {
    df: &'a DiracFockAtom,
    rank_l: usize,
    virt_by_kap: BTreeMap<i32, Vec<&'a DiracSpinor>>,
    pairs: Vec<Rpa4cPairMeta>,
    r_pow: Vec<f64>,
    x_kernels: Vec<Vec<(usize, Vec<f64>)>>,
    y_couplings: Vec<Rpa4cYPairCouplings>,
}

impl<'a> Rpa4cWorkspace<'a> {
    /// Precompute all frequency-independent four-component TDHF-RPA kernels for multipole rank
    /// `rank_l` (`1` = E1 dipole, `2` = E2 quadrupole).
    pub fn new(df: &'a DiracFockAtom, rank_l: usize) -> Self {
        assert!(rank_l == 1 || rank_l == 2, "Only L=1 (E1) and L=2 (E2) RPA supported");
        let nq = df.grid.n_quad();
        let r_pow: Vec<f64> = df.grid.r.iter().map(|&r| r.powi(rank_l as i32)).collect();
        if df.core_orbitals.is_empty() {
            return Self {
                df,
                rank_l,
                virt_by_kap: BTreeMap::new(),
                pairs: Vec::new(),
                r_pow,
                x_kernels: Vec::new(),
                y_couplings: Vec::new(),
            };
        }

        let mut virt_by_kap: BTreeMap<i32, Vec<&'a DiracSpinor>> = BTreeMap::new();
        for (&kap, spec) in &df.spectrum {
            let n_occ = *df.n_core_by_kappa.get(&kap).unwrap_or(&0);
            virt_by_kap.insert(kap, spec.iter().skip(n_occ).collect());
        }

        let mut pairs: Vec<Rpa4cPairMeta> = Vec::new();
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
                        pairs.push(Rpa4cPairMeta { core_idx: oi, lp, jp, kap, c_l });
                    }
                }
            }
        }

        let n_pairs = pairs.len();
        let k_max_g = df.g_w.len() - 1;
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

        Self { df, rank_l, virt_by_kap, pairs, r_pow, x_kernels, y_couplings }
    }

    /// Solve coupled 4c TDHF-RPA for squared frequency `w2` (`+omega^2` real, `-xi^2` imaginary),
    /// optionally warm-started from a nearby solved [`Rpa4cSolution`].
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
        if n_pairs == 0 {
            return Rpa4cSolution {
                rank_l,
                omega_au: omega_label,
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
        let mut has_warm = false;
        if let Some(prev) = warm {
            if prev.rank_l == rank_l && prev.channels.len() == n_pairs {
                for (idx, ch) in prev.channels.iter().enumerate() {
                    if ch.u_p.len() == nq && ch.u_q.len() == nq {
                        u_p[idx] = ch.u_p.clone();
                        u_q[idx] = ch.u_q.clone();
                    }
                }
                has_warm = true;
            }
        }

        let solve_channel = |kap: i32, e_core: f64, rhs_p: &[f64], rhs_q: &[f64]| {
            let virts = &self.virt_by_kap[&kap];
            let w_rhs_p: Vec<f64> =
                df.grid.w.iter().zip(rhs_p.iter()).map(|(&w, &r)| w * r).collect();
            let w_rhs_q: Vec<f64> =
                df.grid.w.iter().zip(rhs_q.iter()).map(|(&w, &r)| w * r).collect();
            let mut sol_p = vec![0.0; nq];
            let mut sol_q = vec![0.0; nq];
            for vm in virts {
                let mut ov = 0.0;
                for ((&vp, &wp), (&vq, &wq)) in
                    vm.p.iter().zip(w_rhs_p.iter()).zip(vm.q.iter().zip(w_rhs_q.iter()))
                {
                    ov += vp * wp + vq * wq;
                }
                let de = vm.energy_au - e_core;
                let denom = de * de - w2;
                if denom.abs() < 1.0e-12 {
                    continue;
                }
                let fac = ov * de / denom;
                for (dst, &vp) in sol_p.iter_mut().zip(vm.p.iter()) {
                    *dst += fac * vp;
                }
                for (dst, &vq) in sol_q.iter_mut().zip(vm.q.iter()) {
                    *dst += fac * vq;
                }
            }
            (sol_p, sol_q)
        };

        type RpaState = (Vec<Vec<f64>>, Vec<Vec<f64>>);
        struct PairUpdate {
            sol_p: Vec<f64>,
            sol_q: Vec<f64>,
            res_p: Vec<f64>,
            res_q: Vec<f64>,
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
            let include_ex = iter > 0 || has_warm;
            let mut drho = vec![0.0; nq];
            if include_ex {
                for (idx, pc) in self.pairs.iter().enumerate() {
                    let oa = &df.core_orbitals[pc.core_idx];
                    for iq in 0..nq {
                        drho[iq] += pc.c_l * (oa.p[iq] * u_p[idx][iq] + oa.q[iq] * u_q[idx][iq]);
                    }
                }
            }
            let dv_dir: Vec<f64> = if include_ex {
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
                    let mut rhs_p = vec![0.0; nq];
                    let mut rhs_q = vec![0.0; nq];
                    for iq in 0..nq {
                        let f = -pc.c_l * (self.r_pow[iq] + dv_dir[iq]);
                        rhs_p[iq] = f * oa.p[iq];
                        rhs_q[iq] = f * oa.q[iq];
                    }
                    if include_ex {
                        for (idx2, xk) in &self.x_kernels[idx] {
                            let up_b = &u_p[*idx2];
                            let uq_b = &u_q[*idx2];
                            for iq in 0..nq {
                                let f = xk[iq];
                                rhs_p[iq] += f * up_b[iq];
                                rhs_q[iq] += f * uq_b[iq];
                            }
                        }
                        for (idx2, ks) in &self.y_couplings[idx] {
                            let ob = &df.core_orbitals[self.pairs[*idx2].core_idx];
                            let up_b = &u_p[*idx2];
                            let uq_b = &u_q[*idx2];
                            let prod_ua: Vec<f64> =
                                (0..nq).map(|i| up_b[i] * oa.p[i] + uq_b[i] * oa.q[i]).collect();
                            for &(k, coef_y) in ks {
                                let yk = df.grid.coulomb_potential_l(k, &prod_ua);
                                for iq in 0..nq {
                                    let f = coef_y * yk[iq];
                                    rhs_p[iq] += f * ob.p[iq];
                                    rhs_q[iq] += f * ob.q[iq];
                                }
                            }
                        }
                    }
                    let (sol_p, sol_q) = solve_channel(pc.kap, oa.energy_au, &rhs_p, &rhs_q);
                    let mut res_p = vec![0.0; nq];
                    let mut res_q = vec![0.0; nq];
                    let mut diff2 = 0.0;
                    for iq in 0..nq {
                        let dp = sol_p[iq] - u_p[idx][iq];
                        let dq = sol_q[iq] - u_q[idx][iq];
                        res_p[iq] = dp;
                        res_q[iq] = dq;
                        diff2 += df.grid.w[iq] * (dp * dp + dq * dq);
                    }
                    PairUpdate { sol_p, sol_q, res_p, res_q, du: diff2.sqrt() }
                })
                .collect();

            let mut raw_up = Vec::with_capacity(n_pairs);
            let mut raw_uq = Vec::with_capacity(n_pairs);
            let mut res_up = Vec::with_capacity(n_pairs);
            let mut res_uq = Vec::with_capacity(n_pairs);
            let mut max_du = 0.0_f64;
            for upd in updated {
                max_du = max_du.max(upd.du);
                raw_up.push(upd.sol_p);
                raw_uq.push(upd.sol_q);
                res_up.push(upd.res_p);
                res_uq.push(upd.res_q);
            }

            final_residual = max_du;
            if (has_warm || iter >= 2) && max_du < 1.0e-10 {
                u_p = raw_up;
                u_q = raw_uq;
                converged = true;
                break;
            }

            if iter == 0 && !has_warm {
                u_p = raw_up;
                u_q = raw_uq;
            } else {
                if diis_u.len() >= diis_max {
                    diis_u.remove(0);
                    diis_r.remove(0);
                }
                diis_u.push((raw_up.clone(), raw_uq.clone()));
                diis_r.push((res_up, res_uq));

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
                            let mut next_p = vec![vec![0.0; nq]; n_pairs];
                            let mut next_q = vec![vec![0.0; nq]; n_pairs];
                            for (ui, &ci) in diis_u.iter().zip(sol_slice.iter()) {
                                for ((np_ch, nq_ch), (sp, sq)) in next_p
                                    .iter_mut()
                                    .zip(next_q.iter_mut())
                                    .zip(ui.0.iter().zip(ui.1.iter()))
                                {
                                    for ((dp, dq), (&s_p, &s_q)) in np_ch
                                        .iter_mut()
                                        .zip(nq_ch.iter_mut())
                                        .zip(sp.iter().zip(sq.iter()))
                                    {
                                        *dp += ci * s_p;
                                        *dq += ci * s_q;
                                    }
                                }
                            }
                            extrapolated = Some((next_p, next_q));
                        }
                    }
                }
                if let Some((np, nq_v)) = extrapolated {
                    u_p = np;
                    u_q = nq_v;
                } else {
                    let mix = 0.6;
                    for ((up_ch, uq_ch), (rp_ch, rq_ch)) in
                        u_p.iter_mut().zip(u_q.iter_mut()).zip(raw_up.iter().zip(raw_uq.iter()))
                    {
                        for ((up_v, uq_v), (&rp_v, &rq_v)) in up_ch
                            .iter_mut()
                            .zip(uq_ch.iter_mut())
                            .zip(rp_ch.iter().zip(rq_ch.iter()))
                        {
                            *up_v = (1.0 - mix) * *up_v + mix * rp_v;
                            *uq_v = (1.0 - mix) * *uq_v + mix * rq_v;
                        }
                    }
                }
            }
        }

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
        let dv_dir: Vec<f64> = phi_dir.iter().map(|&v| two_over_2l1 * v).collect();
        let alpha_core: f64 = df
            .grid
            .w
            .iter()
            .zip(self.r_pow.iter().zip(drho.iter()))
            .map(|(&w, (&rp, &dr))| -two_over_2l1 * w * rp * dr)
            .sum();

        let channels = self
            .pairs
            .iter()
            .zip(u_p.into_iter().zip(u_q))
            .map(|(pc, (up, uq))| Rpa4cChannel {
                core_idx: pc.core_idx,
                lp: pc.lp,
                jp: pc.jp,
                kappa_p: pc.kap,
                u_p: up,
                u_q: uq,
            })
            .collect();

        Rpa4cSolution {
            rank_l,
            omega_au: omega_label,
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
