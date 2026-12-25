//! Lu-Fano MQDT root tracking and coupled-`1D2/3D2` channel solvers.

use super::*;

/// Classify an MQDT closed-channel threshold energy `th_cm` against the species' ionic thresholds,
/// returning `(core_l, resolved_kappa)` (`Some(kappa)` when fine-structure-resolved, `None` for a
/// fine-structure average).
#[cfg(feature = "dcb")]
pub(super) fn classify_threshold_core(
    th_cm: f64,
    ex: &BTreeMap<String, f64>,
) -> Option<(usize, Option<i32>)> {
    let mut d3 = None;
    let mut d5 = None;
    let mut p1 = None;
    let mut p3 = None;
    for (k, &v) in ex {
        if k.ends_with("d_3/2") {
            d3 = Some(v);
        } else if k.ends_with("d_5/2") {
            d5 = Some(v);
        } else if k.ends_with("p_1/2") {
            p1 = Some(v);
        } else if k.ends_with("p_3/2") {
            p3 = Some(v);
        }
    }
    if let (Some(v3), Some(v5)) = (d3, d5) {
        let split = (v5 - v3).abs();
        let tol_fs = (0.25 * split).max(20.0);
        if (th_cm - v5).abs() <= tol_fs {
            return Some((2, Some(-3)));
        }
        if (th_cm - v3).abs() <= tol_fs {
            return Some((2, Some(2)));
        }
        let d_avg = 0.5 * (v3 + v5);
        if (th_cm - d_avg).abs() <= split + 400.0 {
            return Some((2, None));
        }
    }
    if let (Some(v1), Some(v3)) = (p1, p3) {
        let split = (v3 - v1).abs();
        let p_avg = 0.5 * (v1 + v3);
        if (th_cm - p_avg).abs() <= split + 500.0 {
            return Some((1, None));
        }
    }
    None
}

// Require the same quarter-spacing margin when matching an anchor and
// when propagating one step. Larger excursions can change the winding
// number over two adjacent steps. Start a new segment and require an
// independent anchor there instead of counting the intervening perturber.
const SERIES_STEP_TOL: f64 = 0.25;

#[derive(Debug)]
pub(super) struct TrackedSeries<T> {
    pub(super) labeled: BTreeMap<usize, T>,
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) collisions: BTreeMap<usize, Vec<T>>,
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) unlabeled: Vec<T>,
}

pub(super) struct P1RootCandidate {
    pub(super) a_s0: f64,
    pub(super) a_s1: f64,
    pub(super) zo2: f64,
    pub(super) lv: crate::hyperfine_mqdt::HyperfineMqdtLevel,
}

pub(super) fn fano_p1_level_from_candidate(
    ip_cm: f64,
    n: usize,
    s: usize,
    cand: P1RootCandidate,
) -> DivalentLevel {
    let g_j = cand.a_s0 * cand.a_s0 * lande_gj_ls(1, 0.0, 1.0)
        + cand.a_s1 * cand.a_s1 * lande_gj_ls(1, 1.0, 1.0)
        + (1.0 - cand.zo2) * 1.25;
    DivalentLevel {
        methods: vec![Method::TwoElectronMqdt],
        n,
        l: 1,
        s,
        j: 1.0,
        energy_cm: cand.lv.energy_cm,
        binding_energy_cm: ip_cm - cand.lv.energy_cm,
        nu: cand.lv.nu,
        quantum_defect: (n as f64) - cand.lv.nu,
        open_channel_fraction: cand.zo2,
        closed_channel_fractions: vec![(1.0 - cand.zo2).max(0.0)],
        closed_channel_amps: vec![],
        ls_singlet_amp: cand.a_s0,
        ls_triplet_amp: cand.a_s1,
        lande_gj: g_j,
        field_methods: Default::default(),
    }
}

/// Extract up to `max_anchors` lowest-`n` levels from an existing anchored single-series ladder
/// that overlap the low-`nu` entry of `roots`.
pub(super) fn entry_anchors_from_ladder<T>(
    ladder: &BTreeMap<usize, DivalentLevel>,
    roots: &[T],
    nu_of: impl Fn(&T) -> f64,
    max_anchors: usize,
) -> Vec<(usize, f64)> {
    let Some(min_nu) =
        roots.iter().map(nu_of).filter(|nu| nu.is_finite()).min_by(|a, b| a.total_cmp(b))
    else {
        return Vec::new();
    };
    ladder
        .iter()
        .filter(|(_, lv)| lv.nu.is_finite() && lv.nu >= min_nu - SERIES_STEP_TOL)
        .take(max_anchors)
        .map(|(&n, lv)| (n, lv.nu))
        .collect()
}

/// Label a single Rydberg series by continuous `Delta nu` tracking anchored to genuine `(n, nu)`
/// references. Handles reordered input, smooth quantum-defect drift across rounding boundaries,
/// and missing roots; separates colliding labels and leaves unanchored or ambiguous segments
/// unlabeled rather than guessing or silently overwriting.
pub(super) fn track_series_roots<T>(
    roots: Vec<T>,
    nu_of: impl Fn(&T) -> f64,
    anchors: &[(usize, f64)],
) -> TrackedSeries<T> {
    let mut out = TrackedSeries {
        labeled: BTreeMap::new(),
        collisions: BTreeMap::new(),
        unlabeled: Vec::new(),
    };
    let mut finite: Vec<(f64, T)> = Vec::with_capacity(roots.len());
    for item in roots {
        let nu = nu_of(&item);
        if nu.is_finite() {
            finite.push((nu, item));
        } else {
            out.unlabeled.push(item);
        }
    }
    finite.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut segments: Vec<Vec<(f64, isize, T)>> = Vec::new();
    let mut group_start_nu = 0.0;
    for (nu, item) in finite {
        let step = segments.last().and_then(|seg| seg.last()).map(|&(prev_nu, prev_rel, _)| {
            let dnu = nu - prev_nu;
            let dn_f = dnu.round();
            let resid = (dnu - dn_f).abs();
            let dn = dn_f as isize;
            let ok =
                resid <= SERIES_STEP_TOL && (dn != 0 || (nu - group_start_nu) <= SERIES_STEP_TOL);
            (ok, dn, prev_rel + dn)
        });
        match step {
            Some((true, dn, rel_n)) => {
                if dn != 0 {
                    group_start_nu = nu;
                }
                segments.last_mut().unwrap().push((nu, rel_n, item));
            }
            _ => {
                group_start_nu = nu;
                segments.push(vec![(nu, 0, item)]);
            }
        }
    }

    for seg in segments {
        let mut shift: Option<isize> = None;
        let mut ambiguous = false;
        for &(anchor_n, anchor_nu) in anchors {
            if !anchor_nu.is_finite() {
                continue;
            }
            let Some(&(best_nu, best_rel, _)) = seg
                .iter()
                .min_by(|a, b| (a.0 - anchor_nu).abs().total_cmp(&(b.0 - anchor_nu).abs()))
            else {
                continue;
            };
            if (best_nu - anchor_nu).abs() > SERIES_STEP_TOL {
                continue;
            }
            let cand = anchor_n as isize - best_rel;
            match shift {
                None => shift = Some(cand),
                Some(prev) if prev == cand => {}
                Some(_) => {
                    ambiguous = true;
                    break;
                }
            }
        }

        let Some(base_n) = shift.filter(|_| !ambiguous) else {
            out.unlabeled.extend(seg.into_iter().map(|(_, _, item)| item));
            continue;
        };

        for (_, rel_n, item) in seg {
            let n_signed = base_n + rel_n;
            if n_signed <= 0 {
                out.unlabeled.push(item);
                continue;
            }
            let n = n_signed as usize;
            if let Some(group) = out.collisions.get_mut(&n) {
                group.push(item);
            } else if let Some(prev) = out.labeled.remove(&n) {
                out.collisions.insert(n, vec![prev, item]);
            } else {
                out.labeled.insert(n, item);
            }
        }
    }

    out
}

pub(super) fn project_fano_alpha(
    model: &crate::hyperfine_mqdt::FanoMqdtSpec,
    amps: &[f64],
    alpha_idx: usize,
) -> f64 {
    let mut acc = 0.0;
    for (i, &ai) in amps.iter().enumerate() {
        acc += model.u_base[(i, alpha_idx)] * ai;
    }
    acc
}

pub(super) fn eval_single_keff(
    ip: f64,
    rmu: f64,
    use_eip: bool,
    ser: &MqdtSingleSeriesData,
    e_cm: f64,
    nu_o: f64,
) -> (f64, f64, Vec<f64>, Vec<f64>) {
    let esc = if use_eip { (ip - e_cm) / ip } else { -(ip - e_cm) / rmu };
    let m_c = ser.closed_thresholds_cm.len();
    let k00 = ser.k_open[0] + ser.k_open[1] * esc;
    if m_c == 0 {
        return (k00, 1.0, vec![], vec![]);
    }
    let mut a_cc = Mat::<f64>::zeros(m_c, m_c);
    let mut ncs = vec![0.0; m_c];
    let mut ts = vec![0.0; m_c];
    for c in 0..m_c {
        let nc = (rmu / (ser.closed_thresholds_cm[c] - e_cm).max(1.0)).sqrt();
        let tc = (PI * nc).tan();
        ncs[c] = nc;
        ts[c] = tc;
        a_cc[(c, c)] = ser.k_cc_diag[c][0] + ser.k_cc_diag[c][1] * esc + tc;
    }
    if m_c == 2 {
        a_cc[(0, 1)] = ser.k_cc_off;
        a_cc[(1, 0)] = ser.k_cc_off;
    }
    let koc = crate::linalg::col_from_slice(&ser.k_oc);
    let b = crate::linalg::lu_solve_vec(&a_cc, &koc).unwrap_or_else(|| Col::zeros(m_c));
    let keff = k00 - crate::linalg::dot(koc.as_ref(), b.as_ref());
    let mut c_weights = vec![0.0; m_c];
    let mut c_signed = vec![0.0; m_c];
    let mut sum_c = 0.0;
    let cos_o = (PI * nu_o).cos();
    let inv_sec_o = 1.0 / (1.0 + keff * keff).sqrt();
    let s_o = if cos_o >= 0.0 { 1.0 } else { -1.0 };
    for c in 0..m_c {
        let sec_c = (1.0 + ts[c] * ts[c]).sqrt();
        let cos_c = (PI * ncs[c]).cos();
        let s_c = if cos_c >= 0.0 { 1.0 } else { -1.0 };
        let mag = (ncs[c] / nu_o).powf(1.5) * sec_c * inv_sec_o;
        let amp = -s_o * s_c * mag * b[c];
        let w = amp * amp;
        c_weights[c] = w;
        c_signed[c] = amp;
        sum_c += w;
    }
    let zo2 = 1.0 / (1.0 + sum_c);
    let a_open = zo2.sqrt();
    let zc2: Vec<f64> = c_weights.into_iter().map(|w| w * zo2).collect();
    let zc_amps: Vec<f64> = c_signed.into_iter().map(|a| a * a_open).collect();
    (keff, zo2, zc2, zc_amps)
}

/// Resolved root tuple carrying `(nu, e_cm, zo2, zc2, zc_amps, a_singlet, a_triplet, lande_gj)`.
type ResolvedRoot = (f64, f64, f64, Vec<f64>, Vec<f64>, f64, f64, f64);

#[allow(clippy::too_many_arguments)]
pub(super) fn label_roots_from_anchors(
    roots: &[ResolvedRoot],
    anchors: &[[f64; 2]],
    ip: f64,
    ground_n: usize,
    l: usize,
    s: usize,
    j: f64,
) -> BTreeMap<usize, DivalentLevel> {
    let mut out = BTreeMap::new();
    if roots.is_empty() || anchors.is_empty() {
        return out;
    }
    let mut anchor_idx = Vec::new();
    for &[nf, e_ref] in anchors {
        let n = nf.round() as usize;
        if let Some((idx, _)) = roots
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| (a.1 - e_ref).abs().total_cmp(&(b.1 - e_ref).abs()))
        {
            anchor_idx.push((n, idx));
        }
    }
    anchor_idx.sort_by_key(|&(n, _)| n);

    let open_indices: Vec<usize> =
        roots.iter().enumerate().filter(|(_, r)| r.2 >= 0.35).map(|(i, _)| i).collect();
    let mut pos_map = BTreeMap::new();
    for (pos, &ri) in open_indices.iter().enumerate() {
        pos_map.insert(ri, pos);
    }

    let mut offsets: Vec<i32> = Vec::new();
    for &(n, ri) in &anchor_idx {
        if let Some(&pos) = pos_map.get(&ri) {
            offsets.push(n as i32 - pos as i32);
        }
    }
    offsets.sort();
    let base_offset = if offsets.is_empty() {
        anchor_idx[0].0 as i32 - anchor_idx[0].1 as i32
    } else {
        offsets[offsets.len() / 2]
    };
    let n_floor = n_min_valence(ground_n, l) as i32;

    for (pos, &ri) in open_indices.iter().enumerate() {
        let n_i = pos as i32 + base_offset;
        if n_i < n_floor {
            continue;
        }
        let n = n_i as usize;
        let (nu, e_cm, zo2, ref zc2, ref zc_amps, a_s0, a_s1, gj) = roots[ri];
        out.insert(
            n,
            DivalentLevel {
                methods: vec![Method::TwoElectronMqdt],
                n,
                l,
                s,
                j,
                energy_cm: e_cm,
                binding_energy_cm: ip - e_cm,
                nu,
                quantum_defect: (n as f64) - nu,
                open_channel_fraction: zo2,
                closed_channel_fractions: zc2.clone(),
                closed_channel_amps: zc_amps.clone(),
                ls_singlet_amp: a_s0,
                ls_triplet_amp: a_s1,
                lande_gj: gj,
                field_methods: Default::default(),
            },
        );
    }

    for &(n, ri) in &anchor_idx {
        let (nu, e_cm, zo2, ref zc2, ref zc_amps, a_s0, a_s1, gj) = roots[ri];
        out.insert(
            n,
            DivalentLevel {
                methods: vec![Method::TwoElectronMqdt],
                n,
                l,
                s,
                j,
                energy_cm: e_cm,
                binding_energy_cm: ip - e_cm,
                nu,
                quantum_defect: (n as f64) - nu,
                open_channel_fraction: zo2,
                closed_channel_fractions: zc2.clone(),
                closed_channel_amps: zc_amps.clone(),
                ls_singlet_amp: a_s0,
                ls_triplet_amp: a_s1,
                lande_gj: gj,
                field_methods: Default::default(),
            },
        );
    }
    out
}

pub(super) fn solve_single_series(
    ip: f64,
    rmu: f64,
    ground_n: usize,
    use_eip: bool,
    ser: &MqdtSingleSeriesData,
) -> BTreeMap<usize, DivalentLevel> {
    let nu_min = 1.8f64;
    let nu_max = 80.0f64;
    let step = 0.015f64;
    let n_grid = ((nu_max - nu_min) / step).ceil() as usize;
    let mut nus = Vec::with_capacity(n_grid + 1);
    let mut mu_raw = Vec::with_capacity(n_grid + 1);

    for i in 0..=n_grid {
        let nu = nu_min + step * (i as f64);
        let e_cm = ip - rmu / (nu * nu);
        let (keff, _, _, _) = eval_single_keff(ip, rmu, use_eip, ser, e_cm, nu);
        nus.push(nu);
        mu_raw.push(keff.atan() / PI);
    }

    let mut mu_u = vec![0.0; mu_raw.len()];
    mu_u[0] = mu_raw[0];
    for i in 1..mu_raw.len() {
        mu_u[i] = mu_u[i - 1] + wrap_half(mu_raw[i] - mu_u[i - 1]);
    }

    let gj_pure = lande_gj_ls(ser.l, ser.s as f64, ser.j);
    let mut roots: Vec<ResolvedRoot> = Vec::new();
    for i in 0..n_grid {
        let f0 = (PI * (nus[i] + mu_u[i])).sin();
        let f1 = (PI * (nus[i + 1] + mu_u[i + 1])).sin();
        if f0 * f1 <= 0.0 {
            let f_ex = |nu_v: f64| -> f64 {
                let ev = ip - rmu / (nu_v * nu_v);
                let (ke, _, _, _) = eval_single_keff(ip, rmu, use_eip, ser, ev, nu_v);
                (PI * (nu_v + ke.atan() / PI)).sin()
            };
            let nu_r = brentq(f_ex, nus[i], nus[i + 1], 1.0e-12);
            if f_ex(nu_r).abs() > 1.0e-4 {
                continue;
            }
            if roots.last().is_some_and(|r| (nu_r - r.0).abs() < 1.0e-4) {
                continue;
            }
            let e_r = ip - rmu / (nu_r * nu_r);
            let (_, zo2, zc2, zc_amps) = eval_single_keff(ip, rmu, use_eip, ser, e_r, nu_r);
            let a_open = zo2.max(0.0).sqrt();
            let (a_s0, a_s1) = if ser.s == 0 { (a_open, 0.0) } else { (0.0, a_open) };
            // For J = 0 (e.g. 1S0, 3P0), Lande g_J is strictly 0.0 identically.
            let gj = if ser.j <= 0.0 { 0.0 } else { gj_pure };
            roots.push((nu_r, e_r, zo2, zc2, zc_amps, a_s0, a_s1, gj));
        }
    }

    label_roots_from_anchors(&roots, &ser.anchors, ip, ground_n, ser.l, ser.s, ser.j)
}

type CoupledKResult = ([[f64; 2]; 2], Vec<[f64; 2]>, Vec<f64>, Vec<f64>);

pub(super) fn eval_k_coupled_d2(
    ip: f64,
    rmu: f64,
    cd: &MqdtCoupledD2Data,
    e_cm: f64,
) -> CoupledKResult {
    if cd.mode == "six_channel" {
        let x = &cd.x22;
        let e = (ip - e_cm) / ip;
        let k_oo = [[x[0] + x[1] * e, x[4]], [x[4], x[2] + x[3] * e]];
        let k_oc = [[x[5], x[7], x[9], x[18]], [x[6], x[8], x[10], *x.get(21).unwrap_or(&0.0)]];
        let mut ncs = vec![0.0; 4];
        let mut ts = vec![0.0; 4];
        for c in 0..4 {
            ncs[c] = (rmu / (cd.closed_thresholds_cm[c] - e_cm).max(1.0)).sqrt();
            ts[c] = (PI * ncs[c]).tan();
        }
        let mut a_cc = Mat::<f64>::zeros(4, 4);
        a_cc[(0, 0)] = x[11] + x[12] * e + ts[0];
        a_cc[(1, 1)] = x[13] + x[14] * e + ts[1];
        a_cc[(0, 1)] = x[15];
        a_cc[(1, 0)] = x[15];
        a_cc[(2, 2)] = x[16] + x[17] * e + ts[2];
        a_cc[(3, 3)] = x[19] + x[20] * e + ts[3];

        let mut rhs = Mat::<f64>::zeros(4, 2);
        for c in 0..4 {
            rhs[(c, 0)] = k_oc[0][c];
            rhs[(c, 1)] = k_oc[1][c];
        }
        let b = crate::linalg::lu_solve_mat(&a_cc, &rhs).unwrap_or_else(|| Mat::zeros(4, 2));
        let mut keff = k_oo;
        let mut b_rows = Vec::with_capacity(4);
        for c in 0..4 {
            b_rows.push([b[(c, 0)], b[(c, 1)]]);
            for a in 0..2 {
                for b2 in 0..2 {
                    keff[a][b2] -= k_oc[a][c] * b[(c, b2)];
                }
            }
        }
        (keff, b_rows, ncs, ts)
    } else {
        let x = &cd.x11;
        let eps = -(ip - e_cm) / rmu;
        let mut k = [[x[0] + x[1] * eps, x[4]], [x[4], x[2] + x[3] * eps]];
        let mut ncs = Vec::with_capacity(2);
        let mut ts = Vec::with_capacity(2);
        let mut b_rows = Vec::with_capacity(2);
        for c in 0..2 {
            let ga = x[5 + 3 * c];
            let gb = x[6 + 3 * c];
            let kc = x[7 + 3 * c];
            let nc = (rmu / (cd.closed_thresholds_cm[c] - e_cm).max(1.0)).sqrt();
            let tc = (PI * nc).tan();
            let den = {
                let d = tc + kc;
                if d.abs() < 1.0e-12 {
                    1.0e-12
                } else {
                    d
                }
            };
            k[0][0] -= (ga * ga) / den;
            k[0][1] -= (ga * gb) / den;
            k[1][0] -= (ga * gb) / den;
            k[1][1] -= (gb * gb) / den;
            ncs.push(nc);
            ts.push(tc);
            b_rows.push([ga / den, gb / den]);
        }
        (k, b_rows, ncs, ts)
    }
}

pub(super) fn eigh_2x2(m: [[f64; 2]; 2]) -> ([f64; 2], [[f64; 2]; 2]) {
    let tr = m[0][0] + m[1][1];
    let df = m[0][0] - m[1][1];
    let rd = (df * df + 4.0 * m[0][1] * m[0][1]).sqrt();
    let l0 = 0.5 * (tr - rd);
    let l1 = 0.5 * (tr + rd);
    let (v0, v1) = if m[0][1].abs() > 1.0e-14 {
        let a = l0 - m[1][1];
        let b = m[0][1];
        let nrm = a.hypot(b);
        let v0 = [a / nrm, b / nrm];
        (v0, [-v0[1], v0[0]])
    } else if m[0][0] <= m[1][1] {
        ([1.0, 0.0], [0.0, 1.0])
    } else {
        ([0.0, 1.0], [1.0, 0.0])
    };
    ([l0, l1], [v0, v1])
}

/// Evaluate exact normalized channel amplitudes `(zo2, zc2, zc_amps, a_1d2, a_3d2, lande_gj)` at a
/// bound root `nu_r` of the coupled `D2` MQDT system.
pub(super) fn coupled_d2_channel_state(
    ip: f64,
    rmu: f64,
    cd: &MqdtCoupledD2Data,
    nu_r: f64,
) -> (f64, Vec<f64>, Vec<f64>, f64, f64, f64) {
    let e_r = ip - rmu / (nu_r * nu_r);
    let (keff, b_rows, ncs, ts) = eval_k_coupled_d2(ip, rmu, cd, e_r);
    let tan_nu = (PI * nu_r).tan();
    let m_mat = [[keff[0][0] + tan_nu, keff[0][1]], [keff[1][0], keff[1][1] + tan_nu]];
    let (w_m, v_m) = eigh_2x2(m_mat);
    let c_o = if w_m[0].abs() <= w_m[1].abs() { v_m[0] } else { v_m[1] };

    // Exact Seaton / Vaillant-2024 Eq. (117) signed closed-channel amplitudes:
    //   Z_o = (-1)^{l_o+1} nu_o^{3/2} c_o / cos(pi nu_o),
    //   Z_c = (-1)^{l_c+1} nu_c^{3/2} (-b_c . c_o) / cos(pi nu_c).
    // Multiplying all channels by s_o = (-1)^{l_o+1} sgn(cos(pi nu_o)) preserves `a_o = c_o * inv_norm`
    // bit-for-bit while keeping exact relative signs across all open and closed channels.
    let cos_o = (PI * nu_r).cos();
    let s_o = if cos_o >= 0.0 { -1.0 } else { 1.0 }; // l_o = 2 => (-1)^{l_o+1} = -1
    let l_c_six = [0usize, 0, 1, 2];
    let mut c_c = Vec::with_capacity(b_rows.len());
    let mut sum_c2 = 0.0;
    for c in 0..b_rows.len() {
        let bc = b_rows[c][0] * c_o[0] + b_rows[c][1] * c_o[1];
        let l_c = if cd.mode == "six_channel" { l_c_six[c.min(3)] } else { 0 };
        let ph_c = if (l_c + 1).is_multiple_of(2) { 1.0 } else { -1.0 };
        let cos_c = (PI * ncs[c]).cos();
        let inv_cos_c =
            (1.0 + ts[c] * ts[c]).sqrt().copysign(if cos_c == 0.0 { 1.0 } else { cos_c });
        let amp = s_o * ph_c * (ncs[c] / nu_r).powf(1.5) * cos_o.abs() * inv_cos_c * (-bc);
        sum_c2 += amp * amp;
        c_c.push(amp);
    }
    let inv_norm = 1.0 / (1.0 + sum_c2).sqrt();
    let a_o = [c_o[0] * inv_norm, c_o[1] * inv_norm];
    let zc_amps: Vec<f64> = c_c.iter().map(|&v| v * inv_norm).collect();
    let zc2: Vec<f64> = zc_amps.iter().map(|&v| v * v).collect();
    let zo2 = a_o[0] * a_o[0] + a_o[1] * a_o[1];

    let g_1d2 = lande_gj_ls(2, 0.0, 2.0); // 1.0
    let g_3d2 = lande_gj_ls(2, 1.0, 2.0); // 1.167053

    if cd.mode == "six_channel" {
        // Vaillant 2024 Table I open channels are jj-coupled: [5s1/2 nd5/2, 5s1/2 nd3/2].
        // Recouple to LS [1D2, 3D2] via exact U_jj_ls^T:
        let s35 = (3.0_f64 / 5.0).sqrt();
        let s25 = (2.0_f64 / 5.0).sqrt();
        let a_1d2 = s35 * a_o[0] + s25 * a_o[1];
        let a_3d2 = -s25 * a_o[0] + s35 * a_o[1];
        // Closed channel g-factors: [4d5/2 ns1/2 (1.06682), 4d3/2 ns1/2 (1.10023), 5pnp 1D2 (1.0), 4dnd 3P2 (1.50116)]
        let g_closed = [1.06682, 1.10023, 1.0, 1.50116];
        let mut gj = a_1d2 * a_1d2 * g_1d2 + a_3d2 * a_3d2 * g_3d2;
        for (c, &zc) in zc2.iter().enumerate() {
            gj += zc * g_closed[c.min(3)];
        }
        (zo2, zc2, zc_amps, a_1d2, a_3d2, gj)
    } else {
        // Two-perturber LS open basis: [1D2, 3D2]
        let a_1d2 = a_o[0];
        let a_3d2 = a_o[1];
        let gj = a_1d2 * a_1d2 * g_1d2 + a_3d2 * a_3d2 * g_3d2 + (1.0 - zo2) * 1.10;
        (zo2, zc2, zc_amps, a_1d2, a_3d2, gj)
    }
}

pub(super) fn solve_coupled_d2(
    ip: f64,
    rmu: f64,
    ground_n: usize,
    cd: &MqdtCoupledD2Data,
) -> (BTreeMap<usize, DivalentLevel>, BTreeMap<usize, DivalentLevel>) {
    let nu_min: f64 = if cd.mode == "six_channel" { 2.8 } else { 8.5 };
    let nu_max = 80.0f64;
    let step = 0.02f64;
    let n_grid = ((nu_max - nu_min) / step).ceil() as usize;

    let mut nu_grid = Vec::with_capacity(n_grid + 1);
    let mut mu_a = vec![0.0; n_grid + 1];
    let mut mu_b = vec![0.0; n_grid + 1];
    let mut prev_v: Option<[[f64; 2]; 2]> = None;

    for i in 0..=n_grid {
        let nu = nu_min + step * (i as f64);
        let e_cm = ip - rmu / (nu * nu);
        let (k, _, _, _) = eval_k_coupled_d2(ip, rmu, cd, e_cm);
        let (mut w, mut v) = eigh_2x2(k);
        if let Some(pv) = prev_v {
            let same = (v[0][0] * pv[0][0] + v[0][1] * pv[0][1]).abs()
                + (v[1][0] * pv[1][0] + v[1][1] * pv[1][1]).abs();
            let swap = (v[1][0] * pv[0][0] + v[1][1] * pv[0][1]).abs()
                + (v[0][0] * pv[1][0] + v[0][1] * pv[1][1]).abs();
            if swap > same {
                w.swap(0, 1);
                v.swap(0, 1);
            }
            for col in 0..2 {
                if v[col][0] * pv[col][0] + v[col][1] * pv[col][1] < 0.0 {
                    v[col][0] = -v[col][0];
                    v[col][1] = -v[col][1];
                }
            }
        }
        prev_v = Some(v);
        nu_grid.push(nu);
        mu_a[i] = w[0].atan() / PI;
        mu_b[i] = w[1].atan() / PI;
    }

    let unwrap = |arr: &[f64]| -> Vec<f64> {
        let mut u = vec![0.0; arr.len()];
        u[0] = arr[0];
        for i in 1..arr.len() {
            u[i] = u[i - 1] + wrap_half(arr[i] - u[i - 1]);
        }
        u
    };
    let u_a = unwrap(&mu_a);
    let u_b = unwrap(&mu_b);

    let extract_roots = |u_arr: &[f64]| -> Vec<ResolvedRoot> {
        let mut rts: Vec<ResolvedRoot> = Vec::new();
        for i in 0..n_grid {
            let f0 = (PI * (nu_grid[i] + u_arr[i])).sin();
            let f1 = (PI * (nu_grid[i + 1] + u_arr[i + 1])).sin();
            if f0 * f1 <= 0.0 {
                let t = f0.abs() / (f0.abs() + f1.abs()).max(1.0e-30);
                let u_ref = u_arr[i] + t * (u_arr[i + 1] - u_arr[i]);
                let f_ex = |nu_v: f64| -> f64 {
                    let ev = ip - rmu / (nu_v * nu_v);
                    let (kv, _, _, _) = eval_k_coupled_d2(ip, rmu, cd, ev);
                    let (wv, _) = eigh_2x2(kv);
                    let m0 = wv[0].atan() / PI;
                    let m1 = wv[1].atan() / PI;
                    let mp = if wrap_half(m0 - u_ref).abs() <= wrap_half(m1 - u_ref).abs() {
                        m0
                    } else {
                        m1
                    };
                    (PI * (nu_v + mp)).sin()
                };
                let nu_r = brentq(f_ex, nu_grid[i], nu_grid[i + 1], 1.0e-12);
                if f_ex(nu_r).abs() > 1.0e-4 {
                    continue;
                }
                if rts.last().is_some_and(|r| (nu_r - r.0).abs() < 1.0e-4) {
                    continue;
                }
                let e_r = ip - rmu / (nu_r * nu_r);
                let (zo_r, zc_r, zc_amps_r, a_1d, a_3d, gj) =
                    coupled_d2_channel_state(ip, rmu, cd, nu_r);
                rts.push((nu_r, e_r, zo_r, zc_r, zc_amps_r, a_1d, a_3d, gj));
            }
        }
        rts
    };

    let r_a = extract_roots(&u_a);
    let r_b = extract_roots(&u_b);

    let mut anc_a = Vec::new();
    let mut anc_b = Vec::new();
    for &anc in cd.anchors_1d2.iter().chain(cd.anchors_3d2.iter()) {
        let da = r_a.iter().map(|r| (r.1 - anc[1]).abs()).fold(f64::INFINITY, f64::min);
        let db = r_b.iter().map(|r| (r.1 - anc[1]).abs()).fold(f64::INFINITY, f64::min);
        if da <= db {
            anc_a.push(anc);
        } else {
            anc_b.push(anc);
        }
    }
    let lad_a = label_roots_from_anchors(&r_a, &anc_a, ip, ground_n, 2, 0, 2.0);
    let lad_b = label_roots_from_anchors(&r_b, &anc_b, ip, ground_n, 2, 1, 2.0);

    let e1_tr: BTreeMap<usize, f64> =
        cd.anchors_1d2.iter().map(|a| (a[0].round() as usize, a[1])).collect();
    let e3_tr: BTreeMap<usize, f64> =
        cd.anchors_3d2.iter().map(|a| (a[0].round() as usize, a[1])).collect();
    let common_ns: Vec<usize> = e1_tr.keys().filter(|k| e3_tr.contains_key(k)).copied().collect();
    let ord_lt: BTreeMap<usize, bool> =
        common_ns.iter().map(|&n| (n, e1_tr[&n] < e3_tr[&n])).collect();
    let gap_arr: Vec<f64> =
        u_a.iter().zip(u_b.iter()).map(|(&a, &b)| wrap_half(a - b).abs()).collect();

    let is_1d2_lower = |n: usize, nu_mid: f64| -> bool {
        if common_ns.is_empty() {
            return true;
        }
        if n <= common_ns[0] {
            return ord_lt[&common_ns[0]];
        }
        if n >= *common_ns.last().unwrap() {
            return ord_lt[common_ns.last().unwrap()];
        }
        if let Some(&v) = ord_lt.get(&n) {
            return v;
        }
        let lo_n = *common_ns.iter().rfind(|&&k| k < n).unwrap();
        let hi_n = *common_ns.iter().find(|&&k| k > n).unwrap();
        if ord_lt[&lo_n] == ord_lt[&hi_n] {
            return ord_lt[&lo_n];
        }
        let nu_lo = (rmu / (ip - 0.5 * (e1_tr[&lo_n] + e3_tr[&lo_n])).max(1.0)).sqrt();
        let nu_hi = (rmu / (ip - 0.5 * (e1_tr[&hi_n] + e3_tr[&hi_n])).max(1.0)).sqrt();
        let (a_lo, a_hi) = (nu_lo.min(nu_hi), nu_lo.max(nu_hi));
        let mut best_g = f64::INFINITY;
        let mut nu_cr = 0.5 * (a_lo + a_hi);
        for (i, &nv) in nu_grid.iter().enumerate() {
            if nv >= a_lo && nv <= a_hi && gap_arr[i] < best_g {
                best_g = gap_arr[i];
                nu_cr = nv;
            }
        }
        if nu_mid > nu_cr {
            ord_lt[&hi_n]
        } else {
            ord_lt[&lo_n]
        }
    };

    let mut m1 = BTreeMap::new();
    let mut m3 = BTreeMap::new();
    let mut all_ns: Vec<usize> = lad_a.keys().chain(lad_b.keys()).copied().collect();
    all_ns.sort();
    all_ns.dedup();
    for n in all_ns {
        match (lad_a.get(&n), lad_b.get(&n)) {
            (Some(a), Some(b)) => {
                let (lo, hi) = if a.energy_cm <= b.energy_cm { (a, b) } else { (b, a) };
                let nu_mid = (rmu / (ip - 0.5 * (lo.energy_cm + hi.energy_cm)).max(1.0e-6)).sqrt();
                let (mut lv1, mut lv3) = if is_1d2_lower(n, nu_mid) {
                    (lo.clone(), hi.clone())
                } else {
                    (hi.clone(), lo.clone())
                };
                lv1.s = 0;
                lv3.s = 1;
                m1.insert(n, lv1);
                m3.insert(n, lv3);
            }
            (Some(a), None) => {
                let mut lv1 = a.clone();
                lv1.s = 0;
                m1.insert(n, lv1);
            }
            (None, Some(b)) => {
                let mut lv3 = b.clone();
                lv3.s = 1;
                m3.insert(n, lv3);
            }
            (None, None) => {}
        }
    }
    (m1, m3)
}

/// Evaluate an exact local root of a single-series MQDT model at `n > last.n` instead of freezing
/// the quantum defect at `nu_max = 80`.
pub(super) fn solve_single_series_high_n(
    ip: f64,
    rmu: f64,
    use_eip: bool,
    ser: &MqdtSingleSeriesData,
    n: usize,
    last: &DivalentLevel,
) -> Option<DivalentLevel> {
    if n <= last.n {
        return None;
    }
    let mu_int = last.quantum_defect.floor();
    let mu_hint_frac = last.quantum_defect - mu_int;
    let mut nu_est = (n as f64 - last.quantum_defect).max(last.nu + 0.5);
    for _ in 0..8 {
        let e_cm = ip - rmu / (nu_est * nu_est);
        let (keff, _, _, _) = eval_single_keff(ip, rmu, use_eip, ser, e_cm, nu_est);
        let mu_frac = (keff.atan() / PI).rem_euclid(1.0);
        let dmu = wrap_half(mu_frac - mu_hint_frac);
        let next = n as f64 - (mu_int + mu_hint_frac + dmu);
        if (next - nu_est).abs() < 1.0e-9 {
            nu_est = next;
            break;
        }
        nu_est = 0.5 * (nu_est + next);
    }
    let lo = (nu_est - 0.15).max(last.nu + 0.5);
    let hi = nu_est + 0.15;
    if hi <= lo {
        return None;
    }
    let f_ex = |nu_v: f64| -> f64 {
        let ev = ip - rmu / (nu_v * nu_v);
        let (ke, _, _, _) = eval_single_keff(ip, rmu, use_eip, ser, ev, nu_v);
        (PI * (nu_v + ke.atan() / PI)).sin()
    };
    let mut a = lo;
    let mut b = hi;
    let fa = f_ex(a);
    let fb = f_ex(b);
    if fa * fb > 0.0 {
        let n_sub = 24usize;
        let step = (hi - lo) / (n_sub as f64);
        let mut found = false;
        let mut prev_x = lo;
        let mut prev_f = fa;
        for i in 1..=n_sub {
            let x = lo + step * (i as f64);
            let fx = f_ex(x);
            if prev_f * fx <= 0.0 {
                a = prev_x;
                b = x;
                found = true;
                break;
            }
            prev_x = x;
            prev_f = fx;
        }
        if !found {
            return None;
        }
    }
    let nu_r = brentq(f_ex, a, b, 1.0e-12);
    if !nu_r.is_finite() || f_ex(nu_r).abs() > 1.0e-4 {
        return None;
    }
    let e_r = ip - rmu / (nu_r * nu_r);
    let (_, zo2, zc2, zc_amps) = eval_single_keff(ip, rmu, use_eip, ser, e_r, nu_r);
    let a_open = zo2.max(0.0).sqrt();
    let (a_s0, a_s1) = if ser.s == 0 { (a_open, 0.0) } else { (0.0, a_open) };
    let gj = if ser.j <= 0.0 { 0.0 } else { lande_gj_ls(ser.l, ser.s as f64, ser.j) };
    Some(DivalentLevel {
        methods: vec![Method::TwoElectronMqdt],
        n,
        l: ser.l,
        s: ser.s,
        j: ser.j,
        energy_cm: e_r,
        binding_energy_cm: ip - e_r,
        nu: nu_r,
        quantum_defect: (n as f64) - nu_r,
        open_channel_fraction: zo2,
        closed_channel_fractions: zc2,
        closed_channel_amps: zc_amps,
        ls_singlet_amp: a_s0,
        ls_triplet_amp: a_s1,
        lande_gj: gj,
        field_methods: Default::default(),
    })
}

/// Evaluate an exact local root of the coupled `1D2/3D2` MQDT model at `n > last.n` instead of
/// freezing the quantum defect at `nu_max = 80`.
pub(super) fn solve_coupled_d2_high_n(
    ip: f64,
    rmu: f64,
    cd: &MqdtCoupledD2Data,
    n: usize,
    s: usize,
    last: &DivalentLevel,
) -> Option<DivalentLevel> {
    if n <= last.n {
        return None;
    }
    let mu_int = last.quantum_defect.floor();
    let mu_hint_frac = last.quantum_defect - mu_int;
    let pick_mu = |nu_v: f64| -> f64 {
        let ev = ip - rmu / (nu_v * nu_v);
        let (kv, _, _, _) = eval_k_coupled_d2(ip, rmu, cd, ev);
        let (wv, _) = eigh_2x2(kv);
        let m0 = wv[0].atan() / PI;
        let m1 = wv[1].atan() / PI;
        if wrap_half(m0 - mu_hint_frac).abs() <= wrap_half(m1 - mu_hint_frac).abs() {
            m0
        } else {
            m1
        }
    };
    let mut nu_est = (n as f64 - last.quantum_defect).max(last.nu + 0.5);
    for _ in 0..10 {
        let m_sel = pick_mu(nu_est);
        let dmu = wrap_half(m_sel - mu_hint_frac);
        let next = n as f64 - (mu_int + mu_hint_frac + dmu);
        if (next - nu_est).abs() < 1.0e-9 {
            nu_est = next;
            break;
        }
        nu_est = 0.5 * (nu_est + next);
    }
    let lo = (nu_est - 0.15).max(last.nu + 0.5);
    let hi = nu_est + 0.15;
    if hi <= lo {
        return None;
    }
    let f_ex = |nu_v: f64| -> f64 { (PI * (nu_v + pick_mu(nu_v))).sin() };
    let mut a = lo;
    let mut b = hi;
    let fa = f_ex(a);
    let fb = f_ex(b);
    if fa * fb > 0.0 {
        let n_sub = 24usize;
        let step = (hi - lo) / (n_sub as f64);
        let mut found = false;
        let mut prev_x = lo;
        let mut prev_f = fa;
        for i in 1..=n_sub {
            let x = lo + step * (i as f64);
            let fx = f_ex(x);
            if prev_f * fx <= 0.0 {
                a = prev_x;
                b = x;
                found = true;
                break;
            }
            prev_x = x;
            prev_f = fx;
        }
        if !found {
            return None;
        }
    }
    let nu_r = brentq(f_ex, a, b, 1.0e-12);
    if !nu_r.is_finite() || f_ex(nu_r).abs() > 1.0e-4 {
        return None;
    }
    let e_r = ip - rmu / (nu_r * nu_r);
    let (zo2, zc2, zc_amps, a_1d2, a_3d2, lande_gj) = coupled_d2_channel_state(ip, rmu, cd, nu_r);
    Some(DivalentLevel {
        methods: vec![Method::TwoElectronMqdt],
        n,
        l: 2,
        s,
        j: 2.0,
        energy_cm: e_r,
        binding_energy_cm: ip - e_r,
        nu: nu_r,
        quantum_defect: (n as f64) - nu_r,
        open_channel_fraction: zo2,
        closed_channel_fractions: zc2,
        closed_channel_amps: zc_amps,
        ls_singlet_amp: a_1d2,
        ls_triplet_amp: a_3d2,
        lande_gj,
        field_methods: Default::default(),
    })
}
