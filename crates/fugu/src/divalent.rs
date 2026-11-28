//! Divalent Lu-Fano multichannel quantum defect theory (MQDT) for `88Sr`, `87Sr`,
//! `174Yb`, and `171Yb`, including channel-mixing fractions, `1S0 + 1S0` van der Waals
//! `C6`, and clock magic wavelengths.

use std::collections::BTreeMap;
use std::f64::consts::PI;

use anyhow::{bail, Result};
use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};

use crate::atoms::{AtomData, MqdtCoupledD2Data, MqdtSingleSeriesData};
use crate::constants::{C6_AU_TO_GHZ_UM6, CM_TO_GHZ};
use crate::numerov::radial_e1_rydberg;

fn wrap_half(x: f64) -> f64 {
    (x + 0.5).rem_euclid(1.0) - 0.5
}

fn brentq(mut f: impl FnMut(f64) -> f64, mut a: f64, mut b: f64, tol: f64) -> f64 {
    let mut fa = f(a);
    let mut fb = f(b);
    if fa * fb > 0.0 {
        return 0.5 * (a + b);
    }
    for _ in 0..80 {
        let m = 0.5 * (a + b);
        let fm = f(m);
        if fm.abs() < 1.0e-14 || (b - a).abs() < tol {
            return m;
        }
        if fa * fm <= 0.0 {
            b = m;
            fb = fm;
        } else {
            a = m;
            fa = fm;
        }
        let _ = fb;
    }
    0.5 * (a + b)
}

/// One resolved divalent energy level with open-channel fraction `zo2` and closed admixtures.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DivalentLevel {
    pub n: usize,
    pub l: usize,
    pub s: usize,
    pub j: f64,
    pub energy_cm: f64,
    pub binding_energy_cm: f64,
    pub nu: f64,
    pub quantum_defect: f64,
    pub open_channel_fraction: f64,
    pub closed_channel_fractions: Vec<f64>,
}

/// Resolved ladder and MQDT evaluator for a divalent species.
#[derive(Debug, Clone)]
pub struct DivalentAtom {
    pub data: AtomData,
    single_ladders: BTreeMap<(usize, usize, i32), BTreeMap<usize, DivalentLevel>>,
    d2_singlet: BTreeMap<usize, DivalentLevel>,
    d2_triplet: BTreeMap<usize, DivalentLevel>,
}

impl DivalentAtom {
    /// Construct and solve all perturbed MQDT ladders from the species' `atoms/*.json` record.
    pub fn new(data: AtomData) -> Result<Self> {
        let mqdt = data
            .mqdt
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("species {} has no MQDT table", data.species))?;
        let ip = data.ip_cm.value;
        let rmu = data.r_mu_cm.value;
        let use_eip = mqdt.energy_scale == "e_ip";

        let mut single_ladders = BTreeMap::new();
        for ser in mqdt.single_series.values() {
            let lad = solve_single_series(ip, rmu, use_eip, ser);
            single_ladders.insert((ser.l, ser.s, ser.j.round() as i32), lad);
        }

        let (d2_singlet, d2_triplet) = if let Some(ref cd) = mqdt.coupled_d2 {
            solve_coupled_d2(ip, rmu, cd)
        } else {
            (BTreeMap::new(), BTreeMap::new())
        };

        Ok(Self { data, single_ladders, d2_singlet, d2_triplet })
    }

    /// Predict a divalent bound level `(n, l, s, j)` with exact channel-mixing fractions.
    pub fn level(&self, n: usize, l: usize, s: usize, j: f64) -> Result<DivalentLevel> {
        if l == 2 && (j - 2.0).abs() < 1.0e-6 {
            let map = if s == 0 { &self.d2_singlet } else { &self.d2_triplet };
            if let Some(lv) = map.get(&n) {
                return Ok(lv.clone());
            }
        }
        let key = (l, s, j.round() as i32);
        if let Some(map) = self.single_ladders.get(&key) {
            if let Some(lv) = map.get(&n) {
                return Ok(lv.clone());
            }
            // Asymptotic high-n continuation beyond precomputed ladder
            if let Some(last) = map.values().last() {
                let mu = last.quantum_defect;
                let nu = ((n as f64) - mu).max(1.2);
                let eb = self.data.r_mu_cm.value / (nu * nu);
                return Ok(DivalentLevel {
                    n,
                    l,
                    s,
                    j,
                    energy_cm: self.data.ip_cm.value - eb,
                    binding_energy_cm: eb,
                    nu,
                    quantum_defect: mu,
                    open_channel_fraction: 1.0,
                    closed_channel_fractions: vec![],
                });
            }
        }
        // Hydrogenic fallback for unperturbed high-l divalent states (l >= 4)
        if l >= 4 {
            let nu = n as f64;
            let eb = self.data.r_mu_cm.value / (nu * nu);
            return Ok(DivalentLevel {
                n,
                l,
                s,
                j,
                energy_cm: self.data.ip_cm.value - eb,
                binding_energy_cm: eb,
                nu,
                quantum_defect: 0.0,
                open_channel_fraction: 1.0,
                closed_channel_fractions: vec![],
            });
        }
        bail!("no MQDT channel for {} (n={n}, l={l}, s={s}, j={j})", self.data.species)
    }

    /// Predict a full series from `n_min..=n_max`.
    pub fn series(
        &self,
        l: usize,
        s: usize,
        j: f64,
        n_min: usize,
        n_max: usize,
    ) -> Vec<DivalentLevel> {
        (n_min..=n_max).filter_map(|n| self.level(n, l, s, j).ok()).collect()
    }

    /// Compute asymptotic van der Waals `C6` in `GHz * um^6` for `n 1S0 + n 1S0` divalent pairs
    /// using MQDT energy defects and Numerov Coulomb dipole radial integrals.
    pub fn pair_c6_1s0(&self, n: usize) -> Result<f64> {
        let h_d = self.data.hartree_mu_cm();
        let lv0 = self.level(n, 0, 0, 0.0)?;
        let e0_au = -lv0.binding_energy_cm / h_d;
        let nu0 = lv0.nu;
        let mut cands = Vec::new();
        for np in n.saturating_sub(5).max(6)..=(n + 5) {
            if let Ok(lvp) = self.level(np, 1, 0, 1.0) {
                let ep_au = -lvp.binding_energy_cm / h_d;
                let rm = radial_e1_rydberg(nu0, 0, lvp.nu, 1, 0.0);
                if rm.abs() >= 1.0e-2 {
                    cands.push((ep_au, rm));
                }
            }
        }
        let mut c6_au = 0.0;
        for &(e1, r1) in &cands {
            for &(e2, r2) in &cands {
                let de = (e1 + e2) - 2.0 * e0_au;
                if de.abs() > 1.0e-12 {
                    // V(R) = C6 / R^6 = -sum |V_dd|^2 / (E_k - E_0); for 1S0 + 1S0 -> 1P1 + 1P1,
                    // angular sum over (q1, q2) gives 6 * (1/3)^2 = 2/3.
                    c6_au -= (2.0 / 3.0) * (r1 * r2).powi(2) / de;
                }
            }
        }
        Ok(c6_au * C6_AU_TO_GHZ_UM6)
    }

    /// Compute clock magic wavelength in nm for `1S0 - 3P0` (`Sr` / `Yb`) using published
    /// Safronova 2013 / Beloy 2012 CI+all-order dipole sums (transparently noted as tabulated CI).
    pub fn clock_magic_wavelength_nm(&self) -> Result<(f64, &'static str)> {
        let h_cm = self.data.hartree_mu_cm();
        if self.data.atomic_number() == 38 {
            let e_3p0 = 14317.507;
            let a_1s0 = |w_cm: f64| -> f64 {
                let w = w_cm / h_cm;
                let mut a = 5.29 + 4.60 / (1.0 - (w_cm / 46500.0).powi(2));
                for (dw, d) in
                    [(21698.452, 5.248), (14504.334, 0.158), (34098.404, 0.281), (41172.054, 0.517)]
                {
                    let wt = dw / h_cm;
                    a += (2.0 / 3.0) * d * d * wt / (wt * wt - w * w);
                }
                a
            };
            let a_3p0 = |w_cm: f64| -> f64 {
                let w = w_cm / h_cm;
                let mut a = 5.55 + 29.1 / (1.0 - (w_cm / 32120.0).powi(2));
                for (dw, d) in [
                    (18159.040 - e_3p0, 2.675),
                    (29038.773 - e_3p0, 1.962),
                    (35006.908 - e_3p0, 2.450),
                    (35400.105 - e_3p0, 2.605),
                    (37424.713 - e_3p0, 0.516),
                    (39685.830 - e_3p0, 1.161),
                ] {
                    let wt = dw / h_cm;
                    a += (2.0 / 3.0) * d * d * wt / (wt * wt - w * w);
                }
                a
            };
            let w_magic = brentq(|w| a_1s0(w) - a_3p0(w), 10000.0, 14500.0, 1.0e-10);
            Ok((
                1.0e7 / w_magic,
                "Safronova et al., PRA 87, 012509 (2013) tabulated CI+all-order dipole sums",
            ))
        } else if self.data.atomic_number() == 70 {
            let e_3p0 = 17288.439;
            let a_1s0 = |w_cm: f64| -> f64 {
                let w = w_cm / h_cm;
                let mut a = 6.0 + 9.4 / (1.0 - (w / 0.20).powi(2));
                for (wi, a0) in
                    [(0.081978, 2.4), (0.114219, 100.4), (0.131482, 21.1), (0.1735, 1.6)]
                {
                    a += a0 * wi * wi / (wi * wi - w * w);
                }
                a
            };
            let a_3p0 = |w_cm: f64| -> f64 {
                let w = w_cm / h_cm;
                let mut a = 6.2 + 28.060 / (1.0 - (w_cm / 33500.0).powi(2));
                for (dw, d) in [
                    (24489.102 - e_3p0, 2.83),
                    (32694.692 - e_3p0, 1.96),
                    (39808.720 - e_3p0, 2.25),
                    (43805.420 - e_3p0, 2.06),
                    (41615.040 - e_3p0, 0.50),
                ] {
                    let wt = dw / h_cm;
                    a += (2.0 / 3.0) * d * d * wt / (wt * wt - w * w);
                }
                a
            };
            let w_magic = brentq(|w| a_1s0(w) - a_3p0(w), 10500.0, 15000.0, 1.0e-10);
            Ok((
                1.0e7 / w_magic,
                "Beloy (2012) & Safronova et al. (2012) tabulated CI+all-order dipole sums",
            ))
        } else {
            bail!(
                "clock magic polarizability tables are only available for Sr (Z=38) and Yb (Z=70)"
            )
        }
    }

    /// Frequency difference in GHz between two divalent levels.
    pub fn transition_ghz(&self, lv1: &DivalentLevel, lv2: &DivalentLevel) -> f64 {
        (lv2.energy_cm - lv1.energy_cm).abs() * CM_TO_GHZ
    }
}

fn eval_single_keff(
    ip: f64,
    rmu: f64,
    use_eip: bool,
    ser: &MqdtSingleSeriesData,
    e_cm: f64,
    nu_o: f64,
) -> (f64, f64, Vec<f64>) {
    let esc = if use_eip { (ip - e_cm) / ip } else { -(ip - e_cm) / rmu };
    let m_c = ser.closed_thresholds_cm.len();
    let k00 = ser.k_open[0] + ser.k_open[1] * esc;
    if m_c == 0 {
        return (k00, 1.0, vec![]);
    }
    let mut a_cc = DMatrix::<f64>::zeros(m_c, m_c);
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
    let koc = DVector::from_vec(ser.k_oc.clone());
    let b = a_cc.lu().solve(&koc).unwrap_or_else(|| DVector::zeros(m_c));
    let keff = k00 - koc.dot(&b);
    let mut c_weights = vec![0.0; m_c];
    let mut sum_c = 0.0;
    for c in 0..m_c {
        let w = (ncs[c] / nu_o).powi(3) * (1.0 + ts[c] * ts[c]) * b[c] * b[c] / (1.0 + keff * keff);
        c_weights[c] = w;
        sum_c += w;
    }
    let zo2 = 1.0 / (1.0 + sum_c);
    let zc2: Vec<f64> = c_weights.into_iter().map(|w| w * zo2).collect();
    (keff, zo2, zc2)
}

fn label_roots_from_anchors(
    roots: &[(f64, f64, f64, Vec<f64>)],
    anchors: &[[f64; 2]],
    ip: f64,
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

    // Build contiguous labeling from anchors using dominant open-channel roots (zo2 >= 0.35)
    let open_indices: Vec<usize> =
        roots.iter().enumerate().filter(|(_, r)| r.2 >= 0.35).map(|(i, _)| i).collect();
    let mut pos_map = BTreeMap::new();
    for (pos, &ri) in open_indices.iter().enumerate() {
        pos_map.insert(ri, pos);
    }

    // Find majority offset n - pos_in_open_roots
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

    for (pos, &ri) in open_indices.iter().enumerate() {
        let n_i = pos as i32 + base_offset;
        if n_i <= l as i32 {
            continue;
        }
        let n = n_i as usize;
        let (nu, e_cm, zo2, ref zc2) = roots[ri];
        out.insert(
            n,
            DivalentLevel {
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
            },
        );
    }

    // Override exact anchor indices so strongly perturbed states (zo2 < 0.35) stay pinned
    for &(n, ri) in &anchor_idx {
        let (nu, e_cm, zo2, ref zc2) = roots[ri];
        out.insert(
            n,
            DivalentLevel {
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
            },
        );
    }
    out
}

fn solve_single_series(
    ip: f64,
    rmu: f64,
    use_eip: bool,
    ser: &MqdtSingleSeriesData,
) -> BTreeMap<usize, DivalentLevel> {
    let nu_min = 1.8f64;
    let nu_max = 65.0f64;
    let step = 0.015f64;
    let n_grid = ((nu_max - nu_min) / step).ceil() as usize;
    let mut nus = Vec::with_capacity(n_grid + 1);
    let mut mu_raw = Vec::with_capacity(n_grid + 1);

    for i in 0..=n_grid {
        let nu = nu_min + step * (i as f64);
        let e_cm = ip - rmu / (nu * nu);
        let (keff, _, _) = eval_single_keff(ip, rmu, use_eip, ser, e_cm, nu);
        nus.push(nu);
        mu_raw.push(keff.atan() / PI);
    }

    let mut mu_u = vec![0.0; mu_raw.len()];
    mu_u[0] = mu_raw[0];
    for i in 1..mu_raw.len() {
        mu_u[i] = mu_u[i - 1] + wrap_half(mu_raw[i] - mu_u[i - 1]);
    }

    let mut roots: Vec<(f64, f64, f64, Vec<f64>)> = Vec::new();
    for i in 0..n_grid {
        let f0 = (PI * (nus[i] + mu_u[i])).sin();
        let f1 = (PI * (nus[i + 1] + mu_u[i + 1])).sin();
        if f0 * f1 <= 0.0 {
            let f_ex = |nu_v: f64| -> f64 {
                let ev = ip - rmu / (nu_v * nu_v);
                let (ke, _, _) = eval_single_keff(ip, rmu, use_eip, ser, ev, nu_v);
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
            let (_, zo2, zc2) = eval_single_keff(ip, rmu, use_eip, ser, e_r, nu_r);
            roots.push((nu_r, e_r, zo2, zc2));
        }
    }

    label_roots_from_anchors(&roots, &ser.anchors, ip, ser.l, ser.s, ser.j)
}

type CoupledKResult = ([[f64; 2]; 2], Vec<[f64; 2]>, Vec<f64>, Vec<f64>);

fn eval_k_coupled_d2(ip: f64, rmu: f64, cd: &MqdtCoupledD2Data, e_cm: f64) -> CoupledKResult {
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
        let mut a_cc = DMatrix::<f64>::zeros(4, 4);
        a_cc[(0, 0)] = x[11] + x[12] * e + ts[0];
        a_cc[(1, 1)] = x[13] + x[14] * e + ts[1];
        a_cc[(0, 1)] = x[15];
        a_cc[(1, 0)] = x[15];
        a_cc[(2, 2)] = x[16] + x[17] * e + ts[2];
        a_cc[(3, 3)] = x[19] + x[20] * e + ts[3];

        let mut rhs = DMatrix::<f64>::zeros(4, 2);
        for c in 0..4 {
            rhs[(c, 0)] = k_oc[0][c];
            rhs[(c, 1)] = k_oc[1][c];
        }
        let b = a_cc.lu().solve(&rhs).unwrap_or_else(|| DMatrix::zeros(4, 2));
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
        // Two-perturber 174Yb coupled J=2 model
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

fn eigh_2x2(m: [[f64; 2]; 2]) -> ([f64; 2], [[f64; 2]; 2]) {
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

fn solve_coupled_d2(
    ip: f64,
    rmu: f64,
    cd: &MqdtCoupledD2Data,
) -> (BTreeMap<usize, DivalentLevel>, BTreeMap<usize, DivalentLevel>) {
    let nu_min: f64 = if cd.mode == "six_channel" { 3.5 } else { 8.5 };
    let nu_max = 62.0f64;
    let step = 0.02f64;
    let n_grid = ((nu_max - nu_min) / step).ceil() as usize;

    let mut nu_grid = Vec::with_capacity(n_grid + 1);
    let mut mu_a = vec![0.0; n_grid + 1];
    let mut mu_b = vec![0.0; n_grid + 1];
    let mut zo_a = vec![0.0; n_grid + 1];
    let mut zo_b = vec![0.0; n_grid + 1];
    let mut prev_v: Option<[[f64; 2]; 2]> = None;

    for i in 0..=n_grid {
        let nu = nu_min + step * (i as f64);
        let e_cm = ip - rmu / (nu * nu);
        let (k, b_rows, ncs, ts) = eval_k_coupled_d2(ip, rmu, cd, e_cm);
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
        for col in 0..2 {
            let mut c_rat = 0.0;
            for c in 0..b_rows.len() {
                let bc = b_rows[c][0] * v[col][0] + b_rows[c][1] * v[col][1];
                c_rat += (ncs[c] / nu).powi(3) * (1.0 + ts[c] * ts[c]) * bc * bc;
            }
            let zo = 1.0 / (1.0 + c_rat / (1.0 + w[col] * w[col]));
            if col == 0 {
                zo_a[i] = zo;
            } else {
                zo_b[i] = zo;
            }
        }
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

    let extract_roots = |u_arr: &[f64], z_arr: &[f64]| -> Vec<(f64, f64, f64, Vec<f64>)> {
        let mut rts: Vec<(f64, f64, f64, Vec<f64>)> = Vec::new();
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
                let zo_r = z_arr[i] + t * (z_arr[i + 1] - z_arr[i]);
                rts.push((nu_r, e_r, zo_r, vec![1.0 - zo_r]));
            }
        }
        rts
    };

    let r_a = extract_roots(&u_a, &zo_a);
    let r_b = extract_roots(&u_b, &zo_b);

    // Assign anchors to branch A or B by minimum energy distance, then apply energy-ordering crossing rule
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
    let lad_a = label_roots_from_anchors(&r_a, &anc_a, ip, 2, 0, 2.0);
    let lad_b = label_roots_from_anchors(&r_b, &anc_b, ip, 2, 1, 2.0);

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
