//! Bound-state energy corrections for light one-electron atoms.
//! CODATA 2022, Sec. III A, https://doi.org/10.1063/5.0279860.
//! No measured line frequency or fitted quantum defect enters this model.
use super::*;
use crate::constants::{A0_M, G_S, M_E_OVER_M_P};
use crate::nuclear_data::{NuclearData, NuclearRecord};
use std::f64::consts::{LN_2, PI};

/// Euler–Mascheroni constant γ.
const EULER_GAMMA: f64 = 0.577_215_664_901_532_9;
/// Riemann zeta ζ(3).
const ZETA_3: f64 = 1.202_056_903_159_594_2;
/// Riemann zeta ζ(5).
const ZETA_5: f64 = 1.036_927_755_143_37;
/// Polylogarithm a₄ = Li₄(1/2) = Σ_{n≥1} 1 / (2^n n^4).
const LI4_HALF: f64 = 0.517_479_061_673_899_4;
/// Electron-to-muon mass ratio (CODATA 2022, Table XXIX).
const ME_OVER_MMU: f64 = 1.0 / 206.768_282_7;
/// Reduced electron Compton wavelength ħ/(m_e c) in femtometers.
const LBAR_C_FM: f64 = ALPHA_FS * A0_M * 1.0e15;
/// Bohr radius in femtometers.
const A0_FM: f64 = A0_M * 1.0e15;
/// Conversion from kHz to Hartree.
const KHZ_TO_HA: f64 = 1.0e-3 / HA_TO_MHZ;
/// Electron anomalous magnetic moment a_e = (|g_s| - 2) / 2.
const ELECTRON_ANOMALY_AE: f64 = 0.5 * (G_S - 2.0);
/// Effective proton Friar radius r_pF in fm (CODATA 2022, Eq. 51).
const PROTON_FRIAR_FM: f64 = 1.947;
/// Effective neutron Friar radius r_nF in fm (CODATA 2022, Eq. 53).
const NEUTRON_FRIAR_FM: f64 = 1.43;
/// Evaluated proton Zemach radius r_Z^p in fm from Bonn dispersive analysis
/// (Lin, Hammer & Meißner 2021/2022, arXiv:2211.05419: 1.054 +0.003/-0.002 +0.000/-0.001 fm).
const PROTON_ZEMACH_FM: f64 = 1.054;
/// Proton inelastic two-photon-exchange polarizability Δ_pol^p for 1H nS HFS
/// (Tomalak, Eur. Phys. J. A 55, 64, 2019: 1.91(54) ppm).
const PROTON_HFS_DELTA_POL: f64 = 1.91e-6;
/// Hadronic vacuum-polarization shift Δ_hVP^p for 1H nS HFS
/// (Antognini, Hagelstein & Pascalutsa, Annu. Rev. Nucl. Part. Sci. 72, 389, 2022, Eq. 41:
/// +0.077 kHz / E_F = +0.054 ppm).
const PROTON_HFS_DELTA_HVP: f64 = 0.054e-6;
/// Electroweak (Z-boson exchange) shift Δ_weak^p for 1H nS HFS (Karshenboim, Phys. Rep. 422, 1,
/// 2005; Carlson, Nazaryan & Griffioen, Phys. Rev. A 78, 022517, 2008).
const PROTON_HFS_DELTA_WEAK: f64 = 0.058e-6;
/// Neutral 1H atomic mass in unified atomic mass units (AME2020).
const PROTIUM_MASS_U: f64 = 1.007_825_031_898;
/// Neutral 2H atomic mass in unified atomic mass units (AME2020).
const DEUTERIUM_MASS_U: f64 = 2.014_101_777_844;
/// Neutral 4He atomic mass in unified atomic mass units (AME2020).
const HELIUM4_MASS_U: f64 = 4.002_603_254_13;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HydrogenSpectrum {
    PointDirac,
    BoundQed,
}

impl HydrogenSpectrum {
    pub fn limits(self) -> &'static str {
        match self {
            Self::PointDirac => POINT_DIRAC_LIMITS,
            Self::BoundQed => "CODATA 2022 Sec. III A bound-state QED, relativistic recoil, and finite nuclear size/polarizability for evaluated hydrogen isotopes (1H, 2H) and Yerokhin–Shabaev n=1,2 tables for 4He+. When F is requested, catalog ground-state 1S uses the stored experimental HFS interval when present (tagged stored_catalog) while other F levels use analytic relativistic QED hyperfine shifts including state-dependent D_21 recoil (2S vs 1S), point muonic VP, and for spin-1/2 nuclei radiative Zemach, elastic recoil, and static Bodwin–Yennie recoil; for 1H (Z=1, A=1), the evaluated Bonn dispersive proton Zemach radius (1.054 fm), Tomalak (2019) inelastic polarizability (+1.91(54) ppm), hadronic VP (+0.054 ppm), and electroweak shift (+0.058 ppm) are used, while other spin-1/2 nuclei use the equal-dipole Zemach radius. Uncomputed higher-order QED / r_p input uncertainty (~1.6 kHz on 1H 1S-2S), proton polarizability uncertainty (±0.54 ppm ≈ ±766 Hz on 1H 1S HFS), proton Zemach-radius uncertainty (~±160 Hz on 1H 1S HFS), radiative-recoil/higher-order HFS QED (~0.1–0.2 ppm on 1H 1S HFS), and nuclear magnetic-moment input uncertainty (~4.6 Hz on 1H 1S HFS) remain. Matrix elements are unchanged. Model uncertainty is unquantified.",
        }
    }

    pub fn methods(self) -> Vec<Method> {
        match self {
            Self::PointDirac => vec![Method::HydrogenAnalytic],
            Self::BoundQed => vec![Method::HydrogenAnalytic, Method::BoundStateQed],
        }
    }

    /// Electronic binding, with the sign opposite to the level energy.
    pub fn binding_cm(self, data: &AtomData, state: &StateSpec) -> Result<f64> {
        let binding = point_dirac_binding_cm(data, state)?;
        if self == Self::PointDirac {
            return Ok(binding);
        }
        let corrected = binding - HA_TO_CM * shift_au(data, state, binding)?;
        if !corrected.is_finite() || corrected <= 0.0 {
            bail!("invalid corrected binding energy");
        }
        Ok(corrected)
    }

    /// Electronic level with optional hyperfine shift.
    pub fn level(
        self,
        data: &AtomData,
        state: &StateSpec,
        cache_dir: Option<&Path>,
    ) -> Result<AlkaliLevel> {
        let mut fine = state.clone();
        fine.f = None;
        let binding = self.binding_cm(data, &fine)?;
        let nu = data.z_net_f() * (data.r_mu_cm.value / binding).sqrt();
        let mut level = AlkaliLevel {
            methods: self.methods(),
            species: data.species.clone(),
            n: state.n,
            l: state.l,
            j: state.j,
            energy_au: -binding / HA_TO_CM,
            binding_energy_cm: binding,
            binding_energy_ghz: binding * CM_TO_GHZ,
            nu,
            quantum_defect: state.n as f64 - nu,
            method: match self {
                Self::PointDirac => "point_dirac_reduced_mass",
                Self::BoundQed => "point_dirac_bound_qed",
            }
            .into(),
            hyperfine: None,
        };
        match self {
            Self::PointDirac => apply_hyperfine_shift(data, cache_dir, state, &mut level)?,
            Self::BoundQed => apply_bound_qed_hyperfine_shift(data, state, &mut level)?,
        }
        Ok(level)
    }
}

#[derive(Clone, Copy, Debug)]
struct BoundQedNucleus {
    z: u32,
    a: u32,
    spin: f64,
    r_rms_fm: f64,
}

fn resolve_nuclear_record(data: &AtomData) -> Result<Option<&'static NuclearRecord>> {
    if let Some(rec) = data.nuclear_record() {
        if (data.mass_amu.value - rec.mass_u.value).abs() > 1.0e-3 {
            bail!(
                "species {} mass {} u contradicts evaluated isotope {} mass {} u",
                data.species,
                data.mass_amu.value,
                rec.isotope,
                rec.mass_u.value
            );
        }
        return Ok(Some(rec));
    }
    let a = data.mass_amu.value.round();
    if !(1.0..=300.0).contains(&a) {
        return Ok(None);
    }
    Ok(NuclearData::get(data.atomic_number(), a as u32)
        .filter(|rec| (data.mass_amu.value - rec.mass_u.value).abs() <= 1.0e-3))
}

fn resolve_bound_qed_nucleus(data: &AtomData) -> Result<BoundQedNucleus> {
    let z = data.atomic_number();
    // Validate species/mass consistency when an evaluated catalog nuclear record exists.
    let rec = resolve_nuclear_record(data)?;
    let (a, expected_mass, spin) = match z {
        1 => {
            if (data.mass_amu.value - PROTIUM_MASS_U).abs() <= 1.0e-3 {
                (1u32, PROTIUM_MASS_U, 0.5)
            } else if (data.mass_amu.value - DEUTERIUM_MASS_U).abs() <= 1.0e-3 {
                (2u32, DEUTERIUM_MASS_U, 1.0)
            } else {
                bail!(
                    "CODATA 2022 bound-state QED supports 1H (~{PROTIUM_MASS_U} u) and 2H (~{DEUTERIUM_MASS_U} u); got mass {} u for {}",
                    data.mass_amu.value,
                    data.species
                );
            }
        }
        2 => {
            if (data.mass_amu.value - HELIUM4_MASS_U).abs() > 5.0e-3 {
                bail!(
                    "bound-state QED for Z=2 requires evaluated 4He nuclear parameters (mass ~{HELIUM4_MASS_U} u, got {} u)",
                    data.mass_amu.value
                );
            }
            if data.nuclear_spin_i.value.abs() > 1.0e-6 {
                bail!(
                    "4He+ bound-state QED requires nuclear spin I=0 (got {})",
                    data.nuclear_spin_i.value
                );
            }
            (4u32, HELIUM4_MASS_U, 0.0)
        }
        _ => bail!(
            "bound-state QED remainder tables are evaluated for Z=1 (1H, 2H) and Z=2 (4He+); Z={z} is unsupported"
        ),
    };
    if let Some(r) = rec {
        if r.z != z || r.a != a {
            bail!(
                "species {} (Z={}, A={}) contradicts mass {} u (expected ~{expected_mass} u for A={a})",
                data.species,
                r.z,
                r.a,
                data.mass_amu.value
            );
        }
    }
    let r_rms_fm = rec
        .and_then(|r| r.r_rms_fm.as_ref().map(|v| v.value))
        .unwrap_or_else(|| crate::default_r_rms_fm(z, Some(a)));
    Ok(BoundQedNucleus { z, a, spin, r_rms_fm })
}

fn harmonic(n: usize) -> f64 {
    (1..=n).map(|i| 1.0 / i as f64).sum()
}

/// Digamma plus Euler constant: ψ(n) + γ = H_{n-1}.
fn psi_plus_gamma(n: usize) -> f64 {
    (1..n).map(|i| 1.0 / i as f64).sum()
}

// CODATA 2022 Table V. Missing theoretical Bethe logarithms are not zero.
fn bethe_log(n: usize, l: usize) -> Result<f64> {
    Ok(match (n, l) {
        (1, 0) => 2.984_128_556,
        (2, 0) => 2.811_769_893,
        (3, 0) => 2.767_663_612,
        (4, 0) => 2.749_811_840,
        (6, 0) => 2.735_664_207,
        (8, 0) => 2.730_267_261,
        (2, 1) => -0.030_016_709,
        (4, 1) => -0.041_954_895,
        (4, 2) => -0.006_740_939,
        (6, 2) => -0.008_147_204,
        (8, 2) => -0.008_785_043,
        (12, 2) => -0.009_342_954,
        _ => bail!("no tabulated Bethe logarithm for n={n}, l={l}"),
    })
}

// CODATA 2022 Table VI (Z=1, π × G_REC(α) plus g0 + g1/n from n=4,5 for n=6,8)
// and Yerokhin & Shabaev, PRA 94, 012505 (2016), Table I (Z=2, π × G_REC(2α)).
fn pi_g_rec(z: u32, n: usize, l: usize, kappa: i32) -> Result<f64> {
    Ok(match (z, n, l, kappa) {
        (1, 1, 0, -1) => 9.720,
        (1, 2, 0, -1) => 14.899,
        (1, 3, 0, -1) => 15.242,
        (1, 4, 0, -1) => 15.115,
        (1, 5, 0, -1) => 14.941,
        (1, n, 0, -1) if n > 5 => 14.245 + 3.48 / n as f64,
        (1, 2, 1, 1) => 1.5097,
        (1, 2, 1, -2) => -2.1333,
        (1, _, l, _) if l >= 1 => 0.0,
        (2, 1, 0, -1) => 10.390,
        (2, 2, 0, -1) => 15.010,
        (2, 2, 1, 1) => 1.307_39,
        (2, 2, 1, -2) => -1.772_02,
        _ => bail!("no tabulated G_REC(Zα) for Z={z}, n={n}, l={l}, kappa={kappa}"),
    })
}

// CODATA 2022 Table VII (Z=1), CODATA 2010 / Mohr, Taylor & Newell, RMP 84, 1527 (2012)
// (finite-Z G_SE(α) for 4D3/2 and 6D3/2), and Yerokhin & Shabaev, JPCRD 44, 033103 (2015) (Z=2, n=1,2).
fn g_se(z: u32, n: usize, l: usize, kappa: i32) -> Result<f64> {
    Ok(match (z, n, l, kappa) {
        (1, 1, 0, -1) => -30.290_240,
        (1, 2, 0, -1) => -31.185_150,
        (1, 3, 0, -1) => -31.047_70,
        (1, 4, 0, -1) => -30.912_0,
        (1, 6, 0, -1) => -30.711,
        (1, 8, 0, -1) => -30.606,
        (1, 2, 1, 1) => -0.973_50,
        (1, 2, 1, -2) => -0.486_50,
        (1, 4, 1, 1) => -1.164_0,
        (1, 4, 1, -2) => -0.609_0,
        (1, 4, 2, 2) => 0.005_80,
        (1, 4, 2, -3) => 0.031_63,
        (1, 6, 2, 2) => 0.006_97,
        (1, 6, 2, -3) => 0.034_17,
        (1, 8, 2, 2) => 0.007_940,
        (1, 8, 2, -3) => 0.034_84,
        (1, 12, 2, 2) => 0.009_130,
        (1, 12, 2, -3) => 0.035_12,
        (2, 1, 0, -1) => -29.771_1,
        (2, 2, 0, -1) => -30.645_7,
        (2, 2, 1, 1) => -0.948_6,
        (2, 2, 1, -2) => -0.468_8,
        _ => bail!("no tabulated G_SE(Zα) for Z={z}, n={n}, l={l}, kappa={kappa}"),
    })
}

// CODATA 2022 Table VIII (Z=1; vanishes to 6 decimals for D states)
// and Yerokhin & Shabaev, JPCRD 44, 033103 (2015) (Z=2, n=1,2).
fn g_vp1(z: u32, n: usize, l: usize, kappa: i32) -> Result<f64> {
    Ok(match (z, n, l, kappa) {
        (1, 1, 0, -1) => -0.618_724,
        (1, 2, 0, -1) => -0.808_872,
        (1, 3, 0, -1) => -0.814_530,
        (1, 4, 0, -1) => -0.806_579,
        (1, 6, 0, -1) => -0.791_450,
        (1, 8, 0, -1) => -0.781_197,
        (1, 2, 1, 1) => -0.064_006,
        (1, 2, 1, -2) => -0.014_132,
        (1, 4, 1, 1) => -0.080_007,
        (1, 4, 1, -2) => -0.017_666,
        (1, _, 2, _) => 0.0,
        (2, 1, 0, -1) => -0.607_2,
        (2, 2, 0, -1) => -0.795_0,
        (2, 2, 1, 1) => -0.065_7,
        (2, 2, 1, -2) => -0.014_1,
        _ => bail!("no tabulated G_VP^(1)(Zα) for Z={z}, n={n}, l={l}, kappa={kappa}"),
    })
}

// CODATA 2022 Table IX: N(nℓ) for two-photon B_61 and nuclear E_nucl^(7).
fn n_b61(n: usize, l: usize) -> Result<f64> {
    Ok(match (n, l) {
        (1, 0) => 17.855_672_03,
        (2, 0) => 12.032_141_58,
        (3, 0) => 10.449_809,
        (4, 0) => 9.722_413,
        (6, 0) => 9.031_832,
        (8, 0) => 8.697_639,
        (2, 1) => 0.003_300_635,
        (4, 1) => -0.000_394_332,
        _ => bail!("no tabulated N(nℓ) for n={n}, l={l}"),
    })
}

// CODATA 2022 Table X (and Jentschura, Czarnecki & Pachucki, PRA 72, 062102 (2005)
// fine-structure intervals for 4D3/2 and 6D3/2): two-photon coefficient B_60(nℓ_j).
fn b60(n: usize, l: usize, kappa: i32) -> Result<f64> {
    Ok(match (n, l, kappa) {
        (1, 0, -1) => -78.7,
        (2, 0, -1) => -63.6,
        (3, 0, -1) => -60.5,
        (4, 0, -1) => -58.9,
        (6, 0, -1) => -56.9,
        (8, 0, -1) => -55.9,
        (2, 1, 1 | -2) => -1.8,
        (4, 1, 1 | -2) => -2.5,
        (4, 2, 2) => 0.199,
        (4, 2, -3) => 0.178,
        (6, 2, 2) => 0.230,
        (6, 2, -3) => 0.207,
        (8, 2, 2) => 0.245,
        (8, 2, -3) => 0.221,
        (12, 2, 2) => 0.259,
        (12, 2, -3) => 0.235,
        _ => bail!("no tabulated B_60 for n={n}, l={l}, kappa={kappa}"),
    })
}

// CODATA 2022 Sec. III A (two-photon B_71(nS) from B_71(1S) = -116 and exact n-difference).
fn b71_s(n: usize) -> f64 {
    let nf = n as f64;
    let diff = PI
        * (427.0 / 36.0 - 16.0 / 3.0 * LN_2)
        * (0.75 - 1.0 / nf + 1.0 / (4.0 * nf * nf) + psi_plus_gamma(n) - nf.ln());
    -116.0 + diff
}

fn shift_au(data: &AtomData, state: &StateSpec, binding_cm: f64) -> Result<f64> {
    let n = state.n as f64;
    let l = state.l as f64;
    let z = data.z_net_f();
    let za = z * ALPHA_FS;
    let mu = data.hartree_mu_cm() / HA_TO_CM; // m_r / m_e
    if za >= 0.1 || !(0.5..1.0).contains(&mu) {
        bail!("bound QED requires a light one-electron atom (Zα < 0.1) with a finite nuclear mass");
    }
    let kappa_i = kappa_for(state.l, state.j);
    let kappa = kappa_i as f64;
    let s = state.l == 0;
    let is_p = state.l == 1;
    let j_half = (state.j - 0.5).abs() < 1.0e-9;

    let nucleus = resolve_bound_qed_nucleus(data)?;
    let log_k = bethe_log(state.n, state.l)?;
    let pi_g_rec_val = pi_g_rec(nucleus.z, state.n, state.l, kappa_i)?;
    let g_se_val = g_se(nucleus.z, state.n, state.l, kappa_i)?;
    let g_vp1_val = g_vp1(nucleus.z, state.n, state.l, kappa_i)?;
    let b60_val = b60(state.n, state.l, kappa_i)?;
    let n_b61_val = if s || is_p { n_b61(state.n, state.l)? } else { 0.0 };

    let eta = (1.0 - mu) / mu; // m_e / m_N
    let me_c2_au = C_AU * C_AU; // m_e c^2 in Hartrees
    let log_za = -2.0 * za.ln(); // ln((Zα)^{-2})
    let cal_l = log_za - mu.ln(); // ln((m_e/m_r)(Zα)^{-2})
    let n3 = n.powi(3);
    let mu3 = mu.powi(3);
    let za2 = za * za;
    let za4 = za2 * za2;
    let za5 = za4 * za;
    let za6 = za4 * za2;
    let alpha_over_pi = ALPHA_FS / PI;

    let spin_nuc = nucleus.spin;
    let r_rms_fm = nucleus.r_rms_fm;

    // 1. Finite-mass relativistic kinetic & Darwin-Foldy / Barker-Glover spin terms
    //    (CODATA 2022 Eqs. for E_M(H) and E_M(D)).
    let e_kin = -0.5 * (1.0 - mu) * (binding_cm / HA_TO_CM * ALPHA_FS).powi(2);
    let df_factor = if s && (spin_nuc - 0.5).abs() < 1.0e-6 { 0.0 } else { 1.0 };
    let e_spin_recoil =
        df_factor / (kappa * (2.0 * l + 1.0)) * za4 * mu3 * eta * eta / (2.0 * n3) * me_c2_au;

    // 2. Leading relativistic recoil E_S (Salpeter).
    let salpeter_bracket = -8.0 / 3.0 * log_k
        + if s {
            let a_n = -2.0 * (2.0 / n).ln() - 2.0 + 1.0 / n - 2.0 * harmonic(state.n);
            let mass_log = -mu.ln() + eta * eta * (1.0 - mu).ln();
            log_za / 3.0 - 1.0 / 9.0 - 7.0 / 3.0 * a_n - 2.0 * mass_log / (1.0 - eta * eta)
        } else {
            -7.0 / (3.0 * l * (l + 1.0) * (2.0 * l + 1.0))
        };
    let e_salpeter = mu3 * eta * za5 / (PI * n3) * salpeter_bracket * me_c2_au;

    // 3. Higher-order relativistic recoil E_R.
    let er_lead = if s {
        4.0 * LN_2 - 3.5
    } else {
        (3.0 - l * (l + 1.0) / (n * n)) * 2.0
            / ((2.0 * l - 1.0) * (2.0 * l + 1.0) * (2.0 * l + 3.0))
    };
    let e_recoil_high = za6 / n3 * eta * (er_lead + za * pi_g_rec_val / PI) * me_c2_au;

    // 4. One-photon self-energy E_SE^(2).
    let scale_1loop = alpha_over_pi * za4 / n3 * mu3 * me_c2_au;
    let a41 = if s { 4.0 / 3.0 } else { 0.0 };
    let a40 = -4.0 / 3.0 * log_k
        + if s { 10.0 / 9.0 } else { -1.0 / (2.0 * mu * kappa * (2.0 * l + 1.0)) };
    let a50 = if s { (139.0 / 32.0 - 2.0 * LN_2) * PI } else { 0.0 };
    let a62 = if s { -1.0 } else { 0.0 };
    let a61 = if s {
        4.0 * harmonic(state.n) + 28.0 / 3.0 * LN_2
            - 4.0 * n.ln()
            - 601.0 / 180.0
            - 77.0 / (45.0 * n * n)
    } else {
        let p_term = if is_p {
            ((n * n - 1.0) / (n * n)) * (2.0 / 15.0 + if j_half { 1.0 / 3.0 } else { 0.0 })
        } else {
            0.0
        };
        p_term
            + (96.0 * n * n - 32.0 * l * (l + 1.0))
                / (3.0
                    * n
                    * n
                    * (2.0 * l - 1.0)
                    * (2.0 * l)
                    * (2.0 * l + 1.0)
                    * (2.0 * l + 2.0)
                    * (2.0 * l + 3.0))
    };
    let e_se = scale_1loop
        * (a41 * cal_l + a40 + za * a50 + za2 * (a62 * cal_l * cal_l + a61 * cal_l + g_se_val));

    // 5. One-photon vacuum polarization (Uehling + Wichmann-Kroll + muonic + hadronic).
    let v40 = if s { -4.0 / 15.0 } else { 0.0 };
    let v50 = if s { 5.0 * PI / 48.0 } else { 0.0 };
    let v61 = if s { -2.0 / 15.0 } else { 0.0 };
    let g_vp_r = if s {
        19.0 / 45.0 - PI * PI / 27.0 + (1.0 / 16.0 - 31.0 * PI * PI / 2880.0) * PI * za
    } else {
        0.0
    };
    let e_vp = scale_1loop * (v40 + za * v50 + za2 * (v61 * cal_l + g_vp1_val + g_vp_r));
    let e_mu_had_vp = if s {
        scale_1loop * (-4.0 / 15.0) * ME_OVER_MMU * ME_OVER_MMU * (1.0 + 0.671)
    } else {
        0.0
    };

    // 6. Two-photon corrections E^(4).
    let scale_2loop = alpha_over_pi * scale_1loop;
    let b40_s_core = 1.5 * PI * PI * LN_2 - 10.0 * PI * PI / 27.0 - 2179.0 / 648.0 - 2.25 * ZETA_3;
    let (b40, b50, b63, b62, b61, b72, b71) = if s {
        let psig = psi_plus_gamma(state.n);
        let b62 =
            (16.0 / 9.0) * (71.0 / 60.0 - LN_2 + psig - n.ln() - 1.0 / n + 1.0 / (4.0 * n * n));
        let b61 = 413_581.0 / 64_800.0 + 4.0 * n_b61_val / 3.0 + 2027.0 * PI * PI / 864.0
            - 616.0 * LN_2 / 135.0
            - 2.0 * PI * PI * LN_2 / 3.0
            + 40.0 * LN_2 * LN_2 / 9.0
            + ZETA_3
            + (304.0 / 135.0 - 32.0 * LN_2 / 9.0)
                * (0.75 + psig - n.ln() - 1.0 / n + 1.0 / (4.0 * n * n))
            - 43.0 / 36.0
            + 709.0 * PI * PI / 3456.0;
        let b72 = (-427.0 / 144.0 + 4.0 * LN_2 / 3.0) * PI;
        (b40_s_core, -21.554_47, -8.0 / 27.0, b62, b61, b72, b71_s(state.n))
    } else {
        let b40 = (0.5 * PI * PI * LN_2 - PI * PI / 12.0 - 197.0 / 144.0 - 0.75 * ZETA_3)
            / (mu * kappa * (2.0 * l + 1.0));
        let p_scale = (n * n - 1.0) / (n * n);
        let b62 = if is_p { 4.0 / 27.0 * p_scale } else { 0.0 };
        let b61 = if is_p {
            4.0 / 3.0 * n_b61_val
                + p_scale
                    * (31.0 / 405.0 + if j_half { 1.0 / 3.0 } else { 0.0 } - 8.0 * LN_2 / 27.0)
        } else {
            0.0
        };
        let b71 = if is_p { PI * (427.0 / 432.0 - 4.0 * LN_2 / 9.0) * p_scale } else { 0.0 };
        (b40, 0.0, 0.0, b62, b61, 0.0, b71)
    };
    let g4 = b60_val + za * (b72 * log_za * log_za + b71 * log_za);
    let e_two_photon = scale_2loop
        * (b40 + za * b50 + za2 * (b63 * cal_l.powi(3) + b62 * cal_l * cal_l + b61 * cal_l + g4));

    // 7. Three-photon corrections E^(6).
    let scale_3loop = alpha_over_pi * scale_2loop;
    let pi2 = PI * PI;
    let pi4 = pi2 * pi2;
    let ln2_2 = LN_2 * LN_2;
    let ln2_4 = ln2_2 * ln2_2;
    let (c40, c50, c62, c61) = if s {
        let c40 = -568.0 * LI4_HALF / 9.0 + 85.0 * ZETA_5 / 24.0
            - 121.0 * pi2 * ZETA_3 / 72.0
            - 84_071.0 * ZETA_3 / 2304.0
            - 71.0 * ln2_4 / 27.0
            - 239.0 * pi2 * ln2_2 / 135.0
            + 4787.0 * pi2 * LN_2 / 108.0
            + 1591.0 * pi4 / 3240.0
            - 252_251.0 * pi2 / 9720.0
            + 679_441.0 / 93_312.0;
        (c40, -3.3, -2.0 / 3.0 * b40_s_core, 0.0)
    } else {
        let c40 = (-100.0 * LI4_HALF / 3.0 + 215.0 * ZETA_5 / 24.0
            - 83.0 * pi2 * ZETA_3 / 72.0
            - 139.0 * ZETA_3 / 18.0
            - 25.0 * ln2_4 / 18.0
            + 25.0 * pi2 * ln2_2 / 18.0
            + 298.0 * pi2 * LN_2 / 9.0
            + 239.0 * pi4 / 2160.0
            - 17_101.0 * pi2 / 810.0
            - 28_259.0 / 5184.0)
            / (mu * kappa * (2.0 * l + 1.0));
        let c61 = if is_p { 2.0 / 9.0 * ((n * n - 1.0) / (n * n)) * b40_s_core } else { 0.0 };
        (c40, 0.0, 0.0, c61)
    };
    let e_three_photon = scale_3loop * (c40 + za * c50 + za2 * (c62 * cal_l * cal_l + c61 * cal_l));

    // 8. Finite nuclear size and nuclear polarizability E_nucl.
    let e_nucl = {
        let r_bar = r_rms_fm / LBAR_C_FM;
        let r_bar2 = r_bar * r_bar;
        let r_n2 = 1.068_497 * r_bar;
        let e_nucl4 = if s { (2.0 / 3.0) * za4 / n3 * mu3 * r_bar2 * me_c2_au } else { 0.0 };
        let (e_nucl5, e_pol6) = if s {
            match (nucleus.z, nucleus.a) {
                (1, 1) => {
                    let r_pf = PROTON_FRIAR_FM / LBAR_C_FM;
                    let e5 = -(1.0 / 3.0) * za5 / n3 * mu3 * r_pf.powi(3) * me_c2_au;
                    (e5, 0.393 * KHZ_TO_HA / n3)
                }
                (1, 2) => {
                    let r_pf = PROTON_FRIAR_FM / LBAR_C_FM;
                    let r_nf = NEUTRON_FRIAR_FM / LBAR_C_FM;
                    let e5 =
                        -(1.0 / 3.0) * za5 / n3 * mu3 * (r_pf.powi(3) + r_nf.powi(3)) * me_c2_au
                            - 21.78 * KHZ_TO_HA / n3;
                    (e5, -0.541 * KHZ_TO_HA / n3)
                }
                (2, 4) => (0.0, 0.0),
                _ => unreachable!("resolve_bound_qed_nucleus validates supported (Z, A)"),
            }
        } else {
            (0.0, 0.0)
        };
        let fns6_br = if s {
            -(2.0 / 3.0)
                * (9.0 / (4.0 * n * n) - 3.0 - 1.0 / n + EULER_GAMMA + psi_plus_gamma(state.n)
                    - (0.5 * n).ln()
                    + (mu * r_n2 * za).ln())
        } else if kappa_i == 1 {
            (1.0 / 6.0) * (1.0 - 1.0 / (n * n))
        } else {
            0.0
        };
        let e_fns6 = za6 / n3 * mu3 * r_bar2 * fns6_br * me_c2_au;
        let e_rad6 = if s {
            (2.0 / 3.0) * ALPHA_FS * za5 / n3 * mu3 * r_bar2 * (4.0 * LN_2 - 5.0) * me_c2_au
        } else {
            0.0
        };
        let e_nucl7 = if s {
            (2.0 / 3.0) * ALPHA_FS * za6 / (PI * n3)
                * mu3
                * r_bar2
                * (-2.0 / 3.0 * log_za * log_za + (mu * r_bar).ln().powi(2))
                * me_c2_au
        } else if is_p {
            let p_scale = 1.0 - 1.0 / (n * n);
            (1.0 / 6.0) * ALPHA_FS * za6 / (PI * n3)
                * mu3
                * r_bar2
                * p_scale
                * (8.0 / 9.0 * log_za - 8.0 / 9.0 * LN_2
                    + 11.0 / 27.0
                    + if kappa_i == 1 { 1.0 } else { 0.0 }
                    + 4.0 * n * n / (n * n - 1.0) * n_b61_val)
                * me_c2_au
        } else {
            0.0
        };
        e_nucl4 + e_nucl5 + e_fns6 + e_pol6 + e_rad6 + e_nucl7
    };

    // 9. Radiative-recoil corrections E_RR.
    let e_rr = if s {
        mu3 * eta * ALPHA_FS * za5 / (pi2 * n3)
            * (6.0 * ZETA_3 - 2.0 * pi2 * LN_2 + 35.0 * pi2 / 36.0 - 448.0 / 27.0
                + (2.0 / 3.0) * PI * za * log_za * log_za)
            * me_c2_au
    } else {
        0.0
    };

    // 10. Nucleus self-energy E_SEN.
    let e_sen = (4.0 * z * z * ALPHA_FS * za4 / (3.0 * PI * n3))
        * mu3
        * eta
        * eta
        * (if s { (1.0 / (eta * mu * za2)).ln() } else { 0.0 } - log_k)
        * me_c2_au;

    Ok(e_kin
        + e_spin_recoil
        + e_salpeter
        + e_recoil_high
        + e_se
        + e_vp
        + e_mu_had_vp
        + e_two_photon
        + e_three_photon
        + e_nucl
        + e_rr
        + e_sen)
}

/// Analytic relativistic + bound-state QED magnetic-dipole hyperfine constant `A` (MHz)
/// for a bare-nucleus light one-electron atom (`Zα < 0.1`):
/// exact Dirac point-nucleus matrix element (Shabaev 1994 / Rose 1961), reduced-mass
/// scaling (`μ³` spin/contact, `μ²` orbital), Schwinger/QED electron anomaly `a_e`,
/// Kroll–Pollock `α(Zα)`, exact state-dependent `α(Zα)²/π` self-energy & vacuum-polarization
/// terms for `nS` (Karshenboim & Ivanov 2002; Jentschura & Yerokhin, PRA 73, 062503, 2006),
/// two-loop `α²(Zα)/π`, state-dependent `(Zα)²(m_e/m_N)` recoil for `2S` relative to `1S`
/// (Karshenboim & Ivanov, EPJD 19, 13, 2002, Eqs. 11–12), point-source muonic vacuum
/// polarization, and for spin-1/2 nuclei (`I = 1/2`) equal-dipole Zemach finite size,
/// leading radiative Zemach, elastic recoil integral (Antognini, Hagelstein & Pascalutsa
/// 2022, Supplement Eqs. 34–37), and static `O(α² m_e/m_N)` Bodwin–Yennie recoil.
/// For the proton (`Z = 1, A = 1`), the evaluated Bonn dispersive Zemach radius
/// `PROTON_ZEMACH_FM` (`1.054 fm`, Lin, Hammer & Meißner 2021/2022), inelastic polarizability
/// `PROTON_HFS_DELTA_POL` (`+1.91(54) ppm`, Tomalak 2019), hadronic VP `PROTON_HFS_DELTA_HVP`
/// (`+0.054 ppm`, Antognini et al. 2022 Eq. 41), and electroweak shift `PROTON_HFS_DELTA_WEAK`
/// (`+0.058 ppm`, Karshenboim 2005; Carlson et al. 2008) are included.
pub(crate) fn bound_qed_hyperfine_a_mhz(
    data: &AtomData,
    state: &StateSpec,
    nucleus: &NuclearRecord,
) -> Result<f64> {
    bound_qed_hyperfine_a_mhz_with_mu(
        data.z_net_f(),
        data.hartree_mu_cm() / HA_TO_CM,
        state,
        nucleus,
    )
}

/// Analytic bound-state QED magnetic-dipole hyperfine constant and finite-size Zemach metadata.
#[derive(Debug, Clone, Copy)]
#[cfg_attr(not(feature = "dcb"), allow(dead_code))]
pub(crate) struct BoundQedHyperfineA {
    pub a_mhz: f64,
    /// Relative finite-nuclear-size shift `(A(r_rms) - A(0)) / A(0)` from the Zemach correction
    /// (nonzero for `l == 0` with `r_Z > 0`; `0.0` for `l >= 1`).
    pub finite_size_rel_shift: f64,
    /// Zemach radius in Bohr when used (evaluated `1.054 fm` for `1H`; equal-dipole
    /// `r_Z = (35 / (8 sqrt(12))) r_rms` for other nuclei with `r_rms > 0`).
    pub r_zemach_bohr: Option<f64>,
    /// Citation for an independently evaluated Zemach radius (`Some` for `1H`, `None` for the
    /// equal-dipole relation).
    pub r_zemach_source: Option<&'static str>,
}

/// Leading spin-1/2 elastic two-photon-exchange recoil correction `Δ_rec^(5)` for an
/// equal-dipole nuclear form factor `G_E(Q²) = G_M(Q²)/(1 + κ_n) = (1 + Q²/Λ²)⁻²`
/// (Antognini, Hagelstein & Pascalutsa 2022, Supplement Eqs. 34–37), in units of `m_e`.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn spin_half_elastic_recoil_delta5(
    za: f64,
    mu: f64,
    eta: f64,
    kappa_n: f64,
    lambda_me: f64,
    n_quad: usize,
) -> f64 {
    let m_nuc = 1.0 / eta;
    let (nodes, weights) = gauss_legendre_nodes_weights(n_quad);
    let log_scale = (2.0 * m_nuc).ln();
    let log_lam = lambda_me.ln();
    // Integrate in u = ln(Q) (dQ/Q = du) split across the physical scales m_e, Λ, and 2 m_N
    // so both low-Q cancellations and the dipole tail resolve to machine precision.
    let mut knots = [
        -34.0_f64,
        -18.0_f64,
        -6.0_f64,
        2.0_f64.ln(),
        4.0_f64,
        log_lam,
        log_scale,
        log_scale + 18.0_f64,
    ];
    knots.sort_by(f64::total_cmp);
    let mut integral = 0.0;
    for pair in knots.windows(2) {
        let a = pair[0];
        let b = pair[1];
        if (b - a).abs() < 1e-12 {
            continue;
        }
        let half = 0.5 * (b - a);
        let mid = 0.5 * (a + b);
        for (&x, &w) in nodes.iter().zip(&weights) {
            let q = (mid + half * x).exp();
            let q2 = q * q;
            let g_e = 1.0 / (1.0 + q2 / (lambda_me * lambda_me)).powi(2);
            let g_m = (1.0 + kappa_n) * g_e;
            let tau = q2 / (4.0 * m_nuc * m_nuc);
            let f1 = (g_e + tau * g_m) / (1.0 + tau);
            let f2 = (g_m - g_e) / (1.0 + tau);
            let s_m = (q2 + 4.0).sqrt();
            let s_n = (q2 + 4.0 * m_nuc * m_nuc).sqrt();
            let denom_s = s_m + s_n;
            // Cancel `1/Q` analytically using `f1 - g_e = tau * f2` and `s - 2m = Q² / (s + 2m)`.
            let term_cancel = 8.0
                * g_m
                * q
                * (-mu * g_e * (1.0 / (s_m + 2.0) + 1.0 / (s_n + 2.0 * m_nuc))
                    + f2 / (2.0 * m_nuc))
                / denom_s;
            let term_spin =
                8.0 * m_nuc * g_m * q * (f1 + 3.0 * f2) / (denom_s * (q + s_m) * (q + s_n));
            let term_pauli = -eta * f2 * f2 * q * (5.0 * q + 4.0 * s_m) / ((q + s_m) * (q + s_m));
            let integrand = term_cancel + term_spin + term_pauli;
            integral += half * w * integrand;
        }
    }
    (za / (PI * (1.0 + kappa_n))) * integral
}

/// Static-limit Bodwin–Yennie recoil correction `Δ_BY^(6)` of relative order `(Zα)² (m_e / m_N)`
/// for a spin-1/2 nucleus (Carlson, Nazaryan & Griffioen 2008, Eq. 22).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn spin_half_bodwin_yennie_delta6(za: f64, eta: f64, kappa_n: f64) -> f64 {
    let l_by = -(2.0 * za).ln();
    za * za
        * eta
        * (2.0 * l_by - 6.0 * LN_2
            + 65.0 / 18.0
            + kappa_n * (1.75 * l_by - LN_2 + 31.0 / 36.0)
            + (kappa_n / (1.0 + kappa_n)) * (-1.75 * l_by + 4.0 * LN_2 - 31.0 / 8.0))
}

/// Analytic relativistic bound-state QED magnetic-dipole hyperfine constant `A` (MHz) for a
/// bare-nucleus one-electron atom/ion of charge `z` and reduced mass ratio `mu = m_r / m_e`.
pub(crate) fn bound_qed_hyperfine_a_with_mu(
    z: f64,
    mu: f64,
    state: &StateSpec,
    nucleus: &NuclearRecord,
) -> Result<BoundQedHyperfineA> {
    let i = nucleus.spin.value;
    let mu_n = nucleus
        .mu_n
        .as_ref()
        .filter(|m| m.value != 0.0)
        .ok_or_else(|| {
            anyhow::anyhow!("no nonzero nuclear magnetic moment for {}", nucleus.isotope)
        })?
        .value;
    let za = z * ALPHA_FS;
    let eta = (1.0 - mu) / mu;
    let g_n = (mu_n / i) * (M_E_OVER_M_P / (z * eta));
    let kappa_i = kappa_for(state.l, state.j);
    let kap = kappa_i as f64;
    let ak = kappa_i.unsigned_abs() as f64;
    let n = state.n as f64;
    let nr = n - ak;
    let gam = (ak * ak - za * za).sqrt();
    let cap_n = (n * n - 2.0 * nr * (ak - gam)).sqrt();
    let j = state.j;

    // 2 α² Z³ (m_e/m_p) (μ_N / I) (c R_∞) in MHz. Note c R_∞ = HA_TO_MHZ / 2.
    let pref = ALPHA_FS * ALPHA_FS * z.powi(3) * M_E_OVER_M_P * (mu_n / i) * HA_TO_MHZ;
    let dirac_rel = kap * (2.0 * kap * (gam + nr) - cap_n)
        / (j * (j + 1.0) * cap_n.powi(4) * gam * (4.0 * gam * gam - 1.0));
    if state.l == 0 {
        // Validate tabulated Bethe-log / N(nS) availability before any O(n) harmonic sum.
        let n_diff = n_b61(state.n, 0)? - n_b61(1, 0)?;
        let log_za = -2.0 * za.ln();
        let psig_minus_ln = psi_plus_gamma(state.n) - n.ln();
        let delta_n = 0.75 - 1.0 / n + 1.0 / (4.0 * n * n) + psig_minus_ln;
        let c21 = (281.0 / 360.0 - 8.0 / 3.0 * LN_2) + (8.0 / 3.0) * delta_n;
        let c20_se =
            17.122_338_75 + n_diff + 71.0 / 48.0 - 79.0 / (72.0 * n) - 55.0 / (144.0 * n * n)
                + 107.0 / 36.0 * psig_minus_ln
                - 8.0 / 3.0 * LN_2 * delta_n;
        let c20_vp = 34.0 / 225.0 - 8.0 / 15.0 * LN_2 - 8.0 / 15.0 * delta_n;
        // Point-source muonic vacuum polarization: (3/4) α (Zα) (m_e / m_μ).
        let delta_mu_vp = 0.75 * ALPHA_FS * za * ME_OVER_MMU;
        // State-dependent (Zα)² (m_e / m_N) recoil for 2S relative to 1S (Karshenboim & Ivanov,
        // EPJD 19, 13 (2002), Eqs. 11–12; Sternheim 1963). Exact at n = 1; n >= 3 is omitted
        // here rather than extrapolated without the general-n expression.
        let delta_state_rec = if state.n == 2 {
            za * za
                * eta
                * (-9.0 / 8.0 + (0.5 * LN_2 - 7.0 / 32.0) * (1.0 - 1.0 / g_n)
                    - (145.0 / 128.0 - 7.0 / 8.0 * LN_2) * g_n)
        } else {
            0.0
        };
        let qed = ELECTRON_ANOMALY_AE
            + ALPHA_FS * za * (LN_2 - 2.5)
            + (ALPHA_FS * za * za / PI)
                * (-2.0 / 3.0 * log_za * log_za + c21 * log_za + c20_se + c20_vp)
            + 0.7718 * (ALPHA_FS * ALPHA_FS * za / PI)
            + delta_mu_vp
            + delta_state_rec;
        // Use the evaluated Bonn dispersive Zemach radius for the proton (1H); fall back to the
        // equal-dipole form-factor relation r_Z = 35 / (8 sqrt(12)) r_rms for other nuclei.
        let r_rms_fm = nucleus.r_rms_fm.as_ref().map_or(0.0, |r| r.value);
        let is_proton = nucleus.z == 1 && nucleus.a == 1;
        let r_z_fm =
            if is_proton { PROTON_ZEMACH_FM } else { (35.0 / (8.0 * 12.0_f64.sqrt())) * r_rms_fm };
        let r_z_bohr = r_z_fm / A0_FM;
        let zemach = -2.0 * z * mu * r_z_bohr;
        // Evaluated proton inelastic polarizability (Tomalak 2019), hadronic VP (Antognini et al.
        // 2022, Eq. 41), and electroweak exchange (Karshenboim 2005; Carlson et al. 2008).
        let delta_proton_structure = if is_proton {
            PROTON_HFS_DELTA_POL + PROTON_HFS_DELTA_HVP + PROTON_HFS_DELTA_WEAK
        } else {
            0.0
        };
        // Leading radiative Zemach correction and elastic/static Bodwin–Yennie recoil assume a
        // spin-1/2 nuclear current; never apply them to spin-1 (e.g. 2H) or higher-spin nuclei.
        let (delta_z_rad, delta_rec) = if r_rms_fm > 0.0 && (i - 0.5).abs() < 1.0e-6 {
            let lambda_me = 12.0_f64.sqrt() / (r_rms_fm / LBAR_C_FM);
            let z_rad = zemach
                * (ALPHA_FS / (3.0 * PI))
                * (2.0 * (lambda_me * lambda_me).ln() - 4111.0 / 420.0);
            let kappa_n = 0.5 * g_n - 1.0;
            let rec5 = spin_half_elastic_recoil_delta5(za, mu, eta, kappa_n, lambda_me, 64);
            let by6 = spin_half_bodwin_yennie_delta6(za, eta, kappa_n);
            (z_rad, rec5 + by6)
        } else if (i - 0.5).abs() < 1.0e-6 {
            let kappa_n = 0.5 * g_n - 1.0;
            (0.0, spin_half_bodwin_yennie_delta6(za, eta, kappa_n))
        } else {
            (0.0, 0.0)
        };
        // Karshenboim–Ivanov Q_QED is additive relative to the nonrelativistic Fermi
        // energy (nr_rel = 4 / (3 n^3)), avoiding a spurious a_e * (Z alpha)^2 cross term.
        let nr_rel = 4.0 / (3.0 * n.powi(3));
        let point_term = dirac_rel + nr_rel * (qed + delta_rec + delta_proton_structure);
        let finite_size_term = nr_rel * (zemach + delta_z_rad);
        let a_mhz = pref * mu.powi(3) * (point_term + finite_size_term);
        let finite_size_rel_shift =
            if point_term != 0.0 { finite_size_term / point_term } else { 0.0 };
        Ok(BoundQedHyperfineA {
            a_mhz,
            finite_size_rel_shift,
            r_zemach_bohr: (r_z_bohr > 0.0).then_some(r_z_bohr),
            r_zemach_source: is_proton
                .then_some("Lin, Hammer & Meißner 2021/2022, arXiv:2211.05419"),
        })
    } else {
        // Brodsky & Parsons, Phys. Rev. 163, 134 (1967), Eq. 5: orbital magnetic interaction
        // includes nuclear spin-orbit (Thomas) recoil μ³ [1 + (m_e/m_N)(g_N - 1)/g_N],
        // where g_N = (μ_N / I)(m_N / (Z m_p)) is the g-factor in nuclear own magnetons.
        let orb_factor = mu.powi(3) * (1.0 + eta * (g_n - 1.0) / g_n);
        let spin_factor = mu.powi(3) * (1.0 + ELECTRON_ANOMALY_AE);
        let spin_frac = 1.0 / (2.0 * kap);
        let orb_frac = 1.0 - spin_frac;
        let a_mhz = pref * dirac_rel * (orb_factor * orb_frac + spin_factor * spin_frac);
        Ok(BoundQedHyperfineA {
            a_mhz,
            finite_size_rel_shift: 0.0,
            r_zemach_bohr: None,
            r_zemach_source: None,
        })
    }
}

pub(crate) fn bound_qed_hyperfine_a_mhz_with_mu(
    z: f64,
    mu: f64,
    state: &StateSpec,
    nucleus: &NuclearRecord,
) -> Result<f64> {
    bound_qed_hyperfine_a_with_mu(z, mu, state, nucleus).map(|res| res.a_mhz)
}

/// Analytic hydrogenic electric-quadrupole hyperfine constant `B` (MHz) for `J >= 1, I >= 1`.
fn bound_qed_hyperfine_b_mhz(
    data: &AtomData,
    state: &StateSpec,
    nucleus: &NuclearRecord,
) -> Result<Option<f64>> {
    bound_qed_hyperfine_b_mhz_with_mu(
        data.z_net_f(),
        data.hartree_mu_cm() / HA_TO_CM,
        state,
        nucleus,
    )
}

pub(crate) fn bound_qed_hyperfine_b_mhz_with_mu(
    z: f64,
    mu: f64,
    state: &StateSpec,
    nucleus: &NuclearRecord,
) -> Result<Option<f64>> {
    if state.j < 1.0 || nucleus.spin.value < 1.0 {
        return Ok(None);
    }
    let q_barn = nucleus
        .q_barn
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("F-resolved energy requires the quadrupole constant B (no evaluated nuclear quadrupole moment Q_barn)"))?
        .value;
    let n = state.n as f64;
    let l = state.l as f64;
    let j = state.j;
    const MHZ_PER_BARN: f64 = HA_TO_MHZ * 1.0e-28 / (A0_M * A0_M);
    let inv_r3 = (z * mu / n).powi(3) / (l * (l + 0.5) * (l + 1.0));
    Ok(Some(MHZ_PER_BARN * q_barn * ((2.0 * j - 1.0) / (2.0 * j + 2.0)) * inv_r3))
}

fn apply_bound_qed_hyperfine_shift(
    data: &AtomData,
    state: &StateSpec,
    level: &mut AlkaliLevel,
) -> Result<()> {
    let Some(f) = state.f else { return Ok(()) };
    // Match `StateSpec::parse_for_atom` and `apply_hyperfine_shift`: F-resolved levels require
    // an explicitly named isotope in the evaluated nuclear table so isotope identity is preserved.
    let nucleus = data
        .nuclear_record()
        .ok_or_else(|| anyhow::anyhow!("no evaluated nuclear spin for {}", data.species))?;
    if (data.mass_amu.value - nucleus.mass_u.value).abs() > 1.0e-3 {
        bail!(
            "species {} mass {} u contradicts evaluated isotope {} mass {} u",
            data.species,
            data.mass_amu.value,
            nucleus.isotope,
            nucleus.mass_u.value
        );
    }
    let i = nucleus.spin.value;
    state.check_hyperfine_f(i, false)?;
    let (a_mhz, b_mhz, a_methods, source, kind) =
        if let Some(stored) = stored_hyperfine(data, state, nucleus) {
            (stored.a_mhz, None, stored.methods.to_vec(), stored.source, stored.kind)
        } else {
            let a_mhz = bound_qed_hyperfine_a_mhz(data, state, nucleus)?;
            let b_mhz = bound_qed_hyperfine_b_mhz(data, state, nucleus)?;
            (
                a_mhz,
                b_mhz,
                vec![Method::HydrogenAnalytic, Method::BoundStateQed],
                "hydrogenic bound-state QED".to_owned(),
                "calculated",
            )
        };
    let mut hfs_methods = a_methods;
    Method::extend(&mut hfs_methods, [Method::AngularAlgebra]);
    Method::extend(&mut level.methods, hfs_methods.iter().copied());
    let shift_mhz = magnetic_dipole_shift(a_mhz, f, i, state.j)
        + b_mhz.map_or(0.0, |b| electric_quadrupole_shift(b, f, i, state.j));
    level.energy_au += shift_mhz / HA_TO_MHZ;
    if !level.energy_au.is_finite() || level.energy_au >= 0.0 {
        bail!("F={f} is unbound after the hyperfine shift");
    }
    level.binding_energy_cm = -level.energy_au * HA_TO_CM;
    level.binding_energy_ghz -= shift_mhz / 1000.0;
    level.nu = data.z_net_f() * (data.r_mu_cm.value / level.binding_energy_cm).sqrt();
    level.quantum_defect = level.n as f64 - level.nu;
    level.hyperfine = Some(AlkaliHyperfineShift {
        methods: hfs_methods,
        f,
        a_mhz,
        b_mhz,
        shift_mhz,
        kind: kind.into(),
        source,
        qdt_scaling: None,
    });
    Ok(())
}
