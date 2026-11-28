//! Fundamental physical constants (CODATA 2018/2022), unit conversions,
//! generic Madelung closed-shell core generator, and state-label parsing.

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

/// Speed of light in atomic units (`1 / alpha`).
pub const C_AU: f64 = 137.035_999_084;
/// Fine-structure constant.
pub const ALPHA_FS: f64 = 1.0 / C_AU;
/// Infinite-mass Rydberg constant in cm^-1.
pub const R_INF_CM: f64 = 109_737.315_681_60;
/// Hartree energy in cm^-1 (`2 * R_inf`).
pub const HA_TO_CM: f64 = 2.0 * R_INF_CM;
/// Conversion from cm^-1 to GHz (`c_SI * 100 / 1e9`).
pub const CM_TO_GHZ: f64 = 29.979_245_8;
/// Conversion from Hartree to GHz.
pub const HA_TO_GHZ: f64 = HA_TO_CM * CM_TO_GHZ;
/// Conversion from Hartree to MHz.
pub const HA_TO_MHZ: f64 = HA_TO_GHZ * 1.0e3;
/// Conversion from Hartree to Hz.
pub const HA_TO_HZ: f64 = HA_TO_GHZ * 1.0e9;
/// Bohr radius in meters.
pub const A0_M: f64 = 5.291_772_109_03e-11;
/// Bohr radius in micrometers.
pub const A0_UM: f64 = A0_M * 1.0e6;
/// Atomic unit of electric field (`E_h / (e a0)`) in V/cm.
pub const E_AU_V_PER_CM: f64 = 5.142_206_747_63e9;
/// Atomic unit of magnetic flux density (`hbar / (e a0^2)`) in Gauss.
pub const B_AU_GAUSS: f64 = 2.350_517_567_58e9;
/// Bohr magneton in MHz / Gauss (`mu_B / h`).
pub const MU_B_MHZ_PER_G: f64 = 1.399_624_493_61;
/// Electron spin g-factor magnitude (`|g_s|`).
pub const G_S: f64 = 2.002_319_304_362_56;
/// Boltzmann constant in Hartree / K.
pub const KB_AU_PER_K: f64 = 3.166_811_563_455_6e-6;
/// Atomic unit of dipole polarizability in MHz / (V/cm)^2 (`0.5 * alpha_au * factor`).
/// Specifically: `Delta_nu(MHz) = -0.5 * alpha_au * (E / E_au)^2 * HA_TO_MHZ`.
pub const POL_AU_TO_MHZ_PER_VCM2: f64 = HA_TO_MHZ / (E_AU_V_PER_CM * E_AU_V_PER_CM);
/// Atomic unit of `C3` (`E_h * a0^3`) to `GHz * um^3`.
pub const C3_AU_TO_GHZ_UM3: f64 = HA_TO_GHZ * A0_UM * A0_UM * A0_UM;
/// Atomic unit of `C5` (`E_h * a0^5`) to `GHz * um^5`.
pub const C5_AU_TO_GHZ_UM5: f64 = HA_TO_GHZ * A0_UM * A0_UM * A0_UM * A0_UM * A0_UM;
/// Atomic unit of `C6` (`E_h * a0^6`) to `GHz * um^6`.
pub const C6_AU_TO_GHZ_UM6: f64 = HA_TO_GHZ * A0_UM * A0_UM * A0_UM * A0_UM * A0_UM * A0_UM;
/// Atomic unit of `C8` (`E_h * a0^8`) to `GHz * um^8`.
pub const C8_AU_TO_GHZ_UM8: f64 = C6_AU_TO_GHZ_UM6 * A0_UM * A0_UM;
/// Atomic unit of time (`hbar / E_h`) in seconds.
pub const TIME_AU_S: f64 = 2.418_884_326_585_7e-17;
/// Vacuum permittivity `epsilon_0` in SI (F/m).
pub const EPS0_SI: f64 = 8.854_187_812_8e-12;
/// Speed of light in SI (m/s).
pub const C_SI: f64 = 299_792_458.0;
/// Planck constant in SI (J s).
pub const H_SI: f64 = 6.626_070_15e-34;
/// Elementary charge in SI (C).
pub const E_CHARGE_SI: f64 = 1.602_176_634e-19;
/// Hartree energy in Joules.
pub const HA_TO_J: f64 = 4.359_744_722_207_1e-18;
/// Atomic unit of polarizability in SI (`C m^2 / V = 4 pi eps0 a0^3`).
pub const POL_AU_TO_SI: f64 = 1.648_777_274_36e-41;

/// Generic Madelung `(n + l, n)` closed-shell ionic core configuration for any alkali `Z >= 3`.
pub fn core_config_for_z(z: u32) -> Vec<(usize, usize)> {
    match z {
        3 => vec![(1, 0)],
        11 => vec![(1, 0), (2, 0), (2, 1)],
        19 => vec![(1, 0), (2, 0), (2, 1), (3, 0), (3, 1)],
        37 => vec![(1, 0), (2, 0), (2, 1), (3, 0), (3, 1), (3, 2), (4, 0), (4, 1)],
        55 => vec![
            (1, 0),
            (2, 0),
            (2, 1),
            (3, 0),
            (3, 1),
            (3, 2),
            (4, 0),
            (4, 1),
            (4, 2),
            (5, 0),
            (5, 1),
        ],
        _ => {
            let mut shells = Vec::new();
            for n in 1usize..=8 {
                for l in 0..n.min(4) {
                    shells.push((n + l, n, l));
                }
            }
            shells.sort();
            let mut rem = z.saturating_sub(1) as usize;
            let mut cfg = Vec::new();
            for (_, n, l) in shells {
                let cap = 2 * (2 * l + 1);
                if rem >= cap {
                    cfg.push((n, l));
                    rem -= cap;
                }
            }
            cfg
        }
    }
}

/// Number of occupied core shells with angular momentum `l` for atomic number `z`.
pub fn core_shells_by_l(z: u32, l: usize) -> usize {
    core_config_for_z(z).into_iter().filter(|&(_, lc)| lc == l).count()
}

/// Spectroscopic letter for angular momentum `l`.
pub fn l_letter(l: usize) -> char {
    match l {
        0 => 'S',
        1 => 'P',
        2 => 'D',
        3 => 'F',
        4 => 'G',
        5 => 'H',
        6 => 'I',
        7 => 'K',
        _ => '?',
    }
}

/// Parse angular momentum letter (`S, P, D, F, G, H, I, K`).
pub fn parse_l_letter(c: char) -> Option<usize> {
    match c.to_ascii_uppercase() {
        'S' => Some(0),
        'P' => Some(1),
        'D' => Some(2),
        'F' => Some(3),
        'G' => Some(4),
        'H' => Some(5),
        'I' => Some(6),
        'K' => Some(7),
        _ => None,
    }
}

/// Parsed atomic state label supporting both alkali (`70S1/2`, `53D3/2`, `5S1/2_F1`)
/// and divalent (`15_1D2`, `15_3D2`, `60_1S0`, `20_3P1`) notations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StateSpec {
    pub n: usize,
    pub l: usize,
    pub s: f64,
    pub j: f64,
    pub f: Option<f64>,
}

impl StateSpec {
    /// Parse a state label string such as `70S1/2`, `53D3/2`, `5S1/2_F1`, `15_1D2`, or `60_1S0`.
    pub fn parse(raw: &str) -> Result<Self> {
        let s = raw.trim();
        // Split optional `_F<val>` suffix for hyperfine levels
        let (main, f_val) = if let Some(idx) = s.find("_F") {
            let f_str = &s[idx + 2..];
            let f_num = parse_half_int(f_str)?;
            (&s[..idx], Some(f_num))
        } else {
            (s, None)
        };

        // Check divalent syntax: `<n>_<2S+1><L><J>` or `<n> <2S+1><L><J>`
        if let Some((n_part, term_part)) = main.split_once('_').or_else(|| main.split_once(' ')) {
            let n: usize = n_part
                .trim()
                .parse()
                .map_err(|_| anyhow::anyhow!("invalid principal quantum number in '{raw}'"))?;
            let t = term_part.trim();
            let mut chars = t.chars();
            let mult_c = chars
                .next()
                .ok_or_else(|| anyhow::anyhow!("missing spin multiplicity in '{raw}'"))?;
            let mult: usize = mult_c
                .to_digit(10)
                .ok_or_else(|| anyhow::anyhow!("invalid spin multiplicity in '{raw}'"))?
                as usize;
            let l_c =
                chars.next().ok_or_else(|| anyhow::anyhow!("missing orbital letter in '{raw}'"))?;
            let l = parse_l_letter(l_c)
                .ok_or_else(|| anyhow::anyhow!("invalid orbital letter '{l_c}' in '{raw}'"))?;
            let j_str: String = chars.collect();
            let j = parse_half_int(&j_str)?;
            if mult == 0 {
                bail!("spin multiplicity must be >= 1 in '{raw}'");
            }
            return Ok(Self { n, l, s: (mult as f64 - 1.0) * 0.5, j, f: f_val });
        }

        // Alkali syntax: `<n><L><2J>/2` or `<n><L><J>`
        let pos = main
            .find(|c: char| c.is_ascii_alphabetic())
            .ok_or_else(|| anyhow::anyhow!("missing orbital letter in state '{raw}'"))?;
        let n: usize = main[..pos]
            .parse()
            .map_err(|_| anyhow::anyhow!("invalid principal quantum number in '{raw}'"))?;
        let l_c = main.as_bytes()[pos] as char;
        let l = parse_l_letter(l_c)
            .ok_or_else(|| anyhow::anyhow!("invalid orbital letter '{l_c}' in '{raw}'"))?;
        let j_str = &main[pos + 1..];
        let j = if j_str.is_empty() { l as f64 + 0.5 } else { parse_half_int(j_str)? };
        Ok(Self { n, l, s: 0.5, j, f: f_val })
    }

    /// Format concisely for display (`70S1/2` for alkali, `15_1D2` for divalent).
    pub fn display_label(&self) -> String {
        if (self.s - 0.5).abs() < 1e-6 {
            let j2 = (2.0 * self.j).round() as i32;
            let base = format!("{}{}{}/2", self.n, l_letter(self.l), j2);
            if let Some(fv) = self.f {
                if (fv - fv.round()).abs() < 1e-6 {
                    format!("{base}_F{}", fv.round() as i32)
                } else {
                    format!("{base}_F{}/2", (2.0 * fv).round() as i32)
                }
            } else {
                base
            }
        } else {
            let mult = (2.0 * self.s + 1.0).round() as i32;
            format!("{}_{}{}{}", self.n, mult, l_letter(self.l), self.j.round() as i32)
        }
    }
}

fn parse_half_int(s: &str) -> Result<f64> {
    let t = s.trim();
    if let Some((num, den)) = t.split_once('/') {
        let a: f64 = num.parse().map_err(|_| anyhow::anyhow!("invalid fraction '{t}'"))?;
        let b: f64 = den.parse().map_err(|_| anyhow::anyhow!("invalid fraction '{t}'"))?;
        if b == 0.0 {
            bail!("zero denominator in '{t}'");
        }
        Ok(a / b)
    } else {
        t.parse::<f64>().map_err(|_| anyhow::anyhow!("invalid quantum number '{t}'"))
    }
}

/// Convert vacuum wavelength in nm to angular frequency in atomic units (`E_h / hbar`).
pub fn wavelength_nm_to_omega_au(wavelength_nm: f64) -> f64 {
    if wavelength_nm <= 0.0 || !wavelength_nm.is_finite() {
        return 0.0;
    }
    let wavenumber_cm = 1.0e7 / wavelength_nm;
    wavenumber_cm / HA_TO_CM
}

/// Convert angular frequency in atomic units to vacuum wavelength in nm.
pub fn omega_au_to_wavelength_nm(omega_au: f64) -> f64 {
    if omega_au <= 0.0 {
        return f64::INFINITY;
    }
    1.0e7 / (omega_au * HA_TO_CM)
}
