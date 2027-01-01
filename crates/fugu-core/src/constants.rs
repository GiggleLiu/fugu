//! Fundamental physical constants (CODATA 2022), unit conversions,
//! generic Madelung closed-shell core generator, and state-label parsing.

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

/// Speed of light in atomic units (`1 / alpha`, CODATA 2022).
pub const C_AU: f64 = 137.035_999_177;
/// Fine-structure constant.
pub const ALPHA_FS: f64 = 1.0 / C_AU;
/// Electron-to-proton mass ratio, CODATA 2022 (nuclear magneton / Bohr magneton).
pub const M_E_OVER_M_P: f64 = 5.446_170_214_889e-4;
/// Electron-to-deuteron mass ratio, CODATA 2022.
pub const M_E_OVER_M_D: f64 = 2.724_437_107_629e-4;
/// Infinite-mass Rydberg constant in cm^-1 (CODATA 2022).
pub const R_INF_CM: f64 = 109_737.315_681_57;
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
/// Bohr radius in meters (CODATA 2022).
pub const A0_M: f64 = 5.291_772_105_44e-11;
/// Bohr radius in micrometers.
pub const A0_UM: f64 = A0_M * 1.0e6;
/// Atomic unit of electric field (`E_h / (e a0)`) in V/cm (CODATA 2022).
pub const E_AU_V_PER_CM: f64 = 5.142_206_751_12e9;
/// Atomic unit of magnetic flux density (`hbar / (e a0^2)`) in Gauss (CODATA 2022).
pub const B_AU_GAUSS: f64 = 2.350_517_570_77e9;
/// Bohr magneton in MHz / Gauss (`mu_B / h`, CODATA 2022).
pub const MU_B_MHZ_PER_G: f64 = 1.399_624_491_71;
/// Electron spin g-factor magnitude (`|g_s|`, CODATA 2022).
pub const G_S: f64 = 2.002_319_304_360_92;
/// Boltzmann constant in Hartree / K (exact SI k_B / CODATA 2022 E_h).
pub const KB_AU_PER_K: f64 = 1.380_649e-23 / HA_TO_J;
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
/// Atomic unit of time (`hbar / E_h`) in seconds (CODATA 2022).
pub const TIME_AU_S: f64 = 2.418_884_326_586_4e-17;
/// Vacuum permittivity `epsilon_0` in SI (F/m, CODATA 2022).
pub const EPS0_SI: f64 = 8.854_187_818_8e-12;
/// Speed of light in SI (m/s).
pub const C_SI: f64 = 299_792_458.0;
/// Planck constant in SI (J s).
pub const H_SI: f64 = 6.626_070_15e-34;
/// Elementary charge in SI (C).
pub const E_CHARGE_SI: f64 = 1.602_176_634e-19;
/// Hartree energy in Joules (CODATA 2022).
pub const HA_TO_J: f64 = 4.359_744_722_206_0e-18;
/// Atomic unit of polarizability in SI (`C m^2 / V = 4 pi eps0 a0^3`, CODATA 2022).
pub const POL_AU_TO_SI: f64 = 1.648_777_272_12e-41;

/// Electron mass in unified atomic mass units (CODATA 2022).
pub const M_E_AMU: f64 = 5.485_799_090_441e-4;

/// Exact reduced-mass Rydberg constant `R_mu = R_inf / (1 + m_e / m_core)` in `cm^-1`,
/// where `m_core = mass_amu - z_net * m_e` for a species with neutral atomic mass `mass_amu`
/// and asymptotic core charge `z_net` (`1` for neutral atoms, `2` for singly charged ions).
pub fn reduced_rydberg_cm(mass_amu: f64, z_net: usize) -> f64 {
    let m_core = (mass_amu - (z_net as f64) * M_E_AMU).max(0.5);
    R_INF_CM / (1.0 + M_E_AMU / m_core)
}

/// Exact reduced-mass Rydberg constant `R_mu = R_inf / (1 + m_e / m_N)` in `cm^-1`
/// for a bare-nucleus one-electron atom/ion of nuclear charge `z`, restoring the
/// total neutral-atom electronic binding mass defect `B_e / c^2` (`13.6057 eV` for `Z = 1`,
/// `79.005154 eV = 2.90338583 Ha` for neutral `He` at `Z = 2`).
pub fn bare_nucleus_rydberg_cm(mass_amu: f64, z: u32) -> f64 {
    if z == 1 {
        // Use NIST CODATA 2022 direct mass ratios for 1H and 2H to avoid the ~1.7e-11 u
        // AME2020 neutral-mass reconstruction offset relative to Penning-trap ratios.
        if (mass_amu - 1.007_825_031_898).abs() <= 1.0e-8 {
            return R_INF_CM / (1.0 + M_E_OVER_M_P);
        }
        if (mass_amu - 2.014_101_777_844).abs() <= 1.0e-8 {
            return R_INF_CM / (1.0 + M_E_OVER_M_D);
        }
    }
    let zf = f64::from(z);
    let m_bare_approx = (mass_amu - zf * M_E_AMU).max(0.5);
    let binding_mass_u = match z {
        // Isotope-dependent neutral-atom 1S Dirac binding energy with reduced mass m_r / m_e.
        1 => {
            let mu = 1.0 / (1.0 + M_E_AMU / m_bare_approx);
            (1.0 - (1.0 - ALPHA_FS * ALPHA_FS).sqrt()) * mu * M_E_AMU
        }
        // Total neutral 4He electronic binding energy I_1(He) + I_2(He+) = 2.90338583 Ha (NIST ASD).
        2 => 2.903_385_83 * ALPHA_FS * ALPHA_FS * M_E_AMU,
        _ => 0.0,
    };
    let m_nuc = (mass_amu - zf * M_E_AMU + binding_mass_u).max(0.5);
    R_INF_CM / (1.0 + M_E_AMU / m_nuc)
}

/// Closed-shell ionic core configuration `(n, l)` for `n_core` core electrons.
/// Handles empty cores (`0` for `1H`/`He+`), noble-gas cores (`[He]..[Rn]`),
/// the closed `[Xe]4f14` core (`68` electrons for `Yb+`), and generic Madelung filling.
pub fn core_config_for_electrons(n_core: usize) -> Vec<(usize, usize)> {
    match n_core {
        0 => vec![],
        2 => vec![(1, 0)],
        10 => vec![(1, 0), (2, 0), (2, 1)],
        18 => vec![(1, 0), (2, 0), (2, 1), (3, 0), (3, 1)],
        28 => vec![(1, 0), (2, 0), (2, 1), (3, 0), (3, 1), (3, 2)],
        36 => vec![(1, 0), (2, 0), (2, 1), (3, 0), (3, 1), (3, 2), (4, 0), (4, 1)],
        46 => vec![(1, 0), (2, 0), (2, 1), (3, 0), (3, 1), (3, 2), (4, 0), (4, 1), (4, 2)],
        54 => vec![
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
        68 => vec![
            (1, 0),
            (2, 0),
            (2, 1),
            (3, 0),
            (3, 1),
            (3, 2),
            (4, 0),
            (4, 1),
            (4, 2),
            (4, 3),
            (5, 0),
            (5, 1),
        ],
        78 => vec![
            (1, 0),
            (2, 0),
            (2, 1),
            (3, 0),
            (3, 1),
            (3, 2),
            (4, 0),
            (4, 1),
            (4, 2),
            (4, 3),
            (5, 0),
            (5, 1),
            (5, 2),
        ],
        86 => vec![
            (1, 0),
            (2, 0),
            (2, 1),
            (3, 0),
            (3, 1),
            (3, 2),
            (4, 0),
            (4, 1),
            (4, 2),
            (4, 3),
            (5, 0),
            (5, 1),
            (5, 2),
            (6, 0),
            (6, 1),
        ],
        _ => {
            let mut shells = Vec::new();
            for n in 1usize..=8 {
                for l in 0..n.min(4) {
                    shells.push((n + l, n, l));
                }
            }
            shells.sort();
            let mut rem = n_core;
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

/// Generic Madelung `(n + l, n)` closed-shell ionic core configuration for any neutral alkali `Z`.
pub fn core_config_for_z(z: u32) -> Vec<(usize, usize)> {
    core_config_for_electrons(z.saturating_sub(1) as usize)
}

/// Closed-shell configuration at asymptotic charge `z_net`. A neutral `V^N`
/// reference has `z_net = 0`. A monovalent calculation uses the residual ion
/// (`1` for an alkali atom and `2` for an alkali-like cation).
pub fn core_config_for_z_net(z: u32, z_net: u32) -> Vec<(usize, usize)> {
    let mut shells = core_config_for_electrons(z.saturating_sub(z_net) as usize);
    if z_net == 0 {
        // List neutral subshells in spectroscopic (n, l) order.
        shells.sort_unstable();
    }
    shells
}

/// Number of occupied core shells with angular momentum `l` for atomic number `z` (`z_net = 1`).
pub fn core_shells_by_l(z: u32, l: usize) -> usize {
    core_config_for_z(z).into_iter().filter(|&(_, lc)| lc == l).count()
}

/// Number of occupied core shells with angular momentum `l` for `(z, z_net)`.
pub fn core_shells_by_l_znet(z: u32, z_net: u32, l: usize) -> usize {
    core_config_for_z_net(z, z_net).into_iter().filter(|&(_, lc)| lc == l).count()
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

/// Parsed atomic state label supporting alkali (`70S1/2`, `53D3/2`, `5S1/2_F1`),
/// even-isotope divalent (`15_1D2`, `15_3D2`, `60_1S0`, `20_3P1`), and odd-isotope
/// nuclear-spin `FJ` hyperfine (`54_F1/2`, `54_F3/2`, `54.28_S_F1/2`, `33.004_ODD_F3/2`,
/// `50_S_F9/2`) notations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StateSpec {
    pub n: usize,
    pub l: usize,
    pub s: f64,
    pub j: f64,
    pub f: Option<f64>,
    /// Input effective quantum number for FJ shorthand, including integer bins.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nu_target: Option<f64>,
    /// True for parity-only mixed odd-`l` (`p-f`) FJ labels such as `33.0043773_ODD_F3/2`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub odd_parity: bool,
}

/// Minimal species metadata needed by [`StateSpec::parse_for_atom`] to validate hyperfine `F`
/// labels without depending on the full catalog crate.
pub trait StateSpecAtom {
    fn species_name(&self) -> &str;
    fn is_divalent_atom(&self) -> bool;
    fn nuclear_spin_i(&self) -> Option<f64>;
}

impl StateSpec {
    /// Parse a state label string such as `70S1/2`, `53D3/2`, `5S1/2_F1`, `15_1D2`, `60_1S0`,
    /// `54_F1/2`, `54.28_S_F1/2`, `54_P_F3/2`, or `50_S_F9/2`.
    pub fn parse(raw: &str) -> Result<Self> {
        Self::parse_with_atom(raw, None)
    }

    /// Parse a state label and check any F suffix using the isotope's nuclear spin.
    pub fn parse_for_atom<A: StateSpecAtom>(raw: &str, atom: &A) -> Result<Self> {
        Self::parse_with_atom(raw, Some(atom))
    }

    fn parse_with_atom(raw: &str, atom: Option<&dyn StateSpecAtom>) -> Result<Self> {
        let checked = |spec: Self, shorthand: bool| {
            if let Some(atom) = atom.filter(|_| spec.f.is_some()) {
                let spin = atom.nuclear_spin_i().ok_or_else(|| {
                    anyhow::anyhow!("no evaluated nuclear spin for {}", atom.species_name())
                })?;
                if shorthand && (!atom.is_divalent_atom() || spin == 0.0) {
                    bail!("FJ shorthand requires a divalent isotope with nonzero nuclear spin; specify an electronic J");
                }
                if !shorthand && atom.is_divalent_atom() == (spec.s == 0.5) {
                    bail!(
                        "F-resolved state syntax does not match the electronic model for {}",
                        atom.species_name()
                    );
                }
                spec.check_hyperfine_f(spin, shorthand)?;
            }
            Ok(spec)
        };
        let s = raw.trim();
        // Split optional `_F<val>` suffix for hyperfine levels (use rfind so `_F_F3/2`
        // for orbital L=3 splits on the hyperfine `_F3/2` suffix rather than orbital `_F`).
        let (main, f_val) = if let Some(idx) = s.rfind("_F") {
            let f_str = &s[idx + 2..];
            let f_num = parse_half_int(f_str)?;
            (&s[..idx], Some(f_num))
        } else {
            (s, None)
        };

        // Check odd-isotope FJ divalent shorthand when `_F<val>` was present:
        //   - `<nu>_F<F>` (defaults to L=0 S-series, e.g. `54_F1/2`, `54.28_F1/2`, `54_F3/2`)
        //   - `<nu>_<L>_F<F>` (e.g. `54_S_F1/2`, `54_P_F3/2`, `50_S_F9/2`, `54.28_S_F1/2`)
        if f_val.is_some() {
            if let Ok(nf) = main.parse::<f64>() {
                if !nf.is_finite() || nf <= 0.0 {
                    bail!("invalid FJ effective quantum number in '{raw}'");
                }
                return checked(
                    Self {
                        n: nf.floor() as usize,
                        l: 0,
                        s: 0.0,
                        j: 0.0,
                        f: f_val,
                        nu_target: Some(nf),
                        odd_parity: false,
                    },
                    true,
                );
            }
            if let Some((n_part, l_part)) = main.split_once('_') {
                let lt = l_part.trim();
                if lt.eq_ignore_ascii_case("odd") {
                    if let Ok(nf) = n_part.trim().parse::<f64>() {
                        if !nf.is_finite() || nf <= 0.0 || nf.fract().abs() <= 1e-6 {
                            bail!("odd-parity FJ label '{raw}' requires a non-integer effective quantum number");
                        }
                        return checked(
                            Self {
                                n: nf.floor() as usize,
                                l: 1,
                                s: 0.0,
                                j: 0.0,
                                f: f_val,
                                nu_target: Some(nf),
                                odd_parity: true,
                            },
                            true,
                        );
                    }
                }
                if lt.len() == 1 {
                    if let (Ok(nf), Some(l)) =
                        (n_part.trim().parse::<f64>(), parse_l_letter(lt.chars().next().unwrap()))
                    {
                        if !nf.is_finite() || nf <= 0.0 {
                            bail!("invalid FJ effective quantum number in '{raw}'");
                        }
                        return checked(
                            Self {
                                n: nf.floor() as usize,
                                l,
                                s: 0.0,
                                j: 0.0,
                                f: f_val,
                                nu_target: Some(nf),
                                odd_parity: false,
                            },
                            true,
                        );
                    }
                }
            }
        }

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
            return checked(
                Self {
                    n,
                    l,
                    s: (mult as f64 - 1.0) * 0.5,
                    j,
                    f: f_val,
                    nu_target: None,
                    odd_parity: false,
                },
                false,
            );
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
        checked(Self { n, l, s: 0.5, j, f: f_val, nu_target: None, odd_parity: false }, false)
    }

    pub fn check_hyperfine_f(&self, i: f64, mixed_j: bool) -> Result<()> {
        let Some(f) = self.f else { return Ok(()) };
        // FJ shorthand gives L (or mixed odd parity l in {1, 3}) but no electronic J.
        // Its two spin-1/2 electrons allow S = 0 or 1, so test the union over accessible J.
        let js: Vec<_> = if self.odd_parity {
            (0usize..=4usize).map(|j| j as f64).collect()
        } else if mixed_j {
            (self.l.saturating_sub(1)..=self.l + 1).map(|j| j as f64).collect()
        } else {
            vec![self.j]
        };
        let mut allowed = Vec::new();
        for j in js {
            if !j.is_finite() || j < 0.0 || (2.0 * j).fract() != 0.0 {
                bail!("electronic J must be a nonnegative integer or half integer");
            }
            let lowest = (i - j).abs();
            let steps = (2.0 * i.min(j)) as u32;
            allowed.extend((0..=steps).map(|step| lowest + f64::from(step)));
        }
        allowed.sort_by(f64::total_cmp);
        allowed.dedup();
        if !allowed.contains(&f) {
            let values = allowed
                .iter()
                .map(|&value| {
                    if value.fract() == 0.0 {
                        value.to_string()
                    } else {
                        format!("{}/2", 2.0 * value)
                    }
                })
                .collect::<Vec<_>>()
                .join(", ");
            bail!("F={f} is invalid; allowed F values are {values}");
        }
        Ok(())
    }

    /// Format concisely for display (`70S1/2` for alkali, `15_1D2` for divalent, `54_S_F1/2` for FJ).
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
        } else if let Some(fv) = self.f {
            let f_str = if (fv - fv.round()).abs() < 1e-6 {
                format!("F{}", fv.round() as i32)
            } else {
                format!("F{}/2", (2.0 * fv).round() as i32)
            };
            if let Some(nu) = self.nu_target {
                if self.odd_parity {
                    format!("{nu}_ODD_{f_str}")
                } else {
                    format!("{nu}_{}_{f_str}", l_letter(self.l))
                }
            } else {
                let mult = (2.0 * self.s + 1.0).round() as i32;
                format!("{}_{mult}{}{}_{f_str}", self.n, l_letter(self.l), self.j.round() as i32)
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

/// Spontaneous E1 Einstein-A prefactor `4 / (3 c^3 (2 J_upper + 1) t_0)` in `s^-1 / a.u.`.
pub fn e1_rate_prefactor(j_upper: f64) -> f64 {
    4.0 / (3.0 * C_AU.powi(3) * (2.0 * j_upper + 1.0) * TIME_AU_S)
}

/// Exact analytical point-nucleus Dirac-Coulomb bound-state energy `E - m c^2` (a.u.).
pub fn exact_dirac_hydrogen_energy_au(z: f64, n: usize, kappa: i32) -> f64 {
    let za = z / C_AU;
    let kf = kappa.unsigned_abs() as f64;
    let nr = (n - kappa.unsigned_abs() as usize) as f64;
    let gamma = (kf * kf - za * za).sqrt();
    let ratio = za / (nr + gamma);
    // Rationalize 1/sqrt(1+x) - 1 to retain the small binding energy at high n.
    let root = (1.0 + ratio * ratio).sqrt();
    -(C_AU * ratio).powi(2) / (root * (1.0 + root))
}

/// Return `true` when the species `Z` is supported by the low-`n` divalent `DEA-EOM-CCSD` table.
pub fn low_n_e1_supported(z: u32) -> bool {
    matches!(z, 2 | 4 | 12 | 20 | 38 | 56 | 70)
}

/// Return `true` when the closed-core CI+MBPT closed-channel perturber E1 solver supports `Z`.
pub fn closed_channel_e1_supported(z: u32) -> bool {
    matches!(z, 2 | 12 | 20 | 38 | 56)
}

#[cfg(test)]
#[path = "unit_tests/constants.rs"]
mod tests;
