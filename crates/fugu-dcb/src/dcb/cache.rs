//! Versioned intermediate cache store for four-component DCB + Brueckner + 4c RPA solves.
//!
//! Stores solver version, deterministic FNV-1a input hash, basis description, valid frequency
//! domain, provenance, and pole-safe reduced-spectrum representation so repeated wavelength,
//! tune-out, or external `--atom-file` sweeps avoid redundant 4c SCF / Brueckner / RPA solves.

use std::collections::BTreeMap;
#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};

#[cfg(not(target_arch = "wasm32"))]
use anyhow::Context;
use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

use crate::constants::omega_au_to_wavelength_nm;
use crate::dcb::dirac_fock::DcbConfig;
use crate::provenance::CalculationProvenance;

/// On-disk schema version for 4c DCB intermediate cache records.
pub const DCB_CACHE_SCHEMA_VERSION: u32 = 3;

/// Deterministic input key identifying a 4c DCB + Brueckner + RPA intermediate state.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DcbCacheKey {
    pub solver_version: String,
    pub z: u32,
    pub mass_number: u32,
    pub z_net: u32,
    pub r_max_bohr: f64,
    pub n_spans: usize,
    pub l_max: usize,
    pub breit_mode: String,
    #[serde(default)]
    pub recoil_mode: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recoil_mass_amu: Option<f64>,
    pub qed_model: String,
    pub nuclear_r_rms_fm: f64,
    /// Solver method identifier (e.g. `dcb_brueckner_rpa4c`, `dcb_ccsdpt_rpa4c`).
    #[serde(default)]
    pub method: String,
    /// Certified validity domain tag (e.g. `omega_au in [0, 0.25]`).
    #[serde(default)]
    pub valid_domain: String,
    /// Optional content digest of an external `--atom-file` payload so edits invalidate the cache.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub external_atom_hash: Option<String>,
    /// Optional measured `(E_s, E_p1, E_p3)` binding energies (Ha) for energy-matched mode.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub measured_energies_au: Option<[f64; 3]>,
}

impl DcbCacheKey {
    /// Build a cache key directly from a [`DcbConfig`] and optional measured target energies.
    pub fn from_dcb_config(
        cfg: &DcbConfig,
        mass_number: Option<u32>,
        measured_energies_au: Option<[f64; 3]>,
    ) -> Self {
        let a_num = mass_number.unwrap_or_else(|| crate::dcb::nucleus::default_mass_number(cfg.z));
        let r_rms = match cfg.nuclear {
            crate::dcb::nucleus::NuclearModel::Point => 0.0,
            crate::dcb::nucleus::NuclearModel::Fermi { r_rms_fm, .. } => r_rms_fm,
        };
        let (eff_recoil, _) = cfg.correlated_recoil();
        let recoil_mass_amu =
            (eff_recoil != crate::dcb::sms::RecoilMode::None).then_some(cfg.nuclear_mass_amu);
        Self {
            solver_version: format!(
                "{}-dcb-v{}",
                env!("CARGO_PKG_VERSION"),
                DCB_CACHE_SCHEMA_VERSION
            ),
            z: cfg.z,
            mass_number: a_num,
            z_net: cfg.z_net,
            r_max_bohr: cfg.r_max,
            n_spans: cfg.n_spans,
            l_max: cfg.l_max,
            breit_mode: format!("{:?}", cfg.breit_mode),
            recoil_mode: format!("{eff_recoil:?}"),
            recoil_mass_amu,
            qed_model: format!("{:?}", cfg.qed),
            nuclear_r_rms_fm: r_rms,
            method: if measured_energies_au.is_some() {
                "dcb_energy_matched_rpa4c".to_string()
            } else {
                "dcb_ab_initio_rpa4c".to_string()
            },
            valid_domain: "field_free_ground_real_omega".to_string(),
            external_atom_hash: None,
            measured_energies_au,
        }
    }

    /// Attach a content hash of an external `--atom-file` payload to this cache key.
    pub fn with_external_atom_bytes(mut self, bytes: &[u8]) -> Self {
        let mut h: u64 = 0xcbf29ce484222325;
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x100000001b3);
        }
        self.external_atom_hash = Some(format!("{h:016x}"));
        self
    }

    /// Override the method identifier and certified validity domain on this cache key.
    pub fn with_method_and_domain(
        mut self,
        method: impl Into<String>,
        valid_domain: impl Into<String>,
    ) -> Self {
        self.method = method.into();
        self.valid_domain = valid_domain.into();
        self
    }

    /// Deterministic 64-bit FNV-1a hex digest of all physical and numerical inputs.
    pub fn hash_hex(&self) -> String {
        let mut h: u64 = 0xcbf29ce484222325;
        let feed = |h: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *h ^= b as u64;
                *h = h.wrapping_mul(0x100000001b3);
            }
        };
        feed(&mut h, self.solver_version.as_bytes());
        feed(&mut h, &self.z.to_le_bytes());
        feed(&mut h, &self.mass_number.to_le_bytes());
        feed(&mut h, &self.z_net.to_le_bytes());
        feed(&mut h, &self.r_max_bohr.to_bits().to_le_bytes());
        feed(&mut h, &(self.n_spans as u64).to_le_bytes());
        feed(&mut h, &(self.l_max as u64).to_le_bytes());
        feed(&mut h, self.breit_mode.as_bytes());
        feed(&mut h, &[0xfd]);
        feed(&mut h, self.recoil_mode.as_bytes());
        if let Some(m) = self.recoil_mass_amu {
            feed(&mut h, &[1]);
            feed(&mut h, &m.to_bits().to_le_bytes());
        } else {
            feed(&mut h, &[0]);
        }
        feed(&mut h, self.qed_model.as_bytes());
        feed(&mut h, &self.nuclear_r_rms_fm.to_bits().to_le_bytes());
        feed(&mut h, &[0xff]);
        feed(&mut h, self.method.as_bytes());
        feed(&mut h, &[0xfe]);
        feed(&mut h, self.valid_domain.as_bytes());
        if let Some(ext) = &self.external_atom_hash {
            feed(&mut h, &[1]);
            feed(&mut h, ext.as_bytes());
        } else {
            feed(&mut h, &[0]);
        }
        if let Some(e) = self.measured_energies_au {
            feed(&mut h, &[1]);
            for v in e {
                feed(&mut h, &v.to_bits().to_le_bytes());
            }
        } else {
            feed(&mut h, &[0]);
        }
        format!("{h:016x}")
    }
}

/// One reduced dipole pole `(j', Delta E, <j' || d_RPA || s1/2>)` in a cached 4c response spectrum.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PoleEntry {
    pub jp: f64,
    /// Transition energy `E_m - E_s > 0` for valence poles, or `E_s - E_c > 0` for core counterterms.
    pub de_au: f64,
    /// Dressed reduced E1 matrix element `<m || d_RPA || s1/2>` (atomic units).
    pub d_rpa_au: f64,
    /// True if this entry represents a Pauli-blocked core `p -> ns` counterterm.
    pub is_core: bool,
}

/// Compact, pole-safe cached 4c response representation for fast repeated wavelength/tune-out sweeps.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PoleSpectrumCache {
    pub e_s_au: f64,
    pub d1_omega_au: f64,
    pub d2_omega_au: f64,
    pub alpha_core_0_au: f64,
    /// Leading quadratic dynamic dispersion coefficient `c2` in `alpha_core(w) = alpha_core_0 + c2 * w^2`.
    pub alpha_core_w2_au: f64,
    /// Maximum real frequency (Ha) where the cached low-frequency core dispersion model is certified.
    pub valid_omega_max_au: f64,
    pub poles: Vec<PoleEntry>,
}

impl PoleSpectrumCache {
    /// Evaluate `(alpha_scalar_au, alpha_vector_au, alpha_core_au, delta_alpha_vc_au)` at real
    /// optical frequency `omega_au >= 0` with optional ground-state HFS shift `de_hfs_au`.
    /// Fails loudly if `omega_au` lies outside the certified validity domain or directly on a pole.
    pub fn eval_real_frequency(
        &self,
        omega_au: f64,
        de_hfs_au: f64,
    ) -> Result<(f64, f64, f64, f64)> {
        if !omega_au.is_finite() || omega_au < 0.0 {
            bail!("optical frequency omega_au must be finite and >= 0, got {omega_au}");
        }
        if omega_au > self.valid_omega_max_au {
            bail!(
                "omega_au={omega_au:.6} Ha exceeds cached valid domain [0, {:.6}] Ha",
                self.valid_omega_max_au
            );
        }
        let w2 = omega_au * omega_au;
        let alpha_core = self.alpha_core_0_au + self.alpha_core_w2_au * w2;
        let mut alpha_val = 0.0_f64;
        let mut alpha_vec = 0.0_f64;
        let mut delta_vc = 0.0_f64;
        let pref = 1.0 / 3.0;

        for p in &self.poles {
            let de = if p.is_core { p.de_au + de_hfs_au } else { p.de_au - de_hfs_au };
            if (de.abs() - omega_au).abs() < 1.0e-6 {
                bail!(
                    "pole-proximity guard triggered: omega={omega_au:.8} Ha is within 1e-6 Ha of transition de={de:.8} Ha"
                );
            }
            let denom = de * de - w2;
            let d2 = p.d_rpa_au * p.d_rpa_au;
            let c_vec = if (p.jp - 0.5).abs() < 0.1 { -1.0 / 3.0 } else { 1.0 / 6.0 };
            if p.is_core {
                delta_vc -= pref * de * d2 / denom;
                if omega_au > 0.0 {
                    alpha_vec -= c_vec * omega_au * d2 / denom;
                }
            } else {
                alpha_val += pref * de * d2 / denom;
                if omega_au > 0.0 {
                    alpha_vec += c_vec * omega_au * d2 / denom;
                }
            }
        }
        Ok((alpha_val + alpha_core + delta_vc, alpha_vec, alpha_core, delta_vc))
    }

    /// Evaluate a batch of optical frequencies using the exact pole-safe sum over states.
    /// Never interpolates across poles or outside `[0, valid_omega_max_au]`.
    pub fn eval_real_frequency_batch(
        &self,
        omegas_au: &[f64],
        de_hfs_au: f64,
    ) -> Result<Vec<(f64, f64, f64, f64)>> {
        omegas_au.iter().map(|&w| self.eval_real_frequency(w, de_hfs_au)).collect()
    }

    /// Pole-safe root finder for the D1-D2 tune-out wavelength (nm) using the cached pole spectrum.
    pub fn find_tune_out_nm(&self, de_hfs_au: f64) -> Result<f64> {
        let w1 = (self.d1_omega_au - de_hfs_au).min(self.d2_omega_au - de_hfs_au);
        let w2 = (self.d1_omega_au - de_hfs_au).max(self.d2_omega_au - de_hfs_au);
        let span = w2 - w1;
        if span <= 1.0e-7 {
            bail!("D1-D2 splitting too small ({span:.3e} Ha) to bracket tune-out root");
        }
        let mut lo = w1 + 0.02 * span;
        let mut hi = w2 - 0.02 * span;
        let mut f_lo = self.eval_real_frequency(lo, de_hfs_au)?.0;
        let mut f_hi = self.eval_real_frequency(hi, de_hfs_au)?.0;
        if f_lo * f_hi > 0.0 {
            bail!(
                "cached 4c tune-out bracket failed: alpha({lo:.6})={f_lo:.3}, alpha({hi:.6})={f_hi:.3}"
            );
        }
        for _ in 0..64 {
            let mid = 0.5 * (lo + hi);
            let f_mid = self.eval_real_frequency(mid, de_hfs_au)?.0;
            if f_mid.abs() < 1.0e-10 || (hi - lo).abs() < 1.0e-12 {
                return Ok(omega_au_to_wavelength_nm(mid));
            }
            if f_lo * f_mid <= 0.0 {
                hi = mid;
                f_hi = f_mid;
            } else {
                lo = mid;
                f_lo = f_mid;
            }
        }
        let _ = f_hi;
        Ok(omega_au_to_wavelength_nm(0.5 * (lo + hi)))
    }
}

/// Complete serialized 4c DCB intermediate cache record.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DcbCacheRecord {
    pub schema_version: u32,
    pub solver_version: String,
    pub input_hash: String,
    pub z: u32,
    pub z_net: u32,
    pub basis_summary: String,
    pub valid_domain: String,
    pub provenance: CalculationProvenance,
    pub lambda_s: f64,
    pub lambda_p1: f64,
    pub lambda_p3: f64,
    pub d1_rpa_au: f64,
    pub d2_rpa_au: f64,
    pub alpha0_au: f64,
    pub pole_spectrum: PoleSpectrumCache,
}

/// In-memory + optional on-disk cache store for 4c DCB intermediate records.
#[derive(Debug, Default)]
pub struct DcbCacheStore {
    mem: BTreeMap<String, DcbCacheRecord>,
    #[cfg(not(target_arch = "wasm32"))]
    dir: Option<PathBuf>,
}

impl DcbCacheStore {
    /// Create an in-memory-only cache store (works identically on native and `wasm32`).
    pub fn in_memory() -> Self {
        Self::default()
    }

    /// Create a disk-backed cache store rooted at `dir`.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn at_dir(dir: impl AsRef<Path>) -> Self {
        Self { mem: BTreeMap::new(), dir: Some(dir.as_ref().to_path_buf()) }
    }

    /// Default cache directory (`$FUGU_CACHE_DIR/dcb-v1` or `~/.cache/fugu/dcb-v1`).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn default_disk() -> Self {
        let base = std::env::var_os("FUGU_CACHE_DIR")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache/fugu")));
        Self { mem: BTreeMap::new(), dir: base.map(|p| p.join("dcb-v1")) }
    }

    /// Look up a cache record matching `key` (checks schema + solver version + exact hash).
    pub fn get(&mut self, key: &DcbCacheKey) -> Option<DcbCacheRecord> {
        let hash = key.hash_hex();
        if let Some(rec) = self.mem.get(&hash) {
            if rec.schema_version == DCB_CACHE_SCHEMA_VERSION
                && rec.solver_version == key.solver_version
                && rec.input_hash == hash
            {
                return Some(rec.clone());
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(dir) = &self.dir {
            let path = dir.join(format!("{hash}.json"));
            if let Ok(text) = std::fs::read_to_string(&path) {
                if let Ok(rec) = serde_json::from_str::<DcbCacheRecord>(&text) {
                    if rec.schema_version == DCB_CACHE_SCHEMA_VERSION
                        && rec.solver_version == key.solver_version
                        && rec.input_hash == hash
                    {
                        self.mem.insert(hash, rec.clone());
                        return Some(rec);
                    }
                }
            }
        }
        None
    }

    /// Insert a record into the cache store (and persist to disk if configured).
    pub fn put(&mut self, rec: DcbCacheRecord) -> Result<()> {
        let hash = rec.input_hash.clone();
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(dir) = &self.dir {
            let path = dir.join(format!("{hash}.json"));
            let json = serde_json::to_vec_pretty(&rec)?;
            crate::disk_cache::write_atomic(&path, dir, &json)
                .with_context(|| format!("failed to write 4c cache file {}", path.display()))?;
        }
        self.mem.insert(hash, rec);
        Ok(())
    }
}

#[cfg(test)]
#[path = "../unit_tests/dcb/cache.rs"]
mod tests;
