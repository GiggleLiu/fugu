//! Disk-cached four-component `EA-EOM-CCSD` Landé `g_J` factors for low-lying one-valence states.
//!
//! Uses `fugu_dcb::dcb::cc::compute_ea_gj_table` so magnetic-dipole Landé `g_J` factors include
//! the relativistic Dirac operator (Breit–Margenau shift), the free-electron anomalous moment
//! `(g_S - 2) β S` when QED is enabled, and exact biorthogonal core-response relaxation,
//! without computing unused HFS, E2, or transition response solves.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::Result;

use crate::atoms::AtomData;
use crate::dcb::breit::BreitMode;
use crate::dcb::bspline::kappa_from_lj;
use crate::dcb::cc::{compute_ea_gj_table, CcConfig};
use crate::dcb::qed::QedConfig;
use crate::dcb::RecoilMode;
use crate::Method;

/// Resolve isotope mass number from evaluated nuclear data, falling back to the explicit mass
/// supplied on synthetic `AtomData::ab_initio` atoms.
fn resolve_mass_number(data: &AtomData) -> Option<u32> {
    data.nuclear_record().map(|r| r.a).or_else(|| {
        let m = data.mass_amu.value;
        if m.is_finite() && m > 0.5 {
            let a = m.round() as u32;
            (a >= 1 && (m - f64::from(a)).abs() < 0.6).then_some(a)
        } else {
            None
        }
    })
}

/// Uniform one-valence `EA-EOM-CCSD` configuration for low-`n` relaxed `g_J` factors.
///
/// Mirrors the uniform EA prescription (`l_max = 3`, `core_min_energy_au = -50.0`,
/// `FullStaticBreit`, `RelativisticShabaev`, `FlambaumGinges2005` QED) with `n_fno = 6`
/// and `include_triples = false` to stay well under 1 GiB RAM and fast per species.
pub(crate) fn ea_properties_config(data: &AtomData) -> CcConfig {
    CcConfig {
        z: data.atomic_number(),
        mass_number: resolve_mass_number(data),
        ion_charge: data.z_net.saturating_sub(1),
        l_max: 3,
        n_fno: 6,
        n_spans: 24,
        r_max: None,
        core_min_energy_au: -50.0,
        breit: BreitMode::FullStaticBreit,
        recoil: RecoilMode::RelativisticShabaev,
        qed: QedConfig::default(),
        nuclear_moments: None,
        include_relaxed_moments: true,
        include_polarizability: false,
        include_triples: false,
        include_cbs: false,
        use_dea: false,
        ..CcConfig::default()
    }
}

/// True when `(n, l)` is a lowest-valence (`ordinal == 0`, `l <= 2`) state of a non-hydrogenic
/// one-valence atom or ion covered by `compute_ea_gj_table`'s `EA_CHANNELS`.
pub(crate) fn is_low_n_ea_state(data: &AtomData, n: usize, l: usize) -> bool {
    data.is_one_valence()
        && data.atomic_number() > data.z_net
        && data.z_net >= 1
        && l <= 2
        && n == data.n_base(l)
}

/// Load or compute the cached four-component `EA-EOM-CCSD` Landé `g_J` table `(g_fixed, g_relaxed)`
/// keyed by `kappa` for `data`.
pub(crate) fn ea_gj_table_cached(
    data: &AtomData,
    cache_dir: Option<&Path>,
) -> Result<BTreeMap<i32, (f64, f64)>> {
    let cfg = ea_properties_config(data);
    let prefix =
        format!("ea_gj_ccsd_v2_z{}_a{}_q{}", cfg.z, cfg.mass_number.unwrap_or(0), cfg.ion_charge);
    let key = (
        env!("CARGO_PKG_VERSION"),
        (cfg.z, cfg.mass_number, data.mass_amu.value.to_bits(), cfg.ion_charge, cfg.l_max),
        (cfg.n_fno, cfg.n_spans, cfg.core_min_energy_au),
        (cfg.breit, cfg.recoil, cfg.qed),
    );
    crate::disk_cache::load_or_compute_json(
        cache_dir,
        &prefix,
        &key,
        true,
        |table: &BTreeMap<i32, (f64, f64)>| !table.is_empty(),
        || compute_ea_gj_table(&cfg),
    )
}

/// Extract a correlated Landé `g_J` factor and method provenance from a precomputed table.
pub(crate) fn lookup_ea_gj(
    table: &BTreeMap<i32, (f64, f64)>,
    l: usize,
    j: f64,
) -> Option<(f64, Vec<Method>)> {
    if j <= 0.0 || l > 2 {
        return None;
    }
    let kappa = kappa_from_lj(l, j);
    let &(g_fixed, g_relaxed) = table.get(&kappa)?;
    if g_relaxed.is_finite() && g_relaxed > 0.0 {
        return Some((g_relaxed, vec![Method::EaEomCcsd, Method::EaCcsdResponse]));
    }
    if g_fixed.is_finite() && g_fixed > 0.0 {
        return Some((g_fixed, vec![Method::EaEomCcsd]));
    }
    None
}

/// Resolve the correlated four-component `EA-EOM-CCSD` Landé `g_J` factor for a low-lying
/// one-valence state `(n, l, j)`.
///
/// Prefers the core-response-relaxed value `g_j_relaxed` (`[EaEomCcsd, EaCcsdResponse]`) and
/// returns `Ok(None)` for Rydberg states, bare hydrogenic ions, `J <= 0`, or states absent from
/// the table so callers can honestly fall back to `Method::AngularAlgebra`.
#[allow(dead_code)]
pub(crate) fn resolve_ea_gj(
    data: &AtomData,
    n: usize,
    l: usize,
    j: f64,
    cache_dir: Option<&Path>,
) -> Result<Option<(f64, Vec<Method>)>> {
    if j <= 0.0 || !is_low_n_ea_state(data, n, l) {
        return Ok(None);
    }
    let table = ea_gj_table_cached(data, cache_dir)?;
    Ok(lookup_ea_gj(&table, l, j))
}
