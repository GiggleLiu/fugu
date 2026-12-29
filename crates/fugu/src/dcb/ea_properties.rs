//! Disk-cached four-component `EA-EOM-CCSD` properties for low-lying one-valence states.
//!
//! Reuses `fugu_dcb::cc::compute_cc_properties_cached` so magnetic-dipole Landé `g_J` factors
//! include the relativistic Dirac operator (Breit–Margenau shift), the free-electron anomalous
//! moment `(g_S - 2) β S` when QED is enabled, and exact biorthogonal core-response relaxation
//! (`g_j_relaxed`).

use std::path::Path;

use anyhow::Result;

use crate::atoms::AtomData;
use crate::constants::l_letter;
use crate::dcb::breit::BreitMode;
use crate::dcb::cc::{compute_cc_properties_cached, CcConfig, CcReport};
use crate::dcb::qed::QedConfig;
use crate::dcb::RecoilMode;
use crate::Method;

/// Uniform one-valence `EA-EOM-CCSD` configuration for low-`n` relaxed `g_J` factors.
///
/// Mirrors the uniform EA prescription (`l_max = 3`, `core_min_energy_au = -50.0`,
/// `FullStaticBreit`, `RelativisticShabaev`, `FlambaumGinges2005` QED) with `n_fno = 6`
/// and `include_triples = false` to stay well under 1 GiB RAM and fast per species.
pub(crate) fn ea_properties_config(data: &AtomData) -> CcConfig {
    CcConfig {
        z: data.atomic_number(),
        mass_number: data.nuclear_record().map(|r| r.a),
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
/// one-valence atom or ion covered by `ea_properties_ccsd`'s `EA_CHANNELS`.
pub(crate) fn is_low_n_ea_state(data: &AtomData, n: usize, l: usize) -> bool {
    data.is_one_valence()
        && data.atomic_number() > data.z_net
        && data.z_net >= 1
        && l <= 2
        && n == data.n_base(l)
}

/// Canonical EA state label matching `fugu_dcb::cc::driver::ea_label` (e.g. `"4S1/2"`, `"3D5/2"`).
pub(crate) fn ea_state_label(n: usize, l: usize, j: f64) -> String {
    format!("{}{}{}/2", n, l_letter(l), (2.0 * j).round() as usize)
}

/// Load or compute the cached four-component `EA-EOM-CCSD` report for `data`.
pub(crate) fn ea_report_cached(data: &AtomData, cache_dir: Option<&Path>) -> Result<CcReport> {
    compute_cc_properties_cached(&ea_properties_config(data), cache_dir)
}

/// Resolve the correlated four-component `EA-EOM-CCSD` Landé `g_J` factor for a low-lying
/// one-valence state `(n, l, j)`.
///
/// Prefers the core-response-relaxed value `g_j_relaxed` (`[EaEomCcsd, EaCcsdResponse]`) and
/// returns `Ok(None)` for Rydberg states, bare hydrogenic ions, `J <= 0`, or states absent from
/// the report so callers can honestly fall back to `Method::AngularAlgebra`.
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
    let report = ea_report_cached(data, cache_dir)?;
    let label = ea_state_label(n, l, j);
    let Some(state) = report.states.iter().find(|s| s.label == label) else {
        return Ok(None);
    };
    if let Some(gj) = state.g_j_relaxed.filter(|v| v.is_finite() && *v > 0.0) {
        let mut methods = state.methods.clone();
        if let Some(fm) = state.field_methods.get("g_j_relaxed") {
            Method::extend(&mut methods, fm.iter().copied());
        } else {
            Method::extend(&mut methods, [Method::EaCcsdResponse]);
        }
        return Ok(Some((gj, methods)));
    }
    if let Some(gj) = state.g_j.filter(|v| v.is_finite() && *v > 0.0) {
        return Ok(Some((gj, state.methods.clone())));
    }
    Ok(None)
}
