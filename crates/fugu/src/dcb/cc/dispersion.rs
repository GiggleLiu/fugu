//! Casimir–Polder dispersion of two spherical CCSD ground states.

use std::path::Path;

use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};

use super::{driver::closed_shell_reference, CcConfig, EeResponse};
use crate::dcb::sigma_inf::{casimir_polder_grid, casimir_polder_integral};
use crate::par::*;

impl CcConfig {
    /// Basis preset for ground-state dispersion.
    pub fn for_ground_dispersion(z: u32, mass_number: Option<u32>, ion_charge: u32) -> Self {
        Self { z, mass_number, ion_charge, l_max: 4, n_fno: 12, ..Self::default() }
    }
}

/// Coarse and nominal Casimir–Polder node counts. The rational map makes the
/// integrand smooth: on an Sr-like three-oscillator model 16 nodes are already
/// accurate to 1e-9 and 24 to 1e-13, so their difference bounds the error.
const NODE_COUNTS: [usize; 2] = [16, 24];

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct CcGroundPolarizabilities {
    pub ground_alpha0_eom_au: f64,
    pub ground_alpha0_ccsd_au: f64,
}

impl CcGroundPolarizabilities {
    pub(super) fn from_response(response: &EeResponse<'_>) -> Result<Self> {
        let alpha = response.polarizabilities()?;
        Ok(Self { ground_alpha0_eom_au: alpha.eom, ground_alpha0_ccsd_au: alpha.ccsd })
    }
}

/// Stationary CCSD α(iξ) on one Casimir–Polder quadrature grid.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CcImagPolCurve {
    pub xi_nodes: Vec<f64>,
    pub weights_jac: Vec<f64>,
    pub alpha_imag_au: Vec<f64>,
}

/// The static response and the curves at coarse and nominal resolution.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CcImagPolCurves {
    pub ground: CcGroundPolarizabilities,
    pub quadratures: [CcImagPolCurve; 2],
}

/// CCSD ground-state dispersion in E_h a₀⁶.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct CcDispersion {
    pub atom1: CcGroundPolarizabilities,
    pub atom2: CcGroundPolarizabilities,
    pub c6_au: f64,
    pub n_quad: usize,
    pub c6_coarse_au: f64,
    /// Difference between the nominal and coarse quadratures.
    pub quadrature_spread_au: f64,
}

/// Compute and optionally cache the imaginary-frequency curves of a closed-shell CC reference.
pub fn compute_cc_imag_curves(cfg: &CcConfig, cache_dir: Option<&Path>) -> Result<CcImagPolCurves> {
    let solve = || {
        let (cs, cc) = closed_shell_reference(cfg)?;
        let response = EeResponse::new(&cs, &cc)?.reuse_curvature_interaction();
        let ground = CcGroundPolarizabilities::from_response(&response)?;
        let curve = |n| -> Result<CcImagPolCurve> {
            let (xi_nodes, weights_jac) = casimir_polder_grid(n);
            let alpha_imag_au = xi_nodes
                .par_iter()
                .map(|&xi| {
                    response
                        .imaginary_polarizabilities(xi)
                        .map(|alpha| alpha.ccsd)
                        .with_context(|| format!("CCSD response at ξ={xi} Ha"))
                })
                .collect::<Result<Vec<_>>>()?;
            Ok(CcImagPolCurve { xi_nodes, weights_jac, alpha_imag_au })
        };
        let [coarse, nominal] = NODE_COUNTS;
        Ok(CcImagPolCurves { ground, quadratures: [curve(coarse)?, curve(nominal)?] })
    };

    let Some(dir) = cache_dir else { return solve() };
    let inputs = serde_json::to_vec(&(env!("CARGO_PKG_VERSION"), cfg, NODE_COUNTS))?;
    let hash = crate::disk_cache::fnv1a(&inputs);
    let path = dir.join(format!("cc_imag_pol_v2_z{}_{hash:016x}.json", cfg.z));
    let decode_cache = |bytes: &[u8]| {
        let mut curves: CcImagPolCurves = serde_json::from_slice(bytes).ok()?;
        for (curve, n) in curves.quadratures.iter_mut().zip(NODE_COUNTS) {
            if curve.alpha_imag_au.len() != n {
                return None;
            }
            // Use the exact same grid when combining cached and freshly computed curves.
            (curve.xi_nodes, curve.weights_jac) = casimir_polder_grid(n);
        }
        Some(curves)
    };
    if let Ok(bytes) = std::fs::read(&path) {
        if let Some(curves) = decode_cache(&bytes) {
            return Ok(curves);
        }
    }
    let curves = solve()?;
    if let Ok(bytes) = serde_json::to_vec(&curves) {
        if let Some(cached) = decode_cache(&bytes) {
            let _ = crate::disk_cache::write_atomic(&path, dir, &bytes);
            return Ok(cached);
        }
    }
    Ok(curves)
}

/// Integrate the stationary CCSD responses on matched imaginary-frequency grids.
pub fn cc_dispersion_from_curves(a: &CcImagPolCurves, b: &CcImagPolCurves) -> Result<CcDispersion> {
    let mut c6 = [0.0; 2];
    for ((out, a), b) in c6.iter_mut().zip(&a.quadratures).zip(&b.quadratures) {
        ensure!(
            a.xi_nodes == b.xi_nodes
                && a.weights_jac == b.weights_jac
                && a.weights_jac.len() == a.xi_nodes.len()
                && a.alpha_imag_au.len() == a.xi_nodes.len()
                && b.alpha_imag_au.len() == b.xi_nodes.len(),
            "CCSD dispersion requires matching quadrature grids and complete curves"
        );
        *out = casimir_polder_integral(&a.weights_jac, &a.alpha_imag_au, &b.alpha_imag_au);
    }
    let [coarse, nominal] = c6;
    Ok(CcDispersion {
        atom1: a.ground,
        atom2: b.ground,
        c6_au: nominal,
        n_quad: a.quadratures[1].xi_nodes.len(),
        c6_coarse_au: coarse,
        quadrature_spread_au: (nominal - coarse).abs(),
    })
}

#[cfg(test)]
#[path = "../../unit_tests/dcb/cc/dispersion.rs"]
mod tests;
