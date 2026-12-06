//! Polarizability, tune-out and alpha(lambda) rows for one-valence species.
//!
//! Primary values come from the calibrated Brueckner solver (`semi_empirical`), through the same
//! calls the `fugu pol` and `fugu tuneout` handlers make.

use fugu::uncertainty::{alkali_tuneout_unc, polarizability_unc};
use fugu::AlkaliAtom;

use super::cell::{Cell, Method};
use super::one_valence::{level_set, transition_pairs};
use super::refs::RefTable;

/// Laser wavelengths (nm) at which the ground-state polarizability is tabulated.
const LASER_NM: [u32; 5] = [532, 780, 813, 852, 1064];
/// A laser line within this distance (nm) of an E1 resonance is skipped.
const RESONANCE_EXCLUSION_NM: f64 = 2.0;

/// A wavelength worth marking on the alpha(lambda) plot.
#[derive(Debug, Clone, PartialEq)]
#[allow(dead_code)]
pub struct Marker {
    /// `"tune_out"` or `"magic"`.
    pub kind: &'static str,
    pub wavelength_nm: f64,
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct PolSection {
    pub cells: Vec<Cell>,
    /// `(wavelength_nm, alpha_scalar_au, sigma)` of the ground state.
    pub curve: Vec<(f64, f64, Option<f64>)>,
    pub markers: Vec<Marker>,
    /// `(quantity, reason)` for rows that were not computed.
    pub omitted: Vec<(String, String)>,
}

fn f_suffix(f: f64) -> String {
    if (f - f.round()).abs() < 1e-9 {
        format!("F{}", f.round() as i64)
    } else {
        format!("F{}/2", (2.0 * f).round() as i64)
    }
}

/// E1 resonance wavelengths (nm) from the ground and lowest P states.
fn resonances_nm(atom: &AlkaliAtom) -> Vec<f64> {
    let states = level_set(atom);
    transition_pairs(&states)
        .into_iter()
        .filter(|(lo, _, mp)| *mp == "e1" && lo.l <= 1)
        .map(|(lo, up, _)| 1.0e7 / (lo.eb_cm - up.eb_cm).abs())
        .filter(|w| w.is_finite())
        .collect()
}

#[allow(dead_code)]
pub fn one_valence_pol(atom: &AlkaliAtom, refs: &RefTable) -> PolSection {
    let species = atom.data.species.clone();
    let (n_s, n_p) = (atom.data.n_base(0), atom.data.n_base(1));
    let g = format!("{n_s}S1/2");
    let p = format!("{n_p}P3/2");
    let mut sec = PolSection {
        cells: Vec::new(),
        curve: Vec::new(),
        markers: Vec::new(),
        omitted: Vec::new(),
    };

    let mk = |key: String, value: f64, unc: Option<f64>, unit: &str, cmd: String, path: &str| {
        let reference = refs.get(&species, &key);
        Cell {
            key,
            value,
            unc,
            unit: unit.into(),
            method: Method::SemiEmpirical,
            cmd,
            json_path: path.into(),
            reference: None,
            bracket: false,
        }
        .with_reference(reference)
    };
    let pol_cmd =
        |state: &str, wl: u32| format!("fugu pol {species} {state} --wavelength {wl} --json");

    // Ground state: static plus laser wavelengths away from resonances.
    let res = resonances_nm(atom);
    let mut wavelengths: Vec<Option<u32>> = vec![None];
    for wl in LASER_NM {
        match res.iter().find(|r| (**r - wl as f64).abs() < RESONANCE_EXCLUSION_NM) {
            Some(r) => sec.omitted.push((
                format!("pol.{g}.alpha_scalar_au@{wl}"),
                format!("within {RESONANCE_EXCLUSION_NM} nm of the {r:.2} nm E1 resonance"),
            )),
            None => wavelengths.push(Some(wl)),
        }
    }
    for w in wavelengths {
        let wl = w.unwrap_or(0);
        let tag = w.map_or("static".to_string(), |v| v.to_string());
        let pol = atom.polarizability(n_s, 0, 0.5, None, wl as f64);
        if !pol.alpha_scalar_au.is_finite() {
            sec.omitted
                .push((format!("pol.{g}.alpha_scalar_au@{tag}"), "non-finite result".into()));
            continue;
        }
        let unc = polarizability_unc(n_s, &pol).alpha_scalar_au_unc;
        sec.cells.push(mk(
            format!("pol.{g}.alpha_scalar_au@{tag}"),
            pol.alpha_scalar_au,
            Some(unc),
            "a0^3",
            pol_cmd(&g, wl),
            "alpha_scalar_au",
        ));
        if pol.alpha_tensor_au.is_finite() && pol.alpha_tensor_au.abs() > 1e-9 {
            sec.cells.push(mk(
                format!("pol.{g}.alpha_tensor_au@{tag}"),
                pol.alpha_tensor_au,
                None,
                "a0^3",
                pol_cmd(&g, wl),
                "alpha_tensor_au",
            ));
        }
    }

    // Lowest P3/2, static only.
    let pp = atom.polarizability(n_p, 1, 1.5, None, 0.0);
    if pp.alpha_scalar_au.is_finite() {
        let unc = polarizability_unc(n_p, &pp).alpha_scalar_au_unc;
        sec.cells.push(mk(
            format!("pol.{p}.alpha_scalar_au@static"),
            pp.alpha_scalar_au,
            Some(unc),
            "a0^3",
            pol_cmd(&p, 0),
            "alpha_scalar_au",
        ));
        if pp.alpha_tensor_au.is_finite() && pp.alpha_tensor_au.abs() > 1e-9 {
            sec.cells.push(mk(
                format!("pol.{p}.alpha_tensor_au@static"),
                pp.alpha_tensor_au,
                None,
                "a0^3",
                pol_cmd(&p, 0),
                "alpha_tensor_au",
            ));
        }
    } else {
        sec.omitted.push((format!("pol.{p}.alpha_scalar_au@static"), "non-finite result".into()));
    }

    // Tune-out: hyperfine-unresolved, then one per ground hyperfine level.
    let i_nuc = atom.data.nuclear_spin_i.value;
    let has_hfs = i_nuc > 0.0 && atom.data.ground_hfs_ghz.as_ref().is_some_and(|h| h.value > 0.0);
    let mut fs: Vec<Option<f64>> = vec![None];
    if has_hfs {
        fs.extend([i_nuc - 0.5, i_nuc + 0.5].map(Some));
    }
    for f in fs {
        let (suffix, cmd) = match f {
            None => (String::new(), format!("fugu tuneout {species} --json")),
            Some(fv) => (
                format!("_{}", f_suffix(fv)),
                format!("fugu tuneout {species} --state {g}_{} --json", f_suffix(fv)),
            ),
        };
        let key = format!("tuneout.{g}{suffix}.wavelength_nm");
        match atom.find_tune_out_nm(f) {
            Ok(r) if r.wavelength_nm.is_finite() => {
                let unc = alkali_tuneout_unc(&atom.data, &r).wavelength_nm_unc;
                sec.markers.push(Marker { kind: "tune_out", wavelength_nm: r.wavelength_nm });
                sec.cells.push(mk(key, r.wavelength_nm, Some(unc), "nm", cmd, "wavelength_nm"));
            }
            Ok(_) => sec.omitted.push((key, "non-finite tune-out wavelength".into())),
            Err(e) => sec.omitted.push((key, format!("no tune-out found: {e}"))),
        }
    }

    // alpha(lambda) curve on the grid used by the legacy catalog export.
    for wl in (500..=1600).step_by(100) {
        let pol = atom.polarizability(n_s, 0, 0.5, None, wl as f64);
        if pol.alpha_scalar_au.is_finite() && pol.alpha_scalar_au.abs() < 2.0e4 {
            let unc = polarizability_unc(n_s, &pol).alpha_scalar_au_unc;
            sec.curve.push((wl as f64, pol.alpha_scalar_au, Some(unc)));
        }
    }
    sec
}

#[cfg(test)]
mod tests {
    use super::*;
    use fugu::core_df::default_cache_dir;
    use std::path::Path;
    use std::sync::OnceLock;

    fn build(species: &str) -> PolSection {
        let data = fugu::load_atom(species).unwrap();
        let cache = default_cache_dir();
        let atom = AlkaliAtom::new_with_cache(data, cache.as_deref()).unwrap();
        let refs = RefTable::load(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../atoms/refs/catalog_refs.json")
                .as_path(),
        )
        .unwrap();
        one_valence_pol(&atom, &refs)
    }

    fn rb() -> &'static PolSection {
        static F: OnceLock<PolSection> = OnceLock::new();
        F.get_or_init(|| build("87Rb"))
    }

    fn ca() -> &'static PolSection {
        static F: OnceLock<PolSection> = OnceLock::new();
        F.get_or_init(|| build("40Ca+"))
    }

    fn cell<'a>(s: &'a PolSection, key: &str) -> &'a Cell {
        s.cells.iter().find(|c| c.key == key).unwrap_or_else(|| panic!("no cell {key}"))
    }

    #[test]
    fn rb_static_alpha_has_gregoire_reference() {
        let c = cell(rb(), "pol.5S1/2.alpha_scalar_au@static");
        assert!((c.value - 319.7).abs() < 2.0, "{}", c.value);
        assert!(c.reference.as_ref().unwrap().citation.contains("Gregoire"));
        assert_eq!(c.method, Method::SemiEmpirical);
        assert!(c.unc.is_some());
        assert_eq!(c.cmd, "fugu pol 87Rb 5S1/2 --wavelength 0 --json");
        assert_eq!(c.json_path, "alpha_scalar_au");
    }

    #[test]
    fn rb_tuneout_cells_and_markers() {
        let c = cell(rb(), "tuneout.5S1/2_F2.wavelength_nm");
        assert!((c.value - 790.03).abs() < 0.05, "{}", c.value);
        assert!(c.reference.is_some());
        assert!(c.cmd.contains("fugu tuneout 87Rb --state 5S1/2_F2"));
        assert!(cell(rb(), "tuneout.5S1/2_F1.wavelength_nm").reference.is_some());
        assert!(rb()
            .markers
            .iter()
            .any(|m| m.kind == "tune_out" && (m.wavelength_nm - 790.03).abs() < 0.05));
    }

    #[test]
    fn resonant_lasers_are_omitted_with_reason() {
        let s = rb();
        {
            let wl = 780;
            let key = format!("pol.5S1/2.alpha_scalar_au@{wl}");
            assert!(s.cells.iter().all(|c| c.key != key), "{key}");
            assert!(s.omitted.iter().any(|(q, r)| *q == key && r.contains("resonance")));
        }
        assert!(s.cells.iter().any(|c| c.key == "pol.5S1/2.alpha_scalar_au@1064"));
        // 852 nm is the Cs D2 line, not a Rb resonance.
        assert!(s.cells.iter().any(|c| c.key == "pol.5S1/2.alpha_scalar_au@852"));
    }

    #[test]
    fn rb_curve_matches_legacy_grid() {
        let s = rb();
        assert!(s.curve.iter().any(|(w, _, _)| *w == 500.0));
        assert!(s
            .curve
            .iter()
            .all(|(w, a, u)| (500.0..=1600.0).contains(w) && a.abs() < 2.0e4 && u.is_some()));
    }

    #[test]
    fn ca_ion_ground_has_no_tensor_and_p32_does() {
        let s = ca();
        assert!(s.cells.iter().all(|c| !c.key.starts_with("pol.4S1/2.alpha_tensor")));
        assert!(s.cells.iter().any(|c| c.key == "pol.4P3/2.alpha_tensor_au@static"));
        assert!(s.cells.iter().any(|c| c.key == "pol.4S1/2.alpha_scalar_au@static"));
    }
}
