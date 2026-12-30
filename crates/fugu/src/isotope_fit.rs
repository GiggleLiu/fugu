//! Weighted King fits for isotope shifts of electronic levels.

use std::collections::{BTreeMap, BTreeSet};

use colmat::Mat;
use serde::{Deserialize, Serialize};

use crate::{linalg::thin_svd, nuclear_data::NuclearData};

mod catalog;
pub use catalog::IsotopeShiftData;

/// A signed shift, frequency at `iso_b` minus frequency at `iso_a`.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct ShiftRow {
    pub id: String,
    #[serde(default)]
    pub species: String,
    pub lower: String,
    pub upper: String,
    pub iso_a: u32,
    pub iso_b: u32,
    pub mhz: f64,
    pub sigma_mhz: f64,
}

#[derive(Debug, Serialize)]
pub struct LevelConstants {
    pub k_mhz_u: f64,
    pub f_mhz_per_fm2: f64,
    /// Second-order nuclear field-shift factor (rank-2 King-plot term), when selected.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub g2_mhz: Option<f64>,
    /// Null if only a linear combination of the constants is identified.
    pub sigma_k_mhz_u: Option<f64>,
    pub sigma_f_mhz_per_fm2: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sigma_g2_mhz: Option<f64>,
}

fn is_false(value: &bool) -> bool {
    !*value
}

#[derive(Debug, Serialize)]
pub struct IsotopeFit {
    pub reference: u32,
    pub grounds: BTreeMap<String, String>,
    pub levels: BTreeMap<String, BTreeMap<String, LevelConstants>>,
    pub lambda: BTreeMap<u32, f64>,
    pub sigma_lambda: BTreeMap<u32, f64>,
    /// Unit-norm second nuclear factor orthogonal to `{1, 1/m, lambda}` across observed isotopes.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub eta: BTreeMap<u32, f64>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub nonlinear: bool,
    pub chi2: f64,
    pub chi2_shifts: f64,
    pub dof: usize,
    pub rows_used: Vec<String>,
    pub disconnected_levels: BTreeMap<String, Vec<String>>,
    pub information_only: bool,
    #[serde(skip)]
    model: Model,
    #[serde(skip)]
    params: Vec<f64>,
    #[serde(skip)]
    covariance: Svd,
    #[serde(skip)]
    training_groups: BTreeSet<Group<String>>,
}

#[derive(Debug)]
struct Model {
    mass: BTreeMap<u32, f64>,
    nuclei: BTreeMap<u32, usize>,
    eta: BTreeMap<u32, usize>,
    electronic: BTreeMap<String, BTreeMap<String, Option<usize>>>,
    component: BTreeMap<String, BTreeMap<String, usize>>,
    mass_scale: f64,
    radius_center: f64,
    radius_scale: f64,
    nonlinear: bool,
}

#[derive(Clone, Copy)]
struct Contrast {
    lower: Option<usize>,
    upper: Option<usize>,
    a: usize,
    b: usize,
    eta_a: Option<usize>,
    eta_b: Option<usize>,
    mass_diff: f64,
}

impl Contrast {
    fn evaluate(self, params: &[f64], jacobian: &mut [f64]) -> f64 {
        let radius_diff = params[self.b] - params[self.a];
        let eta_pair = self.eta_a.zip(self.eta_b);
        let eta_diff = eta_pair.map_or(0.0, |(a, b)| params[b] - params[a]);
        let mut shift = 0.0;
        let mut field = 0.0;
        let mut nonlinear_field = 0.0;
        for (level, sign) in [(self.lower, -1.0), (self.upper, 1.0)] {
            if let Some(i) = level {
                shift += sign * (params[i] * self.mass_diff + params[i + 1] * radius_diff);
                field += sign * params[i + 1];
                jacobian[i] += sign * self.mass_diff;
                jacobian[i + 1] += sign * radius_diff;
                if eta_pair.is_some() {
                    shift += sign * params[i + 2] * eta_diff;
                    nonlinear_field += sign * params[i + 2];
                    jacobian[i + 2] += sign * eta_diff;
                }
            }
        }
        jacobian[self.a] -= field;
        jacobian[self.b] += field;
        if let Some((a, b)) = eta_pair {
            jacobian[a] -= nonlinear_field;
            jacobian[b] += nonlinear_field;
        }
        shift
    }
}

impl Model {
    fn contrast(&self, species: &str, lower: &str, upper: &str, a: u32, b: u32) -> Contrast {
        let levels = &self.electronic[species];
        Contrast {
            lower: levels[lower],
            upper: levels[upper],
            a: self.nuclei[&a],
            b: self.nuclei[&b],
            eta_a: self.eta.get(&a).copied(),
            eta_b: self.eta.get(&b).copied(),
            mass_diff: self.mass[&b] - self.mass[&a],
        }
    }
}

/// Parse an isolated-core Rydberg label like `"Sr+ core 5s1/2 nl"` into `("Sr+", "5S1/2")`.
pub(crate) fn parse_isolated_core_label(label: &str) -> Option<(&str, String)> {
    let (ion, rest) = label.split_once(" core ")?;
    if !ion.ends_with('+') {
        return None;
    }
    let sym = &ion[..ion.len() - 1];
    let mut sym_chars = sym.chars();
    if !sym_chars.next().is_some_and(|c| c.is_ascii_uppercase())
        || !sym_chars.all(|c| c.is_ascii_lowercase())
    {
        return None;
    }
    let term = rest.strip_suffix(" nl")?;
    let (num, denom) = term.split_once('/')?;
    if denom != "2" {
        return None;
    }
    let l_pos = num.find(|c: char| c.is_ascii_alphabetic())?;
    let n = &num[..l_pos];
    if n.is_empty() || !n.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let l_char = num.as_bytes()[l_pos] as char;
    if !"spdfghik".contains(l_char.to_ascii_lowercase()) {
        return None;
    }
    let two_j = &num[l_pos + 1..];
    if two_j.is_empty() || !two_j.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    Some((ion, format!("{n}{}{two_j}/2", l_char.to_ascii_uppercase())))
}

type Group<L> = (L, L, L, u32, u32);

fn group<'a>(species: &'a str, lower: &'a str, upper: &'a str, a: u32, b: u32) -> Group<&'a str> {
    (species, lower.min(upper), lower.max(upper), a.min(b), a.max(b))
}

impl ShiftRow {
    fn group(&self) -> Group<&str> {
        group(&self.species, &self.lower, &self.upper, self.iso_a, self.iso_b)
    }
}

impl IsotopeFit {
    /// Predict a transition shift and its local, propagated standard uncertainty.
    pub fn shift_mhz(
        &self,
        species: &str,
        lower: &str,
        upper: &str,
        a: u32,
        b: u32,
    ) -> Result<(f64, f64), String> {
        let resolved_core = parse_isolated_core_label(lower).zip(parse_isolated_core_label(upper));
        let (eff_species, eff_lower, eff_upper) = if self
            .model
            .component
            .get(species)
            .is_some_and(|c| c.contains_key(lower) && c.contains_key(upper))
        {
            (species, lower, upper)
        } else if let Some(((ion_l, lvl_l), (ion_u, lvl_u))) = &resolved_core {
            if ion_l == ion_u && self.model.component.contains_key(*ion_l) {
                (*ion_l, lvl_l.as_str(), lvl_u.as_str())
            } else {
                (species, lower, upper)
            }
        } else {
            (species, lower, upper)
        };
        let levels =
            self.levels.get(eff_species).ok_or_else(|| format!("no levels for {eff_species}"))?;
        let components = self
            .model
            .component
            .get(eff_species)
            .ok_or_else(|| format!("no levels for {eff_species}"))?;
        match (components.get(eff_lower), components.get(eff_upper)) {
            (Some(cl), Some(cu)) if cl == cu => {}
            _ => {
                let missing = [eff_lower, eff_upper]
                    .into_iter()
                    .find(|level| !levels.contains_key(*level))
                    .unwrap_or(eff_lower);
                return Err(format!(
                    "{eff_species} level {missing} is not connected to ground {} by retained transitions",
                    self.grounds[eff_species]
                ));
            }
        }
        for isotope in [a, b] {
            if !self.lambda.contains_key(&isotope) {
                return Err(format!("no determined radius for isotope {isotope}"));
            }
        }
        if a == b || eff_lower == eff_upper {
            return Ok((0.0, 0.0));
        }
        let requested = group(eff_species, eff_lower, eff_upper, a, b);
        if self.information_only
            && !self.training_groups.iter().any(|(s, l, u, aa, bb)| {
                (s.as_str(), l.as_str(), u.as_str(), *aa, *bb) == requested
            })
        {
            return Err(
                "one isotope pair in the fit, so it can only reconstruct retained groups".into()
            );
        }

        let contrast = self.model.contrast(eff_species, eff_lower, eff_upper, a, b);
        let mut gradient = vec![0.0; self.params.len()];
        let value = contrast.evaluate(&self.params, &mut gradient);
        self.covariance.sigma(&gradient).map(|sigma| (value, sigma)).ok_or_else(|| {
            format!("retained rows do not determine the shift of {eff_lower} to {eff_upper} for isotopes {a} and {b}")
        })
    }
}

/// Fit rows for one nuclear charge, inferring the ground of each species.
pub fn fit_isotope_shifts(
    rows: &[ShiftRow],
    nuclear: &NuclearData,
    z: u32,
    holdout: &[String],
) -> Result<IsotopeFit, String> {
    fit_isotope_shifts_with_grounds(rows, nuclear, z, holdout, &BTreeMap::new())
}

/// Fit one species independently. Passing multiple charge states of one element
/// opts into shared nuclear parameters. Disconnected components constrain those
/// parameters, but only the ground component has level constants.
pub fn fit_isotope_shifts_with_grounds(
    rows: &[ShiftRow],
    nuclear: &NuclearData,
    z: u32,
    holdout: &[String],
    known_grounds: &BTreeMap<String, String>,
) -> Result<IsotopeFit, String> {
    let masses = nuclear.isotopes(z).map(|r| (r.a, r.mass_u.value)).collect();
    let priors =
        nuclear.isotopes(z).filter_map(|r| Some((r.a, r.squared_radius_prior()?))).collect();
    fit_with_inputs(rows, &masses, &priors, holdout, known_grounds)
}

fn fit_with_inputs(
    rows: &[ShiftRow],
    masses_u: &BTreeMap<u32, f64>,
    r2_prior_fm2: &BTreeMap<u32, (f64, f64)>,
    holdout: &[String],
    known_grounds: &BTreeMap<String, String>,
) -> Result<IsotopeFit, String> {
    if rows.is_empty() {
        return Err("no isotope-shift rows".into());
    }
    let mut by_id = BTreeMap::new();
    let mut by_species: BTreeMap<&str, Vec<&ShiftRow>> = BTreeMap::new();
    let mut observed = BTreeSet::new();
    for row in rows {
        if row.species.is_empty()
            || row.lower.is_empty()
            || row.upper.is_empty()
            || row.lower == row.upper
            || row.iso_a == row.iso_b
            || !row.mhz.is_finite()
            || !row.sigma_mhz.is_finite()
            || row.sigma_mhz <= 0.0
        {
            return Err(format!("invalid isotope-shift row {}", row.id));
        }
        if row.id.is_empty() || by_id.insert(row.id.as_str(), row.group()).is_some() {
            return Err(format!("empty or duplicate row id {:?}", row.id));
        }
        observed.extend([row.iso_a, row.iso_b]);
        by_species.entry(&row.species).or_default().push(row);
    }
    let withheld: BTreeSet<_> = holdout
        .iter()
        .map(|id| {
            by_id.get(id.as_str()).copied().ok_or_else(|| format!("unknown holdout row {id}"))
        })
        .collect::<Result<_, _>>()?;
    let train: Vec<_> = rows.iter().filter(|row| !withheld.contains(&row.group())).collect();
    if train.is_empty() {
        return Err("no isotope-shift rows remain in the fit".into());
    }

    let isotopes: BTreeSet<_> = observed
        .iter()
        .copied()
        .chain(r2_prior_fm2.keys().filter(|a| masses_u.contains_key(a)).copied())
        .collect();
    let mut mass = BTreeMap::new();
    for &a in &isotopes {
        let m = masses_u
            .get(&a)
            .copied()
            .filter(|m| m.is_finite() && *m > 0.0)
            .ok_or_else(|| format!("no valid mass for isotope {a}"))?;
        mass.insert(a, m.recip());
        if let Some(&(mean, sigma)) = r2_prior_fm2.get(&a) {
            if !mean.is_finite() || !sigma.is_finite() || sigma <= 0.0 {
                return Err(format!("invalid radius prior for isotope {a}"));
            }
        }
    }
    let reference = *observed.last().unwrap();
    let mass_zero = mass[&reference];
    let mass_scale = mass.values().map(|m| (m - mass_zero).abs()).fold(0.0, f64::max);
    if !mass_scale.is_finite() || mass_scale == 0.0 {
        return Err("isotope masses have no finite separation".into());
    }
    mass.values_mut().for_each(|m| *m = (*m - mass_zero) / mass_scale);
    let radius_priors = isotopes.iter().filter_map(|a| r2_prior_fm2.get(a));
    let radius_center = r2_prior_fm2
        .get(&reference)
        .or_else(|| radius_priors.clone().next())
        .map_or(0.0, |prior| prior.0);
    let radius_scale = radius_priors
        .map(|&(m, s)| (m - radius_center).abs().max(s))
        .reduce(f64::max)
        .unwrap_or(1.0);

    for species in known_grounds.keys() {
        by_species.entry(species).or_default();
    }
    let retained_pairs: BTreeSet<_> =
        train.iter().map(|row| (row.iso_a.min(row.iso_b), row.iso_a.max(row.iso_b))).collect();
    let information_only = retained_pairs.len() == 1;
    let train_observed: BTreeSet<_> = train.iter().flat_map(|row| [row.iso_a, row.iso_b]).collect();
    let distinct_transitions: BTreeSet<_> = train
        .iter()
        .map(|row| {
            (
                row.species.as_str(),
                row.lower.as_str().min(row.upper.as_str()),
                row.lower.as_str().max(row.upper.as_str()),
            )
        })
        .collect();

    let linear = build_and_fit(
        &by_species,
        &train,
        &withheld,
        known_grounds,
        &isotopes,
        &train_observed,
        &mass,
        mass_scale,
        r2_prior_fm2,
        radius_center,
        radius_scale,
        information_only,
        false,
        None,
    )?;

    // Attempt the rank-2 nonlinear field-shift term (G_2 * eta_A) uniformly when:
    //  - there are >= 5 observed isotopes so {1, 1/m, lambda, eta} cannot saturate R^{N_obs},
    //  - there are >= 3 distinct transitions,
    //  - the linear fit is over-dispersed (chi2 > dof),
    //  - and BIC strictly prefers rank-2 over rank-1.
    let chosen = if !information_only
        && train_observed.len() >= 5
        && distinct_transitions.len() >= 3
        && linear.chi2 > linear.dof as f64
    {
        let obs_vec: Vec<u32> = train_observed.iter().copied().collect();
        let lam_seed: Vec<f64> =
            obs_vec.iter().map(|a| linear.params[linear.model.nuclei[a]]).collect();
        let seeds = [
            lam_seed.iter().map(|x| x * x).collect::<Vec<_>>(),
            obs_vec.iter().map(|a| if a % 2 == 0 { -1.0 } else { 1.0 }).collect::<Vec<_>>(),
        ];
        let mut best: Option<SolvedFit> = None;
        for seed in seeds {
            if let Ok(candidate) = build_and_fit(
                &by_species,
                &train,
                &withheld,
                known_grounds,
                &isotopes,
                &train_observed,
                &mass,
                mass_scale,
                r2_prior_fm2,
                radius_center,
                radius_scale,
                false,
                true,
                Some((&linear, &seed)),
            ) {
                if candidate.dof >= 1
                    && candidate.dof < linear.dof
                    && best.as_ref().is_none_or(|b| candidate.chi2 < b.chi2)
                {
                    best = Some(candidate);
                }
            }
        }
        match best {
            Some(nl) => {
                let delta_chi2 = linear.chi2 - nl.chi2;
                let delta_dof = (linear.dof - nl.dof) as f64;
                let n_data = nl.n_residuals as f64;
                if delta_chi2 > delta_dof * n_data.ln() {
                    nl
                } else {
                    linear
                }
            }
            None => linear,
        }
    } else {
        linear
    };

    let SolvedFit {
        grounds,
        ground_levels,
        disconnected_levels,
        model,
        params,
        residual,
        covariance,
        chi2,
        dof,
        ..
    } = chosen;

    let mut lambda = BTreeMap::new();
    let mut sigma_lambda = BTreeMap::new();
    let mut gradient = vec![0.0; params.len()];
    for (&a, &i) in &model.nuclei {
        gradient[i] = model.radius_scale;
        let sigma = covariance.sigma(&gradient).ok_or_else(|| {
            if r2_prior_fm2.contains_key(&a) {
                format!("ill-conditioned isotope fit for lambda of isotope {a} despite a radius prior")
            } else {
                format!("retained data do not determine lambda for isotope {a}, which has no radius prior")
            }
        })?;
        gradient[i] = 0.0;
        lambda.insert(a, model.radius_center + model.radius_scale * params[i]);
        sigma_lambda.insert(a, sigma);
    }
    let eta: BTreeMap<u32, f64> = if model.nonlinear {
        model.eta.iter().map(|(&a, &i)| (a, params[i])).collect()
    } else {
        BTreeMap::new()
    };
    let mut levels = BTreeMap::new();
    for (species, ground_levels) in ground_levels {
        let mut constants_by_level = BTreeMap::new();
        for level in ground_levels {
            let mut constants = LevelConstants {
                k_mhz_u: 0.0,
                f_mhz_per_fm2: 0.0,
                g2_mhz: model.nonlinear.then_some(0.0),
                sigma_k_mhz_u: Some(0.0),
                sigma_f_mhz_per_fm2: Some(0.0),
                sigma_g2_mhz: model.nonlinear.then_some(0.0),
            };
            if let Some(i) = model.electronic[&species][level] {
                constants.k_mhz_u = params[i] / model.mass_scale;
                constants.f_mhz_per_fm2 = params[i + 1] / model.radius_scale;
                gradient[i] = model.mass_scale.recip();
                constants.sigma_k_mhz_u = covariance.sigma(&gradient);
                gradient[i] = 0.0;
                gradient[i + 1] = model.radius_scale.recip();
                constants.sigma_f_mhz_per_fm2 = covariance.sigma(&gradient);
                gradient[i + 1] = 0.0;
                if model.nonlinear {
                    constants.g2_mhz = Some(params[i + 2]);
                    gradient[i + 2] = 1.0;
                    constants.sigma_g2_mhz = covariance.sigma(&gradient);
                    gradient[i + 2] = 0.0;
                }
            }
            constants_by_level.insert(level.to_owned(), constants);
        }
        levels.insert(species, constants_by_level);
    }
    let training_groups = train
        .iter()
        .map(|row| {
            let (species, l, u, a, b) = row.group();
            (species.to_owned(), l.to_owned(), u.to_owned(), a, b)
        })
        .collect();
    let nonlinear = model.nonlinear;
    Ok(IsotopeFit {
        reference,
        grounds,
        levels,
        lambda,
        sigma_lambda,
        eta,
        nonlinear,
        chi2,
        chi2_shifts: sum_squares(&residual[..train.len()]),
        dof,
        rows_used: train.iter().map(|row| row.id.clone()).collect(),
        disconnected_levels,
        information_only,
        model,
        params,
        covariance,
        training_groups,
    })
}

struct SolvedFit<'a> {
    grounds: BTreeMap<String, String>,
    ground_levels: BTreeMap<String, BTreeSet<&'a str>>,
    disconnected_levels: BTreeMap<String, Vec<String>>,
    model: Model,
    params: Vec<f64>,
    residual: Vec<f64>,
    covariance: Svd,
    chi2: f64,
    dof: usize,
    n_residuals: usize,
}

#[allow(clippy::too_many_arguments)]
fn build_and_fit<'a>(
    by_species: &BTreeMap<&'a str, Vec<&'a ShiftRow>>,
    train: &[&'a ShiftRow],
    withheld: &BTreeSet<Group<&str>>,
    known_grounds: &'a BTreeMap<String, String>,
    isotopes: &BTreeSet<u32>,
    train_observed: &BTreeSet<u32>,
    mass: &BTreeMap<u32, f64>,
    mass_scale: f64,
    r2_prior_fm2: &BTreeMap<u32, (f64, f64)>,
    radius_center: f64,
    radius_scale: f64,
    information_only: bool,
    nonlinear: bool,
    warm_start: Option<(&SolvedFit<'a>, &[f64])>,
) -> Result<SolvedFit<'a>, String> {
    let stride = if nonlinear { 3 } else { 2 };
    let mut grounds = BTreeMap::new();
    let mut ground_levels = BTreeMap::new();
    let mut electronic = BTreeMap::new();
    let mut component = BTreeMap::new();
    let mut n_electronic = 0;
    let mut disconnected_levels = BTreeMap::new();
    for (&species, rows) in by_species {
        let ground = known_grounds.get(species).map_or_else(|| infer_ground(rows), String::as_str);
        if ground.is_empty() {
            return Err(format!("empty ground label for {species}"));
        }
        let retained = graph(rows.iter().copied().filter(|row| !withheld.contains(&row.group())));
        let connected_to_ground = connected(&retained, ground);
        let mut levels = BTreeMap::new();
        let mut components = BTreeMap::new();
        let mut comp_id = 0_usize;
        for anchor in std::iter::once(ground).chain(retained.keys().copied()) {
            if levels.contains_key(anchor) {
                continue;
            }
            for level in connected(&retained, anchor) {
                let index = (level != anchor).then(|| {
                    let index = n_electronic;
                    n_electronic += stride;
                    index
                });
                levels.insert(level.to_owned(), index);
                components.insert(level.to_owned(), comp_id);
            }
            comp_id += 1;
        }
        let disconnected = rows
            .iter()
            .flat_map(|row| [row.lower.as_str(), row.upper.as_str()])
            .filter(|level| !connected_to_ground.contains(level))
            .map(str::to_owned)
            .collect::<BTreeSet<_>>();
        disconnected_levels.insert(species.to_owned(), disconnected.into_iter().collect());
        grounds.insert(species.to_owned(), ground.to_owned());
        ground_levels.insert(species.to_owned(), connected_to_ground);
        electronic.insert(species.to_owned(), levels);
        component.insert(species.to_owned(), components);
    }
    let nuclei: BTreeMap<_, _> =
        isotopes.iter().enumerate().map(|(i, &a)| (a, n_electronic + i)).collect();
    let eta: BTreeMap<_, _> = if nonlinear {
        train_observed
            .iter()
            .enumerate()
            .map(|(i, &a)| (a, n_electronic + isotopes.len() + i))
            .collect()
    } else {
        BTreeMap::new()
    };
    let model = Model {
        mass: mass.clone(),
        nuclei,
        eta,
        electronic,
        component,
        mass_scale,
        radius_center,
        radius_scale,
        nonlinear,
    };
    let contrasts: Vec<_> = train
        .iter()
        .map(|r| {
            let contrast = model.contrast(&r.species, &r.lower, &r.upper, r.iso_a, r.iso_b);
            (contrast, r.mhz, r.sigma_mhz.recip())
        })
        .collect();
    let priors: Vec<_> = model
        .nuclei
        .iter()
        .filter_map(|(a, &i)| {
            r2_prior_fm2
                .get(a)
                .map(|&(m, s)| (i, (m - radius_center) / radius_scale, radius_scale / s))
        })
        .collect();
    let mut params = vec![0.0; n_electronic + isotopes.len() + model.eta.len()];
    for &(i, mean, _) in &priors {
        params[i] = mean;
    }
    let obs_mass: Vec<f64> =
        if nonlinear { train_observed.iter().map(|a| mass[a]).collect() } else { Vec::new() };
    let obs_lam_idx: Vec<usize> = if nonlinear {
        train_observed.iter().map(|a| model.nuclei[a]).collect()
    } else {
        Vec::new()
    };
    let obs_eta_idx: Vec<usize> =
        if nonlinear { train_observed.iter().map(|a| model.eta[a]).collect() } else { Vec::new() };
    if let Some((lin, eta_seed)) = warm_start {
        for (&a, &i) in &model.nuclei {
            params[i] = lin.params[lin.model.nuclei[&a]];
        }
        let lam_vec: Vec<f64> = obs_lam_idx.iter().map(|&i| params[i]).collect();
        let unit = orthogonalize_eta(eta_seed, &obs_mass, &lam_vec)
            .ok_or("nonlinear seed is collinear with linear nuclear factors")?;
        for (&i, &v) in obs_eta_idx.iter().zip(&unit) {
            params[i] = v;
        }
    }
    let problem = Problem {
        contrasts,
        priors,
        n_electronic,
        information_only,
        nonlinear,
        obs_mass,
        obs_lam_idx,
        obs_eta_idx,
    };
    let (params, residual, covariance) = problem.fit(params)?;
    let chi2 = sum_squares(&residual);
    let n_residuals = residual.len();
    let dof = n_residuals.saturating_sub(covariance.s.len());
    Ok(SolvedFit {
        grounds,
        ground_levels,
        disconnected_levels,
        model,
        params,
        residual,
        covariance,
        chi2,
        dof,
        n_residuals,
    })
}

fn orthogonalize_eta(raw: &[f64], mass: &[f64], lam: &[f64]) -> Option<Vec<f64>> {
    let n = raw.len();
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(3);
    let ones = vec![1.0; n];
    for candidate in [ones.as_slice(), mass, lam] {
        let mut v = candidate.to_vec();
        for _ in 0..2 {
            for b in &basis {
                let dot: f64 = v.iter().zip(b).map(|(x, y)| x * y).sum();
                for (x, y) in v.iter_mut().zip(b) {
                    *x -= dot * y;
                }
            }
        }
        let norm = sum_squares(&v).sqrt();
        if norm > 1e-12 {
            v.iter_mut().for_each(|x| *x /= norm);
            basis.push(v);
        }
    }
    let mut u = raw.to_vec();
    for _ in 0..2 {
        for b in &basis {
            let dot: f64 = u.iter().zip(b).map(|(x, y)| x * y).sum();
            for (x, y) in u.iter_mut().zip(b) {
                *x -= dot * y;
            }
        }
    }
    let norm = sum_squares(&u).sqrt();
    if norm <= 1e-12 || !norm.is_finite() {
        return None;
    }
    u.iter_mut().for_each(|x| *x /= norm);
    Some(u)
}

fn infer_ground<'a>(rows: &[&'a ShiftRow]) -> &'a str {
    let graph = graph(rows.iter().copied());
    let uppers: BTreeSet<_> = rows.iter().map(|row| row.upper.as_str()).collect();
    graph
        .keys()
        .copied()
        .max_by_key(|level| {
            (connected(&graph, level).len(), !uppers.contains(level), std::cmp::Reverse(*level))
        })
        .expect("each species without a named ground has input rows")
}

fn graph<'a>(rows: impl Iterator<Item = &'a ShiftRow>) -> BTreeMap<&'a str, Vec<&'a str>> {
    let mut graph: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for row in rows {
        graph.entry(&row.lower).or_default().push(&row.upper);
        graph.entry(&row.upper).or_default().push(&row.lower);
    }
    graph
}

fn connected<'a>(graph: &BTreeMap<&'a str, Vec<&'a str>>, start: &'a str) -> BTreeSet<&'a str> {
    let mut goal = BTreeSet::new();
    let mut pending = vec![start];
    while let Some(level) = pending.pop() {
        if goal.insert(level) {
            if let Some(neighbors) = graph.get(level) {
                pending.extend(neighbors);
            }
        }
    }
    goal
}

fn sum_squares(values: &[f64]) -> f64 {
    values.iter().map(|x| x * x).sum()
}

/// Thin SVD of a column-equilibrated Jacobian. Use its retained right
/// singular vectors both to propagate covariance and to test estimability.
#[derive(Debug)]
struct Svd {
    s: Vec<f64>,
    u: Mat<f64>,
    v: Mat<f64>,
    scale: Vec<f64>,
}

impl Svd {
    fn new(mut jac: Mat<f64>) -> Result<Self, String> {
        let scale: Vec<_> = (0..jac.ncols())
            .map(|j| {
                let norm = (0..jac.nrows()).map(|i| jac[(i, j)].powi(2)).sum::<f64>().sqrt();
                if norm > 0.0 {
                    norm.recip()
                } else {
                    1.0
                }
            })
            .collect();
        for (j, scale) in scale.iter().enumerate() {
            for i in 0..jac.nrows() {
                jac[(i, j)] *= scale;
            }
        }
        if (0..jac.ncols()).any(|j| (0..jac.nrows()).any(|i| !jac[(i, j)].is_finite())) {
            return Err("non-finite isotope fit Jacobian".into());
        }
        let (mut s, u, v) = thin_svd(&jac).ok_or("isotope fit SVD failed")?;
        // Use the floating-point resolution of the equilibrated matrix.
        // A fixed relative cutoff can erase the radius prior when the
        // transition measurements are much more precise.
        let cut = s[0] * f64::EPSILON * jac.nrows().max(jac.ncols()) as f64;
        s.truncate(s.iter().take_while(|&&s| s > cut).count());
        Ok(Self { s, u, v, scale })
    }

    fn residual_component(&self, residual: &[f64], k: usize) -> f64 {
        residual.iter().enumerate().map(|(i, r)| self.u[(i, k)] * r).sum()
    }

    fn solve(&self, residual: &[f64], damping: f64) -> Vec<f64> {
        let mut step = vec![0.0; self.scale.len()];
        for (k, &s) in self.s.iter().enumerate() {
            let rhs = self.residual_component(residual, k);
            let factor = rhs * s / (s * s + damping);
            for (i, x) in step.iter_mut().enumerate() {
                *x += factor * self.v[(i, k)] * self.scale[i];
            }
        }
        step
    }

    fn sigma(&self, gradient: &[f64]) -> Option<f64> {
        let scaled: Vec<_> = gradient.iter().zip(&self.scale).map(|(g, s)| g * s).collect();
        let mut outside = scaled.clone();
        let mut variance = 0.0;
        for (k, &s) in self.s.iter().enumerate() {
            let inside = scaled.iter().enumerate().map(|(i, g)| self.v[(i, k)] * g).sum::<f64>();
            for (i, g) in outside.iter_mut().enumerate() {
                *g -= inside * self.v[(i, k)];
            }
            variance += (inside / s).powi(2);
        }
        (sum_squares(&outside) <= 1e-14 * sum_squares(&scaled) && variance.is_finite())
            .then(|| variance.sqrt())
    }
}

struct Problem {
    contrasts: Vec<(Contrast, f64, f64)>,
    priors: Vec<(usize, f64, f64)>,
    n_electronic: usize,
    information_only: bool,
    nonlinear: bool,
    obs_mass: Vec<f64>,
    obs_lam_idx: Vec<usize>,
    obs_eta_idx: Vec<usize>,
}

impl Problem {
    fn evaluate(&self, params: &[f64], jac: &mut Mat<f64>) -> Vec<f64> {
        let mut grad = vec![0.0; params.len()];
        let mut residual = Vec::with_capacity(jac.nrows());
        for (i, &(contrast, y, weight)) in self.contrasts.iter().enumerate() {
            grad.fill(0.0);
            residual.push((y - contrast.evaluate(params, &mut grad)) * weight);
            for j in 0..jac.ncols() {
                jac[(i, j)] = weight * grad[j];
            }
        }
        for &(i, mean, weight) in &self.priors {
            if i < jac.ncols() {
                jac[(residual.len(), i)] = weight;
            }
            residual.push((mean - params[i]) * weight);
        }
        residual
    }

    fn project_eta(&self, params: &mut [f64]) {
        if !self.nonlinear {
            return;
        }
        let lam: Vec<f64> = self.obs_lam_idx.iter().map(|&i| params[i]).collect();
        let raw: Vec<f64> = self.obs_eta_idx.iter().map(|&i| params[i]).collect();
        if let Some(unit) = orthogonalize_eta(&raw, &self.obs_mass, &lam) {
            for (&i, &v) in self.obs_eta_idx.iter().zip(&unit) {
                params[i] = v;
            }
        }
    }

    fn profile(&self, params: &mut [f64]) -> Result<(), String> {
        let ne = self.n_electronic;
        params[..ne].fill(0.0);
        let mut jac = Mat::zeros(self.contrasts.len() + self.priors.len(), ne);
        let residual = self.evaluate(params, &mut jac);
        if self.information_only {
            for j in (1..ne).step_by(2) {
                for i in 0..jac.nrows() {
                    jac[(i, j)] = 0.0;
                }
            }
        }
        params[..ne].copy_from_slice(&Svd::new(jac)?.solve(&residual, 0.0));
        Ok(())
    }

    fn fit(&self, mut params: Vec<f64>) -> Result<(Vec<f64>, Vec<f64>, Svd), String> {
        let mut jac = Mat::zeros(self.contrasts.len() + self.priors.len(), params.len());
        self.profile(&mut params)?;
        let mut residual = self.evaluate(&params, &mut jac);
        let mut objective = sum_squares(&residual);
        if !objective.is_finite() {
            return Err("non-finite isotope fit objective".into());
        }
        let mut svd = Svd::new(jac.clone())?;
        if self.information_only {
            return Ok((params, residual, svd));
        }
        // The squared projection onto the Jacobian image is the improvement
        // predicted by an undamped linear step. Damping controls the trial
        // step size but cannot by itself establish convergence.
        let roundoff = 32.0
            * f64::EPSILON
            * self.contrasts.iter().map(|&(_, y, weight)| (y * weight).powi(2)).sum::<f64>().sqrt();
        let mut damping = if self.nonlinear { 1e-6 } else { 0.0 };
        for _ in 0..240 {
            let projected =
                (0..svd.s.len()).map(|k| svd.residual_component(&residual, k).powi(2)).sum::<f64>();
            if projected <= 1e-10 * (1.0 + objective) + roundoff.powi(2) {
                return Ok((params, residual, svd));
            }
            let step = svd.solve(&residual, damping);
            let mut trial = params.clone();
            for i in self.n_electronic..params.len() {
                trial[i] += step[i];
            }
            // Keep the second nuclear factor orthogonal to {1, 1/m, lambda} at unit norm.
            self.project_eta(&mut trial);
            // At fixed nuclear factors the electronic fit is linear. Refit it exactly
            // at each trial to avoid taking a step across the bilinear term.
            self.profile(&mut trial)?;
            let trial_residual = self.evaluate(&trial, &mut jac);
            let trial_objective = sum_squares(&trial_residual);
            if trial_objective < objective {
                params = trial;
                residual = trial_residual;
                svd = Svd::new(jac.clone())?;
                objective = trial_objective;
                damping = if self.nonlinear { (damping * 0.2).max(1e-12) } else { damping * 0.1 };
            } else {
                damping = if self.nonlinear {
                    (damping * 5.0).max(1e-12)
                } else {
                    (damping * 10.0).max(1e-12)
                };
                if self.nonlinear && damping > 1e12 {
                    return Ok((params, residual, svd));
                }
            }
        }
        Err(format!("isotope fit failed to converge (chi-square {objective})"))
    }
}

#[cfg(test)]
#[path = "unit_tests/isotope_fit.rs"]
mod tests;
