//! Same-orbital CCSDT and EA-EOM-CCSDT increments in a small benchmark
//! FNO space. Every derivative differentiates the converged equations at its
//! stated rank. All determinant products use the full active fixed-M space.
//! FUGU_TRIPLES_NFNO selects one (default) or two radial orbitals per κ.
//! FUGU_TRIPLES_DIMENSIONS_ONLY=1 prints the determinant counts before allocation.
//! FUGU_TRIPLES_MAX_GIB sets the dense-work memory limit (default 2 GiB).

use super::super::benchmarks::{fno_config, positioned_doublet, radial_config, POTASSIUM, TARGETS};
use super::super::{
    axial_rank_one_coefficient, AxialSpace, Blocks, CoreResponse, Derivatives, EaState,
    PrincipalE1Doublet, Property,
};
use super::*;
use crate::dcb::all_order::outer_core_energy_cutoff;
use crate::dcb::fno::build_fno_coulomb_space;
use crate::dcb::hyperfine::benchmarks::{Isotope, ISOTOPES};
use crate::dcb::hyperfine::{a_mhz, UniformBall};
use crate::dcb::tuneout_budget::measurements::measurements;
use crate::linalg::{col_as_slice, col_from_slice, matvec, symmetric_eigen};
use serde_json::json;

fn excitations(reference: u32, masks: &[u32], rank: u32) -> Vec<Excitation> {
    let mut exc = core_excitations(reference, masks);
    if rank == 3 {
        let triple = |mask: u32| {
            let mut bits = (0..32).filter(|&p| mask & (1 << p) != 0);
            std::array::from_fn(|_| bits.next().unwrap())
        };
        for &det in masks.iter().filter(|&&d| (reference & !d).count_ones() == 3) {
            let op = StringOp::Three(triple(det & !reference), triple(reference & !det));
            let (dest, sign) = op.on(reference).unwrap();
            assert_eq!(dest, det);
            exc.push(Excitation { det, op, sign });
        }
        // The literal Jacobian indexes the projected determinants in ascending order.
        exc.sort_by_key(|x| x.det);
    }
    exc
}

/// Exact fixed-(N,M) dimensions from the occupied/empty choices for each spin
/// orbital. No masks or determinant matrices are allocated during preflight.
fn dimensions(spin: &SpinSpace<'_>) -> [(usize, usize, usize); 2] {
    use std::collections::BTreeMap;
    let mut counts = BTreeMap::from([((0usize, 0i32, 0usize), 1usize)]);
    for (i, &(_, m)) in spin.spin.iter().enumerate() {
        let v = usize::from(spin.reference & (1 << i) == 0);
        for ((n, m0, q), count) in counts.clone() {
            *counts.entry((n + 1, m0 + m, q + v)).or_default() += count;
        }
    }
    [0, 1].map(|extra| {
        let mut total = 0;
        let mut sd = 0;
        let mut sdt = 0;
        for (&(n, m, q), &count) in &counts {
            if n == spin.reference.count_ones() as usize + extra && m == extra as i32 {
                total += count;
                if q <= 2 {
                    sd += count;
                }
                if q <= 3 {
                    sdt += count;
                }
            }
        }
        (total, sd, sdt)
    })
}

/// Both exponentials share all powers of T. Starting from each determinant,
/// visit only reachable determinants in T^k/k!; every term adds a core hole.
fn exponentials(s: &Sector, t: &[f64]) -> (Mat<f64>, Mat<f64>) {
    let n = s.masks.len();
    let mut edges = vec![Vec::new(); n];
    for (&c, map) in t.iter().zip(&s.maps).filter(|(c, _)| **c != 0.0) {
        for &(dest, src, phase) in map {
            edges[src].push((dest, c * phase));
        }
    }
    let mut plus = Mat::<f64>::identity(n, n);
    let mut minus = plus.clone();
    let mut next = vec![0.; n];
    let mut seen = vec![false; n];
    let mut touched = Vec::new();
    let mut frontier = Vec::new();
    for col in 0..n {
        frontier.push((col, 1.));
        let mut k = 0;
        while !frontier.is_empty() {
            k += 1;
            for (src, term) in frontier.drain(..) {
                for &(dest, entry) in &edges[src] {
                    if !seen[dest] {
                        seen[dest] = true;
                        touched.push(dest);
                    }
                    next[dest] += entry * term;
                }
            }
            for dest in touched.drain(..) {
                let value = next[dest] / k as f64;
                plus[(dest, col)] += value;
                minus[(dest, col)] += if k % 2 == 0 { value } else { -value };
                if value != 0. {
                    frontier.push((dest, value));
                }
                seen[dest] = false;
                next[dest] = 0.;
            }
        }
    }
    (minus, plus)
}

fn apply(a: &Mat<f64>, v: &[f64]) -> Vec<f64> {
    col_as_slice(&matvec(a, &col_from_slice(v))).to_vec()
}

fn tau(s: &Sector, x: &[f64], v: &[f64]) -> Vec<f64> {
    let mut out = vec![0.; v.len()];
    for (map, &c) in s.maps.iter().zip(x).filter(|(_, c)| **c != 0.) {
        for &(i, j, phase) in map {
            out[i] += phase * c * v[j];
        }
    }
    out
}

fn first(s: &Sector, h: &Mat<f64>, x: &[f64], v: &[f64]) -> Vec<f64> {
    let a = apply(h, &tau(s, x, v));
    let b = tau(s, x, &apply(h, v));
    a.iter().zip(b).map(|(a, b)| a - b).collect()
}

// 2[Obar,X] + [[Hbar,X],X] is the inhomogeneous second derivative.
fn second(s: &Sector, h: &Mat<f64>, o: &Mat<f64>, x: &[f64], v: &[f64]) -> Vec<f64> {
    let ox = first(s, o, x, v);
    let a = first(s, h, x, &tau(s, x, v));
    let b = tau(s, x, &first(s, h, x, v));
    (0..v.len()).map(|i| 2. * ox[i] + a[i] - b[i]).collect()
}

fn vertex(s: &Sector, h: &Mat<f64>, o: &Mat<f64>, x: &[f64], v: &[f64]) -> Vec<f64> {
    apply(o, v).into_iter().zip(first(s, h, x, v)).map(|(a, b)| a + b).collect()
}

fn expand(v: &[f64], idx: &[usize], n: usize) -> Vec<f64> {
    let mut full = vec![0.; n];
    for (&i, &x) in idx.iter().zip(v) {
        full[i] = x;
    }
    full
}

fn inner(l: &[f64], r: &[f64]) -> f64 {
    l.iter().zip(r).map(|(a, b)| a * b).sum()
}

fn angular_root(h: &Mat<f64>, j2: &Mat<f64>, j: f64, target: usize) -> Root {
    // J² commutes with Hbar at zero field. This resolves the two P roots
    // without altering their energies or either of their eigenvectors.
    let shifted = Mat::from_fn(h.nrows(), h.ncols(), |p, q| {
        h[(p, q)] + 0.25 * (j2[(p, q)] - if p == q { j * (j + 1.) } else { 0. })
    });
    let root = ea_root(&shifted, target);
    let jr = apply(j2, &root.r);
    let err = (0..jr.len()).map(|i| (jr[i] - j * (j + 1.) * root.r[i]).abs()).fold(0., f64::max);
    assert!(err < 1e-9, "incorrect EA angular momentum: {err:e}");
    root
}

/// Apply the response equations to arbitrary cluster and attachment ranks.
/// Each commutator is formed in the full determinant sector before projection.
struct ProjectedOperator<'a> {
    sectors: [&'a Sector; 2],
    indices: [&'a [usize]; 2],
    full: [&'a Mat<f64>; 2],
    projected: Blocks,
}

fn commutator(s: &Sector, a: &Mat<f64>, x: &[f64]) -> Mat<f64> {
    let n = a.nrows();
    let mut m = Mat::zeros(n, n);
    for (map, &c) in s.maps.iter().zip(x).filter(|(_, c)| **c != 0.) {
        for &(dest, src, phase) in map {
            let t = c * phase;
            for k in 0..n {
                m[(k, src)] += t * a[(k, dest)];
                m[(dest, k)] -= t * a[(src, k)];
            }
        }
    }
    m
}

impl<'a> ProjectedOperator<'a> {
    fn new(sectors: [&'a Sector; 2], indices: [&'a [usize]; 2], full: [&'a Mat<f64>; 2]) -> Self {
        let projected =
            Blocks { core: submatrix(full[0], indices[0]), ea: submatrix(full[1], indices[1]) };
        Self { sectors, indices, full, projected }
    }

    fn contracted(
        &self,
        x: &[f64],
        y: Option<&[f64]>,
        lambda: &[f64],
        state: Option<&EaState>,
    ) -> (f64, f64) {
        let action = |k: usize, v: &[f64]| {
            let (s, o) = (self.sectors[k], self.full[k]);
            let ox = first(s, o, x, v);
            if let Some(y) = y {
                let a = first(s, o, x, &tau(s, y, v));
                let b = tau(s, y, &ox);
                a.into_iter().zip(b).map(|(a, b)| a - b).collect()
            } else {
                ox
            }
        };
        let (ci, ei) = (self.indices[0], self.indices[1]);
        let reference = expand(&[1.], &ci[..1], self.full[0].nrows());
        let cv = action(0, &reference);
        let weighted = |z: &[f64]| z.iter().zip(&ci[1..]).map(|(w, &i)| w * cv[i]).sum::<f64>();
        let core = cv[ci[0]] + weighted(lambda);
        let total = state.map_or(0., |s| {
            let v = action(1, &expand(&s.right, ei, self.full[1].nrows()));
            weighted(&s.z) + s.left.iter().zip(ei).map(|(l, &i)| l * v[i]).sum::<f64>()
        });
        (core, total)
    }

    // Only rows and columns touched by a projected index can contribute.
    // The intermediate determinant on the other side of tau remains unrestricted.
    fn projected_tau_or_commutator(&self, x: &[f64], comm: bool) -> Mat<f64> {
        let ei = self.indices[1];
        let n = ei.len();
        let h = self.full[1];
        let mut index = vec![usize::MAX; h.nrows()];
        for (i, &k) in ei.iter().enumerate() {
            index[k] = i;
        }
        let mut a = Mat::zeros(n, n);
        for (&c, map) in x.iter().zip(&self.sectors[1].maps).filter(|(c, _)| **c != 0.) {
            for &(dest, src, phase) in map {
                let (i, j) = (index[dest], index[src]);
                let t = c * phase;
                if comm {
                    if j < n {
                        for (b, &k) in ei.iter().enumerate() {
                            a[(b, j)] += t * h[(k, dest)];
                        }
                    }
                    if i < n {
                        for (b, &k) in ei.iter().enumerate() {
                            a[(i, b)] -= t * h[(src, k)];
                        }
                    }
                } else if i < n && j < n {
                    a[(i, j)] += t;
                }
            }
        }
        a
    }

    fn derivatives(&self, x: &[f64], y: Option<&[f64]>) -> Blocks {
        let projected = |k: usize| {
            let a = commutator(self.sectors[k], self.full[k], x);
            match y {
                Some(y) => submatrix(&commutator(self.sectors[k], &a, y), self.indices[k]),
                None => submatrix(&a, self.indices[k]),
            }
        };
        Blocks { core: projected(0), ea: projected(1) }
    }
}

impl Property for ProjectedOperator<'_> {
    fn value(&self) -> &Blocks {
        &self.projected
    }
    fn derivative_expectations(
        &self,
        x: &[f64],
        lambda: &[f64],
        state: Option<&EaState>,
    ) -> (f64, f64) {
        self.contracted(x, None, lambda, state)
    }
    fn derivative(&self, x: &[f64]) -> Blocks {
        self.derivatives(x, None)
    }
}

impl Derivatives for ProjectedOperator<'_> {
    fn h(&self) -> &Blocks {
        &self.projected
    }
    fn dh(&self, x: &[f64]) -> Blocks {
        self.derivatives(x, None)
    }
    fn ddh(&self, x: &[f64], y: &[f64]) -> Blocks {
        self.derivatives(x, Some(y))
    }
    fn ddh_expectations(
        &self,
        x: &[f64],
        y: &[f64],
        lambda: &[f64],
        state: Option<&EaState>,
    ) -> (f64, f64) {
        self.contracted(x, Some(y), lambda, state)
    }
    fn dh_ea(&self, x: &[f64]) -> Mat<f64> {
        self.projected_tau_or_commutator(x, true)
    }
    fn tau_ea(&self, x: &[f64]) -> Mat<f64> {
        self.projected_tau_or_commutator(x, false)
    }
    fn ea_gradient(&self, l: &[f64], r: &[f64]) -> Vec<f64> {
        let h = self.full[1];
        let l = expand(l, self.indices[1], h.nrows());
        let r = expand(r, self.indices[1], h.nrows());
        let lh = crate::linalg::matvec_tr(h, &col_from_slice(&l));
        let hr = apply(h, &r);
        self.sectors[1]
            .maps
            .iter()
            .map(|map| map.iter().map(|&(i, j, s)| s * (lh[i] * r[j] - l[i] * hr[j])).sum())
            .collect()
    }
}

#[derive(Debug, Default)]
struct SpectralChecks {
    tuneout: Option<[f64; 2]>,
    li_alpha: Option<[f64; 2]>,
}

fn spectral_checks(
    iso: &Isotope,
    h: &impl Derivatives,
    d: &impl Property,
    core: &CoreResponse,
    states: &[EaState],
    hfs: [f64; 3],
    alpha0: f64,
) -> SpectralChecks {
    let g = &states[0];
    let alpha = |w| core.polarizability(h, g, d, w).map(|p| p.total);
    let tuneout = measurements().iter().find(|m| m.species == iso.species).map(|m| {
        let poles =
            PrincipalE1Doublet::from_states(h, core, g, [&states[1], &states[2]], d).unwrap();
        [false, true].map(|measured| {
            let shifted = positioned_doublet(m, &poles, hfs, measured).unwrap();
            shifted.tune_out(alpha0, alpha).unwrap().wavelength_nm
        })
    });
    let li_alpha = (iso.z == 3).then(|| [0.018, 0.095].map(|w| alpha(w).unwrap()));
    SpectralChecks { tuneout, li_alpha }
}

#[derive(Debug)]
struct Values {
    core_energy: f64,
    energies: [f64; 3],
    hfs: [f64; 3],
    e1: [f64; 2],
    alpha_core: f64,
    alpha: f64,
    spectra: SpectralChecks,
}

fn rows(v: &Values) -> Vec<(&'static str, f64)> {
    let mut rows = vec![
        ("core_correlation_Ha", v.core_energy),
        ("EA_S_Ha", v.energies[0] - v.core_energy),
        ("EA_P1_Ha", v.energies[1] - v.core_energy),
        ("EA_P3_Ha", v.energies[2] - v.core_energy),
        ("A_S_relaxed_MHz", v.hfs[0]),
        ("A_P1_relaxed_MHz", v.hfs[1]),
        ("A_P3_relaxed_MHz", v.hfs[2]),
        ("D1_fixed_t_ea0", v.e1[0]),
        ("D2_fixed_t_ea0", v.e1[1]),
        ("R_fixed_t", (v.e1[1] / v.e1[0]).powi(2)),
        ("alpha_ion_au", v.alpha_core),
        ("alpha0_au", v.alpha),
    ];
    if let Some([pure, measured]) = v.spectra.tuneout {
        rows.extend([
            ("tuneout_ab_initio_nm", pure),
            ("tuneout_measured_principal_positions_nm", measured),
        ]);
    }
    if let Some([lo, hi]) = v.spectra.li_alpha {
        rows.extend([("alpha_0.018Ha", lo), ("alpha_0.095Ha", hi)]);
    }
    rows
}

fn check_values(actual: &Values, expected: &Values) {
    let (actual, expected) = (rows(actual), rows(expected));
    assert_eq!(actual.len(), expected.len());
    for ((name, a), (other, b)) in actual.iter().zip(expected) {
        assert_eq!(*name, other);
        close(name, *a, b, 2e-9 * (1. + b.abs()));
    }
}

struct Bare {
    core: Vec<u32>,
    ea: Vec<u32>,
    h: Vec<(StringOp, f64)>,
    m: Vec<(StringOp, f64)>,
    d: Vec<(StringOp, f64)>,
    j2: Mat<f64>,
    target: [u32; 3],
    reference: u32,
}

impl Bare {
    fn new(spin: &SpinSpace<'_>, m1: &[f64]) -> Self {
        let reference = spin.reference;
        let core = spin.masks(reference.count_ones(), 0);
        let ea = spin.masks(reference.count_ones() + 1, 1);
        let j2 = spin.j2(&ea, 1);
        let target = TARGETS.map(|(k, _)| {
            let a = spin.cs.lowest_valence_idx(k).unwrap();
            reference | (1 << spin.spin.iter().position(|&p| p == (a, 1)).unwrap())
        });
        Self {
            core,
            ea,
            h: spin.hamiltonian(),
            m: one_electron(&spin.rank_one(m1)),
            d: one_electron(&spin.rank_one(&spin.cs.z_e1)),
            j2,
            target,
            reference,
        }
    }

    fn evaluate(&self, iso: &Isotope, rank: u32, nfno: usize) -> Values {
        let exc = excitations(self.reference, &self.core, rank);
        let mut c = Sector::new(self.core.clone(), &self.h, &exc);
        let mut e = Sector::new(self.ea.clone(), &self.h, &exc);
        let rf = c.masks.binary_search(&self.reference).unwrap();
        let offset = c.h[(rf, rf)];
        for m in [&mut c.h, &mut e.h] {
            for i in 0..m.nrows() {
                m[(i, i)] -= offset;
            }
        }
        let t = spin_ccsd(&c, &c.h, &exc, self.reference, &vec![0.; exc.len()]);
        let hc = &t.hbar;
        let (mc, dc) = {
            let (minus, plus) = exponentials(&c, &t.t);
            let field =
                |terms| matmul(&minus, &matmul(&literal_matrix(&c.masks, &c.masks, terms), &plus));
            (field(&self.m), field(&self.d))
        };
        let (he, me, de) = {
            let (minus, plus) = exponentials(&e, &t.t);
            let dress = |a: &Mat<f64>| matmul(&minus, &matmul(a, &plus));
            let field = |terms| dress(&literal_matrix(&e.masks, &e.masks, terms));
            (dress(&e.h), field(&self.m), field(&self.d))
        };
        let idx: Vec<_> = e
            .masks
            .iter()
            .enumerate()
            .filter_map(|(i, &d)| ((self.reference & !d).count_ones() < rank).then_some(i))
            .collect();
        let targets =
            self.target.map(|d| idx.binary_search(&e.masks.binary_search(&d).unwrap()).unwrap());
        let h = submatrix(&he, &idx);
        let j2 = submatrix(&self.j2, &idx);
        let js = [0.5, 0.5, 1.5];
        let roots: Vec<_> = (0..3).map(|i| angular_root(&h, &j2, js[i], targets[i])).collect();
        let r: Vec<_> = roots.iter().map(|r| expand(&r.r, &idx, e.masks.len())).collect();
        let l: Vec<_> = roots.iter().map(|r| expand(&r.l, &idx, e.masks.len())).collect();
        let ci: Vec<_> = exc.iter().map(|x| c.masks.binary_search(&x.det).unwrap()).collect();
        let drive = |v: &[f64]| solve(&t.jac, &ci.iter().map(|&i| -v[i]).collect::<Vec<_>>());
        let xm = drive(crate::linalg::mat_col_as_slice(&mc, rf));
        let hfs = std::array::from_fn(|i| {
            let reduced = inner(&l[i], &vertex(&e, &he, &me, &xm, &r[i]))
                / axial_rank_one_coefficient(js[i], js[i]);
            a_mhz(reduced, js[i], iso.spin, iso.moment_nm)
        });
        let e1 = std::array::from_fn(|i| {
            let w = i + 1;
            let product = contract(&l[w], &de, &r[0]) * contract(&l[0], &de, &r[w]);
            product.abs().sqrt() / axial_rank_one_coefficient(js[w], 0.5).abs()
        });
        let x = drive(crate::linalg::mat_col_as_slice(&dc, rf));
        let mut reference = vec![0.; c.masks.len()];
        reference[rf] = 1.;
        let c2 = second(&c, hc, &dc, &x, &reference);
        let y = drive(&c2);
        let alpha_core = -c2[rf] - first(&c, hc, &y, &reference)[rf];
        let v = vertex(&e, &he, &de, &x, &r[0]);
        let slope = inner(&l[0], &v);
        let rhs: Vec<_> = idx.iter().map(|&i| -v[i] + slope * r[0][i]).collect();
        let g = &roots[0];
        let resolvent = Mat::from_fn(idx.len(), idx.len(), |i, j| {
            h[(i, j)] - if i == j { g.energy } else { 0. } + g.r[i] * g.l[j]
        });
        let dr = expand(&solve(&resolvent, &rhs), &idx, e.masks.len());
        let alpha = -inner(&l[0], &second(&e, &he, &de, &x, &r[0]))
            - inner(&l[0], &first(&e, &he, &y, &r[0]))
            - 2. * inner(&l[0], &vertex(&e, &he, &de, &x, &dr));
        let spectra = if iso.z == 3 || measurements().iter().any(|m| m.species == iso.species) {
            let core_ix: Vec<_> = std::iter::once(rf).chain(ci.iter().copied()).collect();
            let indices = [core_ix.as_slice(), idx.as_slice()];
            let bh = ProjectedOperator::new([&c, &e], indices, [hc, &he]);
            let dipole = ProjectedOperator::new([&c, &e], indices, [&dc, &de]);
            let response = CoreResponse::new(&bh).unwrap();
            let states: Vec<_> =
                roots.iter().map(|r| response.state(&bh, r.energy, &r.r).unwrap()).collect();
            if nfno == 1 && rank == 3 {
                // Compare the projected contractions to the full commutators
                // with two distinct driven core vectors on the compact grid.
                let driven = |omega: f64| {
                    let shifted = Mat::from_fn(ci.len(), ci.len(), |i, j| {
                        t.jac[(i, j)] - if i == j { omega } else { 0. }
                    });
                    solve(&shifted, &ci.iter().map(|&i| -dc[(i, rf)]).collect::<Vec<_>>())
                };
                let (plus, minus) = (driven(0.018), driven(-0.018));
                check_matrix("projected EA dH", &bh.dh_ea(&plus), &bh.dh(&plus).ea);
                for (full, (core, total)) in [
                    (
                        bh.ddh(&plus, &minus),
                        bh.ddh_expectations(&plus, &minus, &response.lambda, Some(&states[0])),
                    ),
                    (
                        dipole.derivative(&plus),
                        dipole.derivative_expectations(&plus, &response.lambda, Some(&states[0])),
                    ),
                ] {
                    let column = crate::linalg::mat_col_as_slice(&full.core, 0);
                    close(
                        "unprojected core contraction",
                        core,
                        column[0] + inner(&response.lambda, &column[1..]),
                        1e-11,
                    );
                    close(
                        "unprojected EA contraction",
                        total,
                        contract(&states[0].left, &full.ea, &states[0].right)
                            + inner(&states[0].z, &column[1..]),
                        1e-11,
                    );
                }
            }
            spectral_checks(iso, &bh, &dipole, &response, &states, hfs, alpha)
        } else {
            SpectralChecks::default()
        };
        let values = Values {
            core_energy: hc[(rf, rf)],
            energies: std::array::from_fn(|i| roots[i].energy),
            hfs,
            e1,
            alpha_core,
            alpha,
            spectra,
        };
        if iso.z == 3 && rank == 3 {
            assert_eq!(idx.len(), e.masks.len());
            assert_eq!(ci.len() + 1, c.masks.len());
            let bare = |s: &Sector, terms| literal_matrix(&s.masks, &s.masks, terms);
            let (ce, cv) = symmetric_eigen(&c.h);
            let states: Vec<_> = (0..3)
                .map(|i| {
                    let shifted = Mat::from_fn(h.nrows(), h.nrows(), |p, q| {
                        e.h[(p, q)]
                            + 0.25 * (j2[(p, q)] - if p == q { js[i] * (js[i] + 1.) } else { 0. })
                    });
                    let (es, ev) = symmetric_eigen(&shifted);
                    let k = (0..es.len())
                        .max_by(|&a, &b| {
                            ev[(targets[i], a)].abs().total_cmp(&ev[(targets[i], b)].abs())
                        })
                        .unwrap();
                    (es[k], crate::linalg::mat_col_as_slice(&ev, k).to_vec())
                })
                .collect();
            let dm = bare(&e, &self.d);
            let mm = bare(&e, &self.m);
            let static_alpha = |bare: &Mat<f64>, dipole: &Mat<f64>, energy: f64, v: &[f64]| {
                let d = apply(dipole, v);
                let reg = Mat::from_fn(v.len(), v.len(), |i, j| {
                    bare[(i, j)] - if i == j { energy } else { 0. } + v[i] * v[j]
                });
                2. * inner(&d, &solve(&reg, &d))
            };
            let d_ground = apply(&dm, &states[0].1);
            let li_alpha = [0.018, 0.095].map(|w| {
                [w, -w]
                    .into_iter()
                    .map(|freq| {
                        let a = Mat::from_fn(e.h.nrows(), e.h.ncols(), |i, j| {
                            e.h[(i, j)] - if i == j { states[0].0 + freq } else { 0. }
                        });
                        inner(&d_ground, &solve(&a, &d_ground))
                    })
                    .sum()
            });
            let expected = Values {
                spectra: SpectralChecks { tuneout: None, li_alpha: Some(li_alpha) },
                core_energy: ce[0],
                energies: std::array::from_fn(|i| states[i].0),
                hfs: std::array::from_fn(|i| {
                    a_mhz(
                        contract(&states[i].1, &mm, &states[i].1)
                            / axial_rank_one_coefficient(js[i], js[i]),
                        js[i],
                        iso.spin,
                        iso.moment_nm,
                    )
                }),
                e1: std::array::from_fn(|i| {
                    (contract(&states[i + 1].1, &dm, &states[0].1)
                        / axial_rank_one_coefficient(js[i + 1], 0.5))
                    .abs()
                }),
                alpha_core: static_alpha(
                    &c.h,
                    &bare(&c, &self.d),
                    ce[0],
                    crate::linalg::mat_col_as_slice(&cv, 0),
                ),
                alpha: static_alpha(&e.h, &dm, states[0].0, &states[0].1),
            };
            check_values(&values, &expected);
        }
        eprintln!(
            "CC_TRIPLES {}",
            json!({"species":iso.species,"kind":"dimensions","rank":rank,"nfno":nfno,
            "core_full":c.masks.len(),"ea_full":e.masks.len(),"n_t":exc.len(),"ea_projected":idx.len(),
            "core_triples":exc.iter().filter(|e|matches!(e.op,StringOp::Three(..))).count()})
        );
        values
    }
}

fn production_sd(cs: &CoulombSpace, cfg: &LccsdConfig, iso: &Isotope, m: &[f64]) -> Values {
    let cc = solve_ccsd_core(cs, cfg);
    let ax = AxialSpace::new(cs, &cc).unwrap();
    let response = CoreResponse::new(&ax).unwrap();
    let d = ax.tensor(&cs.z_e1, 1);
    let m = ax.tensor(m, 1);
    let states: Vec<_> = TARGETS
        .iter()
        .map(|&(k, _)| {
            let val = solve_ccsd_valence(cs, &cc, cs.lowest_valence_idx(k).unwrap(), cfg);
            ax.attachment(&response, &val).unwrap()
        })
        .collect();
    let js = [0.5, 0.5, 1.5];
    let hfs = std::array::from_fn(|i| {
        a_mhz(
            response.diagonal(&states[i], &m).relaxed / axial_rank_one_coefficient(js[i], js[i]),
            js[i],
            iso.spin,
            iso.moment_nm,
        )
    });
    let e1 = std::array::from_fn(|i| {
        (states[i + 1].moment(&states[0], &d) * states[0].moment(&states[i + 1], &d)).abs().sqrt()
            / axial_rank_one_coefficient(js[i + 1], 0.5).abs()
    });
    let alpha = response.polarizability(&ax, &states[0], &d, 0.).unwrap();
    Values {
        core_energy: cc.e_corr_core_au,
        energies: std::array::from_fn(|i| states[i].energy),
        hfs,
        e1,
        alpha: alpha.total,
        alpha_core: alpha.core,
        spectra: spectral_checks(iso, &ax, &d, &response, &states, hfs, alpha.total),
    }
}

#[test]
#[ignore = "finite-basis rank comparison for eight experimental species"]
fn fno_ccsdt_diagnostic() {
    let nfno = std::env::var("FUGU_TRIPLES_NFNO")
        .map_or(1, |v| v.parse::<usize>().expect("FUGU_TRIPLES_NFNO must be 1 or 2"));
    assert!(matches!(nfno, 1 | 2), "FUGU_TRIPLES_NFNO must be 1 or 2");
    let max_gib = std::env::var("FUGU_TRIPLES_MAX_GIB")
        .map_or(2.0, |x| x.parse::<f64>().expect("invalid FUGU_TRIPLES_MAX_GIB"));
    assert!(
        max_gib.is_finite() && max_gib > 0.0,
        "FUGU_TRIPLES_MAX_GIB must be positive and finite"
    );
    let count_only = std::env::var("FUGU_TRIPLES_DIMENSIONS_ONLY").as_deref() == Ok("1");
    let selected = std::env::var("FUGU_RESPONSE_SPECIES").ok();
    let mut atoms: Vec<_> = ISOTOPES
        .iter()
        .chain([&POTASSIUM])
        .filter(|a| selected.as_ref().is_none_or(|s| s == a.species))
        .collect();
    atoms.sort_by_key(|a| a.z);
    assert!(!atoms.is_empty());
    for iso in atoms {
        let time = std::time::Instant::now();
        let df = DiracFockAtom::solve(radial_config(iso, 1));
        assert!(df.scf_converged);
        let cutoff = outer_core_energy_cutoff(&df, 1);
        let fno = build_fno_coulomb_space(&df, &fno_config(1, nfno, cutoff));
        for (k, _) in TARGETS {
            let channel = &fno.channels[&k];
            assert_eq!(
                (channel.n_frozen, channel.n_kept_secondary, channel.n_kept_total),
                (1, nfno - 1, nfno)
            );
        }
        let cs = &fno.cs_fno;
        assert_eq!((cs.core_indices.len(), cs.virt_indices.len()), (1, 3 * nfno));
        let spin = SpinSpace::new(cs);
        let [(nc, csd, csdt), (ne, esd, esdt)] = dimensions(&spin);
        // Sixteen full matrices per sector conservatively account for operators,
        // exponentials, transformation temporaries, projected solves and J².
        let estimated = 128u128 * ((nc as u128).pow(2) + (ne as u128).pow(2));
        eprintln!(
            "CC_TRIPLES {}",
            json!({"species":iso.species,"kind":"preflight","nfno":nfno,
            "core_full":nc,"ea_full":ne,"core_sd":csd,"core_sdt":csdt,"ea_sd":esd,"ea_sdt":esdt,
            "dense_work_estimate_bytes":u64::try_from(estimated).unwrap()})
        );
        if count_only {
            continue;
        }
        assert!(
            estimated as f64 <= max_gib * (1u64 << 30) as f64,
            "literal dense work estimate {estimated} bytes exceeds {max_gib} GiB; set FUGU_TRIPLES_MAX_GIB to change the limit"
        );
        let m1 = reduced_m1_matrix(&df, cs, UniformBall::from_nuclear_model(&df.cfg.nuclear));
        let cfg = LccsdConfig {
            l_max: 1,
            k_max: 2,
            n_virt_per_kappa: nfno,
            core_min_energy_au: cutoff,
            max_iters: 160,
            tol: 1e-11,
            ..Default::default()
        };
        let bare = Bare::new(&spin, &m1);
        assert_eq!((bare.core.len(), bare.ea.len()), (nc, ne));
        let sd = bare.evaluate(iso, 2, nfno);
        check_values(&sd, &production_sd(cs, &cfg, iso, &m1));
        let sdt = bare.evaluate(iso, 3, nfno);
        for ((observable, a), (_, b)) in rows(&sd).into_iter().zip(rows(&sdt)) {
            eprintln!(
                "CC_TRIPLES {}",
                json!({"species":iso.species,"kind":"increment","observable":observable,
                "lmax":1,"nfno":nfno,"ncore":1,"ccsd":a,"ccsdt":b,"delta":b-a})
            );
        }
        eprintln!(
            "CC_TRIPLES {}",
            json!({"species":iso.species,"kind":"complete","nfno":nfno,"seconds":time.elapsed().as_secs_f64()})
        );
    }
}
