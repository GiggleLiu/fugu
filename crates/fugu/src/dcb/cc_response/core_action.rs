//! Matrix-free core CCSD Jacobian in the signed SD determinant basis.

use std::collections::HashMap;

use super::response::JacobianAction;
use super::wick::{sign, Kernel, Normal, Word};
use super::Basis;

#[derive(Clone, Copy)]
struct Element {
    created: usize,
    value: f64,
}

/// With spectator set S fixed, an SD word X=A∪S is represented by its
/// fragment A and signed SD coordinate. The sign includes both the phase
/// of X in the electron basis and the permutation from A⋅S into X.
struct Coordinate {
    fragment: usize,
    signed_axis: isize,
    end: usize,
}

pub(super) struct WickJacobian {
    diagonal: Vec<f64>,
    elements: Vec<Element>,
    starts: Vec<usize>,
    coordinates: Vec<Coordinate>,
    spectator_offsets: Vec<usize>,
}

impl WickJacobian {
    pub(super) fn new(basis: &Basis, hbar: &Kernel) -> Self {
        let axes = &basis.core[1..];
        let mut words: Vec<_> = axes.iter().flat_map(|x| x.word.subsets()).collect();
        words.sort_unstable_by_key(|w| (w.ids().len(), w.ids));
        words.dedup();
        let ids: HashMap<_, _> = words.iter().enumerate().map(|(i, &w)| (w, i)).collect();
        let limits: [usize; 5] =
            std::array::from_fn(|rank| words.partition_point(|w| w.ids().len() <= rank));
        let mut rows = vec![Vec::new(); words.len()];
        hbar.for_each(|op, value| {
            if op.a.ids().is_empty() || value == 0.0 {
                return;
            }
            if let (Some(&a), Some(&created)) = (ids.get(&op.a), ids.get(&op.c)) {
                rows[a].push(Element { created, value });
            }
        });
        let mut starts = Vec::with_capacity(rows.len() + 1);
        let mut elements = Vec::with_capacity(rows.iter().map(Vec::len).sum());
        for mut row in rows {
            starts.push(elements.len());
            row.sort_unstable_by_key(|e| e.created);
            elements.extend(row);
        }
        starts.push(elements.len());

        // An SD word has at most 15 proper spectator choices. Full single
        // words also serve as outgoing coordinates for C=empty (de-excitation).
        let mut groups: Vec<Vec<Coordinate>> = (0..limits[3]).map(|_| Vec::new()).collect();
        let mut diagonal = Vec::with_capacity(axes.len());
        for (axis, config) in axes.iter().enumerate() {
            let spin = config.word.ids();
            let mut diag = 0.0;
            for mask in 0..1usize << spin.len() {
                let ns = mask.count_ones() as usize;
                if ns == 4 {
                    continue;
                }
                let mut spectators = [0; 4];
                let mut fragment = [0; 4];
                let (mut s, mut a, mut swaps) = (0, 0, 0);
                for (i, &p) in spin.iter().enumerate() {
                    if (mask >> i) & 1 != 0 {
                        spectators[s] = p;
                        s += 1;
                    } else {
                        fragment[a] = p;
                        a += 1;
                        swaps += s;
                    }
                }
                let word = Word::sorted(&fragment[..a]);
                let id = ids[&word];
                let spectator = ids[&Word::sorted(&spectators[..s])];
                let sign = config.phase * sign(swaps);
                let signed_axis = if sign > 0. { axis as isize + 1 } else { -(axis as isize + 1) };
                let low = starts[id];
                let row = &elements[low..starts[id + 1]];
                let end = low + row.partition_point(|element| element.created < limits[4 - ns]);
                groups[spectator].push(Coordinate { fragment: id, signed_axis, end });
                if a != 0 {
                    diag += hbar.get(&Normal { c: word, a: word }).copied().unwrap_or(0.);
                }
            }
            diagonal.push(diag);
        }
        let mut coordinates = Vec::with_capacity(groups.iter().map(Vec::len).sum());
        let mut spectator_offsets = Vec::new();
        for group in groups.into_iter().filter(|g| !g.is_empty()) {
            spectator_offsets.push(coordinates.len());
            coordinates.extend(group);
        }
        spectator_offsets.push(coordinates.len());
        Self { diagonal, elements, starts, coordinates, spectator_offsets }
    }

    // J[Y,X] sums Hbar[C,A] over common spectators S, with A=X\S nonempty
    // and C=Y\S. The commutator removes A=empty, including the scalar term.
    // The fragment lookup enforces Pauli exclusion and the SD projection.
    fn forward(&self, x: &[f64], out: &mut [f64]) {
        let mut active = vec![0isize; self.starts.len() - 1];
        for bounds in self.spectator_offsets.windows(2) {
            let group = &self.coordinates[bounds[0]..bounds[1]];
            for c in group {
                active[c.fragment] = c.signed_axis;
            }
            for c in group {
                let coefficient = if c.signed_axis > 0 {
                    x[c.signed_axis as usize - 1]
                } else {
                    -x[c.signed_axis.unsigned_abs() - 1]
                };
                if coefficient == 0.0 {
                    continue;
                }
                for edge in &self.elements[self.starts[c.fragment]..c.end] {
                    let dst = active[edge.created];
                    if dst > 0 {
                        out[dst as usize - 1] += coefficient * edge.value;
                    } else if dst < 0 {
                        out[dst.unsigned_abs() - 1] -= coefficient * edge.value;
                    }
                }
            }
            for c in group {
                active[c.fragment] = 0;
            }
        }
    }

    fn transpose(&self, x: &[f64], out: &mut [f64]) {
        let mut input = vec![0.; self.starts.len() - 1];
        for bounds in self.spectator_offsets.windows(2) {
            let group = &self.coordinates[bounds[0]..bounds[1]];
            for c in group {
                input[c.fragment] = if c.signed_axis > 0 {
                    x[c.signed_axis as usize - 1]
                } else {
                    -x[c.signed_axis.unsigned_abs() - 1]
                };
            }
            for c in group {
                let value = self.elements[self.starts[c.fragment]..c.end]
                    .iter()
                    .map(|e| e.value * input[e.created])
                    .sum::<f64>();
                if c.signed_axis > 0 {
                    out[c.signed_axis as usize - 1] += value;
                } else {
                    out[c.signed_axis.unsigned_abs() - 1] -= value;
                }
            }
            for c in group {
                input[c.fragment] = 0.;
            }
        }
    }
}

impl JacobianAction for WickJacobian {
    fn diagonal(&self) -> &[f64] {
        &self.diagonal
    }
    fn apply(&self, x: &[f64], shift: f64, transpose: bool, out: &mut [f64]) {
        assert_eq!(x.len(), self.diagonal.len());
        assert_eq!(out.len(), x.len());
        for (y, v) in out.iter_mut().zip(x) {
            *y = -shift * v;
        }
        if transpose {
            self.transpose(x, out);
        } else {
            self.forward(x, out);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dcb::all_order::{
        outer_core_energy_cutoff, solve_ccsd_core, solve_ccsd_valence, CoulombSpace, LccsdConfig,
    };
    use crate::dcb::cc_response::{AxialSpace, CoreResponse, Derivatives};
    use crate::dcb::dirac_fock::{DcbConfig, DiracFockAtom};
    use crate::dcb::hyperfine::{reduced_m1_matrix, NuclearMagnetizationModel};

    #[test]
    fn scalar_and_uncontracted_creation_cancel_in_the_core_commutator() {
        use super::super::Configuration;
        let words = [
            Word::default(),
            Word::sorted(&[0, 2]),
            Word::sorted(&[1, 3]),
            Word::sorted(&[0, 1, 2, 3]),
        ];
        let basis = Basis {
            core: words.into_iter().map(|word| Configuration { word, phase: 1.0 }).collect(),
            ea: Vec::new(),
            allowed: Default::default(),
        };
        let h = Kernel::from_terms(
            4,
            [(Normal::default(), -3.0), (Normal { c: words[1], a: Word::default() }, 0.7)],
        );
        // The single residual really does give a nonzero SD matrix element
        // before the disconnected term is removed by the commutator.
        assert_eq!(Basis::element(&h, basis.core[3], basis.core[2]).abs(), 0.7);
        let jac = WickJacobian::new(&basis, &h);
        let mut out = [f64::NAN; 3];
        for transpose in [true, false] {
            jac.apply(&[1., -2., 3.], 0., transpose, &mut out);
            assert_eq!(out, [0.; 3]);
        }
    }

    #[test]
    fn lithium_and_sodium_sd_actions_match_dense_with_both_shifts_and_transposes() {
        for (z, mass) in [(3, 7), (11, 23)] {
            let mut cfg = DcbConfig::coulomb_only(z, Some(mass), 1);
            cfg.n_spans = 20;
            cfg.r_max = 30.0;
            cfg.l_max = 1;
            let df = DiracFockAtom::solve(cfg);
            let cfg = LccsdConfig {
                l_max: 1,
                n_virt_per_kappa: 2,
                k_max: 2,
                kernel_rank_tol: 1e-13,
                max_iters: 160,
                mixing: 0.55,
                tol: 2e-14,
                core_min_energy_au: outer_core_energy_cutoff(&df, 1),
            };
            let cs = CoulombSpace::build(&df, &cfg);
            let cc = solve_ccsd_core(&cs, &cfg);
            assert!(cc.core.final_residual <= cfg.tol);
            let ax = AxialSpace::new(&cs, &cc).unwrap();
            let (dense, gradient) = ax.core_linearization().unwrap();
            let start = std::time::Instant::now();
            let j = WickJacobian::new(&ax.basis, &ax.hbar);
            let build = start.elapsed();
            let mut action = std::time::Duration::ZERO;
            let mut max_error = 0.0_f64;
            let n = ax.n_core_amplitudes();
            let mut random = 87u64;
            let x: Vec<_> = (0..n)
                .map(|_| {
                    random = random.wrapping_mul(6364136223846793005).wrapping_add(1);
                    (random >> 11) as f64 * 2.0_f64.powi(-52) - 1.0
                })
                .collect();
            let mut out = vec![f64::NAN; n];
            assert!(
                (&dense - dense.transpose()).norm_max() > 1e-6,
                "test needs non-Hermitian couplings"
            );
            for (i, d) in j.diagonal().iter().enumerate() {
                assert!((d - dense[(i, i)]).abs() < 1e-11);
            }
            for shift in [0.0, 0.17, -0.17] {
                for tr in [false, true] {
                    let start = std::time::Instant::now();
                    j.apply(&x, shift, tr, &mut out);
                    action += start.elapsed();
                    for i in 0..n {
                        let exact = (0..n)
                            .map(|k| if tr { dense[(k, i)] * x[k] } else { dense[(i, k)] * x[k] })
                            .sum::<f64>()
                            - shift * x[i];
                        max_error = max_error.max((out[i] - exact).abs());
                        assert!(
                            (out[i] - exact).abs() < 1e-11,
                            "Z={z} transposed={tr} shift={shift} i={i} got {} expected {exact}",
                            out[i]
                        );
                    }
                }
            }
            eprintln!("Z={z}, {n} SD amplitudes, {} stored Wick terms, {} spectator coordinates, index build {build:?}, mean action {:?}, max error {max_error:.3e}",
                j.elements.len(),j.coordinates.len(),action/6);
            let direct = CoreResponse::new(&ax).unwrap();
            let implicit = ax.matrix_free_response().unwrap();
            let s = solve_ccsd_valence(&cs, &cc, cs.lowest_valence_idx(-1).unwrap(), &cfg);
            let explicit_state = ax.attachment(&direct, &s).unwrap();
            let implicit_state = ax.attachment(&implicit, &s).unwrap();
            let g = ax.ea_gradient(&implicit_state.left, &implicit_state.right);
            for (a, b, rhs) in [
                (&direct.lambda, &implicit.lambda, &gradient),
                (&explicit_state.z, &implicit_state.z, &g),
            ] {
                for i in 0..n {
                    assert!((a[i] - b[i]).abs() < 1e-11);
                    let residual = rhs[i] + (0..n).map(|k| dense[(k, i)] * b[k]).sum::<f64>();
                    assert!(residual.abs() < 1e-11, "Z={z} nonstationary adjoint: {residual:e}");
                }
            }
            let d = ax.tensor(&cs.z_e1, 1);
            let m1 = ax.tensor(&reduced_m1_matrix(&df, &cs, NuclearMagnetizationModel::Point), 1);
            assert!(
                (direct.diagonal(&explicit_state, &m1).relaxed
                    - implicit.diagonal(&implicit_state, &m1).relaxed)
                    .abs()
                    < 1e-11
            );
            for omega in [0.0, 0.05] {
                let a = direct.polarizability(&ax, &explicit_state, &d, omega).unwrap();
                let b = implicit.polarizability(&ax, &implicit_state, &d, omega).unwrap();
                assert!(
                    (a.core - b.core).abs() < 1e-11 && (a.total - b.total).abs() < 1e-9,
                    "Z={z}, omega={omega}, explicit {a:?} implicit {b:?}"
                );
            }
        }
    }
}
