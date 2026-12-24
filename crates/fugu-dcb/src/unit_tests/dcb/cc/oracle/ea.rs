//! Independent determinant checks of the attachment Hamiltonian and one-body vertices.
#[path = "ea/field.rs"]
mod field;
#[path = "ea/hamiltonian.rs"]
mod hamiltonian;

use super::*;
use crate::dcb::all_order::outer_core_energy_cutoff;

pub(super) fn fixture(z: u32, mass: u32) -> (DiracFockAtom, CoulombSpace, CcsdCore, LccsdConfig) {
    fixture_with_l(z, mass, 1)
}

fn fixture_with_l(
    z: u32,
    mass: u32,
    l_max: usize,
) -> (DiracFockAtom, CoulombSpace, CcsdCore, LccsdConfig) {
    let mut radial = DcbConfig::coulomb_only(z, Some(mass), 1);
    radial.n_spans = 20;
    radial.r_max = 30.;
    radial.l_max = l_max;
    let df = DiracFockAtom::solve(radial);
    assert!(df.scf_converged);
    let cfg = LccsdConfig {
        breit_mode: Default::default(),
        l_max,
        n_virt_per_kappa: 1,
        k_max: 2 * l_max,
        kernel_rank_tol: 1e-13,
        max_iters: 160,
        tol: 5e-16,
        mixing: 0.55,
        core_min_energy_au: outer_core_energy_cutoff(&df, 1),
        ..Default::default()
    };
    let cs = CoulombSpace::build(&df, &cfg);
    let cc = solve_ccsd_core(&cs, &cfg);
    assert!(cc.core.final_residual <= cfg.tol);
    (df, cs, cc, cfg)
}

use crate::dcb::all_order::solve_ccsd_valence;
use crate::dcb::bspline::j_from_kappa;
use crate::dcb::cc::ea::{EaHamiltonian, EaRankOne};
use crate::dcb::hyperfine::{reduced_m1_matrix, NuclearMagnetizationModel};
use crate::dcb::slater_oracle::act;

/// Coefficients of [(a† b†)Jp ⊗ ĩ]J at M = 1/2 in sorted electron determinants.
pub(super) fn coupled_columns(o: &Oracle, dets: &[u32], s: &EaHamiltonian<'_>) -> Mat<f64> {
    coupled_columns_at(o, dets, s, 1)
}

pub(super) fn coupled_columns_at(
    o: &Oracle,
    dets: &[u32],
    s: &EaHamiltonian<'_>,
    projection: i32,
) -> Mat<f64> {
    let ns = s.singles.len();
    let mut u = Mat::zeros(dets.len(), ns + s.pairs.len());
    let total = j_from_kappa(s.kappa);
    for (col, &a) in s.singles.iter().enumerate() {
        let (det, phase) = act(o.reference, [(o.spin(a, projection), true)]).unwrap();
        u[(dets.binary_search(&det).unwrap(), col)] = phase;
    }
    for (k, pair) in s.pairs.iter().enumerate() {
        let pair_j = pair.jp as f64;
        for &i in &o.core {
            let h = o.orbitals[i];
            if h.radial != pair.i {
                continue;
            }
            let mi = 0.5 * h.m2 as f64;
            for (idx, &a) in o.virtuals.iter().enumerate() {
                let pa = o.orbitals[a];
                if pa.radial != pair.a {
                    continue;
                }
                let ma = 0.5 * pa.m2 as f64;
                for &b in &o.virtuals[idx + 1..] {
                    let pb = o.orbitals[b];
                    if pb.radial != pair.b || pa.m2 + pb.m2 - h.m2 != projection {
                        continue;
                    }
                    let mb = 0.5 * pb.m2 as f64;
                    let (det, sgn) = act(o.reference, [(i, false), (b, true), (a, true)]).unwrap();
                    let norm = if pa.radial == pb.radial { std::f64::consts::SQRT_2 } else { 1. };
                    let w = norm
                        * sgn
                        * (-1.0_f64).powi((h.j - mi).round() as i32)
                        * clebsch_gordan(pa.j, ma, pb.j, mb, pair_j, ma + mb)
                        * clebsch_gordan(
                            pair_j,
                            ma + mb,
                            h.j,
                            -mi,
                            total,
                            0.5 * f64::from(projection),
                        );
                    u[(dets.binary_search(&det).unwrap(), ns + k)] += w;
                }
            }
        }
    }
    let metric = matmul_tr_a(&u, &u);
    let error = (&metric - Mat::<f64>::identity(metric.nrows(), metric.ncols())).norm_max();
    close(error, 0., 1e-13, "orthonormal attachment coupling");
    u
}

fn projected(bra: &Mat<f64>, op: &Mat<f64>, ket: &Mat<f64>) -> Mat<f64> {
    matmul_tr_a(bra, &matmul(op, ket))
}

// Solve the projected determinant equations with intermediate normalization.
// The target index selects the radial attachment root. Its energy follows from
// the reference row after eliminating the other rows at each trial energy.
fn independent_root(h: &Mat<f64>, target: usize) -> (f64, Vec<f64>, Vec<f64>) {
    let n = h.nrows();
    let keep: Vec<_> = (0..n).filter(|&i| i != target).collect();
    let solve = |energy: f64, transpose: bool| {
        let a = Mat::from_fn(n - 1, n - 1, |r, c| {
            let (i, j) = (keep[r], keep[c]);
            (if transpose { h[(j, i)] } else { h[(i, j)] }) - if r == c { energy } else { 0. }
        });
        let rhs = Col::from_fn(n - 1, |i| {
            -if transpose { h[(target, keep[i])] } else { h[(keep[i], target)] }
        });
        let x = lu_solve_vec(&a, &rhs).unwrap();
        let mut v = vec![0.; n];
        v[target] = 1.;
        for (&i, &xi) in keep.iter().zip(x.iter()) {
            v[i] = xi;
        }
        v
    };
    let mut energy = h[(target, target)];
    for _ in 0..20 {
        let right = solve(energy, false);
        let mut left = solve(energy, true);
        let overlap = inner(&left, &right);
        let shift = (0..n)
            .map(|j| (h[(target, j)] - if target == j { energy } else { 0. }) * right[j])
            .sum::<f64>()
            / overlap;
        if shift.abs() < 4e-16 {
            left.iter_mut().for_each(|l| *l /= overlap);
            return (energy, left, right);
        }
        energy += shift;
    }
    panic!("Independent projected EA root did not converge");
}

fn compare_ea(z: u32, mass: u32) {
    let (df, cs, cc, cfg) = fixture(z, mass);
    let o = Oracle::new(&cs, &cc);
    let dets = electron_determinants(&cs, &o, o.reference.count_ones() + 1, 1, None, 1);
    let p = Projection::from_determinants(&o, dets);
    let m1 = reduced_m1_matrix(&df, &cs, NuclearMagnetizationModel::Point);
    let e1_d = p.dbar(&dipole(&cs, &o), &p);
    let m1_d = p.dbar(&rank_one(&cs, &o, &m1), &p);
    let sectors = [-1, 1, -2].map(|k| EaHamiltonian::new(&cs, &cc, k).unwrap());
    let cols = sectors.each_ref().map(|s| coupled_columns(&o, &p.dets, s));
    let mut all_roots = Vec::new();
    for (s, u) in sectors.iter().zip(&cols) {
        let n = u.ncols();
        let mut h = projected(u, &p.h, u);
        for i in 0..n {
            h[(i, i)] -= cc.e_corr_core_au;
        }
        let mut errors = [0.0_f64; 2];
        for i in 0..n {
            let mut unit = vec![0.; n];
            unit[i] = 1.;
            for (t, v) in [s.apply(&unit), s.apply_transpose(&unit)].iter().enumerate() {
                for (j, &x) in v.iter().enumerate() {
                    errors[t] =
                        errors[t].max((x - if t == 0 { h[(j, i)] } else { h[(i, j)] }).abs());
                }
            }
        }
        let k = s.kappa;
        close(errors[0], 0., 1e-12, "EA action against every determinant column");
        close(errors[1], 0., 1e-12, "EA transpose against every determinant column");
        let v = cs.lowest_valence_idx(k).unwrap();
        let val = solve_ccsd_valence(&cs, &cc, v, &cfg);
        assert!(val.final_residual <= cfg.tol);
        let root = s.root(&val).unwrap();
        let reference = s.singles.iter().position(|&a| a == v).unwrap();
        let (energy, left, right) = independent_root(&h, reference);
        close(root.energy, energy, 1e-13, "independent determinant attachment energy");
        let diff =
            |u: &[f64], v: &[f64]| u.iter().zip(v).map(|(a, b)| (a - b).abs()).fold(0., f64::max);
        let dl = diff(&left, &root.left);
        let dr = diff(&right, &root.right);
        let overlap = (inner(&root.left, &root.right) - 1.).abs();
        close(dl, 0., 1e-13, "EA left root");
        close(dr, 0., 1e-13, "EA right root");
        close(overlap, 0., 1e-13, "EA normalization");
        eprintln!(
            "EA Z={z} kappa={k} B={:.3e} BT={:.3e} L={dl:.3e} R={dr:.3e} L.R={overlap:.3e}",
            errors[0], errors[1]
        );
        all_roots.push((root, left, right));
    }
    for (w, v) in [(0, 0), (1, 1), (2, 2), (0, 1), (1, 0), (0, 2), (2, 0)] {
        let j = j_from_kappa(sectors[w].kappa);
        let k = j_from_kappa(sectors[v].kappa);
        let factor = (-1.0_f64).powi((j - 0.5).round() as i32) * wigner3j(j, 1., k, -0.5, 0., 0.5);
        let (reduced, bare) = if w == v { (&m1, &m1_d) } else { (&cs.z_e1, &e1_d) };
        let op = EaRankOne::new(&sectors[w], &sectors[v], reduced).unwrap();
        let expected = projected(&cols[w], bare, &cols[v]) * colmat::Scale(1. / factor);
        let mut errors = [0.0_f64; 2];
        for (t, peak) in errors.iter_mut().enumerate() {
            let n = if t == 0 { expected.ncols() } else { expected.nrows() };
            for i in 0..n {
                let mut unit = vec![0.; n];
                unit[i] = 1.;
                let result = if t == 0 { op.apply(&unit) } else { op.apply_transpose(&unit) };
                for (j, x) in result.into_iter().enumerate() {
                    let want = if t == 0 { expected[(j, i)] } else { expected[(i, j)] };
                    *peak = peak.max((x - want).abs());
                }
            }
        }
        let (rw, lw, _) = &all_roots[w];
        let (rv, _, rr) = &all_roots[v];
        let got = op.moment(&rw.left, &rv.right);
        let exact = inner(lw, &mul_vec(&expected, rr));
        eprintln!("EA Z={z} operator {}<-{} columns={:.3e} transpose={:.3e} reduced={got:.13e} moment_error={:.3e}",sectors[w].kappa,sectors[v].kappa,errors[0],errors[1],(got-exact).abs());
        close(errors[0], 0., 1e-13, "fixed-T rank-one action");
        close(errors[1], 0., 1e-13, "fixed-T rank-one transpose");
        close(got, exact, 1e-13, "fixed-T reduced rank-one moment");
    }
}

#[test]
fn test_li7_attachment_hamiltonian_and_fixed_t_properties() {
    compare_ea(3, 7);
}
#[test]
fn test_na23_attachment_hamiltonian_and_fixed_t_properties() {
    compare_ea(11, 23);
}

fn finite(z: u32, mass: u32, electric_response: bool) {
    let (df, cs, cc, cfg) = fixture(z, mass);
    let o = Oracle::new(&cs, &cc);
    let cluster = finite_field::zero_field_cluster(&cs, &o);
    let m1 = reduced_m1_matrix(&df, &cs, NuclearMagnetizationModel::Point);
    let terms = if electric_response { dipole(&cs, &o) } else { rank_one(&cs, &o, &m1) };
    let field = field::FiniteField::new(&cs, &o, &terms, &cluster);
    let dets = electron_determinants(&cs, &o, o.reference.count_ones() + 1, 1, None, 1);
    let p = Projection::from_determinants(&o, dets);
    let mut roots = Vec::new();
    for kappa in [-1, 1, -2] {
        let val = solve_ccsd_valence(&cs, &cc, cs.lowest_valence_idx(kappa).unwrap(), &cfg);
        let sector = EaHamiltonian::new(&cs, &cc, kappa).unwrap();
        let u = coupled_columns(&o, &p.dets, &sector);
        let idx = sector.singles.iter().position(|&i| i == val.v_idx).unwrap();
        let (energy, l, r) = field.root_in_sector(&u, idx);
        let root = sector.root(&val).unwrap();
        close(
            root.energy + cc.e_corr_core_au,
            energy,
            1e-13,
            "independently converged determinant total energy",
        );
        roots.push((energy, l, r, sector, root));
    }
    if !electric_response {
        let magnetic = &field;
        let fine_split = (roots[2].0 - roots[1].0).abs();
        let m = p.dbar(&rank_one(&cs, &o, &m1), &p);
        let mel = |b: usize, k: usize| inner(&roots[b].1, &mul_vec(&m, &roots[k].2));
        let p_step = (0.008 * fine_split
            / mel(1, 2).abs().max(mel(2, 1).abs()).max((mel(1, 1) - mel(2, 2)).abs()))
        .min(0.0005);
        let even = EeSector::new(&cs, &cc, 1, 0).unwrap();
        let core_dets = determinants(&cs, &o, 0, 0, 2);
        let rotate = angular_matrix(&o, &even, &core_dets);
        for (k, ((energy, l, r, sector, root), step)) in
            roots.iter().zip([0.0005, p_step, p_step]).enumerate()
        {
            let want = magnetic.derivative(1, 0., step, *energy, l, r);
            let moment = sector.relaxed_m1(root, &m1).unwrap();
            let j = j_from_kappa(sector.kappa);
            let factor =
                (-1.0_f64).powi((j - 0.5).round() as i32) * wigner3j(j, 1., j, -0.5, 0., 0.5);
            let (gradient, zv) = magnetic.gradient(&core_dets, &rotate, l, r);
            let maxdiff = |a: &[f64], b: &[f64]| {
                assert_eq!(a.len(), b.len());
                a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0., f64::max)
            };
            let gerr = maxdiff(&moment.gradient, &gradient);
            let zerr = maxdiff(&moment.z, &zv);
            eprintln!("EA radial relaxed Z={z} state={k} g={gerr:.3e} z={zerr:.3e} finite M1 reduced error={:.3e}",(moment.relaxed - want[1]/factor).abs());
            close(gerr, 0., 1e-11, "M1 core amplitude gradient");
            close(zerr, 0., 1e-11, "M1 core relaxation multiplier");
            close(
                moment.relaxed,
                want[1] / factor,
                1e-11,
                "radial relaxed reduced M1 finite field",
            );
        }
        return;
    }
    let (energy, l, r, s, root) = &roots[0];
    let electric = &field;
    let radial = crate::dcb::cc::ea::EaElectric::new(s, root).unwrap();
    for omega in [0., 0.018, 0.095] {
        let step = if omega == 0. { 0.0001 } else { 0.00005 };
        let want = electric.derivative(2, omega, step, *energy, l, r);
        if omega == 0.095 {
            let half = electric.derivative(2, omega, 0.5 * step, *energy, l, r);
            eprintln!(
                "EA field halving Z={z} omega={omega} delta={:.3e}/{:.3e}",
                (half[0] - want[0]).abs(),
                (half[1] - want[1]).abs()
            );
            close(half[1], want[1], 1e-11, "finite Floquet step convergence");
        }
        let result = electric.check_vertices(&radial, &o, &p.dets, l, r, omega);
        eprintln!("EA radial alpha Z={z} omega={omega} step={step:.3e} core={:.13e} total={:.13e} finite errors={:.3e}/{:.3e}",result.core,result.total,(result.core-want[0]).abs(),(result.total-want[1]).abs());
        close(result.core, want[0], 1e-10, "radial core finite-field quasienergy");
        close(result.total, want[1], 1e-11, "radial EA finite-field quasienergy");
    }
}

#[test]
fn test_li7_m1_at_finite_field() {
    finite(3, 7, false);
}

#[test]
fn test_li7_electric_at_finite_field() {
    finite(3, 7, true);
}

#[test]
fn test_li7_scalar_p_three_halves_static_response_is_trace_over_projections() {
    use crate::dcb::cc::ea::EaElectric;
    let (_, cs, cc, cfg) = fixture(3, 7);
    let o = Oracle::new(&cs, &cc);
    let cluster = finite_field::zero_field_cluster(&cs, &o);
    let terms = dipole(&cs, &o);
    let sector = EaHamiltonian::new(&cs, &cc, -2).unwrap();
    let attached =
        |kappa| solve_ccsd_valence(&cs, &cc, cs.lowest_valence_idx(kappa).unwrap(), &cfg);
    let val = attached(-2);
    let root = sector.root(&val).unwrap();
    let gap = |kappa| {
        let v = attached(kappa);
        (cs.orbs[v.v_idx].energy_au + v.delta_e_au - root.energy).abs()
    };
    // Keep the quadratic Stark mixing small relative to the fine structure
    // even at the outermost point of the nine-point field stencil.
    let step =
        0.02 * (gap(-1) * gap(1)).sqrt() / cs.z_e1.iter().map(|x| x.abs()).fold(0., f64::max);
    let mut trace = 0.;
    let mut analytic = 0.;
    let mut half_trace = 0.;
    for m2 in [1, 3] {
        let field = field::FiniteField::with_projection(&cs, &o, &terms, &cluster, m2);
        let dets = electron_determinants(&cs, &o, o.reference.count_ones() + 1, m2, None, 1);
        let u = coupled_columns_at(&o, &dets, &sector, m2);
        let target = sector.singles.iter().position(|&a| a == val.v_idx).unwrap();
        let (e, l, r) = field.root_in_sector(&u, target);
        let alpha = field.derivative(2, 0., step, e, &l, &r)[1];
        eprintln!("Li P3/2 2M={m2} finite static alpha={alpha:.14e}, step={step:.3e}");
        let half = field.derivative(2, 0., 0.5 * step, e, &l, &r)[1];
        let exact = field.static_alpha(&cs, &o, e, 1, &l, &r);
        eprintln!("Li P3/2 2M={m2} half={half:.14e}, analytic={exact:.14e}");
        trace += 0.5 * alpha;
        half_trace += 0.5 * half;
        analytic += 0.5 * exact;
    }
    let scalar = EaElectric::new(&sector, &root).unwrap().polarizability(0.).unwrap().total;
    eprintln!(
        "Li P3/2 static scalar alpha={scalar:.14e}, finite trace={trace:.14e}, error={:.3e}",
        (scalar - trace).abs()
    );
    close(scalar, analytic, 1e-11, "P3/2 scalar determinant curvature");
    close(scalar, half_trace, 1e-10, "P3/2 scalar half-step finite-field trace");
    close(half_trace, trace, 1e-10, "P3/2 finite-field step convergence");
}

#[test]
fn test_li7_rank_two_similarity_transform() {
    use crate::dcb::cc::ea::EaTensor;
    use crate::dcb::hyperfine::{reduced_e2_hfs_matrix, NuclearQuadrupoleModel};

    let (df, cs, cc, _) = fixture_with_l(3, 7, 2);
    let o = Oracle::new(&cs, &cc);
    let dets = electron_determinants(&cs, &o, o.reference.count_ones() + 1, 1, None, 1);
    let p = Projection::from_determinants(&o, dets);
    let z = reduced_e2_hfs_matrix(&df, &cs, NuclearQuadrupoleModel::Point);
    let dbar = p.dbar(&rank_tensor(&cs, &o, 2, &z), &p);
    let sectors = [-1, -2, -3].map(|k| EaHamiltonian::new(&cs, &cc, k).unwrap());
    let columns = sectors.each_ref().map(|s| coupled_columns(&o, &p.dets, s));

    for (bra, ket) in [(1, 1), (2, 2), (2, 0), (0, 2)] {
        let (w, v) = (&sectors[bra], &sectors[ket]);
        let (jw, jv) = (j_from_kappa(w.kappa), j_from_kappa(v.kappa));
        let component = (-1.0_f64).powi((jw - 0.5) as i32) * wigner3j(jw, 2., jv, -0.5, 0., 0.5);
        let expected =
            projected(&columns[bra], &dbar, &columns[ket]) * colmat::Scale(component.recip());
        let operator = EaTensor::new(w, v, 2, &z).unwrap();
        let mut error = 0.0_f64;
        for i in 0..expected.ncols() {
            let mut unit = vec![0.; expected.ncols()];
            unit[i] = 1.;
            for (j, value) in operator.apply(&unit).into_iter().enumerate() {
                error = error.max((value - expected[(j, i)]).abs());
            }
        }
        for j in 0..expected.nrows() {
            let mut unit = vec![0.; expected.nrows()];
            unit[j] = 1.;
            for (i, value) in operator.apply_transpose(&unit).into_iter().enumerate() {
                error = error.max((value - expected[(j, i)]).abs());
            }
        }
        eprintln!("EA rank 2 {}<-{} error={error:.3e}", w.kappa, v.kappa);
        assert!(error < 1e-13);
    }
}

#[test]
fn test_li7_rank_two_core_vertices() {
    use crate::dcb::cc::dipole;
    use crate::dcb::hyperfine::{reduced_e2_hfs_matrix, NuclearQuadrupoleModel};

    let (df, cs, cc, _) = fixture_with_l(3, 7, 2);
    let o = Oracle::new(&cs, &cc);
    let det = Projection::new(&cs, &o, 0);
    let scalar = EeSector::new(&cs, &cc, 0, 0).unwrap();
    let rank_two = scalar.with_symmetry(2, 0).unwrap();
    let u0 = angular_matrix(&o, &scalar, &det.dets);
    let u2 = angular_matrix(&o, &rank_two, &det.dets);
    let reference = det.dets.binary_search(&o.reference).unwrap();
    let lambda: Vec<_> = (0..u0.ncols()).map(|i| 0.1 * ((i + 1) as f64).sin()).collect();
    let mut ground_left = mul_vec(&u0, &lambda);
    ground_left[reference] += 1.;
    let z = reduced_e2_hfs_matrix(&df, &cs, NuclearQuadrupoleModel::Point);
    let dressed = dipole::dressed(&cs, &cc, &z);
    let (right, left) = dipole::vectors_with(&scalar.inner, &rank_two.inner, &lambda, &dressed);
    let dbar = det.dbar(&rank_tensor(&cs, &o, 2, &z), &det);
    let error = (0..u2.ncols())
        .map(|i| {
            let column: Vec<_> = (0..u2.nrows()).map(|j| u2[(j, i)]).collect();
            let right_error =
                right[i] - (0..column.len()).map(|j| column[j] * dbar[(j, reference)]).sum::<f64>();
            let left_error = left[i] - inner(&ground_left, &mul_vec(&dbar, &column));
            right_error.abs().max(left_error.abs())
        })
        .fold(0., f64::max);
    eprintln!("Li rank 2 core vertices error={error:.3e}");
    assert!(error < 1e-13);
}

#[test]
fn test_li7_relaxed_transition_vertices_match_floquet_determinants() {
    use crate::dcb::cc::ea::{EaHRows, EaTensor, EaTransitionResponse};
    use crate::dcb::cc::sector_2p2h::Sector;
    use crate::dcb::multipole::{reduced_e2_on_orbs, reduced_magnetic_dipole_on_orbs};
    use std::sync::Arc;

    let (df, cs, cc, cfg) = fixture(3, 7);
    let o = Oracle::new(&cs, &cc);
    let cluster = finite_field::zero_field_cluster(&cs, &o);
    let dets = electron_determinants(&cs, &o, o.reference.count_ones() + 1, 1, None, 1);
    let base = EaHamiltonian::new(&cs, &cc, -1).unwrap();
    let states = [-1, 1, -2].map(|k| {
        let sector = base.with_symmetry(k).unwrap();
        let val = solve_ccsd_valence(&cs, &cc, cs.lowest_valence_idx(k).unwrap(), &cfg);
        let root = sector.root(&val).unwrap();
        let u = coupled_columns(&o, &dets, &sector);
        let l = mul_vec(&u, &root.left);
        let r = mul_vec(&u, &root.right);
        (sector, root, l, r)
    });
    let scalar = Sector::build(base.hbar.clone(), 0, 0);
    let rows = Arc::new(EaHRows::new(&base.hbar));
    let e2 = reduced_e2_on_orbs(&df, &cs.orbs);
    let m1 = reduced_magnetic_dipole_on_orbs(&df, &cs.orbs);
    for (rank, parity, matrix, lo) in [(1, 1, &cs.z_e1, 0), (2, 0, &e2, 1), (1, 0, &m1, 1)] {
        let field = field::FiniteField::new(&cs, &o, &rank_tensor(&cs, &o, rank, matrix), &cluster);
        let sector = scalar.with_symmetry(rank, parity).unwrap();
        let response = EaTransitionResponse::new(&scalar, &sector, matrix, rows.clone());
        for (i, j) in [(lo, 2), (2, lo)] {
            let (w, rw, left, _) = &states[i];
            let (v, rv, _, right) = &states[j];
            let fixed = EaTensor::new(w, v, rank, matrix).unwrap().moment(&rw.left, &rv.right);
            let relaxed = fixed + response.correction(w, rw, v, rv).unwrap();
            let (jw, jv) = (j_from_kappa(w.kappa), j_from_kappa(v.kappa));
            let angular =
                (-1.0_f64).powi((jw - 0.5) as i32) * wigner3j(jw, rank as f64, jv, -0.5, 0., 0.5);
            let exact = field.transition_vertex(left, right, rw.energy - rv.energy);
            close(angular * relaxed, exact, 1e-11, "EA on-shell longitudinal transition");
        }
    }
}

#[test]
fn test_lithium_breit_and_recoil_attachment_matches_determinants() {
    use crate::dcb::breit::BreitMode;
    use crate::dcb::slater_oracle::{breit_core, breit_fixture};
    let (df, cs, cfg) = breit_fixture(
        3,
        7,
        2,
        1,
        2,
        BreitMode::FullStaticBreit,
        crate::dcb::RecoilMode::RelativisticShabaev,
    );
    let cc = breit_core(&cs, &cfg);
    let o = Oracle::with_breit(&df, &cs, &cc);
    let d = electron_determinants(&cs, &o, 3, 1, None, 1);
    let p = Projection::from_determinants(&o, d);
    let mut errors = [0.0_f64; 3];
    for kappa in [-1, 1, -2] {
        let sec = EaHamiltonian::new(&cs, &cc, kappa).unwrap();
        let u = coupled_columns(&o, &p.dets, &sec);
        let mut h = projected(&u, &p.h, &u);
        for i in 0..h.nrows() {
            h[(i, i)] -= cc.e_corr_core_au;
        }
        for i in 0..h.nrows() {
            let mut unit = vec![0.0; h.nrows()];
            unit[i] = 1.0;
            for (j, x) in sec.apply(&unit).into_iter().enumerate() {
                errors[0] = errors[0].max((x - h[(j, i)]).abs());
            }
            for (j, x) in sec.apply_transpose(&unit).into_iter().enumerate() {
                errors[1] = errors[1].max((x - h[(i, j)]).abs());
            }
        }
        let v = cs.lowest_valence_idx(kappa).unwrap();
        let valence = solve_ccsd_valence(&cs, &cc, v, &cfg);
        assert!(valence.final_residual <= cfg.tol);
        let target = sec.singles.iter().position(|&a| a == v).unwrap();
        let got = sec.root(&valence).unwrap().energy;
        let want = independent_root(&h, target).0;
        errors[2] = errors[2].max((got - want).abs());
    }
    for error in errors {
        close(error, 0.0, 1e-13, "Li full-Breit and recoil EA");
    }
    eprintln!(
        "Li full-Breit EA: forward {:.3e}, transpose {:.3e}, root {:.3e} Ha",
        errors[0], errors[1], errors[2]
    );
}

#[test]
fn test_lithium_recoil_attachment_matches_fci() {
    use crate::dcb::breit::BreitMode;
    use crate::dcb::slater_oracle::{breit_core, breit_fixture};
    let (mut df, _, cfg) = breit_fixture(
        3,
        7,
        2,
        1,
        1,
        BreitMode::FullStaticBreit,
        crate::dcb::RecoilMode::RelativisticShabaev,
    );
    // Keep one p1/2 doublet. With two virtual substates, 3p2h determinants cannot occur.
    df.spectrum.retain(|&kappa, _| kappa == 1);
    let cs = CoulombSpace::build(&df, &cfg);
    let cc = breit_core(&cs, &cfg);
    let o = Oracle::with_breit(&df, &cs, &cc);
    let dets = electron_determinants(&cs, &o, 3, 1, Some(1), 2);
    let (fci, _) = symmetric_eigen(&normal_hamiltonian(&cs, &o, &dets));
    let sec = EaHamiltonian::new(&cs, &cc, 1).unwrap();
    assert_eq!(sec.dimension(), dets.len());
    let v = cs.lowest_valence_idx(1).unwrap();
    let state = solve_ccsd_valence(&cs, &cc, v, &cfg);
    assert!(state.final_residual <= cfg.tol);
    let ee = sec.root(&state).unwrap().energy;
    let error = (ee - (fci[0] - cc.e_corr_core_au)).abs();
    eprintln!("Li recoil EA vs FCI {error:.3e} Ha");
    assert!(error < 1e-13);
}
