//! Compare the coupled response with the independently bitmask-tested axial backend.

use super::coupling::Channel;
use super::{SphericalEaHamiltonian, SphericalLambda, SphericalSpace, TensorJacobian};
use crate::dcb::all_order::{
    outer_core_energy_cutoff, solve_ccsd_core, solve_ccsd_valence, CcsdCore, CoulombSpace,
    LccsdConfig,
};
use crate::dcb::cc_response::{axial_rank_one_coefficient, AxialSpace, CoreResponse, Derivatives};
use crate::dcb::dirac_fock::{DcbConfig, DiracFockAtom};
use crate::dcb::hyperfine::{reduced_m1_matrix, NuclearMagnetizationModel};
use std::collections::BTreeMap;

#[derive(Default)]
struct Errors(BTreeMap<String, f64>);

impl Errors {
    fn check(&mut self, label: &str, got: f64, expected: f64, tol: f64) {
        let error = (got - expected).abs();
        assert!(
            error < tol,
            "{label}: spherical {got:.16e}, axial {expected:.16e}, |Δ| {error:.3e}"
        );
        let peak = self.0.entry(label.into()).or_default();
        *peak = peak.max(error);
    }

    fn vector(&mut self, label: &str, got: &[f64], expected: &[f64]) {
        assert_eq!(got.len(), expected.len(), "{label}");
        for (a, b) in got.iter().zip(expected) {
            self.check(label, *a, *b, 1e-11);
        }
    }
}

fn compare_ea_hamiltonian(
    cs: &CoulombSpace,
    cc: &CcsdCore,
    ax: &AxialSpace<'_>,
    sph: &SphericalSpace<'_>,
    errors: &mut Errors,
) -> Vec<SphericalEaHamiltonian> {
    let axial = ax.ea_hamiltonian();
    let mut failures = Vec::new();
    let mut blocks = Vec::new();
    for kappa in [-1, 1, -2] {
        let native = SphericalEaHamiltonian::new(cs, cc, kappa).unwrap();
        let matrix = &native.matrix;
        let (sector, _) = sph.ea_sector(kappa);
        let labels = &sector.labels;
        let n = labels.len();
        assert_eq!((matrix.nrows(), matrix.ncols()), (n, n));
        let mut peaks = BTreeMap::new();
        for (i, bra) in sector.columns.iter().enumerate() {
            for (j, ket) in sector.columns.iter().enumerate() {
                let total: f64 = bra
                    .iter()
                    .map(|&(x, b)| b * ket.iter().map(|&(y, k)| k * axial[(x, y)]).sum::<f64>())
                    .sum();
                let expected = total - if i == j { cc.e_corr_core_au } else { 0. };
                let actual = matrix[(i, j)];
                let error = (actual - expected).abs();
                assert!(error.is_finite(), "κ={kappa}, nonfinite EA element [{i},{j}]");
                let rank =
                    |k: usize| if matches!(labels[k], Channel::Attachment { .. }) { 1 } else { 2 };
                let block = 10 * rank(i) + rank(j);
                let peak = peaks.entry(block).or_insert((0., i, j, actual, expected));
                if error >= peak.0 {
                    *peak = (error, i, j, actual, expected);
                }
            }
        }
        for (block, (error, i, j, actual, expected)) in peaks {
            let key = format!("native EA H κ={kappa} block {block}");
            errors.0.insert(key.clone(), error);
            if error >= 1e-11 {
                failures.push(format!("{key} |Δ|={error:.6e} row={:?}, col={:?}, native={actual:.16e}, orbital projection={expected:.16e}", labels[i], labels[j]));
            }
        }
        blocks.push(native);
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    blocks
}

fn compare(z: u32, mass: u32) {
    // One radial virtual of each κ spans both D lines. Li has a closed s1/2
    // core and Na's outermost p3/2 shell exercises inequivalent hole couplings.
    let mut radial = DcbConfig::coulomb_only(z, Some(mass), 1);
    radial.n_spans = 20;
    radial.r_max = 30.;
    radial.l_max = 1;
    let df = DiracFockAtom::solve(radial);
    assert!(df.scf_converged, "Z={z}, DF residual {}", df.scf_final_dv);
    let cfg = LccsdConfig {
        l_max: 1,
        n_virt_per_kappa: 1,
        k_max: 2,
        kernel_rank_tol: 1e-13,
        max_iters: 160,
        tol: 2e-14,
        mixing: 0.55,
        core_min_energy_au: outer_core_energy_cutoff(&df, 1),
    };
    let cs = CoulombSpace::build(&df, &cfg);
    let cc = solve_ccsd_core(&cs, &cfg);
    assert!(cc.core.final_residual <= cfg.tol, "Z={z}, CCSD residual {}", cc.core.final_residual);
    let ax = AxialSpace::new(&cs, &cc).unwrap();
    let sph = SphericalSpace::new(&cs, &cc).unwrap();
    let ax_response = CoreResponse::new(&ax).unwrap();
    let response = sph.response().unwrap();
    let mut errors = Errors::default();
    let ea_blocks = compare_ea_hamiltonian(&cs, &cc, &ax, &sph, &mut errors);
    super::tangent::compare_actions(&cs, &cc, &ax);
    errors.vector("Λ", &sph.expand_core(response.lambda()), ax_response.lambda());

    let scalar = SphericalLambda::solve(&cs, &cc).unwrap();
    errors.vector("native scalar Λ", &scalar.coupled, &response.lambda()[..scalar.coupled.len()]);
    // Independently expand the all-order Λ1/Λ2 coefficients into canonical
    // electron determinants. This also checks the direct/exchange gauge
    // and the normalization for two electrons in the same radial shell.
    let pos = |p: u16| ax.spins.radial_position[usize::from(p)];
    let direct = |i, j, a, b| {
        ax.spins
            .four([a, b, i, j], |k| scalar.radial.doubles.get(k, pos(i), pos(j), pos(a), pos(b)))
    };
    for (conf, expected) in ax.basis.core[1..].iter().zip(ax_response.lambda()) {
        let (normal_order, coefficient) = match *conf.word.ids() {
            [i, a] => (
                crate::dcb::cc_response::ordered(&[(a, true), (i, false)], &ax.spins.occupied),
                scalar.radial.singles[pos(i) * cs.virt_indices.len() + pos(a)],
            ),
            [i, j, a, b] => (
                crate::dcb::cc_response::ordered(
                    &[(a, true), (b, true), (j, false), (i, false)],
                    &ax.spins.occupied,
                ),
                direct(i, j, a, b) - direct(j, i, a, b),
            ),
            _ => unreachable!(),
        };
        errors.check(
            "native radial Λ",
            conf.phase * normal_order.1 * coefficient,
            *expected,
            1e-11,
        );
    }
    let radial_density = scalar.radial_density(&cs, &cc).unwrap();
    let density = sph.core_density(&response);
    let ax_density = ax.core_density(&ax_response);
    assert_eq!((density.nrows(), density.ncols()), (ax_density.nrows(), ax_density.ncols()));
    for p in 0..density.nrows() {
        for q in 0..density.ncols() {
            errors.check("core 1RDM", density[(p, q)], ax_density[(p, q)], 1e-11);
            let (a, mp) = ax.orbitals()[p];
            let (b, mq) = ax.orbitals()[q];
            if mp == mq {
                errors.check(
                    "native radial 1RDM",
                    radial_density[(a, b)],
                    ax_density[(p, q)],
                    1e-11,
                );
            }
        }
    }
    let m1 = reduced_m1_matrix(&df, &cs, NuclearMagnetizationModel::Point);
    let magnetic = sph.tensor(&m1, 1);
    let ax_magnetic = ax.tensor(&m1, 1);
    let e1 = sph.tensor(&cs.z_e1, 1);
    let ax_e1 = ax.tensor(&cs.z_e1, 1);
    let magnetic_jacobian = TensorJacobian::new(&cs, &cc, 1, 0).unwrap();
    let mut states = Vec::new();
    for (kappa, native) in [-1, 1, -2].into_iter().zip(ea_blocks) {
        let v = cs.lowest_valence_idx(kappa).unwrap();
        let val = solve_ccsd_valence(&cs, &cc, v, &cfg);
        assert!(
            val.final_residual <= cfg.tol,
            "Z={z}, κ={kappa}, EA residual {}",
            val.final_residual
        );
        let state = sph.attachment(&response, &val).unwrap();
        let ax_state = ax.attachment(&ax_response, &val).unwrap();
        let native_left = native.left(&cs, &val).unwrap();
        let (sector, _) = sph.ea_sector(kappa);
        let projected_left: Vec<_> = sector
            .columns
            .iter()
            .map(|column| column.iter().map(|&(i, c)| c * ax_state.left()[i]).sum())
            .collect();
        errors.vector(&format!("native EA left κ={kappa}"), &native_left.coupled, &projected_left);
        errors.vector("EA right", &sph.expand_ea(state.right()), ax_state.right());
        errors.vector("EA left", &sph.expand_ea(state.left()), ax_state.left());
        // Reuse the axial implementation of the radial 1p+2p1h expansion.
        // Its reference is normalized to one for right roots; a left root has
        // an independently determined 1p coefficient.
        let radial = sph.radial_left(&state, v).unwrap();
        let mut left = val.clone();
        left.s1 = radial.singles;
        left.s2 = radial.doubles;
        let mut determinant_left = ax.right(&left);
        for (index, conf) in ax.basis.ea.iter().enumerate() {
            if matches!(conf.word.ids(), &[a] if ax.orbitals()[usize::from(a)] == (v, 1)) {
                determinant_left[index] *= radial.reference;
            }
        }
        errors.vector("EA radial left", &determinant_left, ax_state.left());
        errors.vector("EA Z", &sph.expand_core(state.z()), ax_state.z());
        let overlap: f64 = state.left().iter().zip(state.right()).map(|(l, r)| l * r).sum();
        errors.check("EA L·R", overlap, 1., 1e-11);
        let j = cs.orbs[v].j;
        let factor = axial_rank_one_coefficient(j, j);
        let m = response.diagonal(&state, &magnetic);
        let ax_m = ax_response.diagonal(&ax_state, &ax_magnetic);
        let native_m = sph.m1_diagonal(&magnetic_jacobian, &state, &magnetic).unwrap();
        errors.check(
            &format!("rank-one relaxed reduced M1 κ={kappa}"),
            native_m.relaxed / factor,
            ax_m.relaxed / factor,
            1e-11,
        );
        errors.check(
            &format!("fixed-T reduced M1 κ={kappa}"),
            m.pure / factor,
            ax_m.pure / factor,
            1e-11,
        );
        errors.check(
            &format!("relaxed reduced M1 κ={kappa}"),
            m.relaxed / factor,
            ax_m.relaxed / factor,
            1e-11,
        );
        states.push((state, ax_state, j));
    }
    for p in [1, 2] {
        for (bra, ket) in [(p, 0), (0, p)] {
            let (b, ax_b, jb) = &states[bra];
            let (k, ax_k, jk) = &states[ket];
            let factor = axial_rank_one_coefficient(*jb, *jk);
            errors.check(
                "fixed-T directed reduced E1",
                b.moment(k, &e1) / factor,
                ax_b.moment(ax_k, &ax_e1) / factor,
                1e-11,
            );
            errors.check(
                "on-shell directed reduced E1",
                response.transition(&sph, b, k, &e1).unwrap() / factor,
                ax_response.transition(&ax, ax_b, ax_k, &ax_e1).unwrap() / factor,
                1e-11,
            );
        }
    }
    let (ground, ax_ground, _) = &states[0];
    let electric = sph.electric_response(&response).unwrap();
    for omega in [0., 0.018, 0.095] {
        let got = response.polarizability(&sph, ground, &e1, omega).unwrap();
        let expected = ax_response.polarizability(&ax, ax_ground, &ax_e1, omega).unwrap();
        let native = electric.polarizability(ground, omega).unwrap();
        errors.check(&format!("native ionic α({omega})"), native.core, expected.core, 1e-10);
        errors.check(&format!("native neutral α({omega})"), native.total, expected.total, 1e-10);
        errors.check(
            &format!("native ionic-only α({omega})"),
            electric.core(omega).unwrap(),
            expected.core,
            1e-10,
        );
        errors.check(&format!("ionic α({omega})"), got.core, expected.core, 1e-10);
        errors.check(&format!("neutral α({omega})"), got.total, expected.total, 1e-10);
        if omega == 0. {
            let ionic = SphericalSpace::static_core_polarizability(&cs, &cc).unwrap();
            errors.check("static ionic α", ionic, expected.core, 1e-10);
        }
    }
    eprintln!(
        "SPHERICAL_ORACLE Z={z} max_abs_errors={}",
        serde_json::to_string(&errors.0).unwrap()
    );
}

#[test]
fn li7_spherical_response_matches_axial_oracle() {
    compare(3, 7);
}

#[test]
fn na23_spherical_response_matches_axial_oracle() {
    compare(11, 23);
}
