//! Verify the constituent photon drives, driven attachment amplitudes and
//! mixed contractions using the full determinant Hamiltonian and dipole.
use super::*;
use crate::dcb::cc::ea::{EaElectric, EaPolarizability};

impl FockSector {
    pub(super) fn direction_action(&self, direction: &[f64], input: &[f64]) -> Vec<f64> {
        let mut out = vec![0.; self.dets.len()];
        for (links, &x) in self.links.iter().zip(direction) {
            for &(dst, src, sign) in links {
                out[dst] += sign * x * input[src];
            }
        }
        out
    }
}

impl FiniteField {
    /// Run the radial electric response once and compare its signed vectors
    /// to their determinant projections before adding the energy contractions.
    pub(in crate::dcb::cc::oracle::ea) fn check_vertices(
        &self,
        radial: &EaElectric<'_, '_>,
        o: &Oracle,
        p_dets: &[u32],
        left: &[f64],
        right: &[f64],
        omega: f64,
    ) -> EaPolarizability {
        let ea = &self.ea;
        let n = ea.dets.len();
        let embed = |x: &[f64]| {
            let mut v = vec![0.; n];
            for (&i, &a) in self.keep.iter().zip(x) {
                v[i] = a;
            }
            v
        };
        let p = |x: &[f64]| self.keep.iter().map(|&i| x[i]).collect::<Vec<_>>();
        let q = |x: &[f64]| {
            let mut v = x.to_vec();
            for &i in &self.keep {
                v[i] = 0.;
            }
            v
        };
        assert!(self.keep.iter().enumerate().all(|(j, &i)| ea.dets[i] == p_dets[j]));
        let (l, r) = (embed(left), embed(right));
        let hr = mul_vec(&ea.h, &r);
        let energy = inner(&l, &hr);
        let dl = mul_vec(&ea.d.transpose().to_owned(), &l);
        let hl = mul_vec(&ea.h.transpose().to_owned(), &l);
        let dr = mul_vec(&ea.d, &r);
        let b = Col::from_fn(self.exc.len(), |k| -self.core.d[(self.exc[k], self.reference)]);
        let shifts = [omega, -omega];
        let fields = shifts.map(|shift| {
            let mut a = self.jac.clone();
            for i in 0..a.nrows() {
                a[(i, i)] -= shift;
            }
            lu_solve_vec(&a, &b).unwrap().iter().copied().collect::<Vec<_>>()
        });
        let xr = fields.each_ref().map(|x| ea.direction_action(x, &r));
        let exterior = xr.each_ref().map(|x| q(x));
        let source = exterior.each_ref().map(|v| {
            let hq = mul_vec(&ea.h, v);
            self.keep.iter().map(|&i| -dr[i] - hq[i]).collect::<Vec<_>>()
        });
        let mut solutions = [vec![0.; n], vec![0.; n]];
        let mut parts = [[0.; 3]; 2];
        let signs = if omega == 0. { 1 } else { 2 };
        let mut call = 0;
        let mut source_error = 0_f64;
        let result = radial
            .response(omega, |sector, rhs, u, terms| {
                let k = call % signs;
                call += 1;
                let rotation = coupled_columns(o, p_dets, sector);
                let expected = mul_vec(&rotation.transpose().to_owned(), &source[k]);
                for (a, b) in expected.iter().zip(rhs) {
                    source_error = source_error.max((a - b).abs());
                }
                for (&i, v) in self.keep.iter().zip(mul_vec(&rotation, u)) {
                    solutions[k][i] += v;
                }
                for (a, b) in parts[k].iter_mut().zip(terms) {
                    *a += b;
                }
            })
            .unwrap();
        close(source_error, 0., 1e-12, "EA photon drive");
        let mut max = [0.0_f64; 4];
        for k in 0..signs {
            let u = &solutions[k];
            let expected = mul_vec(&ea.h, u);
            for (&i, &rhs) in self.keep.iter().zip(&source[k]) {
                max[0] = max[0].max((expected[i] - (energy + shifts[k]) * u[i] - rhs).abs());
            }
            let d = inner(&dl, u);
            let dq = inner(&dl, &exterior[k]);
            let px = embed(&p(&xr[k]));
            let combined: Vec<_> = (0..n).map(|i| u[i] + 0.5 * (exterior[k][i] - px[i])).collect();
            let h = inner(&hl, &q(&ea.direction_action(&fields[1 - k], &combined)));
            for (j, want) in [d, dq, h].into_iter().enumerate() {
                max[j + 1] = max[j + 1].max((parts[k][j] - want).abs());
            }
        }
        for (i, label) in [
            "EA driven residual",
            "EA projected dipole",
            "EA exterior dipole",
            "EA mixed Hamiltonian",
        ]
        .iter()
        .enumerate()
        {
            close(max[i], 0., 1e-11, label);
        }
        eprintln!("EA determinant photons omega={omega} drive {source_error:.3e}, driven/pole/exterior/mixed errors {:.3e} {:.3e} {:.3e} {:.3e}",max[0],max[1],max[2],max[3]);
        result
    }
}
