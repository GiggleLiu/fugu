//! Coefficient of each ground T3 amplitude in L [Hbar, T3] R.
//!
//! T3 acting to the left of Hbar cannot land in SD. To its right only T3 R1
//! can return to SD, by double de-excitation into L2. The double de-excitation
//! block is the bare antisymmetrized Coulomb integral at every cluster rank.

use super::super::{basis::Excitation, EeSector};

fn pair(low: usize, high: usize) -> usize {
    high * (high - 1) / 2 + low
}

/// Antisymmetric doubles tensor A and its contractions with one or both
/// indices of R1. double[i j, a b] stores only i<j and a<b.
struct ContractedDoubles {
    double: Vec<f64>,
    particle_trace: Vec<f64>,
    trace: Vec<f64>,
    nh: usize,
    nv: usize,
    hpairs: usize,
    vpairs: usize,
}

impl ContractedDoubles {
    fn new(nh: usize, nv: usize) -> Self {
        let hpairs = nh * (nh - 1) / 2;
        let vpairs = nv * (nv - 1) / 2;
        Self {
            double: vec![0.0; hpairs * vpairs],
            particle_trace: vec![0.0; nh * hpairs * nv],
            trace: vec![0.0; nh * nv],
            nh,
            nv,
            hpairs,
            vpairs,
        }
    }

    fn insert(&mut self, i: usize, j: usize, a: usize, b: usize, value: f64, r: &[f64]) {
        if value == 0.0 {
            return;
        }
        let ij = pair(i, j);
        self.double[ij * self.vpairs + pair(a, b)] = value;
        // U[x,ij,b] = sum_a R[x,a] A[ij,ab].
        for x in 0..self.nh {
            let offset = (x * self.hpairs + ij) * self.nv;
            self.particle_trace[offset + b] += r[x * self.nv + a] * value;
            self.particle_trace[offset + a] -= r[x * self.nv + b] * value;
        }
        self.trace[j * self.nv + b] += r[i * self.nv + a] * value;
        self.trace[j * self.nv + a] -= r[i * self.nv + b] * value;
        self.trace[i * self.nv + b] -= r[j * self.nv + a] * value;
        self.trace[i * self.nv + a] += r[j * self.nv + b] * value;
    }
}

pub(super) struct Feedback {
    integral: ContractedDoubles,
    left: ContractedDoubles,
}

impl Feedback {
    pub(super) fn new(sector: &EeSector<'_>, right: &[f64], left: &[f64]) -> Self {
        let nh = sector.basis.spin.occ.len();
        let nv = sector.basis.spin.vir.len();
        let mut singles = vec![0.0; nh * nv];
        for (&ex, &r) in sector.basis.dets.iter().zip(right) {
            if let Excitation::Single { i, a } = ex {
                singles[i * nv + a] = r;
            }
        }
        let mut lambda = ContractedDoubles::new(nh, nv);
        for (&ex, &l) in sector.basis.dets.iter().zip(left) {
            if let Excitation::Double { i, j, a, b } = ex {
                lambda.insert(i, j, a, b, l, &singles);
            }
        }
        let mut integral = ContractedDoubles::new(nh, nv);
        for j in 1..nh {
            for i in 0..j {
                for b in 1..nv {
                    for a in 0..b {
                        let g = sector.action.v.bare(i, j, nh + a, nh + b);
                        integral.insert(i, j, a, b, g, &singles);
                    }
                }
            }
        }
        Self { integral, left: lambda }
    }

    pub(super) fn coefficient(&self, holes: [usize; 3], particles: [usize; 3]) -> f64 {
        let (g, l) = (&self.integral, &self.left);
        let mut sum = 0.0;
        // (G ∧ L2) is a quadruple de-excitation. The external R1 hole
        // and particle can each fall in either factor. Cyclic choices of
        // the other indices antisymmetrize the three free holes and particles.
        for ih in 0..3 {
            let [i, j, k] = [holes[ih], holes[(ih + 1) % 3], holes[(ih + 2) % 3]];
            let jk = pair(j.min(k), j.max(k));
            let sh = if j < k { 1.0 } else { -1.0 };
            for av in 0..3 {
                let [a, b, c] = [particles[av], particles[(av + 1) % 3], particles[(av + 2) % 3]];
                let bc = pair(b.min(c), b.max(c));
                let sign = if b < c { sh } else { -sh };
                let d = jk * g.vpairs + bc;
                let mut v =
                    g.trace[i * g.nv + a] * l.double[d] + l.trace[i * g.nv + a] * g.double[d];
                for x in 0..g.nh {
                    if x == i {
                        continue;
                    }
                    let d = pair(x.min(i), x.max(i)) * g.vpairs + bc;
                    let u = (x * g.hpairs + jk) * g.nv + a;
                    let cross =
                        g.double[d] * l.particle_trace[u] + l.double[d] * g.particle_trace[u];
                    v += if x < i { cross } else { -cross };
                }
                sum += sign * v;
            }
        }
        sum
    }
}
