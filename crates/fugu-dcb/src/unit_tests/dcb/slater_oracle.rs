//! Test-only electron strings and literal finite exponentials shared by the IP and EE oracles.
use std::collections::BTreeMap;

use super::all_order::{CcsdCore, CoulombSpace};
use crate::angular::{ck_j, phase_f, wigner3j};
use crate::dcb::{
    all_order::{solve_ccsd_core, ActiveOrb, LccsdConfig},
    breit::{
        breit_substate_integral, reduced_nabla_matrix_element, reduced_shabaev_recoil_d,
        spinor_phase_sl, BreitMode,
    },
    bspline::{BSplineGrid, DiracSpinor},
    dirac_fock::{DcbConfig, DiracFockAtom},
    RecoilMode,
};

pub(super) type State = BTreeMap<u32, f64>;

#[derive(Clone, Copy)]
pub(super) struct SpinOrbital {
    pub(super) radial: usize,
    pub(super) position: usize,
    pub(super) j: f64,
    pub(super) m2: i32,
}

// The listed operators act in right-to-left order; true creates an electron.
pub(super) fn act<const N: usize>(
    mut mask: u32,
    operators: [(usize, bool); N],
) -> Option<(u32, f64)> {
    let mut parity = 0;
    for (p, create) in operators {
        let bit = 1 << p;
        if (mask & bit != 0) == create {
            return None;
        }
        parity ^= (mask & (bit - 1)).count_ones();
        mask ^= bit;
    }
    Some((mask, if parity % 2 == 0 { 1.0 } else { -1.0 }))
}

#[derive(Clone, Copy, Debug)]
pub(super) enum Term {
    One(usize, usize),
    Two(usize, usize, usize, usize),
}

impl Term {
    pub(super) fn apply(self, mask: u32) -> Option<(u32, f64)> {
        match self {
            Self::One(p, q) => act(mask, [(q, false), (p, true)]),
            Self::Two(p, q, r, s) => act(mask, [(r, false), (s, false), (q, true), (p, true)]),
        }
    }

    fn adjoint(self) -> Self {
        match self {
            Self::One(p, q) => Self::One(q, p),
            Self::Two(p, q, r, s) => Self::Two(r, s, p, q),
        }
    }
}

pub(super) fn apply(terms: &[(Term, f64)], state: &State) -> State {
    let mut out = State::new();
    for (&mask, &amplitude) in state {
        for &(term, coefficient) in terms {
            if let Some((det, sign)) = term.apply(mask) {
                *out.entry(det).or_default() += sign * coefficient * amplitude;
            }
        }
    }
    out
}

pub(super) fn exponential(
    terms: &[(Term, f64)],
    state: &State,
    reference: u32,
    max_holes: u32,
) -> State {
    let mut total = state.clone();
    let mut term = state.clone();
    for k in 1..=reference.count_ones() {
        term = apply(terms, &term);
        term.retain(|&mask, _| (reference & !mask).count_ones() <= max_holes);
        if term.is_empty() {
            break;
        }
        for (&det, value) in &mut term {
            *value /= k as f64;
            *total.entry(det).or_default() += *value;
        }
    }
    total
}

pub(super) fn dot(left: &State, right: &State) -> f64 {
    left.iter().map(|(d, l)| l * right.get(d).unwrap_or(&0.0)).sum()
}

// Undo the particle-hole tensor coupling with the two Wigner-Eckart 3-j factors.
pub(super) fn expand(
    orbitals: [SpinOrbital; 4],
    k_max: usize,
    reduced: impl Fn(usize) -> f64,
) -> f64 {
    let [p, q, r, s] = orbitals;
    if p.m2 + q.m2 != r.m2 + s.m2 {
        return 0.0;
    }
    let projection = (q.m2 - s.m2) / 2;
    let m = |o: SpinOrbital| o.m2 as f64 * 0.5;
    let mut result = 0.0;
    for k in projection.unsigned_abs() as usize..=k_max {
        let value = reduced(k);
        if value == 0.0 {
            continue;
        }
        let rank = k as f64;
        let mu = projection as f64;
        let phase = (p.j - m(p) + q.j - m(q) + rank - mu).round() as i32;
        result += (-1.0_f64).powi(phase)
            * wigner3j(p.j, rank, r.j, -m(p), -mu, m(r))
            * wigner3j(q.j, rank, s.j, -m(q), mu, m(s))
            * value;
    }
    result
}

pub(super) fn breit_fixture(
    z: u32,
    mass: u32,
    n_core: u32,
    l_max: usize,
    n_virt: usize,
    mode: BreitMode,
    recoil: RecoilMode,
) -> (DiracFockAtom, CoulombSpace, LccsdConfig) {
    let mut radial = DcbConfig::coulomb_only(z, Some(mass), z - n_core);
    radial.n_spans = 16;
    radial.order_k = 7;
    radial.n_gauss = 18;
    radial.r_max = 24.0;
    radial.l_max = l_max;
    radial.breit_mode = mode;
    radial.breit_in_scf = mode != BreitMode::None;
    radial.recoil_mode = recoil;
    radial.recoil_in_scf = recoil != RecoilMode::None;
    let df = DiracFockAtom::solve(radial);
    let (recoil_mode, recoil_mass_me) = df.correlated_recoil();
    assert!(df.scf_converged, "DF residual {:.3e}", df.scf_final_dv);
    let cfg = LccsdConfig {
        l_max,
        n_virt_per_kappa: n_virt,
        k_max: 2 * l_max + 1,
        breit_mode: mode,
        recoil_mode,
        recoil_mass_me,
        kernel_rank_tol: 1e-15,
        max_iters: 160,
        tol: 5e-14,
        ..Default::default()
    };
    let cs = CoulombSpace::build(&df, &cfg);
    (df, cs, cfg)
}

pub(super) fn breit_core(cs: &CoulombSpace, cfg: &LccsdConfig) -> CcsdCore {
    let cc = solve_ccsd_core(cs, cfg);
    assert!(cc.is_converged(), "CCSD residual {:.3e}", cc.core.final_residual);
    cc
}

pub(super) fn radial_spinor(o: &ActiveOrb) -> DiracSpinor {
    DiracSpinor {
        n: o.n,
        kappa: o.kappa,
        l: o.l,
        j: o.j,
        energy_au: o.energy_au,
        p: o.p.clone(),
        q: o.q.clone(),
        dp_plus: o.dp_plus.clone(),
        dq_minus: o.dq_minus.clone(),
        coeffs: Vec::new(),
    }
}

/// Substate Hamiltonian of the discrete no-pair basis. The Coulomb operator is
/// the positive spectral part of the weighted radial kernel, evaluated without
/// active-pair compression. Gaunt and retardation use direct substate quadrature,
/// and recoil contracts the two rank-one tensor operators in magnetic substates.
pub(super) struct SubstateIntegrals<'a> {
    grid: &'a BSplineGrid,
    mode: BreitMode,
    spinors: Vec<DiracSpinor>,
    coulomb: Vec<colmat::Mat<f64>>,
    recoil: Option<RecoilIntegrals>,
}

pub(super) struct RecoilIntegrals {
    p: colmat::Mat<f64>,
    d: colmat::Mat<f64>,
    inverse_mass: f64,
}

impl RecoilIntegrals {
    pub(super) fn new(df: &DiracFockAtom, cs: &CoulombSpace, spinors: &[DiracSpinor]) -> Self {
        let n = spinors.len();
        let matrix = |reduced: &dyn Fn(&DiracSpinor, &DiracSpinor) -> f64| {
            colmat::Mat::from_fn(n, n, |a, c| {
                let (a, c) = (&spinors[a], &spinors[c]);
                0.5 * (reduced(a, c) - phase_f(a.j - c.j) * reduced(c, a))
            })
        };
        let p = matrix(&|a, c| reduced_nabla_matrix_element(&df.grid, a, c));
        let d = if cs.recoil_mode() == RecoilMode::RelativisticShabaev {
            matrix(&|a, c| reduced_shabaev_recoil_d(&df.grid, df.cfg.z, a, c))
        } else {
            colmat::Mat::zeros(n, n)
        };
        Self { p, d, inverse_mass: cs.recoil_mass_me().recip() }
    }

    pub(super) fn x1(&self, [a, b, c, d]: [usize; 4]) -> f64 {
        let (ac, bd) = ((a, c), (b, d));
        self.inverse_mass
            * (self.p[ac] * self.p[bd] - 0.5 * (self.d[ac] * self.p[bd] + self.p[ac] * self.d[bd]))
    }

    pub(super) fn substate(&self, [a, b, c, d]: [SpinOrbital; 4]) -> f64 {
        let angular = |l: SpinOrbital, r: SpinOrbital, m: i32| {
            phase_f(l.j - 0.5 * f64::from(l.m2))
                * wigner3j(
                    l.j,
                    1.0,
                    r.j,
                    -0.5 * f64::from(l.m2),
                    f64::from(m),
                    0.5 * f64::from(r.m2),
                )
        };
        let m = (b.m2 - d.m2) / 2;
        if a.m2 + b.m2 != c.m2 + d.m2 || m.abs() > 1 {
            return 0.0;
        }
        -phase_f(f64::from(m))
            * angular(a, c, -m)
            * angular(b, d, m)
            * self.x1([a.radial, b.radial, c.radial, d.radial])
    }
}

impl<'a> SubstateIntegrals<'a> {
    pub(super) fn new(df: &'a DiracFockAtom, cs: &CoulombSpace, spinors: Vec<DiracSpinor>) -> Self {
        let n = spinors.len();
        let rho = colmat::Mat::from_fn(df.grid.n_quad(), n * n, |i, pair| {
            let (a, c) = (&spinors[pair / n], &spinors[pair % n]);
            a.p[i] * c.p[i] + a.q[i] * c.q[i]
        });
        let coulomb = df
            .coulomb_low_rank_factors(cs.k_max, 1e-15)
            .iter()
            .map(|kernel| crate::linalg::matmul_tr_a(kernel, &rho))
            .collect();
        let recoil = (cs.recoil_mode() != RecoilMode::None && cs.recoil_mass_me() > 0.0)
            .then(|| RecoilIntegrals::new(df, cs, &spinors));
        Self { grid: &df.grid, mode: cs.breit_mode(), spinors, coulomb, recoil }
    }

    pub(super) fn integral(&self, substates: [SpinOrbital; 4]) -> f64 {
        let [ia, ib, ic, id] = substates.map(|o| o.radial);
        let [a, b, c, d] = substates.map(|o| &self.spinors[o.radial]);
        let [ma, mb, mc, md] = substates.map(|o| o.m2);
        if ma + mb != mc + md || (a.l + b.l + c.l + d.l) % 2 != 0 {
            return 0.0;
        }
        let n = self.spinors.len();
        let m = f64::from(mb - md) / 2.0;
        let sign = (-1.0_f64).powi((a.j + b.j - f64::from(ma + mb) / 2.0 - m) as i32);
        let mut coulomb = 0.0;
        for k in (m.abs() as usize)..=(a.j + c.j).min(b.j + d.j) as usize {
            let w = ck_j(a.l, a.j, c.l, c.j, k)
                * ck_j(b.l, b.j, d.l, d.j, k)
                * wigner3j(a.j, k as f64, c.j, -f64::from(ma) / 2.0, -m, f64::from(mc) / 2.0)
                * wigner3j(b.j, k as f64, d.j, -f64::from(mb) / 2.0, m, f64::from(md) / 2.0);
            if w != 0.0 {
                let factors = &self.coulomb[k];
                let ac = crate::linalg::mat_col_as_slice(factors, ia * n + ic);
                let bd = crate::linalg::mat_col_as_slice(factors, ib * n + id);
                coulomb += sign * w * ac.iter().zip(bd).map(|(x, y)| x * y).sum::<f64>();
            }
        }
        let recoil = self.recoil.as_ref().map_or(0.0, |r| r.substate(substates));
        if self.mode == BreitMode::None {
            return coulomb + recoil;
        }
        let (g, t) = breit_substate_integral(self.grid, a, ma, b, mb, c, mc, d, md);
        let phase = [a, b, c, d].iter().map(|o| spinor_phase_sl(o.kappa)).product::<f64>();
        coulomb
            + recoil
            + phase * (g + if self.mode == BreitMode::FullStaticBreit { t } else { 0.0 })
    }
}

pub(super) struct Oracle {
    pub(super) orbitals: Vec<SpinOrbital>,
    pub(super) core: Vec<usize>,
    pub(super) virtuals: Vec<usize>,
    pub(super) reference: u32,
    pub(super) hn: Vec<(Term, f64)>,
    pub(super) constant: f64,
    pub(super) cluster: Vec<(Term, f64)>,
    pub(super) minus_adjoint: Vec<(Term, f64)>,
}

impl Oracle {
    pub(super) fn new(cs: &CoulombSpace, cc: &CcsdCore) -> Self {
        Self::with_integrals(cs, cc, |os| {
            let [a, b, c, d] = os.map(|o| o.radial);
            expand(os, cs.k_max, |k| cs.x_k(k, a, b, c, d))
        })
    }

    pub(super) fn with_breit(df: &DiracFockAtom, cs: &CoulombSpace, cc: &CcsdCore) -> Self {
        let ints = SubstateIntegrals::new(df, cs, cs.orbs.iter().map(radial_spinor).collect());
        // Electron interchange and Hermiticity identify equivalent real integrals.
        let mut cache = BTreeMap::new();
        Self::with_integrals(cs, cc, |os| {
            let [a, b, c, d] = os.map(|o| (o.radial, o.m2));
            let key =
                [[a, b, c, d], [b, a, d, c], [c, d, a, b], [d, c, b, a]].into_iter().min().unwrap();
            *cache.entry(key).or_insert_with(|| ints.integral(os))
        })
    }

    fn with_integrals(
        cs: &CoulombSpace,
        cc: &CcsdCore,
        mut integral: impl FnMut([SpinOrbital; 4]) -> f64,
    ) -> Self {
        let mut orbitals = Vec::new();
        let mut core = Vec::new();
        let mut virtuals = Vec::new();
        for o in &cs.orbs {
            let (radials, spins) = if o.is_core {
                (&cs.core_indices, &mut core)
            } else {
                (&cs.virt_indices, &mut virtuals)
            };
            let position = radials.iter().position(|&i| i == o.idx).unwrap();
            let j2 = (o.j * 2.0).round() as i32;
            for m2 in (-j2..=j2).step_by(2) {
                spins.push(orbitals.len());
                orbitals.push(SpinOrbital { radial: o.idx, position, j: o.j, m2 });
            }
        }
        let count = orbitals.len();
        assert!(count <= u32::BITS as usize);
        let reference = core.iter().fold(0, |mask, &p| mask | (1 << p));
        let mut g = |p, q, r, s| {
            integral([p, q, r, s].map(|a: usize| orbitals[a]))
                - integral([p, q, s, r].map(|a: usize| orbitals[a]))
        };
        let raw_t = |p: usize, q: usize, r: usize, s: usize| {
            let os = [p, q, r, s].map(|a| orbitals[a]);
            let [a, b, i, j] = os.map(|o| o.position);
            expand(os, cs.k_max, |k| cc.core.t2.get(k, i, j, a, b))
        };
        let energy = |p: usize| cs.orbs[orbitals[p].radial].energy_au;

        // Convert the normal-ordered canonical Hamiltonian to bare electron strings.
        let mut constant = -core.iter().map(|&i| energy(i)).sum::<f64>();
        let mut hn = Vec::new();
        for &i in &core {
            for &j in &core {
                constant += 0.5 * g(i, j, i, j);
            }
        }
        for p in 0..count {
            for q in 0..count {
                let fock = if p == q { energy(p) } else { 0.0 };
                let h = fock - core.iter().map(|&i| g(p, i, q, i)).sum::<f64>();
                if h != 0.0 {
                    hn.push((Term::One(p, q), h));
                }
            }
            for q in p + 1..count {
                for r in 0..count {
                    for s in r + 1..count {
                        let value = g(p, q, r, s);
                        if value != 0.0 {
                            hn.push((Term::Two(p, q, r, s), value));
                        }
                    }
                }
            }
        }

        let mut cluster = Vec::new();
        for (a_pos, &a) in virtuals.iter().enumerate() {
            for (i_pos, &i) in core.iter().enumerate() {
                let (oa, oi) = (orbitals[a], orbitals[i]);
                if oa.m2 == oi.m2 && cs.orbs[oa.radial].kappa == cs.orbs[oi.radial].kappa {
                    let t = cc.core.t1[oi.position * cs.virt_indices.len() + oa.position];
                    if t != 0.0 {
                        cluster.push((Term::One(a, i), t));
                    }
                }
                for &b in &virtuals[a_pos + 1..] {
                    for &j in &core[i_pos + 1..] {
                        let t = raw_t(a, b, i, j) - raw_t(a, b, j, i);
                        if t != 0.0 {
                            cluster.push((Term::Two(a, b, i, j), t));
                        }
                    }
                }
            }
        }
        let minus_adjoint = cluster.iter().map(|&(op, t)| (op.adjoint(), -t)).collect();
        Self { orbitals, core, virtuals, reference, hn, constant, cluster, minus_adjoint }
    }

    pub(super) fn dressed_bra(&self, det: u32) -> State {
        let bra = exponential(&self.minus_adjoint, &State::from([(det, 1.0)]), self.reference, 2);
        let mut h_bra = apply(&self.hn, &bra);
        for (&d, &v) in &bra {
            *h_bra.entry(d).or_default() += self.constant * v;
        }
        h_bra
    }

    pub(super) fn dressed_ket(&self, det: u32) -> State {
        // A two-body H can remove at most two holes before projection against a singles/doubles bra.
        exponential(&self.cluster, &State::from([(det, 1.0)]), self.reference, 4)
    }

    pub(super) fn spin(&self, radial: usize, m2: i32) -> usize {
        self.orbitals.iter().position(|o| o.radial == radial && o.m2 == m2).unwrap()
    }
}
