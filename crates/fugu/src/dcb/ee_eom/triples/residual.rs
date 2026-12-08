//! The reference singles and doubles residuals enter the literal Hbar R
//! moment through R Hbar |0>. Keeping these terms also accounts for the
//! nonzero residual at the stopping tolerance of the core solver.

use super::exterior::{add, shuffle, Doubles, Field, StringTerm};
use std::collections::HashMap;

pub(super) struct Residual {
    pub singles: Field<2>,
    pub doubles: Field<4>,
    // One- and two-line substitutions still to be applied to T2.
    one: Vec<Vec<f64>>,
    two: HashMap<[usize; 2], Field<2>>,
}

impl Residual {
    pub fn new(n: usize) -> Self {
        Self {
            singles: Field::new(),
            doubles: Field::new(),
            one: vec![vec![0.; n]; n],
            two: HashMap::new(),
        }
    }

    pub fn accumulate(&mut self, op: StringTerm, coefficient: f64, t: &Doubles) {
        let v = op.sign * coefficient;
        if v == 0. {
            return;
        }
        let [a, b, c, d] = op.d;
        let [x, y, z, w] = op.c;
        match (op.nc, op.nd) {
            (2, 0) => add(&mut self.singles, [x, y], v),
            (4, 0) => add(&mut self.doubles, [x, y, z, w], v),
            (1, 1) => self.one[a][x] += v,
            (2, 2) => {
                // Consume the Coulomb ladder here so the four-virtual
                // magnetic tensor never has to be stored.
                if let Some(row) = t.second.get(&[a, b]) {
                    for &([p, q], dt) in row {
                        add(&mut self.doubles, [x, y, p, q], v * dt);
                    }
                }
            }
            (0, 2) => {
                if let Some(row) = t.second.get(&[a, b]) {
                    for &(rest, dt) in row {
                        add(&mut self.singles, rest, v * dt);
                    }
                }
            }
            (1, 3) => {
                if let Some(row) = t.third.get(&[a, b, c]) {
                    for &(rest, dt) in row {
                        add(&mut self.singles, [x, rest], v * dt);
                    }
                }
            }
            (0, 4) => {
                // Each of the seven unordered bipartitions of the four
                // derivatives connects the interaction to both T2 factors.
                let ids = [a, b, c, d];
                for j in 0..4 {
                    let three = std::array::from_fn(|k| ids[k + usize::from(k >= j)]);
                    let s = shuffle::<4>(15 ^ (1 << j));
                    if let Some(row) = t.third.get(&three) {
                        for &(rest, dt) in row {
                            self.one[ids[j]][rest] += s * v * dt;
                        }
                    }
                }
                for j in 1..4 {
                    let mask = 1 | (1 << j);
                    let left = [ids[0], ids[j]];
                    let mut rest = (1..4).filter(|&k| k != j).map(|k| ids[k]);
                    let right = [rest.next().unwrap(), rest.next().unwrap()];
                    let s = shuffle::<4>(mask);
                    if let Some(row) = t.second.get(&left) {
                        let target = self.two.entry(right).or_default();
                        for &(pair, dt) in row {
                            *target.entry(pair).or_default() += s * v * dt;
                        }
                    }
                }
            }
            _ => {}
        }
    }

    pub fn finish(&mut self, t: &Doubles) {
        for (d, row) in self.one.iter().enumerate() {
            for (c, &v) in row.iter().enumerate().filter(|(_, v)| **v != 0.) {
                for &([x, y, z], dt) in &t.first[d] {
                    add(&mut self.doubles, [c, x, y, z], v * dt);
                }
            }
        }
        for (ds, cs) in &self.two {
            if let Some(row) = t.second.get(ds) {
                for (&[a, b], &v) in cs {
                    for &([x, y], dt) in row {
                        add(&mut self.doubles, [a, b, x, y], v * dt);
                    }
                }
            }
        }
        self.one.clear();
        self.two.clear();
    }
}
