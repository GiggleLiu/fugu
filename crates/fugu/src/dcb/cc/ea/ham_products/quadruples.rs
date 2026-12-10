//! The 4p3h gradient has six radial contraction patterns, classified by
//! how many particle and hole lines the left and right EA doubles share.
//! An intact pair matches in the basis order. A split pair supplies both
//! ordered legs, with the antisymmetric exchange phase on the second leg.

use super::{group, panels, Row, Shape, Tree, FIELD, H, LEFT, RIGHT};
use crate::dcb::cc::tensor::phase;

#[derive(Clone, Copy)]
enum Pair {
    Split,
    Intact,
    Unchanged,
}

fn exchanged(pair: &Shape) -> (Shape, f64) {
    let Shape::Coupled(children, rank) = pair else { unreachable!() };
    let (Shape::Orbital(a, _), Shape::Orbital(b, _)) = (&children.0, &children.1) else {
        unreachable!()
    };
    let exchange = -phase(f64::from(a.abs() + b.abs() - 1 - rank / 2));
    (Shape::pair(children.1.clone(), children.0.clone(), *rank), exchange)
}

fn order(rows: &[Row], holes: bool, pair: Pair) -> Vec<Row> {
    let slot = if holes { 2 } else { 0 };
    let mut ordered = Vec::with_capacity(rows.len());
    for row in rows {
        let mut direct = row.clone();
        if row.ids[slot] == row.ids[slot + 1] {
            // Both line permutations give the same signed coefficient.
            if !matches!(pair, Pair::Unchanged) {
                direct.weight *= 2.;
            }
        } else if matches!(pair, Pair::Split) {
            let Shape::Coupled(children, rank) = &row.angular else { unreachable!() };
            let mut swapped = row.clone();
            swapped.ids.swap(slot, slot + 1);
            let (a, b, sign) = if holes {
                let (b, sign) = exchanged(&children.1);
                (children.0.clone(), b, sign)
            } else {
                let (a, sign) = exchanged(&children.0);
                (a, children.1.clone(), sign)
            };
            swapped.angular = Shape::pair(a, b, *rank);
            swapped.weight *= sign;
            ordered.push(swapped);
        }
        ordered.push(direct);
    }
    ordered
}

pub(super) fn gradient(rows: [&[Row]; 4], bra: &Tree, ket: &Tree, len: usize) -> Vec<f64> {
    // Bra slots H = [0,1,2,3], L = [4,5,6]. Map ket slots
    // X = [a,b,i,j] and R = [c,d,h] into those slots.
    let mut result = vec![0.; len];
    for (particles, split_particles) in
        [([4, 5, 0, 1], false), ([0, 4, 1, 5], true), ([0, 1, 4, 5], false)]
    {
        let particle_rows = std::array::from_fn::<_, 4, _>(|f| {
            let pair = if split_particles {
                Pair::Split
            } else if f == H || f == LEFT {
                Pair::Intact
            } else {
                Pair::Unchanged
            };
            order(rows[f], false, pair)
        });
        for (holes, split_holes) in [([2, 6, 3], true), ([2, 3, 6], false)] {
            let hole_pair = if split_holes { Pair::Split } else { Pair::Intact };
            let interaction = order(&particle_rows[H], true, hole_pair);
            let field = order(
                &particle_rows[FIELD],
                true,
                if split_holes { Pair::Split } else { Pair::Unchanged },
            );
            let [a, b, c, d] = particles;
            let [i, j, h] = holes;
            let routing = [a, b, i, j, c, d, h];
            let groups = [
                group(&particle_rows[LEFT]),
                group(&field),
                group(&particle_rows[RIGHT]),
                group(&interaction),
            ];
            let values = panels::vector(
                &groups.each_ref().map(Vec::as_slice),
                bra,
                ket,
                Some(&routing),
                FIELD,
                len,
            );
            for (out, value) in result.iter_mut().zip(values) {
                *out += value;
            }
        }
    }
    result
}
