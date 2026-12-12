use super::*;
use crate::angular::clebsch_gordan;
use std::collections::BTreeMap;

type Determinants = BTreeMap<Vec<(usize, i32)>, f64>;

// Append to a sorted Slater determinant at fixed total projection.
fn projected(
    side: &Side,
    state: usize,
    m: i32,
    cache: &mut HashMap<(usize, i32), Determinants>,
) -> Determinants {
    if let Some(v) = cache.get(&(state, m)) {
        return v.clone();
    }
    if state == 0 {
        return [(Vec::new(), 1.)].into_iter().collect();
    }
    let mut v = Determinants::new();
    let n = side.shells(state).len() as f64;
    let half = |k: i32| 0.5 * f64::from(k);
    for p in &side.states[state].parents {
        let j = side.angular[p.orb];
        let k = side.j(p.parent);
        for s in (-j..=j).step_by(2) {
            if (m - s).abs() > k {
                continue;
            }
            let cg = clebsch_gordan(
                half(k),
                half(m - s),
                half(j),
                half(s),
                half(side.j(state)),
                half(m),
            );
            for (mut det, w) in projected(side, p.parent, m - s, cache) {
                let label = (p.orb, s);
                let Err(pos) = det.binary_search(&label) else {
                    continue;
                };
                let sign = if (det.len() - pos).is_multiple_of(2) { 1. } else { -1. };
                det.insert(pos, label);
                *v.entry(det).or_default() += sign * cg * p.weight * w / n;
            }
        }
    }
    cache.insert((state, m), v.clone());
    v
}

#[test]
fn test_four_and_five_fermion_parents_span_the_determinants() {
    let mut s = Side::from_angular(vec![5, 3, 1]);
    for (shells, dimension) in [
        (vec![0, 0, 0, 0], 15),
        (vec![0, 0, 1, 1], 90),
        (vec![0, 0, 1, 2], 120),
        (vec![0, 0, 0, 0, 0], 6),
        (vec![0, 0, 0, 1, 1], 120),
        (vec![1, 1, 1, 1, 1], 0),
    ] {
        s.ensure(&shells);
        let ids = s.blocks[&shells].clone();
        assert_eq!(ids.iter().map(|&i| s.j(i) + 1).sum::<i32>(), dimension);
        let mut cache = HashMap::new();
        let mut previous: Vec<(i32, Determinants)> = Vec::new();
        for id in ids {
            let j = s.j(id);
            let v = projected(&s, id, j, &mut cache);
            assert!((v.values().map(|c| c * c).sum::<f64>() - 1.).abs() < 1e-11);
            for (k, w) in &previous {
                if *k == j {
                    let overlap: f64 = v.iter().map(|(det, c)| c * w.get(det).unwrap_or(&0.)).sum();
                    assert!(overlap.abs() < 1e-11);
                }
            }
            previous.push((j, v));
            for &orb in &shells {
                for (parent, w) in s.remove(id, orb) {
                    assert!(s.add(parent, orb).contains(&(id, w)));
                }
            }
        }
    }
}
