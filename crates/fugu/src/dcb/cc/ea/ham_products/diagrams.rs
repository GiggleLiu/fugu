//! The Hamiltonian can remove one or two particle-hole pairs, or replace one
//! constituent of an EA pair by a three-leg mixed Coulomb vertex.

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Vertex {
    Scalar(usize),
    Replace(usize),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct Diagram {
    pub vertex: Vertex,
    pub left: usize,
    pub field: usize,
    pub right: usize,
}

pub(super) fn diagrams(capacity: usize) -> Vec<Diagram> {
    let mut terms = Vec::new();
    if capacity >= 2 {
        for (field, right) in [(0, 1), (1, 0)] {
            terms.push(Diagram { vertex: Vertex::Scalar(1), left: 0, field, right });
            terms.push(Diagram { vertex: Vertex::Scalar(0), left: 1, field, right });
            for slot in 0..3 {
                terms.push(Diagram { vertex: Vertex::Replace(slot), left: 1, field, right });
            }
        }
    }
    if capacity >= 3 {
        terms.push(Diagram { vertex: Vertex::Scalar(1), left: 1, field: 1, right: 1 });
    }
    terms
}
