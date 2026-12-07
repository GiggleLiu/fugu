//! Per-species atomic-property data sheets: shared cell model and reference table.

pub mod cell;
pub mod divalent;
pub mod one_valence;
pub mod polarizability;
pub mod refs;
pub mod rydberg;

#[allow(unused_imports)]
pub use cell::{classify_method, Cell, Method, Reference};
#[allow(unused_imports)]
pub use refs::RefTable;
