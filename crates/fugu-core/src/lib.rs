//! Core math, physical constants, nuclear tables, radial solvers, provenance, and disk cache
//! primitives shared across the `fugu` workspace.

#[cfg(not(target_arch = "wasm32"))]
pub mod par {
    pub use rayon::join;
    pub use rayon::prelude::*;
}

#[cfg(target_arch = "wasm32")]
pub mod par {
    pub trait ParSliceExt<T> {
        fn par_iter(&self) -> std::slice::Iter<'_, T>;
    }
    impl<T> ParSliceExt<T> for [T] {
        fn par_iter(&self) -> std::slice::Iter<'_, T> {
            self.iter()
        }
    }
    pub trait IntoParIterExt: IntoIterator + Sized {
        fn into_par_iter(self) -> Self::IntoIter {
            self.into_iter()
        }
    }
    impl<I: IntoIterator> IntoParIterExt for I {}
    pub trait ParIterExt: Iterator + Sized {
        fn flat_map_iter<U, F>(self, f: F) -> std::iter::FlatMap<Self, U, F>
        where
            U: IntoIterator,
            F: FnMut(Self::Item) -> U,
        {
            self.flat_map(f)
        }
    }
    impl<I: Iterator> ParIterExt for I {}

    pub fn join<A, B, RA, RB>(a: A, b: B) -> (RA, RB)
    where
        A: FnOnce() -> RA,
        B: FnOnce() -> RB,
    {
        (a(), b())
    }
}

pub mod angular;
pub mod constants;
pub mod disk_cache;
pub mod fedvr;
pub mod linalg;
pub mod method;
pub mod nuclear_data;
pub mod nucleus;
pub mod numerics;
pub mod numerov;
pub mod provenance;
pub mod seaton;

pub use method::Method;
pub use provenance::ModelDiscrepancyStatus;
