//! Double electron attachment (DEA-EOM-CCSD / FS-CCSD(2,0)) on a spherical closed-shell CCSD
//! reference `X^{2+}` in normalized `2p + 3p1h` coordinates.
//!
//! All low-lying two-valence states (`ns^2`, `nsnp`, `nsnd`, `np^2`, `(n-1)d^2`, and core-excited
//! `3p1h` perturbers such as `4f^{13} 5d 6s^2`) are treated on equal footing as biorthogonal
//! eigenstates of a single similarity-transformed Hamiltonian `Hbar = exp(-T) H exp(T)`, with
//! E1, E2, M1, and Lande `g_J` matrix elements evaluated consistently via `Obar = exp(-T) O exp(T)`.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

/// Fast deterministic non-cryptographic hasher (`FxHasher` multiply-xor-rotate) for internal
/// DEA lookup maps (`(usize, i32)`, `u64` float-bit keys, angular-factor keys).
#[derive(Default)]
pub(in crate::dcb) struct FxHasher {
    hash: u64,
}

impl FxHasher {
    const K: u64 = 0x517cc1b727220a95;

    #[inline]
    fn add_u64(&mut self, word: u64) {
        self.hash = (self.hash.rotate_left(5) ^ word).wrapping_mul(Self::K);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }

    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        while bytes.len() >= 8 {
            let mut buf = [0u8; 8];
            buf.copy_from_slice(&bytes[..8]);
            self.add_u64(u64::from_ne_bytes(buf));
            bytes = &bytes[8..];
        }
        if bytes.len() >= 4 {
            let mut buf = [0u8; 4];
            buf.copy_from_slice(&bytes[..4]);
            self.add_u64(u64::from(u32::from_ne_bytes(buf)));
            bytes = &bytes[4..];
        }
        for &b in bytes {
            self.add_u64(u64::from(b));
        }
    }

    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.add_u64(u64::from(i));
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add_u64(u64::from(i));
    }

    #[inline]
    fn write_i32(&mut self, i: i32) {
        self.add_u64(i as u64);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add_u64(i);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add_u64(i as u64);
    }
}

pub(in crate::dcb) type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;

mod electric;
pub(super) mod hamiltonian;
pub(super) mod hole_coupling;
mod operator;

pub use electric::{DeaElectric, DeaMagicWavelength, DeaStatePolarizability};
pub(in crate::dcb) use hamiltonian::{bare_2p_ci_eigenstates_with, DeaHoleContext};
pub use hamiltonian::{DeaHamiltonian, DeaPair, DeaRightRoot, DeaRoot, DeaTriple};
pub(in crate::dcb) use operator::bare_2p_reduced_transition;
#[doc(hidden)]
pub use operator::{bare_2p_reduced_expectation, coherent_2p_virtual_1rdm};
pub(crate) use operator::{biorthogonal_reduced_magnitude, BraFoldedCache};
pub use operator::{
    DeaCoreFieldResponse, DeaCoreFieldSolution, DeaCoreFieldWorkspace, DeaRelaxedMomentBatch,
    DeaTransitionDensity, DressedDeaOperator,
};
