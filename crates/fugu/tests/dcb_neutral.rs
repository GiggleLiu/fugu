//! Neutral closed-shell four-component Dirac-Fock reference calculations.

use fugu::{DcbConfig, DiracFockAtom};

#[test]
fn neutral_dcb_qed_scf_clock_references_converge() {
    for (z, a) in [(2, 4), (4, 9), (12, 24), (20, 40), (38, 88), (48, 114), (70, 174), (80, 200)] {
        let mut cfg = DcbConfig::standard(z, Some(a), 0);
        cfg.l_max = 3;
        cfg.n_spans = 32;
        cfg.r_max = 26.0;
        let df = DiracFockAtom::solve(cfg);
        let occupied: u32 = df.core_orbitals.iter().map(|o| 2 * o.kappa.unsigned_abs()).sum();
        eprintln!(
            "neutral DCB+QED Z={z} A={a} iterations={} residual={:.3e}",
            df.scf_iterations, df.scf_final_dv
        );
        assert_eq!(occupied, z);
        assert!(df.scf_converged && df.scf_final_dv < 1.0e-10, "Z={z}, A={a}");
        assert!(
            df.core_orbitals.iter().all(|o| o.energy_au < 0.0),
            "unbound occupied spinor at Z={z}"
        );
    }
}
