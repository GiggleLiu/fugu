use fugu::dcb::hyperfine::{a_mhz, reduced_m1, UniformBall};
use fugu::{DcbConfig, DiracFockAtom};
#[path = "../../../data/hyperfine_isotopes.rs"]
mod hyperfine_isotopes;
use hyperfine_isotopes::ISOTOPES;

#[test]
fn test_isotope_df_constants_have_the_observed_sign_and_scale() {
    // Correlation supplies a substantial fraction of A for these levels;
    // the signed DF/experiment ratio is only a coarse unit and state check.
    for atom in ISOTOPES {
        let mut cfg = DcbConfig::coulomb_only(atom.z, Some(atom.mass), atom.net_core_charge);
        cfg.r_max = 35.0;
        cfg.n_spans = 28;
        cfg.order_k = 7;
        cfg.n_gauss = 9;
        cfg.l_max = 1; // The solver also builds all occupied core channels.
        let df = DiracFockAtom::solve(cfg);
        assert!(df.scf_converged, "{} SCF residual {}", atom.species, df.scf_final_dv);
        let ball = UniformBall::from_nuclear_model(&df.cfg.nuclear);
        for &(label, kappa, experiment) in atom.levels {
            let v = &df.spectrum[&kappa][df.n_core_by_kappa[&kappa]];
            let predicted = a_mhz(reduced_m1(&df, v, v, ball), v.j, atom.spin, atom.moment_nm);
            let ratio = predicted / experiment;
            assert!(
                (0.35..0.95).contains(&ratio),
                "{} {label}: DF {predicted} MHz, measured {experiment} MHz",
                atom.species
            );
        }
    }
}
