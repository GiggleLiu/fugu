use super::*;
use crate::DcbConfig;

#[test]
fn test_complete_active_space_has_zero_static_brueckner_remainder() {
    for (species, z, mass) in [("7Li", 3, 7), ("23Na", 11, 23)] {
        let mut cfg = DcbConfig::coulomb_only(z, Some(mass), 1);
        cfg.l_max = 1;
        cfg.r_max = 40.;
        cfg.n_spans = 12;
        cfg.order_k = 6;
        cfg.n_gauss = 8;
        let df = DiracFockAtom::solve(cfg);
        let sigma = SigmaInfConfig {
            l_max: df.cfg.l_max,
            n_virt_per_kappa: usize::MAX,
            n_brueckner_orbs: usize::MAX,
            n_omega: 12,
            ..Default::default()
        };
        let cc = LccsdConfig {
            l_max: sigma.l_max,
            n_virt_per_kappa: sigma.n_virt_per_kappa,
            k_max: 2 * sigma.l_max,
            kernel_rank_tol: sigma.kernel_rank_tol,
            max_iters: 60,
            tol: 1e-7,
            ..Default::default()
        };
        // The deliberately small l=1 test space misses much of the measured
        // correlation energy. Supply reproducible targets inside the finite
        // space so the matched and unscaled orbital solves are both exercised.
        let eng = SigmaInfEngine::build(&df, sigma.clone());
        let [e_s_au, e_p1_au, e_p3_au] = STATES.map(|(kap, ord)| {
            let br = eng.solve_brueckner_state(&df, kap, ord).unwrap();
            br.e_dhf_au + 0.9 * (br.e_brueckner_au - br.e_dhf_au)
        });
        drop(eng);
        let input = EnergyMatched4cInput {
            e_s_au,
            e_p1_au,
            e_p3_au,
            source_label: "finite-space synthetic correlation energies for cancellation test"
                .into(),
        };
        let reference = CbsDipoleReference::new(&df, input, sigma, true).unwrap();
        let mut canonical: Option<[f64; 2]> = None;
        for basis in [VirtualBasis::Canonical, VirtualBasis::Fno { candidates: usize::MAX }] {
            let rows = reference.solve(basis, &cc, &[PrincipalCcMethod::Lccsd]).unwrap();
            let row = &rows[0];
            if let Some(df_d) = canonical {
                let err = [0, 1].map(|i| row.wavefunction.dipoles_au[i] - df_d[i]);
                eprintln!("{species} untruncated FNO minus canonical CC = {err:?}");
                assert!(err.iter().all(|e| e.abs() < 1e-10));
            } else {
                canonical = Some(row.wavefunction.dipoles_au);
            }
            for br in [BruecknerPrescription::Unscaled, BruecknerPrescription::EnergyMatched] {
                let d = row.vertices(0., br, ValenceSingles::AbInitio).unwrap();
                let err = [0, 1].map(|i| d[i][0] - row.wavefunction.dipoles_au[i]);
                eprintln!("{species} {basis:?} {br:?} static composite minus CC = {err:?}");
                assert!(err.iter().all(|e| e.abs() < 1e-10));
                assert!(d.iter().all(|z| z[1] == 0.));
            }
        }
    }
}
