//! Species-specific `FJ`-coupled Lu-Fano MQDT models (`171Yb`, `173Yb`, `87Sr`, `174Yb`, high-`l`).

use super::*;

impl HyperfineMqdtAtom {
    pub(super) fn build_yb171_model(&self, l: usize, f: f64) -> Result<FanoMqdtSpec> {
        let rmu = self.data.r_mu_cm.value;
        let i0 = self.i_fc_minus_cm; // Fc = 0 (50442.795744 cm^-1 for nominal A_core)
        let i1 = self.i_fc_plus_cm; // Fc = 1 (50443.217463 cm^-1 for nominal A_core)
        let e_ref = self.i_fc_hi_cm;
        let f2 = (2.0 * f).round() as i32;

        match (l, f2) {
            // Peper 2025 Table S6 (PRX 15, 011009): 171Yb |nu, L=0, F=1/2> (7 channels;
            // primary experimental source for n=50..80 S states, 1.6 MHz median vs Tab. S25)
            (0, 1) => {
                let (_, _, u2) = u_ls_to_fj_matrix(0, 0.5, 0.5);
                let mut u = Mat::<f64>::identity(7, 7);
                u[(0, 0)] = u2[(0, 0)];
                u[(0, 6)] = u2[(0, 1)];
                u[(6, 0)] = u2[(1, 0)];
                u[(6, 6)] = u2[(1, 1)];
                u[(2, 2)] = -(2.0_f64 / 3.0).sqrt();
                u[(2, 4)] = (1.0_f64 / 3.0).sqrt();
                u[(4, 2)] = (1.0_f64 / 3.0).sqrt();
                u[(4, 4)] = (2.0_f64 / 3.0).sqrt();

                Ok(FanoMqdtSpec {
                    l: 0,
                    f: 0.5,
                    i_nuc: 0.5,
                    r_mu_cm: rmu,
                    e_ref_cm: e_ref,
                    thresholds_cm: vec![i0, 83967.7, 80835.39, 83967.7, 77504.98, 83967.7, i1],
                    u_base: u,
                    open_channels: vec![
                        FjOpenChannel { idx: 0, fc: 0.0, lr: 0, jr: 0.5 },
                        FjOpenChannel { idx: 6, fc: 1.0, lr: 0, jr: 0.5 },
                    ],
                    mu_polys: vec![
                        vec![0.357519763, 0.298712849],
                        vec![0.203907536],
                        vec![0.116803536],
                        vec![0.286731074],
                        vec![0.248113946],
                        vec![0.148678953],
                        vec![0.438426851, 3.91762642, -10612.6828, 8017432.38, -2582622910.0],
                    ],
                    rotations: vec![
                        (0, 1, vec![0.131810463]),
                        (0, 2, vec![0.297612147]),
                        (0, 3, vec![0.055508821]),
                        (2, 3, vec![0.101030515]),
                        (2, 4, vec![0.102911159]),
                        (0, 5, vec![0.137723736]),
                    ],
                    singlet_alpha_indices: vec![0],
                    triplet_alpha_indices: vec![6],
                    min_nu: None,
                })
            }
            // Peper 2025 Table S6 / App. E1: 171Yb |nu, L=0, F=3/2> (single channel 3S1)
            (0, 3) => Ok(FanoMqdtSpec {
                l: 0,
                f: 1.5,
                i_nuc: 0.5,
                r_mu_cm: rmu,
                e_ref_cm: e_ref,
                thresholds_cm: vec![i1],
                u_base: Mat::<f64>::identity(1, 1),
                open_channels: vec![FjOpenChannel { idx: 0, fc: 1.0, lr: 0, jr: 0.5 }],
                mu_polys: vec![vec![
                    0.438426851,
                    3.91762642,
                    -10612.6828,
                    8017432.38,
                    -2582622910.0,
                ]],
                rotations: vec![],
                singlet_alpha_indices: vec![],
                triplet_alpha_indices: vec![0],
                min_nu: None,
            }),
            // Kuroda 2025 Table S10: 171Yb |nu, l=1, F=1/2> (8 channels)
            (1, 1) => {
                let mut u = Mat::<f64>::identity(8, 8);
                u[(0, 0)] = -(2.0_f64 / 3.0).sqrt();
                u[(0, 1)] = -(1.0_f64 / 3.0).sqrt();
                u[(0, 6)] = 0.0;
                u[(1, 0)] = 1.0 / (2.0 * 3.0_f64.sqrt());
                u[(1, 1)] = -(1.0_f64 / 6.0).sqrt();
                u[(1, 6)] = 3.0_f64.sqrt() / 2.0;
                u[(6, 0)] = -0.5;
                u[(6, 1)] = 1.0 / 2.0_f64.sqrt();
                u[(6, 6)] = 0.5;
                let spec = FanoMqdtSpec {
                    l: 1,
                    f: 0.5,
                    i_nuc: 0.5,
                    r_mu_cm: rmu,
                    e_ref_cm: e_ref,
                    thresholds_cm: vec![i1, i1, 83967.7, 83967.7, 83967.7, 83967.7, i0, 83967.7],
                    u_base: u,
                    open_channels: vec![
                        FjOpenChannel { idx: 0, fc: 1.0, lr: 1, jr: 1.5 },
                        FjOpenChannel { idx: 1, fc: 1.0, lr: 1, jr: 0.5 },
                        FjOpenChannel { idx: 6, fc: 0.0, lr: 1, jr: 0.5 },
                    ],
                    mu_polys: vec![
                        vec![0.922046003, 2.17932092],
                        vec![0.981076381, -4.48995034],
                        vec![0.229019212],
                        vec![0.205999445],
                        vec![0.19352756],
                        vec![0.181271472],
                        vec![0.953288122, -0.0298396847],
                        vec![0.198451139],
                    ],
                    rotations: vec![
                        (0, 1, vec![-0.100292816, 149.140925, -13487.7692]),
                        (1, 6, vec![-0.0016592076]),
                        (0, 2, vec![-0.0727917308]),
                        (0, 3, vec![-0.0669120237]),
                        (0, 4, vec![-0.0221321759]),
                        (0, 5, vec![-0.107302569]),
                        (1, 2, vec![0.0396527798]),
                        (1, 3, vec![0.0596597186]),
                        (1, 4, vec![0.0861416497]),
                        (1, 5, vec![0.0565415641]),
                        (6, 7, vec![0.163175562]),
                    ],
                    singlet_alpha_indices: vec![0],
                    triplet_alpha_indices: vec![1, 6],
                    min_nu: None,
                };
                Ok(spec.rephase_spin_first_open_channels())
            }
            // Kuroda 2025 Table S14: unified odd-parity p-f mixed F=3/2 (11 channels: 3 P + 1 F + 7 5d)
            // Note: Table S14 header prints typo "11 (Fc=0)" while threshold I_11 = 50443.217463 (Fc=1).
            (1 | 3, 3) => {
                let mut u = Mat::<f64>::identity(11, 11);
                // Block on open P channels (0: Fc=1 p3/2, 1: Fc=1 p1/2, 6: Fc=0 p3/2)
                // -> (0: 1P1, 1: 3P1, 6: 3P2)
                u[(0, 0)] = 0.5 * (5.0_f64 / 3.0).sqrt();
                u[(0, 1)] = 0.5 * (5.0_f64 / 6.0).sqrt();
                u[(0, 6)] = -0.5 * (3.0_f64 / 2.0).sqrt();
                u[(1, 0)] = -1.0 / 3.0_f64.sqrt();
                u[(1, 1)] = (2.0_f64 / 3.0).sqrt();
                u[(1, 6)] = 0.0;
                u[(6, 0)] = 0.5;
                u[(6, 1)] = 1.0 / (2.0 * 2.0_f64.sqrt());
                u[(6, 6)] = 0.5 * (5.0_f64 / 2.0).sqrt();
                // Channel 10: 6snf 3F2 (Fc=1, f5/2) with printed phase U_{11,11} = -1
                u[(10, 10)] = -1.0;

                let spec = FanoMqdtSpec {
                    l: 1,
                    f: 1.5,
                    i_nuc: 0.5,
                    r_mu_cm: rmu,
                    e_ref_cm: e_ref,
                    thresholds_cm: vec![
                        i1, i1, 83967.7, 83967.7, 83967.7, 83967.7, i0, 83967.7, 83967.7, 83967.7,
                        i1,
                    ],
                    u_base: u,
                    open_channels: vec![
                        FjOpenChannel { idx: 0, fc: 1.0, lr: 1, jr: 1.5 },
                        FjOpenChannel { idx: 1, fc: 1.0, lr: 1, jr: 0.5 },
                        FjOpenChannel { idx: 6, fc: 0.0, lr: 1, jr: 1.5 },
                        FjOpenChannel { idx: 10, fc: 1.0, lr: 3, jr: 2.5 },
                    ],
                    mu_polys: vec![
                        vec![0.922046003, 2.17932092],
                        vec![0.981076381, -4.48995034],
                        vec![0.229019212],
                        vec![0.205999445],
                        vec![0.19352756],
                        vec![0.181271472],
                        vec![0.926908753, -4.6228148, 453.565911],
                        vec![0.223859222],
                        vec![0.240057861],
                        vec![0.184824687],
                        vec![0.0718810048, -1.08216233, -38.2507093],
                    ],
                    rotations: vec![
                        (0, 1, vec![-0.100292816, 149.140925, -13487.7692]),
                        (0, 2, vec![-0.0727917308]),
                        (0, 3, vec![-0.0669120237]),
                        (0, 4, vec![-0.0221321759]),
                        (0, 5, vec![-0.107302569]),
                        (1, 2, vec![0.0396527798]),
                        (1, 3, vec![0.0596597186]),
                        (1, 4, vec![0.0861416497]),
                        (1, 5, vec![0.0565415641]),
                        (6, 7, vec![0.0657620037]),
                        (6, 8, vec![0.0215995148]),
                        (6, 9, vec![-0.028252844]),
                        // Core-quadrupole Delta l = 2 mixing: 6snp 3P2 <-> 6snf 3F2
                        (6, 10, vec![0.0184267375]),
                    ],
                    singlet_alpha_indices: vec![0],
                    triplet_alpha_indices: vec![1, 6, 10],
                    min_nu: None,
                };
                Ok(spec.rephase_spin_first_open_channels())
            }
            // Kuroda 2025 Table S15: unified odd-parity p-f mixed F=5/2 (12 channels: 3 F + 1 P + 8 5d)
            (1 | 3, 5) => {
                let mut u = Mat::<f64>::identity(12, 12);
                // Open F channels (0: Fc=1 f7/2, 1: Fc=1 f5/2, 11: Fc=0 f5/2)
                // -> (0: 1F3, 1: 3F3, 11: 3F2)
                u[(0, 0)] = -2.0 / 7.0_f64.sqrt();
                u[(0, 1)] = -(3.0_f64 / 7.0).sqrt();
                u[(0, 11)] = 0.0;
                u[(1, 0)] = 0.5 * (5.0_f64 / 7.0).sqrt();
                u[(1, 1)] = -(5.0_f64 / 21.0).sqrt();
                u[(1, 11)] = 0.5 * (7.0_f64 / 3.0).sqrt();
                u[(11, 0)] = -0.5;
                u[(11, 1)] = 1.0 / 3.0_f64.sqrt();
                u[(11, 11)] = (5.0_f64 / 12.0).sqrt();
                // Channel 7: 6snp 3P2 (Fc=1, p3/2) has U_{8,8} = +1 (already 1 from identity)

                let spec = FanoMqdtSpec {
                    l: 3,
                    f: 2.5,
                    i_nuc: 0.5,
                    r_mu_cm: rmu,
                    e_ref_cm: e_ref,
                    thresholds_cm: vec![
                        i1, i1, 83967.7, 83967.7, 83967.7, 83967.7, 83967.7, i1, 83967.7, 83967.7,
                        83967.7, i0,
                    ],
                    u_base: u,
                    open_channels: vec![
                        FjOpenChannel { idx: 0, fc: 1.0, lr: 3, jr: 3.5 },
                        FjOpenChannel { idx: 1, fc: 1.0, lr: 3, jr: 2.5 },
                        FjOpenChannel { idx: 7, fc: 1.0, lr: 1, jr: 1.5 },
                        FjOpenChannel { idx: 11, fc: 0.0, lr: 3, jr: 2.5 },
                    ],
                    mu_polys: vec![
                        vec![0.27707535, -13.2829133],
                        vec![0.0719827367, -0.741492064],
                        vec![0.250829254],
                        vec![0.227042016],
                        vec![0.17576256],
                        vec![0.19654694],
                        vec![0.214351625],
                        vec![0.926908753, -4.6228148, 453.565911],
                        vec![0.223859222],
                        vec![0.240057861],
                        vec![0.184824687],
                        vec![0.0718810048, -1.08216233, -38.2507093],
                    ],
                    rotations: vec![
                        (0, 1, vec![-0.0208481417, 0.239045493]),
                        (0, 2, vec![-0.0593782568]),
                        (0, 3, vec![-0.0755947274]),
                        (0, 4, vec![0.122678758]),
                        (0, 5, vec![-0.0400418576]),
                        (0, 6, vec![0.0646373252]),
                        (1, 2, vec![-0.0684538786]),
                        (1, 3, vec![0.0352130279]),
                        (1, 4, vec![-0.0326572035]),
                        (1, 5, vec![-0.050215299]),
                        (1, 6, vec![0.0453892695]),
                        (7, 8, vec![0.0657620037]),
                        (7, 9, vec![0.0215995148]),
                        (7, 10, vec![-0.028252844]),
                        // Core-quadrupole Delta l = 2 mixing: 6snp 3P2 (ch 8) <-> 6snf 3F2 (ch 12)
                        (7, 11, vec![0.0184267375]),
                    ],
                    singlet_alpha_indices: vec![0],
                    triplet_alpha_indices: vec![1, 7, 11],
                    min_nu: None,
                };
                Ok(spec.rephase_spin_first_open_channels())
            }
            // Kuroda 2025 Table S12 / Peper App. E3: 171Yb |nu, L=2, F=1/2> (pure 3D1)
            (2, 1) => Ok(FanoMqdtSpec {
                l: 2,
                f: 0.5,
                i_nuc: 0.5,
                r_mu_cm: rmu,
                e_ref_cm: e_ref,
                thresholds_cm: vec![i1],
                u_base: Mat::<f64>::identity(1, 1),
                open_channels: vec![FjOpenChannel { idx: 0, fc: 1.0, lr: 2, jr: 1.5 }],
                mu_polys: vec![vec![0.75334159, -1.80187083, 986.918851]],
                rotations: vec![],
                singlet_alpha_indices: vec![],
                triplet_alpha_indices: vec![0],
                min_nu: None,
            }),
            // Kuroda 2025 Table S12: 171Yb |nu, L=2, F=3/2> (6 channels)
            (2, 3) => {
                let mut u = Mat::<f64>::identity(6, 6);
                u[(0, 0)] = -(3.0_f64 / 5.0).sqrt();
                u[(0, 1)] = -(2.0_f64 / 5.0).sqrt();
                u[(0, 5)] = 0.0;
                u[(1, 0)] = 0.5 * (3.0_f64 / 5.0).sqrt();
                u[(1, 1)] = -3.0 / (2.0 * 10.0_f64.sqrt());
                u[(1, 5)] = 0.5 * (5.0_f64 / 2.0).sqrt();
                u[(5, 0)] = -0.5;
                u[(5, 1)] = 0.5 * (3.0_f64 / 2.0).sqrt();
                u[(5, 5)] = 0.5 * (3.0_f64 / 2.0).sqrt();
                let spec = FanoMqdtSpec {
                    l: 2,
                    f: 1.5,
                    i_nuc: 0.5,
                    r_mu_cm: rmu,
                    e_ref_cm: e_ref,
                    thresholds_cm: vec![i1, i1, 83967.7, 83967.7, 79725.35, i0],
                    u_base: u,
                    open_channels: vec![
                        FjOpenChannel { idx: 0, fc: 1.0, lr: 2, jr: 2.5 },
                        FjOpenChannel { idx: 1, fc: 1.0, lr: 2, jr: 1.5 },
                        FjOpenChannel { idx: 5, fc: 0.0, lr: 2, jr: 1.5 },
                    ],
                    mu_polys: vec![
                        vec![0.730541589, -0.0967938662],
                        vec![0.751542685, 0.00038836127],
                        vec![0.195864083],
                        vec![0.235944408],
                        vec![0.147483609],
                        vec![0.75334159, -1.80187083, 986.918851],
                    ],
                    rotations: vec![
                        (0, 1, vec![0.220048245, -14.9486]),
                        (0, 2, vec![0.00427599]),
                        (0, 3, vec![0.0381563093]),
                        (1, 3, vec![-0.00700797918]),
                        (0, 4, vec![0.109380331]),
                        (1, 4, vec![0.0635544456]),
                    ],
                    singlet_alpha_indices: vec![0],
                    triplet_alpha_indices: vec![1, 5],
                    min_nu: None,
                };
                Ok(spec.rephase_spin_first_open_channels())
            }
            // Kuroda 2025 Table S13: 171Yb |nu, L=2, F=5/2> (6 channels)
            (2, 5) => {
                let mut u = Mat::<f64>::identity(6, 6);
                u[(0, 0)] = 0.5 * (7.0_f64 / 5.0).sqrt();
                u[(0, 1)] = (7.0_f64 / 30.0).sqrt();
                u[(0, 5)] = -0.5 * (5.0_f64 / 3.0).sqrt();
                u[(1, 0)] = -(2.0_f64 / 5.0).sqrt();
                u[(1, 1)] = (3.0_f64 / 5.0).sqrt();
                u[(1, 5)] = 0.0;
                u[(5, 0)] = 0.5;
                u[(5, 1)] = (1.0_f64 / 6.0).sqrt();
                u[(5, 5)] = 0.5 * (7.0_f64 / 3.0).sqrt();
                let spec = FanoMqdtSpec {
                    l: 2,
                    f: 2.5,
                    i_nuc: 0.5,
                    r_mu_cm: rmu,
                    e_ref_cm: e_ref,
                    thresholds_cm: vec![i1, i1, 83967.7, 83967.7, 79725.35, i0],
                    u_base: u,
                    open_channels: vec![
                        FjOpenChannel { idx: 0, fc: 1.0, lr: 2, jr: 2.5 },
                        FjOpenChannel { idx: 1, fc: 1.0, lr: 2, jr: 1.5 },
                        FjOpenChannel { idx: 5, fc: 0.0, lr: 2, jr: 2.5 },
                    ],
                    mu_polys: vec![
                        vec![0.730541589, -0.0967938662],
                        vec![0.751542685, 0.00038836127],
                        vec![0.195864083],
                        vec![0.235944408],
                        vec![0.147483609],
                        vec![0.72865616, 0.793185994, -523.858959],
                    ],
                    rotations: vec![
                        (0, 1, vec![0.220048245, -14.9486]),
                        (0, 2, vec![0.00427599]),
                        (0, 3, vec![0.0381563093]),
                        (1, 3, vec![-0.00700797918]),
                        (0, 4, vec![0.109380331]),
                        (1, 4, vec![0.0635544456]),
                    ],
                    singlet_alpha_indices: vec![0],
                    triplet_alpha_indices: vec![1, 5],
                    min_nu: None,
                };
                Ok(spec.rephase_spin_first_open_channels())
            }
            // Kuroda 2025 Table S13 / Peper App. E3: 171Yb |nu, L=2, F=7/2> (pure 3D3)
            (2, 7) => Ok(FanoMqdtSpec {
                l: 2,
                f: 3.5,
                i_nuc: 0.5,
                r_mu_cm: rmu,
                e_ref_cm: e_ref,
                thresholds_cm: vec![i1],
                u_base: Mat::<f64>::identity(1, 1),
                open_channels: vec![FjOpenChannel { idx: 0, fc: 1.0, lr: 2, jr: 2.5 }],
                mu_polys: vec![vec![0.72865616, 0.793185994, -523.858959]],
                rotations: vec![],
                singlet_alpha_indices: vec![],
                triplet_alpha_indices: vec![0],
                min_nu: None,
            }),
            // Kuroda 2025 Table S11: 171Yb |nu, l=3, F=7/2> (8 channels)
            // Fixes published typesetting typo U_{2,2} = sqrt(2/7) -> 2/sqrt(7) = sqrt(4/7) for exact unitarity.
            (3, 7) => {
                let mut u = Mat::<f64>::identity(8, 8);
                u[(0, 0)] = 3.0 / (2.0 * 7.0_f64.sqrt());
                u[(0, 1)] = (3.0 * 3.0_f64.sqrt()) / (4.0 * 7.0_f64.sqrt());
                u[(0, 7)] = -7.0_f64.sqrt() / 4.0;
                u[(1, 0)] = -(3.0_f64 / 7.0).sqrt();
                u[(1, 1)] = 2.0 / 7.0_f64.sqrt();
                u[(1, 7)] = 0.0;
                u[(7, 0)] = 0.5;
                u[(7, 1)] = 3.0_f64.sqrt() / 4.0;
                u[(7, 7)] = 0.75;
                let spec = FanoMqdtSpec {
                    l: 3,
                    f: 3.5,
                    i_nuc: 0.5,
                    r_mu_cm: rmu,
                    e_ref_cm: e_ref,
                    thresholds_cm: vec![i1, i1, 83967.7, 83967.7, 83967.7, 83967.7, 83967.7, i0],
                    u_base: u,
                    open_channels: vec![
                        FjOpenChannel { idx: 0, fc: 1.0, lr: 3, jr: 3.5 },
                        FjOpenChannel { idx: 1, fc: 1.0, lr: 3, jr: 2.5 },
                        FjOpenChannel { idx: 7, fc: 0.0, lr: 3, jr: 3.5 },
                    ],
                    mu_polys: vec![
                        vec![0.27707535, -13.2829133],
                        vec![0.0719827367, -0.741492064],
                        vec![0.250829254],
                        vec![0.227042016],
                        vec![0.17576256],
                        vec![0.19654694],
                        vec![0.214351625],
                        vec![0.0834066138, -1.11349283, -1539.63739],
                    ],
                    rotations: vec![
                        (0, 1, vec![-0.0208481417, 0.239045493]),
                        (0, 2, vec![-0.0593782568]),
                        (0, 3, vec![-0.0755947274]),
                        (0, 4, vec![0.122678758]),
                        (0, 5, vec![-0.0400418576]),
                        (0, 6, vec![0.0646373252]),
                        (1, 2, vec![-0.0684538786]),
                        (1, 3, vec![0.0352130279]),
                        (1, 4, vec![-0.0326572035]),
                        (1, 5, vec![-0.050215299]),
                        (1, 6, vec![0.0453892695]),
                    ],
                    singlet_alpha_indices: vec![0],
                    triplet_alpha_indices: vec![1, 7],
                    min_nu: None,
                };
                Ok(spec.rephase_spin_first_open_channels())
            }
            // Kuroda 2025 Table S11: 171Yb |nu, l=3, F=9/2> (pure 3F4 converging to I_Fc1)
            (3, 9) => Ok(FanoMqdtSpec {
                l: 3,
                f: 4.5,
                i_nuc: 0.5,
                r_mu_cm: rmu,
                e_ref_cm: e_ref,
                thresholds_cm: vec![i1],
                u_base: Mat::<f64>::identity(1, 1),
                open_channels: vec![FjOpenChannel { idx: 0, fc: 1.0, lr: 3, jr: 3.5 }],
                mu_polys: vec![vec![0.0834066138, -1.11349283, -1539.63739]],
                rotations: vec![],
                singlet_alpha_indices: vec![],
                triplet_alpha_indices: vec![0],
                min_nu: None,
            }),
            // Kuroda 2025 Table S16: 171Yb |nu, l=4, F=5/2> (pure 6sng 3G3)
            (4, 5) => Ok(FanoMqdtSpec {
                l: 4,
                f: 2.5,
                i_nuc: 0.5,
                r_mu_cm: rmu,
                e_ref_cm: e_ref,
                thresholds_cm: vec![i1],
                u_base: Mat::<f64>::identity(1, 1),
                open_channels: vec![FjOpenChannel { idx: 0, fc: 1.0, lr: 4, jr: 3.5 }],
                mu_polys: vec![vec![0.02611627, -0.13079392]],
                rotations: vec![],
                singlet_alpha_indices: vec![],
                triplet_alpha_indices: vec![0],
                min_nu: None,
            }),
            // Kuroda 2025 Table S17: 171Yb |nu, l=4, F=7/2> (3-channel jj -> FJ: +G4, -G4, 3G3)
            // Fixes published copy-paste typo in Tab. S17: -G4 mu_0 = 0.02547095 (matches Tab. S18,
            // removing 7.8 MHz error on Tab. S39 levels).
            (4, 7) => {
                let mut u = Mat::<f64>::zeros(3, 3);
                u[(0, 0)] = -1.0;
                u[(1, 1)] = -7.0_f64.sqrt() / 4.0;
                u[(1, 2)] = 0.75;
                u[(2, 1)] = 0.75;
                u[(2, 2)] = 7.0_f64.sqrt() / 4.0;
                Ok(FanoMqdtSpec {
                    l: 4,
                    f: 3.5,
                    i_nuc: 0.5,
                    r_mu_cm: rmu,
                    e_ref_cm: e_ref,
                    thresholds_cm: vec![i1, i1, i0],
                    u_base: u,
                    open_channels: vec![
                        FjOpenChannel { idx: 0, fc: 1.0, lr: 4, jr: 4.5 },
                        FjOpenChannel { idx: 1, fc: 1.0, lr: 4, jr: 3.5 },
                        FjOpenChannel { idx: 2, fc: 0.0, lr: 4, jr: 3.5 },
                    ],
                    mu_polys: vec![
                        vec![0.02627822, -0.13288481],
                        vec![0.02547095, -0.11668088],
                        vec![0.02611627, -0.13079392],
                    ],
                    rotations: vec![(0, 1, vec![-0.08222676])],
                    singlet_alpha_indices: vec![],
                    triplet_alpha_indices: vec![],
                    min_nu: None,
                })
            }
            // Kuroda 2025 Table S18: 171Yb |nu, l=4, F=9/2> (3-channel jj -> FJ: +G4, -G4, 3G5)
            (4, 9) => {
                let mut u = Mat::<f64>::zeros(3, 3);
                u[(0, 0)] = (11.0_f64 / 20.0).sqrt();
                u[(0, 2)] = -(9.0_f64 / 20.0).sqrt();
                u[(1, 1)] = 1.0;
                u[(2, 0)] = (9.0_f64 / 20.0).sqrt();
                u[(2, 2)] = (11.0_f64 / 20.0).sqrt();
                Ok(FanoMqdtSpec {
                    l: 4,
                    f: 4.5,
                    i_nuc: 0.5,
                    r_mu_cm: rmu,
                    e_ref_cm: e_ref,
                    thresholds_cm: vec![i1, i1, i0],
                    u_base: u,
                    open_channels: vec![
                        FjOpenChannel { idx: 0, fc: 1.0, lr: 4, jr: 4.5 },
                        FjOpenChannel { idx: 1, fc: 1.0, lr: 4, jr: 3.5 },
                        FjOpenChannel { idx: 2, fc: 0.0, lr: 4, jr: 4.5 },
                    ],
                    mu_polys: vec![
                        vec![0.02627822, -0.13288481],
                        vec![0.02547095, -0.11668088],
                        vec![0.02536987, -0.2007948],
                    ],
                    rotations: vec![(0, 1, vec![-0.08222676])],
                    singlet_alpha_indices: vec![],
                    triplet_alpha_indices: vec![],
                    min_nu: None,
                })
            }
            // Kuroda 2025 Table S1 / S18: 171Yb |nu, l=4, F=11/2> (pure 6sng 3G5)
            (4, 11) => Ok(FanoMqdtSpec {
                l: 4,
                f: 5.5,
                i_nuc: 0.5,
                r_mu_cm: rmu,
                e_ref_cm: e_ref,
                thresholds_cm: vec![i1],
                u_base: Mat::<f64>::identity(1, 1),
                open_channels: vec![FjOpenChannel { idx: 0, fc: 1.0, lr: 4, jr: 4.5 }],
                mu_polys: vec![vec![0.02536987, -0.2007948]],
                rotations: vec![],
                singlet_alpha_indices: vec![],
                triplet_alpha_indices: vec![0],
                min_nu: None,
            }),
            // Non-penetrating high-L (L >= 5: H, I, K, ...): jj -> FJ frame transformation
            // with Yb+ core-polarization defects + hydrogenic fine structure.
            (l_hi, _) if l_hi >= 5 => self.build_high_l_core_pol_model(l_hi, f),
            _ => bail!("unsupported 171Yb FJ manifold (L={l}, F={f})"),
        }
    }

    /// Build a non-penetrating high-`L` (`L >= 4`) `jj -> FJ` MQDT model using the species'
    /// ionic-core polarizabilities `(alpha_d, alpha_q)` and hydrogenic fine-structure splitting.
    pub(super) fn build_high_l_core_pol_model(&self, l: usize, f: f64) -> Result<FanoMqdtSpec> {
        let i_nuc = self.data.nuclear_spin_i.value;
        let (fj_chans, jj_chans, u_mat) = u_jj_to_fj_matrix(l, i_nuc, f);
        if fj_chans.is_empty() {
            bail!("no allowed FJ channels for {} (L={l}, F={f})", self.data.species);
        }
        let ad = self.data.alpha_d_core_au.value;
        let aq = self.data.alpha_q_core_au.value;
        let base_poly = core_polarization_mu_poly(l, ad, aq);

        let mut thresholds_cm = Vec::with_capacity(fj_chans.len());
        let mut open_channels = Vec::with_capacity(fj_chans.len());
        for (idx, &(fc, jr)) in fj_chans.iter().enumerate() {
            let th = if fc > i_nuc { self.i_fc_plus_cm } else { self.i_fc_minus_cm };
            thresholds_cm.push(th);
            open_channels.push(FjOpenChannel { idx, fc, lr: l, jr });
        }

        let mut mu_polys = Vec::with_capacity(jj_chans.len());
        for &(jr, _j) in &jj_chans {
            let mut poly = base_poly.clone();
            poly[0] += hydrogenic_fs_mu_shift(jr);
            mu_polys.push(poly);
        }

        Ok(FanoMqdtSpec {
            l,
            f,
            i_nuc,
            r_mu_cm: self.data.r_mu_cm.value,
            e_ref_cm: self.i_fc_hi_cm,
            thresholds_cm,
            u_base: u_mat,
            open_channels,
            mu_polys,
            rotations: vec![],
            singlet_alpha_indices: vec![],
            triplet_alpha_indices: vec![],
            min_nu: None,
        })
    }

    /// Build the nuclear-spin `FJ` MQDT model for fermionic `173Yb` (`I = 5/2`, inverted core
    /// hyperfine splitting `10.491720 GHz` with `F_c = 3` below `F_c = 2`), transferring the
    /// isotope-independent Peper 2025 / Kuroda 2025 short-range `174Yb` eigenchannel defects
    /// and singlet-triplet mixing angles via exact orthogonal `LS -> jj -> FJ` (`L <= 3`) and
    /// `jj -> FJ` (`L >= 4`) frame transformations.
    pub(super) fn build_yb173_model(&self, l: usize, f: f64) -> Result<FanoMqdtSpec> {
        if l >= 5 {
            return self.build_high_l_core_pol_model(l, f);
        }
        let rmu = self.data.r_mu_cm.value;
        let i_nuc = self.data.nuclear_spin_i.value;

        // L = 4 (6sng): exact jj -> FJ frame transformation with Kuroda 2025 Table S8 / S16-S18 defects
        if l == 4 {
            let (fj_chans, jj_chans, mut u_mat) = u_jj_to_fj_matrix(4, i_nuc, f);
            if fj_chans.is_empty() {
                bail!("no allowed FJ channels for 173Yb (L=4, F={f})");
            }
            let mut thresholds_cm = Vec::with_capacity(fj_chans.len());
            let mut open_channels = Vec::with_capacity(fj_chans.len());
            for (idx, &(fc, jr)) in fj_chans.iter().enumerate() {
                let th = if fc > i_nuc { self.i_fc_plus_cm } else { self.i_fc_minus_cm };
                thresholds_cm.push(th);
                open_channels.push(FjOpenChannel { idx, fc, lr: 4, jr });
            }
            let mut mu_polys = Vec::with_capacity(jj_chans.len());
            let mut idx_g4_plus = None;
            let mut idx_g4_minus = None;
            for (c, &(jr, j)) in jj_chans.iter().enumerate() {
                let ji = j.round() as usize;
                let poly = match (ji, (2.0 * jr).round() as i32) {
                    (3, 7) => vec![0.02611627, -0.13079392], // 3G3
                    (4, 9) => {
                        idx_g4_plus = Some(c);
                        // Align (j_c, j_r) Condon-Shortley phase with Kuroda Table S8 (+G4 / -G4)
                        for r in 0..u_mat.nrows() {
                            u_mat[(r, c)] = -u_mat[(r, c)];
                        }
                        vec![0.02627822, -0.13288481]
                    }
                    (4, 7) => {
                        idx_g4_minus = Some(c);
                        vec![0.02547095, -0.11668088]
                    }
                    (5, 9) => vec![0.02536987, -0.2007948], // 3G5
                    _ => core_polarization_mu_poly(
                        4,
                        self.data.alpha_d_core_au.value,
                        self.data.alpha_q_core_au.value,
                    ),
                };
                mu_polys.push(poly);
            }
            let mut rotations = Vec::new();
            if let (Some(ip_g), Some(im_g)) = (idx_g4_plus, idx_g4_minus) {
                rotations.push((ip_g, im_g, vec![-0.08222676]));
            }
            return Ok(FanoMqdtSpec {
                l: 4,
                f,
                i_nuc,
                r_mu_cm: rmu,
                e_ref_cm: self.i_fc_hi_cm,
                thresholds_cm,
                u_base: u_mat,
                open_channels,
                mu_polys,
                rotations,
                singlet_alpha_indices: vec![],
                triplet_alpha_indices: vec![],
                min_nu: None,
            });
        }

        // L = 0, 1, 2, 3 (S, P, D, F): exact LS -> jj -> FJ frame transformation
        let (fj_chans, ls_chans, u_mat) = u_ls_to_fj_matrix(l, i_nuc, f);
        if fj_chans.is_empty() {
            bail!("no allowed FJ channels for 173Yb (L={l}, F={f})");
        }

        // Peper 2025 (PRX 15, 011009) & Kuroda 2025 (arXiv:2507.11487) asymptotic Yb LS defects (mod 1)
        let yb_ls_mu_poly = |s: usize, j: f64| -> Vec<f64> {
            let ji = j.round() as usize;
            match (l, s, ji) {
                // 6sns 1S0 (Kuroda 2025 Tab. S2, refining Peper Tab. S1) & 3S1 (Peper Tab. S6/App. E1)
                (0, 0, 0) => vec![0.355101645, 0.277673956],
                (0, 1, 1) => vec![0.438426851, 3.91762642, -10612.6828],
                // 6snp 1P1 / 3P0,1,2 (Kuroda 2025 Tab. S4/S10/S14, refining Peper Tab. S3)
                (1, 0, 1) => vec![0.922709076, 2.60055203],
                (1, 1, 0) => vec![0.953288122, -0.0298396847],
                (1, 1, 1) => vec![0.982084772, -5.45063476],
                (1, 1, 2) => vec![0.926908753, -4.6228148, 453.565911],
                // 6snd 1D2 / 3D1,2,3 (Kuroda Tab. S6/S12/S13)
                (2, 0, 2) => vec![0.729513646, -0.0377841183],
                (2, 1, 1) => vec![0.75334159, -1.80187083, 986.918851],
                (2, 1, 2) => vec![0.752292223, 0.104072325],
                (2, 1, 3) => vec![0.72865616, 0.793185994, -523.858959],
                // 6snf 1F3 / 3F2,3,4 (Kuroda Tab. S1/S7/S11)
                (3, 0, 3) => vec![0.276158949, -12.7258012],
                (3, 1, 2) => vec![0.0718252326, -1.00091963, -106.291066],
                (3, 1, 3) => vec![0.0715123712, -0.768462937],
                (3, 1, 4) => vec![0.0839027969, -2.91009023],
                _ => core_polarization_mu_poly(
                    l,
                    self.data.alpha_d_core_au.value,
                    self.data.alpha_q_core_au.value,
                ),
            }
        };

        let mut thresholds_cm = Vec::with_capacity(fj_chans.len());
        let mut open_channels = Vec::with_capacity(fj_chans.len());
        for (idx, &(fc, jr)) in fj_chans.iter().enumerate() {
            let th = if fc > i_nuc { self.i_fc_plus_cm } else { self.i_fc_minus_cm };
            thresholds_cm.push(th);
            open_channels.push(FjOpenChannel { idx, fc, lr: l, jr });
        }

        let mut mu_polys = Vec::with_capacity(ls_chans.len());
        let mut singlet_idx = Vec::new();
        let mut triplet_idx = Vec::new();
        let mut idx_singlet_l = None;
        let mut idx_triplet_l = None;
        for (idx, &(s, j)) in ls_chans.iter().enumerate() {
            mu_polys.push(yb_ls_mu_poly(s, j));
            if s == 0 {
                singlet_idx.push(idx);
                if (j - l as f64).abs() < 1.0e-6 {
                    idx_singlet_l = Some(idx);
                }
            } else {
                triplet_idx.push(idx);
                if (j - l as f64).abs() < 1.0e-6 {
                    idx_triplet_l = Some(idx);
                }
            }
        }

        // Preserve exact Peper/Kuroda spin-orbit singlet-triplet mixing angles for J = L (P1, D2, F3),
        // matching the relative column phase of `u_ls_to_jj` against Peper/Kuroda's positive top-row convention.
        let mut rotations = Vec::new();
        if let (Some(i0), Some(i1)) = (idx_singlet_l, idx_triplet_l) {
            let lf = l as f64;
            let s0 = u_ls_to_jj(0.0, 0.5, 0.5, lf, 0.5, lf + 0.5, lf, 0.0, lf);
            let s1 = u_ls_to_jj(0.0, 0.5, 0.5, lf, 0.5, lf + 0.5, lf, 1.0, lf);
            let phase_sgn = if s0 * s1 >= 0.0 { 1.0 } else { -1.0 };
            let raw_rot = match l {
                1 => Some(vec![-0.08410871, 120.37555, -9314.23]),
                2 => Some(vec![0.21157531, -15.3844]),
                3 => Some(vec![-0.0208481417, 0.239045493]),
                _ => None,
            };
            if let Some(poly) = raw_rot {
                let signed_poly: Vec<f64> = poly.into_iter().map(|c| phase_sgn * c).collect();
                rotations.push((i0, i1, signed_poly));
            }
        }

        Ok(FanoMqdtSpec {
            l,
            f,
            i_nuc,
            r_mu_cm: rmu,
            e_ref_cm: self.i_fc_hi_cm,
            thresholds_cm,
            u_base: u_mat,
            open_channels,
            mu_polys,
            rotations,
            singlet_alpha_indices: singlet_idx,
            triplet_alpha_indices: triplet_idx,
            min_nu: None,
        })
    }

    pub(super) fn build_sr87_model(&self, l: usize, f: f64) -> Result<FanoMqdtSpec> {
        if l >= 4 {
            return self.build_high_l_core_pol_model(l, f);
        }
        let rmu = self.data.r_mu_cm.value;
        let i_nuc = 4.5;
        let (fj_chans, ls_chans, u_mat) = u_ls_to_fj_matrix(l, i_nuc, f);
        if fj_chans.is_empty() {
            bail!("no allowed FJ channels for 87Sr (L={l}, F={f})");
        }

        // Asymptotic 88Sr LS quantum defects (Ding et al., PRA 98, 042505, 2018, Table III;
        // Vaillant 2012/2024; ARC 3.0 / Sansonetti-Nave 5snf) expressed mod 1 as
        // mu(eps) = mu0 + alpha*eps + beta*eps^2:
        let ls_mu_poly = |s: usize, j: f64| -> Vec<f64> {
            let ji = j.round() as usize;
            match (l, s, ji) {
                // 5sns 1S0 (Brienza et al., PRA 108, 022815 (2023), Table II, mod 1)
                // and 3S1 (Couturier et al., PRA 99, 022503 (2019), Table I, mod 1).
                // Note: both papers tabulate fixed (n - delta_0)^-2 Ritz series; FanoMqdtSpec evaluates
                // energy-dependent eps = (E - E_ref)/R_mu relative to the upper hyperfine threshold
                // (O(1e-7) defect difference for n >= 30).
                (0, 0, 0) => vec![0.2688559, -0.0879, -3.36],
                (0, 1, 1) => vec![0.370778, 0.418, -0.3],
                // 5snp 1P1 (2.7295 - 4.67/nu^2) & 3P0,1,2 (2.8866, 2.8824, 2.8719)
                (1, 0, 1) => vec![0.7295, -4.67],
                (1, 1, 0) => vec![0.8866, 0.44],
                (1, 1, 1) => vec![0.8824, 0.44],
                (1, 1, 2) => vec![0.8719, 0.44],
                // 5snd 1D2, 3D1, 3D2, 3D3 (Ding 2018 PRA 98, 042505 Table III)
                (2, 0, 2) => vec![0.3807, -39.41, -1090.0],
                (2, 1, 1) => vec![0.673, -5.4, -8166.0],
                (2, 1, 2) => vec![0.662, -15.4, -9804.0],
                (2, 1, 3) => vec![0.612, -41.4, -15363.0],
                // 5snf 1F3 (0.0909 - 2.44/nu^2 + 62/nu^4) & 3F2,3,4 (ARC 3.0 / Sansonetti-Nave)
                (3, 0, 3) => vec![0.0909, -2.44, 62.0],
                (3, 1, 2) => vec![0.120, -2.2, 100.0],
                (3, 1, 3) => vec![0.119, -2.0, 100.0],
                (3, 1, 4) => vec![0.120, -2.4, 120.0],
                _ => core_polarization_mu_poly(
                    l,
                    self.data.alpha_d_core_au.value,
                    self.data.alpha_q_core_au.value,
                ),
            }
        };

        let mut thresholds_cm = Vec::with_capacity(fj_chans.len());
        let mut open_channels = Vec::with_capacity(fj_chans.len());
        for (idx, &(fc, jr)) in fj_chans.iter().enumerate() {
            let th = if fc > i_nuc { self.i_fc_plus_cm } else { self.i_fc_minus_cm };
            thresholds_cm.push(th);
            open_channels.push(FjOpenChannel { idx, fc, lr: l, jr });
        }

        let mut mu_polys = Vec::with_capacity(ls_chans.len());
        let mut singlet_idx = Vec::new();
        let mut triplet_idx = Vec::new();
        for (idx, &(s, j)) in ls_chans.iter().enumerate() {
            mu_polys.push(ls_mu_poly(s, j));
            if s == 0 {
                singlet_idx.push(idx);
            } else {
                triplet_idx.push(idx);
            }
        }

        // High-n 5snd 1D2-3D2 spin-orbit mixing (Ding et al., PRA 98, 042505, 2018, Eq. 7,
        // |theta| = 0.14 rad; valid for nu >= SR87_5SND_MIN_NU above the 4d6s perturber).
        // In `u_ls_to_fj_matrix`'s (S+L)J coupling order, `|3D2>` carries a `(-1)^(L+S-J) = -1`
        // phase relative to Ding's (L+S)J convention, so `theta_SL = +0.14`.
        let mut rotations = Vec::new();
        if l == 2 {
            if let (Some(i_1d2), Some(i_3d2)) = (
                ls_chans.iter().position(|&(s, j)| s == 0 && (j - 2.0).abs() < 1.0e-6),
                ls_chans.iter().position(|&(s, j)| s == 1 && (j - 2.0).abs() < 1.0e-6),
            ) {
                rotations.push((i_1d2, i_3d2, vec![0.14]));
            }
        }

        Ok(FanoMqdtSpec {
            l,
            f,
            i_nuc,
            r_mu_cm: rmu,
            e_ref_cm: self.i_fc_hi_cm,
            thresholds_cm,
            u_base: u_mat,
            open_channels,
            mu_polys,
            rotations,
            singlet_alpha_indices: singlet_idx,
            triplet_alpha_indices: triplet_idx,
            min_nu: (l == 2).then_some(SR87_5SND_MIN_NU),
        })
    }
}

/// Build the published Peper 2025 (Tables S1-S6, App. D) and Kuroda 2025 (Tables S1-S8) Fano MQDT
/// models for even-isotope `174Yb` (`I = 0`), covering `S` (`1S0`, `3S1`), `P` (`3P0`, `1,3P1`, `3P2`),
/// `D` (`3D1`, `1,3D2`, `3D3`), `F` (`3F2`, `1,3F3`, `3F4`), and `jj`-coupled `G` (`3G3`, `+-G4`, `3G5`).
pub fn build_yb174_fano_model(r_mu_cm: f64, l: usize, s: usize, j: f64) -> Option<FanoMqdtSpec> {
    let ip = 50_443.070_393;
    let ji = j.round() as usize;
    match (l, s, ji) {
        // Kuroda 2025 Table S2 (arXiv:2507.11487, refining Peper 2025 Table S1): 6sns 1S0 (6 channels)
        (0, 0, 0) => {
            let mut u = Mat::<f64>::identity(6, 6);
            u[(2, 2)] = (2.0_f64 / 3.0).sqrt();
            u[(2, 4)] = -(1.0_f64 / 3.0).sqrt();
            u[(4, 2)] = (1.0_f64 / 3.0).sqrt();
            u[(4, 4)] = (2.0_f64 / 3.0).sqrt();
            Some(FanoMqdtSpec {
                l: 0,
                f: 0.0,
                i_nuc: 0.0,
                r_mu_cm,
                e_ref_cm: ip,
                thresholds_cm: vec![ip, 83967.7, 80835.39, 83967.7, 77504.98, 83967.7],
                u_base: u,
                open_channels: vec![FjOpenChannel { idx: 0, fc: 0.5, lr: 0, jr: 0.5 }],
                mu_polys: vec![
                    vec![0.355101645, 0.277673956],
                    vec![0.204537535],
                    vec![0.116393648],
                    vec![0.295439966],
                    vec![0.257664798],
                    vec![0.155797119],
                ],
                rotations: vec![
                    (0, 1, vec![0.126557575]),
                    (0, 2, vec![0.300103593]),
                    (0, 3, vec![0.056987912]),
                    (2, 3, vec![0.114312578]),
                    (2, 4, vec![0.0986363362]),
                    (0, 5, vec![0.142498543]),
                ],
                singlet_alpha_indices: vec![0],
                triplet_alpha_indices: vec![],
                min_nu: None,
            })
        }
        // Peper 2025 Table S6 / Wilson 2022: 6sns 3S1 (single channel, valid for n >= 26)
        (0, 1, 1) => Some(FanoMqdtSpec {
            l: 0,
            f: 1.0,
            i_nuc: 0.0,
            r_mu_cm,
            e_ref_cm: ip,
            thresholds_cm: vec![ip],
            u_base: Mat::<f64>::identity(1, 1),
            open_channels: vec![FjOpenChannel { idx: 0, fc: 0.5, lr: 0, jr: 0.5 }],
            mu_polys: vec![vec![0.438426851, 3.91762642, -10612.6828, 8017432.38, -2582622910.0]],
            rotations: vec![],
            singlet_alpha_indices: vec![],
            triplet_alpha_indices: vec![0],
            min_nu: None,
        }),
        // Kuroda 2025 Table S3 (refining Peper 2025 Table S5): 6snp 3P0 (2 channels)
        (1, 1, 0) => Some(FanoMqdtSpec {
            l: 1,
            f: 0.0,
            i_nuc: 0.0,
            r_mu_cm,
            e_ref_cm: ip,
            thresholds_cm: vec![ip, 83967.7],
            u_base: Mat::<f64>::identity(2, 2),
            open_channels: vec![FjOpenChannel { idx: 0, fc: 0.5, lr: 1, jr: 0.5 }],
            mu_polys: vec![vec![0.953661478, -0.287531374], vec![0.198460766]],
            rotations: vec![(0, 1, vec![0.163343232])],
            singlet_alpha_indices: vec![],
            triplet_alpha_indices: vec![0],
            min_nu: None,
        }),
        // Kuroda 2025 Table S4 (arXiv:2507.11487, refining Peper 2025 Table S3): coupled 6snp 1P1 / 3P1 (6 channels)
        (1, 0 | 1, 1) => {
            let mut u = Mat::<f64>::identity(6, 6);
            u[(0, 0)] = (2.0_f64 / 3.0).sqrt();
            u[(0, 1)] = (1.0_f64 / 3.0).sqrt();
            u[(1, 0)] = -(1.0_f64 / 3.0).sqrt();
            u[(1, 1)] = (2.0_f64 / 3.0).sqrt();
            let spec = FanoMqdtSpec {
                l: 1,
                f: 1.0,
                i_nuc: 0.0,
                r_mu_cm,
                e_ref_cm: ip,
                thresholds_cm: vec![ip, ip, 83967.7, 83967.7, 83967.7, 83967.7],
                u_base: u,
                open_channels: vec![
                    FjOpenChannel { idx: 0, fc: 0.5, lr: 1, jr: 1.5 },
                    FjOpenChannel { idx: 1, fc: 0.5, lr: 1, jr: 0.5 },
                ],
                mu_polys: vec![
                    vec![0.922709076, 2.60055203],
                    vec![0.982084772, -5.45063476],
                    vec![0.228518316],
                    vec![0.206081775],
                    vec![0.193527605],
                    vec![0.181533031],
                ],
                rotations: vec![
                    (0, 1, vec![-0.08410871, 120.37555, -9314.23]),
                    (0, 2, vec![-0.07317986]),
                    (0, 3, vec![-0.06651879]),
                    (0, 4, vec![-0.02212194]),
                    (0, 5, vec![-0.10452109]),
                    (1, 2, vec![0.02477464]),
                    (1, 3, vec![0.05763934]),
                    (1, 4, vec![0.0860644]),
                    (1, 5, vec![0.04993818]),
                ],
                singlet_alpha_indices: vec![0],
                triplet_alpha_indices: vec![1],
                min_nu: None,
            };
            Some(spec.rephase_spin_first_open_channels())
        }
        // Kuroda 2025 Table S5 (refining Peper 2025 Table S4): 6snp 3P2 (4 channels)
        (1, 1, 2) => Some(FanoMqdtSpec {
            l: 1,
            f: 2.0,
            i_nuc: 0.0,
            r_mu_cm,
            e_ref_cm: ip,
            thresholds_cm: vec![ip, 83967.7, 83967.7, 83967.7],
            u_base: Mat::<f64>::identity(4, 4),
            open_channels: vec![FjOpenChannel { idx: 0, fc: 0.5, lr: 1, jr: 1.5 }],
            mu_polys: vec![
                vec![0.925150932, -2.69197178, 66.7159709],
                vec![0.230028034],
                vec![0.209224174],
                vec![0.186236574],
            ],
            rotations: vec![
                (0, 1, vec![0.0706189664]),
                (0, 2, vec![0.0231221428]),
                (0, 3, vec![-0.0291730345]),
            ],
            singlet_alpha_indices: vec![],
            triplet_alpha_indices: vec![0],
            min_nu: None,
        }),
        // Peper 2025 App. D (Table 174_3D1_3D3): 6snd 3D1 (single channel, valid for n >= 28)
        (2, 1, 1) => Some(FanoMqdtSpec {
            l: 2,
            f: 1.0,
            i_nuc: 0.0,
            r_mu_cm,
            e_ref_cm: ip,
            thresholds_cm: vec![ip],
            u_base: Mat::<f64>::identity(1, 1),
            open_channels: vec![FjOpenChannel { idx: 0, fc: 0.5, lr: 2, jr: 1.5 }],
            mu_polys: vec![vec![0.75258093, 0.382628525, -483.120633]],
            rotations: vec![],
            singlet_alpha_indices: vec![],
            triplet_alpha_indices: vec![0],
            min_nu: None,
        }),
        // Kuroda 2025 Table S6 (refining Peper Table S2): coupled 6snd 1D2 / 3D2 (5 channels)
        (2, 0 | 1, 2) => {
            let mut u = Mat::<f64>::identity(5, 5);
            u[(0, 0)] = (3.0_f64 / 5.0).sqrt();
            u[(0, 1)] = (2.0_f64 / 5.0).sqrt();
            u[(1, 0)] = -(2.0_f64 / 5.0).sqrt();
            u[(1, 1)] = (3.0_f64 / 5.0).sqrt();
            let spec = FanoMqdtSpec {
                l: 2,
                f: 2.0,
                i_nuc: 0.0,
                r_mu_cm,
                e_ref_cm: ip,
                thresholds_cm: vec![ip, ip, 83967.7, 83967.7, 79725.35],
                u_base: u,
                open_channels: vec![
                    FjOpenChannel { idx: 0, fc: 0.5, lr: 2, jr: 2.5 },
                    FjOpenChannel { idx: 1, fc: 0.5, lr: 2, jr: 1.5 },
                ],
                mu_polys: vec![
                    vec![0.729513646, -0.0377841183],
                    vec![0.752292223, 0.104072325],
                    vec![0.19612036],
                    vec![0.233752026],
                    vec![0.152911249],
                ],
                rotations: vec![
                    (0, 1, vec![0.21157531, -15.3844]),
                    (0, 2, vec![0.00521559431]),
                    (0, 3, vec![0.0398131577]),
                    (1, 3, vec![-0.0071658109]),
                    (0, 4, vec![0.10481227]),
                    (1, 4, vec![0.0721660042]),
                ],
                singlet_alpha_indices: vec![0],
                triplet_alpha_indices: vec![1],
                min_nu: None,
            };
            Some(spec.rephase_spin_first_open_channels())
        }
        // Kuroda 2025 Table S1: 6snd 3D3 (single channel, valid for n >= 28)
        (2, 1, 3) => Some(FanoMqdtSpec {
            l: 2,
            f: 3.0,
            i_nuc: 0.0,
            r_mu_cm,
            e_ref_cm: ip,
            thresholds_cm: vec![ip],
            u_base: Mat::<f64>::identity(1, 1),
            open_channels: vec![FjOpenChannel { idx: 0, fc: 0.5, lr: 2, jr: 2.5 }],
            mu_polys: vec![vec![0.72902016, -0.705328923, 829.238844]],
            rotations: vec![],
            singlet_alpha_indices: vec![],
            triplet_alpha_indices: vec![0],
            min_nu: None,
        }),
        // Kuroda 2025 Table S1: 6snf 3F2 (single channel)
        (3, 1, 2) => Some(FanoMqdtSpec {
            l: 3,
            f: 2.0,
            i_nuc: 0.0,
            r_mu_cm,
            e_ref_cm: ip,
            thresholds_cm: vec![ip],
            u_base: Mat::<f64>::identity(1, 1),
            open_channels: vec![FjOpenChannel { idx: 0, fc: 0.5, lr: 3, jr: 2.5 }],
            mu_polys: vec![vec![0.0718252326, -1.00091963, -106.291066]],
            rotations: vec![],
            singlet_alpha_indices: vec![],
            triplet_alpha_indices: vec![0],
            min_nu: None,
        }),
        // Kuroda 2025 Table S7: coupled 6snf 1F3 / 3F3 (7 channels)
        (3, 0 | 1, 3) => {
            let mut u = Mat::<f64>::identity(7, 7);
            u[(0, 0)] = (4.0_f64 / 7.0).sqrt();
            u[(0, 1)] = (3.0_f64 / 7.0).sqrt();
            u[(1, 0)] = -(3.0_f64 / 7.0).sqrt();
            u[(1, 1)] = (4.0_f64 / 7.0).sqrt();
            let spec = FanoMqdtSpec {
                l: 3,
                f: 3.0,
                i_nuc: 0.0,
                r_mu_cm,
                e_ref_cm: ip,
                thresholds_cm: vec![ip, ip, 83967.7, 83967.7, 83967.7, 83967.7, 83967.7],
                u_base: u,
                open_channels: vec![
                    FjOpenChannel { idx: 0, fc: 0.5, lr: 3, jr: 3.5 },
                    FjOpenChannel { idx: 1, fc: 0.5, lr: 3, jr: 2.5 },
                ],
                mu_polys: vec![
                    vec![0.276158949, -12.7258012],
                    vec![0.0715123712, -0.768462937],
                    vec![0.239015576],
                    vec![0.226770354],
                    vec![0.175354845],
                    vec![0.196660618],
                    vec![0.21069642],
                ],
                rotations: vec![
                    (0, 1, vec![-0.0208481417, 0.239045493]),
                    (0, 2, vec![-0.00411835457]),
                    (0, 3, vec![-0.0962784945]),
                    (0, 4, vec![0.132826901]),
                    (0, 5, vec![-0.0439244317]),
                    (0, 6, vec![0.0508460294]),
                    (1, 2, vec![-0.0376574252]),
                    (1, 3, vec![0.026944623]),
                    (1, 4, vec![-0.0148474857]),
                    (1, 5, vec![-0.0521244126]),
                    (1, 6, vec![0.0349516329]),
                ],
                singlet_alpha_indices: vec![0],
                triplet_alpha_indices: vec![1],
                min_nu: None,
            };
            Some(spec.rephase_spin_first_open_channels())
        }
        // Kuroda 2025 Table S1: 6snf 3F4 (single channel)
        (3, 1, 4) => Some(FanoMqdtSpec {
            l: 3,
            f: 4.0,
            i_nuc: 0.0,
            r_mu_cm,
            e_ref_cm: ip,
            thresholds_cm: vec![ip],
            u_base: Mat::<f64>::identity(1, 1),
            open_channels: vec![FjOpenChannel { idx: 0, fc: 0.5, lr: 3, jr: 3.5 }],
            mu_polys: vec![vec![0.0839027969, -2.91009023]],
            rotations: vec![],
            singlet_alpha_indices: vec![],
            triplet_alpha_indices: vec![0],
            min_nu: None,
        }),
        // Kuroda 2025 Table S1: 6sng 3G3 (single channel)
        (4, 1, 3) => Some(FanoMqdtSpec {
            l: 4,
            f: 3.0,
            i_nuc: 0.0,
            r_mu_cm,
            e_ref_cm: ip,
            thresholds_cm: vec![ip],
            u_base: Mat::<f64>::identity(1, 1),
            open_channels: vec![FjOpenChannel { idx: 0, fc: 0.5, lr: 4, jr: 3.5 }],
            mu_polys: vec![vec![0.0260964574, -0.14139526]],
            rotations: vec![],
            singlet_alpha_indices: vec![],
            triplet_alpha_indices: vec![0],
            min_nu: None,
        }),
        // Kuroda 2025 Table S8: jj-coupled 6sng +G4 / -G4 (2 channels)
        // Fixes published Tab. S8 row/col transposition of mu^{(0)} and mu^{(2)};
        // u_base[(0,0)] = -1 aligns (j_c, j_r) Condon-Shortley phase with Kuroda's theta_12 = -0.0822
        // so +G4 shifts toward 1G4 (g_J = 1.0182 vs measured 1.0174) and -G4 toward 3G4 (1.0319 vs 1.0327).
        (4, 0 | 1, 4) => {
            let mut u = Mat::<f64>::identity(2, 2);
            u[(0, 0)] = -1.0;
            Some(FanoMqdtSpec {
                l: 4,
                f: 4.0,
                i_nuc: 0.0,
                r_mu_cm,
                e_ref_cm: ip,
                thresholds_cm: vec![ip, ip],
                u_base: u,
                open_channels: vec![
                    FjOpenChannel { idx: 0, fc: 0.5, lr: 4, jr: 4.5 },
                    FjOpenChannel { idx: 1, fc: 0.5, lr: 4, jr: 3.5 },
                ],
                mu_polys: vec![vec![0.0262659964, -0.148808463], vec![0.0254568575, -0.134219071]],
                rotations: vec![(0, 1, vec![-0.08222676])],
                singlet_alpha_indices: vec![],
                triplet_alpha_indices: vec![],
                min_nu: None,
            })
        }
        // Kuroda 2025 Table S1: 6sng 3G5 (single channel)
        (4, 1, 5) => Some(FanoMqdtSpec {
            l: 4,
            f: 5.0,
            i_nuc: 0.0,
            r_mu_cm,
            e_ref_cm: ip,
            thresholds_cm: vec![ip],
            u_base: Mat::<f64>::identity(1, 1),
            open_channels: vec![FjOpenChannel { idx: 0, fc: 0.5, lr: 4, jr: 4.5 }],
            mu_polys: vec![vec![0.02529201, -0.11588052]],
            rotations: vec![],
            singlet_alpha_indices: vec![],
            triplet_alpha_indices: vec![0],
            min_nu: None,
        }),
        _ => None,
    }
}
