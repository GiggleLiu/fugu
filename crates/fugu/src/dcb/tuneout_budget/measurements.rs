//! Spectroscopy inputs and independent tune-out references for the budget tests.

pub(in crate::dcb) struct Measurement {
    pub(in crate::dcb) species: &'static str,
    pub(in crate::dcb) ground_n: usize,
    pub(in crate::dcb) ionization_cm: f64,
    /// Excitation wavenumbers from the ground hyperfine centroid, in ascending J order.
    pub(in crate::dcb) d_cm: [f64; 2],
    pub(in crate::dcb) next_p_cm: [f64; 2],
    pub(in crate::dcb) nuclear_spin: f64,
    pub(in crate::dcb) ground_hfs_ghz: f64,
    pub(in crate::dcb) d_hfs_a_ghz: [f64; 2],
    pub(in crate::dcb) d_hfs_b_ghz: [f64; 2],
    pub(in crate::dcb) wavelength_nm: f64,
    pub(in crate::dcb) sigma_nm: f64,
    /// Ground F for a resolved scalar measurement. The potassium reference uses a beam.
    pub(in crate::dcb) f: Option<usize>,
}

pub(in crate::dcb) fn measurements() -> [Measurement; 3] {
    const GHZ_PER_INVERSE_CM: f64 = 29.979_245_8;

    // The embedded atom records supply the ionization limits, ground hyperfine intervals,
    // nuclear spins, and next-P level energies (ionization limit minus binding anchor).
    [
        Measurement {
            // D centroids and P hyperfine constants from Falke et al., PRA 74, 032503 (2006).
            // Tune-out from Holmgren et al., PRL 109, 243004 (2012).
            species: "39K",
            ground_n: 4,
            ionization_cm: 35_009.813_971,
            next_p_cm: [24_701.382, 24_720.139],
            nuclear_spin: 1.5,
            ground_hfs_ghz: 0.461_719_720_1,
            d_cm: [389_286.184_353, 391_016.296_050].map(|freq| freq / GHZ_PER_INVERSE_CM),
            d_hfs_a_ghz: [0.027_775, 0.006_093],
            d_hfs_b_ghz: [0.0, 0.002_786],
            wavelength_nm: 768.9712,
            sigma_nm: 0.0015,
            f: None,
        },
        Measurement {
            // D centroids and P hyperfine constants from Steck, Rubidium 87 D Line Data,
            // Tables 3–5. Scalar tune-out at B=0 from Leonard et al., PRA 95, 059901 (2017).
            species: "87Rb",
            ground_n: 5,
            ionization_cm: 33_690.804_84,
            next_p_cm: [23_715.081_04, 23_792.591_04],
            nuclear_spin: 1.5,
            ground_hfs_ghz: 6.834_682_610_9,
            d_cm: [12_578.950_981_47, 12_816.549_389_93],
            d_hfs_a_ghz: [0.407_25, 0.084_718_5],
            d_hfs_b_ghz: [0.0, 0.012_496_5],
            wavelength_nm: 790.032_326,
            sigma_nm: 0.000_032,
            f: Some(2),
        },
        Measurement {
            // D centroids and P hyperfine constants from Steck, Cesium D Line Data,
            // Tables 3–5. Scalar tune-out at B=0 from Ratkata et al., PRA 104, 052813 (2021).
            species: "133Cs",
            ground_n: 6,
            ionization_cm: 31_406.467_732_5,
            next_p_cm: [21_765.348, 21_946.397],
            nuclear_spin: 3.5,
            ground_hfs_ghz: 9.192_631_77,
            d_cm: [11_178.268_160_7, 11_732.307_104_9],
            d_hfs_a_ghz: [0.291_920_1, 0.050_288_27],
            d_hfs_b_ghz: [0.0, -0.000_493_4],
            wavelength_nm: 880.217_90,
            sigma_nm: 0.000_40_f64.hypot(0.000_08),
            f: Some(3),
        },
    ]
}
