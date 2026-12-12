pub struct Isotope {
    pub species: &'static str,
    pub z: u32,
    pub mass: u32,
    pub net_core_charge: u32,
    pub spin: f64,
    pub moment_nm: f64,
    // State label, Dirac kappa, measured A (MHz). All are lowest valence of that kappa.
    pub levels: &'static [(&'static str, i32, f64)],
}

// Alkali A values: Allegrini, Arimondo & Orozco, J. Phys. Chem. Ref. Data
// 51, 043102 (2022), doi:10.1063/5.0098061, and Steck's Rb/Cs D-line tables.
// For J=1/2 the interval has magnitude (I+1/2)|A|. The sign follows the
// ordering of F levels. Ca: Arbes et al., Z. Phys. D 31, 27 (1994);
// Sr: Sunaoshi et al., Hyperfine Interact. 78, 241 (1993), 5002.368 MHz;
// Yb: ground-state microwave standard, arXiv:2309.05323, 12642.8121 MHz.
pub const ISOTOPES: &[Isotope] = &[
    Isotope {
        species: "7Li",
        z: 3,
        mass: 7,
        net_core_charge: 1,
        spin: 1.5,
        moment_nm: 3.256427,
        levels: &[("2S1/2", -1, 401.752)],
    },
    Isotope {
        species: "23Na",
        z: 11,
        mass: 23,
        net_core_charge: 1,
        spin: 1.5,
        moment_nm: 2.217522,
        levels: &[("3S1/2", -1, 885.813)],
    },
    Isotope {
        species: "87Rb",
        z: 37,
        mass: 87,
        net_core_charge: 1,
        spin: 1.5,
        moment_nm: 2.751818,
        levels: &[("5S1/2", -1, 3417.341), ("5P1/2", 1, 407.25), ("5P3/2", -2, 84.7185)],
    },
    Isotope {
        species: "133Cs",
        z: 55,
        mass: 133,
        net_core_charge: 1,
        spin: 3.5,
        moment_nm: 2.582025,
        levels: &[("6S1/2", -1, 2298.1579), ("6P1/2", 1, 291.920), ("6P3/2", -2, 50.288)],
    },
    Isotope {
        species: "43Ca+",
        z: 20,
        mass: 43,
        net_core_charge: 2,
        spin: 3.5,
        moment_nm: -1.3173,
        levels: &[("4S1/2", -1, -806.402)],
    },
    Isotope {
        species: "87Sr+",
        z: 38,
        mass: 87,
        net_core_charge: 2,
        spin: 4.5,
        moment_nm: -1.093603,
        levels: &[("5S1/2", -1, -1000.474)],
    },
    Isotope {
        species: "171Yb+",
        z: 70,
        mass: 171,
        net_core_charge: 2,
        spin: 0.5,
        moment_nm: 0.49367,
        levels: &[("6S1/2", -1, 12642.812)],
    },
];
