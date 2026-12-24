//! Stable names for the physical methods used in numerical results.

use serde::{Deserialize, Serialize};

// Keep enumeration, serialization and documentation in agreement.
macro_rules! methods {
    ($(#[doc = $doc:literal] $variant:ident => ($id:literal, $name:literal)),+ $(,)?) => {
        /// A computational method or stored source contributing to a reported value.
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
        pub enum Method {
            $(#[doc = $doc] #[serde(rename = $id)] $variant),+
        }

        impl Method {
            /// Every method supported by the result schema.
            pub const ALL: &'static [Self] = &[$(Self::$variant),+];

            /// Stable snake_case identifier used in JSON.
            pub const fn id(self) -> &'static str {
                match self { $(Self::$variant => $id),+ }
            }

            /// Human-readable name.
            pub const fn display_name(self) -> &'static str {
                match self { $(Self::$variant => $name),+ }
            }

            /// One-sentence account of the computation or source.
            pub fn description(self) -> &'static str {
                match self { $(Self::$variant => $doc),+ }.trim()
            }
        }
    };
}

methods! {
    /// Solves a single valence electron in the effective potential of the nucleus and ionic core.
    OneElectronModelPotential => ("one_electron_model_potential", "One-electron model potential"),
    /// Evaluates the reduced-mass hydrogenic energy formula, with analytic fine structure where included.
    HydrogenAnalytic => ("hydrogen_analytic", "Analytic hydrogen"),
    /// Adds leading recoil, one-loop self-energy and vacuum polarization for light hydrogenic levels.
    BoundStateQed => ("bound_state_qed", "Bound-state QED and recoil"),
    /// Evaluates the measured Ritz series coefficients to obtain effective principal quantum numbers and binding energies.
    RitzQuantumDefect => ("ritz_quantum_defect", "Ritz quantum defects"),
    /// Solves the divalent quantum-defect ladders with Lu–Fano multichannel mixing where available.
    TwoElectronMqdt => ("two_electron_mqdt", "Two-electron MQDT"),
    /// Solves the Fano determinant after an FJ frame transformation across hyperfine-split ionization thresholds.
    HyperfineMqdt => ("hyperfine_mqdt", "Multichannel hyperfine MQDT"),
    /// Computes two-valence CI in a four-component frozen-core Dirac–Fock basis with Brueckner orbitals and static RPA dressing.
    DcbCi => ("dcb_ci", "Four-component relativistic CI"),
    /// Predicts centroid isotope shifts from a weighted fit of mass and field shifts to retained transitions.
    IsotopeFit => ("isotope_fit", "Isotope-shift fit"),
    /// Leading recoil component from the electronic frequency and evaluated atomic masses.
    NormalMassShift => ("normal_mass_shift", "Normal mass shift"),
    /// Differentiates the signed two-electron momentum interaction with a relaxed Dirac–Fock core.
    SpecificMassShift => ("specific_mass_shift", "Specific mass shift"),
    /// Reads the value from the electronic or nuclear data catalog or a stored literature table.
    StoredCatalog => ("stored_catalog", "Stored catalog"),
    /// Integrates Coulomb radial wavefunctions and combines them with angular matrix elements and available channel weights.
    CoulombRadial => ("coulomb_radial", "Coulomb radial integrals"),
    /// Matches the inner Brueckner FE-DVR solution to the outer Numerov wavefunction for low-lying to Rydberg transitions.
    MatchedRadial => ("matched_radial", "FE-DVR–Numerov matching"),
    /// Uses two-electron CI with a GW self-energy and TDHF–RPA to compute polarizabilities and clock magic wavelengths.
    CiRpa => ("ci_rpa", "Two-electron CI+MBPT+RPA"),
    /// Computes the asymptotic multipole interaction from direct matrix elements and second-order sums over pair channels.
    PerturbativePair => ("perturbative_pair", "Perturbative pair interaction"),
    /// Diagonalises the multipole-coupled two-atom Hamiltonian at each interatomic separation.
    PairDiagonalisation => ("pair_diagonalisation", "Pair diagonalisation"),
    /// Integrates the product of continuum-complete imaginary-frequency polarizabilities to obtain the ground-state dispersion coefficient.
    CasimirPolder => ("casimir_polder", "Casimir–Polder dispersion"),
    /// Obtains quantum defects by matching a four-component inner solution with a Bloch boundary operator to outer Coulomb functions.
    DiracBlochQdt => ("dirac_bloch_qdt", "Four-component Dirac–Bloch QDT"),
    /// Evaluates observables from four-component Dirac–Fock orbitals.
    DiracFock => ("dirac_fock", "Four-component Dirac–Fock"),
    /// Evaluates selection rules, Landé factors and reduced angular matrix elements using angular momentum identities.
    AngularAlgebra => ("angular_algebra", "Angular momentum algebra"),
    /// Computes continuum-complete ground-state response by solving the Sternheimer equation with RPA core polarization.
    SternheimerRpa => ("sternheimer_rpa", "Sternheimer + RPA"),
    /// Sums electric-dipole strengths and energy denominators to obtain the valence polarizability.
    SumOverStates => ("sum_over_states", "Sum over states"),
    /// Subtracts the high-frequency free-electron and vector sum rules from the scalar and vector Rydberg polarizabilities.
    SumRuleSubtracted => ("sum_rule_subtracted", "Sum-rule-subtracted response"),
    /// Diagonalises an atomic basis Hamiltonian including Stark, Zeeman or diamagnetic couplings.
    FieldDiagonalisation => ("field_diagonalisation", "Single-atom field diagonalisation"),
    /// Computes the weak-field DC polarizability from the dipole-coupling sum over the field-map basis.
    StarkPerturbation => ("stark_perturbation", "Second-order Stark response"),
    /// Integrates the energy-normalized quantum-defect continuum to compute direct blackbody photoionization.
    BoundFreeNumerov => ("bound_free_numerov", "Bound-free Numerov integration"),
    /// Integrates supplied energy-normalized continuum dipoles over the thermal spectrum.
    SuppliedContinuum => ("supplied_continuum", "Supplied continuum dipoles"),
    /// Evaluates the ground-state hyperfine Zeeman energies and field derivatives with the Breit–Rabi formula.
    BreitRabi => ("breit_rabi", "Breit–Rabi formula"),
    /// Averages the Rydberg electron density over a finite-waist laser intensity profile and adds the ionic core response.
    Ponderomotive => ("ponderomotive", "Ponderomotive averaging"),
    /// Fits pole-safe single- and multichannel quantum-defect models to the supplied levels.
    MqdtFit => ("mqdt_fit", "MQDT parameter fit"),
    /// Solves the four-component Dirac–Fock equations and the linearized core response in a dual-kinetic-balance basis.
    DiracFockRpa => ("dirac_fock_rpa", "Four-component Dirac–Fock + RPA"),
    /// Computes all-order valence energies and electric-dipole amplitudes with linearised single and double excitations.
    LinearisedCcsd => ("linearised_ccsd", "Linearised CCSD"),
    /// Adds perturbative triples to four-component coupled-cluster singles and doubles results.
    CcsdPerturbativeTriples => ("ccsd_perturbative_triples", "CCSD with perturbative triples"),
    /// Matches an inner FE-DVR R-matrix to outer Coulomb functions to solve bound-state energies.
    SeatonRMatrix => ("seaton_r_matrix", "Seaton R-matrix"),
    /// Discretizes radial operators on a finite-element Gauss–Lobatto grid.
    FeDvr => ("fe_dvr", "Finite-element DVR"),
    /// Computes ionic-core response with j-subshell RPA on a scalar-relativistic ZORA Dirac–Fock basis.
    ZoraRpa => ("zora_rpa", "ZORA Dirac–Fock + RPA"),
    /// Includes leading iterative triples feedback in the coupled-cluster amplitudes.
    Ccsdt1b => ("ccsdt_1b", "CCSDT-1b"),
    /// Solves symmetry-projected active-space iterative coupled-cluster singles, doubles, and triples.
    Ccsdt => ("ccsdt", "Projected active-space CCSDT"),
    /// Solves nonlinear coupled-cluster singles and doubles on a four-component Dirac–Fock reference.
    Ccsd => ("ccsd", "Nonlinear CCSD"),
    /// Computes electron-attachment roots and properties of the similarity-transformed four-component CCSD Hamiltonian.
    EaEomCcsd => ("ea_eom_ccsd", "EA-EOM-CCSD"),
    /// Computes electron-attachment roots and properties of the projected active-space CCSDT Hamiltonian.
    EaEomCcsdt => ("ea_eom_ccsdt", "Projected active-space EA-EOM-CCSDT"),
    /// Computes double-electron-attachment roots and properties of the similarity-transformed four-component CCSD Hamiltonian.
    DeaEomCcsd => ("dea_eom_ccsd", "DEA-EOM-CCSD"),
    /// Computes excitation energies and properties of the similarity-transformed four-component CCSD Hamiltonian.
    EeEomCcsd => ("ee_eom_ccsd", "EE-EOM-CCSD"),
    /// Extrapolates correlated energies to the complete basis set limit using the two-point (l + 1/2)^{-3} partial-wave law.
    CbsExtrapolation => ("cbs_extrapolation", "Partial-wave CBS extrapolation"),
    /// Computes the perturbative connected triples correction to an electron-attachment root.
    EaEomCcsdTriples => ("ea_eom_ccsd_triples", "EA-EOM-CCSD with connected triples"),
    /// Computes the perturbative connected triples correction to an excitation root.
    EeEomCcsdTriples => ("ee_eom_ccsd_triples", "EE-EOM-CCSD(T)(a)*"),
    /// Differentiates the electron-attachment energy including the response of the coupled-cluster core.
    EaCcsdResponse => ("ea_ccsd_response", "Relaxed EA-CCSD response"),
    /// Differentiates the projected active-space EA-EOM-CCSDT energy including full core response.
    EaCcsdtResponse => ("ea_ccsdt_response", "Relaxed EA-CCSDT response"),
    /// Computes the response of the closed-shell coupled-cluster ground state including amplitude relaxation.
    CcsdResponse => ("ccsd_response", "CCSD linear response"),
    /// Integrates the time-dependent few-level Schrödinger equation for coherent atom-laser pulse evolution.
    TimeDomainSchrodinger => ("time_domain_schrodinger", "Time-domain Schrödinger propagator"),
    /// Integrates the Gorini–Kossakowski–Sudarshan–Lindblad master equation with spontaneous decay, blackbody leakage, and pure dephasing.
    LindbladMasterEquation => ("lindblad_master_equation", "Lindblad master equation"),
}

impl Method {
    /// Append dependencies in encounter order, keeping only the first occurrence.
    pub fn extend(methods: &mut Vec<Self>, dependencies: impl IntoIterator<Item = Self>) {
        for method in dependencies {
            if !methods.contains(&method) {
                methods.push(method);
            }
        }
    }

    /// Merge energy dependencies first, then matrix elements or response methods.
    pub fn combine(energies: &[Self], other: &[Self]) -> Vec<Self> {
        let mut methods = energies.to_vec();
        Self::extend(&mut methods, other.iter().copied());
        methods
    }
}
