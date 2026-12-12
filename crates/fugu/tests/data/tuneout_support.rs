#[path = "tuneout_measurements.rs"]
pub mod tuneout_measurements;

use fugu::constants::{HA_TO_CM, HA_TO_GHZ};
use fugu::dcb::sigma_inf::{EnergyMatched4cInput, EnergyMatched4cMonovalent, SigmaInfConfig};
use fugu::dcb::tuneout_budget::{ExcitedHyperfine, TuneOutOptions, TuneOutRow};
use fugu::{load_atom, DcbConfig, DiracFockAtom, QedConfig};
use tuneout_measurements::Measurement;

pub fn model_from_df(
    m: &Measurement,
    df: &DiracFockAtom,
    precision_centroids: bool,
    sigma_l_max: usize,
) -> EnergyMatched4cMonovalent {
    let data = load_atom(m.species).unwrap();
    let qd = data.quantum_defects.as_ref().unwrap();
    let binding = |lj: &str| -qd.low_n_anchors[&format!("{}{lj}", m.ground_n)].0 / HA_TO_CM;
    let e_s = binding("S1/2");
    assert!((e_s + m.ionization_cm / HA_TO_CM).abs() < 1e-12);
    let [e_p1_au, e_p3_au] = if precision_centroids {
        m.d_cm.map(|c| e_s + c / HA_TO_CM)
    } else {
        [binding("P1/2"), binding("P3/2")]
    };
    let input = EnergyMatched4cInput {
        e_s_au: e_s,
        e_p1_au,
        e_p3_au,
        source_label: if precision_centroids {
            "spectroscopic D centroids"
        } else {
            "embedded low-n anchors"
        }
        .into(),
    };
    let sc =
        SigmaInfConfig { l_max: sigma_l_max, n_brueckner_orbs: 14, ..SigmaInfConfig::default() };
    EnergyMatched4cMonovalent::build(df, &sc, input).unwrap()
}

pub fn build_model(
    m: &Measurement,
    spans: usize,
    qed: bool,
) -> (DiracFockAtom, EnergyMatched4cMonovalent) {
    let data = load_atom(m.species).unwrap();
    let mut dc =
        DcbConfig::standard(data.z.value as u32, Some(data.mass_amu.value.round() as u32), 1);
    dc.r_max = 45.;
    dc.l_max = 3;
    dc.n_spans = spans;
    if !qed {
        dc.qed = QedConfig::none();
        dc.qed_in_scf = false;
    }
    let df = DiracFockAtom::solve(dc);
    let model = model_from_df(m, &df, false, 3);
    (df, model)
}

pub fn ground_options(m: &Measurement, f: Option<usize>) -> TuneOutOptions {
    let i = m.nuclear_spin;
    let ground_shift_au = f.map_or(0., |f| {
        let f = f as f64;
        m.ground_hfs_ghz / (i + 0.5) * (f * (f + 1.) - i * (i + 1.) - 0.75) / 2. / HA_TO_GHZ
    });
    let mut options = TuneOutOptions::default();
    options.ground_shift_au = ground_shift_au;
    options
}

pub fn resolved_options(m: &Measurement, f: Option<usize>) -> TuneOutOptions {
    let mut options = ground_options(m, f);
    options.excited_hfs = f.map(|f| ExcitedHyperfine {
        nuclear_spin: m.nuclear_spin,
        ground_f: f as f64,
        a_au: m.d_hfs_a_ghz.map(|v| v / HA_TO_GHZ),
        b_au: m.d_hfs_b_ghz.map(|v| v / HA_TO_GHZ),
    });
    options
}

pub fn print_row(species: &str, label: &str, row: &TuneOutRow) {
    eprintln!("ROW {species} {label} {:.10} {:.10} {:.11} {:.11} {:.11} {:.11} {:.11} {:.11} {:.11} {:.11} {:.11} {:.11} {:.11}",
        row.even_au[0],row.even_au[1],row.strength_ratio,row.epsilon,row.alpha_core_au,row.delta_alpha_vc_au,row.alpha_tail_au,
        row.wavelength_nm,row.principal_alpha_au[0],row.principal_alpha_au[1],row.odd_au[0],row.odd_au[1],row.alpha_scalar_au());
    assert!(row.alpha_scalar_au().abs() < 2e-8);
}
