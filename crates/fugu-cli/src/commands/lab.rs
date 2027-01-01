use std::{fs, path::Path};

use anyhow::{Context, Result};
use fugu::pulse::lab::{simulate, LabProblem};

pub(crate) fn run(path: &Path, json: bool) -> Result<()> {
    let input =
        fs::read_to_string(path).with_context(|| format!("read lab problem {}", path.display()))?;
    let problem: LabProblem = serde_json::from_str(&input)
        .with_context(|| format!("parse lab problem {}", path.display()))?;
    let result = simulate(&problem)?;
    if json {
        println!("{}", serde_json::to_string_pretty(&result)?);
    } else {
        println!("{} lab simulation ({} histories)", result.system, result.histories);
        println!(
            "{:>12} {:>10} {:>10} {:>10} {:>10} {:>10} {:>16}",
            "Time (s)", "Ground", "Excited", "Dark", "Lost", "Recapture", "Ramsey amplitude",
        );
        for sample in result.samples {
            println!(
                "{:>12.6} {:>10.6} {:>10.6} {:>10.6} {:>10.6} {:>10.6} {:>16.6}",
                sample.time_s,
                sample.ground,
                sample.excited,
                sample.dark,
                sample.lost,
                sample.recapture,
                sample.ramsey_amplitude,
            );
        }
    }
    Ok(())
}
