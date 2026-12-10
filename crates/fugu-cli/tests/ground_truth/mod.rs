use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;

use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Pass,
    Fail,
    NoAnswer,
    Info,
}

impl Status {
    fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "pass",
            Self::Fail => "fail",
            Self::NoAnswer => "no_answer",
            Self::Info => "info",
        }
    }
}

#[derive(Debug)]
pub struct Score {
    pub id: String,
    pub row: String,
    pub class: String,
    pub basis: String,
    pub quantity: String,
    pub unit: Option<String>,
    pub judge: bool,
    pub reference: f64,
    pub s_ref: Option<f64>,
    pub calc: Option<f64>,
    pub s_calc: Option<f64>,
    pub pull: Option<f64>,
    pub r: Option<f64>,
    pub status: Status,
    pub message: Option<String>,
}

#[derive(Deserialize)]
struct ReferenceFile {
    rows: Vec<ReferenceRow>,
}

#[derive(Deserialize)]
struct ReferenceRow {
    id: String,
    value: f64,
    sigma: Option<f64>,
    unit: Option<String>,
    kind: String,
    quantity: String,
    theory_input: Option<bool>,
}

impl ReferenceRow {
    fn can_judge(&self, cannot_judge: &BTreeMap<String, String>) -> bool {
        self.is_eligible_reference(cannot_judge) && self.sigma.is_some_and(|sigma| sigma > 0.0)
    }

    fn is_eligible_reference(&self, cannot_judge: &BTreeMap<String, String>) -> bool {
        !cannot_judge.contains_key(&self.id)
            && (self.kind == "measured"
                || (self.kind == "derived" && self.theory_input == Some(false)))
    }

    fn is_measured_or_derived(&self) -> bool {
        matches!(self.kind.as_str(), "measured" | "derived")
    }
}

#[derive(Deserialize)]
struct MappingFile {
    mappings: Vec<Mapping>,
    skip: BTreeMap<String, String>,
    not_available: BTreeMap<String, String>,
    #[serde(default)]
    unreviewed: BTreeMap<String, String>,
}

impl MappingFile {
    fn mapped_rows(&self) -> HashSet<&str> {
        self.mappings.iter().map(|mapping| mapping.row.as_str()).collect()
    }
}

#[derive(Deserialize)]
struct Mapping {
    id: String,
    row: String,
    class: String,
    basis: String,
    judge: bool,
    #[serde(flatten)]
    output: Output,
    scale: f64,
    #[serde(default)]
    abs: bool,
    #[serde(default)]
    reciprocal: bool,
    #[serde(default)]
    offset: f64,
    minus: Option<Output>,
    divide_by: Option<String>,
}

#[derive(Deserialize)]
struct Output {
    cmd: Vec<String>,
    value: String,
    sigma: Option<String>,
}

fn required_key<'a>(json: &'a Value, key: &str, path: &str) -> Result<&'a Value, String> {
    let value = match json {
        Value::Array(items) => key.parse::<usize>().ok().and_then(|index| items.get(index)),
        _ => json.get(key),
    };
    value.ok_or_else(|| format!("missing key {key:?} in path {path:?}"))
}

pub fn lookup<'a>(json: &'a Value, path: &str) -> Result<Option<&'a Value>, String> {
    let mut current = json;
    for segment in path.split('.') {
        let Some((key, filter)) = segment.split_once('[') else {
            current = required_key(current, segment, path)?;
            continue;
        };
        let selectors = filter
            .strip_suffix(']')
            .ok_or_else(|| format!("invalid filter in path {path:?}"))?
            .split('&')
            .map(|clause| {
                clause.split_once('=').ok_or_else(|| format!("invalid filter in path {path:?}"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let source = if key.is_empty() { current } else { required_key(current, key, path)? };
        let array = source
            .as_array()
            .ok_or_else(|| format!("expected an array at {key:?} in path {path:?}"))?;
        let mut matched = None;
        'items: for item in array {
            for &(field, expected) in &selectors {
                let value = required_key(item, field, path)?;
                let matches = match value {
                    Value::String(s) => s == expected,
                    Value::Number(n) => n.to_string() == expected,
                    _ => false,
                };
                if !matches {
                    continue 'items;
                }
            }
            matched = Some(item);
            break;
        }
        let Some(item) = matched else { return Ok(None) };
        current = item;
    }
    Ok(Some(current))
}

enum Number {
    Value(f64),
    Null,
    Unmatched,
}

impl Number {
    fn required(self, path: &str) -> Result<f64, String> {
        match self {
            Self::Value(value) => Ok(value),
            Self::Null => Err(format!("null value at {path:?}")),
            Self::Unmatched => Err(format!("no matching element at {path:?}")),
        }
    }
}

fn number_at(json: &Value, path: &str) -> Result<Number, String> {
    match lookup(json, path)? {
        None => Ok(Number::Unmatched),
        Some(Value::Null) => Ok(Number::Null),
        Some(value) => value
            .as_f64()
            .map(Number::Value)
            .ok_or_else(|| format!("expected a number at {path:?}, found {value}")),
    }
}

enum Answer {
    Number { value: f64, sigma: Option<f64>, divisor: f64 },
    NoAnswer(String),
}

fn read_answer(
    output: &Output,
    result: &Result<Value, String>,
    divide_by: Option<&str>,
) -> Result<Answer, String> {
    let json = match result {
        Ok(json) => json,
        Err(message) => return Ok(Answer::NoAnswer(message.clone())),
    };
    let value = number_at(json, &output.value)?.required(&output.value);
    let sigma = match output.sigma.as_deref() {
        Some(path) => match number_at(json, path)? {
            Number::Value(sigma) => Some(sigma),
            Number::Null | Number::Unmatched => None,
        },
        None => None,
    };
    let divisor = match divide_by {
        Some(path) => number_at(json, path)?.required(path),
        None => Ok(1.0),
    };
    match (value, divisor) {
        (Err(message), _) | (_, Err(message)) => Ok(Answer::NoAnswer(message)),
        (Ok(_), Ok(0.0)) => Err(format!("zero divisor at {:?}", divide_by.unwrap())),
        (Ok(value), Ok(divisor)) => Ok(Answer::Number { value, sigma, divisor }),
    }
}

pub fn distance(calc: Option<f64>, reference: f64, s_ref: Option<f64>) -> Option<f64> {
    let sigma = s_ref.filter(|&sigma| sigma > 0.0)?;
    calc.map(|calc| (calc - reference).abs() / sigma)
}

fn score_mapping<F>(
    mapping: &Mapping,
    reference: &ReferenceRow,
    cannot_judge: &BTreeMap<String, String>,
    read: &mut F,
) -> Result<Score, String>
where
    F: FnMut(&Output, Option<&str>) -> Result<Answer, String>,
{
    if mapping.judge && !reference.is_eligible_reference(cannot_judge) {
        return Err(format!("reference row {:?} cannot judge", reference.id));
    }
    let judge = mapping.judge && reference.can_judge(cannot_judge);
    if mapping.divide_by.is_some()
        && (mapping.output.sigma.is_some()
            || mapping.minus.as_ref().is_some_and(|minus| minus.sigma.is_some()))
    {
        return Err("divide_by requires an omitted sigma path".into());
    }

    let primary = read(&mapping.output, mapping.divide_by.as_deref())?;
    let minus = mapping.minus.as_ref().map(|output| read(output, None)).transpose()?;
    let mut score = Score {
        id: mapping.id.clone(),
        row: mapping.row.clone(),
        class: mapping.class.clone(),
        basis: mapping.basis.clone(),
        quantity: reference.quantity.clone(),
        unit: reference.unit.clone(),
        judge,
        reference: reference.value,
        s_ref: reference.sigma,
        calc: None,
        s_calc: None,
        pull: None,
        r: None,
        status: if judge { Status::NoAnswer } else { Status::Info },
        message: None,
    };
    let (mut value, mut sigma) = match (primary, minus) {
        (Answer::NoAnswer(message), _) | (_, Some(Answer::NoAnswer(message))) => {
            score.message = Some(message);
            return Ok(score);
        }
        (Answer::Number { value, sigma, divisor }, None) => (value / divisor, sigma),
        (
            Answer::Number { value, sigma, divisor },
            Some(Answer::Number { value: other, sigma: other_sigma, .. }),
        ) => {
            let sigma = sigma.zip(other_sigma).map(|(a, b)| a.hypot(b));
            ((value - other) / divisor, sigma)
        }
    };
    if mapping.abs {
        value = value.abs();
    }
    if mapping.reciprocal {
        if value <= 0.0 {
            score.message = Some("reciprocal conversion requires a positive value".into());
            return Ok(score);
        }
        sigma = sigma.map(|sigma| sigma / value.powi(2));
        value = value.recip();
    }
    let calc = mapping.scale * value - mapping.offset;
    score.calc = Some(calc);
    score.s_calc = sigma.map(|sigma| mapping.scale.abs() * sigma);
    score.pull = score.s_calc.and_then(|s_calc| {
        let combined_sigma = s_calc.hypot(score.s_ref.unwrap_or(0.0));
        (combined_sigma > 0.0).then(|| (calc - score.reference) / combined_sigma)
    });
    score.r = distance(score.calc, score.reference, score.s_ref);
    if let (true, Some(r)) = (judge, score.r) {
        score.status = if r <= 3.0 { Status::Pass } else { Status::Fail };
    }
    Ok(score)
}

/// Run each distinct command once. An unsuccessful command returns its first stderr line.
pub fn score_all(
    ground_truth: &Value,
    mapping: &Value,
    cannot_judge: &BTreeMap<String, String>,
    run: &mut dyn FnMut(&[String]) -> Result<Value, String>,
) -> Result<Vec<Score>, String> {
    let reference = ReferenceFile::deserialize(ground_truth).map_err(|err| err.to_string())?;
    let mapping = MappingFile::deserialize(mapping).map_err(|err| err.to_string())?;
    let rows: HashMap<_, _> = reference.rows.iter().map(|row| (row.id.as_str(), row)).collect();
    let mut outputs = HashMap::new();
    let mut read = |output: &Output, divide_by: Option<&str>| {
        let result = outputs.entry(output.cmd.clone()).or_insert_with(|| run(&output.cmd));
        read_answer(output, result, divide_by)
    };
    mapping
        .mappings
        .iter()
        .map(|mapping| {
            let row = rows.get(mapping.row.as_str()).ok_or_else(|| {
                format!("{}: unknown reference row {:?}", mapping.id, mapping.row)
            })?;
            score_mapping(mapping, row, cannot_judge, &mut read)
                .map_err(|err| format!("{}: {err}", mapping.id))
        })
        .collect()
}

pub fn check_accounting(
    ground_truth: &Value,
    mapping: &Value,
    cannot_judge: &BTreeMap<String, String>,
) -> Result<(), String> {
    let reference = ReferenceFile::deserialize(ground_truth).map_err(|err| err.to_string())?;
    let mapping = MappingFile::deserialize(mapping).map_err(|err| err.to_string())?;
    let mapped = mapping.mapped_rows();
    let mut uncovered = Vec::new();
    for row in &reference.rows {
        let reviewed = if mapped.contains(row.id.as_str()) {
            Some("mapped")
        } else if mapping.skip.contains_key(&row.id) {
            Some("in skip")
        } else if mapping.not_available.contains_key(&row.quantity) {
            Some("covered by not_available")
        } else {
            None
        };
        if mapping.unreviewed.contains_key(&row.id) {
            if let Some(reviewed) = reviewed {
                return Err(format!(
                    "reference row {:?} is unreviewed and also {reviewed}",
                    row.id
                ));
            }
        } else if reviewed.is_none()
            && row.can_judge(cannot_judge)
            && !row.quantity.starts_with("other:")
        {
            uncovered.push(row.id.as_str());
        }
    }
    if !uncovered.is_empty() {
        return Err(format!("unaccounted reference rows: {}", uncovered.join(", ")));
    }
    Ok(())
}

fn six_significant_digits(value: f64) -> String {
    if !value.is_finite() {
        return value.to_string();
    }
    let scientific = format!("{value:.5e}");
    let (_, exponent) = scientific.split_once('e').unwrap();
    let exponent: i32 = exponent.parse().unwrap();
    if (-4..6).contains(&exponent) {
        let decimals = (5 - exponent) as usize;
        format!("{value:.decimals$}")
    } else {
        scientific
    }
}

pub fn render_snapshot(element: &str, scores: &[Score]) -> String {
    #[derive(Serialize)]
    struct Snapshot<'a> {
        element: &'a str,
        scores: Vec<SnapshotScore<'a>>,
    }

    #[derive(Serialize)]
    struct SnapshotScore<'a> {
        id: &'a str,
        row: &'a str,
        class: &'a str,
        basis: &'a str,
        quantity: &'a str,
        unit: Option<&'a str>,
        judge: bool,
        status: &'a str,
        reference: f64,
        s_ref: Option<f64>,
        calc: Option<f64>,
        s_calc: Option<f64>,
        pull: Option<f64>,
        absolute_miss: Option<f64>,
        r: Option<f64>,
    }

    let round = |value| six_significant_digits(value).parse().expect("invalid score number");
    let mut scores: Vec<_> = scores
        .iter()
        .map(|score| SnapshotScore {
            id: &score.id,
            row: &score.row,
            class: &score.class,
            basis: &score.basis,
            quantity: &score.quantity,
            unit: score.unit.as_deref(),
            judge: score.judge,
            status: score.status.as_str(),
            reference: round(score.reference),
            s_ref: score.s_ref.map(round),
            calc: score.calc.map(round),
            s_calc: score.s_calc.map(round),
            pull: score.pull.map(round),
            absolute_miss: score.calc.map(|calc| round((calc - score.reference).abs())),
            r: score.r.map(round),
        })
        .collect();
    scores.sort_unstable_by_key(|score| score.id);
    let mut json = serde_json::to_string_pretty(&Snapshot { element, scores }).unwrap();
    json.push('\n');
    json
}

fn comparison_deviation(cell: Option<&Value>, row: &ReferenceRow) -> String {
    let Some(cell) = cell else { return String::new() };
    let Some(value) = cell.get("value").and_then(Value::as_f64) else { return "n/a".into() };
    let unit = cell.get("unit");
    if !unit.is_some_and(|unit| unit.is_null() || unit.is_string())
        || unit.and_then(Value::as_str) != row.unit.as_deref()
    {
        return "n/a".into();
    }
    let Some(sigma) = row.sigma.filter(|&sigma| sigma > 0.0) else { return "n/a".into() };
    let deviation = (value - row.value) / sigma;
    if deviation.is_finite() {
        format!("{deviation:.2}")
    } else {
        "n/a".into()
    }
}

fn render_comparison<'a>(
    cell: Option<&'a Value>,
    row: &ReferenceRow,
    notes: &mut Vec<&'a str>,
) -> String {
    let mut result = comparison_deviation(cell, row);
    if let Some(note) = cell.and_then(|cell| cell.get("note")?.as_str()) {
        let index = notes.iter().position(|&existing| existing == note).unwrap_or_else(|| {
            notes.push(note);
            notes.len() - 1
        });
        write!(result, "[^{}]", index + 1).unwrap();
    }
    result
}

fn display_number(value: Option<f64>) -> String {
    value.map_or_else(|| "n/a".into(), six_significant_digits)
}

fn render_distance_summary(report: &mut String, scores: &[&Score]) {
    let mut distances: Vec<_> =
        scores.iter().filter(|score| score.judge).filter_map(|score| score.r).collect();
    distances.sort_unstable_by(f64::total_cmp);
    let n = distances.len();
    let median = match n {
        0 => None,
        _ => Some(distances[(n - 1) / 2].midpoint(distances[n / 2])),
    };
    write!(report, "N = {n}, median r = {}", display_number(median)).unwrap();
    for threshold in [1, 3, 10] {
        let count = distances.partition_point(|&r| r <= f64::from(threshold));
        write!(report, ", within {threshold}: {count}").unwrap();
        if n >= 10 {
            write!(report, " ({:.1}%)", 100.0 * count as f64 / n as f64).unwrap();
        }
    }
    report.push_str(".\n\n");
}

pub fn render_scorecard(
    ground_truth: &Value,
    mapping: &Value,
    scores: &[Score],
    comparisons: Option<&Value>,
) -> String {
    let reference = ReferenceFile::deserialize(ground_truth).expect("invalid ground-truth rows");
    let mapping = MappingFile::deserialize(mapping).expect("invalid ground-truth mappings");
    let rows: HashMap<_, _> = reference.rows.iter().map(|row| (row.id.as_str(), row)).collect();
    let mut classes = BTreeMap::<&str, Vec<&Score>>::new();
    for score in scores {
        classes.entry(&score.class).or_default().push(score);
    }

    let judged =
        |status| scores.iter().filter(|score| score.judge && score.status == status).count();
    let pass = judged(Status::Pass);
    let fail = judged(Status::Fail);
    let no_answer = judged(Status::NoAnswer);
    let info = scores.iter().filter(|score| !score.judge).count();
    let mut report = format!(
        "{} judged: {pass} pass, {fail} fail, {no_answer} no answer. {info} shown for information. {} not yet mapped.\n",
        pass + fail + no_answer,
        mapping.unreviewed.len(),
    );

    let mut notes = Vec::new();
    for (class, mut scores) in classes {
        writeln!(report, "\n## {class}\n").unwrap();
        render_distance_summary(&mut report, &scores);
        report.push_str(
            "| Row | Measured | Uncertainty | fugu | Miss | r | Status | ARC | PairInteraction |\n\
             | --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |\n",
        );
        scores.sort_unstable_by(|a, b| a.id.cmp(&b.id));
        for score in scores {
            let row = rows[score.row.as_str()];
            let unit = row.unit.as_deref().unwrap_or_default().replace('|', "\\|");
            let measured = format!("{} {unit}", row.value);
            let uncertainty = display_number(score.s_ref);
            let calc = display_number(score.calc);
            let miss = display_number(score.calc.map(|calc| calc - score.reference));
            let distance = display_number(score.r);
            let cells = comparisons.and_then(|doc| doc.get("cells")?.get(&score.id));
            let mut comparison =
                |tool| render_comparison(cells.and_then(|cells| cells.get(tool)), row, &mut notes);
            let arc = comparison("arc");
            let pairinteraction = comparison("pairinteraction");
            writeln!(
                report,
                "| {} | {} | {uncertainty} | {calc} | {miss} | {distance} | {} | {arc} | {pairinteraction} |",
                score.id,
                measured.trim_end(),
                score.status.as_str(),
            )
            .unwrap();
        }
    }

    report.push_str(
        "\n## Coverage\n\n\
         | Quantity | Measured or derived | Mapped | Skipped | Not available |\n\
         | --- | ---: | ---: | ---: | --- |\n",
    );
    let mut coverage = BTreeMap::<&str, Vec<&ReferenceRow>>::new();
    for row in &reference.rows {
        let entries = coverage.entry(&row.quantity).or_default();
        if row.is_measured_or_derived() {
            entries.push(row);
        }
    }
    let mapped_rows = mapping.mapped_rows();
    for (quantity, rows) in coverage {
        let mapped = rows.iter().filter(|row| mapped_rows.contains(row.id.as_str())).count();
        let skipped = rows.iter().filter(|row| mapping.skip.contains_key(&row.id)).count();
        let reason = mapping.not_available.get(quantity).map_or("", String::as_str);
        writeln!(report, "| {quantity} | {} | {mapped} | {skipped} | {reason} |", rows.len())
            .unwrap();
    }

    report.push_str("\n## Skip reasons\n\n");
    for (id, reason) in &mapping.skip {
        writeln!(report, "- `{id}`. {reason}").unwrap();
    }
    if !notes.is_empty() {
        report.push('\n');
        for (index, note) in notes.iter().enumerate() {
            writeln!(report, "[^{}]: {note}", index + 1).unwrap();
        }
    }
    report
}
