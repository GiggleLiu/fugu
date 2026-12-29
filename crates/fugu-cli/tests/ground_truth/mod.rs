use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::Write as _;
use std::sync::OnceLock;

use fugu::constants::{C_SI, E_CHARGE_SI, H_SI};
use fugu::Method;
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
    pub method: Vec<Method>,
    pub s_calc: Option<f64>,
    pub pull: Option<f64>,
    pub r: Option<f64>,
    pub status: Status,
    pub message: Option<String>,
    pub e1_source: Option<String>,
}

#[derive(Deserialize)]
struct ReferenceFile {
    rows: Vec<ReferenceRow>,
}

#[derive(Clone, Deserialize)]
struct ReferenceRow {
    id: String,
    value: f64,
    sigma: Option<f64>,
    unit: Option<String>,
    kind: String,
    quantity: String,
    theory_input: Option<bool>,
}

#[derive(Default)]
pub struct ReferenceExclusions {
    pub disputed: BTreeMap<String, String>,
    pub partial_uncertainty: BTreeMap<String, String>,
}

impl ReferenceRow {
    fn can_judge(&self, exclusions: &ReferenceExclusions) -> bool {
        self.is_eligible_reference(exclusions)
            && !exclusions.partial_uncertainty.contains_key(&self.id)
            && self.sigma.is_some_and(|sigma| sigma > 0.0)
    }

    fn is_eligible_reference(&self, exclusions: &ReferenceExclusions) -> bool {
        !exclusions.disputed.contains_key(&self.id)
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
    #[serde(default, deserialize_with = "deserialize_unreviewed")]
    unreviewed: BTreeMap<String, String>,
}

fn deserialize_unreviewed<'de, D>(deserializer: D) -> Result<BTreeMap<String, String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Reason {
        Generated(String),
        Reviewed { reason: String },
    }

    let reasons = BTreeMap::<String, Reason>::deserialize(deserializer)?;
    Ok(reasons
        .into_iter()
        .map(|(id, reason)| {
            let reason = match reason {
                Reason::Generated(reason) | Reason::Reviewed { reason } => reason,
            };
            (id, reason)
        })
        .collect())
}

impl MappingFile {
    fn mapped_rows(&self) -> HashSet<&str> {
        self.mappings.iter().map(|mapping| mapping.row.as_str()).collect()
    }

    fn is_unavailable(&self, row: &ReferenceRow) -> bool {
        self.not_available.contains_key(&row.id) || self.not_available.contains_key(&row.quantity)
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
    source: MappingSource,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum MappingSource {
    Expression { cmds: BTreeMap<String, String>, expr: String },
    Legacy(LegacyMapping),
}

#[derive(Deserialize)]
struct LegacyMapping {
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
    lookup_observing(json, path, |_, _| {})
}

fn lookup_observing<'a>(
    json: &'a Value,
    path: &str,
    mut observe: impl FnMut(&'a Value, Option<&str>),
) -> Result<Option<&'a Value>, String> {
    let mut current = json;
    let mut in_filter = false;
    for segment in path.split(|c| match c {
        '[' => {
            in_filter = true;
            false
        }
        ']' => {
            in_filter = false;
            false
        }
        '.' => !in_filter,
        _ => false,
    }) {
        let Some((key, filter)) = segment.split_once('[') else {
            observe(current, Some(segment));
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
        observe(current, Some(key));
        observe(source, None);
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
                // Filters can read a flagged literature value; their scalars
                // carry no method override for the matched result.
                if value.is_number() || value.is_string() {
                    observe(value, None);
                }
                if !matches {
                    continue 'items;
                }
            }
            if matched.replace(item).is_some() {
                return Err(format!("multiple matching elements at {path:?}"));
            }
        }
        let Some(item) = matched else { return Ok(None) };
        // An unresolved series level used to be omitted. Preserve no-answer
        // semantics for its numerical selectors without masking malformed levels.
        if item["status"] == "unavailable" && item["reason"].is_string() && item["n"].is_u64() {
            return Ok(None);
        }
        current = item;
    }
    observe(current, None);
    Ok(Some(current))
}

/// Read the method of the selected value, with the nearest object taking precedence.
fn methods_at(json: &Value, path: &str) -> Result<Vec<Method>, String> {
    let mut field = None;
    lookup_observing(json, path, |object, key| {
        if let Some(methods) = key
            .and_then(|key| object.get("field_methods")?.get(key))
            .or_else(|| object.get("method"))
        {
            field = Some(methods);
        }
    })?;
    let field = field.ok_or_else(|| format!("missing method for value at {path:?}"))?;
    let methods: Vec<Method> = serde_json::from_value(field.clone())
        .map_err(|err| format!("invalid method for value at {path:?}: {err}"))?;
    if methods.is_empty() {
        return Err(format!("empty method list for value at {path:?}"));
    }
    Ok(methods)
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

// CODATA 2022, https://physics.nist.gov/cuu/pdf/RevModPhys.97.025002.pdf
const HARTREE_J: f64 = 4.359_744_722_206_0e-18;
const BOHR_M: f64 = 5.291_772_105_44e-11;
const BOHR_ANGSTROM: f64 = BOHR_M * 1e10;
const BOHR_ANGSTROM_CUBED: f64 = BOHR_ANGSTROM * BOHR_ANGSTROM * BOHR_ANGSTROM;
const DIPOLE_AU_SI: f64 = E_CHARGE_SI * BOHR_M;
const CONSTANTS: [(&str, f64); 6] = [
    ("c_m_s", C_SI),
    ("h_j_s", H_SI),
    ("hartree_j", HARTREE_J),
    ("bohr_m", BOHR_M),
    (
        "c6_au_to_cm_a6",
        HARTREE_J / (H_SI * C_SI * 100.0) * BOHR_ANGSTROM_CUBED * BOHR_ANGSTROM_CUBED,
    ),
    // 1 kV/cm = 10⁵ V/m and 1 kHz = 10³ Hz. The field energy is −αE²/2.
    ("pol_au_to_khz_kvcm2", 1e7 * DIPOLE_AU_SI * DIPOLE_AU_SI / (H_SI * HARTREE_J)),
];

type Outputs<'a> = BTreeMap<&'a str, &'a Value>;

enum EvaluationError {
    Invalid(String),
    NoAnswer(String),
}

#[derive(Clone, Copy)]
enum Operator {
    Add,
    Subtract,
    Multiply,
    Divide,
}

impl Operator {
    fn precedence(self) -> u8 {
        match self {
            Self::Add | Self::Subtract => 1,
            Self::Multiply | Self::Divide => 2,
        }
    }
}

enum Expr<'a> {
    Literal(f64),
    Path(&'a str, &'a str),
    Negate(Box<Self>),
    Abs(Box<Self>),
    Binary(Operator, Box<Self>, Box<Self>),
    PositiveReciprocal(Box<Self>),
}

impl<'a> Expr<'a> {
    fn binary(self, operator: Operator, right: Self) -> Self {
        Self::Binary(operator, Box::new(self), Box::new(right))
    }

    fn uses_stored_literature(&self, outputs: &Outputs<'_>) -> bool {
        match self {
            Self::Literal(_) => false,
            Self::Path(alias, path) => {
                outputs.get(alias).is_some_and(|json| reads_stored_literature(json, path))
            }
            Self::Negate(expr) | Self::Abs(expr) | Self::PositiveReciprocal(expr) => {
                expr.uses_stored_literature(outputs)
            }
            Self::Binary(_, left, right) => {
                left.uses_stored_literature(outputs) || right.uses_stored_literature(outputs)
            }
        }
    }

    fn collect_methods(
        &self,
        outputs: &Outputs<'_>,
        methods: &mut Vec<Method>,
    ) -> Result<(), EvaluationError> {
        match self {
            Self::Literal(_) => {}
            Self::Path(alias, path) => {
                let Some(json) = outputs.get(alias) else { return Ok(()) };
                if matches!(number_at(json, path), Ok(Number::Value(_))) {
                    Method::extend(
                        methods,
                        methods_at(json, path).map_err(EvaluationError::Invalid)?,
                    );
                }
            }
            Self::Negate(expr) | Self::Abs(expr) | Self::PositiveReciprocal(expr) => {
                expr.collect_methods(outputs, methods)?;
            }
            Self::Binary(_, left, right) => {
                left.collect_methods(outputs, methods)?;
                right.collect_methods(outputs, methods)?;
            }
        }
        Ok(())
    }

    fn evaluate(&self, outputs: &Outputs<'_>) -> Result<f64, EvaluationError> {
        use EvaluationError::{Invalid, NoAnswer};
        let value = match self {
            Self::Literal(value) => *value,
            Self::Path(alias, path) => {
                let json = outputs
                    .get(alias)
                    .ok_or_else(|| Invalid(format!("unknown alias {alias:?}")))?;
                number_at(json, path).map_err(Invalid)?.required(path).map_err(NoAnswer)?
            }
            Self::Negate(expr) => -expr.evaluate(outputs)?,
            Self::Abs(expr) => expr.evaluate(outputs)?.abs(),
            Self::Binary(operator, left, right) => {
                let left = left.evaluate(outputs)?;
                let right = right.evaluate(outputs)?;
                match operator {
                    Operator::Add => left + right,
                    Operator::Subtract => left - right,
                    Operator::Multiply => left * right,
                    Operator::Divide if right == 0.0 => {
                        return Err(NoAnswer("division by zero".into()));
                    }
                    Operator::Divide => left / right,
                }
            }
            Self::PositiveReciprocal(expr) => {
                let value = expr.evaluate(outputs)?;
                if value <= 0.0 {
                    return Err(NoAnswer("reciprocal conversion requires a positive value".into()));
                }
                value.recip()
            }
        };
        if value.is_finite() {
            Ok(value)
        } else {
            Err(NoAnswer("expression result is not finite".into()))
        }
    }
}

struct Parser<'a> {
    rest: &'a str,
}

impl<'a> Parser<'a> {
    fn take_while(&mut self, mut pattern: impl FnMut(char) -> bool) -> &'a str {
        let len = self.rest.find(|ch| !pattern(ch)).unwrap_or(self.rest.len());
        let (matched, rest) = self.rest.split_at(len);
        self.rest = rest;
        matched
    }

    fn consume(&mut self, token: char) -> bool {
        self.rest = self.rest.trim_start();
        if let Some(rest) = self.rest.strip_prefix(token) {
            self.rest = rest;
            true
        } else {
            false
        }
    }

    fn expression(&mut self, min_precedence: u8) -> Result<Expr<'a>, String> {
        let mut left = self.operand()?;
        loop {
            self.rest = self.rest.trim_start();
            let operator = match self.rest.as_bytes().first() {
                Some(b'+') => Operator::Add,
                Some(b'-') => Operator::Subtract,
                Some(b'*') => Operator::Multiply,
                Some(b'/') => Operator::Divide,
                _ => break,
            };
            let precedence = operator.precedence();
            if precedence < min_precedence {
                break;
            }
            self.rest = &self.rest[1..];
            left = left.binary(operator, self.expression(precedence + 1)?);
        }
        Ok(left)
    }

    fn parenthesized(&mut self) -> Result<Expr<'a>, String> {
        let expr = self.expression(1)?;
        if !self.consume(')') {
            return Err("expected closing ')'".into());
        }
        Ok(expr)
    }

    fn operand(&mut self) -> Result<Expr<'a>, String> {
        if self.consume('-') {
            return Ok(Expr::Negate(Box::new(self.operand()?)));
        }
        if self.consume('(') {
            return self.parenthesized();
        }
        let start = self.rest;
        match start.as_bytes().first() {
            Some(b'0'..=b'9' | b'.') => {
                self.take_while(|c| c.is_ascii_digit() || c == '.');
                if self.rest.starts_with(['e', 'E']) {
                    self.rest = &self.rest[1..];
                    if self.rest.starts_with(['+', '-']) {
                        self.rest = &self.rest[1..];
                    }
                    self.take_while(|c| c.is_ascii_digit());
                }
                let literal = &start[..start.len() - self.rest.len()];
                let value = literal.parse().map_err(|_| format!("invalid number {literal:?}"))?;
                Ok(Expr::Literal(value))
            }
            Some(b'a'..=b'z' | b'A'..=b'Z' | b'_') => {
                let name = self.take_while(|c| c.is_ascii_alphanumeric() || c == '_');
                if let Some(rest) = self.rest.strip_prefix('.') {
                    self.rest = rest;
                    let mut in_filter = false;
                    let path = self.take_while(|c| {
                        if c == '[' {
                            in_filter = true;
                        } else if c == ']' && in_filter {
                            in_filter = false;
                            return true;
                        }
                        in_filter || c.is_ascii_alphanumeric() || c == '_' || c == '.'
                    });
                    if in_filter {
                        return Err(format!("unclosed filter in path {path:?}"));
                    }
                    if path.is_empty() {
                        return Err(format!("expected a path after alias {name:?}"));
                    }
                    Ok(Expr::Path(name, path))
                } else if name == "abs" && self.consume('(') {
                    Ok(Expr::Abs(Box::new(self.parenthesized()?)))
                } else {
                    CONSTANTS
                        .iter()
                        .find_map(|&(key, value)| (key == name).then_some(Expr::Literal(value)))
                        .ok_or_else(|| format!("unknown constant {name:?}"))
                }
            }
            _ => Err(format!("expected an operand at {start:?}")),
        }
    }
}

fn parse_expression(expr: &str) -> Result<Expr<'_>, String> {
    let mut parser = Parser { rest: expr };
    let expr = parser.expression(1)?;
    if !parser.rest.trim().is_empty() {
        return Err(format!("unexpected input {:?}", parser.rest));
    }
    Ok(expr)
}

pub fn eval(expr: &str, outputs: &Outputs<'_>) -> Result<f64, String> {
    parse_expression(expr)?.evaluate(outputs).map_err(|error| match error {
        EvaluationError::Invalid(message) | EvaluationError::NoAnswer(message) => message,
    })
}

pub type CommandCache = HashMap<Vec<String>, Result<Value, String>>;

fn reads_stored_literature(json: &Value, path: &str) -> bool {
    if json["stored_literature"].as_bool() != Some(true) {
        return false;
    }
    let Some(fields) = json["stored_literature_fields"].as_array() else {
        return false;
    };
    let fields: Vec<_> = fields
        .iter()
        .filter_map(Value::as_str)
        .filter_map(|field| lookup(json, field).ok().flatten())
        .collect();
    let mut reads_field = false;
    // An index and a filter can refer to the same JSON field.
    let _ = lookup_observing(json, path, |value, _| {
        reads_field |= fields.iter().any(|&field| std::ptr::eq(field, value));
    });
    reads_field
}

#[derive(Default)]
struct E1Evidence {
    stored_literature: bool,
    sources: BTreeSet<String>,
    isotope_fallback_reason: Option<String>,
}

impl E1Evidence {
    fn observe(&mut self, json: &Value) {
        if let Some(source) = json["e1_source"].as_str() {
            self.sources.insert(source.to_owned());
        }
        if let Some(channels) = json["top_channels"].as_array() {
            self.sources.extend(
                channels.iter().filter_map(|ch| ch["e1_source"].as_str()).map(str::to_owned),
            );
        }
        if json["isotope_shift_fallback"].as_str() == Some("ccsd_isotope_shift") {
            let reason = json["isotope_shift_fallback_reason"].as_str().unwrap_or("unspecified");
            self.isotope_fallback_reason.get_or_insert_with(|| reason.to_owned());
        }
    }
}

fn legacy_answer(
    source: &LegacyMapping,
    cache: &CommandCache,
    e1: &mut E1Evidence,
    methods: &mut Vec<Method>,
) -> Result<(f64, Option<f64>), EvaluationError> {
    use EvaluationError::{Invalid, NoAnswer};
    let json = |output: &Output| cache[&output.cmd].as_ref().map_err(|err| NoAnswer(err.clone()));
    let primary = json(&source.output)?;
    let mut outputs = BTreeMap::from([("primary", primary)]);
    let mut expr = Expr::Path("primary", &source.output.value);
    let sigma_at = |output: &Output, json: &Value| {
        let Some(path) = output.sigma.as_deref() else { return Ok(None) };
        let unmodeled_e1 = json["uncertainty_note"].as_str()
            == Some(fugu::uncertainty::E1_UNCERTAINTY_UNAVAILABLE)
            && matches!(
                path,
                "uncertainty.reduced_e1_ea0_unc"
                    | "uncertainty.omega_rabi_mhz_unc"
                    | "uncertainty.tau_radiative_us_unc"
                    | "uncertainty.tau_bbr_us_unc"
                    | "uncertainty.tau_total_us_unc"
                    | "uncertainty.rel_unc"
            );
        let unmodeled_hfs = matches!(
            json["uncertainty_note"].as_str(),
            Some("DEA-EOM-CCSD hyperfine A/B uncertainty is unquantified")
                | Some(fugu::uncertainty::ONE_VALENCE_HFS_UNCERTAINTY_UNAVAILABLE)
        ) && path == "uncertainty.frequency_ghz_unc";
        let unmodeled_ccsd_isotope = json["isotope_shift_fallback"].as_str()
            == Some("ccsd_isotope_shift")
            && json["uncertainty_status"].as_str() == Some("unavailable")
            && path == "isotope_shift_sigma_mhz";
        match number_at(json, path) {
            Ok(Number::Value(value)) => Ok(Some(value)),
            Ok(Number::Null | Number::Unmatched) => Ok(None),
            Err(_) if unmodeled_e1 || unmodeled_hfs || unmodeled_ccsd_isotope => Ok(None),
            Err(err) => Err(Invalid(err)),
        }
    };
    let mut sigma = sigma_at(&source.output, primary)?;
    if let Some(minus) = &source.minus {
        let other = json(minus)?;
        outputs.insert("minus", other);
        expr = expr.binary(Operator::Subtract, Expr::Path("minus", &minus.value));
        sigma = sigma.zip(sigma_at(minus, other)?).map(|(a, b)| a.hypot(b));
    }
    if let Some(path) = &source.divide_by {
        if source.output.sigma.is_some()
            || source.minus.as_ref().is_some_and(|minus| minus.sigma.is_some())
        {
            return Err(Invalid("divide_by requires an omitted sigma path".into()));
        }
        expr = expr.binary(Operator::Divide, Expr::Path("primary", path));
    }
    if source.abs {
        expr = Expr::Abs(Box::new(expr));
    }
    if source.reciprocal {
        if let Some(s) = sigma {
            sigma = Some(s / expr.evaluate(&outputs)?.powi(2));
        }
        expr = Expr::PositiveReciprocal(Box::new(expr));
    }
    expr = Expr::Literal(source.scale)
        .binary(Operator::Multiply, expr)
        .binary(Operator::Subtract, Expr::Literal(source.offset));
    e1.stored_literature = expr.uses_stored_literature(&outputs);
    expr.collect_methods(&outputs, methods)?;
    let calc = expr.evaluate(&outputs)?;
    Ok((calc, sigma.map(|sigma| source.scale.abs() * sigma)))
}

fn mapping_answer(
    source: &MappingSource,
    cache: &mut CommandCache,
    run: &mut dyn FnMut(&[String]) -> Result<Value, String>,
    e1: &mut E1Evidence,
    methods: &mut Vec<Method>,
) -> Result<(f64, Option<f64>), EvaluationError> {
    let mut execute = |cmd: &[String]| {
        if let Ok(json) = cache.entry(cmd.to_vec()).or_insert_with(|| run(cmd)) {
            e1.observe(json);
        }
    };
    match source {
        MappingSource::Legacy(source) => {
            execute(&source.output.cmd);
            if let Some(minus) = &source.minus {
                execute(&minus.cmd);
            }
            legacy_answer(source, cache, e1, methods)
        }
        MappingSource::Expression { cmds, expr } => {
            let args: BTreeMap<_, Vec<_>> =
                cmds.iter().map(|(alias, cmd)| (alias.as_str(), command_args(cmd))).collect();
            for cmd in args.values() {
                execute(cmd);
            }
            let outputs = args
                .iter()
                .map(|(&alias, cmd)| {
                    cache[cmd]
                        .as_ref()
                        .map(|json| (alias, json))
                        .map_err(|err| EvaluationError::NoAnswer(err.clone()))
                })
                .collect::<Result<_, _>>()?;
            let expr = parse_expression(expr).map_err(EvaluationError::NoAnswer)?;
            e1.stored_literature = expr.uses_stored_literature(&outputs);
            expr.collect_methods(&outputs, methods)?;
            expr.evaluate(&outputs).map(|value| (value, None)).map_err(|error| match error {
                EvaluationError::Invalid(message) | EvaluationError::NoAnswer(message) => {
                    EvaluationError::NoAnswer(message)
                }
            })
        }
    }
}

pub fn distance(calc: Option<f64>, reference: f64, s_ref: Option<f64>) -> Option<f64> {
    let sigma = s_ref.filter(|&sigma| sigma > 0.0)?;
    calc.map(|calc| (calc - reference).abs() / sigma)
}

fn score_mapping(
    mapping: &Mapping,
    reference: &ReferenceRow,
    exclusions: &ReferenceExclusions,
    cache: &mut CommandCache,
    run: &mut dyn FnMut(&[String]) -> Result<Value, String>,
) -> Result<Score, String> {
    if mapping.judge
        && !exclusions.partial_uncertainty.contains_key(&reference.id)
        && !reference.is_eligible_reference(exclusions)
    {
        return Err(format!("reference row {:?} cannot judge", reference.id));
    }
    let judge = mapping.judge && reference.can_judge(exclusions);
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
        method: Vec::new(),
        s_calc: None,
        pull: None,
        r: None,
        status: if judge { Status::NoAnswer } else { Status::Info },
        message: None,
        e1_source: None,
    };
    let mut e1 = E1Evidence::default();
    let answer = mapping_answer(&mapping.source, cache, run, &mut e1, &mut score.method);
    if !e1.sources.is_empty() {
        score.e1_source = Some(e1.sources.into_iter().collect::<Vec<_>>().join(", "));
    }
    if let Some(reason) = e1.isotope_fallback_reason {
        score.basis = "ab initio correlated EA-CCSD holdout fallback".into();
        score.message = Some(format!("CCSD fallback: {reason}"));
    }
    if e1.stored_literature {
        score.judge = false;
        score.status = Status::Info;
        score.message = Some("fugu returns a stored literature value".into());
    }
    let (calc, sigma) = match answer {
        Ok(answer) => answer,
        Err(EvaluationError::NoAnswer(message)) => {
            score.message.get_or_insert(message);
            score.method.clear();
            return Ok(score);
        }
        Err(EvaluationError::Invalid(message)) => return Err(message),
    };
    score.calc = Some(calc);
    score.s_calc = sigma;
    score.pull = score.s_calc.and_then(|s_calc| {
        let combined_sigma = s_calc.hypot(score.s_ref.unwrap_or(0.0));
        if combined_sigma > 0.0 {
            Some((calc - score.reference) / combined_sigma)
        } else {
            None
        }
    });
    score.r = distance(score.calc, score.reference, score.s_ref);
    if let (true, Some(r)) = (score.judge, score.r) {
        score.status = if r <= 3.0 { Status::Pass } else { Status::Fail };
    }
    Ok(score)
}

/// A selection of reference rows and their complete command dependencies.
pub struct ScorePlan(Vec<(Mapping, ReferenceRow)>);

impl ScorePlan {
    pub fn select(
        reference: &Value,
        mapping: &Value,
        quantities: &BTreeSet<&str>,
    ) -> Result<Self, String> {
        let reference = ReferenceFile::deserialize(reference).map_err(|err| err.to_string())?;
        let mapping = MappingFile::deserialize(mapping).map_err(|err| err.to_string())?;
        let rows: HashMap<_, _> = reference.rows.iter().map(|row| (row.id.as_str(), row)).collect();
        let mut selected = Vec::new();
        for m in mapping.mappings {
            let row = *rows
                .get(m.row.as_str())
                .ok_or_else(|| format!("{}: unknown reference row {:?}", m.id, m.row))?;
            if quantities.is_empty() || quantities.contains(row.quantity.as_str()) {
                selected.push((m, row.clone()));
            }
        }
        Ok(Self(selected))
    }

    pub fn quantities(&self) -> impl Iterator<Item = &str> {
        self.0.iter().map(|(_, row)| row.quantity.as_str())
    }

    pub fn commands(&self) -> BTreeSet<Vec<String>> {
        let mut commands = BTreeSet::new();
        for (m, _) in &self.0 {
            match &m.source {
                MappingSource::Legacy(source) => {
                    commands.insert(source.output.cmd.clone());
                    if let Some(minus) = &source.minus {
                        commands.insert(minus.cmd.clone());
                    }
                }
                MappingSource::Expression { cmds, .. } => {
                    commands.extend(cmds.values().map(|cmd| command_args(cmd)));
                }
            }
        }
        commands
    }

    pub fn score(
        &self,
        exclusions: &ReferenceExclusions,
        cache: &mut CommandCache,
        run: &mut dyn FnMut(&[String]) -> Result<Value, String>,
    ) -> Result<Vec<Score>, String> {
        self.0
            .iter()
            .map(|(mapping, row)| {
                score_mapping(mapping, row, exclusions, cache, run)
                    .map_err(|err| format!("{}: {err}", mapping.id))
            })
            .collect()
    }
}

pub fn selection(raw: &str) -> Result<BTreeSet<&str>, String> {
    let values: BTreeSet<_> = raw.split(',').map(str::trim).collect();
    if values.contains("") {
        return Err(format!("empty name in selection {raw:?}"));
    }
    Ok(values)
}

fn command_args(cmd: &str) -> Vec<String> {
    cmd.split_whitespace().map(str::to_owned).collect()
}

pub fn check_accounting(
    ground_truth: &Value,
    mapping: &Value,
    exclusions: &ReferenceExclusions,
) -> Result<(), String> {
    let reference = ReferenceFile::deserialize(ground_truth).map_err(|err| err.to_string())?;
    let mapping = MappingFile::deserialize(mapping).map_err(|err| err.to_string())?;
    let mapped = mapping.mapped_rows();
    let mut uncovered = Vec::new();
    for row in &reference.rows {
        if mapping.not_available.contains_key(&row.id)
            && (mapped.contains(row.id.as_str()) || mapping.skip.contains_key(&row.id))
        {
            return Err(format!(
                "reference row {:?} is unavailable and also mapped or skipped",
                row.id
            ));
        }
        let reviewed = if mapped.contains(row.id.as_str()) {
            Some("mapped")
        } else if mapping.skip.contains_key(&row.id) {
            Some("in skip")
        } else if mapping.is_unavailable(row) {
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
            && row.can_judge(exclusions)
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
        method: &'a [Method],
        s_calc: Option<f64>,
        pull: Option<f64>,
        absolute_miss: Option<f64>,
        r: Option<f64>,
        #[serde(skip_serializing_if = "Option::is_none")]
        e1_source: Option<&'a str>,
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
            reference: score.reference,
            s_ref: score.s_ref.map(round),
            calc: score.calc,
            method: &score.method,
            s_calc: score.s_calc.map(round),
            pull: score.pull.map(round),
            absolute_miss: score.calc.map(|calc| round((calc - score.reference).abs())),
            r: score.r.map(round),
            e1_source: score.e1_source.as_deref(),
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

pub fn relative_miss_band(miss: f64) -> usize {
    match miss {
        miss if miss < 1e-6 => 0,
        miss if miss < 1e-4 => 1,
        miss if miss < 1e-2 => 2,
        miss if miss <= 1e-1 => 3,
        _ => 4,
    }
}

const MISS_COLUMNS: &str =
    "Median miss | <1e-6 | 1e-6–<1e-4 | 1e-4–<1e-2 | 1e-2–1e-1 | >1e-1 | Other units |";
const MISS_ALIGNMENT: &str = "---: | ---: | ---: | ---: | ---: | ---: | ---: |";

fn sorted_median(values: &[f64]) -> Option<f64> {
    (!values.is_empty()).then(|| values[(values.len() - 1) / 2].midpoint(values[values.len() / 2]))
}

fn miss_cells(quantity: &str, scores: &[&Score]) -> String {
    static ABSOLUTE_QUANTITIES: OnceLock<BTreeMap<String, String>> = OnceLock::new();
    let absolute = ABSOLUTE_QUANTITIES.get_or_init(|| {
        serde_json::from_str(include_str!("../../../../tools/ground_truth_miss.json"))
            .expect("invalid ground-truth miss policy")
    });
    let answers = scores
        .iter()
        .filter(|score| score.judge)
        .filter_map(|&score| Some((score, (score.calc? - score.reference).abs())));
    if let Some(unit) = absolute.get(quantity) {
        static UNIT_FACTORS: OnceLock<BTreeMap<String, BTreeMap<String, f64>>> = OnceLock::new();
        let factors = UNIT_FACTORS.get_or_init(|| {
            serde_json::from_str(include_str!("../../../../tools/ground_truth_units.json"))
                .expect("invalid ground-truth unit factors")
        });
        let mut misses = Vec::new();
        let mut other_units = 0;
        for (score, miss) in answers {
            let source = score.unit.as_deref().unwrap_or_default();
            let factor = if source == unit {
                Some(1.0)
            } else {
                let source = source
                    .strip_suffix(')')
                    .and_then(|text| {
                        text.split_once(" (printed as ")
                            .or_else(|| text.split_once(" (branching ratio printed as "))
                            .map(|(prefix, _)| prefix)
                    })
                    .unwrap_or(source);
                let source = source.strip_prefix("x10^").map_or(source, |_| &source[1..]);
                factors.get(unit).and_then(|scales| scales.get(source)).copied()
            };
            if let Some(factor) = factor {
                misses.push(miss * factor);
            } else {
                other_units += 1;
            }
        }
        misses.sort_unstable_by(f64::total_cmp);
        let median = sorted_median(&misses).map_or_else(
            || "n/a".into(),
            |value| format!("{} {unit}", six_significant_digits(value)),
        );
        return format!("abs {median} | — | — | — | — | — | {other_units} |");
    }

    let mut misses: Vec<_> = answers
        .filter(|(score, _)| score.reference != 0.0)
        .map(|(score, miss)| miss / score.reference.abs())
        .collect();
    misses.sort_unstable_by(f64::total_cmp);
    let median = display_number(sorted_median(&misses));
    let mut bands = [0; 5];
    for miss in misses {
        bands[relative_miss_band(miss)] += 1;
    }
    let [a, b, c, d, e] = bands;
    format!("rel {median} | {a} | {b} | {c} | {d} | {e} | — |")
}

fn scores_by_quantity<'a>(
    scores: impl IntoIterator<Item = &'a Score>,
) -> BTreeMap<&'a str, Vec<&'a Score>> {
    let mut by_quantity = BTreeMap::<&str, Vec<&Score>>::new();
    for score in scores {
        by_quantity.entry(&score.quantity).or_default().push(score);
    }
    by_quantity
}

fn render_distance_summary(report: &mut String, scores: &[&Score]) {
    let mut distances: Vec<_> =
        scores.iter().filter(|score| score.judge).filter_map(|score| score.r).collect();
    distances.sort_unstable_by(f64::total_cmp);
    let n = distances.len();
    let median = sorted_median(&distances);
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
    report.push_str(
        "\nMedian miss is the absolute error divided by the reference magnitude (rel) for \
         judged answers with a nonzero reference. The five bands count relative misses. \
         Quantities listed in [the miss policy](../../tools/ground_truth_miss.json) use the \
         absolute error in one common unit (abs). Other units counts judged answers excluded from \
         the absolute median because their units could not be converted.\n",
    );

    let mut notes = Vec::new();
    for (class, mut scores) in classes {
        writeln!(report, "\n## {class}\n").unwrap();
        if class == "catalog_input" && scores.iter().all(|score| !score.judge) {
            let mut reasons: Vec<_> = scores.iter().map(|score| score.basis.as_str()).collect();
            reasons.sort_unstable();
            reasons.dedup();
            writeln!(report, "Shown for information because {}.\n", reasons.join(" or ")).unwrap();
        }
        render_distance_summary(&mut report, &scores);
        writeln!(report, "| Quantity | {MISS_COLUMNS}\n| --- | {MISS_ALIGNMENT}").unwrap();
        for (quantity, rows) in scores_by_quantity(scores.iter().copied()) {
            writeln!(report, "| {quantity} | {}", miss_cells(quantity, &rows)).unwrap();
        }
        report.push('\n');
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

    writeln!(
        report,
        "\n## Coverage\n\n\
         | Quantity | Measured or derived | Mapped | Skipped | Not available | {MISS_COLUMNS}\n\
         | --- | ---: | ---: | ---: | --- | {MISS_ALIGNMENT}",
    )
    .unwrap();
    let mut coverage = BTreeMap::<&str, Vec<&ReferenceRow>>::new();
    for row in &reference.rows {
        let entries = coverage.entry(&row.quantity).or_default();
        if row.is_measured_or_derived() {
            entries.push(row);
        }
    }
    let mapped_rows = mapping.mapped_rows();
    let by_quantity = scores_by_quantity(scores);
    let unmapped_quantities =
        coverage.keys().filter(|quantity| !by_quantity.contains_key(*quantity)).count();
    let unmapped_measured = reference
        .rows
        .iter()
        .filter(|row| row.kind == "measured" && !mapped_rows.contains(row.id.as_str()))
        .count();
    for (quantity, quantity_scores) in &by_quantity {
        let rows = &coverage[quantity];
        let mapped = rows.iter().filter(|row| mapped_rows.contains(row.id.as_str())).count();
        let skipped = rows.iter().filter(|row| mapping.skip.contains_key(&row.id)).count();
        let count = rows.iter().filter(|row| mapping.not_available.contains_key(&row.id)).count();
        let reason = match mapping.not_available.get(*quantity) {
            Some(reason) => reason.clone(),
            None if count == 1 => "1 row".into(),
            None if count > 1 => format!("{count} rows"),
            None => String::new(),
        };
        let miss = miss_cells(quantity, quantity_scores);
        writeln!(
            report,
            "| {quantity} | {} | {mapped} | {skipped} | {reason} | {miss}",
            rows.len()
        )
        .unwrap();
    }

    writeln!(report, "\nUnmapped quantities: {unmapped_quantities}. Unmapped measured rows: {unmapped_measured}.").unwrap();

    report.push_str("\n## Skip reasons\n\n");
    for (id, reason) in &mapping.skip {
        writeln!(report, "- `{id}`. {reason}").unwrap();
    }
    let unavailable: Vec<_> = mapping
        .not_available
        .iter()
        .filter(|(id, _)| {
            let key = id.as_str();
            rows.contains_key(key) || (coverage.contains_key(key) && !by_quantity.contains_key(key))
        })
        .collect();
    if !unavailable.is_empty() {
        report.push_str("\n## Why references are unavailable\n\n");
        for (id, reason) in unavailable {
            writeln!(report, "- `{id}`. {reason}").unwrap();
        }
    }
    let mut unanswered: Vec<_> = scores
        .iter()
        .filter_map(|score| score.message.as_deref().map(|message| (&score.id, message)))
        .collect();
    unanswered.sort_unstable();
    if !unanswered.is_empty() {
        report.push_str("\n## No answer reasons\n\n");
        for (id, message) in unanswered {
            writeln!(report, "- `{id}`. {message}").unwrap();
        }
    }
    if !notes.is_empty() {
        report.push('\n');
        for (index, note) in notes.iter().enumerate() {
            writeln!(report, "[^{}]: {note}", index + 1).unwrap();
        }
    }
    report
}

/// Relative tolerance multiplier allowed on an already-failing grandfathered row before
/// rejecting a regression (`> 10%` worse error fails `make validate`).
pub const OPEN_FAILURE_RATCHET_FACTOR: f64 = 1.10;

/// Ratcheted error ceiling and expected sign for a grandfathered failing row in
/// `benchmarks/ground_truth/open_failures.json`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct FailBound {
    /// Maximum allowed relative error `|calc - reference| / |reference|` when `reference != 0`.
    #[serde(default)]
    pub max_rel_err: Option<f64>,
    /// Maximum allowed absolute error `|calc - reference|` when `reference == 0`.
    #[serde(default)]
    pub max_abs_err: Option<f64>,
    /// Expected sign of `calc`: `-1`, `0`, or `+1`. Nonzero values reject sign flips.
    pub expected_sign: i8,
}

#[derive(Debug, Default, Clone, Deserialize)]
pub struct OpenFailures {
    #[serde(default)]
    pub fail: BTreeMap<String, FailBound>,
    #[serde(default)]
    pub no_answer: BTreeSet<String>,
}

fn sign_i8(x: f64) -> i8 {
    if x > 0.0 {
        1
    } else if x < 0.0 {
        -1
    } else {
        0
    }
}

/// Compare scored ground-truth rows against `open_failures.json`.
///
/// Rejects:
/// - any newly failing or newly unanswered row,
/// - any previously failing row that now passes (`gone`, prompting tightening),
/// - any grandfathered failing row that flips sign relative to `expected_sign`,
/// - any grandfathered failing row whose error worsens by more than 10% over its ratcheted bound.
#[allow(dead_code)]
pub fn check_open_failures(
    scores: &[Score],
    expected: &OpenFailures,
    partial: bool,
) -> Result<(), String> {
    let by_id: BTreeMap<_, _> = scores.iter().map(|score| (score.id.as_str(), score)).collect();
    let mut differences = String::new();

    let expected_fail_ids: BTreeSet<&str> = expected
        .fail
        .keys()
        .map(String::as_str)
        .filter(|id| !partial || by_id.contains_key(id))
        .collect();
    let actual_fail_ids: BTreeSet<&str> =
        by_id.iter().filter(|(_, score)| score.status == Status::Fail).map(|(&id, _)| id).collect();

    let expected_na_ids: BTreeSet<&str> = expected
        .no_answer
        .iter()
        .map(String::as_str)
        .filter(|id| !partial || by_id.contains_key(id))
        .collect();
    let actual_na_ids: BTreeSet<&str> = by_id
        .iter()
        .filter(|(_, score)| score.status == Status::NoAnswer)
        .map(|(&id, _)| id)
        .collect();

    for (label, expected_ids, actual_ids) in [
        ("fail", &expected_fail_ids, &actual_fail_ids),
        ("no_answer", &expected_na_ids, &actual_na_ids),
    ] {
        for (change, ids) in [
            ("new", actual_ids.difference(expected_ids)),
            ("gone", expected_ids.difference(actual_ids)),
        ] {
            for &id in ids {
                write!(differences, "{label} {change} {id}").unwrap();
                if let Some(score) = by_id.get(id) {
                    let calc = score.calc.map_or_else(|| "none".into(), |calc| calc.to_string());
                    let r = score.r.map_or_else(|| "none".into(), |r| r.to_string());
                    write!(differences, " (ref {}, fugu {calc}, r {r})", score.reference).unwrap();
                    if let Some(message) = &score.message {
                        write!(differences, " {message}").unwrap();
                    }
                } else {
                    write!(differences, " (mapping absent, r none)").unwrap();
                }
                differences.push('\n');
            }
        }
    }

    for &id in actual_fail_ids.intersection(&expected_fail_ids) {
        let score = by_id[id];
        let bound = &expected.fail[id];
        let Some(calc) = score.calc.filter(|v| v.is_finite()) else {
            writeln!(differences, "fail non_finite {id} (ref {}, fugu none)", score.reference)
                .unwrap();
            continue;
        };
        if !matches!(bound.expected_sign, -1..=1) {
            writeln!(
                differences,
                "fail invalid_bound {id} (expected_sign must be -1, 0, or 1; got {})",
                bound.expected_sign
            )
            .unwrap();
            continue;
        }
        let actual_sign = sign_i8(calc);
        if bound.expected_sign != 0 && actual_sign != bound.expected_sign {
            writeln!(
                differences,
                "fail sign_flip {id} (expected sign {}, got {actual_sign}; ref {}, fugu {calc})",
                bound.expected_sign, score.reference
            )
            .unwrap();
        }
        let abs_err = (calc - score.reference).abs();
        if score.reference != 0.0 {
            match bound.max_rel_err {
                Some(max_rel) if max_rel.is_finite() && max_rel >= 0.0 => {
                    let rel_err = abs_err / score.reference.abs();
                    let limit = max_rel * OPEN_FAILURE_RATCHET_FACTOR * (1.0 + 1.0e-9);
                    if rel_err > limit {
                        writeln!(
                            differences,
                            "fail regressed {id} (rel_err {rel_err:.6e} > {max_rel:.6e} * {OPEN_FAILURE_RATCHET_FACTOR}; ref {}, fugu {calc})",
                            score.reference
                        )
                        .unwrap();
                    }
                }
                _ => {
                    writeln!(
                        differences,
                        "fail invalid_bound {id} (non-zero reference requires finite non-negative max_rel_err)"
                    )
                    .unwrap();
                }
            }
        } else {
            match bound.max_abs_err {
                Some(max_abs) if max_abs.is_finite() && max_abs >= 0.0 => {
                    let limit = max_abs * OPEN_FAILURE_RATCHET_FACTOR * (1.0 + 1.0e-9);
                    if abs_err > limit {
                        writeln!(
                            differences,
                            "fail regressed {id} (abs_err {abs_err:.6e} > {max_abs:.6e} * {OPEN_FAILURE_RATCHET_FACTOR}; ref 0, fugu {calc})"
                        )
                        .unwrap();
                    }
                }
                _ => {
                    writeln!(
                        differences,
                        "fail invalid_bound {id} (zero reference requires finite non-negative max_abs_err)"
                    )
                    .unwrap();
                }
            }
        }
    }

    if differences.is_empty() {
        return Ok(());
    }
    Err(differences)
}
