//! Cited reference values keyed by species and row key (`atoms/refs/catalog_refs.json`).

use std::collections::HashMap;
#[cfg(test)]
use std::path::Path;

use anyhow::Result;
#[cfg(any(test, feature = "embedded-data"))]
use anyhow::{bail, Context};

use super::cell::Reference;

pub struct RefTable {
    map: HashMap<String, HashMap<String, Reference>>,
}

/// True if `text` contains `word` delimited by non-alphanumeric characters (case-insensitive).
fn contains_word(text: &str, word: &str) -> bool {
    let t = text.to_lowercase();
    let w = word.to_lowercase();
    t.match_indices(&w).any(|(i, _)| {
        let before = t[..i].chars().next_back();
        let after = t[i + w.len()..].chars().next();
        !before.is_some_and(char::is_alphanumeric) && !after.is_some_and(char::is_alphanumeric)
    })
}

fn is_circular(citation: &str) -> bool {
    ["ARC", "PairInteraction"].iter().any(|w| contains_word(citation, w))
}

/// Why a citation is unusable (empty or circular), or `None` if it may be attached.
pub fn citation_problem(citation: &str) -> Option<&'static str> {
    if citation.trim().is_empty() {
        Some("reference has no citation")
    } else if is_circular(citation) {
        Some("circular citation rejected")
    } else {
        None
    }
}

impl RefTable {
    #[cfg(test)]
    pub fn load(path: &Path) -> Result<RefTable> {
        let text =
            std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        Self::parse(&text).with_context(|| format!("parsing {}", path.display()))
    }

    /// The table compiled into the binary, so an installed `fugu` needs no repository checkout.
    /// In data-free builds (`--no-default-features`), returns an empty table.
    pub fn embedded() -> Result<RefTable> {
        #[cfg(feature = "embedded-data")]
        {
            Self::parse(include_str!("../../../../atoms/refs/catalog_refs.json"))
                .context("parsing embedded catalog_refs.json")
        }
        #[cfg(not(feature = "embedded-data"))]
        {
            Ok(RefTable { map: HashMap::new() })
        }
    }

    #[cfg(any(test, feature = "embedded-data"))]
    fn parse(text: &str) -> Result<RefTable> {
        let map: HashMap<String, HashMap<String, Reference>> = serde_json::from_str(text)?;
        for (species, rows) in &map {
            for (key, r) in rows {
                if let Some(why) = citation_problem(&r.citation) {
                    bail!("{species}/{key}: {why}: {}", r.citation);
                }
            }
        }
        Ok(RefTable { map })
    }

    pub fn get(&self, species: &str, key: &str) -> Option<Reference> {
        self.map.get(species)?.get(key).cloned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn one(citation: &str) -> String {
        format!(r#"{{"87Rb":{{"k":{{"value":1.0,"unc":0.1,"citation":"{citation}"}}}}}}"#)
    }

    #[test]
    fn refs_reject_circular_citation() {
        for c in ["ARC 3.10 table", "see pairinteraction docs", "PairInteraction"] {
            assert!(RefTable::parse(&one(c)).is_err(), "{c}");
        }
    }

    #[test]
    fn citation_problem_flags_empty_and_circular() {
        assert!(citation_problem("").is_some());
        assert!(citation_problem("  ").is_some());
        assert!(citation_problem("ARC").is_some());
        assert!(citation_problem("NIST ASD").is_none());
    }

    #[test]
    fn refs_allow_word_containing_arc() {
        let t = RefTable::parse(&one("Search for dark matter; arcsine")).unwrap();
        assert_eq!(t.get("87Rb", "k").unwrap().value, 1.0);
        assert!(t.get("87Rb", "missing").is_none());
        assert!(t.get("85Rb", "k").is_none());
    }

    #[test]
    fn refs_allow_null_unc() {
        let t =
            RefTable::parse(r#"{"87Rb":{"k":{"value":1.0,"unc":null,"citation":"X"}}}"#).unwrap();
        assert_eq!(t.get("87Rb", "k").unwrap().unc, None);
    }

    #[test]
    fn shipped_refs_load() {
        let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../atoms/refs/catalog_refs.json");
        RefTable::load(&p).unwrap();
    }
}
