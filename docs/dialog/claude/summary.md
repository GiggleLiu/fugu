# Conversation analysis summary: claude

## Overview

- **Sessions analyzed (human):** 2
- **Sessions skipped as automated:** 2
- **Combined human user messages:** 20

### Sessions by topic

| Topic | Sessions | Human turns | Status |
|---|---:|---:|---|
| `brainstorming` | 1 | 10 | Analyzed |
| `documentation` | 1 | 10 | Analyzed |
| `automated` | 2 | 0 | Skipped (automated dispatch) |

## Aggregate dimension distributions

### Bloom cognitive level (`bloom:`)

| Tag | Count | Share |
|---|---:|---:|
| `remember` | 3 | 15.0% |
| `apply` | 6 | 30.0% |
| `analyze` | 1 | 5.0% |
| `evaluate` | 6 | 30.0% |
| `create` | 4 | 20.0% |

### Question depth tier (`depth:` level)

| Tag | Count | Share |
|---|---:|---:|
| `shallow` | 3 | 15.0% |
| `intermediate` | 1 | 5.0% |
| `deep` | 16 | 80.0% |

### Question depth category (`depth:` full)

| Tag | Count | Share |
|---|---:|---:|
| `deep/instrumental` | 10 | 50.0% |
| `deep/judgmental` | 5 | 25.0% |
| `shallow/verification` | 3 | 15.0% |
| `intermediate/feature-specification` | 1 | 5.0% |
| `deep/causal-antecedent` | 1 | 5.0% |

### Paul and Elder reasoning probe (`probe:`)

| Tag | Count | Share |
|---|---:|---:|
| `none` | 19 | 95.0% |
| `assumption-probe` | 1 | 5.0% |

### Walton presupposition quality (`presup:`)

| Tag | Count | Share |
|---|---:|---:|
| `sound` | 18 | 90.0% |
| `leading` | 1 | 5.0% |
| `ambiguous` | 1 | 5.0% |

### Long and Sato discourse function (`discourse:`)

| Tag | Count | Share |
|---|---:|---:|
| `indirect-request` | 11 | 55.0% |
| `referential` | 5 | 25.0% |
| `confirmation-check` | 4 | 20.0% |

### Graesser generation mechanism (`mechanism:`)

| Tag | Count | Share |
|---|---:|---:|
| `action-coordination` | 10 | 50.0% |
| `common-ground` | 4 | 20.0% |
| `conversation-control` | 3 | 15.0% |
| `exploration` | 2 | 10.0% |
| `debugging` | 1 | 5.0% |

## Per-topic breakdown

| Topic | Turns | Top Bloom levels | Deep share | Top mechanisms |
|---|---:|---|---:|---|
| `brainstorming` | 10 | `remember` (3), `create` (2), `evaluate` (2) | 60.0% | `common-ground` (4), `action-coordination` (3), `exploration` (1) |
| `documentation` | 10 | `apply` (4), `evaluate` (4), `create` (2) | 100.0% | `action-coordination` (7), `conversation-control` (2), `exploration` (1) |

## Presupposition issues found

| Session | Turn | Issue | Prompt excerpt | Note |
|---|---:|---|---|---|
| `f20009a6-0cc9-42` | 4 | `ambiguous` | much better, can you highlight the key concepts in each question, such that when solving these questions, I can have som | The verb 'highlight' is ambiguous between visual inline highlighting and listing keywords separately, causing the assistant to add extra 'Keywords' lines that the user corrects in turn 5. |
| `f20009a6-0cc9-42` | 7 | `leading` | it is a bit too many categories, I would question if it is reasonable? | Embeds the evaluative conclusion ('too many categories') before asking 'if it is reasonable?', steering the assistant to collapse its 7-category taxonomy while probing its granularity assumption. |

## Top patterns

Claude Code served two sharply different jobs across 4 sessions: two automated PRX reviews (referee and visual editor) dispatched from Antigravity, and two focused human sessions totaling 20 turns (`f20009a6` for building a numerical-methods exam and cheatsheet; `dc27cb3a` for brainstorming and building the precision-first website). Human turns in Claude are heavily directive and evaluative (`evaluate` 30.0%, `apply` 30.0%, `create` 20.0%, `deep` 80.0%), with only 2 minor presupposition flags (`ambiguous` on 'highlight' in `f20009a6` turn 4 and `leading` on category count in turn 7).
