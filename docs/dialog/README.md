# `fugu` development and conversation history

This directory archives the complete chat history and `sci-brain` `conversation-dump` analysis that led to `rydberg-autoresearch`, `fugu`, `fugu-paper`, and `feat/website-precision` (November 25 to December 6, 2026). Local home directory paths are normalized to `~`.

## Start here

- **[`development-process.md`](development-process.md):** End-to-end narrative of all nine development phases, Campaign 1 and Campaign 2 autoresearch progressions, `fugu` commits and releases, multi-tool roles, and key human steering decisions.
- **[`prompts-index.md`](prompts-index.md):** Complete chronological table of all 316 turns (312 human prompts plus 4 agent-dispatched review prompts) with timestamps, tools, Bloom/depth tags, and presupposition flags.
- **[`summary.md`](summary.md):** Combined `conversation-dump` 6-dimension aggregate report across all four tools (counts, percentages, per-topic breakdown, and all 30 presupposition issues).
- **[`topics.md`](topics.md):** Combined topic index linking every tagged session JSON and full transcript.

## Directory layout

- `antigravity/` (`topics.md`, `summary.md`, `research/d4138f7e-b11f-40be-ba34-b76e16ec3077.json`): Main 275-turn Antigravity CLI session spanning all 11 days.
- `claude/` (`topics.md`, `summary.md`, `brainstorming/`, `documentation/`, `automated/`): 2 human sessions (20 turns) plus 2 agent-dispatched PRX review sessions.
- `codex/` (`topics.md`, `summary.md`, `automated/`): 2 agent-dispatched relativistic physics audit sessions.
- `pi/` (`topics.md`, `summary.md`, `research/`, `project-setup/`, `paper-review/`): 7 human sessions (17 turns) covering quick definitions, repo housekeeping, and independent precision cross-checks.
- `full/<source>/<session-id>.md`: Complete untruncated human and assistant dialog transcripts for all 14 sessions (no 500-character truncation, no raw tool-output spam).
