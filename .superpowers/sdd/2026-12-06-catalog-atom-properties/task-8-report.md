# Task 8 report
- pages.yml `site` job: actions/cache@v4 on ~/.cache/fugu (matches default_cache_dir: $FUGU_CACHE_DIR or ~/.cache/fugu), key per brief, before Build static site.
- AGENTS.md: catalog section (datasheet-v1, --n-step, method tag, bracket rule, refs file, ARC/PairInteraction rule, sigma needed); pages/ line updated. README had no stale catalog claims; manual.typ does not document catalog-export (left alone).
- Makefile: help text 27 -> 28-species data-sheet catalog.
- TDD: RED WorkflowCacheTest failed (FAILED failures=1) before workflow edit; GREEN make pages-test 65 OK.
- make check: exit 0, no FAILED; log /private/tmp/claude-501/s/655987601524/scratchpad/make-check.log (tail: pages tests 65 OK, exit 0).
