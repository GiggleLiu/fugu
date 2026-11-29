# Physical Review X (PRX) REVTeX 4.2 Template Provenance

- **Journal:** *Physical Review X* (APS, Gold Open Access)
- **Article type:** Regular Research Article (pedagogical + computational methods & benchmarks; self-contained main text with self-contained technical appendices)
- **Template package:** Official APS REVTeX 4.2f (`revtex4-2.cls`, `apsrev4-2.bst` installed in local TeX Live 2025; official sample files `apstemplate.tex`, `apssamp.tex`, and `auguide4-2.pdf` extracted from CTAN mirror `https://mirrors.ctan.org/macros/latex/contrib/revtex.zip`)
- **Official author instructions:** `https://journals.aps.org/prx/authors` and `https://journals.aps.org/revtex`
- **Access date:** 2026-11-29

## Key PRX Constraints and Editorial Requirements

1. **Document class:** `\documentclass[aps,prx,reprint,superscriptaddress,amsmath,amssymb,floatfix,longbibliography]{revtex4-2}` (switch `reprint` to `preprint` if needed for submission review copy; `longbibliography` shows full article titles as standard in PRX).
2. **Length and appendices:** PRX has no strict page limit, explicitly welcoming comprehensive, self-contained articles with detailed technical appendices (making it an ideal fit for motivating every technique intuitively in the main text while giving full derivations and implementation algorithms in Appendices A-G).
3. **Popular Summary:** PRX requires a separate nontechnical Popular Summary of at most 250 words for broad non-specialist readers.
4. **Figures:** No arbitrary units; color + line-style greyscale safety; axis/legend text >= 2/3 body size; data as points with error bars and theory as lines.
5. **Data and Code Availability Statement & AI Disclosure:** Mandatory APS sections at the end of the manuscript (pointing to the open-source `fugu` repository, sealed benchmark tables, and reproducible figure scripts).
