// Field note: verbatim conversation transcript with prompt-type & consequence badges
// and connected agent-reply summaries. Driven directly by history.json.
// Compile: typst compile report.typ report.pdf
#let report = json("history.json")

#let ink      = rgb("#16181C")
#let muted    = rgb("#5B6470")
#let rule     = rgb("#D9DCE1")
#let accent   = rgb("#1D5C63")   // petrol
#let steel    = rgb("#25608A")   // probe / audit
#let moss     = rgb("#3B6E4C")   // learning
#let hot      = rgb("#A8501C")   // burnt orange (pivotal / high yield / editorial mark)
#let panel    = rgb("#F3F5F6")
#let tint     = rgb("#F7F3EE")

#let sans  = (sys.inputs.at("heading-font", default: "Avenir Next"), "Hiragino Sans GB", "Libertinus Serif")
#let serif = (sys.inputs.at("body-font", default: "Charter"), "Hiragino Mincho ProN", "Libertinus Serif")
#let mono  = ("DejaVu Sans Mono", "Hiragino Sans GB", "Heiti SC")

#set document(title: report.title, description: "Annotated conversation field note")
#set page(
  paper: "a4",
  margin: (x: 2.1cm, top: 2.0cm, bottom: 1.9cm),
  footer: context [
    #set text(font: sans, size: 7.5pt, fill: muted)
    #grid(
      columns: (1fr, auto),
      align: (left, right),
      gutter: 12pt,
      [#report.title],
      [#counter(page).display()],
    )
  ],
)

#set text(font: serif, size: 9.8pt, fill: ink)
#set par(justify: true, leading: 0.56em, spacing: 0.85em)

#show heading.where(level: 1): it => block(above: 1.7em, below: 0.8em, sticky: true)[
  #set text(font: sans, size: 13pt, weight: 600, fill: ink)
  #grid(
    columns: (auto, 1fr),
    gutter: 0.6em,
    align: horizon,
    it.body,
    line(length: 100%, stroke: 0.6pt + rule),
  )
]

#show raw: set text(font: mono, size: 8.2pt, hyphenate: false, ligatures: false)
#show raw.where(block: true): set block(
  width: 100%,
  fill: panel,
  inset: (x: 8pt, y: 6pt),
  radius: 2pt,
  breakable: true,
  above: 4pt,
  below: 4pt,
)

#let badge(label, col) = box(
  baseline: 15%,
  inset: (x: 4pt, y: 1.8pt),
  radius: 2pt,
  fill: col.lighten(85%),
  text(font: sans, size: 6.3pt, weight: 600, fill: col.darken(10%), tracking: 0.45pt, upper(label)),
)

#let mark_badge(lvl) = {
  if lvl == 3 { badge("pivotal", hot) }
  else if lvl == 2 { badge("high yield", hot) }
  else if lvl == 1 { badge("notable", accent) }
  else if lvl == -1 { badge("this one cost time", muted) }
}

#let type_badge(pt) = {
  if pt == none { none }
  else if pt == "direction" or pt == "critique" { badge(pt, accent) }
  else if pt == "probe" or pt == "audit" { badge(pt, steel) }
  else if pt == "learning" { badge(pt, moss) }
  else { badge(pt, muted) }
}

#let barcolor(lvl) = {
  if lvl >= 2 { hot }
  else if lvl == 1 { accent }
  else if lvl == -1 { muted }
  else { rule.darken(8%) }
}

// Render inline `code` spans inside editorial summaries/annotations only.
// Never call on verbatim entry.text or entry.question.
#let rich(s) = {
  if s == none { none } else {
    let parts = s.split("`")
    for (i, p) in parts.enumerate() {
      if calc.odd(i) and i < parts.len() - 1 {
        highlight(
          fill: panel,
          radius: 1.5pt,
          extent: 0.7pt,
          text(font: mono, size: 7.7pt, fill: ink, hyphenate: false, ligatures: false, p),
        )
      } else {
        p
      }
    }
  }
}

#let short_ts(ts) = {
  if ts == none { "Time unavailable" }
  else {
    // 2026-11-25T02:50:59-04:00 -> 2026-11-25 02:50
    let s = ts.replace("T", " ")
    if s.len() >= 16 { s.slice(0, 16) } else { s }
  }
}

#let phase_band(meta) = block(above: 1.5em, below: 0.7em, width: 100%, sticky: true)[
  #block(fill: tint, inset: (x: 10pt, y: 8pt), radius: 3pt, width: 100%)[
    #set text(font: sans)
    #text(size: 7pt, weight: 600, fill: hot, tracking: 1pt)[PHASE #meta.num]
    #h(6pt)
    #text(size: 10.2pt, weight: 600, fill: ink)[#meta.title]
    #h(6pt)
    #text(size: 7.8pt, fill: muted)[#meta.when]
    #if meta.at("summary", default: "") != "" [
      #linebreak()
      #v(2pt)
      #set text(font: serif, size: 8.9pt, fill: muted, style: "italic")
      #set par(justify: false, leading: 0.52em)
      #rich(meta.summary)
    ]
  ]
]

#let pattern_block(n, title, body) = block(above: 0.8em, below: 0.8em, width: 100%, breakable: false)[
  #grid(
    columns: (1.6em, 1fr),
    gutter: 6pt,
    text(font: sans, size: 10.5pt, weight: 700, fill: hot.lighten(15%))[#n],
    [
      #block(below: 3pt)[#text(font: sans, size: 9.4pt, weight: 600, fill: ink)[#title]]
      #block(above: 0pt)[#body]
    ],
  )
]

// ---- Title and compact front matter ----------------------------------------

#block(below: 3pt)[
  #set text(font: sans, size: 7.5pt, weight: 600, fill: hot, tracking: 1.3pt)
  FIELD NOTE · DIRECTING CODING AGENTS
]
#block(below: 4pt)[
  #text(font: sans, size: 21pt, weight: 700, fill: ink)[#report.title]
]
#if report.at("subtitle", default: "") != "" [
  #block(below: 7pt)[
    #text(size: 10.6pt, fill: muted)[#report.subtitle]
  ]
]
#line(length: 100%, stroke: 0.8pt + ink)
#v(3pt)
#let stats = report.at("corpus_stats", default: none)
#if stats != none [
  #block(below: 7pt)[
    #set text(font: sans, size: 7.8pt, fill: muted)
    #grid(
      columns: (1fr, 1fr, 1fr, 1fr),
      gutter: 8pt,
      [*Corpus* #linebreak() #stats.corpus],
      [*Span* #linebreak() #stats.span],
      [*Harnesses* #linebreak() #stats.harnesses],
      [*Output landed* #linebreak() #stats.output],
    )
  ]
] else [
  #block(below: 7pt)[
    #text(font: sans, size: 8pt, fill: muted)[#report.window.start to #report.window.end · #report.window.timezone]
  ]
]

#if report.at("why_note", default: "") != "" [
  #block(below: 7pt)[
    #set text(size: 9.4pt, fill: ink.lighten(10%))
    #rich(report.why_note)
  ]
]

// Badge legend
#block(above: 2pt, below: 10pt, fill: panel, inset: (x: 9pt, y: 7pt), radius: 3pt, width: 100%)[
  #set text(font: sans, size: 7.5pt, fill: muted)
  #set par(justify: false, leading: 0.55em)
  *Consequence marks* #h(5pt)
  #mark_badge(3) #h(2pt) changed direction #h(6pt)
  #mark_badge(2) #h(2pt) created/cut a work track #h(6pt)
  #mark_badge(1) #h(2pt) sharpened precision or caught a bug #h(6pt)
  #mark_badge(-1) #h(2pt) avoidable detour
  #linebreak()
  *Prompt types* #h(5pt)
  #type_badge("direction") #h(2pt) #type_badge("decision") #h(2pt) #type_badge("probe") #h(2pt) #type_badge("critique") #h(2pt) #type_badge("learning") #h(2pt) #type_badge("audit") #h(2pt) #type_badge("delegation") #h(2pt) #type_badge("correction") #h(2pt) #type_badge("approval")
  #linebreak()
  Verbatim human text sits in grey monospace; dashed boxes hold structured agent questions; *Agent* bridges summarize each reply so the story reads straight through.
]

// ---- Annotated chronological transcript ------------------------------------

#let visible = report.entries.filter(e => e.at("include_in_report", default: e.role == "user"))
#for entry in visible {
  let pm = entry.at("phase_meta", default: none)
  if pm != none {
    phase_band(pm)
  } else {
    let phase_str = entry.at("phase", default: none)
    if phase_str != none {
      block(width: 100%, fill: tint, radius: 3pt, inset: 8pt, sticky: true, above: 12pt, below: 6pt)[
        #text(font: sans, size: 9.5pt, weight: 600, fill: ink)[#phase_str]
      ]
    }
  }

  let lvl = entry.at("mark_level", default: 0)
  let pt = entry.at("prompt_type", default: none)
  let is_decision = entry.kind == "answer"
  let left_col = if is_decision { barcolor(lvl).lighten(25%) } else { barcolor(lvl) }
  let reply_sum = entry.at("agent_summary", default: none)
  let ann = entry.at("annotation", default: none)
  let has_reply = reply_sum != none and reply_sum != ""
  let has_ann = ann != none and ann != ""
  let keep_whole = (not has_reply) and (not has_ann) and entry.text.len() <= 450

  block(
    width: 100%,
    inset: (left: 9pt),
    stroke: (left: 2.3pt + left_col),
    breakable: not keep_whole,
    above: 6.5pt,
    below: 7.5pt,
  )[
    #block(sticky: true, below: 3pt)[
      #set text(font: sans, size: 7.5pt, fill: muted)
      #text(weight: 700, fill: if is_decision { accent } else { ink })[#entry.id]
      #h(4pt) #short_ts(entry.timestamp)
      #h(4pt) #text(fill: muted)[· #entry.source]
      #if entry.kind == "queued" [ #h(3pt) #text(fill: accent, weight: 600)[· queued] ]
      #if is_decision [ #h(3pt) #text(fill: accent, weight: 600)[· decision] ]
      #if pt != none [ #h(5pt) #type_badge(pt) ]
      #if lvl != 0 [ #h(3pt) #mark_badge(lvl) ]
    ]

    #if "question" in entry [
      #let short_q = entry.question.len() <= 350
      #block(
        width: 100%,
        stroke: (paint: rule.darken(6%), thickness: 0.6pt, dash: "dashed"),
        inset: (x: 7pt, y: 5pt),
        radius: 2pt,
        above: 2pt,
        below: 3pt,
        breakable: not short_q,
        sticky: short_q,
      )[
        #set par(justify: false, leading: 0.48em)
        #text(font: sans, size: 7.8pt, fill: muted)[#entry.question]
      ]
    ]

    // Verbatim human text, never altered or truncated.
    #raw(entry.text, block: true)

    #if "attachment_note" in entry [
      #block(above: 2pt, below: 2pt)[
        #text(font: sans, size: 8.2pt, fill: muted)[Attachment: #entry.attachment_note]
      ]
    ]

    #let source_line = block(above: 4pt, below: 0pt)[
      #text(font: sans, size: 6.8pt, fill: muted)[
        Source: #entry.provenance
        #if entry.at("branch_id", default: none) != none [ · branch #entry.branch_id]
      ]
    ]

    #if has_reply and has_ann [
      #block(above: 3.5pt, below: 3.5pt, inset: (left: 6pt), stroke: (left: 1.2pt + rule))[
        #set text(size: 8.9pt, fill: ink.lighten(16%))
        #set par(justify: false, leading: 0.52em)
        #text(font: sans, size: 7.2pt, weight: 600, fill: accent, tracking: 0.3pt)[AGENT]
        #h(4pt)
        #rich(reply_sum)
      ]
      #block(breakable: false, above: 3pt, below: 0pt)[
        #block(above: 0pt, below: 0pt)[
          #set text(size: 8.9pt, fill: ink.lighten(8%))
          #set par(justify: false, leading: 0.52em)
          #text(fill: hot, weight: 700)[▸] #h(3pt) #rich(ann)
        ]
        #source_line
      ]
    ] else if has_reply [
      #block(breakable: false, above: 3.5pt, below: 0pt)[
        #block(above: 0pt, below: 0pt, inset: (left: 6pt), stroke: (left: 1.2pt + rule))[
          #set text(size: 8.9pt, fill: ink.lighten(16%))
          #set par(justify: false, leading: 0.52em)
          #text(font: sans, size: 7.2pt, weight: 600, fill: accent, tracking: 0.3pt)[AGENT]
          #h(4pt)
          #rich(reply_sum)
        ]
        #source_line
      ]
    ] else if has_ann [
      #block(breakable: false, above: 3pt, below: 0pt)[
        #block(above: 0pt, below: 0pt)[
          #set text(size: 8.9pt, fill: ink.lighten(8%))
          #set par(justify: false, leading: 0.52em)
          #text(fill: hot, weight: 700)[▸] #h(3pt) #rich(ann)
        ]
        #source_line
      ]
    ] else [
      #source_line
    ]
  ]
}

// ---- Synthesis sections ----------------------------------------------------

#let patterns = report.at("patterns", default: ())
#if patterns.len() > 0 [
  = What the effective prompts have in common
  #for p in patterns {
    pattern_block(p.num, p.title, rich(p.body))
  }
]

#let weak = report.at("weak_moments", default: ())
#if weak.len() > 0 [
  = What the weak moments cost
  #block(above: 0.6em)[
    #set text(size: 9.2pt)
    #grid(
      columns: (auto, 1fr),
      gutter: 10pt,
      row-gutter: 0.65em,
      ..weak.map(w => (
        text(font: sans, size: 8.5pt, weight: 600, fill: hot)[#w.id],
        [#rich(w.body)],
      )).flatten()
    )
  ]
]

#let checklist = report.at("checklist", default: ())
#if checklist.len() > 0 [
  = Working checklist
  #block(above: 0.5em)[
    #set text(size: 9.1pt)
    #set par(leading: 0.52em)
    #for item in checklist [
      + #rich(item)
    ]
  ]
]

= Sources and limits
#block(below: 5pt)[*Scope.* #rich(report.scope)]
#block(below: 5pt)[*Coverage.* #rich(report.coverage)]
#for source in report.sources [
  #block(breakable: false, above: 6pt, below: 4pt)[
    #text(font: sans, size: 8.5pt, weight: 600, fill: ink)[#source.id]
    #raw(source.location, block: true)
    #text(size: 8.6pt, fill: muted)[#rich(source.at("note", default: ""))]
  ]
]
#block(above: 6pt)[
  #text(size: 8.4pt, fill: muted)[#rich(report.at("method", default: "Original message strings are stored in history.json with SHA-256 digests."))]
]
