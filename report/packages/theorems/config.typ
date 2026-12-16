#import "@preview/ctheorems:1.1.3": *

// ── Palette: change a color here, the whole block follows ────────────
#let c-theorem     = rgb("#2f6fb3") // blue
#let c-proposition = rgb("#2a8c8c") // teal
#let c-lemma       = rgb("#5b6fa8") // slate blue
#let c-definition  = rgb("#3a8f4f") // green
#let c-example     = rgb("#c77d1a") // orange
#let c-remark      = rgb("#7a7a7a") // grey
#let c-attention   = rgb("#c4513b") // red
#let c-exercise    = rgb("#8a4fb3") // purple
#let c-solution    = rgb("#5e8a3a") // olive green
#let c-answer      = rgb("#4f7d99") // steel blue

// ── Solutions toggle ─────────────────────────────────────────────────
// Hide solutions and answers with: typst compile notes.typ --input solutions=false
#let show-solutions = sys.inputs.at("solutions", default: "true") != "false"

// Colored box: very light background, left bar, title in the color
#let colorbox(identifier, head, color, ..args) = thmbox(
  identifier,
  head,
  fill: color.lighten(92%),
  stroke: (left: (paint: color, thickness: 2.5pt, cap: "round")),
  radius: 4pt,
  inset: (x: 1em, y: 0.75em),
  titlefmt: t => text(fill: color.darken(15%), weight: "bold", t),
  namefmt: n => text(fill: color.darken(15%))[(#n)],
  separator: [#text(fill: color.darken(15%), weight: "bold")[.]#h(0.4em)],
  ..args,
)

// Light block: just a colored bar, no background
#let colorline(identifier, head, color, ..args) = thmbox(
  identifier,
  head,
  stroke: (left: (paint: color, thickness: 1.5pt, cap: "round")),
  radius: 0pt, // straight bar with round tips (ctheorems defaults to a radius)
  inset: (x: 1em, y: 0.4em),
  titlefmt: t => text(fill: color.darken(10%), weight: "bold", t),
  namefmt: n => text(fill: color.darken(10%))[(#n)],
  separator: [#text(fill: color.darken(10%), weight: "bold")[.]#h(0.4em)],
  ..args,
)

#let theorem     = colorbox("theorem", "Theorem", c-theorem, base_level: 1)
#let proposition = colorbox("proposition", "Proposition", c-proposition, base_level: 1)
#let lemma       = colorbox("lemma", "Lemma", c-lemma, base_level: 1)
#let corollary   = colorline("corollary", "Corollary", c-theorem, base: "theorem")
#let definition  = colorbox("definition", "Definition", c-definition, base_level: 1)
#let example     = colorline("example", "Example", c-example, base_level: 1)
#let remark      = colorline(
  "remark", "Remark", c-remark, base_level: 1,
  titlefmt: t => text(fill: c-remark.darken(10%), style: "italic", t),
  separator: [#text(fill: c-remark.darken(10%), style: "italic")[.]#h(0.4em)],
)
#let proof = thmproof(
  "proof", "Proof",
  titlefmt: t => text(style: "italic", t),
  separator: [.#h(0.4em)],
)
#let attention = colorbox("attention", "Attention", c-attention).with(numbering: none)


// Exercises — two flavours:
//   numbered   : #exercise("Unions")[...]  -> "Exercise 1.1 (Unions)."
//   unnumbered : #exercise("3")[...]       -> "Exercise 3."  (you write the title)
// Switch for a whole document, either:
//   - at compile time: typst compile notes.typ --input exercises=unnumbered
//   - in the file, after the import: #let exercise = exercise-unnumbered
#let exercise-numbered = colorbox(
  "exercise", "Exercise", c-exercise, base_level: 1,
)
#let exercise-unnumbered = colorbox(
  "exercise", "Exercise", c-exercise,
  namefmt: n => text(fill: c-exercise.darken(15%), weight: "bold", n),
).with(numbering: none)
#let exercise = if sys.inputs.at("exercises", default: "numbered") == "unnumbered" {
  exercise-unnumbered
} else {
  exercise-numbered
}

// Solutions (official) and answers (your own attempt, dashed bar):
// unnumbered, dropped entirely when --input solutions=false
// breakable: long text may continue on the next page
#let _solution = colorline("solution", "Solution", c-solution, breakable: true).with(numbering: none)
#let solution(..args) = if show-solutions { _solution(..args) }
#let _answer = colorline(
  "answer", "Answer", c-answer, breakable: true,
  // round dots: always whole, so both ends look the same
  stroke: (left: (paint: c-answer, thickness: 1.8pt, cap: "round", dash: (array: (0pt, 4pt)))),
).with(numbering: none)
#let answer(..args) = if show-solutions { _answer(..args) }
