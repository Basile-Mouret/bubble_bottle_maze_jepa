// Test equation
// ------------------- config -------------------

#set page(margin:2.0cm)

#set text(font:"New Computer Modern", size:12pt)

#set par(justify: true)
#set text(hyphenate: false)

#show figure: set block(
  spacing: 2em,
)
// outline/table of content
#import "@preview/outrageous:0.4.0"
#show outline.entry: outrageous.show-entry


// ------------------- headings -------------------
#set heading(numbering: "1.")
#show heading: it => {
  if it.level == 1 {
    counter(math.equation).update(0)
    v(1em); it; v(1em)
  } else {
    v(0.5em); it; v(0.5em)
  }
}

// ------------------- equations -------------------
#set math.equation(
  supplement: none,
  numbering: it => numbering("(1.1)", counter(heading).get().first(), it),
)
#show math.equation: set text(font: "New Computer Modern Math")

// --------------------code blocks --------------------
#import "@preview/catppuccin:1.1.0": flavors, set-code-theme
#let ctp = flavors.latte

#show: set-code-theme.with(ctp)
#show raw.where(block: true): it => block(
  fill: ctp.colors.base.rgb,
  inset: 10pt, radius: 6pt, width: 100%, breakable: false,
  text(fill: ctp.colors.text.rgb, it),
)

// ------------------- front matter -------------------

#page[#include "chapters/0-Cover.typ"]

#page[#include "chapters/0b-Abstract-ToC.typ"]

// ------------------- main content -------------------
#set page(numbering: "1")
#counter(page).update(1)
#counter(heading).update(0)
#show link: set text(fill: blue)

#set figure(placement: auto)
#include "chapters/1-Introduction.typ"
#include "chapters/2-Content.typ"
#include "chapters/3-Conclusion.typ"

// ------------------- bibliography -------------------

#page[#bibliography("bibliography.bib", style:"ieee")]
#set page(numbering:none)
//#include "chapters/4-Appendix.typ"
