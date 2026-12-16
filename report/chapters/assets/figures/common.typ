// Styles, palette et briques communes à tous les modules
#import "@preview/cetz:0.4.2": canvas, draw
#import draw: content, line, rect, circle, bezier

#let FONT = ("Arial", "Helvetica", "Liberation Sans")

// Mise en page autonome (fond transparent) pour compiler un module seul
#let standalone(body) = {
  set page(width: auto, height: auto, margin: 6pt, fill: none)
  set text(font: FONT, size: 9pt)
  body
}

// ============================================================ Palette
#let blue   = rgb("#2f6690")   // entrées
#let purple = rgb("#7b5ec6")   // perception
#let green  = rgb("#3f8a3f")   // espace latent
#let orange = rgb("#dba12a")   // critic
#let teal   = rgb("#17a398")   // predictor
#let coral  = rgb("#f2705e")   // actor
#let pink   = rgb("#e0529a")   // actions
#let edge-c = rgb("#b8b8b8")

#let soft(c) = c.transparentize(86%)

// ============================================================ Layout global
#let yA = 1.75     // voie image
#let yB = -1.75    // voie tilt

// ============================================================ Flèches (un seul style)
#let ARROW-W = 1.1pt
#let arrow(c, ..pts) = line(
  ..pts,
  stroke: (paint: c, thickness: ARROW-W, join: "round"),
  mark: (end: "stealth", fill: c, scale: 0.75),
)
#let wire(c, ..pts) = line(..pts, stroke: (paint: c, thickness: ARROW-W, join: "round"))
#let arrow-label(pos, body, c) = content(pos, text(size: 8pt, fill: c.darken(30%), body))

// ============================================================ Boîtes
// Module : fond translucide, contour net, coins ronds, nom SOUS la boîte (none : pas de nom)
#let module(a, b, c, title) = {
  rect(a, b, fill: soft(c), stroke: 1.3pt + c, radius: 0.28)
  if title != none {
    content(((a.at(0) + b.at(0)) / 2, a.at(1) - 0.36),
      text(fill: c.darken(15%), weight: "bold", size: 10.5pt, title))
  }
}

// Légende interne en haut d'un module
#let inner-title(pos, body, c) = content(pos, text(fill: c.darken(25%), weight: "bold", size: 9pt, body))

// Sous-bloc blanc
#let sub-block(a, b, c, caption: none) = {
  rect(a, b, fill: white, stroke: 0.8pt + c, radius: 0.18)
  if caption != none {
    content(((a.at(0) + b.at(0)) / 2, a.at(1) + 0.27), text(fill: c.darken(25%), size: 8.5pt, caption))
  }
}

// Embedding : vecteur colonne de n cases
#let feat(center, c, n: 4, s: 0.28) = {
  let (cx, cy) = center
  for i in range(n) {
    let y = cy + (i - n / 2) * s
    rect((cx - s / 2, y), (cx + s / 2, y + s), fill: c.lighten(72%), stroke: 0.7pt + c)
  }
}

// Latent : vecteur vert, symbole au-dessus, nom en dessous
#let latent(center, label, name: none) = {
  let (x, y) = center
  feat(center, green, s: 0.34)
  content((x, y + 1.0), text(fill: green.darken(15%), size: 11pt, label))
  if name != none {
    content((x, y - 0.98), text(fill: green.darken(15%), weight: "bold", size: 10.5pt, name))
  }
}

// Dessine un module (coordonnées globales) décalé de (dx, dy)
#let shifted(dx, dy, body) = draw.group({
  draw.translate((dx, dy))
  body
})

// ============================================================ Réseaux
#let mlp-pt(center, layers, l, i, gap, spacing) = {
  let (cx, cy) = center
  let n = layers.at(l)
  (cx + (l - (layers.len() - 1) / 2) * gap, cy - (i - (n - 1) / 2) * spacing)
}

// MLP classique horizontal
#let mlp(center, layers, c, gap: 0.7, spacing: 0.36, r: 0.13) = {
  for l in range(layers.len() - 1) {
    for i in range(layers.at(l)) {
      for j in range(layers.at(l + 1)) {
        line(mlp-pt(center, layers, l, i, gap, spacing), mlp-pt(center, layers, l + 1, j, gap, spacing),
          stroke: 0.4pt + edge-c)
      }
    }
  }
  for l in range(layers.len()) {
    for i in range(layers.at(l)) {
      circle(mlp-pt(center, layers, l, i, gap, spacing), radius: r,
        fill: if l == 0 { c.lighten(35%) } else { white }, stroke: 0.7pt + c)
    }
  }
}

// CNN : pile de feature maps en perspective
#let cnn(origin, c, n: 4, h0: 1.25, dh: 0.17, step: 0.3, depth: (0.48, 0.3), t: 0.09) = {
  let (x0, y0) = origin
  let (ox, oy) = depth
  let s = 0.7pt + c
  for k in range(n) {
    let h = h0 - k * dh
    let x = x0 + k * step
    let y = y0 + k * dh / 2
    line((x + t, y), (x + t + ox, y + oy), (x + t + ox, y + h + oy), (x + t, y + h),
      close: true, fill: c.lighten(78%), stroke: s)
    line((x, y + h), (x + t, y + h), (x + t + ox, y + h + oy), (x + ox, y + h + oy),
      close: true, fill: c.lighten(90%), stroke: s)
    rect((x, y), (x + t, y + h), fill: c.lighten(45%), stroke: s)
  }
}

// Vignette de labyrinthe
#let maze(origin, s: 0.85) = {
  let (x, y) = origin
  let p(a, b) = (x + a * s, y + b * s)
  let wall = rgb("#9a7b5c")
  rect(p(0, 0), p(1, 1), fill: rgb("#f7e4c9"), stroke: 0.7pt + wall, radius: 0.05)
  let segs = (
    ((0.2, 0.2), (0.2, 0.6)), ((0.2, 0.8), (0.6, 0.8)), ((0.4, 0.4), (0.8, 0.4)),
    ((0.4, 0.2), (0.4, 0.6)), ((0.6, 0.6), (0.6, 0.95)), ((0.8, 0.15), (0.8, 0.6)),
    ((0.0, 0.4), (0.2, 0.4)), ((0.6, 0.2), (0.95, 0.2)), ((0.8, 0.8), (1.0, 0.8)),
  )
  for (a, b) in segs { line(p(..a), p(..b), stroke: 0.7pt + wall) }
  circle(p(0.88, 0.9), radius: 0.055 * s, fill: rgb("#c0392b"), stroke: none)
  circle(p(0.1, 0.1), radius: 0.055 * s, fill: rgb("#7cb342"), stroke: none)
}
