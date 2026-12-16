#import "common.typ": *

// Critic : réseau siamois
#let critic-d = (19.15, yB)   // nœud de distance (sortie)
#let critic-module() = {
  module((15.2, -3.35), (19.8, 0.0), orange, [Critic Module])
  inner-title((17.5, -0.32), [Siamese network], orange)
  let yc = yB
  let tl = (3, 3, 2)
  let t1 = (17.35, yc + 0.72)
  let t2 = (17.35, yc - 0.72)
  let d = critic-d
  for t in (t1, t2) {
    for i in range(2) { line(mlp-pt(t, tl, 2, i, 0.75, 0.3), d, stroke: 0.4pt + edge-c) }
  }
  mlp(t1, tl, orange, gap: 0.75, spacing: 0.3)
  mlp(t2, tl, orange, gap: 0.75, spacing: 0.3)
  line((17.35, yc + 0.37), (17.35, yc - 0.37),
    stroke: (paint: orange, thickness: 0.8pt, dash: "dashed"),
    mark: (start: "stealth", end: "stealth", fill: orange, scale: 0.55))
  content((17.2, yc), anchor: "east",
    align(right, text(size: 7pt, style: "italic", fill: orange.darken(30%))[shared\ weights]))
  circle(d, radius: 0.28, fill: white, stroke: 0.9pt + orange)
  content(d, text(size: 9pt, $d$))
}
#let critic-fig = canvas(critic-module())

#show: standalone
#critic-fig
