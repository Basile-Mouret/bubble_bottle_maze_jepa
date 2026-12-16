#import "common.typ": *

// Actor : MPC représenté par un éventail de trajectoires
#let actor-module() = {
  module((21.2, -2.4), (24.8, 2.4), coral, [Actor Module])
  inner-title((23.0, 2.02), [MPC], coral)

  let o = (21.75, -0.1)
  let xe = 24.3
  let ends = (-1.35, -0.9, -0.45, 0.0, 0.45, 0.9, 1.35)
  let best = 4
  // horizon
  line((xe, -1.7), (xe, 1.5), stroke: (paint: coral.lighten(30%), thickness: 0.6pt, dash: "dashed"))
  content((xe, -1.92), text(size: 7pt, fill: coral.darken(25%), $t+H$))
  // trajectoires candidates
  for (k, dy) in ends.enumerate() {
    if k != best {
      let e = (xe, o.at(1) + dy)
      bezier(o, e, (22.6, o.at(1)), (23.4, o.at(1) + dy),
        stroke: 0.9pt + coral.lighten(45%))
      circle(e, radius: 0.06, fill: coral.lighten(45%), stroke: none)
    }
  }
  // trajectoire retenue
  let eb = (xe, o.at(1) + ends.at(best))
  bezier(o, eb, (22.6, o.at(1)), (23.4, eb.at(1)),
    stroke: (paint: coral.darken(10%), thickness: 1.8pt, cap: "round"))
  circle(eb, radius: 0.09, fill: coral.darken(10%), stroke: none)
  circle(o, radius: 0.11, fill: white, stroke: 1.2pt + coral.darken(15%))
  content((o.at(0), o.at(1) - 0.32), text(size: 7pt, fill: coral.darken(25%), $z_t$))
}
#let actor-fig = canvas(actor-module())

#show: standalone
#actor-fig
