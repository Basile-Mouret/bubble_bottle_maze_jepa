#import "common.typ": *
#import "predictor.typ": predictor-module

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

// Figure seule : boucle MPC (predictor -> coût -> CEM -> predictor)
#let actor-fig = canvas({
  latent((0, 0), $z_t$, name: [Latent state])
  shifted(-13.5, -1.85, predictor-module())
  module((7.8, -0.8), (9.6, 0.8), orange, [Cost Module])
  content((8.7, 0), text(size: 11pt, fill: orange.darken(35%), $C(hat(z), z_"goal")$))
  shifted(-10.2, 0, actor-module())

  arrow(green, (0.21, 0), (1.7, 0))
  arrow(teal, (6.3, 0), (7.8, 0))
  arrow-label((7.05, 0.28), $hat(z)_(t+H)$, teal)
  arrow(orange, (9.6, 0), (11.0, 0))
  arrow-label((10.3, 0.25), [cost], orange)
  // objectif
  arrow(green, (8.7, 1.75), (8.7, 0.8))
  content((8.7, 2.0), text(size: 11pt, fill: green.darken(15%), $z_"goal"$))
  // plans candidats, réinjectés à chaque itération de CEM
  arrow(coral, (12.8, 2.4), (12.8, 3.0), (6.9, 3.0), (6.9, 2.13), (5.9, 2.13))
  arrow-label((9.85, 3.25), [candidate action sequences $a_(t:t+H)$], coral)
  // première action du meilleur plan
  arrow(coral, (14.6, 0), (15.6, 0))
  content((15.95, 0), text(size: 13pt, fill: pink.darken(25%), $a_t$))
})

#show: standalone
#actor-fig
