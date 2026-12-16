#import "common.typ": *

// Predictor : MLP résiduel
#let predictor-module() = {
  module((15.2, 0.75), (19.8, 3.35), teal, [Predictor Module])
  let pc = (17.5, 1.85)
  let pl = (3, 4, 4, 3)
  mlp(pc, pl, teal, gap: 0.75, spacing: 0.3)
  // connexion résiduelle
  let (x0, _) = mlp-pt(pc, pl, 0, 0, 0.75, 0.3)
  let (x3, _) = mlp-pt(pc, pl, 3, 0, 0.75, 0.3)
  let ys = pc.at(1) + 0.9
  wire(teal, (x0, pc.at(1) + 0.45), (x0, ys), (17.33, ys))
  circle((17.5, ys), radius: 0.17, fill: white, stroke: ARROW-W + teal)
  content((17.5, ys), text(size: 8pt, fill: teal.darken(30%), $+$))
  arrow(teal, (17.67, ys), (x3, ys), (x3, pc.at(1) + 0.45))
  content((17.5, 1.02), text(size: 8.5pt, fill: teal.darken(30%))[Residual MLP])
}
#let predictor-fig = canvas(predictor-module())

#show: standalone
#predictor-fig
