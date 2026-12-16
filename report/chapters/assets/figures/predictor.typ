#import "common.typ": *

// Predictor : embedding de l'action (petit MLP) + MLP résiduel
#let predictor-module() = {
  module((15.2, 0.75), (19.8, 4.7), teal, [Predictor Module])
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
  // embedding de l'action : entre par la droite, rejoint l'entrée du MLP
  sub-block((17.3, 3.15), (19.4, 4.5), teal, caption: [Action MLP])
  mlp((18.35, 3.98), (2, 3, 3), teal, gap: -0.6, spacing: 0.3, r: 0.11)
  arrow(teal, (17.3, 3.98), (15.65, 3.98), (15.65, 2.15), (x0 - 0.15, 2.15))
}

// Figure seule, plus détaillée : latent + action -> predictor -> latent prédit
#let predictor-fig = canvas({
  let yz = 0.4      // voie latent
  let ya = -1.5     // voie action
  module((1.9, -2.6), (9.3, 2.0), teal, none)
  latent((0, yz), $hat(z)_t$, name: [Latent state])

  // action : arrive de l'extérieur, sans source
  arrow(pink, (0.35, ya), (2.4, ya))
  content((0.05, ya), text(size: 13pt, fill: pink.darken(25%), $a_t$))
  sub-block((2.4, ya - 0.85), (4.5, ya + 0.85), teal, caption: [Action MLP])
  mlp((3.45, ya + 0.2), (2, 3, 3), teal, gap: 0.6, spacing: 0.32, r: 0.11)

  // MLP principal
  sub-block((5.3, -1.15), (7.8, 1.15), teal, caption: [MLP])
  mlp((6.55, 0.2), (3, 4, 4, 3), teal, gap: 0.6, spacing: 0.32, r: 0.11)
  arrow(teal, (4.5, ya), (4.9, ya), (4.9, -0.35), (5.3, -0.35))
  arrow(green, (0.21, yz), (5.3, yz))

  // connexion résiduelle : z + f(z, a)
  let plus = (8.5, 0)
  circle((2.6, yz), radius: 0.055, fill: green, stroke: none)
  arrow(green, (2.6, yz), (2.6, 1.6), (8.5, 1.6), (8.5, 0.2))
  arrow(teal, (7.8, 0), (8.3, 0))
  circle(plus, radius: 0.2, fill: white, stroke: ARROW-W + teal)
  content(plus, text(size: 9pt, fill: teal.darken(30%), $+$))

  // sortie
  arrow(teal, (8.7, 0), (10.94, 0))
  latent((11.15, 0), $hat(z)_(t+1)$, name: [Predicted latent])

  // réinjection : la prédiction devient l'entrée du pas suivant
  circle((9.8, 0), radius: 0.055, fill: teal, stroke: none)
  // pointe tracée à part, en trait plein : sinon son contour est pointillé aussi
  line((9.8, 0), (9.8, 2.5), (1.2, 2.5), (1.2, yz + 0.4),
    stroke: (paint: teal, thickness: ARROW-W, dash: "dashed", join: "round"))
  arrow(teal, (1.2, yz + 0.4), (1.2, yz + 0.03))
  arrow-label((5.5, 2.75), [fed back as the next input], teal)
})

#show: standalone
#predictor-fig
