#import "common.typ": *
#import "input.typ": input-module

// Perception : CNN (image) + MLP (tilt) -> fusion MLP
#let perception-module(title: [Perception Module]) = {
  module((3.9, -3.35), (12.0, 3.35), purple, title)

  sub-block((4.4, yA - 1.1), (7.0, yA + 1.1), purple, caption: [CNN])
  cnn((4.97, yA - 0.6), purple)

  sub-block((4.4, yB - 1.1), (7.0, yB + 1.1), purple, caption: [MLP])
  mlp((5.7, yB + 0.2), (2, 3, 3), purple, gap: 0.65)

  feat((8.1, yA), purple)
  content((8.1, yA + 0.78), text(size: 8pt, fill: purple.darken(20%), $z_"img"$))
  feat((8.1, yB), purple)
  content((8.1, yB + 0.78), text(size: 8pt, fill: purple.darken(20%), $z_"tilt"$))

  sub-block((9.3, -1.25), (11.55, 1.25), purple, caption: [Fusion MLP])
  mlp((10.425, 0.2), (3, 4, 3), purple, gap: 0.62, spacing: 0.3, r: 0.11)

  arrow(purple, (7.0, yA), (7.92, yA))
  arrow(purple, (7.0, yB), (7.92, yB))
  arrow(purple, (8.28, yA), (8.9, yA), (8.9, 0.45), (9.3, 0.45))
  arrow(purple, (8.28, yB), (8.9, yB), (8.9, -0.45), (9.3, -0.45))
}

// Figure seule : entrées -> perception -> latent
#let perception-fig = canvas({
  input-module()
  perception-module(title: none)
  latent((13.3, 0), $z_t$, name: [Latent state])
  arrow(blue, (2.9, yA), (4.4, yA))
  arrow(blue, (2.9, yB), (4.4, yB))
  arrow(purple, (11.55, 0), (13.09, 0))
})

#show: standalone
#perception-fig
