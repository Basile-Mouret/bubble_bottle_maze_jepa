#import "common.typ": *

// Entrées : observation (labyrinthe) + angles d'inclinaison
#let input-module() = {
  module((0.0, yA - 1.1), (2.9, yA + 1.1), blue, [Observation])
  for k in (2, 1, 0) { maze((1.0 - k * 0.13, yA - 0.555 + k * 0.13)) }
  content((2.4, yA - 0.6), text(size: 11pt, $o_t$))

  module((0.0, yB - 1.1), (2.9, yB + 1.1), blue, [Tilt])
  content((1.45, yB), text(size: 13pt, $(theta, phi)$))
}
#let input-fig = canvas(input-module())

#show: standalone
#input-fig
