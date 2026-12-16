#import "common.typ": *

// Sortie : actions
#let actions-module() = {
  module((25.6, -0.65), (28.0, 0.65), pink, [Actions])
  content((26.8, 0), text(size: 13pt, fill: pink.darken(25%), $a_t$))
}
#let actions-fig = canvas(actions-module())

#show: standalone
#actions-fig
