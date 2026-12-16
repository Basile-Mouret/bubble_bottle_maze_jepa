#import "common.typ": *

// Espace latent z_state
#let latent-module() = {
  feat((13.3, 0), green, s: 0.34)
  content((13.3, 0.9), text(fill: green.darken(15%), size: 11pt, $z_"state"$))
  content((13.3, -0.88), text(fill: green.darken(15%), weight: "bold", size: 10.5pt)[Latent state])
}
#let latent-fig = canvas(latent-module())

#show: standalone
#latent-fig
