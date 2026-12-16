#import "common.typ": *

// Espace latent z_t
#let latent-module() = {
  latent((13.3, 0), $z_t$, name: [Latent state])
}
#let latent-fig = canvas(latent-module())

#show: standalone
#latent-fig
