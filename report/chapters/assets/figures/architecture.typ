#import "common.typ": *
#import "input.typ": input-module
#import "perception.typ": perception-module
#import "latent.typ": latent-module
#import "predictor.typ": predictor-module
#import "critic.typ": critic-module, critic-d
#import "actor.typ": actor-module
#import "actions.typ": actions-module

// Figure complète : modules + flèches entre modules
#let architecture-fig = canvas({
  input-module()
  perception-module()
  latent-module()
  predictor-module()
  critic-module()
  actor-module()
  actions-module()

  // Entrées -> perception
  arrow(blue, (2.9, yA), (4.4, yA))
  arrow(blue, (2.9, yB), (4.4, yB))
  // Perception -> latent
  arrow(purple, (11.55, 0), (12.75, 0))
  // Latent -> predictor / critic
  wire(green, (13.85, 0), (14.5, 0))
  circle((14.5, 0), radius: 0.055, fill: green, stroke: none)
  arrow(green, (14.5, 0), (14.5, yA), (15.2, yA))
  arrow(green, (14.5, 0), (14.5, yB), (15.2, yB))
  // Predictor / critic -> actor
  arrow(teal, (19.8, yA), (21.2, yA))
  arrow-label((20.5, yA + 0.25), $hat(z)_(t+k)$, teal)
  arrow(orange, (critic-d.at(0) + 0.28, yB), (21.2, yB))
  arrow-label((20.5, yB + 0.25), [cost], orange)
  // Actor -> predictor (actions candidates)
  arrow(coral, (23.0, 2.4), (23.0, 3.0), (19.8, 3.0))
  arrow-label((21.4, 3.25), $a_(t:t+H)$, coral)
  // Actor -> actions
  arrow(coral, (24.8, 0), (25.6, 0))
})

#show: standalone
#architecture-fig
