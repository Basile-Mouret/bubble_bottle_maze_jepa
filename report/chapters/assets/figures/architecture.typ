#import "common.typ": *
#import "input.typ": input-module
#import "perception.typ": perception-module
#import "latent.typ": latent-module
#import "predictor.typ": predictor-module
#import "critic.typ": critic-module, critic-d
#import "actor.typ": actor-module
#import "actions.typ": actions-module

// Figure complète : modules + flèches entre modules
#let dp = 0.6   // predictor remonté, pour laisser passer la flèche vers le critic
#let architecture-fig = canvas({
  input-module()
  perception-module()
  latent-module()
  shifted(0, dp, predictor-module())
  critic-module()
  actor-module()
  actions-module()

  // Entrées -> perception
  arrow(blue, (2.9, yA), (4.4, yA))
  arrow(blue, (2.9, yB), (4.4, yB))
  // Perception -> latent
  arrow(purple, (11.55, 0), (13.09, 0))
  // Latent -> predictor
  arrow(green, (13.51, 0), (14.5, 0), (14.5, yA + dp), (15.2, yA + dp))
  // Predictor -> critic : le latent prédit est comparé à l'objectif
  let (y1, y2) = (yB + 0.72, yB - 0.72)   // les deux branches du réseau siamois
  arrow(teal, (19.8, yA + dp), (20.3, yA + dp), (20.3, 0.4), (14.8, 0.4), (14.8, y1), (16.42, y1))
  arrow-label((20.75, 1.4), $hat(z)_(t+H)$, teal)
  feat((13.3, y2), green)
  content((13.3, y2 - 0.8), text(fill: green.darken(15%), size: 11pt, $z_"goal"$))
  arrow(green, (13.48, y2), (16.42, y2))
  // Critic -> actor
  arrow(orange, (critic-d.at(0) + 0.28, yB), (21.2, yB))
  arrow-label((20.5, yB + 0.25), [cost], orange)
  // Actor -> predictor (actions candidates)
  arrow(coral, (23.0, 2.4), (23.0, 3.98 + dp), (19.4, 3.98 + dp))
  arrow-label((21.4, 4.23 + dp), $a_(t:t+H)$, coral)
  // Actor -> actions
  arrow(coral, (24.8, 0), (25.6, 0))
})

#show: standalone
#architecture-fig
