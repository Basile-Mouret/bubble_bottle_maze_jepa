
#align(center)[#heading(numbering: none, outlined : false)[Abstract]]
This course project report goes over our experimentation with JEPA architecture.
We build a basic model in PyTorch that can solve a marble maze by only tilting the board.
The model starts by encoding the three latest top down view frames of the board with its current tilt into the world models latent space.
We then use a small neural network that learned to predict future embeddings using the VICReg loss.
These predictions are then used by model predictive control to reach a goal state.
The initial cost function that used the world models embedding distance didn't represent the maze distance well and our model only finished 13.8% of the runs.
We replaced it by a siamese network that could represent maze distances much better, which got us to 82.5% of completed runs.
Using regressor probes we have also observed that our world models learned position and tilt, but that the marble speed was hard to capture.
We only trained our model on a single fixed maze layout.



#align(center+horizon)[#outline(
title: "Table of Contents",
depth: 2,
)
]


