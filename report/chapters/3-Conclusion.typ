= Conclusion

recap of the model we built and all the blocks we have used (MLP, CNN, RNN, ResNet, Siamese, MPC CEM, Ridge reg, kNN)
we even did some classical path searching (Breadth first search) and created a very basic physics simulation.
discovered a new way of thinking, that is quite different from the generative models that currently dominate the DL world.

There are a lot of different parts of the model we would have liked to test out more extensively.
Mainly swapping out the VICReg loss and see how this affect the latent space.
A currently open hypothesis is the Platonic representation Hypothesis, stating that representations from different architectures, and even different modalities, converge toward a shared model of reality as models scale.
Another would have been to use the attention mechanism, for example this could have maybe increased the learning of the speed.
We also would have liked to use something else than our current critic, for example by using hierarchy planners that predict at different timescales.
This would have enabled us to have subgoalds, which our distance on the embedding could judge as it works on short distances. 


// present lacunes : pas généralisé à n'importe quel maze, physique assez simple, pas de piege (trous).
// - learned on a single maze, would be interresting to make it learn on more and see if it groks (generalizes the maze layout so it can "understand" it)
// - no hierarchy which could replace critic (as critic wouldn't work for general unseen mazes)
