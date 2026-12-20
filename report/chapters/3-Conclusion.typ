= Conclusion

During this project we assembled a basic JEPA model to make a marble move in a maze, using only the tilt and the top down view of the board.
We reused many machine learning and deep learning methods seen during this semester like regression, MLPs and CNNs, as well as some classical algorithms in control (MPC) and path searching (BFS).
We also build a basic physics simulation for our task.

We learned that the embedding distance wasn't a good enough cost for our initial architecture.
Using a Siamese network helped the control algorithm by providing a better cost for our specific task.
This made our model reach the goal 82.5% of the runs, against 13.8% of the runs before.

There are architecture choices we would have liked to investigate out more extensively. First, swapping the VICReg loss for another regularizer like the more recent SIGReg loss and observe how it affects the latent space. Secondly it would have been interesting to use attention, for example by swapping the CNN with a ViT (Vision Transformer). We could have also tested hierarchical planning which could have removed the use for the specialized critic.
Finally training on multiple mazes would have shown if the model can learn to read the layout of the maze instead of learning a single one.

All in all, this project made us discover a new deep learning paradigm, which differs a lot from the generative models that currently dominate the field.


#heading(numbering: none)[Use of AI],

We used Claude Opus 5.5 (Anthropic) throughout this project.
We used both Claude Code and Claude Web mainly for discussions about the project, for debugging and code review.
Some parts of the code are also generated, like the dataset class used for the rollouts and some plots and figures.
Finally it reviewed this report and checked for syntax errors.
