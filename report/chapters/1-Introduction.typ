= Introduction

In his 2022 position paper "A path towards Autonomous Machine Intelligence" @lecun_path_nodate, Yann LeCun expresses his vision for the future of machine learning. The main goal being to envision architectures that learn more like humans and animals do.

Position:
abandon generative models (reason in embedding space instead of input space: text or images) instead use joint embedding and reason in the latent space
Use energy based models
Don't use RL as the main learning tool, but let it be the cherry on top. Instead use Self supervised learning.

#figure(
  image("assets/lecun_architecture.jpg", width: 80%),
  caption: [System architecture for autonomous intelligence. Reproduced from LeCun @lecun_path_nodate[Fig.~2].],
) <fig:lecun-architecture>

// add schematic from his paper, and present the different parts of LeCun's system architecture for autonomous intelligence

Our goal in this report is to build our own JEPA model using the tools learned during this course.
These kind of architecture are especially nice for us as they are quite small compared to other state of the art methods, so we can use our own machines.

