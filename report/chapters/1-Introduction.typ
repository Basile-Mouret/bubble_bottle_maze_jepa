= Introduction

In his 2022 position paper "A path towards Autonomous Machine Intelligence" @lecun_path_nodate, Yann LeCun expresses his vision for the future of machine learning. The main goal being to build architectures that learn more like humans and animals do, in their own mind. Thus, this would mean abandoning generative models like LLMs and reducing the use of reinforcement learning during training. His proposal is the Joint-Embedding-Predictive-Architecture (JEPA), a self-supervised model that doesn't try to predict in input space. This kind of architecture has seen a lot of traction these last years, especially in robotics. Meta's model V-JEPA 2 @assran_v-jepa_2025 and its improvement (V-JEPA 2 AC, V-JEPA 2.1 @mur-labadia_v-jepa_2026) showed that this architecture can scale and reach SOTA in physical understanding and robotics tasks.

#figure(
  image("assets/lecun_architecture.jpg", width: 80%),
  caption: [System architecture for autonomous intelligence. Reproduced from LeCun @lecun_path_nodate[Fig.~2].],
  placement:none,
) <fig:lecun-architecture>
//TODO generate this image instead of using lecun's, + add some description like in introduction to Latent Variable Energy-Based Models: A Path Towards Autonomous Machine Intelligence Anna Dawid1,2 and Yann LeCun3,4⋆

The system presented by LeCun doesn't include any generative part, it only interact with the world through its perception and action modules. 

Our goal in this report is to build our own JEPA model using the tools learned during this course.
These kind of architectures are especially nice for us as they are quite small compared to other state of the art methods, so we can use our own machines for training.

