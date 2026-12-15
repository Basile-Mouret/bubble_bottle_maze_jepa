# model architectures. Checkpoints are checked against this file (load_checkpoint in model.py),
# so only put code here that changes what a model computes

import torch
import torch.nn as nn


class Encoder(nn.Module):
    def __init__(self, Latent_dim=32, Action_dim=2, Tilt_dim=2):
        super(Encoder, self).__init__()
        self.Latent_dim = Latent_dim
        self.cnn = nn.Sequential(
            # (b,3,130,130) -> (b,12,64,64)
            nn.Conv2d(
                in_channels=3, out_channels=12, kernel_size=4, stride=2, padding=0
            ),
            nn.ReLU(True),
            nn.GroupNorm(4, 12),
            # (b,12,64,64) -> (b,16,32,32)
            nn.Conv2d(12, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(True),
            nn.GroupNorm(4, 16),
            # (b,16,32,32) -> (b,32,16,16)
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(True),
            nn.GroupNorm(4, 32),
            # (b,16,16,16) -> (b,32,8,8)
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(True),
            nn.GroupNorm(4, 64),
            # (b,64,8,8) -> (b,128,4,4)
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(True),
            nn.GroupNorm(4, 128),
            # (b,128,4,4) -> (b,256,2,2)
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.ReLU(True),
            nn.GroupNorm(4, 256),
            # (b,256,2,2) -> (b,1024) -> (b,Latent_dim)
            nn.Flatten(),
        )
        self.embed_own_state = nn.Sequential(
            nn.Linear(Tilt_dim, 32), nn.ReLU(True), nn.Linear(32, 32)
        )
        self.head = nn.Sequential(
            nn.Linear(256 * 2 * 2 + 32, 256),
            nn.ReLU(True),
            nn.Linear(256, self.Latent_dim),
        )
        Action_embed_dim = 16
        self.embed_action = nn.Sequential(
            nn.Linear(Action_dim, 16), nn.ReLU(True), nn.Linear(16, Action_embed_dim)
        )
        self.predictor = nn.Sequential(
            nn.Linear(Latent_dim + Action_embed_dim, 128),
            nn.ReLU(True),
            nn.Linear(128, 128),
            nn.ReLU(True),
            nn.Linear(128, 64),
            nn.ReLU(True),
            nn.Linear(64, Latent_dim),
        )

    def encode(self, image, tilt):
        z_img = self.cnn(image)
        z_state = self.embed_own_state(tilt)

        return self.head(torch.cat((z_img, z_state), dim=1))

    def step(self, z, action):
        # one prediction step: z (..., Latent_dim), action (..., Action_dim)
        z_a = self.embed_action(action)  # embedding of the action
        return z + self.predictor(torch.cat((z, z_a), dim=-1))

    def steps_hold(self, z, action, k):
        # unroll k steps while keeping the same actions
        for _ in range(k):
            z = self.step(z, action)
        return z

    def forward(self, image, tilt, action, target_image, target_tilt):
        z = self.encode(image, tilt)  # embedding of the state
        z_pred = self.step(z, action)
        z_target = self.encode(
            target_image, target_tilt
        )  # embedding of the target state
        return z, z_pred, z_target

    def rollout(self, frames, tilts, actions):
        B, H = actions.shape[:2]
        stacks = frames.unfold(1, 3, 1).movedim(-1, 2)  # (B, H+1, 3, 130, 130)
        z = self.encode(stacks.flatten(0, 1), tilts.flatten(0, 1)).view(B, H + 1, -1)
        p, preds = z[:, 0], []
        for h in range(H):  # feed each prediction back in
            p = self.step(p, actions[:, h])
            preds.append(p)
        return z[:, 0], torch.stack(preds, dim=1), z[:, 1:]

    def rollout_runs(self, frames, tilts, actions, H=8):
        # frames (R, 51, 130, 130), tilts (R, 51, 2), actions (R, 50, 2): R whole runs
        R = frames.shape[0]
        stacks = frames.unfold(1, 3, 1).movedim(
            -1, 2
        )  # (R, 49, 3, 130, 130), stack s ends at frame s+2
        T = stacks.shape[1]
        z = self.encode(stacks.flatten(0, 1), tilts[:, 2:].flatten(0, 1)).view(R, T, -1)
        a = actions[:, 2:]  # the action taken at each stack's frame
        W = T - H  # 41 starting points per run
        p, preds = z[:, :W], []
        for h in range(H):  # all 41 rollouts of all runs at once
            p = self.step(p, a[:, h : h + W])
            preds.append(p)
        targets = torch.stack([z[:, h + 1 : h + 1 + W] for h in range(H)], dim=2)
        return (
            z[:, :W],
            torch.stack(preds, dim=2),
            targets,
        )  # (R, 41, d), (R, 41, 8, d), (R, 41, 8, d)


# small siamese critic in order to estimate if two latents are far or neighbors
# trained on frozen wm
class Critic(nn.Module):
    def __init__(self):
        super(Critic, self).__init__()
        self.phi = nn.Sequential(
            nn.Linear(32, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 64),
        )

    def dist(self, za, zb):
        return (self.phi(za) - self.phi(zb)).pow(2).sum(-1).add(1e-6).sqrt()


class Decoder(nn.Module):
    def __init__(self, Latent_dim=32, Action_dim=2, Tilt_dim=2):
        super(Decoder, self).__init__()
        self.Latent_dim = Latent_dim
        self.cnn = nn.Sequential(
            # (b,32) -> (b,1024) -> (b,256,2,2)
            nn.Linear(Latent_dim, 256 * 2 * 2),
            nn.ReLU(True),
            nn.Unflatten(1, (256, 2, 2)),
            # (b,256,2,2) -> (b,128,4,4)
            nn.ConvTranspose2d(
                256, 128, kernel_size=3, stride=2, padding=1, output_padding=1
            ),
            nn.ReLU(True),
            nn.GroupNorm(4, 128),
            # (b,128,4,4) -> (b,64,8,8)
            nn.ConvTranspose2d(
                128, 64, kernel_size=3, stride=2, padding=1, output_padding=1
            ),
            nn.ReLU(True),
            nn.GroupNorm(4, 64),
            # (b,64,8,8) -> (b,32,16,16)
            nn.ConvTranspose2d(
                64, 32, kernel_size=3, stride=2, padding=1, output_padding=1
            ),
            nn.ReLU(True),
            nn.GroupNorm(4, 32),
            # (b,32,16,16) -> (b,16,32,32)
            nn.ConvTranspose2d(
                32, 16, kernel_size=3, stride=2, padding=1, output_padding=1
            ),
            nn.ReLU(True),
            nn.GroupNorm(4, 16),
            # (b,16,32,32) -> (b,12,64,64)
            nn.ConvTranspose2d(
                16, 12, kernel_size=3, stride=2, padding=1, output_padding=1
            ),
            nn.ReLU(True),
            nn.GroupNorm(4, 12),
            # (b,12,64,64) -> (b,1,130,130), no activation: BCEWithLogitsLoss applies the sigmoid
            nn.ConvTranspose2d(12, 1, kernel_size=4, stride=2, padding=0),
        )

    def forward(self, embeddings):
        return self.cnn(embeddings)[:, 0]
