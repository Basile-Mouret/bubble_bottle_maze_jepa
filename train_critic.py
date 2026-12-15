from torch.utils.data import TensorDataset, DataLoader, Dataset
from networks import *
import numpy as np
from model import *

# 1 définir loss


def contrastive_loss(y, D, m, lam):
    # y is the label (0 = similar, 1 is dissimilar)
    # D = ||z2-z1|| the distance between the two feature vectors of the inputs
    # m is the minimum distance between two dissimilar pairs
    # at most 1, instead of 0
    attract = (D - 1).clamp(min=0) ** 2  # at most 1, instead of 0
    repel = (m - D).clamp(min=0) ** 2  # margin = 100 instead of 1 or 2
    loss = ((1 - y) * lam * attract + y * repel).mean()
    return loss


def make_pairs(Z, n=10000):
    # creates pair (either similar or dissimilar)
    R, T, _ = Z.shape
    half = n // 2

    # similar: same run, next frame
    e = torch.randint(0, R, (half,), device=Z.device)
    s = torch.randint(0, T - 1, (half,), device=Z.device)
    za_sim, zb_sim = Z[e, s], Z[e, s + 1]

    # dissimilar: two random latents, any run, any frame
    e = torch.randint(0, R, (2, half), device=Z.device)
    s = torch.randint(0, T, (2, half), device=Z.device)
    za_rnd, zb_rnd = Z[e[0], s[0]], Z[e[1], s[1]]

    za = torch.cat((za_sim, za_rnd))  # (n, 32)
    zb = torch.cat((zb_sim, zb_rnd))  # (n, 32)
    y = torch.cat((torch.zeros(half), torch.ones(half))).to(Z.device)  # (n,)
    return za, zb, y


def train_critic(Z, critic, num_epochs=100):
    # dataset : (za, zb, y)

    loss_fn = contrastive_loss
    learning_rate = 0.001
    optimizer = torch.optim.Adam(critic.parameters(), lr=learning_rate)

    losses = []
    for epoch in range(num_epochs):
        critic.train(True)
        za, zb, y = make_pairs(Z)
        D = critic.dist(za, zb)
        loss = loss_fn(y, D, 100, lam=1000)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        loss = loss.item()
        losses.append(loss)
        if epoch % 500 == 0 or epoch == num_epochs - 1:
            d_sim, d_rnd = D[y == 0].detach(), D[y == 1].detach()
            print(
                f"step {epoch}, loss={loss:.1f} | "
                f"consecutive: mean {d_sim.mean():.2f}, max {d_sim.max():.2f} | "
                f"random: mean {d_rnd.mean():.1f}, std {d_rnd.std():.1f}, "
                f"min {d_rnd.min():.1f}, max {d_rnd.max():.1f}"
            )

    return critic, losses


def main():
    commit = git_commit()

    train = np.load("data/data.npz")
    images, states, actions = train["images"], train["states"], train["actions"]
    test = np.load("data/test.npz")

    encoder = Encoder(Latent_dim=32, Action_dim=2, Tilt_dim=2)
    load_checkpoint(encoder, "models/model_embed_action_bigger_pred.pt")
    encoder.to(device)
    encoder.eval()

    # encode the train data
    tilts = states[..., 3:5] / 0.1
    Z = []
    with torch.no_grad():
        for e in range(len(images)):
            f = (
                torch.as_tensor(images[e], device=device).float() / 255
            )  # (51, 130, 130)
            stacks = f.unfold(0, 3, 1).movedim(-1, 1)  # (49, 3, 130, 130)
            t = torch.as_tensor(
                tilts[e, 2:], dtype=torch.float32, device=device
            )  # (49, 2)
            Z.append(encoder.encode(stacks, t))
    Z = torch.stack(Z)  # (1000, 49, 32)
    critic = Critic().to(device)
    critic, losses = train_critic(Z, critic, num_epochs=5000)
    torch.save(
        {"state_dict": critic.state_dict(), "git_commit": commit},
        "models/critic.pt",
    )


if __name__ == "__main__":
    main()
