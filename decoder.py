
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader, Dataset
from model import *


class Decoder(nn.Module):
    def __init__(self, Latent_dim=32, Action_dim=2, Tilt_dim=2):
        super(Decoder, self).__init__()
        self.Latent_dim = Latent_dim
        self.cnn = nn.Sequential(
            # (b,32) -> (b,1024) -> (b,256,2,2)
            nn.Linear(Latent_dim, 256*2*2),
            nn.ReLU(True),
            nn.Unflatten(1, (256, 2, 2)),

            # (b,256,2,2) -> (b,128,4,4)
            nn.ConvTranspose2d(256, 128, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(True),
            nn.GroupNorm(4, 128),

            # (b,128,4,4) -> (b,64,8,8)
            nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(True),
            nn.GroupNorm(4, 64),

            # (b,64,8,8) -> (b,32,16,16)
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(True),
            nn.GroupNorm(4, 32),

            # (b,32,16,16) -> (b,16,32,32)
            nn.ConvTranspose2d(32, 16, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(True),
            nn.GroupNorm(4, 16),

            # (b,16,32,32) -> (b,12,64,64)
            nn.ConvTranspose2d(16, 12, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(True),
            nn.GroupNorm(4, 12),

            # (b,12,64,64) -> (b,1,130,130), no activation: BCEWithLogitsLoss applies the sigmoid
            nn.ConvTranspose2d(12, 1, kernel_size=4, stride=2, padding=0),
        )
    def forward(self, embeddings):
        return self.cnn(embeddings)[:,0]



def train_model(images, embeddings, model, background, num_epochs=100):
    # x_input = [(image1,embedding1), (image2,embedding2), ...]
    batch_size_train = 64
    dataset = TensorDataset(images, embeddings)
    train_loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size_train, shuffle=True )

    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(20., device=device))
    #loss_fn = nn.BCELoss()  # Use the binary_crossentropy loss for black/white pixeel
    #loss_fn = nn.MSELoss()
    learning_rate = 0.001
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)



    # Only do plotting if you have IPython, Jupyter, or using Colab
    list_running_loss=[]
    for epoch in range(num_epochs):

        model.train(True)
        running_loss = 0.
        running_count = 0

        for image, embedding in train_loader:
            frame = image.to(device).float()
            mask = ((background - frame) / (background - 10).clamp(min=1)).clamp(0, 1)
            loss = loss_fn(model(embedding.to(device)), mask)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            running_count += 1

        list_running_loss +=  [running_loss/running_count]

        if epoch % 10 == 0 or epoch == num_epochs - 1:
            print(f"ep {epoch}, loss={list_running_loss[-1]:.4f}")

    return model


# claude  make the plots beautiful
@torch.no_grad()
def show_rollout(encoder, decoder, background, npz, run=0, steps=(0, 2, 4, 8, 16)):
    # row 1: real frames of one run
    # row 2: decoded from the encoding of each frame (what the latent contains)
    # row 3: decoded from the imagined latent: start frame + actions only, no later frames
    images = torch.as_tensor(npz["images"][run]).to(device).float() / 255  # (51, 130, 130)
    tilts = torch.as_tensor(npz["states"][run, 2:, 3:5] / 0.1, dtype=torch.float32).to(device)
    actions = torch.as_tensor(npz["actions"][run, 2:], dtype=torch.float32).to(device)

    # encode every frame of the run: stack s holds frames s, s+1, s+2, its current frame is s+2
    stacks = images.unfold(0, 3, 1).movedim(-1, 1)  # (49, 3, 130, 130)
    z = encoder.encode(stacks, tilts)  # (49, Latent_dim)

    # imagine from stack 0 with the predictor and the real actions
    p, imagined = z[0:1], [z[0:1]]
    for h in range(max(steps)):
        p = p + encoder.predictor(torch.cat((p, actions[h : h + 1]), dim=1))
        imagined.append(p)
    imagined = torch.cat(imagined)  # (max(steps) + 1, Latent_dim)

    encoded_masks = torch.sigmoid(decoder(z[list(steps)])).cpu().numpy()
    imagined_masks = torch.sigmoid(decoder(imagined[list(steps)])).cpu().numpy()
    bg = background.cpu().numpy()

    fig, axs = plt.subplots(3, len(steps), figsize=(2.4 * len(steps), 7.5), squeeze=False)
    for c, h in enumerate(steps):
        axs[0, c].imshow(npz["images"][run, h + 2], cmap="gray", vmin=0, vmax=255)
        axs[0, c].set_title(f"+{h} frames")
        for r, mask in ((1, encoded_masks[c]), (2, imagined_masks[c])):
            axs[r, c].imshow(bg, cmap="gray", vmin=0, vmax=255)
            axs[r, c].imshow(mask, cmap="Reds", vmin=0, vmax=1, alpha=mask)  # transparent where empty
    for r, label in enumerate(("real", "encoded", "imagined")):
        axs[r, 0].set_ylabel(label)
    for ax in axs.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"test run {run}")
    fig.tight_layout()
    plt.show()


def main():
    train = np.load("data/data.npz")
    images, states, actions = train["images"], train["states"], train["actions"]
    test = np.load("data/test.npz")

    Latent_dim = 32


    encoder = Encoder(Latent_dim=Latent_dim, Action_dim=2, Tilt_dim=2)
    encoder.load_state_dict(torch.load("models/model_groupnorm.pt", map_location="cpu")["state_dict"])
    encoder.to(device)
    encoder.eval()

        
    def encode(model, npz, n_runs=None):
        ds = WindowDataset(npz["images"][:n_runs], npz["states"][:n_runs],
                           npz["actions"][:n_runs], horizon=8, return_state=True)
        Z, S = [], []
        with torch.no_grad():
            for frames, tilts, action, state in DataLoader(ds, batch_size=128):
                z0, _, _ = model.rollout(frames.to(device).float() / 255, tilts.to(device), action.to(device))
                Z.append(z0.cpu())
                S.append(state[:, 0])
        return torch.cat(Z).numpy(), torch.cat(S).numpy()

    # the marble is the darkest thing in every frame, so the max over frames is the empty maze
    background = torch.as_tensor(images[:300].reshape(-1, 130, 130).max(axis=0)).to(device).float()

    training = False
    if training:
        Z_train, S_train = encode(encoder, train, n_runs=None)
        frames_train = torch.as_tensor(images[:, 2:43].reshape(-1, 130, 130))   # (41000, 130, 130), uint8
        decoder = Decoder(Latent_dim=Latent_dim, Action_dim=2, Tilt_dim=2).to(device)
        decoder = train_model(frames_train, torch.as_tensor(Z_train), decoder, background, num_epochs=20)
        torch.save({"state_dict": decoder.state_dict(), "git_commit": git_commit()}, "models/decoder_groupnorm.pt")
    else:
        decoder = Decoder(Latent_dim=Latent_dim, Action_dim=2, Tilt_dim=2).to(device)
        decoder.load_state_dict(torch.load("models/decoder_groupnorm.pt", map_location="cpu")["state_dict"])
        decoder.to(device)
        decoder.eval()

        show_rollout(encoder, decoder, background, test, run=0)
        show_rollout(encoder, decoder, background, test, run=5)
        show_rollout(encoder, decoder, background, test, run=12)
        







if __name__ == "__main__":
    main()
