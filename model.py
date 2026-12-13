# imports

import torch
import torch.nn as nn
from torch.autograd import Variable
from torchsummary import summary
from torch.utils.data import TensorDataset, DataLoader, Dataset

import numpy as np

import matplotlib.pyplot as plt

import subprocess  # for saving the commit hash with each model
import os.path
import sys

from networks import Encoder, Decoder  # model classes live in networks.py

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(torch.__version__)
print(device)


# fait par Claude Opus 5.5 pour passer de prédire une seule frame à plusieur (RNN)
class WindowDataset(Dataset):
    def __init__(self, images, states, actions, horizon, return_state=False):
        self.images, self.actions, self.H = images, actions.astype(np.float32), horizon
        self.tilts = (states[..., 3:5] / 0.1).astype(np.float32)

        # for linear probes
        self.return_state = return_state
        self.states = states.astype(np.float32)

        # possible number of sets of frames
        self.per_run = actions.shape[1] - 1 - horizon

    def __len__(self):
        return len(self.images) * self.per_run

    def __getitem__(self, i):
        e, k = divmod(i, self.per_run)
        k += 2  # current frame, the first with 2 frames before it
        if self.return_state:
            return (
                self.images[e, k - 2 : k + self.H + 1],
                self.tilts[e, k : k + self.H + 1],
                self.actions[e, k : k + self.H],
                self.states[e, k : k + self.H + 1],
            )
        else:
            return (
                self.images[e, k - 2 : k + self.H + 1],
                self.tilts[e, k : k + self.H + 1],
                self.actions[e, k : k + self.H],
            )


# Latent_dim = 32

# model_CNN = Encoder(Latent_dim=Latent_dim).to(device)

# torchsummary
# summary(model_CNN.cnn, (3, 130, 130), device=device.type)
# summary(model_CNN.head, (256*2*2 + 2,), device=device.type)
# summary(model_CNN.predictor, (Latent_dim + 2,), device=device.type)
# regularizers


def vicreg_loss(Zp, Zt, lam=25.0, mu=25.0, nu=1.0, gamma=1.0, eps=1e-4):
    n, d = Zp.shape
    # variance
    vp = torch.clamp(gamma - torch.sqrt(Zp.var(dim=0) + eps), min=0).mean()
    vt = torch.clamp(gamma - torch.sqrt(Zt.var(dim=0) + eps), min=0).mean()
    # correlation
    Cp2 = Zp.T.cov() ** 2
    Ct2 = Zt.T.cov() ** 2
    cp = (Cp2.sum() - Cp2.diagonal().sum()) / d
    ct = (Ct2.sum() - Ct2.diagonal().sum()) / d
    # invariance
    s = nn.MSELoss()(Zp, Zt)
    total = lam * s + mu * (vp + vt) + nu * (cp + ct)
    return total, {"inv": s.item(), "var": (vp + vt).item(), "cov": (cp + ct).item()}


# old way, for a single frame prediction
# def make_dataset(images, states, actions):
#     # stack the 3 past frames, current is the last one
#     stacks = np.stack([images[:, :-2], images[:, 1:-1], images[:, 2:]], axis=2)
#     tilts = states[:, 2:, 3:5] / 0.1
#
#     def flat(x, dtype):  # (runs, time, ...) -> (samples, ...)
#         return torch.as_tensor(x.reshape(-1, *x.shape[2:]), dtype=dtype)
#
#     return TensorDataset(
#         flat(stacks[:, :-1], torch.uint8),      # input frames
#         flat(tilts[:, :-1], torch.float32),     # input tilt
#         flat(actions[:, 2:], torch.float32),    # action
#         flat(stacks[:, 1:], torch.uint8),       # goal frames
#         flat(tilts[:, 1:], torch.float32),      # goal tilt
#     )


# @title Define a training function
def train_model(
    images, states, actions, model, num_epochs=400, batch_size=64, test_dataset=None
):
    loss_fn = vicreg_loss
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    images_gpu = torch.as_tensor(images).to(device)  # uint8
    tilts_gpu = torch.as_tensor(states[..., 3:5] / 0.1, dtype=torch.float32).to(device)
    actions_gpu = torch.as_tensor(actions, dtype=torch.float32).to(device)

    list_running_loss = []
    for epoch in range(num_epochs):
        # ----- training
        model.train()
        running_loss = 0.0
        running_count = 0
        for idx in torch.randperm(len(images_gpu), device=device).split(
            16
        ):  # 16 runs per step
            z0, z_pred, z_target = model.rollout_runs(
                images_gpu[idx].float() / 255, tilts_gpu[idx], actions_gpu[idx]
            )
            loss, loss_detail = loss_fn(z_pred.flatten(0, 2), z_target.flatten(0, 2))

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            running_count += 1

        list_running_loss.append(running_loss / running_count)

        if epoch % 5 == 0 or epoch == num_epochs - 1:
            print(
                epoch,
                loss_detail,
                f"test pred/copy error: {evaluate(model, test_dataset):.3f}",
            )

    return model, list_running_loss


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    pred_err = copy_err = 0.0
    for frames, tilts, action in loader:
        frames, tilts, action = frames.to(device), tilts.to(device), action.to(device)
        z0, z_pred, z_target = model.rollout(frames.float() / 255, tilts, action)
        pred_err += ((z_pred - z_target) ** 2).sum().item()
        copy_err += ((z0[:, None] - z_target) ** 2).sum().item()
    return pred_err / copy_err


def git_commit():
    if subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=yes"]
    ).strip():
        raise RuntimeError("uncommitted changes: commit before training")
    return subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip()


def _git(*args):
    # runs a git command, returns (success, output)
    result = subprocess.run(["git", *args], capture_output=True, text=True)
    return result.returncode == 0, result.stdout.strip()


def load_checkpoint(model, path, code_files=("networks.py",)):
    # loads a checkpoint into model, after checking it was trained with the current code
    # code_files: the files that define the model's architecture
    ckpt = torch.load(path, map_location="cpu")
    saved = ckpt["git_commit"]
    _, head = _git("rev-parse", "HEAD")
    worktree = f"../jepa_{saved[:7]}"
    how_to_get_code = (
        f"to get the code it was trained with, without touching this folder:\n"
        f"    git worktree add {worktree} {saved}\n"
        f"    ln -s $PWD/data {worktree}/data && ln -s $PWD/models {worktree}/models\n"
        f"    cd {worktree}"
    )

    if saved == head:
        print(f"{path}: trained with the current commit ({saved[:7]})")
    else:
        known, _ = _git("cat-file", "-e", f"{saved}^{{commit}}")
        if not known:
            print(
                f"WARNING {path}: trained with commit {saved[:7]}, which this repository doesn't have (git fetch?)"
            )
        else:
            _, changed = _git("diff", "--name-only", saved, "HEAD", "--", *code_files)
            if changed:
                print(
                    f"WARNING {path}: trained with commit {saved[:7]}, current is {head[:7]}, "
                    f"and {changed.replace(chr(10), ', ')} changed since (git diff {saved[:7]} HEAD -- {changed.split()[0]})"
                )
            else:
                print(
                    f"{path}: trained with commit {saved[:7]}, current is {head[:7]}, "
                    f"{', '.join(code_files)} unchanged since, OK"
                )

    _, uncommitted = _git("status", "--porcelain", "--", *code_files)
    if uncommitted:
        print(f"WARNING {path}: uncommitted changes in {', '.join(code_files)}")

    try:
        model.load_state_dict(ckpt["state_dict"])
    except RuntimeError as error:
        raise RuntimeError(
            f"{path} doesn't fit the current code (trained with commit {saved[:7]}).\n{how_to_get_code}"
        ) from error
    return ckpt


def main():
    commit_hash = git_commit()
    model_name = "model_embed_action_bigger_pred"
    model_path = "models/" + model_name + ".pt"
    losses_path = "models/losses_" + model_name + ".npy"
    if os.path.isfile(model_path):
        print(f"model {model_name} already exists, please rename it")
        sys.exit()
    if os.path.isfile(losses_path):
        print(f"loss file for {model_name} already exists, please rename it")
        sys.exit()

    data = np.load("data/data.npz")
    images, states, actions = data["images"], data["states"], data["actions"]
    test = np.load("data/test.npz")
    test_loader = DataLoader(
        WindowDataset(test["images"], test["states"], test["actions"], horizon=8),
        batch_size=128,
    )

    Latent_dim = 32

    model = Encoder(Latent_dim=Latent_dim, Action_dim=2, Tilt_dim=2).to(device)
    compiled_model = torch.compile(model)
    # torchsummary
    # summary(model.cnn, (3, 130, 130), device=device.type)
    # summary(model.head, (256*2*2 + 32,), device=device.type)
    # summary(model.predictor, (Latent_dim + 16,), device=device.type)

    print("training runs:", len(images), "| test runs:", len(test["images"]))
    _, losses = train_model(
        images,
        states,
        actions,
        compiled_model,
        num_epochs=250,
        batch_size=128,
        test_dataset=test_loader,
    )
    torch.save(
        {"state_dict": model.state_dict(), "git_commit": commit_hash}, model_path
    )
    np.save(losses_path, losses)


if __name__ == "__main__":
    main()
