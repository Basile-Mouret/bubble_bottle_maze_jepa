# on veut un knn qui prend un vecteur de l'espace latent et le transforme en coordonnées

from model import *
from sim import *

import joblib
from pathlib import Path

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import r2_score


train = np.load("data/data.npz")
print("Loaded", train)
test = np.load("data/test.npz")
print("Loaded", test)

model_path = "models/model_embed_action_bigger_pred.pt"
Latent_dim = 32

model = Encoder(Latent_dim=Latent_dim, Action_dim=2, Tilt_dim=2)
load_checkpoint(model, model_path)
model.to(device)
model.eval()


def encode(model, npz, n_runs=None):
    ds = WindowDataset(
        npz["images"][:n_runs],
        npz["states"][:n_runs],
        npz["actions"][:n_runs],
        horizon=8,
        return_state=True,
    )
    Z, S = [], []
    with torch.no_grad():
        for frames, tilts, action, state in DataLoader(ds, batch_size=128):
            z0, _, _ = model.rollout(
                frames.to(device).float() / 255, tilts.to(device), action.to(device)
            )
            Z.append(z0.cpu())
            S.append(state[:, 0])
    return torch.cat(Z).numpy(), torch.cat(S).numpy()


Z_train, S_train = encode(model, train, n_runs=300)
Z_test, S_test = encode(model, test)


C_train = S_train[:, 1:3]  # coordinates
C_test = S_test[:, 1:3]  # coordinates


def knn(name, Z_train, C_train, Z_test, C_test):
    Z_scaler = StandardScaler()
    Z_scaler.fit(Z_train)
    C_scaler = StandardScaler()
    C_scaler.fit(C_train)
    reg = KNeighborsRegressor(n_neighbors=10)
    reg.fit(Z_scaler.transform(Z_train), C_scaler.transform(C_train))
    model_path = Path("models") / f"knn_{name}.joblib"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "regressor": reg,
            "z_scaler": Z_scaler,
            "c_scaler": C_scaler,
        },
        model_path,
    )
    print(f"Saved kNN model and scalers to {model_path}")
    print(
        f"{name:12s}",
        r2_score(
            C_scaler.transform(C_test),
            reg.predict(Z_scaler.transform(Z_test)),
            multioutput="raw_values",
        ).round(3),
    )
    
    
knn("coordinates", Z_train, C_train, Z_test, C_test)
