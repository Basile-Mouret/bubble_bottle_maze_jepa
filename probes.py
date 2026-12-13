import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import r2_score

import matplotlib.pyplot as plt

from sklearn.linear_model import Ridge

from model import *

import sys

print(sys.argv)

# linear probes for the state

# embedding distrib
# open test data
train = np.load("data/data.npz")
print("Loaded", train)
test = np.load("data/test.npz")
print("Loaded", test)

Latent_dim = 32

# random encoder
torch.manual_seed(0)  # so the random baseline is the same every run
model_rand = Encoder(Latent_dim=Latent_dim, Action_dim=2, Tilt_dim=2)
model_rand.to(device)
model_rand.eval()

# trained model
model = Encoder(Latent_dim=Latent_dim, Action_dim=2, Tilt_dim=2)
load_checkpoint(model, sys.argv[1])
model.to(device)
model.eval()

coords = test["states"][..., 0:2]
print(coords.shape)

# encode all the test_data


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

Zr_train, Sr_train = encode(model_rand, train, n_runs=300)
Zr_test, Sr_test = encode(model_rand, test)

C_train = S_train[:, 1:3]  # coordinates
T_train = S_train[:, 3:5]  # velocities
V_train = S_train[:, 5:7]  # tilts

C_test = S_test[:, 1:3]  # coordinates
T_test = S_test[:, 3:5]  # velocities
V_test = S_test[:, 5:7]  # tilts


# check correlation
# corr = Zs.T @ Cs / len(Zs)
# plt.imshow(abs(corr))
# plt.legend()
# plt.colorbar()
# plt.show()

# check principal components
# pca = PCA().fit(Zs)
# P = pca.transform(Zs)
# print("pca explained variance : ", pca.explained_variance_ratio_[:10])
#
#
# plt.scatter(P[:, 0], P[:,1], c=Cs[:,0])
# plt.show()
# plt.scatter(P[:, 0], P[:,1], c=Cs[:,1])
# plt.show()


def probe(name, Z_train, Y_train, Z_test, Y_test, reg):
    Z_scaler = StandardScaler()
    Z_scaler.fit(Z_train)
    Y_scaler = StandardScaler()
    Y_scaler.fit(Y_train)
    reg.fit(Z_scaler.transform(Z_train), Y_scaler.transform(Y_train))
    print(
        f"{name:12s}",
        r2_score(
            Y_scaler.transform(Y_test),
            reg.predict(Z_scaler.transform(Z_test)),
            multioutput="raw_values",
        ).round(3),
    )


# probes
print("\nFor the trained encoder : ")
probe("position ridge", Z_train, C_train, Z_test, C_test, Ridge(alpha=1.0))
probe(
    "position KNN",
    Z_train,
    C_train,
    Z_test,
    C_test,
    KNeighborsRegressor(n_neighbors=10),
)
probe("tilt ridge", Z_train, T_train, Z_test, T_test, Ridge(alpha=1.0))
probe("tilt KNN", Z_train, T_train, Z_test, T_test, KNeighborsRegressor(n_neighbors=10))
probe("velocity ridge", Z_train, V_train, Z_test, V_test, Ridge(alpha=1.0))
probe(
    "velocity KNN",
    Z_train,
    V_train,
    Z_test,
    V_test,
    KNeighborsRegressor(n_neighbors=10),
)

# random encoder
print("\nFor a random encoder : ")
probe("position ridge", Zr_train, C_train, Zr_test, C_test, Ridge(alpha=1.0))
probe(
    "position KNN",
    Zr_train,
    C_train,
    Zr_test,
    C_test,
    KNeighborsRegressor(n_neighbors=10),
)
probe("tilt ridge", Zr_train, T_train, Zr_test, T_test, Ridge(alpha=1.0))
probe(
    "tilt KNN", Zr_train, T_train, Zr_test, T_test, KNeighborsRegressor(n_neighbors=10)
)
probe("velocity ridge", Zr_train, V_train, Zr_test, V_test, Ridge(alpha=1.0))
probe(
    "velocity KNN",
    Zr_train,
    V_train,
    Zr_test,
    V_test,
    KNeighborsRegressor(n_neighbors=10),
)

# Zs_train, Zs_test, Cs_train, Cs_test = train_test_split(Zs, Cs)
# ridge_coord = Ridge(alpha=1.0)
# ridge_coord.fit(Zs_train, Cs_train)
# print("test R² for coordinates : ", ridge_coord.score(Zs_test, Cs_test))
#
# # non linear
# knn = KNeighborsRegressor(n_neighbors=10).fit(Zs_train, Cs_train)
# print("kNN R² position:", knn.score(Zs_test, Cs_test))
#
#
# Zs_train, Zs_test, Vs_train, Vs_test = train_test_split(Zs, Vs)
# ridge_vel = Ridge(alpha=1.0)
# ridge_vel.fit(Zs_train, Vs_train)
# print("test R² for velocity : ", ridge_vel.score(Zs_test, Vs_test))
#
# Zs_train, Zs_test, Ts_train, Ts_test = train_test_split(Zs, Ts)
# ridge_tilt = Ridge(alpha=1.0)
# ridge_tilt.fit(Zs_train, Ts_train)
# print("test R² for tilt : ", ridge_tilt.score(Zs_test, Ts_test))
#
#
# # non linear probes
