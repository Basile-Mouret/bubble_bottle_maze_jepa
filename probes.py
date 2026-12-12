import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import r2_score

import matplotlib.pyplot as plt

from sklearn.linear_model import Ridge

from model import *


# linear probes for the state

# embedding distrib
# open test data
test = np.load("data/test.npz")
print("Loaded", test)

Latent_dim = 32

# random encoder
torch.manual_seed(0)                      # so the random baseline is the same every run
model_rand = Encoder(Latent_dim=Latent_dim, Action_dim=2, Tilt_dim=2)
model_rand.to(device)
model_rand.eval()

# trained model
model = Encoder(Latent_dim=Latent_dim, Action_dim=2, Tilt_dim=2)
model.load_state_dict(torch.load("models/model.pt", map_location="cpu"))
model.to(device)
model.eval()

coords = test["states"][..., 0:2]
print(coords.shape)

# encode all the test_data
test_loader = DataLoader(
    WindowDataset(
        test["images"], test["states"], test["actions"], horizon=8, return_state=True
    ),
    batch_size=128,
)
Z, Zr, S = [], [], []
with torch.no_grad():
    for frames, tilts, action, state in test_loader:
        frames, tilts, action = frames.to(device), tilts.to(device), action.to(device)
        z0, z_pred, z_target = model.rollout(frames.float() / 255, tilts, action)
        zr0, zr_pred, zr_target = model_rand.rollout(frames.float() / 255, tilts, action)

        Z.append(z0.to("cpu"))
        Zr.append(zr0.to("cpu"))
        S.append(state[:, 0, :])

Z = torch.cat(Z).numpy()  # (N, 32)
Zr = torch.cat(Zr).numpy()  # (N, 32)
S = torch.cat(S).numpy()  # (N, 9)
C = S[:, 1:3]  # coordinates
T = S[:, 3:5]  # velocities
V = S[:, 5:7]  # tilts
print(Z.shape, S.shape)


Zs = StandardScaler().fit_transform(Z)
Zrs = StandardScaler().fit_transform(Zr)
Cs = StandardScaler().fit_transform(C)
Vs = StandardScaler().fit_transform(V)
Ts = StandardScaler().fit_transform(T)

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


episode = np.arange(len(Z)) // test_loader.dataset.per_run
training_eps, test_eps = episode < 30, episode >= 30


def probe(name, Z, Y, reg):
    reg.fit(Z[training_eps], Y[training_eps])
    print(
        f"{name:12s}",
        r2_score(
            Y[test_eps], reg.predict(Z[test_eps]), multioutput="raw_values"
        ).round(3),
    )


# probes
print("\nFor the trained encoder : ")
probe("position ridge", Zs, Cs, Ridge(alpha=1.0))
probe("position KNN", Zs, Cs, KNeighborsRegressor(n_neighbors=10))
probe("tilt ridge", Zs, Ts, Ridge(alpha=1.0))
probe("tilt KNN", Zs, Ts, KNeighborsRegressor(n_neighbors=10))
probe("velocity ridge", Zs, Vs, Ridge(alpha=1.0))
probe("velocity KNN", Zs, Vs, KNeighborsRegressor(n_neighbors=10))

# random encoder
print("\nFor a random encoder : ")
probe("position ridge", Zrs, Cs, Ridge(alpha=1.0))
probe("position KNN", Zrs, Cs, KNeighborsRegressor(n_neighbors=10))
probe("tilt ridge", Zrs, Ts, Ridge(alpha=1.0))
probe("tilt KNN", Zrs, Ts, KNeighborsRegressor(n_neighbors=10))
probe("velocity ridge", Zrs, Vs, Ridge(alpha=1.0))
probe("velocity KNN", Zrs, Vs, KNeighborsRegressor(n_neighbors=10))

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
