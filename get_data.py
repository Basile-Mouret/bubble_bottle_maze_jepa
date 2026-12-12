import numpy as np
import sim


def main():
    simu = sim.simulation_loop(maze_seed=1)
    # pour 1 seul maze

    for name, seed, n in (("data", 1, 1000), ("test", 2, 50)):
        images, states, actions = simu.record_training(action_seed=seed, n_episodes=n)
        # enregistrer data
        np.savez(f"data/{name}.npz", images=images, states=states, actions=actions)

    # print(f"image dataset shape : {images.shape}")
    # print(f"states dataset shape : {states.shape}")
    # print(f"actions dataset shape : {actions.shape}")


if __name__ == "__main__":
    main()
