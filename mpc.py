from torch._numpy import dtype

from model import *
from sim import *
# define the mpc for our jepa model

# notes on mpc Brunton
# optimization strategy over the system
# needs some objective (equiv to the optimization pb loss)
# we take a distance between predicted_state_embedding and goal_state_embedding.
# Here it could be interresting to study this distance, What kind of manifold are we working on, how does the nonlinearity behave and especially the discrete jumps (like walls) = distributions. Plotting trajectories in the latent space, plotting the vector field of the embeddings,

# notes : has there been information theory developped for manifolds like these with jumps (ie something w distribution theory). are there specialized dl methods? From what I know nn handle smooth non linearity ok, but has a hard time with discrete jumps.
# is our predictor a dynamical system?
# study the contraction from rodola

# mpc is a optimization alg => prefer something simple like linear dynamics. We have the chance that our step is differentiable (as it is a pytorch nn), so we can compute gradients. (is this fast enough?)


# needs access to model, initial state, goal_state
# embed initial state & goal state
# use predictor with different controls (what distrib?)
# select the best and apply the first step
# sim.animate() to see full path

# after :  visualizing the paths it takes (ie store the controls, this takes way to much render time for real time)
# added a genetic algorithm for control selection. (we could also store the previous best paths and add them to the next  for a good candidate start + of course some completelly new paths)
# optimiser pour temps réel?
# comparer à une prédiction sans wm ou en utilsant l'embedding que pour


def plot_goal_dist():
    # modele
    # encoder goal_state
    # for x,y in plan
    # bille pas dans le mur
    # encoder state de départ : (0, x, y, 0,0, 0,0, 0,0)
    # plot (x,y) coloré by dist(z-z_goal)

    model_path = "models/model_embed_action_bigger_pred.pt"

    Latent_dim = 32

    encoder = Encoder(Latent_dim=Latent_dim, Action_dim=2, Tilt_dim=2)
    load_checkpoint(encoder, model_path)
    encoder.to(device)
    encoder.eval()

    simu = simulation_loop(maze_seed=1)
    end_cell_coords = simu.maze.end
    goal_state = [0, *simu.maze.cell_center(end_cell_coords), 0, 0, 0, 0, 0, 0]
    simu.state = np.array(goal_state, dtype=float)

    frame = torch.as_tensor(simu.snapshot(), dtype=torch.float32, device=device) / 255
    stack = frame.expand(3, -1, -1)[None]  # (1, 3, 130, 130) copy the frame 3 times
    tilt = (
        torch.tensor([(0.0, 0.0)], dtype=torch.float32, device=device) / 0.1
    )  # same scaling as training
    with torch.no_grad():
        goal_embedding = encoder.encode(stack, tilt)

    # maze without the marble (drawn far outside the image), as background
    background = simu.maze.render((-100, -100), render_scale=1)

    dist_to_goal = []
    X = []  # pixel column of each position
    Y = []  # pixel row
    rows, cols = simu.maze.size  # 8 x 8 cells
    for x in range(rows):
        for y in range(cols):
            row, col = simu.maze.cell_center((x, y))
            state = [0, row, col, 0, 0, 0, 0, 0, 0]
            simu.state = np.array(state, dtype=float)
            frame = (
                torch.as_tensor(simu.snapshot(), dtype=torch.float32, device=device)
                / 255
            )
            stack = frame.expand(3, -1, -1)[
                None
            ]  # (1, 3, 130, 130) copy the frame 3 times
            tilt = (
                torch.tensor([(0.0, 0.0)], dtype=torch.float32, device=device) / 0.1
            )  # same scaling as training
            with torch.no_grad():
                embedding = encoder.encode(stack, tilt)
            dist_to_goal.append(torch.norm(embedding - goal_embedding).to("cpu").item())
            X.append(col)
            Y.append(row)
    print(dist_to_goal)

    plt.imshow(background)  # image: x = column, y = row, origin top left
    plt.scatter(X, Y, c=dist_to_goal, s=120, edgecolors="k")
    plt.colorbar(label="||z - z_goal||")
    plt.savefig(
        "notes/figures/dist_latent_embed_actions_bigger_pred.png",
        dpi=150,
        bbox_inches="tight",
    )
    plt.show()


def choose_action_mpc(model, start_em, goal_em):
    # define n random action paths (3 actions per path)
    # iterate (simulate in embedding) these n actions paths
    # measure the distance in embedding space to the goal embedding
    # select the lowest one and apply the first action

    # encode start
    best_action = torch.rand(1, 2, device=device) * 2 - 1
    best_dist = torch.norm(start_em - goal_em)

    # create a 3*2 action matrix
    for k in range(100):
        action1 = torch.rand(1, 2, device=device) * 2 - 1
        action2 = torch.rand(1, 2, device=device) * 2 - 1
        action3 = torch.rand(1, 2, device=device) * 2 - 1
        z1 = model.steps_hold(start_em, action1, 3)
        z2 = model.steps_hold(z1, action2, 3)
        z3 = model.steps_hold(z2, action3, 3)
        dist = torch.norm(z3 - goal_em)
        if dist < best_dist:
            best_action = action1
            best_dist = dist

    return best_action.to("cpu")


def CEM_loop():
    # load model
    model_path = "models/model_embed_action_bigger_pred.pt"
    Latent_dim = 32
    encoder = Encoder(Latent_dim=Latent_dim, Action_dim=2, Tilt_dim=2)
    load_checkpoint(encoder, model_path)
    encoder.to(device)
    encoder.eval()

    # initialize simulation
    simu = simulation_loop(maze_seed=1)

    # embed goal state
    end_cell_coords = simu.maze.end
    goal_state = [0, *simu.maze.cell_center(end_cell_coords), 0, 0, 0, 0, 0, 0]
    simu.state = np.array(goal_state, dtype=float)

    frame = torch.as_tensor(simu.snapshot(), dtype=torch.float32, device=device) / 255
    stack = frame.expand(3, -1, -1)[None]  # (1, 3, 130, 130) copy the frame 3 times
    tilt = (
        torch.tensor([(0.0, 0.0)], dtype=torch.float32, device=device) / 0.1
    )  # same scaling as training
    with torch.no_grad():
        goal_embedding = encoder.encode(stack, tilt)

    # put the marble back to the starting position and get starting embedding
    goal_state = [0, *simu.maze.cell_center(simu.maze.start), 0, 0, 0, 0, 0, 0]
    simu.state = np.array(goal_state, dtype=float)
    frame = torch.as_tensor(simu.snapshot(), dtype=torch.float32, device=device) / 255
    stack = frame.expand(3, -1, -1)[None]  # (1, 3, 130, 130) copy the frame 3 times
    tilt = (
        torch.tensor([(0.0, 0.0)], dtype=torch.float32, device=device) / 0.1
    )  # same scaling as training
    with torch.no_grad():
        current_embedding = encoder.encode(stack, tilt)

    # now let it run
    steps_taken = 0
    with torch.no_grad():
        while steps_taken < 300:
            # get action from CEM
            action = choose_action_mpc(encoder, current_embedding, goal_embedding)
            u = action[0].numpy()
            # apply action and hold for 3 frames
            for _ in range(3):  # hold the action 3 frames
                for _ in range(5):  # 1 frame = 5 sim steps
                    simu.timestepping(u)
                new = (
                    torch.as_tensor(simu.snapshot(), dtype=torch.float32, device=device)
                    / 255
                )
                stack = torch.cat((stack[:, 1:], new[None, None]), dim=1)
            tilt = torch.as_tensor(
                simu.state[3:5] / 0.1, dtype=torch.float32, device=device
            )[None]
            # get the new embedding
            new = (
                torch.as_tensor(simu.snapshot(), dtype=torch.float32, device=device)
                / 255
            )  # (130, 130)
            stack = torch.cat(
                (stack[:, 1:], new[None, None]), dim=1
            )  # drop oldest, append newest
            with torch.no_grad():
                current_embedding = encoder.encode(stack, tilt)
            steps_taken += 1
            print(steps_taken)
    simu.animate()


if __name__ == "__main__":
    CEM_loop()
