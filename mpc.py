from torch._numpy import dtype

from model import *
from sim import *
from networks import *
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


def plot_goal_dist(critic=None):
    # modele
    # encoder goal_state
    # for x,y in plan
    # bille pas dans le mur
    # encoder state de départ : (0, x, y, 0,0, 0,0, 0,0)
    # plot (x,y) coloré by dist(z-z_goal)

    model_path = "models/encoder.pt"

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

            if critic is None:
                dist = torch.linalg.norm(
                    embedding - goal_embedding, dim=1
                )  # (n_plans,)
            else:
                dist = critic.dist(embedding, goal_embedding)

            dist_to_goal.append(dist.to("cpu").item())
            X.append(col)
            Y.append(row)
    print(dist_to_goal)

    plt.imshow(background)  # image: x = column, y = row, origin top left
    plt.scatter(X, Y, c=dist_to_goal, s=120, edgecolors="k")
    plt.colorbar(
        label="||z - z_goal||" if critic is None else "critic distance to goal"
    )
    plt.axis("off")
    plt.savefig(
        "report/chapters/assets/dist_latent.png",
        dpi=150,
        bbox_inches="tight",
    )
    plt.show()


def choose_action_cem(
    model,
    start_em,
    goal_em,
    critic=None,
    mean=None,
    n_plans=1000,
    n_elite=100,
    n_iter=4,
    n_actions=3,
    hold=3,
):
    # define n_plans random action paths (with n_actions actions per path)
    # iterate (simulate in embedding) these n_plans actions paths
    # measure the distance in embedding space to the goal embedding
    # select the lowest 10% and compute their mean and std
    # restart generating n_plans actions with the new mean and std
    # do this n_iter times

    if mean is None:
        mean = torch.zeros(n_actions, 2, device=device)
    std = torch.full((n_actions, 2), 0.5, device=device)
    for _ in range(n_iter):
        # sample n_plans action sequences around the current mean
        actions = (
            mean + std * torch.randn(n_plans, n_actions, 2, device=device)
        ).clamp(-1, 1)
        # imagine all of them at once
        z = start_em.expand(n_plans, -1)
        for i in range(n_actions):
            z = model.steps_hold(z, actions[:, i], hold)

        if critic is None:
            # on calcule la distance comme la norme entre les 2 embedding
            # ne marche pas trop car on observe pas de bonne distance à plus de 2 - 3 cells.
            dist = torch.linalg.norm(z - goal_em, dim=1)  # (n_plans,)
        else:
            dist = critic.dist(z, goal_em)

        # keep the best ones, refit the Gaussian to them
        elite = actions[
            dist.topk(n_elite, largest=False).indices
        ]  # (n_elite, n_actions, 2)
        mean, std = (
            elite.mean(0),
            elite.std(0) + 0.05,
        )  # + 0.05: keep exploring a little
    return mean  # (n_actions, 2): execute mean[0], keep the rest for the next step


def CEM_loop(
    encoder, critic=None, starting_pos=None, show_anim=True, n_actions=3, max_steps=100
):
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

    if not starting_pos:
        starting_pos = simu.maze.start
    # put the marble back to the starting position and get starting embedding
    goal_state = [0, *simu.maze.cell_center(starting_pos), 0, 0, 0, 0, 0, 0]
    simu.state = np.array(goal_state, dtype=float)
    simu.state_history = [simu.state.copy()]
    frame = torch.as_tensor(simu.snapshot(), dtype=torch.float32, device=device) / 255
    stack = frame.expand(3, -1, -1)[None]  # (1, 3, 130, 130) copy the frame 3 times
    tilt = (
        torch.tensor([(0.0, 0.0)], dtype=torch.float32, device=device) / 0.1
    )  # same scaling as training
    with torch.no_grad():
        current_embedding = encoder.encode(stack, tilt)

    # now let it run
    action = None
    steps_taken = 0
    solved = False
    with torch.no_grad():
        while steps_taken < max_steps:
            # get action from CEM
            action = choose_action_cem(
                encoder,
                current_embedding,
                goal_embedding,
                critic=critic,
                mean=action,
                n_actions=n_actions,
            )
            u = action[0].cpu().numpy()
            action = torch.cat(
                (action[1:], torch.zeros(1, 2, device=device))
            )  # next plan starts from what comes next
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
            current_embedding = encoder.encode(stack, tilt)
            steps_taken += 1
            # print(steps_taken)

            if (
                np.linalg.norm(simu.state[1:3] - simu.maze.cell_center(end_cell_coords))
                < simu.maze.goal_radius
            ):
                print("goal reached after", steps_taken, "steps")
                solved = True
                break

    if show_anim:
        simu.animate()
    if not solved:
        print("goal not reached")
    return solved


def eval_CEM(encoder, critic=None, dist=5, n_actions=3):
    simu = simulation_loop(maze_seed=1)
    end_cell_coords = simu.maze.end
    # here we want to test the MPC by setting the marble at different distances from the goal. This makes it possible to evaluate it, by comparing to goal reached by random actions
    # move the goal?? else we don't have a lot of cases
    # for each cell in the 8x8 grid, find the distance to the goal using bfs
    bfs_dict = simu.maze.get_dists_BFS(end_cell_coords)
    starting_pos = []
    solved_mazes = []
    for coord in bfs_dict:
        if bfs_dict[coord] == dist:
            starting_pos.append(coord)
            solved_mazes.append(
                CEM_loop(
                    encoder=encoder,
                    critic=critic,
                    starting_pos=coord,
                    show_anim=False,
                    n_actions=n_actions,
                )
            )

    print(sum(solved_mazes), "/", len(solved_mazes))
    return sum(solved_mazes), len(solved_mazes)


if __name__ == "__main__":
    model_path = "models/encoder.pt"
    encoder = Encoder(Latent_dim=32, Action_dim=2, Tilt_dim=2)
    load_checkpoint(encoder, model_path)
    encoder.to(device)
    encoder.eval()

    critic_path = "models/critic.pt"
    critic = Critic()
    load_checkpoint(critic, critic_path)
    critic.to(device)
    critic.eval()
    # plot_goal_dist()
    # CEM_loop(encoder, critic=critic)

    total_solved_mazes, total_mazes = 0, 0
    for run in range(3):
        for dist in range(1, 17):
            print("dist =", dist)
            solved_mazes, sum_mazes = eval_CEM(
                encoder=encoder, critic=critic, dist=dist, n_actions=8
            )
            total_solved_mazes += solved_mazes
            total_mazes += sum_mazes
            print(total_solved_mazes, "/", total_mazes)
