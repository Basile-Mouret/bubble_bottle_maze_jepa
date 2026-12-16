# GIF and still figure of 12 MPC runs in the same maze: every (start, goal) pair of the 4 corners
# run from the project root: uv run python -m visualization.corner_runs
import itertools

from PIL import Image

from mpc import *

MAX_STEPS = 300  # MPC steps, same limit as CEM_loop
N_COLS, N_ROWS = 4, 3
GAP = 12  # pixels between two mazes
OUT = "report/chapters/assets/corner_runs.gif"
OUT_STILL = "report/chapters/assets/corner_runs.png"


def still_embedding(encoder, simu, cell):
    # puts the marble at rest in a cell, returns the stack of 3 frames and its embedding
    simu.state = np.array([0, *simu.maze.cell_center(cell), 0, 0, 0, 0, 0, 0], float)
    frame = torch.as_tensor(simu.snapshot(), dtype=torch.float32, device=device) / 255
    stack = frame.expand(3, -1, -1)[None]
    return stack, encoder.encode(stack, torch.zeros(1, 2, device=device))


@torch.no_grad()
def run(encoder, critic, start, goal):
    # returns the marble position at every frame, and if the goal was reached
    # the model always sees the maze it was trained on: the goal is only given as an embedding
    simu = simulation_loop(maze_seed=1)
    _, goal_em = still_embedding(encoder, simu, goal)
    stack, z = still_embedding(encoder, simu, start)
    path = [simu.state[1:3].copy()]
    plan = None
    for _ in range(MAX_STEPS):
        plan = choose_action_cem(
            encoder, z, goal_em, critic=critic, mean=plan, n_actions=8
        )
        u = plan[0].cpu().numpy()
        plan = torch.cat((plan[1:], torch.zeros(1, 2, device=device)))
        for _ in range(3):  # hold the action 3 frames
            for _ in range(5):  # 1 frame = 5 sim steps
                simu.timestepping(u)
            path.append(simu.state[1:3].copy())
            new = torch.as_tensor(simu.snapshot(), dtype=torch.float32, device=device)
            stack = torch.cat((stack[:, 1:], new[None, None] / 255), dim=1)
        tilt = torch.as_tensor(
            simu.state[3:5] / 0.1, dtype=torch.float32, device=device
        )
        z = encoder.encode(stack, tilt[None])
        if (
            np.linalg.norm(simu.state[1:3] - simu.maze.cell_center(goal))
            < simu.maze.goal_radius
        ):
            return path, True
    return path, False


def make_gif(runs):
    # runs: list of (start, goal, path, solved). 1 GIF frame = 1 model frame = 0.05 s
    mazes = []
    for start, goal, _, _ in runs:
        m = simulation_loop(maze_seed=1).maze
        m.start, m.end = start, goal  # only moves the drawn circles, not the walls
        mazes.append(m)

    h, w = mazes[0].render().shape[:2]
    size = (N_ROWS * (h + GAP) + GAP, N_COLS * (w + GAP) + GAP, 3)
    # stop after the last success: failed runs are cut there (they did run for MAX_STEPS)
    last = max((len(path) for _, _, path, solved in runs if solved), default=300)
    n_frames = last + 40  # 2 s pause at the end
    frames = []
    for t in range(n_frames):
        img = np.full(size, 255, dtype=np.uint8)
        for k, (m, (_, _, path, solved)) in enumerate(zip(mazes, runs)):
            y = GAP + (k // N_COLS) * (h + GAP)
            x = GAP + (k % N_COLS) * (w + GAP)
            if solved and t >= len(path) - 1:  # green frame once the goal is reached
                img[y - 5 : y + h + 5, x - 5 : x + w + 5] = (40, 160, 70)
            elif not solved and t >= last:  # red frame during the final pause
                img[y - 5 : y + h + 5, x - 5 : x + w + 5] = (200, 40, 40)
            marble = path[min(t, len(path) - 1)]
            img[y : y + h, x : x + w] = (m.render(marble) * 255).round()
        frames.append(Image.fromarray(img))

    # one palette for all frames, so the colors don't flicker
    palette = frames[-1].quantize(64)
    frames = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    frames[0].save(OUT, save_all=True, append_images=frames[1:], duration=50, loop=0)
    print("saved", OUT, f"({n_frames * 0.05:.1f} s)")


def make_figure(runs):
    # same grid as the GIF, with the whole path of each run
    fig, axes = plt.subplots(N_ROWS, N_COLS, figsize=(8, 6.6), layout="constrained")
    for ax, (start, goal, path, solved) in zip(axes.flat, runs):
        m = simulation_loop(maze_seed=1).maze
        m.start, m.end = start, goal  # only moves the drawn circles, not the walls
        h, w = m.layout.shape
        ax.imshow(m.render(render_scale=4), extent=(-0.5, w - 0.5, h - 0.5, -0.5))
        rows, cols = np.array(path).T
        ax.plot(cols, rows, color="#0a1e8c", lw=1.3)
        ax.plot(cols[-1], rows[-1], "o", color="#0a1e8c", mec="white", mew=0.8, ms=6)
        ax.set_title(
            f"{(len(path) - 1) * 0.05:.1f} s" if solved else "not reached",
            color="black" if solved else "#c82828",
            fontsize=10,
        )
        ax.axis("off")
    fig.savefig(OUT_STILL, dpi=300)
    print("saved", OUT_STILL)


def main():
    torch.manual_seed(0)
    encoder = Encoder(Latent_dim=32, Action_dim=2, Tilt_dim=2)
    load_checkpoint(encoder, "models/encoder.pt")
    encoder.to(device).eval()
    critic = Critic()
    load_checkpoint(critic, "models/critic.pt")
    critic.to(device).eval()

    corners = [(0, 0), (0, 7), (7, 0), (7, 7)]
    runs = []
    for start, goal in itertools.permutations(corners, 2):
        path, solved = run(encoder, critic, start, goal)
        print(start, "->", goal, "solved" if solved else "FAILED", (len(path) - 1) // 3)
        runs.append((start, goal, path, solved))
    make_gif(runs)
    make_figure(runs)


if __name__ == "__main__":
    main()
