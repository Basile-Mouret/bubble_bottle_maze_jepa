# first lets define the state
# maze definition
# nxn matrix where 0 empty and 1 is a wall
# position
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb


class maze:
    def __init__(
        self, size, start, sim_resolution, wall_thickness=2, openness=0.0, seed=None
    ) -> None:
        # resolution: pixels per cell (cell pitch)
        # wall_thickness: wall width in pixels
        # openness: probability of removing each remaining interior wall after generation
        rng_maze = np.random.default_rng(seed)
        self.start = start
        self.size = size
        self.sim_resolution = sim_resolution
        self.wall_thickness = wall_thickness
        self.openness = openness
        # self.layout = np.zeros(size)

        # maze generation using the Prim's algorithm
        # from https://en.wikipedia.org/wiki/File:MAZE_30x20_Prim.ogv

        v = np.zeros(self.size[0] * self.size[1])
        w = np.ones(self.size[0] * self.size[1] * 2)
        e = [[] for _ in range(self.size[0] * self.size[1])]

        for i in range(self.size[0]):
            for j in range(self.size[1]):
                k = i * self.size[1] + j
                if i > 0:
                    e[k].append((k, (i - 1) * self.size[1] + j))
                if j > 0:
                    e[k].append((k, i * self.size[1] + j - 1))
                if i < self.size[0] - 1:
                    e[k].append((k, (i + 1) * self.size[1] + j))
                if j < self.size[1] - 1:
                    e[k].append((k, i * self.size[1] + j + 1))

        # starting coords
        k = self.start[0] * self.size[1] + self.start[1]
        v[k] = 1
        frontier = e[k].copy()
        last_carved = k

        while frontier:
            z = frontier.pop(rng_maze.integers(len(frontier)))
            a = z[0]
            b = z[1]
            if v[b] == 0:
                aa = min(a, b)
                bb = max(a, b)
                if bb - aa == 1:
                    w[2 * aa] = 0
                else:
                    w[2 * aa + 1] = 0
                for k in e[b]:
                    if v[k[1]] == 0:
                        frontier.append(k)
                v[b] = 1
                last_carved = b
        self.end = (last_carved // self.size[1], last_carved % self.size[1])

        # knock out extra interior walls to open up the maze
        rows, cols = self.size
        for i in range(rows):
            for j in range(cols):
                k = i * cols + j
                if j < cols - 1 and w[2 * k] == 1 and rng_maze.random() < openness:
                    w[2 * k] = 0
                if i < rows - 1 and w[2 * k + 1] == 1 and rng_maze.random() < openness:
                    w[2 * k + 1] = 0

        # wall segments on the grid lines
        # H[r, j]: horizontal wall on grid line r, spanning column j
        # V[i, c]: vertical wall on grid line c, spanning row i
        H = np.zeros((rows + 1, cols), dtype=bool)
        V = np.zeros((rows, cols + 1), dtype=bool)
        H[0, :] = True
        H[rows, :] = True
        V[:, 0] = True
        V[:, cols] = True

        for i in range(rows):
            for j in range(cols):
                k = i * cols + j
                if j < cols - 1:
                    V[i, j + 1] = w[2 * k] == 1
                if i < rows - 1:
                    H[i + 1, j] = w[2 * k + 1] == 1

        # walls as line segments in cell units, (x, y) = (column, row), for physics
        self.H = H
        self.V = V
        self.walls = [((j, r), (j + 1, r)) for r, j in zip(*np.nonzero(H))]
        self.walls += [((c, i), (c, i + 1)) for i, c in zip(*np.nonzero(V))]

        # rasterize with thin walls
        res, t = sim_resolution, wall_thickness
        img = np.zeros((rows * res + t, cols * res + t))
        for r, j in zip(*np.nonzero(H)):
            img[r * res : r * res + t, j * res + t : (j + 1) * res] = 1
        for i, c in zip(*np.nonzero(V)):
            img[i * res + t : (i + 1) * res, c * res : c * res + t] = 1

        # corner posts, only where at least one wall touches them (no floating dots)
        for r in range(rows + 1):
            for c in range(cols + 1):
                touched = (
                    (c > 0 and H[r, c - 1])
                    or (c < cols and H[r, c])
                    or (r > 0 and V[r - 1, c])
                    or (r < rows and V[r, c])
                )
                if touched:
                    img[r * res : r * res + t, c * res : c * res + t] = 1

        # start and end: circles of radius 6 px centered in their cells
        self.goal_radius = 6
        self.marble_radius = 3
        draw_circle(img, self.cell_center(self.start), self.goal_radius, 2)
        draw_circle(img, self.cell_center(self.end), self.goal_radius, 3)

        self.layout = img

    def cell_center(self, cell):
        # pixel (row, col) of the center of a cell's free interior
        i, j = cell
        offset = (self.sim_resolution + self.wall_thickness) / 2 - 0.5
        return (i * self.sim_resolution + offset, j * self.sim_resolution + offset)

    def render(self, marble_coords=None, render_scale=2, edge_softness=1.0):
        # RGB image at render_scale x the sim resolution
        # marble_coords: (row, col) of the marble center in sim pixels, floats allowed,
        # None: no marble
        # edge_softness: width of the circles' fuzzy edge, in sim pixels
        # red values are spread out so the red channel alone separates everything,
        # with the largest gap around the marble
        bg_color = "#f5d3a8"  # red 245
        wall_color = "#646464"  # red 100
        start_color = "#c8e04a"  # red 200
        end_color = "#96140a"  # red 150
        marble_color = "#0a1e8c"  # red 10

        R = render_scale
        # walls: upscale the sim wall mask exactly, so edges stay sharp
        wall_mask = (self.layout == 1).repeat(R, axis=0).repeat(R, axis=1)
        img = np.empty(wall_mask.shape + (3,))
        img[:] = to_rgb(bg_color)
        img[wall_mask] = to_rgb(wall_color)

        # circles: drawn directly at render resolution with a soft edge
        circles = [
            (self.cell_center(self.start), self.goal_radius, start_color),
            (self.cell_center(self.end), self.goal_radius, end_color),
        ]
        if marble_coords is not None:
            circles.append((marble_coords, self.marble_radius, marble_color))
        for center, radius, color in circles:
            # center of sim pixel p is at render pixel p*R + (R-1)/2
            c = (center[0] * R + (R - 1) / 2, center[1] * R + (R - 1) / 2)
            alpha = soft_circle(img.shape[:2], c, radius * R, edge_softness * R)
            img = (
                img * (1 - alpha[..., None])
                + np.array(to_rgb(color)) * alpha[..., None]
            )
        return img

    def show_maze(
        self,
        marble_coords=None,
        render_scale=2,
        edge_softness=1.0,
        BFS_dict=None,
        save_path=None,
    ):
        # BFS_dict: {(i, j) cell: distance}, drawn as one colored circle per cell
        h, w = self.layout.shape
        plt.imshow(
            self.render(marble_coords, render_scale, edge_softness),
            extent=(-0.5, w - 0.5, h - 0.5, -0.5),  # axes in sim pixels
        )
        if BFS_dict:
            Y, X = zip(*[self.cell_center(cell) for cell in BFS_dict])
            plt.scatter(X, Y, c=list(BFS_dict.values()), s=120, edgecolors="k")
            plt.colorbar(label="BFS distance to goal (cells)")
        plt.axis("off")
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.show()

    def get_dists_BFS(self, root):
        queue = [root]
        explored = {root: 0}
        d = 0
        while queue:
            v = queue.pop(0)
            d = explored[v] + 1
            # no goal
            # get all the next cells +-1 / walls
            v_neighbors = []
            # above
            if not self.H[v[0], v[1]]:
                v_neighbors.append((v[0] - 1, v[1]))
            # below
            if not self.H[v[0] + 1, v[1]]:
                v_neighbors.append((v[0] + 1, v[1]))
            # left
            if not self.V[v[0], v[1]]:
                v_neighbors.append((v[0], v[1] - 1))
            # right
            if not self.V[v[0], v[1] + 1]:
                v_neighbors.append((v[0], v[1] + 1))
            for w in v_neighbors:
                if w not in explored:
                    explored[w] = d
                    queue.append(w)
        return explored


class simulation_loop:
    def __init__(
        self,
        maze_res=(8, 8),
        sim_res_mult=16,
        render_res_mult=2,
        start_coords=(0, 0),
        maze_seed=None,
    ) -> None:
        max_torque = 1  # to adapt
        self.maze = maze(
            maze_res,
            start_coords,
            sim_res_mult,
            wall_thickness=2,
            openness=0.2,
            seed=maze_seed,
        )
        self.angle_limit = 0.1
        self.torque_limit = (-max_torque, max_torque)

        # state = [t, x, y, theta, phi, x_dot, y_dot, theta_dot, phi_dot]
        self.state = np.array(
            [0, *self.maze.cell_center(start_coords), 0, 0, 0, 0, 0, 0], dtype=float
        )
        self.state_history = [self.state.copy()]

        res, thick = self.maze.sim_resolution, self.maze.wall_thickness
        self.walls = np.array(self.maze.walls)[:, :, ::-1] * res + (thick - 1) / 2

    def timestepping(self, u, dt=0.01):
        # TODO define coefficients correctly
        g = 5000.0  # gravity constant

        max_tilt_speed = 0.2
        c = 50.0  # rotation damping
        inv_I = c * max_tilt_speed / self.torque_limit[1]  # internia

        c_rr = 0.005  # rolling friction coefficient

        # u = (torque_theta, torque_phi) being the controls
        torque = np.clip(u, *self.torque_limit)

        # this should be rewritten correctly using tuples
        t, x, y, theta, phi, x_dot, y_dot, theta_dot, phi_dot = self.state

        coords = np.array([x, y])
        vel = np.array([x_dot, y_dot])
        angles = np.array([theta, phi])
        angular_vel = np.array([theta_dot, phi_dot])

        t += dt

        vel += dt * 5 / 7 * g * np.sin(angles)
        speed = np.linalg.norm(vel)
        drop = dt * 5 / 7 * c_rr * g
        vel = np.zeros(2) if speed <= drop else vel * (1 - drop / speed)
        # update coords, TODO check collisions
        # check if the line (coords, coords_next) intersects with a or multiple walls
        coords += dt * vel

        r = self.maze.marble_radius + self.maze.wall_thickness / 2
        restitution = 0.5

        for _ in range(5):  # several passes for corners
            closest = np.clip(
                coords, self.walls[:, 0], self.walls[:, 1]
            )  # closest point on every wall
            dist = np.linalg.norm(coords - closest, axis=1)
            k = np.argmin(dist)
            if dist[k] >= r - 1e-9 or dist[k] == 0:
                break
            n = (coords - closest[k]) / dist[k]  # from wall to marble
            coords = closest[k] + r * n
            vel_n = np.dot(vel, n)
            if vel_n < 0:  # only bounce if moving towards the wall
                vel = vel - (1 + restitution) * vel_n * n

        # if it does, we need to find collision point simple as it is circle/line then compute how much the wall absorbs, how much energy stays as momentum and how the ball is reflected. this should be put in a for loop until no more walls are crossed or the marble stays put.

        # too much for this simple simulation, lets just check if the marble is inside a wall after dt, and push it out + apply bounce if its the case

        angular_vel = (angular_vel + dt * inv_I * torque) / (1 + dt * c)

        angles = angles + dt * angular_vel

        # clip angles and if set angular vel to 0 if attained
        if abs(angles[0]) >= self.angle_limit:
            angular_vel[0] = 0
        if abs(angles[1]) >= self.angle_limit:
            angular_vel[1] = 0

        angles = np.clip(angles, -self.angle_limit, self.angle_limit)

        self.state = np.array([t, *coords, *angles, *vel, *angular_vel])
        self.state_history.append(self.state.copy())

    def plot_state(self):
        self.maze.show_maze((self.state[1], self.state[2]))

    def animate(self, interval_ms=20):
        # replay state_history, one timestep per frame
        # space: play/pause, left/right: step one frame, r: restart
        hist = np.array(self.state_history)
        h, w = self.maze.layout.shape

        fig, ax = plt.subplots()
        # background drawn once (marble placed off the board), axes in sim pixels
        ax.imshow(self.maze.render((-100, -100)), extent=(-0.5, w - 0.5, h - 0.5, -0.5))
        ax.plot(hist[:, 2], hist[:, 1], lw=0.8, alpha=0.4, color="#0a1e8c")  # full path
        marble = plt.Circle((0, 0), self.maze.marble_radius, color="#0a1e8c")
        ax.add_patch(marble)
        view = {"frame": 0, "playing": True}

        def go_to(frame):
            view["frame"] = int(np.clip(frame, 0, len(hist) - 1))
            t, x, y, theta, phi, x_dot, y_dot = hist[view["frame"], :7]
            marble.center = (y, x)  # matplotlib wants (column, row)
            ax.set_title(
                f"step {view['frame']}  t={t:.2f}s\n"
                f"tilt=({theta:.3f}, {phi:.3f})  vel=({x_dot:.0f}, {y_dot:.0f})"
            )
            fig.canvas.draw_idle()

        def on_timer():
            if view["playing"]:
                go_to(view["frame"] + 1)

        def on_key(event):
            if event.key == " ":
                view["playing"] = not view["playing"]
            elif event.key in ("left", "right"):
                view["playing"] = False
                go_to(view["frame"] + (1 if event.key == "right" else -1))
            elif event.key == "r":
                go_to(0)

        fig.canvas.mpl_connect("key_press_event", on_key)
        timer = fig.canvas.new_timer(interval=interval_ms)
        timer.add_callback(on_timer)
        go_to(0)
        timer.start()
        plt.axis("off")
        plt.show()

    def reset(self, rng_action):
        "changes to a random state, keeps the same maze"
        r = self.maze.marble_radius + self.maze.wall_thickness / 2
        while True:
            coords = rng_action.uniform((0, 0), self.maze.layout.shape)
            closest = np.clip(coords, self.walls[:, 0], self.walls[:, 1])
            if np.linalg.norm(coords - closest, axis=1).min() >= r:
                break
        vel = rng_action.uniform(-150, 150, 2)
        angles = rng_action.uniform(-self.angle_limit, self.angle_limit, 2)
        self.state = np.array([0, *coords, *angles, *vel, 0, 0])
        self.state_history = [self.state.copy()]

    def snapshot(self):
        img = self.maze.render(self.state[1:3], render_scale=1)
        return (img[..., 0] * 255).round().astype(np.uint8)

    def record_training(
        self, action_seed, n_episodes=100, n_frames=50, steps_per_frame=5
    ):
        rng_action = np.random.default_rng(action_seed)
        images, states, actions = [], [], []
        for _ in range(n_episodes):
            self.reset(rng_action)
            ep_images, ep_states, ep_actions = [self.snapshot()], [self.state], []

            while len(ep_actions) < n_frames:
                u = rng_action.uniform(*self.torque_limit, 2)
                hold = min(rng_action.integers(2, 6), n_frames - len(ep_actions))
                for _ in range(hold):
                    for _ in range(steps_per_frame):
                        self.timestepping(u)
                    ep_images.append(self.snapshot())
                    ep_states.append(self.state)
                    ep_actions.append(u)
            images.append(ep_images)
            states.append(ep_states)
            actions.append(ep_actions)
        return np.array(images), np.array(states), np.array(actions)


def soft_circle(shape, center, radius, softness):
    # coverage in [0, 1]: 1 inside, 0 outside, a linear ramp `softness` px wide at the edge
    rr, cc = np.ogrid[: shape[0], : shape[1]]
    d = np.sqrt((rr - center[0]) ** 2 + (cc - center[1]) ** 2)
    return np.clip((radius - d) / max(softness, 1e-6) + 0.5, 0.0, 1.0)


def draw_circle(img, center, radius, value):
    # set every pixel whose center lies within `radius` of `center` (row, col) to `value`
    rr, cc = np.ogrid[: img.shape[0], : img.shape[1]]
    mask = (rr - center[0]) ** 2 + (cc - center[1]) ** 2 <= radius**2
    img[mask] = value


def main():
    rng_action = np.random.default_rng(42)
    sim = simulation_loop(maze_seed=1)
    bfs_dict = sim.maze.get_dists_BFS(sim.maze.end)
    sim.maze.show_maze(
        render_scale=1,
        BFS_dict=bfs_dict,
        save_path="report/chapters/assets/dist_bfs.png",
    )
    # for _ in range(10):
    #     u = rng_action.uniform(*sim.torque_limit, 2)
    #     for _ in range(5):
    #         for _ in range(5):
    #             sim.timestepping(u)
    # sim.animate()


if __name__ == "__main__":
    main()
