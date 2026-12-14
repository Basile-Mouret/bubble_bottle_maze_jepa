from model import *
from mpc import plot_goal_dist
from sim import *

# créer une fonction qui veut pour chaque position voir ou va etre le prochain état, et plot le vecteur vitesse (ou déplacement) sur le maze a la bonne position

def plot_embedded_velocity_map(tilt, nb_spawns_row, nb_spawns_col, action=(0.0, 0.0)):
    model_path = "models/model_embed_action_bigger_pred.pt"
    
    Latent_dim = 32

    encoder = Encoder(Latent_dim=Latent_dim, Action_dim=2, Tilt_dim=2)
    load_checkpoint(encoder, model_path)
    encoder.to(device)
    encoder.eval()

    simu = simulation_loop(maze_seed=1)
    
    start_pos = []
    
    for i in range(nb_spawns_row):
        for j in range(nb_spawns_col):
            x = i*simu.maze.layout.shape[0]/(nb_spawns_row-1)
            y = j*simu.maze.layout.shape[1]/(nb_spawns_col-1)
            pos = np.array([x, y])
            r = simu.maze.marble_radius + simu.maze.wall_thickness / 2
            closest = np.clip(pos, simu.walls[:, 0], simu.walls[:, 1])
            if np.linalg.norm(pos - closest, axis=1).min() >= r:
                start_pos.append((x, y))
            
    
    # on fait la liste des vecteurs vitesse pour chaque position de départ
    velocity_vectors = []
    for pos in start_pos:
        row, col = pos
        state = [0, row, col, 0, 0, 0, 0, 0, 0]
        simu.state = np.array(state, dtype=float)
        frame = (
            torch.as_tensor(simu.snapshot(), dtype=torch.float32, device=device) / 255
        )
        stack = frame.expand(3, -1, -1)[None]  # (1, 3, 130, 130) copy the frame 3 times for the predictor to work
        tilt_tensor = (
            torch.tensor([tilt], dtype=torch.float32, device=device) / 0.1
        )  # same scaling as training
        with torch.no_grad():
            embedding = encoder.encode(stack, tilt_tensor)        
            next_embedding = encoder.step(embedding, torch.tensor([action], dtype=torch.float32, device=device))
        
        # compute the difference in latent space
        velocity_vector = next_embedding - embedding
        velocity_vectors.append(velocity_vector.squeeze(0))  # remove the batch dimension
    
    # on fait la PCA pour réduire à 2 dimensions
    vectors = torch.stack(velocity_vectors)
    vectors_centered = vectors - vectors.mean(dim=0)
    _, _, Vh = torch.linalg.svd(vectors_centered, full_matrices=False)
    velocity_vectors_2d = (vectors @ Vh[:2].T).detach().cpu().numpy()
    velocity_vectors_norm = np.linalg.norm(velocity_vectors_2d, axis=1)
    velocity_vectors_2d = velocity_vectors_2d / velocity_vectors_norm[:, np.newaxis]  * 4 # normalize the vectors for plotting / scale them for better visibility
    
    Y = np.array([pos[0] for pos in start_pos])

    height = simu.maze.layout.shape[0]
    Y_flipped = (height - 1) - Y
    
    q = plt.quiver([pos[1] for pos in start_pos], 
                Y_flipped, 
                velocity_vectors_2d[:, 0], 
                velocity_vectors_2d[:, 1], 
                velocity_vectors_norm, 
                angles='xy', scale_units='xy', scale=1)
    plt.colorbar(q, label='Velocity magnitude')
    plt.show()


def plot_velocity_map(tilt, nb_spawns_row, nb_spawns_col, action=(0.0, 0.0)):
    # on spawn toutes les positions avec tilt 0 (pas dans un mur)
    # on encode chaque position
    # on regarde si on est dans un mur en faisant un timestep avec tilt 0; normalement la fonction timestepping devrait nous sortir du mur si on est dans un mur
    # on prédit le prochain etat avec le tilt choisi
    # on fait la différence dans l'espace latent entre l'état courant et l'état prédit
    # on fait la pca et on garde les 2 premières dimensions
    # on plot un vecteur à la position de départ avec la direction et la norme du vecteur vitesse
    model_path = "models/model_embed_action_bigger_pred.pt"
    
    Latent_dim = 32

    encoder = Encoder(Latent_dim=Latent_dim, Action_dim=2, Tilt_dim=2)
    load_checkpoint(encoder, model_path)
    encoder.to(device)
    encoder.eval()

    simu = simulation_loop(maze_seed=1)
    
    start_pos = []
    
    for i in range(nb_spawns_row):
        for j in range(nb_spawns_col):
            x = i*simu.maze.layout.shape[0]/(nb_spawns_row-1)
            y = j*simu.maze.layout.shape[1]/(nb_spawns_col-1)
            pos = np.array([x, y])
            r = simu.maze.marble_radius + simu.maze.wall_thickness / 2
            closest = np.clip(pos, simu.walls[:, 0], simu.walls[:, 1])
            if np.linalg.norm(pos - closest, axis=1).min() >= r:
                start_pos.append((x, y))
            
    
    # on fait la liste des vecteurs vitesse pour chaque position de départ
    velocity_vectors = []
    for pos in start_pos:
        row, col = pos
        state = [0, row, col, 0, 0, 0, 0, 0, 0]
        simu.state = np.array(state, dtype=float)
        frame = (
            torch.as_tensor(simu.snapshot(), dtype=torch.float32, device=device) / 255
        )
        stack = frame.expand(3, -1, -1)[None]  # (1, 3, 130, 130) copy the frame 3 times for the predictor to work
        tilt_tensor = (
            torch.tensor([tilt], dtype=torch.float32, device=device) / 0.1
        )  # same scaling as training
        with torch.no_grad():
            embedding = encoder.encode(stack, tilt_tensor)        
            next_embedding = encoder.step(embedding, torch.tensor([action], dtype=torch.float32, device=device))
        
        # compute the difference in latent space
        velocity_vector = next_embedding - embedding
        velocity_vectors.append(velocity_vector.squeeze(0))  # remove the batch dimension
    
    # on fait la PCA pour réduire à 2 dimensions
    vectors = torch.stack(velocity_vectors)
    vectors_centered = vectors - vectors.mean(dim=0)
    _, _, Vh = torch.linalg.svd(vectors_centered, full_matrices=False)
    velocity_vectors_2d = (vectors @ Vh[:2].T).detach().cpu().numpy()
    velocity_vectors_norm = np.linalg.norm(velocity_vectors_2d, axis=1)
    velocity_vectors_2d = velocity_vectors_2d / velocity_vectors_norm[:, np.newaxis]  * 4 # normalize the vectors for plotting / scale them for better visibility
    
    Y = np.array([pos[0] for pos in start_pos])
    V = velocity_vectors_2d[:, 1]

    height = simu.maze.layout.shape[0]
    Y_flipped = (height - 1) - Y
    
    q = plt.quiver([pos[1] for pos in start_pos], 
                Y_flipped, 
                velocity_vectors_2d[:, 0], 
                -V, 
                velocity_vectors_norm, 
                angles='xy', scale_units='xy', scale=1)
    plt.colorbar(q, label='Velocity magnitude')
    plt.show()




""" if __name__ == "__main__":
    plot_velocity_field((1,0), 100, 100, action=(0.0, 0.0)) """