import jax
import jax.numpy as jnp
from jax import grad, jit, vmap, random
import optax
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

# --- CONFIGURATION ---
MAX_NODES = 20
INPUT_IDX = jnp.array([0, 1]) 
BIAS_IDX = 2 
OUTPUT_IDX = MAX_NODES - 1
LEARNING_RATE = 0.05
TRAINING_STEPS = 200 
COMPLEXITY_PENALTY = 5e-6 
POP_SIZE = 40 

# --- 1. THE JAX ENGINE ---
@jit
def forward_pass(weights, adj, x):
    node_values = jnp.zeros(MAX_NODES)
    node_values = node_values.at[INPUT_IDX].set(x)
    node_values = node_values.at[BIAS_IDX].set(1.0)
    for i in range(3, MAX_NODES):
        inflow = jnp.dot(node_values, weights[:, i] * adj[:, i])
        # Use Leaky ReLU: Proven to be the most robust for this architecture.
        node_values = node_values.at[i].set(jax.nn.leaky_relu(inflow))
    return jax.nn.sigmoid(node_values[OUTPUT_IDX])

batch_forward = vmap(forward_pass, in_axes=(None, None, 0))

# --- 2. TRAINING (BACKPROP) ---
def loss_fn(w, adj_mask, batch_X, batch_y):
    preds = batch_forward(w, adj_mask, batch_X)
    preds = jnp.clip(preds, 1e-7, 1 - 1e-7)
    bce = -jnp.mean(batch_y * jnp.log(preds) + (1 - batch_y) * jnp.log(1 - preds))
    penalty = COMPLEXITY_PENALTY * jnp.sum(adj_mask)
    return bce + penalty

@jit
def train_population(adj_batch, weights_batch, X, y):
    def train_single(adj, w_init):
        optimizer = optax.adam(LEARNING_RATE)
        opt_state = optimizer.init(w_init)
        def step_fn(carry, _):
            w, state = carry
            loss, grads = jax.value_and_grad(loss_fn)(w, adj, X, y)
            updates, state = optimizer.update(grads, state)
            w_new = optax.apply_updates(w, updates)
            return (w_new, state), loss
        (w_final, _), losses = jax.lax.scan(step_fn, (w_init, opt_state), None, length=TRAINING_STEPS)
        return w_final, losses[-1]
    return vmap(train_single)(adj_batch, weights_batch)

# --- 3. MUTATION LOGIC ---
def mutate_add_connection(adj, key):
    mask = jnp.triu(jnp.ones((MAX_NODES, MAX_NODES), dtype=bool), k=1)
    candidates = jnp.argwhere((adj == 0) & mask)
    if len(candidates) == 0: return adj, False 
    idx = random.choice(key, candidates)
    return adj.at[idx[0], idx[1]].set(1.0), True

def mutate_add_node(adj, weights, key):
    connections = jnp.argwhere(adj > 0)
    valid_mask = (connections[:, 1] - connections[:, 0]) > 1
    valid_connections = connections[valid_mask]
    if len(valid_connections) == 0: return adj, weights, False
    idx = random.choice(key, valid_connections)
    u, v = idx[0], idx[1]
    w = random.choice(key, jnp.arange(u + 1, v))
    new_adj = adj.at[u, v].set(0.0).at[u, w].set(1.0).at[w, v].set(1.0).at[BIAS_IDX, w].set(1.0)
    old_w = weights[u, v]
    new_weights = weights.at[u, w].set(1.0).at[w, v].set(old_w).at[u, v].set(0.0).at[BIAS_IDX, w].set(random.normal(key)*1.0)
    return new_adj, new_weights, True

def mutate_weights(weights, key):
    return weights + random.normal(key, weights.shape) * 0.1

def mutate_structure(adj, weights, key, stagnant=False):
    k1, k2, k3 = random.split(key, 3)
    r = random.uniform(k1)
    
    # Adaptive Mutation Rate: If stagnant, prioritize structural jumps over weight jittering
    node_prob = 0.4 if stagnant else 0.2
    conn_prob = 0.8 if stagnant else 0.5
    
    if r < node_prob:
        new_adj, new_weights, success = mutate_add_node(adj, weights, k2)
        if not success: new_adj, success = mutate_add_connection(adj, k2); new_weights = weights
    elif r < conn_prob:
        new_adj, success = mutate_add_connection(adj, k2); new_weights = weights
    else:
        new_adj, new_weights = adj, mutate_weights(weights, k3)
    return new_adj, new_weights

def tournament_selection(losses, key, k=3):
    candidates = random.choice(key, jnp.arange(POP_SIZE), shape=(k,), replace=False)
    return candidates[np.argmin(np.array(losses)[candidates])]

# --- 4. DATASET GENERATION ---
def get_dataset(name="circle", n=400):
    key = random.PRNGKey(42)
    pts = random.uniform(key, (n, 2), minval=-1.5, maxval=1.5)
    if name == "circle":
        dist = jnp.linalg.norm(pts, axis=1)
        labels = ((dist > 0.5) & (dist < 1.0)).astype(jnp.float32)
    elif name == "xor":
        labels = ((pts[:, 0] > 0) ^ (pts[:, 1] > 0)).astype(jnp.float32)
    elif name == "spiral":
        k_spiral = random.PRNGKey(101)
        theta = jnp.sqrt(random.uniform(k_spiral, (n,))) * 3.5 * jnp.pi
        pts = jnp.concatenate([jnp.stack([theta * jnp.cos(theta), theta * jnp.sin(theta)], 1), 
                               jnp.stack([(theta+jnp.pi) * jnp.cos(theta), (theta+jnp.pi) * jnp.sin(theta)], 1)], 0) / 10.0
        labels = jnp.concatenate([jnp.zeros(n), jnp.ones(n)], 0)
        perm = random.permutation(k_spiral, 2*n); pts, labels = pts[perm], labels[perm]
    return pts, labels

# --- 5. VISUALIZATION ---
def visualize_results(final_adj, final_weights, X, y, loss_history, conn_history, task_name):
    fig = plt.figure(figsize=(18, 5))
    ax1 = fig.add_subplot(131); ax1.plot(loss_history); ax1.set_title(f'Fitness ({task_name})')
    ax2 = fig.add_subplot(132); grid = jnp.linspace(-1.6, 1.6, 100); xx, yy = jnp.meshgrid(grid, grid)
    preds = batch_forward(final_weights, final_adj, jnp.c_[xx.ravel(), yy.ravel()])
    ax2.contourf(xx, yy, preds.reshape(100, 100), cmap='RdYlBu', alpha=0.6)
    ax2.scatter(X[:, 0], X[:, 1], c=y, cmap='RdYlBu', edgecolors='white', s=20); ax2.set_title('Decision Boundary')
    ax3 = fig.add_subplot(133); G = nx.DiGraph(); rows, cols = np.where(final_adj > 0)
    active = set(rows.tolist() + cols.tolist() + [0, 1, BIAS_IDX, OUTPUT_IDX])
    pos = {n: (0 if n in [0,1,BIAS_IDX] else 2 if n==OUTPUT_IDX else 1, -n) for n in active}
    for r, c in zip(rows, cols): G.add_edge(r, c)
    nx.draw(G, pos, ax=ax3, with_labels=True, node_color='lightgray'); ax3.set_title(f'Topology ({len(rows)} Conns)')
    plt.tight_layout(); plt.savefig(f'neat_result_{task_name}.png')

# --- 6. EXECUTION ---
def run_experiment(task="xor", generations=100):
    print(f"\n--- Starting Experiment: {task.upper()} ---")
    X, y = get_dataset(task); key = random.PRNGKey(0)
    
    # INITIALIZATION DIVERSITY: Start with random architectures
    population_adj, population_weights = [], []
    for i in range(POP_SIZE):
        key, k_init = random.split(key)
        a = jnp.zeros((MAX_NODES, MAX_NODES)).at[0, OUTPUT_IDX].set(1.0).at[1, OUTPUT_IDX].set(1.0).at[BIAS_IDX, OUTPUT_IDX].set(1.0)
        # Add 1-3 random connections initially
        for _ in range(random.randint(k_init, (), 1, 4)):
            key, k_conn = random.split(key); a, _ = mutate_add_connection(a, k_conn)
        population_adj.append(a)
        # Stronger initialization (1.0), but ensure Output bias starts at 0 (neutral)
        w = random.normal(random.PRNGKey(i), (MAX_NODES, MAX_NODES)) * 1.0
        w = w.at[BIAS_IDX, OUTPUT_IDX].set(0.0)
        population_weights.append(w)
    
    best_overall_loss, best_adj, best_weights = float('inf'), None, None
    loss_history, conn_history, stagnant_count = [], [], 0

    for gen in range(1, generations + 1):
        batch_w_trained, batch_losses = train_population(jnp.stack(population_adj), jnp.stack(population_weights), X, y)
        losses_np = np.array(batch_losses); best_gen_idx = np.argmin(losses_np)
        
        if losses_np[best_gen_idx] < best_overall_loss - 1e-5:
            best_overall_loss, best_adj, best_weights = losses_np[best_gen_idx], population_adj[best_gen_idx], batch_w_trained[best_gen_idx]
            stagnant_count = 0
        else:
            stagnant_count += 1
        
        is_stagnant = stagnant_count > 10
        new_adj, new_weights = [best_adj], [best_weights]
        
        # SHOCK THERAPY: Multi-pronged attack on stagnation
        if is_stagnant:
            print(f"!!! STAGNATION (Gen {gen}) - APPLYING SHOCK THERAPY !!!")
            
            # 1. Seismic Weight Shift (Jump out of local weight minima)
            # Create clones of best but with HUGE noise
            for _ in range(POP_SIZE // 3):
                key, k_noise = random.split(key)
                new_adj.append(best_adj)
                # std=2.0 is massive, forcing it to a new region
                noise = random.normal(k_noise, best_weights.shape) * 2.0 
                new_weights.append(best_weights + noise)

            # 2. Forced Structural Evolution (Jump out of topological minima)
            # Force clones to mutate structure TWICE immediately
            for _ in range(POP_SIZE // 3):
                key, k_mut1, k_mut2 = random.split(key, 3)
                a, w = mutate_structure(best_adj, best_weights, k_mut1) # Mutate once
                a, w = mutate_structure(a, w, k_mut2) # Mutate twice
                new_adj.append(a); new_weights.append(w)

            # 3. Fresh Blood (Total Reset for remainder)
            # Standard random initialization
            while len(new_adj) < POP_SIZE:
                key, k_init = random.split(key)
                a = jnp.zeros((MAX_NODES, MAX_NODES)).at[0, OUTPUT_IDX].set(1.0).at[1, OUTPUT_IDX].set(1.0).at[BIAS_IDX, OUTPUT_IDX].set(1.0)
                for _ in range(random.randint(k_init, (), 1, 5)):
                    key, k_conn = random.split(key); a, _ = mutate_add_connection(a, k_conn)
                new_adj.append(a)
                # Stronger initialization (1.0) to ensure active gradients
                new_weights.append(random.normal(key, (MAX_NODES, MAX_NODES)) * 1.0)
            
            # Reset counter so we give the new mutants time to optimize
            stagnant_count = 0
            
        else:
            # Normal Evolution (Tournament)
            for _ in range(POP_SIZE - 1):
                key, k_t, k_m = random.split(key, 3)
                p_idx = tournament_selection(losses_np, k_t)
                c_a, c_w = mutate_structure(population_adj[p_idx], batch_w_trained[p_idx], k_m, stagnant=False)
                new_adj.append(c_a); new_weights.append(c_w)
        
        population_adj, population_weights = new_adj, new_weights
        if gen % 10 == 0: 
            print(f"Gen {gen} | Loss: {best_overall_loss:.5f} | Conn: {int(jnp.sum(best_adj))}")
        loss_history.append(best_overall_loss); conn_history.append(int(jnp.sum(best_adj)))
    
    visualize_results(best_adj, best_weights, X, y, loss_history, conn_history, task)

if __name__ == "__main__":

    for t in ["xor", "circle", "spiral"]: run_experiment(t, generations=200)
