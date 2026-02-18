import jax
import jax.numpy as jnp
from jax import grad, jit, vmap, random
from functools import partial
import optax
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import sys
import os

# Add evojax to path to allow importing the task
sys.path.insert(0, os.path.join(os.getcwd(), 'evojax'))
from evojax.task.slimevolley import SlimeVolley

# --- CONFIGURATION ---
MAX_NODES = 48
INPUT_IDX = jnp.arange(12) 
BIAS_IDX = 12 
OUTPUT_IDX = jnp.arange(MAX_NODES - 3, MAX_NODES) # 3 outputs: forward, backward, jump
START_HIDDEN_IDX = 13
LEARNING_RATE = 0.05
TRAINING_STEPS = 0 
COMPLEXITY_PENALTY = 0.001 
POP_SIZE = 128 

# --- 1. THE JAX ENGINE ---
@jit
def forward_pass(weights, adj, x):
    node_values = jnp.zeros(MAX_NODES)
    node_values = node_values.at[INPUT_IDX].set(x)
    node_values = node_values.at[BIAS_IDX].set(1.0)
    # Sequential update to handle DAG structure
    for i in range(START_HIDDEN_IDX, MAX_NODES):
        inflow = jnp.dot(node_values, weights[:, i] * adj[:, i])
        node_values = node_values.at[i].set(jax.nn.leaky_relu(inflow))
    return node_values[OUTPUT_IDX]

# Vectorize over population members and their respective observations
batch_forward = vmap(forward_pass, in_axes=(0, 0, 0))

# --- 2. EVALUATION (RL FITNESS) ---
task = SlimeVolley(test=False)
optimizer = optax.adam(learning_rate=0.01)

@partial(jit, static_argnums=(6,))
def train_mutation(weights_batch, adj_batch, key, hit_reward_weight, net_reward_weight, prox_reward_weight, stationary_opp=False):
    keys = random.split(key, POP_SIZE)
    init_state = task.reset(keys)
    
    def batch_loss_fn(weights, adj, start_state):
        def env_step(carry, _):
            prev_state, total_log_prob, total_reward = carry
            
            # --- Obs Transform (Batch) ---
            obs = prev_state.obs * 10.0
            rel_obs = jnp.zeros_like(obs)
            rel_obs = rel_obs.at[:, 2:4].set(obs[:, 2:4] / 20.0)
            rel_obs = rel_obs.at[:, 4].set((obs[:, 4] - obs[:, 0]) / 24.0)
            rel_obs = rel_obs.at[:, 5].set((obs[:, 5] - obs[:, 1]) / 24.0)
            rel_obs = rel_obs.at[:, 6:8].set(obs[:, 6:8] / 20.0)
            rel_obs = rel_obs.at[:, 8].set((obs[:, 8] - obs[:, 0]) / 24.0)
            rel_obs = rel_obs.at[:, 9].set((obs[:, 9] - obs[:, 1]) / 24.0)
            rel_obs = rel_obs.at[:, 10:12].set(obs[:, 10:12] / 20.0)
            
            # --- Forward (Logits) ---
            logits = batch_forward(weights, adj, rel_obs)
            
            # --- Stochastic Action Sampling ---
            # Use the key from the first agent to generate random numbers for everyone
            # This is valid because we want uncorrelated noise across the batch, 
            # and random.uniform(..., shape=...) does exactly that.
            key_step = prev_state.key[0] 
            
            u = random.uniform(key_step, shape=logits.shape)
            p = jax.nn.sigmoid(logits)
            action = jnp.where(u < p, 1.0, 0.0)
            
            # --- Log Prob ---
            log_prob = jnp.sum(action * jax.nn.log_sigmoid(logits) + (1.0 - action) * jax.nn.log_sigmoid(-logits), axis=1)
            
            # --- Curriculum ---
            cur_game = prev_state.game_state
            if stationary_opp:
                 cur_game = cur_game.replace(
                    action_left_flag=jnp.ones(POP_SIZE, dtype=jnp.int32),
                    action_left=jnp.zeros((POP_SIZE, 3))
                )
                 prev_state = prev_state.replace(game_state=cur_game)

            # --- Step Env ---
            # Note: task.step splits keys itself. We passed 'prev_state'. 
            # If we used its key for sampling, we shouldn't reuse 'prev_state' directly?
            # Actually, reusing the key for sampling AND env step is correlation.
            # Fix: Update prev_state with new key before passing to task.step?
            # task.step: next_key, key = random.split(state.key).
            # So if we used state.key, we are correlated.
            # Solution: Manually advance key.
            # prev_state = prev_state.replace(key=keys_split[:, 1])
            state, reward, done = task.step(prev_state, action)
            
            # --- Reward Calc (Same as Eval) ---
            reward += 0.001
            reward *= 10.0
            
            ball_x = state.game_state.ball.x
            ball_y = state.game_state.ball.y
            agent_x = state.game_state.agent_right.x
            agent_y = state.game_state.agent_right.y
            d2 = (ball_x - agent_x)**2 + (ball_y - agent_y)**2
            dist = jnp.sqrt(d2)
            
            reward += jnp.where(d2 <= 4.5, hit_reward_weight, 0.0)
            reward += (1.0 / (1.0 + dist)) * prox_reward_weight
            
            prev_ball_x = prev_state.game_state.ball.x
            prev_ball_y = prev_state.game_state.ball.y
            prev_agent_x = prev_state.game_state.agent_right.x
            prev_agent_y = prev_state.game_state.agent_right.y
            prev_d2 = (prev_ball_x - prev_agent_x)**2 + (prev_ball_y - prev_agent_y)**2
            prev_dist = jnp.sqrt(prev_d2)
            ball_approaching = prev_dist - dist
            reward += jnp.where(ball_approaching > 0, 0.05, 0.0)
            
            reward -= jnp.abs(agent_x) * 0.001
            
            prev_ball_x_val = prev_state.game_state.ball.x
            curr_ball_x = state.game_state.ball.x
            crossed_net = (prev_ball_x_val > 0) & (curr_ball_x < 0)
            reward += jnp.where(crossed_net, net_reward_weight, 0.0)
            
            return (state, total_log_prob + log_prob, total_reward + reward), None

        # Run short training episode (300 steps)
        (final_state, final_log_probs, final_rewards), _ = jax.lax.scan(env_step, (start_state, jnp.zeros(POP_SIZE), jnp.zeros(POP_SIZE)), None, length=300)
        
        # REINFORCE Loss: - sum(Reward * LogProb)
        # Stop gradient on reward to prevent diff through env
        loss = -jnp.sum(jax.lax.stop_gradient(final_rewards) * final_log_probs)
        return loss

    # Compute Gradients
    grads = grad(batch_loss_fn)(weights_batch, adj_batch, init_state)
    
    # Update Weights (One Step Adam)
    opt_state = vmap(optimizer.init)(weights_batch)
    updates, new_opt_state = vmap(optimizer.update)(grads, opt_state, weights_batch)
    new_weights = optax.apply_updates(weights_batch, updates)
    
    return new_weights

@partial(jit, static_argnums=(6,))
def evaluate_population(adj_batch, weights_batch, key, hit_reward_weight, net_reward_weight, prox_reward_weight, stationary_opp=False):
    keys = random.split(key, POP_SIZE)
    state = task.reset(keys)
    
    def body_fn(carry, _):
        prev_state, total_reward = carry
        
        # --- Transform and Normalize to Relative Coordinates ---
        # Raw obs: [x, y, vx, vy, bx, by, bvx, bvy, ox, oy, ovx, ovy] (all / 10.0)
        # We undo the /10.0 and apply our own normalization.
        obs = prev_state.obs * 10.0 
        rel_obs = jnp.zeros_like(obs)
        
        # 1. Agent self-velocity (/ 20.0)
        rel_obs = rel_obs.at[:, 2:4].set(obs[:, 2:4] / 20.0)
        
        # 2. Relative Ball Position (/ 24.0)
        rel_obs = rel_obs.at[:, 4].set((obs[:, 4] - obs[:, 0]) / 24.0)
        rel_obs = rel_obs.at[:, 5].set((obs[:, 5] - obs[:, 1]) / 24.0)
        
        # 3. Ball Velocity (/ 20.0)
        rel_obs = rel_obs.at[:, 6:8].set(obs[:, 6:8] / 20.0)
        
        # 4. Relative Opponent Position (/ 24.0)
        rel_obs = rel_obs.at[:, 8].set((obs[:, 8] - obs[:, 0]) / 24.0)
        rel_obs = rel_obs.at[:, 9].set((obs[:, 9] - obs[:, 1]) / 24.0)
        
        # 5. Opponent Velocity (/ 20.0)
        rel_obs = rel_obs.at[:, 10:12].set(obs[:, 10:12] / 20.0)
        
        actions = batch_forward(weights_batch, adj_batch, rel_obs)
        
        # Curriculum: If stationary_opp is True, overwrite opponent actions
        # Opponent is state.game_state.action_left
        cur_game = prev_state.game_state
        if stationary_opp:
            # Force opponent to be stationary: flag=1 (manual), action=[0,0,0]
            cur_game = cur_game.replace(
                action_left_flag=jnp.ones(POP_SIZE, dtype=jnp.int32),
                action_left=jnp.zeros((POP_SIZE, 3))
            )
            prev_state = prev_state.replace(game_state=cur_game)

        state, reward, done = task.step(prev_state, actions)
        
        # 0. Survival Bonus (Time Bonus)
        reward += 0.001

        # 1. Winning/Losing a Point (+10/-10)
        reward *= 10.0
        
        # 2. Distance and Proximity
        ball_x = state.game_state.ball.x
        ball_y = state.game_state.ball.y
        agent_x = state.game_state.agent_right.x
        agent_y = state.game_state.agent_right.y
        
        d2 = (ball_x - agent_x)**2 + (ball_y - agent_y)**2
        dist = jnp.sqrt(d2)
        
        # Event-based touching reward: scaled by hit_reward_weight (Annealing)
        reward += jnp.where(d2 <= 4.5, hit_reward_weight, 0.0)
        
        # Proximity bonus: encourages tracking the ball (Scaled by prox_reward_weight)
        reward += (1.0 / (1.0 + dist)) * prox_reward_weight
        
        # Movement incentive: moving towards the ball
        prev_ball_x = prev_state.game_state.ball.x
        prev_ball_y = prev_state.game_state.ball.y
        prev_agent_x = prev_state.game_state.agent_right.x
        prev_agent_y = prev_state.game_state.agent_right.y
        prev_d2 = (prev_ball_x - prev_agent_x)**2 + (prev_ball_y - prev_agent_y)**2
        prev_dist = jnp.sqrt(prev_d2)
        
        ball_approaching = prev_dist - dist
        reward += jnp.where(ball_approaching > 0, 0.05, 0.0)
        
        # Wall Penalty: penalize being too far from the net (x=0)
        reward -= jnp.abs(agent_x) * 0.001
        
        # 3. Ball crosses net (Scaled by net_reward_weight)
        prev_ball_x_val = prev_state.game_state.ball.x
        curr_ball_x = state.game_state.ball.x
        crossed_net = (prev_ball_x_val > 0) & (curr_ball_x < 0)
        reward += jnp.where(crossed_net, net_reward_weight, 0.0)
        
        return (state, total_reward + reward), None

    # Run for the full 3000 steps of Slime Volley
    (final_state, total_reward), _ = jax.lax.scan(body_fn, (state, jnp.zeros(POP_SIZE)), None, length=3000)
    
    # Fitness is total reward minus a small complexity penalty to favor simpler networks
    penalty = COMPLEXITY_PENALTY * jnp.sum(adj_batch, axis=(1, 2))
    return total_reward - penalty

# --- 3. MUTATION LOGIC ---
def mutate_add_connection(adj, key):
    mask = jnp.triu(jnp.ones((MAX_NODES, MAX_NODES), dtype=bool), k=1)
    # Prevent connections to input or bias nodes
    mask = mask.at[:, :START_HIDDEN_IDX].set(False)
    candidates = jnp.argwhere((adj == 0) & mask)
    if len(candidates) == 0: return adj, False 
    idx = random.choice(key, candidates)
    return adj.at[idx[0], idx[1]].set(1.0), True

def mutate_add_node(adj, weights, key):
    connections = jnp.argwhere(adj > 0)
    # Split connections that have enough room for a hidden node in between
    valid_mask = (connections[:, 1] - connections[:, 0]) > 1
    valid_connections = connections[valid_mask]
    if len(valid_connections) == 0: return adj, weights, False
    
    idx = random.choice(key, valid_connections)
    u, v = idx[0], idx[1]
    
    # Pick a hidden node index w such that u < w < v
    w_options = jnp.arange(u + 1, v)
    w_options = w_options[w_options >= START_HIDDEN_IDX]
    if len(w_options) == 0: return adj, weights, False
    
    w = random.choice(key, w_options)
    new_adj = adj.at[u, v].set(0.0).at[u, w].set(1.0).at[w, v].set(1.0).at[BIAS_IDX, w].set(1.0)
    old_w = weights[u, v]
    new_weights = weights.at[u, w].set(1.0).at[w, v].set(old_w).at[u, v].set(0.0).at[BIAS_IDX, w].set(random.normal(key))
    return new_adj, new_weights, True

def mutate_weights(weights, key):
    k1, k2 = random.split(key)
    jitter = random.normal(k1, weights.shape) * 0.2
    reset_mask = random.uniform(k2, weights.shape) < 0.1
    resets = random.normal(k2, weights.shape) * 1.0
    return jnp.where(reset_mask, resets, weights + jitter)

def crossover(adj1, w1, adj2, w2, key):
    # Combine structures: any connection in either parent
    child_adj = jnp.where((adj1 > 0) | (adj2 > 0), 1.0, 0.0)
    # Average weights for common connections, take from p1 or p2 for disjoint
    k1, k2 = random.split(key)
    avg_w = (w1 + w2) / 2.0
    # For disjoint genes, we can just use the sum since the other weight is 0
    # Actually, jnp.where is cleaner
    child_w = jnp.where((adj1 > 0) & (adj2 > 0), avg_w, jnp.where(adj1 > 0, w1, w2))
    return child_adj, child_w

def mutate_structure(adj, weights, key, stagnant=False):
    k1, k2, k3 = random.split(key, 3)
    r = random.uniform(k1)
    
    node_prob = 0.4 if stagnant else 0.05
    conn_prob = 0.8 if stagnant else 0.2
    
    if r < node_prob:
        new_adj, new_weights, success = mutate_add_node(adj, weights, k2)
        if not success: new_adj, success = mutate_add_connection(adj, k2); new_weights = weights
    elif r < conn_prob:
        new_adj, success = mutate_add_connection(adj, k2); new_weights = weights
    else:
        new_adj, new_weights = adj, mutate_weights(weights, k3)
    return new_adj, new_weights

def tournament_selection(fitness, key, k=5):
    candidates = random.choice(key, jnp.arange(POP_SIZE), shape=(k,), replace=False)
    return candidates[jnp.argmax(fitness[candidates])]

# --- 4. VISUALIZATION ---
def visualize_results(final_adj, final_weights, fitness_history, task_name):
    fig = plt.figure(figsize=(12, 5))
    ax1 = fig.add_subplot(121)
    ax1.plot(fitness_history)
    ax1.set_title(f'Fitness History ({task_name})')
    ax1.set_xlabel('Generation')
    ax1.set_ylabel('Fitness')

    ax3 = fig.add_subplot(122)
    G = nx.DiGraph()
    rows, cols = np.where(final_adj > 0)
    active = set(rows.tolist() + cols.tolist() + list(range(13)) + list(range(MAX_NODES-3, MAX_NODES)))
    
    pos = {}
    for n in active:
        if n < 12: pos[n] = (0, -n) # Inputs
        elif n == 12: pos[n] = (0, 1) # Bias
        elif n >= MAX_NODES-3: pos[n] = (2, -(n-(MAX_NODES-3))*4) # Outputs
        else: pos[n] = (1, -n) # Hidden
        
    for r, c in zip(rows, cols): G.add_edge(r, c)
    nx.draw(G, pos, ax=ax3, with_labels=True, node_color='lightgray', node_size=300, font_size=7)
    ax3.set_title(f'Final Topology ({len(rows)} Conns)')
    plt.tight_layout()
    plt.savefig(f'neat_result_{task_name}.png')

# --- 5. EXECUTION ---
def run_experiment(generations=100):
    print(f"\n--- Starting Experiment: SLIME VOLLEY ---")
    key = random.PRNGKey(0)
    
    # INITIALIZATION
    population_adj, population_weights = [], []
    for i in range(POP_SIZE):
        key, k_init = random.split(key)
        # Initial minimal connections: input to outputs
        a = jnp.zeros((MAX_NODES, MAX_NODES))
        for out_idx in range(MAX_NODES-3, MAX_NODES):
            a = a.at[0, out_idx].set(1.0).at[1, out_idx].set(1.0).at[BIAS_IDX, out_idx].set(1.0)
        population_adj.append(a)
        population_weights.append(random.normal(random.PRNGKey(i), (MAX_NODES, MAX_NODES)) * 0.1)
    
    best_overall_fitness, best_adj, best_weights = -float('inf'), None, None
    fitness_history, stagnant_count = [], 0

    for gen in range(1, generations + 1):
        key, eval_key = random.split(key)
        
        # Triple Annealing Strategy (Accelerated for 200 gen run):
        # Decay over 100 gens instead of 500.
        hit_reward_weight = jnp.where(gen < 100, 5.0 - (gen / 100.0) * 4.5, 0.5)
        net_reward_weight = jnp.where(gen < 100, 20.0 - (gen / 100.0) * 19.0, 1.0)
        prox_reward_weight = jnp.where(gen < 100, 1.0 - (gen / 100.0) * 0.9, 0.1)
        
        # Curriculum: Stationary opponent for first 50 generations
        stationary_opp = gen < 50
        
        # RESET METRICS ON CURRICULUM CHANGE
        if gen == 50:
            print(f"Gen {gen} | !!! CURRICULUM SWITCH: RESETTING BEST FITNESS !!!")
            best_overall_fitness = -float('inf')
            stagnant_count = 0
            
        # LIFETIME LEARNING (HYBRID NEAT)
        # Run a gradient descent step on the population to fine-tune weights
        key, train_key = random.split(key)
        population_weights = train_mutation(
            jnp.stack(population_weights), # Weights are updated
            jnp.stack(population_adj),     # Topology is fixed during learning
            train_key,
            hit_reward_weight,
            net_reward_weight,
            prox_reward_weight,
            stationary_opp
        )
        # Convert back to list for NEAT logic
        population_weights = [population_weights[i] for i in range(POP_SIZE)]
        
        batch_fitness = evaluate_population(
            jnp.stack(population_adj), 
            jnp.stack(population_weights), 
            eval_key,
            hit_reward_weight,
            net_reward_weight,
            prox_reward_weight,
            stationary_opp
        )
        
        fitness_np = np.array(batch_fitness)
        best_gen_idx = np.argmax(fitness_np)
        
        if fitness_np[best_gen_idx] > best_overall_fitness + 1e-5:
            best_overall_fitness, best_adj, best_weights = fitness_np[best_gen_idx], population_adj[best_gen_idx], population_weights[best_gen_idx]
            stagnant_count = 0
        else:
            stagnant_count += 1
        
        is_stagnant = stagnant_count > 30
        new_adj, new_weights = [best_adj], [best_weights]
        
        if is_stagnant:
            print(f"Gen {gen} | Fitness: {best_overall_fitness:.3f} | !!! STAGNATION - SHOCK THERAPY !!!")
            # Seismic mutation for variety
            for _ in range(POP_SIZE - 1):
                key, k_mut = random.split(key)
                a, w = mutate_structure(best_adj, best_weights, k_mut, stagnant=True)
                new_adj.append(a); new_weights.append(w)
            stagnant_count = 0
        else:
            # Selection, Crossover, and Mutation
            for _ in range(POP_SIZE - 1):
                key, k_t1, k_t2, k_c, k_m = random.split(key, 5)
                # Select two parents
                p1_idx = tournament_selection(batch_fitness, k_t1)
                p2_idx = tournament_selection(batch_fitness, k_t2)
                
                # Crossover (50% chance)
                if random.uniform(k_c) < 0.5:
                    c_a, c_w = crossover(population_adj[p1_idx], population_weights[p1_idx],
                                        population_adj[p2_idx], population_weights[p2_idx], k_c)
                else:
                    c_a, c_w = population_adj[p1_idx], population_weights[p1_idx]
                
                # Mutation
                c_a, c_w = mutate_structure(c_a, c_w, k_m)
                new_adj.append(c_a); new_weights.append(c_w)
        
        population_adj, population_weights = new_adj, new_weights
        if gen % 5 == 0: 
            opp_str = "Stationary" if stationary_opp else "Active"
            print(f"Gen {gen} | Best: {best_overall_fitness:.3f} | Conn: {int(jnp.sum(best_adj))} | Opp: {opp_str}")
        fitness_history.append(float(best_overall_fitness))
    
    visualize_results(best_adj, best_weights, fitness_history, "slimevolley")

if __name__ == "__main__":
    run_experiment(generations=200)