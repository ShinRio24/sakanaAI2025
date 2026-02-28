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
sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), 'evojax'))
from evojax.task.slimevolley import SlimeVolley

# --- INTENTIONAL STRIKER CONFIGURATION ---
MAX_NODES = 48
INPUT_IDX = jnp.arange(13) 
BIAS_IDX = 12
OUTPUT_IDX = jnp.arange(MAX_NODES - 3, MAX_NODES) 
START_HIDDEN_IDX = 13

LEARNING_RATE = 0.001 
TRAINING_STEPS = 5 
COMPLEXITY_PENALTY = 0.01 
POP_SIZE = 128

# --- 1. THE JAX ENGINE ---
@jit
def forward_pass(weights, adj, x):
    node_values = jnp.zeros(MAX_NODES)
    node_values = node_values.at[INPUT_IDX].set(x)
    for i in range(START_HIDDEN_IDX, MAX_NODES - 3):
        inflow = jnp.dot(node_values, weights[:, i] * adj[:, i])
        node_values = node_values.at[i].set(jnp.tanh(inflow))
    for i in range(MAX_NODES - 3, MAX_NODES):
        inflow = jnp.dot(node_values, weights[:, i] * adj[:, i])
        node_values = node_values.at[i].set(inflow) 
    return node_values[OUTPUT_IDX]

batch_forward = vmap(forward_pass, in_axes=(0, 0, 0))

# --- 2. EVALUATION (INTENTIONAL STRIKER) ---
task = SlimeVolley(test=False)
optimizer = optax.adam(learning_rate=LEARNING_RATE)

@jit
def get_intentional_reward(prev_state, state, env_reward, action, prev_hit_f, ham_ready):
    # point: scoreboard
    point_r = jnp.where(env_reward > 0, 100.0, jnp.where(env_reward < 0, -50.0, 0.0))
    
    agent_x, agent_y = state.game_state.agent_right.x, state.game_state.agent_right.y
    ball_x, ball_y = state.game_state.ball.x, state.game_state.ball.y
    d2 = (ball_x - agent_x)**2 + (ball_y - agent_y)**2
    
    # 1. HIT DETECTION (Strictly us)
    curr_hit_f = d2 <= 4.0
    hit_event = curr_hit_f & (~prev_hit_f)
    
    # 2. HAM LOGIC (Hit Across Middle)
    # A HAM is only possible if we hit the ball and it hasn't crossed yet.
    new_ham_ready = jnp.where(hit_event, True, ham_ready)
    
    crossed = (prev_state.game_state.ball.x > 0) & (ball_x <= 0)
    ham_event = crossed & new_ham_ready
    # Once it crosses, it's no longer "ready" until the next hit
    new_ham_ready = jnp.where(ham_event, False, new_ham_ready)
    
    # If opponent hits it, we lose the HAM readiness
    opp_x, opp_y = state.game_state.agent_left.x, state.game_state.agent_left.y
    d2_opp = (ball_x - opp_x)**2 + (ball_y - opp_y)**2
    new_ham_ready = jnp.where(d2_opp <= 4.0, False, new_ham_ready)

    # 3. REWARDS
    hit_r = jnp.where(hit_event, 5.0, 0.0)
    cross_r = jnp.where(ham_event, 25.0, 0.0)
    
    # Stamina/Movement
    stamina_pen = jnp.sum(action) * 0.01
    ball_on_our_side = ball_x > 0
    move_r = jnp.where(ball_on_our_side & (jnp.abs(state.game_state.agent_right.vx) > 0.1), 0.05, 0.0)
    
    return point_r + hit_r + cross_r + move_r - stamina_pen, curr_hit_f, new_ham_ready, hit_event, ham_event

@partial(jit, static_argnums=(4,))
def train_mutation(weights_batch, adj_batch, key, unused_arg, stationary_opp=False):
    keys = random.split(key, POP_SIZE)
    init_state = task.reset(keys)
    def one_step(weights, opt_state):
        def batch_loss_fn(w, a, start_state):
            def env_step(carry, _):
                prev_state, prev_hit_f, ham_ready, total_log_prob, total_reward = carry
                obs = jnp.concatenate([prev_state.obs * 4.0, jnp.ones((POP_SIZE, 1))], axis=1) 
                logits = batch_forward(w, a, obs)
                key_step = prev_state.key[0] 
                u = random.uniform(key_step, shape=logits.shape)
                p = jax.nn.sigmoid(logits)
                action = jnp.where(u < p, 1.0, 0.0)
                log_prob = jnp.sum(action * jax.nn.log_sigmoid(logits) + (1.0 - action) * jax.nn.log_sigmoid(-logits), axis=1)
                
                state, env_reward, done = task.step(prev_state, action)
                step_reward, curr_hit_f, next_ham_ready, hit_ev, ham_ev = get_intentional_reward(prev_state, state, env_reward, action, prev_hit_f, ham_ready)
                
                return (state, curr_hit_f, next_ham_ready, total_log_prob + log_prob, total_reward + step_reward), None
            (final_state, _, _, final_log_probs, final_rewards), _ = jax.lax.scan(env_step, (start_state, jnp.zeros(POP_SIZE, dtype=bool), jnp.zeros(POP_SIZE, dtype=bool), jnp.zeros(POP_SIZE), jnp.zeros(POP_SIZE)), None, length=400)
            mean_r = jnp.mean(final_rewards); std_r = jnp.std(final_rewards) + 1e-8; norm_r = (final_rewards - mean_r) / std_r
            return -jnp.sum(jax.lax.stop_gradient(norm_r) * final_log_probs)
        grads = grad(batch_loss_fn)(weights, adj_batch, init_state)
        updates, new_opt_state = vmap(optimizer.update)(grads, opt_state, weights)
        return optax.apply_updates(weights, updates), new_opt_state
    opt_state = vmap(optimizer.init)(weights_batch)
    def loop_body(carry, _):
        w, s = carry
        w_next, s_next = one_step(w, s)
        return (w_next, s_next), None
    (final_weights, _), _ = jax.lax.scan(loop_body, (weights_batch, opt_state), None, length=TRAINING_STEPS)
    return final_weights

@partial(jit, static_argnums=(4,))
def evaluate_population(adj_batch, weights_batch, key, unused_arg, is_reflex_phase=False):
    trial_keys = random.split(key, 3)
    if is_reflex_phase: trial_keys = jnp.zeros((3, 2), dtype=jnp.uint32)
    def run_trial(trial_key):
        state = task.reset(random.split(trial_key, POP_SIZE))
        def body_fn(carry, _):
            prev_state, prev_hit_f, ham_ready, total_reward, total_hits, total_hams = carry
            obs = jnp.concatenate([prev_state.obs * 4.0, jnp.ones((POP_SIZE, 1))], axis=1) 
            logits = batch_forward(weights_batch, adj_batch, obs)
            actions = jnp.where(jax.nn.sigmoid(logits) > 0.5, 1.0, 0.0)
            state, env_reward, done = task.step(prev_state, actions)
            step_reward, curr_hit_f, next_ham_ready, hit_ev, ham_ev = get_intentional_reward(prev_state, state, env_reward, actions, prev_hit_f, ham_ready)
            return (state, curr_hit_f, next_ham_ready, total_reward + step_reward, total_hits + hit_ev, total_hams + ham_ev), None
        (final_state, _, _, total_reward, total_hits, total_hams), _ = jax.lax.scan(body_fn, (state, jnp.zeros(POP_SIZE, dtype=bool), jnp.zeros(POP_SIZE, dtype=bool), jnp.zeros(POP_SIZE), jnp.zeros(POP_SIZE), jnp.zeros(POP_SIZE)), None, length=1000)
        return total_reward, total_hits, total_hams
    all_rewards, all_hits, all_hams = vmap(run_trial)(trial_keys)
    return jnp.mean(all_rewards, axis=0) - (COMPLEXITY_PENALTY * jnp.sum(adj_batch, axis=(1, 2))), jnp.max(all_hits, axis=0), jnp.max(all_hams, axis=0)

# --- 3. MUTATION LOGIC ---
def mutate_structure(adj, weights, key, stagnant=False):
    k1, k2, k3 = random.split(key, 3); r = random.uniform(k1)
    if r < 0.15: 
        connections = jnp.argwhere(adj > 0); valid_mask = (connections[:, 1] >= START_HIDDEN_IDX + 1) & (connections[:, 1] - connections[:, 0] > 1)
        valid_connections = connections[valid_mask]
        if len(valid_connections) == 0: return adj, weights
        idx = random.choice(k2, valid_connections); u, v = idx[0], idx[1]
        w_options = jnp.arange(u + 1, v); w_options = w_options[(w_options >= START_HIDDEN_IDX) & (w_options < MAX_NODES - 3)]
        if len(w_options) == 0: return adj, weights
        w = random.choice(k2, w_options)
        new_adj = adj.at[u, v].set(0.0).at[u, w].set(1.0).at[w, v].set(1.0).at[BIAS_IDX, w].set(1.0)
        new_weights = weights.at[u, w].set(1.0).at[w, v].set(weights[u, v]).at[u, v].set(0.0).at[BIAS_IDX, w].set(0.0)
        return new_adj, new_weights
    elif r < 0.60: 
        mask = jnp.triu(jnp.ones((MAX_NODES, MAX_NODES), dtype=bool), k=1).at[:, :START_HIDDEN_IDX].set(False)
        candidates = jnp.argwhere((adj == 0) & mask)
        if len(candidates) == 0: return adj, weights
        idx = random.choice(k2, candidates)
        return adj.at[idx[0], idx[1]].set(1.0), weights.at[idx[0], idx[1]].set(0.0)
    elif r < 0.70: 
        candidates = jnp.argwhere(adj > 0)
        if len(candidates) == 0: return adj, weights
        idx = random.choice(k2, candidates); return adj.at[idx[0], idx[1]].set(0.0), weights.at[idx[0], idx[1]].set(0.0)
    else: 
        k_jitter, k_reset = random.split(k3); jitter = random.normal(k_jitter, weights.shape) * 0.5; reset_mask = random.uniform(k_reset, weights.shape) < 0.1
        return adj, jnp.where(reset_mask, random.normal(k_reset, weights.shape), weights + jitter)

def tournament_selection(fitness, key, k=3):
    candidates = random.choice(key, jnp.arange(POP_SIZE), shape=(k,), replace=False)
    return candidates[jnp.argmax(fitness[candidates])]

def crossover(adj1, w1, adj2, w2, key):
    return jnp.where((adj1 > 0) | (adj2 > 0), 1.0, 0.0), jnp.where((adj1 > 0) & (adj2 > 0), (w1 + w2) / 2.0, jnp.where(adj1 > 0, w1, w2))

def run_experiment(generations=200):
    print(f"\n--- INTENTIONAL STRIKER Experiment: SLIME VOLLEY ---")
    key = random.PRNGKey(0); population_adj, population_weights = [], []
    for i in range(POP_SIZE):
        key, k_init = random.split(key); a = jnp.zeros((MAX_NODES, MAX_NODES))
        for out_idx in range(MAX_NODES-3, MAX_NODES): a = a.at[BIAS_IDX, out_idx].set(1.0).at[4, out_idx].set(1.0).at[5, out_idx].set(1.0)
        population_adj.append(a); population_weights.append(random.normal(random.PRNGKey(i), (MAX_NODES, MAX_NODES)) * 0.5)
    best_overall_fitness, best_adj, best_weights = -float('inf'), None, None
    fitness_history, stagnant_count = [], 0
    for gen in range(1, generations + 1):
        key, eval_key, train_key = random.split(key, 3); is_reflex = gen <= 20
        population_weights = [w for w in train_mutation(jnp.stack(population_weights), jnp.stack(population_adj), train_key, 0.0, False)]
        batch_fitness, batch_hits, batch_hams = evaluate_population(jnp.stack(population_adj), jnp.stack(population_weights), eval_key, 0.0, is_reflex)
        best_gen_idx = np.argmax(batch_fitness)
        if batch_fitness[best_gen_idx] > best_overall_fitness + 1e-5:
            best_overall_fitness, best_adj, best_weights = batch_fitness[best_gen_idx], population_adj[best_gen_idx], population_weights[best_gen_idx]; stagnant_count = 0
        else: stagnant_count += 1
        if gen == 21 or stagnant_count > 15: best_overall_fitness = -float('inf'); stagnant_count = 0
        new_adj, new_weights = [best_adj], [best_weights]
        for _ in range(POP_SIZE - 1):
            key, k_t1, k_t2, k_c, k_m = random.split(key, 5)
            p1_idx, p2_idx = tournament_selection(batch_fitness, k_t1), tournament_selection(batch_fitness, k_t2)
            c_a, c_w = crossover(population_adj[p1_idx], population_weights[p1_idx], population_adj[p2_idx], population_weights[p2_idx], k_c) if random.uniform(k_c) < 0.5 else (population_adj[p1_idx], population_weights[p1_idx])
            c_a, c_w = mutate_structure(c_a, c_w, k_m); new_adj.append(c_a); new_weights.append(c_w)
        population_adj, population_weights = new_adj, new_weights
        if gen % 5 == 0: print(f"Gen {gen} | Best: {best_overall_fitness:.2f} | Conn: {int(jnp.sum(best_adj))} | Hits: {int(batch_hits[best_gen_idx])} | HAM: {int(batch_hams[best_gen_idx])}")
        fitness_history.append(float(best_overall_fitness))
    np.savez('best_neat_agent.npz', adj=best_adj, weights=best_weights)
if __name__ == "__main__": run_experiment(generations=200)
