import jax
import jax.numpy as jnp
from jax import random
import numpy as np
import sys
import os
import cv2
from PIL import Image

# Add evojax to path to allow importing the task
sys.path.insert(0, os.path.join(os.getcwd(), 'evojax'))
from evojax.task.slimevolley import SlimeVolley

# --- CONFIGURATION (Must match neatSlimeVolley.py) ---
MAX_NODES = 48
INPUT_IDX = jnp.arange(13) 
BIAS_IDX = 12 
OUTPUT_IDX = jnp.arange(MAX_NODES - 3, MAX_NODES) 
START_HIDDEN_IDX = 13

# --- FORWARD PASS (Must match neatSlimeVolley.py) ---
@jax.jit
def forward_pass(weights, adj, x):
    node_values = jnp.zeros(MAX_NODES)
    node_values = node_values.at[INPUT_IDX].set(x)
    
    # Hidden Layers (Tanh)
    for i in range(START_HIDDEN_IDX, MAX_NODES - 3):
        inflow = jnp.dot(node_values, weights[:, i] * adj[:, i])
        node_values = node_values.at[i].set(jnp.tanh(inflow))
    
    # Output Layer (Linear)
    for i in range(MAX_NODES - 3, MAX_NODES):
        inflow = jnp.dot(node_values, weights[:, i] * adj[:, i])
        node_values = node_values.at[i].set(inflow) 
        
    return node_values[OUTPUT_IDX]

def run_game(model_path='best_neat_agent.npz'):
    if not os.path.exists(model_path):
        print(f"Error: {model_path} not found. Please run neatSlimeVolley.py first.")
        return

    # Load the best agent
    data = np.load(model_path)
    adj = jnp.array(data['adj'])
    weights = jnp.array(data['weights'])
    print(f"Loaded agent from {model_path}")

    # Initialize task (test=True for standard rules)
    task = SlimeVolley(test=True)
    key = random.PRNGKey(np.random.randint(0, 10000))
    state = task.reset(key.reshape(1, -1)) 

    print("Starting real-time display. Press 'q' to quit.")
    print("--- INFO ---")
    print("YOUR AGENT: RIGHT side (Yellow)")
    print("COMPUTER:  LEFT side (Blue)")
    print("------------")
    
    step_count = 0
    done = False
    
    while not done:
        # --- Obs Transform ---
        # Raw Normalization: Scale everything to approx [-1, 1] + Bias
        # Obs: [x, y, vx, vy, bx, by, bvx, bvy, ox, oy, ovx, ovy]
        obs = jnp.concatenate([state.obs * 4.0, jnp.ones((1, 1))], axis=1) # + Bias
        
        # Get action from model
        logits = forward_pass(weights, adj, obs[0])
        action = jnp.where(jax.nn.sigmoid(logits) > 0.5, 1.0, 0.0).reshape(1, 3)

        # Step environment
        state, reward, done_batch = task.step(state, action)
        done = bool(done_batch[0])
        
        # Render frame
        single_state = jax.tree_util.tree_map(lambda x: x[0], state)
        img_pil = SlimeVolley.render(single_state, task_id=0)
        
        # Convert PIL to OpenCV format (RGB to BGR)
        frame = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
        
        # Display the frame
        cv2.imshow('Slime Volley - NEAT Agent', frame)
        
        # Reduced delay to 1ms for faster simulation
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        
        step_count += 1

    cv2.destroyAllWindows()
    
    # Final Result Summary
    agent_life = int(state.game_state.agent_right.life[0])
    comp_life = int(state.game_state.agent_left.life[0])
    
    print("\n--- MATCH RESULT ---")
    print(f"YOUR AGENT (Yellow): {agent_life} Lives Left")
    print(f"COMPUTER   (Blue):   {comp_life} Lives Left")
    if agent_life > comp_life:
        print("VICTORY: Your agent won the match!")
    elif agent_life < comp_life:
        print("DEFEAT: The computer won.")
    else:
        print("DRAW: Both agents survived.")
    print(f"Game finished after {step_count} steps.")
    print("--------------------")

if __name__ == "__main__":
    run_game()
