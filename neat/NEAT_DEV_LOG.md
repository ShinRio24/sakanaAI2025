# NEAT Development Log

## Problem 1: JAX TypeError in Mutation
**Issue:** The initial code failed with a `TypeError` because it attempted to perform a bitwise `&` operation between a float array (adjacency matrix) and a boolean mask.
**Fix:** Explicitly cast the upper-triangular mask to `bool` and ensured boolean logic was applied correctly in `mutate_add_connection`.

## Problem 2: Stagnation on XOR (Loss ~0.53)
**Issue:** The network would get stuck at a loss of ~0.53 for hundreds of generations. This corresponds to a linear local minimum where the network correctly classifies 3 out of 4 points but cannot create the non-linear separation for the 4th.
**Fixes:**
1.  **Tournament Selection:** Switched from "Elite-only" (Hill Climbing) to Tournament Selection to preserve genetic diversity.
2.  **Weight Mutation:** Added a mutation operator to randomly "jitter" weights, allowing the network to jump out of sharp local minima that gradient descent couldn't escape.
3.  **Bias Connection:** Updated `mutate_add_node` to automatically connect newly created hidden nodes to the **Bias Node**. Without this, hidden nodes were constrained to pass through the origin, making them useless for the "thresholding" logic required by XOR.

## Problem 3: The "Yellow Screen of Death" (Circle Task)
**Issue:** The visualization for the Circle task showed a solid yellow background (prediction 0.5 everywhere).
**Root Cause:** The use of standard `ReLU` combined with random initialization led to the "Dying ReLU" problem. If a neuron's initial weights produced negative inputs for all data points, it outputted 0 forever. The gradients died, and the network learned nothing.
**Fix:** Switched from `ReLU` to **Leaky ReLU**. This ensures a small gradient always flows, allowing "dead" neurons to recover.

## Problem 4: Stagnation Loop (200+ Generations)
**Issue:** Even with the above fixes, the population sometimes settled into a comfortable local minimum and stopped evolving.
**Fix:** Implemented **"Shock Therapy"**.
*   The system now tracks `stagnant_count`.
*   If no improvement is seen for 10 generations, it splits the population into 3 groups:
    1.  **Elites:** Kept safe.
    2.  **Mutants:** Forced to undergo aggressive structural mutations.
    3.  **Fresh Blood:** Replaced by completely new random networks with high weight variance.

## Problem 5: The "Orange Screen of Death" (Stuck at 0.2 Loss)
**Issue:** After switching activations, the network sometimes got stuck outputting low probability (Orange) everywhere.
**Root Cause:** The Output Node's bias weight was initialized randomly. If it started very negative, the Sigmoid output started near 0.0. The gradients through Sigmoid near 0 are very small, causing slow/no learning.
**Fix:** Explicitly initialized the **Output Bias weight to 0.0** in `run_experiment`. This ensures the network starts with a "neutral" prediction (0.5), allowing it to move easily towards 0 or 1.

## Experiment: Activation Functions
**Goal:** Improve smoothness of decision boundaries.
*   **Tanh:** Failed. Massive regression in XOR (0.53) and Circle. Tanh saturates too easily.
*   **Softplus:** Failed. Stalled on all tasks. Not "sharp" enough for XOR.
*   **Leaky ReLU:** **Winner.** Provides the best balance of gradient flow (solving Yellow Screen) and non-linearity (solving XOR). The boundaries are slightly jagged, but the loss is superior (0.0002 for XOR).

## Experiment: Learning Rate Decay
**Goal:** Fine-tune loss.
*   **Decay (0.05 -> 0.001):** Regression in Spiral task. The complex manifold requires consistent plasticity.
*   **Fixed (0.05):** Best performance.

**Final Configuration:** Leaky ReLU, Fixed LR 0.05, Shock Therapy enabled, Bias Init 1.0, Output Bias 0.0.