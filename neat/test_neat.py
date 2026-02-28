
import sys
import os
import jax
import jax.numpy as jnp

# Add current directory to path
sys.path.append(os.getcwd())

try:
    import neatSlimeVolley
except ImportError:
    print("Could not import neatSlimeVolley. detailed error:")
    raise

print("Successfully imported neatSlimeVolley.")

# Monkey patch run_experiment to be short
neatSlimeVolley.POP_SIZE = 16 # Reduce pop size for speed, but must be > tournament size
neatSlimeVolley.run_experiment(generations=1)
print("Experiment finished successfully.")
