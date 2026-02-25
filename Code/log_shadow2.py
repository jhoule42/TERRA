#%%
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from tqdm import tqdm

from qiskit.quantum_info import Statevector, Operator
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.random import random_circuit

# %% PARAMETERS
QUBIT_COUNTS = [6, 8, 10, 12, 14]  # Range of system size to simulate
NB_SHADOWS = 10000        # Shots per depth
DEPTHS_L = list(range(1, 16)) # Range of Depths to simulate

# Define the 24 single-qubit Clifford matrices
C1_PARAMS = np.pi/2 * np.array([
    [1, 0, 0], [-1, 1, 1], [0, 1, 0], [-1, 0, 0], [1, 1, -1], [0, -1, 0],
    [2, 0, 0], [-2, -2, 0], [0, 2, 0], [0, -1, -2], [-2, -1, 0], [1, 1, 1],
    [-1, 1, -1], [1, 2, 0], [-1, 2, 0], [1, 1, 0], [0, -1, 1], [0, 1, 1],
    [1, -1, 0], [0, 1, -1], [-1, -1, 0], [-1, 1, 0], [0, -1, -1], [0, 0, 0]
])

CLIFFORD_OPS = []
# Loop through the 24 pre-defined parameter sets for the single-qubit
# Clifford group
for params in C1_PARAMS:
    qc = QuantumCircuit(1)
    qc.rx(params[0], 0)
    qc.rz(params[1], 0)
    qc.rx(params[2], 0)
    
    # Convert the circuit into a Operator
    CLIFFORD_OPS.append(Operator(qc))

# Pre-define the 2-qubit gate (CZ)
# We calculate its matrix once to not rebuild it thousands of times
qc_cz = QuantumCircuit(2)
qc_cz.cz(0, 1)
CZ_OP = Operator(qc_cz)


def apply_random_layer(state, n_qubits, layer_idx):
    """
    Simulates one layer of the log shallow depth quantum circuit. Evolves
    the quantum state vector directly using matrix multiplication.
    
    Structure:
      1. Random Clifford gate on every qubit.
      2. Entanglement Spreading: CZ gates on neighboring qubits.
         - Even Layers (0, 2, ...): Connects (0,1), (2,3), etc.
         - Odd Layers (1, 3, ...): Connects (1,2), (3,4), etc.
      3. Random Clifford gate on every qubit.
    
    Args:
        state (Statevector): The current quantum state vector.
        n_qubits (int): Total number of qubits in the system.
        layer_idx (int): The index of the current layer (determines connectivity).
        
    Returns:
        Statevector: The evolved state after applying one layer of random gates.
    """
    # 1) Single Qubit Gates
    # Pick a random Clifford gate index
    rand_indices = np.random.randint(0, 24, size=n_qubits)
    
    for q in range(n_qubits):
        # Multiply the state vector by the pre-computed 2x2 matrix
        state = state.evolve(CLIFFORD_OPS[rand_indices[q]], qargs=[q])

    # 2) Two Qubit Gates (CZ gates)
    # If layer is even, start at 0: (0-1), (2-3)...
    # If layer is odd, start at 1:  (1-2), (3-4)... (shifts the bricks)
    start_qubit = 0 if layer_idx % 2 == 0 else 1
    
    for i in range(start_qubit, n_qubits - 1, 2):
        # Evolve using the pre-computed 4x4 CZ matrix
        state = state.evolve(CZ_OP, qargs=[i, i+1])

    # If we are in an odd layer (shifting the bricks),
    # We connect the first and last layer to close the ring.
    if (layer_idx % 2 == 1):
        state = state.evolve(CZ_OP, qargs=[n_qubits - 1, 0])

    # 3) Single Qubit Gates
    # Pick a random Clifford gate index
    rand_indices = np.random.randint(0, 24, size=n_qubits)
    
    for q in range(n_qubits):
        # Multiply the state vector by the pre-computed 2x2 matrix
        state = state.evolve(CLIFFORD_OPS[rand_indices[q]], qargs=[q])
    return state


def run_simulation(n_qubits, target_state, label):
    """
    Runs the full Shadow Tomography simulation loop for a given target state.
    
    Args:
        n_qubits (int): System size.
        target_state (Statevector): The ideal state we are trying to learn.
        label (str): Name of the state.
        
    Returns:
        list[float]: The estimated fidelity for each depth in global variable DEPTHS_L.
    """
    fidelities = []
    
    for L in tqdm(DEPTHS_L, desc=f"Simulating {label} (N={n_qubits})"):
        fid_accum = 0.0
        
        for s in range(NB_SHADOWS):
            
            # Apply the random Unitary U
            # We start with the target state and evolve it forward by L layers
            psi_scrambled = target_state
            for layer in range(L):
                psi_scrambled = apply_random_layer(psi_scrambled, n_qubits, layer)
            
            # Simulate a projective measurement
            # Calculate the probability distribution of all 2^N bitstrings
            probs = psi_scrambled.probabilities()
            
            # Randomly select one outcome 'b' based on these probabilities
            # outcome_idx represents the integer value of the bitstring b
            outcome_idx = np.random.choice(len(probs), p=probs)
            
            # ESTIMATE FIDELITY
            # Standard Formula:  F = <psi | rho_shadow | psi>
            # Shadow Snapshot:   rho_shadow = (2^N + 1) * U_dag |b><b| U - I
            # Substitution:      F = (2^N + 1) * <psi|U_dag|b> <b|U|psi> - <psi|I|psi>
            # Simplification:    <b|U|psi> is just the amplitude of outcome b
            #                    So |<b|U|psi>|^2 is the probability of measuring b.
            # Final Formula:     F = (2^N + 1) * Prob(outcome) - 1
            
            term = (2**n_qubits + 1) * probs[outcome_idx] - 1
            fid_accum += term

        # Compute the average fidelity over all shots
        avg_fid = fid_accum / NB_SHADOWS
        fidelities.append(np.real(avg_fid))
        
    return fidelities


# =========== MAIN LOOP ===========
results_random = {}
results_ghz = {}

for N in QUBIT_COUNTS:
    print(f"--- Processing {N} Qubits ---")
        
    # # Generating Random Targets
    # # Use depth=N to ensure the target is scrambled enough
    # print(f"  Generating random circuit (N={N})...")
    # qc_rand = random_circuit(N, depth=N, max_operands=2, measure=False)
    # psi_rand = Statevector(qc_rand)
        
    # Create GHZ Target State
    ghz_qc = QuantumCircuit(N)
    ghz_qc.h(0)
    for i in range(N-1):
        ghz_qc.cx(i, i+1)
    psi_ghz = Statevector(ghz_qc)
    
    # # Run Simulations
    # fids_rand = run_simulation(N, psi_rand, "Random Target")
    # results_random[N] = [1.0 - f for f in fids_rand] # Store Error
    
    fids_ghz = run_simulation(N, psi_ghz, "GHZ Target")
    results_ghz[N] = [1.0 - f for f in fids_ghz] # Store Error

print("Simulation Complete.")

# %% ========================================
#               SAVE RESULTS
# ==========================================
import json
import os

# 1. Define a helper to convert Numpy types to Python types for JSON
class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NumpyEncoder, self).default(obj)

# 2. Structure the data dictionary
data_to_save = {
    "parameters": {
        "QUBIT_COUNTS": QUBIT_COUNTS,
        "NB_SHADOWS": NB_SHADOWS,
        "DEPTHS_L": DEPTHS_L
    },
    "results_random": results_random,
    # "results_ghz": results_ghz  # Uncomment if enabled
}

# 3. Write to file
filename = "shadow_simulation_results_ghz1.json"

with open(filename, "w") as f:
    json.dump(data_to_save, f, cls=NumpyEncoder, indent=4)

print(f"Data successfully saved to {os.path.abspath(filename)}")

#%% ========================================
#               PLOT RESULTS
# ==========================================

with plt.style.context('seaborn-v0_8-whitegrid'):
    fig, ax = plt.subplots(figsize=(10, 6), dpi=120)

    colors = {
            6:  '#006ba4',  # Blue
            8:  '#EE7733',  # Orange
            10: '#2cac4b',  # Green
            12: '#CC3311',  # Red
            14: '#EE3377',  # Magenta
            16: '#332288'   # Indigo
        }
    

    for N in QUBIT_COUNTS:

        # # Plot Random Circuit Fidelity Error
        # ax.plot(DEPTHS_L, np.abs(results_random[N]), 
        #         marker='D', 
        #         color=colors[N], 
        #         linestyle='-', 
        #         linewidth=2, 
        #         markersize=7, 
        #         markerfacecolor=colors[N], 
        #         markeredgecolor='white',
        #         markeredgewidth=1.5,
        #         alpha=0.9,
        #         label=f'Random (N={N})')
        
        # Plot GHZ State Fidelity Error
        ax.plot(DEPTHS_L, np.abs(results_ghz[N]), 
                marker='D', 
                color=colors[N], 
                linestyle='--', 
                linewidth=2, 
                markersize=7, 
                markerfacecolor='white', 
                markeredgecolor=colors[N],
                markeredgewidth=2,
                alpha=0.7,
                label=f'GHZ (N={N})')

    ax.set_yscale('log')
    
    # Threshold Line
    ax.axhline(y=0.1, color='gray', linestyle=':', linewidth=1.5, alpha=0.8)
    ax.text(DEPTHS_L[-1], 0.11, ' 90% Fidelity Threshold', 
            fontsize=10, color='gray', va='bottom', ha='right', style='italic')

    # Axis Formatting
    ax.set_xlabel("Shadow Depth ($L$)", fontsize=13, fontweight='bold', labelpad=10)
    ax.set_ylabel("Reconstruction Error ($1-F$)", fontsize=13, fontweight='bold', labelpad=10)
    ax.set_title(f"Shadow Tomography Convergence (Shots={NB_SHADOWS})", fontsize=15, pad=15)

    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(True, which="major", linestyle='-', alpha=0.5, color='#dddddd')
    ax.grid(True, which="minor", linestyle=':', alpha=0.3, color='#eeeeee')

    # Legend
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, fontsize=10, loc='upper right', 
              frameon=True, framealpha=0.9, edgecolor='#cccccc', ncol=2)
    plt.tight_layout()
    plt.show()


# %% ========================================
#           CALCULATE & PLOT SCALING
# ==========================================
THRESHOLD = 0.1  # 10% Error = 90% Fidelity
critical_depths_random = []
sorted_n_qubits = sorted(QUBIT_COUNTS)

for N in sorted_n_qubits:
    # 1. Get the error curve for this N
    # We use .get() or check if key exists to avoid crashes if a simulation failed
    if N not in results_ghz:
        print(f"Warning: No results found for N={N}")
        critical_depths_random.append(np.nan)
        continue
        
    errors = results_ghz[N]
    
    # 2. Find first index where error < threshold
    # enumerate gives (index, value). We take the first one that meets the condition.
    converged_indices = [i for i, err in enumerate(errors) if np.abs(err) < THRESHOLD]
    
    if converged_indices:
        # The index corresponds to the position in DEPTHS_L
        first_converged_idx = converged_indices[0]
        critical_depths_random.append(DEPTHS_L[first_converged_idx])
    else:
        # If it never converges below 0.1 within the simulated depths
        critical_depths_random.append(np.nan)


# --- PLOTTING ---
with plt.style.context('seaborn-v0_8-whitegrid'):
    fig, ax = plt.subplots(figsize=(8, 6), dpi=120)

    # Plot Critical Depth vs N
    ax.plot(sorted_n_qubits, critical_depths_random, 'o-', 
            color='#006ba4',         # Matching your Blue color
            linewidth=2.5, 
            markersize=9,
            markerfacecolor='#006ba4', 
            markeredgecolor='white', 
            markeredgewidth=1.5,
            label='Random Unitary', 
            alpha=0.9)

    # Formatting
    ax.set_xlabel("Number of Qubits ($N$)", fontsize=13, fontweight='bold', labelpad=10)
    ax.set_ylabel(f"Critical Depth $L^*$ (Error < {THRESHOLD})", fontsize=13, fontweight='bold', labelpad=10)

    # Ensure integer ticks on axes
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))

    # Grid & Limits
    ax.grid(True, which="major", linestyle='-', alpha=0.5, color='#dddddd')
    ax.legend(fontsize=11, frameon=True, framealpha=0.9, edgecolor='#cccccc', loc='upper left')

    plt.tight_layout()
    plt.show()
# %%
