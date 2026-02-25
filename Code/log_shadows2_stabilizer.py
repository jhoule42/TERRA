# %%
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from tqdm import tqdm
import json
import os

from qiskit.quantum_info import StabilizerState, Clifford
from qiskit.circuit import QuantumCircuit

# %% PARAMETERS
# Stabilizer simulation is efficient, so we can go to higher qubit counts easily
QUBIT_COUNTS = [20] 
NB_SHADOWS = 100              # Shots per depth
DEPTHS_L = list(range(1, 14, 1))   # Range of Depths

# Define the 24 single-qubit Clifford gates
# We use the same parameter set, but convert them to Clifford objects
C1_PARAMS = np.pi/2 * np.array([
    [1, 0, 0], [-1, 1, 1], [0, 1, 0], [-1, 0, 0], [1, 1, -1], [0, -1, 0],
    [2, 0, 0], [-2, -2, 0], [0, 2, 0], [0, -1, -2], [-2, -1, 0], [1, 1, 1],
    [-1, 1, -1], [1, 2, 0], [-1, 2, 0], [1, 1, 0], [0, -1, 1], [0, 1, 1],
    [1, -1, 0], [0, 1, -1], [-1, -1, 0], [-1, 1, 0], [0, -1, -1], [0, 0, 0]
])

CLIFFORD_OPS = []
CLIFFORD_OPS_ADJOINT = []
for params in C1_PARAMS:
    qc = QuantumCircuit(1)
    qc.rx(params[0], 0)
    qc.rz(params[1], 0)
    qc.rx(params[2], 0)
    cliff = Clifford(qc)
    CLIFFORD_OPS.append(cliff)
    CLIFFORD_OPS_ADJOINT.append(cliff.adjoint())

# Pre-define the 2-qubit gate (CZ) as a Clifford (self-adjoint)
qc_cz = QuantumCircuit(2)
qc_cz.cz(0, 1)
CZ_OP = Clifford(qc_cz)
print("Clifford operations ready.\n")


def generate_target_stabilizer(n_qubits):
    """
    Generates a random bitstring state |b> (e.g. |0110...>) 
    as a StabilizerState by applying X gates.
    """
    bits = np.random.randint(0, 2, size=n_qubits)

    # Create circuit
    qc = QuantumCircuit(n_qubits)
    for i, b in enumerate(bits):
        if b == 1:
            qc.x(i)
            
    return StabilizerState(qc), bits

def generate_ghz_stabilizer(n_qubits):
    """
    Generates the GHZ state |00...0> + |11...1>
    Efficiently represented as a StabilizerState.
    """
    from qiskit.circuit import QuantumCircuit
    from qiskit.quantum_info import StabilizerState
    
    qc = QuantumCircuit(n_qubits)
    
    qc.h(0)
    for i in range(n_qubits - 1):
        qc.cx(i, i+1)
            
    return StabilizerState(qc)


def apply_random_layer(state, n_qubits, layer_idx, store_operations=False):
    """
    Simulates one layer using Clifford group operations.
    
    Args:
        state: Current state
        n_qubits: Number of qubits
        layer_idx: Layer index
        store_operations: If True, return operations for inverse
    
    Returns:
        state (and optionally operations list)
    """
    operations = [] if store_operations else None
    
    # 1) Single Qubit Gates
    rand_indices_1 = np.random.randint(0, 24, size=n_qubits)
    for q in range(n_qubits):
        state = state.evolve(CLIFFORD_OPS[rand_indices_1[q]], qargs=[q])
        if store_operations:
            operations.append(('single', q, rand_indices_1[q]))

    # 2) Two Qubit Gates (CZ gates)
    start_qubit = 0 if layer_idx % 2 == 0 else 1
    
    for i in range(start_qubit, n_qubits - 1, 2):
        state = state.evolve(CZ_OP, qargs=[i, i+1])
        if store_operations:
            operations.append(('cz', i, i+1))

    # Ring boundary condition
    if (layer_idx % 2 == 1):
        state = state.evolve(CZ_OP, qargs=[n_qubits - 1, 0])
        if store_operations:
            operations.append(('cz', n_qubits - 1, 0))

    # 3) Single Qubit Gates
    rand_indices_2 = np.random.randint(0, 24, size=n_qubits)
    for q in range(n_qubits):
        state = state.evolve(CLIFFORD_OPS[rand_indices_2[q]], qargs=[q])
        if store_operations:
            operations.append(('single', q, rand_indices_2[q]))
    
    if store_operations:
        return state, operations
    
    return state


def run_simulation_stabilizer_super_opt(n_qubits, label="Random Bitstring"):
    fidelity_accumulators = {L: 0.0 for L in DEPTHS_L}
    
    # 1. Generate Target
    target_state, b0 = generate_target_stabilizer(n_qubits)
    
    # Pre-compute Little-Endian key for Qiskit dictionary lookup
    target_key = "".join(str(b) for b in b0[::-1])

    # Pre-compute an Identity Clifford to start accumulators
    identity_cliff = Clifford(np.eye(2 * n_qubits))

    for s in tqdm(range(NB_SHADOWS), desc=f"Simulating {label} (N={n_qubits})"):
        
        # We maintain the state AND the cumulative unitary
        psi = target_state.copy()
        
        # --- FIX: Renamed U_total to C_total to match the loop variable ---
        C_total = identity_cliff.copy() 
        
        current_depth = 0
        
        for target_L in DEPTHS_L:
            # OPTIMIZATION: Only simulate the *difference* in depth
            layers_to_add = target_L - current_depth
            
            for _ in range(layers_to_add):
                # 1. Single Qubits (First Layer)
                rand_indices_1 = np.random.randint(0, 24, size=n_qubits)
                for q in range(n_qubits):
                    gate = CLIFFORD_OPS[rand_indices_1[q]]
                    psi = psi.evolve(gate, qargs=[q])
                    C_total = C_total.compose(gate, qargs=[q])

                # 2. CZ Gates (Entanglement)
                layer_type = (current_depth + 1) % 2 
                start_qubit = 0 if layer_type == 1 else 1
                
                for i in range(start_qubit, n_qubits - 1, 2):
                    psi = psi.evolve(CZ_OP, qargs=[i, i+1])
                    C_total = C_total.compose(CZ_OP, qargs=[i, i+1])
                
                # Boundary condition
                if layer_type == 0: 
                    psi = psi.evolve(CZ_OP, qargs=[n_qubits-1, 0])
                    C_total = C_total.compose(CZ_OP, qargs=[n_qubits-1, 0])

                # 3. Single Qubits (Second Layer)
                rand_indices_2 = np.random.randint(0, 24, size=n_qubits)
                for q in range(n_qubits):
                    gate = CLIFFORD_OPS[rand_indices_2[q]]
                    psi = psi.evolve(gate, qargs=[q])
                    C_total = C_total.compose(gate, qargs=[q])

                current_depth += 1

            # --- MEASUREMENT & INVERSE ---
            # 1. Measure (Collapse a copy, keep psi pure for next depth)
            psi_measure = psi.copy()
            bf_bitstring, bf_state = psi_measure.measure()
            
            # 2. Inversion
            # --- FIX: Ensure we use C_total here as well ---
            state_inverse = bf_state.evolve(C_total.adjoint())

            # --- FIDELITY ---
            counts = state_inverse.probabilities_dict()
            prob = counts.get(target_key, 0.0) 
            
            term = (2**n_qubits + 1) * prob - 1
            fidelity_accumulators[target_L] += term

    fidelities = [np.real(fidelity_accumulators[L] / NB_SHADOWS) for L in DEPTHS_L]
    return fidelities

# =========== MAIN LOOP ===========
results_bitstring = {}

print("=" * 60)
print("Starting OPTIMIZED Stabilizer Simulation...")
print("=" * 60)
print(f"Configuration:")
print(f"  Qubit counts: {QUBIT_COUNTS}")
print(f"  Shadows per depth: {NB_SHADOWS}")
print(f"  Depth range: {DEPTHS_L[0]} to {DEPTHS_L[-1]}")
print("=" * 60)

for N in QUBIT_COUNTS:
    print(f"\n--- Processing {N} Qubits ---")
    fids = run_simulation_stabilizer_super_opt(N, label="Bitstring Target")
    results_bitstring[N] = [1.0 - f for f in fids]  # Convert to reconstruction error

print("\n" + "=" * 60)
print("Simulation Complete!")
print("=" * 60)

# %% ========================================
#               SAVE RESULTS
# ==========================================
class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer): return int(obj)
        if isinstance(obj, np.floating): return float(obj)
        if isinstance(obj, np.ndarray): return obj.tolist()
        return super(NumpyEncoder, self).default(obj)

data_to_save = {
    "parameters": {
        "QUBIT_COUNTS": QUBIT_COUNTS,
        "NB_SHADOWS": NB_SHADOWS,
        "DEPTHS_L": DEPTHS_L
    },
    "results_bitstring": results_bitstring,
}

filename = "shadow_stabilizer_results_optimized.json"
with open(filename, "w") as f:
    json.dump(data_to_save, f, cls=NumpyEncoder, indent=4)
print(f"\nSaved results to {filename}")

# %% ========================================
#               PLOT RESULTS
# ==========================================
print("\nGenerating plot...")
with plt.style.context('seaborn-v0_8-whitegrid'):
    fig, ax = plt.subplots(figsize=(10, 6), dpi=120)

    cmap = plt.get_cmap('viridis')
    colors = [cmap(i) for i in np.linspace(0, 0.9, len(QUBIT_COUNTS))]

    for idx, N in enumerate(QUBIT_COUNTS):
        ax.plot(DEPTHS_L, np.abs(results_bitstring[N]), 
                marker='o', 
                color=colors[idx], 
                linestyle='-', 
                linewidth=2, 
                markersize=6, 
                label=f'Bitstring Target (N={N})')

    ax.set_yscale('log')
    ax.axhline(y=0.1, color='gray', linestyle=':', linewidth=1.5)
    ax.text(DEPTHS_L[-1], 0.11, ' 90% Fidelity Threshold', 
            fontsize=10, color='gray', va='bottom', ha='right', style='italic')

    ax.set_xlabel("Shadow Depth ($L$)", fontsize=12, fontweight='bold')
    ax.set_ylabel("Reconstruction Error ($1-F$)", fontsize=12, fontweight='bold')
    ax.set_title("Shadow Tomography (Optimized Stabilizer Simulation)", fontsize=14)
    ax.legend()
    plt.tight_layout()
    
    plot_filename = "shadow_tomography_optimized.png"
    plt.savefig(plot_filename, dpi=150, bbox_inches='tight')
    print(f"Plot saved to {plot_filename}")
    plt.show()
# %%
