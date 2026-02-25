# %%
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import os
import json
from joblib import Parallel, delayed, cpu_count
from datetime import datetime
from qiskit.quantum_info import StabilizerState, Clifford
from qiskit.circuit import QuantumCircuit

# %% PARAMETERS
QUBIT_COUNTS = [10]
NB_SHADOWS = 10000  
DEPTHS_L = list(range(5, 30, 5))
BATCH_SIZE = 2  

# Define the 24 single-qubit Clifford gates parameters
C1_PARAMS = np.pi/2 * np.array([
    [1, 0, 0], [-1, 1, 1], [0, 1, 0], [-1, 0, 0], [1, 1, -1], [0, -1, 0],
    [2, 0, 0], [-2, -2, 0], [0, 2, 0], [0, -1, -2], [-2, -1, 0], [1, 1, 1],
    [-1, 1, -1], [1, 2, 0], [-1, 2, 0], [1, 1, 0], [0, -1, 1], [0, 1, 1],
    [1, -1, 0], [0, 1, -1], [-1, -1, 0], [-1, 1, 0], [0, -1, -1], [0, 0, 0]
])

# Pre-build the QuantumCircuits for single qubit gates
print("Building Clifford operations...")
CLIFFORD_CIRCUITS = []
for params in C1_PARAMS:
    qc = QuantumCircuit(1)
    qc.rx(params[0], 0)
    qc.rz(params[1], 0)
    qc.rx(params[2], 0)
    CLIFFORD_CIRCUITS.append(qc)


def get_ghz_clifford(n_qubits):
    """ Constructs the Clifford circuit G that prepares GHZ state from |0⟩."""
    qc = QuantumCircuit(n_qubits)
    qc.h(0)
    for i in range(n_qubits - 1):
        qc.cx(i, i+1)
    return Clifford(qc)


def simulate_batch(n_qubits, batch_size, depths_list, clifford_templates):
    """
    Runs a batch of shadows simulations independently.
    Returns a dictionary of accumulated fidelities for this batch.
    
    TARGET STATE:
        |GHZ⟩ = G|0⟩ where G is a Clifford preparation circuit
    
    RANDOM CLIFFORD:
        C (depth L random Clifford circuit with alternating 1Q gates and CZ)
    
    MEASUREMENT OUTCOME: |b⟩

    We exploit that GHZ is a Clifford circuit G applied to |0⟩: ⟨GHZ|C†|b⟩ = ⟨0|G†C†|b⟩
    """
    # Re-seed random number generator for safety in parallel processes
    np.random.seed() 
    
    local_acc = {L: 0.0 for L in depths_list}
    
    # Define Target Preparation Clifford G
    G_prep = get_ghz_clifford(n_qubits)

    # Pre-compute G† (adjoint) for the inverse protocol step
    G_prep_dag = G_prep.adjoint()

    # Pre-compute base states
    base_zero = StabilizerState(QuantumCircuit(n_qubits))  # |0...0⟩
    target_state = base_zero.evolve(G_prep)                # |target⟩ = G|0⟩
    zero_key = "0" * n_qubits

    for _ in range(batch_size):

        # Initialize Cumulative Random Clifford Unitary
        # U_total will accumulate the random Clifford circuit C of depth L
        # Start with identity (depth 0)
        U_total = Clifford(QuantumCircuit(n_qubits))
        current_depth = 0
        
        for target_L in depths_list:
            layers_to_add = target_L - current_depth
            
            # BUILD RANDOM CLIFFORD LAYERS
            qc_chunk = QuantumCircuit(n_qubits)
            
            for _ in range(layers_to_add):

                # Sample uniformly from the 24 single-qubit Clifford gates
                rand_indices_1 = np.random.randint(0, 24, size=n_qubits)
                for q in range(n_qubits):
                    qc_chunk.compose(clifford_templates[rand_indices_1[q]], qubits=[q], inplace=True)

                # Alternating even/odd layers for full connectivity:
                # Layer 1 (odd):  CZ(0,1), CZ(2,3), CZ(4,5), ...
                # Layer 2 (even): CZ(1,2), CZ(3,4), CZ(5,6), ..., CZ(n-1,0)
                layer_type = (current_depth + 1) % 2 
                start_qubit = 0 if layer_type == 1 else 1
                
                for i in range(start_qubit, n_qubits - 1, 2):
                    qc_chunk.cz(i, i+1)
                
                # Periodic boundary condition (wrap-around) for even layers
                if layer_type == 0: 
                    qc_chunk.cz(n_qubits-1, 0)

                # Apply random single-qubit Cliffords (second layer)
                rand_indices_2 = np.random.randint(0, 24, size=n_qubits)
                for q in range(n_qubits):
                    qc_chunk.compose(clifford_templates[rand_indices_2[q]], qubits=[q], inplace=True)

                current_depth += 1
            

            # Convert the chunk to Clifford and compose with existing layers
            # C_new = C_old · U_chunk  (matrix multiplication order)
            U_chunk = Clifford(qc_chunk)
            U_total = U_total.compose(U_chunk)  # This is our random Clifford C

            # |ψ⟩ = C|GHZ⟩ = C·G|0⟩
            psi_measure = target_state.evolve(U_total)

            # ----- Measurement -----
            _, state_b = psi_measure.measure()

            # Compute |⟨GHZ|C†|b⟩|²
            # ⟨GHZ|C†|b⟩ = ⟨0|G†C†|b⟩
            U_total_dag = U_total.adjoint()                      # C†
            full_inverse_op = U_total_dag.compose(G_prep_dag)    # C†·G† = (G·C)†
            state_final = state_b.evolve(full_inverse_op)        # (G†C†)|b⟩

            # Get probability of all-zeros outcome from final state
            # P(0...0) = |⟨0|state_final⟩|²
            #          = |⟨0|G†C†|b⟩|²
            #          = |⟨GHZ|C†|b⟩|²    [using ⟨0|G† = ⟨GHZ|]
            prob_dict = state_final.probabilities_dict_from_bitstring(
                outcome_bitstring=zero_key)
            prob_0 = prob_dict.get(zero_key, 0.0)
            
            # Shadow fidelity formula (unbiased estimator):
            # F = (2^n + 1)·P(0) - 1
            term = (2**n_qubits + 1) * prob_0 - 1
            local_acc[target_L] += term
            
    return local_acc


def run_simulation_generalized_parallel(n_qubits, target_type="bitstring"):
    label = "GHZ State" if target_type == "ghz" else "Random Bitstring"
    
    # Calculate batches
    n_batches = NB_SHADOWS // BATCH_SIZE
    remainder = NB_SHADOWS % BATCH_SIZE
    batches = [BATCH_SIZE] * n_batches
    if remainder > 0:
        batches.append(remainder)
    
    print(f"Simulating {label} (N={n_qubits}) on {cpu_count()} cores...")

    jobs = (
        delayed(simulate_batch)(
            n_qubits, b_size, DEPTHS_L, CLIFFORD_CIRCUITS
        ) for b_size in batches
    )
        # We iterate over this generator with tqdm to update the bar in real-time.
    results_generator = Parallel(n_jobs=-1, return_as="generator")(jobs)
    
    results_list = [res for res in tqdm(results_generator, total=len(batches), desc="Progress")]
    
    # Aggregate Results
    fidelity_accumulators = {L: 0.0 for L in DEPTHS_L}
    for res in results_list:
        for L in DEPTHS_L:
            fidelity_accumulators[L] += res[L]

    fidelities = [np.real(fidelity_accumulators[L] / NB_SHADOWS) for L in DEPTHS_L]
    return fidelities

# =========== MAIN LOOP ===========
results_data = {}

print("=" * 60)
print("Starting PARALLELIZED Stabilizer Simulation")
print("=" * 60)

for N in QUBIT_COUNTS:
    print(f"\n--- Processing {N} Qubits (GHZ) ---")
    fids_ghz = run_simulation_generalized_parallel(N, target_type="ghz")
    results_data[f"GHZ_N{N}"] = [1.0 - f for f in fids_ghz]

print("\n" + "=" * 60)
print("Simulation Complete!")
print("=" * 60)

# %% ========================================
#          SAVING LOGIC
# ==========================================
class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer): return int(obj)
        if isinstance(obj, np.floating): return float(obj)
        if isinstance(obj, np.ndarray): return obj.tolist()
        return super(NumpyEncoder, self).default(obj)

# Create Directory
output_folder = "shadows_results"
os.makedirs(output_folder, exist_ok=True)

# Generate Smart Filename
# Format: ghz_shadows_N{qubits}_S{shots}_{timestamp}
if len(QUBIT_COUNTS) > 1:
    qubit_str = f"{min(QUBIT_COUNTS)}to{max(QUBIT_COUNTS)}"
else:
    qubit_str = f"{QUBIT_COUNTS[0]}"

timestamp = datetime.now().strftime("%Y%m%d_%H%M")
base_filename = f"ghz_shadows_N{qubit_str}_S{NB_SHADOWS}_{timestamp}"

# Save JSON
json_path = os.path.join(output_folder, f"{base_filename}.json")

data_to_save = {
    "meta": {
        "timestamp": timestamp,
        "experiment": "GHZ Stabilizer Shadows"
    },
    "parameters": {
        "QUBIT_COUNTS": QUBIT_COUNTS,
        "NB_SHADOWS": NB_SHADOWS,
        "DEPTHS_L": DEPTHS_L,
        "BATCH_SIZE": BATCH_SIZE
    },
    "results_data": results_data, 
}

with open(json_path, "w") as f:
    json.dump(data_to_save, f, cls=NumpyEncoder, indent=4)
print(f"\nSaved data to: {json_path}")

# %% ========================================
#               PLOT RESULTS
# ==========================================
print("\nGenerating plot...")
with plt.style.context('seaborn-v0_8-whitegrid'):
    fig, ax = plt.subplots(figsize=(10, 6), dpi=120)

    # Dynamic colormap based on number of qubit counts tested
    cmap = plt.get_cmap('inferno') # 'magma' looks great for scientific plots
    colors = [cmap(i) for i in np.linspace(0.2, 0.8, len(QUBIT_COUNTS))]

    # Plot GHZ results
    for idx, N in enumerate(QUBIT_COUNTS):
        key = f"GHZ_N{N}"
        if key in results_data:
            ax.plot(DEPTHS_L, np.abs(results_data[key]), 
                    marker='s', 
                    color=colors[idx], 
                    linestyle='-', 
                    linewidth=2, 
                    markersize=6, 
                    label=f'GHZ State (N={N})')

    # Formatting
    ax.set_yscale('log')
    ax.grid(True, which="both", ls="--", alpha=0.4) # Finer grid for log scale

    # Threshold Line
    ax.axhline(y=0.1, color='gray', linestyle=':', linewidth=1.5)
    ax.text(DEPTHS_L[-1], 0.11, ' 90% Fidelity Threshold', 
            fontsize=10, color='gray', va='bottom', ha='right', style='italic')

    # Labels
    ax.set_xlabel("Shadow Depth ($L$)", fontsize=12, fontweight='bold')
    ax.set_ylabel("Reconstruction Error ($1-F$)", fontsize=12, fontweight='bold')
    ax.set_title("Shadow Tomography Convergence (GHZ State)", fontsize=14, pad=15)
    
    # Legend
    ax.legend(frameon=True, fancybox=True, framealpha=0.9)
    plt.tight_layout()
    
    # Save Plot
    plot_filename = "shadow_tomography_ghz_parallel.png"
    plt.savefig(plot_filename, dpi=150, bbox_inches='tight')
    print(f"Plot saved to {plot_filename}")
    plt.show()
# %%