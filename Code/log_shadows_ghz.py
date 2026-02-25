# %%
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

from qiskit.quantum_info import StabilizerState, Clifford
from qiskit.circuit import QuantumCircuit

# %% PARAMETERS
QUBIT_COUNTS = [20] 
NB_SHADOWS = 20 
DEPTHS_L = list(range(1, 15, 2))

# Define the 24 single-qubit Clifford gates parameters
C1_PARAMS = np.pi/2 * np.array([
    [1, 0, 0], [-1, 1, 1], [0, 1, 0], [-1, 0, 0], [1, 1, -1], [0, -1, 0],
    [2, 0, 0], [-2, -2, 0], [0, 2, 0], [0, -1, -2], [-2, -1, 0], [1, 1, 1],
    [-1, 1, -1], [1, 2, 0], [-1, 2, 0], [1, 1, 0], [0, -1, 1], [0, 1, 1],
    [1, -1, 0], [0, 1, -1], [-1, -1, 0], [-1, 1, 0], [0, -1, -1], [0, 0, 0]
])

# Pre-build the QuantumCircuits for single qubit gates to avoid rebuilding them
CLIFFORD_CIRCUITS = []
for params in C1_PARAMS:
    qc = QuantumCircuit(1)
    qc.rx(params[0], 0)
    qc.rz(params[1], 0)
    qc.rx(params[2], 0)
    CLIFFORD_CIRCUITS.append(qc)

print("Clifford operations ready.\n")

def get_ghz_clifford(n_qubits):
    qc = QuantumCircuit(n_qubits)
    qc.h(0)
    for i in range(n_qubits - 1):
        qc.cx(i, i+1)
    return Clifford(qc)

def get_random_bitstring_clifford(n_qubits):
    bits = np.random.randint(0, 2, size=n_qubits)
    qc = QuantumCircuit(n_qubits)
    for i, b in enumerate(bits):
        if b == 1:
            qc.x(i)
    return Clifford(qc)

def run_simulation_generalized(n_qubits, target_type="bitstring"):
    fidelity_accumulators = {L: 0.0 for L in DEPTHS_L}
    
    # 1. Define Target Preparation Clifford G
    if target_type == "ghz":
        G_prep = get_ghz_clifford(n_qubits)
        label = "GHZ State"
    else:
        G_prep = get_random_bitstring_clifford(n_qubits)
        label = "Random Bitstring"

    # Pre-compute the adjoint for the final step
    G_prep_dag = G_prep.adjoint()

    # Pre-compute base states to avoid re-initialization
    base_zero = StabilizerState(QuantumCircuit(n_qubits))
    target_state = base_zero.evolve(G_prep)
    zero_key = "0" * n_qubits

    # Reuse a QuantumCircuit object for building layers to save instantiation time
    qc_layer_template = QuantumCircuit(n_qubits)

    for s in tqdm(range(NB_SHADOWS), desc=f"Simulating {label} (N={n_qubits})"):
        
        # Initialize Cumulative Unitary (Identity)
        U_total = Clifford(QuantumCircuit(n_qubits))
        
        current_depth = 0
        
        for target_L in DEPTHS_L:
            layers_to_add = target_L - current_depth
            
            # --- BUILD NEW LAYERS ---
            # Instead of evolving state immediately, we build the circuit for this chunk
            qc_chunk = QuantumCircuit(n_qubits)
            
            for _ in range(layers_to_add):
                # 1. Single Qubits
                rand_indices_1 = np.random.randint(0, 24, size=n_qubits)
                for q in range(n_qubits):
                    # Composition of circuits is faster than applying to state
                    qc_chunk.compose(CLIFFORD_CIRCUITS[rand_indices_1[q]], qubits=[q], inplace=True)

                # 2. CZ Gates
                layer_type = (current_depth + 1) % 2 
                start_qubit = 0 if layer_type == 1 else 1
                
                for i in range(start_qubit, n_qubits - 1, 2):
                    qc_chunk.cz(i, i+1)
                
                if layer_type == 0: 
                    qc_chunk.cz(n_qubits-1, 0)

                # 3. Single Qubits
                rand_indices_2 = np.random.randint(0, 24, size=n_qubits)
                for q in range(n_qubits):
                    qc_chunk.compose(CLIFFORD_CIRCUITS[rand_indices_2[q]], qubits=[q], inplace=True)

                current_depth += 1
            
            # --- UPDATE CUMULATIVE UNITARY ---
            # Convert the chunk to Clifford and multiply into U_total
            # U_total_new = U_chunk * U_total_old
            # In Qiskit compose: A.compose(B) means apply A then B. 
            # We want to apply U_total then U_chunk.
            U_chunk = Clifford(qc_chunk)
            U_total = U_total.compose(U_chunk)

            # --- FORWARD EVOLUTION (One Step) ---
            # Apply the full U_total to the initial target state
            # (In a real experiment, you obviously execute the circuit. 
            # Here, evolving by one big Clifford is faster than many small ones)
            psi_measure = target_state.evolve(U_total)
            
            # --- MEASUREMENT ---
            _, state_b = psi_measure.measure()
            
            # --- FAST INVERSION ---
            # We need: G_dag * U_total_dag * |b>
            # We can combine the operators: Total_Inv = G_dag * U_total_dag
            # Note: (U G)^dag = G^dag U^dag.
            # Order in compose: We apply U_total.adjoint() THEN G_prep_dag
            
            U_total_dag = U_total.adjoint()
            
            # Combine inversions into one operator
            full_inverse_op = U_total_dag.compose(G_prep_dag)
            
            # Apply ONE operator to the measured state
            state_final = state_b.evolve(full_inverse_op)

            # --- FAST OVERLAP ---
            prob_dict = state_final.probabilities_dict_from_bitstring(outcome_bitstring=zero_key)
            prob_0 = prob_dict.get(zero_key, 0.0)
            
            term = (2**n_qubits + 1) * prob_0 - 1
            fidelity_accumulators[target_L] += term

    fidelities = [np.real(fidelity_accumulators[L] / NB_SHADOWS) for L in DEPTHS_L]
    return fidelities

# =========== MAIN LOOP ===========
results_data = {}

print("=" * 60)
print("Starting OPTIMIZED Stabilizer Simulation")
print("=" * 60)

for N in QUBIT_COUNTS:
    print(f"\n--- Processing {N} Qubits (GHZ) ---")
    fids_ghz = run_simulation_generalized(N, target_type="ghz")
    results_data[f"GHZ_N{N}"] = [1.0 - f for f in fids_ghz]

print("\n" + "=" * 60)
print("Simulation Complete!")
print("=" * 60)

# %% PLOT
with plt.style.context('seaborn-v0_8-whitegrid'):
    fig, ax = plt.subplots(figsize=(10, 6), dpi=120)

    for N in QUBIT_COUNTS:
        key_ghz = f"GHZ_N{N}"
        ax.plot(DEPTHS_L, np.abs(results_data[key_ghz]), 
                marker='s', linestyle='-', label=f'GHZ (N={N})')

    ax.set_yscale('log')
    ax.axhline(y=0.1, color='gray', linestyle=':', linewidth=1.5)
    ax.text(DEPTHS_L[-1], 0.11, ' 90% Fidelity Threshold', 
            fontsize=10, color='gray', va='bottom', ha='right', style='italic')

    ax.set_xlabel("Shadow Depth ($L$)", fontsize=12, fontweight='bold')
    ax.set_ylabel("Reconstruction Error ($1-F$)", fontsize=12, fontweight='bold')
    ax.set_title("Shadow Tomography: Bitstring vs GHZ (Optimized)", fontsize=14)
    ax.legend()
    plt.tight_layout()
    plt.show()
# %%
