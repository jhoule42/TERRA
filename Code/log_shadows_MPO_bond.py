# %% 
# Log Shadows MPO Bond Dimension Scaling
# =======================================
# 1) Build log-depth random Clifford circuits (1Q Cliffords + CZ brickwork)
# 2) Convert each circuit to an MPO
# 3) Extract the max bond dimension of the MPO
# 4) Study how max bond dimension scales with the number of qubits

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from qiskit.quantum_info import StabilizerState, Clifford
from qiskit.circuit import QuantumCircuit

from linear_shadow2 import sample_local_clifford_layer, apply_tuple_gates_to_qiskit
from MPO_from_CS_full_cliffords2 import generate_MPO_from_classical_shadow_full_cliffords

# %% PARAMETERS
QUBIT_COUNTS = [5, 10]
DEPTHS = [5]
NB_SNAPSHOTS = 1   # snapshots per (N, depth) pair

# Define the 24 single-qubit Clifford gates parameters
C1_PARAMS = np.pi/2 * np.array([
    [1, 0, 0], [-1, 1, 1], [0, 1, 0], [-1, 0, 0], [1, 1, -1], [0, -1, 0],
    [2, 0, 0], [-2, -2, 0], [0, 2, 0], [0, -1, -2], [-2, -1, 0], [1, 1, 1],
    [-1, 1, -1], [1, 2, 0], [-1, 2, 0], [1, 1, 0], [0, -1, 1], [0, 1, 1],
    [1, -1, 0], [0, 1, -1], [-1, -1, 0], [-1, 1, 0], [0, -1, -1], [0, 0, 0]
])

# Pre-calculate the 24 Clifford matrices and add them to the MPO GATES dictionary
def get_rx_mat(theta):
    return np.array([[np.cos(theta/2), -1j*np.sin(theta/2)],
                     [-1j*np.sin(theta/2), np.cos(theta/2)]], dtype=complex)

def get_rz_mat(theta):
    return np.array([[np.exp(-1j*theta/2), 0],
                     [0, np.exp(1j*theta/2)]], dtype=complex)

from MPO_from_CS_full_cliffords2 import GATES

# Build the 24 Clifford matrices
CLIFFORD_MATRICES = []
for i, params in enumerate(C1_PARAMS):
    mat = get_rx_mat(params[2]) @ get_rz_mat(params[1]) @ get_rx_mat(params[0])
    name = f"C{i}"
    GATES[name] = mat
    CLIFFORD_MATRICES.append(mat)

# ==============================================================================
#  Log Shadow Circuit Builder
# ==============================================================================

def build_log_shadow_gate_list(n_qubits, depth):
    """
    Builds a log-depth random Clifford circuit as a gate list.
    
    Each layer consists of:
        1. Random single-qubit Cliffords on every qubit
        2. CZ brickwork (alternating even/odd layers)
        3. Random single-qubit Cliffords on every qubit
    
    Args:
        n_qubits: Number of qubits
        depth: Number of layers (circuit depth L)
    
    Returns:
        list: Gate tuples compatible with MPO code,
              e.g. [('C0', 0), ('CZ', 0, 1), ...]
    """
    gate_list = []
    
    for layer in range(depth):
        # 1. Single Qubits
        rand_indices_1 = np.random.randint(0, 24, size=n_qubits)
        for q in range(n_qubits):
            gate_list.append((f"C{rand_indices_1[q]}", q))
        
        # 2) CZ brickwork layer
        layer_type = (layer + 1) % 2
        start_qubit = 0 if layer_type == 1 else 1
        
        for i in range(start_qubit, n_qubits - 1, 2):
            gate_list.append(('CZ', i, i + 1))
        
        # Periodic boundary for even layers
        if layer_type == 0:
            gate_list.append(('CZ', n_qubits - 1, 0))
        
        # 3. Single Qubits
        rand_indices_2 = np.random.randint(0, 24, size=n_qubits)
        for q in range(n_qubits):
            gate_list.append((f"C{rand_indices_2[q]}", q))
    
    return gate_list


def simulate_measurement(n_qubits, gate_list):
    """
    Efficiently simulates the Clifford circuit using the stabilizer formalism.
    
    Args:
        n_qubits: Number of qubits
        gate_list: List of gate tuples
    
    Returns:
        str: Measurement bitstring (e.g. "01010")
    """
    qc = QuantumCircuit(n_qubits)
    
    # Custom application for Clifford 'Ci' gates
    for instr in gate_list:
        name = instr[0]
        qubits = instr[1:]
        if name.startswith('C') and name[1:].isdigit():
            idx = int(name[1:])
            # Use the parameters to apply to qc
            params = C1_PARAMS[idx]
            qc.rx(params[0], qubits[0])
            qc.rz(params[1], qubits[0])
            qc.rx(params[2], qubits[0])
        else:
            # Shared logic for other gates (CZ, CX, H, etc.)
            apply_tuple_gates_to_qiskit(qc, [instr])
    
    cliff = Clifford(qc)
    state = StabilizerState(cliff)
    bitstring, _ = state.measure()
    return bitstring


# %% RUN EXPERIMENT
print("=" * 60)
print("  Log Shadows — MPO Max Bond Dimension Scaling")
print("=" * 60)

# Storage: results[depth][n_qubits] = list of max_bond values
results = {d: {n: [] for n in QUBIT_COUNTS} for d in DEPTHS}

# Iterate over depths
for depth in DEPTHS:
    print(f"\n--- Depth L = {depth} ---")
    
    # Iterate over qubit counts
    for n_qubits in tqdm(QUBIT_COUNTS, desc=f"  Depth {depth}"):

        for _ in range(NB_SNAPSHOTS):
            # 1) Build the random Clifford circuit
            gate_list = build_log_shadow_gate_list(n_qubits, depth)
            
            # 2) Simulate measurement
            bitstring = simulate_measurement(n_qubits, gate_list)
            
            # 3) Convert to MPO: rho_proj = U^dag |b><b| U
            rho_mpo = generate_MPO_from_classical_shadow_full_cliffords(
                gate_list, bitstring)
            
            # 4) Extract max bond dimension
            max_bond = rho_mpo.max_bond()
            results[depth][n_qubits].append(max_bond)

print("\n" + "=" * 60)
print("  Experiment Complete!")
print("=" * 60)


# %% PRINT RESULTS TABLE
print("\n\nAverage Max Bond Dimension:")
print("-" * 70)
header = f"{'Depth':<8}" + "".join(f"N={n:<5}" for n in QUBIT_COUNTS)
print(header)
print("-" * 70)

for d in DEPTHS:
    row = f"L={d:<5}"
    for n in QUBIT_COUNTS:
        avg = np.mean(results[d][n])
        row += f"{avg:<8.1f}"
    print(row)

# %% PLOT 1: Max bond dimension vs number of qubits (one curve per depth)
if plt:
    try:
        with plt.style.context('seaborn-v0_8-whitegrid'):
            fig, ax = plt.subplots(figsize=(10, 6), dpi=120)
            
            cmap = plt.get_cmap('viridis')
            colors = [cmap(i) for i in np.linspace(0.15, 0.85, len(DEPTHS))]
            
            for idx, d in enumerate(DEPTHS):
                avg_bonds = [np.mean(results[d][n]) for n in QUBIT_COUNTS]
                std_bonds = [np.std(results[d][n]) for n in QUBIT_COUNTS]
                
                ax.errorbar(QUBIT_COUNTS, avg_bonds, yerr=std_bonds,
                             marker='o', color=colors[idx], linewidth=2,
                             markersize=6, capsize=3, label=f'Depth L={d}')
            
            ax.set_xlabel("Number of Qubits ($N$)", fontsize=12, fontweight='bold')
            ax.set_ylabel("Average Max Bond Dimension", fontsize=12, fontweight='bold')
            ax.set_title("MPO Bond Dimension Scaling for Log Shadow Circuits", fontsize=14)
            ax.legend(frameon=True, fancybox=True, framealpha=0.9, fontsize=10)
            ax.set_yscale('log', base=2)
            plt.tight_layout()
            plt.show()
    except Exception as e:
        print(f"Plotting failed: {e}")
else:
    print("Matplotlib not available (environment issue), skipping plot.")

print("Done.")
# %%