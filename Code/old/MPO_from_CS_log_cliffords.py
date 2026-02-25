#%%
import numpy as np
import quimb.tensor as qtn
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator

#%% ==============================================================================
#  Gate Definitions for Log Depth Circuit (24 Cliffords + CZ)
# ==============================================================================

# Define the 24 single-qubit Clifford parameters from log_shadow2.py
C1_PARAMS = np.pi/2 * np.array([
    [1, 0, 0], [-1, 1, 1], [0, 1, 0], [-1, 0, 0], [1, 1, -1], [0, -1, 0],
    [2, 0, 0], [-2, -2, 0], [0, 2, 0], [0, -1, -2], [-2, -1, 0], [1, 1, 1],
    [-1, 1, -1], [1, 2, 0], [-1, 2, 0], [1, 1, 0], [0, -1, 1], [0, 1, 1],
    [1, -1, 0], [0, 1, -1], [-1, -1, 0], [-1, 1, 0], [0, -1, -1], [0, 0, 0]
])

def get_clifford_matrix(params):
    """Reconstructs the 2x2 unitary from the (rx, rz, rx) parameters."""
    qc = QuantumCircuit(1)
    qc.rx(params[0], 0)
    qc.rz(params[1], 0)
    qc.rx(params[2], 0)
    return Operator(qc).data

# Create the dictionary of 24 single-qubit gates
GATES = {'I': np.eye(2, dtype=complex),
         'X': np.array([[0, 1], [1, 0]], dtype=complex),
         'Y': np.array([[0, -1j], [1j, 0]], dtype=complex),
         'Z': np.array([[1, 0], [0, -1]], dtype=complex),
         'CZ': np.array([[1, 0, 0, 0], 
                    [0, 1, 0, 0], 
                    [0, 0, 1, 0], 
                    [0, 0, 0, -1]], dtype=complex).reshape(2,2,2,2)}

# Add C0...C23 to GATES
CLIFFORD_MATRICES = []
for i, params in enumerate(C1_PARAMS):
    mat = get_clifford_matrix(params)
    GATES[f'C{i}'] = mat
    CLIFFORD_MATRICES.append(mat)

# ------------------------------------------------------------------------------
#  Precompute Adjoint Map:  U_inv = U_idx^dagger 
#  We need to find which Cj satisfies Cj == Ci^dagger
# ------------------------------------------------------------------------------

ADJOINT_NAME = {}
ADJOINT_NAME['CZ'] = 'CZ' # CZ is self-adjoint

for i in range(24):
    U = CLIFFORD_MATRICES[i]
    U_dag = U.conj().T
    
    found = False
    for j in range(24):
        V = CLIFFORD_MATRICES[j]
        # Check if V == U_dag up to phase
        # V @ U should be Identity
        prod = V @ U
        # Check if proportional to Identity
        if np.isclose(np.abs(np.trace(prod)), 2.0):
            ADJOINT_NAME[f'C{i}'] = f'C{j}'
            found = True
            break
    
    if not found:
        raise ValueError(f"Could not find inverse for Clifford gate C{i}")
print("Adjoint map computed successfully.")


# ==============================================================================
#  Shadow Sampling Logic (Replicating log_shadow2.py structure)
# ==============================================================================

# def generate_shadows_for_state(target_state_fn, n_qubits, n_snapshots, depth):
#     """
#     Simulates the shadow acquisition process matching log_shadow2.py structure.
    
#     Structure per layer (log_shadow2.py):
#       1. Random 1Q Clifford on all qubits
#       2. CZ gate layer (with alternating connectivity)
#       3. Random 1Q Clifford on all qubits
      
#     Args:
#         target_state_fn (callable): Function returning the initial Statevector of rho.
#         n_qubits (int): Number of qubits.
#         n_snapshots (int): Number of snapshots.
#         depth (int): Depth (L) of the circuit.
#     """
#     data = []
    
#     for _ in range(n_snapshots):
#         # 1. Initialize state
#         psi = target_state_fn() # qiskit Statevector
        
#         # 2. Track gates for reconstruction
#         # recorded_gates will store the unitary U in order: U = U_last ... U_1
#         # we append them as we apply them (U_1, U_2...).
#         # MPO reconstruction will apply U^\dagger = U_1^\dagger ... U_last^\dagger (reverse order).
#         recorded_gates = []
        
#         # Helper to apply C_i
#         def apply_C(idx, qubit, state):
#             op = GATES[f'C{idx}']
#             return state.evolve(op, [qubit])
            
#         # Helper to apply CZ
#         def apply_CZ(q1, q2, state):
#             # CZ gate as 4x4 matrix
#             cz_4x4 = GATES['CZ'].reshape(4, 4)
#             return state.evolve(cz_4x4, [q1, q2])

#         # Loop over depths
#         for layer in range(depth):
#             # --- Step 1: Random 1Q Cliffords ---
#             rand_indices_1 = np.random.randint(0, 24, size=n_qubits)
#             for q in range(n_qubits):
#                 ridx = rand_indices_1[q]
#                 psi = apply_C(ridx, q, psi)
#                 recorded_gates.append( (f'C{ridx}', q) )
            
#             # --- Step 2: CZ Layer ---
#             start_qubit = 0 if layer % 2 == 0 else 1
            
#             # Linear chain neighbors
#             for q in range(start_qubit, n_qubits - 1, 2):
#                 psi = apply_CZ(q, q+1, psi)
#                 recorded_gates.append( ('CZ', q, q+1) )
                
#             # Periodic Boundary Condition (Ring) if Odd
#             if (layer % 2 == 1) and n_qubits > 2:
#                 psi = apply_CZ(n_qubits - 1, 0, psi)
#                 recorded_gates.append( ('CZ', n_qubits - 1, 0) )
                
#             # --- Step 3: Random 1Q Cliffords ---
#             rand_indices_2 = np.random.randint(0, 24, size=n_qubits)
#             for q in range(n_qubits):
#                 ridx = rand_indices_2[q]
#                 psi = apply_C(ridx, q, psi)
#                 recorded_gates.append( (f'C{ridx}', q) )

#         # 3. Measurement (Z-basis)
#         probs = psi.probabilities()
#         outcome_idx = np.random.choice(len(probs), p=probs)
        
#         # Format bitstring
#         fmt = f'0{n_qubits}b'
#         bitstring = format(outcome_idx, fmt) 
        
#         data.append((recorded_gates, bitstring))
        
#     return data


def measures_on_simulator_log_cliffords(qc, n_shadows, depth, batch_size=1000):
    """
    Generates shadow snapshots using layered Clifford structure.
    
    Structure per layer:
      1. Random 1Q Clifford on all qubits
      2. CZ gate layer (with alternating connectivity)
      3. Random 1Q Clifford on all qubits
    
    Args:
        qc (QuantumCircuit): The quantum circuit preparing the state rho.
        n_shadows (int): Total number of snapshots to collect.
        depth (int): Depth (L) of the layered Clifford circuit.
        batch_size (int): Number of circuits to process per batch (for consistency,
                          though batching is less critical with Statevector approach).
    
    Returns:
        list: A list of tuples [(gates, bitstring), ...] where 'gates' defines the 
              layered Clifford operations and 'bitstring' is the measurement outcome.
    """
    from qiskit.quantum_info import Statevector
    
    n_qubits = qc.num_qubits
    
    # Get the initial statevector from the circuit
    def get_initial_state():
        return Statevector.from_instruction(qc)
    
    snapshots = []
    
    # Helper to apply single-qubit Clifford C_i
    def apply_C(idx, qubit, state):
        op = GATES[f'C{idx}']
        return state.evolve(op, [qubit])
        
    # Helper to apply CZ
    def apply_CZ(q1, q2, state):
        # CZ gate as 4x4 matrix
        cz_4x4 = GATES['CZ'].reshape(4, 4)
        return state.evolve(cz_4x4, [q1, q2])
    
    # Process snapshots (batching is optional here since we're doing Statevector simulation)
    for snapshot_idx in range(n_shadows):
        # 1. Initialize state
        psi = get_initial_state()
        
        # 2. Track gates for reconstruction
        recorded_gates = []
        
        # Loop over depth layers
        for layer in range(depth):
            # --- Step 1: Random 1Q Cliffords ---
            rand_indices_1 = np.random.randint(0, 24, size=n_qubits)
            for q in range(n_qubits):
                ridx = rand_indices_1[q]
                psi = apply_C(ridx, q, psi)
                recorded_gates.append((f'C{ridx}', q))
            
            # --- Step 2: CZ Layer ---
            start_qubit = 0 if layer % 2 == 0 else 1
            
            # Linear chain neighbors
            for q in range(start_qubit, n_qubits - 1, 2):
                psi = apply_CZ(q, q+1, psi)
                recorded_gates.append(('CZ', q, q+1))
                
            # Periodic Boundary Condition (Ring) if Odd
            if (layer % 2 == 1) and n_qubits > 2:
                psi = apply_CZ(n_qubits - 1, 0, psi)
                recorded_gates.append(('CZ', n_qubits - 1, 0))
                
            # --- Step 3: Random 1Q Cliffords ---
            rand_indices_2 = np.random.randint(0, 24, size=n_qubits)
            for q in range(n_qubits):
                ridx = rand_indices_2[q]
                psi = apply_C(ridx, q, psi)
                recorded_gates.append((f'C{ridx}', q))

        # 3. Measurement (Z-basis)
        probs = psi.probabilities()
        outcome_idx = np.random.choice(len(probs), p=probs)
        
        # Format bitstring
        fmt = f'0{n_qubits}b'
        bitstring = format(outcome_idx, fmt)
        
        snapshots.append((recorded_gates, bitstring))
        
    return snapshots


# ==============================================================================
#  Constructing MPO 
# ==============================================================================

def generate_MPO_from_classical_shadow_log_cliffords(
    gate_list: list, 
    bitstring: str,
    upper_ind_id="k{}",
    lower_ind_id="b{}",
    site_tag_id="I{}"
) -> qtn.MatrixProductOperator:
    """
    Generate an MPO from a Log-Depth Shadow snapshot.
    """
    # Qiskit bitstring is little-endian (b_n...b_0).
    # quimb MPS expects site 0, site 1...
    # So we reverse it: bits[0] corresponds to q0.
    bits = [int(b) for b in bitstring[::-1]]
    n_qubits = len(bits)

    # --- Step 1: Build |b⟩ ---
    bitstring_str = ''.join(str(b) for b in bits)
    psi = qtn.MPS_computational_state(bitstring_str)

    # --- Step 2: Apply U† ---
    # U was applied as G1, G2, G3...
    # So |psi> = G_k ... G_1 |rho_init>
    # Inverting: U† = G_1† ... G_k†
    # We iterate REVERSED gate_list, applying G_i†
    
    for gate in reversed(gate_list):
        name = gate[0]
        qubits = gate[1:]
        
        # Find Adjoint
        adj_name = ADJOINT_NAME[name]
        
        # Get Matrix
        if adj_name == 'CZ':
            # CZ is tensor-based in quimb usually, but we can use gate_ with 4x4 matrix
            # for 2 qubits.
            G = GATES['CZ'].reshape(4, 4)
            psi.gate_(G, qubits, contract='swap+split') # Handles topology automatically
        else:
            # Single Qubit Gate
            G = GATES[adj_name]
            psi.gate_(G, qubits, contract='swap+split')

    # Compress
    psi.compress(max_bond=None, cutoff=1e-12)
    psi.ensure_bonds_exist()

    # --- Step 3: Form |ψ⟩⟨ψ| ---
    # Bra copy ⟨ψ| (upper)
    bra = psi.conj()
    bra.reindex_({psi.site_ind(i): upper_ind_id.format(i) for i in range(n_qubits)})
    bra_bonds = list(bra.inner_inds())
    bra.reindex_({ix: f'{ix}_bra' for ix in bra_bonds})

    # Ket copy |ψ⟩ (lower)
    ket = psi.copy()
    ket.reindex_({psi.site_ind(i): lower_ind_id.format(i) for i in range(n_qubits)})
    ket_bonds = list(ket.inner_inds())
    ket.reindex_({ix: f'{ix}_ket' for ix in ket_bonds})

    # Combine
    rho_tn = bra & ket
    for i in range(n_qubits):
        rho_tn ^= site_tag_id.format(i)
        
    rho_tn.fuse_multibonds_()
    
    rho_tn.view_as_(
        qtn.MatrixProductOperator,
        cyclic=False,
        L=n_qubits,
        upper_ind_id=upper_ind_id,
        lower_ind_id=lower_ind_id)
    
    rho_tn.ensure_bonds_exist()
    rho_tn.compress(max_bond=None, cutoff=1e-12)

    return rho_tn


# ==============================================================================
#  Helpers
# ==============================================================================

def pauli_string_to_mpo(pauli_str, upper_ind_id="k{}", lower_ind_id="b{}"):
    arrays = []
    for char in pauli_str:
        if char == 'I': mat = GATES['I']
        elif char == 'X': mat = GATES['X']
        elif char == 'Y': mat = GATES['Y']
        elif char == 'Z': mat = GATES['Z']
        arrays.append(mat.reshape(1, 1, 2, 2))
    return qtn.MatrixProductOperator(arrays, shape='lrud', upper_ind_id=upper_ind_id, lower_ind_id=lower_ind_id)

def compute_observable_from_snapshot(rho_proj, pauli_str, n_qubits):
    obs_mpo = pauli_string_to_mpo(pauli_str, upper_ind_id="b{}", lower_ind_id="k{}")
    tn = (rho_proj & obs_mpo)
    tr_rho_obs = tn.contract(all, optimize='auto-hq')
    
    is_identity = all(c == 'I' for c in pauli_str)
    tr_obs = 2**n_qubits if is_identity else 0.0
    
    val = (2**n_qubits + 1) * tr_rho_obs - tr_obs
    return val

#%% ==============================================================================
#  Main Verification
# ==============================================================================

if __name__ == "__main__":
    from qiskit.quantum_info import Statevector
    
    # Setup GHZ circuit
    N_QUBITS = 3
    qc_ghz = QuantumCircuit(N_QUBITS)
    qc_ghz.h(0)
    qc_ghz.cx(0, 1)
    qc_ghz.cx(0, 2)
        
    # Generate Shadows
    DEPTH = 8  # Number of layers
    N_SNAPSHOTS = 1000
    print(f"Generating {N_SNAPSHOTS} shadows (Depth={DEPTH}) for GHZ state...")
    
    shadow_data = measures_on_simulator_log_cliffords(qc_ghz, N_SNAPSHOTS, DEPTH)
    
    # Verify Observables
    test_paulis = {
        "XXX": 1.0, "ZZZ": 0.0, "ZZI": 1.0, "IZZ": 1.0, "ZII": 0.0
    }
    
    results = {k: [] for k in test_paulis}
    
    print("\n=== Processing Snapshots ===")
    for i, (gates, bits) in enumerate(shadow_data):
        rho = generate_MPO_from_classical_shadow_log_cliffords(gates, bits)
        
        for p in test_paulis:
            val = compute_observable_from_snapshot(rho, p, N_QUBITS)
            results[p].append(val)
            
        if (i+1) % 50 == 0:
            print(f"... {i+1}/{N_SNAPSHOTS}")
            
    print("\n=== Results ===")
    print(f"{'Pauli':<6} | {'True':<6} | {'Est':<8} | {'Error':<8}")
    for p, true_v in test_paulis.items():
        est = np.mean(results[p]).real
        err = abs(est - true_v)
        print(f"{p:<6} | {true_v:>6.1f} | {est:>8.3f} | {err:>8.3f}")

    # Draw the MPO to verify clean structure
    print("\nMPO structure:")
    rho.show()
    rho.draw()
# %%
