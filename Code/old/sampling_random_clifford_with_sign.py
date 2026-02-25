#%%
import numpy as np
import random
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit.quantum_info import Clifford, Pauli

#%%
# ==============================================================================
# 1. Random Clifford Sampling (arXiv:2008.06011v4) with Sign Tracking
# ==============================================================================

def sample_random_clifford(n_qubits: int) -> list:
    """
    Generates a random n-qubit Clifford circuit using the algorithm
    from arXiv:2008.06011v4, keeping track of signs to ensure uniform sampling.
    """
    if n_qubits < 1:
        return []
        
    circuit = []

    # Main loop iterates n times, from l=0 to n-1
    for l in range(n_qubits):
        k = n_qubits - l
        
        # Sample anticommuting pair AND their signs
        pa, pb, sa, sb = sample_anticommuting_pair(k)
    
        # Sweep the pair while tracking sign updates
        sub_circuit = sweep_pauli_pair(pa, pb, sa, sb)
        
        # Append to circuit with index remapping
        for gate in sub_circuit:
            operator = gate[0]
            mapped_indices = tuple(idx + l for idx in gate[1:])
            circuit.append((operator,) + mapped_indices)
            
    return circuit

def sample_anticommuting_pair(k: int) -> tuple[np.ndarray, np.ndarray, int, int]:
    """
    Samples a random pair of k-qubit anticommuting Paulis with random signs.
    """
    def random_pauli(k: int) -> np.ndarray:
        return np.random.randint(0, 2, size=2*k, dtype=bool)

    def does_commute(pa: np.ndarray, pb: np.ndarray) -> bool:
        k = len(pa) // 2
        xa, za = pa[:k], pa[k:]
        xb, zb = pb[:k], pb[k:]
        return (np.dot(xa.astype(int), zb.astype(int)) + 
                np.dot(za.astype(int), xb.astype(int))) % 2 == 0

    pa = random_pauli(k)
    pb = random_pauli(k)

    # Rejection sampling
    while does_commute(pa, pb) or np.all(pa == False):
        pa = random_pauli(k)
        pb = random_pauli(k)

    # Initialize random signs s_a, s_b in {0, 1}
    sa = random.randint(0, 1)
    sb = random.randint(0, 1)
        
    return pa, pb, sa, sb

def sweep_pauli_pair(pa: np.ndarray, pb: np.ndarray, sa: int, sb: int) -> list:
    """
    Transforms (Pa, Pb) -> (X_1, Z_1) tracking the signs.
    """
    k = len(pa) // 2
    if k == 0:
        return []
        
    circuit = []
    
    # Signs and Paulis are mutable
    signs = [sa, sb]
    paulis = [pa.copy(), pb.copy()]
    
    # --- Helper Functions with Sign Updates ---
    def apply_H(q: int):
        circuit.append(('H', q))
        for i, p in enumerate(paulis):
            signs[i] ^= (p[q] & p[q+k]) 
            p[q], p[q+k] = p[q+k], p[q]

    def apply_S(q: int):
        circuit.append(('S', q))
        for i, p in enumerate(paulis):
            signs[i] ^= (p[q] & p[q+k])
            p[q+k] = p[q+k] ^ p[q]

    def apply_CX(q_ctrl: int, q_targ: int):
        circuit.append(('CX', q_ctrl, q_targ))
        for i, p in enumerate(paulis):
            xc, zc = p[q_ctrl], p[q_ctrl+k]
            xt, zt = p[q_targ], p[q_targ+k]
            signs[i] ^= (xc & zt) & (xt ^ zc ^ 1)
            p[q_targ] = xt ^ xc
            p[q_ctrl+k] = zc ^ zt

    def apply_SWAP(q1: int, q2: int):
        circuit.append(('SWAP', q1, q2))
        for p in paulis:
            p[q1], p[q2] = p[q2], p[q1]
            p[q1+k], p[q2+k] = p[q2+k], p[q1+k]

    # --- Step 1: Clear Z-block of first row ---
    for q in range(k):
        if paulis[0][q+k]: # z_q
            if paulis[0][q]:   # x_q
                apply_S(q) 
            else:
                apply_H(q)

    # --- Step 2: Make first row a single X ---
    x_indices = np.where(paulis[0][:k])[0].tolist()
    while len(x_indices) > 1:
        for i in range(len(x_indices) // 2):
            apply_CX(x_indices[2*i], x_indices[2*i+1])

        new_indices = [x_indices[2*i] for i in range(len(x_indices) // 2)]
        if len(x_indices) % 2 == 1:
            new_indices.append(x_indices[-1])
        x_indices = new_indices
    
    # --- Step 3: Move the single X to qubit 0 ---
    if not paulis[0][0]: 
        if x_indices: 
            apply_SWAP(0, x_indices[0])

    # --- Step 4: Normalize the second row ---
    is_z0 = paulis[1][k] and np.all(paulis[1][:k] == False) and np.all(paulis[1][k+1:] == False)

    if not is_z0:
        apply_H(0)
        
        # Repeat Step 1 for pb
        for q in range(k):
            if paulis[1][q+k]:
                if paulis[1][q]:
                    apply_S(q)
                else:
                    apply_H(q)
        
        # Repeat Step 2 for pb
        x_indices_b = np.where(paulis[1][:k])[0].tolist()
        while len(x_indices_b) > 1:
            for i in range(len(x_indices_b) // 2):
                apply_CX(x_indices_b[2*i], x_indices_b[2*i+1])
            
            new_indices = [x_indices_b[2*i] for i in range(len(x_indices_b) // 2)]
            if len(x_indices_b) % 2 == 1:
                new_indices.append(x_indices_b[-1])
            x_indices_b = new_indices
        
        apply_H(0)

    # --- Step 5: Clear sign bits ---
    final_sa = signs[0]
    final_sb = signs[1]
    
    if final_sa == 0 and final_sb == 1:
        circuit.append(('X', 0)) 
    elif final_sa == 1:
        if final_sb == 1:
            circuit.append(('Y', 0))
        else:
            circuit.append(('Z', 0))
            
    return circuit

# ==============================================================================
# 2. Qiskit Integration (Modified to store Gate Lists)
# ==============================================================================

def apply_tuple_gates_to_qiskit(qc, gate_list):
    """Helper to apply a list of gate tuples to a Qiskit circuit."""
    for instr in gate_list:
        name, qubits = instr[0], instr[1:]
        if name == 'H': qc.h(qubits[0])
        elif name == 'S': qc.s(qubits[0])
        elif name == 'X': qc.x(qubits[0])
        elif name == 'Y': qc.y(qubits[0])
        elif name == 'Z': qc.z(qubits[0])
        elif name == 'CX': qc.cx(qubits[0], qubits[1])
        elif name == 'SWAP': qc.swap(qubits[0], qubits[1])

def sample_clifford_shadow_snapshots(qc_base, n_shadows):
    """
    Applies random Cliffords, measures, and stores (gate_list, bitstring).
    """
    n_qubits = qc_base.num_qubits
    backend = AerSimulator()
    snapshots = []

    for _ in range(n_shadows):
        # 1. Generate random Clifford gates (Lightweight list of tuples)
        clifford_gates = sample_random_clifford(n_qubits)
        
        # 2. Create the shadow circuit for simulation only
        qc_shadow = qc_base.copy()
        apply_tuple_gates_to_qiskit(qc_shadow, clifford_gates)
        qc_shadow.measure_all()
        
        # 3. Simulate
        job = backend.run(transpile(qc_shadow, backend), shots=1)
        bitstring = list(job.result().get_counts().keys())[0]
        
        # 4. STORE ONLY THE GATE LIST (Not the full object)
        snapshots.append((clifford_gates, bitstring))
        
    return snapshots

# ==============================================================================
# 3. Shadow Estimation (Modified to rebuild Clifford from List)
# ==============================================================================

def estimate_shadow_observable(snapshots, obs_str):
    """
    Computes expectation value <O> from compressed snapshots (gate_list, bitstring).
    """
    n_qubits = len(obs_str)
    dim = 2**n_qubits
    pauli_op = Pauli(obs_str)
    sum_val = 0.0
    
    # We reuse a single QuantumCircuit object to speed up reconstruction
    # (Re-creating QuantumCircuit is faster than re-creating Clifford objects from scratch without one)
    
    for clifford_gates, bitstring in snapshots:
        # 1. Reconstruct the Clifford Operator on the fly
        # We need a temporary circuit to convert the gate list into a Qiskit Clifford
        qc_temp = QuantumCircuit(n_qubits)
        apply_tuple_gates_to_qiskit(qc_temp, clifford_gates)
        
        # Creating a Clifford object from the circuit is efficient enough for estimation
        U_clifford = Clifford(qc_temp)
        
        # 2. Conjugate Pauli: P' = U * P * U_dagger
        evolved_pauli = pauli_op.evolve(U_clifford, frame='s')
        
        # 3. Compute trace logic (same as before)
        if np.any(evolved_pauli.x):
            snapshot_val = 0.0
        else:
            sign = 1 if evolved_pauli.phase == 0 else -1
            for i in range(n_qubits):
                bit_val = int(bitstring[n_qubits - 1 - i])
                if evolved_pauli.z[i] and bit_val == 1:
                    sign *= -1
            snapshot_val = sign

        # 4. Shadow Inversion
        sum_val += (dim + 1) * snapshot_val
        
    return sum_val / len(snapshots)


# ==============================================================================
# 4. Main Execution (Bell State Test)
# ==============================================================================

if __name__ == "__main__":
    # Prepare the BELL state
    N_QUBITS = 2
    qc_bell = QuantumCircuit(N_QUBITS)
    qc_bell.h(0)
    qc_bell.cx(0, 1)

    print("State: Bell State (|00> + |11>)/sqrt(2)")

    # Sample the shadows
    N_SHADOWS = 1000  # Adjusted for reasonable runtime in a script
    print(f"Sampling {N_SHADOWS} shadows...")
    shadow_snapshots = sample_clifford_shadow_snapshots(qc_bell, N_SHADOWS)

    # Define observables and ground truth
    observables_a_tester = {
        "ZZ": 1.0,
        "XX": 1.0,
        "YY": -1.0,
        "IZ": 0.0,
        "ZI": 0.0,
        "IX": 0.0,
        "XI": 0.0
    }

    print("\n--- Reconstruction Test Results ---")

    # Estimate and compare
    for obs_str, vraie_valeur in observables_a_tester.items():
        valeur_estimee = estimate_shadow_observable(shadow_snapshots, obs_str)
        
        print(f"Observable: <{obs_str}>")
        print(f"  True Value      : {vraie_valeur:>7.4f}")
        print(f"  Estimated Value : {valeur_estimee:>7.4f}")
        print(f"  Error           : {abs(vraie_valeur - valeur_estimee):>7.4f}\n")
# %%
