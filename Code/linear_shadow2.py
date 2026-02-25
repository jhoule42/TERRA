#%%
import numpy as np
import random
try:
    import matplotlib.pyplot as plt
except ImportError:
    plt = None
except AttributeError:
    # Handle the specific _ARRAY_API error in broken environments
    plt = None
from collections import Counter
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit.quantum_info import Clifford, Pauli
from itertools import product
from qiskit.quantum_info import Statevector
from qiskit.circuit.random import random_clifford_circuit

#%%
# ==============================================================================
#  Random Clifford Generators
# ==============================================================================

def sample_random_clifford(n_qubits: int) -> list:
    """ Generates a random n-qubit Clifford circuit using the algorithm
    from arXiv:2008.06011v4.
    Args:
        n_qubits (int): The number of qubits in the system.

    Returns:
        list: A list of gate tuples [('gate', qubit_idx), ...] representing the circuit.
    """

    if n_qubits < 1:
        return []
    
    # The full circuit
    circuit = []

    # Main loop iterates n times, from l=0 to n-1
    for l in range(n_qubits):
        # k is the number of qubits in the current subproblem
        k = n_qubits - l

        # Sample anticommuting pair (section 4.1)
        pa, pb, sa, sb = sample_anticommuting_pair(k)

        # Sweep the pair (section 4.2)
        sub_circuit = sweep_pauli_pair(pa, pb, sa, sb)

        # Append to circuit
        for gate in sub_circuit:
            operator = gate[0]

            # Remap qubit indices by adding the offset 'l'
            mapped_indices = tuple(idx + l for idx in gate[1:])
            circuit.append((operator,) + mapped_indices)

    return circuit


def sample_anticommuting_pair(k: int):
    """ Samples a random pair of k-qubit anticommuting Paulis, P_a and P_b.
    Each Pauli is represented by a (2*k) boolean vector [x_1...x_k, z_1...z_k].
    Section 4.1 of the paper. """

    def random_pauli(k):
        """ Returns a random k-qubit Pauli as a 2k-bit vector ."""
        return np.random.randint(0, 2, size=2*k, dtype=bool)
    
    def does_commute(pa, pb):
        """ Checks if two Paulis commute.
        Commutation rule: P_a and P_b commute iff
        (x_a . z_b + z_a . x_b) mod 2 == 0. """
        k = len(pa) // 2
        xa, za, xb, zb = pa[:k], pa[k:], pb[:k], pb[k:]
        return (np.dot(xa.astype(int), zb.astype(int)) + np.dot(za.astype(int), xb.astype(int))) % 2 == 0
    
    pa, pb = random_pauli(k), random_pauli(k)

    # If the pair commute, we discard them and repeat the process.
    while does_commute(pa, pb) or np.all(pa == False):
        pa, pb = random_pauli(k), random_pauli(k)

    return pa, pb, random.randint(0, 1), random.randint(0, 1)


def sweep_pauli_pair(pa, pb, sa, sb):
    """
    Finds a gate sequence to transform (Pa, Pb) -> (X_0, Z_0).
    Implementation of the sweeping algorithm described in Section 4.2.
    
    Args:
        pa, pb: The 2k-bit vectors for the Paulis (format: [x_0...x_{k-1}, z_0...z_{k-1}]).
        sa, sb: The sign bits for the Paulis (0 for +1, 1 for -1).

    Returns:
        A list of gates for the sub-circuit.
    """

    k = len(pa) // 2
    if k == 0:
        return []
    circuit = []
    signs, paulis = [sa, sb], [pa.copy(), pb.copy()]
    
    def apply_H(q):
        """Apply Hadamard gate to qubit q."""
        circuit.append(('H', q))
        for i, p in enumerate(paulis):
            signs[i] ^= (p[q] & p[q+k]); p[q], p[q+k] = p[q+k], p[q]

    def apply_S(q):
        """Apply Phase gate to qubit q."""
        circuit.append(('S', q))
        for i, p in enumerate(paulis):
            signs[i] ^= (p[q] & p[q+k]); p[q+k] ^= p[q]

    def apply_CX(c, t):
        """Apply CNOT gate."""
        circuit.append(('CX', c, t))
        for i, p in enumerate(paulis):
            signs[i] ^= (p[c] & p[t+k]) & (p[t] ^ p[c+k] ^ 1)
            p[t] ^= p[c]; p[c+k] ^= p[t+k]

    def apply_SWAP(q1, q2):
        """ Apply SWAP by directly swapping the tableau entries. """
        circuit.append(('SWAP', q1, q2))
        for p in paulis:
            p[q1], p[q2] = p[q2], p[q1]; p[q1+k], p[q2+k] = p[q2+k], p[q1+k]


    # 1) Clear Z-block of first row (p_a)
    # for q in range(k):
    #     if paulis[0][q+k]: apply_S(q) if paulis[0][q] else apply_H(q)
    for q in range(k):
        if paulis[0][q+k]: # z_q
            if paulis[0][q]:   # x_q
                apply_S(q) # Clears Z from Y
            else:
                apply_H(q) # Clears Z from Z
    
    # 2) Make first row a single X
    x_indices = np.where(paulis[0][:k])[0].tolist()

    while len(x_indices) > 1:
        for i in range(len(x_indices) // 2):
            apply_CX(x_indices[2*i], x_indices[2*i+1])
        x_indices = [x_indices[2*i] for i in range(len(x_indices)//2)] + ([x_indices[-1]] if len(x_indices)%2 else [])
    
    # --- Step 3: Move the singleton X to the first qubit ---
    # Goal: Ensure P_a is now X on qubit 0.
    # We swap qubit 0 with the qubit holding the last remaining X component.
    if not paulis[0][0] and x_indices:
        apply_SWAP(0, x_indices[0])

    # --- Step 4: Normalize the second Pauli (P_b) ---
    # Goal: Transform P_b into Z_0.
    # First, check if P_b is already Z_0 (up to sign). If so we skip.
    # Note: paulis[1][k] checks Z on q0; np.any checks rest are identity.
    if not (paulis[1][k] and not np.any(paulis[1][:k]) and not np.any(paulis[1][k+1:])):
        apply_H(0)
        for q in range(k):
            if paulis[1][q+k]: apply_S(q) if paulis[1][q] else apply_H(q)
        x_indices_b = np.where(paulis[1][:k])[0].tolist()
        while len(x_indices_b) > 1:
            for i in range(len(x_indices_b) // 2): apply_CX(x_indices_b[2*i], x_indices_b[2*i+1])
            x_indices_b = [x_indices_b[2*i] for i in range(len(x_indices_b)//2)] + ([x_indices_b[-1]] if len(x_indices_b)%2 else [])
        apply_H(0)


    # --- Step 5: Clear sign bits ---
    # Goal: Ensure the final operators are +X_0 and +Z_0[cite: 258].
    fs_a, fs_b = signs[0], signs[1]
    
    # If P_a has sign (fs_a=1), we need an operator that anticommutes with X_0 but commutes with Z_0 -> Z_0.
    # If P_b has sign (fs_b=1), we need an operator that anticommutes with Z_0 but commutes with X_0 -> X_0.
    # The paper combines these cases:
    if fs_a == 0 and fs_b == 1:
        # Apply X_0 (commutes with X_0, anticommutes with Z_0)
        circuit.append(('X', 0))
    elif fs_a == 1:
        # If both have signs, apply Y_0 (anticommutes with both). 
        # If only P_a has sign, apply Z_0[cite: 262].
        circuit.append(('Y', 0)) if fs_b == 1 else circuit.append(('Z', 0))

    return circuit


def apply_tuple_gates_to_qiskit(qc, gate_list):
    """ Helper to apply a list of gate tuples to a Qiskit circuit."""
    for instr in gate_list:
        name, qubits = instr[0], instr[1:]
        if name == 'H': qc.h(qubits[0])
        elif name == 'S': qc.s(qubits[0])
        elif name == 'X': qc.x(qubits[0])
        elif name == 'Y': qc.y(qubits[0])
        elif name == 'Z': qc.z(qubits[0])
        elif name == 'CX': qc.cx(qubits[0], qubits[1])
        elif name == 'CZ': qc.cz(qubits[0], qubits[1])
        elif name == 'SWAP': qc.swap(qubits[0], qubits[1])

# ==============================================================================
#  Local Shadows
# ==============================================================================

def sample_local_clifford_layer(n_qubits: int) -> list:
    """ 
    Generates a tensor product of random single-qubit Cliffords.
    This corresponds to the unitary U = U_1 (x) U_2 (x) ... (x) U_N,
    where each U_i is drawn uniformly from the single-qubit Clifford.

    Args:
        n_qubits (int): Number of qubits in the circuit.

    Returns:
        list: A flat list of gate tuples [('gate_name', qubit_index), ...] representing
              the full layer of local operations.
    """
    layer_gates = []
    for q in range(n_qubits):
        # reuse the random sampler for a 1-qubit system
        gates_q0 = sample_random_clifford(1)
        
        # Remap the gate from acting on qubit 0 to acting on qubit q
        for instr in gates_q0:
            layer_gates.append((instr[0], q))
            
    return layer_gates


def sample_local_shadow_snapshots_batched(qc, n_shadows, batch_size=1000):
    """
    Generates measurement snapshots for Local Classical Shadows using batch processing.

    For each snapshot k:
    1. Apply a random unitary U^(k) = (x) U_i to the state rho.
    2. Measure in the computational basis to get bitstring |b^(k)>.
    3. Store the pair (U^(k), b^(k)).

    Args:
        qc (QuantumCircuit): The quantum circuit preparing the state rho.
        n_shadows (int): Total number of snapshots (K) to collect.
        batch_size (int): Number of circuits to submit to the backend in a single job.
                          Higher values reduce overhead but increase memory usage.

    Returns:
        list: A list of tuples [(gates, bitstring), ...], where 'gates' is the list 
              of instructions for the random unitary and 'bitstring' is the measurement outcome.
    """
    n_qubits = qc.num_qubits
    backend = AerSimulator()
    snapshots = []
    
    # Process the total requested shadows in chunks
    for i in range(0, n_shadows, batch_size):
        current_batch_size = min(batch_size, n_shadows - i)
        circuits_to_run = []
        batch_gates = []
        
        for _ in range(current_batch_size):
            # 1. Generate the random local basis change (tensor product of Cliffords)
            clifford_gates = sample_local_clifford_layer(n_qubits)
            batch_gates.append(clifford_gates)
            
            # 2. Append this layer to the original circuit
            qc_shadow = qc.copy()
            apply_tuple_gates_to_qiskit(qc_shadow, clifford_gates)
            
            # 3. Measure all qubits in the Z basis
            qc_shadow.measure_all()
            circuits_to_run.append(qc_shadow)
        
        # Execute the batch of circuits
        job = backend.run(transpile(circuits_to_run, backend, optimization_level=0), shots=1, memory=True)
        result = job.result()
        
        # Extract results mapping specific circuits to their random gates
        for idx, gates in enumerate(batch_gates):
            # memory=True returns the raw bitstring for the single shot
            bitstring = list(result.get_counts(idx).keys())[0]
            snapshots.append((gates, bitstring))
            
    return snapshots


def estimate_local_shadow_observable(snapshots, obs_str, n_qubits):
    """ Local Shadow Estimator: rho = (x) (3 Udag |b><b| U - I)
    Args:
        snapshots (list): List of (gate_list, bitstring) tuples.
        obs_str (str): The Pauli string to measure (e.g., "XZI").
        n_qubits (int): Total number of qubits.

    Returns:
        float: The estimated expectation value of the observable.
    """

    # Helper to construct Qiskit Clifford objects from gate names
    def make_clifford(name):
        qc = QuantumCircuit(1)
        if name == 'H': qc.h(0)
        elif name == 'S': qc.s(0)
        elif name == 'X': qc.x(0)
        elif name == 'Y': qc.y(0)
        elif name == 'Z': qc.z(0)
        return Clifford(qc)
    
    CLIFF_MAP = {k: make_clifford(k) for k in ['H','S','X','Y','Z']}
    identity_1q = Clifford(np.eye(2))
    total_sum = 0.0
    
    # Iterate over every snapshot
    for clifford_gates, bitstring in snapshots:
        snapshot_val = 1.0
        full_pauli = Pauli(obs_str)
        
        # Iterate over qubits
        for qubit_idx in range(n_qubits):
            is_z = full_pauli.z[qubit_idx]
            is_x = full_pauli.x[qubit_idx]
            
            # If the Pauli at this index is Identity,
            # the contribution is Tr(I * rho_i) = 1
            if not is_z and not is_x:
                continue
            
            # Reconstruct the local Clifford U_i acting on this qubit
            U_local = identity_1q.copy()
            for instr in clifford_gates:
                if instr[1] == qubit_idx and instr[0] in CLIFF_MAP:
                    U_local = U_local.compose(CLIFF_MAP[instr[0]])

            # Get the specific Pauli P_i (X, Y, or Z)
            if is_x and not is_z: p_local = Pauli('X')
            elif is_x and is_z:   p_local = Pauli('Y')
            elif not is_x and is_z: p_local = Pauli('Z')
            
            # Evolve the Pauli: P' = U_i P_i U_i^dag
            evolved_p = p_local.evolve(U_local, frame='s')
            
            # If P' contains an X component (i.e., it is X or Y), it maps |0> to |1>.
            # Therefore <b| P' |b> is strictly 0. 
            if evolved_p.x[0]: 
                snapshot_val = 0.0
                break # The entire tensor product becomes 0 

            # Compute the expectation value <b| P' |b>
            term_sign = 1 if evolved_p.phase == 0 else -1
            # We assume bitstring corresponds to [q_{N-1}, ... q_0].
            measured_bit = int(bitstring[n_qubits - 1 - qubit_idx])
            
            # If P' is Z, the eigenvalue is (-1)^b_i
            if evolved_p.z[0] and measured_bit == 1:
                term_sign *= -1

            # Apply the Shadow scaling factor
            snapshot_val *= (3 * term_sign)
            
        total_sum += snapshot_val

    return total_sum / len(snapshots)


# =======================================================
#  Global Shadows
# =======================================================

def sample_global_shadow_snapshots_batched(qc, n_shadows, batch_size=1000):
    """ 
    Generates GLOBAL shadow snapshots. 
    Applies one random N qubit Clifford U per snapshot.

    Args:
        qc (QuantumCircuit): The quantum circuit preparing the state rho.
        n_shadows (int): Total number of snapshots to collect.
        batch_size (int): Number of circuits to submit per job.

    Returns:
        list: A list of tuples [(gates, bitstring), ...] where 'gates' defines the 
              global Clifford U and 'bitstring' is the measurement outcome.
    """
    n_qubits = qc.num_qubits
    backend = AerSimulator()
    snapshots = []
    
    for i in range(0, n_shadows, batch_size):
        current_batch_size = min(batch_size, n_shadows - i)
        circuits_to_run = []
        batch_gates = []
        
        for _ in range(current_batch_size):
            # Generate a SINGLE global random Clifford for N qubits
            clifford_gates = sample_random_clifford(n_qubits)
            batch_gates.append(clifford_gates)
            
            # Apply U to the state rho
            qc_shadow = qc.copy()
            apply_tuple_gates_to_qiskit(qc_shadow, clifford_gates)

            # Measure all qubits in the computational basis
            qc_shadow.measure_all()
            circuits_to_run.append(qc_shadow)
        
        # Execute batch
        job = backend.run(transpile(circuits_to_run, backend, optimization_level=0), shots=1, memory=True)
        result = job.result()
        
        # Collect results
        for idx, gates in enumerate(batch_gates):
            bitstring = list(result.get_counts(idx).keys())[0]
            snapshots.append((gates, bitstring))
            
    return snapshots

def estimate_global_shadow_observable(snapshots, obs_str, n_qubits):
    """
    Global Shadow Estimator.
    Formula: rho = (2^N + 1) Udag |b><b| U - I
    Estimator for O: (2^N + 1) * <b| U O Udag |b> if U O Udag is diagonal.
    
    Args:
        snapshots (list): List of (gate_list, bitstring) tuples.
        obs_str (str): The Pauli string to estimate (e.g., "ZZ").
        n_qubits (int): Number of qubits.

    Returns:
        float: The estimated expectation value.
    """
    full_pauli = Pauli(obs_str)
    total_sum = 0.0
    
    # Circuit to reconstruct Clifford object
    empty_qc = QuantumCircuit(n_qubits)
    
    for gate_list, bitstring in snapshots:
        # Reconstruct the Clifford U
        qc_u = empty_qc.copy()
        apply_tuple_gates_to_qiskit(qc_u, gate_list)
        U_clifford = Clifford(qc_u)
        
        #  Evolve P' = U P U^dag
        evolved_p = full_pauli.evolve(U_clifford, frame='s')
        
        # Check if P' is diagonal (no X components)
        if np.any(evolved_p.x):
            continue # Expectation <b|P'|b> is 0
        
        # Calculate Parity <b|P'|b>
        # Start with the phase of P' (0=+1, 2=-1)
        val = 1.0 if evolved_p.phase == 0 else -1.0
        
        for i in range(n_qubits):
            # If Z acts on qubit i
            if evolved_p.z[i]:
                # Qiskit bitstring is little-endian (index 0 is rightmost)
                bit_val = int(bitstring[n_qubits - 1 - i])
                if bit_val == 1:
                    val *= -1
                    
        # Apply scaling factor (2^N + 1)
        total_sum += val * (2**n_qubits + 1)

    return total_sum / len(snapshots)

# ==============================================================================
#  Helpers for Validation
# ==============================================================================

def pauli_to_string(pauli: np.ndarray) -> str:
    n = len(pauli) // 2
    x, z = pauli[:n], pauli[n:]
    s = ""
    for i in range(n):
        if x[i] and z[i]: s += "Y"
        elif x[i]: s += "X"
        elif z[i]: s += "Z"
        else: s += "I"
    return s

def apply_circuit_to_pauli_symplectic(circuit: list, pauli: np.ndarray) -> np.ndarray:
    """ Helper for distribution check (ignores phases). """
    n = len(pauli) // 2
    p = pauli.copy()
    for gate in circuit:
        op = gate[0]
        qs = gate[1:]
        if op == 'H':
            q = qs[0]
            p[q], p[q+n] = p[q+n], p[q]
        elif op == 'S':
            q = qs[0]
            p[q+n] = p[q+n] ^ p[q]
        elif op == 'CX':
            q_ctrl, q_targ = qs
            p[q_targ] = p[q_targ] ^ p[q_ctrl]
            p[q_ctrl+n] = p[q_ctrl+n] ^ p[q_targ+n]
        elif op == 'SWAP':
            q1, q2 = qs
            p[q1], p[q2] = p[q2], p[q1]
            p[q1+n], p[q2+n] = p[q2+n], p[q1+n]
    return p

# ==============================================================================
#  MAIN EXECUTION
# ==============================================================================

if __name__ == "__main__":

    # ==========================================================================
    # Validation: Random Clifford Distribution
    # ==========================================================================
    print("=== Validation: Random Clifford Distribution ===")
    N_QUBITS = 3
    N_SAMPLES = 100000
    
    # We track where the Pauli Z on the last qubit is mapped to
    p0 = np.zeros(2 * N_QUBITS, dtype=bool)
    p0[2 * N_QUBITS - 1] = True 
    
    results = []
    for _ in range(N_SAMPLES):
        C = sample_random_clifford(N_QUBITS)
        p_final = apply_circuit_to_pauli_symplectic(C, p0)
        results.append(pauli_to_string(p_final))
        
    counts = Counter(results)
    expected_count = 4**N_QUBITS - 1
    print(f"Unique Paulis observed: {len(counts)}/{expected_count}")

    # --- Plot Histogram ---
    plt.figure(figsize=(16, 6))
    sorted_keys = sorted(counts.keys())
    sorted_vals = [counts[k] for k in sorted_keys]
    plt.bar(sorted_keys, sorted_vals, color='skyblue', edgecolor='black')
    
    # Plot expected uniform line
    avg_count = N_SAMPLES / expected_count
    plt.axhline(y=avg_count, color='r', linestyle='--', label=f'Expected (~{avg_count:.1f})')
    plt.title(f"Distribution of Conjugated Pauli Z_last (N={N_QUBITS})")
    plt.xlabel("Pauli String")
    plt.ylabel("Frequency")
    plt.xticks(rotation=45)
    plt.legend()
    plt.tight_layout()
    plt.show()


    # ================================
    #       Bell State Analysis
    # ================================
    N_SHADOWS = 2000 
    qc_bell = QuantumCircuit(2)
    qc_bell.h(0)
    qc_bell.cx(0, 1)
    
    # Exact statevector for computing all observable values
    sv_bell = Statevector(qc_bell)
    print(f"\n=== Bell State Analysis ({N_SHADOWS} snapshots) ===")
    
    # Run Shadows (LOCAL & GLOBAL)
    snapshots_local = sample_local_shadow_snapshots_batched(qc_bell, N_SHADOWS)
    snapshots_global = sample_global_shadow_snapshots_batched(qc_bell, N_SHADOWS)

    # Specific observables of interest for Bell state (|00>+|11>)
    observables_bell = ["ZZ", "XX", "YY", "ZI", "IZ"]

    print(f"{'Obs':<5} | {'True':<5} | {'Local Est':<10} | {'Global Est':<10}")
    print("-" * 45)

    for obs in observables_bell:
        true_val = sv_bell.expectation_value(Pauli(obs)).real
        val_loc = estimate_local_shadow_observable(snapshots_local, obs, 2)
        val_glo = estimate_global_shadow_observable(snapshots_global, obs, 2)

        print(f"{obs:<5} | {true_val:>6.3f} | {val_loc:>10.3f} | {val_glo:>10.3f}")

    # ================================
    #       GHZ State Analysis
    # ================================
    N_QUBITS_GHZ = 3
    N_SHADOWS_GHZ = 2000

    qc_ghz = QuantumCircuit(3)
    qc_ghz.h(0)
    qc_ghz.cx(0, 1)
    qc_ghz.cx(0, 2)
    sv_ghz = Statevector(qc_ghz)

    # Run Shadows (LOCAL & GLOBAL)
    snapshots_ghz_local = sample_local_shadow_snapshots_batched(qc_ghz, N_SHADOWS_GHZ)
    snapshots_ghz_global = sample_global_shadow_snapshots_batched(qc_ghz, N_SHADOWS_GHZ)

    # Specific observables of interest for GHZ state (|000>+|111>)
    observables_ghz = ["ZZZ", "XXX", "YYX", "ZII"]

    print(f"\n=== GHZ State Analysis ({N_SHADOWS_GHZ} snapshots) ===")
    print(f"{'Obs':<5} | {'True':<5} | {'Local Est':<10} | {'Global Est':<10}")
    print("-" * 45)

    for obs in observables_ghz:
        true_val = sv_ghz.expectation_value(Pauli(obs)).real
        val_loc = estimate_local_shadow_observable(snapshots_ghz_local, obs, 3)
        val_glo = estimate_global_shadow_observable(snapshots_ghz_global, obs, 3)

        print(f"{obs:<5} | {true_val:>6.3f} | {val_loc:>10.3f} | {val_glo:>10.3f}")


    # ==========================================================================
    #  5 Qubit Random Circuit Analysis
    # ==========================================================================
    N_QUBITS_RAND = 4
    N_SHADOWS_RAND = 3000
    
    print(f"\n=== 5-Qubit Random Circuit Analysis ({N_SHADOWS_RAND} snapshots) ===")
    
    # 1. Generate Random Circuit (depth=5 ensures entanglement)
    # Using a fixed seed ensures the 'True' values are reproducible for debugging
    qc_rand = random_clifford_circuit(N_QUBITS_RAND, num_gates=20)
    
    # 2. Compute Ground Truth
    sv_rand = Statevector(qc_rand)
    
    # 3. Generate Random Pauli Strings to test
    basis_set = ['X', 'Y', 'Z', 'I']
    observables_rand = []
    
    # Generate 10 random non-trivial Pauli strings
    random.seed(101) # Fix seed for observable selection
    for _ in range(30):
        p_str = "".join(random.choices(basis_set, k=N_QUBITS_RAND))
        if p_str == "I"*N_QUBITS_RAND: p_str = "X" + "I"*(N_QUBITS_RAND-1)
        observables_rand.append(p_str)

    # 4. Run Shadows
    print("Generating Local Shadows...")
    snapshots_rand_local = sample_local_shadow_snapshots_batched(qc_rand, N_SHADOWS_RAND)
    
    print("Generating Global Shadows...")
    snapshots_rand_global = sample_global_shadow_snapshots_batched(qc_rand, N_SHADOWS_RAND)

    # 5. Print Results
    print("\n" + "-" * 55)
    print(f"{'Obs':<8} | {'True':<6} | {'Local':<8} | {'Global':<8} | {'Err(G)':<6}")
    print("-" * 55)

    for obs in observables_rand:
        # True value
        true_val = sv_rand.expectation_value(Pauli(obs)).real
        
        # Estimates
        val_loc = estimate_local_shadow_observable(snapshots_rand_local, obs, N_QUBITS_RAND)
        val_glo = estimate_global_shadow_observable(snapshots_rand_global, obs, N_QUBITS_RAND)
        
        # Error for Global
        err_glo = abs(val_glo - true_val)
        
        print(f"{obs:<8} | {true_val:>6.3f} | {val_loc:>8.3f} | {val_glo:>8.3f} | {err_glo:>6.3f}")
    
    print("-" * 55)
    print("Done.")
# %%
