#%%
import numpy as np
import matplotlib.pyplot as plt
import random
from collections import Counter

from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit.quantum_info import Clifford, Pauli

#%%
# ==============================================================================
# Sampling Random Cliffords
# ==============================================================================

def sample_random_clifford(n_qubits: int) -> list:
    """ Generates a random n-qubit Clifford circuit using the algorithm
    from arXiv:2008.06011v4. """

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
    Section 4.2 of the paper.
    
    Args:
        pa, pb: The 2k-bit vectors for the Paulis.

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
    
    if not paulis[0][0] and x_indices: apply_SWAP(0, x_indices[0])

    if not (paulis[1][k] and not np.any(paulis[1][:k]) and not np.any(paulis[1][k+1:])):
        apply_H(0)
        for q in range(k):
            if paulis[1][q+k]: apply_S(q) if paulis[1][q] else apply_H(q)
        x_indices_b = np.where(paulis[1][:k])[0].tolist()
        while len(x_indices_b) > 1:
            for i in range(len(x_indices_b) // 2): apply_CX(x_indices_b[2*i], x_indices_b[2*i+1])
            x_indices_b = [x_indices_b[2*i] for i in range(len(x_indices_b)//2)] + ([x_indices_b[-1]] if len(x_indices_b)%2 else [])
        apply_H(0)


    # 5) Clear sign bits
    fs_a, fs_b = signs[0], signs[1]
    if fs_a == 0 and fs_b == 1:
        circuit.append(('X', 0))
    elif fs_a == 1:
        circuit.append(('Y', 0)) if fs_b == 1 else circuit.append(('Z', 0))

    return circuit

# ==============================================================================
# Optimized Batch Sampling
# ==============================================================================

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
        elif name == 'SWAP': qc.swap(qubits[0], qubits[1])


def apply_circuit_to_pauli(circuit: list, pauli: np.ndarray) -> np.ndarray:
    """ Applies a Clifford circuit C to a Pauli P, returning C P C^dagger. """
    n = len(pauli) // 2
    p = pauli.copy()
    
    # Iterate for each gates in the circuit
    for gate in circuit:
        op = gate[0]
        qs = gate[1:]
        
        if op == 'H':
            q = qs[0]
            p[q], p[q+n] = p[q+n], p[q]

        elif op == 'S':
            q = qs[0]
            # Règle CORRECTE pour P -> S P S^dagger : z <- z + x
            p[q+n] = p[q+n] ^ p[q]

        elif op == 'CX':
            q_ctrl, q_targ = qs
            # Règle CORRECTE pour P -> CX P CX^dagger :
            # x_t <- x_t + x_c (X propage Ctrl -> Cible)
            p[q_targ] = p[q_targ] ^ p[q_ctrl]
            # z_c <- z_c + z_t (Z propage Cible -> Ctrl)
            p[q_ctrl+n] = p[q_ctrl+n] ^ p[q_targ+n]

        elif op == 'SWAP':
            q1, q2 = qs
            p[q1], p[q2] = p[q2], p[q1]
            p[q1+n], p[q2+n] = p[q2+n], p[q1+n]

        elif op in ('X', 'Z', 'Y'):
            # Ces portes n'ajoutent qu'une phase (-1), ignorée dans la représentation tableau [x,z]
            pass
            
    return p


def sample_clifford_shadow_snapshots_batched(qc_base, n_shadows, batch_size=1000):
    """
    Instead of running 1 job per shadow, we run 'batch_size' circuits per job
    to reduce simulator overhead.
    """

    n_qubits = qc_base.num_qubits
    backend = AerSimulator()
    
    snapshots = []
    
    # Process in batch chunks to avoid memory issues with big lists
    for i in range(0, n_shadows, batch_size):
        current_batch_size = min(batch_size, n_shadows - i)
        circuits_to_run = []
        batch_gates = []
        
        # Prepare the Batch
        for _ in range(current_batch_size):
            clifford_gates = sample_random_clifford(n_qubits)
            batch_gates.append(clifford_gates)
            
            # Compose Circuit
            qc_shadow = qc_base.copy()
            apply_tuple_gates_to_qiskit(qc_shadow, clifford_gates)
            qc_shadow.measure_all()
            circuits_to_run.append(qc_shadow)
            
        # Execute Batch (One call to backend.run for N circuits)
        # Aer handles list-based execution efficiently.
        job = backend.run(transpile(circuits_to_run, backend), shots=1, memory=True)
        result = job.result()
        
        # Extract Results
        for idx, gates in enumerate(batch_gates):
            # Get memory (bitstring) for the specific circuit index
            # memory=True in run() allows getting individual shot results easily
            bitstring = list(result.get_counts(idx).keys())[0]
            snapshots.append((gates, bitstring))
            
    return snapshots

# ==============================================================================
# Estimating Shadows Observable
# ==============================================================================

def estimate_shadow_observable(snapshots, obs_str, n_qubits):

    dim = 2**n_qubits
    pauli_op = Pauli(obs_str)
    sum_val = 0.0
    

    # Pre-compute Clifford gates to avoid overhead inside the loop
    
    def make_clifford(name):
        qc = QuantumCircuit(1)
        if name == 'H': qc.h(0)
        elif name == 'S': qc.s(0)
        elif name == 'X': qc.x(0)
        elif name == 'Y': qc.y(0)
        elif name == 'Z': qc.z(0)
        return Clifford(qc)
        
    def make_2q_clifford(name):
        qc = QuantumCircuit(2)
        if name == 'CX': qc.cx(0, 1)
        elif name == 'SWAP': qc.swap(0, 1)
        return Clifford(qc)

    CLIFF_H = make_clifford('H')
    CLIFF_S = make_clifford('S')
    CLIFF_X = make_clifford('X')
    CLIFF_Y = make_clifford('Y')
    CLIFF_Z = make_clifford('Z')
    CLIFF_CX = make_2q_clifford('CX')
    CLIFF_SWAP = make_2q_clifford('SWAP')
    
    # Base Identity Clifford
    identity_cliff = Clifford(np.eye(2*n_qubits))
    
    for clifford_gates, bitstring in snapshots:
        
        # Start with Identity
        U_clifford = identity_cliff.copy()
        
        # Apply symplectic operations using .compose()
        # This is robust because .compose() is the fundamental method of Clifford objects
        for instr in clifford_gates:
            name = instr[0]
            idx = instr[1:]
            
            if name == 'H': 
                U_clifford = U_clifford.compose(CLIFF_H, [idx[0]])
            elif name == 'S': 
                U_clifford = U_clifford.compose(CLIFF_S, [idx[0]])
            elif name == 'X': 
                U_clifford = U_clifford.compose(CLIFF_X, [idx[0]])
            elif name == 'Y': 
                U_clifford = U_clifford.compose(CLIFF_Y, [idx[0]])
            elif name == 'Z': 
                U_clifford = U_clifford.compose(CLIFF_Z, [idx[0]])
            elif name == 'CX': 
                U_clifford = U_clifford.compose(CLIFF_CX, [idx[0], idx[1]])
            elif name == 'SWAP': 
                U_clifford = U_clifford.compose(CLIFF_SWAP, [idx[0], idx[1]])

        # Conjugate Pauli: P' = U * P * U_dagger
        evolved_pauli = pauli_op.evolve(U_clifford, frame='s')
        
        # Shadow Logic
        # If we don't have any Z the measurment is zero
        if np.any(evolved_pauli.x):
            snapshot_val = 0.0

        else:
            # Get the sign
            sign = 1 if evolved_pauli.phase == 0 else -1

            for i in range(n_qubits):
                # get the bit considering little-endian notation
                bit_val = int(bitstring[n_qubits - 1 - i])

                if evolved_pauli.z[i] and bit_val == 1:
                    sign *= -1

            snapshot_val = sign

        sum_val += (dim + 1) * snapshot_val
    
    # Return the value normalized by the number of snapshots
    return sum_val / len(snapshots)


def estimate_local_shadow_observable(snapshots, obs_str, n_qubits):
    """
    Estimates expectation value using LOCAL (Tensor Product) Classical Shadows.
    
    Formula per qubit: rho_j = 3 * U_j^dag |b_j><b_j| U_j - I
    
    Args:
        snapshots: List of (clifford_gates, bitstring)
                   *IMPORTANT*: clifford_gates must only contain single-qubit gates 
                   acting on specific qubits. No CX or SWAP allowed.
        obs_str: Pauli string (e.g. "XIZ")
        n_qubits: Number of qubits
    """
    
    # 1. Pre-compute Single-Qubit Cliffords
    def make_clifford(name):
        qc = QuantumCircuit(1)
        if name == 'H': qc.h(0)
        elif name == 'S': qc.s(0)
        elif name == 'X': qc.x(0)
        elif name == 'Y': qc.y(0)
        elif name == 'Z': qc.z(0)
        return Clifford(qc)

    CLIFF_MAP = {
        'H': make_clifford('H'), 'S': make_clifford('S'),
        'X': make_clifford('X'), 'Y': make_clifford('Y'), 'Z': make_clifford('Z')
    }
    
    # Base Identity
    identity_1q = Clifford(np.eye(2))
    
    total_sum = 0.0
    
    for clifford_gates, bitstring in snapshots:
        
        # We calculate the contribution of this snapshot as a PRODUCT of single-qubit terms.
        # snapshot_val = Product_j ( Tr( P_j * rho_j ) )
        snapshot_val = 1.0
        
        # Loop over each qubit and its corresponding Pauli operator
        # obs_str is typically Little-Endian in Qiskit (string index 0 = last qubit), 
        # but let's adhere to the string order provided by the user's convention.
        # If obs_str="XIZ", P_0=X (on q2), P_1=I (on q1), P_2=Z (on q0) in standard LE notation.
        # Let's assume obs_str maps index i -> qubit i for simplicity of the loop here.
        
        # WARNING: Standard Qiskit Pauli("XIZ") puts X on qubit 2, I on 1, Z on 0.
        # To avoid confusion, we iterate through the Pauli object directly.
        full_pauli = Pauli(obs_str)
        
        for qubit_idx in range(n_qubits):
            
            # 1. Check the Pauli on this qubit
            # Pauli.z and Pauli.x store booleans. 
            # Z=True/X=False -> Z gate. Z=True/X=True -> Y gate.
            is_z = full_pauli.z[qubit_idx]
            is_x = full_pauli.x[qubit_idx]
            
            # Optimization: If Pauli is Identity on this qubit, the trace is 1.
            # Tr(I * (3 U |b><b| U - I)) = 3*1 - 2 = 1. 
            # So we only compute if it's NOT Identity.
            if not is_z and not is_x:
                continue
                
            # 2. Reconstruct Local Unitary U_j for this specific qubit
            U_local = identity_1q.copy()
            
            # Filter gates that apply to THIS qubit only
            for instr in clifford_gates:
                name = instr[0]
                target = instr[1] # Single qubit index
                
                if target == qubit_idx:
                     if name in CLIFF_MAP:
                        U_local = U_local.compose(CLIFF_MAP[name])

            # 3. Construct Single-Qubit Pauli Object
            # We can't use full_pauli.evolve because U_local is 1-qubit and full_pauli is N-qubit
            if is_x and not is_z: p_local = Pauli('X')
            elif is_x and is_z:   p_local = Pauli('Y')
            elif not is_x and is_z: p_local = Pauli('Z')
            
            # 4. Evolve: P' = U P U^dag
            evolved_p = p_local.evolve(U_local, frame='s')
            
            # 5. Measure Expectation <b_j | P' | b_j>
            # If evolved P' contains X or Y, expectation is 0
            if evolved_p.x[0]: # x[0] is the bool for the single qubit
                snapshot_val = 0.0
                break # If any term in the tensor product is 0, the whole product is 0
            
            # If P' is Z or -Z
            term_sign = 1 if evolved_p.phase == 0 else -1
            
            # Check bitstring agreement
            # bitstring is usually Little-Endian in Qiskit: bitstring[0] is Q_N-1
            # Adjust index based on your data collection convention. 
            # Assuming here: bitstring index matches qubit index logic (e.g. from a list of bits)
            # If bitstring is a standard string "001", we need care.
            
            # Let's assume standard Qiskit format: bitstring string index i corresponds to qubit N-1-i
            measured_bit = int(bitstring[n_qubits - 1 - qubit_idx])
            
            if evolved_p.z[0] and measured_bit == 1:
                term_sign *= -1
                
            # 6. Apply the Shadow Factor 3
            # Contribution = 3 * <b| P' |b>
            # (The -I term vanishes because Tr(P * I) = 0 for any Pauli P != I)
            snapshot_val *= (3 * term_sign)
            
        total_sum += snapshot_val

    return total_sum / len(snapshots)


def pauli_to_string(pauli: np.ndarray) -> str:
    """ Converts a boolean Pauli vector [x, z] to its string 
    representation (e.g., 'XZI'). """
    n = len(pauli) // 2
    x, z = pauli[:n], pauli[n:]
    s = ""
    for i in range(n):
        if x[i] and z[i]:
            s += "Y"
        elif x[i]:
            s += "X"
        elif z[i]:
            s += "Z"
        else:
            s += "I"
    return s


# ==============================================================================
# RUN THE SIMULATIONS
# ==============================================================================

if __name__ == "__main__":

    # Show that we have a uniform distribution from sampling
    N_QUBITS = 3
    N_SAMPLES = 50000

    p0 = np.zeros(2 * N_QUBITS, dtype=bool)
    p0[N_QUBITS] = True # P_0 = ZII...

    results = []

    for i in range(N_SAMPLES):
        if (i+1) % (N_SAMPLES // 10) == 0:
            print(f"  ... processing sample {i+1}/{N_SAMPLES}")
            
        initial_pauli = p0.copy()
        C = sample_random_clifford(N_QUBITS)
        
        p_final = apply_circuit_to_pauli(C, initial_pauli)
        results.append(pauli_to_string(p_final))
        
    print(f"Simulation complete. {len(results)} samples generated.")

    distribution = Counter(results) # count the results
    sorted_dist = dict(sorted(distribution.items()))
    n_paulis = len(sorted_dist)

    # Il y a 4^n - 1 Paulis non-identité.
    expected_count = N_SAMPLES / (4**N_QUBITS - 1)


    # ========================  PLOT THE DISTRIBUTION  ========================

    plt.figure(figsize=(max(20, n_paulis * 0.3), 8))
    plt.bar(sorted_dist.keys(), sorted_dist.values())
    plt.axhline(y=expected_count, color='r', linestyle='--',
                label=f'Expected (Uniform) Count ({expected_count:.1f})')
    plt.xticks(rotation=90, fontsize=8)
    plt.xlabel("Resulting Pauli String (P')")
    plt.ylabel("Frequency")
    plt.title(f"Distribution of P' = C * (Z{'I'*(N_QUBITS-1)}) * C^dagger for {N_SAMPLES} random {N_QUBITS}-qubit Cliffords")
    plt.legend()
    plt.tight_layout()
    plt.show()


#%%

    N_SHADOWS = 1000 

    # ----- BELL STATES -----
    N_QUBITS = 2
    qc_bell = QuantumCircuit(N_QUBITS)
    qc_bell.h(0)
    qc_bell.cx(0, 1)

    print("State: Bell State")
    print(f"Sampling {N_SHADOWS} snapshots (Batched Mode)...")
    
    # Run Optimized Sampling
    shadow_snapshots = sample_clifford_shadow_snapshots_batched(qc_bell,N_SHADOWS, batch_size=1000)

    observables_bell = {"ZZ": 1.0, "XX": 1.0, "YY": -1.0, 
                   "IZ": 0.0, "ZI": 0.0, "IX": 0.0, "XI": 0.0}

    print("\n--- Bell State Reconstruction Results ---")
    print(f"{'Observable':<12} | {'True':<6} | {'Est':<6} | {'Diff':<6}")
    print("-" * 42)

    for obs_str, vraie_valeur in observables_bell.items():
        valeur_estimee = estimate_shadow_observable(
            shadow_snapshots, obs_str, N_QUBITS)
        diff = abs(vraie_valeur - valeur_estimee)
        print(f"{obs_str:<12} | {vraie_valeur:>6.2f} | {valeur_estimee:>6.2f} | {diff:>6.3f}")

    # ----- GHZ STATES -----
    N_QUBITS_GHZ = 3
    qc_ghz = QuantumCircuit(N_QUBITS_GHZ)
    qc_ghz.h(0)
    qc_ghz.cx(0, 1)
    qc_ghz.cx(0, 2)   
    
    N_SHADOWS_GHZ = 1000
    print("\nState: GHZ State")
    print(f"Sampling {N_SHADOWS_GHZ} snapshots (Batched Mode)...")
    
    # Sample
    shadow_snapshots_ghz = sample_clifford_shadow_snapshots_batched(
        qc_ghz, N_SHADOWS_GHZ, batch_size=1000)

    # Define Observables
    observables_ghz = {
        "ZZI": 1.0,
        "ZIZ": 1.0,
        "IZZ": 1.0,
        "XXX": 1.0,
        "YYX": -1.0,
        "XXI": 0.0,
        "ZII": 0.0,
        "XYZ": 0.0
    }

    print("\n----- GHZ Reconstruction Results -----")
    print(f"{'Observable':<12} | {'True':<6} | {'Est':<6} | {'Diff':<6}")
    print("-" * 40)
    
    # Compute the shadows for all the GHZ observables
    for obs_str, vraie_valeur in observables_ghz.items():
        valeur_estimee = estimate_shadow_observable(
            shadow_snapshots_ghz, obs_str, N_QUBITS_GHZ)
        
        diff = abs(vraie_valeur - valeur_estimee)
        print(f"{obs_str:<12} | {vraie_valeur:>6.2f} | {valeur_estimee:>6.2f} | {diff:>6.3f}")


# %%
