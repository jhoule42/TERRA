#%%
import numpy as np
import random
import matplotlib.pyplot as plt
from collections import Counter

#%%

def sample_random_clifford(n_qubits: int) -> list:
    """
    Generates a random n-qubit Clifford circuit using the algorithm
    from arXiv:2008.06011v4.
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
        pa, pb = sample_anticommuting_pair(k)
    
        # Sweep the pair (section 4.2)
        sub_circuit = sweep_pauli_pair(pa, pb)
        
        # Append to circuit
        for gate in sub_circuit:
            operator = gate[0]
            # Remap qubit indices by adding the offset 'l'
            mapped_indices = tuple(idx + l for idx in gate[1:])
            circuit.append((operator,) + mapped_indices)
            
    return circuit

#%%

def sample_anticommuting_pair(k: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Samples a random pair of k-qubit anticommuting Paulis, P_a and P_b.
    Each Pauli is represented by a (2*k) boolean vector [x_1...x_k, z_1...z_k].
    Section 4.1 of the paper.
    """
    
    def random_pauli(k: int) -> np.ndarray:
        """Returns a random k-qubit Pauli as a 2k-bit vector."""
        return np.random.randint(0, 2, size=2*k, dtype=bool)

    def does_commute(pa: np.ndarray, pb: np.ndarray) -> bool:
        """
        Checks if two Paulis commute.
        Commutation rule: P_a and P_b commute iff
        (x_a . z_b + z_a . x_b) mod 2 == 0.
        """
        k = len(pa) // 2
        xa, za = pa[:k], pa[k:]
        xb, zb = pb[:k], pb[k:]
        
        # np.dot sur des booléens fait (AND/OR) pas une somme.
        dot_xa_zb = np.dot(xa.astype(int), zb.astype(int))
        dot_za_xb = np.dot(za.astype(int), xb.astype(int))
        
        check_commute = (dot_xa_zb + dot_za_xb) % 2
        
        return check_commute == 0

    pa = random_pauli(k)
    pb = random_pauli(k)

    # If the pair commute, we discard them and repeat the process.
    while does_commute(pa, pb) or np.all(pa == False):
        pa = random_pauli(k)
        pb = random_pauli(k)
        
    return pa, pb


def sweep_pauli_pair(pa: np.ndarray, pb: np.ndarray) -> list:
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
    paulis = [pa.copy(), pb.copy()]
    
    def apply_H(q: int):
        """Apply Hadamard gate to qubit q."""
        circuit.append(('H', q))
        for p in paulis:
            p[q], p[q+k] = p[q+k], p[q] # Swap x_q and z_q

    def apply_S(q: int):
        """Apply Phase gate to qubit q."""
        circuit.append(('S', q))
        for p in paulis:
            p[q+k] = p[q+k] ^ p[q] # z_q = z_q + x_q

    def apply_CX(q_ctrl: int, q_targ: int):
        """Apply CNOT gate."""
        circuit.append(('CX', q_ctrl, q_targ))
        for p in paulis:
            p[q_targ] = p[q_targ] ^ p[q_ctrl]  # x_t = x_t + x_c
            p[q_ctrl+k] = p[q_ctrl+k] ^ p[q_targ+k] # z_c = z_c + z_t

    def apply_SWAP(q1: int, q2: int):
        """
        Apply SWAP by directly swapping the tableau entries.
        """
        circuit.append(('SWAP', q1, q2))
        for p in paulis:
            # Swap x components
            p[q1], p[q2] = p[q2], p[q1]
            # Swap z components  
            p[q1+k], p[q2+k] = p[q2+k], p[q1+k]


    # 1) Clear Z-block of first row (p_a)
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
            q_ctrl = x_indices[2*i]
            q_targ = x_indices[2*i+1]
            apply_CX(q_ctrl, q_targ)

        # Gardez les qubits de controle (indices pairs)
        new_indices = [x_indices[2*i] for i in range(len(x_indices) // 2)]
        if len(x_indices) % 2 == 1:
            new_indices.append(x_indices[-1])
        x_indices = new_indices
    
    # 3) Move the single X to qubit 0 if it's not already there
    if not paulis[0][0]: # Vérifier x_0
        if x_indices: 
            q_j = x_indices[0]
            apply_SWAP(0, q_j)
    
    # --- Step 4: Normalize the second row (pb) ---
    # Goal: Transform the second Pauli to Z_1.
    # Check if we already have Z_1 (Z on qubit 0, nothing else)  
    is_z0 = paulis[1][k] and np.all(paulis[1][:k] == False) and np.all(paulis[1][k+1:] == False)

    if not is_z0:
        # If not Z_1 we apply Hadamard to switch basis and repeat sweeping
        apply_H(0) 
        
        # Repeat Step 1 for pb: Clear Z components
        for q in range(k):
            if paulis[1][q+k]: # z_q
                if paulis[1][q]:   # x_q
                    apply_S(q)
                else:
                    apply_H(q)
        
        # Repeat Step 2 for pb: Reduce to single X
        x_indices_b = np.where(paulis[1][:k])[0].tolist()
        while len(x_indices_b) > 1:
            for i in range(len(x_indices_b) // 2):
                apply_CX(x_indices_b[2*i], x_indices_b[2*i+1])
            
            # Gardez les qubits de CONTRÔLE (indices pairs)
            new_indices = [x_indices_b[2*i] for i in range(len(x_indices_b) // 2)]
            if len(x_indices_b) % 2 == 1:
                new_indices.append(x_indices_b[-1])
            x_indices_b = new_indices
        
        # Final Hadamard to convert the resulting X_1 back to Z_1
        apply_H(0)


    # --- Step 5: Clear sign bits ---
    if random.choice([True, False]):
        circuit.append(('Z', 0)) # Applies phase flip if needed
    if random.choice([True, False]):
        circuit.append(('X', 0)) # Applies bit flip if needed
    
    return circuit



# def save_circuit_to_file(circuit: list, filename: str):
#     """
#     Sauvegarde un circuit quantique (liste de tuples) dans un fichier texte.

#     Args:
#         circuit: La liste des portes, ex: [('H', 0), ('CX', 0, 1)].
#         filename: Le nom du fichier de destination (ex: "circuit.txt").
#     """
#     try:
#         with open(filename, 'w') as f:
#             for gate in circuit:
#                 # Convertit tous les éléments du tuple (str, int, int...) en strings
#                 line_items = [str(item) for item in gate]
                
#                 # Joint les éléments avec un espace, ex: "CX 0 2"
#                 line = " ".join(line_items)
                
#                 # Écrit la ligne suivie d'un saut de ligne
#                 f.write(line + "\n")
#         print(f"Circuit sauvegardé avec succès dans {filename}")
#     except IOError as e:
#         print(f"Erreur lors de la sauvegarde du fichier : {e}")


def apply_circuit_to_pauli(circuit: list, pauli: np.ndarray) -> np.ndarray:
    """
    Applies a Clifford circuit C to a Pauli P, returning C P C^dagger.
    """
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
            p[q+n] = p[q+n] ^ p[q]

        elif op == 'CX':
            q_ctrl, q_targ = qs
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


#%% =========================== RUN SIMULATION ===========================
print("Starting simulation...")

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


#%% ========================  PLOT THE DISTRIBUTION  ========================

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

# %%
