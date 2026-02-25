#%%
import numpy as np
import random
from collections import Counter

def sample_anticommuting_pair(k: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Samples a random pair of k-qubit anticommuting Paulis, P_a and P_b.
    Each Pauli is represented by a (2*k) boolean vector [x_1...x_k, z_1...z_k].
    """
    
    def random_pauli(k: int) -> np.ndarray:
        """Returns a random k-qubit Pauli as a 2k-bit vector."""
        return np.random.randint(0, 2, size=2*k, dtype=bool)

    def does_commute(pa: np.ndarray, pb: np.ndarray) -> bool:
        """
        Checks if two Paulis commute.
        """
        k = len(pa) // 2
        xa, za = pa[:k], pa[k:]
        xb, zb = pb[:k], pb[k:]
        
        # ==========================================================
        # --- LA CORRECTION EST ICI ---
        # Convertir en int AVANT le produit scalaire.
        # np.dot(bool, bool) effectue un (AND / OR), pas une somme arithmétique.
        
        dot_xa_zb = np.dot(xa.astype(int), zb.astype(int))
        dot_za_xb = np.dot(za.astype(int), xb.astype(int))
        
        check_commute = (dot_xa_zb + dot_za_xb) % 2
        # ==========================================================
        
        return check_commute == 0

    pa = random_pauli(k)
    pb = random_pauli(k)

    # Cette boucle est correcte et rejettera (Y, Y) si does_commute est corrigé
    while does_commute(pa, pb) or np.all(pa == False):
        pa = random_pauli(k)
        pb = random_pauli(k)
        
    return pa, pb


def pauli_to_string(pauli: np.ndarray) -> str:
    """Convert Pauli boolean vector to string."""
    k = len(pauli) // 2
    x, z = pauli[:k], pauli[k:]
    s = ""
    for i in range(k):
        if x[i] and z[i]:
            s += "Y"
        elif x[i]:
            s += "X"
        elif z[i]:
            s += "Z"
        else:
            s += "I"
    return s


def verify_sweep_result(pa: np.ndarray, pb: np.ndarray, debug=False) -> bool:
    """
    Verify that after sweeping, we get X_0 and Z_0.
    Returns True if correct, False otherwise.
    """
    k = len(pa) // 2
    
    expected_pa = np.zeros(2*k, dtype=bool)
    expected_pa[0] = True  # x_0 = 1
    
    expected_pb = np.zeros(2*k, dtype=bool)
    expected_pb[k] = True  # z_0 = 1
    
    pa_correct = np.array_equal(pa, expected_pa)
    pb_correct = np.array_equal(pb, expected_pb)
    
    if debug and (not pa_correct or not pb_correct):
        print(f"  SWEEP FAILED!")
        print(f"    Expected pa: {pauli_to_string(expected_pa)} = {expected_pa}")
        print(f"    Got pa:      {pauli_to_string(pa)} = {pa}")
        print(f"    Expected pb: {pauli_to_string(expected_pb)} = {expected_pb}")
        print(f"    Got pb:      {pauli_to_string(pb)} = {pb}")
    
    return pa_correct and pb_correct


def sweep_pauli_pair_with_debug(pa: np.ndarray, pb: np.ndarray, debug=False) -> tuple[list, bool]:
    """
    Sweeping with verification.
    (This function is the one from your v3, which is correct)
    """
    k = len(pa) // 2
    if k == 0:
        return [], True
        
    circuit = []
    paulis = [pa.copy(), pb.copy()]
    
    if debug:
        print(f"\nSweeping k={k} qubits:")
        print(f"  Initial pa: {pauli_to_string(paulis[0])}")
        print(f"  Initial pb: {pauli_to_string(paulis[1])}")
    
    def apply_H(q: int):
        circuit.append(('H', q))
        for p in paulis:
            p[q], p[q+k] = p[q+k], p[q]

    def apply_S(q: int):
        circuit.append(('S', q))
        for p in paulis:
            p[q+k] = p[q+k] ^ p[q]

    def apply_CX(q_ctrl: int, q_targ: int):
        circuit.append(('CX', q_ctrl, q_targ))
        for p in paulis:
            p[q_targ] = p[q_targ] ^ p[q_ctrl]
            p[q_ctrl+k] = p[q_ctrl+k] ^ p[q_targ+k]

    def apply_SWAP(q1: int, q2: int):
        circuit.append(('SWAP', q1, q2))
        for p in paulis:
            p[q1], p[q2] = p[q2], p[q1]
            p[q1+k], p[q2+k] = p[q2+k], p[q1+k]

    # Step 1: Clear Z-block of first row
    for q in range(k):
        if paulis[0][q+k]: # z_q
            if paulis[0][q]:   # x_q
                apply_S(q)
            else:
                apply_H(q)
    
    if debug:
        print(f"  After Step 1 (clear Z): pa={pauli_to_string(paulis[0])}")

    # Step 2: Make first row a single X
    x_indices = np.where(paulis[0][:k])[0].tolist()
    
    while len(x_indices) > 1:
        for i in range(len(x_indices) // 2):
            q_ctrl = x_indices[2*i]
            q_targ = x_indices[2*i+1]
            apply_CX(q_ctrl, q_targ)

        new_indices = [x_indices[2*i] for i in range(len(x_indices) // 2)]
        if len(x_indices) % 2 == 1:
            new_indices.append(x_indices[-1])
        x_indices = new_indices
    
    if debug:
        print(f"  After Step 2 (clear X): pa={pauli_to_string(paulis[0])}")

    # Step 3: Move single X to qubit 0
    if not paulis[0][0]:
        if x_indices:
            q_j = x_indices[0]
            apply_SWAP(0, q_j)
    
    if debug:
        print(f"  After Step 3 (move to 0): pa={pauli_to_string(paulis[0])}, pb={pauli_to_string(paulis[1])}")

    # Step 4: Normalize second row
    is_z0 = paulis[1][k] and np.all(paulis[1][:k] == False) and np.all(paulis[1][k+1:] == False)

    if not is_z0:
        apply_H(0)
        
        if debug:
            print(f"  After H(0): pa={pauli_to_string(paulis[0])}, pb={pauli_to_string(paulis[1])}")
        
        # Clear Z-block for pb
        for q in range(k):
            if paulis[1][q+k]:
                if paulis[1][q]:
                    apply_S(q)
                else:
                    apply_H(q)
        
        if debug:
            print(f"  After clear Z for pb: pb={pauli_to_string(paulis[1])}")
        
        # Clear X-block for pb
        x_indices_b = np.where(paulis[1][:k])[0].tolist()
        while len(x_indices_b) > 1:
            for i in range(len(x_indices_b) // 2):
                apply_CX(x_indices_b[2*i], x_indices_b[2*i+1])
            
            new_indices = [x_indices_b[2*i] for i in range(len(x_indices_b) // 2)]
            if len(x_indices_b) % 2 == 1:
                new_indices.append(x_indices_b[-1])
            x_indices_b = new_indices
        
        if debug:
            print(f"  After clear X for pb: pb={pauli_to_string(paulis[1])}")
        
        apply_H(0)
    
    if debug:
        print(f"  Final: pa={pauli_to_string(paulis[0])}, pb={pauli_to_string(paulis[1])}")
    
    # Verify result
    success = verify_sweep_result(paulis[0], paulis[1], debug=debug)
    
    return circuit, success


# ====================================================================
# --- Script de test principal ---
# ====================================================================

print("="*60)
print("TESTING SWEEP ALGORITHM (Correction .astype(int))")
print("="*60)

# Test with various sizes
for k in [1, 2, 3]:
    print(f"\n--- Testing k={k} qubits ---")
    
    failures = 0
    num_tests = 100
    
    for i in range(num_tests):
        # sample_anticommuting_pair va maintenant rejeter (Y,Y) et (XX,ZZ)
        pa, pb = sample_anticommuting_pair(k)
        
        # sweep_pauli_pair va maintenant recevoir une entrée valide
        circuit, success = sweep_pauli_pair_with_debug(pa.copy(), pb.copy(), debug=False)
        
        if not success:
            failures += 1
            if failures <= 3:  # Show first few failures
                print(f"\nFailure {failures}:")
                # Relancer avec le debug pour voir la trace
                sweep_pauli_pair_with_debug(pa, pb, debug=True)
    
    if failures == 0:
        print(f"  ✓ All {num_tests} tests passed!")
    else:
        print(f"  ✗ {failures}/{num_tests} tests FAILED")

print("\n" + "="*60)
print("Si vous ne voyez aucune erreur ci-dessus, le bogue de 'sweep' est corrigé.")
print("="*60)
# %%
