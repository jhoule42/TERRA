#%%
import numpy as np
from sampling_random_clifford import apply_circuit_to_pauli, pauli_to_string
from linear_shadows import string_to_pauli_vec, estimate_shadow_observable


#%%
def test_clifford_logic():
    print("=== TEST 1: Logique Clifford (apply_circuit_to_pauli) ===")
    
    # Test CNOT: Doit propager X du control->target et Z du target->control
    # CNOT 0->1. 
    # X0 -> X0 X1
    p_in = string_to_pauli_vec("XI") # X sur qubit 0
    p_out = apply_circuit_to_pauli([('CX', 0, 1)], p_in)
    res = pauli_to_string(p_out)
    print(f"CX(0,1) sur XI : Attendu 'XX', Obtenu '{res}' -> {'OK' if res=='XX' else 'ERREUR'}")

    # Z1 -> Z0 Z1
    p_in = string_to_pauli_vec("IZ") # Z sur qubit 1
    p_out = apply_circuit_to_pauli([('CX', 0, 1)], p_in)
    res = pauli_to_string(p_out)
    print(f"CX(0,1) sur IZ : Attendu 'ZZ', Obtenu '{res}' -> {'OK' if res=='ZZ' else 'ERREUR'}")

    # Test S: Doit transformer X -> Y
    p_in = string_to_pauli_vec("X")
    p_out = apply_circuit_to_pauli([('S', 0)], p_in)
    res = pauli_to_string(p_out)
    print(f"S(0) sur X     : Attendu 'Y',  Obtenu '{res}' -> {'OK' if res=='Y' else 'ERREUR'}")
    print()

def test_shadow_estimator():
    print("=== TEST 2: Estimateur Shadow (Endianness) ===")
    # On simule un snapshot parfait pour l'état |01> (q1=0, q0=1)
    # Observable cible: ZI (Z sur q0). Valeur attendue: -1 (car q0=1)
    
    # Scénario: Le circuit aléatoire était l'Identité (liste vide)
    # L'état mesuré est "01" (Qiskit string: q1='0', q0='1')
    snapshots = [([], "01")] 
    
    # Si l'ordre est bon, <ZI> doit donner -1.
    # Si l'ordre est inversé, il lira le bit de q1 (0) pour le Z de q0 -> donnera +1.
    
    val = estimate_shadow_observable(snapshots, "ZI")
    
    # Note: dim_factor pour 2 qubits = 2^2 + 1 = 5
    # estimateur = 5 * (-1)^(bit_q0 * 1) = 5 * -1 = -5
    # MAIS attention, la fonction estimate_shadow_observable retourne la moyenne.
    # Ici moyenne sur 1 snapshot.
    # On normalise mentalement : le code fait sum += dim_factor * trace.
    # Donc on attend -5.0 si tout est parfait pour ce snapshot unique.
    
    print(f"Snapshot manuel (b='01', Obs='ZI').")
    print(f"Bit q0='1'. On attend parité -1.")
    print(f"Résultat fonction : {val}")
    
    if val < 0:
        print("-> OK ! L'estimateur lit le bon qubit.")
    else:
        print("-> ERREUR ! L'estimateur lit probablement q1 (qui est 0) au lieu de q0.")

if __name__ == "__main__":
    test_clifford_logic()
    test_shadow_estimator()
# %%
