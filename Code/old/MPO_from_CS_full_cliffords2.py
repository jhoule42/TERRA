#%%
import numpy as np
import quimb.tensor as qtn
from qiskit import QuantumCircuit
from linear_shadow2 import sample_global_shadow_snapshots_batched

#%%
# ==============================================================================
#  Gate Definitions
# ==============================================================================

GATES = {
    'I': np.eye(2, dtype=complex),
    'X': np.array([[0, 1], [1, 0]], dtype=complex),
    'Y': np.array([[0, -1j], [1j, 0]], dtype=complex),
    'Z': np.array([[1, 0], [0, -1]], dtype=complex),
    'H': np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2),
    'S': np.array([[1, 0], [0, 1j]], dtype=complex),
    'SDG': np.array([[1, 0], [0, -1j]], dtype=complex),
    'CX': np.array([[1, 0, 0, 0], 
                    [0, 1, 0, 0], 
                    [0, 0, 0, 1], 
                    [0, 0, 1, 0]], dtype=complex),
    'SWAP': np.array([[1, 0, 0, 0], 
                      [0, 0, 1, 0], 
                      [0, 1, 0, 0], 
                      [0, 0, 0, 1]], dtype=complex)
}

# For U†: S is the only non-self-adjoint Clifford gate
ADJOINT_NAME = {
    'H': 'H', 'X': 'X', 'Y': 'Y', 'Z': 'Z',
    'S': 'SDG', 'CX': 'CX', 'SWAP': 'SWAP',
}


# ==============================================================================
#  Constructing MPO via MPS simulation + outer product
# ==============================================================================

def generate_MPO_from_classical_shadow_full_cliffords(
    gate_list: list, 
    bitstring: str,
    upper_ind_id="k{}",
    lower_ind_id="b{}",
    site_tag_id="I{}"
) -> qtn.MatrixProductOperator:
    """
    Generate an MPO from a Global Clifford Shadow snapshot.
    
    Approach:
      1. Build |b⟩ as a computational-basis MPS
      2. Apply U† gate-by-gate (via MPS.gate_ with swap+split contraction)
         to get the compressed MPS |ψ⟩ = U†|b⟩
      3. Form the density matrix |ψ⟩⟨ψ| as a clean MPO by:
         - Creating bra ⟨ψ| and ket |ψ⟩ copies with distinct indices
         - Combining into a single TN
         - Contracting per-site (outer product at each site)
         - Fusing multi-bonds between adjacent sites
         - Casting as MatrixProductOperator

    Snapshot formula: ρ_shadow = (2^n + 1) |ψ⟩⟨ψ| - I

    Args:
        gate_list: Gate tuples [('H', 0), ('CX', 0, 1), ...] defining U.
        bitstring: Measurement bitstring (Qiskit little-endian).
        upper_ind_id, lower_ind_id, site_tag_id: quimb formatting strings.

    Returns:
        qtn.MatrixProductOperator: The projector |ψ⟩⟨ψ| = U†|b⟩⟨b|U.
    """
    # Qiskit bitstrings are little-endian → reverse
    bits = [int(b) for b in bitstring[::-1]]
    n_qubits = len(bits)

    # --- Step 1: Build |b⟩ as a product-state MPS ---
    bitstring_str = ''.join(str(b) for b in bits)
    psi = qtn.MPS_computational_state(bitstring_str)

    # --- Step 2: Apply U† gate-by-gate to get |ψ⟩ = U†|b⟩ ---
    for gate in reversed(gate_list):
        name = gate[0]
        qubits = gate[1:]
        adj_name = ADJOINT_NAME[name]
        G = GATES[adj_name]
        psi.gate_(G, qubits, contract='swap+split')

    # Compress the MPS and ensure all adjacent bonds exist
    psi.compress(max_bond=None, cutoff=1e-12)
    psi.ensure_bonds_exist()

    # --- Step 3: Form |ψ⟩⟨ψ| as MPO ---
    # Bra copy ⟨ψ|: conjugated, physical indices → upper (k{i})
    bra = psi.conj()
    bra.reindex_({psi.site_ind(i): upper_ind_id.format(i) for i in range(n_qubits)})
    bra_bonds = list(bra.inner_inds())
    bra.reindex_({ix: f'{ix}_bra' for ix in bra_bonds})

    # Ket copy |ψ⟩: physical indices → lower (b{i})
    ket = psi.copy()
    ket.reindex_({psi.site_ind(i): lower_ind_id.format(i) for i in range(n_qubits)})
    ket_bonds = list(ket.inner_inds())
    ket.reindex_({ix: f'{ix}_ket' for ix in ket_bonds})

    # Combine bra & ket into one tensor network
    rho_tn = bra & ket

    # Contract per site (outer product of bra[i] ⊗ ket[i])
    for i in range(n_qubits):
        rho_tn ^= site_tag_id.format(i)

    # Fuse the duplicate bonds (bra + ket) into single bonds
    rho_tn.fuse_multibonds_()

    # Cast as MPO
    rho_tn.view_as_(
        qtn.MatrixProductOperator,
        cyclic=False,
        L=n_qubits,
        upper_ind_id=upper_ind_id,
        lower_ind_id=lower_ind_id,
    )

    # Ensure all adjacent bonds exist (tutorial recommendation)
    rho_tn.ensure_bonds_exist()

    # Final compression
    rho_tn.compress(max_bond=None, cutoff=1e-12)

    return rho_tn


# ==============================================================================
#  OBSERVABLE HELPERS  
# ==============================================================================

def pauli_string_to_mpo(pauli_str, upper_ind_id="k{}", lower_ind_id="b{}"):
    """Creates an MPO for a Pauli string (e.g., "XZI")."""
    arrays = []
    for char in pauli_str:
        mat = GATES[char]
        arrays.append(mat.reshape(1, 1, 2, 2))
    
    return qtn.MatrixProductOperator(
        arrays, shape='lrud',
        upper_ind_id=upper_ind_id,
        lower_ind_id=lower_ind_id)


def compute_observable_from_snapshot(rho_proj, pauli_str, n_qubits):
    """
    Computes Trace(O * rho_shadow) for a SINGLE snapshot.
    Formula: <O> = (2^N + 1) * Trace(O * rho_proj) - Trace(O)
    """
    obs_mpo = pauli_string_to_mpo(pauli_str,
                                  upper_ind_id="b{}",
                                  lower_ind_id="k{}")
    
    tn = (rho_proj & obs_mpo)
    tr_rho_obs = tn.contract(all, optimize='auto-hq')
    
    is_identity = all(c == 'I' for c in pauli_str)
    tr_obs = 2**n_qubits if is_identity else 0.0
    
    val = (2**n_qubits + 1) * tr_rho_obs - tr_obs
    return val


#%% ==============================================================
#  MAIN EXECUTION
# ================================================================

if __name__ == "__main__":
    
    # Define Target (3-Qubit GHZ)
    N_QUBITS = 3
    qc_ghz = QuantumCircuit(N_QUBITS)
    qc_ghz.h(0)
    qc_ghz.cx(0, 1)
    qc_ghz.cx(0, 2)
    
    # Generate Shadows
    N_SNAPSHOTS = 1000 
    print(f"Generating {N_SNAPSHOTS} global shadows for GHZ state...")
    shadow_data = sample_global_shadow_snapshots_batched(qc_ghz, N_SNAPSHOTS)
    
    # Observables Dictionary
    test_paulis = {
        "XXX": 1.0,
        "YYX": -1.0,
        "ZZI": 1.0,
        "IZZ": 1.0,
        "ZZZ": 0.0,
        "ZII": 0.0,
        "YIZ": 0.0,
        "XYI": 0.0,
    }
    
    # Exact Fidelity: <GHZ | rho_shadow | GHZ>
    ghz_mps = qtn.MPS_ghz_state(N_QUBITS, site_ind_id="p{}")
    ket_ghz = ghz_mps.reindex({f"p{i}": f"b{i}" for i in range(N_QUBITS)})
    bra_ghz = ghz_mps.H.reindex({f"p{i}": f"k{i}" for i in range(N_QUBITS)})
    
    print("\n=== Starting Verification ===")
    
    results_obs = {k: [] for k in test_paulis}
    results_fidelity = []
    
    for i, (gate_list, bitstring) in enumerate(shadow_data):
        
        rho_proj = generate_MPO_from_classical_shadow_full_cliffords(gate_list, bitstring)
        
        # Compute Observables
        for p_str in test_paulis:
            val = compute_observable_from_snapshot(rho_proj, p_str, N_QUBITS)
            results_obs[p_str].append(val)
            
        # Compute Fidelity
        overlap_tn = (bra_ghz & rho_proj & ket_ghz)
        overlap_val = overlap_tn.contract(all, optimize='auto-hq')
        fid_snapshot = (2**N_QUBITS + 1) * overlap_val - 1.0
        results_fidelity.append(fid_snapshot)
        
        if (i + 1) % 20 == 0:
            print(f"... processed {i + 1} snapshots")

    # Print Observable Results
    print("\t OBSERVABLE VERIFICATION")
    print("-"*40)
    print(f"{'Pauli':<6} | {'True':<6} | {'Est':<8} | {'Error':<8}")
    print("-" * 38)

    for p_str, true_val in test_paulis.items():
        est_mean = np.mean(results_obs[p_str]).real
        est_err = np.abs(est_mean - true_val)
        print(f"{p_str:<6} | {true_val:>6.1f} | {est_mean:>8.3f} | {est_err:>8.3f}")

    # Print Fidelity
    est_fidelity = np.mean(results_fidelity).real
    fid_std = np.std(results_fidelity).real / np.sqrt(N_SNAPSHOTS)
    
    print("-" * 38)
    print(f"ESTIMATED FIDELITY: {est_fidelity:.4f} ± {fid_std:.4f}")
    print("="*40)

    # Draw the MPO to verify clean structure
    print("\nMPO structure:")
    rho_proj.show()
    rho_proj.draw()
# %%
