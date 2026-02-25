#%%
import numpy as np
import quimb.tensor as qtn
from qiskit import QuantumCircuit
from linear_shadow2 import sample_global_shadow_snapshots_batched

#%%

GATES = {
    'I': np.eye(2, dtype=complex),
    'X': np.array([[0, 1], [1, 0]], dtype=complex),
    'Y': np.array([[0, -1j], [1j, 0]], dtype=complex),
    'Z': np.array([[1, 0], [0, -1]], dtype=complex),
    'H': np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2),
    'S': np.array([[1, 0], [0, 1j]], dtype=complex),
    'CX': np.array([[1, 0, 0, 0], 
                    [0, 1, 0, 0], 
                    [0, 0, 0, 1], 
                    [0, 0, 1, 0]], dtype=complex),
    'SWAP': np.array([[1, 0, 0, 0], 
                      [0, 0, 1, 0], 
                      [0, 1, 0, 0], 
                      [0, 0, 0, 1]], dtype=complex),
    'CZ': np.array([[1, 0, 0, 0],
                    [0, 1, 0, 0],
                    [0, 0, 1, 0],
                    [0, 0, 0, -1]], dtype=complex)
}

# ==============================================================================
#  Constructing MPO
# ==============================================================================

def apply_gate_to_mpo(mpo, gate_name, qubits, upper_ind_id, lower_ind_id):
    """ Updates the density matrix MPO by applying a gate to both the upper ('bra') 
    and lower ('ket') indices. rho' = U^dag @ rho @ U.
    """

    # Retrieve the unitary matrix for the gate
    U_mat = GATES[gate_name]
    op_upper = U_mat.conj().T
    op_lower = U_mat.T
    # op_lower = U_mat

    # Identify the specific physical indices (tags) to contract
    # If qubits=(0,1), this generates ["k0", "k1"] and ["b0", "b1"]
    site_upper_inds = [upper_ind_id.format(q) for q in qubits]
    site_lower_inds = [lower_ind_id.format(q) for q in qubits]
    
    # Contract the gate tensors into the MPO
    # gate_inds contracts the operator 'op' onto the specified indices 'inds'
    mpo = mpo.gate_inds(op_upper, site_upper_inds)
    mpo = mpo.gate_inds(op_lower, site_lower_inds)

    # Compress after each gate to keep bond dimension manageable
    # (only if there are bonds to compress, i.e. more than 1 site)
    if mpo.L > 1:
        mpo.compress(max_bond=None, cutoff=1e-12)
    
    return mpo


def generate_MPO_from_classical_shadow_full_cliffords(
    gate_list: list, 
    bitstring: str, 
    upper_ind_id="k{}", 
    lower_ind_id="b{}",
    site_tag_id="I{}"
) -> qtn.MatrixProductOperator:
    """
    Generate an MPO from a Global Clifford Shadow snapshot.
    Snapshot = (2^n + 1) * |psi><psi| - I, where |psi> = U_dagger |b>

    Args:
        shadows (Tuple[QuantumCircuit, str]): 
            - The Qiskit circuit representing the global Clifford U.
            - The measurement bitstring (e.g. "010...").
        upper_ind_id, lower_ind_id, site_tag_id: Quimb formatting strings.

    Returns:
        qtn.MatrixProductOperator: The reconstructed shadow density matrix.
    """
    
    # Initialize MPO as |b><b|
    #
    #        k0             k1             k2
    #        |              |              |
    # (1)--[Site 0]--(1)--[Site 1]--(1)--[Site 2]--(1)
    #        |              |              |
    #        b0             b1             b2

    arrays = []

    # Qiskit bitstrings are Little-Endian
    for bit in bitstring[::-1]:
        if bit == '0':
            # Projector |0><0|
            data = np.array([[1.0, 0.0],
                             [0.0, 0.0]], dtype=complex)
        else:
            # Projector |1><1|
            data = np.array([[0.0, 0.0],
                             [0.0, 1.0]], dtype=complex)
        # Reshape into MPO tensor format: (Left, Right, Upper, Lower)
        # Bond dims (Left, Right) are 1 because |b><b| is a product state (unentangled).
        # Physical dims (Upper, Lower) are 2.
        data = data.reshape(1, 1, 2, 2)
        arrays.append(data)
    
    # Create the initial MPO object representing rho_meas = |b_0...b_n><b_0...b_n|
    rho_mpo = qtn.MatrixProductOperator(
        arrays, shape='lrud', 
        upper_ind_id=upper_ind_id, 
        lower_ind_id=lower_ind_id,
        site_tag_id=site_tag_id,
    )

    # Evolve: rho_shadow = U^dag (|b><b|) U
    # Iterate through the gates in reverse order of application.
    for instruction in reversed(gate_list):
        gate_name = instruction[0]
        qubits = instruction[1:]

        # Apply the inverse gate to the MPO
        rho_mpo = apply_gate_to_mpo(rho_mpo, gate_name, qubits, upper_ind_id, lower_ind_id)
    
    # Optional final compression
    if rho_mpo.L > 1:
        rho_mpo.compress(max_bond=None, cutoff=1e-12)

    return rho_mpo

# ==============================================================================
#  OBSERVABLE HELPERS
# ==============================================================================

def pauli_string_to_mpo(pauli_str, upper_ind_id="k{}", lower_ind_id="b{}"):
    """
    Creates an MPO for a Pauli string (e.g., "XZI").
    """
    arrays = []
    for char in pauli_str:
        mat = GATES[char] # reusing the gate dictionary
        # Reshape to (Left, Right, Up, Down) -> (1, 1, 2, 2)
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

    # We name indices carefully to compute the Trace(A * B)
    # Trace(A * B) involves contracting A_upper with B_lower and A_lower with B_upper
    
    # rho_proj indices: Upper="k", Lower="b"
    # Obs indices: We want them to connect. 
    # Obs Upper should connect to rho Lower ("b")
    # Obs Lower should connect to rho Upper ("k")
    obs_mpo = pauli_string_to_mpo(pauli_str,
                                  upper_ind_id="b{}",
                                  lower_ind_id="k{}")
    
    # Contract: Trace(rho_proj @ Obs)
    # Because indices match, '&' connects them automatically
    tn = (rho_proj & obs_mpo)
    tr_rho_obs = tn.contract(all, optimize='auto-hq')
    
    # Apply Shadow Formula
    # If O is traceless (any non-Identity Pauli), Trace(O) = 0
    # If O is Identity, Trace(O) = 2^N
    is_identity = all(c == 'I' for c in pauli_str)
    tr_obs = 2**n_qubits if is_identity else 0.0
    
    # (2^n + 1) * Trace(O|psi><psi|) - Trace(O)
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
    N_SNAPSHOTS = 60 
    print(f"Generating {N_SNAPSHOTS} global shadows for GHZ state...")
    # [(gates, bitstring), ...]
    shadow_data = sample_global_shadow_snapshots_batched(qc_ghz, N_SNAPSHOTS)
    
    # Observables Dictionary
    test_paulis = {
        # Stabilizers & Correlations (Should be Non-Zero)
        "XXX": 1.0,   # Coherence: X1 X2 X3 |GHZ> = +|GHZ>
        "YYX": -1.0,  # Phase Check: Y1 Y2 X3 |GHZ> = -|GHZ>
        "ZZI": 1.0,   # Correlation: Z1 Z2 = +1
        "IZZ": 1.0,   # Correlation: Z2 Z3 = +1
        
        # Zero Expectation (Should be Zero)
        "ZZZ": 0.0,   # Parity: <GHZ| ZZZ |GHZ> = 0
        "ZII": 0.0,   # Local Mag: <0|Z|0> + <1|Z|1> = 1 - 1 = 0
        "YIZ": 0.0,   # Mixed Basis
        "XYI": 0.0,   # Mixed Basis
    }
    
    # Exact Fidelity Calculation <GHZ | rho_shadow | GHZ>
    # Build |GHZ⟩ as an MPS with physical indices p{i}
    ghz_mps = qtn.MPS_ghz_state(N_QUBITS, site_ind_id="p{}")

    # Map |GHZ⟩ → MPO ket space by relabeling physical indices p{i} → b{i}
    ket_ghz = ghz_mps.reindex({f"p{i}": f"b{i}" for i in range(N_QUBITS)})

    # Map ⟨GHZ| → MPO bra space by conjugation and relabeling p{i} → k{i}
    bra_ghz = ghz_mps.H.reindex({f"p{i}": f"k{i}" for i in range(N_QUBITS)})
    

    print("\n=== Starting Verification ===")
    
    # Storage
    results_obs = {k: [] for k in test_paulis}
    results_fidelity = []
    
    # Loop over snapshots
    for i, (gate_list, bitstring) in enumerate(shadow_data):
        
        # Construct the Projector: rho_proj = U^dag |b><b| U
        rho_proj = generate_MPO_from_classical_shadow_full_cliffords(gate_list, bitstring)
        


        # Compute Observables for test values
        for p_str in test_paulis:
            val = compute_observable_from_snapshot(rho_proj, p_str, N_QUBITS)
            results_obs[p_str].append(val)
            
        # Compute Fidelity
        # Compute pure state overlap: <GHZ | rho_proj | GHZ>
        overlap_tn = (bra_ghz & rho_proj & ket_ghz)
        overlap_val = overlap_tn.contract(all, optimize='auto-hq')
        
        # Apply Shadow Inversion Formula
        # F = <GHZ | ((2^N +1) rho_proj - I) | GHZ>
        #   = (2^N + 1) * overlap - 1  (since <GHZ|GHZ> = 1)
        fid_snapshot = (2**N_QUBITS + 1) * overlap_val - 1.0
        results_fidelity.append(fid_snapshot)
        
        if (i + 1) % 20 == 0:
            print(f"... processed {i + 1} snapshots")

    # Get Observables
    print("\t OBSERVABLE VERIFICATION")
    print("-"*40)
    print(f"{'Pauli':<6} | {'True':<6} | {'Est':<8} | {'Error':<8}")
    print("-" * 38)

    # Average over the snapshots to converge to the true Expectation Value <O>
    for p_str, true_val in test_paulis.items():
        est_mean = np.mean(results_obs[p_str]).real
        est_err = np.abs(est_mean - true_val)
        print(f"{p_str:<6} | {true_val:>6.1f} | {est_mean:>8.3f} | {est_err:>8.3f}")

    # Get Fidelity
    est_fidelity = np.mean(results_fidelity).real
    fid_std = np.std(results_fidelity).real / np.sqrt(N_SNAPSHOTS) # Standard Error
    
    print("-" * 38)
    print(f"ESTIMATED FIDELITY: {est_fidelity:.4f} ± {fid_std:.4f}")
    print("="*40)

    # Plotting the MPO
    # rho_proj.full_simplify_(seq="ADCRS")
    # rho_proj.canonicalize(where='left')
    # rho_proj.fuse_multibonds_()
    rho_proj.draw()
# %%
