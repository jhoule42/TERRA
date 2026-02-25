#%%
import numpy as np
import quimb.tensor as qtn
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator

#%% ==============================================================================
#  Gate Definitions
# ==============================================================================

PAULI_GATES = {
    'I': np.eye(2, dtype=complex),
    'X': np.array([[0, 1], [1, 0]], dtype=complex),
    'Y': np.array([[0, -1j], [1j, 0]], dtype=complex),
    'Z': np.array([[1, 0], [0, -1]], dtype=complex),
}


GATES_FULL = {
    **PAULI_GATES,
    'H':    np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2),
    'S':    np.array([[1, 0], [0, 1j]], dtype=complex),
    'SDG':  np.array([[1, 0], [0, -1j]], dtype=complex),
    'CX':   np.array([[1, 0, 0, 0],
                      [0, 1, 0, 0],
                      [0, 0, 0, 1],
                      [0, 0, 1, 0]], dtype=complex),
    'SWAP': np.array([[1, 0, 0, 0],
                      [0, 0, 1, 0],
                      [0, 1, 0, 0],
                      [0, 0, 0, 1]], dtype=complex),
}

# S is the only non-self-adjoint gate in the full Clifford set
ADJOINT_MAP_FULL = {'H': 'H', 'X': 'X', 'Y': 'Y', 'Z': 'Z',
                    'S': 'SDG', 'CX': 'CX', 'SWAP': 'SWAP'}

#  Log-Depth Clifford Gate Set (24 single-qubit Cliffords + CZ)
C1_PARAMS = np.pi / 2 * np.array([
    [1, 0, 0], [-1, 1, 1], [0, 1, 0], [-1, 0, 0], [1, 1, -1], [0, -1, 0],
    [2, 0, 0], [-2, -2, 0], [0, 2, 0], [0, -1, -2], [-2, -1, 0], [1, 1, 1],
    [-1, 1, -1], [1, 2, 0], [-1, 2, 0], [1, 1, 0], [0, -1, 1], [0, 1, 1],
    [1, -1, 0], [0, 1, -1], [-1, -1, 0], [-1, 1, 0], [0, -1, -1], [0, 0, 0]])


def _get_clifford_matrix(params):
    """Reconstruct a 2x2 unitary from (rx, rz, rx) decomposition parameters."""
    qc = QuantumCircuit(1)
    qc.rx(params[0], 0)
    qc.rz(params[1], 0)
    qc.rx(params[2], 0)
    return Operator(qc).data


def _build_log_gate_set():
    """Build GATES_LOG and ADJOINT_MAP_LOG for the 24 single-qubit Cliffords + CZ."""
    gates = {
        **PAULI_GATES,
        'CZ': np.array([[1, 0, 0, 0],
                        [0, 1, 0, 0],
                        [0, 0, 1, 0],
                        [0, 0, 0, -1]], dtype=complex).reshape(2, 2, 2, 2),
    }

    clifford_matrices = []
    for i, params in enumerate(C1_PARAMS):
        mat = _get_clifford_matrix(params)
        gates[f'C{i}'] = mat
        clifford_matrices.append(mat)

    # Compute adjoint map: find which Cj == Ci^dagger
    adjoint_map = {'CZ': 'CZ'}  # CZ is self-adjoint
    for i in range(24):
        U = clifford_matrices[i]
        U_dag = U.conj().T
        found = False
        for j in range(24):
            V = clifford_matrices[j]
            if np.isclose(np.abs(np.trace(V @ U)), 2.0):
                adjoint_map[f'C{i}'] = f'C{j}'
                found = True
                break
        if not found:
            raise ValueError(f"Could not find inverse for Clifford gate C{i}")

    return gates, clifford_matrices, adjoint_map


GATES_LOG, CLIFFORD_MATRICES, ADJOINT_MAP_LOG = _build_log_gate_set()

# Combined GATES dict for backward compatibility (merges both sets)
GATES = {**GATES_FULL, **GATES_LOG}


# ==============================================================================
#  Helpers
# ==============================================================================

def _ensure_1d_bonds(tn, L):
    """Make sure every pair of adjacent site tensors shares a bond.

    Compatible with quimb versions that lack `ensure_bonds_exist`.
    """
    if hasattr(tn, 'ensure_bonds_exist'):
        tn.ensure_bonds_exist()
        return
    # Fallback: manually insert size-1 bonds between neighbors
    for i in range(L - 1):
        t1 = tn[i]
        t2 = tn[i + 1]
        shared = set(t1.inds) & set(t2.inds)
        if not shared:
            tn.new_bond(t1, t2, size=1)


# ==============================================================================
#  Unified MPO Construction
# ==============================================================================

def _generate_mpo_from_shadow(
    gate_list: list,
    bitstring: str,
    gates: dict,
    adjoint_map: dict,
    upper_ind_id="k{}",
    lower_ind_id="b{}",
    site_tag_id="I{}"
) -> qtn.MatrixProductOperator:
    """
    Generate an MPO from a Classical Shadow snapshot (any Clifford type).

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

    Global Snapshot formula: ρ_shadow = (2^n + 1) |ψ⟩⟨ψ| - I

    Args:
        gate_list: Gate tuples [('H', 0), ('CX', 0, 1), ...] defining U.
        bitstring: Measurement bitstring (Qiskit little-endian).
        gates: Dictionary mapping gate names to their matrix representations.
        adjoint_map: Dictionary mapping gate names to their adjoint gate names.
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
        adj_name = adjoint_map[name]
        G = gates[adj_name]

        # CZ is stored as a (2,2,2,2) tensor; reshape to 4x4 for gate_
        if G.ndim == 4:
            G = G.reshape(4, 4)

        psi.gate_(G, qubits, contract='swap+split')

    # Compress the MPS and ensure all adjacent bonds exist
    psi.compress(max_bond=None, cutoff=1e-12)
    _ensure_1d_bonds(psi, n_qubits)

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
        lower_ind_id=lower_ind_id)

    # Ensure all adjacent bonds exist
    _ensure_1d_bonds(rho_tn, n_qubits)

    # Final compression
    rho_tn.compress(max_bond=None, cutoff=1e-12)

    return rho_tn


# ==============================================================================
#  Convenience Wrappers (backward-compatible API)
# ==============================================================================

def generate_MPO_from_classical_shadow_full_cliffords(
    gate_list, bitstring, upper_ind_id="k{}", lower_ind_id="b{}", site_tag_id="I{}"
):
    """Generate an MPO from a Full (Linear) Clifford Shadow snapshot."""
    return _generate_mpo_from_shadow(
        gate_list, bitstring, GATES_FULL, ADJOINT_MAP_FULL,
        upper_ind_id, lower_ind_id, site_tag_id,
    )


def generate_MPO_from_classical_shadow_log_cliffords(
    gate_list, bitstring, upper_ind_id="k{}", lower_ind_id="b{}", site_tag_id="I{}"
):
    """Generate an MPO from a Log-Depth Clifford Shadow snapshot."""
    return _generate_mpo_from_shadow(
        gate_list, bitstring, GATES_LOG, ADJOINT_MAP_LOG,
        upper_ind_id, lower_ind_id, site_tag_id,
    )


# ==============================================================================
#  Log-Depth Shadow Sampling
# ==============================================================================

def measures_on_simulator_log_cliffords(qc, n_shadows, depth, batch_size=1000):
    """
    Generate shadow snapshots using a layered log-depth Clifford structure.

    Structure per layer:
      1. Random 1Q Clifford on all qubits
      2. CZ gate layer (with alternating connectivity)
      3. Random 1Q Clifford on all qubits

    Args:
        qc (QuantumCircuit): The quantum circuit preparing the state rho.
        n_shadows (int): Total number of snapshots to collect.
        depth (int): Depth (L) of the layered Clifford circuit.
        batch_size (int): Unused (kept for API compatibility).

    Returns:
        list: A list of tuples [(gates, bitstring), ...] where 'gates' defines
              the layered Clifford operations and 'bitstring' is the measurement
              outcome.
    """
    from qiskit.quantum_info import Statevector

    n_qubits = qc.num_qubits

    def get_initial_state():
        return Statevector.from_instruction(qc)

    def apply_C(idx, qubit, state):
        return state.evolve(GATES_LOG[f'C{idx}'], [qubit])

    def apply_CZ(q1, q2, state):
        cz_4x4 = GATES_LOG['CZ'].reshape(4, 4)
        return state.evolve(cz_4x4, [q1, q2])

    snapshots = []

    for _ in range(n_shadows):
        psi = get_initial_state()
        recorded_gates = []

        for layer in range(depth):
            # --- Random 1Q Cliffords ---
            rand_indices_1 = np.random.randint(0, 24, size=n_qubits)
            for q in range(n_qubits):
                ridx = rand_indices_1[q]
                psi = apply_C(ridx, q, psi)
                recorded_gates.append((f'C{ridx}', q))

            # --- CZ Layer ---
            start_qubit = 0 if layer % 2 == 0 else 1
            for q in range(start_qubit, n_qubits - 1, 2):
                psi = apply_CZ(q, q + 1, psi)
                recorded_gates.append(('CZ', q, q + 1))

            # Periodic Boundary Condition (Ring) on odd layers
            if (layer % 2 == 1) and n_qubits > 2:
                psi = apply_CZ(n_qubits - 1, 0, psi)
                recorded_gates.append(('CZ', n_qubits - 1, 0))

            # --- Random 1Q Cliffords ---
            rand_indices_2 = np.random.randint(0, 24, size=n_qubits)
            for q in range(n_qubits):
                ridx = rand_indices_2[q]
                psi = apply_C(ridx, q, psi)
                recorded_gates.append((f'C{ridx}', q))

        # Measurement (Z-basis)
        probs = psi.probabilities()
        outcome_idx = np.random.choice(len(probs), p=probs)
        bitstring = format(outcome_idx, f'0{n_qubits}b')

        snapshots.append((recorded_gates, bitstring))

    return snapshots


# ==============================================================================
#  Observable Helpers
# ==============================================================================

def pauli_string_to_mpo(pauli_str, upper_ind_id="k{}", lower_ind_id="b{}"):
    """Creates an MPO for a Pauli string (e.g., "XZI")."""
    arrays = []
    for char in pauli_str:
        mat = PAULI_GATES[char]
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

    # PARAMETERS
    N_QUBITS = 3
    N_SNAPSHOTS = 1000
    MODE = "log"
    DEPTH = 8

    # parser = argparse.ArgumentParser(
    #     description="MPO from Classical Shadows — unified full / log-depth Cliffords")
    # parser.add_argument(
    #     "--mode", choices=["full", "log"], default="full",
    #     help="Shadow type: 'full' (global random Cliffords) or 'log' (log-depth layered Cliffords)")
    # parser.add_argument("--n_qubits", type=int, default=3, help="Number of qubits")
    # parser.add_argument("--n_snapshots", type=int, default=1000, help="Number of shadow snapshots")
    # parser.add_argument("--depth", type=int, default=8,
    #                     help="Depth L for log-depth shadows (ignored for full mode)")
    # args, _ = parser.parse_known_args()

    # N_QUBITS = args.n_qubits
    # N_SNAPSHOTS = args.n_snapshots
    # MODE = args.mode

    # --- Define Target (GHZ state) ---
    qc_ghz = QuantumCircuit(N_QUBITS)
    qc_ghz.h(0)
    for i in range(1, N_QUBITS):
        qc_ghz.cx(0, i)

    # --- Generate Shadows ---
    if MODE == "full":
        from linear_shadow2 import sample_global_shadow_snapshots_batched
        print(f"Generating {N_SNAPSHOTS} FULL global shadows for {N_QUBITS}-qubit GHZ state...")
        shadow_data = sample_global_shadow_snapshots_batched(qc_ghz, N_SNAPSHOTS)
        mpo_fn = generate_MPO_from_classical_shadow_full_cliffords

    else:
        # DEPTH = args.depth
        print(f"Generating {N_SNAPSHOTS} LOG-DEPTH shadows (Depth={DEPTH}) for {N_QUBITS}-qubit GHZ state...")
        shadow_data = measures_on_simulator_log_cliffords(qc_ghz, N_SNAPSHOTS, DEPTH)
        mpo_fn = generate_MPO_from_classical_shadow_log_cliffords

    # --- Observables ---
    test_paulis = {
        "XXX": 1.0,
        "YYX": -1.0,
        "ZZI": 1.0,
        "IZZ": 1.0,
        "ZZZ": 0.0,
        "ZII": 0.0,
        "YIZ": 0.0,
        "XYI": 0.0}

    # --- Fidelity reference ---
    ghz_mps = qtn.MPS_ghz_state(N_QUBITS, site_ind_id="p{}")
    ket_ghz = ghz_mps.reindex({f"p{i}": f"b{i}" for i in range(N_QUBITS)})
    bra_ghz = ghz_mps.H.reindex({f"p{i}": f"k{i}" for i in range(N_QUBITS)})

    print("\n=== Starting Verification ===")

    results_obs = {k: [] for k in test_paulis}
    results_fidelity = []

    for i, (gate_list, bitstring) in enumerate(shadow_data):
        rho_proj = mpo_fn(gate_list, bitstring)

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

    # --- Print Results ---
    print(f"\n\t OBSERVABLE VERIFICATION ({MODE.upper()} Cliffords)")
    print("-" * 40)
    print(f"{'Pauli':<6} | {'True':<6} | {'Est':<8} | {'Error':<8}")
    print("-" * 38)

    for p_str, true_val in test_paulis.items():
        est_mean = np.mean(results_obs[p_str]).real
        est_err = np.abs(est_mean - true_val)
        print(f"{p_str:<6} | {true_val:>6.1f} | {est_mean:>8.3f} | {est_err:>8.3f}")

    # Fidelity
    est_fidelity = np.mean(results_fidelity).real
    fid_std = np.std(results_fidelity).real / np.sqrt(N_SNAPSHOTS)

    print("-" * 38)
    print(f"ESTIMATED FIDELITY: {est_fidelity:.4f} ± {fid_std:.4f}")
    print("=" * 40)

    # Draw the MPO to verify clean structure
    print("\nMPO structure:")
    rho_proj.show()
    rho_proj.draw()
# %%
