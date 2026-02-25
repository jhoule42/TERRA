#%%
import numpy as np
import quimb.tensor as qtn
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from typing import Tuple

from linear_shadow2 import *


#%% ============================================================================
#  MPO RECONSTRUCTION
# ==============================================================================

def generate_MPO_from_classical_shadow_full_cliffords(
    shadows: Tuple[QuantumCircuit, str],
    upper_ind_id: str = "k{}",
    lower_ind_id: str = "b{}",
    site_tag_id: str = "I{}",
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

    qc, bitstring = shadows
    n = qc.num_qubits
    inner_index_id = "p{}"  # Internal bond indices

    # DEFINE GATES EXPLICITLY
    X = np.array([[0, 1],
                  [1, 0]], dtype=complex)
    
    Y = np.array([[0, -1j],
                  [1j, 0]], dtype=complex)
    
    Z = np.array([[1, 0],
                  [0, -1]], dtype=complex)
    
    H = np.array([[1, 1],
                  [1, -1]], dtype=complex) / np.sqrt(2)
    
    S = np.array([[1, 0],
                  [0, 1j]], dtype=complex)
    
    S_dg = np.array([[1, 0],
                     [0, -1j]], dtype=complex)
    
    CX = np.array([[1, 0, 0, 0],
                   [0, 1, 0, 0],
                   [0, 0, 0, 1],
                   [0, 0, 1, 0]], dtype=complex)
    
    SWAP = np.array([[1, 0, 0, 0],
                     [0, 0, 1, 0],
                     [0, 1, 0, 0],
                     [0, 0, 0, 1]], dtype=complex)

    # Prepare MPS in state |b>
    # Reverse bitstring because Qiskit is Little-Endian (q0 is last bit)
    # Dire de mettre les indices b et k
    mps = qtn.MPS_computational_state(bitstring[::-1], tags=site_tag_id)

    # Evolve |b> to |psi> = U^dagger |b>
    # Apply iteratively the quantum circuit gates to prepare the MPS
    for instruction in reversed(qc.data):
        gate_name = instruction.operation.name
        q_indices = [qc.find_bit(q).index for q in instruction.qubits]
        
        if gate_name == 'h': mps.gate_(H, q_indices)
        elif gate_name == 'x': mps.gate_(X, q_indices)
        elif gate_name == 'y': mps.gate_(Y, q_indices)
        elif gate_name == 'z': mps.gate_(Z, q_indices)
        elif gate_name == 'cx': mps.gate_(CX, q_indices)
        elif gate_name == 'swap': mps.gate_(SWAP, q_indices)
        elif gate_name == 's': mps.gate_(S_dg, q_indices)
        elif gate_name == 'sdg': mps.gate_(S, q_indices)
        else:
            raise ValueError("The gate name is not defined.")
    
    # Check if the MPS is a valid state (Norm should be 1.0)
    norm = mps.norm() 
    if not np.isclose(norm, 1.0):
        raise ValueError("The MPS is not normalized. The gate evolution might be wrong.")
    
    # print("\nMPS Topology:")
    # print(mps.show(max_width=80))
    
    # CONTRUCTING THE MPO
    TN = None

    # Iterate through the number of qubits
    for i in range(n):

        # Get the data for this site
        tensor = mps.tensors[i]
        A = tensor.data
        
        # (Left Bond, Right Bond, Physical Index)
        # Normalize tensor shapes to 3D (Left, Right, Phys)

        # check this
        if A.ndim == 1:
            raise ValueError(f"Tensor at site {i} is Rank 1 (disconnected). MPS topology is broken.")

        elif A.ndim == 2:
            # First Site: Add dummy left
            # Shape becomes (1, Right, Phys)
            if i == 0:
                A = A.reshape(1, A.shape[0], A.shape[1])
            
            elif i == n - 1:
                # Last Site: (Left, Phys); Add dummy Right
                # Shape becomes (Left, 1, Phys)
                A = A.reshape(A.shape[0], 1, A.shape[1])

            else:
                raise ValueError(f"Middle tensor at site {i} is Rank 2. ")
            

        # Compute the Projector Data: M = |psi><psi|
        M = np.einsum('ijk,abc->iajbkc', A, A.conj()) # gives a rank 6 tensor
        s = A.shape

        # (left_bond^2, right_bond^2, Physical_UP, Physical_DOWN)
        M = M.reshape(s[0]**2, s[1]**2, s[2], s[2])

        # Create the Node (qtn.Tensor)
        if i == 0:
            # FIRST SITE: (Bond_Right, Upper, Lower)
            # Squeeze left bond (axis 0)
            data = np.squeeze(M, axis=0)
            
            TN = qtn.Tensor(
                data=data,
                inds=(inner_index_id.format(i),
                      upper_ind_id.format(i),
                      lower_ind_id.format(i)), # ("p0", "k0", "b0")
                tags=site_tag_id.format(i) # I0
            )
            
        elif i == n - 1:
            # LAST SITE: (Upper, Lower, Bond_Left)
            # Squeeze right bond (axis 1)
            data = np.squeeze(M, axis=1) # Shape: (Left, Up, Down)
            
            last_tensor = qtn.Tensor(
                data=data,
                inds=(inner_index_id.format(i-1),  # Axis 0: Left Bond
                      upper_ind_id.format(i),      # Axis 1: Up
                      lower_ind_id.format(i)),     # Axis 2: Down
                tags=site_tag_id.format(i)
            )

            # Add the last tensor to the MPO
            TN = TN & last_tensor
            
        else:
            # MIDDLE SITES: (Bond_Left, Upper, Lower, Bond_Right)
            data = M 
            # Transpose (Left, Right, Up, Down) -> (Left, Up, Down, Right)
            data = data.transpose(0, 2, 3, 1)
            
            mid_tensor = qtn.Tensor(
                data=data,
                inds=(inner_index_id.format(i-1),
                      upper_ind_id.format(i),
                      lower_ind_id.format(i),
                      inner_index_id.format(i)),
                tags=site_tag_id.format(i)
            )
            TN = TN & mid_tensor


    # Convert the raw Tensor Network to an MPO
    projector_mpo = qtn.MatrixProductOperator.from_TN(
        TN,
        site_tag_id=site_tag_id,
        upper_ind_id=upper_ind_id,
        lower_ind_id=lower_ind_id,
        cyclic=False,
        L=n)

    # Apply Global Shadow Formula: rho = (2^n + 1)P - I
    # Create a trivial MPO where every tensor is a 2x2 Id matrix with bond dim of 1.
    identity_mpo = qtn.MPO_identity(n,
                                    upper_ind_id=upper_ind_id, 
                                    lower_ind_id=lower_ind_id,
                                    site_tag_id=site_tag_id)
    
    # Snapshot = (2^n + 1) * |psi><psi| - I
    rho_mpo = ((2**n + 1) * projector_mpo) - identity_mpo

    return rho_mpo


# ==============================================================================
#  SHADOW SAMPLING & AVERAGING
# ==============================================================================

def sample_global_shadows(target_state_qc: QuantumCircuit, n_snapshots: int):
    """
    Applies random GLOBAL Clifford U to the target state, measures, 
    and returns the list of (U_circuit, bitstring).
    """
    n = target_state_qc.num_qubits
    backend = AerSimulator()
    data_points = []
    
    print(f"Generating {n_snapshots} global shadow snapshots...")
    
    # Batching to improve simulator performance
    batch_size = 100
    for i in range(0, n_snapshots, batch_size):
        current_batch = min(batch_size, n_snapshots - i)
        circuits = []
        u_circuits = [] # Store the random unitary circuits
        
        # Iterate through the operations in the batch
        for _ in range(current_batch):
            gates_list = sample_random_clifford(n) # linear shadows dephts sampling
            
            # Convert to Qiskit Circuit
            qc_u = QuantumCircuit(n)
            apply_tuple_gates_to_qiskit(qc_u, gates_list)
            u_circuits.append(qc_u)
            
            # Compose: Target + U
            full_qc = target_state_qc.compose(qc_u)
            full_qc.measure_all()
            circuits.append(full_qc)
        
        # Run Batch
        job = backend.run(transpile(circuits, backend), shots=1, memory=True)
        result = job.result()
        
        # Extract Results
        for idx, qc_u in enumerate(u_circuits):
            # Get the single shot memory (bitstring)
            bitstring = list(result.get_counts(idx).keys())[0]
            data_points.append((qc_u, bitstring))
            
    return data_points


#%% ==============================================================================
#  MAIN EXECUTION
# ==============================================================================

if __name__ == "__main__":
    
    # Define Target State (GHZ)
    N_QUBITS = 3
    qc_ghz = QuantumCircuit(N_QUBITS)
    qc_ghz.h(0)
    qc_ghz.cx(0, 1)
    qc_ghz.cx(0, 2)
    
    N_SNAPSHOTS = 500  # Number of shadows
    shadow_data = sample_global_shadows(qc_ghz, N_SNAPSHOTS)
    
    # Reconstruct Density Matrix (MPO)
    print("Reconstructing MPO from snapshots...")
    
    rho_sum = None
    
    # Loop over collected shadows
    for i, shadow_pair in enumerate(shadow_data):
        # shadow_pair is (QuantumCircuit_U, "0101...")
        
        # Generate single snapshot MPO
        rho_i = generate_MPO_from_classical_shadow_full_cliffords(shadow_pair)
        
        # Sum them up
        if rho_sum is None:
            rho_sum = rho_i
        else:
            rho_sum = rho_sum + rho_i
            
    # Normalize: rho_est = (1/N) * sum(rho_i)
    rho_est = rho_sum / N_SNAPSHOTS
    
    # Compress the MPO (optional)
    rho_est.compress(max_bond=32) 
    
    print("\nReconstruction Complete!")
    print(f"MPO Info:\n {rho_est}")
    
    # Compute Fidelity for Validation
    # Explicitly tell Quimb to use "k" for the indices
    ghz_mps = qtn.MPS_ghz_state(N_QUBITS, tags='I{}', site_ind_id="k{}")

    # 1. Prepare Ket (Rename k -> b)
    ket = ghz_mps.reindex({f"k{i}": f"b{i}" for i in range(N_QUBITS)})

    # 2. Prepare Bra (Keep k and conjugate)
    bra = ghz_mps.H

    # The rest matches your code...
    overlap_tn = (bra & rho_est & ket)
    fidelity = overlap_tn.contract(all, optimize='auto-hq')
    
    print("-" * 30)
    print(f"Target State: {N_QUBITS}-Qubit GHZ")
    print(f"Snapshots:    {N_SNAPSHOTS}")
    print(f"Est. Fidelity: {fidelity.real:.4f}")
    print("-" * 30)
# %%
