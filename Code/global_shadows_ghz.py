# %%
import argparse
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from qiskit.quantum_info import StabilizerState, Clifford
from qiskit.circuit import QuantumCircuit
from linear_shadow2 import *


# %% PARAMETERS
QUBIT_COUNTS = [5, 10]
NB_SHADOWS = 1000
DEPTHS_L = [5, 10]
BATCH_SIZE = 10


def get_global_clifford_circuit(n_qubits):
    """Generate a random global Clifford as a Qiskit QuantumCircuit."""
    gate_list = sample_random_clifford(n_qubits)
    qc = QuantumCircuit(n_qubits)
    apply_tuple_gates_to_qiskit(qc, gate_list)
    return qc

def get_ghz_clifford(n_qubits):
    qc = QuantumCircuit(n_qubits)
    qc.h(0)
    for i in range(n_qubits - 1):
        qc.cx(i, i+1)
    return Clifford(qc)

def get_random_bitstring_clifford(n_qubits):
    bits = np.random.randint(0, 2, size=n_qubits)
    qc = QuantumCircuit(n_qubits)
    for i, b in enumerate(bits):
        if b == 1:
            qc.x(i)
    return Clifford(qc)


def _simulate_shadows(n_qubits, count, depths_list, target_type):
    """
    Core simulation loop shared by both sequential and parallel paths.
    Runs `count` shadow experiments and returns accumulated fidelity terms.
    """
    local_acc = {L: 0.0 for L in depths_list}

    if target_type == "ghz":
        G_prep = get_ghz_clifford(n_qubits)
    else:
        G_prep = get_random_bitstring_clifford(n_qubits)

    G_prep_dag = G_prep.adjoint()
    base_zero = StabilizerState(QuantumCircuit(n_qubits))
    target_state = base_zero.evolve(G_prep)
    zero_key = "0" * n_qubits

    for _ in range(count):
        U_measure_qc = get_global_clifford_circuit(n_qubits)
        U_measure = Clifford(U_measure_qc)
        U_measure_dag = U_measure.adjoint()

        psi_measure = target_state.evolve(U_measure)
        _, state_b = psi_measure.measure()

        full_inverse_op = U_measure_dag.compose(G_prep_dag)
        state_final = state_b.evolve(full_inverse_op)

        prob_dict = state_final.probabilities_dict_from_bitstring(outcome_bitstring=zero_key)
        prob_0 = prob_dict.get(zero_key, 0.0)

        term = (2**n_qubits + 1) * prob_0 - 1

        for L in depths_list:
            local_acc[L] += term

    return local_acc


def _simulate_batch(n_qubits, batch_size, depths_list, target_type):
    """Wrapper for parallel execution — re-seeds RNG for process safety."""
    np.random.seed()
    return _simulate_shadows(n_qubits, batch_size, depths_list, target_type)


def run_simulation_global_shadows(n_qubits, target_type="ghz", parallel=False):
    """
    Run shadow tomography using GLOBAL Clifford measurements.

    Parameters
    ----------
    n_qubits : int
    target_type : str  ("ghz" or "bitstring")
    parallel : bool
        If True, distribute the work across CPU cores using joblib.
    """
    label = "GHZ State" if target_type == "ghz" else "Random Bitstring"

    if parallel:
        from joblib import Parallel, delayed, cpu_count

        n_batches = NB_SHADOWS // BATCH_SIZE
        remainder = NB_SHADOWS % BATCH_SIZE
        batches = [BATCH_SIZE] * n_batches
        if remainder > 0:
            batches.append(remainder)

        print(f"Simulating {label} with Global Cliffords (N={n_qubits}) "
              f"on {cpu_count()} cores ({len(batches)} batches of ~{BATCH_SIZE})...")

        jobs = (
            delayed(_simulate_batch)(n_qubits, b_size, DEPTHS_L, target_type)
            for b_size in batches
        )
        results_generator = Parallel(n_jobs=-1, return_as="generator")(jobs)
        results_list = list(tqdm(results_generator, total=len(batches), desc="Progress"))

        # Aggregate batch results
        fidelity_accumulators = {L: 0.0 for L in DEPTHS_L}
        for res in results_list:
            for L in DEPTHS_L:
                fidelity_accumulators[L] += res[L]
    else:
        # Sequential — single tqdm loop
        fidelity_accumulators = {L: 0.0 for L in DEPTHS_L}
        for s in tqdm(range(NB_SHADOWS),
                      desc=f"Simulating {label} with Global Cliffords (N={n_qubits})"):
            result = _simulate_shadows(n_qubits, 1, DEPTHS_L, target_type)
            for L in DEPTHS_L:
                fidelity_accumulators[L] += result[L]

    fidelities = [np.real(fidelity_accumulators[L] / NB_SHADOWS) for L in DEPTHS_L]
    return fidelities


# %% =========== RUN ===========
def run(parallel=False, n_shadows=NB_SHADOWS, batch_size=BATCH_SIZE,
        qubit_counts=None, depths=None):
    """
    Run the full global shadow simulation, plot, and print results.

    Can be called from an interactive session (Jupyter / IPython) or from the CLI.

    Parameters
    ----------
    parallel : bool
        Use joblib to parallelize across CPU cores.
    n_shadows : int
        Number of shadow experiments per qubit count.
    batch_size : int
        Batch size when running in parallel mode.
    qubit_counts : list[int]
        Qubit counts to simulate (default: QUBIT_COUNTS).
    depths : list[int]
        Nominal depths list (default: DEPTHS_L).
    """
    global NB_SHADOWS, BATCH_SIZE

    if qubit_counts is None:
        qubit_counts = QUBIT_COUNTS
    if depths is None:
        depths = DEPTHS_L

    NB_SHADOWS = n_shadows
    BATCH_SIZE = batch_size

    results_data = {}

    mode_str = "PARALLEL" if parallel else "SEQUENTIAL"
    print("=" * 60)
    print("Starting GLOBAL SHADOW Stabilizer Simulation")
    print(f"Mode: {mode_str}  |  Shadows: {NB_SHADOWS}  |  Qubits: {qubit_counts}")
    print("(Exact inversion — expecting error ≈ 0)")
    print("=" * 60)

    for N in qubit_counts:
        print(f"\n--- Processing {N} Qubits (GHZ with Global Shadows) ---")
        fids_ghz = run_simulation_global_shadows(N, target_type="ghz", parallel=parallel)
        results_data[f"GHZ_N{N}"] = [1.0 - f for f in fids_ghz]

    print("\n" + "=" * 60)
    print("Simulation Complete!")
    print("=" * 60)

    # Print numerical results
    print("\nNumerical Results:")
    for N in qubit_counts:
        key_ghz = f"GHZ_N{N}"
        print(f"\n{key_ghz}:")
        for i, L in enumerate(depths):
            print(f"  L={L:2d}: Error = {results_data[key_ghz][i]:.2e}")

    # Plot
    with plt.style.context('seaborn-v0_8-whitegrid'):
        fig, ax = plt.subplots(figsize=(10, 6), dpi=120)

        for N in qubit_counts:
            key_ghz = f"GHZ_N{N}"
            errors = np.abs(results_data[key_ghz])
            ax.plot(depths, errors,
                    marker='o', linestyle='-', linewidth=2,
                    label=f'GHZ Global Shadows (N={N})')

        ax.set_yscale('log')
        ax.axhline(y=1e-10, color='gray', linestyle=':', linewidth=1.5,
                    label='Machine Precision (~1e-10)')

        ax.set_xlabel("Nominal Depth ($L$)", fontsize=12, fontweight='bold')
        ax.set_ylabel("Reconstruction Error ($|1-F|$)", fontsize=12, fontweight='bold')
        ax.set_title("Global Shadows: Error vs Depth (Should be ≈0)", fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('global_shadows_results.png', dpi=150, bbox_inches='tight')
        plt.show()

    print("\nPlot saved to: global_shadows_results.png")
    return results_data


# %% =========== Interactive use ===========
# Call run() directly when using Jupyter / IPython / VS Code interactive:
# run()
# run(parallel=True)
run(parallel=True, n_shadows=5000, qubit_counts=[5, 10])


# %% =========== CLI ===========
import sys

def _is_interactive():
    """Return True if running in an interactive environment (Jupyter, IPython, etc.)."""
    return hasattr(sys, 'ps1') or 'ipykernel' in sys.modules or 'IPython' in sys.modules

if __name__ == "__main__" and not _is_interactive():
    parser = argparse.ArgumentParser(
        description="Global shadow tomography simulation for GHZ states."
    )
    parser.add_argument("--parallel", action="store_true",
                        help="Run in parallel using joblib.")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE,
                        help=f"Batch size for parallel mode (default: {BATCH_SIZE}).")
    parser.add_argument("--n-shadows", type=int, default=NB_SHADOWS,
                        help=f"Number of shadow experiments (default: {NB_SHADOWS}).")
    parser.add_argument("--qubits", type=int, nargs="+", default=QUBIT_COUNTS,
                        help=f"Qubit counts to simulate (default: {QUBIT_COUNTS}).")
    args = parser.parse_args()

    run(
        parallel=args.parallel,
        n_shadows=args.n_shadows,
        batch_size=args.batch_size,
        qubit_counts=args.qubits,
    )

# %%