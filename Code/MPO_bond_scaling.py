# %% MPO Bond Dimension Scaling Test
# ===================================
# Study how the max bond dimension of the shadow MPO grows with qubit count
# for log-depth Clifford circuits at two depth regimes:
#   1) Log-depth:      depth = ceil(log2(N))
#   2) Constant-depth:  depth = CONST_DEPTH (e.g. 15)

import math
import numpy as np
from tqdm import tqdm

import matplotlib.pyplot as plt
from qiskit.quantum_info import StabilizerState, Clifford
from qiskit.circuit import QuantumCircuit

from MPO_from_CS import (
    C1_PARAMS,
    generate_MPO_from_classical_shadow_log_cliffords,
)


# ==============================================================================
#  Circuit Builder (log-depth random Clifford)
# ==============================================================================

def build_log_shadow_gate_list(n_qubits, depth):
    """
    Build a log-depth random Clifford circuit as a gate list.

    Each layer consists of:
        1. Random single-qubit Cliffords (C0–C23) on every qubit
        2. CZ brickwork (alternating even/odd connectivity)
        3. Random single-qubit Cliffords on every qubit

    Args:
        n_qubits: Number of qubits.
        depth:    Number of layers L.

    Returns:
        list of gate tuples, e.g. [('C5', 0), ('CZ', 0, 1), …]
    """
    gate_list = []

    for layer in range(depth):
        # --- Random 1Q Cliffords ---
        for q in range(n_qubits):
            idx = np.random.randint(0, 24)
            gate_list.append((f"C{idx}", q))

        # --- CZ brickwork ---
        start_qubit = 0 if layer % 2 == 0 else 1
        for q in range(start_qubit, n_qubits - 1, 2):
            gate_list.append(("CZ", q, q + 1))

        # Periodic boundary on odd layers
        if (layer % 2 == 1) and n_qubits > 2:
            gate_list.append(("CZ", n_qubits - 1, 0))

        # --- Random 1Q Cliffords ---
        for q in range(n_qubits):
            idx = np.random.randint(0, 24)
            gate_list.append((f"C{idx}", q))

    return gate_list


# ==============================================================================
#  Stabilizer-Based Measurement
# ==============================================================================

def simulate_measurement_stabilizer(n_qubits, gate_list):
    """
    Simulate the Clifford circuit measurement using the stabilizer formalism
    (efficient — no exponential state vector).

    Converts the gate list to a Qiskit QuantumCircuit, constructs a
    StabilizerState, and samples one measurement outcome.

    Args:
        n_qubits:  Number of qubits.
        gate_list: Gate tuples from build_log_shadow_gate_list.

    Returns:
        str: Measurement bitstring (e.g. "01010").
    """
    qc = QuantumCircuit(n_qubits)

    for instr in gate_list:
        name = instr[0]
        qubits = list(instr[1:])

        if name.startswith("C") and name[1:].isdigit():
            # Single-qubit Clifford: Rx(a) Rz(b) Rx(c) decomposition
            idx = int(name[1:])
            params = C1_PARAMS[idx]
            qc.rx(params[0], qubits[0])
            qc.rz(params[1], qubits[0])
            qc.rx(params[2], qubits[0])
        elif name == "CZ":
            qc.cz(*qubits)
        else:
            raise ValueError(f"Unknown gate: {name}")

    cliff = Clifford(qc)
    state = StabilizerState(cliff)
    bitstring, _ = state.measure()
    return bitstring


# ==============================================================================
#  Configuration
# ==============================================================================

QUBIT_COUNTS = [4, 6, 8, 10, 12, 14]
NB_SNAPSHOTS = 3       # snapshots per (N, depth) setting
CONST_DEPTH = 25        # fixed depth for the constant-depth experiment


# ==============================================================================
#  Run Experiment
# ==============================================================================

def run_experiment(qubit_counts, depth_fn, nb_snapshots, label=""):
    """
    For each N in qubit_counts, build random log-depth Clifford circuits,
    convert each to an MPO, and record the max bond dimension.

    Args:
        qubit_counts: list of qubit counts to sweep.
        depth_fn:     callable(n_qubits) -> int returning the depth.
        nb_snapshots: number of random circuits per N.
        label:        string label for the progress bar.

    Returns:
        dict: {n_qubits: [max_bond_1, max_bond_2, …], …}
    """
    results = {n: [] for n in qubit_counts}

    # Loop over all qubit number
    for n_qubits in tqdm(qubit_counts, desc=label):
        depth = depth_fn(n_qubits)

        # Loop over all snapshots
        for _ in range(nb_snapshots):
            gate_list = build_log_shadow_gate_list(n_qubits, depth)
            bitstring = simulate_measurement_stabilizer(n_qubits, gate_list)
            rho_mpo = generate_MPO_from_classical_shadow_log_cliffords(
                gate_list, bitstring)
            results[n_qubits].append(rho_mpo.max_bond())

    return results


# %% Main
if __name__ == "__main__":

    print("=" * 60)
    print("  MPO Max Bond Dimension — Scaling with Qubit Count")
    print("=" * 60)

    # --- Experiment 1: Log-depth ---
    print("\n>>> Experiment 1: Log-depth  (depth = ceil(log2(N)))")
    results_log = run_experiment(
        QUBIT_COUNTS,
        depth_fn=lambda n: max(1, math.ceil(math.log2(n))),
        nb_snapshots=NB_SNAPSHOTS,
        label="Log-depth",
    )

    # --- Experiment 2: Constant depth ---
    print(f"\n>>> Experiment 2: Constant depth = {CONST_DEPTH}")
    results_const = run_experiment(
        QUBIT_COUNTS,
        depth_fn=lambda n: CONST_DEPTH,
        nb_snapshots=NB_SNAPSHOTS,
        label=f"Const-depth={CONST_DEPTH}",
    )

    # =====================================================================
    #  Results Table
    # =====================================================================
    print("\n" + "=" * 60)
    print("  Results Summary")
    print("=" * 60)

    header = f"{'N':<6}" + f"{'Log-depth (avg ± std)':<28}" + f"{'Const-depth (avg ± std)':<28}"
    print(header)
    print("-" * 62)

    for n in QUBIT_COUNTS:
        avg_log = np.mean(results_log[n])
        std_log = np.std(results_log[n])
        depth_log = max(1, math.ceil(math.log2(n)))

        avg_c = np.mean(results_const[n])
        std_c = np.std(results_const[n])

        print(f"{n:<6}"
              f"L={depth_log}: {avg_log:>6.1f} ± {std_log:>5.1f}        "
              f"L={CONST_DEPTH}: {avg_c:>6.1f} ± {std_c:>5.1f}")

    # =====================================================================
    #  Plot
    # =====================================================================
    if plt is not None:
        fig, ax = plt.subplots(figsize=(10, 6), dpi=120)

        # Log-depth curve
        avg_log = [np.mean(results_log[n]) for n in QUBIT_COUNTS]
        std_log = [np.std(results_log[n]) for n in QUBIT_COUNTS]
        label_log = r"Log-depth  $L = \lceil\log_2 N\rceil$"
        ax.errorbar(QUBIT_COUNTS, avg_log, yerr=std_log,
                    marker='o', linewidth=2, markersize=7, capsize=4,
                    label=label_log, color='#2196F3')

        # Constant-depth curve
        avg_const = [np.mean(results_const[n]) for n in QUBIT_COUNTS]
        std_const = [np.std(results_const[n]) for n in QUBIT_COUNTS]
        ax.errorbar(QUBIT_COUNTS, avg_const, yerr=std_const,
                    marker='s', linewidth=2, markersize=7, capsize=4,
                    label=f"Constant depth  $L = {CONST_DEPTH}$", color='#F44336')

        ax.set_xlabel("Number of Qubits ($N$)", fontsize=13, fontweight='bold')
        ax.set_ylabel("Average Max Bond Dimension", fontsize=13, fontweight='bold')
        ax.set_title("MPO Bond Dimension Scaling — Classical Shadows", fontsize=14)
        ax.legend(frameon=True, fancybox=True, framealpha=0.9, fontsize=11)
        ax.set_yscale('log', base=2)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig("figures/mpo_bond_scaling.png", dpi=150, bbox_inches='tight')
        print("\nPlot saved to figures/mpo_bond_scaling.png")
        plt.show()
    else:
        print("\nMatplotlib not available — skipping plot.")

    print("\nDone.")

# %%
