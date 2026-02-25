# TERRA — Tensor-network Error-mitigated Reconstruction via Random Approximations

Classical shadow tomography framework using tensor-network (MPO) representations for scalable quantum state reconstruction.

## Overview

TERRA implements multiple classical shadow protocols and reconstructs quantum states as **Matrix Product Operators (MPOs)** using the [quimb](https://quimb.readthedocs.io/) tensor-network library and [Qiskit](https://qiskit.org/) for circuit simulation.

### Shadow Protocols

| Protocol | Unitary Ensemble | Inversion Formula | Module |
|----------|-----------------|-------------------|--------|
| **Local** | Tensor product of random 1Q Cliffords | `ρ = ⊗(3 U†|b⟩⟨b|U − I)` | `linear_shadow2.py` |
| **Global (Linear-depth)** | Random *N*-qubit Clifford (arXiv:2008.06011) | `ρ = (2ᴺ+1) U†|b⟩⟨b|U − I` | `linear_shadow2.py` |
| **Global (Log-depth)** | Brickwork of random 1Q Cliffords + CZ layers | `ρ = (2ᴺ+1) U†|b⟩⟨b|U − I` | `MPO_from_CS.py` |

### Key Modules

| File | Description |
|------|-------------|
| `MPO_from_CS.py` | Core library — MPO construction from shadow snapshots, log-depth sampling, observable estimation |
| `linear_shadow2.py` | Random Clifford generation (arXiv:2008.06011), local & global shadow sampling and estimation |
| `log_shadow2.py` | Log-depth shadow convergence study (fidelity vs. depth) |
| `MPO_bond_scaling.py` | Bond dimension scaling experiments for log-depth circuits |
| `global_shadows_ghz.py` | GHZ state benchmarks with global shadows |

## Installation

```bash
# Clone the repository
git clone https://github.com/jhoule42/TERRA.git
cd TERRA

# Create and activate virtual environment
python -m venv env_TERRA
source env_TERRA/bin/activate

# Install dependencies
pip install numpy qiskit qiskit-aer quimb matplotlib tqdm
```

## Quick Start

```python
from qiskit import QuantumCircuit
from Code.MPO_from_CS import (
    measures_on_simulator_log_cliffords,
    generate_MPO_from_classical_shadow_log_cliffords,
    compute_observable_from_snapshot,
)
import numpy as np

# Prepare a GHZ state
n_qubits = 3
qc = QuantumCircuit(n_qubits)
qc.h(0)
for i in range(1, n_qubits):
    qc.cx(0, i)

# Generate log-depth shadow snapshots
shadows = measures_on_simulator_log_cliffords(qc, n_shadows=500, depth=8)

# Estimate ⟨XXX⟩
estimates = []
for gate_list, bitstring in shadows:
    rho = generate_MPO_from_classical_shadow_log_cliffords(gate_list, bitstring)
    val = compute_observable_from_snapshot(rho, "XXX", n_qubits)
    estimates.append(val)

print(f"⟨XXX⟩ ≈ {np.mean(estimates).real:.4f}")  # Exact: 1.0
```

## Project Structure

```
TERRA/
├── Code/
│   ├── MPO_from_CS.py              # Core MPO + log-depth shadows library
│   ├── linear_shadow2.py           # Random Clifford generation & shadow protocols
│   ├── log_shadow2.py              # Convergence study (fidelity vs depth)
│   ├── MPO_bond_scaling.py         # Bond dimension scaling experiments
│   ├── global_shadows_ghz.py       # GHZ benchmarks
│   ├── log_shadows_ghz.py          # Log-depth GHZ experiments
│   ├── log_shadows_ghz_parrallel.py
│   ├── figures/                    # Generated plots
│   ├── shadows_results/            # Saved JSON results
│   ├── tests/                      # Unit tests
│   └── old/                        # Archived scripts
└── tests/
    └── sweeping_test.py
```

## Tests

```bash
pytest Code/tests/ -v
```

## References

- Huang, Kueng, Preskill — *Predicting Many Properties of a Quantum System from Very Few Measurements* ([arXiv:2002.08953](https://arxiv.org/abs/2002.08953))
- Bravyi, Maslov — *Hadamard-free circuits expose the structure of the Clifford group* ([arXiv:2008.06011](https://arxiv.org/abs/2008.06011))

## License

MIT
