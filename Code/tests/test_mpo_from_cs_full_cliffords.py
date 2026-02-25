"""
Tests for MPO_from_CS_full_cliffords.py
=======================================

Covers:
  1. pauli_string_to_mpo          – MPO construction for Pauli strings
  2. generate_MPO_from_classical_shadow_full_cliffords – MPO from shadow data
  3. compute_observable_from_snapshot – observable estimation from a single snapshot
  4. GHZ integration               – statistical tests with real shadow sampling
"""

import numpy as np
import pytest
import quimb.tensor as qtn
from qiskit import QuantumCircuit

from MPO_from_CS_full_cliffords import (
    GATES,
    generate_MPO_from_classical_shadow_full_cliffords,
    pauli_string_to_mpo,
    compute_observable_from_snapshot,
)
from linear_shadow2 import sample_global_shadow_snapshots_batched


# ──────────────────────────────────────────────────────────────────────────────
#  Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _trace_mpo(mpo, n_qubits):
    """Compute Tr(MPO) by contracting upper and lower indices."""
    # Build a trace MPO (identity with matching indices)
    id_mpo = pauli_string_to_mpo("I" * n_qubits, upper_ind_id="b{}", lower_ind_id="k{}")
    tn = mpo & id_mpo
    return tn.contract(all, optimize="auto-hq")


def _mpo_to_dense(mpo, n_qubits):
    """Contract an MPO into a dense 2^n × 2^n matrix for small systems."""
    upper_inds = [f"k{i}" for i in range(n_qubits)]
    lower_inds = [f"b{i}" for i in range(n_qubits)]
    arr = mpo.to_dense(upper_inds, lower_inds)
    return np.array(arr).reshape(2**n_qubits, 2**n_qubits)


# ──────────────────────────────────────────────────────────────────────────────
#  1. Tests for pauli_string_to_mpo
# ──────────────────────────────────────────────────────────────────────────────

class TestPauliStringToMPO:
    """Unit tests for the Pauli-string → MPO conversion."""

    def test_identity_trace(self):
        """Tr(I⊗I⊗I) should equal 2^3 = 8."""
        n = 3
        mpo = pauli_string_to_mpo("III")
        tr = _trace_mpo(mpo, n)
        assert tr == pytest.approx(8.0, abs=1e-12)

    def test_single_pauli_traceless(self):
        """Tr(X), Tr(Y), Tr(Z) should all be 0."""
        for pauli in ["X", "Y", "Z"]:
            mpo = pauli_string_to_mpo(pauli)
            tr = _trace_mpo(mpo, 1)
            assert tr == pytest.approx(0.0, abs=1e-12), f"Tr({pauli}) should be 0"

    def test_pauli_square_is_identity(self):
        """Tr(X·X) = Tr(I) = 2 for single qubit."""
        x_mpo = pauli_string_to_mpo("X", upper_ind_id="k{}", lower_ind_id="m{}")
        x_mpo2 = pauli_string_to_mpo("X", upper_ind_id="m{}", lower_ind_id="b{}")
        tn = x_mpo & x_mpo2
        # This contracts to X^2 with indices k{} and b{}
        # Take the trace by connecting k{} ↔ b{}
        id_trace = pauli_string_to_mpo("I", upper_ind_id="b{}", lower_ind_id="k{}")
        tn = tn & id_trace
        result = tn.contract(all, optimize="auto-hq")
        assert result == pytest.approx(2.0, abs=1e-12)

    def test_multi_qubit_pauli_trace(self):
        """Tr(X⊗Z⊗I) = 0 (product of traces, and Tr(X)=0)."""
        mpo = pauli_string_to_mpo("XZI")
        tr = _trace_mpo(mpo, 3)
        assert tr == pytest.approx(0.0, abs=1e-12)

    def test_mpo_shape(self):
        """Check that a 3-qubit Pauli MPO has the right number of tensors."""
        mpo = pauli_string_to_mpo("XYZ")
        assert mpo.L == 3


# ──────────────────────────────────────────────────────────────────────────────
#  2. Tests for generate_MPO_from_classical_shadow_full_cliffords
# ──────────────────────────────────────────────────────────────────────────────

class TestGenerateMPO:
    """Deterministic unit tests for MPO generation from shadow data."""

    def test_no_gates_projector_trace(self):
        """With no gates, MPO = |b⟩⟨b| → Tr = 1."""
        gate_list = []
        bitstring = "010"
        rho = generate_MPO_from_classical_shadow_full_cliffords(gate_list, bitstring)
        tr = _trace_mpo(rho, 3)
        assert tr == pytest.approx(1.0, abs=1e-10)

    def test_no_gates_projector_diagonal(self):
        """With no gates and bitstring '00', MPO should be |00⟩⟨00|."""
        gate_list = []
        bitstring = "00"  # little-endian → qubit 0 = 0, qubit 1 = 0
        rho = generate_MPO_from_classical_shadow_full_cliffords(gate_list, bitstring)
        rho_dense = _mpo_to_dense(rho, 2)

        expected = np.zeros((4, 4), dtype=complex)
        expected[0, 0] = 1.0  # |00⟩⟨00|
        np.testing.assert_allclose(rho_dense, expected, atol=1e-12)

    def test_no_gates_projector_10(self):
        """With no gates and bitstring '01' (little-endian: q0=1, q1=0), 
        MPO should be |10⟩⟨10| (in standard ordering q0⊗q1)."""
        gate_list = []
        bitstring = "01"  # Qiskit little-endian: q0=1, q1=0
        rho = generate_MPO_from_classical_shadow_full_cliffords(gate_list, bitstring)
        rho_dense = _mpo_to_dense(rho, 2)

        expected = np.zeros((4, 4), dtype=complex)
        expected[2, 2] = 1.0  # |10⟩⟨10| → index 2 in 2-qubit system
        np.testing.assert_allclose(rho_dense, expected, atol=1e-12)

    def test_single_hadamard(self):
        """H|0⟩ = |+⟩, so |+⟩⟨+| = [[0.5, 0.5], [0.5, 0.5]]."""
        gate_list = [("H", 0)]
        bitstring = "0"
        rho = generate_MPO_from_classical_shadow_full_cliffords(gate_list, bitstring)
        rho_dense = _mpo_to_dense(rho, 1)

        expected = 0.5 * np.ones((2, 2), dtype=complex)
        np.testing.assert_allclose(rho_dense, expected, atol=1e-10)

    def test_mpo_is_positive_semidefinite(self):
        """A projector |ψ⟩⟨ψ| must be PSD (all eigenvalues ≥ 0)."""
        gate_list = [("H", 0), ("CX", 0, 1)]
        bitstring = "00"
        rho = generate_MPO_from_classical_shadow_full_cliffords(gate_list, bitstring)
        rho_dense = _mpo_to_dense(rho, 2)

        eigenvalues = np.linalg.eigvalsh(rho_dense)
        assert np.all(eigenvalues > -1e-10), f"Negative eigenvalue found: {eigenvalues}"

    def test_mpo_is_rank_one(self):
        """A pure-state projector should have exactly one non-zero eigenvalue."""
        gate_list = [("H", 0), ("CX", 0, 1)]
        bitstring = "00"
        rho = generate_MPO_from_classical_shadow_full_cliffords(gate_list, bitstring)
        rho_dense = _mpo_to_dense(rho, 2)

        eigenvalues = np.linalg.eigvalsh(rho_dense)
        n_nonzero = np.sum(np.abs(eigenvalues) > 1e-10)
        assert n_nonzero == 1, f"Expected rank 1, got {n_nonzero} non-zero eigenvalues"

    def test_mpo_indices_and_tags(self):
        """Check that the MPO has correct physical indices and site tags."""
        gate_list = [("H", 0)]
        bitstring = "000"
        rho = generate_MPO_from_classical_shadow_full_cliffords(gate_list, bitstring)

        # Check that upper & lower indices exist
        all_inds = set()
        for t in rho:
            all_inds.update(t.inds)

        for i in range(3):
            assert f"k{i}" in all_inds, f"Missing upper index k{i}"
            assert f"b{i}" in all_inds, f"Missing lower index b{i}"

    def test_trace_is_one_random_snapshots(self):
        """For several random single-qubit Clifford circuits, Tr(ρ_proj) = 1."""
        # Use a simple deterministic set of "fake" gate lists
        test_cases = [
            ([("H", 0)], "0"),
            ([("H", 0)], "1"),
            ([("S", 0), ("H", 0)], "0"),
            ([("H", 0), ("S", 0), ("H", 0)], "1"),
        ]
        for gate_list, bitstring in test_cases:
            rho = generate_MPO_from_classical_shadow_full_cliffords(gate_list, bitstring)
            tr = _trace_mpo(rho, 1)
            assert tr == pytest.approx(1.0, abs=1e-10), (
                f"Tr != 1 for gates={gate_list}, bits={bitstring}: got {tr}"
            )


# ──────────────────────────────────────────────────────────────────────────────
#  3. Tests for compute_observable_from_snapshot
# ──────────────────────────────────────────────────────────────────────────────

class TestComputeObservable:
    """Unit tests for single-snapshot observable estimation."""

    def test_identity_observable_returns_one(self):
        """⟨I⟩ on any density matrix should be 1 after shadow inversion."""
        gate_list = []
        bitstring = "00"
        rho = generate_MPO_from_classical_shadow_full_cliffords(gate_list, bitstring)
        val = compute_observable_from_snapshot(rho, "II", 2)
        assert val == pytest.approx(1.0, abs=1e-10)

    def test_z_on_zero_state(self):
        """⟨Z⟩ on |0⟩⟨0| (no unitary) should give the correct shadow estimate.
        
        Shadow formula: (2^1 + 1) * Tr(Z|0⟩⟨0|) - Tr(Z)
                       = 3 * 1 - 0 = 3
        """
        gate_list = []
        bitstring = "0"
        rho = generate_MPO_from_classical_shadow_full_cliffords(gate_list, bitstring)
        val = compute_observable_from_snapshot(rho, "Z", 1)
        assert val == pytest.approx(3.0, abs=1e-10)

    def test_z_on_one_state(self):
        """⟨Z⟩ on |1⟩⟨1| (no unitary).
        
        Shadow formula: (2^1 + 1) * Tr(Z|1⟩⟨1|) - 0
                       = 3 * (-1) = -3
        """
        gate_list = []
        bitstring = "1"
        rho = generate_MPO_from_classical_shadow_full_cliffords(gate_list, bitstring)
        val = compute_observable_from_snapshot(rho, "Z", 1)
        assert val == pytest.approx(-3.0, abs=1e-10)

    def test_x_on_plus_state(self):
        """⟨X⟩ on |+⟩⟨+| (H|0⟩).
        
        Shadow formula: (2^1 + 1) * Tr(X|+⟩⟨+|) - 0
                       = 3 * 1 = 3
        """
        gate_list = [("H", 0)]
        bitstring = "0"
        rho = generate_MPO_from_classical_shadow_full_cliffords(gate_list, bitstring)
        val = compute_observable_from_snapshot(rho, "X", 1)
        assert val == pytest.approx(3.0, abs=1e-10)

    def test_observable_is_real_for_hermitian(self):
        """Observable estimates for Hermitian operators should be real."""
        gate_list = [("H", 0), ("CX", 0, 1)]
        bitstring = "00"
        rho = generate_MPO_from_classical_shadow_full_cliffords(gate_list, bitstring)

        for pauli in ["ZZ", "XX", "ZI", "IZ"]:
            val = compute_observable_from_snapshot(rho, pauli, 2)
            assert np.isreal(val) or abs(val.imag) < 1e-10, (
                f"⟨{pauli}⟩ has non-negligible imaginary part: {val}"
            )


# ──────────────────────────────────────────────────────────────────────────────
#  4. Statistical integration tests (GHZ state with real shadow sampling)
# ──────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def ghz_shadow_data():
    """Generate shadow data for a 3-qubit GHZ state (shared across tests)."""
    N_QUBITS = 3
    N_SNAPSHOTS = 200

    qc = QuantumCircuit(N_QUBITS)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(0, 2)

    shadows = sample_global_shadow_snapshots_batched(qc, N_SNAPSHOTS)
    return shadows, N_QUBITS


class TestGHZIntegration:
    """Statistical integration tests using a 3-qubit GHZ state.
    
    These tests verify that the full pipeline (shadow sampling → MPO
    construction → observable estimation) produces correct results
    in expectation. Tolerances are generous because 200 snapshots 
    give high variance for global shadows.
    """

    TOLERANCE = 0.5  # generous for 200 global-Clifford snapshots

    @pytest.mark.parametrize("pauli_str, expected", [
        ("XXX", 1.0),
        ("YYX", -1.0),
        ("ZZI", 1.0),
        ("IZZ", 1.0),
    ])
    def test_ghz_nonzero_observables(self, ghz_shadow_data, pauli_str, expected):
        """GHZ stabilizer observables should converge near their true values."""
        shadows, n_qubits = ghz_shadow_data
        estimates = []

        for gate_list, bitstring in shadows:
            rho = generate_MPO_from_classical_shadow_full_cliffords(gate_list, bitstring)
            val = compute_observable_from_snapshot(rho, pauli_str, n_qubits)
            estimates.append(val)

        mean_est = np.mean(estimates).real
        assert mean_est == pytest.approx(expected, abs=self.TOLERANCE), (
            f"⟨{pauli_str}⟩: expected {expected}, got {mean_est:.3f}"
        )

    @pytest.mark.parametrize("pauli_str", ["ZZZ", "ZII", "YIZ", "XYI"])
    def test_ghz_zero_observables(self, ghz_shadow_data, pauli_str):
        """These observables should be ≈ 0 on the GHZ state."""
        shadows, n_qubits = ghz_shadow_data
        estimates = []

        for gate_list, bitstring in shadows:
            rho = generate_MPO_from_classical_shadow_full_cliffords(gate_list, bitstring)
            val = compute_observable_from_snapshot(rho, pauli_str, n_qubits)
            estimates.append(val)

        mean_est = np.mean(estimates).real
        assert mean_est == pytest.approx(0.0, abs=self.TOLERANCE), (
            f"⟨{pauli_str}⟩: expected 0.0, got {mean_est:.3f}"
        )

    def test_ghz_fidelity(self, ghz_shadow_data):
        """Estimated fidelity ⟨GHZ|ρ_shadow|GHZ⟩ should be ≈ 1.0."""
        shadows, n_qubits = ghz_shadow_data

        ghz_mps = qtn.MPS_ghz_state(n_qubits, site_ind_id="p{}")
        ket_ghz = ghz_mps.reindex({f"p{i}": f"b{i}" for i in range(n_qubits)})
        bra_ghz = ghz_mps.H.reindex({f"p{i}": f"k{i}" for i in range(n_qubits)})

        fidelities = []
        for gate_list, bitstring in shadows:
            rho = generate_MPO_from_classical_shadow_full_cliffords(gate_list, bitstring)
            overlap_tn = bra_ghz & rho & ket_ghz
            overlap_val = overlap_tn.contract(all, optimize="auto-hq")
            fid = (2**n_qubits + 1) * overlap_val - 1.0
            fidelities.append(fid)

        mean_fid = np.mean(fidelities).real
        assert mean_fid == pytest.approx(1.0, abs=self.TOLERANCE), (
            f"Fidelity: expected ≈1.0, got {mean_fid:.3f}"
        )
