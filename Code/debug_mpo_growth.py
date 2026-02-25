
import sys, types
mock = types.ModuleType("matplotlib")
mock.pyplot = types.ModuleType("matplotlib.pyplot")
sys.modules["matplotlib"] = mock
sys.modules["matplotlib.pyplot"] = mock.pyplot

import numpy as np
import quimb.tensor as qtn
from MPO_from_CS_full_cliffords import generate_MPO_from_classical_shadow_full_cliffords, apply_gate_to_mpo

print("--- Bell State Bond Dimension Test ---")
gate_list = [('H', 0), ('CX', 0, 1)]
bitstring_list = ["00", "01", "10", "11"]

for b in bitstring_list:
    rho = generate_MPO_from_classical_shadow_full_cliffords(gate_list, b)
    mb = rho.max_bond()
    print(f"Bell H+CX on |{b}>: max_bond = {mb}")
    if mb > 1:
        print(" > Success: entanglement created.")
    else:
        print(" > Warning: max_bond stayed 1 (product state?).") 
    
    # Check trace
    trace_op = qtn.MPO_identity_like(rho, upper_ind_id='k{}', lower_ind_id='b{}')
    tn = (rho & trace_op)
    val = tn.contract(all, optimize='auto-hq')
    print(f" > Trace = {val:.4f}")

    # Check rank without compression
    arrays = []
    # Manual construction logic to compare:
    # 1. |00><00|
    # 2. Apply H(0) -> |+0><+0| (Rank 1).
    # 3. Apply CX(0,1) -> |Bell><Bell| (Rank 4).
    # Let's test apply_gate_to_mpo specifically
    print(" > Manual Step-by-Step with apply_gate_to_mpo:")
    
    # Start with |00><00| as product MPO (bond 1)
    psi0 = qtn.MPS_computational_state("00")
    rho_test = qtn.MPO_from_MPS(psi0).H & qtn.MPO_from_MPS(psi0) 
    # Wait, MPS & MPS is huge, let's use generate_MPO logic
    # Just recreate start
    arrs = [np.array([[1,0],[0,0]], dtype=complex).reshape(1,1,2,2) for _ in range(2)]
    rho_start = qtn.MatrixProductOperator(arrs, shape='lrud', upper_ind_id='k{}', lower_ind_id='b{}')
    print(f"   Init: max_bond={rho_start.max_bond()}")
    
    # Apply H
    rho_h = apply_gate_to_mpo(rho_start, 'H', [0], 'k{}', 'b{}')
    print(f"   After H(0): max_bond={rho_h.max_bond()}")
    
    # Apply CX (no compression)
    rho_cx = apply_gate_to_mpo(rho_h, 'CX', [0, 1], 'k{}', 'b{}')
    print(f"   After CX(0,1) (compressed): max_bond={rho_cx.max_bond()}")
    
    # Apply CX manually without compression
    # (Checking if compress kills it)
    pass
