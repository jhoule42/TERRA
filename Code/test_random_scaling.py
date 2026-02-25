
import sys, types
mock = types.ModuleType("matplotlib")
mock.pyplot = types.ModuleType("matplotlib.pyplot")
sys.modules["matplotlib"] = mock
sys.modules["matplotlib.pyplot"] = mock.pyplot

import numpy as np
import quimb.tensor as qtn
from MPO_from_CS_full_cliffords import generate_MPO_from_classical_shadow_full_cliffords, GATES

# Add T gate
GATES['T'] = np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=complex)

print("--- Random Non-Clifford (T+CX) Scaling Test ---")
n = 10
gate_list = []
# Create a scrambled circuit with T gates
for _ in range(40):
    q1, q2 = np.random.choice(n, 2, replace=False)
    gate_list.append(('CX', int(q1), int(q2)))
    gate_list.append(('T', int(q1))) 
    gate_list.append(('H', int(q2)))

rho = generate_MPO_from_classical_shadow_full_cliffords(gate_list, "0"*n)
mb = rho.max_bond()
print(f"N={n}, Random T+CX Circuit Max Bond: {mb}")

# Also output trace to ensure state isn't zero
trace_op = qtn.MPO_identity_like(rho, upper_ind_id='k{}', lower_ind_id='b{}')
print(f"Trace: {(rho & trace_op).contract(all, optimize='auto-hq')}")
