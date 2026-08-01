from triton_qml.simulator import FunctionalQuantumSimulator
import torch
from torch.autograd import gradcheck
import itertools
import random

n_qubits = 6
n_batch = 5
flag_simple_test = False
dtype = 'float64'
# dtype = 'float32'

simulator = FunctionalQuantumSimulator( n_qubits, device='cuda:0', dtype_str=dtype)

variational_1q_gates = ['rx', 'ry', 'rz']
variational_2q_gates = ['rxx', 'ryy', 'rzz']

all_ops = []
for g in variational_1q_gates:
    for t in itertools.permutations(range(n_qubits), 1):
        all_ops.append((g, t))
for g in variational_2q_gates:
    for t in itertools.permutations(range(n_qubits), 2):
        all_ops.append((g, t))

uncovered_ops = set(all_ops)
test_cases = []
random.seed(1)
while uncovered_ops:
    op1 = uncovered_ops.pop()
    found = False    
    uncovered_list = list(uncovered_ops)
    random.shuffle(uncovered_list)

    # 残りの4つの操作も未テストのものから選び、合計のtarget qubit数が5になるか探す
    for i, op2 in enumerate(uncovered_list):
        for j, op3 in enumerate(uncovered_list[i+1:]):
            for k, op4 in enumerate(uncovered_list[i+j+2:]):
                for op5 in uncovered_list[i+j+k+3:]:
                    qubits = set(op1[1] + op2[1] + op3[1] + op4[1] + op5[1])
                    if len(qubits) == 5:
                        test_cases.append((op1, op2, op3, op4, op5))
                        uncovered_ops.remove(op2)
                        uncovered_ops.remove(op3)
                        uncovered_ops.remove(op4)
                        uncovered_ops.remove(op5)
                        found = True
                        break
                if found:
                    break
            if found:
                break
        if found:
            break
    # 
    if not found:
        all_ops_list = list(all_ops)
        random.shuffle(all_ops_list)
        for i, op2 in enumerate(uncovered_list):
            for j, op3 in enumerate(uncovered_list[i+1:]):
                for k, op4 in enumerate(uncovered_list[i+j+2:]):
                    for op5 in all_ops_list:
                        qubits = set(op1[1] + op2[1] + op3[1] + op4[1] + op5[1])
                        if len(qubits) == 5:
                            test_cases.append((op1, op2, op3, op4, op5))
                            uncovered_ops.remove(op2)
                            uncovered_ops.remove(op3)
                            uncovered_ops.remove(op4)
                            found = True
                            break
                    if found:
                        break
                if found:
                    break
            if found:
                break
    # 
    if not found:
        all_ops_list = list(all_ops)
        random.shuffle(all_ops_list)
        for i, op2 in enumerate(uncovered_list):
            for j, op3 in enumerate(uncovered_list[i+1:]):
                for op4 in all_ops_list:
                    for op5 in all_ops_list:
                        qubits = set(op1[1] + op2[1] + op3[1] + op4[1] + op5[1])
                        if len(qubits) == 5:
                            test_cases.append((op1, op2, op3, op4, op5))
                            uncovered_ops.remove(op2)
                            uncovered_ops.remove(op3)
                            found = True
                            break
                    if found:
                        break
                if found:
                    break
            if found:
                break
    # 
    if not found:
        all_ops_list = list(all_ops)
        random.shuffle(all_ops_list)
        for i, op2 in enumerate(uncovered_list):
            for op3 in all_ops_list:
                for op4 in all_ops_list:
                    for op5 in all_ops_list:
                        qubits = set(op1[1] + op2[1] + op3[1] + op4[1] + op5[1])
                        if len(qubits) == 5:
                            test_cases.append((op1, op2, op3, op4, op5))
                            uncovered_ops.remove(op2)
                            found = True
                            break
                    if found:
                        break
                if found:
                    break
            if found:
                break
    # 
    if not found:
        all_ops_list = list(all_ops)
        random.shuffle(all_ops_list)
        for op2 in all_ops_list:
            for op3 in all_ops_list:
                for op4 in all_ops_list:
                    for op5 in all_ops_list:
                        qubits = set(op1[1] + op2[1] + op3[1] + op4[1] + op5[1])
                        if len(qubits) == 5:
                            test_cases.append((op1, op2, op3, op4, op5))
                            found = True
                            break
                    if found:
                        break
                if found:
                    break
            if found:
                break

print(f"Total test cases: {len(test_cases)}")

for op1, op2, op3, op4, op5 in test_cases:
    gate_name_list = [op1[0], op2[0], op3[0], op4[0], op5[0]]
    def format_target(t):
        return list(t) if len(t) >= 2 else t[0]
        
    formatted_target_list = [format_target(op1[1]), format_target(op2[1]), format_target(op3[1]), format_target(op4[1]), format_target(op5[1])]
    unique_target_qubit_list = list(set(op1[1] + op2[1] + op3[1] + op4[1] + op5[1]))
    
    assert len(unique_target_qubit_list) == 5, "Condition failed"

    if flag_simple_test:
        batch_patterns = [(1, 1, 1, 1, 1)]
    else:
        batch_patterns = itertools.product([1,n_batch], repeat=5)
    for b1, b2, b3, b4, b5 in batch_patterns:
        print(f" Testing: {gate_name_list} | target=({formatted_target_list}) | n_target_wires=({len(unique_target_qubit_list)}) | batch_size=({b1}, {b2}, {b3}, {b4}, {b5}) : ", end="")
        tensor_dtype = torch.float64 if dtype=='float64' else torch.float32
        tensor_ctype = torch.complex128 if dtype=='float64' else torch.complex64
        theta1 = torch.rand(b1, dtype=tensor_dtype, device='cuda:0', requires_grad=True)
        theta2 = torch.rand(b2, dtype=tensor_dtype, device='cuda:0', requires_grad=True)
        theta3 = torch.rand(b3, dtype=tensor_dtype, device='cuda:0', requires_grad=True)
        theta4 = torch.rand(b4, dtype=tensor_dtype, device='cuda:0', requires_grad=True)
        theta5 = torch.rand(b5, dtype=tensor_dtype, device='cuda:0', requires_grad=True)
        thetas = [theta1, theta2, theta3, theta4, theta5]
        state_real = 2 * torch.rand(n_batch, 2**n_qubits, device='cuda:0', dtype=tensor_dtype) - 1
        state_imag = 2 * torch.rand(n_batch, 2**n_qubits, device='cuda:0', dtype=tensor_dtype) - 1
        state = torch.complex(state_real, state_imag).to(tensor_ctype)
        norm = torch.sqrt(torch.sum(torch.abs(state)**2, dim=1, keepdim=True))
        vec = state / norm
        vec.requires_grad_()

        def test_func(vec, *params):
            operations = [ [g,t,p] for g, t, p in zip(gate_name_list, formatted_target_list, params)]
            return simulator.apply_1q2q_pauli_rotation_gate_sequence(vec, operations)
        
        try:
            test_passed = gradcheck(test_func, (vec, *thetas), eps=1e-6, atol=1e-4, nondet_tol=1e-8)
            print(f"Passed")
        except Exception as e:
            print(f"FAILED")
            print(f"Error: {e}")
            raise
            # import pdb; pdb.set_trace()
