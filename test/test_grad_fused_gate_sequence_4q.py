from triton_qml.simulator import FunctionalQuantumSimulator
import torch
from torch.autograd import gradcheck
import itertools
import random

n_qubits = 6
n_batch = 5
flag_simple_test = False

simulator = FunctionalQuantumSimulator( n_qubits, device='cuda:0', dtype_str='float64')


variational_1q_gates = ['rx', 'ry', 'rz']
variational_2q_gates = ['cp', 'crx', 'cry', 'crz', 'rxx', 'ryy', 'rzz']
constant_1q_gates = ['x', 'y', 'z', 's', 'sdag', 't', 'tdag', 'h', 'sqrtx', 'sqrtxdag']
constant_2q_gates = ['cnot', 'cz', 'swap']
constant_3q_gates = ['ccx']
# constant_4q_gates = ['cccx']


all_ops = []
for g in variational_1q_gates + constant_1q_gates:
    for t in itertools.permutations(range(n_qubits), 1):
        all_ops.append((g, t))
for g in variational_2q_gates + constant_2q_gates:
    for t in itertools.permutations(range(n_qubits), 2):
        all_ops.append((g, t))
for g in constant_3q_gates:
    for t in itertools.permutations(range(n_qubits), 3):
        all_ops.append((g, t))

uncovered_ops = set(all_ops)
test_cases = []
random.seed(1)
while uncovered_ops:
    op1 = uncovered_ops.pop()
    found = False
    uncovered_list = list(uncovered_ops)
    random.shuffle(uncovered_list)

    # 残りの3つの操作も未テストのものから選び、合計のtarget qubit数が4になるか探す
    for i, op2 in enumerate(uncovered_list):
        for j, op3 in enumerate(uncovered_list[i+1:]):
            for op4 in uncovered_list[i+j+2:]:
                qubits = set(op1[1] + op2[1] + op3[1] + op4[1])
                if len(qubits) == 4:
                    test_cases.append((op1, op2, op3, op4))
                    uncovered_ops.remove(op2)
                    uncovered_ops.remove(op3)
                    uncovered_ops.remove(op4)
                    found = True
                    break
            if found:
                break
        if found:
            break
    # 見つからなかった場合: 2, 3番目は未テストから、4番目は全体から探す
    if not found:
        all_ops_list = list(all_ops)
        random.shuffle(all_ops_list)
        for i, op2 in enumerate(uncovered_list):
            for op3 in uncovered_list[i+1:]:
                for op4 in all_ops_list:
                    qubits = set(op1[1] + op2[1] + op3[1] + op4[1])
                    if len(qubits) == 4:
                        test_cases.append((op1, op2, op3, op4))
                        uncovered_ops.remove(op2)
                        uncovered_ops.remove(op3)
                        found = True
                        break
                if found:
                    break
            if found:
                break
    if not found:
        all_ops_list = list(all_ops)
        random.shuffle(all_ops_list)
        for op2 in uncovered_list:
            for op3 in all_ops_list:
                for op4 in all_ops_list:
                    qubits = set(op1[1] + op2[1] + op3[1] + op4[1])
                    if len(qubits) == 4:
                        test_cases.append((op1, op2, op3, op4))
                        uncovered_ops.remove(op2)
                        found = True
                        break
                if found:
                    break
            if found:
                break
    if not found:
        all_ops_list = list(all_ops)
        random.shuffle(all_ops_list)
        for op2 in all_ops_list:
            for op3 in all_ops_list:
                for op4 in all_ops_list:
                    qubits = set(op1[1] + op2[1] + op3[1] + op4[1])
                    if len(qubits) == 4:
                        test_cases.append((op1, op2, op3, op4))
                        found = True
                        break
                if found:
                    break
            if found:
                break

print(f"Total test cases: {len(test_cases)}")

for op1, op2, op3, op4 in test_cases:
    gate_name_list = [op1[0], op2[0], op3[0], op4[0]]
    def format_target(t):
        return list(t) if len(t) >= 2 else t[0]
        
    formatted_target_list = [format_target(op1[1]), format_target(op2[1]), format_target(op3[1]), format_target(op4[1])]
    unique_target_qubit_list = list(set(op1[1] + op2[1] + op3[1] + op4[1]))
    
    assert len(unique_target_qubit_list) == 4, "Condition failed"
    
    if flag_simple_test:
        batch_patterns = [(1, 1, 1, 1)]
    else:
        batch_patterns = itertools.product([1,n_batch], repeat=4)
    for b1, b2, b3, b4 in batch_patterns:
        print(f" Testing: {gate_name_list} | target=({formatted_target_list}) | n_target_wires=({len(unique_target_qubit_list)}) | batch_size=({b1}, {b2}, {b3}, {b4}) : ", end="")
        theta1 = torch.rand(b1, dtype=torch.float64, device='cuda:0', requires_grad=True)
        theta2 = torch.rand(b2, dtype=torch.float64, device='cuda:0', requires_grad=True)
        theta3 = torch.rand(b3, dtype=torch.float64, device='cuda:0', requires_grad=True)
        theta4 = torch.rand(b4, dtype=torch.float64, device='cuda:0', requires_grad=True)
        state_real = 2 * torch.rand(n_batch, 2**n_qubits, device='cuda:0', dtype=torch.float64) - 1
        state_imag = 2 * torch.rand(n_batch, 2**n_qubits, device='cuda:0', dtype=torch.float64) - 1
        state = torch.complex(state_real, state_imag).to(torch.complex128)
        norm = torch.sqrt(torch.sum(torch.abs(state)**2, dim=1, keepdim=True))
        vec = state / norm
        vec.requires_grad_()
        def test_func(vec, *params):
            return simulator.apply_fused_four_qubit_block(vec, gate_name_list, formatted_target_list, [*params])
        # print(len(gate_name_list), gate_name_list)
        # print(len(gate_params_list), gate_params_list)
        try:
            test_passed = gradcheck(test_func, (vec, theta1, theta2, theta3, theta4), eps=1e-6, atol=1e-4, nondet_tol=1e-8)
            print(f"Passed")
        except Exception as e:
            print(f"FAILED")
            print(f"Error: {e}")
            raise
            # import pdb; pdb.set_trace()
             
'''
# gate_methods = variational_1q_gates +variational_2q_gates + constant_1q_gates + constant_2q_gates
gate_methods = variational_2q_gates +constant_3q_gates+ constant_1q_gates + constant_2q_gates +variational_1q_gates
for gate_names in itertools.product(gate_methods, repeat=4):
    gate_name_list = list(gate_names)
    gate_name1, gate_name2, gate_name3, gate_name4 = gate_name_list
    n_target1 = 3 if gate_name1 in constant_3q_gates else 2 if gate_name1 in variational_2q_gates+constant_2q_gates else 1
    for target_qubits1 in itertools.permutations(range(n_qubits), n_target1):
        target_qubit_list1 = list(target_qubits1)
        n_target2 = 3 if gate_name2 in constant_3q_gates else 2 if gate_name2 in variational_2q_gates+constant_2q_gates else 1
        for target_qubits2 in itertools.permutations(range(n_qubits), n_target2):
            target_qubit_list2 = list(target_qubits2)
            n_target3 = 3 if gate_name3 in constant_3q_gates else 2 if gate_name3 in variational_2q_gates+constant_2q_gates else 1
            for target_qubits3 in itertools.permutations(range(n_qubits), n_target3):
                target_qubit_list3 = list(target_qubits3)
                n_target4 = 3 if gate_name4 in constant_3q_gates else 2 if gate_name4 in variational_2q_gates+constant_2q_gates else 1
                for target_qubits4 in itertools.permutations(range(n_qubits), n_target4):
                    target_qubit_list4 = list(target_qubits4)
                    flat_target_qubit_list = target_qubit_list1 + target_qubit_list2 + target_qubit_list3 + target_qubit_list4
                    unique_target_qubit_list = list(set(flat_target_qubit_list))
                    if len(unique_target_qubit_list)!=4:
                        continue
                    formatted_target_list = [
                        target_qubit_list1 if n_target1 >= 2 else target_qubit_list1[0],
                        target_qubit_list2 if n_target2 >= 2 else target_qubit_list2[0],
                        target_qubit_list3 if n_target3 >= 2 else target_qubit_list3[0],
                        target_qubit_list4 if n_target4 >= 2 else target_qubit_list4[0]
                    ]
                    if flag_simple_test:
                        batch_patterns = [(1, 1, 1, 1)]
                    else:
                        batch_patterns = itertools.product([1,n_batch], repeat=4)
                    for b1, b2, b3, b4 in batch_patterns:
                        print(f" Testing: {gate_name_list} | target=({formatted_target_list}) | n_target_wires=({len(unique_target_qubit_list)}) | batch_size=({b1}, {b2}, {b3}, {b4}) : ", end="")
                        theta1 = torch.rand(b1, dtype=torch.float64, device='cuda:0', requires_grad=True)
                        theta2 = torch.rand(b2, dtype=torch.float64, device='cuda:0', requires_grad=True)
                        theta3 = torch.rand(b3, dtype=torch.float64, device='cuda:0', requires_grad=True)
                        theta4 = torch.rand(b4, dtype=torch.float64, device='cuda:0', requires_grad=True)
                        state_real = 2 * torch.rand(n_batch, 2**n_qubits, device='cuda:0', dtype=torch.float64) - 1
                        state_imag = 2 * torch.rand(n_batch, 2**n_qubits, device='cuda:0', dtype=torch.float64) - 1
                        state = torch.complex(state_real, state_imag).to(torch.complex128)
                        norm = torch.sqrt(torch.sum(torch.abs(state)**2, dim=1, keepdim=True))
                        vec = state / norm
                        vec.requires_grad_()
                        def test_func(vec, *params):
                            return simulator.apply_fused_four_qubit_block(vec, gate_name_list, formatted_target_list, [*params])
                        # print(len(gate_name_list), gate_name_list)
                        # print(len(gate_params_list), gate_params_list)
                        try:
                            test_passed = gradcheck(test_func, (vec, theta1, theta2, theta3, theta4), eps=1e-6, atol=1e-4, nondet_tol=1e-8)
                            print(f"Passed")
                        except Exception as e:
                            print(f"FAILED")
                            print(f"Error: {e}")
                            raise
                            # import pdb; pdb.set_trace()
'''