from triton_qml.simulator import FunctionalQuantumSimulator
import torch
from torch.autograd import gradcheck
import itertools
import random

n_qubits = 5
n_batch = 6
flag_simple_test = True

if flag_simple_test:
    batch_patterns = [(1, 1)]
else:
    batch_patterns = [
        (1, 1), 
        (n_batch, 1), 
        (1, n_batch), 
        (n_batch, n_batch)
    ]

simulator = FunctionalQuantumSimulator( n_qubits, device='cuda:0', dtype_str='float64')


variational_gates = ['rx', 'ry', 'rz']
constant_gates = ['x', 'y', 'z', 's', 'sdag', 't', 'tdag', 'h', 'sqrtx', 'sqrtxdag']
gate_methods = variational_gates+constant_gates

all_ops = []
for g in variational_gates + constant_gates:
    for t in itertools.permutations(range(n_qubits), 1):
        all_ops.append((g, t))


uncovered_ops = set(all_ops)
test_cases = []
random.seed(1)
while uncovered_ops:
    op1 = uncovered_ops.pop()
    found = False    
    uncovered_list = list(uncovered_ops)
    random.shuffle(uncovered_list)

    for op2 in uncovered_list:
        qubits = set(op1[1] + op2[1])
        if len(qubits) == 1:
            test_cases.append((op1, op2))
            uncovered_ops.remove(op2)
            found = True
            break
    # 
    if not found:
        all_ops_list = list(all_ops)
        random.shuffle(all_ops_list)
        for op2 in all_ops_list:
            qubits = set(op1[1] + op2[1])
            if len(qubits) == 1:
                test_cases.append((op1, op2))
                found = True
                break

print(f"Total test cases: {len(test_cases)}")

for op1, op2 in test_cases:
    gate_name_list = [op1[0], op2[0]]
    def format_target(t):
        return list(t) if len(t) >= 2 else t[0]
        
    formatted_target_list = [format_target(op1[1]), format_target(op2[1])]
    unique_target_qubit_list = list(set(op1[1] + op2[1]))
    
    assert len(unique_target_qubit_list) == 1, "Condition failed"
    
    if flag_simple_test:
        batch_patterns = [(1, 1)]
    else:
        batch_patterns = itertools.product([1,n_batch], repeat=2)
    for b1, b2 in batch_patterns:
        print(f" Testing: {gate_name_list} | target=({formatted_target_list}) | batch=({b1}, {b2}) : ", end="")
        thetas = []
        batch_sizes = [b1, b2]
        for i, gate_name in enumerate(gate_name_list):
            if gate_name in variational_gates:
                theta = torch.rand(batch_sizes[i], dtype=torch.float64, device='cuda:0', requires_grad=True)
                thetas.append(theta)
        
        state_real = 2 * torch.rand(n_batch, 2**n_qubits, device='cuda:0', dtype=torch.float64) - 1
        state_imag = 2 * torch.rand(n_batch, 2**n_qubits, device='cuda:0', dtype=torch.float64) - 1
        state = torch.complex(state_real, state_imag).to(torch.complex128)
        norm = torch.sqrt(torch.sum(torch.abs(state)**2, dim=1, keepdim=True))
        vec = state / norm
        vec.requires_grad_()

        def test_func(state_vec, *params):
            operations = []
            param_idx = 0
            for i, gate_name in enumerate(gate_name_list):
                target = formatted_target_list[i]
                if gate_name in variational_gates:
                    operations.append([gate_name, target, params[param_idx]])
                    param_idx += 1
                else:
                    operations.append([gate_name, target])
            return simulator.apply_fused_gates(state_vec, operations)

        try:
            test_passed = gradcheck(test_func, (vec, *thetas), eps=1e-6, atol=1e-4, nondet_tol=1e-8)
            print(f"Passed")
        except Exception as e:
            print(f"FAILED")
            print(f"Error: {e}")
            raise
            # import pdb; pdb.set_trace()



'''
for gate_name1 in gate_methods:
    for gate_name2 in gate_methods:
        print(f" Testing: {gate_name1}-{gate_name2} ")
        gate_name_list = [gate_name1, gate_name2]
        for target in range(n_qubits):
            for b1, b2 in batch_patterns:
                print(f" Testing: {gate_name_list} | target=({target}) | batch_size=({b1}, {b2}) : ", end="")
                theta_list = []
                if gate_name1 in variational_gates:
                    theta = torch.rand(b1, dtype=torch.float64, device='cuda:0', requires_grad=True)
                    theta_list.append(theta)
                
                if gate_name2 in variational_gates:
                    theta = torch.rand(b2, dtype=torch.float64, device='cuda:0', requires_grad=True)
                    theta_list.append(theta)
                
                state_real = 2 * torch.rand(n_batch, 2**n_qubits, device='cuda:0', dtype=torch.float64) - 1
                state_imag = 2 * torch.rand(n_batch, 2**n_qubits, device='cuda:0', dtype=torch.float64) - 1
                state = torch.complex(state_real, state_imag).to(torch.complex128)
                norm = torch.sqrt(torch.sum(torch.abs(state)**2, dim=1, keepdim=True))
                vec = state / norm
                vec.requires_grad_()
                def test_func(state_vec, *params):
                    operations = []
                    param_idx = 0
                    for gate_name in gate_name_list:
                        if gate_name in variational_gates:
                            operations.append([gate_name, target, params[param_idx]])
                            param_idx += 1
                        else:
                            operations.append([gate_name, target])
                    return simulator.apply_fused_gates(state_vec, operations)
                    # return simulator.apply_single_qubits_gate_sequence(vec, gate_name_list, target, [*params])
                # print(len(gate_name_list), gate_name_list)
                # print(len(gate_params_list), gate_params_list)
                try:
                    test_passed = gradcheck(test_func, (vec, *theta_list), eps=1e-6, atol=1e-4, nondet_tol=1e-8)
                    print(f"Passed")
                except Exception as e:
                    print(f"FAILED")
                    print(f"Error: {e}")
                    raise
                    # import pdb; pdb.set_trace()
'''
