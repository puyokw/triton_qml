import torch
import triton
import triton.testing
from triton_qml.gate_triton_autograd import GATE_MATRIX_BUILDERS, GATE_DERIVATIVES
from triton_qml.fusion_gate_triton_backward_kernel import get_n_single_qubit_gate_sequence_backward_v2
from triton_qml.gate_triton_kernel import functional_apply_gate_triton

import pandas as pd

n_gpu = torch.cuda.device_count()
print(n_gpu)
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print([torch.cuda.get_device_name('cuda:'+str(i)) for i in range(n_gpu)])
current_device_name = torch.cuda.get_device_name('cuda:0')


batch_size = 100

def run_benchmark(n_qubits, n_fusion_gates, implementation_func, implementation_name, device='cuda'):
    """単一のベンチマークを実行し、時間とメモリを返す"""
    # ... ベンチマーク用のデータ準備 ...
    state_vec_dim = 2**n_qubits
    dtype = torch.complex64
    real_dtype = torch.float32
    state_vec = torch.randn(batch_size, state_vec_dim, dtype=dtype, device=device)
    grad_output = torch.randn(batch_size, state_vec_dim, dtype=dtype, device=device)

    gate_dict = ['rx', 'ry', 'rz']
    rnd_tensor = torch.randn(n_fusion_gates, device=device)
    U_list = []
    dU_list = []
    for i in range(n_fusion_gates):
        U_list.append( GATE_MATRIX_BUILDERS[gate_dict[i%3]](rnd_tensor[i]) )
        dU_list.append( GATE_DERIVATIVES[gate_dict[i%3]](rnd_tensor[i]) )

    # U_list = [torch.randn(2, 2, dtype=dtype, device=device) for _ in range(n_fusion_gates)]
    # dU_list = [torch.randn(2, 2, dtype=dtype, device=device) for _ in range(n_fusion_gates)]

    # U_list  = [torch.randn(batch_size, 2, 2, dtype=dtype, device=device) for _ in range(n_fusion_gates)]
    # dU_list = [torch.randn(batch_size, 2, 2, dtype=dtype, device=device) for _ in range(n_fusion_gates)]

    # func_to_run = lambda: get_n_single_qubit_gate_sequence_backward(state_vec, grad_output, U_list, dU_list, n_qubits, 0)
    if implementation_name=="New Backward (Fused)":
        # func_to_run = lambda: implementation_func(state_vec, grad_output, *U_list, *dU_list, n_qubits, 0)
        def func_to_run():
            for target in range(n_qubits):
                implementation_func(state_vec, grad_output, *U_list, *dU_list, n_qubits, target)
    else:
        # func_to_run = lambda: implementation_func(state_vec, grad_output, U_list, dU_list, n_qubits, 0)
        def func_to_run():
            for target in range(n_qubits):
                implementation_func(state_vec, grad_output, U_list, dU_list, n_qubits, target)

    # 時間測定
    quantiles = [0.5, 0.2, 0.8]
    ms, min_ms, max_ms = triton.testing.do_bench(func_to_run, quantiles=quantiles, rep=1000)

    # メモリ測定
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    func_to_run()
    torch.cuda.synchronize(device)
    peak_mem_mb = torch.cuda.max_memory_allocated(device) / 1e6
    avg_time_per_qubit = ms / n_qubits
    
    return {"Time (ms)": avg_time_per_qubit, "Time/gate (ms)": avg_time_per_qubit/n_fusion_gates, "Peak Memory (MB)": peak_mem_mb}

# --- メインの実行部分 ---

# 比較したい実装を辞書にまとめる
implementations = {
    "New Backward (general v2)": get_n_single_qubit_gate_sequence_backward_v2,
}

# 試したいqubit数のリスト
n_qubits_list = [20]
n_fusion_list = [i for i in range(1,20+1)]
# 結果を格納するためのリスト
results_list = []

print("Running benchmarks...")
# ループを回してベンチマークを実行
for n_qubits in n_qubits_list:
    for n_fusion_gates in n_fusion_list:
        for name, func in implementations.items():
            result = run_benchmark(n_qubits, n_fusion_gates, func, name)
            result["n_qubits"] = n_qubits
            result["n_fusion_gates"] = n_fusion_gates
            result["Implementation"] = name
            results_list.append(result)

# リストからpandas DataFrameを作成
df = pd.DataFrame(results_list)

# 表示順を整える
#df = df[["n_qubits", "n_fusion_gates", "Time (ms)", "Time/gate (ms)","Peak Memory (MB)"]]
df = df[["n_qubits", "n_fusion_gates", "Implementation", "Time (ms)", "Time/gate (ms)", "Peak Memory (MB)"]]


# 結果を綺麗に表示
print("\n--- Full Benchmark: Time & Memory ---")
print(df.to_string(index=False))
df.to_csv(f"benchmark_{current_device_name}_bwd_n_gates.csv", index=False)

