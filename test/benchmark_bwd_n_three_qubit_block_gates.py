import torch
import triton
import triton.testing
from triton_qml.gate_triton_autograd import GATE_MATRIX_BUILDERS, GATE_DERIVATIVES
from triton_qml.fusion_gate_triton_backward_kernel import (
    get_fused_2qubit_block_backward_kernel_backward, get_fused_2qubit_block_backward_triton, 
    get_fused_2qubit_block_backward_triton_v2, get_fused_two_qubit_block_backward_triton_v3, 
    get_fused_three_qubit_block_backward_triton
)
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

    U1_list = [torch.randn(2, 2, dtype=dtype, device=device) for _ in range(n_fusion_gates//2)]
    dU1_list = [torch.randn(2, 2, dtype=dtype, device=device) for _ in range(n_fusion_gates//2)]
    U2_list = [torch.randn(2, 2, dtype=dtype, device=device) for _ in range(n_fusion_gates//2)]
    dU2_list = [torch.randn(2, 2, dtype=dtype, device=device) for _ in range(n_fusion_gates//2)]
    U3_list = [torch.randn(2, 2, dtype=dtype, device=device) for _ in range(n_fusion_gates//2)]
    dU3_list = [torch.randn(2, 2, dtype=dtype, device=device) for _ in range(n_fusion_gates//2)]


    # 実行する関数
    # func_to_run = lambda: implementation_func(state_vec, grad_output, U1_list, dU1_list, U2_list, dU2_list, U3_list, dU3_list, n_qubits, 0, 2, 3)
    # keep t3>t2>t1
    def func_to_run():
        for t3 in range(n_qubits):
            for t2 in range(t3):
                for t1 in range(t2):
                    implementation_func(state_vec, grad_output, U1_list, dU1_list, U2_list, dU2_list, U3_list, dU3_list, n_qubits, t1, t2, t3)
    
    # 時間測定
    quantiles = [0.5, 0.2, 0.8]
    ms, min_ms, max_ms = triton.testing.do_bench(func_to_run, quantiles=quantiles, rep=1000)

    # メモリ測定
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    func_to_run()
    torch.cuda.synchronize(device)
    peak_mem_mb = torch.cuda.max_memory_allocated(device) / 1e6
    n_conb = n_qubits*(n_qubits-1)*(n_qubits-2)/6
    avg_time_per_qubit = ms / n_conb
    return {"Time (ms)": avg_time_per_qubit, "Time/gate (ms)": avg_time_per_qubit/n_fusion_gates, "Peak Memory (MB)": peak_mem_mb}

# --- メインの実行部分 ---

# 比較したい実装を辞書にまとめる
implementations = {
    "New Backward (general)": get_fused_three_qubit_block_backward_triton,
}

# 試したいqubit数のリスト
n_qubits_list = [20]
n_fusion_list = [i for i in range(3,21+1,3)]
# 結果を格納するためのリスト
results_list = []

print("Running benchmarks...")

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
df.to_csv(f"benchmark_{current_device_name}_bwd_n_three_qubit_block_gates.csv", index=False)

