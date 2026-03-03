import torch
import torch.utils.checkpoint as checkpoint
from functools import partial
import triton
import triton.testing
import pandas as pd
import gc
from ..custom_quantum_simulator import FunctionalQuantumSimulator

import os
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'

n_gpu = torch.cuda.device_count()
print(n_gpu)
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print([torch.cuda.get_device_name('cuda:'+str(i)) for i in range(n_gpu)])
current_device_name = torch.cuda.get_device_name('cuda:0')

dtype = 'float32'
# flag_memory_save = False
expected_dtype = torch.float64 if dtype=='float64' else torch.float32


# --- PyTorch Native バージョンのモデル ---
class PytorchNativeCircuit(torch.nn.Module):
    def __init__(self, n_qubits, obs, flag_memory_save):
        super().__init__()
        self.obs = obs
        self.pytorch_sim = FunctionalQuantumSimulator(
            n_qubits, device=device, backend_type='pytorch', dtype_str=dtype, memory_save_mode=flag_memory_save
        )
        self.theta = torch.nn.Parameter(torch.randn(3*n_qubits))
        # self.n_fusion_gates = n_fusion_gates
    def forward(self, state_vec):
        for i in range(n_qubits):
            state_vec = self.pytorch_sim.apply_Rx_gate(state_vec, self.theta[3*i], i)
            state_vec = self.pytorch_sim.apply_Ry_gate(state_vec, self.theta[3*i+1], i)
            state_vec = self.pytorch_sim.apply_Rz_gate(state_vec, self.theta[3*i+2], i)
        for i in range(n_qubits):
            state_vec = self.pytorch_sim.apply_cz_gate(state_vec, i, (i+1)%n_qubits)
        exp_val = self.pytorch_sim.calc_exp_val(state_vec, observable=self.obs)
        return exp_val

# --- Triton Fused バージョンのモデル ---
class TritonFusedCircuit(torch.nn.Module):
    def __init__(self, n_qubits, obs, flag_memory_save):
        super().__init__()
        self.obs = obs
        self.triton_sim = FunctionalQuantumSimulator(
            n_qubits, device=device, backend_type='triton', dtype_str=dtype, 
            memory_save_mode=flag_memory_save
        )
        self.theta = torch.nn.Parameter(torch.randn(3*n_qubits))
        # self.n_fusion_gates = n_fusion_gates
        
    def forward(self, state_vec):
        N_threshold = 27
        if n_qubits>=N_threshold and self.triton_sim.memory_save_mode==False:
            def run_loop_block(state_vec, s_idx, e_idx):
                for j in range(s_idx, e_idx):
                    state_vec = self.triton_sim.apply_fused_three_qubit_block(
                        state_vec,  3*j,   ["rx", "ry", "rz"], [self.theta[9*i],   self.theta[9*i+1], self.theta[9*i+2]], 
                                    3*i+1, ["rx", "ry", "rz"], [self.theta[9*i+3], self.theta[9*i+4], self.theta[9*i+5]],
                                    3*i+2, ["rx", "ry", "rz"], [self.theta[9*i+6], self.theta[9*i+7], self.theta[9*i+8]]
                    )
                return state_vec
            for i in range(n_qubits//6):
                state_vec = checkpoint.checkpoint(run_loop_block, state_vec, i, i+2, use_reentrant=False)
            idx = (n_qubits//6)*6 # nqubits=27, idx=24, 
            idx = idx//3 # nqubits=27, idx=8
            for i in range(idx, n_qubits//3):
                state_vec = self.triton_sim.apply_fused_three_qubit_block(
                    state_vec,  3*i,   ["rx", "ry", "rz"], [self.theta[9*i],   self.theta[9*i+1], self.theta[9*i+2]], 
                                3*i+1, ["rx", "ry", "rz"], [self.theta[9*i+3], self.theta[9*i+4], self.theta[9*i+5]],
                                3*i+2, ["rx", "ry", "rz"], [self.theta[9*i+6], self.theta[9*i+7], self.theta[9*i+8]]
                )
        else:
            for i in range(n_qubits//3):
                state_vec = self.triton_sim.apply_fused_three_qubit_block(
                    state_vec,  3*i,   ["rx", "ry", "rz"], [self.theta[9*i],   self.theta[9*i+1], self.theta[9*i+2]], 
                                3*i+1, ["rx", "ry", "rz"], [self.theta[9*i+3], self.theta[9*i+4], self.theta[9*i+5]],
                                3*i+2, ["rx", "ry", "rz"], [self.theta[9*i+6], self.theta[9*i+7], self.theta[9*i+8]]
                )
        if (n_qubits%3)==2:
            state_vec = self.triton_sim.apply_fused_two_qubit_block(
                state_vec,  n_qubits-2, ["rx", "ry", "rz"], [self.theta[3*n_qubits-6], self.theta[3*n_qubits-5], self.theta[3*n_qubits-4]], 
                            n_qubits-1, ["rx", "ry", "rz"], [self.theta[3*n_qubits-3], self.theta[3*n_qubits-2], self.theta[3*n_qubits-1]]
            )
        elif (n_qubits%3)==1:
            i=n_qubits-1
            state_vec = self.triton_sim.apply_single_qubits_gate_sequence(
                state_vec, ["rx", "ry", "rz"], [self.theta[3*i], self.theta[3*i+1], self.theta[3*i+2]], i)
        state_vec = self.triton_sim.apply_fused_cz_gate(state_vec, [i for i in range(n_qubits)], [(i+1)%n_qubits for i in range(n_qubits)])
        exp_val = self.triton_sim.calc_exp_val(state_vec, self.obs)
        return exp_val

def _create_random_state(n_qubits, batch_size, device, dtype):
    """ランダムな正規化された初期状態ベクトルを生成する"""
    # 実部と虚部を[-1, 1]の範囲でランダムに生成
    state_real = 2 * torch.rand(batch_size, 2**n_qubits, device=device) - 1
    state_imag = 2 * torch.rand(batch_size, 2**n_qubits, device=device) - 1
    state = torch.complex(state_real, state_imag).to(dtype)
    
    # バッチごとに正規化
    norm = torch.sqrt(torch.sum(torch.abs(state)**2, dim=1, keepdim=True))
    return state / norm


def estimate_max_batch_size(n_qubits, model, device, target_mem_ratio=0.65):
    """
    メモリ消費量をプロファイリングして、安全な最大バッチサイズを推定する。
    target_mem_ratio: GPU全メモリの何割まで使うか 
    """
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    
    # GPU情報の取得
    total_mem = torch.cuda.get_device_properties(device).total_memory
    target_mem = total_mem * target_mem_ratio
    
    # ベースライン（モデル重み等）のメモリ測定
    base_mem = torch.cuda.max_memory_allocated(device)
    
    # プローブ（調査用）実行
    probe_batch = 16 if n_qubits >= 16 else 128
    dtype_c = torch.complex64
    
    try:
        # メモリ測定用に一度流す
        torch.cuda.reset_peak_memory_stats(device)
        inp = _create_random_state(n_qubits, probe_batch, device, dtype_c)
        out = model(inp)
        out.sum().backward()
        
        peak_mem = torch.cuda.max_memory_allocated(device)
        
        # 1サンプルあたりのメモリ消費量 (傾き)
        mem_per_sample = (peak_mem - base_mem) / probe_batch
        
        # 固定オーバーヘッド（切片）
        fixed_overhead = base_mem
        
        # 最大バッチサイズの計算: (Target - Overhead) / PerSample
        if mem_per_sample <= 0: # まれに計算誤差で起きる場合のガード
             return 200 # fallback
             
        max_batch = int((target_mem - fixed_overhead) / mem_per_sample)
        
        # 安全策: バッチサイズが極端に大きくなりすぎる(CPUボトルネック)のを防ぐ
        max_batch = min(max_batch, 1_000_000)
        
        # 最低でも1
        return max(1, max_batch)
        
    except RuntimeError as e:
        if "out of memory" in str(e):
            print(f"Probe batch {probe_batch} failed. Using batch=1.")
            return 1
        else:
            raise e
    finally:
        # メモリ掃除
        del inp, out
        torch.cuda.empty_cache()

def run_throughput_benchmark(n_qubits, model_class, observable, flag_memory_save, device='cuda'):
    """最大バッチサイズでのスループットベンチマーク"""
    
    # モデルの準備
    torch.cuda.empty_cache()
    gc.collect()
    model = model_class(n_qubits, observable, flag_memory_save).to(device)
    
    # 最大バッチサイズの推定
    if n_qubits<=4:
        batch_size=1_000_000
    elif n_qubits>=23 and name=="PyTorch Native" and torch.cuda.get_device_name('cuda:0')=='NVIDIA GeForce RTX 5070':
        batch_size=1
    elif n_qubits>=22 and name=="PyTorch Native" and torch.cuda.get_device_name('cuda:0')=='NVIDIA GeForce RTX 5070':
        batch_size=3
    elif n_qubits>=21 and name=="PyTorch Native" and torch.cuda.get_device_name('cuda:0')=='NVIDIA GeForce RTX 5070':
        batch_size=7
    elif n_qubits>=26 and name=="Triton Fused":
        batch_size=1
    elif n_qubits>=25 and name=="Triton Fused":
        batch_size=3
    elif n_qubits>=24 and name=="Triton Fused":
        batch_size=6
    elif n_qubits>=23 and name=="Triton Fused":
        batch_size=12
    elif n_qubits>=27 and name=="Triton Fused(mem save)":
        batch_size=1
    elif n_qubits>=26 and name=="Triton Fused(mem save)":
        batch_size=2
    elif n_qubits>=25 and name=="Triton Fused(mem save)":
        batch_size=4
    elif n_qubits>=24 and name=="Triton Fused(mem save)":
        batch_size=8
    elif n_qubits>=23 and name=="Triton Fused(mem save)":
        batch_size=16
    else:
        batch_size = estimate_max_batch_size(n_qubits, model, device)
    
    # 入力データの準備
    dtype_c = torch.complex64
    initial_state = _create_random_state(n_qubits, batch_size, device, dtype_c)

    def func_to_run():
        output_state = model(initial_state)
        output_state.sum().backward()
    
    ms, min_ms, max_ms = triton.testing.do_bench(func_to_run, rep=1000, quantiles=[0.5, 0.2, 0.8])
    
    # 結果の計算
    throughput = batch_size / (ms / 1000.0) # samples / sec
    
    # 実際のメモリピークも念のため取得（推定が正しいか確認用）
    torch.cuda.reset_peak_memory_stats(device)
    func_to_run()
    peak_mem_mb = torch.cuda.max_memory_allocated(device) / 1e6
    
    return {
        "Batch Size": batch_size,
        "Throughput (samples/s)": throughput,
        "Latency (ms)": ms,
        "Peak Memory (MB)": peak_mem_mb
    }

# --- メインの実行部分 ---
implementations = {
    "PyTorch Native": PytorchNativeCircuit,
    "Triton Fused": TritonFusedCircuit,
    "Triton Fused(mem save)": TritonFusedCircuit,
}
n_qubits_list = [i for i in range(4,30+1)]
results_list = []

print("Running benchmarks (Forward + Backward)...")
for n_qubits in n_qubits_list:
    obs = "IXYZ"*(n_qubits//4)+"IXYZ"[:(n_qubits%4)]
    for name, model_cls in implementations.items():
        if n_qubits>=24 and name=="PyTorch Native" and torch.cuda.get_device_name('cuda:0')=='NVIDIA GeForce RTX 5070':
            continue
        if n_qubits>27 and torch.cuda.get_device_name('cuda:0')=='NVIDIA GeForce RTX 5070':
            continue
        flag_memory_save = True if name=="Triton Fused(mem save)" else False
        # result = run_full_step_benchmark(n_qubits, model_cls, obs, flag_memory_save)
        # result["n_qubits"] = n_qubits
        # result["Implementation"] = name
        # results_list.append(result)
        try:
            result = run_throughput_benchmark(n_qubits, model_cls, obs, flag_memory_save, device=device)
            result["n_qubits"] = n_qubits
            result["Implementation"] = name
            results_list.append(result)
            print(f"{n_qubits}qubits:  {name}: Batch={result['Batch Size']}, Throughput={result['Throughput (samples/s)']:.1f}/s")
        except RuntimeError as e:
            print(f"{n_qubits}qubits:  {name}: Failed (OOM or Error) - {e}")
            torch.cuda.empty_cache()

df = pd.DataFrame(results_list)
# df = df[["n_qubits", "Implementation", "Batch Size", "Throughput (samples/s)", "Latency (ms)", "Peak Memory (MB)"]]
# # df = df[["n_qubits", "Implementation", "Time (ms)", "Peak Memory (MB)"]]
# 
# print("\n--- Max Throughput Benchmark: PyTorch vs. Triton ---")
# # print("\n--- Full Step Benchmark: PyTorch vs. Triton ---")
# print(df.to_string(index=False))


# --- 倍率 (Speedup) の計算ロジック ---
def calc_speedup(group):
    # その n_qubits グループ内の PyTorch Native の行を探す
    baseline = group[group["Implementation"] == "PyTorch Native"]
    
    if not baseline.empty:
        # 基準値 (PyTorchのスループット) を取得
        base_val = baseline["Throughput (samples/s)"].values[0]
        # 全行を基準値で割る
        group["Speedup (x)"] = group["Throughput (samples/s)"] / base_val
    else:
        # PyTorch版がOOMなどで計測できていない場合は NaN にする
        group["Speedup (x)"] = float('nan')
    return group

# n_qubits ごとにグループ化して計算を適用
df = df.groupby("n_qubits", group_keys=False).apply(calc_speedup)

# --- 表示用の整形 ---
# カラムの順番を整える
display_cols = ["n_qubits", "Implementation", "Batch Size", "Throughput (samples/s)", "Speedup (x)", "Latency (ms)", "Peak Memory (MB)"]
df = df[display_cols]

print("\n--- Max Throughput Benchmark: PyTorch vs. Triton (with Speedup) ---")
# formattersを使って小数点以下の表示桁数を調整して見やすくする
print(df.to_string(index=False, formatters={
    "Throughput (samples/s)": "{:,.1f}".format, # カンマ区切り
    "Speedup (x)": "{:.2f}x".format,            # "27.50x" のように表示
    "Latency (ms)": "{:.1f}".format,
    "Peak Memory (MB)": "{:.0f}".format
}))
df.to_csv(f"benchmark_{current_device_name}_rxryrzcz_3block.csv", index=False)
