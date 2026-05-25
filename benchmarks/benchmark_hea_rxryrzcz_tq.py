import torch
import triton
import pandas as pd

import gc
import os
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'

import torchquantum as tq
from torchquantum.measurement import expval_joint_analytical
print(f"PyTorch version: {torch.__version__}")
print(f"TorchQuantum version: {tq.__version__}")


n_gpu = torch.cuda.device_count()
print(n_gpu)
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print([torch.cuda.get_device_name('cuda:'+str(i)) for i in range(n_gpu)])
current_device_name = torch.cuda.get_device_name('cuda:0')

dtype = 'float32'
# flag_memory_save = False
expected_dtype = torch.float64 if dtype=='float64' else torch.float32


class TorchQuantumCircuit(torch.nn.Module):
    def __init__(self, n_qubits):
        super().__init__()
        # self.theta = torch.nn.Parameter(torch.randn(3*n_qubits))

    def forward(self, theta, obs, batch_size, initial_state=None):
        qdev = tq.QuantumDevice(n_wires=n_qubits, bsz = batch_size, device=device, record_op=False)
        if initial_state is not None:
            qdev.state = initial_state
        for i in range(n_qubits):
            tq.functional.rx(qdev, wires=i, params=theta[i])
        for i in range(n_qubits):
            tq.functional.ry(qdev, wires=i, params=theta[i+n_qubits])
        for i in range(n_qubits):
            tq.functional.rz(qdev, wires=i, params=theta[i+2*n_qubits])
        for i in range(n_qubits):
            qdev.cz(wires=[i,(i+1)%n_qubits])
        exp_val = torch.stack([expval_joint_analytical(qdev, obs)], dim=1)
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


def run_full_step_benchmark(n_qubits, model_class, observable, flag_memory_save, device='cuda'):
    """単一モデルの forward + backward のベンチマークを実行"""
    model = model_class(n_qubits, observable, flag_memory_save).to(device)
    
    batch_size = 200
    state_vec_dim = 2**n_qubits
    dtype = torch.complex64

    initial_state = _create_random_state(n_qubits, batch_size, device, dtype) # torch.randn(batch_size, state_vec_dim, dtype=dtype, device=device)

    # 実行する関数 (forward + backward)
    def func_to_run():
        # forward
        output_state = model(initial_state)
        output_state.sum().backward()
    
    # 時間測定
    quantiles = [0.5, 0.2, 0.8]
    ms, min_ms, max_ms = triton.testing.do_bench(func_to_run, quantiles=quantiles, rep=1000)

    # メモリ測定
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    func_to_run()
    torch.cuda.synchronize(device)
    peak_mem_mb = torch.cuda.max_memory_allocated(device) / 1e6
    
    return {"Time (ms)": ms, "Peak Memory (MB)": peak_mem_mb}


def estimate_max_batch_size(n_qubits, device, obs, target_mem_ratio=0.6):
    """
    メモリ消費量をプロファイリングして、安全な最大バッチサイズを推定する。
    target_mem_ratio: GPU全メモリの何割まで使うか 
    """
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    
    # GPU情報の取得
    total_mem = torch.cuda.get_device_properties(device).total_memory
    target_mem = total_mem * target_mem_ratio
    
    model = TorchQuantumCircuit(n_qubits).to(device)
    theta = torch.nn.Parameter(torch.randn(3*n_qubits, device=device))
    # ベースライン（モデル重み等）のメモリ測定
    base_mem = torch.cuda.max_memory_allocated(device)
    
    # プローブ（調査用）実行
    probe_batch = 1 if n_qubits >= 15 else 128
    dtype_c = torch.complex64
    
    try:
        # メモリ測定用に一度流す
        torch.cuda.reset_peak_memory_stats(device)
        inp = _create_random_state(n_qubits, probe_batch, device, dtype_c)
        out = model(theta, obs, probe_batch, initial_state=inp)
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
        max_batch = min(max_batch, 1000000)
        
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

def run_throughput_benchmark(n_qubits, observable, device='cuda'):
    """最大バッチサイズでのスループットベンチマーク"""
    
    # モデルの準備
    torch.cuda.empty_cache()
    # 最大バッチサイズの推定
    if n_qubits<=4:
        batch_size=1000000
    else:
        batch_size = estimate_max_batch_size(n_qubits, device, observable)
    
    # 入力データの準備
    dtype_c = torch.complex64
    initial_state = _create_random_state(n_qubits, batch_size, device, dtype_c)
    model = TorchQuantumCircuit(n_qubits)
    theta = torch.nn.Parameter(torch.randn(3*n_qubits))

    def func_to_run():
        output_state = model(theta, observable, batch_size, initial_state)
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


n_qubits_list = [i for i in range(4,15+1)]
results_list = []

print("Running benchmarks (Forward + Backward)...")
for n_qubits in n_qubits_list:
    obs = "IXYZ"*(n_qubits//4)+"IXYZ"[:(n_qubits%4)]
    result = run_throughput_benchmark(n_qubits, obs, device=device)
    result["n_qubits"] = n_qubits
    result["Implementation"] = "TorchQuantum"
    results_list.append(result)
    print(f"{n_qubits}qubits: Batch={result['Batch Size']}, Throughput={result['Throughput (samples/s)']:.1f}/s")


df = pd.DataFrame(results_list)
display_cols = ["n_qubits", "Implementation", "Batch Size", "Throughput (samples/s)", "Latency (ms)", "Peak Memory (MB)"]
df = df[display_cols]

print(df.to_string(index=False, formatters={
    "Throughput (samples/s)": "{:,.1f}".format, # カンマ区切り
    "Latency (ms)": "{:.1f}".format,
    "Peak Memory (MB)": "{:.0f}".format
}))
df.to_csv(f"benchmark_{current_device_name}_rxryrzcz_tq.csv", index=False)
