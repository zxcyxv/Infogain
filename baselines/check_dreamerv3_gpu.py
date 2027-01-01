"""DreamerV3용 venv의 JAX가 이 GPU에서 실제로 계산하는지 확인한다 (몇 초, GPU 메모리 1 GB 미만):

    /workspace/venvs/dreamerv3/bin/python /workspace/Infogain/baselines/check_dreamerv3_gpu.py

import jax 만으로는 알 수 없다 (RTX 5090 = Blackwell, compute capability 12.0: 옛 ptxas/라이브러리는 설치는 되고 첫 GPU 연산에서
죽는다). 같은 입력을 GPU와 CPU에서 계산해 값을 대조한다: float32 행렬곱, bfloat16 (DreamerV3의 compute_dtype) 선형층 + scan
+ 기울기, 난수 표본. XLA 플래그는 학습 실행 (dreamerv3_tmaze.py)과 같게 둔다. 메모리는 미리 잡지 않고 상한 12%로 돈다
(다른 작업이 GPU를 쓰는 중에도 돌릴 수 있게). 환경변수를 이미 줬으면 그 값을 쓴다.
"""
import os
import subprocess

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.12")
os.environ.setdefault("XLA_FLAGS", "--xla_gpu_autotune_level=1 --xla_gpu_deterministic_ops=true "
                                   + os.environ.get("DREAMERV3_EXTRA_XLA_FLAGS", "--xla_gpu_enable_triton_gemm=false"))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import jaxlib  # noqa: E402
import numpy as np  # noqa: E402

f32, bf16 = jnp.float32, jnp.bfloat16


def model(w, x, key):
    """bfloat16 선형층 + GRU 비슷한 scan + 범주형 표본 (DreamerV3 학습 함수에 나오는 연산 종류)."""
    h = jax.nn.silu(jnp.einsum("bti,io->bto", x, w["in"]))

    def cell(c, u):
        z = jnp.concatenate([c, u], -1) @ w["gru"]
        reset, cand, update = jnp.split(z, 3, -1)
        cand = jnp.tanh(jax.nn.sigmoid(reset) * cand)
        update = jax.nn.sigmoid(update - 1)
        c = update * cand + (1 - update) * c
        return c, c

    _, hs = jax.lax.scan(cell, jnp.zeros_like(h[:, 0]), h.swapaxes(0, 1))
    logits = (hs @ w["out"]).astype(f32)
    sample = jax.random.categorical(key, logits)
    logp = jax.nn.log_softmax(logits)
    return -jnp.take_along_axis(logp, sample[..., None], -1).mean(), (logits, sample)


def main():
    gpu, cpu = jax.devices()[0], jax.devices("cpu")[0]
    print(f"jax {jax.__version__}, jaxlib {jaxlib.__version__}, XLA_FLAGS={os.environ['XLA_FLAGS']}")
    print(f"default device: {gpu} (platform {gpu.platform}, {getattr(gpu, 'device_kind', '?')}); reference: {cpu}")
    assert gpu.platform == "gpu", "JAX did not pick a GPU backend"
    rng = np.random.default_rng(0)
    matmul = jax.jit(lambda m: m @ m.T)
    # 작은 정수 행렬: 어떤 부동소수 형식에서도 정확하므로 GPU 결과가 numpy와 비트까지 같아야 한다
    i = rng.integers(-8, 9, size=(1024, 1024)).astype(np.float32)
    y = matmul(jax.device_put(i, gpu))
    y.block_until_ready()
    exact = bool(np.array_equal(np.asarray(y), i @ i.T))
    print(f"float32 matmul 1024x1024 (small integers) on {y.devices()}: equal to numpy exactly: {exact}")
    assert y.devices() == {gpu} and exact
    # 정규분포 행렬: jax 0.4.33은 Ampere 이후 GPU에서 float32 행렬곱을 기본으로 TF32 정밀도 (입력 가수 약 11비트)로 한다.
    # 그래서 오차가 1e-7이 아니라 1e-4 수준이다 (jax.default_matmul_precision('float32')이면 1e-7). 기본값을 그대로 둔다.
    a = rng.normal(size=(1024, 1024)).astype(np.float32)
    ref = a.astype(np.float64) @ a.astype(np.float64).T
    rel = lambda v: float(np.abs(np.asarray(v) - ref).max() / np.abs(ref).max())
    err = rel(matmul(jax.device_put(a, gpu)))
    with jax.default_matmul_precision("float32"):
        err_full = rel(jax.jit(lambda m: jnp.matmul(m, m.T))(jax.device_put(a, gpu)))
    print(f"float32 matmul 1024x1024 (normal): max rel err vs float64 reference {err:.2e} with the default matmul precision "
          f"(TF32), {err_full:.2e} with jax.default_matmul_precision('float32')")
    assert err < 1e-3 and err_full < 1e-5

    w = {"in": rng.normal(size=(96, 256)) * 0.1, "gru": rng.normal(size=(512, 768)) * 0.05, "out": rng.normal(size=(256, 8)) * 0.1}
    w = {k: jnp.asarray(v, f32).astype(bf16) for k, v in w.items()}
    x = jnp.asarray(rng.normal(size=(16, 64, 96)), f32).astype(bf16)
    key = jax.random.PRNGKey(0)
    fn = jax.jit(jax.value_and_grad(model, has_aux=True))
    out = {}
    for name, dev in (("gpu", gpu), ("cpu", cpu)):
        (loss, (logits, sample)), grad = fn(jax.device_put(w, dev), jax.device_put(x, dev), jax.device_put(key, dev))
        assert loss.devices() == {dev}
        out[name] = (float(loss), np.asarray(logits), np.asarray(sample),
                     {k: np.asarray(v.astype(f32)) for k, v in grad.items()})
    (lg, logit_g, samp_g, grad_g), (lc, logit_c, samp_c, grad_c) = out["gpu"], out["cpu"]
    dlogit = float(np.abs(logit_g - logit_c).max())
    dgrad = max(float(np.abs(grad_g[k] - grad_c[k]).max() / (np.abs(grad_c[k]).max() + 1e-12)) for k in grad_c)
    agree = float((samp_g == samp_c).mean())
    print(f"bfloat16 linear+scan+categorical, value_and_grad: loss gpu {lg:.5f} cpu {lc:.5f}, max |logit diff| {dlogit:.3e} "
          f"(logit scale {np.abs(logit_c).max():.2f}), max rel grad diff {dgrad:.3e}, samples equal {agree:.4f}")
    assert np.isfinite(lg) and abs(lg - lc) < 0.02 and dlogit < 0.1 and dgrad < 0.1 and agree > 0.97
    apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout
    mine = [line for line in apps.splitlines() if line.split(",")[0].strip() == str(os.getpid())]
    print("GPU memory of this process:", mine[0].split(",")[1].strip() if mine else "not listed by nvidia-smi")
    print("ok")


if __name__ == "__main__":
    main()
