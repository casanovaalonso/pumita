"""Optional FP32 inference recurrence for Ember on wave32 ROCm for Windows.

Run this file to check parity before enabling install() in the scorer.
Use --compile for a CPU-only HIPRTC build targeting the RX 9070 XT.
"""
import ctypes as c
from functools import lru_cache
from pathlib import Path
import sys

import torch


SOURCE = r"""
// Each wave carries eight independent columns of the recurrent matrix.
// Lane i owns keys i, i+32, i+64, i+96. Only dot products need exchange.
__device__ __forceinline__ float reduce32(float x) {
    #pragma unroll
    for (int delta = 16; delta; delta /= 2)
        x += __shfl_xor(x, delta, 32);
    return x;
}

extern "C" __global__ void ember_scan(
    const float* q, const float* k, const float* v, const float* g,
    const float* beta, const float* initial, float* out, float* last,
    int length, float scale) {
    const int bh = blockIdx.y;
    const int lane = threadIdx.x % 32;
    const int col = (blockIdx.x * 4 + threadIdx.x / 32) * 8;
    const int state = bh * 128 * 128 + lane * 128 + col;
    float s[4][8];
    #pragma unroll
    for (int j=0; j<4; ++j) {
        #pragma unroll
        for (int r=0; r<8; ++r)
            s[j][r] = initial ? initial[state + j*4096 + r] : 0.f;
    }
    for (int t=0; t<length; ++t) {
        int head = ((bh / 8) * length + t) * 8 + bh % 8;
        int row = head * 128;
        float b = beta[head];
        float key[4], query[4], pred[8] = {};
        #pragma unroll
        for (int j=0; j<4; ++j) {
            int idx = row + lane + 32*j;
            key[j] = k[idx];
            query[j] = q[idx] * scale;
            float decay = expf(g[idx]);
            #pragma unroll
            for (int r=0; r<8; ++r) {
                s[j][r] *= decay;
                pred[r] += s[j][r] * key[j];
            }
        }
        #pragma unroll
        for (int r=0; r<8; ++r) {
            float err = v[row + col + r] - reduce32(pred[r]);
            float read = 0.f;
            #pragma unroll
            for (int j=0; j<4; ++j) {
                s[j][r] += (b * key[j]) * err;
                read += query[j] * s[j][r];
            }
            read = reduce32(read);
            if (lane == 0) out[row + col + r] = read;
        }
    }
    if (last) {
        #pragma unroll
        for (int j=0; j<4; ++j) {
            #pragma unroll
            for (int r=0; r<8; ++r)
                last[state + j*4096 + r] = s[j][r];
        }
    }
}
"""

BIN = Path(torch.__file__).resolve().parents[1] / "_rocm_sdk_core/bin"


def _check(rc, name):
    if rc:
        raise RuntimeError(f"{name} returned HIP error {rc}")


def _compile(arch):
    rtc = c.CDLL(str(BIN / "hiprtc0702.dll"))
    prog = c.c_void_p()
    _check(rtc.hiprtcCreateProgram(c.byref(prog), SOURCE.encode(), b"ember.hip", 0, None, None),
           "hiprtcCreateProgram")
    try:
        options = (c.c_char_p * 2)(f"--offload-arch={arch}".encode(), b"-O3")
        n = c.c_size_t()
        if rtc.hiprtcCompileProgram(prog, len(options), options):
            rtc.hiprtcGetProgramLogSize(prog, c.byref(n))
            log = c.create_string_buffer(n.value)
            rtc.hiprtcGetProgramLog(prog, log)
            raise RuntimeError(log.value.decode(errors="replace"))
        _check(rtc.hiprtcGetCodeSize(prog, c.byref(n)), "hiprtcGetCodeSize")
        code = c.create_string_buffer(n.value)
        _check(rtc.hiprtcGetCode(prog, code), "hiprtcGetCode")
        return code
    finally:
        rtc.hiprtcDestroyProgram(c.byref(prog))


@lru_cache(maxsize=1)
def _kernel(device):
    props = torch.cuda.get_device_properties(device)
    if props.warp_size != 32:
        raise RuntimeError("Ember HIP requires wave32")
    code = _compile(props.gcnArchName.split(":")[0])
    hip = c.CDLL(str(BIN / "amdhip64_7.dll"))
    module, fn = c.c_void_p(), c.c_void_p()
    _check(hip.hipModuleLoadData(c.byref(module), code), "hipModuleLoadData")
    _check(hip.hipModuleGetFunction(c.byref(fn), module, b"ember_scan"), "hipModuleGetFunction")
    return hip, module, fn


def naive_recurrent_kda(q, k, v, g, beta, scale=None, initial_state=None, output_final_state=False):
    """Drop-in inference recurrence for the pinned Ember-2B configuration."""
    b, t, h, d = q.shape
    inputs = [q, k, v, g, beta]
    if initial_state is not None:
        inputs.append(initial_state)
    if (not q.is_cuda or (h, d) != (8, 128) or b < 1 or t < 1 or b*h > 65535
            or q.numel() >= 2**31 or beta.shape != (b, t, h)
            or any(x.shape != q.shape for x in (k, v, g))
            or (initial_state is not None and initial_state.shape != (b, h, d, d))
            or any(x.dtype != torch.float32 or x.device != q.device for x in inputs)
            or (torch.is_grad_enabled() and any(x.requires_grad for x in inputs))):
        raise ValueError("Expected Ember-2B FP32 inference tensors on one GPU")
    with torch.cuda.device(q.device):
        hip, _, fn = _kernel(q.device)
        tensors = [x.contiguous() for x in inputs]
        if initial_state is None:
            tensors.append(None)
        out = q.new_empty(q.shape)
        last = q.new_empty((b, h, d, d)) if output_final_state else None
        args = [c.c_void_p(x.data_ptr() if x is not None else 0) for x in (*tensors, out, last)]
        args.extend([c.c_int(t), c.c_float(d ** -0.5 if scale is None else scale)])
        params = (c.c_void_p * len(args))(*(c.addressof(a) for a in args))
        stream = c.c_void_p(torch.cuda.current_stream(q.device).cuda_stream)
        _check(hip.hipModuleLaunchKernel(fn, 4, b*h, 1, 128, 1, 1, 0, stream, params, None),
               "hipModuleLaunchKernel")
    return out, last


def install():
    """Call after ember_eval.checkpoint() has added the pinned source path."""
    from moe_llm.layers import kda
    kda.naive_recurrent_kda = naive_recurrent_kda


@torch.inference_mode()
def parity():
    from ember_eval import checkpoint
    checkpoint()
    from moe_llm.layers.kda import naive_recurrent_kda as reference, l2norm
    torch.manual_seed(29)
    for batch, length, carry in [(3, 1, True), (4, 137, False), (2, 513, True)]:
        def draw():
            return torch.randn(batch, 8, length, 128, device="cuda").transpose(1, 2)

        inputs = (l2norm(draw()), l2norm(draw()), draw(), -draw().exp() * .02,
                  torch.rand(batch, length, 8, device="cuda"))
        start = torch.randn(batch, 8, 128, 128, device="cuda") if carry else None
        ref = reference(*inputs, initial_state=start, output_final_state=True)
        got = naive_recurrent_kda(*inputs, initial_state=start, output_final_state=True)
        for expected, actual in zip(ref, got, strict=True):
            print(batch, length, tuple(actual.shape), "max_abs", (actual-expected).abs().max().item())
            torch.testing.assert_close(actual, expected, rtol=2e-5, atol=1e-5)
        if not carry:
            out, final = naive_recurrent_kda(*inputs)
            assert final is None
            torch.testing.assert_close(out, got[0])


if __name__ == "__main__":
    if sys.argv[1:] == ["--compile"]:
        print("gfx1201 bytes", len(_compile("gfx1201")))
    else:
        parity()
