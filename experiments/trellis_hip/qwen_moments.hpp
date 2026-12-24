#pragma once
#include <rocblas/rocblas.h>
#include <climits>

namespace qwen_moments {

__global__ void gather(const unsigned short* x, const U* row_ids, U width, float* a) {
    const size_t row = blockIdx.x;
    x += size_t(row_ids[row]) * width;
    a += row * width;
    for (U j = threadIdx.x; j < width; j += blockDim.x)
        a[j] = __uint_as_float(U(x[j]) << 16);
}

__global__ void hidden(const float* projected, U mid, float* out) {
    const size_t row = blockIdx.x;
    projected += row * (2 * mid);
    out += row * mid;
    for (U j = threadIdx.x; j < mid; j += blockDim.x) {
        const float v = projected[j];
        // qwen_layer.hidden clips only the exponent, never the numerator.
        const float clipped = v < -80.f ? -80.f : v > 80.f ? 80.f : v;
        out[j] = (v / (1.f + __builtin_expf(-clipped))) * projected[mid + j];
    }
}

__global__ void identity(float* out, U n) {
    const size_t row = blockIdx.x;
    for (U j = threadIdx.x; j < n; j += blockDim.x)
        out[row * n + j] = float(row == j);
}

inline void check(rocblas_status status, const char* op) {
    if (status != rocblas_status_success)
        throw std::runtime_error(std::string(op) + ": " + rocblas_status_to_string(status));
}

struct Handle {
    rocblas_handle p{};
    Handle() { check(rocblas_create_handle(&p), "rocblas_create_handle"); }
    ~Handle() { if (p) (void)rocblas_destroy_handle(p); }
    Handle(const Handle&) = delete;
    Handle& operator=(const Handle&) = delete;
};

} // namespace qwen_moments

// One serial producer per caller-owned stream. The caller validates token IDs
// and keeps the stream and buffers alive until all submitted work completes.
struct QwenMoments {
private:
    hipStream_t stream;
    const U width, mid, capacity;
    Buffer<float> rows, projected;
    qwen_moments::Handle blas;

    static U validate(hipStream_t stream, U width, U mid, U max_tokens) {
        if (!stream || !width || !mid || width > INT_MAX || mid > INT_MAX / 2 ||
            max_tokens > INT_MAX)
            throw std::invalid_argument("Invalid Qwen moment stream or geometry");
        return max_tokens;
    }

    void moment(U n, U count, float* out) {
        // Row-major [count,n] is column-major A = [n,count]. The resulting
        // A A^T is symmetric, so the caller can read it in row-major order.
        const float one = 1.f, zero = 0.f;
        qwen_moments::check(rocblas_sgemm(blas.p, rocblas_operation_none,
            rocblas_operation_transpose, n, n, count, &one, rows.p, n,
            rows.p, n, &zero, out, n), "rocblas_sgemm(moment)");
    }

public:
    QwenMoments(hipStream_t stream, U width, U mid, U max_tokens)
        : stream(stream), width(width), mid(mid),
          capacity(validate(stream, width, mid, max_tokens)),
          rows(size_t(capacity) * (width > mid ? width : mid)),
          projected(size_t(capacity) * (2 * mid)) {
        using qwen_moments::check;
        check(rocblas_set_stream(blas.p, stream), "rocblas_set_stream");
        check(rocblas_set_pointer_mode(blas.p, rocblas_pointer_mode_host), "rocblas_set_pointer_mode");
        check(rocblas_set_math_mode(blas.p, rocblas_default_math), "rocblas_set_math_mode");
        check(rocblas_set_atomics_mode(blas.p, rocblas_atomics_not_allowed), "rocblas_set_atomics_mode");
    }

    void submit(const unsigned short* x, const U* row_ids, U count, const float* gu,
                float* gram, float* down_gram) {
        if (count > capacity || !gram || !down_gram || (count && (!x || !row_ids || !gu)))
            throw std::invalid_argument("Invalid Qwen moment buffers or count");
        if (!count) {
            qwen_moments::identity<<<width, 256, 0, stream>>>(gram, width);
            HIP_CHECK(hipGetLastError());
            qwen_moments::identity<<<mid, 256, 0, stream>>>(down_gram, mid);
            HIP_CHECK(hipGetLastError());
            return;
        }

        qwen_moments::gather<<<count, 256, 0, stream>>>(x, row_ids, width, rows.p);
        HIP_CHECK(hipGetLastError());
        moment(width, count, gram);

        // Column-major (G|U)^T A yields one contiguous gate/up pair per token.
        const float one = 1.f, zero = 0.f;
        qwen_moments::check(rocblas_sgemm(blas.p, rocblas_operation_transpose,
            rocblas_operation_none, 2 * mid, count, width, &one, gu, width,
            rows.p, width, &zero, projected.p, 2 * mid), "rocblas_sgemm(gate/up)");

        // Both readers of the gathered rows precede this overwrite on stream.
        qwen_moments::hidden<<<count, 256, 0, stream>>>(projected.p, mid, rows.p);
        HIP_CHECK(hipGetLastError());
        moment(mid, count, down_gram);
    }
};
