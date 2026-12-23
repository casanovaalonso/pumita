// Windows HIP experiment. All host arrays are contiguous FP64.
// One reusable workspace per serial caller, bound to its current HIP device.
#include <hip/hip_runtime.h>
#include <hipsolver/hipsolver.h>
#include <new>

namespace {
struct Workspace {
    hipsolverHandle_t solver{};
    double *a{}, *b{}, *diag{}, *work{};
    int *info{};
    int capacity{}, lwork{};
    ~Workspace() {
        if (solver) (void)hipsolverDestroy(solver);
        for (auto ptr : {a, b, diag, work}) if (ptr) (void)hipFree(ptr);
        if (info) (void)hipFree(info);
    }
};

template<bool transpose>
__global__ void rotate(const double* src, double* dst, int n) {
    __shared__ double lane[64];
    unsigned j = threadIdx.x;
    unsigned row = blockIdx.x / (n/64), group = blockIdx.x % (n/64);
    unsigned col = j*(n/64) + group, i = col+1;
    double v = src[row*n + col];
    if (((i*2654435761u) ^ (i*i*2246822519u)) >> 31) v = -v;
    for (unsigned bit=1; bit<64; bit*=2) {
        lane[j] = v;
        __syncthreads();
        double partner = lane[j ^ bit];
        __syncthreads();
        v = j & bit ? partner-v : v+partner;
    }
    unsigned out = group*64+j;
    dst[transpose ? out*n+row : row*n+out] = v*0.125;
}

__global__ void diagonal(const double* a, double* values, int n) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i<n) values[i] = a[i*(n+1)];
}

__global__ void damp(double* a, double ridge, int n) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i<n) a[i*(n+1)] += ridge;
}

__global__ void lower_only(const double* a, double* out, int n) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i<n*n) out[i] = i%n <= i/n ? a[(i%n)*n+i/n] : 0.;
}
}
#define API extern "C" __declspec(dllexport)
#define HIP(expr) do { if ((expr) != hipSuccess) return -__LINE__; } while (0)
#define SOLVE(expr) do { if ((expr) != HIPSOLVER_STATUS_SUCCESS) return -__LINE__; } while (0)

API int create_gram(Workspace** out, int n) {
    if (!out || n<=0 || n%64 || n>4096) return -1;
    // Caller owns even a partially initialized object on error.
    *out = new (std::nothrow) Workspace{};
    if (!*out) return -2;
    auto& w = **out;
    w.capacity = n;
    SOLVE(hipsolverCreate(&w.solver));
    HIP(hipMalloc(&w.a, n*n*sizeof(double)));
    HIP(hipMalloc(&w.b, n*n*sizeof(double)));
    HIP(hipMalloc(&w.diag, n*sizeof(double)));
    HIP(hipMalloc(&w.info, sizeof(int)));
    SOLVE(hipsolverDpotrf_bufferSize(w.solver, HIPSOLVER_FILL_MODE_LOWER,
                                     n, w.a, n, &w.lwork));
    if (w.lwork) HIP(hipMalloc(&w.work, w.lwork*sizeof(double)));
    return 0;
}

API void destroy_gram(Workspace* w) { delete w; }

API int rotate_gram(Workspace* w, const double* gram, double* diag) {
    int n = w->capacity;
    HIP(hipMemcpy(w->a, gram, n*n*sizeof(double), hipMemcpyHostToDevice));
    rotate<true><<<n*n/64,64>>>(w->a, w->b, n);
    HIP(hipGetLastError());
    // The second pass is already in column-major order for hipSOLVER.
    rotate<false><<<n*n/64,64>>>(w->b, w->a, n);
    HIP(hipGetLastError());
    diagonal<<<n/64,64>>>(w->a,w->diag,n);
    HIP(hipGetLastError());
    HIP(hipMemcpy(diag,w->diag,n*sizeof(double),hipMemcpyDeviceToHost));
    return 0;
}

API int factor_gram(Workspace* w, double ridge, double* result) {
    int n = w->capacity;
    damp<<<n/64,64>>>(w->a,ridge,n);
    HIP(hipGetLastError());
    SOLVE(hipsolverDpotrf(w->solver,HIPSOLVER_FILL_MODE_LOWER,n,w->a,n,w->work,w->lwork,w->info));
    int status{};
    HIP(hipMemcpy(&status,w->info,sizeof(int),hipMemcpyDeviceToHost));
    if (status) return status;
    lower_only<<<n*n/256,256>>>(w->a,w->b,n);
    HIP(hipGetLastError());
    HIP(hipMemcpy(result,w->b,n*n*sizeof(double),hipMemcpyDeviceToHost));
    return 0;
}
