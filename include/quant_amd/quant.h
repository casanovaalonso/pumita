#ifndef QUANT_AMD_QUANT_H
#define QUANT_AMD_QUANT_H
#include <stdint.h>
#if defined(_WIN32) && defined(quant_amd_EXPORTS)
#define QA_API __declspec(dllexport)
#elif defined(_WIN32)
#define QA_API __declspec(dllimport)
#else
#define QA_API
#endif
#ifdef __cplusplus
extern "C" {
#endif

#define QA_VERSION 1u
typedef int32_t qa_status;
enum {
    QA_OK = 0, QA_INVALID = 1, QA_ABI = 2, QA_SIZE = 3, QA_LIMIT = 4,
    QA_NONFINITE = 5, QA_MEMORY = 6, QA_INTERNAL = 7
};
enum { QA_DECODE = 1, QA_H64 = 2, QA_PACK = 3, QA_INVERSE = 4 };
typedef struct qa_context qa_context;
typedef struct qa_config {
    uint32_t size, version;
    const float* table;  /* Copied at creation, 4096 finite entries. */
    uint64_t table_count, max_bytes; /* Per job, input + output. */
} qa_config;

typedef struct qa_codes {
    uint16_t scale_bits;
    uint8_t symbols[64];
} qa_codes;
typedef struct qa_decoded {
    uint16_t states[64], scale_bits, padding;
    float values[64];
} qa_decoded;
typedef struct qa_job {
    uint32_t size, version, operation, reserved;
    uint64_t rows, cols;
    const void* input;
    uint64_t input_bytes;
    void* output;
    uint64_t output_bytes;
} qa_job;

/* Synchronous. Disjoint caller buffers, exact sizes, cols divisible by 64.
   See docs/format-trellis2.md for layouts. Discard output on failure. */
QA_API qa_status qa_create(const qa_config* config, qa_context** out);
QA_API qa_status qa_quantize(qa_context* context, const qa_job* job);
QA_API void qa_destroy(qa_context* context);
#ifdef __cplusplus
}
#endif
#endif
