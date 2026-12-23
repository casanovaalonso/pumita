// CPU decoder for repeated layer-only scoring. Cross-checked against the
// independent NumPy ABI reference. No FP contraction or fast math.
#include <cstdint>
#include <immintrin.h>

template<bool circular>
static int decode(const uint8_t* src, const float* table, unsigned rows, unsigned width, float* dst) {
    if (!src || !table || !dst || !width || width % 64) return -1;
    const unsigned stride = width/64;
    for (unsigned r=0; r<rows; ++r) {
        for (unsigned b=0; b<stride; ++b, src+=18) {
            unsigned bits=src[0]+256u*src[1];
            if (!bits || bits>=0x7c00) return -1;
            const float scale=_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits)));
            alignas(32) double tmp[64];
            unsigned state=0;
            if constexpr (circular) {
                for (unsigned i=59; i<64; ++i)
                    state=(state<<2)|((src[2+i/4]>>(2*(i%4)))&3);
            }
            for (unsigned i=0; i<64; ++i) {
                unsigned c=(src[2+i/4]>>(2*(i%4)))&3;
                state=((state<<2)|c)&4095;
                tmp[i]=scale*table[state];
            }
            for (unsigned step=1; step<64; step*=2) {
                for (unsigned i=0; i<64; i+=2*step) {
                    for (unsigned j=i; j<i+step; ++j) {
                        const double x=tmp[j], y=tmp[j+step];
                        tmp[j]=x+y;
                        tmp[j+step]=x-y;
                    }
                }
            }
            for (unsigned j=0; j<64; ++j) {
                const unsigned k=j*stride+b+1;
                const bool neg=((k*2654435761u)^(k*k*2246822519u))>>31;
                dst[k-1]=float(tmp[j]*(neg ? -0.125 : 0.125));
            }
        }
        dst+=width;
    }
    return 0;
}

extern "C" __declspec(dllexport)
int decode_bank(const uint8_t* src, const float* table, unsigned rows, unsigned width, float* dst) {
    return decode<false>(src,table,rows,width,dst);
}

extern "C" __declspec(dllexport)
int decode_circular_bank(const uint8_t* src, const float* table, unsigned rows, unsigned width, float* dst) {
    return decode<true>(src,table,rows,width,dst);
}
