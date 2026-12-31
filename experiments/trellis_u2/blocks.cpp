// Independent CPU experiment. Dense 128-row runs with two bits per symbol.
// Only the minimum predecessor of a group needs to be recorded.
#include <immintrin.h>
#include <vector>
#include <algorithm>
#include <cstdint>
#include <cmath>

extern "C" __declspec(dllexport) int project(int bits, int K, float *w, const float *u, const float *scale,
                                            const float *lut, uint8_t *symbol) {
    if ((bits != 15 && bits != 16) || K < 1) return -1;
    const int S=1<<bits, Q=S/4;
    std::vector<float> p(S), d(S);
    std::vector<uint8_t> link(128*Q);
    int seam = 0;
    for (int c=0;c<K;c++) {
        for (int round=0;round<2;round++) {
            // Search the last 64 and first 64 rows. Second pass fixes the seam.
            for (int j=0;j<128;j++) {
                int r=round ? j : ((j+64)&127);
                const __m256 x=_mm256_set1_ps(w[r*K+c]), sc=_mm256_set1_ps(scale[c*128+r]);
                if (!j) {
                    for(int i=0;i<S;i+=8){
                        auto diff=_mm256_sub_ps(x,_mm256_mul_ps(sc,_mm256_loadu_ps(lut+i)));
                        _mm256_storeu_ps(p.data()+i,_mm256_mul_ps(diff,diff));
                    }
                    if(round) {
                        int start=(seam&(Q-1))*4;
                        std::fill(p.begin(),p.begin()+start,3e38f);
                        std::fill(p.begin()+start+4,p.end(),3e38f);
                    }
                    continue;
                }
                for(int q=0;q<Q;q+=8) {
                    auto a=_mm256_loadu_ps(&p[q]);
                    auto b=_mm256_loadu_ps(&p[q+Q]);
                    auto f=_mm256_loadu_ps(&p[q+2*Q]);
                    auto g=_mm256_loadu_ps(&p[q+3*Q]);
                    auto l=_mm256_min_ps(a,b), h=_mm256_min_ps(f,g);
                    auto best=_mm256_min_ps(l,h);
                    auto right=_mm256_cmp_ps(h,l,_CMP_LT_OQ);
                    auto odd=_mm256_blendv_ps(_mm256_cmp_ps(b,a,_CMP_LT_OQ),_mm256_cmp_ps(g,f,_CMP_LT_OQ),right);
                    auto ix=_mm256_or_si256(_mm256_and_si256(_mm256_castps_si256(right),_mm256_set1_epi32(2)),
                                             _mm256_and_si256(_mm256_castps_si256(odd),_mm256_set1_epi32(1)));
                    auto shorts=_mm_packs_epi32(_mm256_castsi256_si128(ix),_mm256_extracti128_si256(ix,1));
                    _mm_storel_epi64((__m128i*)(&link[j*Q+q]),_mm_packus_epi16(shorts,shorts));
                    for(int v=0;v<4;v++){
                        auto prev=_mm256_permutevar8x32_ps(best,_mm256_setr_epi32(2*v,2*v,2*v,2*v,2*v+1,2*v+1,2*v+1,2*v+1));
                        int i=4*q+8*v;
                        auto diff=_mm256_sub_ps(x,_mm256_mul_ps(sc,_mm256_loadu_ps(lut+i)));
                        _mm256_storeu_ps(&d[i],_mm256_add_ps(prev,_mm256_mul_ps(diff,diff)));
                    }
                }
                p.swap(d);
            }
            int state=round ? seam : int(std::min_element(p.begin(),p.end())-p.begin());
            if(!std::isfinite(p[state]) || p[state]>=2.9e38f) return -2;
            if(!round) {
                for(int j=127;j>=64;j--) state=state/4 + Q*link[j*Q+state/4];
                seam=state;
            } else {
                for(int j=127;j>=0;j--){
                    symbol[j*K+c]=uint8_t(state&3);
                    float value=lut[state]*scale[c*128+j], *row=w+j*K;
                    if(u) {
                        float delta=(row[c]-value)/u[c*K+c];
                        for(int k=c+1;k<K;k++) row[k]-=delta*u[c*K+k];
                    }
                    row[c]=value;
                    if(j) state=state/4 + Q*link[j*Q+state/4];
                }
                if(state/4 != (seam&(Q-1)))return -3;
            }
        }
    }
    return 0;
}
