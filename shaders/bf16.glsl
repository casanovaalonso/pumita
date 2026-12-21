#ifndef BF16_GLSL
#define BF16_GLSL

float roundBf16(float value)
{
    if (isnan(value) || isinf(value)) {
        return value;
    }
    uint bits = floatBitsToUint(value);
    uint tie = (bits >> 16u) & 1u;
    return uintBitsToFloat((bits + 0x7fffu + tie) & 0xffff0000u);
}

#endif
