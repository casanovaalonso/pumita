#ifndef RTR2_GLSL
#define RTR2_GLSL

// Override the reader before including when the codes live in a separate buffer.
#ifndef RTR2_READ_CODE
#define RTR2_READ_CODE(segment, address) words[address]
#endif

uint rtr2RowWords(uint cols)
{
#ifdef RTR2P25
    return cols * 9u / 128u;
#else
    return cols / 16u;
#endif
}

uint rtr2RowIndex(uint segment, uint rowOffset, uint rowWords, uint cols, uint col)
{
#ifdef RTR2P25
    // From the low end of the row each four-symbol group has widths 3, 2, 2, 2.
    uint reverseCol = cols - 1u - col;
    uint bit = 2u * reverseCol + (reverseCol + 3u) / 4u;
#else
    uint bit = 2u * (cols - 1u - col);
#endif
    uint wordIndex = bit / 32u;
    uint shift = bit % 32u;
    uint address = rowOffset + wordIndex;
    uint state = RTR2_READ_CODE(segment, address) >> shift;
    if (shift > 20u && wordIndex + 1u < rowWords) {
        state |= RTR2_READ_CODE(segment, address + 1u) << (32u - shift);
    }
    return state & 4095u;
}

uint rtr2Index(uint codesOffset, uint cols, uint row, uint col)
{
    uint rowWords = rtr2RowWords(cols);
    return rtr2RowIndex(0u, codesOffset + row * rowWords, rowWords, cols, col);
}

float rtr2Half(uint offset, uint index)
{
    vec2 pair = unpackHalf2x16(words[offset + index / 2u]);
    return pair[index % 2u];
}

float rtr2Weight(uint scalesOffset, uint tableOffset, uint row, uint state)
{
    return rtr2Half(scalesOffset, row) * rtr2Half(tableOffset, state);
}

#endif
