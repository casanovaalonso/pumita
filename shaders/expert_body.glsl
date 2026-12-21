layout(local_size_x=128) in;
layout(std430,binding=0) buffer Arena {uint w[];};
layout(push_constant) uniform Args {
    uint base,src,dst,second,recordWords,codeWords,quarterBits,tableOffset;
} p;
shared float partial[128];
const float fp4[8]=float[](0.,0.5,1.,1.5,2.,3.,4.,6.);
float nibble(uint x){
    return (x & 8u)!=0 ? -fp4[x&7u] : fp4[x&7u];
}
void main(){
    uint row=gl_WorkGroupID.x, slot=gl_WorkGroupID.y, i=gl_LocalInvocationID.x;
    bool second=p.second!=0;
    uint cols=second?4096u:768u;
    uint inputOff=p.src+(second?slot*cols:0u);
    #ifdef RESIDENT
    uint expert=w[p.tableOffset+slot];
    uint base=p.base+min(expert,511u)*p.recordWords;
#else
    uint base=p.base+slot*p.recordWords;
#endif
    float s=0.;
    if (p.quarterBits==0){
        // MXFP4. Per 32 weights there are 16 bytes of nibbles and one E8M0 byte.
        base+=second?1671168u/4u:0u;
        uint scales=base+1572864u/4u;
        for(uint col=i*8;col<cols;col+=1024) {
            uint idx=row*cols+col;
            uint packed=w[base+idx/8];
            uint sc=(w[scales+idx/128]>>((idx/32%4)*8))&255u;
            float scale=uintBitsToFloat(sc==0?0x00400000u:(sc==255?0x7fc00000u:sc<<23));
            float part=0.;
            for(uint j=0;j<8;++j){
                part+=nibble(packed>>(4*j))*uintBitsToFloat(w[inputOff+col+j]);
            }
            s+=part*scale;
        }
    }else{
        base+=second?p.codeWords+2048u:0u;
        uint rowWords=cols*p.quarterBits/128;
        uint start=base+row*rowWords;
        for(uint col=i;col<cols;col+=128){
            // Chronological widths 2222, 2223, 2323, 2333 or 3333.
            uint end=col+1;
            uint bit=rowWords*32-(end*p.quarterBits)/4;
            uint pos=bit/32, shift=bit%32;
            uint state=w[start+pos]>>shift;
            if(shift>20 && pos+1<rowWords) state|=w[start+pos+1]<<(32-shift);
            state&=4095;
            s+=unpackHalf2x16(w[p.tableOffset+state/2])[state%2]*uintBitsToFloat(w[inputOff+col]);
        }
    }
    partial[i]=s;
    barrier();
    for(uint j=64;j>0;j>>=1){
        if(i<j) partial[i]+=partial[i+j];
        barrier();
    }
    if(i==0){
        float v=partial[0];
        if(p.quarterBits!=0) v*=unpackHalf2x16(w[base+p.codeWords+row/2])[row%2];
        w[p.dst+slot*(second?768:4096)+row]=floatBitsToUint(v);
    }
}
