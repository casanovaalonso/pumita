// Dump the normalized FFN inputs at the actual router in the local llama.cpp fork.
#include "llama.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

struct Capture {
    std::string dir;
    size_t counts[40] = {};
    bool active = false;
};

static bool callback(ggml_tensor * t, bool ask, void * data) {
    auto & cap = *static_cast<Capture *>(data);
    int layer = -1;
    if (!cap.active || sscanf(t->name,"ffn_moe_logits-%d",&layer)!=1 ||
        !(layer==3 || layer==18 || layer==33)) return false;
    if (ask) return true;
    auto x = t->src[1];
    if (!x || x->ne[0]!=2048 || x->type!=GGML_TYPE_F32 || !ggml_is_contiguous(x)) {
        fprintf(stderr,"unexpected router input %s\n",t->name);
        std::abort();
    }
    std::vector<float> v(ggml_nelements(x));
    ggml_backend_tensor_get(x,v.data(),0,ggml_nbytes(x));
    std::ofstream out(cap.dir+"/"+std::to_string(layer)+".f32",std::ios::binary|std::ios::app);
    out.write(reinterpret_cast<char *>(v.data()),ggml_nbytes(x));
    if (!out) std::abort();
    cap.counts[layer]+=ggml_nrows(x);
    return true;
}

int main(int argc,char **argv) {
    if (argc!=4) return 1;
    llama_backend_init();
    ggml_backend_load_all();
    ggml_backend_dev_t devices[]={ggml_backend_dev_by_name("Vulkan0"),nullptr};
    if (!devices[0]) return 2;
    auto mp=llama_model_default_params();
    mp.devices=devices;
    mp.n_gpu_layers=-1;
    mp.load_mode=LLAMA_LOAD_MODE_MMAP;
    llama_model_tensor_buft_override overrides[]={{"\\.ffn_(up|down|gate|gate_up)_(ch|)exps",ggml_backend_cpu_buffer_type()},{nullptr,nullptr}};
    mp.tensor_buft_overrides=overrides;
    auto model=llama_model_load_from_file(argv[1],mp);
    if (!model) return 3;
    auto cp=llama_context_default_params();
    Capture cap{argv[2]};
    cp.n_ctx=512;
    cp.n_batch=cp.n_ubatch=256;
    cp.n_threads=cp.n_threads_batch=6;
    cp.moe_cache_size=2048ull<<20;
    cp.moe_cache_cpu_share=0;
    cp.cb_eval=callback;
    cp.cb_eval_user_data=&cap;
    auto ctx=llama_init_from_model(model,cp);
    if (!ctx) return 4;
    int count=std::stoi(argv[3]);
    for (int i=0;i<count;++i) {
        std::ifstream file(cap.dir+"/"+std::to_string(i)+".txt",std::ios::binary);
        std::string text((std::istreambuf_iterator<char>(file)),{});
        std::vector<llama_token> ids(text.size()+32);
        int n=llama_tokenize(llama_model_get_vocab(model),text.data(),text.size(),ids.data(),ids.size(),false,false);
        if(n<256) { fprintf(stderr,"too short %d: %d\n",i,n); return 5; }
        llama_memory_clear(llama_get_memory(ctx),true);
        cap.active=true;
        if(llama_decode(ctx,llama_batch_get_one(ids.data(),256))) return 6;
        llama_synchronize(ctx);
        cap.active=false;
        fprintf(stderr,"capture %d: %zu %zu %zu\n",i,cap.counts[3],cap.counts[18],cap.counts[33]);
        for (int l:{3,18,33}) if(cap.counts[l]!=256ull*(i+1)) return 7;
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
