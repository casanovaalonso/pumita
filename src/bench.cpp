#define NOMINMAX
#include "bench_vk.hpp"
#include "cache.hpp"
#include "moe.hpp"
#include <chrono>
#include <iostream>
#include <optional>
#include <charconv>
#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#endif

namespace moe::bench {
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point start) {
    return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
}
Size peakRam() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS counters{};
    if (!GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof counters))
        throw std::runtime_error("GetProcessMemoryInfo failed");
    return counters.PeakWorkingSetSize;
#else
    return 0;
#endif
}
struct Case {
    std::string mode;
    uint32_t hits = 10;
    bool overlap = false;
    double target = 0;
    uint32_t wg = 128, sub = 0;
};
struct Sample {
    Size bytes = 0, hostCopyBytes = 0;
    double wall = 0, cpu = 0, pack = 0, router = 0, down = 0, shared = 0, delay = 0,
           rotate = 0, gemv = 0, act = 0, mix = 0, dma = 0;
};

struct Runner : Engine {
    using Engine::Engine;
    // Non-owning. The immutable mapped bank outlives both queue configurations.
    const Allocation* direct = nullptr;
    Cache cache;
    uint64_t completed = 0;
    ExpertIds current{};
    uint32_t loops = 0;
    Case config;
    void rotate(Cmd& cmd, const Rotation& r, uint32_t src, uint32_t batch) {
        for (auto step : {0u,1u})
            dispatch(cmd,"rotate",(r.m*r.n+63)/64,batch,{src,r.tmp,r.dst,r.a,r.b,r.signs,r.m,r.n,step});
    }
    void mark(Cmd& cmd, uint32_t index) {
        cmd.writeTimestamp(Stage::eBottomOfPipe, *q.times, index);
    }
    void setInput(const BlockResult& ref) {
        memcpy(host.ptr+shortcut*4,ref.shortcut.data(),dim*4);
        memcpy(host.ptr+sharedInput*4,ref.sharedInput.data(),dim*4);
        transfer(true,dim*8);
    }
    void prepare(const Case& c, const BlockResult& ref, uint32_t delayLoops) {
        config = c;
        loops = delayLoops;
        setInput(ref);
        auto& a = q.begin(0);
        a.resetQueryPool(*q.times,0,13);
        barrier(a,Stage::eTransfer,Stage::eComputeShader,Access::eTransferWrite,Access::eShaderRead);
        mark(a,0);
        dispatch(a,"dense",candidates,1,{gate,shortcut,logits,dim,0});
        dispatch(a,"router",1,1,{logits,bias,ids,ids+10,ids+20});
        mark(a,1);
        if (c.mode=="real") {
            barrier(a,Stage::eComputeShader,Stage::eTransfer,Access::eShaderWrite,Access::eTransferRead);
            a.copyBuffer(*work.buffer,*host.buffer,vk::BufferCopy(ids*4,0,sizeof(ExpertIds)));
            barrier(a,Stage::eTransfer,Stage::eHost,Access::eTransferWrite,Access::eHostRead);
        }
        a.end();
        auto& b = q.begin(1);
        mark(b,2);
        dispatch(b,"dense",latentSize,1,{down,shortcut,z,dim,0});
        mark(b,3);
        rotate(b,pass.first,z,1);
        mark(b,4);
        rotate(b,lmFirst,sharedInput,1);
        dispatch(b,"gemv",hidden,1,{lm1,lmTable,lmFirst.dst,sharedW1,2,0});
        dispatch(b,"activate",hidden/64,1,{sharedW1,sharedAct,hidden,0});
        rotate(b,lmSecond,sharedAct,1);
        dispatch(b,"gemv",dim,1,{lm2,lmTable,lmSecond.dst,shared,3,0});
        mark(b,5);
        if (loops) dispatch(b,"delay",256,1,{scratch,loops});
        mark(b,6);
        b.end();
        tail({});
    }
    void tail(const ExpertIds& slots) {
        current = slots;
        auto& cmd = q.begin(2);
        auto gemv = [&](uint32_t src, uint32_t dst, uint32_t second) {
            Words pc{table,src,dst,second,resident,ids};
            pc.insert(pc.end(),slots.begin(),slots.end());
            auto name = layer.shaderPrefix+std::to_string(config.wg)+"_"+std::to_string(config.sub);
            dispatch(cmd,name,second ? latentSize : hidden, experts,pc);
        };
        mark(cmd,7);
        gemv(pass.first.dst,pass.w1,0);
        mark(cmd,8);
        dispatch(cmd,"activate",experts*hidden/64,1,{pass.w1,pass.act,experts*hidden,0});
        mark(cmd,9);
        rotate(cmd,pass.second,pass.act,experts);
        mark(cmd,10);
        gemv(pass.second.dst,pass.w2,1);
        mark(cmd,11);
        dispatch(cmd,"combine",latentSize/128,1,{0,pass.w2,ids+10,mix,0});
        dispatch(cmd,"combine",1,1,{1,mix,norm,normed,0});
        dispatch(cmd,"dense",dim,1,{up,normed,routed,latentSize,0});
        dispatch(cmd,"combine",dim/128,1,{2,routed,shared,sum,0});
        mark(cmd,12);
        cmd.end();
    }
    void stage(const CachePlan& plan, const ExpertIds& batch, const Words& ram, uint64_t signal, Sample& s) {
        const Size base = (signal%3)*experts*record;
        std::vector<vk::BufferCopy> regions;
        regions.reserve(experts);
        auto start = Clock::now();
        for (auto i : plan.misses) {
            Size source = Size(batch[i])*record;
            if (!direct) {
                source = base+s.bytes;
                memcpy(ring->ptr+source,ram.data()+batch[i]*recordWords,record);
                s.hostCopyBytes += record;
            }
            regions.emplace_back(source,plan.slots[i]*record,record);
            s.bytes += record;
        }
        s.pack = elapsed(start);
        auto& cmd = dma.begin(0);
        cmd.writeTimestamp(Stage::eTopOfPipe,*dma.times,0);
        cmd.copyBuffer(direct ? *direct->buffer : *ring->buffer,*bank.buffer,regions);
        cmd.writeTimestamp(Stage::eBottomOfPipe,*dma.times,1);
        cmd.end();
        // Also establish the device-side dependency across submissions. This
        // orders overwrites after all reads and writes to the previous slots.
        dma.submit(0,signal,*copied,completed ? *done : vk::Semaphore{},completed);
    }

    Sample token(const BlockResult& ref, const Words& ram, uint32_t expectedHits, bool force) {
        Sample s;
        const auto signal = completed+1;
        if (force && !resident) cache.retain(expectedHits,completed);
        // Transfer-only families cannot record vkCmdResetQueryPool. The previous
        // token has retired and both timestamp results were already collected.
        if (!resident && expectedHits < experts) dma.times.reset(0,2);
        const bool real = config.mode=="real";
        auto start = Clock::now();
        q.submit(0,signal,real ? *ready : vk::Semaphore{});
        if (config.overlap) q.submit(1);
        if (!resident) {
            auto batch = ref.routing.ids;
            if (real) {
                auto waitStart = Clock::now();
                wait(*ready,signal);
                memcpy(batch.data(),host.ptr,sizeof batch);
                s.cpu = elapsed(waitStart);
                if (batch != ref.routing.ids) throw std::runtime_error("GPU routing mismatch");
            }
            auto plan = cache.plan(batch,completed,signal);
            if (plan.hits != expectedHits) throw std::runtime_error("Unexpected hits "+std::to_string(plan.hits));
            if (!plan.misses.empty()) stage(plan,batch,ram,signal,s);
            if (current != plan.slots) tail(plan.slots);
        }
        auto dependency = s.bytes ? *copied : vk::Semaphore{};
        if (!config.overlap) q.submit(1,signal,{},dependency);
        q.submit(2,signal,*done,config.overlap ? dependency : vk::Semaphore{});
        // Completion also covers every DMA and ring read on which this token depended.
        wait(*done,signal);
        s.wall = elapsed(start);
        completed = signal;
        q.read(gpu,13);
        auto ms = [&](unsigned a, unsigned b){ return q.milliseconds(a,b,period); };
        s.router = ms(0,1);
        s.down = ms(2,3);
        s.shared = ms(4,5);
        s.delay = loops ? ms(5,6) : 0;
        s.rotate = ms(3,4)+ms(9,10);
        s.gemv = ms(7,8)+ms(10,11);
        s.act = ms(8,9);
        s.mix = ms(11,12);
        if (s.bytes) {
            dma.read(gpu,2);
            s.dma = dma.milliseconds(0,1,period);
        }
        return s;
    }

    double verify(const BlockResult& ref, Words* snapshot = nullptr) {
        transfer(false,readWords*4);
        Words out(readWords);
        memcpy(out.data(),host.ptr,readWords*4);
        if (!std::equal(ref.routing.ids.begin(),ref.routing.ids.end(),out.begin()+ids))
            throw std::runtime_error("Wrong IDs");
        double worst = 0;
        auto compare = [&](uint32_t offset, const Words& expected, const char* name) {
            if (snapshot) snapshot->insert(snapshot->end(),out.begin()+offset,out.begin()+offset+expected.size());
            double diff = 0, norm2 = 0;
            for (auto bits : expected) {
                double x = std::bit_cast<float>(bits), y = std::bit_cast<float>(out[offset++]);
                diff += (x-y)*(x-y);
                norm2 += x*x;
            }
            double err = std::sqrt(diff/(norm2 ? norm2 : 1));
            if (!(err <= (norm2 ? 1e-3 : 1e-6)))
                throw std::runtime_error(std::string(name)+" mismatch vs reference: "+std::to_string(err));
            worst = std::max(worst,err);
        };
        compare(ids+10,ref.routing.coefficients,"coefficients");
        compare(logits,ref.logits,"logits");
        compare(z,ref.latent,"latent");
        compare(mix,ref.mixture,"mixture");
        compare(normed,ref.normed,"norm");
        compare(sharedW1,ref.sharedW1,"shared W1");
        compare(sharedAct,ref.sharedActivation,"shared activation");
        compare(pass.w1,ref.experts.w1,"W1");
        compare(pass.act,ref.experts.activation,"activation");
        compare(pass.w2,ref.experts.w2,"W2");
        compare(shared,ref.shared,"shared");
        compare(routed,ref.routed,"routed");
        compare(sum,ref.sum,"sum");
        gpu.checkValidation();
        return worst;
    }
};

struct Options {
    enum class Transfer { staged, direct, compare };
    Transfer transfer = Transfer::staged;
    Path data, out, replay;
    std::string name;
    unsigned warm = 0, iterations = 0, runs = 0;
    bool check = false;
    const LayerSpec* spec = nullptr;
    Options(int argc, char** argv) {
        for (int i=1;i<argc;++i) {
            std::string key = argv[i];
            if (key=="--check") { check = true; continue; }
            if (++i==argc) throw std::invalid_argument("Missing value for "+key);
            std::string v = argv[i];
            if (key=="--device") name = v;
            else if (key=="--layer") {
                if (v=="5") spec = &layer5;
                else if (v=="7") spec = &layer7;
                else throw std::invalid_argument("Unsupported layer "+v);
            }
            else if (key=="--data") data = v;
            else if (key=="--replay") replay = v;
            else if (key=="--transfer") {
                if (v=="direct") transfer = Transfer::direct;
                else if (v=="compare") transfer = Transfer::compare;
                else if (v=="staged") transfer = Transfer::staged;
                else throw std::invalid_argument("Expected --transfer staged|direct|compare");
            }
            else if (key=="--out") out = v;
            else {
                unsigned n;
                auto end = v.data()+v.size();
                auto result = std::from_chars(v.data(),end,n);
                if (result.ec!=std::errc{} || result.ptr!=end || n>1000000)
                    throw std::invalid_argument("Invalid count "+v);
                if (key=="--warmup") warm = n;
                else if (key=="--iterations") iterations = n;
                else if (key=="--runs") runs = n;
                else throw std::invalid_argument("Unknown option "+key);
            }
        }
        if (!replay.empty() && (transfer!=Transfer::direct || iterations))
            throw std::invalid_argument("--replay requires --transfer direct and uses the full trace instead of --iterations");
        if (!spec || name.empty() || data.empty() || (!check && ((!iterations && replay.empty()) || !runs || out.empty())))
            throw std::invalid_argument("Expected --device NAME --layer 5|7 --data DIR and --check or --warmup N --iterations N --runs N --out CSV");
#ifdef MOE_VALIDATE
        if (!check) throw std::invalid_argument("Measure only with validation disabled");
#endif
    }
};

Size localUsage(Gpu& g) {
    auto info = g.physical.getMemoryProperties2<vk::PhysicalDeviceMemoryProperties2,
                                                vk::PhysicalDeviceMemoryBudgetPropertiesEXT>();
    auto& props = info.get<vk::PhysicalDeviceMemoryProperties2>().memoryProperties;
    auto& budget = info.get<vk::PhysicalDeviceMemoryBudgetPropertiesEXT>();
    Size bytes = 0;
    for (unsigned i=0;i<props.memoryHeapCount;++i)
        if (props.memoryHeaps[i].flags & vk::MemoryHeapFlagBits::eDeviceLocal) bytes += budget.heapUsage[i];
    return bytes;
}

BlockResult readOracle(const Path& dir) {
    auto read = [&](const char* name, uint32_t n) {
        Arena a;
        a.load(dir/name,n);
        requireFinite(a.words,name);
        return std::move(a.words);
    };
    Routing routing{};
    const auto ids = read("ids",experts);
    std::copy(ids.begin(),ids.end(),routing.ids.begin());
    routing.coefficients = read("coefficients",experts);
    return {routing, read("logits",candidates), read("latent",latentSize),
        {read("w1",experts*hidden),read("activation",experts*hidden),read("w2",experts*latentSize)},
        read("mixture",latentSize),read("normed",latentSize),read("routed",dim),read("sharedW1",hidden),
        read("sharedActivation",hidden),read("shared",dim),read("sum",dim),read("shortcut",dim),
        read("sharedInput",dim),false};
}

#include "replay.inl"

void run(const Options& op) {
    bool seven = op.spec->id == 7;
    const auto shaders = Path(MOE_SHADER).parent_path(), refs = shaders/(seven ? "l7-verified" : "t4-verified");
    std::vector<BlockResult> tests;
    if (!op.replay.empty()) {
        // Replay constructs a resident oracle for the actual inputs below.
    } else if (seven) {
        for (auto seed : {"seed42","seed43","seed44","zeros","impulse","saturation"})
            tests.push_back(readOracle(refs/"fp32"/seed));
    } else {
        Context context(op.name);
        Block baseline(context,shaders,refs/"rotations",op.data,false);
        for (auto seed : {"seed42","seed43","seed44"}) {
            auto path = refs/"fp32"/seed/"inputs";
            Arena x,y;
            x.load(path/"shortcut",dim);
            y.load(path/"shared_input",dim);
            tests.push_back(baseline.run(x.words,y.words));
        }
    }
    Arena ram;
    using Transfer = Options::Transfer;
    const bool compare = op.transfer == Transfer::compare;
    const bool directOnly = op.transfer == Transfer::direct;
    const auto file = op.data/op.spec->bankFile;
    const Size bankBytes = Size(candidates)*op.spec->bytes;
    if (!directOnly) ram.load(file,static_cast<uint32_t>(bankBytes/4));
    std::cout<<"layer="<<op.spec->id<<" record_bytes="<<op.spec->bytes<<std::endl;
    Gpu gpu(op.name,true);
    auto subgroup = gpu.physical.getProperties2<vk::PhysicalDeviceProperties2,vk::PhysicalDeviceSubgroupProperties>()
                        .get<vk::PhysicalDeviceSubgroupProperties>();
    if (!(subgroup.supportedStages & compute) || !(subgroup.supportedOperations & vk::SubgroupFeatureFlagBits::eArithmetic))
        throw std::runtime_error("Need compute subgroup arithmetic");
    std::cout<<"transferFamily="<<gpu.transferFamily<<" subgroup="<<subgroup.subgroupSize<<std::endl;
    std::optional<Allocation> mapped;
    if (compare || directOnly) {
        // Read once, directly into non-device-local coherent Vulkan memory.
        // Concurrent sharing permits the same immutable source on either queue.
        mapped.emplace(gpu,bankBytes,Usage::eTransferSrc,true,true);
        std::ifstream in(file,std::ios::binary);
        if (!in.read(reinterpret_cast<char*>(mapped->ptr),bankBytes) || in.peek()!=EOF)
            throw std::runtime_error("Missing or wrong bank size: "+file.string());
        std::cout<<"mapped_bank_bytes="<<mapped->bytes<<" memory_type="<<mapped->memoryType
                 <<" ordinary_bank_bytes="<<ram.words.size()*4<<std::endl;
    }
    if (!op.replay.empty()) {
        replayText(op,gpu,refs,*mapped);
        return;
    }
    std::ofstream out;
    if (!op.check) {
        if (op.out.has_parent_path()) std::filesystem::create_directories(op.out.parent_path());
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out.open(op.out);
        out<<"mode,queues,hits,overlap,target_ms,wg,subgroup,run,iter,bytes,wall_ms,wait_ms,pack_ms,router_ms,down_ms,shared_ms,delay_ms,rotate_ms,gemv_ms,act_ms,mix_ms,dma_ms,ram_bytes,vram_bytes,error";
        if (mapped) out<<",path,host_copy_bytes,order";
        out<<'\n';
    }
    const auto& ref = tests.front();
    for (unsigned mode=mapped ? 1 : 0;mode<3;++mode) {
        bool full = mode==0, dual = mode==2;
        Runner r(gpu,refs,op.data,full,dual,ram.words,*op.spec);
        std::cout<<"local_buffers="<<r.work.bytes+r.bank.bytes<<std::endl;
        if (!full && !directOnly) r.ring.emplace(gpu,r.record*experts*3,Usage::eTransferSrc,true,dual);
        r.direct = directOnly ? &*mapped : nullptr;
        if (!full || seven) {
            using Sequence = std::vector<std::pair<unsigned,unsigned>>;
            // Layer 7 shares expert 467 between seed44 and impulse at different ranks.
            const Sequence sequence = seven
                ? Sequence{{0,0},{1,0},{0,0},{2,0},{4,1},{5,1},{5,10},{3,0}}
                : Sequence{{0,0},{2,0},{0,0},{1,1},{1,10}};
            std::vector<Words> expected;
            for (unsigned path=0; path<(compare ? 2u : 1u); ++path) {
                r.cache = Cache{};
                if (compare) r.direct = path ? &*mapped : nullptr;
                size_t step = 0;
                for (auto [index,hits] : sequence) {
                    r.prepare({full ? "resident" : "real",10,!full,0,128,mapped ? 1u : 0u},tests[index],0);
                    r.token(tests[index],ram.words,hits,false);
                    Words snapshot;
                    auto err = r.verify(tests[index],compare ? &snapshot : nullptr);
                    if (compare) {
                        if (!path) expected.push_back(std::move(snapshot));
                        else if (snapshot != expected.at(step)) throw std::runtime_error("Transfer output mismatch");
                        ++step;
                    }
                    std::cout<<"check="<<index<<" error="<<err<<std::endl;
                }
            }
        }
        std::vector<Case> cases;
        if (mapped) {
            for (unsigned h : {0,2,5,8,10}) cases.push_back({"real",h,true,0,128,1});
        } else if (full) {
            for (unsigned wg : {64,128,256})
                for (unsigned sub : {0,1}) cases.push_back({"resident",10,false,0,wg,sub});
        } else {
            for (auto name : {"known","real"})
                for (unsigned h : {0,2,5,8,10}) cases.push_back({name,h,true,0,128,1});
            if (dual) {
                cases.push_back({"real",0,false,0,128,1});
                for (double d : {0.25,0.5,1.0})
                    for (bool overlap : {false,true}) cases.push_back({"real",0,overlap,d,128,1});
            }
        }
        std::map<double,unsigned> calibrated;
        for (auto& c : cases) {
            r.cache = Cache{};
            auto& loops = calibrated[c.target];
            if (c.target && !loops) {
                loops = 32768;
                for (int round=0;round<4;++round) {
                    r.prepare(c,ref,loops);
                    std::vector<double> times;
                    for (int i=0;i<15;++i) times.push_back(r.token(ref,ram.words,0,true).delay);
                    std::sort(times.begin(),times.end());
                    loops = static_cast<unsigned>(std::clamp(loops*c.target/times[7],1.,2000000.));
                }
            }
            r.prepare(c,ref,loops);
            Words expected;
            auto series = [&](unsigned run,unsigned order,bool useDirect) {
                r.direct = useDirect ? &*mapped : nullptr;
                r.cache = Cache{};
                r.token(ref,ram.words,full ? 10 : 0,true);
                double error = r.verify(ref);
                auto verify = [&]() {
                    Words snapshot;
                    error = std::max(error,r.verify(ref,compare ? &snapshot : nullptr));
                    if (compare) {
                        if (expected.empty()) expected = std::move(snapshot);
                        else if (expected != snapshot) throw std::runtime_error("Paired series output mismatch");
                    }
                };
                r.token(ref,ram.words,c.hits,true);
                verify();
                std::cout<<c.mode<<" queues="<<1+dual<<" hits="<<c.hits<<" overlap="<<c.overlap
                         <<" loops="<<loops<<" wg="<<c.wg<<" sub="<<c.sub<<" err="<<error
                         <<" run="<<run<<" path="<<(useDirect ? "direct" : "staged")<<std::endl;
                if (op.check) return;
                std::vector<Sample> samples;
                samples.reserve(op.iterations);
                for (unsigned i=0;i<op.warm;++i) r.token(ref,ram.words,c.hits,true);
                auto vram = localUsage(gpu);
                for (unsigned i=0;i<op.iterations;++i) samples.push_back(r.token(ref,ram.words,c.hits,true));
                vram = std::max(vram,localUsage(gpu));
                verify();
                auto peak = peakRam();
                unsigned i = 0;
                for (auto& s : samples) {
                    out<<c.mode<<','<<1+dual<<','<<c.hits<<','<<c.overlap<<','<<c.target<<','<<c.wg<<','<<c.sub
                       <<','<<run<<','<<++i<<','<<s.bytes<<','<<s.wall<<','<<s.cpu<<','<<s.pack<<','<<s.router
                       <<','<<s.down<<','<<s.shared<<','<<s.delay<<','<<s.rotate<<','<<s.gemv<<','<<s.act
                       <<','<<s.mix<<','<<s.dma<<','<<peak<<','<<vram<<','<<error;
                    if (mapped) out<<','<<(useDirect ? "direct" : "staged")<<','<<s.hostCopyBytes<<','<<order;
                    out<<'\n';
                }
                out.flush();
            };
            for (unsigned run=1;run<=(op.check ? 1u : op.runs);++run) {
                // AB, BA, BA, AB counterbalances order within each case.
                bool firstDirect = directOnly || (compare && (run%4==2 || run%4==3));
                series(run,1,firstDirect);
                if (compare) series(run,2,!firstDirect);
            }
        }
    }
    gpu.checkValidation();
    if (compare) std::cout<<"paired outputs bit-exact"<<std::endl;
}
}
int benchMain(int argc, char** argv) {
    try {
        moe::bench::run(moe::bench::Options(argc,argv));
        return 0;
    } catch (const std::exception& e) {
        std::cerr<<e.what()<<'\n';
        return 1;
    }
}

