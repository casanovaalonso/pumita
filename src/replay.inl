// Included inside moe::bench after Runner and Options.
struct TextStep {
    BlockResult input{};
    uint32_t token = 0, hits = 0;
    Words expected;
};
using Document = std::vector<TextStep>;

Document loadDocument(const Path& dir, unsigned layer) {
    auto path = dir/"tokens.i32";
    const auto bytes = std::filesystem::file_size(path);
    if (!bytes || bytes%4 || bytes/4 > 65536) throw std::runtime_error("Invalid token stream");
    auto n = static_cast<uint32_t>(bytes/4);
    Arena data;
    data.load(path,n);
    const auto prefix = "l"+std::to_string(layer);
    auto x = data.load(dir/(prefix+".shortcut.f32"),n*dim);
    auto y = data.load(dir/(prefix+".shared.f32"),n*dim);
    Document doc(n);
    for (unsigned i=0;i<n;++i) {
        auto& step = doc[i];
        step.token = data.words[i];
        if (step.token >= 262144) throw std::runtime_error("Invalid Tekken ID");
        step.input.shortcut = slice(data.words,x+i*dim,dim,"shortcut");
        step.input.sharedInput = slice(data.words,y+i*dim,dim,"shared");
    }
    return doc;
}

void inspectStep(Runner& r, TextStep& step) {
    // All three outputs and the router lie before the expert workspace.
    const auto count = r.sum+dim;
    r.transfer(false,count*4);
    Words raw(count);
    memcpy(raw.data(),r.host.ptr,count*4);
    ExpertIds ids;
    std::copy_n(raw.begin()+r.ids,experts,ids.begin());
    if (*std::max_element(ids.begin(),ids.end())>=candidates ||
        std::set(ids.begin(),ids.end()).size()!=experts) throw std::runtime_error("Bad resident IDs");
    Words output;
    for (auto off : {r.routed,r.shared,r.sum}) {
        auto v = slice(raw,off,dim,"replay output");
        output.insert(output.end(),v.begin(),v.end());
    }
    if (r.resident) {
        step.input.routing.ids = ids;
        step.expected = std::move(output);
    } else if (ids != step.input.routing.ids || step.expected != output) {
        throw std::runtime_error("Direct replay differs from resident");
    }
}

void replayText(const Options& op, Gpu& gpu, const Path& refs, const Allocation& mapped) {
    std::vector<Document> docs;
    for (unsigned i=0;;++i) {
        const auto dir = op.replay/std::to_string(i);
        if (!std::filesystem::exists(dir)) break;
        docs.push_back(loadDocument(dir,op.spec->id));
    }
    if (docs.empty()) throw std::runtime_error("No replay documents");
    const Words empty;
    {
        Runner resident(gpu,refs,op.data,true,false,empty,*op.spec,&mapped);
        resident.prepare({"resident",10,false,0,128,1},docs.front().front().input,0);
        for (auto& doc : docs) {
            std::set<uint32_t> previous;
            for (auto& step : doc) {
                resident.setInput(step.input);
                resident.token(step.input,empty,10,false);
                inspectStep(resident,step);
                const auto& ids = step.input.routing.ids;
                for (auto id : ids) if (previous.contains(id)) ++step.hits;
                previous = std::set<uint32_t>(ids.begin(),ids.end());
            }
        }
        gpu.checkValidation();
    }
    Runner r(gpu,refs,op.data,false,true,empty,*op.spec);
    r.direct = &mapped;
    r.prepare({"real",10,true,0,128,1},docs.front().front().input,0);
    auto execute = [&](TextStep& step, bool cold) {
        r.setInput(step.input);
        if (cold) r.cache = Cache{};
        // Only the GPU readback selects records. hits is an independent assertion.
        unsigned hits = cold ? 0 : step.hits;
        auto s = r.token(step.input,empty,hits,false);
        if (s.hostCopyBytes || s.bytes != (experts-hits)*r.record)
            throw std::runtime_error("Wrong replay traffic");
        return s;
    };
    for (auto& doc : docs) {
        for (bool cold : {false,true}) {
            r.cache = Cache{};
            for (auto& step : doc) {
                execute(step,cold);
                inspectStep(r,step);
            }
        }
        std::cout<<"checked_tokens="<<doc.size()<<std::endl;
    }
    gpu.checkValidation();
    if (op.check) return;
    if (op.out.has_parent_path()) std::filesystem::create_directories(op.out.parent_path());
    std::ofstream out;
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.open(op.out);
    out<<"layer,doc,pos,token,run,policy,hits,bytes,host_copy_bytes,wall_ms,wait_ms,pack_ms,dma_ms,ids\n";
    for (unsigned run=1;run<=op.runs;++run) {
        for (size_t d=0;d<docs.size();++d) {
            auto& doc = docs[d];
            bool coldFirst = (run%4==1 || run%4==0) != bool(d%2);
            for (bool cold : {coldFirst,!coldFirst}) {
                std::vector<Sample> samples;
                samples.reserve(doc.size());
                r.cache = Cache{};
                for (unsigned i=0;i<op.warm && i<doc.size();++i) execute(doc[i],cold);
                r.cache = Cache{};
                for (auto& step : doc) samples.push_back(execute(step,cold));
                inspectStep(r,doc.back());
                for (size_t i=0;i<doc.size();++i) {
                    auto& s = samples[i];
                    auto& step = doc[i];
                    out<<op.spec->id<<','<<d<<','<<i<<','<<step.token<<','<<run<<','
                       <<(cold ? "cold" : "natural")<<','<<(cold ? 0 : step.hits)<<','<<s.bytes
                       <<','<<s.hostCopyBytes<<','<<s.wall<<','<<s.cpu<<','<<s.pack<<','<<s.dma<<',';
                    const auto& ids = step.input.routing.ids;
                    for (size_t j=0;j<ids.size();++j) out<<(j ? " " : "")<<ids[j];
                    out<<'\n';
                }
            }
        }
        out.flush();
        std::cout<<"completed_run="<<run<<std::endl;
    }
    gpu.checkValidation();
}
