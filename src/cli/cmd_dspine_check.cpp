// whirl dspine-check: the DSpine drafter forward (whirl dspine-dump, dspineDumpRun) compared tensor by tensor with reference
// values in the same file layout (written by scratch/v0252_dspine/dspine_ref/compare_dspine_dump.py --write-ref from the CPU
// reference ref_dspine.py on the same inputs). v0252-dspine-p3, PLAN V1-151 U11 (progress/dspine.PORT_SPEC.md 3.2 / 5), the
// DSpine counterpart of whirl dflash-check: rel. L2 per tensor with the dflash-check limit 3e-2 (the context K / V of every
// drafter layer, per layer the bridge tensors, the final rows, the top-K logits of the ids both sides list, the refinement
// table on rows whose own and predecessor candidates agree; rules: src/cli/dspine_check.h). Candidate ids and drafts are
// reported (rows equal, common prefix); whether a difference is a near-tie needs the reference logits and is judged by
// compare_dspine_dump.py. A developer tool: no verification, no output change.
// SPDX-License-Identifier: Apache-2.0

#include "cli/cli.h"
#include "cli/dspine_check.h"

#include <cstdio>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace cli {

const char* k_help_dspine_check =
    "usage: whirl dspine-check MODEL.gguf DSPINE.gguf INDIR REFDIR [WIDTH] [--out DIR] [--device SPEC]\n"
    "\n"
    "Runs the DSpine drafter (DSPINE.gguf) of MODEL.gguf on the target features of INDIR (as whirl dspine-dump),\n"
    "writes its tensors to --out DIR (default REFDIR_whirl) and compares them with the reference values in REFDIR\n"
    "(the same file layout; compare_dspine_dump.py --write-ref REFDIR writes them from the CPU reference): relative L2\n"
    "error per tensor, limit 3e-2 (the context K / V, per layer the bridge tensors, the final rows, the top-K logits of\n"
    "the ids both list, the refinement table on rows whose own and predecessor candidates agree). Candidate rows and\n"
    "drafts are reported. Exit 0 = every tensor within the limit.\n"
    "\n"
    "options:\n"
    "  --out DIR                  where the WHIRL tensors go (default REFDIR_whirl)\n"
    "  --device SPEC, -dev SPEC   GPU: pci:BUS:DEVICE, an index from 'whirl devices', r9700, 8060s, or a part of the name\n"
    "  -h, --help                 this text\n";

namespace {

namespace dc = cli::dspine_check;

std::string readFileAll(const std::string& path) {
    std::FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) throw std::runtime_error("dspine-check: cannot open " + path);
    std::string s;
    char buf[1 << 16];
    for (std::size_t n; (n = std::fread(buf, 1, sizeof buf, fp)) > 0;) s.append(buf, n);
    std::fclose(fp);
    return s;
}

template <class T>
std::vector<T> readVec(const std::string& path) {
    const std::string s = readFileAll(path);
    if (s.size() % sizeof(T) != 0) throw std::runtime_error("dspine-check: " + path + " is not a whole number of values");
    std::vector<T> v(s.size() / sizeof(T));
    if (!s.empty()) std::memcpy(v.data(), s.data(), s.size());
    return v;
}

std::map<std::string, long long> readMeta(const std::string& path) {
    std::map<std::string, long long> m;
    const std::string t = readFileAll(path);
    std::size_t p = 0;
    while (p < t.size()) {
        std::size_t e = t.find('\n', p);
        if (e == std::string::npos) e = t.size();
        const std::string line = t.substr(p, e - p);
        const std::size_t sp = line.find(' ');
        if (sp != std::string::npos) m[line.substr(0, sp)] = std::stoll(line.substr(sp + 1));
        p = e + 1;
    }
    return m;
}

}  // namespace

int cmdDspineCheck(const Args& a) {
    if (a.pos.size() < 4)
        throw std::runtime_error("dspine-check: usage: whirl dspine-check MODEL.gguf DSPINE.gguf INDIR REFDIR [WIDTH] [--out DIR]");
    const std::string in = a.pos[2], ref = a.pos[3];
    const std::string od = a.get("--out") ? *a.get("--out") : ref + "_whirl";
    const u32 width = a.pos.size() > 4 ? static_cast<u32>(std::stoul(a.pos[4])) : 0;
    (void)dspineDumpRun(a, in, od, width);
    const auto wm = readMeta(od + "/meta.txt"), rm = readMeta(ref + "/meta.txt");
    for (const char* key : {"rows", "head_topk"})
        if (!rm.count(key) || rm.at(key) != wm.at(key))
            throw std::runtime_error(std::string("dspine-check: ") + ref + "/meta.txt " + key + " differs from the WHIRL run (" +
                                     std::to_string(wm.at(key)) + "); write the reference with the same WIDTH");
    const std::size_t P = static_cast<std::size_t>(wm.at("rows")) - 1, K = static_cast<std::size_t>(wm.at("head_topk"));
    const u32 n_layer = static_cast<u32>(wm.at("n_layer"));
    bool ok = true;
    auto report = [&](const std::string& name, double rel) {
        const bool pass = rel < dc::kLimit;
        ok = ok && pass;
        out(fmt("  %-30s rel. L2 %.3e  %s\n", name.c_str(), rel, pass ? "ok" : "FAIL"));
    };
    auto tensor = [&](const std::string& name, const std::string& file) {
        report(name, dc::relL2(readVec<float>(od + "/" + file), readVec<float>(ref + "/" + file)));
    };
    // context K / V on the positions both hold
    const auto wpos = readVec<std::int32_t>(od + "/ctx_pos.i32"), rpos = readVec<std::int32_t>(ref + "/ctx_pos.i32");
    const auto rows = dc::commonRows(wpos, rpos);
    out(fmt("  context rows: whirl %zu, reference %zu, common %zu\n", wpos.size(), rpos.size(), rows.size()));
    for (u32 l = 0; l < n_layer; ++l)
        for (const char* kv : {"k", "v"}) {
            const std::string file = std::string("ctx_") + kv + "_l" + std::to_string(l) + ".f32";
            const auto w = readVec<float>(od + "/" + file), r = readVec<float>(ref + "/" + file);
            const std::size_t ww = wpos.empty() ? 0 : w.size() / wpos.size(), rw = rpos.empty() ? 0 : r.size() / rpos.size();
            std::vector<float> wg, rg;
            if (ww == rw)
                for (const auto& [i, j] : rows) {
                    wg.insert(wg.end(), w.begin() + i * ww, w.begin() + (i + 1) * ww);
                    rg.insert(rg.end(), r.begin() + j * rw, r.begin() + (j + 1) * rw);
                }
            else
                wg.push_back(0.f);  // row widths differ: a layout error (relL2 of unequal sizes = inf)
            report(std::string("ctx ") + (kv[0] == 'k' ? "K" : "V") + " layer " + std::to_string(l), dc::relL2(wg, rg));
        }
    for (u32 l = 0; l < n_layer; ++l)
        for (const char* key : {"prewrite", "rms", "codes", "packed", "message", "written", "x_in"})
            tensor("layer " + std::to_string(l) + " " + key, "l" + std::to_string(l) + "_" + key + ".f32");
    tensor("final rows", "final_rows.f32");
    {
        const auto sh = dc::sharedTopLogits(readVec<std::int32_t>(od + "/logits_top_id.i32"), readVec<float>(od + "/logits_top_val.f32"),
                                            readVec<std::int32_t>(ref + "/logits_top_id.i32"), readVec<float>(ref + "/logits_top_val.f32"), P, K);
        out(fmt("  top-%zu logits: %zu of %zu ids listed by both\n", K, sh.first.size(), P * K));
        report("logits top-K (shared ids)", dc::relL2(sh.first, sh.second));
    }
    const auto wc = readVec<std::int32_t>(od + "/cand.i32"), rc = readVec<std::int32_t>(ref + "/cand.i32");
    out(fmt("  candidate rows equal: %zu of %zu (a different row is a near-tie or a defect: compare_dspine_dump.py decides)\n",
            dc::sameCandRows(wc, rc, P, K), P));
    const auto trows = dc::tableRows(wc, rc, P, K);
    {
        const auto wt = readVec<float>(od + "/table.f32"), rt = readVec<float>(ref + "/table.f32");
        std::vector<float> wg, rg;
        std::string list;
        if (wt.size() >= P * K * K && rt.size() >= P * K * K)
            for (std::size_t i : trows) {
                wg.insert(wg.end(), wt.begin() + i * K * K, wt.begin() + (i + 1) * K * K);
                rg.insert(rg.end(), rt.begin() + i * K * K, rt.begin() + (i + 1) * K * K);
                list += (list.empty() ? "" : ",") + std::to_string(i);
            }
        out(fmt("  table rows compared (own and predecessor candidates equal): [%s]\n", list.c_str()));
        if (!trows.empty()) report("table (" + std::to_string(trows.size()) + " rows)", dc::relL2(wg, rg));
    }
    const auto wd = readVec<std::int32_t>(od + "/drafts.i32"), rd = readVec<std::int32_t>(ref + "/drafts.i32");
    std::string gs, rs;
    for (std::int32_t t : wd) gs += " " + std::to_string(t);
    for (std::int32_t t : rd) rs += " " + std::to_string(t);
    out(fmt("  drafts: whirl%s | reference%s | common prefix %zu of %zu\n", gs.c_str(), rs.c_str(), dc::commonPrefix(wd, rd), rd.size()));
    out(ok ? "dspine-check: ok\n" : "dspine-check: FAIL\n");
    return ok ? 0 : 1;
}

}  // namespace cli
