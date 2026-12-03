// whirl dspine-dump: the DSpine drafter forward (Model::dspineDraft, src/model/dspine.cpp) on dumped target features, every
// intermediate tensor written to a folder for the CPU reference compare (scratch/v0252_dspine/p2/compare_dspine_dump.py
// next to dspine_ref/ref_dspine.py; progress/dspine.PORT_SPEC.md section 5). v0252-dspine-p2, PLAN V1-151; a developer
// tool: it loads the drafter with Model::loadDSpine. v0252-dspine-p3: the dump itself is dspineDumpRun, shared with whirl
// dspine-check (cmd_dspine_check.cpp), which compares it with reference values in the same layout.
// SPDX-License-Identifier: Apache-2.0

#include "cli/cli.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace cli {

const char* k_help_dspine_dump =
    "usage: whirl dspine-dump MODEL.gguf DSPINE.gguf INDIR OUTDIR [WIDTH] [--device SPEC]\n"
    "\n"
    "Runs the DSpine drafter (DSPINE.gguf, arch dspine) of MODEL.gguf on the target features of INDIR\n"
    "(feats.npy [n_ctx][5 * n_embd] f32 at the drafter's target layers, dump_meta.txt: n_ctx, ctx_pos0, anchor,\n"
    "anchor_pos; written by whirl chat with WHIRL_DFLASH_DUMP) and writes to OUTDIR: meta.txt, the context K / V of\n"
    "every drafter layer (ctx_pos.i32, ctx_k_l<i>.f32, ctx_v_l<i>.f32), per layer the bridge tensors (l<i>_prewrite,\n"
    "_rms, _codes, _packed, _message, _written, _x_in .f32), the top-K logits of the draft rows (logits_top_id.i32 /\n"
    "_val.f32, key order), the candidates (cand.i32, ascending ids), the refinement table (table.f32) and the drafts\n"
    "(drafts.i32). WIDTH = drafts to run (block rows WIDTH + 1; default block - 1). No verification, no output change.\n"
    "\n"
    "options:\n"
    "  --device SPEC, -dev SPEC   GPU: pci:BUS:DEVICE, an index from 'whirl devices', r9700, 8060s, or a part of the name\n"
    "  -h, --help                 this text\n";

namespace {

std::string readAll(const std::string& path) {
    std::FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) throw std::runtime_error("dspine-dump: cannot open " + path);
    std::string s;
    char buf[1 << 16];
    for (std::size_t n; (n = std::fread(buf, 1, sizeof buf, fp)) > 0;) s.append(buf, n);
    std::fclose(fp);
    return s;
}

void writeBin(const std::string& path, const void* data, std::size_t bytes) {
    std::FILE* fp = std::fopen(path.c_str(), "wb");
    if (!fp) throw std::runtime_error("dspine-dump: cannot write " + path);
    const bool ok = bytes == 0 || std::fwrite(data, 1, bytes, fp) == bytes;
    std::fclose(fp);
    if (!ok) throw std::runtime_error("dspine-dump: short write " + path);
}

// feats.npy: '<f4', C order, 2-D [rows][cols]; returns the data offset
std::size_t npyF32Matrix(const std::string& npy, std::size_t& rows, std::size_t& cols) {
    if (npy.size() < 12 || npy.compare(0, 6, "\x93NUMPY") != 0) throw std::runtime_error("dspine-dump: feats.npy is not a .npy file");
    const auto b = [&](std::size_t i) { return static_cast<std::size_t>(static_cast<unsigned char>(npy[i])); };
    const std::size_t hl = b(6) == 1 ? b(8) | b(9) << 8 : b(8) | b(9) << 8 | b(10) << 16 | b(11) << 24;
    const std::size_t h0 = b(6) == 1 ? 10 : 12;
    if (h0 + hl > npy.size()) throw std::runtime_error("dspine-dump: feats.npy header is truncated");
    const std::string h = npy.substr(h0, hl);
    if (h.find("'descr': '<f4'") == std::string::npos || h.find("'fortran_order': False") == std::string::npos)
        throw std::runtime_error("dspine-dump: feats.npy must be little-endian f32 in C order: " + h);
    const std::size_t s = h.find("'shape': (");
    if (s == std::string::npos) throw std::runtime_error("dspine-dump: feats.npy has no shape");
    std::size_t p = s + 10;
    rows = std::stoull(h.substr(p));
    p = h.find(',', p);
    if (p == std::string::npos) throw std::runtime_error("dspine-dump: feats.npy is not 2-D");
    cols = std::stoull(h.substr(p + 1));
    if (npy.size() - (h0 + hl) != rows * cols * 4) throw std::runtime_error("dspine-dump: feats.npy size does not match its shape");
    return h0 + hl;
}

}  // namespace

int cmdDspineDump(const Args& a) {
    if (a.pos.size() < 4) throw std::runtime_error("dspine-dump: usage: whirl dspine-dump MODEL.gguf DSPINE.gguf INDIR OUTDIR [WIDTH]");
    const u32 width = a.pos.size() > 4 ? static_cast<u32>(std::stoul(a.pos[4])) : 0;
    (void)dspineDumpRun(a, a.pos[2], a.pos[3], width);
    return 0;
}

std::vector<u32> dspineDumpRun(const Args& a, const std::string& in, const std::string& od, u32 width) {
    gguf::File f = gguf::File::open(a.pos[0]);
    selectDevice(a, nullptr);
    Loaded L = loadModel(a, f, *whirl::model::openArch(f).am, 4096);  // through the architecture module, as dflash-check
    q::Model& m = *L.model;
    const gguf::File df = gguf::File::open(a.pos[1]);
    q::LoadStats ds;
    const u64 wbytes = m.loadDSpine(df, ds);
    const auto& c = m.dspine->cfg;
    std::map<std::string, long long> meta;
    {
        const std::string t = readAll(in + "/dump_meta.txt");
        std::size_t p = 0;
        while (p < t.size()) {
            std::size_t e = t.find('\n', p);
            if (e == std::string::npos) e = t.size();
            const std::string line = t.substr(p, e - p);
            const std::size_t sp = line.find(' ');
            if (sp != std::string::npos) meta[line.substr(0, sp)] = std::stoll(line.substr(sp + 1));
            p = e + 1;
        }
    }
    for (const char* key : {"n_ctx", "ctx_pos0", "anchor", "anchor_pos"})
        if (!meta.count(key)) throw std::runtime_error(std::string("dspine-dump: dump_meta.txt has no ") + key);
    const u64 E = c.n_embd, nf = c.target_layers.size();
    std::size_t rows = 0, cols = 0;
    const std::string npy = readAll(in + "/feats.npy");
    const std::size_t off = npyF32Matrix(npy, rows, cols);
    if (cols != nf * E || rows != static_cast<std::size_t>(meta["n_ctx"]))
        throw std::runtime_error("dspine-dump: feats.npy is not [n_ctx][target layers * n_embd]");
    // position-major [row][layer][n_embd] -> the ingest's layer-major [layer][row][n_embd]
    std::vector<float> lm(rows * cols);
    const float* src = reinterpret_cast<const float*>(npy.data() + off);
    for (std::size_t r = 0; r < rows; ++r)
        for (std::size_t j = 0; j < nf; ++j) std::memcpy(&lm[(j * rows + r) * E], src + r * cols + j * E, E * 4);
    const u32 n_ctx = static_cast<u32>(rows);
    // ingest batches of at most max_batch rows (the matmul scratch of the target's load is sized for that many rows)
    m.dspineSetup(1, std::max<u32>(1, std::min<u32>(n_ctx, m.max_batch)), true);
    const hip::DevPtr fd = m.alloc(lm.size() * 4);
    hip::upload(fd, lm.data(), lm.size() * 4);
    m.dspineIngest(0, fd, n_ctx, 0, n_ctx, static_cast<u32>(meta["ctx_pos0"]));
    hip::sync();
    const auto t0 = std::chrono::steady_clock::now();
    const std::vector<u32> drafts = m.dspineDraft(0, static_cast<u32>(meta["anchor"]), static_cast<u32>(meta["anchor_pos"]), width);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const q::DSpineRun& r = *m.dsr;
    const u32 B = r.rows, P = B - 1, K = c.head_topk, C = c.code_size, R = c.rank, Bf = m.dfr->block;
    const u64 kvw = static_cast<u64>(c.n_head_kv) * c.head_dim;
    std::filesystem::create_directories(od);
    auto dl = [&](hip::DevPtr p, std::size_t floats) {
        std::vector<float> v(floats);
        hip::download(v.data(), p, floats * 4);
        return v;
    };
    auto put = [&](const std::string& name, const std::vector<float>& v) { writeBin(od + "/" + name, v.data(), v.size() * 4); };
    // context K / V of every layer, rows in position order
    const std::vector<std::int32_t>& cpos = m.dfr->slots[0].cpos_h;
    std::vector<std::pair<std::int32_t, u32>> order;
    for (u32 i = 0; i < cpos.size(); ++i)
        if (cpos[i] >= 0) order.push_back({cpos[i], i});
    std::sort(order.begin(), order.end());
    std::vector<std::int32_t> opos;
    for (const auto& pr : order) opos.push_back(pr.first);
    writeBin(od + "/ctx_pos.i32", opos.data(), opos.size() * 4);
    for (u32 l = 0; l < c.n_layer; ++l)
        for (int kv = 0; kv < 2; ++kv) {
            const std::vector<float> ring = dl(kv == 0 ? m.dfr->slots[0].kc[l] : m.dfr->slots[0].vc[l], static_cast<std::size_t>(m.dfr->ring) * kvw);
            std::vector<float> o(order.size() * kvw);
            for (std::size_t i = 0; i < order.size(); ++i) std::memcpy(&o[i * kvw], &ring[order[i].second * kvw], kvw * 4);
            put(std::string(kv == 0 ? "ctx_k_l" : "ctx_v_l") + std::to_string(l) + ".f32", o);
        }
    // per layer: the bridge tensors of the B block rows (debug copies [n_layer][block][...])
    auto layer = [&](hip::DevPtr base, u32 l, u64 row_floats) { return dl(base + static_cast<u64>(l) * Bf * row_floats * 4, B * row_floats); };
    for (u32 l = 0; l < c.n_layer; ++l) {
        const std::string pfx = "l" + std::to_string(l) + "_";
        put(pfx + "prewrite.f32", layer(r.dbg_pre, l, E));
        put(pfx + "rms.f32", layer(r.dbg_rms, l, 1));
        put(pfx + "codes.f32", layer(r.dbg_z, l, C));
        put(pfx + "packed.f32", layer(r.dbg_packed, l, 3 * static_cast<u64>(R)));
        put(pfx + "message.f32", layer(r.dbg_msg, l, R));
        put(pfx + "written.f32", layer(r.dbg_out, l, E));
        put(pfx + "x_in.f32", layer(r.dbg_xin, l, E));
    }
    put("final_rows.f32", dl(r.xin, static_cast<std::size_t>(B) * E));
    std::vector<std::int32_t> ck(static_cast<std::size_t>(P) * K), cand(ck.size());
    hip::download(ck.data(), r.ckey, ck.size() * 4);
    hip::download(cand.data(), r.cand, cand.size() * 4);
    writeBin(od + "/logits_top_id.i32", ck.data(), ck.size() * 4);
    put("logits_top_val.f32", dl(r.cval, static_cast<std::size_t>(P) * K));
    writeBin(od + "/cand.i32", cand.data(), cand.size() * 4);
    put("table.f32", dl(r.table, static_cast<std::size_t>(P) * K * K));
    std::vector<std::int32_t> dr(drafts.begin(), drafts.end());
    writeBin(od + "/drafts.i32", dr.data(), dr.size() * 4);
    const std::string mt = "n_ctx " + std::to_string(n_ctx) + "\nctx_pos0 " + std::to_string(meta["ctx_pos0"]) + "\nanchor " +
                           std::to_string(meta["anchor"]) + "\nanchor_pos " + std::to_string(meta["anchor_pos"]) + "\nrows " + std::to_string(B) +
                           "\nwidth " + std::to_string(width) + "\nn_layer " + std::to_string(c.n_layer) + "\nn_embd " + std::to_string(E) +
                           "\ncode_size " + std::to_string(C) + "\nrank " + std::to_string(R) + "\nhead_topk " + std::to_string(K) + "\nblock " +
                           std::to_string(Bf) + "\nring " + std::to_string(m.dfr->ring) + "\nctx_rows " + std::to_string(opos.size()) + "\nn_drafts " +
                           std::to_string(drafts.size()) + "\nkv_width " + std::to_string(kvw) + "\n";
    writeBin(od + "/meta.txt", mt.data(), mt.size());
    std::string gs;
    for (u32 t : drafts) gs += " " + std::to_string(t);
    out(fmt("dspine-dump: drafter %.2f GB, %u context rows, %u block rows, drafts:%s (%.2f ms incl. the debug copies; untimed run, no "
            "verdict) -> %s\n",
            static_cast<double>(wbytes) / 1e9, n_ctx, B, gs.c_str(), ms, od.c_str()));
    return drafts;
}

}  // namespace cli
