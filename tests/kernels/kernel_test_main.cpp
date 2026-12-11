// whirl-kernel-test: runs the WHIRL HIP kernels on a GPU and compares them
// with C++ CPU references and with each other (bitwise invariances).
// SPDX-License-Identifier: Apache-2.0
//
// usage: whirl-kernel-test [--device SPEC] [--only fam,fam] [--quick] [-v] [--require-all]
//                          [--q4 GGUF] [--mx GGUF] [--moe GGUF] [--moemx GGUF]
// Exit: 0 pass, 1 a failing check (or, with --require-all, a kernel missing that the arch requires),
// 2 usage error: unknown --only family, a given model path that does not exist, 0 checks run, or
// --require-all on an arch without a required-kernel list (FIX-TEST-A, FR-TEST P3-3 / P3-4).
// families: quant gemv gemm attn attndq4 gdn moe moemx moef moefuse silu moeskip misc gemvh dflash ws4 ws4g vision
//
// Leak count (arch025-Q2, include/whirl/leak_count.h): with WHIRL_LEAK_CHECK=1 every family must leave as many device /
// pinned allocations, streams and events alive as it found; a family that leaks gets a failing "leak check" result
// (named LEAK_CHECK line, exit 1) and the run ends with "leak check: ok (N units)" or FAIL. --inject-leak (proof of the
// check, never in a gate) leaks one 4 KiB device allocation inside the first family that runs.
//
// Timing (measure-tools P2, tests/kernels/kt_bench.h + bench_kernels.cpp): --bench FAMILY[,FAMILY] runs the timing cells
// of gemv gemvh gemm attn moe gdn instead of the test families (each cell checks its output vs the CPU first);
// --jsonl FILE appends one row per cell (db_record.py jsonl); --ab HSACO times the same kernels of a candidate code
// object against the built-in ones (ABBA, paired ratio). Tuning: --burst-idle S (idle before a cell that would end
// a burst group past 8 s; runner: 60), --bench-max-s S (per cell, default 3), --rot-mb N (rotation target; default
// 512 R9700 / 2048 8060S), --rot-cap-mb N (default 4096), --moe-layers N (default 2), --no-anchor.

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <set>
#include <sstream>
#include <string>

#include "cpu_ref.h"
#include "kt_bench.h"
#include "kt_ggemv_widths.h"
#include "kt_w4a4p.h"  // v0252-w4a4: --list-bench-w4a4p
#include "whirl/common.h"
#include "whirl/leak_count.h"

#ifndef WHIRL_KT_VERSION
#define WHIRL_KT_VERSION "dev"
#endif

namespace {

// default model paths come from the environment (unset: synthetic data is used)
std::string envOr(const char* name) {
    const char* v = std::getenv(name);
    return v ? std::string(v) : std::string();
}

int usage() {
    std::printf(
        "usage: whirl-kernel-test [--device SPEC] [--only quant,gemv,gemm,attn,attndq4,gdn,moe,moemx,moef,moefuse,silu,moeskip,misc,dflash,gemvh,gemvhv,ws4,ws4g,vision,attnkgl,specacc,specaccz,e1in,specaccx,gdnrep] [--quick] [-v]\n"
        "  specaccz (gpu-zc: the kernel writes pinned host memory through the host pointer) runs only when named\n"
        "                         [--q4 GGUF] [--mx GGUF] [--moe GGUF] [--moemx GGUF]\n"
        "  --require-all  a kernel missing from the code object fails unless the arch lacks it by design\n"
        "  --bench gemv,gemvh,gemm,attn,moe,gdn,fdq,ggemv,ws4r,silu,lsplit,argmax [--jsonl FILE] [--ab HSACO] [--burst-idle S] [--bench-max-s S]\n"
        "          [--rot-mb N] [--rot-cap-mb N] [--moe-layers N] [--no-anchor]: kernel timing (kt::Bench) instead of tests\n"
        "          fdq: in-object A/B (ABBA) of the shipped dequant_f16_mxfp4 + gemm_c<i>_f16 pair vs gemmfq_<v>_mxfp4\n"
        "          [--fdq-n ROWS,...] (default 1024,1280,2048,4096) [--fdq-v c2,t2] (gfx1151 code object)\n"
"          fdq8: the same options (default rows 2048,4096,8192; --fdq-v c2g8x,c2,t2): Q8_0 dense shapes (gfx1151)\n"
"          [--fdq-a CFG]: fdq8 A = dequant + gemm_c<CFG>_f16 (default 2; the shape's tuned choice, e.g. 7 for HC down at 1024 rows)\n"
        "          [--bench-nt 5,6]: ggemv widths, a subset of the gemvk table (--list-bench-nt prints it and exits 0)\n"
        "          [--bench-v 7,10]: ggemv: only these gemvk variants (1..10) next to the production kernel\n"
        "          w4a4p: W4A4 speed probe (gfx1151; env WHIRL_KT_W4A4P_*, bench_kernels.cpp; --list-bench-w4a4p prints its cells)\n"
        "  --device  index, gfx arch, name substring, r9700 or 8060s (default: WHIRL_DEVICE, else the\n"
        "            first R9700, else the first GPU this build has kernels for)\n"
        "  models default to WHIRL_TEST_Q4 (else WHIRL_TEST_GGUF) / WHIRL_TEST_MX / WHIRL_TEST_MOE /\n"
        "  WHIRL_TEST_MOEMX; an unset model or '-' means synthetic data is used\n");
    return 2;
}

}  // namespace

int main(int argc, char** argv) {
    std::string device = envOr("WHIRL_DEVICE");
    std::set<std::string> only;
    bool require_all = false;
    bool inject_leak = false;  // arch025-Q2 proof: one device allocation of the first family is never freed
    kt::BenchOpts bo;
    kt::Ctx c;
    c.models = {envOr("WHIRL_TEST_Q4"), envOr("WHIRL_TEST_MX"), envOr("WHIRL_TEST_MOE"), envOr("WHIRL_TEST_MOEMX")};
    if (c.models.q4.empty()) c.models.q4 = envOr("WHIRL_TEST_GGUF");
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
            return argv[++i];
        };
        try {
            if (a == "--device") device = next();
            else if (a == "--only") {
                std::stringstream ss(next());
                std::string f;
                while (std::getline(ss, f, ',')) only.insert(f);
            } else if (a == "--quick") c.quick = true;
            else if (a == "--require-all") require_all = true;
            else if (a == "--inject-leak") inject_leak = true;
            else if (a == "-v" || a == "--verbose") c.rep.verbose = true;
            else if (a == "--q4") c.models.q4 = next();
            else if (a == "--mx") c.models.mx = next();
            else if (a == "--moe") c.models.moe = next();
            else if (a == "--moemx") c.models.moemx = next();
            else if (a == "--bench") {
                std::stringstream ss(next());
                std::string f;
                while (std::getline(ss, f, ',')) {
                    if (!kt::benchFamilyKnown(f)) {
                        std::printf("whirl-kernel-test: --bench: no timing family named \"%s\" (gemv gemvh gemm attn moe gdn fdq fdq8 ggemv ws4r silu lsplit argmax)\n",
                                    f.c_str());
                        return usage();
                    }
                    bo.families.insert(f);
                }
            } else if (a == "--jsonl") bo.jsonl = next();
            else if (a == "--ab") bo.ab_hsaco = next();
            else if (a == "--burst-idle") bo.cfg.burst_idle_s = std::stod(next());
            else if (a == "--bench-max-s") bo.cfg.max_cell_s = std::stod(next());
            else if (a == "--rot-mb") bo.rot_target = std::stoull(next()) << 20;
            else if (a == "--rot-cap-mb") bo.rot_cap = std::stoull(next()) << 20;
            else if (a == "--moe-layers") bo.moe_layers = std::stoi(next());
            else if (a == "--no-anchor") bo.no_anchor = true;
            else if (a == "--fdq-a") bo.fdq_a = std::stoi(next());
            else if (a == "--fdq-n" || a == "--fdq-v") {
                std::stringstream ss(next());
                std::string f;
                while (std::getline(ss, f, ',')) {
                    if (a == "--fdq-v") bo.fdq_v.push_back(f);
                    else bo.fdq_n.push_back(std::stoi(f));
                }
            } else if (a == "--bench-nt") {
                std::string err;
                if (!kt::parseBenchNt(next(), bo.ggemv_nt, err)) {
                    std::printf("whirl-kernel-test: %s\n", err.c_str());
                    return usage();
                }
            } else if (a == "--bench-v") {  // v0251-a6port: the kt-bench ABBA rounds time production vs the picked variant
                const std::string lv = next();
                bo.ggemv_v.clear();
                for (std::size_t p0 = 0; p0 <= lv.size();) {
                    std::size_t e1 = lv.find(',', p0);
                    if (e1 == std::string::npos) e1 = lv.size();
                    const int v = std::stoi(lv.substr(p0, e1 - p0));  // throws on a non-number: usage below
                    if (v < 1 || v >= whirl::kernels::kNGemvk)  // v0252-gemvlds: v10 = the LDS activation panel
                        throw std::invalid_argument("--bench-v: variants are 1.." + std::to_string(whirl::kernels::kNGemvk - 1));
                    bo.ggemv_v.push_back(v);
                    p0 = e1 + 1;
                }
            } else if (a == "--list-bench-nt") {  // before any device call: the runners size their estimate from it
                std::printf("ggemv bench widths: %s\n", kt::joinNts(kt::ggemvBenchNts()).c_str());
                return 0;
            } else if (a == "--list-bench-w4a4p") {  // v0252-w4a4: the W4A4 speed probe's cell table (CPU only, exits 0)
                std::printf("w4a4p (W4A4 speed probe, gfx1151 bench-only entries; A = gemmfq_t2_mxfp4 in every gemm pair)\n");
                std::printf("  reg   A %s vs B", kt::w4a4p::kRegA);
                for (const char* b : kt::w4a4p::kRegB) std::printf(" %s", b);
                std::printf(" (%d blocks x 256 threads x %d iters)\n", kt::w4a4p::kRegBlocks, kt::w4a4p::kRegIters);
                for (const auto& s : kt::w4a4p::kSwift)
                    std::printf("  gemm  %-9s %-24s %5d x %5d  launches/forward %3d\n", s.name, s.tensor, s.rows, s.k, s.n);
                std::printf("  gemm  B variants:");
                for (const auto& g : kt::w4a4p::kGemms) std::printf(" %s (%dx%d%s)", g.name, g.bm, g.bn, !g.fold ? "" : g.fg == 4 ? ", per-128 fold" : ", per-32 fold");
                std::printf("\n  quant w4a4p_quant_x K");
                for (const auto& p : kt::w4a4p::kProd) std::printf(" %d (x%d / forward)", p.k, p.n);
                std::printf("\n  GEMM launches per forward: %d\n", kt::w4a4p::launchesPerForward());
                return 0;
            } else return usage();
        } catch (const std::exception& e) {
            std::printf("%s\n", e.what());
            return usage();
        }
    }
    for (std::string* p : {&c.models.q4, &c.models.mx, &c.models.moe, &c.models.moemx})
        if (*p == "-") p->clear();
    // a model path that was given but does not exist is an error, not "synthetic data" (FR-TEST P3-4)
    for (const std::string* p : {&c.models.q4, &c.models.mx, &c.models.moe, &c.models.moemx}) {
        std::error_code ec;
        if (!p->empty() && !std::filesystem::exists(std::filesystem::path(whirl::widen(*p)), ec)) {
            std::printf("whirl-kernel-test: model file not found: %s\n", p->c_str());
            return 2;
        }
    }
    const char* fam_names[] = {"quant", "gemv", "gemm", "attn", "attndq4", "gdn", "moe", "moemx", "moef", "moefuse", "silu", "moeskip", "misc", "attnbench",
                               "gemvh", "gemvhg", "gemvhbench", "gemvhv", "dflash", "ws4", "ws4bench", "ws4g", "ws4gbench", "vision", "gemvk", "attnkgl", "ws4r",
                               "specacc", "specaccz", "e1in", "specaccx", "gdnrep", "w4s", "gemvqw", "gemvqwbench"};  // = fams below
    const bool bench = !bo.families.empty();
    if ((!bo.ggemv_nt.empty() || !bo.ggemv_v.empty()) && bo.families.count("ggemv") == 0) {
        std::printf("whirl-kernel-test: --bench-nt / --bench-v need --bench ggemv\n");
        return usage();
    }
    if (!bench && (!bo.jsonl.empty() || !bo.ab_hsaco.empty())) {
        std::printf("whirl-kernel-test: --jsonl / --ab need --bench\n");
        return usage();
    }
    if (bench && !only.empty()) {
        std::printf("whirl-kernel-test: --bench and --only are exclusive\n");
        return usage();
    }
    if (!bo.ab_hsaco.empty() && !std::filesystem::exists(std::filesystem::path(whirl::widen(bo.ab_hsaco)))) {
        std::printf("whirl-kernel-test: --ab: file not found: %s\n", bo.ab_hsaco.c_str());
        return 2;
    }
    for (const std::string& f : only) {
        bool known = false;
        for (const char* n : fam_names) known = known || f == n;
        if (!known) {
            std::printf("whirl-kernel-test: --only: no family named \"%s\"\n", f.c_str());
            return usage();
        }
    }
    std::string arch;

    try {
        namespace hip = whirl::hip;
        auto have = [](const hip::DeviceInfo& d) {
            for (const hip::EmbeddedObject& o : hip::embeddedObjects())
                if (d.gcn_arch.rfind(o.arch, 0) == 0) return true;
            return false;
        };
        int dev = -1;
        if (!device.empty()) {
            dev = hip::findDevice(device == "8060s" ? "gfx1151" : device == "r9700" ? "gfx1201" : device);
            if (dev < 0) throw std::runtime_error("no device matches '" + device + "'");
        } else {
            for (const hip::DeviceInfo& d : hip::listDevices())
                if (dev < 0 && d.gcn_arch.rfind("gfx1201", 0) == 0 && have(d)) dev = d.index;
            for (const hip::DeviceInfo& d : hip::listDevices())
                if (dev < 0 && have(d)) dev = d.index;
            if (dev < 0) dev = 0;
        }
        hip::setDevice(dev);
        const auto info = hip::describeDevice(dev);
        std::printf("device %d: %s (%s)\n", dev, info.name.c_str(), info.gcn_arch.c_str());
        arch = info.gcn_arch;
        if (require_all && !kt::requiredKernelAbsentOk(arch, "").has_value()) {
            std::printf("whirl-kernel-test: --require-all: no required-kernel list for %s\n", arch.c_str());
            return 2;
        }
        // WHIRL_KT_CODE_OBJECT=<file>: test an externally built code object of the device's family instead of the
        // embedded one (fault-injection builds, e.g. kernels/gfx1151/gemv_h.hip with -DWHIRL_GH_INJECT=1)
        static std::string co_image;  // must outlive the module
        if (const char* co = std::getenv("WHIRL_KT_CODE_OBJECT"); co != nullptr && *co != 0) {
            std::FILE* fp = std::fopen(co, "rb");
            if (fp == nullptr) throw std::runtime_error(std::string("WHIRL_KT_CODE_OBJECT: cannot open ") + co);
            std::fseek(fp, 0, SEEK_END);
            co_image.resize(static_cast<std::size_t>(std::ftell(fp)));
            std::fseek(fp, 0, SEEK_SET);
            const bool ok = std::fread(co_image.data(), 1, co_image.size(), fp) == co_image.size();
            std::fclose(fp);
            if (!ok) throw std::runtime_error(std::string("WHIRL_KT_CODE_OBJECT: cannot read ") + co);
            c.mod = hip::Module::loadData(co_image.data(), hip::archFor(info.gcn_arch));
            std::printf("code object: %s (WHIRL_KT_CODE_OBJECT)\n", co);
        } else {
            c.mod = hip::Module::loadEmbedded();
        }
        // --bench row identity: sha256 of the code object the kernels came from, the device's arch and PCI address
        if (bench) {
            if (!co_image.empty()) {
                bo.code_hash = kt::sha256Hex(co_image.data(), co_image.size());
            } else if (const hip::EmbeddedObject* eo = hip::embeddedObjectFor(hip::archFor(info.gcn_arch))) {
                bo.code_hash = kt::sha256Hex(eo->data, static_cast<std::size_t>(*eo->size));
            }
            if (!bo.ab_hsaco.empty()) {
                std::FILE* fp = std::fopen(bo.ab_hsaco.c_str(), "rb");
                std::vector<char> img;
                if (fp) {
                    std::fseek(fp, 0, SEEK_END);
                    img.resize(static_cast<std::size_t>(std::ftell(fp)));
                    std::fseek(fp, 0, SEEK_SET);
                    if (std::fread(img.data(), 1, img.size(), fp) != img.size()) img.clear();
                    std::fclose(fp);
                }
                bo.code_hash_b = kt::sha256Hex(img.data(), img.size());
            }
            bo.gpu_arch = info.gcn_arch;
            bo.gpu_pci = "pci:" + std::to_string(info.pci_bus) + ":" + std::to_string(info.pci_device);
            bo.tool_ver = std::string(WHIRL_KT_VERSION) + "+ktbench1";
            std::printf("bench: code object sha256 %s, %s %s\n", bo.code_hash.c_str(), bo.gpu_arch.c_str(), bo.gpu_pci.c_str());
        }
        c.k = whirl::kernels::KernelTable::load(c.mod, whirl::KvFormat::f16);
        // gfx1151 stores packed int8 scale words; the CPU references follow the code object
        kt::ref::setXdSum(c.k.caps.xd_sum);
        const auto& cp = c.k.caps;
        std::printf("caps: fp8_gemm %d, kv_q8v %d, kv_q8h %d, gemvw %d, gdn_replay %d, mrope %d, xd_sum %d, attn_group1 %d, draft_window %d\n",
                    cp.fp8_gemm, cp.kv_q8v, cp.kv_q8h, cp.gemvw, cp.gdn_replay, cp.mrope, cp.xd_sum, cp.attn_group1, cp.draft_window);
        c.s = whirl::hip::streamCreate(false);  // blocking: ordered with the null-stream copies / memsets
    } catch (const std::exception& e) {
        std::printf("setup failed: %s\n", e.what());
        return 1;
    }

    struct Fam {
        const char* name;
        void (*run)(kt::Ctx&);
    };
    const Fam fams[] = {{"quant", kt::testQuant}, {"gemv", kt::testGemv}, {"gemm", kt::testGemm}, {"w4s", kt::testW4s},
                        {"attn", kt::testAttn},   {"attndq4", kt::testAttnDq4},   {"gdn", kt::testGdn},   {"moe", kt::testMoe},
                        {"moemx", kt::testMoeMx}, {"moef", kt::testMoeF}, {"moefuse", kt::testMoeFused}, {"silu", kt::testSiluW},
                        {"moeskip", kt::testMoeSkip},  // moeskip: v0252-f5
                        {"misc", kt::testMisc},   {"attnbench", kt::benchAttn},
                        {"gemvh", kt::testGemvh}, {"gemvhg", kt::testGemvhg}, {"gemvhbench", kt::benchGemvh}, {"gemvqw", kt::testGemvqw}, {"gemvqwbench", kt::benchGemvqw}, {"gemvhv", kt::testGemvhv}, {"dflash", kt::testDflash},
                        {"ws4", kt::testAttnWs4}, {"ws4bench", kt::benchAttnWs4},
                        {"ws4g", kt::testAttnWs4g}, {"ws4gbench", kt::benchAttnWs4g},
                        {"vision", kt::testVision}, {"gemvk", kt::testGemvk},  // gemvk: v0251-a6port
                        {"attnkgl", kt::testAttnKgLong},  // attnkgl: v0252-c1acc (on request)
                        {"ws4r", kt::testAttnWs4r},  // ws4r: v0252-ws4r97 (gfx1201 attn_ws4r* == attn_wsplit1 / 2)
                        {"specacc", kt::testSpecAcc}, {"specaccz", kt::testSpecAccZc},  // v0252-e1p1 (specaccz on request)
                        {"e1in", kt::testE1Inputs},  // v0252-e1p1b (E1 device inputs, test_e1_inputs.cpp)
                        {"specaccx", kt::testSpecAccRelax},  // v0252-e1fast (relaxacc on the device, gfx1151)
                        {"gdnrep", kt::testGdnReplay}};  // v0252-gdnrep (replay == snapshot path, test_e1_inputs.cpp)
    if (bench) {
        const auto t0 = std::chrono::steady_clock::now();
        try {
            kt::runBench(c, bo);
        } catch (const std::exception& e) {
            kt::Result r;
            r.family = "bench";
            r.name = std::string("exception: ") + e.what();
            r.pass = false;
            c.rep.add(r);
        }
        std::printf("   (bench: %.1f s)\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    for (const Fam& f : fams) {
        if (bench) break;
        if (!only.empty() && !only.count(f.name)) continue;
        if (only.empty() && (std::string(f.name) == "attnbench" || std::string(f.name) == "gemvhbench" || std::string(f.name) == "gemvqwbench" || std::string(f.name) == "gemvhv" || std::string(f.name) == "ws4bench" || std::string(f.name) == "ws4gbench" || std::string(f.name) == "attnkgl" || std::string(f.name) == "specaccz")) continue;  // timing only / long (attnkgl) / a zero-copy write that may fault (specaccz), on request
        const auto t0 = std::chrono::steady_clock::now();
        std::printf("== %s\n", f.name);
        c.beginFamily(f.name);  // v0252-ktrng: this family's own input stream (kt_seed.h)
        std::fflush(stdout);
        const whirl::hip::leakcount::Snapshot leak0 = whirl::hip::leakcount::snapshot();
        try {
            f.run(c);
            if (inject_leak) {
                (void)whirl::hip::malloc(4096);  // never freed: the leak count must name this family
                inject_leak = false;
            }
        } catch (const std::exception& e) {
            kt::Result r;
            r.family = f.name;
            r.name = std::string("exception: ") + e.what();
            r.pass = false;
            c.rep.add(r);
        }
        if (whirl::hip::leakcount::check(f.name, leak0)) {
            kt::Result r;
            r.family = f.name;
            r.name = "leak check";
            r.note = whirl::hip::leakcount::leaked(leak0, whirl::hip::leakcount::snapshot()) + " still alive (WHIRL_LEAK_CHECK)";
            r.pass = false;
            c.rep.add(r);
        }
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("   (%s: %.1f s)\n", f.name, s);
    }
    int fails = c.rep.summary();
    whirl::hip::streamDestroy(c.s);
    (void)whirl::hip::leakcount::report();  // a leaking family is already a failing check in the summary
    if (c.rep.checks() == 0) {
        std::printf("whirl-kernel-test: 0 checks ran: refusing to report success\n");
        return 2;
    }
    // FR-TEST P3-4: a renamed or unbuilt kernel used to turn its family green as a skip
    int missing = 0;
    for (const auto& s : c.rep.skips()) {
        if (!kt::skipIsMissingKernel(s.why)) continue;
        const bool ok = kt::requiredKernelAbsentOk(arch, s.key()).value_or(false);
        if (require_all && !ok) {
            std::printf("MISSING (required on %s): %s: %s\n", arch.c_str(), s.key().c_str(), s.why.c_str());
            ++missing;
        }
    }
    if (require_all) std::printf("--require-all: %d required kernel(s) missing\n", missing);
    fails += missing;
    return fails ? 1 : 0;
}
