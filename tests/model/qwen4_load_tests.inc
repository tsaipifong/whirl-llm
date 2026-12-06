// v0252-qwen4-load (PLAN V1-165 prerequisite): the qwen4exp load decisions of Model::load (src/model/qwen35/qwen4_load.h):
// the mode's n-gram table precision and file, the table precision check, the context cap at qsa::denseLimit, drafting off;
// qwen35 / qwen35moe configs take none of it. Host-only (no GPU, no table upload); the optional real-file part maps the
// file headers only (WHIRL_TEST_QWEN4_GGUF + WHIRL_TEST_QWEN4_NGRAM_Q8 / WHIRL_TEST_QWEN4_NGRAM_Q4).
// Included by model_tests.cpp after qwen4_qsa_tests.inc (uses Qwen4Tiny, TinyModel, check).
// SPDX-License-Identifier: Apache-2.0

#include "model/qwen35/qwen4_load.h"

std::string q4loadEnv(const char* k) {
    char* v = nullptr;
    std::size_t n = 0;
    std::string r;
    if (_dupenv_s(&v, &n, k) == 0 && v != nullptr) {
        r = v;
        std::free(v);
    }
    return r;
}

void testQwen4Load() {
    namespace nu = whirl::numerics;
    namespace ng = whirl::ngram;
    namespace L = whirl::qwen35::q4load;
    using P = nu::NgramPrec;
    auto codeOf = [](const std::function<void()>& fn) -> std::string {
        try {
            fn();
        } catch (const q::ModelError& e) {
            return e.code() + "|" + e.what();
        } catch (const std::exception& e) {
            return std::string("other|") + e.what();
        }
        return {};
    };

    const Qwen4Tiny m4;
    const std::vector<std::uint8_t> img4 = m4.build();
    const q::Config c4 = q::Config::fromGguf(gguf::File::parse(img4));
    q::Config big = c4;  // the Qwen4-35B-A3B QSA shape (top_k 2048, ratio 4)
    big.q4.idx_top_k = 2048;
    big.q4.compress = 4;

    // 1. the mode -> table precision (Sir Pifeng 2026-12-05: precise and balance read Q8_0, fast reads the 4-bit table)
    check(L::ngramWant(nu::parseMode("precise", "test")) == P::q8, "qwen4 load: precise reads the Q8_0 n-gram table");
    check(L::ngramWant(nu::parseMode("balance", "test")) == P::q8, "qwen4 load: balance reads the Q8_0 n-gram table");
    check(L::ngramWant(nu::parseMode("fast", "test")) == P::q4, "qwen4 load: fast reads the 4-bit n-gram table");
    {
        nu::Request r = nu::parseMode("balance", "test");
        r.custom = true;
        r.items |= nu::bit(nu::Item::ngram4);
        check(L::ngramWant(r) == P::q4, "qwen4 load: an explicit item list with ngram4 reads the 4-bit table");
        r.items &= ~nu::bit(nu::Item::ngram4);
        r.mode = nu::Mode::fast;
        check(L::ngramWant(r) == P::q8, "qwen4 load: an explicit fast item list without ngram4 reads the Q8_0 table");
    }

    // 2. the file by mode: accepted when the mode's table is given, refused with a clear message otherwise
    const ng::Files both{"q8.gguf", "q4.gguf"}, only8{"q8.gguf", ""}, only4{"", "q4.gguf"}, none{};
    try {  // (a refusal here is a failed check, not an aborted test run)
        const ng::Choice cp = L::tableChoice(nu::parseMode("precise", "test"), both);
        check(cp.path == "q8.gguf" && cp.prec == P::q8 && cp.note.empty(), "qwen4 load: precise with both files takes --ngram");
        const ng::Choice cb = L::tableChoice(nu::parseMode("balance", "test"), only8);
        check(cb.path == "q8.gguf" && cb.prec == P::q8, "qwen4 load: balance takes --ngram");
        const ng::Choice cf = L::tableChoice(nu::parseMode("fast", "test"), both);
        check(cf.path == "q4.gguf" && cf.prec == P::q4 && cf.note.empty(), "qwen4 load: fast with both files takes --ngram-fast");
        const ng::Choice cf8 = L::tableChoice(nu::parseMode("fast", "test"), only8);
        check(cf8.path == "q8.gguf" && cf8.prec == P::q8 && !cf8.note.empty(), "qwen4 load: fast with only --ngram reads Q8_0 and says so");
        const ng::Choice cf4 = L::tableChoice(nu::parseMode("fast", "test"), only4);
        check(cf4.path == "q4.gguf" && cf4.prec == P::q4, "qwen4 load: fast with only --ngram-fast takes it");
    } catch (const std::exception& e) {
        check(false, std::string("qwen4 load: a table choice that must be accepted was refused: ") + e.what());
    }
    for (const char* mode : {"precise", "balance", "fast"}) {
        const std::string e = codeOf([&] { (void)L::tableChoice(nu::parseMode(mode, "test"), none); });
        check(e.rfind("NgramTable|", 0) == 0 && e.find("--ngram") != std::string::npos,
              std::string("qwen4 load: no table file refused (NgramTable, names --ngram): ") + mode);
    }
    for (const char* mode : {"precise", "balance"}) {
        const std::string e = codeOf([&] { (void)L::tableChoice(nu::parseMode(mode, "test"), only4); });
        check(e.rfind("NgramTable|", 0) == 0 && e.find("Q8_0") != std::string::npos,
              std::string("qwen4 load: only the 4-bit table refused (needs Q8_0): ") + mode);
    }

    // 3. the file's precision against the mode's choice
    {
        ng::TableInfo t8, t4;
        t8.type = gguf::GgmlType::q8_0;
        t4.type = gguf::GgmlType::iq4_nl;
        const ng::Choice want8{"x.gguf", P::q8, {}}, want4{"y.gguf", P::q4, {}};
        check(codeOf([&] { L::tableCheck(want8, t8); }).empty(), "qwen4 load: a Q8_0 table as --ngram accepted");
        check(codeOf([&] { L::tableCheck(want4, t4); }).empty(), "qwen4 load: an IQ4_NL table as --ngram-fast accepted");
        const std::string e84 = codeOf([&] { L::tableCheck(want8, t4); });
        check(e84.rfind("NgramTable|", 0) == 0 && e84.find("--ngram-fast") != std::string::npos,
              "qwen4 load: a 4-bit table given as --ngram refused (wrong precision for precise / balance)");
        const std::string e48 = codeOf([&] { L::tableCheck(want4, t8); });
        check(e48.rfind("NgramTable|", 0) == 0 && e48.find("4-bit") != std::string::npos,
              "qwen4 load: a Q8_0 table given as --ngram-fast refused (wrong precision for fast)");
    }

    // 4. the context cap at the dense limit
    {
        std::string note;
        check(L::ctxCap(big, 4096, &note) == 2051 && note.find("2051") != std::string::npos && note.find("4096") != std::string::npos,
              "qwen4 load: context 4096 capped at the dense limit 2051 with a load note");
        note.clear();
        check(L::ctxCap(big, 2051, &note) == 2051 && note.empty(), "qwen4 load: context 2051 kept, no note");
        check(L::ctxCap(big, 1024, &note) == 1024 && note.empty(), "qwen4 load: context 1024 kept");
        check(L::ctxCap(big, 0, &note) == 0 && note.empty(), "qwen4 load: context 0 (allocated later) kept");
        check(L::ctxCap(c4, 100) == whirl::qsa::denseLimit(c4), "qwen4 load: tiny config capped at its own dense limit");
    }

    // 5. drafting off on qwen4exp; 6. qwen35 / qwen35moe untouched
    check(L::active(c4) && L::draftingOff(c4) && !L::dflashRefusal(c4).empty(),
          "qwen4 load: qwen4exp is wired, DFlash2 drafting off, --draft dflash refused");
    // v0252-qwen4-mtppf (PLAN V1-173): the load note no longer claims "MTP drafting on" (also printed with WHIRL_MTP=0); it says
    // the block is loaded and names WHIRL_MTP=0
    check(L::mtpNote(true).find("MTP drafting on") == std::string::npos && L::mtpNote(true).find("WHIRL_MTP=0") != std::string::npos &&
              L::mtpNote(true).find("MTP block loaded") != std::string::npos,
          "qwen4 load: the note says the MTP block is loaded and names WHIRL_MTP=0");
    check(L::mtpNote(false).find("no MTP block") != std::string::npos, "qwen4 load: a file without a nextn block says so");
    for (bool moe : {false, true}) {
        const TinyModel t(moe);
        const std::vector<std::uint8_t> im = t.build();
        const q::Config cq = q::Config::fromGguf(gguf::File::parse(im));
        const char* nm = moe ? "qwen35moe" : "qwen35";
        check(!L::active(cq) && !L::draftingOff(cq) && L::dflashRefusal(cq).empty(),
              std::string("qwen4 load: a ") + nm + " config takes no qwen4exp load step (drafting unchanged)");
        std::string note;
        check(L::ctxCap(cq, 262144, &note) == 262144 && note.empty(), std::string("qwen4 load: a ") + nm + " context is not capped");
    }

    // 7. (optional) the real model file and tables: headers only (mmap); each mode's table opens and passes its check
    const std::string mpath = q4loadEnv("WHIRL_TEST_QWEN4_GGUF");
    const std::string t8p = q4loadEnv("WHIRL_TEST_QWEN4_NGRAM_Q8"), t4p = q4loadEnv("WHIRL_TEST_QWEN4_NGRAM_Q4");
    if (!mpath.empty() && !t8p.empty() && !t4p.empty()) {
        const gguf::File mf = gguf::File::open(mpath);
        const q::Config cr = q::Config::fromGguf(mf);
        check(L::active(cr) && whirl::qsa::denseLimit(cr) == 2051, "qwen4 load (real): qwen4exp, dense limit 2051");
        const ng::HashParams hp = ng::hashParamsOf(cr.q4);
        const ng::Files fr{t8p, t4p};
        for (const char* mode : {"precise", "balance", "fast"}) {
            const ng::Choice c = L::tableChoice(nu::parseMode(mode, "test"), fr);
            const ng::Table tb = ng::Table::open(c.path, hp);
            check(codeOf([&] { L::tableCheck(c, tb.info()); }).empty(), std::string("qwen4 load (real): the table of ") + mode + " opens and checks");
        }
        const ng::Table t4 = ng::Table::open(t4p, hp);
        check(codeOf([&] { L::tableCheck(L::tableChoice(nu::parseMode("balance", "test"), ng::Files{t4p, ""}), t4.info()); })
                      .rfind("NgramTable|", 0) == 0,
              "qwen4 load (real): the IQ4_NL table given as --ngram refused in balance");
    }
}
