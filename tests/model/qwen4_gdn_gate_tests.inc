// v0252-qwen4-gdn (PLAN V1-171): the DeltaNet output gate - qwen4exp gates the RMS-normed recurrence output with sigmoid(z),
// qwen35 / qwen35moe with silu(z) (llama.cpp b12969 src/models/qwen4exp.cpp:714-724 vs qwen35.cpp:278-287). Checks the CPU
// reference whirl/gdn_gate.h against values computed here in double from the upstream formula, the selection from the
// config, and the kernel-table switch (silu: table untouched; sigmoid: every gate entry -> its twin, fp8 fused norms cleared).
// The llama.cpp dumps in scratch\qwen4_ref hold only linear_attn_out (after the out projection), not the gate's input /
// output, so the reference here is the formula. Host-only. Included by model_tests.cpp after qwen4_ple_tests.inc.
// SPDX-License-Identifier: Apache-2.0

namespace gdn_gate_test {

double refAct(bool sigmoid, double z) {
    const double s = 1.0 / (1.0 + std::exp(-z));
    return sigmoid ? s : z * s;
}

bool relClose(double a, double b, double tol) { return std::fabs(a - b) <= tol * std::max(1.0, std::fabs(b)); }

// a fake kernel table with the members applyTo / sigmoidTwinsComplete touch (distinct non-null handles)
struct FakeK {
    using F = const void*;
    F gdn_gated_norm{}, gdn_step_norm{}, gdn_step_norm_sel{}, gdn_step_norm_rep{}, gated_norm_x16{}, gated_norm_x16h{};
    F gated_norm_x8{}, gated_norm_x8h{}, gated_norm_x8t{}, gated_norm_x8ht{};
    F gdn_gated_norm_sg{}, gdn_step_norm_sg{}, gdn_step_norm_sel_sg{}, gdn_step_norm_rep_sg{}, gated_norm_x16_sg{}, gated_norm_x16h_sg{};
};
FakeK::F h(std::uintptr_t v) { return reinterpret_cast<FakeK::F>(v); }
FakeK fullFake() {
    FakeK k;
    k.gdn_gated_norm = h(1), k.gdn_step_norm = h(2), k.gdn_step_norm_sel = h(3), k.gdn_step_norm_rep = h(4);
    k.gated_norm_x16 = h(5), k.gated_norm_x16h = h(6), k.gated_norm_x8 = h(7), k.gated_norm_x8h = h(8), k.gated_norm_x8t = h(9),
    k.gated_norm_x8ht = h(10);
    k.gdn_gated_norm_sg = h(11), k.gdn_step_norm_sg = h(12), k.gdn_step_norm_sel_sg = h(13), k.gdn_step_norm_rep_sg = h(14);
    k.gated_norm_x16_sg = h(15), k.gated_norm_x16h_sg = h(16);
    return k;
}

}  // namespace gdn_gate_test

void testQwen4GdnGate() {
    namespace gg = whirl::gdn_gate;
    using gdn_gate_test::refAct;
    using gdn_gate_test::relClose;

    // 1. selection: qwen4exp -> sigmoid, qwen35 / qwen35moe -> silu
    {
        const Qwen4Tiny m;
        const std::vector<std::uint8_t> img = m.build();
        const q::Config c = q::Config::fromGguf(gguf::File::parse(img));
        check(gg::gateOf(c) == gg::Gate::sigmoid, "gdn gate: qwen4exp config selects the sigmoid output gate");
        for (bool moe : {false, true}) {
            const TinyModel t(moe);
            const std::vector<std::uint8_t> im = t.build();
            const q::Config cq = q::Config::fromGguf(gguf::File::parse(im));
            check(gg::gateOf(cq) == gg::Gate::silu,
                  moe ? "gdn gate: qwen35moe config keeps the silu output gate" : "gdn gate: qwen35 config keeps the silu output gate");
        }
    }

    // 2. the gate value against double, and the difference pinned at known points
    {
        bool ok_sg = true, ok_si = true;
        for (float z : {-20.0f, -6.5f, -1.0f, -0.25f, 0.0f, 0.3f, 1.0f, 2.75f, 9.0f, 20.0f}) {
            ok_sg = ok_sg && relClose(gg::act(gg::Gate::sigmoid, z), refAct(true, z), 1e-6);
            ok_si = ok_si && relClose(gg::act(gg::Gate::silu, z), refAct(false, z), 1e-6);
        }
        check(ok_sg, "gdn gate: sigmoid act == 1 / (1 + e^-z) (double, rel 1e-6)");
        check(ok_si, "gdn gate: silu act == z / (1 + e^-z) (double, rel 1e-6)");
        check(gg::act(gg::Gate::sigmoid, 0.0f) == 0.5f && gg::act(gg::Gate::silu, 0.0f) == 0.0f,
              "gdn gate: at z = 0 sigmoid gives 0.5 and silu 0 (the two gates differ)");
    }

    // 3. the gated norm (3 heads of 128) against the upstream formula in double, both gates; outputs differ between gates
    {
        constexpr std::uint32_t NH = 3, DV = 128;
        constexpr float eps = 1e-6f;
        hc_test::Lcg g{777};
        const std::vector<float> o = hc_test::fill(g, NH * DV, 2.0f);
        const std::vector<float> z = hc_test::fill(g, NH * DV, 6.0f);
        const std::vector<float> w = hc_test::fill(g, DV, 0.5f, 1.0f);
        for (bool sig : {true, false}) {
            std::vector<float> out(NH * DV, -9.0f);
            gg::gatedNorm(sig ? gg::Gate::sigmoid : gg::Gate::silu, o.data(), z.data(), w.data(), NH, DV, eps, out.data());
            bool ok = true;
            for (std::uint32_t hh = 0; hh < NH; ++hh) {
                double ss = 0;
                for (std::uint32_t j = 0; j < DV; ++j) ss += static_cast<double>(o[hh * DV + j]) * o[hh * DV + j];
                const double r = 1.0 / std::sqrt(ss / DV + eps);
                for (std::uint32_t j = 0; j < DV; ++j) {
                    const double e = o[hh * DV + j] * r * w[j] * refAct(sig, z[hh * DV + j]);
                    ok = ok && std::fabs(out[hh * DV + j] - e) <= 1e-5 * std::max(1.0, std::fabs(e));
                }
            }
            check(ok, sig ? "gdn gate: gatedNorm sigmoid == rmsnorm(o) * w * sigmoid(z) (double reference)"
                          : "gdn gate: gatedNorm silu == rmsnorm(o) * w * silu(z) (double reference)");
        }
        std::vector<float> a(NH * DV), b(NH * DV);
        gg::gatedNorm(gg::Gate::sigmoid, o.data(), z.data(), w.data(), NH, DV, eps, a.data());
        gg::gatedNorm(gg::Gate::silu, o.data(), z.data(), w.data(), NH, DV, eps, b.data());
        check(std::memcmp(a.data(), b.data(), a.size() * 4) != 0, "gdn gate: sigmoid and silu gated norms differ");
    }

    // 4. the kernel-table switch
    {
        using gdn_gate_test::FakeK;
        using gdn_gate_test::h;
        const FakeK ref = gdn_gate_test::fullFake();
        FakeK k = ref;
        gg::applyTo(k, gg::Gate::silu);
        check(std::memcmp(&k, &ref, sizeof(FakeK)) == 0, "gdn gate: silu leaves the kernel table untouched (qwen35 / qwen35moe)");
        gg::applyTo(k, gg::Gate::sigmoid);
        check(k.gdn_gated_norm == h(11) && k.gdn_step_norm == h(12) && k.gdn_step_norm_sel == h(13) && k.gdn_step_norm_rep == h(14) &&
                  k.gated_norm_x16 == h(15) && k.gated_norm_x16h == h(16),
              "gdn gate: sigmoid replaces every gate entry by its twin");
        check(k.gated_norm_x8 == nullptr && k.gated_norm_x8h == nullptr && k.gated_norm_x8t == nullptr && k.gated_norm_x8ht == nullptr,
              "gdn gate: sigmoid clears the fp8 fused gated norms (no twins)");
        check(gg::sigmoidTwinsComplete(ref), "gdn gate: a table with every twin is complete");
        FakeK miss = ref;
        miss.gdn_step_norm_sg = nullptr;
        check(!gg::sigmoidTwinsComplete(miss), "gdn gate: a missing decode step twin is reported");
        miss = ref;
        miss.gdn_step_norm_sel_sg = nullptr;
        check(!gg::sigmoidTwinsComplete(miss), "gdn gate: a missing select step twin (select entry present) is reported");
        miss.gdn_step_norm_sel = nullptr;
        check(gg::sigmoidTwinsComplete(miss), "gdn gate: no select entry needs no select twin");
    }
}
