#pragma once

// Shared by suites that include the Slice 3 synthetic fixtures.
namespace {
// The synthetic base model plus one trailing MTP block (blk.4): QSA with the
// Block-4 indexer and separate attn_q / attn_k / attn_v, MoE with separate
// gate / up experts, merged hc_*_down_inject, nextn.{enorm, hnorm, eh_proj,
// hc_head_{norm,down,up}} -- the 30 tensors of the real MTP GGUF's blk.40.
SynthModel& s10_mtp_model() {
    static SynthModel sm;
    static bool init = false;
    if (init) return sm;
    init = true;
    using namespace synth;
    sm = synth_model();
    Rng r(20261210);
    const std::string b = "blk.4.";
    for (const char* which : {"hc_attn", "hc_ffn"}) {
        const std::string p = b + which;
        sm.vec(p + "_norm.weight", kHD, 0.5f, 1.5f, r);
        sm.mat(p + "_down.weight", GGMLType::Q4_K, kHD, kLr, r, 5);
        sm.mat(p + "_inject.weight", GGMLType::Q4_K, kHD, kHc, r, 5);
        sm.mat(p + "_up.weight", GGMLType::Q8_0, kLr, kHD, r, 1);
    }
    sm.mat(b + "attn_q.weight", GGMLType::Q4_K, kN, 2 * kHeads * kHdim, r, 3);
    sm.mat(b + "attn_k.weight", GGMLType::Q4_K, kN, kKv * kHdim, r, 3);
    sm.mat(b + "attn_v.weight", GGMLType::Q6_K, kN, kKv * kHdim, r, 3);
    sm.vec(b + "attn_q_norm.weight", kHdim, 0.5f, 1.5f, r);
    sm.vec(b + "attn_k_norm.weight", kHdim, 0.5f, 1.5f, r);
    sm.mat(b + "attn_output.weight", GGMLType::Q5_K, kHeads * kHdim, kN, r, 4);
    sm.mat(b + "indexer.q_proj.weight", GGMLType::Q8_0, kN, kIdxH * kIdxD, r, 3);
    sm.mat(b + "indexer.k_proj.weight", GGMLType::Q8_0, kN, kIdxD, r, 3);
    sm.vec(b + "indexer.q_norm.weight", kIdxD, 0.5f, 1.5f, r);
    sm.vec(b + "indexer.k_norm.weight", kIdxD, 0.5f, 1.5f, r);
    sm.mat(b + "ffn_gate_inp.weight", GGMLType::F32, kN, kE, r, 1);
    sm.mat(b + "ffn_gate_exps.weight", GGMLType::Q4_K, kN, kFf * kE, r, 3);
    sm.mat(b + "ffn_up_exps.weight", GGMLType::Q4_K, kN, kFf * kE, r, 3);
    sm.mat(b + "ffn_down_exps.weight", GGMLType::IQ4_XS, kFf, kN * kE, r, 4);
    sm.mat(b + "ffn_gate_inp_shexp.weight", GGMLType::F32, kN, 1, r, 3);
    sm.mat(b + "ffn_gate_shexp.weight", GGMLType::Q8_0, kN, kFfSh, r, 3);
    sm.mat(b + "ffn_up_shexp.weight", GGMLType::Q8_0, kN, kFfSh, r, 3);
    sm.mat(b + "ffn_down_shexp.weight", GGMLType::Q6_K, kFfSh, kN, r, 4);
    sm.vec(b + "nextn.enorm.weight", kN, 0.5f, 1.5f, r);
    sm.vec(b + "nextn.hnorm.weight", kHD, 0.5f, 1.5f, r);
    sm.mat(b + "nextn.eh_proj.weight", GGMLType::Q8_0, 2 * kN, kN, r, 2);
    sm.vec(b + "nextn.hc_head_norm.weight", kHD, 0.5f, 1.5f, r);
    sm.mat(b + "nextn.hc_head_down.weight", GGMLType::Q4_K, kHD, kLr, r, 5);
    sm.mat(b + "nextn.hc_head_up.weight", GGMLType::Q8_0, kLr, kHD, r, 1);
    return sm;
}

std::vector<TSpec> s10_mtp_tensors(const SynthModel& sm, bool drop_enorm = false) {
    using namespace synth;
    std::vector<TSpec> ts = sm.tensors(BuildOpts());
    auto t2 = [&](const std::string& name, const TW& w) {
        ts.push_back({name, {w.in, w.out}, static_cast<uint32_t>(w.t), w.raw});
    };
    auto t3 = [&](const std::string& name, const TW& w) {
        ts.push_back({name, {w.in, w.out / kE, kE}, static_cast<uint32_t>(w.t), w.raw});
    };
    auto vf = [&](const std::string& name, const std::vector<uint64_t>& ne, const std::vector<float>& x) {
        std::vector<uint8_t> raw(x.size() * 4);
        std::memcpy(raw.data(), x.data(), raw.size());
        ts.push_back({name, ne, 0u, raw});
    };
    const std::string b = "blk.4.";
    auto M = [&](const std::string& n) -> const TW& { return sm.m.at(b + n); };
    auto V = [&](const std::string& n) -> const std::vector<float>& { return sm.v.at(b + n); };
    for (const char* which : {"hc_attn", "hc_ffn"}) {
        const std::string p = which;
        vf(b + p + "_norm.weight", {kN * kHc}, V(p + "_norm.weight"));
        t2(b + p + "_down_inject.weight", TW::concat(M(p + "_down.weight"), M(p + "_inject.weight")));
        t2(b + p + "_up.weight", M(p + "_up.weight"));
    }
    t2(b + "attn_q.weight", M("attn_q.weight"));
    t2(b + "attn_k.weight", M("attn_k.weight"));
    t2(b + "attn_v.weight", M("attn_v.weight"));
    vf(b + "attn_q_norm.weight", {kHdim}, V("attn_q_norm.weight"));
    vf(b + "attn_k_norm.weight", {kHdim}, V("attn_k_norm.weight"));
    t2(b + "attn_output.weight", M("attn_output.weight"));
    t2(b + "indexer.q_proj.weight", M("indexer.q_proj.weight"));
    t2(b + "indexer.k_proj.weight", M("indexer.k_proj.weight"));
    vf(b + "indexer.q_norm.weight", {kIdxD}, V("indexer.q_norm.weight"));
    vf(b + "indexer.k_norm.weight", {kIdxD}, V("indexer.k_norm.weight"));
    t2(b + "ffn_gate_inp.weight", M("ffn_gate_inp.weight"));
    t3(b + "ffn_gate_exps.weight", M("ffn_gate_exps.weight"));
    t3(b + "ffn_up_exps.weight", M("ffn_up_exps.weight"));
    t3(b + "ffn_down_exps.weight", M("ffn_down_exps.weight"));
    vf(b + "ffn_gate_inp_shexp.weight", {kN}, M("ffn_gate_inp_shexp.weight").deq);
    t2(b + "ffn_gate_shexp.weight", M("ffn_gate_shexp.weight"));
    t2(b + "ffn_up_shexp.weight", M("ffn_up_shexp.weight"));
    t2(b + "ffn_down_shexp.weight", M("ffn_down_shexp.weight"));
    if (!drop_enorm) vf(b + "nextn.enorm.weight", {kN}, V("nextn.enorm.weight"));
    vf(b + "nextn.hnorm.weight", {kHD}, V("nextn.hnorm.weight"));
    t2(b + "nextn.eh_proj.weight", M("nextn.eh_proj.weight"));
    vf(b + "nextn.hc_head_norm.weight", {kHD}, V("nextn.hc_head_norm.weight"));
    t2(b + "nextn.hc_head_down.weight", M("nextn.hc_head_down.weight"));
    t2(b + "nextn.hc_head_up.weight", M("nextn.hc_head_up.weight"));
    return ts;
}

std::vector<KV> s10_mtp_kvs() {
    BuildOpts o;
    o.block_count = 5;
    auto kvs = synth_model().kvs(o);
    kvs.push_back(kv_u32("qwen4exp.nextn_predict_layers", 1));
    kvs.push_back(kv_arr_u32("qwen4exp.attention.recurrent_layers", {1, 1, 1, 0, 0}));
    return replace_kv(kvs, kv_arr_u32("qwen4exp.attention.compress_ratios", {0, 0, 0, synth::kRatio, synth::kRatio}));
}

std::string g_mtp_path;

void s10_ensure_mtp() {
    if (!g_mtp_path.empty()) return;
    ensure_synth_files();
    g_mtp_path = tmp_path("s10_mtp.gguf");
    write_file(g_mtp_path, build_gguf(s10_mtp_kvs(), s10_mtp_tensors(s10_mtp_model())));
}
}  // namespace
