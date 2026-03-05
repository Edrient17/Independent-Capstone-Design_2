#pragma once
#include <seal/seal.h>
#include <vector>
#include <string>
#include <numeric>
#include <chrono>
#include <cmath>
#include "utils.hpp"

// ========== SIMD 레이아웃 ==========
struct HeSimdLayout {
    size_t d = 0;      // feature 수
    size_t L = 0;      // next_pow2(d)
    size_t S = 0;      // slot_count
    size_t Bmax = 0;   // 동시 처리 가능한 최대 샘플 수 (S / L)
};

static inline size_t next_pow2(size_t x) {
    size_t p = 1;
    while (p < x) p <<= 1;
    return p;
}

static inline HeSimdLayout make_layout(const seal::CKKSEncoder& enc, size_t d) {
    HeSimdLayout t;
    t.d = d;
    t.L = next_pow2(d);
    t.S = enc.slot_count();
    t.Bmax = t.S / t.L;
    return t;
}

// ========== 평문/상수 캐시 ==========
struct HeCachedPlains {
    // 최상위 레벨(parms_id)에서 encode 된 평문들
    seal::Plaintext pw_base; // packed weights
    seal::Plaintext pb_base; // packed bias
    seal::Plaintext c0_base, c1_base, c3_base; // poly coeffs (base level)
    seal::parms_id_type base_pid{}; // 캐시의 parms_id
    double target_scale = 0.0;
    size_t B = 0; // 배치 크기

    // --- pre-switched 계수 ---
    bool coeffs_inited = false;
    seal::Plaintext c0_lvl;   // 실제 sigmoid에서 사용할 레벨의 c0
    seal::Plaintext c1_lvl;   // 실제 sigmoid에서 사용할 레벨의 c1
    seal::Plaintext c3_lvl;   // 실제 sigmoid에서 사용할 레벨의 c3
};

static inline void build_weight_bias_plain_vectors(
    const HeSimdLayout& lay, size_t B,
    const std::vector<double>& w, double b,
    std::vector<double>& wpack, std::vector<double>& bpack)
{
    wpack.assign(lay.S, 0.0);
    bpack.assign(lay.S, 0.0);
    for (size_t j = 0; j < lay.d; ++j) {
        size_t base = j * B;
        for (size_t k = 0; k < B; ++k) {
            size_t idx = base + k;
            wpack[idx] = w[j];
            bpack[idx] = b;
        }
    }
}

static inline HeCachedPlains make_cached_plains(
    const seal::SEALContext& ctx, const HeSimdLayout& lay,
    const std::vector<double>& w, double b, size_t B,
    seal::CKKSEncoder& enc, double TARGET_SCALE)
{
    using namespace seal;
    HeCachedPlains C;
    C.B = B;
    C.target_scale = TARGET_SCALE;

    // 최상위 레벨 parms_id
    auto pid = ctx.first_context_data()->parms_id();
    C.base_pid = pid;

    std::vector<double> wpack, bpack;
    build_weight_bias_plain_vectors(lay, B, w, b, wpack, bpack);

    enc.encode(wpack, pid, TARGET_SCALE, C.pw_base);
    enc.encode(bpack, pid, TARGET_SCALE, C.pb_base);

    enc.encode(0.5, pid, TARGET_SCALE, C.c0_base);
    enc.encode(0.197, pid, TARGET_SCALE, C.c1_base);
    enc.encode(-0.004, pid, TARGET_SCALE, C.c3_base);

    C.coeffs_inited = false;

    return C;
}

// 필요 회전 스텝 계산
static inline std::vector<int> simd_rotation_steps(const HeSimdLayout& lay, size_t B) {
    std::vector<int> steps;
    for (size_t step = 1; step < lay.L; step <<= 1)
        steps.push_back(int(step * B));
    return steps;
}

// 배치 X를 슬롯에 패킹
static inline void pack_batch_X(const HeSimdLayout& lay, size_t B,
    const std::vector<std::vector<double>>& Xbatch,
    std::vector<double>& xpack)
{
    xpack.assign(lay.S, 0.0);
    size_t B_used = Xbatch.size();
    for (size_t k = 0; k < B_used; ++k) {
        const auto& x = Xbatch[k];
        for (size_t j = 0; j < lay.d; ++j) {
            size_t idx = j * B + k;
            xpack[idx] = x[j];
        }
    }
}

// ========== 다항 시그모이드 ==========
static inline void poly_sigmoid_deg3_cached(
    const seal::SEALContext& ctx, seal::Evaluator& eval, seal::CKKSEncoder& enc,
    const seal::RelinKeys& rk, HeCachedPlains& C,
    seal::Ciphertext& z)
{
    using namespace seal;
    const double S = C.target_scale;

    // z^2
    Ciphertext z2;
    eval.multiply(z, z, z2);
    eval.relinearize_inplace(z2, rk);
    eval.rescale_to_next_inplace(z2);
    z2.scale() = S;

    // z^3
    if (z.parms_id() != z2.parms_id())
        eval.mod_switch_to_inplace(z, z2.parms_id());
    z.scale() = S;

    Ciphertext z3;
    eval.multiply(z, z2, z3);
    eval.relinearize_inplace(z3, rk);
    eval.rescale_to_next_inplace(z3);
    z3.scale() = S;

    // --- c1, c3: z3의 레벨에 맞춰 한 번만 mod-switch ---
    Plaintext c1, c3;
    if (!C.coeffs_inited) {
        c1 = C.c1_base;
        c3 = C.c3_base;
        eval.mod_switch_to_inplace(c1, z3.parms_id());
        eval.mod_switch_to_inplace(c3, z3.parms_id());
        C.c1_lvl = c1;
        C.c3_lvl = c3;
    }
    else {
        c1 = C.c1_lvl;
        c3 = C.c3_lvl;
    }

    // 0.197*z
    if (z.parms_id() != z3.parms_id())
        eval.mod_switch_to_inplace(z, z3.parms_id());
    z.scale() = S;

    Ciphertext lin;
    eval.multiply_plain(z, c1, lin);
    eval.relinearize_inplace(lin, rk);
    eval.rescale_to_next_inplace(lin);
    lin.scale() = S;

    // -0.004*z^3
    Ciphertext cubic;
    eval.multiply_plain(z3, c3, cubic);
    eval.relinearize_inplace(cubic, rk);
    eval.rescale_to_next_inplace(cubic);
    cubic.scale() = S;

    if (lin.parms_id() != cubic.parms_id())
        eval.mod_switch_to_inplace(lin, cubic.parms_id());
    lin.scale() = S;
    eval.add_inplace(lin, cubic);

    Plaintext c0;
    if (!C.coeffs_inited) {
        c0 = C.c0_base;
        eval.mod_switch_to_inplace(c0, lin.parms_id());
        C.c0_lvl = c0;
        C.coeffs_inited = true;
    }
    else {
        c0 = C.c0_lvl;
    }

    eval.add_plain_inplace(lin, c0);
    z = lin;
}

// ========== SIMD 예측==========
static inline std::vector<double> he_predict_batch_simd_cached(
    const seal::SEALContext& ctx, const HeSimdLayout& lay,
    const std::vector<std::vector<double>>& Xbatch, size_t B_used,
    HeCachedPlains& C,
    seal::Encryptor& encp, seal::Decryptor& decp,
    seal::Evaluator& eval, seal::CKKSEncoder& enc,
    const seal::GaloisKeys& gk, const seal::RelinKeys& rk)
{
    using namespace seal;
    const double S = C.target_scale;

    // 1) X 패킹/암호화
    std::vector<double> xpack;
    pack_batch_X(lay, C.B, Xbatch, xpack);
    Plaintext px;
    enc.encode(xpack, S, px);
    Ciphertext cx;
    encp.encrypt(px, cx);

    // 2) packed weights
    Plaintext pw = C.pw_base;
    if (pw.parms_id() != cx.parms_id())
        eval.mod_switch_to_inplace(pw, cx.parms_id());

    // 3) 원소별 곱 → rescale → 정규화
    Ciphertext prod;
    eval.multiply_plain(cx, pw, prod);
    eval.relinearize_inplace(prod, rk);
    eval.rescale_to_next_inplace(prod);
    prod.scale() = S;

    // 4) fold-sum
    for (size_t step = 1; step < lay.L; step <<= 1) {
        Ciphertext r;
        eval.rotate_vector(prod, int(step * C.B), gk, r);
        if (r.parms_id() != prod.parms_id())
            eval.mod_switch_to_inplace(r, prod.parms_id());
        r.scale() = S;
        eval.add_inplace(prod, r);
    }

    // 5) +bias
    Plaintext pb = C.pb_base;
    if (pb.parms_id() != prod.parms_id())
        eval.mod_switch_to_inplace(pb, prod.parms_id());
    eval.add_plain_inplace(prod, pb);

    // 6) poly sigmoid
    poly_sigmoid_deg3_cached(ctx, eval, enc, rk, C, prod);

    // 7) 복호/슬롯에서 lane head 추출 (k=0..B_used-1)
    Plaintext out; dexplicit:
    decp.decrypt(prod, out);
    std::vector<double> dec;
    enc.decode(out, dec);
    std::vector<double> probs(B_used);
    for (size_t k = 0; k < B_used; ++k) {
        double p = dec[k];
        if (p < 0) p = 0;
        if (p > 1) p = 1;
        probs[k] = p;
    }
    return probs;
}

// ========== 데이터셋 전체 평가 ==========
struct He3Metrics {
    double accuracy = 0, avg_ms = 0, min_ms = 0, max_ms = 0;
    size_t batch = 0;
};

static inline He3Metrics he_eval_dataset_simd_cached(
    const seal::SEALContext& ctx, const HeSimdLayout& lay,
    const Dataset& ds, HeCachedPlains& C,
    seal::Encryptor& encp, seal::Decryptor& decp,
    seal::Evaluator& eval, seal::CKKSEncoder& enc,
    const seal::GaloisKeys& gk, const seal::RelinKeys& rk)
{
    using namespace std::chrono;
    size_t correct = 0;
    std::vector<double> times;
    times.reserve((ds.n + C.B - 1) / C.B);

    size_t i = 0;
    while (i < ds.n) {
        size_t B_used = std::min(C.B, ds.n - i);
        std::vector<std::vector<double>> Xbatch(B_used);
        for (size_t k = 0; k < B_used; ++k)
            Xbatch[k] = ds.X[i + k];

        auto t0 = high_resolution_clock::now();
        auto probs = he_predict_batch_simd_cached(
            ctx, lay, Xbatch, B_used, C, encp, decp, eval, enc, gk, rk);
        auto t1 = high_resolution_clock::now();
        double ms = duration<double, std::milli>(t1 - t0).count();
        times.push_back(ms);

        for (size_t k = 0; k < B_used; ++k) {
            int pred = (probs[k] >= 0.5) ? 1 : 0;
            correct += (pred == ds.y[i + k]);
        }
        i += B_used;
    }

    He3Metrics m;
    m.batch = C.B;
    m.accuracy = double(correct) / ds.n;
    m.min_ms = *std::min_element(times.begin(), times.end());
    m.max_ms = *std::max_element(times.begin(), times.end());
    m.avg_ms = std::accumulate(times.begin(), times.end(), 0.0) / times.size();
    return m;
}
