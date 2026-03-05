// he_eval13.hpp
#pragma once
#include <seal/seal.h>
#include <vector>
#include <string>
#include <numeric>
#include <chrono>
#include "utils.hpp"

// ======== SIMD 레이아웃 ========
struct HeSimdLayout13 {
    size_t d = 0;     // feature 수
    size_t L = 0;     // 논리 길이 = d
    size_t S = 0;     // slot_count
    size_t Bmax = 0;  // 동시 처리 가능한 최대 샘플 수 = S / d
};

static inline HeSimdLayout13 make_layout13(const seal::CKKSEncoder& enc, size_t d) {
    HeSimdLayout13 t;
    t.d = d;                  
    t.L = d;                  
    t.S = enc.slot_count();   
    t.Bmax = t.S / t.d;       
    return t;
}

// ======== 평문/상수 캐시 (lo/hi 분리) ========
struct HeCachedPlains13 {
    // 가중치 (0~7용, 8~12용) 및 bias
    seal::Plaintext pw_lo_base;
    seal::Plaintext pw_hi_base;
    seal::Plaintext pb_base;

    // poly coeffs (base level)
    seal::Plaintext c0_base, c1_base, c3_base;

    seal::parms_id_type base_pid{};
    double target_scale = 0.0;
    size_t B = 0;

    // --- pre-switched 계수 ---
    bool coeffs_inited = false;
    seal::Plaintext c0_lvl;
    seal::Plaintext c1_lvl;
    seal::Plaintext c3_lvl;
};

// weights를 두 그룹(0~7, 8~12)으로 패킹
static inline void build_weight_plain_vectors_13(
    const HeSimdLayout13& lay, size_t B,
    const std::vector<double>& w, double b,
    std::vector<double>& w_lo, std::vector<double>& w_hi,
    std::vector<double>& bpack)
{
    w_lo.assign(lay.S, 0.0);
    w_hi.assign(lay.S, 0.0);
    bpack.assign(lay.S, b);

    for (size_t j = 0; j < lay.d; ++j) {
        size_t base = j * B;
        for (size_t k = 0; k < B; ++k) {
            size_t idx = base + k;
            if (j <= 7) w_lo[idx] = w[j];
            else        w_hi[idx] = w[j]; // j = 8..12
        }
    }
}

static inline HeCachedPlains13 make_cached_plains13(
    const seal::SEALContext& ctx, const HeSimdLayout13& lay,
    const std::vector<double>& w, double b, size_t B,
    seal::CKKSEncoder& enc, double TARGET_SCALE)
{
    using namespace seal;
    HeCachedPlains13 C; C.B = B; C.target_scale = TARGET_SCALE;

    auto pid = ctx.first_context_data()->parms_id();
    C.base_pid = pid;

    std::vector<double> w_lo, w_hi, bpack;
    build_weight_plain_vectors_13(lay, B, w, b, w_lo, w_hi, bpack);

    enc.encode(w_lo, pid, TARGET_SCALE, C.pw_lo_base);
    enc.encode(w_hi, pid, TARGET_SCALE, C.pw_hi_base);
    enc.encode(bpack, pid, TARGET_SCALE, C.pb_base);

    enc.encode(0.5, pid, TARGET_SCALE, C.c0_base);
    enc.encode(0.197, pid, TARGET_SCALE, C.c1_base);
    enc.encode(-0.004, pid, TARGET_SCALE, C.c3_base);

    C.coeffs_inited = false;
    return C;
}

// ======== 필요한 회전 스텝들 ========
static inline std::vector<int> simd_rotation_steps13(const HeSimdLayout13& lay, size_t B) {
    std::vector<int> steps;
    for (size_t step = 1; step < 8 && step < lay.d; step <<= 1)
        steps.push_back(int(step * B));
    if (lay.d > 8) steps.push_back(-int(8 * B));
    return steps;
}

// ======== 배치 X를 슬롯에 패킹 ========
static inline void pack_batch_X13(const HeSimdLayout13& lay, size_t B,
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

// ======== 다항 시그모이드 ========
static inline void poly_sigmoid_deg3_cached13(
    const seal::SEALContext& ctx, seal::Evaluator& eval, seal::CKKSEncoder& enc,
    const seal::RelinKeys& rk, HeCachedPlains13& C,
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
    eval.rescale_to_next_inplace(lin);
    lin.scale() = S;

    // -0.004*z^3
    Ciphertext cubic;
    eval.multiply_plain(z3, c3, cubic);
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

// ======== SIMD 예측 (L=13, 7회전 fold-sum) ========
static inline std::vector<double> he_predict_batch_simd_cached13(
    const seal::SEALContext& ctx, const HeSimdLayout13& lay,
    const std::vector<std::vector<double>>& Xbatch, size_t B_used,
    HeCachedPlains13& C,
    seal::Encryptor& encp, seal::Decryptor& decp,
    seal::Evaluator& eval, seal::CKKSEncoder& enc,
    const seal::GaloisKeys& gk, const seal::RelinKeys& rk)
{
    using namespace seal;
    const double S = C.target_scale;
    size_t B = C.B;

    // 1) X 패킹/암호화
    std::vector<double> xpack;
    pack_batch_X13(lay, B, Xbatch, xpack);

    Plaintext px;
    enc.encode(xpack, S, px);
    Ciphertext cx;
    encp.encrypt(px, cx);

    // 2) w_lo, w_hi 평문
    Plaintext pw_lo = C.pw_lo_base, pw_hi = C.pw_hi_base;
    if (pw_lo.parms_id() != cx.parms_id())
        eval.mod_switch_to_inplace(pw_lo, cx.parms_id());
    if (pw_hi.parms_id() != cx.parms_id())
        eval.mod_switch_to_inplace(pw_hi, cx.parms_id());

    // 3) element-wise 곱: lo / hi
    Ciphertext prod_lo, prod_hi;
    eval.multiply_plain(cx, pw_lo, prod_lo);
    eval.rescale_to_next_inplace(prod_lo);
    prod_lo.scale() = S;

    eval.multiply_plain(cx, pw_hi, prod_hi);
    eval.rescale_to_next_inplace(prod_hi);
    prod_hi.scale() = S;

    // === (A) 0~7 (8개) 부분합: fold-sum 3회 회전 ===
    Ciphertext sum_lo = prod_lo;
    for (size_t step = 1; step < 8 && step < lay.d; step <<= 1) { // step = 1,2,4
        Ciphertext r;
        eval.rotate_vector(sum_lo, int(step * B), gk, r);
        if (r.parms_id() != sum_lo.parms_id())
            eval.mod_switch_to_inplace(r, sum_lo.parms_id());
        r.scale() = S;
        eval.add_inplace(sum_lo, r);
    }

    // === (B) 8~12 (5개) 부분합 ===
    Ciphertext shifted_hi;
    eval.rotate_vector(prod_hi, -int(8 * B), gk, shifted_hi); // -8B 회전 (키는 +8B 하나면 충분)

    Ciphertext sum_hi = shifted_hi;
    for (size_t step = 1; step < 8 && step < lay.d; step <<= 1) { // step = 1,2,4
        Ciphertext r;
        eval.rotate_vector(sum_hi, int(step * B), gk, r);
        if (r.parms_id() != sum_hi.parms_id())
            eval.mod_switch_to_inplace(r, sum_hi.parms_id());
        r.scale() = S;
        eval.add_inplace(sum_hi, r);
    }

    // === (C) 두 그룹 합치기 ===
    if (sum_lo.parms_id() != sum_hi.parms_id())
        eval.mod_switch_to_inplace(sum_hi, sum_lo.parms_id());
    sum_lo.scale() = S;
    sum_hi.scale() = S;
    eval.add_inplace(sum_lo, sum_hi);

    Ciphertext prod = sum_lo;

    // 4) +bias
    Plaintext pb = C.pb_base;
    if (pb.parms_id() != prod.parms_id())
        eval.mod_switch_to_inplace(pb, prod.parms_id());
    eval.add_plain_inplace(prod, pb);

    // 5) poly sigmoid
    poly_sigmoid_deg3_cached13(ctx, eval, enc, rk, C, prod);

    // 6) 복호/슬롯에서 앞쪽 B_used lane 추출
    Plaintext out;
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

// ======== 전체 데이터셋 평가 ========
struct He13Metrics {
    double accuracy = 0, avg_ms = 0, min_ms = 0, max_ms = 0;
    size_t batch = 0;
};

static inline He13Metrics he_eval_dataset_simd_cached13(
    const seal::SEALContext& ctx, const HeSimdLayout13& lay,
    const Dataset& ds, HeCachedPlains13& C,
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
        auto probs = he_predict_batch_simd_cached13(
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

    He13Metrics m;
    m.batch = C.B;
    m.accuracy = double(correct) / ds.n;
    m.min_ms = *std::min_element(times.begin(), times.end());
    m.max_ms = *std::max_element(times.begin(), times.end());
    m.avg_ms = std::accumulate(times.begin(), times.end(), 0.0) / times.size();
    return m;
}
