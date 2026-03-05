//#include <seal/seal.h>
//#include <iostream>
//#include <vector>
//#include <string>
//#include <cmath>
//#include "utils.hpp"
//#include "he_eval_L13.hpp"
//
//using namespace std;
//using namespace seal;
//
//// 학습: 평문 로지스틱 회귀
//struct LR {
//    vector<double> w; double b = 0.0; double lr = 0.1, l2 = 0.001; size_t epochs = 300;
//    static double sig(double z) { return z >= 0 ? 1.0 / (1.0 + exp(-z)) : exp(z) / (1.0 + exp(z)); }
//    void fit(const Dataset& tr) {
//        w.assign(tr.d, 0.0); b = 0.0;
//        for (size_t ep = 0; ep < epochs; ++ep) {
//            vector<double> gw(tr.d, 0.0); double gb = 0.0;
//            for (size_t i = 0; i < tr.n; ++i) {
//                double z = b; for (size_t j = 0; j < tr.d; ++j) z += w[j] * tr.X[i][j];
//                double p = sig(z), d = p - tr.y[i];
//                for (size_t j = 0; j < tr.d; ++j) gw[j] += d * tr.X[i][j]; gb += d;
//            }
//            for (size_t j = 0; j < tr.d; ++j) { gw[j] = gw[j] / tr.n + l2 * w[j]; w[j] -= lr * gw[j]; }
//            b -= lr * (gb / tr.n);
//        }
//    }
//    double acc(const Dataset& ds) const {
//        size_t hit = 0; for (size_t i = 0; i < ds.n; ++i) { double z = b; for (size_t j = 0; j < ds.d; ++j) z += w[j] * ds.X[i][j]; hit += (sig(z) >= 0.5) == (ds.y[i] == 1); }
//        return double(hit) / ds.n;
//    }
//};
//
//int main() {
//    // 경로 (컴퓨터 환경에 따라 다르게 설정해주세요. 폴더 우클릭 -> 경로로 복사 이용)
//    string train_path = "C:\\Users\\jwn63\\OneDrive\\Desktop\\개별 연구\\FHE\\artifacts\\train.csv";
//    string val_path = "C:\\Users\\jwn63\\OneDrive\\Desktop\\개별 연구\\FHE\\artifacts\\val.csv";
//    string test_path = "C:\\Users\\jwn63\\OneDrive\\Desktop\\개별 연구\\FHE\\artifacts\\test.csv";
//
//    Dataset tr = load_csv(train_path), va = load_csv(val_path), te = load_csv(test_path);
//    cout << "Loaded  d=" << tr.d << "  train=" << tr.n << "  val=" << va.n << "  test=" << te.n << endl;
//
//    // 평문 학습
//    LR lr; lr.fit(tr);
//    cout << "Plain accuracy (val):  " << lr.acc(va) << endl;
//    cout << "Plain accuracy (test): " << lr.acc(te) << endl;
//
//    // CKKS 컨텍스트
//    size_t poly_modulus_degree = 16384;
//    vector<int> mod_bits = { 60,40,40,40,40,60 };
//    EncryptionParameters parms(scheme_type::ckks);
//    parms.set_poly_modulus_degree(poly_modulus_degree);
//    parms.set_coeff_modulus(CoeffModulus::Create(poly_modulus_degree, mod_bits));
//    SEALContext context(parms);
//
//    // Galois steps
//    CKKSEncoder encoder(context);
//    HeSimdLayout13 lay = make_layout13(encoder, tr.d);
//    size_t Bmax = lay.Bmax;
//    size_t B = Bmax;
//    auto steps = simd_rotation_steps13(lay, B);
//
//    // 키/도구
//    KeyGenerator kg(context);
//    PublicKey pk; kg.create_public_key(pk);
//    SecretKey sk = kg.secret_key();
//    RelinKeys rk; kg.create_relin_keys(rk);
//    GaloisKeys gk; kg.create_galois_keys(steps, gk);
//
//    Encryptor encp(context, pk);
//    Decryptor decp(context, sk);
//    Evaluator eval(context);
//
//    const double TARGET_SCALE = pow(2.0, 40);
//
//    // 상수 평문 캐시 (weights/bias/coeffs)
//    HeCachedPlains13 C = make_cached_plains13(context, lay, lr.w, lr.b, B, encoder, TARGET_SCALE);
//
//    // 전체 테스트셋 HE 평가
//    cout << "\n=== SIMD HE evaluation ===\n";
//    He13Metrics m = he_eval_dataset_simd_cached13(
//        context, lay, te, C, encp, decp, eval, encoder, gk, rk);
//
//    cout << "HE(SIMD-OPT) test accuracy: " << m.accuracy << "\n"
//        << "Per-batch latency (ms)  avg=" << m.avg_ms
//        << "  min=" << m.min_ms
//        << "  max=" << m.max_ms << "\n"
//        << "Throughput: " << (C.B / m.avg_ms * 1000.0) << " samples/sec\n"
//        << "(B=" << C.B << ", L=" << lay.L << ", slots=" << lay.S << ", Bmax=" << Bmax << ")\n";
//    return 0;
//}
