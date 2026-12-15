// infer_demo.cpp —— C++ 侧加载 TorchScript 模型做单帧推理（模拟“与 C++ 仿真程序结合”）
//
// 编译（脚本 97_build_cpp.sh 已封装）：
//   clang++ -std=c++17 -O2 infer_demo.cpp -o infer_demo \
//     -I$TORCH/include -I$TORCH/include/torch/csrc/api/include \
//     -L$TORCH/lib -ltorch -ltorch_cpu -lc10 -Wl,-rpath,$TORCH/lib
//
// 用法： ./infer_demo model_unet.ptl input.bin output.bin
//   input.bin  : float32，形状 [1, 7, 251, 61]，行优先
//   output.bin : float32，形状 [1, 1, 251, 61]（网络输出的残差）

#include <torch/script.h>
#include <chrono>
#include <iostream>
#include <fstream>
#include <vector>

static std::vector<float> read_bin(const std::string& p, size_t n) {
    std::ifstream f(p, std::ios::binary);
    if (!f) { std::cerr << "打不开 " << p << "\n"; std::exit(1); }
    std::vector<float> v(n);
    f.read(reinterpret_cast<char*>(v.data()), n * sizeof(float));
    return v;
}

int main(int argc, char** argv) {
    if (argc < 4) { std::cerr << "用法: ./infer_demo model.ptl input.bin output.bin\n"; return 1; }

    torch::jit::script::Module m = torch::jit::load(argv[1]);
    m.eval();

    auto x = torch::from_blob(read_bin(argv[2], 1 * 7 * 251 * 61).data(), {1, 7, 251, 61}).clone();

    // 预热 2 次
    for (int i = 0; i < 2; ++i) m.forward({x});
    const int N = 10;
    auto t0 = std::chrono::high_resolution_clock::now();
    torch::Tensor y;
    for (int i = 0; i < N; ++i) y = m.forward({x}).toTensor();
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / N;

    std::ofstream out(argv[3], std::ios::binary);
    out.write(reinterpret_cast<const char*>(y.data_ptr<float>()), y.numel() * sizeof(float));

    std::cout << "C++ libtorch 单帧推理 " << ms << " ms，输出 "
              << y.numel() << " 个 float，已写 " << argv[3] << "\n";
    return 0;
}
