// GGUF container reader: memory-maps a .gguf file and exposes its metadata and tensors.
// No data is copied; tensor payloads point into the read-only mapping.
#pragma once

#include "common.h"

namespace q4 {

// GGML tensor element types (numeric values are the on-disk type ids).
enum class GType : uint32_t {
    F32 = 0, F16 = 1, Q4_0 = 2, Q4_1 = 3, Q5_0 = 6, Q5_1 = 7, Q8_0 = 8, Q8_1 = 9,
    Q2_K = 10, Q3_K = 11, Q4_K = 12, Q5_K = 13, Q6_K = 14, Q8_K = 15,
    IQ4_NL = 20, IQ4_XS = 23, I8 = 24, I16 = 25, I32 = 26, I64 = 27, F64 = 28, BF16 = 30,
};

const char* gtype_name(GType t);

// Block geometry of a type: elements per block and bytes per block (e.g. Q8_0 -> 32, 34;
// Q6_K -> 256, 210; F32 -> 1, 4). Returns false for types this engine does not know.
bool gtype_block(GType t, uint32_t& elems_per_block, uint32_t& bytes_per_block);

struct Tensor {
    std::string name;
    GType type = GType::F32;
    uint32_t ndim = 0;
    // GGUF dimension order: dim[0] is the innermost (fastest-varying, contiguous) dimension.
    // A PyTorch weight of shape (rows, cols) is stored as dim = {cols, rows}; an expert stack
    // of shape (n_expert, rows, cols) is stored as dim = {cols, rows, n_expert}.
    uint64_t dim[4] = {1, 1, 1, 1};
    const uint8_t* data = nullptr;  // points into the file mapping
    uint64_t nbytes = 0;
    uint64_t nelem() const { return dim[0] * dim[1] * dim[2] * dim[3]; }
};

class GGUFFile {
public:
    // Opens and maps the file. On failure returns nullptr and fills *err.
    static std::unique_ptr<GGUFFile> open(const std::string& path, std::string* err);
    ~GGUFFile();
    GGUFFile(const GGUFFile&) = delete;
    GGUFFile& operator=(const GGUFFile&) = delete;

    const std::string& path() const;
    const uint8_t* base() const;  // start of the mapping
    size_t size() const;          // mapped length in bytes

    const std::vector<Tensor>& tensors() const;
    const Tensor* find(std::string_view name) const;  // nullptr if absent

    // Metadata access. Each returns false if the key is absent or has an incompatible type.
    // Integer getters accept any integer-typed (or bool) value; get_f64 accepts floats and ints.
    bool has(std::string_view key) const;
    bool get_u64(std::string_view key, uint64_t& out) const;
    bool get_i64(std::string_view key, int64_t& out) const;
    bool get_f64(std::string_view key, double& out) const;
    bool get_bool(std::string_view key, bool& out) const;
    bool get_str(std::string_view key, std::string& out) const;
    bool get_arr_i64(std::string_view key, std::vector<int64_t>& out) const;  // any int/bool array
    bool get_arr_f64(std::string_view key, std::vector<double>& out) const;
    bool get_arr_str(std::string_view key, std::vector<std::string>& out) const;
    // Zero-copy string array access (strings are not NUL-terminated): returns views into the mapping.
    bool get_arr_strview(std::string_view key, std::vector<std::string_view>& out) const;
    std::vector<std::string> keys() const;

    // Advise the kernel about access pattern for the whole mapping (MADV_RANDOM / MADV_WILLNEED ...).
    void advise(int madv_flag) const;
    // Open file descriptor of the mapping (for read-ahead hints).
    int fd() const;

private:
    GGUFFile();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Dequantize an entire tensor to float32 (intended for small tensors: norms, biases, conv kernels).
std::vector<float> tensor_to_f32(const Tensor& t);

}  // namespace q4
