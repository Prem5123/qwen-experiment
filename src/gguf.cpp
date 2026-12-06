#include "gguf.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <unordered_map>

namespace q4 {

const char* gtype_name(GType t) {
    switch (t) {
        case GType::F32: return "F32";
        case GType::F16: return "F16";
        case GType::Q4_0: return "Q4_0";
        case GType::Q4_1: return "Q4_1";
        case GType::Q5_0: return "Q5_0";
        case GType::Q5_1: return "Q5_1";
        case GType::Q8_0: return "Q8_0";
        case GType::Q8_1: return "Q8_1";
        case GType::Q2_K: return "Q2_K";
        case GType::Q3_K: return "Q3_K";
        case GType::Q4_K: return "Q4_K";
        case GType::Q5_K: return "Q5_K";
        case GType::Q6_K: return "Q6_K";
        case GType::Q8_K: return "Q8_K";
        case GType::IQ4_NL: return "IQ4_NL";
        case GType::IQ4_XS: return "IQ4_XS";
        case GType::I8: return "I8";
        case GType::I16: return "I16";
        case GType::I32: return "I32";
        case GType::I64: return "I64";
        case GType::F64: return "F64";
        case GType::BF16: return "BF16";
    }
    return "?";
}

bool gtype_block(GType t, uint32_t& e, uint32_t& b) {
    switch (t) {
        case GType::F32: e = 1; b = 4; return true;
        case GType::F16: e = 1; b = 2; return true;
        case GType::BF16: e = 1; b = 2; return true;
        case GType::F64: e = 1; b = 8; return true;
        case GType::I8: e = 1; b = 1; return true;
        case GType::I16: e = 1; b = 2; return true;
        case GType::I32: e = 1; b = 4; return true;
        case GType::I64: e = 1; b = 8; return true;
        case GType::Q4_0: e = 32; b = 18; return true;
        case GType::Q4_1: e = 32; b = 20; return true;
        case GType::Q5_0: e = 32; b = 22; return true;
        case GType::Q5_1: e = 32; b = 24; return true;
        case GType::Q8_0: e = 32; b = 34; return true;
        case GType::Q8_1: e = 32; b = 36; return true;
        case GType::Q2_K: e = 256; b = 84; return true;
        case GType::Q3_K: e = 256; b = 110; return true;
        case GType::Q4_K: e = 256; b = 144; return true;
        case GType::Q5_K: e = 256; b = 176; return true;
        case GType::Q6_K: e = 256; b = 210; return true;
        case GType::Q8_K: e = 256; b = 292; return true;
        case GType::IQ4_NL: e = 32; b = 18; return true;
        case GType::IQ4_XS: e = 256; b = 136; return true;
    }
    return false;
}

namespace {

// GGUF metadata value types.
enum : uint32_t {
    VT_U8 = 0, VT_I8 = 1, VT_U16 = 2, VT_I16 = 3, VT_U32 = 4, VT_I32 = 5, VT_F32 = 6, VT_BOOL = 7,
    VT_STR = 8, VT_ARR = 9, VT_U64 = 10, VT_I64 = 11, VT_F64 = 12,
};

size_t scalar_size(uint32_t vt) {
    switch (vt) {
        case VT_U8: case VT_I8: case VT_BOOL: return 1;
        case VT_U16: case VT_I16: return 2;
        case VT_U32: case VT_I32: case VT_F32: return 4;
        case VT_U64: case VT_I64: case VT_F64: return 8;
        default: return 0;
    }
}

struct KV {
    uint32_t type = 0;       // value type
    uint32_t elem_type = 0;  // for arrays
    uint64_t count = 0;      // for arrays
    const uint8_t* p = nullptr;  // start of the value payload (for arrays: first element)
    uint64_t len = 0;        // for strings: byte length
};

struct Cursor {
    const uint8_t* base;
    size_t size;
    size_t off = 0;
    bool ok = true;
    bool need(size_t n) {
        if (!ok || n > size - off) { ok = false; return false; }
        return true;
    }
    template <class T> T rd() {
        T v{};
        if (!need(sizeof(T))) return v;
        std::memcpy(&v, base + off, sizeof(T));
        off += sizeof(T);
        return v;
    }
    std::string_view str() {
        uint64_t n = rd<uint64_t>();
        if (!need(n)) return {};
        std::string_view s(reinterpret_cast<const char*>(base + off), n);
        off += n;
        return s;
    }
    void skip(size_t n) { if (need(n)) off += n; }
};

bool int_from(uint32_t vt, const uint8_t* p, int64_t& out) {
    switch (vt) {
        case VT_U8: out = *p; return true;
        case VT_I8: out = static_cast<int8_t>(*p); return true;
        case VT_BOOL: out = *p != 0; return true;
        case VT_U16: { uint16_t v; std::memcpy(&v, p, 2); out = v; return true; }
        case VT_I16: { int16_t v; std::memcpy(&v, p, 2); out = v; return true; }
        case VT_U32: { uint32_t v; std::memcpy(&v, p, 4); out = v; return true; }
        case VT_I32: { int32_t v; std::memcpy(&v, p, 4); out = v; return true; }
        case VT_U64: { uint64_t v; std::memcpy(&v, p, 8); out = static_cast<int64_t>(v); return true; }
        case VT_I64: { int64_t v; std::memcpy(&v, p, 8); out = v; return true; }
        default: return false;
    }
}

bool float_from(uint32_t vt, const uint8_t* p, double& out) {
    if (vt == VT_F32) { float v; std::memcpy(&v, p, 4); out = v; return true; }
    if (vt == VT_F64) { double v; std::memcpy(&v, p, 8); out = v; return true; }
    int64_t i;
    if (int_from(vt, p, i)) { out = static_cast<double>(i); return true; }
    return false;
}

}  // namespace

struct GGUFFile::Impl {
    std::string path;
    int fd = -1;
    const uint8_t* base = nullptr;
    size_t size = 0;
    std::vector<Tensor> tensors;
    std::unordered_map<std::string, size_t> tensor_index;
    std::unordered_map<std::string, KV> kv;
    std::vector<std::string> key_order;

    const KV* find_kv(std::string_view key) const {
        auto it = kv.find(std::string(key));
        return it == kv.end() ? nullptr : &it->second;
    }
};

GGUFFile::GGUFFile() : impl_(new Impl) {}

GGUFFile::~GGUFFile() {
    if (impl_->base) munmap(const_cast<uint8_t*>(impl_->base), impl_->size);
    if (impl_->fd >= 0) close(impl_->fd);
}

std::unique_ptr<GGUFFile> GGUFFile::open(const std::string& path, std::string* err) {
    auto fail = [&](const std::string& m) -> std::unique_ptr<GGUFFile> {
        if (err) *err = path + ": " + m;
        return nullptr;
    };
    std::unique_ptr<GGUFFile> f(new GGUFFile());
    Impl& im = *f->impl_;
    im.path = path;
    im.fd = ::open(path.c_str(), O_RDONLY);
    if (im.fd < 0) return fail(std::string("cannot open: ") + std::strerror(errno));
    struct stat st;
    if (fstat(im.fd, &st) != 0) return fail("fstat failed");
    im.size = static_cast<size_t>(st.st_size);
    if (im.size < 24) return fail("file too small to be GGUF");
    void* m = mmap(nullptr, im.size, PROT_READ, MAP_SHARED, im.fd, 0);
    if (m == MAP_FAILED) return fail(std::string("mmap failed: ") + std::strerror(errno));
    im.base = static_cast<const uint8_t*>(m);

    Cursor c{im.base, im.size};
    if (std::memcmp(im.base, "GGUF", 4) != 0) return fail("bad magic (not a GGUF file)");
    c.off = 4;
    uint32_t version = c.rd<uint32_t>();
    if (version < 2 || version > 3) return fail("unsupported GGUF version " + std::to_string(version));
    uint64_t n_tensors = c.rd<uint64_t>();
    uint64_t n_kv = c.rd<uint64_t>();

    for (uint64_t i = 0; i < n_kv && c.ok; i++) {
        std::string key(c.str());
        KV kv;
        kv.type = c.rd<uint32_t>();
        if (kv.type == VT_STR) {
            std::string_view s = c.str();
            kv.p = reinterpret_cast<const uint8_t*>(s.data());
            kv.len = s.size();
        } else if (kv.type == VT_ARR) {
            kv.elem_type = c.rd<uint32_t>();
            kv.count = c.rd<uint64_t>();
            kv.p = im.base + c.off;
            if (kv.elem_type == VT_STR) {
                for (uint64_t j = 0; j < kv.count && c.ok; j++) c.str();
            } else {
                size_t es = scalar_size(kv.elem_type);
                if (es == 0) return fail("unsupported array element type in key " + key);
                if (kv.count > (im.size - c.off) / es) return fail("truncated array in key " + key);
                c.skip(es * kv.count);
            }
        } else {
            size_t es = scalar_size(kv.type);
            if (es == 0) return fail("unsupported value type in key " + key);
            kv.p = im.base + c.off;
            c.skip(es);
        }
        im.key_order.push_back(key);
        im.kv.emplace(std::move(key), kv);
    }
    if (!c.ok) return fail("truncated metadata");

    struct Pending { uint64_t off; };
    std::vector<uint64_t> offsets;
    im.tensors.reserve(n_tensors);
    for (uint64_t i = 0; i < n_tensors && c.ok; i++) {
        Tensor t;
        t.name = std::string(c.str());
        t.ndim = c.rd<uint32_t>();
        if (t.ndim > 4) return fail("tensor " + t.name + " has more than 4 dimensions");
        for (uint32_t d = 0; d < t.ndim; d++) t.dim[d] = c.rd<uint64_t>();
        t.type = static_cast<GType>(c.rd<uint32_t>());
        offsets.push_back(c.rd<uint64_t>());
        im.tensors.push_back(std::move(t));
    }
    if (!c.ok) return fail("truncated tensor table");

    uint64_t align = 32;
    f->get_u64("general.alignment", align);
    if (align == 0) align = 32;
    uint64_t data_start = (c.off + align - 1) / align * align;

    for (size_t i = 0; i < im.tensors.size(); i++) {
        Tensor& t = im.tensors[i];
        uint32_t e = 0, b = 0;
        if (!gtype_block(t.type, e, b))
            return fail("tensor " + t.name + " has unsupported type id " + std::to_string(static_cast<uint32_t>(t.type)));
        uint64_t n = t.nelem();
        t.nbytes = (n + e - 1) / e * b;
        uint64_t start = data_start + offsets[i];
        if (start > im.size || t.nbytes > im.size - start)
            return fail("tensor " + t.name + " extends past end of file (incomplete download?)");
        t.data = im.base + start;
        im.tensor_index.emplace(t.name, i);
    }
    return f;
}

const std::string& GGUFFile::path() const { return impl_->path; }
const uint8_t* GGUFFile::base() const { return impl_->base; }
size_t GGUFFile::size() const { return impl_->size; }
const std::vector<Tensor>& GGUFFile::tensors() const { return impl_->tensors; }

const Tensor* GGUFFile::find(std::string_view name) const {
    auto it = impl_->tensor_index.find(std::string(name));
    return it == impl_->tensor_index.end() ? nullptr : &impl_->tensors[it->second];
}

bool GGUFFile::has(std::string_view key) const { return impl_->find_kv(key) != nullptr; }

bool GGUFFile::get_i64(std::string_view key, int64_t& out) const {
    const KV* kv = impl_->find_kv(key);
    return kv && kv->type != VT_ARR && kv->type != VT_STR && int_from(kv->type, kv->p, out);
}

bool GGUFFile::get_u64(std::string_view key, uint64_t& out) const {
    int64_t v;
    if (!get_i64(key, v)) return false;
    out = static_cast<uint64_t>(v);
    return true;
}

bool GGUFFile::get_f64(std::string_view key, double& out) const {
    const KV* kv = impl_->find_kv(key);
    return kv && kv->type != VT_ARR && kv->type != VT_STR && float_from(kv->type, kv->p, out);
}

bool GGUFFile::get_bool(std::string_view key, bool& out) const {
    int64_t v;
    if (!get_i64(key, v)) return false;
    out = v != 0;
    return true;
}

bool GGUFFile::get_str(std::string_view key, std::string& out) const {
    const KV* kv = impl_->find_kv(key);
    if (!kv || kv->type != VT_STR) return false;
    out.assign(reinterpret_cast<const char*>(kv->p), kv->len);
    return true;
}

bool GGUFFile::get_arr_i64(std::string_view key, std::vector<int64_t>& out) const {
    const KV* kv = impl_->find_kv(key);
    if (!kv || kv->type != VT_ARR) return false;
    size_t es = scalar_size(kv->elem_type);
    if (es == 0 || kv->elem_type == VT_F32 || kv->elem_type == VT_F64) return false;
    out.resize(kv->count);
    for (uint64_t i = 0; i < kv->count; i++)
        if (!int_from(kv->elem_type, kv->p + i * es, out[i])) return false;
    return true;
}

bool GGUFFile::get_arr_f64(std::string_view key, std::vector<double>& out) const {
    const KV* kv = impl_->find_kv(key);
    if (!kv || kv->type != VT_ARR) return false;
    size_t es = scalar_size(kv->elem_type);
    if (es == 0) return false;
    out.resize(kv->count);
    for (uint64_t i = 0; i < kv->count; i++)
        if (!float_from(kv->elem_type, kv->p + i * es, out[i])) return false;
    return true;
}

bool GGUFFile::get_arr_strview(std::string_view key, std::vector<std::string_view>& out) const {
    const KV* kv = impl_->find_kv(key);
    if (!kv || kv->type != VT_ARR || kv->elem_type != VT_STR) return false;
    out.clear();
    out.reserve(kv->count);
    const uint8_t* p = kv->p;
    for (uint64_t i = 0; i < kv->count; i++) {
        uint64_t n;
        std::memcpy(&n, p, 8);
        out.emplace_back(reinterpret_cast<const char*>(p + 8), n);
        p += 8 + n;
    }
    return true;
}

bool GGUFFile::get_arr_str(std::string_view key, std::vector<std::string>& out) const {
    std::vector<std::string_view> v;
    if (!get_arr_strview(key, v)) return false;
    out.assign(v.begin(), v.end());
    return true;
}

std::vector<std::string> GGUFFile::keys() const { return impl_->key_order; }

int GGUFFile::fd() const { return impl_->fd; }

void GGUFFile::advise(int madv_flag) const {
    madvise(const_cast<uint8_t*>(impl_->base), impl_->size, madv_flag);
}

}  // namespace q4
