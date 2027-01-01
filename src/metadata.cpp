// Camera conventions and optical model adapted from reframe360.
#include "detail.hpp"
#include "legacy.hpp"
#include "motion.hpp"
#include <algorithm>
#include <charconv>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <map>
#include <span>
extern "C" {
#include <libavutil/sha.h>
}

namespace sisu360 {
namespace {
using Bytes=std::span<const uint8_t>;
template<class T> T read(Bytes b,size_t at) {
    require(at<=b.size() && sizeof(T)<=b.size()-at,"truncated camera field");
    T t;
    std::memcpy(&t,b.data()+at,sizeof t);
    return t;
}
uint64_t varint(Bytes& b) {
    uint64_t n=0;
    for(int k=0;k<64;k+=7) {
        auto x=read<uint8_t>(b,0);
        b=b.subspan(1);
        require(k != 63 || x <= 1, "overflowing metadata integer");
        n |= uint64_t(x&127)<<k;
        if (!(x&128)) return n;
    }
    throw std::invalid_argument("invalid metadata integer");
}
struct Fields {
    std::map<uint64_t,uint64_t> number;
    std::map<uint64_t,std::string> text;
    std::map<uint64_t, double> real;
    std::map<uint64_t, unsigned> wire;
    explicit Fields(Bytes b, std::initializer_list<uint64_t> singular = {}) {
        while (!b.empty()) {
            auto tag=varint(b), id=tag>>3;
            require(id != 0 && id < (1u << 29), "invalid metadata field");
            if (std::find(singular.begin(), singular.end(), id) != singular.end()) {
                require(wire.emplace(id, unsigned(tag & 7)).second,
                        "ambiguous camera metadata field");
            }
            if (!(tag&7)) {number[id]=varint(b);continue;}
            size_t n=0;
            switch(tag&7) {
                case 1:n=8;break;
                case 2:n=varint(b);break;
                case 5:n=4;break;
                default:throw std::invalid_argument("invalid camera wire type");
            }
            require(n<=b.size(),"truncated camera metadata");
            if ((tag & 7) == 1 && (id == 25 || id == 28)) real[id] = read<double>(b, 0);
            if ((tag&7)==2) text[id]=std::string(reinterpret_cast<const char*>(b.data()),n);
            b=b.subspan(n);
        }
    }
};
std::vector<uint8_t> header(std::ifstream& in, MotionInput* motion = nullptr, bool* old = nullptr) {
    auto end=in.tellg();
    if (end<78) return {};
    std::array<uint8_t,78> foot;
    in.seekg(-78,std::ios::end);
    require(bool(in.read(reinterpret_cast<char*>(foot.data()),78)),"cannot read footer");
    if (std::memcmp(foot.data()+46,insta_magic.data(),insta_magic.size()) != 0) return {};
    if (foot[1]) {
        require(old && !motion, "legacy Insta360 trailer unsupported");
        *old = true;
        return legacy::header(in, end, read<uint32_t>(foot, 38), read<uint32_t>(foot, 42));
    }
    auto total=read<uint32_t>(foot,38), n=read<uint32_t>(foot,2);
    require(total<=end && total>=78 && n<=total-78 && n<=65536 && n%10==0,"invalid camera directory");
    std::vector<uint8_t> dir(n);
    in.seekg(-78LL-n,std::ios::end);
    require(bool(in.read(reinterpret_cast<char*>(dir.data()),n)),"short camera directory");
    const auto begin = std::streamoff(end) - total;
    MotionRecord metadata;
    for (size_t p = 0; p < n; p += 10) {
        const auto kind = dir[p];
        MotionRecord* record = nullptr;
        if (kind == 1) record = &metadata;
        if (motion && kind == 3) record = &motion->imu;
        if (motion && kind == 4) record = &motion->exposures[0];
        if (motion && kind == 12) record = &motion->exposures[1];
        if (!record) continue;
        const auto size = read<uint32_t>(dir, p + 2), offset = read<uint32_t>(dir, p + 6);
        require(size && !record->bytes && uint64_t(size) + offset <= total - n - 78,
                "invalid or duplicate camera record");
        *record = {begin + offset, size};
    }
    require(metadata.bytes && metadata.bytes <= 1048576, "missing or excessive camera metadata");
    if (motion) {
        motion->begin = begin;
        motion->end = std::streamoff(end) - n - 78;
        for (auto r : {motion->imu, motion->exposures[0], motion->exposures[1]})
            require(r.offset + r.bytes <= metadata.offset ||
                        metadata.offset + metadata.bytes <= r.offset,
                    "motion overlaps camera metadata");
    }
    std::vector<uint8_t> data(metadata.bytes);
    in.seekg(metadata.offset);
    require(bool(in.read(reinterpret_cast<char*>(data.data()), metadata.bytes)),
            "short camera metadata");
    return data;
}
std::vector<uint8_t> header(const std::filesystem::path& path, bool* old = nullptr) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    return header(in, nullptr, old);
}
std::vector<float> numbers(std::string_view s) {
    std::vector<float> result;
    require(!s.empty() && s.back() != '_', "empty calibration field");
    while(!s.empty()) {
        auto end=s.find('_');
        auto part=s.substr(0,end);
        float x;
        auto r=std::from_chars(part.data(),part.data()+part.size(),x);
        require(r.ec == std::errc{} && r.ptr == part.data() + part.size() && std::isfinite(x),
                "invalid calibration number");
        require(result.size() < 56, "excessive calibration data");
        result.push_back(x);
        if(end==s.npos) break;
        s.remove_prefix(end+1);
    }
    return result;
}

// Use only the original's optical inputs. A scaled LRV shares their identity.
std::string calibration_id(const std::string& coefficients, const std::string& crop,
                           int order, const std::string& lens) {
    std::unique_ptr<AVSHA, decltype(&av_free)> hash(av_sha_alloc(), av_free);
    if (!hash) throw std::bad_alloc();
    check(av_sha_init(hash.get(), 256), "initialize calibration digest");
    const auto key = std::to_string(coefficients.size()) + ":" + coefficients +
                     std::to_string(crop.size()) + ":" + crop + std::to_string(order) + lens;
    av_sha_update(hash.get(), reinterpret_cast<const uint8_t*>(key.data()), key.size());
    std::array<uint8_t, 32> digest{};
    av_sha_final(hash.get(), digest.data());
    constexpr char hex[] = "0123456789abcdef";
    std::string result;
    for (auto byte : digest) {
        result += hex[byte >> 4];
        result += hex[byte & 15];
    }
    return result;
}

Fields message(const std::string& data, std::initializer_list<uint64_t> singular = {}) {
    return Fields(Bytes(reinterpret_cast<const uint8_t*>(data.data()), data.size()), singular);
}

Fields camera_fields(Bytes data) {
    Fields fields(data, {2, 22, 24, 25, 26, 27, 28, 54, 62, 65, 68, 80, 104, 111});
    // A mistyped optional tag must not disappear and select a fallback profile.
    for (auto [id, type] : fields.wire) {
        if (id == 68 || id == 80 || id == 104)
            require(type == 0, "invalid lens flag type");
        if (id == 27 || id == 54 || id == 111)
            require(type == 2, "invalid calibration field type");
    }
    return fields;
}

struct LegacyIdentity {
    uint64_t stamp;
    std::string mode, color;
};

LegacyIdentity legacy_identity(Bytes data) {
    Fields f(data, {2, 22, 24, 26, 27});
    require(f.text[2] == "Insta360 X3" && f.number[24], "unverified legacy capture");
    const auto submode = message(f.text[26], {1});
    require(submode.number.contains(1), "missing legacy mode");
    auto crop = message(f.text[27], {3, 4});
    require(crop.number[3] && crop.number[3] <= 65536 && crop.number[3] == crop.number[4],
            "unknown or partial legacy sensor window");
    std::string mode;
    switch (submode.number.at(1)) {
    case 0: mode = "standard"; break;
    case 6: mode = "active_hdr"; break;
    case 12: mode = "unverified_12"; break;
    default: throw std::invalid_argument("unsupported legacy capture mode");
    }
    return {f.number[24], mode, f.text[22]};
}
}

std::shared_ptr<const X4Motion> read_x4_motion(const std::filesystem::path& path, const Info& info,
                                               X4Rate rate, std::int64_t frames, double lag_s) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    MotionInput motion;
    motion.rate = rate;
    Fields f(header(in, &motion), {2, 24, 25, 28, 62, 65});
    require(f.text[2] == info.model && f.real.contains(25) && f.real.contains(28),
            "missing X4 motion timing");
    auto ranges = message(f.text[65], {1, 2});
    motion.first_us = f.number[24];
    motion.readout_ms = f.real.at(25);
    motion.delay_ms = f.real.at(28);
    motion.raw = f.number[62];
    motion.g = ranges.number[1];
    motion.dps = ranges.number[2];
    motion.lag_s = lag_s;
    return std::make_shared<const X4Motion>(X4Motion::read(in, motion, info, frames));
}

bool insta(Metadata& m,const std::filesystem::path& path,const Options& opt) {
    bool old = false;
    auto data=header(path, &old);
    if(data.empty()) return false;
    if (old) {
        legacy::primary_name(path);
        const auto id = legacy_identity(data);
        if (m.info.proxy) {
            bool old_proxy = false;
            const auto payload = header(opt.proxy, &old_proxy);
            require(old_proxy, "legacy proxy metadata missing");
            const auto proxy = legacy_identity(payload);
            require(proxy.stamp == id.stamp && proxy.mode == id.mode, "legacy proxy capture mismatch");
        }
        m.info.layout = "insta";
        m.info.model = "Insta360 X3";
        m.info.mode = id.mode;
        m.info.color = id.color;
        m.info.lens = "unknown";
        return true;
    }
    auto f = camera_fields(data);
    auto& i=m.info;
    i.layout="insta";i.model=f.text[2];i.color=f.text[22];
    require(i.model=="Insta360 X4" || i.model=="Insta360 X4 Air" || i.model=="Insta360 X5" ||
            i.model=="Insta360 X6","unsupported Insta360 model");
    const auto mode = message(f.text[26], {1});
    require(mode.number.contains(1) && mode.number.at(1) == 0, "unsupported camera mode");
    i.mode = "standard";
    require(f.number[80] == 1 || f.number[80] == 2, "unknown lens track order");
    if(i.proxy) {
        auto p = camera_fields(header(opt.proxy));
        const auto proxy_mode = message(p.text[26], {1});
        require(f.number[24] && f.number[24]==p.number[24] && i.model==p.text[2] &&
                proxy_mode.number.contains(1) && proxy_mode.number.at(1) == mode.number.at(1), "proxy capture mismatch");
        if (i.model == "Insta360 X4") {
            // Packed LRVs preserve the original factory data and crop even
            // when the encoded dimensions differ. They may omit track order.
            const auto same = [](const auto& a, const auto& b, uint64_t key) {
                auto first = a.find(key), second = b.find(key);
                if (first == a.end() || second == b.end())
                    return first == a.end() && second == b.end();
                return first->second == second->second;
            };
            require(same(f.text, p.text, 27) && same(f.text, p.text, 54) &&
                        same(f.text, p.text, 111) && same(f.number, p.number, 68) &&
                        same(f.number, p.number, 104) &&
                        (!p.number.contains(80) || p.number.at(80) == f.number.at(80)),
                    "proxy optical metadata mismatch");
        }
    }
    m.front=f.number[80]==2?0:1;
    // Only the observed X4 combination is a candidate for automatic bare optics.
    // Unknown or missing tags cannot rule out a physical accessory.
    const auto setting = f.number[68], detected = f.number[104];
    const bool covered = setting == 4 || setting == 5 || setting == 7 || setting == 8 ||
                         setting == 9 || setting == 12 || detected == 1 || detected == 2 ||
                         (detected >= 4 && detected <= 8);
    const bool bare = i.model == "Insta360 X4" && setting == 6 && detected == 3;
    i.lens = bare ? "bare" : covered ? "covered" : "unknown";
    i.lens_explicit = opt.lens != "auto";
    if (i.lens_explicit) {
        const char* selected = opt.lens == "bare" ? "bare" : "covered";
        if (i.lens != selected)
            i.warnings.emplace_back("Lens override differs from the camera accessory flags.");
        i.lens = selected;
    } else if (bare) {
        i.warnings.emplace_back(
            "Bare lens inferred from ambiguous X4 flags. Confirm the physical lens profile.");
    }
    // A lens count, two complete coefficient sets, and an optional trailing
    // factory flag. A corrupt long form must never shift or replace coefficients.
    const bool compact = !f.text.contains(111);
    const auto nums = numbers(f.text[compact ? 54 : 111]);
    const size_t count = compact ? 39 : 55;
    require((nums.size() == count || nums.size() == count + 1) && nums[0] == 2,
            "missing dual-lens factory calibration");
    i.calibration=compact?"factory19":"factory27";
    auto& w=f.text[27];
    Fields window = message(w, {3});
    require(window.number[3] > 0 && window.number[3] <= 65536, "missing or invalid sensor crop");
    i.calibration_id = calibration_id(f.text[compact ? 54 : 111], w, m.front,
                                      opt.lens == "auto" ? i.lens : opt.lens);
    for(int k=0;k<2;k++) {
        float a[27]{};
        auto q=nums.data()+1+k*(compact?19:27);
        if(compact) {
            std::copy_n(q,14,a); a[16]=q[15];a[17]=q[14];std::copy_n(q+16,3,a+24);
        } else std::copy_n(q,27,a);
        float cw=a[24]/2,ch=a[25], side=window.number[3]?float(window.number[3]):ch;
        require(cw>0 && ch>0 && side>0 && a[1]>0 && a[2]>0,"invalid lens geometry");
        float scale=i.height/side;
        auto& l=m.lens[k];
        l.mirror=a[0];l.fx=a[1]*scale;l.fy=a[2]*scale;
        l.cx=((a[3]>=cw?a[3]-cw:a[3])-(cw-side)/2)*scale;
        l.cy=(a[4]-(ch-side)/2)*scale;
        l.transform=rz((90-a[7])*rad)*rx(a[5]*rad)*ry(a[6]*rad)*ry(k*pi);
        std::copy_n(a+11,13,l.d);
    }
    return true;
}
}
