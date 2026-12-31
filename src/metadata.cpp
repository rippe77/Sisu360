// Camera conventions and optical model adapted from reframe360.
#include "detail.hpp"
#include <algorithm>
#include <charconv>
#include <cstring>
#include <fstream>
#include <map>
#include <span>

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
        n |= uint64_t(x&127)<<k;
        if (!(x&128)) return n;
    }
    throw std::invalid_argument("invalid metadata integer");
}
struct Fields {
    std::map<uint64_t,uint64_t> number;
    std::map<uint64_t,std::string> text;
    explicit Fields(Bytes b) {
        while (!b.empty()) {
            auto tag=varint(b), id=tag>>3;
            if (!(tag&7)) {number[id]=varint(b);continue;}
            size_t n=0;
            switch(tag&7) {
                case 1:n=8;break;
                case 2:n=varint(b);break;
                case 5:n=4;break;
                default:throw std::invalid_argument("invalid camera wire type");
            }
            require(n<=b.size(),"truncated camera metadata");
            if ((tag&7)==2) text[id]=std::string(reinterpret_cast<const char*>(b.data()),n);
            b=b.subspan(n);
        }
    }
};
std::vector<uint8_t> header(const std::filesystem::path& path) {
    std::ifstream in(path,std::ios::binary|std::ios::ate);
    auto end=in.tellg();
    if (end<78) return {};
    std::array<uint8_t,78> foot;
    in.seekg(-78,std::ios::end);
    require(bool(in.read(reinterpret_cast<char*>(foot.data()),78)),"cannot read footer");
    if (std::memcmp(foot.data()+46,"8db42d694ccc418790edff439fe026bf",32)) return {};
    require(!foot[1],"legacy Insta360 trailer unsupported");
    auto total=read<uint32_t>(foot,38), n=read<uint32_t>(foot,2);
    require(total<=end && total>=78 && n<=total-78 && n<=65536 && n%10==0,"invalid camera directory");
    std::vector<uint8_t> dir(n);
    in.seekg(-78LL-n,std::ios::end);
    require(bool(in.read(reinterpret_cast<char*>(dir.data()),n)),"short camera directory");
    for(size_t p=0;p<n;p+=10) if(dir[p]==1) {
        auto size=read<uint32_t>(dir,p+2), offset=read<uint32_t>(dir,p+6);
        require(size<=1048576 && uint64_t(size)+offset<=total-n-78,"invalid camera metadata offset");
        std::vector<uint8_t> data(size);
        in.seekg(-int64_t(total)+offset,std::ios::end);
        require(bool(in.read(reinterpret_cast<char*>(data.data()),size)),"short camera metadata");
        return data;
    }
    throw std::invalid_argument("missing camera metadata");
}
std::vector<float> numbers(std::string_view s) {
    std::vector<float> result;
    while(!s.empty()) {
        auto end=s.find('_');
        auto part=s.substr(0,end);
        float x;
        auto r=std::from_chars(part.data(),part.data()+part.size(),x);
        if (r.ec==std::errc{} && r.ptr==part.data()+part.size()) {
            require(std::isfinite(x),"nonfinite calibration");
            result.push_back(x);
        }
        if(end==s.npos) break;
        s.remove_prefix(end+1);
    }
    return result;
}
}

bool insta(Metadata& m,const std::filesystem::path& path,const Options& opt) {
    auto data=header(path);
    if(data.empty()) return false;
    Fields f(data);
    auto& i=m.info;
    i.layout="insta";i.model=f.text[2];i.color=f.text[22];
    require(i.model=="Insta360 X4" || i.model=="Insta360 X4 Air" || i.model=="Insta360 X5" ||
            i.model=="Insta360 X6","unsupported Insta360 model");
    if(i.proxy) {
        Fields p(header(opt.proxy));
        require(f.number[24] && f.number[24]==p.number[24] && i.model==p.text[2],"proxy capture mismatch");
    }
    m.front=f.number[80]==2?0:1;
    auto setting=f.number[68], detected=f.number[104];
    bool covered=setting==4 || setting==5 || setting==7 || setting==8 || setting==9 || setting==12 ||
                 detected==1 || detected==2 || (detected>=4 && detected<=8);
    if(opt.lens!="auto") covered=opt.lens!="bare";
    i.lens=covered?"covered":"bare";
    float cover=covered?(i.model=="Insta360 X4"?1.015f:i.model=="Insta360 X5"?1.024f:1.0225f):1.f;
    auto nums=numbers(f.text[111]);
    bool compact=nums.size()<55;
    if(compact) nums=numbers(f.text[54]);
    require(nums.size()>=(compact?39:55) && nums[0]==2,"missing dual-lens factory calibration");
    i.calibration=compact?"factory19":"factory27";
    auto& w=f.text[27];
    Fields window(Bytes(reinterpret_cast<const uint8_t*>(w.data()),w.size()));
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
        l.mirror=a[0];l.fx=a[1]*scale;l.fy=a[2]*scale;l.cover=cover;
        l.cx=((a[3]>=cw?a[3]-cw:a[3])-(cw-side)/2)*scale;
        l.cy=(a[4]-(ch-side)/2)*scale;
        l.transform=rz((90-a[7])*rad)*rx(a[5]*rad)*ry(a[6]*rad)*ry(k*pi);
        std::copy_n(a+11,13,l.d);
    }
    return true;
}
}
