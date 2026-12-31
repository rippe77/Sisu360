// Projection conventions adapted from reframe360.
#include "detail.hpp"
#include <algorithm>
#include <cstring>

namespace sisu360 {
namespace {
Vec ray(const Job& j,int x,int y) {
    float u=(2*x+1-j.width)*j.scale,v=(2*y+1-j.height)*j.scale;
    float r2=u*u+v*v;
    switch(j.projection) {
    case 0:return Vec{u,v,1}.unit();
    case 1:return Vec{2*u,2*v,1-r2}*(1/(1+r2));
    case 2:return Vec{2*u,2*v,1-u*u}.unit();
    default:{
        float r=sqrtf(r2);
        if(r==0) return {0,0,1};
        float angle=fminf(pi,r);
        return {u*sinf(angle)/r,v*sinf(angle)/r,cosf(angle)};
    }}
}
Surface surface(const AVFrame& f) {
    Surface s;
    s.width=f.width;s.height=f.height;
    require(!(s.width%2 || s.height%2),"even 420 dimensions required");
    switch(f.format) {
        case AV_PIX_FMT_YUV420P:case AV_PIX_FMT_YUVJ420P:break;
        case AV_PIX_FMT_YUV420P10LE:s.depth=10;break;
        case AV_PIX_FMT_NV12:s.packed=true;break;
        case AV_PIX_FMT_P010LE:s.packed=true;s.depth=10;break;
        default:throw std::invalid_argument("unsupported pixel format");
    }
    for(int k=0;k<3;++k){s.planes[k]=f.data[k];s.pitch[k]=f.linesize[k];}
    s.full=f.color_range==AVCOL_RANGE_JPEG || f.format==AV_PIX_FMT_YUVJ420P;
    if(f.colorspace==AVCOL_SPC_BT470BG || f.colorspace==AVCOL_SPC_SMPTE170M) {s.kr=.299f;s.kb=.114f;}
    if(f.colorspace==AVCOL_SPC_BT2020_NCL){s.kr=.2627f;s.kb=.0593f;}
    return s;
}
float sample(const Surface& s,int ch,float u,float v,int offset,int width,bool wrap) {
    int div=ch?2:1, plane=ch && s.packed?1:ch;
    width/=div;
    float x=(u+.5f)/div-.5f;
    float y=std::clamp((v+.5f)/div-.5f,0.f,float(s.height/div-1));
    if(!wrap) x=std::clamp(x,0.f,float(width-1));
    int ix=int(floorf(x)), iy=int(y);
    float fx=x-ix,fy=y-iy;
    int a=ix<0?width-1:ix,b=ix+1==width?(wrap?0:ix):ix+1;
    auto row=[&](int r){
        auto p=s.planes[plane]+ptrdiff_t(r)*s.pitch[plane];
        auto at=[&](int col)->float {
            int k=col+offset/div;
            if (s.packed && ch) k=2*k+ch-1;
            return s.depth==8?p[k]:float(reinterpret_cast<const uint16_t*>(p)[k]>>(s.packed?6:0))*.25f;
        };
        return at(a)*(1-fx)+at(b)*fx;
    };
    return row(iy)*(1-fy)+row(std::min(iy+1,s.height/div-1))*fy;
}
Vec pixel(const Surface& s,float u,float v,int offset,int w,bool wrap=false) {
    if(!std::isfinite(u) || !std::isfinite(v)) return {};
    float y=sample(s,0,u,v,offset,w,wrap);
    float cb=sample(s,1,u,v,offset,w,wrap)-128;
    float cr=sample(s,2,u,v,offset,w,wrap)-128;
    float chroma=s.full?(s.depth==10?255.75f:255.f):224.f;
    y=s.full?y/chroma:(y-16)/219;
    float b=y+2*(1-s.kb)*cb/chroma, r=y+2*(1-s.kr)*cr/chroma;
    return {b,(y-s.kb*b-s.kr*r)/(1-s.kr-s.kb),r};
}
Vec lens_pixel(const Job& j,Vec direction,int k) {
    const Lens& l=j.lens[k];
    Vec p=l.transform*direction;
    float x=p.x/(p.z+l.mirror),y=p.y/(p.z+l.mirror),r=x*x+y*y;
    auto d=l.d;
    float radial=1+r*(d[0]+r*(d[1]+r*(d[2]+r*(d[3]+r*d[4]))));
    float tx=d[5]+d[7]*r,ty=d[6]+d[8]*r;
    float u=x*radial+(r+2*x*x)*tx+2*x*y*ty+r*(d[9]+r*d[11]);
    float v=y*radial+(r+2*y*y)*ty+2*x*y*tx+r*(d[10]+r*d[12]);
    float e=l.cover;
    if(e!=1) {float a=acosf(std::clamp(p.z,-1.f,1.f))*2/pi;e-=.0052f*(1-a*a);}
    auto& s=j.surface[k];
    return pixel(s,l.cx+l.fx*u*e,l.cy+l.fy*v*e,s.width==s.height?0:k*s.height,s.height);
}
Vec eac(const Job& j,Vec p) {
    float ax=fabsf(p.x),ay=fabsf(p.y),az=fabsf(p.z),a,b;
    int offset,track;
    if(ax>=ay && ax>=az) {
        track=0;offset=p.x<0?0:2720;a=p.x<0?p.z:-p.z;b=p.y;
    } else if(ay>=az) {
        track=1;offset=p.y>0?0:2720;a=p.y>0?-p.z:p.z;b=-p.x;
    } else {
        track=p.z<0;offset=1376;a=track?-p.y:p.x;b=track?-p.x:p.y;
    }
    auto& s=j.surface[track];
    float d=std::max({ax,ay,az});
    float u=(.5f+2/pi*atan2f(a,d))*(offset==1376?1344:1312)-.5f;
    float v=(.5f+2/pi*atan2f(b,d))*1344-.5f;
    if(offset==1376) return pixel(s,u,v,offset,1344);
    if(u<624) return pixel(s,u,v,offset,688);
    if(u>=687) return pixel(s,u-624,v,offset+688,688);
    float t=(u-624)/63;
    return pixel(s,u,v,offset,688)*(1-t)+pixel(s,u-624,v,offset+688,688)*t;
}
Vec project(const Job& j,Vec p) {
    if(j.layout==2) return eac(j,p);
    if(j.layout==0) {
        auto& s=j.surface[0];
        return pixel(s,(.5f+atan2f(p.x,p.z)/(2*pi))*s.width-.5f,
                     (.5f+asinf(std::clamp(p.y,-1.f,1.f))/pi)*s.height-.5f,0,s.width,true);
    }
    constexpr float seam=.025f;
    if(fabsf(p.z)>=seam) return lens_pixel(j,p,p.z<0);
    float t=.5f+.5f*p.z/seam;
    return lens_pixel(j,p,0)*t+lens_pixel(j,p,1)*(1-t);
}
size_t row_size(const View& v) {
    require(v.width>0 && v.width<=16384 && v.height>0 && v.height<=16384 &&
            int64_t(v.width)*v.height<=67108864 && (v.bits==8 || v.bits==16),"invalid output size or depth");
    return size_t(v.width)*3*(v.bits/8);
}
}

Image Frame::render(const View& v) const {
    Image im{v.width, v.height, v.bits, row_size(v), {}};
    im.pixels.resize(im.stride*im.height);
    render_into(v,im.data(),im.stride,im.pixels.size());
    return im;
}
void Frame::render_into(const View& v,void* dst,size_t stride,size_t bytes) const {
    size_t minimum=row_size(v);
    require(dst && stride>=minimum && bytes>=minimum && (bytes-minimum)/stride>=size_t(v.height-1),"short target");
    require(v.stabilization=="camera","only camera-relative rendering is available");
    require(std::isfinite(v.yaw) && std::isfinite(v.pitch) && std::isfinite(v.roll),"invalid angle");
    Job j{};
    j.width=v.width;j.height=v.height;
    if(v.projection=="rectilinear") j.projection=0;
    else if(v.projection=="stereographic") j.projection=1;
    else if(v.projection=="panini") j.projection=2;
    else if(v.projection=="fisheye") j.projection=3;
    else throw std::invalid_argument("unknown projection");
    constexpr int limit[]={145,340,175,220};
    require(v.fov>=5 && v.fov<=limit[j.projection],"FOV outside projection limits");
    float half=float(v.fov)*rad/2;
    j.scale=(j.projection==3?half:tanf(j.projection==0?half:half/2))/v.width;
    j.layout=info().layout=="insta"?1:info().layout=="max_eac"?2:0;
    j.view=ry(float(std::remainder(v.yaw,360.))*rad)*rx(float(std::remainder(v.pitch,360.))*rad)*rz(float(std::remainder(v.roll,360.))*rad);
    for(int k=0;k<2;k++){
        j.lens[k]=data_->meta->lens[k];
        auto& f=*data_->pic[k%info().tracks];
        require(f.width==info().width && f.height==info().height,"source dimensions changed");
        j.surface[k]=surface(f);
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(v.width*v.height>=64000)
#endif
    for(int y=0;y<v.height;y++) {
        auto out=static_cast<uint8_t*>(dst)+stride*y;
        for(int x=0;x<v.width;x++) {
            Vec color=project(j,j.view*ray(j,x,y));
            float channels[]={color.x,color.y,color.z};
            for(float c:channels) {
                c=std::clamp(c,0.f,1.f);
                if(v.bits==8) *out++=uint8_t(c*255+.5f);
                else {uint16_t value=uint16_t(c*65535+.5f);std::memcpy(out,&value,2);out+=2;}
            }
        }
    }
}
}
