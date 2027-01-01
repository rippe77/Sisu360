#pragma once
#include <cmath>
#ifdef __CUDACC__
#define S360_HD __host__ __device__
#else
#define S360_HD
#endif

namespace sisu360 {
constexpr float pi=3.14159265358979323846f;
constexpr float rad=pi/180.f;
struct Vec {
    float x,y,z;
    S360_HD Vec operator+(Vec b) const { return {x+b.x,y+b.y,z+b.z}; }
    S360_HD Vec operator-(Vec b) const { return {x-b.x,y-b.y,z-b.z}; }
    S360_HD Vec operator*(float f) const { return {x*f,y*f,z*f}; }
    S360_HD float dot(Vec b) const { return x*b.x+y*b.y+z*b.z; }
    Vec cross(Vec b) const { return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x}; }
    S360_HD Vec unit() const { return *this*(1.f/sqrtf(fmaxf(1e-20f,dot(*this)))); }
};
struct Mat {
    Vec a{1,0,0},b{0,1,0},c{0,0,1};
    S360_HD Vec operator*(Vec v) const { return a*v.x+b*v.y+c*v.z; }
    Mat operator*(Mat m) const { return {*this*m.a,*this*m.b,*this*m.c}; }
    Mat inv() const { return {{a.x,b.x,c.x},{a.y,b.y,c.y},{a.z,b.z,c.z}}; }
};
inline Mat ry(float t) { return {{cosf(t),0,-sinf(t)},{0,1,0},{sinf(t),0,cosf(t)}}; }
inline Mat rx(float t) { return {{1,0,0},{0,cosf(t),sinf(t)},{0,-sinf(t),cosf(t)}}; }
inline Mat rz(float t) { return {{cosf(t),sinf(t),0},{-sinf(t),cosf(t),0},{0,0,1}}; }
template <typename Scalar, typename Rotation> struct LensModel {
    Rotation transform;
    Scalar mirror,fx,fy,cx,cy,d[13];
};
using Lens = LensModel<float, Mat>;
struct Surface {
    const unsigned char* planes[3]{};
    int pitch[3]{}, width=0,height=0,depth=8;
    bool packed=false, full=false, cubic=false, reference_levels=false;
    float kr=.2126f,kb=.0722f;
    // Chroma origin relative to the first luma sample, in luma pixels.
    float chroma_x=.5f, chroma_y=.5f;
};
inline constexpr int seam_steps = 120;
struct SeamShift {
    float apart;
    Vec colour;
};
struct Job {
    Surface surface[2];
    Lens lens[2];
    int layout=0, projection=0, width=0,height=0,bits=8;
    float scale=1;
    Mat view;
    Mat pose[2][17];
    bool rolling=false, supersample=false, adaptive=false, cells=false, small=false;
    SeamShift shifts[seam_steps];
};
}
