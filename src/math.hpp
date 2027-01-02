#pragma once
#include <cmath>
#ifdef __CUDACC__
#define S360_HD __host__ __device__
#else
#define S360_HD
#endif

namespace sisu360 {
template <class T> S360_HD inline T bounded(T v, T low, T high) {
    return v < low ? low : v > high ? high : v;
}

constexpr double pi64=3.14159265358979323846;
constexpr float pi=float(pi64);
constexpr float rad=pi/180.f;
template <typename T> struct Vector3 {
    T x,y,z;
    S360_HD Vector3 operator+(Vector3 b) const { return {x+b.x,y+b.y,z+b.z}; }
    S360_HD Vector3 operator-(Vector3 b) const { return {x-b.x,y-b.y,z-b.z}; }
    S360_HD Vector3 operator*(T f) const { return {x*f,y*f,z*f}; }
    S360_HD T dot(Vector3 b) const { return x*b.x+y*b.y+z*b.z; }
    Vector3 cross(Vector3 b) const { return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x}; }
    S360_HD Vector3 unit() const {
        return *this * (T(1) / std::sqrt(std::fmax(T(1e-20), dot(*this))));
    }
    template <typename U> Vector3<U> as() const { return {U(x), U(y), U(z)}; }
};
using Vec = Vector3<float>;
using Vec64 = Vector3<double>;
template <typename T> struct Matrix3 {
    Vector3<T> a{1,0,0},b{0,1,0},c{0,0,1};
    S360_HD Vector3<T> operator*(Vector3<T> v) const { return a*v.x+b*v.y+c*v.z; }
    Matrix3 operator*(Matrix3 m) const { return {*this*m.a,*this*m.b,*this*m.c}; }
    Matrix3 inv() const { return {{a.x,b.x,c.x},{a.y,b.y,c.y},{a.z,b.z,c.z}}; }
    template <typename U> Matrix3<U> as() const {
        return {a.template as<U>(), b.template as<U>(), c.template as<U>()};
    }
};
using Mat = Matrix3<float>;
using Mat64 = Matrix3<double>;
inline Mat ry(float t) { return {{cosf(t),0,-sinf(t)},{0,1,0},{sinf(t),0,cosf(t)}}; }
inline Mat rx(float t) { return {{1,0,0},{0,cosf(t),sinf(t)},{0,-sinf(t),cosf(t)}}; }
inline Mat rz(float t) { return {{cosf(t),sinf(t),0},{-sinf(t),cosf(t),0},{0,0,1}}; }
template <typename Scalar, typename Rotation> struct LensModel {
    Rotation transform;
    Scalar mirror,fx,fy,cx,cy,d[13];
};
using Lens = LensModel<float, Mat>;
using SamplingLens = LensModel<double, Mat64>;
struct Surface {
    const unsigned char* planes[3]{};
    int pitch[3]{}, width=0,height=0,depth=8;
    bool packed=false, full=false, cubic=false, reference_levels=false;
    float kr=.2126f,kb=.0722f;
    // Chroma origin relative to the first luma sample, in luma pixels.
    float chroma_x=.5f, chroma_y=.5f;
};
inline constexpr int seam_steps = 120;
// Keep the factory geometry and sensor-row transforms in double precision
// until the four corners are converted to the reference's float attributes.
struct CellOptics {
    SamplingLens lens[2];
    Mat64 pose[2][17];
    double apart[seam_steps];
};
struct SeamShift {
    float apart;
    Vec colour;
};
namespace reference {
struct GradePoint;
}
struct Job {
    Surface surface[2];
    Lens lens[2];
    int layout=0, projection=0, width=0,height=0,bits=8;
    float scale=1;
    Mat view;
    // Both cell paths need double precision up to the sample coordinates.
    double focal = 1;
    Mat64 precise_view, image_from_world;
    const CellOptics* optics = nullptr;
    const reference::GradePoint* grade = nullptr;
    Mat pose[2][17];
    bool rolling=false, supersample=false, adaptive=false, cells=false, small=false;
    SeamShift shifts[seam_steps];
};
}
