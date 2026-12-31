// Colour-only adjoint of the two-bank optical map. Geometry and ray membership stay fixed.
#include <cuda_runtime.h>
#include <cstdint>

namespace {
constexpr int side = 16;
constexpr int lanes = side * side;

struct Attributes {
    const float2 *centre;
    const float3 *ellipse;
    const float *opacity;
    const int *start;
    const int *order;
    int points, count;
    float4 *sums;
};

struct Image {
    const float4 *rgbz;
    const float *alpha;
};

struct Atom {
    float2 centre;
    float3 ellipse;
    float peak;
    int id;
};

// A ray sends each surviving primitive its forward contribution times the error
// and a scalar normalization. No derivative of a position, depth or shape is formed.
__global__ void accumulate(Attributes a, Image base, Image extra, const float *depth,
                           const unsigned char *rgb, int width, int height, int anchored, int second) {
    const int k = threadIdx.x;
    const int col = blockIdx.x * side + k % side;
    const int row = blockIdx.y * side + k / side;
    const int tile = (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
    const int last = tile + 1 == gridDim.x * gridDim.y * gridDim.z ? a.count : a.start[tile + 1];
    const int pixel = (int(blockIdx.z) * height + row) * width + col;
    float4 source = make_float4(0.f,0.f,0.f,0.f);
    if (col < width && row < height) {
        const float b = extra.alpha[pixel];
        const bool active = b >= .5f;
        float4 c = base.rgbz[pixel];
        float z = base.alpha[pixel] >= .5f ? c.w : 0.f;
        if (active) {
            const float4 d = extra.rgbz[pixel];
            const float bg = .05f * (1.f - b);
            c.x += .35f * ((d.x-bg)/b - c.x);
            c.y += .35f * ((d.y-bg)/b - c.y);
            c.z += .35f * ((d.z-bg)/b - c.z);
            z = d.w;
        }
        float mass = second ? (active ? .35f/b : 0.f) : (active ? .65f : 1.f);
        if (anchored) {
            const float d = depth[pixel] * .001f;
            const float gap = (z-d)/.08f;
            mass *= d >= .3f ? .12f + .88f / (1.f + gap*gap) : .24f;
        }
        source = make_float4(mass * (rgb[pixel*3]/255.f - c.x),
                             mass * (rgb[pixel*3+1]/255.f - c.y),
                             mass * (rgb[pixel*3+2]/255.f - c.z), mass);
    }
    float left = source.w > 0.f ? 1.f : 0.f;
    __shared__ Atom atoms[lanes];
    for (int p = a.start[tile]; p < last; p += lanes) {
        if (!__syncthreads_count(left > 0.f)) return;
        if (p + k < last) {
            const int ix = a.order[p+k];
            const int id = ix - int(blockIdx.z)*a.points;
            atoms[k] = Atom{a.centre[ix],a.ellipse[ix],a.opacity[id],id};
        }
        __syncthreads();
        const int end = min(lanes, last-p);
        for (int j=0; j<end && left>0.f; ++j) {
            const Atom q = atoms[j];
            const float x = float(col)+.5f-q.centre.x;
            const float y = float(row)+.5f-q.centre.y;
            const float3 h = q.ellipse;
            const float power = .5f * (h.x*x*x + h.z*y*y) + h.y*x*y;
            const float alpha = fminf(.999f, q.peak * __expf(-power));
            if (power < 0.f || alpha < 1.f/255.f) continue;
            const float v = left * alpha;
            left *= 1.f-alpha;
            if (left <= 1.e-4f) {
                left = 0.f;
                break;
            }
            float4 *m = a.sums + q.id;
#ifdef SG_PER_CAMERA
            m += blockIdx.z*a.points;
#endif
            atomicAdd(&m->x,v*source.x);
            atomicAdd(&m->y,v*source.y);
            atomicAdd(&m->z,v*source.z);
            atomicAdd(&m->w,v*source.w);
        }
    }
}
} // namespace

#ifdef SG_PER_CAMERA
#define SG_ADJOINT_ENTRY viewwise_adjoint
#else
#define SG_ADJOINT_ENTRY rgb_adjoint
#endif
extern "C" int SG_ADJOINT_ENTRY(cudaStream_t stream, int views, int w, int h, int anchor, int second,
                            int n, int count, const float2 *uv, const float3 *ellipse,
                            const float *opacity, const int *start, const int *order, float4 *out,
                            const float4 *old_rgb, const float *old_alpha, const float4 *new_rgb,
                            const float *new_alpha, const float *depth, const unsigned char *rgb) {
    if (views <= 0 || views > 1024 || w <= 0 || h <= 0 || n <= 0 || count < 0 ||
        (int64_t(views)*w*h > INT32_MAX/3) || int64_t(views)*n > INT32_MAX) return -1;
    if (count == 0) return 0;
    const Attributes a{uv,ellipse,opacity,start,order,n,count,out};
    const dim3 grid((w+side-1)/side,(h+side-1)/side,views);
    accumulate<<<grid,lanes,0,stream>>>(a, Image{old_rgb,old_alpha}, Image{new_rgb,new_alpha},
                                       depth,rgb,w,h,anchor,second);
    return int(cudaGetLastError());
}
