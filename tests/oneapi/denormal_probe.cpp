// tests/oneapi/denormal_probe.cpp: what icpx leaves the x86 denormal mode at by default.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

#if defined(__x86_64__) || defined(__i386__)
#include <xmmintrin.h>
#endif

namespace {

float from_bits(std::uint32_t bits) {
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof value);
    return value;
}

std::uint32_t bits_of(float value) {
    std::uint32_t bits = 0u;
    std::memcpy(&bits, &value, sizeof bits);
    return bits;
}

}  // namespace

int main() {
#if defined(__x86_64__) || defined(__i386__)
    const unsigned mxcsr = _mm_getcsr();
    std::printf("mxcsr=0x%08x ftz=%u daz=%u\n", mxcsr, (mxcsr >> 15) & 1u, (mxcsr >> 6) & 1u);
#endif
    const float tiny = from_bits(0x00000001u);
    const float smallest_normal = from_bits(0x00800000u);
    volatile float v_tiny = tiny;
    volatile float v_normal = smallest_normal;
    const float doubled = v_tiny * 2.0f;
    const float halved = v_normal * 0.5f;
    const float fused = std::fmaf(v_tiny, 2.0f, 0.0f);
    std::printf("min_subnormal*2=0x%08x min_normal*0.5=0x%08x fma(min_subnormal,2,0)=0x%08x\n",
                bits_of(doubled), bits_of(halved), bits_of(fused));
    return 0;
}
