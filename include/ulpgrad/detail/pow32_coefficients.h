// SPDX-License-Identifier: MIT
#pragma once

// Coefficients of pow's internal float32 double-float log and exp core. **Generated file.**
// Regenerate with `python experiments/m12_pow/generate_coefficients_pow32.py`;
// the pattern next to each constant is the binary32 word the header computes with.

namespace ulpgrad {
namespace detail {
namespace pow32_coeffs {

constexpr float ln2_hi = 0.6931471824645996f;  // 0x3F317218
constexpr float ln2_lo = -1.9046542121259336e-09f;  // 0xB102E308
constexpr float inv_ln2 = 1.4426950216293335f;  // 0x3FB8AA3B
constexpr float log_c1_hi = 0.3333333432674408f;  // 0x3EAAAAAB
constexpr float log_c1_lo = -9.934107758624577e-09f;  // 0xB22AAAAB
constexpr float log_c2_hi = 0.20000000298023224f;  // 0x3E4CCCCD
constexpr float log_c2_lo = -2.9802322831784522e-09f;  // 0xB14CCCCD
constexpr float log_c3 = 0.1428571492433548f;  // 0x3E124925
constexpr float log_c4 = 0.1111111119389534f;  // 0x3DE38E39
constexpr float log_c5 = 0.09090909361839294f;  // 0x3DBA2E8C
constexpr float log_c6 = 0.07692307978868484f;  // 0x3D9D89D9
constexpr float exp_t0_hi = 0.1666666716337204f;  // 0x3E2AAAAB
constexpr float exp_t0_lo = -4.967053879312289e-09f;  // 0xB1AAAAAB
constexpr float exp_t1_hi = 0.0416666679084301f;  // 0x3D2AAAAB
constexpr float exp_t1_lo = -1.2417634698280722e-09f;  // 0xB0AAAAAB
constexpr float exp_t2 = 0.008333333767950535f;  // 0x3C088889
constexpr float exp_t3 = 0.0013888889225199819f;  // 0x3AB60B61
constexpr float exp_t4 = 0.00019841270113829523f;  // 0x39500D01
constexpr float exp_t5 = 2.4801587642286904e-05f;  // 0x37D00D01
constexpr float exp_t6 = 2.7557318844628753e-06f;  // 0x3638EF1D
constexpr float exp_t7 = 2.755731998149713e-07f;  // 0x3493F27E

}  // namespace pow32_coeffs
}  // namespace detail
}  // namespace ulpgrad
