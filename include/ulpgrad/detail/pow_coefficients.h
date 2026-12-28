// SPDX-License-Identifier: MIT
#pragma once

// Coefficients of the complex analytic binary64 log and exp fits. **Generated file.**
// Regenerate with `python experiments/m12_pow/generate_coefficients_pow.py`;
// the pattern next to each constant is the binary64 word the header computes
// with, and the fits are chebyfit of the exact functions, never hand truncations.

namespace ulpgrad {
namespace detail {
namespace pow_coeffs {

constexpr double c0 = 1.0000000000000013;  // 0x3FF0000000000006
constexpr double c1 = 0.5000000000000001;  // 0x3FE0000000000001
constexpr double c2 = 0.16666666666615648;  // 0x3FC5555555550D88
constexpr double c3 = 0.041666666666624164;  // 0x3FA5555555553D68
constexpr double c4 = 0.008333333367311603;  // 0x3F811111123BF154
constexpr double c5 = 0.0013888888917196719;  // 0x3F56C16C17889EF1
constexpr double c6 = 0.0001984119064754424;  // 0x3F2A01994C849582
constexpr double c7 = 2.4801521322368692e-05;  // 0x3EFA019B9149A41C
constexpr double c8 = 2.7632640675430236e-06;  // 0x3EC72E107C874DE9
constexpr double c9 = 2.7620075879983367e-07;  // 0x3E928917C89A43A7

constexpr double r0 = 0.3333333333333335;  // 0x3FD5555555555558
constexpr double r1 = 0.19999999999949752;  // 0x3FC99999999952E2
constexpr double r2 = 0.14285714312987743;  // 0x3FC2492492DF148D
constexpr double r3 = 0.1111110556739754;  // 0x3FBC71C62E5800A1
constexpr double r4 = 0.09091444562630861;  // 0x3FB7462B4AB2EF6B
constexpr double r5 = 0.07665860800278021;  // 0x3FB39FE606542DDE
constexpr double r6 = 0.07308224842521703;  // 0x3FB2B584AAE78A57

constexpr double ln2_hi = 0.6931471804855391;  // 0x3FE62E42FEF00000
constexpr double ln2_lo = 7.440617110012397e-11;  // 0x3DD473DE6AF278ED
constexpr double inv_ln2 = 1.4426950408889634;  // 0x3FF71547652B82FE

}  // namespace pow_coeffs
}  // namespace detail
}  // namespace ulpgrad
