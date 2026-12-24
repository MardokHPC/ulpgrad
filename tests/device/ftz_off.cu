// Device half, compiled with -ftz=false: the reference variant.
#define FTZ_RUN run_ftz_off
#define FTZ_RUN_ATAN2 run_ftz_off_atan2
#define FTZ_RUN_HYPOT run_ftz_off_hypot
#define FTZ_RUN_POW run_ftz_off_pow
#define FTZ_RUN_FMOD run_ftz_off_fmod
#define FTZ_RUN_REMAINDER run_ftz_off_remainder
#define FTZ_RUN_FMA run_ftz_off_fma
#define FTZ_RUN_COPYSIGN run_ftz_off_copysign
#define FTZ_RUN_MIN run_ftz_off_min
#define FTZ_RUN_MAX run_ftz_off_max
#define FTZ_RUN_TYPED run_ftz_off_typed
#define FTZ_RUN_COMPLEX_UNARY run_ftz_off_complex_unary
#define FTZ_RUN_COMPLEX_ANALYTIC run_ftz_off_complex_analytic
#define FTZ_RUN_COMPLEX_BINARY run_ftz_off_complex_binary
#include "ftz_kernel.h"
