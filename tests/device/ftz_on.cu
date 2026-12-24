// Device half, compiled with -ftz=true: the variant under measurement.
#define FTZ_RUN run_ftz_on
#define FTZ_RUN_ATAN2 run_ftz_on_atan2
#define FTZ_RUN_HYPOT run_ftz_on_hypot
#define FTZ_RUN_POW run_ftz_on_pow
#define FTZ_RUN_FMOD run_ftz_on_fmod
#define FTZ_RUN_REMAINDER run_ftz_on_remainder
#define FTZ_RUN_FMA run_ftz_on_fma
#define FTZ_RUN_COPYSIGN run_ftz_on_copysign
#define FTZ_RUN_MIN run_ftz_on_min
#define FTZ_RUN_MAX run_ftz_on_max
#define FTZ_RUN_TYPED run_ftz_on_typed
#define FTZ_RUN_COMPLEX_UNARY run_ftz_on_complex_unary
#define FTZ_RUN_COMPLEX_ANALYTIC run_ftz_on_complex_analytic
#define FTZ_RUN_COMPLEX_BINARY run_ftz_on_complex_binary
#include "ftz_kernel.h"
