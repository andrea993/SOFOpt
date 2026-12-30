#ifndef SOFOPT_LIBITF_H
#define SOFOPT_LIBITF_H

#ifdef _WIN32
  #define DLL_EXPORT __declspec(dllexport)
#else
  #define DLL_EXPORT
#endif

#ifdef __cplusplus
extern "C" {
#else
#include <stdbool.h>
#endif

typedef struct {
    double* Kx;         /* B_cols x A_rows, to be released with free() */
    double* Ky;         /* B_cols x C_rows, to be released with free() */
    double init_cost;
    double optim_cost;
    char result[256];
} OptimOutput_C;

/*
 * C interface of SolveOutputFeedback, see SOFOpt_Core.hpp. Matrices are stored
 * by columns. Kx0 can be NULL with zero dimensions, for the LQR start.
 * spectral_measure is "energytrace" (recommended) or "logsumexp"; beta = 0
 * selects its default. On failure Kx and Ky are NULL and result contains the
 * error message.
 */
DLL_EXPORT OptimOutput_C SOFOpt_Solve_C(
    const double* A, int A_rows, int A_cols,
    const double* B, int B_rows, int B_cols,
    const double* C, int C_rows, int C_cols,
    const double* Q, int Q_rows, int Q_cols,
    const double* R, int R_rows, int R_cols,
    const double* X0, int X0_size,
    const double* Kx0, int Kx0_rows, int Kx0_cols,
    const bool* ConstraintGain, int ConstraintGain_rows, int ConstraintGain_cols,
    const double* ConstraintGainValues, int ConstraintGainValues_rows, int ConstraintGainValues_cols,
    bool use_P_precond,
    double rho_alpha,
    double beta,
    double r,
    double c,
    const char* spectral_measure
  );

#ifdef __cplusplus
}
#endif

#endif /* SOFOPT_LIBITF_H */
