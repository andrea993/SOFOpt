#ifndef SOLVER_FROM_LQR_C_H
#define SOLVER_FROM_LQR_C_H

#ifdef _WIN32
  #define DLL_EXPORT __declspec(dllexport)
#else
  #define DLL_EXPORT
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    double* Kx;
    double* Ky;
    double init_cost;
    double optim_cost;
    char result[256];
} OptimOutput_C;

DLL_EXPORT OptimOutput_C Optim_KxOut_C(
    const double* A, int A_rows, int A_cols,
    const double* B, int B_rows, int B_cols,
    const double* C, int C_rows, int C_cols,
    const double* Q, int Q_rows, int Q_cols,
    const double* R, int R_rows, int R_cols,
    const double* X0, int X0_size,
    const bool* ConstraintGain, int ConstraintGain_rows, int ConstraintGain_cols,
    const double* ConstraintGainValues, int ConstraintGainValues_rows, int ConstraintGainValues_cols,
    bool use_P_precond,
    double rho_alpha,
    double beta, // Softmax spectral absicssa
    double r, //Softplus cost
    double c //Softplus cost
  );

/*
 * Variant with a caller-provided initial full-state gain. Kx0 must use
 * column-major storage and have dimensions B_cols x A_rows.
 * It may be stable or unstable.
 */
DLL_EXPORT OptimOutput_C Optim_KxOut_WithKx0_C(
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
    double c
  );

/*
 * Variant with a selectable spectral measure: "energytrace" (recommended) or
 * "logsumexp"; beta = 0 selects its default. Kx0 may be null with zero
 * dimensions, for the LQR start. The two functions above always use
 * LogSumExp, so that the meaning of their beta does not change.
 */
DLL_EXPORT OptimOutput_C Optim_KxOut_WithMeasure_C(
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

#endif // SOLVER_FROM_LQR_C_H
