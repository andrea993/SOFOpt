#include "SOF_Problem.h"
#include "SOFOpt_SQP.hpp"
#include "SOFOpt_LibItf.h"
#include <Eigen/Dense>
#include <vector>
#include <cstring>
#include <cstdlib>
#include <exception>
#include <cmath>

//#define DEBUG

namespace
{
OptimOutput_C Optim_KxOut_Impl(
    const double* A, int A_rows, int A_cols,
    const double* B, int B_rows, int B_cols,
    const double* C, int C_rows, int C_cols,
    const double* Q, int Q_rows, int Q_cols,
    const double* R, int R_rows, int R_cols,
    const double* X0, int X0_size,
    const bool* ConstraintGain, int ConstraintGain_rows, int ConstraintGain_cols,
    const double* ConstraintGainValues, int ConstraintGainValues_rows, int ConstraintGainValues_cols,
    bool use_P_precond,
    double rho_alpha, double beta, double r, double c,
    const double* Kx0, int Kx0_rows, int Kx0_cols,
    const char* spectral_measure
)
{
    OptimOutput_C result{};
    result.Kx = nullptr;
    result.Ky = nullptr;
    result.init_cost = 0.0;
    result.optim_cost = 0.0;
    std::strcpy(result.result, "Unknown optimization error");

    try {

#ifdef DEBUG
    std::cout << "Inside Optim_KxOutn" << std::endl;
#endif

        // Input validation
    if (!A || !B || !C || !Q || !R || !X0 || !ConstraintGain || !ConstraintGainValues || !spectral_measure) {
        throw std::invalid_argument("Null pointer passed as argument");
    }

    if ((Kx0 == nullptr) != (Kx0_rows == 0 && Kx0_cols == 0)) {
        throw std::invalid_argument("Kx0 must be null with zero dimensions, or a valid Nu x Nx matrix");
    }

    if (A_rows <= 0 || A_cols <= 0 || B_rows <= 0 || B_cols <= 0 ||
        C_rows <= 0 || C_cols <= 0 || Q_rows <= 0 || Q_cols <= 0 ||
        R_rows <= 0 || R_cols <= 0 || X0_size <= 0 ||
        ConstraintGain_rows <= 0 || ConstraintGain_cols <= 0 ||
        ConstraintGainValues_rows <= 0 || ConstraintGainValues_cols <= 0) {
        throw std::invalid_argument("Invalid matrix dimensions");
    }

    // Dimension consistency checks
    if (A_rows != A_cols || A_rows != B_rows || 
        C_cols != A_cols ||
        A_cols != Q_rows || Q_rows != Q_cols ||
        B_cols != R_cols || R_rows != R_cols ||
        X0_size != A_rows ||
        ConstraintGain_rows != B_cols ||
        ConstraintGain_cols != C_rows ||
        ConstraintGainValues_rows != B_cols ||
        ConstraintGainValues_cols != C_rows) {
        throw std::invalid_argument("Inconsistent matrix dimensions");
    }

    if (Kx0 != nullptr && (Kx0_rows != B_cols || Kx0_cols != A_rows)) {
        throw std::invalid_argument("Kx0 must have dimensions B_cols x A_rows");
    }

    if (!std::isfinite(rho_alpha) || rho_alpha < 0.0) {
        throw std::invalid_argument("rho_alpha must be a non-negative finite scalar");
    }
    if (!std::isfinite(beta) || beta < 0.0) {
        throw std::invalid_argument("beta must be a positive finite scalar, or 0 for the default");
    }
    if (!std::isfinite(r) || r < 0.0) {
        throw std::invalid_argument("r must be a non-negative finite scalar");
    }
    if (!std::isfinite(c) || c <= 0.0) {
        throw std::invalid_argument("c must be a positive finite scalar");
    }
    

#ifdef DEBUG
    std::cout << "A_rows: " << A_rows << ", A_cols: " << A_cols << std::endl;
    std::cout << "B_rows: " << B_rows << ", B_cols: " << B_cols << std::endl;
    std::cout << "C_rows: " << C_rows << ", C_cols: " << C_cols << std::endl;
    std::cout << "Q_rows: " << Q_rows << ", Q_cols: " << Q_cols << std::endl;
    std::cout << "R_rows: " << R_rows << ", R_cols: " << R_cols << std::endl;
    std::cout << "X0_size: " << X0_size << std::endl;
    std::cout << "ConstraintGain_rows: " << ConstraintGain_rows << ", ConstraintGain_cols: " << ConstraintGain_cols << std::endl;
    std::cout << "ConstraintGainValues_rows: " << ConstraintGainValues_rows << ", ConstraintGainValues_cols: " << ConstraintGainValues_cols << std::endl;
#endif


    Eigen::Map<const Eigen::MatrixXd> A_map(A, A_rows, A_cols);
    Eigen::Map<const Eigen::MatrixXd> B_map(B, B_rows, B_cols);
    Eigen::Map<const Eigen::MatrixXd> C_map(C, C_rows, C_cols);
    Eigen::Map<const Eigen::MatrixXd> Q_map(Q, Q_rows, Q_cols);
    Eigen::Map<const Eigen::MatrixXd> R_map(R, R_rows, R_cols);
    Eigen::Map<const Eigen::VectorXd> X0_map(X0, X0_size);
    Eigen::Map<const Eigen::Matrix<bool, Eigen::Dynamic, Eigen::Dynamic>> ConstraintGain_map(ConstraintGain, ConstraintGain_rows, ConstraintGain_cols);
    Eigen::Map<const Eigen::MatrixXd> ConstraintGainValues_map(ConstraintGainValues, ConstraintGainValues_rows, ConstraintGainValues_cols);

#ifdef DEBUG
    std::cout << "A: \n" << A_map << std::endl;
    std::cout << "B: \n" << B_map << std::endl;
    std::cout << "C: \n" << C_map << std::endl;
    std::cout << "Q: \n" << Q_map << std::endl;
    std::cout << "R: \n" << R_map << std::endl;
    std::cout << "X0: \n" << X0_map << std::endl;
    std::cout << "ConstraintGain: \n" << ConstraintGain_map << std::endl;
    std::cout << "ConstraintGainValues: \n" << ConstraintGainValues_map << std::endl;
#endif

    SOF_Problem problem;
    problem.A = A_map;
    problem.B = B_map;
    problem.C = C_map;
    problem.Q = Q_map;
    problem.R = R_map;
    problem.X0 = X0_map;
    problem.ConstraintGain = ConstraintGain_map;
    problem.ConstraintGainValues = ConstraintGainValues_map;
    if (Kx0 != nullptr) {
        problem.Kx0 = Eigen::Map<const Eigen::MatrixXd>(Kx0, Kx0_rows, Kx0_cols);
    }
    problem.use_P_precond = use_P_precond;
    problem.rho_alpha = rho_alpha;
    problem.beta = beta;
    problem.r = r;
    problem.c = c;
    problem.spectral_measure = SpectralMeasureFromName(spectral_measure);

    auto sol = SolveOutputFeedback(problem);
       

#ifdef DEBUG
    std::cout << "Kx: \n" << sol.Kx << std::endl;
    std::cout << "Ky: \n" << sol.Ky << std::endl;
#endif

    result.Kx = static_cast<double*>(std::malloc(sol.Kx.size() * sizeof(double)));
    result.Ky = static_cast<double*>(std::malloc(sol.Ky.size() * sizeof(double)));
    if (!result.Kx || !result.Ky) {
        std::free(result.Kx);
        std::free(result.Ky);
        result.Kx = nullptr;
        result.Ky = nullptr;
        throw std::bad_alloc();
    }
    std::copy(sol.Kx.data(), sol.Kx.data() + sol.Kx.size(), result.Kx);
    std::copy(sol.Ky.data(), sol.Ky.data() + sol.Ky.size(), result.Ky);
    result.init_cost = sol.init_cost;
    result.optim_cost = sol.optim_cost;
    std::strncpy(result.result, sol.result.c_str(), sizeof(result.result) - 1);
    result.result[sizeof(result.result) - 1] = '\0';

    } catch (const std::exception& e) {
        std::free(result.Kx);
        std::free(result.Ky);
        result.Kx = nullptr;
        result.Ky = nullptr;
        std::strncpy(result.result, e.what(), sizeof(result.result) - 1);
        result.result[sizeof(result.result) - 1] = '\0';
    } catch (...) {
        std::free(result.Kx);
        std::free(result.Ky);
        result.Kx = nullptr;
        result.Ky = nullptr;
        std::strncpy(result.result, "Unknown non-standard exception", sizeof(result.result) - 1);
        result.result[sizeof(result.result) - 1] = '\0';
    }

    return result;
}
} // namespace

OptimOutput_C Optim_KxOut_C(
    const double* A, int A_rows, int A_cols,
    const double* B, int B_rows, int B_cols,
    const double* C, int C_rows, int C_cols,
    const double* Q, int Q_rows, int Q_cols,
    const double* R, int R_rows, int R_cols,
    const double* X0, int X0_size,
    const bool* ConstraintGain, int ConstraintGain_rows, int ConstraintGain_cols,
    const double* ConstraintGainValues, int ConstraintGainValues_rows, int ConstraintGainValues_cols,
    bool use_P_precond,
    double rho_alpha, double beta, double r, double c)
{
    return Optim_KxOut_Impl(
        A, A_rows, A_cols, B, B_rows, B_cols, C, C_rows, C_cols,
        Q, Q_rows, Q_cols, R, R_rows, R_cols, X0, X0_size,
        ConstraintGain, ConstraintGain_rows, ConstraintGain_cols,
        ConstraintGainValues, ConstraintGainValues_rows, ConstraintGainValues_cols,
        use_P_precond, rho_alpha, beta, r, c, nullptr, 0, 0, "logsumexp");
}

OptimOutput_C Optim_KxOut_WithKx0_C(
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
    double rho_alpha, double beta, double r, double c)
{
    return Optim_KxOut_Impl(
        A, A_rows, A_cols, B, B_rows, B_cols, C, C_rows, C_cols,
        Q, Q_rows, Q_cols, R, R_rows, R_cols, X0, X0_size,
        ConstraintGain, ConstraintGain_rows, ConstraintGain_cols,
        ConstraintGainValues, ConstraintGainValues_rows, ConstraintGainValues_cols,
        use_P_precond, rho_alpha, beta, r, c, Kx0, Kx0_rows, Kx0_cols, "logsumexp");
}

OptimOutput_C Optim_KxOut_WithMeasure_C(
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
    double rho_alpha, double beta, double r, double c,
    const char* spectral_measure)
{
    return Optim_KxOut_Impl(
        A, A_rows, A_cols, B, B_rows, B_cols, C, C_rows, C_cols,
        Q, Q_rows, Q_cols, R, R_rows, R_cols, X0, X0_size,
        ConstraintGain, ConstraintGain_rows, ConstraintGain_cols,
        ConstraintGainValues, ConstraintGainValues_rows, ConstraintGainValues_cols,
        use_P_precond, rho_alpha, beta, r, c, Kx0, Kx0_rows, Kx0_cols, spectral_measure);
}
