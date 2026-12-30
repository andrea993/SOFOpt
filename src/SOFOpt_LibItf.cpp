#include "SOFOpt_LibItf.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <new>
#include <stdexcept>

#include "SOFOpt_Core.hpp"

namespace
{
template <typename Scalar>
Eigen::Map<const Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>> Input(const Scalar* data, int rows, int cols)
{
    if (data == nullptr || rows <= 0 || cols <= 0)
        throw std::invalid_argument("Null pointer or invalid matrix dimensions");
    return {data, rows, cols};
}

double* Output(const Eigen::MatrixXd& matrix)
{
    auto* data = static_cast<double*>(std::malloc(matrix.size() * sizeof(double)));
    if (data == nullptr)
        throw std::bad_alloc();
    std::copy(matrix.data(), matrix.data() + matrix.size(), data);
    return data;
}
} // namespace

OptimOutput_C SOFOpt_Solve_C(
    const double* A, int A_rows, int A_cols,
    const double* B, int B_rows, int B_cols,
    const double* C, int C_rows, int C_cols,
    const double* Q, int Q_rows, int Q_cols,
    const double* R, int R_rows, int R_cols,
    const double* X0, int X0_size,
    const double* Kx0, int Kx0_rows, int Kx0_cols,
    const bool* ConstraintGain, int ConstraintGain_rows, int ConstraintGain_cols,
    const double* ConstraintGainValues, int ConstraintGainValues_rows, int ConstraintGainValues_cols,
    bool use_P_precond, double rho_alpha, double beta, double r, double c, const char* spectral_measure)
{
    OptimOutput_C output{};
    try {
        if (spectral_measure == nullptr)
            throw std::invalid_argument("Null spectral measure");

        SOF_Problem problem;
        problem.A = Input(A, A_rows, A_cols);
        problem.B = Input(B, B_rows, B_cols);
        problem.C = Input(C, C_rows, C_cols);
        problem.Q = Input(Q, Q_rows, Q_cols);
        problem.R = Input(R, R_rows, R_cols);
        problem.X0 = Input(X0, X0_size, 1);
        problem.ConstraintGain = Input(ConstraintGain, ConstraintGain_rows, ConstraintGain_cols);
        problem.ConstraintGainValues = Input(ConstraintGainValues, ConstraintGainValues_rows, ConstraintGainValues_cols);
        if (Kx0 != nullptr || Kx0_rows != 0 || Kx0_cols != 0)
            problem.Kx0 = Input(Kx0, Kx0_rows, Kx0_cols);
        problem.use_P_precond = use_P_precond;
        problem.rho_alpha = rho_alpha;
        problem.beta = beta;
        problem.r = r;
        problem.c = c;
        problem.spectral_measure = SpectralMeasureFromName(spectral_measure);

        const SOF_Result result = SolveOutputFeedback(problem);
        output.Kx = Output(result.Kx);
        output.Ky = Output(result.Ky);
        output.init_cost = result.init_cost;
        output.optim_cost = result.optim_cost;
        std::strncpy(output.result, result.result.c_str(), sizeof(output.result) - 1);
        return output;
    } catch (const std::exception& error) {
        std::strncpy(output.result, error.what(), sizeof(output.result) - 1);
    } catch (...) {
        std::strncpy(output.result, "Unknown optimization error", sizeof(output.result) - 1);
    }
    std::free(output.Kx);
    std::free(output.Ky);
    output.Kx = nullptr;
    output.Ky = nullptr;
    return output;
}
