#include <cmath>
#include <cstdlib>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>

#include "ControlAlgebra.hpp"
#include "SOFOpt_Core.hpp"
#include "SpectralMeasure.hpp"

namespace
{
std::mt19937 rng(1);

void Require(bool condition, const std::string& message)
{
    if (!condition)
        throw std::runtime_error(message);
}

MatrixXd RandomMatrix(int n)
{
    std::normal_distribution<double> normal;
    return MatrixXd::NullaryExpr(n, n, [&]() { return normal(rng); });
}

double DirectionalError(const MatrixXd& A, double beta, SpectralMeasure measure)
{
    const MatrixXd gradient = SmoothAbscissaGradient(A, beta, measure).second;
    MatrixXd D = RandomMatrix(static_cast<int>(A.rows()));
    D /= D.norm();
    const double h = 1e-6;
    const double difference = (SmoothAbscissaValue(A + h * D, beta, measure) -
                               SmoothAbscissaValue(A - h * D, beta, measure)) / (2.0 * h);
    return std::abs(difference - gradient.cwiseProduct(D).sum()) / gradient.norm();
}

void TestBoundsAndGradients()
{
    for (int trial = 0; trial < 60; ++trial) {
        const int n = 1 + trial % 9;
        const double beta = trial % 2 ? 2.0 : 8.0;
        const MatrixXd A = RandomMatrix(n) / std::sqrt(n);
        const double alpha = ControlAlgebra::SpectralAbscissa(A);
        for (auto measure : {SpectralMeasure::EnergyTrace, SpectralMeasure::EnergyNorm})
            Require(DirectionalError(A, beta, measure) < 1e-6, "Wrong gradient on a random matrix");

        const double energy_trace = SmoothAbscissaValue(A, beta, SpectralMeasure::EnergyTrace);
        Require(energy_trace >= alpha + 0.5 / beta - 1e-10 && energy_trace <= alpha + 0.5 * n * n / beta + 1e-10,
                "EnergyTrace is outside its bounds");
        const double energy_norm = SmoothAbscissaValue(A, beta, SpectralMeasure::EnergyNorm);
        const MatrixXd X = ControlAlgebra::Slyap(A - energy_norm * MatrixXd::Identity(n, n), MatrixXd::Identity(n, n));
        Require(energy_norm > alpha && std::abs(X.trace() / beta - 1.0) < 1e-8, "EnergyNorm does not solve its equation");

        const MatrixXd T = RandomMatrix(n) + 4.0 * MatrixXd::Identity(n, n);
        Require(std::abs(SmoothAbscissaValue(T * A * T.inverse(), beta, SpectralMeasure::EnergyTrace) - energy_trace) < 1e-8,
                "EnergyTrace depends on the state coordinates");
    }
}

// At e = 0 the matrix has a defective double eigenvalue.
void TestDefectiveEigenvalue()
{
    const auto matrix = [](double e) { return (MatrixXd(2, 2) << -1.0, 1.0, e, -1.0).finished(); };
    const double h = 1e-7, beta = 100.0;
    const auto slopes = [&](SpectralMeasure measure) {
        const double center = SmoothAbscissaValue(matrix(0.0), beta, measure);
        return std::pair{(center - SmoothAbscissaValue(matrix(-h), beta, measure)) / h,
                         (SmoothAbscissaValue(matrix(h), beta, measure) - center) / h};
    };
    {
        const auto [left, right] = slopes(SpectralMeasure::EnergyTrace);
        const double exact = SmoothAbscissaGradient(matrix(0.0), beta, SpectralMeasure::EnergyTrace).second(1, 0);
        Require(std::abs(left / exact - 1.0) < 1e-2 && std::abs(right / exact - 1.0) < 1e-2,
                "The energy trace is not smooth at a defective eigenvalue");
    }
    const auto [left, right] = slopes(SpectralMeasure::LogSumExp);
    Require(std::abs(right - left) > 10.0, "LogSumExp was expected to have a kink here");
}

void TestLargeMatrix()
{
    for (int n : {60, 150}) {
        const MatrixXd A = RandomMatrix(n) / std::sqrt(n) - 2.0 * MatrixXd::Identity(n, n);
        for (auto measure : {SpectralMeasure::EnergyTrace, SpectralMeasure::EnergyNorm})
            Require(DirectionalError(A, 100.0, measure) < 1e-5, "Wrong gradient on a large matrix");
    }
}

void TestSolver()
{
    SOF_Problem problem;
    problem.A = (MatrixXd(3, 3) << 0.0, 1.0, 0.0, 0.5, -0.4, 1.0, 0.0, 0.0, -2.0).finished();
    problem.B = (MatrixXd(3, 1) << 0.0, 1.0, 0.5).finished();
    problem.C = (MatrixXd(2, 3) << 1.0, 0.0, 0.0, 0.0, 1.0, 0.0).finished();
    problem.Q = MatrixXd::Identity(3, 3);
    problem.R = MatrixXd::Identity(1, 1);
    problem.X0 = VectorXd::Ones(3);
    problem.ConstraintGain = Eigen::Matrix<bool, Eigen::Dynamic, Eigen::Dynamic>::Constant(1, 2, false);
    problem.ConstraintGainValues = MatrixXd::Zero(1, 2);

    Require(problem.spectral_measure == SpectralMeasure::EnergyTrace, "The energy trace must be the default");
    double cost[2];
    for (auto measure : {SpectralMeasure::LogSumExp, SpectralMeasure::EnergyTrace}) {
        problem.spectral_measure = measure;
        const auto result = SolveOutputFeedback(problem);
        Require(ControlAlgebra::SpectralAbscissa(problem.A - problem.B * result.Ky * problem.C) < 0.0,
                "The closed loop is not stable");
        cost[measure == SpectralMeasure::EnergyTrace] = result.optim_cost;
    }
    Require(std::abs(cost[1] / cost[0] - 1.0) < 1e-4, "The two measures return different costs");

    // The bound on the true abscissa must hold for every beta, even when the
    // measure of the LQR closed loop is far from its abscissa.
    const MatrixXd K_lqr = ControlAlgebra::K_LQRc(problem.A, problem.B, problem.Q, problem.R).first;
    problem.rho_alpha = 0.7;
    const double bound = problem.rho_alpha * ControlAlgebra::SpectralAbscissa(problem.A - problem.B * K_lqr);
    for (double beta : {10.0, 100.0}) {
        problem.beta = beta;
        const auto result = SolveOutputFeedback(problem);
        const double alpha = ControlAlgebra::SpectralAbscissa(problem.A - problem.B * result.Ky * problem.C);
        Require(alpha <= bound + 1e-5, "The true spectral abscissa exceeds rho_alpha * alpha_LQR");
    }
}
} // namespace

int main()
{
    try {
        TestBoundsAndGradients();
        TestDefectiveEigenvalue();
        TestLargeMatrix();
        TestSolver();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
    std::cout << "All spectral measure tests passed\n";
    return EXIT_SUCCESS;
}
