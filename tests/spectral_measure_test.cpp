#include <cmath>
#include <cstdlib>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "ControlAlgebra.hpp"
#include "SOFOpt_Core.hpp"
#include "SpectralMeasure.hpp"

namespace
{
std::mt19937 rng(1);

const std::vector<SpectralMeasure> kSmoothMeasures = {
    SpectralMeasure::ExpNorm, SpectralMeasure::TracePowers, SpectralMeasure::EnergyNorm, SpectralMeasure::EnergyTrace};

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
        const double alpha = ControlAlgebra::SpectralAbscissaSchurValue(A);
        const double trace = SmoothAbscissaValue(A, beta, SpectralMeasure::TracePowers);
        Require(trace >= alpha - 1e-10, "TracePowers is below the spectral abscissa");
        Require(trace <= alpha + std::log(n * n + 1.0) / (2.0 * beta) + 1e-10, "TracePowers exceeds its uniform bound");
        Require(SmoothAbscissaValue(A, beta, SpectralMeasure::ExpNorm) >= alpha - 1e-10, "ExpNorm is below the spectral abscissa");

        for (auto measure : kSmoothMeasures)
            Require(DirectionalError(A, beta, measure) < 1e-6, "Wrong gradient on a random matrix");

        const double energy_trace = SmoothAbscissaValue(A, beta, SpectralMeasure::EnergyTrace);
        Require(energy_trace >= alpha + 0.5 / beta - 1e-10 && energy_trace <= alpha + 0.5 * n * n / beta + 1e-10,
                "EnergyTrace is outside its bounds");
        const double energy_norm = SmoothAbscissaValue(A, beta, SpectralMeasure::EnergyNorm);
        Require(energy_norm > alpha, "EnergyNorm is below the spectral abscissa");
        const MatrixXd X = ControlAlgebra::Slyap(A - energy_norm * MatrixXd::Identity(n, n), MatrixXd::Identity(n, n));
        Require(std::abs(X.trace() / beta - 1.0) < 1e-8, "EnergyNorm does not solve its equation");

        const MatrixXd T = RandomMatrix(n) + 4.0 * MatrixXd::Identity(n, n);
        Require(std::abs(SmoothAbscissaValue(T * A * T.inverse(), beta, SpectralMeasure::TracePowers) - trace) < 1e-8,
                "TracePowers depends on the state coordinates");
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
    for (auto measure : kSmoothMeasures) {
        const auto [left, right] = slopes(measure);
        const double exact = SmoothAbscissaGradient(matrix(0.0), beta, measure).second(1, 0);
        Require(std::abs(left / exact - 1.0) < 1e-2 && std::abs(right / exact - 1.0) < 1e-2,
                "The measure is not smooth at a defective eigenvalue");
    }
    const auto [left, right] = slopes(SpectralMeasure::LogSumExp);
    Require(std::abs(right - left) > 10.0, "LogSumExp was expected to have a kink here");
}

// alpha does not depend on the frequency of the pair: neither should the measure.
void TestFrequencyIndependence()
{
    for (auto measure : {SpectralMeasure::EnergyNorm, SpectralMeasure::EnergyTrace}) {
        for (double w : {0.05, 0.0513, 0.0572, 0.31}) {
            const MatrixXd A = (MatrixXd(2, 2) << -0.02, w, -w, -0.02).finished();
            const MatrixXd G = SmoothAbscissaGradient(A, 1000.0, measure).second;
            Require(std::abs(G(0, 1) - G(1, 0)) < 1e-4, "The measure oscillates with the frequency");
        }
    }
}

// Non-normal matrix whose exponential has a large norm: its powers overflow
// or lose all digits unless they are computed in suitable coordinates.
void TestLargeAndNonNormal()
{
    for (int n : {60, 150}) {
        const MatrixXd A = RandomMatrix(n) / std::sqrt(n) - 2.0 * MatrixXd::Identity(n, n);
        for (auto measure : {SpectralMeasure::TracePowers, SpectralMeasure::EnergyNorm, SpectralMeasure::EnergyTrace})
            Require(DirectionalError(A, 100.0, measure) < 1e-5, "Wrong gradient on a large matrix");
    }

    const int n = 10;
    MatrixXd jordan = -MatrixXd::Identity(n, n);
    jordan.diagonal(1).setOnes();
    const MatrixXd Q = RandomMatrix(n).householderQr().householderQ();
    try {
        const auto gradient = SmoothAbscissaGradient(Q * jordan * Q.transpose(), 100.0, SpectralMeasure::TracePowers).second;
        Require(std::abs(gradient.trace() - 1.0) < 1e-3, "An unreliable gradient was returned silently");
    } catch (const std::runtime_error& error) {
        std::cout << "Nearly defective matrix rejected: " << error.what() << '\n';
    }
}

// P only selects the coordinates: it must not change the gradient, even when it is useless.
void TestReuseOfP()
{
    const int n = 12;
    const MatrixXd I = MatrixXd::Identity(n, n);
    MatrixXd A = 3.0 * RandomMatrix(n);
    A -= (ControlAlgebra::SpectralAbscissaSchurValue(A) + 0.1) * I;
    const MatrixXd exact = SmoothAbscissaGradient(A, 20.0, SpectralMeasure::TracePowers).second;
    const MatrixXd good = ControlAlgebra::Slyap(A.transpose(), I);
    MatrixXd scaled = I;
    scaled(0, 0) = 1e12;
    const MatrixXd indefinite = -I;
    for (const MatrixXd* P : std::vector<const MatrixXd*>{&good, &scaled, &indefinite}) {
        const MatrixXd gradient = SmoothAbscissaGradient(A, 20.0, SpectralMeasure::TracePowers, P).second;
        Require((gradient - exact).norm() < 1e-5 * exact.norm(), "P changed the gradient");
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
    problem.spectral_measure = SpectralMeasure::LogSumExp;
    const double reference = SolveOutputFeedback(problem).optim_cost;
    for (auto measure : kSmoothMeasures) {
        problem.spectral_measure = measure;
        const auto result = SolveOutputFeedback(problem);
        Require(ControlAlgebra::SpectralAbscissaSchurValue(problem.A - problem.B * result.Ky * problem.C) < 0.0,
                "The closed loop is not stable");
        Require(std::abs(result.optim_cost / reference - 1.0) < 1e-4, "Unexpected optimal cost");
    }

    // The bound on the true abscissa must hold for every beta, even when the
    // measure of the LQR closed loop is far from its abscissa.
    const MatrixXd K_lqr = ControlAlgebra::K_LQRc(problem.A, problem.B, problem.Q, problem.R).first;
    problem.rho_alpha = 0.7;
    const double bound = problem.rho_alpha * ControlAlgebra::SpectralAbscissaSchurValue(problem.A - problem.B * K_lqr);
    for (auto measure : kSmoothMeasures) {
        for (double beta : {10.0, 100.0}) {
            problem.spectral_measure = measure;
            problem.beta = beta;
            const auto result = SolveOutputFeedback(problem);
            const double alpha = ControlAlgebra::SpectralAbscissaSchurValue(problem.A - problem.B * result.Ky * problem.C);
            std::cout << "beta " << beta << ": alpha " << alpha << ", bound " << bound << ", cost " << result.optim_cost << ", " << result.result << '\n';
            Require(alpha <= bound + 1e-5, "The true spectral abscissa exceeds rho_alpha * alpha_LQR");
        }
    }
}
} // namespace

int main()
{
    try {
        TestBoundsAndGradients();
        TestDefectiveEigenvalue();
        TestFrequencyIndependence();
        TestLargeAndNonNormal();
        TestReuseOfP();
        TestSolver();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
    std::cout << "All spectral measure tests passed\n";
    return EXIT_SUCCESS;
}
