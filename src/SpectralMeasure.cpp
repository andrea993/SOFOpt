#include "SpectralMeasure.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>

#include "ControlAlgebra.hpp"

namespace
{
constexpr double kEps = std::numeric_limits<double>::epsilon();

void CheckInput(const MatrixXd &A, const double beta)
{
    if (A.rows() == 0 || A.rows() != A.cols())
        throw std::invalid_argument("The spectral measure requires a non-empty square matrix");
    if (!A.allFinite())
        throw std::runtime_error("The spectral measure received a matrix with non-finite entries");
    if (!(beta > 0.0))
        throw std::invalid_argument("beta must be positive.");
}

// All the measures satisfy m(A + t I) = m(A) + t, hence trace(gradient) = 1.
// Checking it costs nothing and detects a gradient lost to rounding.
void CheckGradient(const MatrixXd &gradient)
{
    if (!gradient.allFinite() || std::abs(gradient.trace() - 1.0) > 1e-4)
        throw std::runtime_error("The spectral measure gradient is not reliable: the matrix is too far from normal for this beta");
}

/*
    Solve f(d) = target for d > 0, where f decreases from +inf to 0 and behaves like
    c / d near zero: Newton on 1 / f, which is almost linear, inside a bracket.
    f returns its value and derivative; a non-finite or non-positive value means that
    d is too small. The root must not be smaller than start.
*/
template <typename Function>
double SolveEnergyEquation(const Function &f, const double target, const double start)
{
    double low = 0.0;
    double high = std::numeric_limits<double>::infinity();
    double d = start;
    for (int iteration = 0; iteration < 200; ++iteration) {
        const auto [value, derivative] = f(d);
        double next;
        if (!std::isfinite(value) || value <= 0.0) {
            low = d;
            next = 2.0 * d;
        } else {
            (value > target ? low : high) = d;
            next = d + value * (1.0 - value / target) / derivative;
        }
        if (std::abs(next - d) <= 1e-13 * d)
            return next;
        if (!(next > low && next < high))
            next = std::isfinite(high) ? 0.5 * (low + high) : 2.0 * d;
        if (next == d)
            return d;
        d = next;
    }
    throw std::runtime_error("The energy equation of the spectral measure did not converge");
}

std::pair<double, MatrixXd> EnergyNorm(const MatrixXd &A, const double beta, const bool eval_gradient)
{
    const int n = static_cast<int>(A.rows());
    const MatrixXd I = MatrixXd::Identity(n, n);

    // The Frobenius norm is invariant under the orthogonal Schur basis.
    const Eigen::RealSchur<MatrixXd> schur(A);
    if (schur.info() != Eigen::Success)
        throw std::runtime_error("The Schur decomposition of the spectral measure failed");
    const MatrixXd &T = schur.matrixT();
    const VectorXd real_parts = T.eigenvalues().real();
    const double alpha = real_parts.maxCoeff();

    // The energy of a normal matrix with the same eigenvalues is a lower bound.
    const Eigen::ArrayXd gaps = alpha - real_parts.array();
    const double start = SolveEnergyEquation([&](const double d) {
        const Eigen::ArrayXd terms = 0.5 / (d + gaps);
        return std::pair{terms.sum(), -2.0 * terms.square().sum()};
    }, beta, 0.5 / beta);

    // X = int exp(Ft) exp(F^T t) dt and Y = int exp(F^T t) exp(Ft) dt, F = T - sigma I.
    MatrixXd X, Y;
    const double d = SolveEnergyEquation([&](const double gap) {
        const MatrixXd F = T - (alpha + gap) * I;
        X = ControlAlgebra::Slyap(F, I);
        Y = ControlAlgebra::Slyap(F.transpose(), I);
        return std::pair{X.trace(), -2.0 * Y.cwiseProduct(X).sum()};
    }, beta, start);

    MatrixXd gradient;
    if (eval_gradient) {
        const MatrixXd YX = Y * X;
        gradient = schur.matrixU() * (YX / YX.trace()) * schur.matrixU().transpose();
        CheckGradient(gradient);
    }
    return {alpha + d, gradient};
}

/*
    H = sum_j ((2 sigma - lambda_j) I - A)^{-2} from the eigenvectors, H = V h(D) V^{-1} with
    h(z) = sum_j (2 sigma - lambda_j - z)^{-2}, in O(n^3). Returns false when V is
    too ill-conditioned: then the direct sum below is needed.
*/
bool EnergyTraceEigenvectorGradient(const ControlAlgebra::SchurForm &schur, const double sigma, MatrixXd &gradient)
{
    const int n = static_cast<int>(schur.T.rows());
    VectorXcd lambda(n);
    lambda.real() = schur.wr;
    lambda.imag() = schur.wi;

    const MatrixXd V = ControlAlgebra::SchurRealEigenvectors(schur);
    const MatrixXd V_inverse = V.partialPivLu().inverse();
    if (!V_inverse.allFinite())
        return false;

    MatrixXd scaled(n, n);
    double trace = 0.0, largest = 0.0;
    for (int i = 0; i < n; ++i) {
        const std::complex<double> h = (2.0 * sigma - lambda(i) - lambda.array()).inverse().square().sum();
        largest = std::max(largest, std::abs(h));
        if (schur.wi(i) == 0.0) {
            scaled.col(i) = h.real() * V.col(i);
            trace += h.real();
        } else {
            // Columns i and i + 1: real and imaginary part of the eigenvector of wr + i |wi|.
            scaled.col(i) = h.real() * V.col(i) - h.imag() * V.col(i + 1);
            scaled.col(i + 1) = h.imag() * V.col(i) + h.real() * V.col(i + 1);
            trace += 2.0 * h.real();
            ++i;
        }
    }
    if (!(kEps * V.norm() * V_inverse.norm() * largest < 1e-10 * std::abs(trace)))
        return false;
    gradient = schur.U * (scaled * V_inverse / trace) * schur.U.transpose();
    gradient.transposeInPlace();
    return true;
}

// The same sum computed term by term in the complex Schur basis, in O(n^4).
MatrixXd EnergyTraceDirectGradient(const MatrixXd &A, const double sigma)
{
    const int n = static_cast<int>(A.rows());
    const Eigen::ComplexSchur<MatrixXd> schur(A);
    if (schur.info() != Eigen::Success)
        throw std::runtime_error("The Schur decomposition of the spectral measure failed");
    const MatrixXcd &T = schur.matrixT();
    const MatrixXcd I = MatrixXcd::Identity(n, n);
    MatrixXcd sum = MatrixXcd::Zero(n, n);
    for (int j = 0; j < n; ++j) {
        const MatrixXcd shifted_T = (2.0 * sigma - T(j, j)) * I - T;
        MatrixXcd resolvent = I;
        shifted_T.triangularView<Eigen::Upper>().solveInPlace(resolvent);
        shifted_T.triangularView<Eigen::Upper>().solveInPlace(resolvent);
        sum += resolvent;
    }
    const MatrixXd full = (schur.matrixU() * sum * schur.matrixU().adjoint()).real();
    return full.transpose() / sum.trace().real();
}

std::pair<double, MatrixXd> EnergyTrace(const ControlAlgebra::SchurForm &schur, const MatrixXd &A, const double beta, const bool eval_gradient)
{
    const int n = static_cast<int>(schur.T.rows());
    VectorXcd lambda(n);
    lambda.real() = schur.wr;
    lambda.imag() = schur.wi;
    const double alpha = schur.wr.maxCoeff();
    const Eigen::ArrayXcd shifted = lambda.array() - alpha;

    // Every term has a positive real part for d > 0, hence f(d) >= 1 / (2 d).
    const double d = SolveEnergyEquation([&](const double gap) {
        double value = 0.0, squares = 0.0;
        for (int j = 0; j < n; ++j) {
            const Eigen::ArrayXcd terms = (2.0 * gap - shifted(j) - shifted).inverse();
            value += terms.real().sum();
            squares += terms.square().real().sum();
        }
        return std::pair{value, -2.0 * squares};
    }, beta, 0.5 / beta);
    const double sigma = alpha + d;

    MatrixXd gradient;
    if (eval_gradient) {
        if (!EnergyTraceEigenvectorGradient(schur, sigma, gradient))
            gradient = EnergyTraceDirectGradient(A, sigma);
        CheckGradient(gradient);
    }
    return {sigma, gradient};
}

std::pair<double, MatrixXd> Evaluate(const MatrixXd &A, const double beta, const SpectralMeasure measure, const bool eval_gradient)
{
    CheckInput(A, beta);
    switch (measure) {
    case SpectralMeasure::EnergyNorm:
        return EnergyNorm(A, beta, eval_gradient);
    case SpectralMeasure::EnergyTrace:
        return EnergyTrace(ControlAlgebra::RealSchur(A), A, beta, eval_gradient);
    case SpectralMeasure::LogSumExp:
        return eval_gradient ? ControlAlgebra::SoftSpectralAbscissaGradient(A, beta)
                             : std::pair{ControlAlgebra::SoftSpectralAbscissa(A, beta), MatrixXd()};
    }
    throw std::invalid_argument("Unknown spectral measure");
}
} // namespace

SpectralMeasure SpectralMeasureFromName(const std::string &name)
{
    if (name == "logsumexp")
        return SpectralMeasure::LogSumExp;
    if (name == "energynorm")
        return SpectralMeasure::EnergyNorm;
    if (name == "energytrace")
        return SpectralMeasure::EnergyTrace;
    throw std::invalid_argument("Unknown spectral measure '" + name + "': use energytrace, logsumexp or energynorm");
}

double DefaultBeta(const SpectralMeasure measure)
{
    return measure == SpectralMeasure::LogSumExp ? 100.0 : 1e4;
}

double SmoothAbscissaValue(const MatrixXd &A, const double beta, const SpectralMeasure measure)
{
    return Evaluate(A, beta, measure, false).first;
}

std::pair<double, MatrixXd> SmoothAbscissaGradient(const MatrixXd &A, const double beta, const SpectralMeasure measure)
{
    return Evaluate(A, beta, measure, true);
}

std::pair<double, MatrixXd> EnergyTraceFromSchur(const ControlAlgebra::SchurForm &schur, const MatrixXd &A, const double beta, const bool eval_gradient)
{
    CheckInput(A, beta);
    return EnergyTrace(schur, A, beta, eval_gradient);
}
