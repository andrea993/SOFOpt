#include "SpectralMeasure.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <vector>

#include <unsupported/Eigen/MatrixFunctions>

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

std::pair<double, MatrixXd> ExpNorm(const MatrixXd &A, const double beta, const bool eval_gradient)
{
    const int n = static_cast<int>(A.rows());

    // The value does not depend on this shift, which only avoids overflow.
    const double shift = ControlAlgebra::SpectralAbscissaSchurValue(A);
    const MatrixXd X = beta * (A - shift * MatrixXd::Identity(n, n));
    const MatrixXd E = X.exp();
    const double squared_norm = E.squaredNorm();
    if (!std::isfinite(squared_norm) || squared_norm <= 0.0)
        throw std::runtime_error("The matrix exponential is out of range");
    const double value = shift + std::log(squared_norm) / (2.0 * beta);

    MatrixXd gradient;
    if (eval_gradient) {
        // Adjoint of the Frechet derivative of exp at X, applied to E.
        MatrixXd block = MatrixXd::Zero(2 * n, 2 * n);
        block.topLeftCorner(n, n) = X.transpose();
        block.bottomRightCorner(n, n) = X.transpose();
        block.topRightCorner(n, n) = E;
        const MatrixXd block_exp = block.exp();
        gradient = block_exp.topRightCorner(n, n) / squared_norm;
        CheckGradient(gradient);
    }
    return {value, gradient};
}

// State coordinates z = T x used to evaluate the powers of the exponential.
struct Coordinates
{
    MatrixXd T;
    MatrixXd T_inverse;
    double condition = 0.0;
};

/*
    Coordinates from a P = P^T > 0 with A^T P + P A - 2 gamma P < 0, such as the
    Lyapunov solution already computed by the cost: with P = T^T T,
    ||exp(t (T A T^{-1} - gamma I))||_2 <= 1 for t >= 0.
*/
bool CoordinatesFromP(const MatrixXd &P, Coordinates &coordinates)
{
    if (!P.allFinite())
        return false;
    const Eigen::LLT<MatrixXd> llt(0.5 * (P + P.transpose()));
    if (llt.info() != Eigen::Success || !(llt.rcond() > kEps))
        return false;
    coordinates.T = llt.matrixU();
    coordinates.T_inverse = coordinates.T.triangularView<Eigen::Upper>().solve(MatrixXd::Identity(P.rows(), P.cols()));
    coordinates.condition = 1.0 / std::sqrt(llt.rcond());
    return true;
}

/*
    Fallback. For shift > alpha(A) let X solve (A - shift I) X + X (A - shift I)^T = -I
    and X = L L^T, T = L^{-1}: then ||exp(t (T A T^{-1} - shift I))||_2 <= 1 for t >= 0.
    With shift = sigma no power of the exponential can grow. A larger shift is
    better conditioned, but the k-th power may grow like exp(k beta (shift - sigma)):
    keep the best trade-off.
*/
Coordinates LyapunovCoordinates(const MatrixXd &A, const double beta, const double alpha, const double sigma, const VectorXd &coefficients)
{
    const int n = static_cast<int>(A.rows());
    const MatrixXd I = MatrixXd::Identity(n, n);
    const double gap = std::max(sigma - alpha, kEps * std::max(1.0, A.norm()));

    Coordinates best;
    double best_growth = std::numeric_limits<double>::infinity();
    for (int step = 0; step < 10; ++step) {
        const double shift = sigma + (std::ldexp(1.0, step) - 1.0) * gap;

        double powers = 0.0;
        for (int k = 1; k <= coefficients.size(); ++k)
            powers += std::abs(coefficients(k - 1)) * std::exp(k * beta * (shift - sigma));
        if (powers >= best_growth)
            break;

        MatrixXd X;
        try {
            X = ControlAlgebra::Slyap(A - shift * I, I);
        } catch (const std::exception &) {
            continue;
        }
        if (!X.allFinite())
            continue;
        const Eigen::LLT<MatrixXd> llt(0.5 * (X + X.transpose()));
        if (llt.info() != Eigen::Success || !(llt.rcond() > kEps))
            continue;

        const double condition = 1.0 / std::sqrt(llt.rcond());
        const double growth = powers * condition;
        if (growth < best_growth) {
            best.T_inverse = llt.matrixL();
            best.T = best.T_inverse.triangularView<Eigen::Lower>().solve(I);
            best.condition = condition;
            best_growth = growth;
        }
        if (growth * kEps < 1e-8)
            break;
    }
    if (best.T.size() == 0)
        throw std::runtime_error("No usable Lyapunov coordinates for the spectral measure");
    return best;
}

/*
    Gradient of sigma: (sum_{k=1}^m c_k exp(k beta (A - sigma I)))^T, evaluated in
    the given coordinates with about 2 sqrt(m) products (Paterson-Stockmeyer).
    Also returns an estimate of the rounding error.
*/
std::pair<MatrixXd, double> PowerSumGradient(const MatrixXd &A, const double beta, const double sigma, const VectorXd &c, const Coordinates &coordinates)
{
    const int n = static_cast<int>(A.rows());
    const int m = static_cast<int>(c.size());
    const int q = std::max(1, static_cast<int>(std::ceil(std::sqrt(static_cast<double>(m)))));

    const MatrixXd X = beta * (coordinates.T * (A - sigma * MatrixXd::Identity(n, n)) * coordinates.T_inverse);
    std::vector<MatrixXd> powers(q + 1);
    powers[0] = MatrixXd::Identity(n, n);
    powers[1] = X.exp();
    for (int i = 2; i <= q; ++i)
        powers[i] = powers[i - 1] * powers[1];

    double growth = 0.0;
    MatrixXd sum = MatrixXd::Zero(n, n);
    for (int j = m / q; j >= 0; --j) {
        sum = (sum * powers[q]).eval();
        const double outer = std::pow(powers[q].norm(), j);
        for (int i = 0; i < q; ++i) {
            const int k = j * q + i;
            if (k >= 1 && k <= m) {
                sum += c(k - 1) * powers[i];
                growth += std::abs(c(k - 1)) * (i == 0 ? 1.0 : powers[i].norm()) * outer;
            }
        }
    }
    // Back to the original coordinates.
    const MatrixXd gradient = coordinates.T.transpose() * sum.transpose() * coordinates.T_inverse.transpose();
    return {gradient, kEps * growth * coordinates.condition};
}

std::pair<double, MatrixXd> TracePowers(const MatrixXd &A, const double beta, const bool eval_gradient, const MatrixXd *P)
{
    const int n = static_cast<int>(A.rows());
    const int K = 2 * n - 1;

    const VectorXcd lambda = A.eigenvalues();
    const double alpha = lambda.real().maxCoeff();

    // s_k = tr(exp(k beta (A - alpha I)))
    VectorXd s(K);
    for (int k = 1; k <= K; ++k) {
        s(k - 1) = ((k * beta * (lambda.real().array() - alpha)).exp() *
                    (k * beta * lambda.imag().array()).cos()).sum();
    }

    // Solve sum_k s_k^2 exp(k t) = 1 with t = -2 beta (sigma - alpha) <= 0.
    // Cassels' power-sum theorem gives sum_k s_k^2 >= 1, and |s_k| <= n.
    const auto residual = [&](const double t) {
        double sum = 0.0;
        for (int k = K; k >= 1; --k)
            sum += s(k - 1) * s(k - 1) * std::exp(k * t);
        return sum - 1.0;
    };
    double low = -std::log(static_cast<double>(n) * n + 1.0);
    double high = 0.0;
    if (residual(high) < -1e-9)
        throw std::runtime_error("The trace-power equation has no admissible root");
    for (int iteration = 0; iteration < 100; ++iteration) {
        const double middle = 0.5 * (low + high);
        if (middle <= low || middle >= high)
            break;
        (residual(middle) < 0.0 ? low : high) = middle;
    }
    const double t = high;
    const double sigma = alpha - t / (2.0 * beta);

    MatrixXd gradient;
    if (eval_gradient) {
        // Coefficients of the powers of exp(beta (A - sigma I)).
        VectorXd c(K);
        double denominator = 0.0;
        for (int k = 1; k <= K; ++k) {
            c(k - 1) = k * s(k - 1) * std::exp(0.5 * k * t);
            denominator += k * s(k - 1) * s(k - 1) * std::exp(k * t);
        }
        c /= denominator;

        // The powers are contractive: drop the ones whose total weight is negligible.
        const double total = c.cwiseAbs().sum();
        double tail = 0.0;
        int m = K;
        while (m > 1 && tail + std::abs(c(m - 1)) < 1e-17 * total)
            tail += std::abs(c(--m));
        c.conservativeResize(m);

        Coordinates coordinates;
        double error = std::numeric_limits<double>::infinity();
        if (P != nullptr && P->rows() == n && P->cols() == n && CoordinatesFromP(*P, coordinates))
            std::tie(gradient, error) = PowerSumGradient(A, beta, sigma, c, coordinates);
        if (!(error < 1e-6) || !gradient.allFinite()) {
            coordinates = LyapunovCoordinates(A, beta, alpha, sigma, c);
            gradient = PowerSumGradient(A, beta, sigma, c, coordinates).first;
        }
        CheckGradient(gradient);
    }
    return {sigma, gradient};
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

std::pair<double, MatrixXd> Evaluate(const MatrixXd &A, const double beta, const SpectralMeasure measure, const bool eval_gradient, const MatrixXd *P)
{
    CheckInput(A, beta);
    switch (measure) {
    case SpectralMeasure::ExpNorm:
        return ExpNorm(A, beta, eval_gradient);
    case SpectralMeasure::TracePowers:
        return TracePowers(A, beta, eval_gradient, P);
    case SpectralMeasure::EnergyNorm:
        return EnergyNorm(A, beta, eval_gradient);
    case SpectralMeasure::EnergyTrace:
        return EnergyTrace(ControlAlgebra::RealSchur(A), A, beta, eval_gradient);
    case SpectralMeasure::LogSumExp:
        break;
    }
    throw std::invalid_argument("Unknown spectral measure");
}
} // namespace

SpectralMeasure SpectralMeasureFromName(const std::string &name)
{
    if (name == "logsumexp")
        return SpectralMeasure::LogSumExp;
    if (name == "expnorm")
        return SpectralMeasure::ExpNorm;
    if (name == "tracepowers")
        return SpectralMeasure::TracePowers;
    if (name == "energynorm")
        return SpectralMeasure::EnergyNorm;
    if (name == "energytrace")
        return SpectralMeasure::EnergyTrace;
    throw std::invalid_argument("Unknown spectral measure '" + name + "': use logsumexp, expnorm, tracepowers, energynorm or energytrace");
}

double DefaultBeta(const SpectralMeasure measure)
{
    switch (measure) {
    case SpectralMeasure::EnergyNorm:
    case SpectralMeasure::EnergyTrace:
        return 1e4;
    default:
        return 100.0;
    }
}

double SmoothAbscissaValue(const MatrixXd &A, const double beta, const SpectralMeasure measure)
{
    if (measure == SpectralMeasure::LogSumExp)
        return ControlAlgebra::SoftSpectralAbscissaSchurValue(A, beta);
    return Evaluate(A, beta, measure, false, nullptr).first;
}

std::pair<double, MatrixXd> SmoothAbscissaGradient(const MatrixXd &A, const double beta, const SpectralMeasure measure, const MatrixXd *P)
{
    if (measure == SpectralMeasure::LogSumExp)
        return ControlAlgebra::SoftSpectralAbscissaSchurGradient(A, beta);
    return Evaluate(A, beta, measure, true, P);
}

std::pair<double, MatrixXd> EnergyTraceFromSchur(const ControlAlgebra::SchurForm &schur, const MatrixXd &A, const double beta, const bool eval_gradient)
{
    CheckInput(A, beta);
    return EnergyTrace(schur, A, beta, eval_gradient);
}
