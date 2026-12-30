#pragma once

#include <Eigen/Dense>
#include <string>
#include <utility>

/*
    Smooth upper bounds of the spectral abscissa alpha(A) = max_i Re(lambda_i(A)).

    LogSumExp    (1/beta) log sum_i exp(beta Re(lambda_i)).
                 Not differentiable where eigenvalues coalesce.

    ExpNorm      (1/(2 beta)) log ||exp(beta A)||_F^2.
                 Analytic in A, but it depends on the state coordinates and is
                 conservative for strongly non-normal matrices.

    TracePowers  with s_k = tr(exp(k beta A)), the unique sigma such that
                     sum_{k=1}^{2n-1} s_k^2 exp(-2 k beta sigma) = 1.
                 Analytic in A and independent of the state coordinates, with
                     alpha <= sigma <= alpha + log(n^2 + 1) / (2 beta).

                 It oscillates with the frequency Im(lambda) of the dominant
                 eigenvalues, which can create spurious local minima.

    EnergyNorm   the unique sigma > alpha such that
                     int_0^inf ||exp((A - sigma I) t)||_F^2 dt = beta,
                 i.e. the smoothed spectral abscissa of Vanbiervliet et al. (2009)
                 with nu = 1 / beta. It depends on the state coordinates.

    EnergyTrace  the unique sigma > alpha such that
                     int_0^inf tr(exp((A - sigma I) t))^2 dt
                         = sum_ij 1 / (2 sigma - lambda_i - lambda_j) = beta.
                 Independent of the state coordinates, with
                     1 / (2 beta) <= sigma - alpha <= n^2 / (2 beta).

    All but LogSumExp are analytic in A. EnergyTrace is the default; ExpNorm,
    TracePowers and EnergyNorm are experimental.
*/
enum class SpectralMeasure
{
    LogSumExp,
    ExpNorm,
    TracePowers,
    EnergyNorm,
    EnergyTrace
};

// Accepted names: "logsumexp", "expnorm", "tracepowers", "energynorm", "energytrace".
SpectralMeasure SpectralMeasureFromName(const std::string &name);

// The same beta does not give the same accuracy with different measures.
double DefaultBeta(SpectralMeasure measure);

double SmoothAbscissaValue(const Eigen::MatrixXd &A, double beta, SpectralMeasure measure);

// Value and gradient with respect to A. Throws std::runtime_error when the
// gradient cannot be computed reliably.
// TracePowers evaluates the gradient in the coordinates given by P, the solution
// of the closed-loop Lyapunov equation at the same or at a nearby gain. P affects
// only the rounding errors: when it is missing or inadequate, a dedicated Lyapunov
// equation is solved instead.
std::pair<double, Eigen::MatrixXd> SmoothAbscissaGradient(const Eigen::MatrixXd &A, double beta, SpectralMeasure measure, const Eigen::MatrixXd *P = nullptr);
