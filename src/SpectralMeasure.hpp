#pragma once

#include <Eigen/Dense>
#include <string>
#include <utility>

/*
    Smooth upper bounds of the spectral abscissa alpha(A) = max_i Re(lambda_i(A)).

    EnergyTrace  the unique sigma > alpha such that
                     int_0^inf tr(exp((A - sigma I) t))^2 dt
                         = sum_ij 1 / (2 sigma - lambda_i - lambda_j) = beta.
                 Analytic in A and independent of the state coordinates, with
                     1 / (2 beta) <= sigma - alpha <= n^2 / (2 beta).  Default.

    LogSumExp    (1/beta) log sum_i exp(beta Re(lambda_i)) <= alpha + log(n) / beta.
                 Not differentiable where eigenvalues coalesce.

    EnergyNorm   the unique sigma > alpha such that
                     int_0^inf ||exp((A - sigma I) t)||_F^2 dt = beta,
                 i.e. the smoothed spectral abscissa of Vanbiervliet et al. (2009)
                 with nu = 1 / beta. Analytic, but it depends on the state coordinates
                 and its distance from alpha is unbounded. For comparison only.
*/
enum class SpectralMeasure
{
    LogSumExp,
    EnergyNorm,
    EnergyTrace
};

// Accepted names: "energytrace", "logsumexp", "energynorm".
SpectralMeasure SpectralMeasureFromName(const std::string &name);

// The same beta does not give the same accuracy with different measures.
double DefaultBeta(SpectralMeasure measure);

double SmoothAbscissaValue(const Eigen::MatrixXd &A, double beta, SpectralMeasure measure);

// Value and gradient with respect to A. Throws std::runtime_error when the
// gradient cannot be computed reliably.
std::pair<double, Eigen::MatrixXd> SmoothAbscissaGradient(const Eigen::MatrixXd &A, double beta, SpectralMeasure measure);
