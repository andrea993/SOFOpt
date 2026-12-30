#include "ProjectedGradient.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>

namespace
{
using Eigen::MatrixXd;
using Eigen::VectorXd;

double TryValue(const ProjectedGradient::Function &f, const VectorXd &x)
{
    try {
        return f(x, nullptr);
    } catch (const std::exception &) {
        return std::numeric_limits<double>::infinity();
    }
}
} // namespace

ProjectedGradient::Result ProjectedGradient::Minimize(
    const Function &f, const Function &c, const MatrixXd &E, const VectorXd &e, VectorXd &x, const Options &options)
{
    const auto start_time = std::chrono::steady_clock::now();
    const int n = static_cast<int>(x.size());

    // W: orthonormal basis of the range of E. Equality residual: h = W^T (x - x_e).
    MatrixXd W(n, 0);
    VectorXd target(0);
    if (E.cols() > 0) {
        const Eigen::ColPivHouseholderQR<MatrixXd> qr(E);
        W = qr.householderQ() * MatrixXd::Identity(n, qr.rank());
        const Eigen::CompleteOrthogonalDecomposition<MatrixXd> cod(E.transpose());
        target = W.transpose() * cod.solve(e);
    }
    const auto project = [&](const VectorXd &v) -> VectorXd { return v - W * (W.transpose() * v); };

    VectorXd g(n), gc(n);
    double value = f(x, &g);
    double constraint = c(x, &gc);
    double penalty_e = 0.0, penalty_c = 0.0;
    double step = 0.0;

    Result result;
    for (result.iterations = 0; result.iterations < options.max_iterations; ++result.iterations) {
        result.value = value;
        const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start_time;
        if (options.max_time > 0.0 && elapsed.count() > options.max_time) {
            result.status = "MAXTIME_REACHED";
            return result;
        }

        const VectorXd h = W.transpose() * x - target;
        const double h_norm = h.norm();
        const VectorXd normal = -(W * h);
        const VectorXd pg = project(g);
        const VectorXd pgc = project(gc);
        const double pgc2 = pgc.squaredNorm();
        const double x_scale = std::max(1.0, x.norm());
        if (step <= 0.0) {
            // First step: inverse of the curvature towards the equality constraints. The size
            // of the gradient says nothing here, since it vanishes at the LQR gain.
            const VectorXd towards = h_norm > 0.0 ? VectorXd(normal / h_norm) : VectorXd(-g / std::max(g.norm(), 1e-300));
            const double probe = 1e-5 * x_scale;
            VectorXd probe_g = g;
            try {
                f(x + probe * towards, &probe_g);
            } catch (const std::exception &) {
            }
            const double curvature = (probe_g - g).norm() / probe;
            step = std::isfinite(curvature) && curvature > 0.0 ? 1.0 / curvature : 1e-3;
            // The cost grows by about h^2 / (2 step) on the way to the equality constraints,
            // even when its gradient is zero: the penalty has to pay for it.
            penalty_e = h_norm / step;
        }

        const bool feasible = h_norm <= options.constraint_tolerance && constraint <= options.constraint_tolerance;
        bool accepted = false;
        for (int reduction = 0; !accepted; ++reduction) {
            // Closed-form solution of the direction problem.
            VectorXd tangent = -step * pg;
            double multiplier = 0.0;
            const double linearized = constraint + gc.dot(normal + tangent);
            if (linearized > 0.0 && pgc2 > 0.0) {
                multiplier = linearized / (step * pgc2);
                tangent -= step * multiplier * pgc;
            }
            const VectorXd d = normal + tangent;

            if (feasible && tangent.norm() <= step * options.tolerance * g.norm()) {
                result.status = "GTOL_REACHED";
                return result;
            }
            // No acceptable step: the improvement is below the rounding errors.
            if (reduction == 6 || d.norm() <= 1e-3 * options.xtol_rel * x_scale) {
                result.status = feasible ? "XTOL_REACHED" : "FAILURE";
                return result;
            }

            // Penalties large enough for d to be a descent direction.
            const double violation = std::max(0.0, constraint);
            penalty_c = std::max(penalty_c, 1.5 * multiplier);
            const double curvature = 0.5 * tangent.squaredNorm() / step;
            double slope = g.dot(d) - penalty_c * violation - penalty_e * h_norm;
            if (h_norm > 0.0 && slope > -curvature - 0.5 * penalty_e * h_norm) {
                penalty_e = std::max(penalty_e, 2.0 * (g.dot(d) - penalty_c * violation + curvature) / h_norm);
                slope = g.dot(d) - penalty_c * violation - penalty_e * h_norm;
            }
            const double merit = value + penalty_e * h_norm + penalty_c * violation;

            double t = 1.0;
            for (int trial = 0; trial < 20 && slope < 0.0; ++trial, t *= 0.5) {
                const VectorXd candidate = x + t * d;
                const double new_value = TryValue(f, candidate);
                const double new_constraint = std::isfinite(new_value) ? TryValue(c, candidate) : new_value;
                if (!std::isfinite(new_value) || !std::isfinite(new_constraint))
                    continue;
                const double new_h = (W.transpose() * candidate - target).norm();
                const double new_merit = new_value + penalty_e * new_h + penalty_c * std::max(0.0, new_constraint);
                if (new_merit > merit + 1e-4 * t * slope)
                    continue;
                VectorXd new_g(n), new_gc(n);
                double accepted_value, accepted_constraint;
                try {
                    accepted_value = f(candidate, &new_g);
                    accepted_constraint = c(candidate, &new_gc);
                } catch (const std::exception &) {
                    continue;
                }
                value = accepted_value;
                constraint = accepted_constraint;
                x = candidate;
                g = new_g;
                gc = new_gc;
                accepted = true;
                break;
            }
            if (accepted)
                step *= t == 1.0 ? 2.0 : std::max(t, 0.25);
            else {
                step *= 1e-2;
                if (h_norm > options.constraint_tolerance)
                    penalty_e *= 10.0;
            }
        }
    }
    result.value = value;
    result.status = "MAXEVAL_REACHED";
    return result;
}
