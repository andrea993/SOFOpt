#include "StructuredSqp.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>

namespace
{
using Eigen::MatrixXd;
using Eigen::VectorXd;

struct Point
{
    VectorXd x;
    double f = 0.0;
    double c = 0.0;
    VectorXd g;  // gradient of f, empty when not evaluated
    VectorXd gc; // gradient of c
    VectorXd r;  // E^T x - e
};
} // namespace

ProjectedGradient::Result StructuredSqp::Minimize(
    const ProjectedGradient::Function &f, const ProjectedGradient::Function &c, const MatrixXd &E, const VectorXd &e,
    VectorXd &x, const Options &options)
{
    const auto start_time = std::chrono::steady_clock::now();
    const int n = static_cast<int>(x.size());
    const double infinity = std::numeric_limits<double>::infinity();

    MatrixXd Z = MatrixXd::Identity(n, n);
    MatrixXd E_pinv(0, n); // E_pinv E = I on the range
    if (E.cols() > 0) {
        const Eigen::ColPivHouseholderQR<MatrixXd> qr(E);
        const MatrixXd full_basis = qr.householderQ() * MatrixXd::Identity(n, n);
        Z = full_basis.rightCols(n - qr.rank());
        E_pinv = E.completeOrthogonalDecomposition().pseudoInverse();
    }

    ProjectedGradient::Result result;
    result.value = infinity;
    bool best_feasible = false;
    double best_infeasibility = infinity;
    const auto is_feasible = [&](const Point &p) {
        return (p.r.size() == 0 || p.r.lpNorm<Eigen::Infinity>() <= options.constraint_tolerance) &&
               p.c <= options.constraint_tolerance;
    };

    // Evaluates p at p.x and keeps the best point. An exception counts as a non-finite value.
    const auto evaluate = [&](Point &p, const bool need_gradient) {
        p.g.resize(need_gradient ? n : 0);
        p.gc.resize(need_gradient ? n : 0);
        p.r = E.transpose() * p.x - e;
        try {
            p.f = f(p.x, need_gradient ? &p.g : nullptr);
            p.c = std::isfinite(p.f) ? c(p.x, need_gradient ? &p.gc : nullptr) : infinity;
        } catch (const std::exception &) {
            p.f = infinity;
        }
        if (!std::isfinite(p.f) || !std::isfinite(p.c) || (need_gradient && !(p.g.allFinite() && p.gc.allFinite()))) {
            p.f = infinity;
            return false;
        }
        const bool feasible = is_feasible(p);
        const double infeasibility = std::max(p.c, p.r.size() == 0 ? 0.0 : p.r.lpNorm<Eigen::Infinity>());
        if ((p.f < result.value && (feasible || !best_feasible)) || (!best_feasible && infeasibility < best_infeasibility)) {
            result.value = p.f;
            best_feasible = feasible;
            best_infeasibility = infeasibility;
            x = p.x;
        }
        return true;
    };

    Point current;
    current.x = x;
    if (!evaluate(current, true)) {
        result.status = "FAILURE";
        return result;
    }

    VectorXd mu_e = VectorXd::Zero(E.cols()); // penalties
    double mu_c = 0.0;
    MatrixXd B, B_z; // BFGS matrix and Z^T B Z
    int resets = 0;
    bool reset = true;

    for (result.iterations = 0;; ++result.iterations) {
        if (reset) {
            if (resets++ == options.max_resets) {
                // SLSQP stops here too, but it may report XTOL_REACHED. Not a proof of convergence.
                result.status = "ROUNDOFF_LIMITED";
                return result;
            }
            B.setIdentity(n, n);
            B_z.setIdentity(Z.cols(), Z.cols());
            reset = false;
        }

        // Subproblem: min g^T d + d^T B d / 2,  E^T d = -r,  c + gc^T d <= 0.
        const Eigen::LLT<MatrixXd> llt(B_z);
        if (llt.info() != Eigen::Success) {
            reset = true;
            continue;
        }
        VectorXd d = -(E_pinv.transpose() * current.r);
        VectorXd t = -llt.solve(Z.transpose() * (current.g + B * d));
        const VectorXd a = Z.transpose() * current.gc;
        double multiplier = 0.0;
        const double linearized = current.c + current.gc.dot(d) + a.dot(t);
        if (linearized > 0.0) {
            const VectorXd w = llt.solve(a);
            const double curvature = a.dot(w);
            if (!(curvature > 0.0)) {
                result.status = "FAILURE"; // the linearized constraints are incompatible
                return result;
            }
            multiplier = linearized / curvature;
            t -= multiplier * w;
        }
        d += Z * t;
        const VectorXd Bd = B * d;
        const VectorXd equality_multipliers = -(E_pinv * (current.g + Bd + multiplier * current.gc));

        // L1 penalty function and its directional derivative.
        mu_e = equality_multipliers.cwiseAbs().cwiseMax(0.5 * (mu_e + equality_multipliers.cwiseAbs()));
        mu_c = std::max(multiplier, 0.5 * (mu_c + multiplier));
        const auto penalty = [&](const Point &p) { return mu_e.dot(p.r.cwiseAbs()) + mu_c * std::max(0.0, p.c); };
        const double merit = current.f + penalty(current);
        double slope = current.g.dot(d) - penalty(current);
        if (!(slope < 0.0)) {
            reset = true;
            continue;
        }

        // Inexact line search. Usually the first trial is accepted: evaluate its gradient too.
        Point next;
        double step = 1.0, alpha = 1.0;
        for (int line = 1;; ++line) {
            slope *= alpha;
            step *= alpha;
            next.x = current.x + step * d;
            const bool finite = evaluate(next, line == 1);
            const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start_time;
            if (options.max_time > 0.0 && elapsed.count() > options.max_time) {
                result.status = "MAXTIME_REACHED";
                return result;
            }
            if (finite) {
                const double change = next.f + penalty(next) - merit;
                if (change <= 0.1 * slope || line > 10)
                    break;
                alpha = std::max(slope / (2.0 * (slope - change)), 0.1);
            } else {
                if (line > 60) {
                    result.status = "FAILURE";
                    return result;
                }
                alpha = std::max(0.5 * alpha, 0.1);
            }
        }
        if (next.g.size() == 0 && !evaluate(next, true)) {
            result.status = "FAILURE";
            return result;
        }

        const double step_size = (next.x - current.x).lpNorm<1>();
        const double x_size = next.x.lpNorm<1>();
        if (is_feasible(next) && step_size < options.xtol_rel * x_size) {
            result.status = "XTOL_REACHED";
            return result;
        }
        if (step_size <= 4.0 * std::numeric_limits<double>::epsilon() * x_size) {
            reset = true; // x did not change: the same iteration would be repeated forever
            continue;
        }

        // Damped BFGS update. The equalities are affine: they do not contribute.
        const VectorXd s = step * d;
        const VectorXd Bs = step * Bd;
        VectorXd y = next.g - current.g + multiplier * (next.gc - current.gc);
        const double sBs = s.dot(Bs);
        double sy = s.dot(y);
        if (sy < 0.2 * sBs) {
            const double theta = 0.8 * sBs / (sBs - sy);
            y = theta * y + (1.0 - theta) * Bs;
            sy = 0.2 * sBs;
        }
        if (sBs > 0.0 && sy > 0.0) {
            B.selfadjointView<Eigen::Lower>().rankUpdate(y, 1.0 / sy).rankUpdate(Bs, -1.0 / sBs);
            B.triangularView<Eigen::StrictlyUpper>() = B.transpose();
            const VectorXd y_z = Z.transpose() * y;
            const VectorXd Bs_z = Z.transpose() * Bs;
            B_z.noalias() += (y_z / sy) * y_z.transpose() - (Bs_z / sBs) * Bs_z.transpose();
        }
        current = std::move(next);
    }
}
