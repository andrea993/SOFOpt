#pragma once

#include "ProjectedGradient.hpp"

/*
    SQP for

        min f(x)   subject to   E^T x = e,   c(x) <= 0,

    with affine equalities and one smooth inequality. The iteration is the one of SLSQP
    (Kraft, 1988): quadratic subproblem with a damped BFGS matrix of the Lagrangian,
    inexact line search on the L1 penalty, at most max_resets restarts of the BFGS matrix
    in the whole run.

    The only difference is the linear algebra. SLSQP solves the subproblem as a dense
    least-squares problem, in O(n^3) operations per iteration. Here the null space Z of E^T
    is computed once, and with d = d_e + Z t the subproblem has a closed form: O(n^2)
    operations plus a factorization of size n - rank(E).
*/
namespace StructuredSqp
{
struct Options
{
    double xtol_rel = 1e-8;
    double constraint_tolerance = 1e-6;
    double max_time = 0.0; // seconds, 0 = no limit
    int max_resets = 5;
};

// Returns in x the best feasible point found, or the least infeasible one.
ProjectedGradient::Result Minimize(const ProjectedGradient::Function &f, const ProjectedGradient::Function &c,
                                   const Eigen::MatrixXd &E, const Eigen::VectorXd &e, Eigen::VectorXd &x, const Options &options);
} // namespace StructuredSqp
