#pragma once

#include <functional>
#include <string>

#include <Eigen/Dense>

/*
    Constrained gradient descent for

        min f(x)   subject to   E^T x = e,   c(x) <= 0,

    with affine equalities and one smooth inequality. At each iteration the direction is

        d = argmin  g^T d + |d|^2 / (2 s)
            subject to  E^T d = -(E^T x - e),   c + grad_c^T d <= 0,

    i.e. an SQP step with the identity in place of the Hessian: the gradient step -s g
    projected onto the linearized constraints, available in closed form. A backtracking
    search on the exact penalty f + nu_e |E^T x - e| + nu_c max(0, c) selects the length.
    The start may violate the constraints.
*/
namespace ProjectedGradient
{
// Value and, when the pointer is not null, gradient. An exception or a non-finite
// value at a trial point rejects the step.
using Function = std::function<double(const Eigen::VectorXd &x, Eigen::VectorXd *gradient)>;

struct Options
{
    double tolerance = 1e-6;  // on the projected gradient, relative to the gradient
    double xtol_rel = 1e-8;   // on the direction at the smallest step size
    double constraint_tolerance = 1e-6;
    double max_time = 0.0;    // seconds, 0 = no limit
    int max_iterations = 200000;
};

struct Result
{
    std::string status;
    double value = 0.0;
    int iterations = 0;
};

// E has one column per equality; its columns may be linearly dependent.
Result Minimize(const Function &f, const Function &c, const Eigen::MatrixXd &E, const Eigen::VectorXd &e,
                Eigen::VectorXd &x, const Options &options);
} // namespace ProjectedGradient
