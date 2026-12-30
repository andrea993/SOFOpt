#pragma once

#include <string>

#include <nlopt.h>

/*
    Optimization algorithms for the lifted problem in Kx. The LQR gain violates the
    output-feedback equality constraints, so only the methods that accept nonlinear
    equality constraints and an infeasible start can be used directly.

    StructuredSqp       Same iteration as Slsqp with a subproblem solver that exploits the
                        affine constraints, see StructuredSqp.hpp (default).
    Slsqp               NLOPT_LD_SLSQP.
    Cobyla              NLOPT_LN_COBYLA, derivative-free, practical for small problems only.
    AuglagLbfgs         Augmented Lagrangian with L-BFGS as inner method.
    AuglagTnewton       Augmented Lagrangian with preconditioned truncated Newton.
    AuglagMma           Augmented Lagrangian for the equalities only: the spectral
    AuglagCcsaq         constraint is handled by the inner method, MMA or CCSA-Q.
    AuglagSbplx         Augmented Lagrangian with derivative-free Subplex.
    ProjectedGradient   Constrained gradient descent, see ProjectedGradient.hpp.

    StructuredSqp is the recommended one; the others are meant for comparison.
*/
enum class OptimizationAlgorithm
{
    Slsqp,
    Cobyla,
    AuglagLbfgs,
    AuglagTnewton,
    AuglagMma,
    AuglagCcsaq,
    AuglagSbplx,
    ProjectedGradient,
    StructuredSqp
};

// Accepted names: "slsqp", "cobyla", "auglag-lbfgs", "auglag-tnewton", "auglag-mma",
// "auglag-ccsaq", "auglag-sbplx", "projected-gradient", "structured-sqp".
// The last two are not NLopt algorithms.
OptimizationAlgorithm OptimizationAlgorithmFromName(const std::string &name);

bool IsAugmentedLagrangian(OptimizationAlgorithm algorithm);

// Creates the NLopt optimizer, including the inner one. Only for the NLopt algorithms.
nlopt_opt CreateNloptOptimizer(OptimizationAlgorithm algorithm, unsigned n, double xtol_rel);
