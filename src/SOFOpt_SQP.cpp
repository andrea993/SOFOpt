#include "SOFOpt_SQP.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <vector>

#include <nlopt.h>

#include "ControlAlgebra.hpp"
#include "ProjectedGradient.hpp"
#include "StructuredSqp.hpp"

namespace
{
constexpr double kXtolRel = 1e-8;
constexpr double kConstraintTolerance = 1e-6;

// Prescribed entry of Ky.
struct FixedEntry
{
    int input;
    int output;
    double value;
};

// The lifted problem in x = vec(Kx), in the working coordinates.
struct LiftedProblem
{
    ControlAlgebra::StateSpace ss;
    MatrixXd Q;
    MatrixXd R;
    VectorXd X0;
    double reference_cost;
    ControlAlgebra::SoftPlus_Pars softplus;
    double alpha_max;
    double beta;
    SpectralMeasure spectral_measure;

    MatrixXd null_space; // Basis of ker(C)
    MatrixXd C_pinv;     // Ky = Kx pinv(C) when Kx vanishes on ker(C)
    std::vector<FixedEntry> fixed_entries;

    // Equality constraints E^T x = e: Kx null_space = 0, then the fixed entries of Ky.
    MatrixXd E;
    VectorXd e;

    // Closed loop at the last gain evaluated with the energy trace: the cost and
    // the spectral constraint are evaluated at the same points.
    struct ClosedLoop
    {
        VectorXd x;
        MatrixXd A;
        ControlAlgebra::SchurForm schur;
        double alpha = 0.0;
        MatrixXd gradient; // Empty until requested
    } closed_loop;

    int Nx() const { return static_cast<int>(ss.A.rows()); }
    int Nu() const { return static_cast<int>(ss.B.cols()); }
};

void BuildEqualities(LiftedProblem &lifted)
{
    const int Nx = lifted.Nx(), Nu = lifted.Nu();
    const int null_size = static_cast<int>(lifted.null_space.cols());
    const int fixed_size = static_cast<int>(lifted.fixed_entries.size());
    lifted.E = MatrixXd::Zero(Nx * Nu, Nu * null_size + fixed_size);
    lifted.e = VectorXd::Zero(Nu * null_size + fixed_size);

    // Row i of Kx occupies the entries i, i + Nu, i + 2 Nu, ... of x.
    const auto row = [&](const int column, const int i) {
        return Eigen::Map<VectorXd, 0, Eigen::InnerStride<>>(lifted.E.col(column).data() + i, Nx, Eigen::InnerStride<>(Nu));
    };
    int column = 0;
    for (int j = 0; j < null_size; ++j)
        for (int i = 0; i < Nu; ++i)
            row(column++, i) = lifted.null_space.col(j);
    for (const auto &entry : lifted.fixed_entries) {
        lifted.e(column) = entry.value;
        row(column++, entry.input) = lifted.C_pinv.col(entry.output);
    }
}

const LiftedProblem::ClosedLoop &ClosedLoopAt(LiftedProblem &lifted, const double *x, const bool need_gradient)
{
    auto &last = lifted.closed_loop;
    const Eigen::Map<const VectorXd> point(x, lifted.Nx() * lifted.Nu());
    const bool same_point = last.x.size() == point.size() && last.x == point;
    if (same_point && (!need_gradient || last.gradient.size() != 0))
        return last;
    if (!same_point) {
        last.x.resize(0); // Nothing is valid if the decomposition throws
        last.gradient.resize(0, 0);
        last.A = lifted.ss.A - lifted.ss.B * Eigen::Map<const MatrixXd>(x, lifted.Nu(), lifted.Nx());
        last.schur = ControlAlgebra::RealSchur(last.A);
    }
    auto [alpha, gradient] = EnergyTraceFromSchur(last.schur, last.A, lifted.beta, need_gradient);
    last.alpha = alpha;
    last.gradient = std::move(gradient);
    last.x = point;
    return last;
}

// Regularized cost, centered by the constant full-state LQR cost: the minimizer and the gradient
// do not change, but the numerical scale of the stopping and line-search tests improves.
double Cost(unsigned, const double *x, double *grad, void *data)
{
    auto &lifted = *static_cast<LiftedProblem *>(data);
    const Eigen::Map<const MatrixXd> Kx(x, lifted.Nu(), lifted.Nx());

    MatrixXd gradient;
    MatrixXd *gradient_ptr = grad != nullptr ? &gradient : nullptr;
    double J;
    if (lifted.spectral_measure == SpectralMeasure::EnergyTrace) {
        const auto &closed_loop = ClosedLoopAt(lifted, x, grad != nullptr);
        J = ControlAlgebra::LQR_SoftCostEval(Kx, lifted.ss, lifted.Q, lifted.R, lifted.X0, lifted.softplus,
                                             closed_loop.schur, closed_loop.alpha, &closed_loop.gradient, gradient_ptr);
    } else {
        J = ControlAlgebra::LQR_SoftCostEval(Kx, lifted.ss, lifted.Q, lifted.R, lifted.X0, lifted.softplus,
                                             lifted.beta, lifted.spectral_measure, gradient_ptr);
    }
    if (grad != nullptr)
        Eigen::Map<MatrixXd>(grad, lifted.Nu(), lifted.Nx()) = gradient;

    // The cost is a quadratic form with a positive semidefinite matrix. A negative value means
    // that the shifted closed loop is at the stability limit within rounding: reject the point.
    if (J < 0.0)
        return std::numeric_limits<double>::infinity();
    return J - lifted.reference_cost;
}

// Smooth spectral abscissa minus its upper bound.
double SpectralConstraint(unsigned, const double *x, double *grad, void *data)
{
    auto &lifted = *static_cast<LiftedProblem *>(data);
    double alpha;
    MatrixXd G_alpha;
    if (lifted.spectral_measure == SpectralMeasure::EnergyTrace) {
        const auto &closed_loop = ClosedLoopAt(lifted, x, grad != nullptr);
        alpha = closed_loop.alpha;
        G_alpha = closed_loop.gradient;
    } else {
        const MatrixXd Acl = lifted.ss.A - lifted.ss.B * Eigen::Map<const MatrixXd>(x, lifted.Nu(), lifted.Nx());
        if (grad != nullptr)
            std::tie(alpha, G_alpha) = SmoothAbscissaGradient(Acl, lifted.beta, lifted.spectral_measure);
        else
            alpha = SmoothAbscissaValue(Acl, lifted.beta, lifted.spectral_measure);
    }
    if (grad != nullptr)
        Eigen::Map<MatrixXd>(grad, lifted.Nu(), lifted.Nx()) = -lifted.ss.B.transpose() * G_alpha;
    return alpha - lifted.alpha_max;
}

// E^T x - e in the form required by NLopt.
void Equalities(unsigned, double *result, unsigned, const double *x, double *grad, void *data)
{
    const auto &lifted = *static_cast<const LiftedProblem *>(data);
    if (grad != nullptr)
        std::copy(lifted.E.data(), lifted.E.data() + lifted.E.size(), grad);
    const Eigen::Map<const MatrixXd> Kx(x, lifted.Nu(), lifted.Nx());
    Eigen::Map<MatrixXd>(result, lifted.Nu(), lifted.null_space.cols()) = Kx * lifted.null_space;
    result += lifted.Nu() * lifted.null_space.cols();
    for (const auto &entry : lifted.fixed_entries)
        *result++ = Kx.row(entry.input).dot(lifted.C_pinv.col(entry.output)) - entry.value;
}

// A function of x restricted to x = base + Z t. An empty base leaves x unchanged.
struct AffineFunction
{
    nlopt_func function;
    LiftedProblem *data;
    MatrixXd Z;
    VectorXd base;

    VectorXd Expand(const VectorXd &t) const
    {
        return base.size() == 0 ? t : VectorXd(base + Z * t);
    }

    static double Evaluate(unsigned n, const double *t, double *grad, void *self_ptr)
    {
        const auto &self = *static_cast<const AffineFunction *>(self_ptr);
        if (self.base.size() == 0)
            return self.function(n, t, grad, self.data);
        const VectorXd x = self.Expand(Eigen::Map<const VectorXd>(t, n));
        VectorXd full_gradient(grad != nullptr ? x.size() : 0);
        const double value = self.function(static_cast<unsigned>(x.size()), x.data(), grad != nullptr ? full_gradient.data() : nullptr, self.data);
        if (grad != nullptr)
            Eigen::Map<VectorXd>(grad, n) = self.Z.transpose() * full_gradient;
        return value;
    }

    ProjectedGradient::Function AsFunction()
    {
        return [this](const VectorXd &point, VectorXd *gradient) {
            return Evaluate(static_cast<unsigned>(point.size()), point.data(), gradient ? gradient->data() : nullptr, this);
        };
    }
};

std::string Minimize(const SOF_Problem &problem, LiftedProblem &lifted, AffineFunction &objective, AffineFunction &constraint, VectorXd &x)
{
    if (x.size() == 0)
        return "SUCCESS"; // Every entry of Ky is fixed

    const bool lifted_variables = !problem.output_gain_variables;
    const MatrixXd E = lifted_variables ? lifted.E : MatrixXd(x.size(), 0);
    const VectorXd e = lifted_variables ? lifted.e : VectorXd(0);

    const auto run = [&](const auto &minimize, auto options) {
        options.xtol_rel = kXtolRel;
        options.constraint_tolerance = kConstraintTolerance;
        options.max_time = problem.max_time;
        return minimize(objective.AsFunction(), constraint.AsFunction(), E, e, x, options).status;
    };
    if (problem.algorithm == OptimizationAlgorithm::StructuredSqp)
        return run(StructuredSqp::Minimize, StructuredSqp::Options{});
    if (problem.algorithm == OptimizationAlgorithm::ProjectedGradient)
        return run(ProjectedGradient::Minimize, ProjectedGradient::Options{});

    nlopt_opt opt = CreateNloptOptimizer(problem.algorithm, static_cast<unsigned>(x.size()), kXtolRel);
    if (E.cols() > 0) {
        const std::vector<double> tolerances(E.cols(), kConstraintTolerance);
        nlopt_add_equality_mconstraint(opt, static_cast<unsigned>(E.cols()), Equalities, &lifted, tolerances.data());
    }
    nlopt_add_inequality_constraint(opt, AffineFunction::Evaluate, &constraint, kConstraintTolerance);
    nlopt_set_min_objective(opt, AffineFunction::Evaluate, &objective);
    if (problem.max_time > 0.0)
        nlopt_set_maxtime(opt, problem.max_time);
    // The default first step of the derivative-free methods ignores the scale of the gain.
    if (problem.algorithm == OptimizationAlgorithm::Cobyla || problem.algorithm == OptimizationAlgorithm::AuglagSbplx)
        nlopt_set_initial_step1(opt, std::max(1e-3, 0.1 * x.norm() / std::sqrt(double(x.size()))));

    double minimum;
    const std::string status = nlopt_result_to_string(nlopt_optimize(opt, x.data(), &minimum));
    nlopt_destroy(opt);
    return status;
}
} // namespace

SOF_Result Optim_KxOut(const SOF_Problem &problem)
{
    const int Nx = static_cast<int>(problem.A.rows());
    const int Nu = static_cast<int>(problem.B.cols());
    const ControlAlgebra::StateSpace ss{problem.A, problem.B, problem.C};
    const auto [Kx_lqr, P] = ControlAlgebra::K_LQRc(ss.A, ss.B, problem.Q, problem.R);
    const MatrixXd Kx0 = problem.Kx0.size() == 0 ? Kx_lqr : problem.Kx0;

    // Working coordinates x = T z: the Riccati solution becomes the identity.
    MatrixXd T = MatrixXd::Identity(Nx, Nx);
    if (problem.use_P_precond) {
        const Eigen::LLT<MatrixXd> llt(P);
        if (llt.info() != Eigen::Success)
            throw std::runtime_error("The LQR Riccati solution is not positive definite");
        const MatrixXd L = llt.matrixL();
        T = L.transpose().triangularView<Eigen::Upper>().solve(MatrixXd::Identity(Nx, Nx));
    }
    const MatrixXd T_inverse = T.inverse();

    LiftedProblem lifted;
    lifted.ss = ControlAlgebra::StateTransform(ss, T_inverse);
    lifted.Q = T.transpose() * problem.Q * T;
    lifted.R = problem.R;
    lifted.X0 = T_inverse * problem.X0;
    lifted.beta = problem.beta;
    lifted.spectral_measure = problem.spectral_measure;
    lifted.null_space = ControlAlgebra::Ker(lifted.ss.C);
    lifted.C_pinv = lifted.ss.C.transpose() * (lifted.ss.C * lifted.ss.C.transpose()).inverse();
    for (int i = 0; i < Nu; ++i)
        for (int j = 0; j < problem.C.rows(); ++j)
            if (problem.ConstraintGain(i, j))
                lifted.fixed_entries.push_back({i, j, problem.ConstraintGainValues(i, j)});
    BuildEqualities(lifted);

    const MatrixXd Kx_lqr_T = Kx_lqr * T;
    const MatrixXd Acl_lqr = lifted.ss.A - lifted.ss.B * Kx_lqr_T;
    lifted.softplus = ControlAlgebra::SoftPlusParsFromPoles(Acl_lqr, problem.r, problem.c);
    // The energy trace uses the true LQR abscissa: the bound does not depend on beta, and since
    // alpha <= measure it also holds for the true abscissa. The bound of LogSumExp is relative to
    // its own value at the LQR gain.
    const double lqr_abscissa = problem.spectral_measure == SpectralMeasure::LogSumExp
        ? SmoothAbscissaValue(Acl_lqr, problem.beta, problem.spectral_measure)
        : ControlAlgebra::SpectralAbscissa(Acl_lqr);
    lifted.alpha_max = lqr_abscissa * problem.rho_alpha;

    const double lqr_cost = ControlAlgebra::LQR_CostEval(Kx_lqr_T, lifted.ss, lifted.Q, lifted.R, lifted.X0);
    // AUGLAG derives its first penalty from the initial cost: centering would make it zero.
    lifted.reference_cost = IsAugmentedLagrangian(problem.algorithm) ? 0.0 : lqr_cost;

    const MatrixXd Kx0_T = Kx0 * T;
    VectorXd x = Eigen::Map<const VectorXd>(Kx0_T.data(), Kx0_T.size());

    // Affine set of the output-feedback gains: x = base + Z t, with Z orthonormal and one t for
    // each free entry of Ky. t = Z^T x is the nearest admissible gain in the working coordinates:
    // with the preconditioner, the distance is measured in the Riccati metric.
    AffineFunction objective{Cost, &lifted, {}, {}};
    AffineFunction constraint{SpectralConstraint, &lifted, {}, {}};
    if (problem.output_gain_variables) {
        const int n = Nx * Nu;
        MatrixXd Z = MatrixXd::Identity(n, n);
        VectorXd base = VectorXd::Zero(n);
        if (lifted.E.cols() > 0) {
            const Eigen::ColPivHouseholderQR<MatrixXd> qr(lifted.E);
            const MatrixXd full_basis = qr.householderQ() * MatrixXd::Identity(n, n);
            Z = full_basis.rightCols(n - qr.rank());
            base = lifted.E.transpose().completeOrthogonalDecomposition().solve(lifted.e);
        }
        objective.Z = constraint.Z = Z;
        objective.base = constraint.base = base;
        x = Z.transpose() * x;
    }

    const std::string status = Minimize(problem, lifted, objective, constraint, x);
    x = objective.Expand(x);

    const Eigen::Map<const MatrixXd> Kx_T(x.data(), Nu, Nx);
    const MatrixXd Kx = Kx_T * T_inverse;
    return {Kx, Kx_T * lifted.C_pinv, lqr_cost,
            ControlAlgebra::LQR_CostEval(Kx, ss, problem.Q, problem.R, problem.X0), status};
}
