#include "SOFOpt_SQP.hpp"

#include <limits>
#include <algorithm>
#include <cmath>

#include "ProjectedGradient.hpp"
#include "StructuredSqp.hpp"

namespace
{
// A function of the lifted gain restricted to x = base + Z t. An empty Z leaves x unchanged.
struct AffineFunction
{
    nlopt_func function;
    SOFOpt_SQP::OptData *data;
    Eigen::MatrixXd Z;
    Eigen::VectorXd base;

    Eigen::VectorXd Expand(const Eigen::VectorXd &t) const
    {
        return base.size() == 0 ? t : Eigen::VectorXd(base + Z * t);
    }

    static double Evaluate(unsigned n, const double *t, double *grad, void *self_ptr)
    {
        const auto &self = *static_cast<const AffineFunction *>(self_ptr);
        if (self.base.size() == 0)
            return self.function(n, t, grad, self.data);
        const Eigen::VectorXd x = self.Expand(Eigen::Map<const Eigen::VectorXd>(t, n));
        Eigen::VectorXd full_gradient(grad != nullptr ? x.size() : 0);
        const double value = self.function(static_cast<unsigned>(x.size()), x.data(), grad != nullptr ? full_gradient.data() : nullptr, self.data);
        if (grad != nullptr)
            Eigen::Map<Eigen::VectorXd>(grad, n) = self.Z.transpose() * full_gradient;
        return value;
    }
};
} // namespace

SOF_Result SOFOpt_SQP::Optim_KxOut(const SOF_Problem &problem)
{
    int Nx = problem.A.rows();
    int Nu = problem.B.cols();
    int Ny = problem.C.rows();

    std::map<std::pair<int, int>, double> constraintGainMap;
    if ((problem.ConstraintGain.rows() > 0 || problem.ConstraintGain.cols() > 0))
    {
        if (problem.ConstraintGain.rows() != Nu || problem.ConstraintGain.cols() != Ny)
            throw std::invalid_argument("The ConstraintGain matrix must have the same dimensions as the Ky matrix");

        if (problem.ConstraintGainValues.rows() != Nu || problem.ConstraintGainValues.cols() != Ny)
            throw std::invalid_argument("The ConstraintGainValues matrix must have the same dimensions as the Ky matrix");

        for (int i = 0; i < problem.ConstraintGain.rows(); ++i)
        {
            for (int j = 0; j < problem.ConstraintGain.cols(); ++j)
            {
                if (problem.ConstraintGain(i, j))
                    constraintGainMap[std::make_pair(i, j)] = problem.ConstraintGainValues(i, j);
            }
        }
    }

    auto ss = ControlAlgebra::StateSpace{problem.A, problem.B, problem.C, Eigen::MatrixXd::Zero(problem.C.rows(), problem.B.cols())};

    auto lqr_sol = ControlAlgebra::K_LQRc(ss, problem.Q, problem.R);
    Eigen::MatrixXd Kx_lqr = std::move(lqr_sol.first);
    Eigen::MatrixXd P = std::move(lqr_sol.second);
    Eigen::MatrixXd Kx = problem.Kx0.size() == 0 ? Kx_lqr : problem.Kx0;

    Eigen::MatrixXd Psqrt;
    if (problem.use_P_precond) // Change coordinates using the Riccati solution as a preconditioner.
    {
        Eigen::LLT<Eigen::MatrixXd> llt(P);
        if (llt.info() != Eigen::Success)
            throw std::runtime_error("The LQR Riccati solution is not positive definite");
        Eigen::MatrixXd L = llt.matrixL();
        Psqrt = L.transpose().triangularView<Eigen::Upper>().solve(Eigen::MatrixXd::Identity(Nx, Nx));// preconditioning matrix
    }
    else
    {
        Psqrt = MatrixXd::Identity(Nx, Nx);
    }

    ControlAlgebra::StateSpace ss_P = ControlAlgebra::StateTransform(ss, Psqrt.inverse());
    Eigen::MatrixXd Kx_P = Kx * Psqrt;
    Eigen::MatrixXd Kx_lqr_P = Kx_lqr * Psqrt;
    Eigen::MatrixXd Q_P = Psqrt.transpose() * problem.Q * Psqrt;
    Eigen::MatrixXd R_P = problem.R;
    Eigen::VectorXd X0_P = Psqrt.inverse() * problem.X0;

    auto Acl_lqr = ss_P.A - ss_P.B*Kx_lqr_P;
    auto sp_pars = ControlAlgebra::SoftPlusParsFromPoles(Acl_lqr, problem.r, problem.c);

    // The exponential measures use the true LQR abscissa: the bound does not depend
    // on beta, and since alpha <= measure it also holds for the true abscissa.
    // LogSumExp keeps its original bound, relative to its own value at the LQR gain.
    const double lqr_abscissa = problem.spectral_measure == SpectralMeasure::LogSumExp
        ? SmoothAbscissaValue(Acl_lqr, problem.beta, problem.spectral_measure)
        : ControlAlgebra::SpectralAbscissaSchurValue(Acl_lqr);
    const double s_alpha_max = lqr_abscissa * problem.rho_alpha;
        
    double reference_cost = ControlAlgebra::LQR_CostEval(Kx_lqr_P, ss_P, Q_P, R_P, X0_P);

    auto OutputNullSpace = ControlAlgebra::Ker(ss_P.C);
    auto OutputUsefulSpace = ss_P.C.transpose() * (ss_P.C * ss_P.C.transpose()).inverse(); // pinv(C), complementary to ker(C)

    // Create an OptData structure to hold the parameters
    auto constant_NullGain_Gradient = Constant_NullGain_Gradient(ss_P, OutputNullSpace);
    auto constant_ConstraintGain_Gradient = Constant_Constraint_Gradient(ss_P, OutputUsefulSpace, constraintGainMap);

    SOFOpt_SQP::OptData optData = {
        ss_P,
        Q_P,
        R_P,
        X0_P,
        reference_cost,
        OutputNullSpace,
        OutputUsefulSpace,
        constraintGainMap,
        constant_NullGain_Gradient,
        constant_ConstraintGain_Gradient,
        sp_pars,
        s_alpha_max,
        problem.beta,
        problem.spectral_measure
    };

    // AUGLAG derives its first penalty from the initial cost: centering would make it zero.
    if (IsAugmentedLagrangian(problem.algorithm))
        optData.reference_cost = 0.0;

    const double xtol_rel = 1e-8;
    const bool use_nlopt = problem.algorithm != OptimizationAlgorithm::ProjectedGradient &&
                           problem.algorithm != OptimizationAlgorithm::StructuredSqp;

    // Null gain constraints
    auto nullGain_constraint = [](unsigned m, double *result, unsigned n, const double *x, double *grad, void *data) -> void
    {
        auto optData_ptr = reinterpret_cast<OptData *>(data);
        int Nx = optData_ptr->ss.A.rows();
        int Nu = optData_ptr->ss.B.cols();

        if (grad != nullptr)
        {
            std::copy(optData_ptr->constant_NullGain_Gradient.data(),
                      optData_ptr->constant_NullGain_Gradient.data() + optData_ptr->constant_NullGain_Gradient.size(),
                      grad);
        }

        auto Kx = Eigen::Map<const Eigen::MatrixXd>(x, Nu, Nx);
        auto K_null = Eigen::Map<Eigen::MatrixXd>(result, Nu, optData_ptr->OutputNullSpace.cols());
        K_null = Kx * optData_ptr->OutputNullSpace;
    };
    auto nullGain_constraint_TOL = std::vector<double>(Nu * OutputNullSpace.cols(), 1e-6);

    // Fixed Ky-entry constraints.
    auto gain_constraint = [](unsigned m, double *result, unsigned n, const double *x, double *grad, void *data) -> void
    {
        auto optData_ptr = reinterpret_cast<OptData*>(data);
        int Nx = optData_ptr->ss.A.rows();
        int Nu = optData_ptr->ss.B.cols();

        if (grad != nullptr)
        {
            std::copy(optData_ptr->constant_ConstraintGain_Gradient.data(),
                      optData_ptr->constant_ConstraintGain_Gradient.data() + optData_ptr->constant_ConstraintGain_Gradient.size(),
                      grad);
        }

        auto Kx = Eigen::Map<const Eigen::MatrixXd>(x, Nu, Nx);
        int i = 0;

        for (const auto &constr_item : optData_ptr->constraintGainMap)
        {
            const auto &c_idx = constr_item.first;
            const auto value = constr_item.second;
            result[i++] =
                Kx.row(c_idx.first).dot(optData_ptr->OutputUsefulSpace.col(c_idx.second)) - value;
        }
    };
    auto gain_constraint_TOL = std::vector<double>(constraintGainMap.size(), 1e-6);

    // Schur spectral constraints
    auto eigen_constraint = [](unsigned n, const double *x, double *grad, void *data) -> double
    {
        auto optData_ptr = reinterpret_cast<OptData *>(data);

        int Nx = optData_ptr->ss.A.rows();
        int Nu = optData_ptr->ss.B.cols();

        if (optData_ptr->spectral_measure == SpectralMeasure::EnergyTrace)
        {
            const auto &closed_loop = ClosedLoopAt(*optData_ptr, x, grad != nullptr);
            if (grad != nullptr)
                Eigen::Map<Eigen::MatrixXd>(grad, Nu, Nx) = -optData_ptr->ss.B.transpose() * closed_loop.gradient;
            return closed_loop.alpha - optData_ptr->s_alpha_max;
        }

        auto Kx = Eigen::Map<const Eigen::MatrixXd>(x, Nu, Nx);
        auto Acl = optData_ptr->ss.A - optData_ptr->ss.B * Kx;
       
        if (grad != nullptr)
        {           
            auto [alpha, dAcldalpha] =
                SmoothAbscissaGradient(Acl, optData_ptr->beta, optData_ptr->spectral_measure, &optData_ptr->P);
            Eigen::Map<Eigen::MatrixXd>(grad, Nu, Nx) = -optData_ptr->ss.B.transpose()*dAcldalpha;
            return alpha - optData_ptr->s_alpha_max;
        }
        else
        {
            return SmoothAbscissaValue(Acl, optData_ptr->beta, optData_ptr->spectral_measure) - optData_ptr->s_alpha_max;
        }
    };
    auto eigen_constraint_TOL = 1e-6;
    std::string status;

    // Affine equality constraints E^T x = e: null gains, then fixed Ky entries.
    const int Nnull = Nu * OutputNullSpace.cols();
    const int Nfixed = constraintGainMap.size();
    optData.E.resize(Nx * Nu, Nnull + Nfixed);
    optData.E.leftCols(Nnull) = Eigen::Map<const Eigen::MatrixXd>(optData.constant_NullGain_Gradient.data(), Nx * Nu, Nnull);
    optData.E.rightCols(Nfixed) = Eigen::Map<const Eigen::MatrixXd>(optData.constant_ConstraintGain_Gradient.data(), Nx * Nu, Nfixed);
    optData.e = Eigen::VectorXd::Zero(Nnull + Nfixed);
    {
        int index = Nnull;
        for (const auto &constr_item : constraintGainMap)
            optData.e(index++) = constr_item.second;
    }

    Eigen::VectorXd x = Eigen::Map<const Eigen::VectorXd>(Kx_P.data(), Kx_P.size());

    // Affine set of the output-feedback gains: x = base + Z t, with Z orthonormal and one t for
    // each free entry of Ky. t = Z^T x is the nearest admissible gain in the current coordinates:
    // with the preconditioner, the distance is measured in the Riccati metric.
    AffineFunction objective{SOFOpt_SQP::Fitness, &optData, {}, {}};
    AffineFunction constraint{eigen_constraint, &optData, {}, {}};
    if (problem.output_gain_variables)
    {
        const int n = Nx * Nu;
        Eigen::MatrixXd Z = Eigen::MatrixXd::Identity(n, n);
        Eigen::VectorXd base = Eigen::VectorXd::Zero(n);
        if (optData.E.cols() > 0)
        {
            const Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr(optData.E);
            const Eigen::MatrixXd full_basis = qr.householderQ() * Eigen::MatrixXd::Identity(n, n);
            Z = full_basis.rightCols(n - qr.rank());
            base = optData.E.transpose().completeOrthogonalDecomposition().solve(optData.e);
        }
        objective.Z = constraint.Z = Z;
        objective.base = constraint.base = base;
        x = Z.transpose() * x;
    }

    if (x.size() == 0)
        status = "SUCCESS"; // every entry of Ky is fixed
    else if (use_nlopt)
    {
        nlopt_opt opt = CreateNloptOptimizer(problem.algorithm, x.size(), xtol_rel);
        if (!problem.output_gain_variables)
        {
            if (!nullGain_constraint_TOL.empty())
                nlopt_add_equality_mconstraint(opt, Nu * OutputNullSpace.cols(), nullGain_constraint, &optData, nullGain_constraint_TOL.data());
            if (!gain_constraint_TOL.empty())
                nlopt_add_equality_mconstraint(opt, constraintGainMap.size(), gain_constraint, &optData, gain_constraint_TOL.data());
        }
        nlopt_add_inequality_constraint(opt, AffineFunction::Evaluate, &constraint, eigen_constraint_TOL);
        nlopt_set_min_objective(opt, AffineFunction::Evaluate, &objective);
        if (problem.max_time > 0.0)
            nlopt_set_maxtime(opt, problem.max_time);

        // The default first step of the derivative-free methods ignores the scale of the gain.
        if (problem.algorithm == OptimizationAlgorithm::Cobyla || problem.algorithm == OptimizationAlgorithm::AuglagSbplx)
            nlopt_set_initial_step1(opt, std::max(1e-3, 0.1 * x.norm() / std::sqrt(double(x.size()))));

        double minf;
        status = nlopt_result_to_string(nlopt_optimize(opt, x.data(), &minf));

        // Destroy the nlopt_opt object to free resources
        nlopt_destroy(opt);
    }
    else
    {
        const auto wrap = [](AffineFunction &function) {
            return [&function](const Eigen::VectorXd &point, Eigen::VectorXd *gradient) {
                return AffineFunction::Evaluate(static_cast<unsigned>(point.size()), point.data(), gradient ? gradient->data() : nullptr, &function);
            };
        };
        const Eigen::MatrixXd E = problem.output_gain_variables ? Eigen::MatrixXd(x.size(), 0) : optData.E;
        const Eigen::VectorXd e = problem.output_gain_variables ? Eigen::VectorXd(0) : optData.e;
        if (problem.algorithm == OptimizationAlgorithm::StructuredSqp)
        {
            StructuredSqp::Options options;
            options.xtol_rel = xtol_rel;
            options.constraint_tolerance = eigen_constraint_TOL;
            options.max_time = problem.max_time;
            status = StructuredSqp::Minimize(wrap(objective), wrap(constraint), E, e, x, options).status;
        }
        else
        {
            ProjectedGradient::Options options;
            options.xtol_rel = xtol_rel;
            options.constraint_tolerance = eigen_constraint_TOL;
            options.max_time = problem.max_time;
            status = ProjectedGradient::Minimize(wrap(objective), wrap(constraint), E, e, x, options).status;
        }
    }
    x = objective.Expand(x);
    Kx_P = Eigen::Map<const Eigen::MatrixXd>(x.data(), Nu, Nx);

    //convert result to original coordinates
    Kx = Kx_P * Psqrt.inverse();

    // std::cout << "ERROR MSG " << nlopt_get_errmsg(opt) << std::endl;

    //auto Kx_optim = Eigen::Map<MatrixXd>(x, Nu, Nx);
    auto Ky_optim = Kx_P * OutputUsefulSpace;
    return SOF_Result{Kx, Ky_optim, reference_cost, ControlAlgebra::LQR_CostEval(Kx, ss, problem.Q, problem.R, problem.X0), status};
}

const SOFOpt_SQP::OptData::ClosedLoop &SOFOpt_SQP::ClosedLoopAt(OptData &data, const double *x, const bool need_gradient)
{
    auto &last = data.closed_loop;
    const int Nx = data.ss.A.rows();
    const int Nu = data.ss.B.cols();
    const Eigen::Map<const Eigen::VectorXd> point(x, Nx * Nu);
    const bool same_point = last.x.size() == point.size() && last.x == point;
    if (same_point && (!need_gradient || last.gradient.size() != 0))
        return last;
    if (!same_point)
    {
        last.x.resize(0); // Nothing is valid if the decomposition throws
        last.gradient.resize(0, 0);
        last.A = data.ss.A - data.ss.B * Eigen::Map<const Eigen::MatrixXd>(x, Nu, Nx);
        last.schur = ControlAlgebra::RealSchur(last.A);
    }
    auto [alpha, gradient] = EnergyTraceFromSchur(last.schur, last.A, data.beta, need_gradient);
    last.alpha = alpha;
    last.gradient = std::move(gradient);
    last.x = point;
    return last;
}

double SOFOpt_SQP::Fitness(unsigned n, const double *x, double *grad, void *data)
{
    OptData *optData = static_cast<OptData *>(data);

    int Nx = optData->ss.A.rows();
    int Nu = optData->ss.B.cols();

    Eigen::Map<const Eigen::MatrixXd> Kx(x, Nu, Nx);

    double J;
    if (optData->spectral_measure == SpectralMeasure::EnergyTrace)
    {
        const auto &closed_loop = ClosedLoopAt(*optData, x, grad != nullptr);
        Eigen::MatrixXd gradient;
        J = ControlAlgebra::LQR_SoftCostEval(
            Kx, optData->ss, optData->Q, optData->R, optData->X0, optData->sp_pars, closed_loop.schur,
            closed_loop.alpha, &closed_loop.gradient, grad != nullptr ? &gradient : nullptr);
        if (grad != nullptr)
            Eigen::Map<Eigen::MatrixXd>(grad, Nu, Nx) = gradient;
    }
    else if (grad != nullptr)
    {
        auto res = ControlAlgebra::LQR_SoftCostEval<true>(
            Kx, optData->ss, optData->Q, optData->R, optData->X0,
            optData->sp_pars, optData->beta, optData->spectral_measure, &optData->P);

        J = res.first;
        Eigen::Map<Eigen::MatrixXd>(grad, Nu, Nx) = res.second;
    }
    else
    {
        J = ControlAlgebra::LQR_SoftCostEval<false>(
            Kx, optData->ss, optData->Q, optData->R, optData->X0,
            optData->sp_pars, optData->beta, optData->spectral_measure, &optData->P);
    }

    // The cost is a quadratic form with a positive semidefinite matrix. A negative value means
    // that the shifted closed loop is at the stability limit within rounding: reject the point.
    if (J < 0.0)
        return std::numeric_limits<double>::infinity();

    // Centering by the constant full-state LQR cost does not change the
    // mathematical minimizer or gradient, but improves the numerical scale
    // seen by SLSQP and its stopping/line-search tests.
    return J - optData->reference_cost;
}

std::vector<double> SOFOpt_SQP::Constant_NullGain_Gradient(
    const ControlAlgebra::StateSpace &ss,
    const Eigen::MatrixXd &OutputNullSpace)
{
    int Nx = ss.A.rows();
    int Nu = ss.B.cols();
    int Nc = Nu * OutputNullSpace.cols();

    std::vector<double> grad(Nx * Nc * Nu);
    auto JacobMap = Eigen::Map<Eigen::MatrixXd>(grad.data(), Nu * Nx, Nc);

    for (int i = 0; i < Nu; ++i)
    {
        for (int j = 0; j < OutputNullSpace.cols(); ++j)
        {
            Eigen::MatrixXd gradMap = Eigen::MatrixXd::Zero(Nu, Nx);
            gradMap.row(i) = OutputNullSpace.col(j);
            JacobMap.col(j * Nu + i) = Eigen::Map<Eigen::VectorXd>(gradMap.data(), Nu * Nx);
        }
    }

    return grad;
}

std::vector<double> SOFOpt_SQP::Constant_Constraint_Gradient(
    const ControlAlgebra::StateSpace &ss,
    const Eigen::MatrixXd &OutputUsefulSpace,
    const std::map<std::pair<int, int>, double> &constraintMap)
{
    int Nx = ss.A.rows();
    int Nu = ss.B.cols();

    std::vector<double> grad(Nx * Nu * constraintMap.size());
    auto JacobMap = Eigen::Map<Eigen::MatrixXd>(grad.data(), Nu * Nx, constraintMap.size());

    int i = 0;
    for (const auto &constr_item : constraintMap)
    {
        const auto &c_idx = constr_item.first;

        Eigen::MatrixXd gradMap = Eigen::MatrixXd::Zero(Nu, Nx);
        gradMap.row(c_idx.first) = OutputUsefulSpace.col(c_idx.second);
        JacobMap.col(i++) = Eigen::Map<Eigen::VectorXd>(gradMap.data(), Nu * Nx);
    }

    return grad;
}
