#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

#include "ControlAlgebra.hpp"
#include "ProjectedGradient.hpp"
#include "SOFOpt_Core.hpp"

namespace
{
void Require(bool condition, const std::string& message)
{
    if (!condition)
        throw std::runtime_error(message);
}

// min |x - p|^2 on the plane sum(x) = 1 inside the unit ball, from an infeasible start.
void TestProjectedGradientOnKnownSolution()
{
    const VectorXd p = (VectorXd(3) << 3.0, 0.0, 0.0).finished();
    const auto f = [&](const VectorXd& x, VectorXd* g) {
        if (g) *g = 2.0 * (x - p);
        return (x - p).squaredNorm();
    };
    const auto c = [](const VectorXd& x, VectorXd* g) {
        if (g) *g = 2.0 * x;
        return x.squaredNorm() - 1.0;
    };
    VectorXd x = (VectorXd(3) << -2.0, 5.0, 1.0).finished();
    // The equality is repeated: dependent constraints must be accepted.
    const auto result = ProjectedGradient::Minimize(f, c, MatrixXd::Ones(3, 2), VectorXd::Ones(2), x, {});
    const VectorXd exact = (VectorXd(3) << 1.0, 0.0, 0.0).finished();
    Require((x - exact).norm() < 1e-4, "Projected gradient missed the constrained minimum: " + result.status);
}

void TestSolver()
{
    SOF_Problem problem;
    problem.A = (MatrixXd(3, 3) << 0.0, 1.0, 0.0, 0.5, -0.4, 1.0, 0.0, 0.0, -2.0).finished();
    problem.B = (MatrixXd(3, 1) << 0.0, 1.0, 0.5).finished();
    problem.C = (MatrixXd(2, 3) << 1.0, 0.0, 0.0, 0.0, 1.0, 0.0).finished();
    problem.Q = MatrixXd::Identity(3, 3);
    problem.R = MatrixXd::Identity(1, 1);
    problem.X0 = VectorXd::Ones(3);
    problem.ConstraintGain = Eigen::Matrix<bool, Eigen::Dynamic, Eigen::Dynamic>::Constant(1, 2, false);
    problem.ConstraintGainValues = MatrixXd::Zero(1, 2);
    problem.spectral_measure = SpectralMeasure::EnergyTrace;
    problem.beta = 1000.0;
    problem.max_time = 5.0;

    std::string failures;
    for (bool fixed_entry : {false, true}) {
        problem.ConstraintGain(0, 1) = fixed_entry;
        problem.ConstraintGainValues(0, 1) = fixed_entry ? 1.0 : 0.0;
        problem.algorithm = OptimizationAlgorithm::Slsqp;
        const double reference = SolveOutputFeedback(problem).optim_cost;
        for (const char* name : {"slsqp", "cobyla", "auglag-lbfgs", "auglag-tnewton", "auglag-mma",
                                 "auglag-ccsaq", "auglag-sbplx", "projected-gradient", "structured-sqp"}) {
            problem.algorithm = OptimizationAlgorithmFromName(name);
            const auto result = SolveOutputFeedback(problem);
            const MatrixXd Kx = result.Ky * problem.C;
            const double cost = ControlAlgebra::LQR_CostEval(
                Kx, ControlAlgebra::StateSpace{problem.A, problem.B, problem.C, MatrixXd::Zero(2, 1)}, problem.Q, problem.R, problem.X0);
            std::cout << name << ": cost " << cost << " (slsqp " << reference << "), " << result.result << '\n';
            if (ControlAlgebra::SpectralAbscissaSchurValue(problem.A - problem.B * Kx) >= 0.0)
                failures += std::string(name) + ": unstable\n";
            if (fixed_entry && std::abs(result.Ky(0, 1) - 1.0) > 1e-4)
                failures += std::string(name) + ": fixed entry not respected\n";
            if (!(std::abs(cost / reference - 1.0) < 1e-4))
                failures += std::string(name) + ": unexpected cost\n";
        }
    }
    Require(failures.empty(), failures);
}

// The free entries of Ky as variables, from the projected LQR gain: same minimum as the lifted
// program with every algorithm, and prescribed entries respected exactly.
void TestOutputGainVariables()
{
    SOF_Problem problem;
    problem.A = (MatrixXd(3, 3) << 0.0, 1.0, 0.0, 0.5, -0.4, 1.0, 0.0, 0.0, -2.0).finished();
    problem.B = (MatrixXd(3, 1) << 0.0, 1.0, 0.5).finished();
    problem.C = (MatrixXd(2, 3) << 1.0, 0.0, 0.0, 0.0, 1.0, 0.0).finished();
    problem.Q = MatrixXd::Identity(3, 3);
    problem.R = MatrixXd::Identity(1, 1);
    problem.X0 = VectorXd::Ones(3);
    problem.ConstraintGain = Eigen::Matrix<bool, Eigen::Dynamic, Eigen::Dynamic>::Constant(1, 2, false);
    problem.ConstraintGainValues = MatrixXd::Zero(1, 2);
    problem.beta = 1000.0;
    problem.max_time = 5.0;

    std::string failures;
    for (const bool precond : {false, true}) {
        for (const bool fixed_entry : {false, true}) {
            problem.use_P_precond = precond;
            problem.ConstraintGain(0, 1) = fixed_entry;
            problem.ConstraintGainValues(0, 1) = fixed_entry ? 1.0 : 0.0;
            problem.algorithm = OptimizationAlgorithm::StructuredSqp;
            problem.output_gain_variables = false;
            const auto lifted = SolveOutputFeedback(problem);
            problem.output_gain_variables = true;
            for (const char* name : {"slsqp", "cobyla", "auglag-lbfgs", "auglag-tnewton", "auglag-mma",
                                     "auglag-ccsaq", "auglag-sbplx", "projected-gradient", "structured-sqp"}) {
                problem.algorithm = OptimizationAlgorithmFromName(name);
                const auto result = SolveOutputFeedback(problem);
                if (!(std::abs(result.optim_cost / lifted.optim_cost - 1.0) < 1e-5))
                    failures += std::string(name) + ": cost " + std::to_string(result.optim_cost) + " instead of " +
                                std::to_string(lifted.optim_cost) + "\n";
                if ((result.Kx - result.Ky * problem.C).norm() > 1e-10)
                    failures += std::string(name) + ": Kx is not an output-feedback gain\n";
                if (fixed_entry && std::abs(result.Ky(0, 1) - 1.0) > 1e-10)
                    failures += std::string(name) + ": fixed entry not respected\n";
            }
        }
    }
    Require(failures.empty(), failures);

    problem.ConstraintGain.setConstant(true);
    problem.ConstraintGainValues = (MatrixXd(1, 2) << 3.0, 2.0).finished();
    Require((SolveOutputFeedback(problem).Ky - problem.ConstraintGainValues).norm() < 1e-10,
            "A completely fixed gain must be returned unchanged");
}

// No affine constraint (all states measured), then no free variable (every entry fixed).
void TestDegenerateConstraintSets()
{
    SOF_Problem problem;
    problem.A = (MatrixXd(2, 2) << 0.0, 1.0, 1.0, -0.5).finished();
    problem.B = (MatrixXd(2, 1) << 0.0, 1.0).finished();
    problem.C = MatrixXd::Identity(2, 2);
    problem.Q = MatrixXd::Identity(2, 2);
    problem.R = MatrixXd::Identity(1, 1);
    problem.X0 = VectorXd::Ones(2);
    problem.ConstraintGain = Eigen::Matrix<bool, Eigen::Dynamic, Eigen::Dynamic>::Constant(1, 2, false);
    problem.ConstraintGainValues = (MatrixXd(1, 2) << 3.0, 2.0).finished();
    for (const auto algorithm : {OptimizationAlgorithm::Slsqp, OptimizationAlgorithm::StructuredSqp}) {
        problem.algorithm = algorithm;
        problem.ConstraintGain.setConstant(false);
        const auto free = SolveOutputFeedback(problem);
        Require(std::abs(free.optim_cost / free.init_cost - 1.0) < 1e-6, "The full-state problem must return the LQR cost");
        problem.ConstraintGain.setConstant(true);
        const auto fixed = SolveOutputFeedback(problem);
        Require((fixed.Ky - problem.ConstraintGainValues).norm() < 1e-6, "A completely fixed gain must be returned unchanged");
    }
}

// COMPleib AC1 with LogSumExp and no margin in the shift (r = 0): on the way the regularized
// Lyapunov equation becomes singular within rounding. The solver used to follow a negative
// cost and then to repeat the same iteration forever.
void TestSingularShiftStops()
{
    SOF_Problem problem;
    problem.A = (MatrixXd(5, 5) << 0, 0, 1.132, 0, -1, 0, -0.0538, -0.1712, 0, 0.0705, 0, 0, 0, 1, 0,
                 0, 0.0485, 0, -0.8556, -1.013, 0, -0.2909, 0, 1.053, -0.6859).finished();
    problem.B = (MatrixXd(5, 3) << 0, 0, 0, -0.12, 1, 0, 0, 0, 0, 4.419, 0, -1.665, 1.575, 0, -0.0732).finished();
    problem.C = MatrixXd::Identity(3, 5);
    problem.Q = MatrixXd::Identity(5, 5);
    problem.R = MatrixXd::Identity(3, 3);
    problem.X0 = VectorXd::Ones(5);
    problem.ConstraintGain = Eigen::Matrix<bool, Eigen::Dynamic, Eigen::Dynamic>::Constant(3, 3, false);
    problem.ConstraintGainValues = MatrixXd::Zero(3, 3);
    problem.spectral_measure = SpectralMeasure::LogSumExp;
    problem.rho_alpha = 0.5;
    problem.beta = 50.0;
    problem.r = 0.0;
    problem.c = 100.0;
    problem.max_time = 5.0;
    const auto result = SolveOutputFeedback(problem);
    Require(result.result != "MAXTIME_REACHED", "The solver does not stop on the AC1 model");
    Require(result.optim_cost > 14.32 && result.optim_cost < 14.34, "Wrong cost on the AC1 model");
}

void TestInvalidOptions()
{
    try {
        (void)OptimizationAlgorithmFromName("newton");
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("An unknown algorithm was accepted");
}
} // namespace

int main()
{
    try {
        TestProjectedGradientOnKnownSolution();
        TestInvalidOptions();
        TestDegenerateConstraintSets();
        TestSingularShiftStops();
        TestSolver();
        TestOutputGainVariables();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
    std::cout << "All algorithm tests passed\n";
    return EXIT_SUCCESS;
}
