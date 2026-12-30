#include "OptimizationAlgorithm.hpp"

#include <stdexcept>
#include <utility>

OptimizationAlgorithm OptimizationAlgorithmFromName(const std::string &name)
{
    static const std::pair<const char *, OptimizationAlgorithm> names[] = {
        {"slsqp", OptimizationAlgorithm::Slsqp},
        {"cobyla", OptimizationAlgorithm::Cobyla},
        {"auglag-lbfgs", OptimizationAlgorithm::AuglagLbfgs},
        {"auglag-tnewton", OptimizationAlgorithm::AuglagTnewton},
        {"auglag-mma", OptimizationAlgorithm::AuglagMma},
        {"auglag-ccsaq", OptimizationAlgorithm::AuglagCcsaq},
        {"auglag-sbplx", OptimizationAlgorithm::AuglagSbplx},
        {"projected-gradient", OptimizationAlgorithm::ProjectedGradient},
        {"structured-sqp", OptimizationAlgorithm::StructuredSqp}};

    std::string accepted;
    for (const auto &[known, algorithm] : names) {
        if (name == known)
            return algorithm;
        accepted += std::string(accepted.empty() ? "" : ", ") + known;
    }
    throw std::invalid_argument("Unknown optimization algorithm '" + name + "': use one of " + accepted);
}

bool IsAugmentedLagrangian(const OptimizationAlgorithm algorithm)
{
    switch (algorithm) {
    case OptimizationAlgorithm::AuglagLbfgs:
    case OptimizationAlgorithm::AuglagTnewton:
    case OptimizationAlgorithm::AuglagMma:
    case OptimizationAlgorithm::AuglagCcsaq:
    case OptimizationAlgorithm::AuglagSbplx:
        return true;
    default:
        return false;
    }
}

nlopt_opt CreateNloptOptimizer(const OptimizationAlgorithm algorithm, const unsigned n, const double xtol_rel)
{
    nlopt_algorithm outer = NLOPT_AUGLAG;
    nlopt_algorithm inner = NLOPT_NUM_ALGORITHMS;
    switch (algorithm) {
    case OptimizationAlgorithm::Slsqp: outer = NLOPT_LD_SLSQP; break;
    case OptimizationAlgorithm::Cobyla: outer = NLOPT_LN_COBYLA; break;
    case OptimizationAlgorithm::AuglagLbfgs: inner = NLOPT_LD_LBFGS; break;
    case OptimizationAlgorithm::AuglagTnewton: inner = NLOPT_LD_TNEWTON_PRECOND_RESTART; break;
    case OptimizationAlgorithm::AuglagMma: outer = NLOPT_AUGLAG_EQ; inner = NLOPT_LD_MMA; break;
    case OptimizationAlgorithm::AuglagCcsaq: outer = NLOPT_AUGLAG_EQ; inner = NLOPT_LD_CCSAQ; break;
    case OptimizationAlgorithm::AuglagSbplx: inner = NLOPT_LN_SBPLX; break;
    case OptimizationAlgorithm::ProjectedGradient:
    case OptimizationAlgorithm::StructuredSqp:
        throw std::logic_error("This is not an NLopt algorithm");
    }

    nlopt_opt opt = nlopt_create(outer, n);
    if (opt == nullptr)
        throw std::runtime_error("Cannot create the NLopt optimizer");
    nlopt_set_xtol_rel(opt, xtol_rel);

    if (inner != NLOPT_NUM_ALGORITHMS) {
        nlopt_opt local = nlopt_create(inner, n);
        if (local == nullptr) {
            nlopt_destroy(opt);
            throw std::runtime_error("Cannot create the inner NLopt optimizer");
        }
        // The inner line searches fail when asked for more than the rounding errors allow,
        // and AUGLAG stops at the first inner failure.
        nlopt_set_xtol_rel(local, 1e-6);
        nlopt_set_ftol_rel(local, 1e-9);
        // Without a limit the first inner problem, with a small penalty, can take all the time.
        nlopt_set_maxeval(local, inner == NLOPT_LN_SBPLX ? 200 * static_cast<int>(n) : 1000);
        nlopt_set_local_optimizer(opt, local); // makes a copy
        nlopt_destroy(local);
    }
    return opt;
}
