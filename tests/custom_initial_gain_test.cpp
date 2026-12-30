#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>

#include "SOFOpt_Core.hpp"
#include "SOFOpt_ExecProtocol.hpp"
#include "SOFOpt_LibItf.h"

namespace
{
SOF_Problem MakeScalarProblem()
{
    SOF_Problem problem;
    problem.A = Eigen::MatrixXd::Constant(1, 1, 1.0);
    problem.B = Eigen::MatrixXd::Constant(1, 1, 1.0);
    problem.C = Eigen::MatrixXd::Constant(1, 1, 1.0);
    problem.Q = Eigen::MatrixXd::Constant(1, 1, 1.0);
    problem.R = Eigen::MatrixXd::Constant(1, 1, 1.0);
    problem.X0 = Eigen::VectorXd::Constant(1, 1.0);
    problem.ConstraintGain =
        Eigen::Matrix<bool, Eigen::Dynamic, Eigen::Dynamic>::Constant(1, 1, false);
    problem.ConstraintGainValues = Eigen::MatrixXd::Zero(1, 1);
    problem.use_P_precond = false;
    return problem;
}

void Require(bool condition, const std::string& message)
{
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template <typename T>
void WriteScalar(std::ostream& output, const T& value)
{
    output.write(reinterpret_cast<const char*>(&value), sizeof(value));
}

void TestCppApi()
{
    auto problem = MakeScalarProblem();
    const auto default_result = SolveOutputFeedback(problem);
    Require(std::abs(default_result.init_cost - (1.0 + std::sqrt(2.0))) < 1e-9,
            "Empty Kx0 no longer selects the LQR initialization");

    // Kx0 = 0 leaves A - B*Kx0 = 1 unstable; it must still be accepted.
    problem.Kx0 = Eigen::MatrixXd::Zero(1, 1);

    const auto result = SolveOutputFeedback(problem);
    Require(std::abs(result.init_cost - default_result.init_cost) < 1e-9,
            "Kx0 unexpectedly changed the LQR reference cost");

    problem.use_P_precond = true;
    const auto preconditioned_result = SolveOutputFeedback(problem);
    Require(std::abs(preconditioned_result.init_cost - default_result.init_cost) < 1e-9,
            "Custom Kx0 preconditioning changed the LQR reference cost");

    problem.Kx0 = Eigen::MatrixXd::Zero(2, 1);
    try {
        (void)SolveOutputFeedback(problem);
        throw std::runtime_error("Invalid Kx0 dimensions were accepted");
    } catch (const std::invalid_argument&) {
    }

    problem.Kx0 = Eigen::MatrixXd::Constant(
        1, 1, std::numeric_limits<double>::quiet_NaN());
    try {
        (void)SolveOutputFeedback(problem);
        throw std::runtime_error("A non-finite Kx0 was accepted");
    } catch (const std::invalid_argument&) {
    }
}

void TestCAbi()
{
    const double a = 1.0;
    const double b = 1.0;
    const double c_matrix = 1.0;
    const double q = 1.0;
    const double r_matrix = 1.0;
    const double x0 = 1.0;
    const double kx0 = 0.0;
    const bool constraint_gain = false;
    const double constraint_value = 0.0;

    OptimOutput_C result = Optim_KxOut_WithKx0_C(
        &a, 1, 1, &b, 1, 1, &c_matrix, 1, 1,
        &q, 1, 1, &r_matrix, 1, 1, &x0, 1,
        &kx0, 1, 1, &constraint_gain, 1, 1, &constraint_value, 1, 1,
        false, 1e-6, 100.0, 1e-5, 500.0);

    Require(result.Kx != nullptr && result.Ky != nullptr,
            std::string("The C ABI returned an error: ") + result.result);
    Require(std::abs(result.init_cost - (1.0 + std::sqrt(2.0))) < 1e-9,
            "The C ABI changed the LQR reference cost");
    std::free(result.Kx);
    std::free(result.Ky);

    for (const char* measure : {"energytrace", "logsumexp", "unknown"}) {
        const auto selected = Optim_KxOut_WithMeasure_C(
            &a, 1, 1, &b, 1, 1, &c_matrix, 1, 1,
            &q, 1, 1, &r_matrix, 1, 1, &x0, 1,
            &kx0, 1, 1, &constraint_gain, 1, 1, &constraint_value, 1, 1,
            false, 1e-6, 0.0, 1e-5, 500.0, measure);
        Require((selected.Kx != nullptr) == (std::string(measure) != "unknown"),
                std::string("Unexpected C ABI result for ") + measure + ": " + selected.result);
        std::free(selected.Kx);
        std::free(selected.Ky);
    }
}

std::string MakeScalarRequest(std::uint32_t magic, bool with_kx0, std::int32_t measure = SOFOpt_ExecProtocol::kMeasureEnergyTrace)
{
    std::ostringstream output(std::ios::binary);
    const std::int32_t one = 1;
    const std::int32_t kx0_size = with_kx0 ? 1 : 0;
    const std::uint8_t no_precond = 0;
    const double rho_alpha = 1e-6;
    const double beta = 100.0;
    const double softplus_r = 1e-5;
    const double softplus_c = 500.0;
    const double matrices[] = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
    const std::uint8_t constraint = 1;
    const double constraint_value = 0.25;
    const double kx0 = 0.5;

    WriteScalar(output, magic);
    for (int i = 0; i < 13; ++i) {
        WriteScalar(output, one);
    }
    WriteScalar(output, kx0_size);
    WriteScalar(output, kx0_size);
    WriteScalar(output, no_precond);
    WriteScalar(output, rho_alpha);
    WriteScalar(output, beta);
    WriteScalar(output, softplus_r);
    WriteScalar(output, softplus_c);
    WriteScalar(output, measure);
    output.write(reinterpret_cast<const char*>(matrices), sizeof(matrices));
    WriteScalar(output, constraint);
    WriteScalar(output, constraint_value);
    if (with_kx0) {
        WriteScalar(output, kx0);
    }
    return output.str();
}

void TestBinaryProtocol()
{
    using namespace SOFOpt_ExecProtocol;

    std::istringstream with_kx0(MakeScalarRequest(kRequestMagic, true), std::ios::binary);
    const auto custom = ReadProblem(with_kx0);
    Require(custom.Kx0.size() == 1 && custom.Kx0(0, 0) == 0.5,
            "The executable protocol did not deserialize Kx0");
    Require(custom.ConstraintGain(0, 0) && custom.ConstraintGainValues(0, 0) == 0.25,
            "The executable protocol did not deserialize the gain constraints");

    std::istringstream without_kx0(MakeScalarRequest(kRequestMagic, false), std::ios::binary);
    Require(ReadProblem(without_kx0).Kx0.size() == 0,
            "A request without Kx0 must select the LQR initialization");

    Require(custom.spectral_measure == SpectralMeasure::EnergyTrace, "The protocol did not read the energy trace");
    std::istringstream logsumexp(MakeScalarRequest(kRequestMagic, false, kMeasureLogSumExp), std::ios::binary);
    Require(ReadProblem(logsumexp).spectral_measure == SpectralMeasure::LogSumExp, "The protocol did not read LogSumExp");
    std::istringstream unknown(MakeScalarRequest(kRequestMagic, false, 7), std::ios::binary);
    bool unknown_rejected = false;
    try {
        (void)ReadProblem(unknown);
    } catch (const std::runtime_error&) {
        unknown_rejected = true;
    }
    Require(unknown_rejected, "An unknown spectral measure was accepted");

    for (const auto magic : {kLegacyRequestMagicV1, kLegacyRequestMagicV2, kLegacyRequestMagicV3, 0U}) {
        std::istringstream old_request(MakeScalarRequest(magic, false), std::ios::binary);
        bool rejected = false;
        try {
            (void)ReadProblem(old_request);
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        Require(rejected, "A request with an incompatible header was accepted");
    }
}
} // namespace

int main()
{
    try {
        TestCppApi();
        TestCAbi();
        TestBinaryProtocol();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
