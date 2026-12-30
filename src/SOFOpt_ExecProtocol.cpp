#include "SOFOpt_ExecProtocol.hpp"

#include <algorithm>
#include <cstdint>
#include <istream>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <vector>

namespace
{
template <typename T>
T ReadScalar(std::istream& input)
{
    T value{};
    input.read(reinterpret_cast<char*>(&value), sizeof(T));
    if (!input) {
        throw std::runtime_error("Unable to read solver input stream");
    }
    return value;
}

template <typename T>
void WriteScalar(std::ostream& output, const T& value)
{
    output.write(reinterpret_cast<const char*>(&value), sizeof(T));
    if (!output) {
        throw std::runtime_error("Unable to write solver output stream");
    }
}

Eigen::MatrixXd ReadDoubleMatrix(std::istream& input, std::int32_t rows, std::int32_t cols)
{
    if (rows <= 0 || cols <= 0) {
        throw std::runtime_error("Invalid matrix size in solver input");
    }

    Eigen::MatrixXd matrix(rows, cols);
    input.read(reinterpret_cast<char*>(matrix.data()), static_cast<std::streamsize>(matrix.size() * sizeof(double)));
    if (!input) {
        throw std::runtime_error("Unable to read matrix payload from solver input");
    }
    return matrix;
}

Eigen::VectorXd ReadDoubleVector(std::istream& input, std::int32_t size)
{
    if (size <= 0) {
        throw std::runtime_error("Invalid vector size in solver input");
    }

    Eigen::VectorXd vector(size);
    input.read(reinterpret_cast<char*>(vector.data()), static_cast<std::streamsize>(vector.size() * sizeof(double)));
    if (!input) {
        throw std::runtime_error("Unable to read vector payload from solver input");
    }
    return vector;
}

Eigen::Matrix<bool, Eigen::Dynamic, Eigen::Dynamic> ReadLogicalMatrix(
    std::istream& input,
    std::int32_t rows,
    std::int32_t cols)
{
    if (rows <= 0 || cols <= 0) {
        throw std::runtime_error("Invalid logical matrix size in solver input");
    }

    std::vector<std::uint8_t> raw(static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols));
    input.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
    if (!input) {
        throw std::runtime_error("Unable to read logical matrix payload from solver input");
    }

    Eigen::Matrix<bool, Eigen::Dynamic, Eigen::Dynamic> matrix(rows, cols);
    for (std::int32_t col = 0; col < cols; ++col) {
        for (std::int32_t row = 0; row < rows; ++row) {
            const std::size_t index = static_cast<std::size_t>(col) * static_cast<std::size_t>(rows) + static_cast<std::size_t>(row);
            matrix(row, col) = raw[index] != 0;
        }
    }
    return matrix;
}

void WriteDoubleMatrix(std::ostream& output, const Eigen::MatrixXd& matrix)
{
    if (matrix.size() == 0) {
        return;
    }

    output.write(
        reinterpret_cast<const char*>(matrix.data()),
        static_cast<std::streamsize>(matrix.size() * sizeof(double)));
    if (!output) {
        throw std::runtime_error("Unable to write matrix payload to solver output");
    }
}
}

namespace SOFOpt_ExecProtocol
{
SOF_Problem ReadProblem(std::istream& input)
{
    const auto magic = ReadScalar<std::uint32_t>(input);
    if (magic == kLegacyRequestMagicV1 || magic == kLegacyRequestMagicV2 ||
        magic == kLegacyRequestMagicV3) {
        // Older gateways write the whole request before reading the response:
        // consume it, so that they receive this error and not a broken pipe.
        input.ignore(std::numeric_limits<std::streamsize>::max());
        throw std::runtime_error(
            "Incompatible solver request version: the client and solver_exec "
            "come from different SOFOpt versions. Rebuild both from the same version");
    }
    if (magic != kRequestMagic) {
        throw std::runtime_error("Invalid solver request header");
    }

    const auto a_rows = ReadScalar<std::int32_t>(input);
    const auto a_cols = ReadScalar<std::int32_t>(input);
    const auto b_rows = ReadScalar<std::int32_t>(input);
    const auto b_cols = ReadScalar<std::int32_t>(input);
    const auto c_rows = ReadScalar<std::int32_t>(input);
    const auto c_cols = ReadScalar<std::int32_t>(input);
    const auto q_rows = ReadScalar<std::int32_t>(input);
    const auto q_cols = ReadScalar<std::int32_t>(input);
    const auto r_rows = ReadScalar<std::int32_t>(input);
    const auto r_cols = ReadScalar<std::int32_t>(input);
    const auto x0_size = ReadScalar<std::int32_t>(input);
    const auto constraint_gain_rows = ReadScalar<std::int32_t>(input);
    const auto constraint_gain_cols = ReadScalar<std::int32_t>(input);
    const auto kx0_rows = ReadScalar<std::int32_t>(input);
    const auto kx0_cols = ReadScalar<std::int32_t>(input);
    const auto use_p_precond = ReadScalar<std::uint8_t>(input);
    const auto rho_alpha = ReadScalar<double>(input);
    const auto beta = ReadScalar<double>(input);
    const auto r = ReadScalar<double>(input);
    const auto c = ReadScalar<double>(input);
    const auto spectral_measure = ReadScalar<std::int32_t>(input);

    SOF_Problem problem;
    problem.A = ReadDoubleMatrix(input, a_rows, a_cols);
    problem.B = ReadDoubleMatrix(input, b_rows, b_cols);
    problem.C = ReadDoubleMatrix(input, c_rows, c_cols);
    problem.Q = ReadDoubleMatrix(input, q_rows, q_cols);
    problem.R = ReadDoubleMatrix(input, r_rows, r_cols);
    problem.X0 = ReadDoubleVector(input, x0_size);
    problem.ConstraintGain = ReadLogicalMatrix(input, constraint_gain_rows, constraint_gain_cols);
    problem.ConstraintGainValues = ReadDoubleMatrix(input, constraint_gain_rows, constraint_gain_cols);
    if (kx0_rows != 0 || kx0_cols != 0) {
        problem.Kx0 = ReadDoubleMatrix(input, kx0_rows, kx0_cols);
    }
    problem.use_P_precond = use_p_precond != 0;
    problem.rho_alpha = rho_alpha;
    problem.beta = beta;
    problem.r = r;
    problem.c = c;
    switch (spectral_measure) {
    case kMeasureLogSumExp: problem.spectral_measure = SpectralMeasure::LogSumExp; break;
    case kMeasureEnergyTrace: problem.spectral_measure = SpectralMeasure::EnergyTrace; break;
    default: throw std::runtime_error("Unknown spectral measure in solver input");
    }
    return problem;
}

void WriteResponse(std::ostream& output, const SolverResponse& response)
{
    const auto& result = response.result;
    const std::int32_t kx_rows = response.status == kSuccess ? static_cast<std::int32_t>(result.Kx.rows()) : 0;
    const std::int32_t kx_cols = response.status == kSuccess ? static_cast<std::int32_t>(result.Kx.cols()) : 0;
    const std::int32_t ky_rows = response.status == kSuccess ? static_cast<std::int32_t>(result.Ky.rows()) : 0;
    const std::int32_t ky_cols = response.status == kSuccess ? static_cast<std::int32_t>(result.Ky.cols()) : 0;
    const std::string message = response.status == kSuccess
        ? result.result
        : (response.message.empty() ? result.result : response.message);
    const auto message_length = static_cast<std::int32_t>(std::min<std::size_t>(message.size(), 4096U));

    WriteScalar(output, kResponseMagic);
    WriteScalar(output, response.status);
    WriteScalar(output, kx_rows);
    WriteScalar(output, kx_cols);
    WriteScalar(output, ky_rows);
    WriteScalar(output, ky_cols);
    WriteScalar(output, result.init_cost);
    WriteScalar(output, result.optim_cost);
    WriteScalar(output, message_length);
    if (message_length > 0) {
        output.write(message.data(), message_length);
        if (!output) {
            throw std::runtime_error("Unable to write message payload to solver output");
        }
    }

    if (response.status == kSuccess) {
        WriteDoubleMatrix(output, result.Kx);
        WriteDoubleMatrix(output, result.Ky);
    }
}
}
