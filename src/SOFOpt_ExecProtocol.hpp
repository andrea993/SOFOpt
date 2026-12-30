#pragma once

#include <cstdint>
#include <iosfwd>
#include <string>

#include "SOFOpt_Core.hpp"

namespace SOFOpt_ExecProtocol
{
// Change kRequestMagic whenever the request layout or its meaning changes, so
// that a client and a solver from different versions fail instead of
// misinterpreting each other.
constexpr std::uint32_t kRequestMagic = 0x3442464fU;
constexpr std::uint32_t kResponseMagic = 0x3142464fU;
// Request headers of older versions, recognized only to reject them clearly.
constexpr std::uint32_t kLegacyRequestMagicV1 = 0x3142464fU;
constexpr std::uint32_t kLegacyRequestMagicV2 = 0x3242464fU;
constexpr std::uint32_t kLegacyRequestMagicV3 = 0x3342464fU;
// Values of the spectral_measure field.
constexpr std::int32_t kMeasureLogSumExp = 0;
constexpr std::int32_t kMeasureEnergyTrace = 1;
constexpr std::int32_t kSuccess = 0;
constexpr std::int32_t kFailure = 1;

struct SolverResponse
{
    std::int32_t status = kFailure;
    SOF_Result result;
    std::string message;
};

SOF_Problem ReadProblem(std::istream& input);
void WriteResponse(std::ostream& output, const SolverResponse& response);
}
