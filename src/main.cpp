#include <cstdlib>
#include <exception>
#include <iostream>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

#include "SOFOpt_Core.hpp"
#include "SOFOpt_ExecProtocol.hpp"

int main()
{
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif

    SOFOpt_ExecProtocol::SolverResponse response;

    try {
        auto problem = SOFOpt_ExecProtocol::ReadProblem(std::cin);
        // Experimental: replace the spectral measure of the request, or select the algorithm and the time limit.
        if (const char* measure = std::getenv("SOFOPT_SPECTRAL_MEASURE"))
            problem.spectral_measure = SpectralMeasureFromName(measure);
        if (const char* algorithm = std::getenv("SOFOPT_ALGORITHM"))
            problem.algorithm = OptimizationAlgorithmFromName(algorithm);
        if (const char* max_time = std::getenv("SOFOPT_MAX_TIME"))
            problem.max_time = std::atof(max_time);
        if (const char* output_gain = std::getenv("SOFOPT_OUTPUT_GAIN_VARIABLES"))
            problem.output_gain_variables = std::atoi(output_gain) != 0;
        response.status = SOFOpt_ExecProtocol::kSuccess;
        response.result = SolveOutputFeedback(problem);
        response.message = response.result.result;
    } catch (const std::exception& error) {
        response.status = SOFOpt_ExecProtocol::kFailure;
        response.message = error.what();
    } catch (...) {
        response.status = SOFOpt_ExecProtocol::kFailure;
        response.message = "Unknown non-standard exception";
    }

    try {
        SOFOpt_ExecProtocol::WriteResponse(std::cout, response);
        std::cout.flush();
    } catch (...) {
        return 2;
    }

    return response.status == SOFOpt_ExecProtocol::kSuccess ? 0 : 1;
}
