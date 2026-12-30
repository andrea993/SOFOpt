#pragma once

#include "SOF_Problem.h"

// Builds the constrained problem and runs the selected algorithm. The input is not
// validated: use SolveOutputFeedback of SOFOpt_Core.hpp.
SOF_Result Optim_KxOut(const SOF_Problem &problem);
