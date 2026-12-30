#pragma once

#include <vector>
#include <map>
#include <iostream>
#include <memory>
#include <Eigen/Dense>
#include <Eigen/Eigenvalues>

#include "ControlAlgebra.hpp"
#include "SOFOpt_Core.hpp"
#include "SOF_Problem.h"

#include <nlopt.h>

class SOFOpt_SQP
{
public:
 
    struct OptData
    {
        ControlAlgebra::StateSpace ss;
        Eigen::MatrixXd Q;
        Eigen::MatrixXd R;
        Eigen::VectorXd X0;
        double reference_cost;
        Eigen::MatrixXd OutputNullSpace;
        Eigen::MatrixXd OutputUsefulSpace;
        std::map<std::pair<int, int>, double> constraintGainMap;
        std::vector<double> constant_NullGain_Gradient;
        std::vector<double> constant_ConstraintGain_Gradient;
        ControlAlgebra::SoftPlus_Pars sp_pars;
        double s_alpha_max;
        double beta = 100.0; // Softmax spectral absicssa
        SpectralMeasure spectral_measure = SpectralMeasure::LogSumExp;
        Eigen::MatrixXd P; // Last Lyapunov solution computed by the cost

        // Closed loop at the last gain evaluated with the energy trace: the cost and
        // the spectral constraint are evaluated at the same points.
        struct ClosedLoop
        {
            Eigen::VectorXd x;
            Eigen::MatrixXd A;
            ControlAlgebra::SchurForm schur;
            double alpha = 0.0;
            Eigen::MatrixXd gradient; // Empty until requested
        } closed_loop;

        // Affine equality constraints E^T x = e: null gains, then fixed Ky entries.
        Eigen::MatrixXd E;
        Eigen::VectorXd e;
    };

    static const OptData::ClosedLoop &ClosedLoopAt(OptData &data, const double *x, bool need_gradient);

    static SOF_Result Optim_KxOut(const SOF_Problem& problem);

    static double Fitness(unsigned n, const double *x, double *grad, void *data);

    static std::vector<double> Constant_NullGain_Gradient(const ControlAlgebra::StateSpace &ss, const Eigen::MatrixXd &OutputNullSpace);
    static std::vector<double> Constant_Constraint_Gradient(const ControlAlgebra::StateSpace &ss, const Eigen::MatrixXd &OutputUsefulSpace, const std::map<std::pair<int, int>, double> &constraintMap);

};
