#ifndef SOF_PROBLEM
#define SOF_PROBLEM

#include <Eigen/Dense>
#include <string>

#include "OptimizationAlgorithm.hpp"
#include "SpectralMeasure.hpp"


#ifdef __cplusplus
extern "C" {
#endif
struct SOF_Problem
{
    Eigen::MatrixXd A;
    Eigen::MatrixXd B;
    Eigen::MatrixXd C;
    Eigen::MatrixXd Q;
    Eigen::MatrixXd R;
    Eigen::VectorXd X0;
    Eigen::Matrix<bool, Eigen::Dynamic, Eigen::Dynamic> ConstraintGain;
    Eigen::MatrixXd ConstraintGainValues;
    // Optional initial full-state gain (Nu x Nx). An empty matrix selects LQR.
    Eigen::MatrixXd Kx0;
    bool use_P_precond = true;
    double rho_alpha = 1e-6;
    double beta = 0.0; // Accuracy of the soft spectral abscissa, 0 = default of the measure
    double r = 1e-5; //Softplus cost
    double c = 500; //Softplus cost
    SpectralMeasure spectral_measure = SpectralMeasure::EnergyTrace;
    OptimizationAlgorithm algorithm = OptimizationAlgorithm::StructuredSqp;
    double max_time = 0.0; // Seconds, 0 = no limit
    // Optimize the free entries of Ky instead of the whole Kx: fewer variables and no equality
    // constraint. The start is the projection of the initial gain (LQR or Kx0) on the
    // output-feedback gains. It can be unstable: the shifted cost is still defined there.
    bool output_gain_variables = false;
};

struct SOF_Result
{
    Eigen::MatrixXd Kx;
    Eigen::MatrixXd Ky;
    double init_cost;
    double optim_cost;
    std::string result;
};


#ifdef __cplusplus
}
#endif

#endif
