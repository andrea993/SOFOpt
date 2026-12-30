#pragma once

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>
#include <Eigen/SVD>

#include <cmath>
#include <stdexcept>
#include <utility>

#include "SpectralMeasure.hpp"

using namespace Eigen;

class ControlAlgebra
{
public:
    struct StateSpace
    {
        MatrixXd A;
        MatrixXd B;
        MatrixXd C;
    };

    struct SoftPlus_Pars
    {
        double eta;
        double eps;
    };

    // A = U T U^T with T quasi upper triangular and eigenvalues wr + i wi.
    struct SchurForm
    {
        MatrixXd T;
        MatrixXd U;
        VectorXd wr;
        VectorXd wi;
    };
    static SchurForm RealSchur(const MatrixXd &A);

    // V with A V = V D, D block diagonal: one column for a real eigenvalue, the real
    // and imaginary parts of the eigenvector for a complex pair. Unit norm columns,
    // expressed in the Schur basis.
    static MatrixXd SchurRealEigenvectors(const SchurForm &A);

    // Solve A X + X A^T + Q = 0.
    static MatrixXd Slyap(const MatrixXd &A, const MatrixXd &Q) { return Slyap(RealSchur(A), 0.0, Q, false); }

    // Solve F X + X F^T + Q = 0, or F^T X + X F + Q = 0 when transposed, with
    // F = A - shift I and A given by its Schur form.
    static MatrixXd Slyap(const SchurForm &A, double shift, const MatrixXd &Q, bool transposed);

    // LQR gain and stabilizing solution of the Riccati equation.
    static std::pair<MatrixXd, MatrixXd> K_LQRc(const MatrixXd &A, const MatrixXd &B, const MatrixXd &Q, const MatrixXd &R);

    static double SpectralAbscissa(const MatrixXd &A);

    // LogSumExp of the real parts of the eigenvalues, and its gradient.
    static double SoftSpectralAbscissa(const MatrixXd &A, double beta);
    static std::pair<double, MatrixXd> SoftSpectralAbscissaGradient(const MatrixXd &A, double beta);

    // Orthonormal basis of the null space.
    static MatrixXd Ker(const MatrixXd &X, double tol = 1e-6);

    static StateSpace StateTransform(const StateSpace &ss, const MatrixXd &T)
    {
        return StateSpace{T * ss.A * T.inverse(), T * ss.B, ss.C * T.inverse()};
    }

    // Quadratic cost of u = -Kx x from the initial state X0.
    static double LQR_CostEval(const MatrixXd &Kx, const StateSpace &ss, const MatrixXd &Q, const MatrixXd &R, const VectorXd &X0);

    // Cost with the closed loop shifted by the softplus of the measure; gradient can be null.
    static double LQR_SoftCostEval(
        const MatrixXd &Kx, const StateSpace &ss, const MatrixXd &Q, const MatrixXd &R, const VectorXd &X0,
        const SoftPlus_Pars &sp, double beta, SpectralMeasure measure, MatrixXd *gradient);

    // Same cost, with the closed-loop Schur form, the measure alpha and, when the
    // gradient is requested, its gradient G_alpha already available.
    static double LQR_SoftCostEval(
        const MatrixXd &Kx, const StateSpace &ss, const MatrixXd &Q, const MatrixXd &R, const VectorXd &X0,
        const SoftPlus_Pars &sp, const SchurForm &closed_loop, double alpha, const MatrixXd *G_alpha, MatrixXd *gradient);

    // Softplus parameters scaled with the spectral abscissa of the LQR closed loop A.
    static SoftPlus_Pars SoftPlusParsFromPoles(const MatrixXd &A, double r, double c);

    // Softplus and its derivative.
    static std::pair<double, double> SoftPlus(double x, const SoftPlus_Pars &sp);
};

// Energy-trace measure of A = U T U^T, see SpectralMeasure.hpp. The Schur form can be
// shared with the Lyapunov equations of the cost.
std::pair<double, MatrixXd> EnergyTraceFromSchur(const ControlAlgebra::SchurForm &schur, const MatrixXd &A, double beta, bool eval_gradient);
