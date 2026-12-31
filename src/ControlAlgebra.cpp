#include "ControlAlgebra.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

extern "C" {
void dgees_(const char* jobvs,
            const char* sort,
            int (*select)(double*, double*),
            const int* n,
            double* a,
            const int* lda,
            int* sdim,
            double* wr,
            double* wi,
            double* vs,
            const int* ldvs,
            double* work,
            const int* lwork,
            int* bwork,
            int* info);

void dtrsyl_(const char* trana,
             const char* tranb,
             const int* isgn,
             const int* m,
             const int* n,
             const double* a,
             const int* lda,
             const double* b,
             const int* ldb,
             double* c,
             const int* ldc,
             double* scale,
             int* info);

void dtrevc_(const char* side,
             const char* howmny,
             int* select,
             const int* n,
             const double* t,
             const int* ldt,
             double* vl,
             const int* ldvl,
             double* vr,
             const int* ldvr,
             const int* mm,
             int* m,
             double* work,
             int* info);
}

namespace
{
int SelectStableEigenvalue(double* wr, double*)
{
    return *wr < 0.0;
}

ControlAlgebra::SchurForm LapackRealSchur(const MatrixXd& A, const bool sort_stable, int* selected_count = nullptr)
{
    const int n = static_cast<int>(A.rows());
    if (A.cols() != n) {
        throw std::invalid_argument("LapackRealSchur requires a square matrix");
    }
    if (!A.allFinite()) {
        throw std::runtime_error("LapackRealSchur received a matrix with non-finite entries");
    }

    MatrixXd schur_input = A;
    MatrixXd schur_vectors(n, n);
    VectorXd wr(n);
    VectorXd wi(n);
    int sdim = 0;
    int info = 0;
    int lwork = -1;
    double work_query = 0.0;
    std::vector<int> bwork(std::max(1, n));

    const char jobvs = 'V';
    const char sort = sort_stable ? 'S' : 'N';
    auto select = sort_stable ? SelectStableEigenvalue : nullptr;

    dgees_(&jobvs,
           &sort,
           select,
           &n,
           schur_input.data(),
           &n,
           &sdim,
           wr.data(),
           wi.data(),
           schur_vectors.data(),
           &n,
           &work_query,
           &lwork,
           bwork.data(),
           &info);
    if (info != 0) {
        throw std::runtime_error("LAPACK dgees workspace query failed, info=" + std::to_string(info));
    }

    lwork = std::max(1, static_cast<int>(work_query));
    std::vector<double> work(static_cast<std::size_t>(lwork));

    dgees_(&jobvs,
           &sort,
           select,
           &n,
           schur_input.data(),
           &n,
           &sdim,
           wr.data(),
           wi.data(),
           schur_vectors.data(),
           &n,
           work.data(),
           &lwork,
           bwork.data(),
           &info);
    if (info != 0) {
        throw std::runtime_error(
            "LAPACK dgees failed to compute Schur decomposition, sort="
            + std::string(1, sort)
            + ", info="
            + std::to_string(info)
            + ", max_abs="
            + std::to_string(A.cwiseAbs().maxCoeff())
            + ", fro_norm="
            + std::to_string(A.norm()));
    }

    if (selected_count != nullptr) {
        *selected_count = sdim;
    }

    return {std::move(schur_input), std::move(schur_vectors), std::move(wr), std::move(wi)};
}

std::pair<MatrixXcd, MatrixXcd> SchurLeftRightEigenvectors(const ControlAlgebra::SchurForm& schur)
{
    const int n = static_cast<int>(schur.T.rows());
    MatrixXd vl(n, n);
    MatrixXd vr(n, n);
    std::vector<int> select(std::max(1, n), 0);
    std::vector<double> work(static_cast<std::size_t>(3 * std::max(1, n)));
    int m = 0;
    int info = 0;
    const int mm = n;
    const char side = 'B';
    const char howmny = 'A';

    dtrevc_(&side,
            &howmny,
            select.data(),
            &n,
            schur.T.data(),
            &n,
            vl.data(),
            &n,
            vr.data(),
            &n,
            &mm,
            &m,
            work.data(),
            &info);
    if (info != 0) {
        throw std::runtime_error("LAPACK dtrevc failed to compute Schur eigenvectors, info=" + std::to_string(info));
    }

    MatrixXcd left(n, n);
    MatrixXcd right(n, n);
    const MatrixXd& U = schur.U;
    for (int i = 0; i < n; ++i) {
        if (schur.wi(i) == 0.0) {
            left.col(i) = (U * vl.col(i)).cast<std::complex<double>>();
            right.col(i) = (U * vr.col(i)).cast<std::complex<double>>();
            continue;
        }

        if (schur.wi(i) > 0.0) {
            left.col(i) = (U * vl.col(i)).cast<std::complex<double>>()
                        + std::complex<double>(0.0, 1.0) * (U * vl.col(i + 1)).cast<std::complex<double>>();
            right.col(i) = (U * vr.col(i)).cast<std::complex<double>>()
                         + std::complex<double>(0.0, 1.0) * (U * vr.col(i + 1)).cast<std::complex<double>>();
        } else {
            left.col(i) = left.col(i - 1).conjugate();
            right.col(i) = right.col(i - 1).conjugate();
        }
    }

    return {left, right};
}

MatrixXd EigenvalueRealPartGradient(const VectorXcd& left, const VectorXcd& right)
{
    const std::complex<double> denom = left.dot(right);
    if (std::abs(denom) == 0.0) {
        throw std::runtime_error("Cannot normalize Schur eigenvectors for spectral gradient");
    }

    return (left.conjugate() * right.transpose() / denom).real();
}

// Stabilizing solution X of A^T X + X A + X B X - C = 0, from the stable subspace of [A B; C -A^T].
MatrixXd SolveRiccati(const MatrixXd &A, const MatrixXd &B, const MatrixXd &C)
{
    const int n = static_cast<int>(A.rows());
    if (A.cols() != n || B.rows() != n || B.cols() != n || C.rows() != n || C.cols() != n) {
        throw std::invalid_argument("Riccati requires square A, B, C with matching dimensions");
    }

    MatrixXd H(A.rows() + C.rows(), A.cols() + B.cols());
    H << A, B,
         C, -A.transpose();

    int selected_count = 0;
    MatrixXd U;
    try {
        U = LapackRealSchur(H, true, &selected_count).U;
    } catch (const std::exception& error) {
        throw std::runtime_error(std::string("Riccati Schur failed: ") + error.what());
    }
    if (selected_count != n) {
        throw std::runtime_error("Riccati Schur decomposition did not isolate the stable invariant subspace");
    }

    auto U_11 = U(seq(0, n - 1), seq(0, n - 1)).eval();
    auto U_21 = U(seq(n, 2 * n - 1), seq(0, n - 1)).eval();

    MatrixXd S = U_11.transpose().colPivHouseholderQr().solve(U_21.transpose()).transpose();
    return 0.5 * (S + S.transpose());
}
} // namespace

ControlAlgebra::SchurForm ControlAlgebra::RealSchur(const MatrixXd &A)
{
    return LapackRealSchur(A, false);
}

MatrixXd ControlAlgebra::Slyap(const SchurForm &A, const double shift, const MatrixXd &Q, const bool transposed)
{
    const int n = static_cast<int>(A.T.rows());
    if (Q.rows() != n || Q.cols() != n) {
        throw std::invalid_argument("Slyap requires square A and matching square Q");
    }
    MatrixXd T = A.T;
    T.diagonal().array() -= shift;
    MatrixXd Y = -A.U.transpose() * Q * A.U;

    const char trana = transposed ? 'T' : 'N';
    const char tranb = transposed ? 'N' : 'T';
    const int isgn = 1;
    double scale = 1.0;
    int info = 0;
    dtrsyl_(&trana, &tranb, &isgn, &n, &n, T.data(), &n, T.data(), &n, Y.data(), &n, &scale, &info);
    if (info != 0 && info != 1) {
        throw std::runtime_error("LAPACK dtrsyl failed to solve Lyapunov equation");
    }
    return A.U * (Y / scale) * A.U.transpose();
}

MatrixXd ControlAlgebra::SchurRealEigenvectors(const SchurForm &A)
{
    const int n = static_cast<int>(A.T.rows());
    MatrixXd V = MatrixXd::Zero(n, n);
    std::vector<int> select(std::max(1, n), 0);
    std::vector<double> work(static_cast<std::size_t>(3 * std::max(1, n)));
    const char side = 'R';
    const char howmny = 'A';
    const int one = 1;
    double unused = 0.0;
    int m = 0;
    int info = 0;
    dtrevc_(&side, &howmny, select.data(), &n, A.T.data(), &n, &unused, &one, V.data(), &n, &n, &m, work.data(), &info);
    if (info != 0) {
        throw std::runtime_error("LAPACK dtrevc failed to compute Schur eigenvectors, info=" + std::to_string(info));
    }
    for (int i = 0; i < n; ++i) {
        const int size = A.wi(i) == 0.0 ? 1 : 2;
        V.middleCols(i, size) /= V.middleCols(i, size).norm();
        i += size - 1;
    }
    return V;
}

double ControlAlgebra::LQR_CostEval(const MatrixXd &Kx, const StateSpace &ss, const MatrixXd &Q, const MatrixXd &R, const VectorXd &X0)
{
    const MatrixXd Acl = ss.A - ss.B * Kx;
    const MatrixXd Qlyap = Q + Kx.transpose() * R * Kx;
    const MatrixXd P = Slyap(Acl.transpose(), Qlyap);
    return (X0.transpose() * P * X0)(0, 0);
}

double ControlAlgebra::LQR_SoftCostEval(
    const MatrixXd &Kx, const StateSpace &ss, const MatrixXd &Q, const MatrixXd &R, const VectorXd &X0,
    const SoftPlus_Pars &sp, const double beta, const SpectralMeasure measure, MatrixXd *gradient)
{
    const MatrixXd Acl_raw = ss.A - ss.B * Kx;
    const MatrixXd Qlyap = Q + Kx.transpose() * R * Kx;

    double alpha;
    MatrixXd G_alpha;
    if (gradient != nullptr)
        std::tie(alpha, G_alpha) = SmoothAbscissaGradient(Acl_raw, beta, measure);
    else
        alpha = SmoothAbscissaValue(Acl_raw, beta, measure);
    const auto [gamma, dgamma_dalpha] = SoftPlus(alpha, sp);

    const MatrixXd Acl = Acl_raw - gamma * MatrixXd::Identity(Acl_raw.rows(), Acl_raw.cols());
    const MatrixXd P = Slyap(Acl.transpose(), Qlyap);
    if (gradient != nullptr)
    {
        const MatrixXd S = Slyap(Acl, X0 * X0.transpose());
        const double dJ_dgamma = -2.0 * (P * S).trace();
        const MatrixXd dgamma_dK = -dgamma_dalpha * ss.B.transpose() * G_alpha;
        *gradient = 2.0 * (R * Kx * S - ss.B.transpose() * P * S);
        *gradient += dJ_dgamma * dgamma_dK;
    }
    return (X0.transpose() * P * X0)(0, 0);
}

double ControlAlgebra::LQR_SoftCostEval(
    const MatrixXd &Kx, const StateSpace &ss, const MatrixXd &Q, const MatrixXd &R, const VectorXd &X0,
    const SoftPlus_Pars &sp, const SchurForm &closed_loop, const double alpha, const MatrixXd *G_alpha, MatrixXd *gradient)
{
    const auto [gamma, dgamma_dalpha] = SoftPlus(alpha, sp);
    const MatrixXd RK = R * Kx;
    const MatrixXd P = Slyap(closed_loop, gamma, Q + Kx.transpose() * RK, true);
    if (gradient != nullptr)
    {
        const MatrixXd S = Slyap(closed_loop, gamma, X0 * X0.transpose(), false);
        const double dJ_dgamma = -2.0 * P.cwiseProduct(S).sum();
        *gradient = 2.0 * (RK - ss.B.transpose() * P) * S;
        *gradient -= (dJ_dgamma * dgamma_dalpha) * (ss.B.transpose() * *G_alpha);
    }
    return X0.dot(P * X0);
}

ControlAlgebra::SoftPlus_Pars ControlAlgebra::SoftPlusParsFromPoles(const MatrixXd &A, const double r, const double c)
{
    const double alpha = SpectralAbscissa(A);
    if (alpha >= 0)
        throw std::logic_error("Cannot evaluate soft plus parameters for unstable plant");
    return SoftPlus_Pars{-c / alpha, -r * alpha};
}

std::pair<double, double> ControlAlgebra::SoftPlus(const double x, const SoftPlus_Pars &sp)
{
    const double z = sp.eta * (x + sp.eps);
    const double value = z > 0.0 ? (z + std::log1p(std::exp(-z))) / sp.eta : std::log1p(std::exp(z)) / sp.eta;
    const double derivative = z >= 0.0 ? 1.0 / (1.0 + std::exp(-z)) : std::exp(z) / (1.0 + std::exp(z));
    return {value, derivative};
}

MatrixXd ControlAlgebra::Ker(const MatrixXd &X, const double tol)
{
    const Eigen::JacobiSVD<MatrixXd> svd(X, Eigen::ComputeFullV); // compiles with Eigen 3.4 and 5
    const auto rank = (svd.singularValues().array() > tol).count();
    return svd.matrixV().rightCols(X.cols() - rank);
}

double ControlAlgebra::SpectralAbscissa(const MatrixXd &A)
{
    return LapackRealSchur(A, false).wr.maxCoeff();
}

double ControlAlgebra::SoftSpectralAbscissa(const MatrixXd &A, const double beta)
{
    const VectorXd real_parts = LapackRealSchur(A, false).wr;
    const double largest = real_parts.maxCoeff();
    const VectorXd terms = (beta * (real_parts.array() - largest)).exp();
    return largest + std::log(terms.sum()) / beta;
}

std::pair<double, MatrixXd> ControlAlgebra::SoftSpectralAbscissaGradient(const MatrixXd &A, const double beta)
{
    const auto schur = LapackRealSchur(A, false);
    const double largest = schur.wr.maxCoeff();
    const VectorXd terms = (beta * (schur.wr.array() - largest)).exp();
    const double sum = terms.sum();
    const VectorXd weights = terms / sum;

    const auto [left, right] = SchurLeftRightEigenvectors(schur);
    MatrixXd gradient = MatrixXd::Zero(A.rows(), A.cols());
    for (int i = 0; i < A.rows(); ++i)
        gradient += weights(i) * EigenvalueRealPartGradient(left.col(i), right.col(i));
    return {largest + std::log(sum) / beta, gradient};
}

std::pair<MatrixXd, MatrixXd> ControlAlgebra::K_LQRc(const MatrixXd &A, const MatrixXd &B, const MatrixXd &Q, const MatrixXd &R)
{
    const MatrixXd R_inverse = R.inverse();
    const MatrixXd S = SolveRiccati(A, -B * R_inverse * B.transpose(), -Q);
    return {R_inverse * B.transpose() * S, S};
}
