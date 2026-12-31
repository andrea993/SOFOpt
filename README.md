# SOFOpt

[![Build](https://github.com/andrea993/SOFOpt/actions/workflows/build.yml/badge.svg?branch=main)](https://github.com/andrea993/SOFOpt/actions/workflows/build.yml)

SOFOpt is a C++17 library for structured static output feedback of continuous-time linear systems. For the plant

```text
dx/dt = A x + B u,   y = C x,   u = -Ky y
```

it computes the gain `Ky` that minimizes the quadratic cost

```text
J = integral of (x' Q x + u' R u) dt,   x(0) = X0,
```

with prescribed values for any entry of `Ky` and an upper bound on the spectral abscissa of the closed loop.

The method:

- starts from the full-state LQR gain, which exists also when no stabilizing `Ky` is known;
- optimizes the full-state gain `Kx` under the affine constraints that make it an output feedback, `Kx = Ky C`;
- replaces the spectral abscissa with a smooth upper bound, the energy trace, and shifts the closed loop so that the
  cost is defined also for unstable gains;
- uses the Riccati solution as a preconditioner;
- solves the problem with an SQP iteration that exploits the affine constraints.

The problem is not convex: the result is a local solution, and it must be checked as described below.

## Interfaces

| Language | Repository |
| --- | --- |
| MATLAB and GNU Octave | [SOFOpt_MATLAB](https://github.com/andrea993/SOFOpt_MATLAB) |
| Python | [SOFOpt_Python](https://github.com/andrea993/SOFOpt_Python) |
| Julia | [SOFOpt_Julia](https://github.com/andrea993/SOFOpt_Julia) |
| C++, C, and executable | this repository, see [Use](#use) and [Other interfaces](#other-interfaces) |

All of them call this library and include the examples below.

## Examples

The SOFOpt gain uses only the outputs `y`. The LQR gain, taken as reference, uses the full state, so its cost is a lower bound.

| Example | States, inputs, outputs | Free entries of `Ky` | LQR cost | SOFOpt cost | Increase | Spectral abscissa | Bound |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AC1: aircraft, from [COMPleib](http://www.compleib.de) | 5, 3, 3 | 9 | 13.4735 | 14.3283 | 6.34 % | -0.2811 | -0.2810 |
| AC10: aeroelastic aircraft model, from COMPleib | 55, 2, 2 | 4 | 11856.9 | 2571321 | 21586 % | -0.02096 | -0.01735 |
| TG-like: inspired by a turbine generator | 10, 2, 2 | 4 | 6.7670 | 10.5829 | 56.4 % | -0.05496 | -0.03124 |
| Leader-follower: eight agents with local measurements | 24, 8, 24 | 24 of 192 | 6133291 | 6188934 | 0.91 % | -0.02006 | -0.003162 |
| Room temperature: ten rooms, three heaters | 10, 3, 4 | 12 | 14.2695 | 14.2706 | 0.008 % | -0.05316 | -0.05239 |
| Spring-damper chain: 25 masses, five forces | 50, 5, 10 | 50 | 6.5927 | 6.8113 | 3.32 % | -0.04097 | -0.04068 |

Each row is one call from the LQR gain, with the options set in the example. On a laptop the chain takes about ten seconds, each of
the others less than one. On the chain the solver stops because of rounding errors, and the cost changes by a few percent with the
compiler and the numerical libraries. On AC10 the increase is large because only four gain entries control 55 states.

The figures show the free responses from `X0` with the two gains.

| AC1 | TG-like |
| :---: | :---: |
| ![States of AC1 with the LQR and SOFOpt gains](docs/images/AC1.png) | ![States of the TG-like model with the LQR and SOFOpt gains](docs/images/TG_like.png) |
| **Room temperature** | **Spring-damper chain** |
| ![Temperatures of the ten rooms with the LQR and SOFOpt gains](docs/images/RoomTemperature.png) | ![Positions of the 25 masses with the LQR and SOFOpt gains](docs/images/SpringDampers.png) |

## Build

Requirements: CMake 3.21, a C++17 compiler, Eigen 3.4 or later, LAPACK, and NLopt.

```sh
cmake --preset SOFOpt-Linux
cmake --build out/build/SOFOpt-Linux
ctest --test-dir out/build/SOFOpt-Linux
```

On Windows use the preset `SOFOpt-MSVC`, with Ninja and [vcpkg](https://vcpkg.io), which reads the dependencies from
`vcpkg.json`; `VCPKG_ROOT` must be set.

The build produces the shared library `lib/SOFOpt_Lib` and the executable `bin/solver_exec`. The target `package` collects them in a
ZIP file.

GitHub Actions builds, tests, and packages the library on Ubuntu 24.04 and Windows. The ZIP files are at the bottom of the page of each
[run](https://github.com/andrea993/SOFOpt/actions/workflows/build.yml) for 90 days, and downloading them requires a GitHub account. The Windows
package contains the libraries it needs; the Linux package uses those of the system (`libnlopt0` and `liblapack3` on Ubuntu).

## Use

```cpp
#include <iostream>
#include "SOFOpt_Core.hpp"

int main()
{
    SOF_Problem problem;
    problem.A = (Eigen::MatrixXd(4, 4) << -1, 0, 1, 0,  0, -1, 0, -1,  -1, 0, -1, -1,  0, 1, -1, -1).finished();
    problem.B = (Eigen::MatrixXd(4, 2) << 0, 0,  0, 0,  1, 0,  0, 1).finished();
    problem.C = (Eigen::MatrixXd(2, 4) << 1, 1, 0, 0,  0, 1, 0, 0).finished();
    problem.Q = Eigen::MatrixXd::Identity(4, 4);
    problem.R = Eigen::MatrixXd::Identity(2, 2);
    problem.X0 = Eigen::VectorXd::Ones(4);

    // true: the entry of Ky is fixed to the given value. Here Ky is diagonal.
    problem.ConstraintGain.resize(2, 2);
    problem.ConstraintGain << false, true,  true, false;
    problem.ConstraintGainValues = Eigen::MatrixXd::Zero(2, 2);

    const SOF_Result result = SolveOutputFeedback(problem);
    std::cout << result.Ky << "\ncost " << result.optim_cost << ", LQR cost " << result.init_cost << ", " << result.result << '\n';
}
```

Options of `SOF_Problem`:

| Field | Default | Meaning |
| --- | --- | --- |
| `rho_alpha` | `1e-6` | The spectral abscissa must not exceed `rho_alpha` times that of the LQR closed loop. |
| `Kx0` | empty | Starting full-state gain, also unstable. Empty selects the LQR gain, which is recommended. |
| `use_P_precond` | `true` | Riccati preconditioning. |
| `spectral_measure` | `EnergyTrace` | Smooth bound of the spectral abscissa: `EnergyTrace` or `LogSumExp`; `EnergyNorm` is only for comparison. See `src/SpectralMeasure.hpp`. |
| `beta` | `0` | Accuracy of the smooth bound. `0` selects `1e4` for `EnergyTrace` and `100` for `LogSumExp`. Do not reuse a value tuned for the other measure. |
| `r`, `c` | `1e-5`, `500` | Offset and sharpness of the shift that keeps the cost defined for unstable gains. |
| `algorithm` | `StructuredSqp` | Other algorithms, from NLopt or a projected gradient, are available for comparison: see `src/OptimizationAlgorithm.hpp`. |
| `max_time` | `0` | Time limit in seconds, `0` for none. |
| `output_gain_variables` | `false` | Optimizes the free entries of `Ky` from the projected LQR gain. Fewer variables, but less reliable from the LQR gain. |

The returned costs are those of the original problem, without the shift. Invalid inputs throw `std::invalid_argument`.

**Check the result**: compute the eigenvalues of `A - B Ky C`, the cost, and the fixed entries of `Ky`. A run can stop before
convergence, and `result.result` alone does not tell whether the gain is acceptable.

## Other interfaces

**C**: `SOFOpt_Solve_C` in `src/SOFOpt_LibItf.h`, exported by the shared library.

**Executable**: `solver_exec` reads one binary request from the standard input and writes one response to the standard
output. The layout, in native byte order and with matrices stored by columns, is the following.

```text
Request                                             Response
uint32  0x3442464f                                  uint32  0x3142464f
int32   rows and columns of A, B, C, Q, R           int32   status: 0 success, 1 failure
int32   size of X0                                  int32   rows and columns of Kx, Ky (0 on failure)
int32   rows and columns of ConstraintGain          double  init_cost, optim_cost
int32   rows and columns of Kx0 (0 for LQR)         int32   length of the message
uint8   use_P_precond                               char    message[]
double  rho_alpha, beta, r, c                       double  Kx[], Ky[] (on success)
int32   spectral_measure: 0 LogSumExp, 1 energy trace
double  A[], B[], C[], Q[], R[], X0[]
uint8   ConstraintGain[]
double  ConstraintGainValues[]
double  Kx0[] (if present)
```

The other options are read from the environment: `SOFOPT_ALGORITHM`, `SOFOPT_MAX_TIME`, `SOFOPT_OUTPUT_GAIN_VARIABLES`,
and `SOFOPT_SPECTRAL_MEASURE`, which replaces the measure of the request.

The C function and the request are not compatible with those of version 0.1.0.

## License

[Mozilla Public License 2.0](LICENSE.md).
