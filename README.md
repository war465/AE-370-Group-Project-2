# AE 370 Group Project 2: Water Hammer in a LOX Feed Line

This repository contains the code for our AE 370 Group Project 2. We solve the one-dimensional water hammer initial boundary value problem with nonlinear wall friction for a liquid oxygen (LOX) propellant feed line:

$$p_t + \rho a^2 V_x = 0,\qquad V_t + \frac{1}{\rho}p_x + cV|V| = 0,\qquad c = \frac{f}{2D},\quad 0 < x < L,$$

with a constant-pressure tank at $x = 0$ and a closing valve at $x = L$. The method uses Strang splitting: an exact friction half-step, a Lax–Wendroff step for the characteristic variables $w^\pm = p \pm \rho a V$, and another exact friction half-step. We wrote the time marching ourselves, using only NumPy, without any outside time integrator.

## Files

The code that implements the numerical method is kept separate from the code that runs tests and produces results.

| File | What it does |
|---|---|
| `water_hammer.py` | The numerical method: problem parameters (`Params`), valve closure schedules, and the time-marching function `march`. The last section has helpers used by the notebook: the exact frictionless solution used as a reference, the peak pressure rise, and the oscillation amplitudes. |
| `water_hammer_studies.ipynb` | All tests and results, in four parts: (1) verification tests and separate spatial and temporal convergence, (2) choosing the grid spacing and time step, (3) results for Q1, peak pressure vs. closure time and friction, (4) results for Q2, damping by friction. |

## How to run

1. Install the packages: `pip install numpy matplotlib jupyter`
2. Put both files in the same folder and open the notebook from that folder, so that `water_hammer.py` can be imported.
3. Run the setup cell first. After that, the four parts are independent and can be run in any order.

The whole notebook takes under a minute on a laptop.

## Units and parameters

The solver works in SI units, with pressures in Pa, and reports pressures in MPa. The baseline line is $L = 20$ m, $D = 0.1$ m, $f = 0.02$, $a = 1000$ m/s, $\rho = 1140$ kg/m³, and $V_0 = 5$ m/s, which gives a Joukowsky pressure rise of $\rho a V_0 \approx 5.7$ MPa. All defaults are set in `Params` in `water_hammer.py`.

## Team

Dominik Kozbiel, Fred (Jinshang) Li, Jennifer Ren, Warren [last name]
