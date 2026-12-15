"""Water hammer solver for AE 370 Group Project 2.

This file contains only the numerical method: the problem parameters, the valve
closure schedules, and the time-marching function `march`, which advances the
IBVP with Strang splitting (exact friction half-step, Lax-Wendroff advection of
the characteristic variables w+ and w-, exact friction half-step).

The last section holds analysis helpers used by the notebook (the exact
frictionless reference solution, the peak pressure rise, and the oscillation
amplitudes). They call `march` but are not part of the method itself.

Convergence tests and results are in the notebook, which imports this file.
No outside time integrator is used; everything is NumPy.
"""
import numpy as np
from dataclasses import dataclass, replace

MPa = 1.0e6      # Pa per MPa: the solver works in Pa; plots and printed values are in MPa


@dataclass
class Params:
    # physical (SI inputs, pressures given in MPa)
    L: float = 20.0            # line length [m]
    D: float = 0.10            # diameter [m]
    f: float = 0.02            # Darcy friction factor
    a: float = 1000.0          # wave speed [m/s]
    rho: float = 1140.0        # LOX density [kg/m^3]
    V0: float = 5.0            # initial steady velocity [m/s]
    p0_MPa: float = 3.0        # tank pressure [MPa]
    p_vap_MPa: float = 0.1     # LOX vapor pressure [MPa], about 0.1 MPa at its normal boiling point (90 K); update for your temperature
    # valve closure
    closure: str = "cosine"    # 'instant' | 'linear' | 'cosine' | 'smooth' | 'two_stage'
    Tc: float = 0.04           # closure time [s]; np.inf keeps the valve open
    # numerics
    N: int = 200               # cells (N+1 nodes)
    nu: float = 0.8            # Courant number a dt/dx
    scheme: str = "lw"         # 'lw' (Lax-Wendroff) or 'upwind'
    bc_order: int = 2          # incoming-characteristic closure at the ends: 2 = one-sided 2nd order, 1 = upwind
    friction_at_boundaries: bool = True
    T_end: float = None        # default: 4 round trips (8 L/a)
    dt_override: float = None  # optional fixed time step [s]

    @property
    def p0(self):     return self.p0_MPa * MPa               # tank pressure [Pa]
    @property
    def p_vap(self):  return self.p_vap_MPa * MPa            # vapor pressure [Pa]
    @property
    def c(self):      return self.f / (2 * self.D)
    @property
    def Z(self):      return self.rho * self.a               # acoustic impedance rho*a [Pa s/m]
    @property
    def dx(self):     return self.L / self.N
    @property
    def dt(self):     return self.nu * self.dx / self.a if self.dt_override is None else self.dt_override
    @property
    def t_rt(self):   return 2 * self.L / self.a             # wave round-trip time
    @property
    def t_end(self):  return 8 * self.t_rt / 2 if self.T_end is None else self.T_end
    @property
    def nsteps(self): return int(np.ceil(self.t_end / self.dt))
    @property
    def jouk(self):   return self.rho * self.a * self.V0     # Joukowsky pressure rise rho a V0 [Pa]
    @property
    def p_valve0(self): return self.p0 - self.rho * self.c * self.V0**2 * self.L   # steady valve pressure [Pa]
    @property
    def theta(self):  return self.Tc / self.t_rt             # closure ratio
    @property
    def Lam(self):    return self.c * self.V0 * self.t_rt    # friction number f L V0 / (D a)


def with_friction_number(P, Lam):
    # return a copy of P whose friction number equals Lam (by adjusting f)
    return replace(P, f=Lam * P.D * P.a / (P.L * P.V0))


def closure_fn(shape, tau):
    # valve opening fraction: 1 for tau<=0, 0 for tau>=1
    if shape == "instant":
        return 1.0 if tau <= 0.0 else 0.0
    x = min(max(float(tau), 0.0), 1.0)
    if shape == "linear":
        return 1.0 - x
    if shape == "cosine":                    # S-curve, C^1 at the ends
        return 0.5 * (1.0 + np.cos(np.pi * x))
    if shape == "smooth":                    # C^3 polynomial, for convergence studies
        return 1.0 - (35 * x**4 - 84 * x**5 + 70 * x**6 - 20 * x**7)
    if shape == "two_stage":                 # fast to 20% open, then slow
        return float(np.interp(x, [0.0, 0.3, 1.0], [1.0, 0.2, 0.0]))
    raise ValueError(shape)


@dataclass
class Result:
    t: np.ndarray
    p_valve: np.ndarray
    V_valve: np.ndarray
    p_max_line: np.ndarray
    p_min_line: np.ndarray   # min over x at each step, for the cavitation check
    x: np.ndarray
    p: np.ndarray       # final-time fields [Pa]
    V: np.ndarray


def steady_ic(P, x):
    return P.p0 - P.rho * P.c * P.V0**2 * x, np.full_like(x, P.V0)


def friction_exact(V, c, h):
    # exact solution of V_t = -c V|V| over time h
    return V / (1.0 + c * np.abs(V) * h)


def source_rk4(p, V, x, t, h, c, forcing):
    # RK4 for H_t = S_H, V_t = -c V|V| + S_V  (only used for the manufactured-solution test)
    def F(H_, V_, t_):
        Sp, SV = forcing(x, t_)
        return Sp, -c * V_ * np.abs(V_) + SV
    k1 = F(p, V, t)
    k2 = F(p + 0.5 * h * k1[0], V + 0.5 * h * k1[1], t + 0.5 * h)
    k3 = F(p + 0.5 * h * k2[0], V + 0.5 * h * k2[1], t + 0.5 * h)
    k4 = F(p + h * k3[0], V + h * k3[1], t + h)
    return (p + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]),
            V + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]))


def advect(wp, wm, nu, scheme, bc_order=2):
    # one advection step: w+ moves right (speed a), w- moves left. wp[0] and wm[-1] are left for the BC.
    wpn, wmn = wp.copy(), wm.copy()
    if scheme == "lw":
        wpn[1:-1] = wp[1:-1] - 0.5*nu*(wp[2:] - wp[:-2]) + 0.5*nu**2*(wp[2:] - 2*wp[1:-1] + wp[:-2])
        wmn[1:-1] = wm[1:-1] + 0.5*nu*(wm[2:] - wm[:-2]) + 0.5*nu**2*(wm[2:] - 2*wm[1:-1] + wm[:-2])
        if bc_order == 2:     # one-sided second-order closure for the incoming characteristic
            wpn[-1] = wp[-1] - 0.5*nu*(3*wp[-1] - 4*wp[-2] + wp[-3]) + 0.5*nu**2*(wp[-1] - 2*wp[-2] + wp[-3])
            wmn[0] = wm[0] + 0.5*nu*(-3*wm[0] + 4*wm[1] - wm[2]) + 0.5*nu**2*(wm[0] - 2*wm[1] + wm[2])
        else:                 # first-order upwind closure
            wpn[-1] = (1 - nu)*wp[-1] + nu*wp[-2]
            wmn[0] = (1 - nu)*wm[0] + nu*wm[1]
    elif scheme == "upwind":
        wpn[1:] = wp[1:] - nu*(wp[1:] - wp[:-1])
        wmn[:-1] = wm[:-1] + nu*(wm[1:] - wm[:-1])
    else:
        raise ValueError(scheme)
    return wpn, wmn


def apply_bc(wp, wm, t, P, tank_p=None, valve_V=None):
    # the incoming characteristic comes from the scheme; the BC fixes the other one (in place)
    pt = P.p0 if tank_p is None else tank_p(t)
    wp[0] = 2 * pt - wm[0]                              # p(0,t) = pt
    Vv = P.V0 * closure_fn(P.closure, t / P.Tc) if valve_V is None else valve_V(t)
    wm[-1] = wp[-1] - 2 * P.Z * Vv                     # V(L,t) = Vv


def march(P, ic=None, forcing=None, tank_p=None, valve_V=None):
    # advance the IBVP to P.t_end. ic/forcing/tank_p/valve_V overrides are for verification only.
    x = np.linspace(0, P.L, P.N + 1)
    dt, ns, Z, c = P.dt, P.nsteps, P.Z, P.c
    p, V = steady_ic(P, x) if ic is None else ic(x)
    wp, wm = p + Z*V, p - Z*V

    def source_half(wp, wm, t, h):
        p = 0.5*(wp + wm); V = (wp - wm)/(2*Z)
        if forcing is not None:
            p, V = source_rk4(p, V, x, t, h, c, forcing)
        elif P.friction_at_boundaries:
            V = friction_exact(V, c, h)
        else:
            V = V.copy(); V[1:-1] = friction_exact(V[1:-1], c, h)
        return p + Z*V, p - Z*V

    t = np.zeros(ns + 1); pv = np.zeros(ns + 1); Vv = np.zeros(ns + 1); pmax = np.zeros(ns + 1); pmin = np.zeros(ns + 1)
    pv[0], Vv[0], pmax[0], pmin[0] = p[-1], V[-1], p.max(), p.min()
    for n in range(ns):
        tn = n * dt
        wp, wm = source_half(wp, wm, tn, 0.5*dt)             # friction, dt/2
        nu_step = P.a * dt / P.dx
        wp, wm = advect(wp, wm, nu_step, P.scheme, P.bc_order)  # advection, dt
        apply_bc(wp, wm, tn + dt, P, tank_p, valve_V)
        wp, wm = source_half(wp, wm, tn + 0.5*dt, 0.5*dt)    # friction, dt/2
        apply_bc(wp, wm, tn + dt, P, tank_p, valve_V)
        p = 0.5*(wp + wm)
        t[n+1] = tn + dt; pv[n+1] = p[-1]; Vv[n+1] = (wp[-1] - wm[-1])/(2*Z); pmax[n+1] = p.max(); pmin[n+1] = p.min()
    return Result(t, pv, Vv, pmax, pmin, x, p, (wp - wm)/(2*Z))


# =====================================================================
# Analysis helpers (used by the notebook for verification and results)
# =====================================================================

def exact_valve_pressure(P, t):
    # exact p(L,t) for f=0: tank p0, valve V = V0 tau(t), steady IC. Reflection bookkeeping by recursion.
    Z, a, L = P.Z, P.a, P.L
    Wp0, Wm0 = P.p0 + Z*P.V0, P.p0 - Z*P.V0
    Vv = lambda s: P.V0 * closure_fn(P.closure, s / P.Tc)
    def wp_valve(s):                       # w+(L, s)
        return Wp0 if s < L/a else 2*P.p0 - wm_tank(s - L/a)
    def wm_tank(s):                        # w-(0, s)
        if s < L/a: return Wm0
        return wp_valve(s - L/a) - 2*Z*Vv(s - L/a)
    return np.array([wp_valve(s) - Z*Vv(s) for s in t])


def peak_rise(P):
    # returns (normalized peak rise, True if the pressure stayed above the vapor pressure)
    r = march(P)
    return (r.p_valve.max() - P.p_valve0) / P.jouk, bool(r.p_min_line.min() > P.p_vap)


def amplitudes(P, n_periods=10):
    # A_k / A_ref for the periods after the closure has finished (ref = first such period)
    per = 2 * P.t_rt                                   # oscillation period 4L/a
    r = march(replace(P, T_end=n_periods * per))
    k = np.minimum((r.t / per).astype(int), n_periods - 1)
    A = np.array([(r.p_valve[k == j] - P.p0).max() for j in range(n_periods)])
    k0 = int(np.ceil(P.Tc / per))
    return A[k0:] / A[k0]

def rt_axis(A):                                        # round trips elapsed since the reference period
    return np.arange(len(A)) * 2
