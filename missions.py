"""
missions.py -- Mission definitions and engineering-based scoring (no arbitrary points).

Each mission fixes most of the system and lets the player choose a few controls.
evaluate() returns pass/fail for each requirement and a 0-100 score computed
ONLY from engineering quantities (target accuracy, heat used vs. the theoretical
minimum, work/heat ratio vs. its theoretical limit, energy-balance error).
"""
from dataclasses import dataclass, replace
import numpy as np
from thermo import PistonParams, simulate, R_AIR, CV_AIR, CP_AIR, T_CP_LIMIT


@dataclass
class Mission:
    key: str
    title: str
    story: str
    objective: str
    base: PistonParams                 # fixed part of the system
    controls: tuple                    # which controls the player may change
    hint: str


MISSIONS = {
    "pressure": Mission(
        key="pressure",
        title="Mission 1 - Pressure Without Overshoot",
        story="A sealed test chamber must reach a target pressure, but the piston may "
              "NOT travel past the volume limit (a sensor sits above it).",
        objective="Reach 400 kPa (+/-5 %) at the end of the run while the volume never "
                  "exceeds 0.025 m3.",
        base=PistonParams(p0=200.0, t0=300.0, v0=0.010, area=0.05, x_min=0.20, x_max=1.00,
                          m_piston=20.0, f_applied=5000.0, f_friction=0.0,
                          schedule=[(2.0, 5.0)]),
        controls=("f_applied", "power", "duration"),
        hint="While the piston floats, pressure is pinned at the load pressure. "
             "Think about which load makes the piston stay (almost) put while the gas "
             "pressure climbs, then pick the heating time to land on 400 kPa."),
    "heat": Mission(
        key="heat",
        title="Mission 2 - Heat It Efficiently",
        story="Warm the air to a set temperature using as little heat as possible. "
              "Heat is expensive on this spacecraft.",
        objective="Reach 600 K (+/-1 %) within 60 s, never exceeding 450 kPa, using as "
                  "little heat as possible.",
        base=PistonParams(p0=200.0, t0=300.0, v0=0.010, area=0.05, x_min=0.20, x_max=1.00,
                          m_piston=20.0, f_applied=5000.0, f_friction=0.0,
                          schedule=[(2.0, 5.0)]),
        controls=("f_applied", "power", "duration"),
        hint="Heating at constant volume needs only m*cv*dT; letting the piston move "
             "needs m*cp*dT. Which load keeps the piston from moving?"),
    "work": Mission(
        key="work",
        title="Mission 3 - Make the Piston Do Work",
        story="Use the hot gas to push the piston up and deliver boundary work, "
              "efficiently.",
        objective="Deliver at least 3 kJ of boundary work, keep T <= 700 K and "
                  "P <= 400 kPa. Score rewards a high work / heat ratio.",
        base=PistonParams(p0=100.0, t0=300.0, v0=0.030, area=0.05, x_min=0.60, x_max=1.40,
                          m_piston=20.0, f_applied=0.0, f_friction=0.0,
                          schedule=[(2.0, 5.0)]),
        controls=("f_applied", "power", "duration"),
        hint="For a piston that floats freely, W/Q = R/cp (about 28.6 %) no matter the "
             "load. Heat that only raises the pressure (piston stuck) does no work and "
             "lowers the ratio."),
}


def build_params(mission: Mission, f_applied, power, duration) -> PistonParams:
    return replace(mission.base, f_applied=float(f_applied),
                   schedule=[(float(power), float(duration))])


def evaluate(mission: Mission, res):
    """Return dict(checks=[...], passed=bool, score=0..100, breakdown={...})."""
    p = res.params
    m = res.mass
    checks, breakdown = [], {}
    E_bal = float(np.abs(res.energy_error).max())
    Q_in = float(res.Q[-1])
    W_out = float(res.W[-1])

    if mission.key == "pressure":
        target, tol = 400.0, 0.05
        P_end, V_peak = float(res.P[-1]), float(res.V.max())
        err = abs(P_end - target) / target
        checks += [("Final pressure within 5 % of 400 kPa", f"{P_end:.1f} kPa", err <= tol),
                   ("Volume never above 0.025 m3", f"peak {V_peak:.4f} m3", V_peak <= 0.025 + 1e-12)]
        acc = max(0.0, 1 - err / tol) if err <= tol else 0.0
        breakdown = {"Target accuracy (60 %)": 60 * acc,
                     "Within volume limit (30 %)": 30.0 * (V_peak <= 0.025 + 1e-12),
                     "Energy balance closes (10 %)": 10.0 * (E_bal < 1e-6)}
    elif mission.key == "heat":
        target, tol = 600.0, 0.01
        T_end, P_peak = float(res.T[-1]), float(res.P.max())
        t_end = float(res.t[-1])
        err = abs(T_end - target) / target
        Q_min = m * CV_AIR * (target - p.t0)
        checks += [("Final temperature within 1 % of 600 K", f"{T_end:.1f} K", err <= tol),
                   ("Pressure never above 450 kPa", f"peak {P_peak:.1f} kPa", P_peak <= 450.0),
                   ("Finished within 60 s", f"{t_end:.1f} s", t_end <= 60.0 + 1e-9)]
        eff = min(1.0, Q_min / Q_in) if Q_in > 0 else 0.0
        ok = err <= tol and P_peak <= 450.0 and t_end <= 60.0 + 1e-9
        breakdown = {"Heat efficiency Q_min/Q_used (70 %)": 70 * eff * ok,
                     "Target + limits met (20 %)": 20.0 * ok,
                     "Energy balance closes (10 %)": 10.0 * (E_bal < 1e-6)}
        breakdown["_info"] = f"Theoretical minimum heat (constant volume): {Q_min:.2f} kJ; used: {Q_in:.2f} kJ"
    else:  # work
        T_peak, P_peak = float(res.T.max()), float(res.P.max())
        ratio = W_out / Q_in if Q_in > 0 else 0.0
        limit = R_AIR / CP_AIR
        checks += [("Boundary work >= 3 kJ", f"{W_out:.2f} kJ", W_out >= 3.0),
                   ("Temperature <= 700 K", f"peak {T_peak:.0f} K", T_peak <= 700.0),
                   ("Pressure <= 400 kPa", f"peak {P_peak:.0f} kPa", P_peak <= 400.0)]
        ok = W_out >= 3.0 and T_peak <= 700.0 and P_peak <= 400.0
        breakdown = {"Work/heat vs limit R/cp = 28.6 % (70 %)": 70 * min(1.0, ratio / limit) * ok,
                     "Requirements met (20 %)": 20.0 * ok,
                     "Energy balance closes (10 %)": 10.0 * (E_bal < 1e-6)}
        breakdown["_info"] = f"W/Q = {100*ratio:.1f} % (limit {100*limit:.1f} %)"

    info = breakdown.pop("_info", "")
    passed = all(c[2] for c in checks)
    score = float(sum(breakdown.values())) if passed else float(min(sum(breakdown.values()), 49.0))
    return dict(checks=checks, passed=passed, score=score, breakdown=breakdown, info=info,
                energy_error=E_bal)
