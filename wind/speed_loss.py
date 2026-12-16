"""Step 2: the speed lost in wind and waves, per leg (pure functions, no project imports).

The interface
-------------
`speed_loss()` is the ONLY function the rest of the project calls. It picks the model named by
the profile's `speed_loss_model` from MODELS. Another model later (wind drag + STAWAVE-2,
measured ship data, ...) is one new function with the same arguments plus one MODELS entry; the
callers (legs, ETA, routing) don't change.

Every result is a dict with the same keys (RESULT_KEYS):
  status    "estimated" | "outside_range" | "not_modelled"
  model     the model's name ("kwon"), or "none" when no model applies
  label     "estimated (Kwon 2008)" for an estimate, otherwise the reason
  loss_pct  speed loss in % (an ESTIMATE), limited to 0-50 % (decision 5); None if not estimated
  v_eff_kn  the estimated speed through the water, V0 * (1 - loss/100); None if not estimated
  capped    True when the model's own value was above 50 % (rule R-SPD-01 warns, step 3)
  reason    why there is no estimate (None for an estimate)
  detail    the model's intermediate values (for Kwon: fn, c_beta, c_u, c_form, ...), or None

Kwon's method (docs/wind_resistance_plan.md, "Sources")
-------------------------------------------------------
Kwon, Y.J. (2008), as published in the JMSE 2025 paper "Application of Computational Fluid
Dynamics and Semi-Empirical Speed Loss Prediction for Weather Routing", J. Mar. Sci. Eng. 13(1),
42 (https://www.mdpi.com/2077-1312/13/1/42). The paper's symbols are Cμ, ΔR, C_F, Fr, B_N; ours
are C_β, C_U, C_Form, Fn, BN.

  ΔV/V (%) = C_β · C_U · C_Form              (Equation (1))
  Fn = V / sqrt(g · L)                        (Equation (2), V in m/s, L = length in m)
  Validity: C_B 0.55-0.85 and Fn 0.05-0.30    (Section 2.2; decisions 8 and 9)
"""
import math

G = 9.81                                    # m/s²
KN_TO_MS = 1852 / 3600
MAX_LOSS_PCT = 50.0                         # decision 5: the loss is capped at 50 %
FN_RANGE = (0.05, 0.30)                     # JMSE 2025, Section 2.2 (decision 9)
CB_RANGE = (0.55, 0.85)                     # JMSE 2025, Section 2.2
NOT_MODELLED = "Wind effect not modelled for this vessel."
KWON_LABEL = "estimated (Kwon 2008)"
RESULT_KEYS = ("status", "model", "label", "loss_pct", "v_eff_kn", "capped", "reason", "detail")

# Table 3 of the JMSE 2025 paper (ΔR there): C_U = a + b·Fn + c·Fn², one row per C_B.
# "laden" uses the "normal" / "loaded or normal" rows, "ballast" the ballast rows.
C_U_ROWS = {
    "laden": [(0.55, 1.7, -1.4, -7.4),
              (0.60, 2.2, -2.5, -9.7),
              (0.65, 2.6, -3.7, -11.6),
              (0.70, 3.1, -5.3, -12.4),
              (0.75, 2.4, -10.6, -9.5),
              (0.80, 2.6, -13.1, -15.1),
              (0.85, 3.1, -18.7, -28.0)],
    "ballast": [(0.75, 2.6, -12.5, -13.5),
                (0.80, 3.0, -16.3, -21.6),
                (0.85, 3.4, -20.9, -31.8)],
}
# Table 4 of the JMSE 2025 paper (C_F there): C_Form = k·BN + BN^6.5 / (2.7·∇^(2/3)).
# (Container ships, 0.7·BN + BN^6.5 / (22.0·∇^(2/3)), are not offered: no profile uses them.)
C_FORM_K = {"laden": 0.5, "ballast": 0.7}


# --- The interface ------------------------------------------------------------------------------

def result(status: str, model: str, label: str, loss_pct=None, v_eff_kn=None, capped=False,
           reason=None, detail=None) -> dict:
    """One speed-loss result; every model returns this shape."""
    return {"status": status, "model": model, "label": label, "loss_pct": loss_pct, "v_eff_kn": v_eff_kn,
            "capped": capped, "reason": reason, "detail": detail}


def not_modelled(reason: str = NOT_MODELLED) -> dict:
    return result("not_modelled", "none", reason, reason=reason)


def speed_loss(bn: int, beta_deg: float, speed_kn: float, draft_m: float, profile: dict | None) -> dict:
    """The estimated speed loss for one leg: Beaufort number, true-wind angle β (0 = head wind),
    calm-water speed V0, the CURRENT draft and the vessel profile (speed_loss_model, length_m,
    beam_m, block_coefficient, load_condition). The model comes from MODELS."""
    model = (profile or {}).get("speed_loss_model") or "none"
    if model not in MODELS:
        return not_modelled()
    return MODELS[model](bn, beta_deg, speed_kn, draft_m, profile)


# --- Kwon (2008), tables from the JMSE 2025 paper ------------------------------------------------

def froude_number(speed_ms: float, length_m: float) -> float:
    """Fn = V / sqrt(g·L) (JMSE 2025, Equation (2))."""
    return speed_ms / math.sqrt(G * length_m)


def displacement_m3(block_coefficient: float, length_m: float, beam_m: float, draft_m: float) -> float:
    """∇ = C_B · L · B · T from the CURRENT draft (decision 7: computed, not stored)."""
    return block_coefficient * length_m * beam_m * draft_m


def kwon_sector(beta_deg: float) -> str:
    """Kwon's weather direction (JMSE 2025, Table 2): head 0-30°, bow 30-60°, beam 60-150°,
    following 150-180°. Boundaries as in step 1's labels: below 30 head, below 60 bow."""
    if beta_deg < 30:
        return "head"
    if beta_deg < 60:
        return "bow"
    if beta_deg <= 150:
        return "beam"
    return "following"


def c_beta(bn: float, beta_deg: float) -> float:
    """The direction reduction coefficient C_β (JMSE 2025, Table 2, Cμ there). Table 2 gives
    2·C_β, so each row is divided by 2."""
    sector = kwon_sector(beta_deg)
    if sector == "head":
        return 2 / 2
    if sector == "bow":
        return (1.7 - 0.03 * (bn - 4) ** 2) / 2
    if sector == "beam":
        return (0.9 - 0.06 * (bn - 6) ** 2) / 2
    return (0.4 - 0.03 * (bn - 8) ** 2) / 2


def _c_u_row(row, fn):
    _, a, b, c = row
    return a + b * fn + c * fn ** 2


def c_u(block_coefficient: float, froude: float, load_condition: str = "laden") -> float | None:
    """The speed correction factor C_U (JMSE 2025, Table 3, ΔR there). Between two C_B rows it is
    computed on both rows at the same Fn and interpolated linearly in C_B. None outside the
    table (C_B outside the rows of that load condition)."""
    rows = C_U_ROWS.get(load_condition)
    if rows is None:
        return None
    cb = round(block_coefficient, 6)
    if cb < rows[0][0] or cb > rows[-1][0]:
        return None
    for low, high in zip(rows, rows[1:]):
        if low[0] <= cb <= high[0]:
            t = (cb - low[0]) / (high[0] - low[0])
            return _c_u_row(low, froude) + t * (_c_u_row(high, froude) - _c_u_row(low, froude))
    return _c_u_row(rows[0], froude)                     # a table with one row


def c_form(bn: float, displacement: float, profile: dict) -> float:
    """The ship form coefficient C_Form (JMSE 2025, Table 4, C_F there), reading the profile's
    load_condition (laden: 0.5·BN, ballast: 0.7·BN) (decision 6)."""
    k = C_FORM_K[profile.get("load_condition") or "laden"]
    return k * bn + bn ** 6.5 / (2.7 * displacement ** (2 / 3))


def kwon_speed_loss(bn: int, beta_deg: float, speed_kn: float, draft_m: float, profile: dict) -> dict:
    """Kwon's estimate: ΔV/V (%) = C_β · C_U · C_Form (JMSE 2025, Equation (1)), limited to
    0-50 % (decision 5). Outside Kwon's range (C_B, Fn, C_U ≤ 0: decisions 8 and 9) there is no
    estimate: status "outside_range" with the reason."""
    cb = profile["block_coefficient"]
    load = profile.get("load_condition") or "laden"
    fn = froude_number(speed_kn * KN_TO_MS, profile["length_m"])
    detail = {"fn": round(fn, 4), "block_coefficient": cb, "load_condition": load}

    def outside(why):
        return result("outside_range", "kwon", f"outside Kwon's range: {why}", reason=f"outside Kwon's range: {why}",
                      detail=detail)

    if not CB_RANGE[0] <= cb <= CB_RANGE[1]:
        return outside(f"C_B {cb:.2f} is outside {CB_RANGE[0]}–{CB_RANGE[1]}")
    cu = c_u(cb, fn, load)
    if cu is None:
        return outside(f"{load} C_B {cb:.2f} is not in Kwon's table (ballast rows start at 0.75)")
    if not FN_RANGE[0] <= fn <= FN_RANGE[1]:
        return outside(f"Fn {fn:.3f} is outside {FN_RANGE[0]}–{FN_RANGE[1]}")
    if cu <= 0:
        return outside(f"C_U ≤ 0 at Fn {fn:.3f} (C_B {cb:.2f}, {load})")
    vol = displacement_m3(cb, profile["length_m"], profile["beam_m"], draft_m)
    cb_dir, cf = c_beta(bn, beta_deg), c_form(bn, vol, profile)
    raw = cb_dir * cu * cf
    loss = min(max(raw, 0.0), MAX_LOSS_PCT)                # decision 5: no speed gain, cap at 50 %
    detail.update({"sector": kwon_sector(beta_deg), "c_beta": round(cb_dir, 4), "c_u": round(cu, 4),
                   "c_form": round(cf, 4), "displacement_m3": round(vol, 1), "kwon_pct": round(raw, 2)})
    return result("estimated", "kwon", KWON_LABEL, loss_pct=round(loss, 2),
                  v_eff_kn=round(speed_kn * (1 - loss / 100), 2), capped=raw > MAX_LOSS_PCT, detail=detail)


# profile["speed_loss_model"] -> function(bn, beta_deg, speed_kn, draft_m, profile) -> result dict
MODELS = {"kwon": kwon_speed_loss}
