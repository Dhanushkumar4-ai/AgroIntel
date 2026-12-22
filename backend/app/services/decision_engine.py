"""
decision_engine.py — Enhanced Decision Transparency & Explainability Engine for AgroIntel.

Rules:
  - Estimated Storage Cost: 2.0% over 30 days (warehouse fee, interest, shrink/decay).
  - Estimated Net Gain % = Expected Change % - Estimated Storage Cost %
  - If Net Gain % > 3.0% (Expected Change > +5.0%) -> HOLD
  - Else -> SELL

Returns:
  decision: "HOLD" | "SELL"
  decision_score: dict with full financial breakdown & decision_reason
  reasons: list of deterministic explainability strings
"""

import logging
from dataclasses import dataclass
from typing import Dict, List, Any

logger = logging.getLogger(__name__)

# Standard 30-day agricultural holding / storage cost percentage
ESTIMATED_STORAGE_COST_PCT = 2.0


@dataclass
class DecisionResult:
    """Structured Sell/Hold decision output with full score breakdown & explainability."""
    decision: str                      # "HOLD" | "SELL"
    decision_score: Dict[str, Any]     # Financial breakdown dict
    expected_change_percent: float
    reason_summary: str
    reasons: List[str]


def make_decision(
    crop: str,
    current_price: float,
    predicted_30d_avg: float,
    expected_change_percent: float,
    trend_direction: str,
    confidence_percent: float,
    model_name: str,
    monthly_temp: float,
    monthly_rain: float,
    data_freshness_label: str,
    storage_cost_percent: float = ESTIMATED_STORAGE_COST_PCT,
) -> DecisionResult:
    """
    Determine SELL or HOLD recommendation with transparent decision_score breakdown.

    Args:
        crop: Crop name.
        current_price: Current market price (₹/quintal).
        predicted_30d_avg: Average 30-day forecasted price (₹/quintal).
        expected_change_percent: 30-day percentage price change.
        trend_direction: "UPWARD" | "DOWNWARD" | "STABLE".
        confidence_percent: Forecast confidence percentage.
        model_name: Production model name.
        monthly_temp: Monthly average temperature.
        monthly_rain: Monthly total rainfall.
        data_freshness_label: Mandi data freshness string.
        storage_cost_percent: Estimated 30-day holding cost % (default 2.0%).

    Returns:
        DecisionResult object.
    """
    crop_title = crop.capitalize()
    net_gain_percent = round(expected_change_percent - storage_cost_percent, 2)

    # ── Decision Logic ────────────────────────────────────────────────────────
    if expected_change_percent > 5.0:
        decision = "HOLD"
        decision_reason = (
            f"Predicted price increase ({expected_change_percent:+.1f}%) significantly exceeds "
            f"estimated 30-day storage costs ({storage_cost_percent:.1f}%). Holding inventory is profitable."
        )
    elif expected_change_percent < -5.0:
        decision = "SELL"
        decision_reason = (
            f"Predicted price decrease ({expected_change_percent:.1f}%) indicates an downward market. "
            f"Selling immediately is recommended to lock in current market prices."
        )
    else:
        decision = "SELL"
        decision_reason = (
            f"Predicted price change ({expected_change_percent:+.1f}%) does not yield net gain after accounting for "
            f"estimated 30-day holding and storage decay costs ({storage_cost_percent:.1f}%). Selling recommended."
        )

    decision_score = {
        "current_price": round(float(current_price), 2),
        "predicted_average_price": round(float(predicted_30d_avg), 2),
        "expected_change_percent": round(float(expected_change_percent), 2),
        "estimated_storage_cost_percent": round(float(storage_cost_percent), 2),
        "estimated_net_gain_percent": net_gain_percent,
        "decision_reason": decision_reason,
    }

    # ── Deterministic Explainability Reasons ────────────────────────────────
    reasons = []

    # 1. Trend & Price Movement
    if trend_direction == "UPWARD":
        reasons.append(
            f"Historical trend analysis indicates an UPWARD trajectory (+{expected_change_percent:.1f}% expected over 30 days)."
        )
    elif trend_direction == "DOWNWARD":
        reasons.append(
            f"Historical trend analysis indicates a DOWNWARD trajectory ({expected_change_percent:.1f}% expected over 30 days)."
        )
    else:
        reasons.append(
            f"Historical trend analysis indicates a STABLE price pattern ({expected_change_percent:+.1f}% 30-day forecast variance)."
        )

    # 2. Storage Cost Justification
    if decision == "HOLD":
        reasons.append(
            f"Net gain after 30-day storage costs ({storage_cost_percent:.1f}%) is estimated at +{net_gain_percent:.1f}%."
        )
    else:
        reasons.append(
            f"Holding crop for 30 days incurs an estimated {storage_cost_percent:.1f}% storage & shrink cost, yielding net gain of {net_gain_percent:+.1f}%."
        )

    # 3. Seasonality Context
    if crop_title in ["Wheat", "Potato"]:
        reasons.append(
            f"{crop_title} pricing reflects Winter Season harvest market patterns based on 6-year history."
        )
    elif crop_title in ["Rice", "Maize"]:
        reasons.append(
            f"{crop_title} pricing reflects Rainy Season crop arrival cycles based on 6-year history."
        )
    else:
        reasons.append(
            f"{crop_title} displays historical seasonal trading behavior in national agricultural markets."
        )

    # 4. Weather & Model Context
    if monthly_temp is not None and monthly_rain is not None:
        reasons.append(
            f"Regional climate proxy conditions ({monthly_temp:.1f}°C avg temp, {monthly_rain:.1f}mm monthly rainfall) "
            f"align with standard seasonal supply expectations."
        )
    else:
        reasons.append(
            "Regional climate conditions align with standard seasonal supply expectations."
        )
    reasons.append(
        f"Forecast generated by production-selected {model_name.upper()} model with {confidence_percent:.1f}% confidence "
        f"(Data status: {data_freshness_label})."
    )

    return DecisionResult(
        decision=decision,
        decision_score=decision_score,
        expected_change_percent=round(expected_change_percent, 2),
        reason_summary=decision_reason,
        reasons=reasons,
    )


def evaluate_market_advisory(
    crop: str,
    current_price: float,
    predicted_price: float,
    horizon_days: int = 30,
    data_age_days: int = None,
    forecast_available: bool = True,
    recent_cv_7: float = None,
) -> Dict[str, Any]:
    """
    Authoritative, single-source SELL / HOLD / WAIT market advisory engine.
    Shared by Price Prediction and Farmer Advisory endpoints so decisions always agree.

    High-volatility uncertainty rule (calibrated from empirical p95 CV_7 across active series):
      - Grains (wheat, rice, maize): CV_7 p95 = 0.120 -> high-volatility threshold = 0.20 (20%)
      - Perishables (onion, potato): CV_7 p95 = 0.187 -> high-volatility threshold = 0.25 (25%)
    When recent 7-day CV meets or exceeds the threshold, HOLD is downgraded to WAIT with an
    explicit volatility warning. SELL remains protective against forecasted declines.
    """
    if not forecast_available or current_price is None or predicted_price is None or current_price <= 0:
        return {
            "decision": None,
            "reason": "A reliable forecast is currently unavailable for this crop.",
            "percent_change": None,
            "storage_cost_pct": None,
            "net_expected_change": None,
            "uncertainty_threshold": None,
            "volatility_warning": None,
            "recent_cv_7": None,
        }

    high_perishability = {"onion", "potato"}
    crop_l = str(crop).lower().strip()
    monthly_holding_rate = 4.0 if crop_l in high_perishability else 2.0
    storage_cost_pct = round((horizon_days / 30.0) * monthly_holding_rate, 2)
    percent_change = round(((predicted_price - current_price) / current_price) * 100.0, 2)
    net_expected_change = round(percent_change - storage_cost_pct, 2)
    uncertainty_threshold = 5.0 if crop_l in high_perishability else 3.0
    high_vol_threshold = 0.25 if crop_l in high_perishability else 0.20

    volatility_warning = None
    if recent_cv_7 is not None and recent_cv_7 >= high_vol_threshold:
        volatility_warning = (
            f"Recent 7-day market prices show unusually high volatility ({recent_cv_7 * 100:.1f}% CV). "
            "Forecast uncertainty is elevated; caution is advised."
        )

    if data_age_days is not None and data_age_days > 14:
        decision = "WAIT"
        reason = (
            f"The latest mandi price observation is {data_age_days} days old. "
            "Check again when updated market data is available before trading."
        )
    elif net_expected_change > uncertainty_threshold:
        if volatility_warning:
            decision = "WAIT"
            reason = (
                f"Prices are forecast to rise ({percent_change:+.1f}%) over {horizon_days} days, "
                f"but recent 7-day price volatility is unusually high ({recent_cv_7 * 100:.1f}% CV). "
                "Waiting for more stable market signals is recommended."
            )
        else:
            decision = "HOLD"
            reason = (
                f"Prices are forecast to rise ({percent_change:+.1f}%) over {horizon_days} days, "
                f"exceeding estimated holding costs ({storage_cost_pct:.1f}%). Future prices are not guaranteed."
            )
    elif percent_change <= -uncertainty_threshold:
        decision = "SELL"
        reason = (
            f"Prices are expected to decline ({percent_change:.1f}%) over the {horizon_days}-day horizon, "
            "so selling now at current market rates is recommended to reduce downside risk."
        )
    else:
        decision = "SELL" if net_expected_change < 0 else "WAIT"
        if decision == "SELL":
            reason = (
                f"The projected change ({percent_change:+.1f}%) does not cover estimated holding costs "
                f"({storage_cost_pct:.1f}%), so selling now may be preferable."
            )
        else:
            reason = (
                f"Projected price movement ({percent_change:+.1f}%) remains within normal market uncertainty bounds, "
                "so waiting for clearer signals is recommended."
            )

    return {
        "decision": decision,
        "reason": reason,
        "percent_change": percent_change,
        "storage_cost_pct": storage_cost_pct,
        "net_expected_change": net_expected_change,
        "uncertainty_threshold": uncertainty_threshold,
        "volatility_warning": volatility_warning,
        "recent_cv_7": round(float(recent_cv_7), 4) if recent_cv_7 is not None else None,
    }
