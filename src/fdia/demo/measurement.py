"""Measurement-level voltage assessment for the primary demonstration.

This is the **physical / measurement** layer: it judges a *reading* against the nominal supply voltage, the
way a meter or a grid operator would. It is deliberately a domain rule with a single implementation here, so
the interface displays what the system computed rather than repeating the arithmetic itself.

It is NOT the detector, and it is not the GNN. The detector's verdict comes from the trust + similarity + GNN
+ decision pipeline operating on each client's *model update behaviour*; this module never touches it, is
never a model feature, and is not an input to trust, the graph, the GNN or the aggregation weights. The two
assessments are reported side by side and remain conceptually distinct:

    measurement assessment  -> how far this reading sits from the 230 V nominal reference
    detector decision       -> what the trust/GNN pipeline concluded from the client's updates

Bands, as fractions of the nominal reference (230 V), not as a "variation" figure:

    < 85%   of 230 V  (< 195.5 V)            malicious
    85-90%  of 230 V  (195.5 - < 207 V)      suspicious
    90-110% of 230 V  (207 - 253 V)          trusted
    110-115% of 230 V (> 253 - 264.5 V)      suspicious
    > 115%  of 230 V  (> 264.5 V)            malicious
"""
from __future__ import annotations

from dataclasses import dataclass

VOLTAGE_FEATURE = "Voltage (V)"
# The nominal supply reference the demonstration measures against.
NOMINAL_VOLTAGE = 230.0
# Band edges as fractions of the nominal reference. 0.85 and 1.15 bound the malicious bands; 0.90 and 1.10
# bound the trusted band.
MALICIOUS_LOW_FRACTION = 0.85
SUSPICIOUS_LOW_FRACTION = 0.90
SUSPICIOUS_HIGH_FRACTION = 1.10
MALICIOUS_HIGH_FRACTION = 1.15

TRUSTED, SUSPICIOUS, MALICIOUS = "trusted", "suspicious", "malicious"
MEASUREMENT_LABELS = {TRUSTED: "Trusted", SUSPICIOUS: "Suspicious", MALICIOUS: "Malicious"}


def band_edges(nominal: float = NOMINAL_VOLTAGE) -> dict[str, float]:
    """The four band edges, derived from the nominal reference rather than written out as constants."""
    # rounded to 6 decimals so 230 * 1.10 reads as 253.0 rather than 253.00000000000003; the rounding is
    # far finer than any voltage reading and does not move a band edge
    return {
        "malicious_low": round(nominal * MALICIOUS_LOW_FRACTION, 6),      # 195.5 V at 230 V nominal
        "suspicious_low": round(nominal * SUSPICIOUS_LOW_FRACTION, 6),   # 207.0 V
        "suspicious_high": round(nominal * SUSPICIOUS_HIGH_FRACTION, 6),  # 253.0 V
        "malicious_high": round(nominal * MALICIOUS_HIGH_FRACTION, 6),   # 264.5 V
    }


def classify_voltage(value: float, nominal: float = NOMINAL_VOLTAGE) -> str:
    """Classify one voltage reading. Returns 'trusted', 'suspicious' or 'malicious'.

        value <  85% of nominal                    -> malicious
        85% <= value <  90% of nominal             -> suspicious
        90% <= value <= 110% of nominal            -> trusted
        110% < value <= 115% of nominal            -> suspicious
        value > 115% of nominal                    -> malicious
    """
    e = band_edges(nominal)
    v = float(value)
    if v < e["malicious_low"]:
        return MALICIOUS
    if v < e["suspicious_low"]:
        return SUSPICIOUS
    if v <= e["suspicious_high"]:
        return TRUSTED
    if v <= e["malicious_high"]:
        return SUSPICIOUS
    return MALICIOUS


@dataclass(frozen=True)
class VoltageAssessment:
    value: float
    assessment: str
    label: str
    percent_of_nominal: float
    band: str

    def as_dict(self) -> dict:
        return {"value": self.value, "assessment": self.assessment, "label": self.label,
                "percent_of_nominal": self.percent_of_nominal, "band": self.band,
                "nominal_voltage": NOMINAL_VOLTAGE}


def assess_voltage(value: float, nominal: float = NOMINAL_VOLTAGE) -> VoltageAssessment:
    a = classify_voltage(value, nominal)
    e = band_edges(nominal)
    v = float(value)
    if v < e["malicious_low"]:
        band = f"below {MALICIOUS_LOW_FRACTION:.0%} of nominal"
    elif v < e["suspicious_low"]:
        band = f"{MALICIOUS_LOW_FRACTION:.0%}-{SUSPICIOUS_LOW_FRACTION:.0%} of nominal"
    elif v <= e["suspicious_high"]:
        band = f"{SUSPICIOUS_LOW_FRACTION:.0%}-{SUSPICIOUS_HIGH_FRACTION:.0%} of nominal"
    elif v <= e["malicious_high"]:
        band = f"{SUSPICIOUS_HIGH_FRACTION:.0%}-{MALICIOUS_HIGH_FRACTION:.0%} of nominal"
    else:
        band = f"above {MALICIOUS_HIGH_FRACTION:.0%} of nominal"
    return VoltageAssessment(value=v, assessment=a, label=MEASUREMENT_LABELS[a],
                             percent_of_nominal=round(100.0 * v / nominal, 2), band=band)


def reference() -> dict:
    """What the interface needs to describe the bands, computed here so the UI repeats no arithmetic."""
    e = band_edges()
    return {
        "feature": VOLTAGE_FEATURE,
        "nominal_voltage": NOMINAL_VOLTAGE,
        "unit": "V",
        "fractions": {"malicious_low": MALICIOUS_LOW_FRACTION, "suspicious_low": SUSPICIOUS_LOW_FRACTION,
                      "suspicious_high": SUSPICIOUS_HIGH_FRACTION, "malicious_high": MALICIOUS_HIGH_FRACTION},
        "edges": e,
        "labels": MEASUREMENT_LABELS,
        "bands": [
            {"assessment": MALICIOUS, "label": MEASUREMENT_LABELS[MALICIOUS],
             "upper_exclusive": e["malicious_low"],
             "text": f"below {e['malicious_low']} V ({MALICIOUS_LOW_FRACTION:.0%} of nominal)"},
            {"assessment": SUSPICIOUS, "label": MEASUREMENT_LABELS[SUSPICIOUS],
             "lower_inclusive": e["malicious_low"], "upper_exclusive": e["suspicious_low"],
             "text": f"{e['malicious_low']} V to below {e['suspicious_low']} V"},
            {"assessment": TRUSTED, "label": MEASUREMENT_LABELS[TRUSTED],
             "lower_inclusive": e["suspicious_low"], "upper_inclusive": e["suspicious_high"],
             "text": f"{e['suspicious_low']} V to {e['suspicious_high']} V"},
            {"assessment": SUSPICIOUS, "label": MEASUREMENT_LABELS[SUSPICIOUS],
             "lower_exclusive": e["suspicious_high"], "upper_inclusive": e["malicious_high"],
             "text": f"above {e['suspicious_high']} V to {e['malicious_high']} V"},
            {"assessment": MALICIOUS, "label": MEASUREMENT_LABELS[MALICIOUS],
             "lower_exclusive": e["malicious_high"],
             "text": f"above {e['malicious_high']} V ({MALICIOUS_HIGH_FRACTION:.0%} of nominal)"},
        ],
        "note": f"Bands are fractions of the {NOMINAL_VOLTAGE:.0f} V nominal reference "
                f"({MALICIOUS_LOW_FRACTION:.0%}-{MALICIOUS_HIGH_FRACTION:.0%}), not a variation figure. This "
                f"assesses the reading only. It is separate from the detector's decision, which comes from "
                f"the trust and GNN pipeline operating on each client's model updates.",
    }
