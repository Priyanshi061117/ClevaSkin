"""Versioned mapping from onboarding answers to the existing prototype_v1 profiles."""
from backend.app.services.feature_builder import PROFILES

# P06 is intentionally excluded: its model skin_type is "Sensitive", which is
# not the same concept as the questionnaire's sensitivity level.
MAPPABLE_PROFILES = {key: value for key, value in PROFILES.items() if key != "P06"}

SKIN_TYPES = {"Oily", "Dry", "Combination", "Normal"}
CONCERNS = {"Acne", "Blackheads", "Redness", "Dryness", "Texture", "Pores"}
SENSITIVITIES = {"Low", "Medium", "High"}


def assign_profile(skin_type: str, primary_concern: str, sensitivity: str) -> dict:
    if skin_type not in SKIN_TYPES:
        raise ValueError(f"Unsupported skin type: {skin_type}")
    if primary_concern not in CONCERNS:
        raise ValueError(f"Unsupported primary concern: {primary_concern}")
    if sensitivity not in SENSITIVITIES:
        raise ValueError(f"Unsupported sensitivity level: {sensitivity}")

    # Exact skin type is a hard constraint. Within that group, concern is
    # weighted more heavily than sensitivity. Ties are deterministic.
    candidates = []
    for profile_id, details in MAPPABLE_PROFILES.items():
        if details["skin_type"] != skin_type:
            continue
        concern_match = details["concern"] == primary_concern
        sensitivity_distance = abs(
            ["Low", "Medium", "High"].index(details["sensitivity"])
            - ["Low", "Medium", "High"].index(sensitivity)
        )
        score = (100 if concern_match else 0) - (10 * sensitivity_distance)
        candidates.append((score, profile_id, details, concern_match, sensitivity_distance))

    if not candidates:
        raise ValueError("No supported model profile exists for this skin type.")

    candidates.sort(key=lambda item: (-item[0], item[1]))
    _, profile_id, details, concern_match, sensitivity_distance = candidates[0]
    exact = concern_match and sensitivity_distance == 0
    if exact:
        note = "Your answers match an existing ClevaSkin prototype profile."
    else:
        note = (
            "Your skin type was preserved, and the closest available prototype profile "
            "was selected. The current model does not represent every combination of "
            "skin concern and sensitivity."
        )
    return {
        "profile_id": profile_id,
        "profile_name": f"{details['skin_type']} skin · {details['concern']} · {details['sensitivity']} sensitivity",
        "profile_version": "mapping_v1",
        "profile_mapping_note": note,
        "mapping_is_exact": exact,
    }
