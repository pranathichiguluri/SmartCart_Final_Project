import numpy as np

# The 19 features the model uses, in a fixed order
FINAL_FEATURES = [
    "Administrative", "Administrative_Duration", "Informational", "Informational_Duration",
    "ProductRelated", "ProductRelated_Duration", "ExitRates", "PageValues", "SpecialDay",
    "AvgTimePerPage", "ProductPageShare", "HasPageValue",
    "OperatingSystems", "Browser", "Region", "TrafficType",
    "Month", "VisitorType", "Weekend",
]

def engineer_and_select(data):
    """Takes raw sessions (the original 17 columns).
    Creates the new features and returns only the 19 selected ones."""
    out = data.copy()

    total_pages = (out["Administrative"] + out["Informational"] + out["ProductRelated"])
    total_duration = (out["Administrative_Duration"] + out["Informational_Duration"]
                      + out["ProductRelated_Duration"])

    pages = total_pages.replace(0, np.nan)          # avoid dividing by zero
    out["AvgTimePerPage"] = (total_duration / pages).fillna(0)
    out["ProductPageShare"] = (out["ProductRelated"] / pages).fillna(0)
    out["HasPageValue"] = (out["PageValues"] > 0).astype(int)

    return out[FINAL_FEATURES]
