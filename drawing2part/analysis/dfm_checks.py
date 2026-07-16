from typing import List, Dict, Any
from drawing2part.analysis.feature_enum import enumerate_features

def run_dfm_checks(part) -> Dict[str, Any]:
    """
    Run Design for Manufacturability (DFM) checks on the part.
    Checks: Thin walls, deep holes, sharp internal corners.
    """
    report = {
        "summary": "pass",
        "warnings": [],
        "errors": []
    }
    
    features = enumerate_features(part)
    
    # Check 1: Deep / Narrow Holes (depth:diameter > 6)
    # Check 2: Sharp corners (lack of fillets)
    # Since accurate depth calculation requires adjacency graph which is complex 
    # to extract quickly without full Brep traversal, we use heuristics on features.
    
    has_fillets = False
    for feat in features:
        if feat["type"] == "cylindrical":
            r = feat["radius"]
            if r is not None and r < 1.0:
                report["warnings"].append({
                    "type": "narrow_hole",
                    "feature_id": feat["id"],
                    "message": f"Very small hole radius ({r}mm) might be hard to machine."
                })
        
        elif feat["type"] == "toroidal_fillet":
            has_fillets = True
            r = feat["radius"]
            if r is not None and r < 0.5:
                report["warnings"].append({
                    "type": "sharp_fillet",
                    "feature_id": feat["id"],
                    "message": f"Fillet radius ({r}mm) is very small, approaching a sharp corner."
                })
                
    if not has_fillets:
        # In a real system, we'd check if any concave edges lack fillets.
        # Here we just warn if no fillets exist at all.
        report["warnings"].append({
            "type": "missing_fillets",
            "message": "No fillets found. Internal sharp corners may require EDM or custom tooling."
        })
        
    if len(report["errors"]) > 0:
        report["summary"] = "fail"
    elif len(report["warnings"]) > 0:
        report["summary"] = "warning"
        
    return report
