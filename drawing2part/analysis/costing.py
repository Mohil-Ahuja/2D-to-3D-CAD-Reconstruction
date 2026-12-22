from typing import Dict, Any
from drawing2part.analysis.feature_enum import enumerate_features
from drawing2part.cad_kernel.step_export import shape_info

# Costing configuration (simplified)
MATERIAL_RATES = {
    "aluminum_6061": {"density": 0.0027, "price_per_kg": 5.0}, # g/mm^3, USD
    "steel_1018":    {"density": 0.0078, "price_per_kg": 2.5},
}

MACHINE_RATES = {
    "base_setup": 50.0,
    "hole": 2.0,
    "fillet": 1.0,
    "complex": 10.0,
}

def estimate_cost(part, material: str = "aluminum_6061") -> Dict[str, Any]:
    """
    Estimate manufacturing cost based on volume (material) and features (machining).
    """
    info = shape_info(part)
    vol_mm3 = info.get("volume", 0.0)
    
    mat_config = MATERIAL_RATES.get(material, MATERIAL_RATES["aluminum_6061"])
    mass_kg = vol_mm3 * mat_config["density"] / 1000.0  # kg
    material_cost = mass_kg * mat_config["price_per_kg"]
    
    features = enumerate_features(part)
    
    machining_cost = MACHINE_RATES["base_setup"]
    feature_breakdown = {"holes": 0, "fillets": 0, "other": 0}
    
    for feat in features:
        if feat["type"] == "cylindrical" and feat["is_hole"]:
            machining_cost += MACHINE_RATES["hole"]
            feature_breakdown["holes"] += 1
        elif feat["type"] == "toroidal_fillet":
            machining_cost += MACHINE_RATES["fillet"]
            feature_breakdown["fillets"] += 1
        elif feat["type"] not in ["planar", "cylindrical"]:
            machining_cost += MACHINE_RATES["complex"]
            feature_breakdown["other"] += 1
            
    total_cost = material_cost + machining_cost
    
    return {
        "material": material,
        "mass_kg": round(mass_kg, 4),
        "material_cost_usd": round(material_cost, 2),
        "machining_cost_usd": round(machining_cost, 2),
        "total_cost_usd": round(total_cost, 2),
        "feature_counts": feature_breakdown
    }
