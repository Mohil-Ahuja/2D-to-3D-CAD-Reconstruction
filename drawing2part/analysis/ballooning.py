from typing import List, Dict, Any
from drawing2part.analysis.feature_enum import enumerate_features

def generate_bill_of_characteristics(part) -> List[Dict[str, Any]]:
    """
    Generate a Bill of Characteristics (BOC) for auto-ballooning.
    In a full implementation, this would also calculate 2D projection coordinates 
    for the balloons to overlay on the drawing.
    """
    features = enumerate_features(part)
    
    boc = []
    balloon_id = 1
    
    for feat in features:
        # We only balloon actionable features (holes, fillets), skip flat planar faces for now
        if feat["type"] in ["cylindrical", "toroidal_fillet", "spherical"]:
            characteristic = {
                "balloon_num": balloon_id,
                "feature_id": feat["id"],
                "type": feat["type"],
                "radius": feat["radius"],
                "description": f"{feat['type'].capitalize()} R{feat['radius']}"
            }
            boc.append(characteristic)
            balloon_id += 1
            
    return boc
