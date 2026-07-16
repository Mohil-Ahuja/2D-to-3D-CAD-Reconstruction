import json
from typing import List, Dict, Any
from build123d import BuildPart

def enumerate_features(part) -> List[Dict[str, Any]]:
    """
    Enumerate features of a 3D part using OCP topology exploration.
    Identifies planar, cylindrical, conical, and toroidal faces.
    Extracts basic geometry like radii for holes/fillets.
    """
    features = []
    
    try:
        from OCP.TopExp import TopExp_Explorer
        from OCP.TopAbs import TopAbs_FACE
        from OCP.BRepAdaptor import BRepAdaptor_Surface
        from OCP.GeomAbs import (
            GeomAbs_Plane, GeomAbs_Cylinder, GeomAbs_Cone, 
            GeomAbs_Sphere, GeomAbs_Torus
        )
        
        from OCP.TopoDS import TopoDS
        
        # If part is a build123d shape object
        if hasattr(part, "faces"):
            faces = [f.wrapped for f in part.faces()]
        else:
            shape = part.wrapped if hasattr(part, "wrapped") else part
            explorer = TopExp_Explorer(shape, TopAbs_FACE)
            faces = []
            while explorer.More():
                faces.append(TopoDS.Face_s(explorer.Current()))
                explorer.Next()
                
        for face_idx, face in enumerate(faces):
            surf = BRepAdaptor_Surface(face)
            surf_type = surf.GetType()
            
            feat = {
                "id": f"F{face_idx}",
                "type": "unknown",
                "radius": None
            }
            
            if surf_type == GeomAbs_Plane:
                feat["type"] = "planar"
            elif surf_type == GeomAbs_Cylinder:
                feat["type"] = "cylindrical"
                feat["radius"] = round(surf.Cylinder().Radius(), 2)
            elif surf_type == GeomAbs_Cone:
                feat["type"] = "conical"
            elif surf_type == GeomAbs_Sphere:
                feat["type"] = "spherical"
                feat["radius"] = round(surf.Sphere().Radius(), 2)
            elif surf_type == GeomAbs_Torus:
                feat["type"] = "toroidal_fillet"
                feat["radius"] = round(surf.Torus().MinorRadius(), 2)
                
            features.append(feat)
            
    except Exception as e:
        print(f"Warning: Feature enumeration error: {e}")
        
    return features
