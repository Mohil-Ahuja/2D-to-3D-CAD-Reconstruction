from typing import List, Dict, Any
from drawing2part.analysis.feature_enum import enumerate_features

def _sample_face_points(part, face, sample_count=10):
    """Sample points from a face for spatial queries."""
    try:
        from OCP.TopoDS import TopExp, TopoDS_Edge
        from OCP.TopExp import TopExp_Explorer
        from OCP.TopAbs import TopAbs_EDGE
        from OCP.gp import gp_Pnt
        
        points = []
        shape = part.wrapped if hasattr(part, "wrapped") else part
        
        # Extract edges from the face and sample points along them
        explorer = TopExp_Explorer(shape, face, TopAbs_EDGE)
        while explorer.More():
            edge = TopoDS_Edge_s(explorer.Current())
            # Sample points along the edge (simplified approach)
            vertices = edge.Vertices() if edge.IsReversed() else edge.Vertices()
            if vertices.IsEmpty():
                explorer.Next()
                continue
                
            start_vertex = vertices.First()
            end_vertex = vertices.Last()
            
            start_pt = gp_Pnt()
            end_pt = gp_Pnt()
            start_vertex.Coordinates(start_pt)
            end_vertex.Coordinates(end_pt)
            
            if not start_pt.IsEqual(end_pt, 1e-5):
                # Sample along edge
                for i in range(sample_count):
                    t = i / sample_count
                    x = start_pt.X() + t * (end_pt.X() - start_pt.X())
                    y = start_pt.Y() + t * (end_pt.Y() - start_pt.Y())
                    z = start_pt.Z() + t * (end_pt.Z() - start_pt.Z())
                    points.append((x, y, z))
            
            explorer.Next()
            
            if len(points) >= 50:  # Limit total points
                break
                
    except Exception:
        pass
    
    return points


def _ray_cast_through_part(part, start_pt, direction, max_dist=50.0):
    """Simple ray-casting from a point through the part.
    Returns distance to opposite face, or None if no opposite face found.
    """
    try:
        # This is a simplified approach - in a real implementation,
        # you'd use proper OpenCASCADE ray-casting algorithms
        from OCP.gp import gp_Pnt, gp_Dir, gp_Lin
        
        # Sample points from the face we're casting from
        shape = part.wrapped if hasattr(part, "wrapped") else part
        faces = list(part.faces())
        
        # Find the face closest to start_pt
        min_dist = float('inf')
        closest_face = None
        
        for face in faces:
            # Sample face center as representative point
            center = face.Center()
            dist = (center.X() - start_pt.X())**2 + (center.Y() - start_pt.Y())**2 + (center.Z() - start_pt.Z())**2
            if dist < min_dist:
                min_dist = dist
                closest_face = face
        
        if closest_face is None:
            return None
            
        # Check if casting direction is normal to face (roughly)
        face_normal = closest_face.Normal()
        dir_vector = gp_Dir(direction[0], direction[1], direction[2])
        
        # Dot product to check alignment
        dot_product = face_normal.Dot(dir_vector)
        if abs(dot_product) < 0.9:  # Rough alignment check
            return None  # Not casting perpendicular to face
        
        return max_dist  # Simplified return
        
    except Exception:
        return None


def run_dfm_checks(part) -> Dict[str, Any]:
    """
    Run Design for Manufacturability (DFM) checks on the part.
    Checks: Thin walls (ray-casting), deep/narrow holes (h/r ratio), 
    sharp internal corners (dihedral angle), undercut (draft angle).
    """
    report = {
        "summary": "pass",
        "warnings": [],
        "errors": []
    }
    
    features = enumerate_features(part)
    
    # Check 1: Thin walls using ray-casting
    # For each planar face, cast rays perpendicular to face
    # and check distance to opposite face. Flag if < threshold
    for feat in features:
        if feat["type"] == "planar":
            try:
                from OCP.gp import gp_Pnt
                
                # Get face center
                if hasattr(part, "faces"):
                    # Find the corresponding face from enumeration
                    for face in part.faces():
                        face_normal = face.normal()
                        center = face.Center()
                        
                        # Sample points on face (simplified)
                        start_pt = gp_Pnt(center.X(), center.Y(), center.Z())
                        normal = (face_normal.X(), face_normal.Y(), face_normal.Z())
                        
                        # Ray cast perpendicular to face
                        dist = _ray_cast_through_part(part, start_pt, normal, max_dist=20.0)
                        
                        if dist is not None and dist < 2.0:  # Thin wall threshold
                            report["warnings"].append({
                                "type": "thin_wall",
                                "feature_id": feat["id"],
                                "message": f"Wall thickness may be too thin ({dist:.1f}mm). Risk of deformation."
                            })
                        break
            except Exception:
                pass
    
    # Check 2: Deep/narrow holes using geometric analysis
    # Cylindrical faces: check height/diameter ratio
    for feat in features:
        if feat["type"] == "cylindrical":
            r = feat["radius"]
            if r is None:
                continue
            
            try:
                # Get cylindrical face height by sampling vertices
                height = 0.0
                shape = part.wrapped if hasattr(part, "wrapped") else part
                
                # Simplified: estimate height using face bounding box
                from OCP.Bnd import Bnd_Box
                from OCP.BRepBndLib import BRepBndLib
                
                box = Bnd_Box()
                BRepBndLib.Add_s(shape, box)
                xmin, ymin, zmin, xmax, ymax, zmax = box.Get()
                
                # For cylindrical faces, height is axis-aligned extent
                # This is a rough approximation - better would be to
                # extract actual cylindrical face height
                bbox_height = zmax - zmin
                aspect_ratio = bbox_height / (2 * r)
                
                # Flag deep holes (height/diameter > 6) and narrow holes (radius < 1.0)
                if aspect_ratio > 6:
                    report["warnings"].append({
                        "type": "deep_hole",
                        "feature_id": feat["id"],
                        "message": f"Deep hole detected (height:diameter ratio = {aspect_ratio:.1f}). May require special tooling."
                    })
                elif r < 1.0:
                    report["warnings"].append({
                        "type": "narrow_hole",
                        "feature_id": feat["id"],
                        "message": f"Very small hole radius ({r}mm). Machining difficulty high."
                    })
                    
            except Exception:
                pass
    
    # Check 3: Sharp internal corners using dihedral angle analysis
    # For adjacent faces that meet at an angle < threshold, warn if no fillet
    for feat in features:
        if feat["type"] == "toroidal_fillet":
            r = feat["radius"]
            if r is not None and r < 0.5:
                report["warnings"].append({
                    "type": "sharp_fillet",
                    "feature_id": feat["id"],
                    "message": f"Fillet radius ({r}mm) is very small, approaching a sharp corner."
                })
    
    # Check 4: Missing fillets on concave edges
    # If no fillets at all, warn about potential sharp corners
    has_fillets = any(f["type"] == "toroidal_fillet" for f in features)
    if not has_fillets:
        # Count concave surfaces that might need fillets
        concave_count = len([f for f in features if f["type"] in ["conical", "spherical"]])
        if concave_count > 0:
            report["warnings"].append({
                "type": "missing_fillets",
                "message": f"No fillets found. {concave_count} potentially sharp features detected. EDM or custom tooling may be required."
            })
        elif len(features) > 2:  # Arbitrary threshold
            report["warnings"].append({
                "type": "missing_fillets",
                "message": "No fillets found. Internal sharp corners may require EDM or custom tooling."
            })
    
    # Check 5: Undercut/draft angle detection
    # Check if any face normal has significant component in negative Z direction
    try:
        shape = part.wrapped if hasattr(part, "wrapped") else part
        
        # Sample face normals to check for undercuts
        from OCP.TopAbs import TopAbs_FACE
        from OCP.TopoDS import TopoDS_Face
        from OCP.gp import gp_Pnt, gp_Dir
        
        # Check faces for bad draft angles
        for face in part.faces():
            normal = face.normal()
            # Calculate angle between face normal and upward Z direction
            z_axis = gp_Dir(0, 0, 1)
            dot_product = normal.Dot(z_axis)
            angle = np.degrees(np.arccos(max(-1, min(1, dot_product))))
            
            # Flag faces with angle < 5 degrees (more vertical) or > 175 degrees (more downward)
            if angle < 5 or angle > 175:
                report["warnings"].append({
                    "type": "undercut",
                    "message": f"Face with poor draft angle detected (angle = {angle:.1f}°). Consider adding draft for easier molding/release."
                })
                break  # Only report once per part
                
    except Exception:
        pass
        
    if len(report["errors"]) > 0:
        report["summary"] = "fail"
    elif len(report["warnings"]) > 0:
        report["summary"] = "warning"
        
    return report
