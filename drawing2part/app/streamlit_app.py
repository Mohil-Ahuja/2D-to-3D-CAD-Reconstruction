import os
import sys
import json
from PIL import Image
import streamlit as st
import torch
import numpy as np
import torchvision.transforms as transforms

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from drawing2part.analysis.dfm_checks import run_dfm_checks
from drawing2part.analysis.costing import estimate_cost
from drawing2part.analysis.ballooning import generate_bill_of_characteristics
from drawing2part.executor.sequence_executor import execute_op_sequence
from drawing2part.cad_kernel.step_export import export_part
from drawing2part.data_gen.op_vocabulary import encode_sequence, decode_sequence
from drawing2part.cad_kernel.primitives import compute_volumetric_iou, compute_chamfer_distance
from drawing2part.model.drawing2part_model import Drawing2PartModel

st.set_page_config(page_title="Drawing2Part", layout="wide")

def load_model():
    """Load trained model if available"""
    model_path = os.path.join(os.path.dirname(__file__), '..', '..', 'models', 'best_model.pt')
    if os.path.exists(model_path):
        try:
            model = Drawing2PartModel()
            model.load_state_dict(torch.load(model_path, map_location='cpu'))
            model.eval()
            return model, True
        except Exception as e:
            st.error(f"Failed to load model: {e}")
            return None, False
    return None, False

st.title("Drawing2Part — 2D to 3D CAD Reconstruction")
st.markdown("Upload 3 orthographic views to reconstruct a parametric 3D CAD model, or load an example from the synthetic dataset.")

# Use tabs for different phases
tab1, tab2, tab3 = st.tabs(["1. Input Views", "2. Reconstruct 3D", "3. Analysis (DFM, Metrics & Cost)"])

data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'data'))

# --- State Management ---
if "predicted_ops" not in st.session_state:
    st.session_state.predicted_ops = None
if "constructed_part" not in st.session_state:
    st.session_state.constructed_part = None
if "part_id" not in st.session_state:
    st.session_state.part_id = None


with tab1:
    st.header("Orthographic Views")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("Load Example")
        seq_dir = os.path.join(data_dir, "sequences")
        
        examples = []
        if os.path.exists(seq_dir):
            examples = [f.replace(".json", "") for f in os.listdir(seq_dir) if f.endswith(".json")]
            
        if examples:
            selected_example = st.selectbox("Select synthetic part:", examples)
            st.session_state.part_id = selected_example
            st.success(f"Selected: {selected_example}")
        else:
            st.info("No synthetic dataset found. Generate data first.")
            
    with col2:
        st.subheader("View Previews")
        if st.session_state.part_id:
            views_dir = os.path.join(data_dir, "views")
            
            vc1, vc2, vc3, vc4 = st.columns(4)
            
            front_path = os.path.join(views_dir, f"{st.session_state.part_id}_front.png")
            top_path = os.path.join(views_dir, f"{st.session_state.part_id}_top.png")
            right_path = os.path.join(views_dir, f"{st.session_state.part_id}_right.png")
            iso_path = os.path.join(views_dir, f"{st.session_state.part_id}_iso.png")
            
            if os.path.exists(front_path): vc1.image(front_path, caption="Front")
            if os.path.exists(top_path): vc2.image(top_path, caption="Top")
            if os.path.exists(right_path): vc3.image(right_path, caption="Right")
            if os.path.exists(iso_path): vc4.image(iso_path, caption="3D View (Isometric)")


with tab2:
    st.header("Reconstruct 3D Parametric Model")
    
    # Model status display
    model, model_loaded = load_model()
    if model_loaded:
        st.success("✅ Trained ML model loaded successfully!")
    else:
        st.warning("⚠️ Using ground truth for demonstration. Train the model first for real predictions.")
    
    # Input views selection
    st.subheader("Input Views")
    col1, col2, col3 = st.columns(3)
    
    # Display the selected part's views for model inference
    if st.session_state.part_id:
        views_dir = os.path.join(data_dir, "views")
        
        front_path = os.path.join(views_dir, f"{st.session_state.part_id}_front.png")
        top_path = os.path.join(views_dir, f"{st.session_state.part_id}_top.png")
        right_path = os.path.join(views_dir, f"{st.session_state.part_id}_right.png")
        iso_path = os.path.join(views_dir, f"{st.session_state.part_id}_iso.png")
        
        with col1:
            if os.path.exists(front_path):
                st.image(front_path, caption="Front View", use_container_width=True)
        with col2:
            if os.path.exists(top_path):
                st.image(top_path, caption="Top View", use_container_width=True)
        with col3:
            if os.path.exists(right_path):
                st.image(right_path, caption="Right View", use_container_width=True)
        
        # Store views for model processing
        if hasattr(st.session_state, 'current_views'):
            del st.session_state.current_views
        st.session_state.current_views = {
            'front': front_path if os.path.exists(front_path) else None,
            'top': top_path if os.path.exists(top_path) else None,
            'right': right_path if os.path.exists(right_path) else None,
        }
    
    # Model inference button
    if st.button("Run ML Reconstruction Model"):
        if st.session_state.part_id and model_loaded:
            st.info("🔄 Running trained ML model for inference...")
            
            # Preprocess views for model input
            views = []
            for view_name in ['front', 'top', 'right']:
                view_path = st.session_state.current_views.get(view_name)
                if view_path and os.path.exists(view_path):
                    # Load and preprocess image for model
                    img = Image.open(view_path).convert('L')
                    # Resize and normalize for ResNet-18
                    img = img.resize((256, 256), Image.BILINEAR)
                    # Apply same transforms as used in Dataset and run_inference.py
                    # Using ToTensor for consistent channel and format handling
                    img_tensor = transforms.ToTensor()(img)
                    # Add batch dimension to match expected format [1, 1, 256, 256]
                    img_tensor = img_tensor.unsqueeze(0)
                    views.append(img_tensor)
            
            if len(views) == 3:
                # Stack views to [B, 3, H, W] - ResNet expects 3 views
                # Use torch.stack to combine separate [1, 256, 256] tensors into [1, 3, 256, 256]
                views_tensor = torch.stack(views, dim=1)  # Shape: [1, 3, 256, 256]
                
                with torch.no_grad():
                    # Generate tokens using trained model
                    pred_tokens = model.generate(views_tensor, max_len=64)
                
                # Decode tokens to operations
                pred_ops = decode_sequence(pred_tokens) if pred_tokens else []
                
                if pred_ops:
                    st.success(f"✅ ML model generated {len(pred_ops)} operations!")
                    st.session_state.predicted_ops = pred_ops
                    
                    # Execute operations
                    st.info("Executing predicted CAD operations via build123d...")
                    part, log = execute_op_sequence(pred_ops)
                    st.session_state.constructed_part = part
                    
                    if part:
                        st.success("✅ Successfully built 3D Solid using ML model!")
                        
                        step_path = os.path.join(data_dir, "output.step")
                        export_part(part, step_path)
                        
                        from drawing2part.data_gen.view_renderer import render_views
                        reconstructed_views_dir = os.path.join(data_dir, "reconstructed_views")
                        st.info("Rendering reconstructed 2D views...")
                        render_views(part, reconstructed_views_dir, st.session_state.part_id)
                        st.success("Rendering complete!")
                        
                        with open(step_path, "rb") as file:
                            st.download_button(
                                label="Download STEP File",
                                data=file,
                                file_name=f"{st.session_state.part_id}_reconstructed.step",
                                mime="application/step"
                            )
                    else:
                        st.error("❌ Failed to construct solid from ML model predictions.")
                        st.write(log)
                else:
                    st.error("❌ ML model failed to generate valid operations.")
        elif st.session_state.part_id:
            st.error("❌ ML model not available. Please train or load a model first.")
        else:
            st.warning("Please load views in Tab 1 first.")
            
    if st.session_state.constructed_part:
        st.subheader("Reconstructed 3D Part Views")
        reconstructed_views_dir = os.path.join(data_dir, "reconstructed_views")
        
        rvc1, rvc2, rvc3, rvc4 = st.columns(4)
        
        front_path = os.path.join(reconstructed_views_dir, f"{st.session_state.part_id}_front.png")
        top_path = os.path.join(reconstructed_views_dir, f"{st.session_state.part_id}_top.png")
        right_path = os.path.join(reconstructed_views_dir, f"{st.session_state.part_id}_right.png")
        iso_path = os.path.join(reconstructed_views_dir, f"{st.session_state.part_id}_iso.png")
        
        if os.path.exists(front_path): rvc1.image(front_path, caption="Reconstructed Front")
        if os.path.exists(top_path): rvc2.image(top_path, caption="Reconstructed Top")
        if os.path.exists(right_path): rvc3.image(right_path, caption="Reconstructed Right")
        if os.path.exists(iso_path): rvc4.image(iso_path, caption="Reconstructed 3D (Isometric)")
            
    if st.session_state.predicted_ops:
        st.subheader("ML Model Predicted Operation Sequence")
        st.json(st.session_state.predicted_ops)


with tab3:
    st.header("Downstream Analysis, Evaluation Metrics, & Cost Analysis")
    
    if st.session_state.constructed_part:
        part = st.session_state.constructed_part
        
        # Load ground truth sequence for comparison
        seq_path = os.path.join(data_dir, "sequences", f"{st.session_state.part_id}.json")
        if os.path.exists(seq_path) and st.session_state.part_id:
            with open(seq_path, 'r') as f:
                ground_truth_data = json.load(f)
            gt_seq = ground_truth_data["ops"]
            gt_part = execute_op_sequence(gt_seq)[0]
            
            # Store encoded token sequences for evaluation
            stored_gt_tokens = encode_sequence(gt_seq) if gt_seq else []
            stored_pred_tokens = encode_sequence(st.session_state.predicted_ops) if st.session_state.predicted_ops else []
            
            # Compute evaluation metrics
            vol_iou = compute_volumetric_iou(part, gt_part) if gt_part else 0.0
            chamfer_dist = compute_chamfer_distance(part, gt_part) if gt_part else 0.0
            seq_match = stored_pred_tokens == stored_gt_tokens
            
            st.subheader("🤖 Prediction Metrics")
            metric_col1, metric_col2, metric_col3 = st.columns(3)
            
            with metric_col1:
                st.metric("Sequence Exact-Match", "✅ Yes" if seq_match else "❌ No")
                st.caption("Predicted vs ground truth operation sequence exact match")
            
            with metric_col2:
                st.metric("Volumetric IoU", f"{vol_iou:.3f}")
                st.caption("Volume Intersection over Union (0-1, higher better)")
            
            with metric_col3:
                st.metric("Chamfer Distance (mm)", f"{chamfer_dist:.2f}")
                st.caption("Point cloud distance between shapes")
        
        st.subheader("🛠️ Design for Manufacturability (DFM)")
        dfm_report = run_dfm_checks(part)
        
        if dfm_report["summary"] == "pass":
            st.success("✅ DFM Checks Passed - No critical issues detected")
        elif dfm_report["summary"] == "warning":
            st.warning("⚠️ DFM Checks: Warnings Found")
        else:
            st.error("❌ DFM Checks: Errors Found - Part requires redesign")
            
        if dfm_report["warnings"]:
            st.write("**Warnings & Recommendations:**")
            for w in dfm_report["warnings"]:
                priority = "🔴 HIGH" if w["type"] in ["deep_hole", "missing_fillets"] else "🟡 MEDIUM"
                st.write(f"{priority} - **{w['type']}**: {w['message']}")
        
        st.subheader("🎈 Auto-Ballooning (Bill of Characterisitcs)")
        boc = generate_bill_of_characteristics(part)
        
        if boc:
            st.write("**Annotated Features for Drafting:**")
            st.dataframe(boc)
            
            feat_cols = st.columns(4)
            feat_cols[0].metric("Total Features", len(boc))
            cyl_features = [f for f in boc if f["type"] in ["cylindrical", "toroidal_fillet"]]
            feat_cols[1].metric("Circular Features", len(cyl_features))
        else:
            st.info("No circular features detected for ballooning.")
        
        st.subheader("💰 Cost Estimation & Manufacturing Analysis")
        cost = estimate_cost(part)
        
        cost_col1, cost_col2, cost_col3 = st.columns(3)
        
        with cost_col1:
            st.metric(label="Material Cost", value=f"${cost['material_cost_usd']:.2f}")
            st.caption(f"Based on {cost['mass_kg']:.1f}kg material")
        
        with cost_col2:
            st.metric(label="Machining Cost", value=f"${cost['machining_cost_usd']:.2f}")
            st.caption(f"{cost['feature_counts']['holes']} holes + {cost['feature_counts']['fillets']} fillets + other features")
        
        with cost_col3:
            st.metric(label="Total Cost", value=f"${cost['total_cost_usd']:.2f}")
            st.caption(f"Material + Machining = ${cost['material_cost_usd'] + cost['machining_cost_usd']:.2f}")
        
        st.write("**Breakdown:**", cost["feature_counts"])
        
    else:
        st.info("📥 Reconstruct the model in Tab 2 to run DFM checks, metrics, ballooning, and costing analysis.")
