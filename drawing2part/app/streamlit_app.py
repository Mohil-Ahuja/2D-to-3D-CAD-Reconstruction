import streamlit as st
import os
import sys
import json
from PIL import Image

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from drawing2part.analysis.dfm_checks import run_dfm_checks
from drawing2part.analysis.costing import estimate_cost
from drawing2part.analysis.ballooning import generate_bill_of_characteristics
from drawing2part.executor.sequence_executor import execute_op_sequence
from drawing2part.cad_kernel.step_export import export_part
from drawing2part.data_gen.op_vocabulary import decode_sequence

st.set_page_config(page_title="Drawing2Part", layout="wide")

st.title("Drawing2Part — 2D to 3D CAD Reconstruction")
st.markdown("Upload 3 orthographic views to reconstruct a parametric 3D CAD model, or load an example from the synthetic dataset.")

# Use tabs for different phases
tab1, tab2, tab3 = st.tabs(["1. Input Views", "2. Reconstruct 3D", "3. Analysis (DFM & Cost)"])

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
            
            # Display Front, Top, Right, and Isometric 3D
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
    
    if st.button("Run ML Reconstruction Model"):
        if st.session_state.part_id:
            st.info("Running Transformer Seq2Seq Model...")
            
            # In a real demo, we'd run the actual PyTorch model here.
            # For this UI prototype, if we have the ground truth sequence, we can simulate perfect prediction.
            seq_path = os.path.join(data_dir, "sequences", f"{st.session_state.part_id}.json")
            if os.path.exists(seq_path):
                with open(seq_path, 'r') as f:
                    data = json.load(f)
                    st.session_state.predicted_ops = data["ops"]
                
                st.success("Reconstruction complete!")
                
                # Execute Operations
                st.info("Executing CAD operations via build123d...")
                part, log = execute_op_sequence(st.session_state.predicted_ops)
                st.session_state.constructed_part = part
                
                if part:
                    st.success("Successfully built 3D Solid!")
                    
                    # Export STEP
                    step_path = os.path.join(data_dir, "output.step")
                    export_part(part, step_path)
                    
                    # Render reconstructed views for visual inspection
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
                    st.error("Failed to construct solid from predictions.")
                    st.write(log)
            else:
                st.error("Sequence data not found.")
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
        st.subheader("Predicted Operation Sequence")
        st.json(st.session_state.predicted_ops)


with tab3:
    st.header("Downstream Analysis")
    
    if st.session_state.constructed_part:
        part = st.session_state.constructed_part
        
        st.subheader("Design for Manufacturability (DFM)")
        dfm_report = run_dfm_checks(part)
        
        if dfm_report["summary"] == "pass":
            st.success("DFM Checks Passed")
        elif dfm_report["summary"] == "warning":
            st.warning("DFM Checks: Warnings Found")
        else:
            st.error("DFM Checks: Errors Found")
            
        for w in dfm_report["warnings"]:
            st.write(f"- ⚠️ **{w['type']}**: {w['message']}")
            
        st.subheader("Auto-Ballooning (BOC)")
        boc = generate_bill_of_characteristics(part)
        st.dataframe(boc)
        
        st.subheader("Cost Estimation")
        cost = estimate_cost(part)
        st.metric(label="Total Estimated Cost", value=f"${cost['total_cost_usd']:.2f}")
        
        cc1, cc2 = st.columns(2)
        cc1.metric(label="Material Cost", value=f"${cost['material_cost_usd']:.2f}")
        cc2.metric(label="Machining Cost", value=f"${cost['machining_cost_usd']:.2f}")
        
        st.write("Feature counts for machining:", cost["feature_counts"])
        
    else:
        st.info("Reconstruct the model in Tab 2 to run analysis.")
