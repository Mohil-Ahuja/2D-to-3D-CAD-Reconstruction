# 2D-to-3D CAD Reconstruction: End-to-End Deep Learning Pipeline

An advanced, end-to-end agentic machine learning platform designed to reconstruct **3D parametric solid CAD models** directly from **2D multi-view orthographic drawing views** using a Seq2Seq Deep Learning architecture.

---

## 🚀 Key Features

* **Procedural CAD Engine**: Generates 1,000 highly diverse synthetic parts spanning templates (L-brackets, stepped shafts, blocks with holes, filleted plates, flange couplings).
* **Robust Multi-View Projection**: Renders stable 2D orthographic views (Front, Top, Right) and 3D Isometric views using a high-performance pure-Python Pillow vectorizer.
* **ResNet-Transformer Seq2Seq Model**: Employs a pre-trained ResNet-18 image backbone to encode 2D drawings and a PyTorch Transformer Decoder to predict quantized tokenized CAD commands.
* **Safe Sequence Executor**: A sandbox-validated compiler that maps predicted token sequences to `build123d` operations, producing industry-standard **STEP files**.
* **Downstream Engineering Analysis**: Integrated DFM checking (e.g., sharp corners, minimum fillets), cost estimation, auto-ballooning, and geometric analysis.
* **Sleek Streamlit Dashboard**: Provides interactive exploration of inputs, predictions, real-time CAD rebuilding, and downstream reports.

---

## 📐 Architecture & Pipeline

```mermaid
graph TD
    A[2D Orthographic Views: Front, Top, Right] --> B(ResNet-18 Visual Encoder)
    B --> C{Latent Feature Map}
    C --> D(Transformer Decoder)
    D --> E[Predicted Quantized CAD Tokens]
    E --> F(Sequence Executor: build123d)
    F --> G[3D Solid Model: STEP Export]
    G --> H[Downstream Analysis: DFM & Costing]
```

### Complete Pipeline Flow

The entire pipeline consists of 5 main stages:

1. **Data Generation** → Synthetic CAD parts with operation sequences
2. **Model Training** → ResNet-Transformer learns to map 2D drawings to CAD commands
3. **Inference** → Model predicts CAD operations from new 2D drawings
4. **Part Construction** → Operations executed to build 3D solid models
5. **Downstream Analysis** → Engineering validation and cost estimation

---

## 🛠️ Technology Stack

* **CAD Modeling Kernel**: `build123d` & `OCP` (OpenCASCADE Python wrapper)
* **Deep Learning Framework**: `PyTorch`, `Torchvision`
* **Visualization & GUI**: `Streamlit`, `Pillow (PIL)`
* **Data Serializers**: Python JSON, Step Export APIs

---

## ⚙️ How to Run

### 1. Environment Setup
Create and activate the Conda environment:
```bash
conda env create -f environment.yml
conda activate drawing2part
```

The environment uses Python 3.12 and installs the project dependencies from
`requirements.txt`. If the environment already exists, update it with:

```bash
conda env update -f environment.yml --prune
```

### 2. Dataset Generation
Generate 1,000 unique parts, orthographic vector views, and operation sequences:

**Input Parameters:**
- `--num-parts`: Number of parts to generate (default: 10)
- `--output-dir`: Directory to save dataset (default: data/)
- `--seed`: Random seed for reproducibility (default: 42)

**Generated Outputs:**
- `data/parts/`: STEP files (.step) containing 3D geometry
- `data/views/`: PNG images (.png) of orthographic projections
- `data/sequences/`: JSON files (.json) containing operation sequences

**Command:**
```bash
python scripts/generate_dataset.py --num-parts 1000 --output-dir data/ --seed 42
```

### 3. Model Training
Train the ResNet-Transformer model on your CPU or GPU:

**Input Parameters:**
- `--data-dir`: Path to dataset directory (default: data/)
- `--epochs`: Number of training epochs (default: 100)
- `--batch-size`: Batch size for training (default: 32)
- `--lr`: Learning rate (default: 1e-4)
- `--device`: Device to use (cuda or cpu)

**Training Outputs:**
- `models/best_model.pt`: Trained model weights
- `logs/`: TensorBoard logs for visualization
- Console output: Real-time training loss and metrics

**Command:**
```bash
python scripts/train_model.py --data-dir data/ --epochs 50 --batch-size 32 --lr 1e-4 --device cuda
```

### 4. Run Inference (Command Line)
Generate STEP files from your own 2D views using a trained model:

**Input Parameters:**
- `--model`: Path to trained model weights (.pt file, required)
- `--views`: Three paths to front, top, right view images (required)
- `--output`: Output STEP file path (default: output.step)
- `--device`: Device for computation (cpu or cuda)

**Example Input (3 PNG files):**
```
- input_views/front.png
- input_views/top.png  
- input_views/right.png
```

**Generated Outputs:**
- Console output: Predicted operations and construction log
- STEP file: `output.step` containing reconstructed 3D model

**Command:**
```bash
python scripts/run_inference.py \
  --model models/best_model.pt \
  --views input_views/front.png input_views/top.png input_views/right.png \
  --output reconstructed.step \
  --device cuda
```

### 5. Run the Streamlit Dashboard
Launch the interactive web platform to run inference and visualize CAD construction:

**Command:**
```bash
streamlit run drawing2part/app/streamlit_app.py
```

Then, open **[http://localhost:8501](http://localhost:8501)** in your browser.

**Dashboard Features:**
- **Tab 1: Input Views** - Select from synthetic parts or upload your own 2D drawings
- **Tab 2: Reconstruction** - Real-time prediction, model execution, and STEP download
- **Tab 3: Analysis** - DFM checks, cost estimation, and geometric metrics

### 6. Model Evaluation
Evaluate model performance on validation dataset:

**Input Parameters:**
- `--model`: Path to model weights (.pt file, required)
- `--data-dir`: Dataset directory (default: data/)
- `--output`: Path to save evaluation results JSON
- `--device`: Device for computation (cpu or cuda)

**Evaluation Metrics:**
- Sequence Exact-Match Accuracy
- Volumetric IoU (0-1, higher better)
- Chamfer Distance in mm (lower better)
- Model Success Rate

**Command:**
```bash
python scripts/evaluate_model.py \
  --model models/best_model.pt \
  --data-dir data/ \
  --output evaluation_results.json \
  --device cuda
```

---

## 📊 Input & Output Examples

### Input Examples

#### 1. 2D Drawing Views
**Format:** Three orthographic PNG images (256x256 grayscale)

- **Front View**: `views/part_000000_front.png`
- **Top View**: `views/part_000000_top.png`
- **Right View**: `views/part_000000_right.png`

#### 2. Operation Sequence (JSON)
```json
{
  "part_id": "part_000001",
  "template": "stepped_shaft",
  "geometry": {
    "volume": 12345.6,
    "num_faces": 48
  },
  "ops": [
    {"type": "new_sketch", "plane": "XY", "origin": [0, 0, 0]},
    {"type": "rect", "cx": 10, "cy": 10, "w": 50, "h": 20},
    {"type": "extrude", "distance": 30, "direction": "up"}
  ],
  "tokens": [1, 10, 20, 30, 40, ...],
  "views": {"front": "part_000001_front.png"}
}
```

### Output Examples

#### 1. STEP File (CATIA/PTC Compatible)
**Format:** Standard ISO 10303-21 STEP format
**Size:** Typically 50-500 KB depending on model complexity
**Description:** Parametric solid model ready for downstream CAE/MFG

#### 2. Predicted Operation Sequence (JSON)
```json
{
  "predicted_ops": [
    {"type": "new_sketch", "plane": "XY", "origin": [0, "round(5.2, 2)", "round(0.0, 2)"]},
    {"type": "circle", "cx": "round(25.0, 2)", "cy": "round(25.0, 2)", "r": "round(10.0, 2)"},
    {"type": "extrude", "distance": "round(40.0, 2)", "direction": "up"}
  ],
  "sequence_length": 3,
  "model_confidence": 0.94
}
```

#### 3. Streamlit Dashboard Outputs
- **Tab 1**: Display 2D orthographic views with 3D isometric rendering
- **Tab 2**: Real-time operation execution log with visualization
- **Tab 3**: DFM report, cost breakdown, and geometric metrics

#### 4. Evaluation Results (JSON)
```json
{
  "total_samples": 200,
  "successful_predictions": 195,
  "success_rate": 0.975,
  "sequence_exact_match": {
    "accuracy": 0.923,
    "matches": 185,
    "total": 200
  },
  "volumetric_iou": {
    "mean": 0.892,
    "median": 0.895,
    "min": 0.723,
    "max": 0.987
  },
  "detailed_results": [...]
}
```

---

## 🧪 Usage Examples

### Example 1: Complete Pipeline
```bash
# 1. Generate dataset
python scripts/generate_dataset.py --num-parts 100 --output-dir data/ --seed 123

# 2. Train model (quick test)
python scripts/train_model.py --data-dir data/ --epochs 10 --batch-size 8

# 3. Evaluate
python scripts/evaluate_model.py --model models/best_model.pt --data-dir data/
```

### Example 2: Inference from Custom Views
```bash
# Place your 2D views in a folder
mkdir -p custom_views
# Convert or create:
# - custom_views/front.png (Front orthographic view)
# - custom_views/top.png (Top orthographic view)  
# - custom_views/right.png (Right orthographic view)

# Run inference
python scripts/run_inference.py \
  --model models/best_model.pt \
  --views custom_views/front.png custom_views/top.png custom_views/right.png \
  --output custom_output.step
```

### Example 3: Starting with Synthetic Data
1. Generate dataset with 500 parts
2. Train model for ~2 hours on GPU
3. Launch Streamlit dashboard for interactive exploration
4. Select "part_000123" to see the complete workflow

---

## 🔧 Common Troubleshooting

### Missing Dependencies
```bash
conda env update -f environment.yml --prune
conda activate drawing2part
```

### Dataset Generation Issues
- **Symlink issues**: Use `--output-dir` with absolute path
- **Disk space**: Ensure ~5GB free for full dataset

### Training on CPU vs GPU
```bash
# CPU training
python scripts/train_model.py --device cpu

# GPU training (if available)
python scripts/train_model.py --device cuda
```

### Streamlit Runtime Errors
```bash
# Install Streamlit if missing
pip install streamlit

# Run with OpenAI proxy settings if needed
streamlit run drawing2part/app/streamlit_app.py \
  --server.enableCORS false
```

### Windows PyTorch DLL Load Errors
If Streamlit fails with `OSError: [WinError 1114]` while loading `torch\lib\c10.dll`,
make sure Streamlit is running from the same Python interpreter that installed the
project requirements:

```powershell
$env:PYTHONNOUSERSITE = "1"
python -c "import torch; print(torch.__version__, torch.__file__)"
streamlit run drawing2part/app/streamlit_app.py
```

If `import torch` still fails, reinstall PyTorch and Torchvision directly:

```powershell
python -m pip uninstall -y torch torchvision
python -m pip install torch torchvision
python -c "import torch; print(torch.__version__, torch.__file__)"
```

---

## 📈 Performance Expectations

| Stage | Time (GPU) | Time (CPU) | Memory Usage |
|-------|------------|------------|--------------|
| Dataset Generation | 5-10 min | 15-25 min | 2-4 GB |
| Training (50 epochs) | 30-45 min | 3-4 hours | 8-12 GB |
| Single Inference | <1 sec | 2-3 sec | 2-4 GB |
| Evaluation (200 samples) | 2-3 min | 15-20 min | 4-8 GB |

---

## 📝 Further Reading

- [DeepCAD: Generative Design with Deep Learning](https://arxiv.org/abs/2003.13110)
- [Building a 2D-to-3D Reconstruction Pipeline](https://www.pytorch.org/tutorials/beginner/porting_script_to_jit_tutorial.html)
