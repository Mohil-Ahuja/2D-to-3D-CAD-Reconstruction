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

---

## 🛠️ Technology Stack

* **CAD Modeling Kernel**: `build123d` & `OCP` (OpenCASCADE Python wrapper)
* **Deep Learning Framework**: `PyTorch`, `Torchvision`
* **Visualization & GUI**: `Streamlit`, `Pillow (PIL)`
* **Data Serializers**: Python JSON, Step Export APIs

---

## ⚙️ How to Run

### 1. Environment Setup
Install the dependencies using Anaconda/Miniconda:
```bash
conda env create -f environment.yml
conda activate drawing2part
```

### 2. Dataset Generation
Generate 1,000 unique parts, orthographic vector views, and operation sequences:
```bash
python scripts/generate_dataset.py --num-parts 1000 --output-dir data/
```

### 3. Model Training
Train the ResNet-Transformer model on your CPU or GPU:
```bash
python scripts/train_model.py --data-dir data/ --epochs 50 --batch-size 32
```

### 4. Run the Streamlit Dashboard
Launch the interactive web platform to run inference and visualize CAD construction:
```bash
streamlit run drawing2part/app/streamlit_app.py
```
Then, open **[http://localhost:8501](http://localhost:8501)** in your browser.

---

## 📊 Sample Output & UI Layout

1. **Tab 1: Input Views**: Auto-loads dataset parts and displays Front, Top, Right orthographic views alongside a 3D Isometric wireframe.
2. **Tab 2: Reconstruction**: Predicts CAD tokens, executes them in real-time, displays the rebuilt 3D solid, and provides STEP downloads.
3. **Tab 3: Engineering Analysis**: Produces costing details (material vs. machining) and DFM flags (e.g., missing fillets warning).