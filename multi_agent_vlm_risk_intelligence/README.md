# Multi-Agent Vision-Language AI for Autonomous Transportation Risk Intelligence

Implementation and reproduction suite for the paper:
**"Multi-Agent Vision-Language AI for Autonomous Transportation Risk Intelligence"**
*Authors: Fahadullah Salim, Nitin Singh, Jitin Bist, Jyoti (Supervisor)*
*Department of Computer Science and Engineering, Chandigarh University*

---

## 🚀 Quickstart Guide

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Full Paper Reproduction Suite (CLI)
Executes all 40 scenarios, calculates Table III, Table IV, Table V, and Table VI, and exports Fig. 2 & Fig. 3:
```bash
python run_experiments.py
```

### 3. Launch Interactive Web Dashboard
```bash
streamlit run app.py
```

---

## 🏛️ System Architecture

1. **Perception Agent (`src/agents/perception_agent.py`)**:
   - YOLOv8 Object Localizer ($D_t = \{(c_i, b_i, s_i)\}$)
   - BLIP-2 style Vision-Language Captioning Head ($L_t$)

2. **Context Agent (`src/agents/context_agent.py`)**:
   - Dynamic Scene Graph Builder $G_t = (V_t, E_t)$ encoding relations (`approaching`, `occluded-by`, `yielding-to`, `crossing`)

3. **V2X Communication Agent (`src/agents/v2x_agent.py`)**:
   - BSM / SPaT Ingestion + Weighted Kalman Filter state estimator:
     $$\hat{x}_t = \hat{x}_t^- + K_t (z_t - H \hat{x}_t^-)$$

4. **Risk Assessment & Explanation Agent (`src/agents/risk_agent.py`, `src/agents/explanation_agent.py`)**:
   - Multimodal Transformer (6 layers, 8 heads, dim 256):
     $$r_{i,t} = \sigma(w^\top [f_{vis}(b_i, L_t); f_{traj}(\hat{x}_t)] + b)$$
   - Grounded Natural Language Alert & Recommendation Generator

---

## 📊 Key Results

- **mAP@0.5**: 89.2% (vs 73.9% for YOLOv8 baseline, +15.3% gain)
- **Recall**: 90.7% (vs 75.2% for YOLOv8, recovering occluded hazards)
- **Risk Classification Accuracy**: 92.3%
- **End-to-End Latency**: ~103 ms on NVIDIA RTX 3060 profile (meets 10 Hz soft real-time target)
